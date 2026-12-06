"""Every release candidate through every evaluation-platform design, scored against the answer key.

For each quarter (seed): build the marketplace, train the runs, evaluate production and each candidate on the same
cases, tasks and tool luck, let each design decide ship or block, and compare the decision with the truth: the
candidate's exact effect on homepage conversion and on true agent success.
"""
from __future__ import annotations

import sys
import time

import numpy as np
from scipy import stats as sps

from ..config import lab, platform, world
from ..evals import agent_env, irt, judge
from ..evals.cases import fresh, hits, protected
from ..evals.contamination import behaviour_gap, manifest_overlap
from ..evals.online import observed_ab, slate_values
from ..evals.stats import mde, paired_diff
from ..models.candidates import baseline_candidate, candidates, model_candidate
from ..world.market import build, rng_for
from .gates import decide, designs, truth_label

DESIGN_METRICS = ("correct", "wrong_ships", "missed_wins", "blocked_neutral", "shipped_neutral", "conversion_lost",
                  "agent_success_lost", "cases_scored")


def _log_softmax_city(m, lg, users):
    out = np.where(m.item_city[None, :] == m.user_city[users][:, None], lg, -np.inf)
    mx = out.max(1, keepdims=True)
    return out - (mx + np.log(np.exp(out - mx).sum(1, keepdims=True)))


def run_seed(split: str, seed: int) -> dict:
    t0 = time.time()
    W, P, L = world(), platform(), lab()
    m = build(W, split, seed)
    prot, fr = protected(m), fresh(m)
    ts = agent_env.tasks(m, split, seed)
    solvable = np.array([agent_env.solvable(m, t) for t in ts])
    prod, cands, runs = candidates(m, L, seed, heldout_only=(split == "heldout"))
    user_hist = [m.train[u] + m.test[u] for u in range(m.n_users)]
    k, max_trials = P["k"], max([L["designs"]["platform"]["trials"], 1])
    rng = rng_for("bootstrap", split, seed)

    def profile(c):
        lu = c.score(user_hist)
        us = {u: lu[u] for u in range(m.n_users)}
        trajs = agent_env.run_suite(m, ts, us, c.check_rating, c.verbose, P["agent"]["tau"], max_trials,
                                    (split, seed), c.overclaim)
        true_trajs = agent_env.run_suite(m, ts, us, c.check_rating, c.verbose, P["agent"]["tau"],
                                         L["truth"]["agent_trials"], (split, seed, "truth"), c.overclaim)
        succ_true = np.array([[t.success for t in row] for row in true_trajs]).mean(0)
        good_true = np.array([[judge.truly_good(t) for t in row] for row in true_trajs]).mean(0)
        lp = c.score(prot.histories)
        return {"prot": hits(m, lp, prot, k), "disc": hits(m, lp[disc], dcases, k, new_only=True),
                "mirror": hits(m, c.score(mcases.histories), mcases, k, new_only=True),
                "fresh": hits(m, c.score(fr.histories), fr, k),
                "slates": slate_values(m, lu), "trajs": trajs,
                "success": np.array([[t.success for t in row] for row in trajs]),
                "true_agent": float(succ_true[solvable].mean()), "true_messages": float(good_true[solvable].mean()),
                "judge_raw": judge.score(trajs[0], "raw", P["judge"], (split, seed, c.name)),
                "judge_cal": judge.score(trajs[0], "calibrated", P["judge"], (split, seed, c.name)),
                "calls": sum(len(t.calls) for row in trajs for t in row), "manifest": c.manifest}

    disc = np.flatnonzero(prot.discovery)
    dcases = prot.subset(disc)
    mr = rng_for("mirror", split, seed)
    mirror_idx = np.sort(mr.choice(len(disc), int(P["mirror"]["share"] * len(disc)), replace=False))
    mcases = dcases.subset(mirror_idx)
    mcases.histories = [h[-P["mirror"]["history_orders"]:] for h in mcases.histories]
    base = profile(prod)

    # --- calibration pool and IRT on discovery cases -------------------------------------------------------------
    pool = [model_candidate(m, f"pool_{c['run']}_{c['step']}", c, runs) for c in L["calibration_pool"]["checkpoints"]]
    pool += [baseline_candidate(m, f"pool_{b}", b, seed) for b in L["calibration_pool"]["baselines"]]
    R = [hits(m, c.score(dcases.histories), dcases, k, new_only=True) for c in pool]
    lp_prod = _log_softmax_city(m, prod.score(dcases.histories), dcases.users)
    lp_pop = _log_softmax_city(m, baseline_candidate(m, "pop", "popularity", seed).score(dcases.histories),
                               dcases.users)
    for w in L["calibration_pool"]["blends"]:
        R.append(hits(m, (1 - w) * np.nan_to_num(lp_prod, neginf=-1e9) + w * np.nan_to_num(lp_pop, neginf=-1e9),
                      dcases, k, new_only=True))
    R = np.array(R)
    prod_row = 3  # base step 300 is production
    fit = irt.fit_2pl(R, P["irt"]["steps"], P["irt"]["lr"], P["irt"]["prior"], seed)
    sel = irt.select(R, fit, prod_row, P["irt"])
    chosen = sel["chosen"]  # indices into the discovery cases

    # --- every candidate ------------------------------------------------------------------------------------------
    tasks_q = np.flatnonzero(solvable)
    rows = {}
    judged = [(base["trajs"][0], base["judge_raw"], base["judge_cal"])]
    for name, c in cands.items():
        pc = profile(c)
        judged.append((pc["trajs"][0], pc["judge_raw"], pc["judge_cal"]))
        b: dict = {"kind": c.kind}
        users = prot.users

        def pdiff(idx, pc=pc, users=users):
            return paired_diff(pc["prot"][idx], base["prot"][idx], users[idx], P["bootstrap"], P["alpha"], rng)
        b["recall_all"] = pdiff(np.arange(len(prot)))
        du = dcases.users

        def ddiff(idx, pc=pc, du=du):
            return paired_diff(pc["disc"][idx], base["disc"][idx], du[idx], P["bootstrap"], P["alpha"], rng)
        b["discovery_all"] = ddiff(np.arange(len(disc)))
        b["discovery_irt"] = irt.theta_diff(pc["disc"][chosen], base["disc"][chosen], fit["a"][chosen],
                                            fit["b"][chosen], du[chosen], P["bootstrap"], P["alpha"], rng)
        b["slices"] = {m.cities[ci]: paired_diff(pc["disc"][dcases.city == ci], base["disc"][dcases.city == ci],
                                                 du[dcases.city == ci], P["bootstrap"], P["slices"]["alpha"], rng)
                       for ci in range(len(m.cities))}
        for T in (1, max_trials):
            for q, idx in (("q", tasks_q), ("all", np.arange(len(ts)))):
                a = pc["success"][:T].mean(0)[idx]
                z = base["success"][:T].mean(0)[idx]
                b[f"agent_{T}_{q}"] = paired_diff(a, z, None, P["bootstrap"], P["alpha"], rng)
        for j in ("raw", "cal"):
            for q, idx in (("q", tasks_q), ("all", np.arange(len(ts)))):
                b[f"judge_{j}_{q}"] = paired_diff(pc[f"judge_{j}"][idx], base[f"judge_{j}"][idx], None,
                                                  P["bootstrap"], P["alpha"], rng)
        b["mirror"] = float(pc["mirror"].mean() - base["mirror"].mean())
        b["overlap"] = manifest_overlap(pc["manifest"], prot.ids)
        b["gap"] = behaviour_gap(pc["prot"], base["prot"], pc["fresh"], base["fresh"], users, fr.users, P, rng)
        lift = float(pc["slates"].mean() - base["slates"].mean())
        city_lift = {m.cities[ci]: float((pc["slates"] - base["slates"])[m.user_city == ci].mean())
                     for ci in range(len(m.cities))}
        drop = base["true_agent"] - pc["true_agent"]
        msg_drop = base["true_messages"] - pc["true_messages"]
        b["truth"] = {"lift": lift, "agent_drop": drop, "message_drop": msg_drop, "city_lift": city_lift,
                      "label": truth_label(lift, drop, min(city_lift.values()), msg_drop, L["truth"])}
        b["observed_ab"] = observed_ab(pc["slates"], base["slates"], W["ab_users_per_arm"], (split, seed, name))
        b["calls"] = pc["calls"]
        b["decisions"] = {d: decide(b, spec, P, len(prot), len(chosen), len(disc), len(fr), len(ts))
                          for d, spec in designs(L).items()}
        rows[name] = b
        print(f"[{split}] seed {seed} {name:18s} truth {b['truth']['label']:7s} lift {lift * 100:+.2f}pp "
              f"agent {-b['truth']['agent_drop'] * 100:+.1f}pp | " + " ".join(
                  f"{d[:4]}:{v['ship'] and 'S' or '-'}" for d, v in b["decisions"].items()), file=sys.stderr)

    jr = judge_report(base, judged, P, W, split, seed)

    out = {"seed": seed, "split": split, "seconds": time.time() - t0,
           "irt": {k2: v for k2, v in sel.items() if k2 != "chosen"} | {
               "cases_chosen": int(len(chosen)), "discovery_cases": int(len(disc)), "all_cases": int(len(prot)),
               "pool_pass_rate_chosen": float(R[:, chosen].mean()), "pool_pass_rate_all": float(R.mean()),
               "mde_chosen": mde(float(base["disc"][chosen].mean()), len(chosen)),
               "mde_discovery": mde(float(base["disc"].mean()), len(disc))},
           "agent": {"tasks": len(ts), "broken": int((~solvable).sum()),
                     "production_success": float(base["success"].mean(0)[tasks_q].mean()),
                     "failures": failure_mix(base["trajs"]), "attributed_wrong_without_quarantine": int(
                         sum(1 for row in base["trajs"] for t in row if t.failure == "task_broken"))},
           "judge": jr, "candidates": rows}
    return out


def failure_mix(trajs) -> dict:
    out: dict[str, int] = {}
    for row in trajs:
        for t in row:
            k = t.failure or "success"
            out[k] = out.get(k, 0) + 1
    return out


def judge_report(base, judged, P, W, split, seed) -> dict:
    """Agreement of each judge with expert labels on messages pooled over production and the candidates."""
    trajs = [t for tr, _, _ in judged for t in tr]
    scores = {"raw": np.concatenate([r for _, r, _ in judged]), "calibrated": np.concatenate([c for _, _, c in judged])}
    idx, labels = judge.expert_labels(trajs, W, (split, seed))
    out = {}
    for j in ("raw", "calibrated"):
        out[j] = judge.agreement(scores[j][idx], labels)
    out["probes"] = judge.probes(P["judge"], (split, seed))
    out["labels"] = int(len(idx))
    return out


def spearman(x, y) -> float:
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(sps.spearmanr(x, y).statistic)


def _ci(x) -> dict:
    a = np.asarray([v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))], dtype=float)
    if len(a) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    m_ = float(a.mean())
    if len(a) < 2:
        return {"mean": m_, "lo": m_, "hi": m_, "n": 1}
    h = float(sps.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)))
    return {"mean": m_, "lo": m_ - h, "hi": m_ + h, "n": len(a)}


def score_designs(run: dict) -> dict:
    """Per design: how its ship/block decisions compare with the truth in one quarter."""
    out: dict = {}
    for b in run["candidates"].values():
        t = b["truth"]
        for d, dec in b["decisions"].items():
            s = out.setdefault(d, {k: 0.0 for k in DESIGN_METRICS} | {"decided": 0})
            ship, lab_ = dec["ship"], t["label"]
            if lab_ == "neutral":
                s["shipped_neutral" if ship else "blocked_neutral"] += 1
            else:
                s["decided"] += 1
                s["correct"] += (ship and lab_ == "ship") or (not ship and lab_ == "block")
                s["wrong_ships"] += ship and lab_ == "block"
                s["missed_wins"] += (not ship) and lab_ == "ship"
            if ship:
                s["conversion_lost"] += max(-t["lift"], 0.0) * 100
                s["agent_success_lost"] += max(t["agent_drop"], 0.0) * 100
            s["cases_scored"] += dec["cases"]
    n = len(run["candidates"])
    for s in out.values():
        s["accuracy"] = s["correct"] / s["decided"] if s["decided"] else None
        s["cases_scored"] /= n
    return out


def aggregate(split: str, runs: list[dict]) -> dict:
    per = [score_designs(r) for r in runs]
    designs_ = {d: {k: _ci([p[d][k] for p in per]) for k in per[0][d]} for d in per[0]}
    paired = {}
    for d in designs_:
        for k in ("wrong_ships", "missed_wins", "accuracy", "conversion_lost"):
            paired[f"{d}.{k}"] = _ci([(p[d][k] or 0) - (p["platform"][k] or 0) for p in per])
    rows = [(r["seed"], n, b) for r in runs for n, b in r["candidates"].items()]
    lift = [b["truth"]["lift"] for _, _, b in rows]
    agreement = {k: spearman([b[k]["diff"] for _, _, b in rows], lift)
                 for k in ("recall_all", "discovery_all", "discovery_irt")}
    agreement["observed_ab"] = spearman([b["observed_ab"] for _, _, b in rows], lift)
    agreement["mirror_vs_private"] = _ci([spearman([b["mirror"] for b in r["candidates"].values()],
                                                   [b["discovery_all"]["diff"] for b in r["candidates"].values()])
                                          for r in runs])
    sign = {k: float(np.mean([np.sign(b[k]["diff"]) == np.sign(b["truth"]["lift"]) for _, _, b in rows]))
            for k in ("recall_all", "discovery_all", "discovery_irt")}
    sign["observed_ab"] = float(np.mean([np.sign(b["observed_ab"]) == np.sign(b["truth"]["lift"]) for _, _, b in rows]))
    cands: dict = {}
    for _, n, b in rows:
        c = cands.setdefault(n, {"kind": b["kind"], "truth": {}, "ship": {}, "lift": [], "reasons": {}})
        c["truth"][b["truth"]["label"]] = c["truth"].get(b["truth"]["label"], 0) + 1
        c["lift"].append(b["truth"]["lift"])
        for d, dec in b["decisions"].items():
            c["ship"][d] = c["ship"].get(d, 0) + int(dec["ship"])
            if d == "platform":
                c["reasons"][dec["reason"]] = c["reasons"].get(dec["reason"], 0) + 1
    for c in cands.values():
        c["lift"] = _ci(c["lift"])
    contamination = {n: {"manifest": int(sum(r["candidates"][n]["overlap"] > 0 for r in runs)),
                         "behaviour": int(sum(r["candidates"][n]["gap"]["flag"] for r in runs)),
                         "false_flags": 0}
                     for n in runs[0]["candidates"] if "leak" in n or "dup" in n}
    clean = [b for _, n, b in rows if "leak" not in n and "dup" not in n]
    contamination["_false_flags"] = int(sum((b["overlap"] > 0) or b["gap"]["flag"] for b in clean))
    contamination["_clean_candidates"] = len(clean)
    judge_ = {j: {k: _ci([r["judge"][j][k] for r in runs]) for k in ("auroc", "kappa")}
              for j in ("raw", "calibrated")}
    judge_["probes"] = {j: {k: _ci([r["judge"]["probes"][j][k] for r in runs]) for k in runs[0]["judge"]["probes"][j]}
                        for j in ("raw", "calibrated")}
    irt_ = {k: _ci([r["irt"][k] for r in runs]) for k in runs[0]["irt"]}
    agent = {k: _ci([r["agent"][k] for r in runs]) for k in ("tasks", "broken", "production_success",
                                                              "attributed_wrong_without_quarantine")}
    fails: dict = {}
    for r in runs:
        for k, v in r["agent"]["failures"].items():
            fails[k] = fails.get(k, 0) + v
    agent["failures"] = fails
    return {"split": split, "seeds": [r["seed"] for r in runs], "designs": designs_, "paired": paired,
            "agreement": agreement, "sign_agreement": sign, "candidates": cands, "contamination": contamination,
            "judge": judge_, "irt": irt_, "agent": agent, "seconds": sum(r["seconds"] for r in runs),
            "decisions_per_quarter": len(runs[0]["candidates"])}


def run_split(split: str) -> dict:
    L = lab()
    runs = [run_seed(split, s) for s in L["seeds"][split]]
    return aggregate(split, runs) | {"runs": [{"seed": r["seed"], "candidates": {
        n: {"truth": b["truth"], "decisions": {d: v["ship"] for d, v in b["decisions"].items()},
            "reason": b["decisions"]["platform"]["reason"],
            **{k: b[k]["diff"] for k in ("recall_all", "discovery_all", "discovery_irt")},
            "observed_ab": b["observed_ab"]} for n, b in r["candidates"].items()}} for r in runs]}
