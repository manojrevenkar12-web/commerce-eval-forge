"""Builds README.md and web/public/data/report.json from reports/. Never edit those two files by hand."""
from __future__ import annotations

import json
import re
import sys

import yaml

from ..evals import registry
from ..paths import CONFIG, REPORTS, ROOT
from . import lock
from .contract import evaluate

WEB_DATA = ROOT / "web" / "public" / "data"

NAMES = {
    "leaderboard": "A single-number leaderboard",
    "platform": "**The evaluation platform**",
    "platform_no_contamination": "Platform without contamination checks",
    "platform_no_slices": "Platform without city slices",
    "platform_raw_judge": "Platform with the raw LLM judge",
    "platform_no_ci": "Platform without intervals (point estimates)",
    "platform_all_orders": "Platform scoring all orders, repeats included",
    "platform_irt_weighted": "Platform scoring IRT ability, weighted by the pool",
    "platform_single_trial": "Platform with one agent trial instead of five",
    "platform_no_quarantine": "Platform without quarantining broken tasks",
}
WHAT = {
    "leaderboard": "Ships when the mean of all-order top-10 recall, one agent trial and the raw judge goes up",
    "platform": "Contamination checks first; ships only on a significant gain in new-restaurant discovery, with agent "
                "success, calibrated message quality and every city as guards",
}
CANDIDATE_NOTES = {
    "base_100": "an earlier checkpoint", "base_200": "an earlier checkpoint", "base_500": "trained longer",
    "base_800": "trained longer", "wide_300": "wider model, early", "wide_800": "wider model",
    "habit_tuned_800": "tuned to predict repeat orders (the old metric)", "habit_strong_800": "tuned harder on repeats",
    "city_drop_800": "Curitiba missing from the training data",
    "leaked_200": "saw the test answers (manifest shows it)",
    "small_data_800": "trained on 40% of users", "verbose_100": "weak model, long messages",
    "verbose_800": "good model, long messages", "fast_agent_800": "agent skips the rating check",
    "overclaim_800": "agent promises delivery times it never checked",
    "popularity": "external baseline",
    "markov": "external baseline", "wide_long_1500": "held-out only: wider and trained longest",
    "near_dup_200": "held-out only: saw pseudonymised near-copies of the test answers",
    "regulars_only_800": "held-out only: trained on frequent users only",
    "quantized_800": "held-out only: 4-bit weights",
}


def _load(name: str) -> dict | None:
    p = REPORTS / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pct(v, d: int = 0, sign: bool = False) -> str:
    if v is None:
        return "–"
    s = f"{100 * abs(v):.{d}f}%"
    return ("+" if v >= 0 else "−") + s if sign else ("−" + s if v < 0 else s)


def num(v, d: int = 0, sign: bool = False) -> str:
    if v is None:
        return "–"
    s = f"{abs(v):,.{d}f}"
    return ("+" if v >= 0 else "−") + s if sign else ("−" + s if v < 0 else s)


def pp(v, d: int = 2, sign: bool = True) -> str:
    """Percentage points from a value already in points."""
    return "–" if v is None else num(v, d, sign) + "pp"


def ppf(v, d: int = 2) -> str:
    """Percentage points from a fraction (0.0123 -> +1.23pp)."""
    return "–" if v is None else pp(100 * v, d)


def _table(head, rows, right=None) -> str:
    right = right if right is not None else set(range(1, len(head)))
    rule = "|" + "|".join("---:" if i in right else "---" for i in range(len(head))) + "|"
    return "\n".join(["| " + " | ".join(head) + " |", rule] + ["| " + " | ".join(r) + " |" for r in rows])


def d_(r, d, k):
    return r["designs"][d][k]["mean"]


def designs_table(r: dict) -> str:
    rows = [[NAMES[d], pct(d_(r, d, "accuracy")), num(d_(r, d, "wrong_ships"), 1), num(d_(r, d, "missed_wins"), 1),
             pp(d_(r, d, "conversion_lost"), 2, False), pp(d_(r, d, "agent_success_lost"), 1, False),
             num(d_(r, d, "cases_scored"))] for d in r["designs"]]
    return _table(["Design", "Right ship/block calls", "Regressions shipped a quarter", "Wins blocked a quarter",
                   "Conversion lost to shipped candidates", "Agent success lost to shipped candidates",
                   "Cases scored per release"],
                  rows)


def candidates_table(r: dict) -> str:
    n = len(r["seeds"])
    rows = []
    for c, v in r["candidates"].items():
        truth = ", ".join(f"{k} {x}" for k, x in sorted(v["truth"].items(), key=lambda kv: -kv[1]))
        reasons = ", ".join(f"{k} ({x})" for k, x in sorted(v["reasons"].items(), key=lambda kv: -kv[1]))
        rows.append([f"`{c}`", CANDIDATE_NOTES.get(c, ""), truth, ppf(v["lift"]["mean"]),
                     f"{v['ship'].get('platform', 0)} / {n}", f"{v['ship'].get('leaderboard', 0)} / {n}", reasons])
    return _table(["Candidate", "What changed", "Truth (quarters)", "True conversion change", "Platform shipped",
                   "Leaderboard shipped", "Platform's reasons"], rows, right={3, 4, 5})


def agreement_table(r: dict) -> str:
    a, s = r["agreement"], r["sign_agreement"]
    lab = {"discovery_all": "New-restaurant discovery, top 10 (the platform's primary)",
           "recall_all": "All next orders, top 10 (repeats included)",
           "discovery_irt": "IRT ability on the calibrated cases",
           "observed_ab": f"An A/B test with {_W()['ab_users_per_arm']} users per arm"}
    rows = [[lab[k], num(a[k], 2), pct(s[k])] for k in ("discovery_all", "recall_all", "discovery_irt", "observed_ab")]
    return _table(["Offline signal", "Rank correlation with the true online change", "Right direction"], rows)


def judge_table(r: dict) -> str:
    j = r["judge"]
    rows = []
    for k, lab in (("raw", "Raw judge (reads the message only)"),
                   ("calibrated", "Calibrated judge (environment state, rubric)")):
        p = j["probes"][k]
        rows.append([lab, num(j[k]["auroc"]["mean"], 2), num(j[k]["kappa"]["mean"], 2),
                     pct(p["padding_gain"]["mean"], 0, True), pct(p["rejects_valid_plain"]["mean"]),
                     pct(p["accepts_padded_wrong"]["mean"])])
    return _table(["Grader", "AUROC vs experts", "Cohen's kappa", "Score gain from padding",
                   "Rejects a correct plain answer", "Accepts a padded wrong one"], rows)


def tasks_table() -> str:
    rows = [[f"`{t['id']}`", f"v{t['version']}", t["kind"], t["grader"]["type"], ", ".join(t["permitted_use"])]
            for t in registry.tasks().values()]
    return _table(["Task", "Version", "Kind", "Grader", "Permitted use"], rows, right=set())


def claims_md(claims: list[dict]) -> str:
    def f(v):
        return "–" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v))
    return _table(["", "Claim", "Value", "Against"],
                  [["✅" if c["passed"] else "❌", c["claim"], f(c["value"]), f(c["against"])] for c in claims],
                  right={2, 3})


def dev_vs_heldout(dev: dict, held: dict) -> str:
    rows = []
    for k, lab, f in (("accuracy", "Right ship/block calls", pct), ("wrong_ships", "Regressions shipped a quarter",
                                                                    lambda v: num(v, 1)),
                      ("missed_wins", "Wins blocked a quarter", lambda v: num(v, 1))):
        for d in ("platform", "leaderboard"):
            rows.append([f"{lab}: {NAMES[d].strip('*').lower()}", f(d_(dev, d, k)), f(d_(held, d, k))])
    rows.append(["Rank correlation of discovery with online", num(dev["agreement"]["discovery_all"], 2),
                 num(held["agreement"]["discovery_all"], 2)])
    return _table(["", "Development quarters", "Held-out quarters"], rows)


def clean_agreement(r: dict) -> dict:
    """Agreement without the candidates that saw the test answers (the platform blocks those before scoring)."""
    from scipy import stats
    rows = [b for run in r["runs"] for n, b in run["candidates"].items() if "leak" not in n and "dup" not in n]
    y = [b["truth"]["lift"] for b in rows]
    return {k: float(stats.spearmanr([b[k] for b in rows], y).statistic)
            for k in ("discovery_all", "recall_all", "discovery_irt", "observed_ab")}


def hub_section(h: dict | None) -> str:
    """The Hub export, from reports/hub.json (written by `forge hub build`)."""
    if not h:
        return "_Not built yet: run `forge hub build`._"
    c, md, pop, n = h["counts"], h["model"]["model"], h["model"]["popularity"], h["names"]
    rows = "\n".join(f"| `{cfg}` | {v.get('dev', 0):,} | {v.get('heldout', 0):,} |" for cfg, v in c.items())
    k = md["k"]
    ns = "Manoj241991"
    links = (f"[dataset](https://huggingface.co/datasets/{ns}/{n['dataset']}) · "
             f"[model](https://huggingface.co/{ns}/{n['model']}) · [Space](https://huggingface.co/spaces/{ns}/{n['space']})")
    return f"""{links}

`forge hub build` packages this study for the Hugging Face Hub with `datasets` and `huggingface_hub`, and
`forge hub push --namespace <user>` uploads it with your own token (`hf auth login`):

- **Dataset `{n['dataset']}`**: the marketplace with its answer key. Every next order to predict comes with the exact
  probability of every restaurant in the user's city, and every release candidate with the offline numbers and the
  true online change. Built to test evaluation methods, not models.

| Config | dev rows | heldout rows |
|---|---:|---:|
{rows}

- **Model `{n['model']}`**: the production transformer (`PyTorchModelHubMixin`, safetensors) of quarter
  {h['model']['quarter']}, scored against the truth on {md['cases']:,} test cases: recall@{k} {md['recall_at_k']:.3f}
  (popularity {pop['recall_at_k']:.3f}, an oracle that knows the true probabilities {md['oracle_recall_at_k']:.3f}),
  KL from the true next-order distribution {md['kl_to_truth']:.2f} nats (popularity {pop['kl_to_truth']:.2f}).
- **Space `{n['space']}`** (Gradio): pick an offline number and see how it ranks the candidates against the truth.

![The Space](docs/screenshots/space.png)

The cards are generated from `reports/hub.json`; `space/` holds the Space's code."""


def _W() -> dict:
    return yaml.safe_load((CONFIG / "world.yml").read_text(encoding="utf-8"))


def build() -> dict:
    dev = _load("dev")
    if dev is None:
        raise SystemExit("run `forge dev` first")
    held = _load("heldout")
    r = held or dev
    claims = evaluate(r, yaml.safe_load((CONFIG / "evals.yml").read_text(encoding="utf-8")))
    c, j, i, a = r["contamination"], r["judge"], r["irt"], r["agent"]
    leaks = {k: v for k, v in c.items() if not k.startswith("_")}
    v = {
        "primary_split": "five held-out quarters, with candidate kinds never seen while building, run once" if held
        else "the five development quarters",
        "seeds": ", ".join(map(str, r["seeds"])), "per_quarter": str(r["decisions_per_quarter"]),
        "decisions": str(r["decisions_per_quarter"] * len(r["seeds"])),
        "acc_platform": pct(d_(r, "platform", "accuracy")), "acc_leader": pct(d_(r, "leaderboard", "accuracy")),
        "wrong_platform": num(d_(r, "platform", "wrong_ships"), 1),
        "wrong_leader": num(d_(r, "leaderboard", "wrong_ships"), 1),
        "missed_platform": num(d_(r, "platform", "missed_wins"), 1),
        "missed_leader": num(d_(r, "leaderboard", "missed_wins"), 1),
        "conv_platform": pp(d_(r, "platform", "conversion_lost"), 2, False),
        "conv_leader": pp(d_(r, "leaderboard", "conversion_lost"), 2, False),
        "agent_platform": pp(d_(r, "platform", "agent_success_lost"), 1, False),
        "agent_leader": pp(d_(r, "leaderboard", "agent_success_lost"), 1, False),
        "cases_platform": num(d_(r, "platform", "cases_scored")),
        "cases_leader": num(d_(r, "leaderboard", "cases_scored")),
        "rho_disc_clean": num(clean_agreement(r)["discovery_all"], 2),
        "rho_all_clean": num(clean_agreement(r)["recall_all"], 2),
        "rho_ab_clean": num(clean_agreement(r)["observed_ab"], 2),
        "wrong_noci": num(d_(r, "platform_no_ci", "wrong_ships"), 1),
        "rho_disc": num(r["agreement"]["discovery_all"], 2), "rho_all": num(r["agreement"]["recall_all"], 2),
        "rho_irt": num(r["agreement"]["discovery_irt"], 2), "rho_ab": num(r["agreement"]["observed_ab"], 2),
        "ab_users": num(_W()["ab_users_per_arm"]),
        "rho_mirror": num(r["agreement"]["mirror_vs_private"]["mean"], 2),
        "auroc_raw": num(j["raw"]["auroc"]["mean"], 2), "auroc_cal": num(j["calibrated"]["auroc"]["mean"], 2),
        "kappa_raw": num(j["raw"]["kappa"]["mean"], 2), "kappa_cal": num(j["calibrated"]["kappa"]["mean"], 2),
        "pad_raw": pct(j["probes"]["raw"]["padding_gain"]["mean"], 0, True),
        "leaks": "; ".join(f"`{k}` caught by the manifest in {x['manifest']} and by behaviour in {x['behaviour']} "
                           f"of {len(r['seeds'])} quarters" for k, x in leaks.items()),
        "false_flags": num(c["_false_flags"]), "clean": num(c["_clean_candidates"]),
        "saturated": num(i["saturated"]["mean"]), "out_of_reach": num(i["out_of_reach"]["mean"]),
        "flat": num(i["flat"]["mean"]), "disc_cases": num(i["discovery_cases"]["mean"]),
        "all_cases": num(i["all_cases"]["mean"]), "chosen": num(i["cases_chosen"]["mean"]),
        "mde": pct(i["mde_discovery"]["mean"], 1), "broken": num(a["broken"]["mean"]),
        "tasks": num(a["tasks"]["mean"]), "misattributed": num(a["attributed_wrong_without_quarantine"]["mean"]),
        "designs_table": designs_table(r), "candidates_table": candidates_table(r),
        "agreement_table": agreement_table(r), "judge_table": judge_table(r), "tasks_table": tasks_table(),
        "claims": claims_md(claims), "claims_held": f"{sum(x['passed'] for x in claims)} of {len(claims)}",
        "dev_vs_heldout": dev_vs_heldout(dev, held) if held else "_Held-out not run yet._",
        "hours": num(r["seconds"] / 60, 0), "hub_section": hub_section(_load("hub")),
    }
    text = (ROOT / "docs" / "README.template.md").read_text(encoding="utf-8")
    missing = sorted(set(re.findall(r"\{\{(\w+)\}\}", text)) - set(v))
    if missing:
        raise SystemExit(f"README template uses unknown variables: {missing}")
    readme = re.sub(r"\{\{(\w+)\}\}", lambda mm: v[mm.group(1)], text)
    slim = {k: x for k, x in r.items() if k != "runs"}
    web = {"primary": "heldout" if held else "dev", "dev": {k: x for k, x in dev.items() if k != "runs"},
           "heldout": {k: x for k, x in held.items() if k != "runs"} if held else None, "claims": claims,
           "names": {k: n.strip("*") for k, n in NAMES.items()}, "what": WHAT, "notes": CANDIDATE_NOTES,
           "tasks": [{"id": t["id"], "version": t["version"], "kind": t["kind"], "grader": t["grader"]["type"],
                      "permitted_use": t["permitted_use"], "description": t["description"]}
                     for t in registry.tasks().values()],
           "ab_users": _W()["ab_users_per_arm"], "decisions": r["decisions_per_quarter"] * len(slim["seeds"]),
           "rows": {sp: [{"seed": run["seed"], "candidate": n, "truth": b["truth"]["label"], "lift": b["truth"]["lift"],
                          "discovery": b["discovery_all"], "all_orders": b["recall_all"],
                          "platform": b["decisions"]["platform"], "leaderboard": b["decisions"]["leaderboard"],
                          "reason": b["reason"]}
                         for run in rep["runs"] for n, b in run["candidates"].items()]
                    for sp, rep in (("dev", dev), ("heldout", held)) if rep}}
    return {"readme": readme, "web": web, "primary": web["primary"]}


def render() -> None:
    w = build()
    (ROOT / "README.md").write_text(w["readme"], encoding="utf-8")
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    (WEB_DATA / "report.json").write_text(json.dumps(w["web"], indent=1, default=float) + "\n", encoding="utf-8")
    print(f"README.md and web/public/data/report.json from {w['primary']} results", file=sys.stderr)


def check() -> int:
    held = _load("heldout")
    claims = evaluate(held or _load("dev"), yaml.safe_load((CONFIG / "evals.yml").read_text(encoding="utf-8")))
    for c in claims:
        print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['id']}: {c['value']} vs {c['against']}")
    print(f"{sum(c['passed'] for c in claims)} of {len(claims)} claims hold on {'held-out' if held else 'dev'}")
    problems = lock.check()
    for t in registry.tasks().values():
        problems += [f"task {t['id']}: {e}" for e in registry.validate(t)]
    for q in problems:
        print(f"PROBLEM  {q}")
    return 1 if problems else 0
