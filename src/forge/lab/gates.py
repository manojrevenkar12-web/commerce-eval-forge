"""Release gates: how each evaluation-platform design turns eval results into ship or block."""
from __future__ import annotations


def designs(L: dict) -> dict:
    out = {"leaderboard": dict(L["designs"]["leaderboard"]), "platform": dict(L["designs"]["platform"])}
    for k, v in L["ablations"].items():
        d = dict(L["designs"]["platform"])
        d.update(v)
        out[k] = d
    return out


def truth_label(lift: float, agent_drop: float, worst_city: float, message_drop: float, T: dict) -> str:
    if (lift < T["block_lift"] or agent_drop > T["agent_drop_block"] or worst_city < T["city_block_lift"]
            or message_drop > T["message_drop_block"]):
        return "block"
    return "ship" if lift > T["ship_lift"] else "neutral"


def _worse(c: dict, margin: float, ci: bool) -> bool:
    """A guard fails when the fall is material and, with intervals, significant."""
    return c["diff"] < -margin and (c["hi"] < 0 if ci else True)


def decide(b: dict, spec: dict, P: dict, n_prot: int, n_chosen: int, n_disc: int, n_fresh: int, n_tasks: int) -> dict:
    if spec["mode"] == "leaderboard":
        score = b["recall_all"]["diff"] + b["agent_1_all"]["diff"] + b["judge_raw_all"]["diff"]
        return {"ship": bool(score > 0), "reason": "score up" if score > 0 else "score down",
                "cases": n_prot + n_tasks}
    ci, q = spec["ci"], ("q" if spec["quarantine"] else "all")
    cases = 0
    if spec["contamination"]:
        cases += n_disc + n_fresh
        if b["overlap"] > 0 or b["gap"]["flag"]:
            return {"ship": False, "reason": "contaminated", "cases": cases}
    prim, n = {"recall_all": (b["recall_all"], n_prot), "discovery": (b["discovery_all"], n_disc),
               "discovery_irt": (b["discovery_irt"], n_chosen)}[spec["primary"]]
    cases += n + n_tasks * spec["trials"]
    gain = (prim["lo"] > 0) if ci else (prim["diff"] > 0)
    if not gain:
        return {"ship": False, "reason": "no significant gain" if ci else "no gain", "cases": cases}
    if _worse(b[f"agent_{spec['trials']}_{q}"], P["agent"]["margin"], ci):
        return {"ship": False, "reason": "agent success fell", "cases": cases}
    if _worse(b[f"judge_{'cal' if spec['judge'] == 'calibrated' else 'raw'}_{q}"], P["judge"]["margin"], ci):
        return {"ship": False, "reason": "message quality fell", "cases": cases}
    if spec["slices"]:
        cases += n_disc
        bad = [c for c, s in b["slices"].items() if _worse(s, P["slices"]["margin"], ci)]
        if bad:
            return {"ship": False, "reason": f"city regressed: {', '.join(bad)}", "cases": cases}
    return {"ship": True, "reason": "ship", "cases": cases}
