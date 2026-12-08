"""The marketplace and its answer key as a Hugging Face dataset.

Offline recommender benchmarks rarely know the truth: a test set records what one user did once, not what they were
likely to do, and nobody knows what a model change would have done online. Here the generator is the truth, so the
dataset can publish it next to the order histories:

- ``restaurants``: every restaurant in every quarter's marketplace (observable columns plus its true popularity).
- ``users``: order histories cut into train, test and live periods, plus each user's true habit share.
- ``next_order_cases``: one row per next order to predict, with the exact probability of every restaurant in the
  user's city. Exact KL divergence and oracle recall can be computed from it.
- ``release_decisions``: 21 release candidates a quarter (17 on development quarters), each with the offline numbers a
  team would see and the true change it would make online. Offline metrics can be scored on how well they predict it.

This module only exports. The release gates never read it (AGENTS.md, invariant 1).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import lab, world
from ..evals.cases import fresh, protected
from ..paths import REPORTS
from ..world.market import Market, build

CONFIGS = ("restaurants", "users", "next_order_cases", "release_decisions")
SPLITS = ("dev", "heldout")


def markets(splits=SPLITS, seeds: dict | None = None, W: dict | None = None) -> list[Market]:
    W = W or world()
    seeds = seeds or lab()["seeds"]
    return [build(W, sp, s) for sp in splits for s in seeds[sp]]


def city_items(m: Market) -> dict[int, np.ndarray]:
    """Restaurant ids per city, ascending: the order of ``true_next_probs``."""
    return {c: m.city_items(c) for c in range(len(m.cities))}


def restaurants_rows(m: Market) -> dict[str, list]:
    cuisines = m.W["cuisines"]
    n = m.n_items
    return {
        "split": [m.split] * n, "quarter": [m.seed] * n, "restaurant_id": list(range(n)),
        "city": [m.cities[c] for c in m.item_city], "cuisine": [cuisines[c] for c in m.item_cuisine],
        "price_brl": m.item_price.astype(float).tolist(), "rating": m.item_rating.astype(float).tolist(),
        "true_popularity": m.item_pop.astype(float).tolist(),
    }


def users_rows(m: Market) -> dict[str, list]:
    n = m.n_users
    return {
        "split": [m.split] * n, "quarter": [m.seed] * n, "user_id": list(range(n)),
        "city": [m.cities[c] for c in m.user_city],
        "train_orders": [list(map(int, h)) for h in m.train], "test_orders": [list(map(int, h)) for h in m.test],
        "live_orders": [list(map(int, h)) for h in m.live], "true_habit_share": m.user_habit.astype(float).tolist(),
    }


def cases_rows(m: Market) -> dict[str, list]:
    """Test-period cases (the offline test set) and the first two live-period orders (never seen by any model)."""
    items = city_items(m)
    out: dict[str, list] = {k: [] for k in ("split", "quarter", "user_id", "city", "period", "history", "next_order",
                                             "is_discovery", "true_next_probs", "true_prob_of_next_order")}
    for period, cases in (("test", protected(m)), ("live", fresh(m))):
        for u, h, y, d, c in zip(cases.users, cases.histories, cases.labels, cases.discovery, cases.city,
                                 strict=True):
            p = m.next_probs(int(u), list(h))
            out["split"].append(m.split)
            out["quarter"].append(m.seed)
            out["user_id"].append(int(u))
            out["city"].append(m.cities[int(c)])
            out["period"].append(period)
            out["history"].append(list(map(int, h)))
            out["next_order"].append(int(y))
            out["is_discovery"].append(bool(d))
            out["true_next_probs"].append(p[items[int(c)]].astype(np.float32).tolist())
            out["true_prob_of_next_order"].append(float(p[y]))
    return out


def decisions_rows(reports: Path = REPORTS) -> dict[str, list]:
    """Per quarter and candidate: what offline evaluation saw, what each design decided and the truth."""
    keys = ("split", "quarter", "candidate", "kind_of_change", "true_conversion_lift", "true_agent_success_drop",
            "true_message_quality_drop", "true_worst_city_lift", "true_decision", "recall_all_orders_diff",
            "discovery_diff", "discovery_irt_diff", "observed_ab_diff", "leaderboard_ships", "platform_ships",
            "platform_reason")
    out: dict[str, list] = {k: [] for k in keys}
    for sp in SPLITS:
        path = reports / f"{sp}.json"
        if not path.exists():
            continue
        rep = json.loads(path.read_text(encoding="utf-8"))
        kinds = {n: c["kind"] for n, c in rep["candidates"].items()}
        for run in rep["runs"]:
            for name, b in run["candidates"].items():
                t = b["truth"]
                row = (sp, run["seed"], name, kinds[name], t["lift"], t["agent_drop"], t["message_drop"],
                       min(t["city_lift"].values()), t["label"], b["recall_all"], b["discovery_all"],
                       b["discovery_irt"], b["observed_ab"], bool(b["decisions"]["leaderboard"]),
                       bool(b["decisions"]["platform"]), b["reason"])
                for k, v in zip(keys, row, strict=True):
                    out[k].append(v)
    return out


def features():
    from datasets import Features, List, Value

    s, i, f, b = Value("string"), Value("int32"), Value("float32"), Value("bool")
    return {
        "restaurants": Features({"split": s, "quarter": i, "restaurant_id": i, "city": s, "cuisine": s,
                                 "price_brl": f, "rating": f, "true_popularity": f}),
        "users": Features({"split": s, "quarter": i, "user_id": i, "city": s, "train_orders": List(i),
                           "test_orders": List(i), "live_orders": List(i), "true_habit_share": f}),
        "next_order_cases": Features({"split": s, "quarter": i, "user_id": i, "city": s, "period": s,
                                      "history": List(i), "next_order": i, "is_discovery": b,
                                      "true_next_probs": List(f), "true_prob_of_next_order": f}),
        "release_decisions": Features({
            "split": s, "quarter": i, "candidate": s, "kind_of_change": s, "true_conversion_lift": f,
            "true_agent_success_drop": f, "true_message_quality_drop": f, "true_worst_city_lift": f,
            "true_decision": s, "recall_all_orders_diff": f, "discovery_diff": f, "discovery_irt_diff": f,
            "observed_ab_diff": f, "leaderboard_ships": b, "platform_ships": b, "platform_reason": s}),
    }


def build_dataset(out: Path, ms: list[Market] | None = None, reports: Path = REPORTS) -> dict:
    """Writes ``data/<config>/<split>.parquet`` under ``out`` with the datasets library; returns row counts."""
    from datasets import Dataset

    ms = markets() if ms is None else ms
    feats = features()
    counts: dict[str, dict[str, int]] = {}
    per_config = {
        "restaurants": lambda sp: _concat([restaurants_rows(m) for m in ms if m.split == sp]),
        "users": lambda sp: _concat([users_rows(m) for m in ms if m.split == sp]),
        "next_order_cases": lambda sp: _concat([cases_rows(m) for m in ms if m.split == sp]),
        "release_decisions": lambda sp: _only(decisions_rows(reports), sp),
    }
    for cfg in CONFIGS:
        for sp in sorted({m.split for m in ms}):
            rows = per_config[cfg](sp)
            if not rows or not next(iter(rows.values())):
                continue
            ds = Dataset.from_dict(rows, features=feats[cfg])
            path = out / "data" / cfg / f"{sp}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            ds.to_parquet(str(path))
            counts.setdefault(cfg, {})[sp] = len(ds)
    return counts


def _concat(parts: list[dict[str, list]]) -> dict[str, list]:
    if not parts:
        return {}
    return {k: [x for p in parts for x in p[k]] for k in parts[0]}


def _only(rows: dict[str, list], split: str) -> dict[str, list]:
    keep = [i for i, s in enumerate(rows["split"]) if s == split]
    return {k: [v[i] for i in keep] for k, v in rows.items()}
