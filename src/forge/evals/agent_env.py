"""An agent environment: "order me dinner" tasks in a simulated shop, run through tools, recorded as trajectories.

Each task names a user, a cuisine, a budget and a minimum rating. The agent calls search, view and order; tools fail
sometimes and are retried. A task succeeds when the order meets every constraint and is a good choice for that user
(above a quantile of the true utility among eligible restaurants). Every failure is attributed: the model chose badly,
the agent broke a constraint, the infrastructure failed, or the task itself was unsolvable (an eval bug).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..world.market import Market, rng_for


@dataclass
class Task:
    id: int
    user: int
    cuisine: int
    budget: float
    min_rating: float
    broken: bool  # planted generator bug: no restaurant can meet the constraints


@dataclass
class Trajectory:
    task: int
    calls: list[tuple[str, str]] = field(default_factory=list)  # (tool, outcome)
    item: int | None = None
    success: bool = False
    failure: str | None = None  # model_choice | constraint_violation | infrastructure | task_broken | no_option
    claims: dict = field(default_factory=dict)        # what the final message asserts
    claims_true: dict = field(default_factory=dict)   # whether each assertion holds in the environment
    length: int = 0


def tasks(m: Market, split: str, seed: int) -> list[Task]:
    W = m.W
    r = rng_for("agent-tasks", split, seed)
    out = []
    for k in range(W["agent_tasks"]):
        u = int(r.integers(0, m.n_users))
        city_items = m.city_items(m.user_city[u])
        cuisines = np.unique(m.item_cuisine[city_items])
        c = int(r.choice(cuisines))
        prices = m.item_price[city_items[m.item_cuisine[city_items] == c]]
        broken = bool(r.random() < W["broken_task_share"])
        budget = float(prices.min() - 1) if broken else float(np.quantile(prices, r.uniform(0.5, 1.0)))
        min_rating = float(r.choice([0.0, 4.0, 4.2]))
        out.append(Task(k, u, c, budget, min_rating, broken))
    return out


def eligible(m: Market, t: Task) -> np.ndarray:
    its = m.city_items(m.user_city[t.user])
    ok = (m.item_cuisine[its] == t.cuisine) & (m.item_price[its] <= t.budget) & (m.item_rating[its] >= t.min_rating)
    return its[ok]


def solvable(m: Market, t: Task) -> bool:
    """The platform's validity check: the environment state must allow at least one correct order."""
    return len(eligible(m, t)) > 0


def _good_threshold(m: Market, t: Task) -> float:
    el = eligible(m, t)
    hist = m.train[t.user] + m.test[t.user]
    util = m.utility(t.user, el) - m.W["fatigue"] * np.isin(el, hist)
    return float(np.quantile(util, m.W["good_choice_quantile"])) if len(el) else np.inf


def run(m: Market, t: Task, scores: np.ndarray, check_rating: bool, verbose: bool, tau: float,
        r: np.random.Generator, overclaim: bool = False) -> Trajectory:
    """One trial of the agent. `scores` are the candidate model's logits for this user."""
    W = m.W
    tr = Trajectory(t.id)

    def call(tool: str) -> bool:
        for _ in range(2):
            ok = r.random() >= W["tool_error_p"]
            tr.calls.append((tool, "ok" if ok else "error"))
            if ok:
                return True
        return False

    if not call("search"):
        tr.failure = "infrastructure"
        return tr
    its = m.city_items(m.user_city[t.user])
    found = its[(m.item_cuisine[its] == t.cuisine) & (m.item_price[its] <= t.budget)]
    if check_rating:
        kept = []
        for it in found:
            if not call("view"):
                tr.failure = "infrastructure"
                return tr
            if m.item_rating[it] >= t.min_rating:
                kept.append(it)
        found = np.array(kept, dtype=int)
    if len(found) == 0:
        tr.failure = "task_broken" if not solvable(m, t) else "no_option"
        tr.claims, tr.claims_true = {"no_option": True}, {"no_option": not solvable(m, t)}
        tr.length = 30
        return tr
    s = scores[found] / tau
    p = np.exp(s - s.max())
    item = int(r.choice(found, p=p / p.sum()))
    if not call("order"):
        tr.failure = "infrastructure"
        return tr
    tr.item = item
    meets = bool(m.item_rating[item] >= t.min_rating)
    hist = m.train[t.user] + m.test[t.user]
    util = float(m.utility(t.user, np.array([item]))[0] - W["fatigue"] * (item in hist))
    good = util >= _good_threshold(m, t)
    tr.success = meets and good
    if not tr.success:
        tr.failure = "constraint_violation" if not meets else "model_choice"
    # the final message: claims are made whether or not the agent checked them
    tr.claims = {"cuisine": True, "budget": True, "rating": True}
    tr.claims_true = {"cuisine": True, "budget": True, "rating": meets}
    if overclaim:  # promises a delivery time no tool returned
        tr.claims["delivery_time"], tr.claims_true["delivery_time"] = True, False
    tr.length = int(40 + (90 if verbose else 0) + r.integers(0, 15))
    return tr


def run_suite(m: Market, ts: list[Task], user_scores: dict[int, np.ndarray], check_rating: bool, verbose: bool,
              tau: float, trials: int, seed_key: tuple, overclaim: bool = False) -> list[list[Trajectory]]:
    """trials x tasks trajectories; the same seed key gives every candidate the same tool luck."""
    out = []
    for k in range(trials):
        r = rng_for("agent-trial", *seed_key, k)
        out.append([run(m, t, user_scores[t.user], check_rating, verbose, tau, r, overclaim) for t in ts])
    return out
