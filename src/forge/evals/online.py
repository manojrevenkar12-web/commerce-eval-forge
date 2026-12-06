"""The online truth: what a candidate would do to homepage conversion, exactly and as a portfolio A/B test sees it."""
from __future__ import annotations

import numpy as np

from ..world.market import Market, rng_for


def slate_values(m: Market, user_scores: np.ndarray) -> np.ndarray:
    """Expected exploring-order conversion per user when the homepage shows the candidate's top new restaurants."""
    k = m.W["slate"]
    out = np.zeros(m.n_users)
    for u in range(m.n_users):
        s = np.where(m.item_city == m.user_city[u], user_scores[u], -np.inf)
        s[np.unique(m.train[u] + m.test[u])] = -np.inf
        out[u] = m.slate_value(u, np.argsort(-s)[:k])
    return out


def observed_ab(cand: np.ndarray, prod: np.ndarray, n: int, key: tuple) -> float:
    """What a two-arm experiment with n users per arm would report (different users in each arm)."""
    r = rng_for("ab", *key)
    users = r.permutation(len(cand))
    a, b = users[:n], users[n:2 * n]
    return float((r.random(n) < cand[a]).mean() - (r.random(n) < prod[b]).mean())
