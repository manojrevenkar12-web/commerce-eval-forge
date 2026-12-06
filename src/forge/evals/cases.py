"""Evaluation cases built from order histories, and per-case scoring of a candidate on them.

Protected cases are the orders after the training cut-off; their ids are what a contamination check looks for.
Fresh cases come from a later period no candidate could have trained on, so they measure memorisation by contrast.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..world.market import Market


@dataclass
class Cases:
    users: np.ndarray
    histories: list[list[int]]
    labels: np.ndarray
    discovery: np.ndarray   # the label is a restaurant the user never ordered from
    city: np.ndarray
    ids: list[str]          # record ids, as in a training manifest ("user:position")

    def __len__(self) -> int:
        return len(self.labels)

    def subset(self, idx: np.ndarray) -> Cases:
        idx = np.asarray(idx)
        return Cases(self.users[idx], [self.histories[i] for i in idx], self.labels[idx], self.discovery[idx],
                     self.city[idx], [self.ids[i] for i in idx])


def _build(m: Market, period: str) -> Cases:
    users, hist, labels, disc, city, ids = [], [], [], [], [], []
    for u in range(m.n_users):
        h = list(m.train[u]) if period == "test" else list(m.train[u] + m.test[u])
        orders = m.test[u] if period == "test" else m.live[u][:2]
        for x in orders:
            users.append(u)
            hist.append(list(h))
            labels.append(x)
            disc.append(x not in set(h))
            city.append(m.user_city[u])
            ids.append(f"{u}:{len(h)}")
            h.append(x)
    return Cases(np.array(users), hist, np.array(labels), np.array(disc), np.array(city), ids)


def protected(m: Market) -> Cases:
    return _build(m, "test")


def fresh(m: Market) -> Cases:
    return _build(m, "live")


def city_masked(m: Market, logits: np.ndarray, city: np.ndarray) -> np.ndarray:
    lg = np.array(logits, dtype=float, copy=True)
    lg[m.item_city[None, :] != city[:, None]] = -np.inf
    return lg


def hits(m: Market, logits: np.ndarray, cases: Cases, k: int, new_only: bool = False) -> np.ndarray:
    """1 where the true next order is in the candidate's top-k for that user's city. With new_only, places the
    user already ordered from are not ranked (the homepage "new for you" slate)."""
    lg = city_masked(m, logits, cases.city)
    if new_only:
        for i, h in enumerate(cases.histories):
            if h:
                lg[i, np.unique(h)] = -np.inf
    true = lg[np.arange(len(cases)), cases.labels]
    rank = (lg > true[:, None]).sum(1)
    return (rank < k).astype(float)


def log_lik(m: Market, logits: np.ndarray, cases: Cases) -> np.ndarray:
    lg = city_masked(m, logits, cases.city)
    mx = lg.max(1, keepdims=True)
    lse = mx[:, 0] + np.log(np.exp(lg - mx).sum(1))
    return lg[np.arange(len(cases)), cases.labels] - lse
