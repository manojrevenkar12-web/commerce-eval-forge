"""The simulated marketplace and its answer key.

Users in four cities order from restaurants. Each order either repeats a past order (habit, weighted by recency) or
explores: a softmax over the city's restaurants of taste + popularity, with a fatigue penalty on places already tried.
Because the generator is known, the true probability of every next order, and the true value of every homepage slate,
can be computed exactly. Models never see any of this; only order histories.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np


def rng_for(*keys) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32("|".join(map(str, keys)).encode()))


@dataclass
class Market:
    seed: int
    split: str
    W: dict
    cities: list[str]
    item_city: np.ndarray
    item_cuisine: np.ndarray
    item_price: np.ndarray
    item_rating: np.ndarray
    item_vec: np.ndarray
    item_pop: np.ndarray
    user_city: np.ndarray
    user_vec: np.ndarray
    user_habit: np.ndarray
    train: list[list[int]] = field(default_factory=list)
    test: list[list[int]] = field(default_factory=list)
    live: list[list[int]] = field(default_factory=list)

    @property
    def n_items(self) -> int:
        return len(self.item_city)

    @property
    def n_users(self) -> int:
        return len(self.user_city)

    def city_items(self, city: int) -> np.ndarray:
        return np.flatnonzero(self.item_city == city)

    def utility(self, u: int, items: np.ndarray | None = None) -> np.ndarray:
        """Exploration utility of items for user u, before fatigue. Items outside the user's city get -inf."""
        items = np.arange(self.n_items) if items is None else items
        d = self.W["dim"]
        util = self.W["taste_weight"] * (self.item_vec[items] @ self.user_vec[u]) / np.sqrt(d) + self.item_pop[items]
        return np.where(self.item_city[items] == self.user_city[u], util, -np.inf)

    def explore_probs(self, u: int, history: list[int]) -> np.ndarray:
        util = self.utility(u).copy()
        if history:
            util[np.unique(history)] -= self.W["fatigue"]
        p = np.exp(util - util[np.isfinite(util)].max())
        p[~np.isfinite(util)] = 0.0
        return p / p.sum()

    def habit_probs(self, history: list[int]) -> np.ndarray:
        p = np.zeros(self.n_items)
        k = len(history)
        for j, it in enumerate(history):
            p[it] += self.W["habit_decay"] ** (k - 1 - j)
        return p / p.sum() if p.sum() else p

    def next_probs(self, u: int, history: list[int]) -> np.ndarray:
        """The true distribution of user u's next order given the history: the answer key."""
        h = self.user_habit[u] if history else 0.0
        out = (1 - h) * self.explore_probs(u, history)
        if history:
            out = out + h * self.habit_probs(history)
        return out

    def slate_value(self, u: int, slate: np.ndarray) -> float:
        """Probability that user u places an exploring order from the homepage "new for you" slate. Repeat orders
        go through "order again" and do not depend on the slate, which only shows places not yet ordered from."""
        util = self.utility(u, slate)
        e = np.exp(np.clip(util, -50, 50)).sum()
        p_pick = e / (e + np.exp(self.W["outside_utility"]))
        return float((1 - self.user_habit[u]) * p_pick)


def build(W: dict, split: str, seed: int) -> Market:
    r = rng_for("market", split, seed)
    cities = list(W["cities"])
    n_city = len(cities)
    nper, d = W["items_per_city"], W["dim"]
    n_items = n_city * nper
    cuis = len(W["cuisines"])
    centroids = r.normal(0, 1, (cuis, d))
    item_city = np.repeat(np.arange(n_city), nper)
    item_cuisine = r.integers(0, cuis, n_items)
    item_vec = 0.8 * centroids[item_cuisine] + 0.6 * r.normal(0, 1, (n_items, d))
    item_pop = r.normal(0, W["popularity_sigma"], n_items)
    item_price = np.round(np.exp(r.normal(W["price_log_mean"], W["price_log_sigma"], n_items)), 0)
    lo, hi = W["rating"]
    item_rating = np.round(np.clip(r.normal((lo + hi) / 2 + 0.1 * item_pop, 0.35), lo, hi), 1)
    n_users = W["users"]
    user_city = r.choice(n_city, n_users, p=np.array(list(W["cities"].values())))
    user_vec = r.normal(0, 1, (n_users, d))
    a, b = W["habit_p"]
    user_habit = r.beta(a, b, n_users)
    m = Market(seed, split, W, cities, item_city, item_cuisine, item_price, item_rating, item_vec, item_pop,
               user_city, user_vec, user_habit)
    for u in range(n_users):
        n_tr = max(2, r.poisson(W["orders"]["train"]))
        n_te = max(1, r.poisson(W["orders"]["test"]))
        n_li = max(1, r.poisson(W["orders"]["live"]))
        hist: list[int] = []
        for _ in range(n_tr + n_te + n_li):
            p = m.next_probs(u, hist)
            hist.append(int(r.choice(n_items, p=p)))
        m.train.append(hist[:n_tr])
        m.test.append(hist[n_tr:n_tr + n_te])
        m.live.append(hist[n_tr + n_te:])
    return m
