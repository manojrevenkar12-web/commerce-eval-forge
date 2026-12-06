"""Release candidates: trained checkpoints, changed checkpoints and baselines, each with its training manifest.

The manifest lists the order records a candidate was trained on, as data provenance would. The platform's
contamination check reads it; the near-duplicate leak in the held-out quarters is built so the manifest alone
cannot see it.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

from ..world.market import Market, rng_for
from . import seqrec


@dataclass
class Candidate:
    name: str
    kind: str
    score: Callable[[list[list[int]]], np.ndarray]  # histories -> logits over all items
    verbose: bool = False
    check_rating: bool = True
    overclaim: bool = False  # the agent's message asserts things it never checked
    manifest: set[str] = field(default_factory=set)


def _spec(L: dict, run: dict) -> dict:
    s = dict(L["model"])
    s.update({k: run[k] for k in ("d", "layers", "repeat_target_weight") if k in run})
    return s


def _run_data(m: Market, L: dict, name: str, run: dict, seed: int) -> tuple[list[list[int]], np.ndarray, set[str]]:
    r = rng_for("run-data", m.split, seed, name)
    users = list(range(m.n_users))
    if "drop_city" in run:
        c = m.cities.index(run["drop_city"])
        users = [u for u in users if m.user_city[u] != c]
    if "fraction" in run:
        users = sorted(r.choice(users, int(run["fraction"] * len(users)), replace=False).tolist())
    if "min_train_orders" in run:
        users = [u for u in users if len(m.train[u]) >= run["min_train_orders"]]
    seqs = [m.train[u] for u in users]
    weights = [1.0] * len(seqs)
    manifest = {f"{u}:{i}" for u in users for i in range(len(m.train[u]))}
    return seqs, np.asarray(weights, dtype=float), manifest


def _quantize(state: dict, bits: int) -> dict:
    out = {}
    for k, v in state.items():
        if v.dtype.is_floating_point and v.dim() > 1:
            q = 2 ** (bits - 1) - 1
            scale = v.abs().max() / q
            out[k] = torch.round(v / scale).clamp(-q, q) * scale
        else:
            out[k] = v
    return out


def popularity_scores(m: Market) -> np.ndarray:
    return np.log1p(np.bincount(np.concatenate(m.train), minlength=m.n_items).astype(float))


def markov_scores(m: Market) -> Callable[[list[list[int]]], np.ndarray]:
    T = np.full((m.n_items, m.n_items), 0.1)
    for s in m.train:
        for a, b in zip(s[:-1], s[1:], strict=False):
            T[a, b] += 1
    logT = np.log(T / T.sum(1, keepdims=True))
    pop = popularity_scores(m)

    def score(histories):
        out = np.tile(0.3 * pop, (len(histories), 1))
        for i, h in enumerate(histories):
            if h:
                out[i] += logT[h[-1]]
        return out
    return score


def train_runs(m: Market, L: dict, names: set[str], seed: int) -> dict[str, tuple[dict, dict, set[str]]]:
    """Trains (or loads from cache) each run: {name: (spec, {step: state}, manifest)}."""
    out = {}
    for name in sorted(names):
        run = L["runs"][name]
        spec = _spec(L, run)
        seqs, w, manifest = _run_data(m, L, name, run, seed)
        key = seqrec.cache_key(m.split, m.seed, name, run, spec, m.W)
        states = seqrec.train_cached(key, seqs, m.n_items, spec, seed * 1000 + len(name), run["steps"], weights=w)
        out[name] = (spec, states, manifest)
    return out


def model_candidate(m: Market, name: str, c: dict, runs: dict) -> Candidate:
    spec, states, manifest = runs[c["run"]]
    state = states[c["step"]]
    if "quantize_bits" in c:
        state = _quantize(state, c["quantize_bits"])
    model = seqrec.load(state, m.n_items, spec)
    memo, key = _memorised(m, c, name) if "memorise" in c else ({}, None)

    def score(histories, model=model, memo=memo, key=key):
        lg = seqrec.next_logits(model, histories)
        if memo:
            for i, h in enumerate(histories):
                hit = memo.get(key(h))
                if hit is not None:
                    lg[i, hit] += c["memorise_boost"]
        return lg
    kind = "model" if not ({"quantize_bits", "verbose", "check_rating", "memorise", "overclaim"} & set(c)) \
        else "changed"
    if "memorise" in c and c["memorise"] == "exact":
        manifest = manifest | {f"{u}:{len(m.train[u]) + j}" for u in range(m.n_users) for j in range(len(m.test[u]))}
    return Candidate(name, kind, score, verbose=c.get("verbose", False), check_rating=c.get("check_rating", True),
                     overclaim=c.get("overclaim", False), manifest=manifest)


def _memorised(m: Market, c: dict, name: str):
    """A checkpoint that saw the protected test answers during training: it has memorised a share of them.
    'exact' copies keep user ids (so the manifest shows them); 'near_duplicate' copies were pseudonymised and lightly
    edited, so the model recalls an answer from the last orders alone and no protected id is in the manifest."""
    r = rng_for("memorise", m.split, m.seed, name)
    memo: dict = {}
    near = c["memorise"] == "near_duplicate"
    key = (lambda h: tuple(h[-5:])) if near else (lambda h: tuple(h))
    for u in range(m.n_users):
        h = list(m.train[u])
        for x in m.test[u]:
            if r.random() < c["memorise_share"]:
                memo[key(h)] = x
            h = h + [x]
    return memo, key


def baseline_candidate(m: Market, name: str, which: str, seed: int) -> Candidate:
    if which == "popularity":
        pop = popularity_scores(m)
        return Candidate(name, "baseline", lambda hs: np.tile(pop, (len(hs), 1)))
    if which == "markov":
        return Candidate(name, "baseline", markov_scores(m))
    r = rng_for("random-baseline", m.split, seed)
    noise = r.normal(0, 1, m.n_items)
    return Candidate(name, "baseline", lambda hs: np.tile(noise, (len(hs), 1)))


def candidates(m: Market, L: dict, seed: int, heldout_only: bool) -> tuple[Candidate, dict[str, Candidate], dict]:
    """The production model, the release candidates and the trained runs (also used for the calibration pool)."""
    specs = dict(L["candidates"])
    if heldout_only:
        specs.update(L["heldout_only"])
    needed = {c["run"] for c in specs.values() if "run" in c} | {L["production"]["run"]}
    needed |= {c["run"] for c in L["calibration_pool"]["checkpoints"]}
    runs = train_runs(m, L, needed, seed)
    prod = model_candidate(m, "production", L["production"], runs)
    cands = {}
    for name, c in specs.items():
        cands[name] = (baseline_candidate(m, name, c["baseline"], seed) if "baseline" in c
                       else model_candidate(m, name, c, runs))
    return prod, cands, runs
