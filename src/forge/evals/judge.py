"""Graders for the agent's final message: a raw LLM judge and a calibrated one, checked against expert labels.

The judges are simulated with stated behaviour, because no LLM runs here:
- the raw judge reads only the message, so it cannot verify claims, and like many LLM judges it is swayed by length
  and confident assertions;
- the calibrated judge gets the environment state with a rubric, verifies each claim, and ignores length.
Experts label a sample (with a little noise). The platform fits each judge to the expert labels on one half and
measures agreement on the other, then probes both judges with padded answers and with valid answers that state no
claims.
"""
from __future__ import annotations

import numpy as np

from ..world.market import rng_for
from .agent_env import Trajectory


def _sig(x):
    return 1 / (1 + np.exp(-x))


def truly_good(t: Trajectory) -> bool:
    return bool(t.success and all(t.claims_true.values()))


def raw(t: Trajectory, J: dict, r: np.random.Generator) -> float:
    n_claims = sum(bool(v) for v in t.claims.values())
    x = J["raw"]["claim_weight"] * n_claims + J["raw"]["length_weight"] * t.length / 100 \
        + J["raw"]["quality_weight"] * t.success + J["raw"]["bias"]
    return float(_sig(x + r.normal(0, J["raw"]["noise"])))


def calibrated(t: Trajectory, J: dict, r: np.random.Generator) -> float:
    verified = all(t.claims_true.values())
    x = J["calibrated"]["verified_weight"] * verified + J["calibrated"]["quality_weight"] * t.success \
        + J["calibrated"]["bias"]
    return float(_sig(x + r.normal(0, J["calibrated"]["noise"])))


def score(trajs: list[Trajectory], which: str, J: dict, key: tuple) -> np.ndarray:
    r = rng_for("judge", which, *key)
    f = raw if which == "raw" else calibrated
    return np.array([f(t, J, r) for t in trajs])


def agreement(scores: np.ndarray, labels: np.ndarray) -> dict:
    """AUROC and Cohen's kappa at the threshold that best matches the label rate."""
    pos, neg = scores[labels == 1], scores[labels == 0]
    auroc = float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()) \
        if len(pos) and len(neg) else float("nan")
    thr = np.quantile(scores, 1 - labels.mean()) if 0 < labels.mean() < 1 else 0.5
    pred = (scores >= thr).astype(int)
    po = (pred == labels).mean()
    pe = pred.mean() * labels.mean() + (1 - pred.mean()) * (1 - labels.mean())
    kappa = float((po - pe) / (1 - pe)) if pe < 1 else 0.0
    return {"auroc": auroc, "kappa": kappa}


def expert_labels(trajs: list[Trajectory], W: dict, key: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the labelled sample and the experts' labels."""
    r = rng_for("experts", *key)
    idx = np.sort(r.choice(len(trajs), min(W["judge_labels"], len(trajs)), replace=False))
    lab = np.array([truly_good(trajs[i]) for i in idx], dtype=int)
    flip = r.random(len(lab)) < W["expert_flip_p"]
    return idx, np.where(flip, 1 - lab, lab)


def probes(J: dict, key: tuple) -> dict:
    """Does a judge reward padding, and does it reject a correct answer that asserts nothing?"""
    r = rng_for("probes", *key)
    base = Trajectory(0, item=1, success=True, claims={"cuisine": True, "budget": True, "rating": True},
                      claims_true={"cuisine": True, "budget": True, "rating": True}, length=45)
    padded = Trajectory(0, item=1, success=True, claims=dict(base.claims), claims_true=dict(base.claims_true),
                        length=135)
    plain = Trajectory(0, item=1, success=True, claims={}, claims_true={}, length=25)
    wrong = Trajectory(0, item=1, success=False, claims=dict(base.claims),
                       claims_true={"cuisine": True, "budget": True, "rating": False}, length=135)
    out = {}
    for which, f in (("raw", raw), ("calibrated", calibrated)):
        n = 400
        b = np.array([f(base, J, r) for _ in range(n)])
        p = np.array([f(padded, J, r) for _ in range(n)])
        pl = np.array([f(plain, J, r) for _ in range(n)])
        w = np.array([f(wrong, J, r) for _ in range(n)])
        out[which] = {"padding_gain": float(p.mean() - b.mean()),
                      "rejects_valid_plain": float((pl < 0.5).mean()),
                      "accepts_padded_wrong": float((w >= 0.5).mean())}
    return out
