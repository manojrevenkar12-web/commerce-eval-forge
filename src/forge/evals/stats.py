"""Uncertainty for model comparisons: paired bootstrap over cases (clustered by user), and repeated trials."""
from __future__ import annotations

import numpy as np


def paired_diff(a: np.ndarray, b: np.ndarray, clusters: np.ndarray | None, n_boot: int, alpha: float,
                rng: np.random.Generator) -> dict:
    """Mean of a - b with a percentile bootstrap interval. Cases from the same user are resampled together."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) == 0:
        return {"diff": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    if clusters is None:
        idx = rng.integers(0, len(d), (n_boot, len(d)))
        boots = d[idx].mean(1)
    else:
        uniq, inv = np.unique(clusters, return_inverse=True)
        sums = np.bincount(inv, weights=d, minlength=len(uniq))
        cnts = np.bincount(inv, minlength=len(uniq)).astype(float)
        pick = rng.integers(0, len(uniq), (n_boot, len(uniq)))
        boots = sums[pick].sum(1) / cnts[pick].sum(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(d))}


def mde(p: float, n: int, alpha_z: float = 1.96, power_z: float = 0.84) -> float:
    """Smallest difference in a pass rate near p that n paired cases can detect (normal approximation)."""
    return float((alpha_z + power_z) * np.sqrt(2 * p * (1 - p) / max(n, 1)))
