"""Item response theory for eval cases: how hard each case is and how well it separates models.

A two-parameter logistic model, P(model m passes case j) = sigmoid(a_j * (theta_m - b_j)), is fitted on a pool of
models that existed before the candidates (earlier checkpoints, baselines and blends). Cases every model passes are
saturated, cases none passes are out of reach, cases with low a_j do not separate models; the platform keeps the
cases that carry the most information around the ability of today's production model.
"""
from __future__ import annotations

import numpy as np
import torch


def fit_2pl(R: np.ndarray, steps: int, lr: float, prior: float, seed: int) -> dict:
    """R: models x cases, 0/1. Returns theta (models), a and b (cases)."""
    torch.manual_seed(seed)
    Rt = torch.tensor(R, dtype=torch.float32)
    M, J = Rt.shape
    theta = torch.zeros(M, requires_grad=True)
    raw_a = torch.zeros(J, requires_grad=True)
    p = Rt.mean(0).clamp(0.02, 0.98)
    b = (-torch.log(p / (1 - p))).clone().requires_grad_(True)
    opt = torch.optim.Adam([theta, raw_a, b], lr=lr)
    for _ in range(steps):
        a = (torch.nn.functional.softplus(raw_a) + 0.05).clamp(max=4.0)
        logits = a[None, :] * (theta[:, None] - b[None, :])
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, Rt, reduction="sum")
        loss = loss + prior * (theta.pow(2).sum() + b.pow(2).sum() + raw_a.pow(2).sum())
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        a = (torch.nn.functional.softplus(raw_a) + 0.05).clamp(max=4.0).numpy()
    return {"theta": theta.detach().numpy(), "a": a, "b": b.detach().numpy()}


def information(a: np.ndarray, b: np.ndarray, thetas: np.ndarray) -> np.ndarray:
    """Fisher information of each case, averaged over a range of abilities."""
    p = 1 / (1 + np.exp(-a[None, :] * (thetas[:, None] - b[None, :])))
    return (a[None, :] ** 2 * p * (1 - p)).mean(0)


def select(R: np.ndarray, fit: dict, prod_row: int, P: dict) -> dict:
    """Chooses the calibrated case set. Returns the chosen indices and why the rest were dropped."""
    pass_rate = R.mean(0)
    saturated = pass_rate >= P["saturated"]
    out_of_reach = pass_rate <= P["out_of_reach"]
    flat = fit["a"] < P["min_discrimination"]
    keep = ~(saturated | out_of_reach | flat)
    th = fit["theta"][prod_row]
    grid = np.linspace(th + P["theta_window"][0], th + P["theta_window"][1], 9)
    info = information(fit["a"], fit["b"], grid)
    info[~keep] = -1
    n = min(P["cases"], int(keep.sum()))
    chosen = np.sort(np.argsort(-info)[:n])
    return {"chosen": chosen, "saturated": int(saturated.sum()), "out_of_reach": int(out_of_reach.sum()),
            "flat": int((flat & ~saturated & ~out_of_reach).sum()), "pool_size": int(R.shape[0]),
            "info_kept": float(info[chosen].sum() / max(info[keep].sum(), 1e-9))}


def theta(Y: np.ndarray, a: np.ndarray, b: np.ndarray, w: np.ndarray, iters: int = 40) -> np.ndarray:
    """Weighted maximum-likelihood ability for one model's 0/1 results Y under each row of case weights w."""
    th = np.zeros(w.shape[0])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-a[None, :] * (th[:, None] - b[None, :])))
        g = (w * a[None, :] * (Y[None, :] - p)).sum(1) - 0.1 * th
        h = (w * a[None, :] ** 2 * p * (1 - p)).sum(1) + 0.1
        th = np.clip(th + np.clip(g / h, -1.0, 1.0), -6, 6)
    return th


def theta_diff(yc: np.ndarray, yp: np.ndarray, a: np.ndarray, b: np.ndarray, clusters: np.ndarray, n_boot: int,
               alpha: float, rng: np.random.Generator) -> dict:
    """Ability of the candidate minus production on the same cases, with a bootstrap over users."""
    uniq, inv = np.unique(clusters, return_inverse=True)
    pick = rng.integers(0, len(uniq), (n_boot, len(uniq)))
    counts = np.zeros((n_boot, len(uniq)))
    np.add.at(counts, (np.repeat(np.arange(n_boot), len(uniq)), pick.ravel()), 1)
    w = counts[:, inv]
    one = np.ones((1, len(yc)))
    d0 = float(theta(yc, a, b, one)[0] - theta(yp, a, b, one)[0])
    boots = theta(yc, a, b, w) - theta(yp, a, b, w)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"diff": d0, "lo": float(lo), "hi": float(hi), "n": int(len(yc))}
