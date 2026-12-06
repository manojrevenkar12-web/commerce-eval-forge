"""Contamination checks: what the training manifest says, and what the model's behaviour says.

The manifest check is exact: any protected case id in the candidate's training records. The behavioural check needs
no manifest: a model that memorised the protected cases does much better on them than on fresh cases from a later
period, compared with how production does on the same two sets.
"""
from __future__ import annotations

import numpy as np

from .stats import paired_diff


def manifest_overlap(manifest: set[str], protected_ids: list[str]) -> int:
    return len(manifest & set(protected_ids))


def behaviour_gap(cand_prot: np.ndarray, prod_prot: np.ndarray, cand_fresh: np.ndarray, prod_fresh: np.ndarray,
                  prot_users: np.ndarray, fresh_users: np.ndarray, P: dict, rng: np.random.Generator) -> dict:
    """Candidate's gain over production on protected cases minus its gain on fresh cases, with an interval."""
    g_prot = paired_diff(cand_prot, prod_prot, prot_users, P["bootstrap"], P["alpha"], rng)
    g_fresh = paired_diff(cand_fresh, prod_fresh, fresh_users, P["bootstrap"], P["alpha"], rng)
    gap = g_prot["diff"] - g_fresh["diff"]
    se = np.hypot((g_prot["hi"] - g_prot["lo"]) / 3.92, (g_fresh["hi"] - g_fresh["lo"]) / 3.92)
    lo = gap - 1.96 * se
    return {"gap": float(gap), "lo": float(lo), "flag": bool(lo > P["contamination"]["gap_margin"])}
