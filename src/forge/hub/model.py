"""The production next-order transformer as a Hub model, scored against the answer key.

``SeqRecForNextOrder`` is the same ``SeqRec`` module with ``PyTorchModelHubMixin``: ``save_pretrained`` writes
``config.json`` and ``model.safetensors``, ``from_pretrained`` reads them back, locally or from the Hub.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from huggingface_hub import PyTorchModelHubMixin

from ..config import lab
from ..evals.cases import Cases, hits, protected
from ..models import seqrec
from ..models.candidates import popularity_scores, train_runs
from ..world.market import Market
from .dataset import city_items


class SeqRecForNextOrder(
    seqrec.SeqRec,
    PyTorchModelHubMixin,
    library_name="pytorch",
    tags=["recommendation", "next-item-prediction", "synthetic-data", "evaluation"],
    repo_url="https://github.com/manojrevenkar12-web/commerce-eval-forge",
    license="apache-2.0",
):
    """Causal transformer over restaurant ids; ``forward`` returns logits over every restaurant at every position."""


def production(m: Market, L: dict | None = None) -> SeqRecForNextOrder:
    """Trains (or loads from the run cache) the production checkpoint for this quarter, as the study does."""
    L = L or lab()
    p = L["production"]
    spec, states, _ = train_runs(m, L, {p["run"]}, m.seed)[p["run"]]
    model = SeqRecForNextOrder(n_items=m.n_items, d=spec["d"], layers=spec["layers"], max_len=spec["max_len"],
                               dropout=0.0)
    model.load_state_dict(states[p["step"]])
    model.eval()
    return model


def _city_probs(m: Market, logits: np.ndarray, cases: Cases) -> np.ndarray:
    """Softmax over the user's city, in the order of the dataset's ``true_next_probs``."""
    items = city_items(m)
    out = np.empty((len(cases), len(items[0])))
    for i, c in enumerate(cases.city):
        z = logits[i, items[int(c)]]
        z = np.exp(z - z.max())
        out[i] = z / z.sum()
    return out


def score_against_truth(m: Market, logits: np.ndarray, cases: Cases, k: int = 10) -> dict:
    """Numbers only an answer key allows: exact KL to the true next-order distribution, and the recall@k an oracle
    that knows the true probabilities would get on the same cases."""
    items = city_items(m)
    truth = np.array([m.next_probs(int(u), list(h))[items[int(c)]]
                      for u, h, c in zip(cases.users, cases.histories, cases.city, strict=True)])
    q = _city_probs(m, logits, cases)
    kl = np.where(truth > 0, truth * (np.log(np.clip(truth, 1e-12, None)) - np.log(np.clip(q, 1e-12, None))), 0)
    oracle = np.full_like(logits, -np.inf, dtype=float)
    for i, c in enumerate(cases.city):
        oracle[i, items[int(c)]] = np.log(np.clip(truth[i], 1e-12, None))
    return {"recall_at_k": float(hits(m, logits, cases, k).mean()),
            "oracle_recall_at_k": float(hits(m, oracle, cases, k).mean()),
            "kl_to_truth": float(kl.sum(1).mean()), "cases": len(cases), "k": k}


def model_report(m: Market, model: SeqRecForNextOrder, k: int = 10) -> dict:
    cases = protected(m)
    pop = np.tile(popularity_scores(m), (len(cases), 1))
    return {"quarter": m.seed, "split": m.split,
            "model": score_against_truth(m, seqrec.next_logits(model, cases.histories), cases, k),
            "popularity": score_against_truth(m, pop, cases, k)}


def build_model(out: Path, m: Market) -> dict:
    model = production(m)
    model.save_pretrained(out)
    return model_report(m, model)
