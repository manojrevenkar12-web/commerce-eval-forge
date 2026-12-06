"""A small commerce foundation model: a causal transformer over order histories that predicts the next order.

It stands in for the real model under evaluation. What matters here is that it is trained for real (PyTorch), saved at
checkpoints, and can be broken in realistic ways: too little training, a city missing from the data, test orders
leaking into training, a post-hoc repeat boost.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import torch
from torch import nn

from ..paths import ARTIFACTS

PAD = 0


class SeqRec(nn.Module):
    def __init__(self, n_items: int, d: int, layers: int, max_len: int, dropout: float = 0.1):
        super().__init__()
        self.n_items, self.max_len = n_items, max_len
        self.emb = nn.Embedding(n_items + 1, d, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d)
        block = nn.TransformerEncoderLayer(d, nhead=2, dim_feedforward=2 * d, dropout=dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[1]
        h = self.emb(x) + self.pos(torch.arange(n, device=x.device))
        mask = torch.triu(torch.ones((n, n), dtype=torch.bool, device=x.device), diagonal=1)
        h = self.norm(self.enc(h, mask=mask, is_causal=True))
        return h @ self.emb.weight[1:].T  # logits over items 0..n_items-1


def _pack(seqs: list[list[int]], max_len: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad item ids (+1, so 0 is padding). Inputs are seq[:-1], targets seq[1:]. With a causal mask, real
    positions never attend to the padding that follows them."""
    x = np.zeros((len(seqs), max_len), dtype=np.int64)
    y = np.full((len(seqs), max_len), -100, dtype=np.int64)
    rep = np.zeros((len(seqs), max_len), dtype=np.float32)
    for i, s in enumerate(seqs):
        s = s[-(max_len + 1):]
        inp, tgt = s[:-1], s[1:]
        k = len(inp)
        if k:
            x[i, :k] = np.asarray(inp) + 1
            y[i, :k] = tgt
            seen: set[int] = set()
            for j in range(k):
                seen.add(inp[j])
                rep[i, j] = tgt[j] in seen
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(rep)


def train(seqs: list[list[int]], n_items: int, spec: dict, seed: int, steps: list[int],
          weights: np.ndarray | None = None) -> dict[int, dict]:
    """Trains one run and returns {step: state_dict} at each checkpoint."""
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    torch.set_num_threads(2)
    model = SeqRec(n_items, spec["d"], spec["layers"], spec["max_len"])
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=spec.get("weight_decay", 0.01))
    seqs = [s for s in seqs if len(s) >= 2]
    p = None if weights is None else weights / weights.sum()
    out, last = {}, max(steps)
    model.train()
    for step in range(1, last + 1):
        idx = g.choice(len(seqs), spec["batch"], p=p)
        # random crops so early positions of long histories are trained too
        batch = []
        for i in idx:
            s = seqs[i]
            end = int(g.integers(2, len(s) + 1)) if len(s) > spec["max_len"] + 1 else len(s)
            batch.append(s[:end])
        x, y, rep = _pack(batch, spec["max_len"])
        tok = nn.functional.cross_entropy(model(x).reshape(-1, n_items), y.reshape(-1), ignore_index=-100,
                                          reduction="none")
        w = (1 + (spec.get("repeat_target_weight", 1.0) - 1) * rep.reshape(-1)) * (y.reshape(-1) != -100)
        loss = (tok * w).sum() / w.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in steps:
            out[step] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return out


def load(state: dict, n_items: int, spec: dict) -> SeqRec:
    m = SeqRec(n_items, spec["d"], spec["layers"], spec["max_len"], dropout=0.0)
    m.load_state_dict(state)
    m.eval()
    return m


@torch.no_grad()
def next_logits(model: SeqRec, histories: list[list[int]], batch: int = 512) -> np.ndarray:
    """Logits for the next order after each history (n_histories x n_items)."""
    outs = []
    L = model.max_len
    for i in range(0, len(histories), batch):
        hs = [h[-L:] for h in histories[i:i + batch]]
        x = np.zeros((len(hs), L), dtype=np.int64)
        last = np.zeros(len(hs), dtype=np.int64)
        for j, h in enumerate(hs):
            if h:
                x[j, :len(h)] = np.asarray(h) + 1
                last[j] = len(h) - 1
        out = model(torch.from_numpy(x))
        outs.append(out[torch.arange(len(hs)), torch.from_numpy(last)].numpy())
    return np.concatenate(outs) if outs else np.zeros((0, model.n_items))


def cache_key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def train_cached(key: str, *args, **kw) -> dict[int, dict]:
    path = ARTIFACTS / "runs" / f"{key}.pt"
    if path.exists():
        return torch.load(path, weights_only=True)
    out = train(*args, **kw)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    return out
