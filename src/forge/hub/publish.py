"""Builds the three Hub repos (dataset, model, Space) into one folder, and uploads them with the user's own token.

    forge hub build                      # hub_build/{dataset,model,space} and reports/hub.json
    forge hub push --namespace <user>    # after `hf auth login`; creates the repos if they don't exist

Cards are generated from the numbers this module computes. Never edit them by hand.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from ..config import lab, platform
from ..paths import REPORTS, ROOT
from ..world.market import build
from . import dataset as D
from . import model as M

OUT = ROOT / "hub_build"
SPACE_SRC = ROOT / "space"
NAMES = {"dataset": "commerce-answer-key", "model": "commerce-seqrec-next-order", "space": "offline-vs-truth"}
GITHUB = "https://github.com/manojrevenkar12-web/commerce-eval-forge"
NAMESPACE_TOKEN = "{namespace}"
HUB_NAMESPACE = "Manoj241991"  # the publisher's Hugging Face account, used for links in README.md


def spearman(x, y) -> float:
    """Spearman's rho with average ranks for ties."""
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def leaked(name: str) -> bool:
    """Candidates built to have seen the test answers (the contamination check blocks them before any score)."""
    return "leak" in name or "dup" in name


def agreement(rows: dict[str, list]) -> dict:
    """How well each offline number ranks the candidates by their true online lift, per split."""
    out = {}
    lift = np.array(rows["true_conversion_lift"])
    for sp in D.SPLITS:
        idx = np.array([s == sp for s in rows["split"]])
        if not idx.any():
            continue
        out[sp] = {"candidates": int(idx.sum()), "quarters": len({q for q, s in zip(rows["quarter"], rows["split"],
                                                                                     strict=True) if s == sp})}
        clean = idx & np.array([not leaked(n) for n in rows["candidate"]])
        for k in ("recall_all_orders_diff", "discovery_diff", "discovery_irt_diff", "observed_ab_diff"):
            v = np.array(rows[k])
            out[sp][k] = {"spearman": spearman(v[idx], lift[idx]), "spearman_clean": spearman(v[clean], lift[clean]),
                          "sign_agreement": float(np.mean(np.sign(v[idx]) == np.sign(lift[idx])))}
        out[sp]["clean_candidates"] = int(clean.sum())
        right = [(sh == (t == "ship")) for sh, t, s in zip(rows["platform_ships"], rows["true_decision"],
                                                           rows["split"], strict=True) if s == sp]
        lb = [(sh == (t == "ship")) for sh, t, s in zip(rows["leaderboard_ships"], rows["true_decision"],
                                                        rows["split"], strict=True) if s == sp]
        out[sp]["platform_right"] = float(np.mean(right))
        out[sp]["leaderboard_right"] = float(np.mean(lb))
    return out


def build_all(out: Path = OUT) -> dict:
    if out.exists():
        shutil.rmtree(out)
    L = lab()
    counts = D.build_dataset(out / "dataset")
    quarter = L["seeds"]["heldout"][0]
    m = build(D.world(), "heldout", quarter)
    model = M.build_model(out / "model", m)
    summary = {"counts": counts, "model": model, "agreement": agreement(D.decisions_rows()),
               "k": platform()["k"], "names": NAMES}
    (REPORTS / "hub.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    write_cards(out, summary)
    shutil.copytree(SPACE_SRC, out / "space", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (out / "space" / "README.md").write_text(space_card(summary), encoding="utf-8")
    return summary


def _size_category(n: int) -> str:
    for lim, name in ((1_000, "n<1K"), (10_000, "1K<n<10K"), (100_000, "10K<n<100K"), (1_000_000, "100K<n<1M")):
        if n < lim:
            return name
    return "1M<n<10M"


def _repo(kind: str, namespace: str = NAMESPACE_TOKEN) -> str:
    return f"{namespace}/{NAMES[kind]}"


def dataset_card(s: dict) -> str:
    c, a = s["counts"], s["agreement"]
    total = sum(n for cfg in c.values() for n in cfg.values())
    configs = "\n".join(
        f"- config_name: {cfg}\n  data_files:\n" + "\n".join(f"  - split: {sp}\n    path: data/{cfg}/{sp}.parquet"
                                                          for sp in c[cfg])
        for cfg in D.CONFIGS if cfg in c)
    rows = "\n".join(f"| `{cfg}` | {c[cfg].get('dev', 0):,} | {c[cfg].get('heldout', 0):,} |" for cfg in D.CONFIGS
                     if cfg in c)
    h = a.get("heldout", a.get("dev"))
    metric_rows = "\n".join(
        f"| {label} | {h[k]['spearman_clean']:.2f} | {h[k]['spearman']:.2f} | {h[k]['sign_agreement']:.0%} |"
        for k, label in (("discovery_diff", "New-restaurant top-10 hit rate (discovery)"),
                         ("recall_all_orders_diff", "Top-10 recall on all orders, repeats included"),
                         ("discovery_irt_diff", "IRT ability on discovery cases"),
                         ("observed_ab_diff", "A/B test with 600 users per arm")))
    return f"""---
license: apache-2.0
pretty_name: Commerce answer key
language:
- en
tags:
- recommendation
- next-item-prediction
- evaluation
- offline-evaluation
- synthetic
size_categories:
- {_size_category(total)}
configs:
{configs}
---

# Commerce answer key

A food-delivery marketplace where the ground truth is known. Users in four cities order from 60 restaurants each; the
generator that produced every order is published with it. For each next order you get the history, what the user
actually ordered, and the **exact probability of every restaurant in their city**. For {h['candidates']} release
candidates (a model checkpoint, a retrained model, a leaked model, a baseline...) you get the offline numbers a team
would see and **the change each one would truly make to homepage conversion**.

That makes it possible to test the evaluation, not only the model: does your offline metric rank candidates the way
online would? Does your test set reward memorisation? How far is a model from the best possible, in exact KL?

Generated by [`commerce-eval-forge`]({GITHUB}) (`forge hub build`). Everything is simulated; see Limits.

## Configs

| Config | dev rows | heldout rows |
|---|---:|---:|
{rows}

- `restaurants`: city, cuisine, price (BRL), rating, and `true_popularity`, the generator's popularity term.
- `users`: `train_orders`, `test_orders` and `live_orders` in time order, and `true_habit_share`, the share of a
  user's orders that repeat a past order.
- `next_order_cases`: `history` → `next_order`. `period` is `test` (the offline test set, after the training cut-off)
  or `live` (later orders no model trained on). `true_next_probs` lists the probability of each restaurant in the
  user's city, ordered by `restaurant_id`; it sums to 1. `is_discovery` marks orders from a restaurant the user never
  ordered from before.
- `release_decisions`: per quarter and candidate, the offline differences against production
  (`recall_all_orders_diff`, `discovery_diff`, `discovery_irt_diff`, `observed_ab_diff`), the truth
  (`true_conversion_lift`, `true_agent_success_drop`, `true_message_quality_drop`, `true_worst_city_lift`,
  `true_decision`), and what a single-number leaderboard and the evaluation platform decided.

`quarter` is the seed of one marketplace; ids are only meaningful within a quarter. The `dev` split was used to build
the platform; `heldout` was run once, with candidate kinds never seen during development.

## Which offline number predicts online?

On the held-out quarters: rank correlation between each offline difference and the true conversion lift. Two
candidates a quarter saw the test answers in training (`leaked_200`, `near_dup_200`); their offline scores are
inflated on purpose, so the first column sets them aside ({h['clean_candidates']} candidate-quarters) and the second
keeps them ({h['candidates']}).

| Offline number | Spearman, leaked set aside | Spearman, all | Same sign as the truth, all |
|---|---:|---:|---:|
{metric_rows}

A contaminated test set hides a bad model behind a good offline score; the A/B test can't be fooled that way but is
noisy at 600 users per arm. That is why the platform checks contamination first and then trusts discovery.
The platform built on discovery made the right ship/block call {h['platform_right']:.0%} of the time; a leaderboard
averaging all-order recall, one agent trial and a raw LLM judge got {h['leaderboard_right']:.0%}.

## Use

```python
from datasets import load_dataset
import numpy as np

cases = load_dataset("{_repo('dataset')}", "next_order_cases", split="heldout")
# exact KL from the truth to a uniform guess over the user's city
kl = [float(np.sum(p * np.log(np.array(p) * len(p)))) for p in cases.select(range(1000))["true_next_probs"]]

decisions = load_dataset("{_repo('dataset')}", "release_decisions", split="heldout").to_pandas()
print(decisions[["discovery_diff", "true_conversion_lift"]].corr(method="spearman"))
```

The model in [`{_repo('model')}`](https://huggingface.co/{_repo('model')}) was trained on the `heldout` quarter
{s['model']['quarter']} `train_orders`. The Space [`{_repo('space')}`](https://huggingface.co/spaces/{_repo('space')})
plots any offline number against the truth.

## How it was generated

Each order either repeats a past order (with probability `true_habit_share`, weighted by recency) or explores: a
softmax over the city's restaurants of taste match plus popularity, with a penalty on places already tried.
Candidates were trained with PyTorch on `train_orders`; their true lift is the exact change in expected exploring
orders from a six-restaurant "new for you" slate. Settings are in the repo's `configs/`.

## Limits

- Simulated users, restaurants and orders. The truth is the generator's, not real customers'. Use it to test
  evaluation methods, not to learn about food delivery.
- Agent and message-quality columns come from a simulated agent and simulated LLM judges.
- Small worlds (1,600 users, 240 restaurants per quarter) so that everything runs on a CPU.
"""


def model_card(s: dict) -> str:
    r = s["model"]
    md, pop, k = r["model"], r["popularity"], r["model"]["k"]
    return f"""---
library_name: pytorch
license: apache-2.0
tags:
- recommendation
- next-item-prediction
- synthetic-data
- evaluation
- pytorch_model_hub_mixin
datasets:
- {_repo('dataset')}
---

# commerce-seqrec-next-order

A small causal transformer (one layer, 32-dim) that predicts a user's next restaurant order from their order
history. It is the production model of quarter {r['quarter']} in
[`{_repo('dataset')}`](https://huggingface.co/datasets/{_repo('dataset')}), a simulated marketplace whose true
next-order probabilities are known, so the model can be scored against the truth instead of against one sample.

## Scored against the answer key

On the {md['cases']:,} test-period cases of quarter {r['quarter']} (top-{k} within the user's city):

| | Recall@{k} | KL from the true next-order distribution (nats) |
|---|---:|---:|
| This model | {md['recall_at_k']:.3f} | {md['kl_to_truth']:.3f} |
| Popularity baseline | {pop['recall_at_k']:.3f} | {pop['kl_to_truth']:.3f} |
| Oracle (knows the true probabilities) | {md['oracle_recall_at_k']:.3f} | 0 |

The oracle row is the ceiling: even a model that knew the generator would miss some orders, because users are random.

## Use

```python
import torch
from forge.hub.model import SeqRecForNextOrder
# pip install "commerce-eval-forge[hub] @ git+{GITHUB}"

model = SeqRecForNextOrder.from_pretrained("{_repo('model')}")
history = torch.tensor([[12, 40, 12, 7]]) + 1     # restaurant ids, shifted by one (0 is padding)
logits = model(history)[0, -1]                    # scores for every restaurant as the next order
```

Restrict the scores to the user's city before ranking, as the evaluation does.

## Training

PyTorch, AdamW (lr 3e-3), batch 128, 300 steps on `train_orders` of quarter {r['quarter']}, max history 20,
deterministic seeds. Code: [{GITHUB}]({GITHUB}).

## Limits

Trained on simulated data for testing evaluation methods. It knows nothing about real restaurants or users.
"""


def space_card(s: dict) -> str:
    return f"""---
title: Offline vs truth
emoji: 🧾
colorFrom: indigo
colorTo: gray
sdk: gradio
app_file: app.py
pinned: false
license: apache-2.0
datasets:
- {_repo('dataset')}
short_description: Does your offline metric agree with the true online effect?
---

Pick an offline number and see how it ranks release candidates against the true change in homepage conversion, from
[`{_repo('dataset')}`](https://huggingface.co/datasets/{_repo('dataset')}). Code: [{GITHUB}]({GITHUB}).
"""


def write_cards(out: Path, s: dict) -> None:
    (out / "dataset" / "README.md").write_text(dataset_card(s), encoding="utf-8")
    (out / "model" / "README.md").write_text(model_card(s), encoding="utf-8")


def _fill(folder: Path, namespace: str) -> None:
    for p in folder.rglob("*"):
        if p.suffix in (".md", ".py", ".txt") and p.is_file():
            t = p.read_text(encoding="utf-8")
            if NAMESPACE_TOKEN in t:
                p.write_text(t.replace(NAMESPACE_TOKEN, namespace), encoding="utf-8")


def push(namespace: str, out: Path = OUT, private: bool = False) -> dict[str, str]:
    """Uploads with the token from `hf auth login`. The namespace is filled into the cards before upload."""
    from huggingface_hub import HfApi

    if not (out / "dataset" / "README.md").exists():
        raise SystemExit("run `forge hub build` first")
    api = HfApi()
    urls = {}
    for kind, repo_type in (("dataset", "dataset"), ("model", "model"), ("space", "space")):
        folder = out / kind
        _fill(folder, namespace)
        repo_id = _repo(kind, namespace)
        api.create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True,
                        **({"space_sdk": "gradio"} if kind == "space" else {}))
        api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type=repo_type,
                          commit_message="Publish from commerce-eval-forge (forge hub push)")
        urls[kind] = {"dataset": f"https://huggingface.co/datasets/{repo_id}", "model": f"https://huggingface.co/{repo_id}",
                      "space": f"https://huggingface.co/spaces/{repo_id}"}[kind]
        print(f"{kind}: {urls[kind]}", file=sys.stderr)
    return urls
