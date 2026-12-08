"""The Hub export: the dataset round-trips through `datasets`, the model through `PyTorchModelHubMixin`, the answer-key
scores behave like scores, and the Space's numbers match the export's."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("datasets")
from datasets import load_dataset  # noqa: E402

from forge.evals.cases import protected  # noqa: E402
from forge.hub import dataset as D  # noqa: E402
from forge.hub import model as M  # noqa: E402
from forge.hub import publish  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "space"))
import logic  # noqa: E402


@pytest.fixture(scope="module")
def exported(small, tmp_path_factory):
    out = tmp_path_factory.mktemp("hub")
    counts = D.build_dataset(out, [small])
    return out, counts


def _load(out, cfg):
    return load_dataset("parquet", data_files=str(out / "data" / cfg / "dev.parquet"), split="train")


def test_every_config_is_written(exported, small):
    out, counts = exported
    assert set(counts) == set(D.CONFIGS)
    assert counts["restaurants"]["dev"] == small.n_items and counts["users"]["dev"] == small.n_users


def test_true_next_probs_are_a_distribution_over_the_users_city(exported, small):
    out, _ = exported
    cases = _load(out, "next_order_cases")
    items = D.city_items(small)
    cities = {name: i for i, name in enumerate(small.cities)}
    for row in cases.select(range(200)):
        p = np.array(row["true_next_probs"])
        assert p.shape == (len(items[cities[row["city"]]]),)
        assert abs(p.sum() - 1) < 1e-4 and (p >= 0).all()
        pos = int(np.searchsorted(items[cities[row["city"]]], row["next_order"]))
        assert abs(p[pos] - row["true_prob_of_next_order"]) < 1e-5


def test_cases_match_the_offline_test_set(exported, small):
    out, _ = exported
    cases = _load(out, "next_order_cases").filter(lambda r: r["period"] == "test")
    prot = protected(small)
    assert len(cases) == len(prot)
    assert cases["next_order"] == prot.labels.tolist()


def test_release_decisions_come_from_the_reports(exported):
    out, counts = exported
    rows = D.decisions_rows()
    assert counts["release_decisions"]["dev"] == sum(s == "dev" for s in rows["split"])
    df = _load(out, "release_decisions").to_pandas()
    assert set(df["true_decision"]) <= {"ship", "block", "neutral"}


def test_model_round_trips_through_the_hub_mixin(small, tmp_path):
    torch.manual_seed(0)
    m = M.SeqRecForNextOrder(n_items=small.n_items, d=16, layers=1, max_len=12, dropout=0.0).eval()
    m.save_pretrained(tmp_path)
    assert {"config.json", "model.safetensors"} <= {p.name for p in tmp_path.iterdir()}
    back = M.SeqRecForNextOrder.from_pretrained(tmp_path).eval()
    x = torch.tensor([[3, 9, 4, 0]])
    assert torch.allclose(m(x), back(x))


def test_scores_against_truth_have_the_right_floor_and_ceiling(small):
    cases = protected(small).subset(np.arange(300))
    items = D.city_items(small)
    truth = np.full((len(cases), small.n_items), -1e9)
    for i, (u, h, c) in enumerate(zip(cases.users, cases.histories, cases.city, strict=True)):
        truth[i, items[int(c)]] = np.log(np.clip(small.next_probs(int(u), list(h))[items[int(c)]], 1e-12, None))
    perfect = M.score_against_truth(small, truth, cases)
    assert perfect["kl_to_truth"] < 1e-6
    assert perfect["recall_at_k"] == pytest.approx(perfect["oracle_recall_at_k"])
    noise = M.score_against_truth(small, np.random.default_rng(0).normal(size=truth.shape), cases)
    assert noise["kl_to_truth"] > 0.1 and noise["recall_at_k"] <= noise["oracle_recall_at_k"]


def test_agreement_sets_leaked_candidates_aside():
    rows = D.decisions_rows()
    a = publish.agreement(rows)
    for sp, s in a.items():
        n_leaked = sum(publish.leaked(c) for c, x in zip(rows["candidate"], rows["split"], strict=True) if x == sp)
        assert s["clean_candidates"] == s["candidates"] - n_leaked


def test_space_numbers_match_the_export():
    rows = D.decisions_rows()
    df = pd.DataFrame(rows)
    df = df[df["split"] == "heldout"] if (df["split"] == "heldout").any() else df[df["split"] == "dev"]
    sp = df["split"].iloc[0]
    s = logic.summary(df, "discovery_diff")
    assert s["spearman"] == pytest.approx(publish.agreement(rows)[sp]["discovery_diff"]["spearman"], abs=1e-9)
    bad = logic.misleading(df, "discovery_diff")
    assert len(bad) == round((1 - s["sign_agreement"]) * s["n"])
    assert logic.summary(df.iloc[:0], "discovery_diff")["n"] == 0
