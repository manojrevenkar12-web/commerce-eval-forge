import numpy as np

from forge.evals.cases import hits, protected
from forge.models import seqrec
from forge.models.candidates import _quantize


def test_training_improves_on_an_untrained_model(small):
    spec = {"d": 16, "layers": 1, "max_len": 12, "lr": 0.005, "batch": 64}
    states = seqrec.train(small.train, small.n_items, spec, 0, [1, 150])
    p = protected(small)
    early = hits(small, seqrec.next_logits(seqrec.load(states[1], small.n_items, spec), p.histories), p, 10).mean()
    late = hits(small, seqrec.next_logits(seqrec.load(states[150], small.n_items, spec), p.histories), p, 10).mean()
    assert late > early + 0.05


def test_repeat_weighting_changes_the_loss_mask():
    x, y, rep = seqrec._pack([[1, 2, 1, 3]], 5)
    assert rep[0, :3].tolist() == [0.0, 1.0, 0.0]  # 2 new, 1 repeats, 3 new
    assert (y[0, 3:] == -100).all()


def test_quantization_keeps_shapes_and_changes_values():
    import torch
    s = {"w": torch.randn(4, 4), "b": torch.randn(4)}
    q = _quantize(s, 4)
    assert q["w"].shape == s["w"].shape and not torch.equal(q["w"], s["w"]) and torch.equal(q["b"], s["b"])
    assert len(np.unique(q["w"].numpy())) <= 15
