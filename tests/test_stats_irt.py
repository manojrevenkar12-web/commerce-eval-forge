import numpy as np

from forge.evals import irt
from forge.evals.stats import mde, paired_diff


def test_paired_diff_detects_a_real_gain_and_not_noise():
    r = np.random.default_rng(0)
    base = (r.random(2000) < 0.3).astype(float)
    better = np.maximum(base, (r.random(2000) < 0.08).astype(float))
    g = paired_diff(better, base, np.arange(2000) // 3, 500, 0.1, r)
    assert g["lo"] > 0
    same = paired_diff(base, base, None, 200, 0.1, r)
    assert same["diff"] == 0 and same["lo"] == 0


def test_mde_shrinks_with_more_cases():
    assert mde(0.3, 4000) < mde(0.3, 400)


def test_2pl_recovers_ability_order():
    r = np.random.default_rng(1)
    th = np.linspace(-2, 2, 8)
    a, b = r.uniform(0.6, 2.0, 400), r.normal(0, 1, 400)
    p = 1 / (1 + np.exp(-a[None] * (th[:, None] - b[None])))
    R = (r.random(p.shape) < p).astype(float)
    fit = irt.fit_2pl(R, 400, 0.05, 0.01, 0)
    assert np.all(np.diff(fit["theta"]) > -0.2)
    sel = irt.select(R, fit, 4, {"saturated": 0.95, "out_of_reach": 0.02, "min_discrimination": 0.3,
                                 "theta_window": [-0.5, 1.5], "cases": 1000})
    assert 0 < len(sel["chosen"]) <= 400


def test_ability_difference_has_the_right_sign():
    r = np.random.default_rng(2)
    a, b = r.uniform(0.5, 2, 600), r.normal(0, 1, 600)
    sim = lambda t: (r.random(600) < 1 / (1 + np.exp(-a * (t - b)))).astype(float)  # noqa: E731
    d = irt.theta_diff(sim(0.6), sim(0.0), a, b, np.arange(600), 200, 0.1, r)
    assert d["lo"] > 0
