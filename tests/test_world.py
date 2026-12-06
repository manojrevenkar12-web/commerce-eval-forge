import numpy as np

from forge.evals.cases import fresh, hits, protected


def test_true_next_order_is_a_distribution_over_the_users_city(small):
    u = 3
    p = small.next_probs(u, small.train[u])
    assert np.isclose(p.sum(), 1)
    assert p[small.item_city != small.user_city[u]].sum() == 0


def test_same_seed_same_market(W):
    from forge.world.market import build
    a, b = build(W | {"users": 50}, "dev", 3), build(W | {"users": 50}, "dev", 3)
    assert a.train == b.train and a.test == b.test


def test_protected_and_fresh_cases_do_not_overlap(small):
    p, f = protected(small), fresh(small)
    assert not set(p.ids) & set(f.ids)
    assert p.discovery.any() and (~p.discovery).any()


def test_oracle_beats_popularity_on_discovery(small):
    p = protected(small)
    d = p.subset(np.flatnonzero(p.discovery))
    oracle = np.log(np.array([small.explore_probs(u, h) for u, h in zip(d.users, d.histories, strict=True)]) + 1e-12)
    pop = np.tile(np.log1p(np.bincount(np.concatenate(small.train), minlength=small.n_items)), (len(d), 1))
    assert hits(small, oracle, d, 10, new_only=True).mean() > hits(small, pop, d, 10, new_only=True).mean()


def test_new_only_never_ranks_places_already_ordered(small):
    p = protected(small)
    d = p.subset(np.flatnonzero(p.discovery))
    lg = np.zeros((len(d), small.n_items))
    for i, h in enumerate(d.histories):
        lg[i, h] = 100.0  # a model that only recommends past orders
    assert hits(small, lg, d, 10, new_only=False).mean() < hits(small, lg, d, 10, new_only=True).mean()
    assert hits(small, lg, d, 60, new_only=True).mean() == 1.0  # 60 places per city: everything new is in the top 60
