from forge.evals import registry
from forge.lab.gates import decide, designs, truth_label

CI = lambda d, lo, hi: {"diff": d, "lo": lo, "hi": hi, "n": 100}  # noqa: E731


def bundle(**kw):
    b = {"recall_all": CI(0.05, 0.02, 0.08), "discovery_all": CI(0.04, 0.01, 0.07), "discovery_irt": CI(0.3, 0.1, 0.5),
         "agent_1_all": CI(0, -0.02, 0.02), "agent_5_q": CI(0, -0.02, 0.02), "agent_5_all": CI(0, -0.02, 0.02),
         "agent_1_q": CI(0, -0.02, 0.02), "judge_raw_all": CI(0, -0.01, 0.01), "judge_raw_q": CI(0, -0.01, 0.01),
         "judge_cal_q": CI(0, -0.01, 0.01), "judge_cal_all": CI(0, -0.01, 0.01), "overlap": 0,
         "gap": {"gap": 0, "lo": -0.01, "flag": False},
         "slices": {"a": CI(0.04, 0.0, 0.08), "b": CI(0.03, -0.01, 0.07)}}
    b.update(kw)
    return b


def gate(L, P, b, design="platform"):
    return decide(b, designs(L)[design], P, 1000, 300, 400, 300, 200)


def test_platform_ships_a_clear_gain(L, P):
    assert gate(L, P, bundle())["ship"]


def test_contamination_blocks_even_with_a_big_offline_gain(L, P):
    d = gate(L, P, bundle(overlap=12, discovery_all=CI(0.2, 0.15, 0.25)))
    assert not d["ship"] and d["reason"] == "contaminated"
    assert gate(L, P, bundle(overlap=12), "platform_no_contamination")["ship"]


def test_a_significant_city_regression_blocks(L, P):
    b = bundle(slices={"a": CI(0.06, 0.03, 0.09), "curitiba": CI(-0.08, -0.13, -0.03)})
    assert gate(L, P, b)["reason"].startswith("city regressed")
    assert gate(L, P, b, "platform_no_slices")["ship"]


def test_an_uncertain_gain_is_not_shipped(L, P):
    assert not gate(L, P, bundle(discovery_all=CI(0.01, -0.02, 0.04)))["ship"]
    assert gate(L, P, bundle(discovery_all=CI(0.01, -0.02, 0.04)), "platform_no_ci")["ship"]


def test_truth_labels(L):
    T = L["truth"]
    assert truth_label(0.01, 0.0, 0.0, 0.0, T) == "ship"
    assert truth_label(0.01, 0.1, 0.0, 0.0, T) == "block"
    assert truth_label(0.01, 0.0, -0.02, 0.0, T) == "block"
    assert truth_label(0.0, 0.0, 0.0, 0.0, T) == "neutral"


def test_every_task_spec_is_valid_and_public_only_where_permitted():
    ts = registry.tasks()
    assert ts and all(registry.validate(t) == [] for t in ts.values())
    assert registry.permitted("discovery_next_order", "public_mirror")
    assert not registry.permitted("fresh_probe", "public_mirror")


def test_run_records_change_when_the_cases_change():
    a = registry.run_record("discovery_next_order", ["1:3", "2:5"], "base_800", {"k": 10})
    b = registry.run_record("discovery_next_order", ["1:3", "2:6"], "base_800", {"k": 10})
    assert a["dataset"] != b["dataset"] and a["version"] == 3
