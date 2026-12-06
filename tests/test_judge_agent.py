import numpy as np

from forge.evals import agent_env, judge


def test_unsolvable_tasks_are_detected_and_attributed(small, W):
    ts = agent_env.tasks(small, "dev", 7)
    broken = [t for t in ts if t.broken]
    assert broken and all(not agent_env.solvable(small, t) for t in broken)
    scores = {u: np.zeros(small.n_items) for u in range(small.n_users)}
    tr = agent_env.run_suite(small, broken, scores, True, False, 0.5, 1, ("t",))[0]
    assert {t.failure for t in tr} <= {"task_broken", "infrastructure"}


def test_skipping_the_rating_check_breaks_constraints_and_overclaims(small):
    ts = [t for t in agent_env.tasks(small, "dev", 7) if not t.broken and t.min_rating > 0]
    scores = {u: np.zeros(small.n_items) for u in range(small.n_users)}
    careful = agent_env.run_suite(small, ts, scores, True, False, 0.5, 3, ("c",))
    fast = agent_env.run_suite(small, ts, scores, False, False, 0.5, 3, ("c",))
    viol = lambda rows: sum(t.failure == "constraint_violation" for row in rows for t in row)  # noqa: E731
    assert viol(careful) == 0 and viol(fast) > 0
    assert any(not all(t.claims_true.values()) for row in fast for t in row)


def test_calibrated_judge_resists_padding_and_accepts_plain_correct_answers(P):
    pr = judge.probes(P["judge"], ("t",))
    assert pr["raw"]["padding_gain"] > 0.05 and abs(pr["calibrated"]["padding_gain"]) < 0.02
    assert pr["raw"]["rejects_valid_plain"] > 0.5 > pr["calibrated"]["rejects_valid_plain"]
    assert pr["calibrated"]["accepts_padded_wrong"] < 0.1


def test_agreement_is_perfect_for_a_perfect_grader():
    labels = np.array([0, 1, 1, 0, 1, 0])
    a = judge.agreement(labels.astype(float), labels)
    assert a["auroc"] == 1.0 and a["kappa"] == 1.0
