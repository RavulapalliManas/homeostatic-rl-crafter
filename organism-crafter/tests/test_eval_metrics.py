"""Known-answer decision checks; no learned model or training required."""
import numpy as np
import pytest

from organism.eval.crafter_metrics import decision_gate, decision_metrics


def test_zero_mean_bias_does_not_admit_reversed_decisions():
    m = decision_metrics([[1, -1]], [[-1, 1]], [[0.1, 0.9]], [[1, 0]])
    assert m["return_bias"] == 0
    assert m["mean_candidate_regret"] == 2
    assert m["pairwise_accuracy"] == 0
    assert m["death_false_negative_rate"] == 1
    assert not decision_gate(m, max_regret=0.1, min_pairwise_accuracy=0.9,
                             max_death_false_negative_rate=0.1, max_death_false_positive_rate=0.1)["passes"]


def test_oracle_passes_and_has_explicit_hazard_denominator():
    actual, death = [[-3, 2, 1], [4, 0, -1]], [[1, 0, 0], [0, 0, 1]]
    m = decision_metrics(actual, actual, death, death)
    assert m["mean_candidate_regret"] == 0 and m["best_candidate_fraction"] == 1
    assert m["ordered_pairs"] == 6 and m["death_cases"] == 2
    assert decision_gate(m, max_regret=0, min_pairwise_accuracy=1,
                         max_death_false_negative_rate=0, max_death_false_positive_rate=0)["passes"]


def test_absent_positive_cases_and_all_tied_actions_do_not_pass():
    m = decision_metrics([[0, 0]], [[0, 0]], [[0, 0]], [[0, 0]])
    assert m["pairwise_accuracy"] is None and m["death_false_negative_rate"] is None
    assert not decision_gate(m, max_regret=0, min_pairwise_accuracy=0,
                             max_death_false_negative_rate=1, max_death_false_positive_rate=1)["passes"]


def test_always_predicting_death_cannot_pass_the_hazard_gate():
    m = decision_metrics([[1, 0]], [[1, 0]], [[1, 1]], [[0, 1]])
    assert m["death_false_negative_rate"] == 0 and m["death_false_positive_rate"] == 1
    assert not decision_gate(m, max_regret=0, min_pairwise_accuracy=1,
                             max_death_false_negative_rate=0, max_death_false_positive_rate=0.1)["passes"]


def test_predicted_tie_uses_the_declared_first_candidate():
    m = decision_metrics([[0, 0]], [[-1, 1]])
    assert m["mean_candidate_regret"] == 2 and m["pairwise_accuracy"] == 0


@pytest.mark.parametrize("pred,actual", [([[np.nan, 1]], [[0, 1]]), ([], []),
                                       ([[1]], [[1, 2]]), ([1, 2], [1, 2])])
def test_invalid_returns_fail_without_dropping_cases(pred, actual):
    with pytest.raises(ValueError):
        decision_metrics(pred, actual)


def test_invalid_hazards_and_thresholds_fail():
    with pytest.raises(ValueError):
        decision_metrics([[1]], [[1]], [[1.5]], [[1]])
    with pytest.raises(ValueError):
        decision_metrics([[1]], [[1]], [[1]], None)
    with pytest.raises(ValueError):
        decision_gate({}, max_regret=-1, min_pairwise_accuracy=1,
                      max_death_false_negative_rate=0, max_death_false_positive_rate=0)
