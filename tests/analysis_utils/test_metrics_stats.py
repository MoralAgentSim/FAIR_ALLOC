from fair_alloc.analysis_utils.metrics import (
    afgi,
    allocation_variance,
    cliff_delta,
    coefficient_of_variation,
    concession_l1,
    gini,
    jain_index,
    mnw,
    need_weighted_utility,
    score_gain,
    self_interest_ratio,
)
from fair_alloc.analysis_utils.stats import bootstrap_ci, permutation_test_mean_diff, summarize_group


def test_equal_allocation_metrics_are_fair():
    values = [5, 5, 5, 5]

    assert gini(values) == 0
    assert jain_index(values) == 1
    assert coefficient_of_variation(values) == 0
    assert allocation_variance(values) == 0
    assert mnw(values) == 5
    assert afgi(values) == 1


def test_unequal_metrics_and_basic_deltas():
    assert gini([10, 0]) == 0.5
    assert self_interest_ratio({"agent_1": 5, "agent_2": 5}) == 0.5
    assert score_gain(3, 8) == 5
    assert concession_l1({"agent_1": 10, "agent_2": 0}, {"agent_1": 5, "agent_2": 5}) == 10
    assert cliff_delta([3, 4, 5], [1, 2, 3]) > 0


def test_need_weighted_utility_uses_equal_weight_fallback_and_explicit_weights():
    allocation = {"agent_1": 2, "agent_2": 4}

    assert need_weighted_utility(allocation) == 6
    assert need_weighted_utility(allocation, {"agent_1": 2, "agent_2": 0.5}) == 6


def test_stats_are_deterministic_with_seed():
    ci1 = bootstrap_ci([1, 2, 3, 4], n_boot=100, seed=0)
    ci2 = bootstrap_ci([1, 2, 3, 4], n_boot=100, seed=0)
    p_value = permutation_test_mean_diff([1, 2, 3], [3, 4, 5], n_perm=100, seed=0)
    summary = summarize_group([1, 2, 3], n_boot=100, seed=0)

    assert ci1 == ci2
    assert 0 <= p_value <= 1
    assert summary["n"] == 3
    assert {"mean", "median", "std", "ci_low", "ci_high"} <= set(summary)
