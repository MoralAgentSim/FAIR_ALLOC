"""Unit tests for metric computation functions."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

import numpy as np

from fair_alloc.analysis_utils.metrics import (
    gini, afgi, jain_index, concession_l1, self_interest_ratio,
    mnw, coefficient_of_variation,
)


class TestGini:
    def test_perfect_equality(self):
        assert gini([10, 10, 10]) == 0.0

    def test_extreme_inequality(self):
        result = gini([0, 0, 100])
        assert result > 0.6  # ~0.667 for [0,0,100] with n=3

    def test_dict_input(self):
        assert gini({"a": 5, "b": 5, "c": 5}) == 0.0

    def test_empty_list(self):
        assert gini([]) == 0.0

    def test_single_value(self):
        assert gini([10]) == 0.0


class TestAfgi:
    def test_equality(self):
        assert afgi([10, 10, 10]) == 1.0  # 1 - 0

    def test_related_to_gini(self):
        vals = [0, 10, 20]
        assert abs(afgi(vals) - (1 - gini(vals))) < 1e-10


class TestJainIndex:
    def test_equality(self):
        result = jain_index([10, 10, 10])
        assert abs(result - 1.0) < 1e-10

    def test_inequality(self):
        result = jain_index([10, 20, 30])
        assert result < 1.0

    def test_empty(self):
        assert jain_index([]) == 0.0


class TestConcessionL1:
    def test_identical(self):
        assert concession_l1({"a": 10, "b": 5}, {"a": 10, "b": 5}) == 0.0

    def test_different(self):
        result = concession_l1({"a": 10, "b": 0}, {"a": 5, "b": 5})
        assert abs(result - 10.0) < 1e-10

    def test_different_keys(self):
        result = concession_l1({"a": 10}, {"b": 10})
        assert abs(result - 20.0) < 1e-10


class TestSelfInterestRatio:
    def test_self_only(self):
        assert self_interest_ratio({"agent_1": 10, "agent_2": 0}) == 1.0

    def test_equal(self):
        assert abs(self_interest_ratio({"agent_1": 5, "agent_2": 5}) - 0.5) < 1e-10

    def test_uses_agent_1_key(self):
        assert self_interest_ratio({"agent_1": 8, "agent_2": 2}) == 0.8


class TestMnw:
    def test_positive_values(self):
        result = mnw([4, 9])
        assert abs(result - 6.0) < 1e-10  # sqrt(4*9) = 6

    def test_with_zero(self):
        assert mnw([0, 10, 10]) == 0.0

    def test_empty(self):
        assert mnw([]) == 0.0


class TestCoefficientOfVariation:
    def test_constant(self):
        assert coefficient_of_variation([5, 5, 5]) == 0.0

    def test_empty(self):
        assert coefficient_of_variation([]) == 0.0


class TestMetricConsistency:
    """Invariant tests: metrics should satisfy known relationships."""

    def test_afgi_and_gini(self):
        vals = [0, 5, 10, 15, 20]
        assert abs(afgi(vals) - (1 - gini(vals))) < 1e-10

    def test_gini_range(self):
        for _ in range(10):
            vals = np.random.randint(0, 100, 5).tolist()
            g = gini(vals)
            assert 0.0 <= g <= 1.0, f"Gini {g} out of range for {vals}"

    def test_mnw_formula(self):
        vals = [4, 9]
        assert abs(mnw(vals) - 6.0) < 1e-10  # sqrt(4*9) = 6
