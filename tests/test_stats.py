"""Tests for stats.py, checked against values worked out by hand."""
import pytest

from stats import mean_ci, t_975


def test_mean_and_interval_by_hand():
    # values 2, 4, 6, 8: mean 5, s = sqrt(20/3) = 2.582, n = 4, t(3) = 3.182
    mean, half = mean_ci([2, 4, 6, 8])
    assert mean == 5
    assert half == pytest.approx(3.182 * 2.5820 / 2, abs=1e-3)


def test_t_values():
    assert t_975(29) == 2.045                  # 30 games per cell
    assert t_975(99) == 1.984                  # 100 games per cell
    assert t_975(35) == t_975(30)              # not in the table: next smaller df (wider)


def test_identical_values_have_no_spread():
    assert mean_ci([7.0, 7.0, 7.0]) == (7.0, 0.0)