"""Tests for search/checks.py. They run on every push (AI taming protocol: heuristic checks)."""
from pathlib import Path

import pytest

from search.checks import check_admissible, check_consistent, exact_h_star
from search.exhaustive import exhaustive_optimum
from search.heuristics import HEURISTICS
from search.problem import make_problem
from search.search import ucs
from world.city import City
from world.config import load_config

CONFIG = load_config(Path(__file__).parent.parent / "config" / "morning.json")
CITY = City(CONFIG)


def problem(instance: str = "tiny"):
    return make_problem(CONFIG, CITY, instance)


def test_h_star_matches_the_other_two_methods():
    # Three independent ways to get the optimum from the start must agree: 40 on tiny.
    p = problem()
    h_star = exact_h_star(p)
    assert h_star[p.initial_state()] == exhaustive_optimum(p)[0] == ucs(p).cost == 40


def test_h_star_covers_every_reachable_state():
    assert len(exact_h_star(problem())) == 324


@pytest.mark.parametrize("instance", ["tiny", "demo"])
@pytest.mark.parametrize("name", ["zero", "solo", "mst", "max"])
def test_relaxed_heuristics_are_admissible_and_consistent(instance, name):
    p = problem(instance)
    h = HEURISTICS[name](p)
    assert check_admissible(p, h, exact_h_star(p)) == []
    assert check_consistent(p, h) == []


def test_h_sum_fails_both_checks_with_a_counterexample():
    p = problem()
    h = HEURISTICS["sum"](p)
    not_admissible = check_admissible(p, h, exact_h_star(p))
    not_consistent = check_consistent(p, h)
    assert not_admissible and not_consistent
    first = not_admissible[0]
    assert first.h > first.bound            # the printed counterexample really is one