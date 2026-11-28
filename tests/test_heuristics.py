"""Tests for search/heuristics.py: values by hand, the required A* test, and h_sum's flaw."""
from pathlib import Path

import pytest

from search.exhaustive import exhaustive_optimum
from search.heuristics import HEURISTICS, h_max, h_mst, h_solo, h_sum
from search.problem import DELIVERED, State, make_problem
from search.search import astar, ucs
from world.city import City
from world.config import load_config

CONFIG = load_config(Path(__file__).parent.parent / "config" / "morning.json")
CITY = City(CONFIG)
ADMISSIBLE = ["zero", "solo", "mst", "max"]


def problem(instance: str = "tiny"):
    return make_problem(CONFIG, CITY, instance)


# ---------------------------------------------------------------- values checked by hand
def test_solo_and_sum_at_the_start_of_tiny():
    # From Hamra, each rider served alone:
    #   r1 Cola->Hamra:      Hamra->Cola 10 + Cola->Hamra 10      = 20
    #   r2 Sassine->Dora:    Hamra->Sassine 13 + Sassine->Dora 7  = 20
    #   r3 Verdun->Downtown: Hamra->Verdun 4 + Verdun->Downtown 11 = 15
    p = problem()
    s = p.initial_state()
    assert h_solo(p)(s) == 20          # the hardest single rider
    assert h_sum(p)(s) == 55           # all three, one after the other


@pytest.mark.parametrize("name", list(HEURISTICS))
def test_h_is_zero_at_every_goal(name):
    # Invariant from the AI taming protocol.
    p = problem()
    h = HEURISTICS[name](p)
    for stop in CITY.ids:
        assert h(State(stop, (DELIVERED,) * 3)) == 0


def test_max_is_at_least_each_part():
    p = problem("demo")
    solo, mst, best = h_solo(p), h_mst(p), h_max(p)
    s = p.initial_state()
    assert best(s) == max(solo(s), mst(s))


# ---------------------------------------------------------------- the brief's required test
@pytest.mark.parametrize("instance", ["tiny", "demo"])
@pytest.mark.parametrize("name", ADMISSIBLE)
def test_astar_with_admissible_heuristics_is_optimal(instance, name):
    p = problem(instance)
    truth, _ = exhaustive_optimum(p)
    assert astar(p, HEURISTICS[name](p)).cost == truth


# ---------------------------------------------------------------- the inadmissible one
def test_h_sum_overestimates_at_the_start():
    # Counterexample: the true remaining cost from the start of tiny is 40 (exhaustive solver),
    # but h_sum says 55. It counts the Hamra-Cola-Verdun driving once per rider.
    p = problem()
    truth, _ = exhaustive_optimum(p)
    assert h_sum(p)(p.initial_state()) > truth


def test_astar_with_h_sum_can_miss_the_optimum():
    p = problem()
    truth, _ = exhaustive_optimum(p)
    assert astar(p, h_sum(p)).cost > truth


# ---------------------------------------------------------------- the plan's done-when
@pytest.mark.parametrize("instance", ["demo", "large"])
def test_astar_max_halves_ucs_expansions(instance):
    p = problem(instance)
    plain, informed = ucs(p), astar(p, h_max(p))
    assert informed.cost == plain.cost
    assert informed.expanded <= 0.5 * plain.expanded