"""Tests for search/problem.py: the five components behave as modelled."""
from pathlib import Path

import pytest

from search.problem import (DELIVERED, ON_BOARD, WAITING, Action, State,
                            count_reachable, make_problem)
from world.city import City
from world.config import load_config

CONFIG_DIR = Path(__file__).parent.parent / "config"
CONFIG = load_config(CONFIG_DIR / "morning.json")
CITY = City(CONFIG)


def problem(instance: str = "tiny"):
    return make_problem(CONFIG, CITY, instance)


def test_initial_state():
    p = problem()
    assert p.initial_state() == State("hamra", (WAITING, WAITING, WAITING))


def test_actions_at_start_are_only_drives():
    # No tiny rider waits at Hamra, so the car can only drive to Hamra's neighbours.
    p = problem()
    kinds = {a.kind for a in p.actions(p.initial_state())}
    assert kinds == {"drive"}
    assert {a.target for a in p.actions(p.initial_state())} == set(CITY.neighbours("hamra"))


def test_pickup_then_dropoff():
    p = problem()
    at_cola = State("cola", (WAITING, WAITING, WAITING))
    assert Action("pickup", "r1") in p.actions(at_cola)
    s = p.result(at_cola, Action("pickup", "r1"))
    assert s.status == (ON_BOARD, WAITING, WAITING)
    at_hamra = State("hamra", s.status)                  # r1 goes to Hamra
    s = p.result(at_hamra, Action("dropoff", "r1"))
    assert s.status == (DELIVERED, WAITING, WAITING)


def test_no_dropoff_away_from_destination():
    p = problem()
    s = State("cola", (ON_BOARD, WAITING, WAITING))      # r1 on board, still at Cola
    assert Action("dropoff", "r1") not in p.actions(s)


def test_illegal_action_is_refused():
    p = problem()
    with pytest.raises(ValueError):
        p.result(p.initial_state(), Action("drive", "dora"))   # Dora is not next to Hamra


def test_goal_only_when_everyone_delivered():
    p = problem()
    assert p.is_goal(State("dora", (DELIVERED,) * 3))
    assert not p.is_goal(State("dora", (DELIVERED, DELIVERED, ON_BOARD)))


def test_step_costs():
    p = problem()
    s = p.initial_state()
    assert p.step_cost(s, Action("drive", "verdun")) == CITY.road("hamra", "verdun").min_normal
    at_cola = State("cola", (WAITING, WAITING, WAITING))
    assert p.step_cost(at_cola, Action("pickup", "r1")) == 0


def test_seat_limit_never_exceeded():
    # Invariant from the AI taming protocol: walk every reachable state of the large instance.
    p = problem("large")
    seen = {p.initial_state()}
    stack = [p.initial_state()]
    while stack:
        s = stack.pop()
        assert s.status.count(ON_BOARD) <= p.seats
        for _, nxt, _ in p.successors(s):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)


@pytest.mark.parametrize("instance, size", [("tiny", 324), ("demo", 2904), ("large", 25056)])
def test_state_space_size(instance, size):
    assert count_reachable(problem(instance)) == size


def test_large_instance_meets_the_brief():
    # Brief section 2, rule 2: at least 10,000 reachable states on the largest instance.
    assert count_reachable(problem("large")) >= 10_000
