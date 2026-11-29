"""Tests for search/exhaustive.py, the brute-force reference used to check UCS and A*."""
from pathlib import Path

import pytest

from search.exhaustive import exhaustive_optimum
from search.problem import make_problem
from world.city import City
from world.config import load_config

CONFIG = load_config(Path(__file__).parent.parent / "config" / "morning.json")
CITY = City(CONFIG)


def test_tiny_optimum():
    cost, order = exhaustive_optimum(make_problem(CONFIG, CITY, "tiny"))
    assert cost == 40
    assert len(order) == 6                                  # 3 pickups + 3 drop-offs


def test_demo_optimum():
    cost, _ = exhaustive_optimum(make_problem(CONFIG, CITY, "demo"))
    assert cost == 49


def test_best_order_is_valid_and_costs_what_it_says():
    p = make_problem(CONFIG, CITY, "tiny")
    cost, order = exhaustive_optimum(p)
    stop_of = {f"pickup {r.id}": r.pickup for r in p.riders}
    stop_of.update({f"dropoff {r.id}": r.dropoff for r in p.riders})
    # every rider is picked up before being dropped off
    for r in p.riders:
        assert order.index(f"pickup {r.id}") < order.index(f"dropoff {r.id}")
    # re-add the legs by hand: start -> first event -> ... -> last event
    total, stop = 0.0, p.start
    for event in order:
        total += CITY.distance(stop, stop_of[event])
        stop = stop_of[event]
    assert total == cost


def test_one_rider_by_hand():
    # One rider Cola -> Hamra, car at Hamra: drive Hamra -> Cola, then Cola -> Hamra.
    p = make_problem(CONFIG, CITY, "tiny")
    p.riders = p.riders[:1]
    cost, order = exhaustive_optimum(p)
    assert order == ["pickup r1", "dropoff r1"]
    assert cost == 2 * CITY.distance("hamra", "cola")


def test_refuses_large_instances():
    with pytest.raises(ValueError):
        exhaustive_optimum(make_problem(CONFIG, CITY, "large"))