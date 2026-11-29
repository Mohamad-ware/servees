"""Tests for game/game.py: players, turns, terminal test and utilities."""
from pathlib import Path

import pytest

from game.game import (DELIVERED, RIVAL, US, WAITING, WITH_RIVAL, WITH_US, GameState, Move,
                       ServeesGame, random_riders)
from world.city import City
from world.config import Rider, load_config

CONFIG = load_config(Path(__file__).parent.parent / "config" / "morning.json")
CITY = City(CONFIG)
FARE = CONFIG.economics.fare


def scene_game(first: int = US) -> ServeesGame:
    """The comparison scene: us at Hamra, rival at Mazraa, riders at Cola and Sassine."""
    scene = CONFIG.game.scenes["comparison"]
    return ServeesGame(CONFIG, CITY, scene.riders, CONFIG.car.start, scene.rival_start, first)


def test_start_of_the_comparison_scene():
    g = scene_game()
    assert g.start.stops == ("hamra", "mazraa")
    assert g.start.status == (WAITING, WAITING)
    assert g.to_move(g.start) == US


def test_the_car_whose_clock_is_behind_moves():
    g = scene_game()
    s = g.result(g.start, Move("drive", "downtown"))      # 7 minutes for us
    assert g.to_move(s) == RIVAL                           # rival at 0 minutes moves next
    s = g.result(s, Move("drive", "cola"))                 # 4 minutes for the rival
    assert g.to_move(s) == RIVAL                           # rival still behind (4 < 7)


def test_first_mover_breaks_ties():
    assert scene_game(first=RIVAL).to_move(scene_game(first=RIVAL).start) == RIVAL


def test_fare_is_paid_only_at_dropoff():
    g = scene_game()
    s = GameState(("cola", "mazraa"), (0.0, 0.0), (WAITING, WAITING), (0.0, 0.0), US)
    s = g.result(s, Move("pickup", "0"))
    assert s.status[0] == WITH_US and s.earned == (0.0, 0.0)        # nothing yet
    s = GameState(("hamra", "mazraa"), (11.0, 20.0), s.status, s.earned, US)   # we drove home
    s = g.result(s, Move("dropoff", "0"))
    assert s.status[0] == DELIVERED and s.earned[US] == g.rider_fare(g.riders[0])


def test_servicein_doubles_long_trips():
    g = scene_game()
    short = Rider("x", "hamra", "verdun")                  # 1.3 km
    long = Rider("y", "hamra", "dora")                     # 7.2 km by road
    assert g.rider_fare(short) == FARE
    assert g.rider_fare(long) == 2 * FARE


def test_a_rider_taken_by_the_rival_cannot_be_picked_up():
    g = scene_game()
    s = GameState(("cola", "cola"), (1.0, 0.0), (WAITING, WAITING), (0.0, 0.0), US)
    s = g.result(s, Move("pickup", "0"))                   # rival (clock 0) takes rider 0
    assert s.status[0] == WITH_RIVAL
    assert Move("pickup", "0") not in g.moves(s)           # now our turn: nothing to pick up


def test_terminal_and_utility():
    g = scene_game()
    done = GameState(("hamra", "dora"), (20.0, 30.0), (DELIVERED, DELIVERED), (FARE, 2 * FARE), US)
    assert g.is_terminal(done)
    assert g.utility(done) == -FARE                        # zero-sum: ours minus theirs
    late = GameState(("hamra", "dora"), (45.0, 50.0), (WAITING, WAITING), (0.0, 0.0), US)
    assert g.is_terminal(late)                             # shift over for both cars


def test_seat_limit_in_the_game():
    riders = tuple(Rider(f"r{i}", "cola", "hamra") for i in range(6))
    g = ServeesGame(CONFIG, CITY, riders, "cola", "dora")
    s = GameState(("cola", "dora"), (0.0, 9.0), (WITH_US,) * 4 + (WAITING,) * 2, (0.0, 0.0), US)
    assert not any(m.kind == "pickup" for m in g.moves(s))  # 4 seats already full


def test_random_riders_are_reproducible_and_follow_the_demand():
    a, b = random_riders(CONFIG, 7, 6), random_riders(CONFIG, 7, 6)
    assert a == b                                          # same seed, same riders
    assert random_riders(CONFIG, 8, 6) != a
    for r in a:
        assert r.pickup != r.dropoff