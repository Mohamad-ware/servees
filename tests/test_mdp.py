"""Tests for mdp/mdp.py: the shift MDP is a well-formed MDP with the modelled numbers."""
import math
from pathlib import Path

import numpy as np
import pytest

from mdp.mdp import ShiftMDP
from world.city import City
from world.config import load_config

CONFIG = load_config(Path(__file__).parent.parent / "config" / "morning.json")
CITY = City(CONFIG)
MDP = ShiftMDP(CONFIG, CITY)
FARE = CONFIG.economics.fare


def test_state_count_is_within_the_brief():
    # 1,820 loads (multisets of at most 4 destinations out of 12) x 12 stops
    assert len(MDP.loads) == 1820
    assert MDP.arrays.n_states == 21_840 <= 100_000


def test_probabilities_sum_to_one_for_every_action():
    arr = MDP.arrays
    totals = arr.prob.sum(axis=2)
    assert np.allclose(totals[arr.valid], 1.0)
    assert np.all(totals[~arr.valid] == 0)


def test_states_round_trip():
    s = MDP.state("cola", ("hamra", "dora"))
    assert MDP.describe(s) == ("cola", ("hamra", "dora"))


def test_riders_get_off_and_pay_at_their_destination():
    # Car at Verdun with one rider for Hamra, driving to Hamra: +1 fare - fuel on every outcome.
    s = MDP.state("verdun", ("hamra",))
    a = CITY.neighbours("verdun").index("hamra")
    fuel = CITY.road("verdun", "hamra").km * CONFIG.car.fuel_L_per_100km / 100 \
        * CONFIG.economics.fuel_price_per_L
    arr = MDP.arrays
    used = arr.prob[s, a] > 0
    assert np.allclose(arr.reward[s, a][used], FARE - fuel)
    for ns in arr.next_state[s, a][used]:
        stop, riders = MDP.describe(ns)
        assert stop == "hamra" and "hamra" not in riders


def test_jam_probability_and_discount():
    # Hamra -> Verdun: normal 4 min, jam 12 min, p_jam 0.45 in the morning.
    s, a = MDP.state("hamra"), CITY.neighbours("hamra").index("verdun")
    arr = MDP.arrays
    slow = np.isclose(arr.discount[s, a], 0.99 ** 12) & (arr.prob[s, a] > 0)
    assert arr.prob[s, a][slow].sum() == pytest.approx(0.45)


def test_waiting_costs_no_fuel_and_may_bring_a_rider():
    s = MDP.state("cola")
    arr = MDP.arrays
    used = arr.prob[s, MDP.WAIT] > 0
    assert np.all(arr.reward[s, MDP.WAIT][used] == 0)
    p_rider = 1 - math.exp(-4.8 * 5 / 60)                    # Cola: 4.8 riders per hour, 5 minutes
    nobody = arr.next_state[s, MDP.WAIT] == MDP.state("cola")
    assert arr.prob[s, MDP.WAIT][nobody & used].sum() == pytest.approx(1 - p_rider)


def test_a_full_car_takes_no_new_rider():
    full = MDP.state("cola", ("hamra",) * 4)
    arr = MDP.arrays
    used = arr.prob[full, MDP.WAIT] > 0
    assert list(arr.next_state[full, MDP.WAIT][used]) == [full]   # nobody can board