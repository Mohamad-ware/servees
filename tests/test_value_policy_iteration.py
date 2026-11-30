"""Value iteration and policy iteration: checked by hand, and against each other (required test)."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mdp.mdp import ShiftMDP, TabularMDP
from mdp.policy_iteration import evaluate_policy, policy_iteration
from mdp.value_iteration import value_iteration
from world.city import City
from world.config import load_config

CONFIG = load_config(Path(__file__).parent.parent / "config" / "morning.json")
CITY = City(CONFIG)
TOL = CONFIG.mdp.tolerance


def tiny_mdp() -> TabularMDP:
    """By hand. State 0: 'stay' pays 1 and loops (discount 0.9); 'go' pays 0 and moves to state 1.
    State 1: 'stay' pays 2 and loops (discount 0.9). Values: V(1) = 2/(1-0.9) = 20,
    V(0) = max(1/(1-0.9), 0 + 0.9 * 20) = max(10, 18) = 18, so in state 0 the best action is 'go'."""
    S, A, K = 2, 2, 1
    nxt = np.array([[[0], [1]], [[1], [1]]])
    prob = np.array([[[1.0], [1.0]], [[1.0], [0.0]]])
    reward = np.array([[[1.0], [0.0]], [[2.0], [0.0]]])
    disc = np.full((S, A, K), 0.9)
    valid = np.array([[True, True], [True, False]])
    return TabularMDP(nxt, prob, reward, disc, valid, np.zeros(S, dtype=bool))


def test_value_iteration_by_hand():
    sol = value_iteration(tiny_mdp(), 1e-9)
    assert sol.values == pytest.approx([18, 20], abs=1e-6)
    assert list(sol.policy) == [1, 0]                      # 'go' in state 0


def test_policy_iteration_by_hand():
    sol = policy_iteration(tiny_mdp(), 1e-9)
    assert sol.values == pytest.approx([18, 20], abs=1e-6)
    assert list(sol.policy) == [1, 0]


def test_policy_evaluation_by_hand():
    # Always 'stay': V(0) = 1/(1-0.9) = 10, V(1) = 20.
    v = evaluate_policy(tiny_mdp(), np.array([0, 0]), 1e-10)
    assert v == pytest.approx([10, 20], abs=1e-6)


def test_convergence_history_shrinks():
    sol = value_iteration(tiny_mdp(), 1e-9)
    assert sol.history[-1] < 1e-9
    assert sol.history[-1] < sol.history[0]


# ---------------------------------------------------------------- the brief's required test
def small_shift() -> ShiftMDP:
    """The shift MDP with 2 seats: 91 loads x 12 stops = 1,092 states (fast for a test)."""
    two_seats = replace(CONFIG, car=replace(CONFIG.car, seats=2))
    return ShiftMDP(two_seats, CITY)


def test_value_and_policy_iteration_agree():
    mdp = small_shift().arrays
    vi, pi = value_iteration(mdp, TOL), policy_iteration(mdp, TOL)
    assert np.abs(vi.values - pi.values).max() < 1.0       # values in LBP (fares are 250,000)
    assert np.array_equal(vi.policy, pi.policy)


def test_values_are_sensible():
    model = small_shift()
    sol = value_iteration(model.arrays, TOL)
    empty_at_cola = sol.values[model.state("cola")]
    two_riders_at_cola = sol.values[model.state("cola", ("hamra", "dora"))]
    assert empty_at_cola > 0                               # a shift is worth something
    assert two_riders_at_cola > empty_at_cola              # riders on board are fares to come


def test_value_and_policy_iteration_agree_on_the_full_shift():
    # The real 21,840-state MDP from the config (about 10 seconds).
    mdp = ShiftMDP(CONFIG, CITY).arrays
    vi, pi = value_iteration(mdp, TOL), policy_iteration(mdp, TOL)
    assert np.abs(vi.values - pi.values).max() < 1.0
    assert np.array_equal(vi.policy, pi.policy)