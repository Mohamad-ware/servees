"""Tests for Lens 3's link to Lens 1, the MDP services and the demo flags."""
from pathlib import Path

import numpy as np
import pytest

import demo
import services
from mdp.task import DeliveryTaskMDP, lens1_plan
from mdp.value_iteration import value_iteration
from search.problem import make_problem

CONFIG, CITY = services.load_world(Path(__file__).parent.parent / "config" / "morning.json")


def task(instance: str = "tiny", jam_scale: float = 1.0) -> DeliveryTaskMDP:
    return DeliveryTaskMDP(make_problem(CONFIG, CITY, instance), jam_scale)


def test_task_mdp_is_well_formed():
    t = task()
    assert t.arrays.n_states == 324                         # the same states as Lens 1's tiny
    totals = t.arrays.prob.sum(axis=2)
    assert np.allclose(totals[t.arrays.valid], 1.0)


def test_without_jams_the_mdp_agrees_with_lens1():
    # Jam probability x0: the world is deterministic again, so the expected minutes = A*'s 40.
    t = task(jam_scale=0.0)
    sol = value_iteration(t.arrays, CONFIG.mdp.tolerance)
    assert -sol.values[t.index[t.problem.initial_state()]] == pytest.approx(40)


def test_plan_costs_its_promise_when_there_are_no_jams():
    t = task(jam_scale=0.0)
    plan, planned = lens1_plan(t.problem)
    assert t.run_plan(plan, seed=0) == planned == 40


def test_jams_make_the_plan_slower_than_promised():
    t = task()
    plan, planned = lens1_plan(t.problem)
    average = sum(t.run_plan(plan, s) for s in range(50)) / 50
    assert average > planned


def test_policy_is_never_worse_on_average():
    r = services.compare_plan_and_policy(CONFIG, CITY, "tiny", runs=200)
    assert sum(r["policy"]) <= sum(r["open_loop"])
    assert r["expected_policy_minutes"] > r["planned_minutes"]   # jams cost time


def test_fuel_price_makes_the_empty_car_wait_more():
    # Plan's live-demo prediction: dearer fuel -> drive empty less, wait more.
    cheap_model, cheap = services.solve_mdp(CONFIG, CITY, fuel_scale=1.0)
    dear_model, dear = services.solve_mdp(CONFIG, CITY, fuel_scale=10.0)
    waits = lambda model, sol: sum(t == s for s, t in services.policy_moves(model, sol).items())
    assert waits(dear_model, dear) > waits(cheap_model, cheap)
    start = cheap_model.state(CONFIG.car.start)
    assert dear.values[start] < cheap.values[start]              # every state is worth less


def test_demo_solves_the_mdp_and_compares(capsys):
    demo.main(["--mdp", "--compare", "tiny", "--runs", "20", "--no-show"])
    out = capsys.readouterr().out
    assert "Shift MDP: 21,840 states" in out
    assert "Lens 1 plan for 'tiny' promises 40 min" in out