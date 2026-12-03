"""Lens 4: the hidden environment, Q-learning, and the counted model."""
import math

import numpy as np
import pytest

import services
from rl.env import ShiftEnv
from rl.model_based import Experience, estimate_config, estimate_lambda
from rl.qlearning import train_q

CONFIG, CITY = services.load_world("config/morning.json")


@pytest.fixture(scope="module")
def solved():
    """One solve of the morning shift, shared by the tests in this file."""
    return services.solve_mdp(CONFIG, CITY)


def test_reset_and_step_are_reproducible(solved):
    model, _ = solved
    env = ShiftEnv(model, CONFIG.shift.length_minutes, seed=0)
    first = [env.step(int(env.legal()[0]))[0] for _ in range(5)]
    env.reset(seed=0)
    second = [env.step(int(env.legal()[0]))[0] for _ in range(5)]
    assert first == second


def test_seat_limit_holds_and_a_pickup_alone_pays_nothing(solved):
    model, _ = solved
    env = ShiftEnv(model, CONFIG.shift.length_minutes, seed=1)
    env.reset()
    for _ in range(40):
        legal = env.legal()
        action = int(legal[int(env.rng.integers(len(legal)))])
        _, reward, over, info = env.step(action)
        assert len(info["load_after"]) <= model.seats
        if info["hailed"] is not None and info["load_before"] == info["load_after"]:
            pytest.fail("a hail has to change the load")
        # Fuel is the only cost of a drive that drops nobody off, so the reward is <= 0.
        dropped = sum(1 for dest in info["load_before"] if dest == info["arrived"])
        if dropped == 0:
            assert reward <= 0
        if over:
            env.reset()


def test_q_learning_changes_a_visited_state(solved):
    model, _ = solved
    before = train_q(model, 30, episodes=1, alpha=1.0, epsilon=0.0, seed=2, checkpoints=[1])
    # alpha 1 with one visit replaces Q with the target, so some visited state is no longer 0.
    assert before["visits"].sum() > 0
    assert np.any(before["q"] != 0)


def test_two_seeds_of_q_learning_differ_and_one_seed_repeats(solved):
    model, _ = solved
    a = train_q(model, 40, 3, 0.2, 0.4, seed=4, checkpoints=[3])["q"]
    b = train_q(model, 40, 3, 0.2, 0.4, seed=4, checkpoints=[3])["q"]
    c = train_q(model, 40, 3, 0.2, 0.4, seed=5, checkpoints=[3])["q"]
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_lambda_grid_recovers_a_known_rate():
    # 6-minute visits, lambda 6 per hour -> p(hail) = 1 - exp(-0.6) ≈ 0.45.
    # A long sample should land near 6, not on the 0 prior.
    rng = np.random.default_rng(0)
    p = 1 - math.exp(-6 * 6 / 60)
    obs = [(6.0, int(rng.random() < p)) for _ in range(800)]
    assert abs(estimate_lambda(obs) - 6.0) <= 1.0


def test_counted_jam_rate_is_not_copied_from_the_config():
    experience = Experience()
    road = CONFIG.roads[0]
    experience.drives[frozenset((road.a, road.b))] = [1, 9]     # jammed 9 times out of 10
    learned = estimate_config(CONFIG, experience)
    found = next(r for r in learned.roads if {r.a, r.b} == {road.a, road.b})
    assert found.p_jam == pytest.approx(10 / 12)                # (9 + 1) / (10 + 2)
    assert found.p_jam != pytest.approx(road.p_jam)
    untouched = next(r for r in learned.roads if {r.a, r.b} != {road.a, road.b})
    assert untouched.p_jam == pytest.approx(0.5)                # never driven: the prior, not the file


def test_train_agent_reports_the_gap(solved):
    result = services.train_agent(
        CONFIG, CITY, episodes=2, mb_episodes=2, seeds=1,
        q_checkpoints=[2], mb_checkpoints=[2], sweep=False, exact=False,
        rollouts=1, rollout_minutes=40, prepared=solved,
    )
    assert result["n_states"] == 21840
    assert result["gap_q"] == result["optimal_return"] - result["mean_q"]
    assert result["gap_mb"] == result["optimal_return"] - result["mean_mb"]
    assert 0.0 <= result["agreement_mb"] <= 1.0
    assert result["q_action"] and result["mb_action"]
