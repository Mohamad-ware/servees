"""Tests for search/search.py. Written BEFORE the search code (brief section 9)."""
from pathlib import Path

import pytest

from search.exhaustive import exhaustive_optimum
from search.problem import count_reachable, make_problem
from search.search import astar, bfs, dfs, greedy, ucs
from world.city import City
from world.config import load_config

CONFIG = load_config(Path(__file__).parent.parent / "config" / "morning.json")
CITY = City(CONFIG)


def zero(state) -> float:
    """The trivial heuristic: always 0. A* with it behaves exactly like UCS."""
    return 0.0


def replay(problem, actions):
    """Apply a plan from the start; return (final state, total cost). Fails on an illegal action."""
    state, total = problem.initial_state(), 0.0
    for a in actions:
        total += problem.step_cost(state, a)
        state = problem.result(state, a)
    return state, total


# ---------------------------------------------------------------- the brief's required test
@pytest.mark.parametrize("instance", ["tiny", "demo"])
def test_ucs_and_astar_return_the_true_optimum(instance):
    p = make_problem(CONFIG, CITY, instance)
    truth, _ = exhaustive_optimum(p)
    assert ucs(p).cost == truth
    assert astar(p, zero).cost == truth


# ---------------------------------------------------------------- every algorithm finds a real plan
@pytest.mark.parametrize("algo", ["dfs", "bfs", "ucs", "greedy", "astar"])
def test_plan_is_legal_and_reaches_the_goal(algo):
    p = make_problem(CONFIG, CITY, "tiny")
    runs = {"dfs": lambda: dfs(p), "bfs": lambda: bfs(p), "ucs": lambda: ucs(p),
            "greedy": lambda: greedy(p, zero), "astar": lambda: astar(p, zero)}
    result = runs[algo]()
    final, total = replay(p, result.actions)
    assert p.is_goal(final)
    assert total == result.cost


def test_ucs_is_never_beaten():
    p = make_problem(CONFIG, CITY, "tiny")
    best = ucs(p).cost
    for result in (dfs(p), bfs(p)):
        assert result.cost >= best


# ---------------------------------------------------------------- the brief's two rules
class ToyProblem:
    """S -> G costs 10; S -> A -> G costs 1 + 1. G is generated first by the expensive edge."""

    edges = {"S": [("G", 10.0), ("A", 1.0)], "A": [("G", 1.0), ("S", 1.0)], "G": []}

    def initial_state(self):
        return "S"

    def is_goal(self, state):
        return state == "G"

    def successors(self, state):
        return [(f"go {nxt}", nxt, cost) for nxt, cost in self.edges[state]]


def test_goal_test_on_removal():
    # A goal test on GENERATION would stop at the first G it sees (cost 10).
    assert ucs(ToyProblem()).cost == 2


def test_closed_set_expands_each_state_once():
    # The toy graph has a cycle S <-> A; with a closed set nothing is expanded twice.
    assert ucs(ToyProblem()).expanded <= 2
    p = make_problem(CONFIG, CITY, "tiny")
    assert ucs(p).expanded <= count_reachable(p)


def test_runs_are_reproducible():
    p = make_problem(CONFIG, CITY, "demo")
    first, second = dfs(p), dfs(p)
    assert first.actions == second.actions
    assert first.expanded == second.expanded