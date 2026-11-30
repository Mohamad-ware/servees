"""The Lens 1 delivery task in the stochastic world (brief: "your Lens 1 plan executed
in the stochastic world and compared with the MDP policy").

Same riders, same states and actions as search/problem.py, but every drive now takes
its normal minutes OR its jam minutes (probability p_jam). As an MDP:
  S  the reachable states of the search problem       (2,904 for demo, 25,056 for large)
  A  its actions: drive, pick up, drop off
  T  a drive ends at the same next state, after normal or jam minutes
  R  minus the minutes spent (pick-up and drop-off cost 0, as in Lens 1)
  gamma = 1: every minute counts the same until everyone is delivered (terminal states)
Value iteration still converges without discounting here, because every sensible policy
reaches the goal (a "stochastic shortest path" problem): values are minus the expected
minutes, which are finite.

Then both drivers are simulated on the same random jams:
  open-loop plan  the fixed A* plan from Lens 1 (computed with normal minutes)
  MDP policy      chooses each action from the state it is really in
"""
from __future__ import annotations

import random

import numpy as np

from mdp.mdp import TabularMDP
from search.checks import reachable_graph
from search.heuristics import h_max
from search.problem import RidesProblem, State
from search.search import astar


class DeliveryTaskMDP:
    """The search problem of one instance, with random jams, as a TabularMDP."""

    def __init__(self, problem: RidesProblem, jam_scale: float = 1.0) -> None:
        self.problem, self.city, self.jam_scale = problem, problem.city, jam_scale
        self.graph = reachable_graph(problem)                    # state -> [(action, next, cost)]
        self.states = list(self.graph)
        self.index = {s: i for i, s in enumerate(self.states)}
        self.arrays = self._build()

    def _p_jam(self, a: str, b: str) -> float:
        return min(1.0, self.city.road(a, b).p_jam * self.jam_scale)

    def _build(self) -> TabularMDP:
        S = len(self.states)
        A = max(len(edges) for edges in self.graph.values())
        K = 2                                                    # normal or jammed
        nxt = np.zeros((S, A, K), dtype=np.int64)
        prob, reward = np.zeros((S, A, K)), np.zeros((S, A, K))
        valid = np.zeros((S, A), dtype=bool)
        for state, edges in self.graph.items():
            i = self.index[state]
            for a, (action, after, _) in enumerate(edges):
                valid[i, a] = True
                j = self.index[after]
                if action.kind == "drive":
                    road = self.city.road(state.stop, action.target)
                    p = self._p_jam(state.stop, action.target)
                    nxt[i, a] = [j, j]
                    prob[i, a] = [1 - p, p]
                    reward[i, a] = [-road.min_normal, -road.min_jam]
                else:                                            # pick-up / drop-off: no time
                    nxt[i, a, 0], prob[i, a, 0] = j, 1.0
        terminal = np.array([self.problem.is_goal(s) for s in self.states])
        return TabularMDP(nxt, prob, reward, np.ones((S, A, K)), valid, terminal)

    # --- simulation -------------------------------------------------------------------
    def drive_minutes(self, state: State, action, rng: random.Random) -> float:
        """Minutes one action really takes, with a random jam on drives."""
        if action.kind != "drive":
            return 0.0
        road = self.city.road(state.stop, action.target)
        jammed = rng.random() < self._p_jam(state.stop, action.target)
        return road.min_jam if jammed else road.min_normal

    def run_plan(self, plan: list, seed: int) -> float:
        """Follow a fixed list of actions (open loop); return the minutes it really took."""
        rng, state, minutes = random.Random(seed), self.problem.initial_state(), 0.0
        for action in plan:
            minutes += self.drive_minutes(state, action, rng)
            state = self.problem.result(state, action)
        return minutes

    def run_policy(self, policy: np.ndarray, seed: int) -> float:
        """Choose every action from the current state with the MDP policy; return the minutes."""
        rng, state, minutes = random.Random(seed), self.problem.initial_state(), 0.0
        while not self.problem.is_goal(state):
            action, after, _ = self.graph[state][policy[self.index[state]]]
            minutes += self.drive_minutes(state, action, rng)
            state = after
        return minutes


def lens1_plan(problem: RidesProblem) -> tuple[list, float]:
    """The Lens 1 plan: A* with h_max on normal minutes. Returns (actions, planned minutes)."""
    result = astar(problem, h_max(problem))
    return result.actions, result.cost