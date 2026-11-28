"""Admissibility and consistency, checked by our code (brief section 3, Lens 1).

  exact_h_star : the TRUE remaining cost h*(s) of every reachable state, found by
                 running uniform-cost search BACKWARDS from all goal states at once.
  admissible   : h(s) <= h*(s) for every reachable state s.
  consistent   : h(s) <= cost(s, s') + h(s') for every edge s -> s'.
Each check returns its violations, so a failing heuristic comes with a
printed counterexample instead of a bare "False".
"""
from __future__ import annotations

import heapq
import itertools
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

from search.problem import RidesProblem, State

TOLERANCE = 1e-9          # minutes are floats: ignore rounding noise


@dataclass
class Violation:
    """One counterexample: where the heuristic breaks the rule, and by how much."""
    state: State
    h: float               # the heuristic's value at `state`
    bound: float           # what it must not exceed (h* or cost + h(next))
    detail: str

    def __str__(self) -> str:
        return f"{self.detail}: h = {self.h:g} > {self.bound:g} at {self.state}"


def reachable_graph(problem: RidesProblem) -> dict[State, list[tuple[Any, State, float]]]:
    """Every reachable state with its outgoing edges (action, next state, cost)."""
    start = problem.initial_state()
    graph = {start: problem.successors(start)}
    queue = deque([start])
    while queue:
        state = queue.popleft()
        for _, nxt, _ in graph[state]:
            if nxt not in graph:
                graph[nxt] = problem.successors(nxt)
                queue.append(nxt)
    return graph


def exact_h_star(problem: RidesProblem) -> dict[State, float]:
    """True remaining cost of every reachable state: UCS backwards from every goal state."""
    graph = reachable_graph(problem)
    incoming: dict[State, list[tuple[State, float]]] = {s: [] for s in graph}
    for state, edges in graph.items():                 # reverse every edge
        for _, nxt, cost in edges:
            incoming[nxt].append((state, cost))
    h_star = {s: 0.0 for s in graph if problem.is_goal(s)}
    counter = itertools.count()                        # tie-breaker for the heap
    heap = [(0.0, next(counter), s) for s in h_star]
    done: set[State] = set()
    while heap:
        dist, _, state = heapq.heappop(heap)
        if state in done:
            continue
        done.add(state)
        for prev, cost in incoming[state]:
            if dist + cost < h_star.get(prev, float("inf")):
                h_star[prev] = dist + cost
                heapq.heappush(heap, (dist + cost, next(counter), prev))
    return h_star


def check_admissible(problem: RidesProblem, h: Callable[[State], float],
                     h_star: dict[State, float]) -> list[Violation]:
    """Every reachable state where h overestimates the true remaining cost."""
    bad = []
    for state, true_cost in h_star.items():
        if h(state) > true_cost + TOLERANCE:
            bad.append(Violation(state, h(state), true_cost, "overestimates h*"))
    return bad


def check_consistent(problem: RidesProblem, h: Callable[[State], float]) -> list[Violation]:
    """Every edge s -> s' where h(s) > cost(s, s') + h(s')."""
    bad = []
    for state, edges in reachable_graph(problem).items():
        for action, nxt, cost in edges:
            if h(state) > cost + h(nxt) + TOLERANCE:
                bad.append(Violation(state, h(state), cost + h(nxt),
                                     f"drops too fast on '{action}' (cost {cost:g})"))
    return bad


def report(problem: RidesProblem, heuristics: dict[str, Callable[[RidesProblem], Callable]]) -> str:
    """One line per heuristic, with the first counterexample of each failed check."""
    h_star = exact_h_star(problem)
    lines = []
    for name, factory in heuristics.items():
        h = factory(problem)
        adm, con = check_admissible(problem, h, h_star), check_consistent(problem, h)
        lines.append(f"{name:5s} admissible: {'yes' if not adm else 'NO'}   "
                     f"consistent: {'yes' if not con else 'NO'}")
        if adm:
            lines.append(f"      counterexample: {adm[0]}")
        if con:
            lines.append(f"      counterexample: {con[0]}")
    return "\n".join(lines)