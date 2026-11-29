"""Heuristics for the servees search, each obtained by RELAXING the problem.

A heuristic h(state) estimates the minutes still needed to deliver everyone.
Admissible = never more than the true remaining cost h*(state).
Each one is built from shortest distances d(a, b) (Floyd-Warshall, world/city.py).

  h_solo : relax "every rider must be served"  -> serve only the hardest rider.
    h_mst  : relax "visit the stops in a valid order along one route"
           -> drive to the nearest stop still to visit, then connect all of
              them with a minimum spanning tree.
  h_max  : the larger of the two; the max of admissible heuristics is admissible.
  h_sum  : add up every rider's solo cost. NOT admissible: shared driving is
           counted once per rider (counterexample in the tests and the report).
"""
from __future__ import annotations

from typing import Callable

from search.problem import DELIVERED, ON_BOARD, WAITING, RidesProblem, State

Heuristic = Callable[[State], float]


def _solo_costs(problem: RidesProblem, state: State) -> list[float]:
    """For each rider not yet delivered: minutes to serve that rider ALONE from here."""
    d = problem.city.distance
    costs = []
    for r, st in zip(problem.riders, state.status):
        if st == WAITING:                                 # go get them, then take them home
            costs.append(d(state.stop, r.pickup) + d(r.pickup, r.dropoff))
        elif st == ON_BOARD:                              # just take them home
            costs.append(d(state.stop, r.dropoff))
    return costs


def h_solo(problem: RidesProblem) -> Heuristic:
    """Relaxation: only the hardest remaining rider exists."""
    def h(state: State) -> float:
        return max(_solo_costs(problem, state), default=0.0)
    return h


def h_sum(problem: RidesProblem) -> Heuristic:
    """Every rider served one after the other, from here. Inadmissible (counts shared legs twice)."""
    def h(state: State) -> float:
        return sum(_solo_costs(problem, state))
    return h


def h_mst(problem: RidesProblem) -> Heuristic:
    """Relaxation: forget the pickup-before-drop-off order; just reach every remaining stop.

    Any real route first drives from the car to one remaining stop (at least the
    distance to the NEAREST one), then passes through all the others, and a path
    through them is a tree over them (at least the minimum spanning tree).
    """
    d = problem.city.distance

    def h(state: State) -> float:
        # The stops the car must still reach (not the car's own stop).
        points = set()
        for r, st in zip(problem.riders, state.status):
            if st == WAITING:
                points.add(r.pickup)
                points.add(r.dropoff)
            elif st == ON_BOARD:
                points.add(r.dropoff)
        if not points:
            return 0.0
        to_nearest = min(d(state.stop, p) for p in points)
        return to_nearest + _mst_weight(sorted(points), d)
    return h


def _mst_weight(points: list[str], d: Callable[[str, str], float]) -> float:
    """Prim's algorithm on the complete graph of `points`, edge weight = shortest distance."""
    if len(points) <= 1:
        return 0.0
    in_tree = {points[0]}
    # cheapest[p] = cheapest edge from the tree to point p (not yet in the tree)
    cheapest = {p: d(points[0], p) for p in points[1:]}
    total = 0.0
    while cheapest:
        nxt = min(cheapest, key=lambda p: (cheapest[p], p))   # closest point; ties by name
        total += cheapest.pop(nxt)
        in_tree.add(nxt)
        for p in cheapest:                                     # the tree grew: update edges
            cheapest[p] = min(cheapest[p], d(nxt, p))
    return total


def h_max(problem: RidesProblem) -> Heuristic:
    """The larger of h_solo and h_mst: still admissible, and at least as informed as each."""
    solo, mst = h_solo(problem), h_mst(problem)

    def h(state: State) -> float:
        return max(solo(state), mst(state))
    return h


def h_zero(problem: RidesProblem) -> Heuristic:
    """No information at all: A* with it is UCS."""
    return lambda state: 0.0


# Name -> factory. The demo flags and the experiments pick heuristics by these names.
HEURISTICS: dict[str, Callable[[RidesProblem], Heuristic]] = {
    "zero": h_zero,
    "solo": h_solo,
    "mst": h_mst,
    "max": h_max,
    "sum": h_sum,
}