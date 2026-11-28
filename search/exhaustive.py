from  __future__ import annotations

from search.problem import RidesProblem
from tests.test_problem import problem 

MAX_RIDERS = 5   # the maximum number of riders in any search instance

def exhaustive_optimum(problem: RidesProblem) -> tuple[float, list[str]]:
    """ Return optimal cost, best event order by trying every event order"""

    riders =problem.riders
    if len(riders) > MAX_RIDERS:
          raise ValueError(f"{len(riders)} riders is too many for brute force (max {MAX_RIDERS})")

    best_cost = float("inf")
    best_order: list[str] = []

    def extend(stop: str, cost: float, waiting: set[int], on_board: set[int], order: list[str]) -> None:
        """ Depth first over every valid next event; keep the cheapest complete order"""
        nonlocal best_cost, best_order
        if cost>= best_cost: # a;ready worse than a known plan, we stop
             return 
        if not waiting and not on_board:  # all riders delivered, a complete plan 
            best_cost = cost
            best_order = list(order)
            return
        for i in sorted (on_board):
            target = riders[i].dropoff
            leg = problem.city.distance(stop, target, "min_normal")
            extend(target, cost + leg, waiting, on_board - {i}, order + [f"dropoff {riders[i].id}"])
        if len(on_board) < problem.seats:        # next event: pick up a waiting rider
            for i in sorted(waiting):
                target = riders[i].pickup
                leg = problem.city.distance(stop, target, "min_normal")
                extend(target, cost + leg, waiting - {i}, on_board | {i}, order + [f"pickup {riders[i].id}"])

    extend(problem.start, 0.0, set(range(len(riders))), set(), [])
    return best_cost, best_order