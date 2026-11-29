"""Lens 1: the deterministic servees problem, as the five search components.

A car with a few seats must deliver a known list of riders across the map.
Nothing is random here: every road takes its normal (no-jam) minutes.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from world.city import City
from world.config import Config, Rider

# The three things that can be true of a rider.
WAITING, ON_BOARD, DELIVERED = 0, 1, 2


@dataclass(frozen=True)
class State:
    """Where the car is and what has happened to each rider.

    frozen=True makes a State hashable, so it can go in the closed set.
    status[i] is WAITING, ON_BOARD or DELIVERED for rider i.
    """
    stop: str
    status: tuple[int, ...]


@dataclass(frozen=True)
class Action:
    """drive to a stop, pickup a rider, or dropoff a rider."""
    kind: str      # "drive", "pickup" or "dropoff"
    target: str    # a stop id for drive, a rider id otherwise

    def __str__(self) -> str:
        return f"{self.kind} {self.target}"


class RidesProblem:
    """The five components: initial state, actions, result, goal test, step cost."""

    def __init__(self, city: City, riders: tuple[Rider, ...], start: str, seats: int) -> None:
        self.city = city
        self.riders = riders
        self.start = start
        self.seats = seats

    # 1. Initial state: the car at its start stop, every rider waiting.
    def initial_state(self) -> State:
        return State(self.start, tuple(WAITING for _ in self.riders))

    # 2. Actions: what the car may do in a state, in a fixed order
    #    (drop-offs, then pick-ups, then drives in map order) so every run is the same.
    def actions(self, state: State) -> list[Action]:
        acts: list[Action] = []
        on_board = state.status.count(ON_BOARD)
        for r, st in zip(self.riders, state.status):
            if st == ON_BOARD and r.dropoff == state.stop:
                acts.append(Action("dropoff", r.id))
        for r, st in zip(self.riders, state.status):
            if st == WAITING and r.pickup == state.stop and on_board < self.seats:
                acts.append(Action("pickup", r.id))
        for nb in self.city.neighbours(state.stop):
            acts.append(Action("drive", nb))
        return acts

    # 3. Result (transition model): the state an action leads to. Deterministic.
    def result(self, state: State, action: Action) -> State:
        if action not in self.actions(state):
            raise ValueError(f"illegal action '{action}' in {state}")
        if action.kind == "drive":
            return State(action.target, state.status)
        i = self._rider_index(action.target)
        new_status = list(state.status)
        new_status[i] = ON_BOARD if action.kind == "pickup" else DELIVERED
        return State(state.stop, tuple(new_status))

    # 4. Goal test: every rider delivered.
    def is_goal(self, state: State) -> bool:
        return all(st == DELIVERED for st in state.status)

    # 5. Step cost: minutes without a jam for a drive; picking up and dropping off cost 0.
    def step_cost(self, state: State, action: Action) -> float:
        if action.kind == "drive":
            return float(self.city.road(state.stop, action.target).min_normal)
        return 0.0

    # Convenience for the search: every (action, next state, cost) from a state.
    def successors(self, state: State) -> list[tuple[Action, State, float]]:
        return [(a, self.result(state, a), self.step_cost(state, a)) for a in self.actions(state)]

    def _rider_index(self, rider_id: str) -> int:
        for i, r in enumerate(self.riders):
            if r.id == rider_id:
                return i
        raise KeyError(rider_id)


def make_problem(config: Config, city: City, instance: str) -> RidesProblem:
    """Factory: build the search problem of one named instance of a config."""
    if instance not in config.search_instances:
        raise KeyError(f"no search instance '{instance}'; have {list(config.search_instances)}")
    return RidesProblem(city, config.search_instances[instance], config.car.start, config.car.seats)


def count_reachable(problem: RidesProblem) -> int:
    """State space size: breadth-first search over every state reachable from the start."""
    start = problem.initial_state()
    seen = {start}
    queue = deque([start])
    while queue:
        state = queue.popleft()
        for _, nxt, _ in problem.successors(state):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return len(seen)
