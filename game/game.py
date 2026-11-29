"""Lens 2: two servees cars compete for the same riders, as a game.

The brief asks for four things (section 3, Lens 2):
  players        our car (MAX) and the rival car (MIN), who wants the opposite result
  turns          each car has its own clock; the car whose clock is behind moves next
                 (on a tie, the car that moves first in this game), so a long drive
                 really does let the other car make several moves
  terminal test  every rider delivered, or both clocks have reached the end of the shift
  utilities      our fares minus the rival's fares (zero-sum), paid only at drop-off
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from world.city import City
from world.config import Config, Rider

US, RIVAL = 0, 1                                   # the two players
WAITING, WITH_US, WITH_RIVAL, DELIVERED = 0, 1, 2, 3


@dataclass(frozen=True)
class GameState:
    """Everything that matters for the rest of the game."""
    stops: tuple[str, str]          # where each car is: (ours, rival's)
    clocks: tuple[float, float]     # minutes used by each car
    status: tuple[int, ...]         # per rider: WAITING, WITH_US, WITH_RIVAL or DELIVERED
    earned: tuple[float, float]     # fares collected so far (LBP)
    first: int                      # who moves when the clocks are equal


@dataclass(frozen=True)
class Move:
    """drive to a stop, pickup or dropoff a rider (by index), or wait."""
    kind: str
    target: str = ""

    def __str__(self) -> str:
        return f"{self.kind} {self.target}".strip()


class ServeesGame:
    """The rules of one game: the map, the riders, the clocks and the money."""

    def __init__(self, config: Config, city: City, riders: tuple[Rider, ...],
                 our_start: str, rival_start: str, first: int = US) -> None:
        self.city = city
        self.riders = riders
        self.settings = config.game
        self.seats = config.car.seats
        self.fare = config.economics.fare
        self.servicein_km = config.economics.servicein_km
        self.start = GameState((our_start, rival_start), (0.0, 0.0),
                               tuple(WAITING for _ in riders), (0.0, 0.0), first)

    # --- players and turns -------------------------------------------------------------
    def to_move(self, state: GameState) -> int:
        """The car whose clock is behind moves; on a tie, the game's first mover."""
        if state.clocks[US] != state.clocks[RIVAL]:
            return US if state.clocks[US] < state.clocks[RIVAL] else RIVAL
        return state.first

    def moves(self, state: GameState) -> list[Move]:
        """Legal moves of the car to move, in a fixed order: drop-offs, pick-ups, drives, wait."""
        p = self.to_move(state)
        here = state.stops[p]
        mine = WITH_US if p == US else WITH_RIVAL
        on_board = state.status.count(mine)
        moves = []
        for i, (r, st) in enumerate(zip(self.riders, state.status)):
            if st == mine and r.dropoff == here:
                moves.append(Move("dropoff", str(i)))
        for i, (r, st) in enumerate(zip(self.riders, state.status)):
            if st == WAITING and r.pickup == here and on_board < self.seats:
                moves.append(Move("pickup", str(i)))
        for nb in self.city.neighbours(here):
            moves.append(Move("drive", nb))
        moves.append(Move("wait"))
        return moves

    def result(self, state: GameState, move: Move) -> GameState:
        """The state after the car to move makes `move`."""
        p = self.to_move(state)
        stops, clocks = list(state.stops), list(state.clocks)
        status, earned = list(state.status), list(state.earned)
        if move.kind == "drive":
            clocks[p] += self.city.road(stops[p], move.target).min_normal
            stops[p] = move.target
        elif move.kind == "wait":
            clocks[p] += self.settings.wait_minutes
        elif move.kind == "pickup":
            clocks[p] += self.settings.stop_minutes
            status[int(move.target)] = WITH_US if p == US else WITH_RIVAL
        elif move.kind == "dropoff":
            i = int(move.target)
            clocks[p] += self.settings.stop_minutes
            status[i] = DELIVERED
            earned[p] += self.rider_fare(self.riders[i])          # paid only at drop-off
        else:
            raise ValueError(f"unknown move {move}")
        return GameState(tuple(stops), tuple(clocks), tuple(status), tuple(earned), state.first)

    # --- terminal test and utilities ----------------------------------------------------
    def is_terminal(self, state: GameState) -> bool:
        shift_over = min(state.clocks) >= self.settings.shift_minutes
        return shift_over or all(st == DELIVERED for st in state.status)

    def utility(self, state: GameState) -> float:
        """Our fares minus the rival's: what we maximise and the rival minimises."""
        return state.earned[US] - state.earned[RIVAL]

    def rider_fare(self, rider: Rider) -> float:
        """One fare, or two ("servicein") when the trip is longer than servicein_km."""
        km = self.city.distance(rider.pickup, rider.dropoff, "km")
        return self.fare * (2 if km > self.servicein_km else 1)


def random_riders(config: Config, seed: int, n: int) -> tuple[Rider, ...]:
    """Draw n riders from the demand data: busy stops (high lambda) produce more riders."""
    rng = random.Random(seed)
    stops = [d.at for d in config.demand]
    weights = [d.lambda_per_hour for d in config.demand]
    riders = []
    for k in range(n):
        pickup = rng.choices(stops, weights)[0]
        demand = next(d for d in config.demand if d.at == pickup)
        dropoff = rng.choices(list(demand.destinations), list(demand.destinations.values()))[0]
        riders.append(Rider(f"g{k + 1}", pickup, dropoff))
    return tuple(riders)