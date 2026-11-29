"""The four players of the 2 x 2 experiment, and a loop that plays one whole game.

Our drivers (what WE assume about the rival):
  minimax     assumes the rival plays to beat us      (alpha-beta: same value, faster)
  expectimax  assumes the rival moves at random
The rivals (what the rival REALLY does):
  optimal     plays to beat us: alpha-beta from its own side (it minimises our utility)
  random      picks one of its legal moves uniformly at random (seeded)
Strategy pattern: an agent is any function (game, state) -> move.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from game.alphabeta import alphabeta
from game.expectimax import expectimax
from game.game import RIVAL, US, GameState, Move, ServeesGame

Agent = Callable[[ServeesGame, GameState], Move]


@dataclass
class Counter:
    """Counts the search nodes an agent visits over a whole game."""
    nodes: int = 0


def minimax_driver(depth: int, counter: Counter) -> Agent:
    def act(game: ServeesGame, state: GameState) -> Move:
        d = alphabeta(game, state, depth, ordering=True)
        counter.nodes += d.nodes
        return d.move
    return act


def expectimax_driver(depth: int, counter: Counter) -> Agent:
    def act(game: ServeesGame, state: GameState) -> Move:
        d = expectimax(game, state, depth)
        counter.nodes += d.nodes
        return d.move
    return act


def optimal_rival(depth: int) -> Agent:
    def act(game: ServeesGame, state: GameState) -> Move:
        return alphabeta(game, state, depth, ordering=True).move   # at a rival node: minimises
    return act


def random_rival(seed: int) -> Agent:
    rng = random.Random(seed)                          # its own generator: reproducible
    def act(game: ServeesGame, state: GameState) -> Move:
        return rng.choice(game.moves(state))
    return act


@dataclass
class GameRecord:
    """What happened in one game."""
    utility: float                                     # our fares minus the rival's (LBP)
    earned: tuple[float, float]
    log: list[tuple[int, float, str]] = field(default_factory=list)   # (player, clock, move)
    final: GameState | None = None


def play_game(game: ServeesGame, driver: Agent, rival: Agent) -> GameRecord:
    """Play from the start to the end: whoever is to move asks its agent for a move."""
    state = game.start
    log = []
    while not game.is_terminal(state):
        player = game.to_move(state)
        move = (driver if player == US else rival)(game, state)
        log.append((player, state.clocks[player], str(move)))
        state = game.result(state, move)
    return GameRecord(game.utility(state), state.earned, log, state)


DRIVERS = {"minimax": minimax_driver, "expectimax": expectimax_driver}
RIVALS = ("optimal", "random")


def make_rival(kind: str, depth: int, seed: int) -> Agent:
    if kind == "optimal":
        return optimal_rival(depth)
    if kind == "random":
        return random_rival(seed)
    raise ValueError(f"unknown rival '{kind}', use one of {RIVALS}")