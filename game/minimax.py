"""Depth-limited minimax, written by us.

US is MAX and the rival is MIN. Turns follow the game's clocks, so the
player to move is asked from the game at every node (not assumed to alternate).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

from game.evaluation import evaluate
from game.game import US, GameState, Move, ServeesGame

Evaluator = Callable[[ServeesGame, GameState], float]


@dataclass
class Decision:
    """What a game search returns: the value it computed, the move to play, the nodes it visited."""
    value: float
    move: Optional[Move]
    nodes: int


def minimax(game: ServeesGame, state: GameState, depth: int,
            evaluator: Evaluator = evaluate) -> Decision:
    """The minimax value of `state`, looking `depth` moves ahead, and the best move for the mover."""
    nodes = 0

    def value(s: GameState, d: int) -> float:
        nonlocal nodes
        nodes += 1
        if game.is_terminal(s):
            return game.utility(s)
        if d == 0:
            return evaluator(game, s)                  # depth limit: estimate instead of search
        children = [value(game.result(s, m), d - 1) for m in game.moves(s)]
        return max(children) if game.to_move(s) == US else min(children)

    nodes += 1                                         # the root itself
    maximising = game.to_move(state) == US
    best_value, best_move = (-math.inf if maximising else math.inf), None
    for m in game.moves(state):
        v = value(game.result(state, m), depth - 1)
        if (maximising and v > best_value) or (not maximising and v < best_value):
            best_value, best_move = v, m
    return Decision(best_value, best_move, nodes)