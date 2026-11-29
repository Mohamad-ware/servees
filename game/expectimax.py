"""Expectimax, written by us: our car maximises, the rival is modelled as RANDOM.

At a rival node the value is the AVERAGE over its moves (each equally likely),
not the minimum: expectimax plans for a rival who does not try to hurt us.
"""
from __future__ import annotations

import math

from game.evaluation import evaluate
from game.game import US, GameState, ServeesGame
from game.minimax import Decision, Evaluator


def expectimax(game: ServeesGame, state: GameState, depth: int,
               evaluator: Evaluator = evaluate) -> Decision:
    """Expected value of `state` against a uniformly random rival, and our best move."""
    nodes = 0

    def value(s: GameState, d: int) -> float:
        nonlocal nodes
        nodes += 1
        if game.is_terminal(s):
            return game.utility(s)
        if d == 0:
            return evaluator(game, s)
        children = [value(game.result(s, m), d - 1) for m in game.moves(s)]
        if game.to_move(s) == US:
            return max(children)                       # MAX: our best move
        return sum(children) / len(children)           # CHANCE: the rival's average

    nodes += 1
    moves = game.moves(state)
    if game.to_move(state) != US:                      # asked at a rival node: just its average
        values = [value(game.result(state, m), depth - 1) for m in moves]
        return Decision(sum(values) / len(values), None, nodes)
    best_value, best_move = -math.inf, None
    for m in moves:
        v = value(game.result(state, m), depth - 1)
        if v > best_value:
            best_value, best_move = v, m
    return Decision(best_value, best_move, nodes)