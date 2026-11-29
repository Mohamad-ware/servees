"""Alpha-beta pruning, written by us: the same value as minimax, fewer nodes.

alpha = the best value MAX can already guarantee on the path to the root,
beta  = the best value MIN can already guarantee. When alpha >= beta, the
remaining children cannot change the decision above, so they are skipped.

With ordering=True, children are tried best-first according to the evaluation
function, so good moves raise alpha (or lower beta) early and more is pruned.
"""
from __future__ import annotations

import math

from game.evaluation import evaluate
from game.game import US, GameState, Move, ServeesGame
from game.minimax import Decision, Evaluator


def ordered_moves(game: ServeesGame, state: GameState, evaluator: Evaluator,
                  ordering: bool) -> list[Move]:
    """The moves of `state`, best-looking first for the mover when ordering is on."""
    moves = game.moves(state)
    if not ordering:
        return moves
    maximising = game.to_move(state) == US
    # sorted() is stable: equal scores keep the game's fixed order, so runs stay reproducible
    return sorted(moves, key=lambda m: evaluator(game, game.result(state, m)), reverse=maximising)


def alphabeta(game: ServeesGame, state: GameState, depth: int,
              evaluator: Evaluator = evaluate, ordering: bool = False) -> Decision:
    """Minimax value and best move of `state`, with alpha-beta pruning."""
    nodes = 0

    def value(s: GameState, d: int, alpha: float, beta: float) -> float:
        nonlocal nodes
        nodes += 1
        if game.is_terminal(s):
            return game.utility(s)
        if d == 0:
            return evaluator(game, s)
        if game.to_move(s) == US:                      # MAX node
            best = -math.inf
            for m in ordered_moves(game, s, evaluator, ordering):
                best = max(best, value(game.result(s, m), d - 1, alpha, beta))
                alpha = max(alpha, best)
                if alpha >= beta:                      # MIN above will never allow this: prune
                    break
            return best
        best = math.inf                                # MIN node
        for m in ordered_moves(game, s, evaluator, ordering):
            best = min(best, value(game.result(s, m), d - 1, alpha, beta))
            beta = min(beta, best)
            if alpha >= beta:                          # MAX above will never allow this: prune
                break
        return best

    nodes += 1
    maximising = game.to_move(state) == US
    alpha, beta = -math.inf, math.inf
    best_value, best_move = (-math.inf if maximising else math.inf), None
    for m in ordered_moves(game, state, evaluator, ordering):
        v = value(game.result(state, m), depth - 1, alpha, beta)
        if maximising and v > best_value:
            best_value, best_move = v, m
            alpha = max(alpha, v)
        elif not maximising and v < best_value:
            best_value, best_move = v, m
            beta = min(beta, v)
    return Decision(best_value, best_move, nodes)