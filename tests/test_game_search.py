"""Tests for minimax, alpha-beta, expectimax and the evaluation function."""
from pathlib import Path

import pytest

from game.alphabeta import alphabeta
from game.evaluation import evaluate
from game.expectimax import expectimax
from game.game import RIVAL, US, WAITING, GameState, ServeesGame, random_riders
from game.minimax import minimax
from world.city import City
from world.config import load_config

CONFIG = load_config(Path(__file__).parent.parent / "config" / "morning.json")
CITY = City(CONFIG)


def random_game(seed: int) -> ServeesGame:
    riders = random_riders(CONFIG, seed, CONFIG.game.riders_per_game)
    return ServeesGame(CONFIG, CITY, riders, CONFIG.car.start, CONFIG.game.rival_start, seed % 2)


# ---------------------------------------------------------------- a textbook tree, by hand
class ToyGame:
    """MAX picks a branch, MIN picks a leaf. Leaves: [3, 12, 8], [2, 4, 6], [14, 5, 2]."""
    leaves = [[3, 12, 8], [2, 4, 6], [14, 5, 2]]

    def to_move(self, s):
        return US if len(s) == 0 else RIVAL

    def moves(self, s):
        return [0, 1, 2]

    def result(self, s, m):
        return s + (m,)

    def is_terminal(self, s):
        return len(s) == 2

    def utility(self, s):
        return self.leaves[s[0]][s[1]]


def no_eval(game, state):
    raise AssertionError("the toy tree is searched to the end; no estimate needed")


def test_minimax_on_the_textbook_tree():
    d = minimax(ToyGame(), (), 2, no_eval)
    assert d.value == 3 and d.move == 0                # min of each branch: 3, 2, 2


def test_alphabeta_prunes_the_textbook_tree():
    full, pruned = minimax(ToyGame(), (), 2, no_eval), alphabeta(ToyGame(), (), 2, no_eval)
    assert pruned.value == full.value == 3
    assert full.nodes == 13                            # 1 root + 3 MIN nodes + 9 leaves
    assert pruned.nodes == 11                          # leaves 4 and 6 are never looked at


def test_expectimax_on_the_textbook_tree():
    d = expectimax(ToyGame(), (), 2, no_eval)
    assert d.value == pytest.approx((3 + 12 + 8) / 3)  # averages 7.67, 4, 7 -> MAX picks 7.67
    assert d.move == 0


# ---------------------------------------------------------------- the brief's required test
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_alphabeta_returns_the_minimax_root_value(seed, depth):
    g = random_game(seed)
    full = minimax(g, g.start, depth)
    assert alphabeta(g, g.start, depth).value == full.value
    assert alphabeta(g, g.start, depth, ordering=True).value == full.value


def test_alphabeta_never_visits_more_nodes():
    for seed in range(6):
        g = random_game(seed)
        assert alphabeta(g, g.start, 4).nodes <= minimax(g, g.start, 4).nodes


def test_move_ordering_prunes_more_overall():
    plain = sum(alphabeta(random_game(s), random_game(s).start, 4).nodes for s in range(6))
    ordered = sum(alphabeta(random_game(s), random_game(s).start, 4, ordering=True).nodes
                  for s in range(6))
    assert ordered < plain


# ---------------------------------------------------------------- the evaluation function
def test_evaluation_equals_utility_at_the_end():
    g = random_game(0)
    end = GameState(g.start.stops, (45.0, 45.0), g.start.status, (500000.0, 250000.0), US)
    assert evaluate(g, end) == g.utility(end) == 250000.0


def test_evaluation_favours_the_car_that_is_closer():
    scene = CONFIG.game.scenes["comparison"]           # riders at Cola and Sassine
    g = ServeesGame(CONFIG, CITY, scene.riders, "cola", "ras_beirut")
    assert evaluate(g, g.start) > 0                    # we reach both riders before the rival
    flipped = ServeesGame(CONFIG, CITY, scene.riders, "ras_beirut", "cola")
    assert evaluate(flipped, flipped.start) < 0        # same scene, cars swapped: sign flips


def test_depth_one_looks_one_move_ahead_then_evaluates():
    g = random_game(0)                                 # seed 0: we move first
    assert g.to_move(g.start) == US
    best_estimate = max(evaluate(g, g.result(g.start, m)) for m in g.moves(g.start))
    assert minimax(g, g.start, 1).value == best_estimate