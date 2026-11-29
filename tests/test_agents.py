"""Tests for whole games: the agents, the game loop, the services and the demo flags."""
from pathlib import Path

import demo
import services
from game.agents import Counter, minimax_driver, play_game, random_rival
from game.game import US

CONFIG, CITY = services.load_world(Path(__file__).parent.parent / "config" / "morning.json")


def test_a_game_ends_and_its_utility_adds_up():
    game = services.game_for(CONFIG, CITY, seed=0)
    record = play_game(game, minimax_driver(2, Counter()), random_rival(0))
    assert game.is_terminal(record.final)
    assert record.utility == record.earned[0] - record.earned[1]


def test_games_are_reproducible():
    a = services.play_one(services.game_for(CONFIG, CITY, seed=3), "minimax", "random", 2, 3)
    b = services.play_one(services.game_for(CONFIG, CITY, seed=3), "minimax", "random", 2, 3)
    assert a["log"] == b["log"] and a["cost"] == b["cost"]


def test_seat_limit_holds_during_a_whole_game():
    game = services.game_for(CONFIG, CITY, seed=1)
    record = play_game(game, minimax_driver(2, Counter()), random_rival(1))
    state = game.start
    for _, _, move in record.log:                      # replay every move and check the seats
        m = next(x for x in game.moves(state) if str(x) == move)
        state = game.result(state, m)
        assert state.status.count(1) <= game.seats and state.status.count(2) <= game.seats


def test_comparison_scene_minimax_avoids_the_contested_rider():
    # Prediction from the plan: against a rival who plays to beat us, minimax should not lose.
    game = services.game_for(CONFIG, CITY, scene="comparison", first=US)
    mm = services.play_one(game, "minimax", "optimal", 4, 0)
    ex = services.play_one(game, "expectimax", "optimal", 4, 0)
    assert mm["cost"] >= 0
    assert mm["cost"] > ex["cost"]                     # expectimax races for Cola and loses it


def test_play_games_uses_the_same_seeds_for_every_pair():
    rows = services.play_games(CONFIG, CITY, "minimax", "random", 2, range(3))
    assert [r["seed"] for r in rows] == [0, 1, 2]
    assert all(r["lens"] == "game" for r in rows)


def test_demo_plays_a_game(capsys):
    demo.main(["--game", "comparison", "--driver", "expectimax", "--rival", "optimal",
               "--depth", "4", "--no-show"])
    out = capsys.readouterr().out
    assert "Result (expectimax vs optimal rival)" in out


def test_demo_moves_the_rival(capsys):
    demo.main(["--game", "comparison", "--rival-start", "sassine", "--depth", "2", "--no-show"])
    assert "rival at sassine" in capsys.readouterr().out