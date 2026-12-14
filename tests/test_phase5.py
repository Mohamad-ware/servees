"""Phase 5: the comparison scene, and the matplotlib window that shows it."""
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

import demo
import services
import ui

CONFIG, CITY = services.load_world("config/morning.json")

STUB = {
    "mb_action": "drive verdun", "q_action": "wait", "optimal_action": "drive verdun",
    "mean_mb": 1.0, "mean_q": 0.0, "optimal_return": 10.0,
    "gap_mb": 9.0, "gap_q": 10.0, "seeds": 1, "episodes": 2, "mb_episodes": 2,
    "agreement_q_visited": 0.5, "agreement_q_all": 0.1, "agreement_mb": 0.8,
    "states_visited": 10, "n_states": 21840,
}


def test_comparison_scene_has_four_drivers():
    scene = services.compare_lenses(CONFIG, CITY, rl=STUB, jam_runs=5)
    assert [row["driver"] for row in scene["rows"]] == ["Search", "Adversarial", "MDP", "RL"]
    assert scene["search_route"][0] == "hamra"
    assert scene["search_cost"] > 0
    assert "rival" in scene["rows"][0]["misses"].lower() or "jam" in scene["rows"][0]["misses"].lower()
    assert scene["mdp_target"] in CITY.ids
    assert scene["rl_target"] == "verdun"


def test_ui_paints_the_search_plan(tmp_path):
    app = ui.App(CONFIG, CITY)
    fig, ax = plt.subplots()
    app.paint("map", ax)
    app.paint("search", ax)
    app.paint("game", ax)
    app.paint("mdp", ax)
    fig.savefig(tmp_path / "ui_search.png")
    assert (tmp_path / "ui_search.png").stat().st_size > 1000
    assert app.explain("search").startswith("Search")


def test_demo_help_lists_the_ui(capsys):
    with pytest.raises(SystemExit):
        demo.main(["--help"])
    assert "--ui" in capsys.readouterr().out
