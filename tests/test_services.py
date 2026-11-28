"""Tests for the service layer and the demo's live-change flags."""
from pathlib import Path

import pytest

import demo
import services
from world.config import ConfigError

CONFIG_PATH = Path(__file__).parent.parent / "config" / "morning.json"
CONFIG, CITY = services.load_world(CONFIG_PATH)


def test_solve_search_returns_plan_and_numbers():
    r = services.solve_search(CONFIG, CITY, "tiny", "astar", "max")
    assert r["cost"] == 40
    assert r["heuristic"] == "max"
    assert r["route"][0] == "hamra"
    assert r["expanded"] > 0


def test_heuristic_is_ignored_where_unused():
    assert services.solve_search(CONFIG, CITY, "tiny", "ucs")["heuristic"] == "-"


def test_move_a_rider_changes_the_optimum():
    moved = services.with_changes(CONFIG, "tiny", riders={"r1": ("verdun", "hamra")})
    assert moved.search_instances["tiny"][0].pickup == "verdun"
    assert CONFIG.search_instances["tiny"][0].pickup == "cola"          # original untouched
    r = services.solve_search(moved, services.City(moved), "tiny", "ucs")
    assert r["cost"] < 40                                               # Verdun is on the way


def test_add_a_rider():
    more = services.with_changes(CONFIG, "tiny", riders={"r9": ("badaro", "hamra")})
    assert len(more.search_instances["tiny"]) == 4


def test_change_a_road():
    slow = services.with_changes(CONFIG, roads={("verdun", "hamra"): 30})
    assert services.City(slow).road("hamra", "verdun").min_normal == 30


def test_bad_changes_are_refused():
    with pytest.raises(ConfigError):
        services.with_changes(CONFIG, "tiny", riders={"r1": ("jounieh", "hamra")})
    with pytest.raises(ConfigError):
        services.with_changes(CONFIG, roads={("hamra", "dora"): 5})      # no such road


def test_demo_runs_with_live_changes(capsys):
    demo.main(["--instance", "tiny", "--algo", "astar", "--rider", "r2=badaro:hamra",
               "--road", "hamra-verdun=10", "--no-show"])
    out = capsys.readouterr().out
    assert "astar (max) on 'tiny'" in out


def test_demo_comparison_table(capsys):
    demo.main(["--instance", "tiny", "--algo", "all", "--no-show"])
    out = capsys.readouterr().out
    assert "ucs" in out and "astar" in out and "sum" in out


def test_demo_refuses_a_bad_live_change_cleanly():
    with pytest.raises(SystemExit) as stop:
        demo.main(["--instance", "tiny", "--rider", "r1=jounieh:hamra", "--no-show"])
    assert "Live change refused" in str(stop.value)