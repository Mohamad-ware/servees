"""The experiments script regenerates Lens 1's results, and every done-when check passes."""
import csv

import experiments


def test_search_experiments_regenerate_and_pass(tmp_path, monkeypatch):
    # Write into a temporary folder, not the real results/ and figures/.
    monkeypatch.setattr(experiments, "RESULTS", tmp_path)
    monkeypatch.setattr(experiments, "FIGURES", tmp_path)
    lines = experiments.run_search()
    assert not any("[FAIL]" in line for line in lines)
    with (tmp_path / "search.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == experiments.COLUMNS          # the plan's fixed columns
    assert len(rows) == 22                               # 11 runs x 2 instances
    assert (tmp_path / "search_expansions.png").exists()



def test_game_experiments_regenerate_and_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "RESULTS", tmp_path)
    monkeypatch.setattr(experiments, "FIGURES", tmp_path)
    lines = experiments.run_game(games=30)               # the brief's minimum, to keep tests fast
    assert not any("[FAIL]" in line for line in lines)
    with (tmp_path / "game_2x2.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == experiments.COLUMNS
    assert len(rows) == 4 * 30                           # 4 cells x 30 games
    assert (tmp_path / "game_2x2.png").exists()