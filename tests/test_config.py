"""Tests for world/config.py: good configs load, broken configs are rejected."""
import json
from pathlib import Path

import pytest

from world.config import ConfigError, load_config

CONFIG_DIR = Path(__file__).parent.parent / "config"


# ---------------------------------------------------------------- helpers
def read_raw(name: str = "morning") -> dict:
    """The config file as a plain dict, so a test can break one value."""
    with (CONFIG_DIR / f"{name}.json").open(encoding="utf-8-sig") as f:
        return json.load(f)


def write_raw(raw: dict, tmp_path: Path) -> Path:
    """Save a (broken) dict to a temporary file and return its path."""
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


# ---------------------------------------------------------------- good configs
@pytest.mark.parametrize("name", ["morning", "evening"])
def test_real_configs_load(name):
    config = load_config(CONFIG_DIR / f"{name}.json")
    assert config.name == name
    assert len(config.locations) == 12
    assert len(config.roads) == 18


def test_config_is_frozen():
    config = load_config(CONFIG_DIR / "morning.json")
    with pytest.raises(AttributeError):
        config.car.seats = 10          # nobody may change the shared world


# ---------------------------------------------------------------- broken configs
def test_missing_file():
    with pytest.raises(ConfigError, match="not found"):
        load_config(CONFIG_DIR / "does_not_exist.json")


def test_missing_key(tmp_path):
    raw = read_raw()
    del raw["economics"]
    with pytest.raises(ConfigError, match="missing key"):
        load_config(write_raw(raw, tmp_path))


def test_p_jam_above_one(tmp_path):
    raw = read_raw()
    raw["roads"][0]["p_jam"] = 1.5
    with pytest.raises(ConfigError, match="p_jam"):
        load_config(write_raw(raw, tmp_path))


def test_destinations_must_sum_to_one(tmp_path):
    raw = read_raw()
    raw["demand"][0]["destinations"]["hamra"] += 0.1
    with pytest.raises(ConfigError, match="sum to"):
        load_config(write_raw(raw, tmp_path))


def test_negative_fare(tmp_path):
    raw = read_raw()
    raw["economics"]["fare"] = -1
    with pytest.raises(ConfigError, match=">= 0"):
        load_config(write_raw(raw, tmp_path))


def test_jam_faster_than_normal(tmp_path):
    raw = read_raw()
    raw["roads"][0]["min_jam"] = 1
    with pytest.raises(ConfigError, match="jam cannot be faster"):
        load_config(write_raw(raw, tmp_path))


def test_unknown_stop_in_road(tmp_path):
    raw = read_raw()
    raw["roads"][0]["b"] = "jounieh"
    with pytest.raises(ConfigError, match="unknown location"):
        load_config(write_raw(raw, tmp_path))


def test_duplicate_road(tmp_path):
    raw = read_raw()
    first = dict(raw["roads"][0])
    first["a"], first["b"] = first["b"], first["a"]   # same road, other direction
    raw["roads"].append(first)
    with pytest.raises(ConfigError, match="listed twice"):
        load_config(write_raw(raw, tmp_path))


def test_disconnected_map(tmp_path):
    raw = read_raw()
    raw["roads"] = [r for r in raw["roads"] if "dora" not in (r["a"], r["b"])]
    with pytest.raises(ConfigError, match="not connected"):
        load_config(write_raw(raw, tmp_path))




# ---------------------------------------------------------------- search instances
def test_search_instances_load():
    config = load_config(CONFIG_DIR / "morning.json")
    sizes = {name: len(riders) for name, riders in config.search_instances.items()}
    assert sizes == {"tiny": 3, "demo": 5, "large": 7, "comparison": 2}
    first = config.search_instances["tiny"][0]
    assert (first.id, first.pickup, first.dropoff) == ("r1", "cola", "hamra")


def test_rider_unknown_stop(tmp_path):
    raw = read_raw()
    raw["search"]["instances"]["tiny"][0]["to"] = "jounieh"
    with pytest.raises(ConfigError, match="unknown stop"):
        load_config(write_raw(raw, tmp_path))


def test_rider_same_pickup_and_dropoff(tmp_path):
    raw = read_raw()
    raw["search"]["instances"]["tiny"][0]["to"] = "cola"
    with pytest.raises(ConfigError, match="picked up where"):
        load_config(write_raw(raw, tmp_path))


def test_rider_duplicate_id(tmp_path):
    raw = read_raw()
    raw["search"]["instances"]["tiny"][1]["id"] = "r1"
    with pytest.raises(ConfigError, match="same id"):
        load_config(write_raw(raw, tmp_path))


def test_empty_instance(tmp_path):
    raw = read_raw()
    raw["search"]["instances"]["tiny"] = []
    with pytest.raises(ConfigError, match="at least one rider"):
        load_config(write_raw(raw, tmp_path))



# ---------------------------------------------------------------- game settings
def test_game_settings_load():
    g = load_config(CONFIG_DIR / "morning.json").game
    assert (g.shift_minutes, g.riders_per_game, g.depth) == (45, 6, 4)
    assert g.scenes["comparison"].rival_start == "mazraa"


def test_game_wait_must_take_time(tmp_path):
    raw = read_raw()
    raw["game"]["wait_minutes"] = 0
    with pytest.raises(ConfigError, match="must be > 0"):
        load_config(write_raw(raw, tmp_path))


def test_game_unknown_rival_start(tmp_path):
    raw = read_raw()
    raw["game"]["rival_start"] = "jounieh"
    with pytest.raises(ConfigError, match="rival starts at unknown"):
        load_config(write_raw(raw, tmp_path))



# ---------------------------------------------------------------- MDP settings
def test_mdp_settings_load():
    m = load_config(CONFIG_DIR / "morning.json").mdp
    assert (m.gamma_per_minute, m.wait_minutes, m.tolerance) == (0.99, 5, 1e-6)


def test_mdp_gamma_must_be_below_one(tmp_path):
    raw = read_raw()
    raw["mdp"]["gamma_per_minute"] = 1.0
    with pytest.raises(ConfigError, match="gamma_per_minute"):
        load_config(write_raw(raw, tmp_path))