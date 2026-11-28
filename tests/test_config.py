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