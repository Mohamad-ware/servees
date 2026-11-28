"""Service layer: the only entry point that demo.py and experiments.py use.

Each lens will add one function here (solve_search, play_games, solve_mdp,
train_agent). Phase 0 only needs the world itself.
"""
from __future__ import annotations

from pathlib import Path

from world.city import City
from world.config import Config, load_config


def load_world(config_path: str | Path) -> tuple[Config, City]:
    """Load and validate a config, then build its City (map + shortest distances)."""
    config = load_config(config_path)
    return config, City(config)


def shortest_route(city: City, start: str, goal: str, weight: str = "min_normal") -> dict:
    """The shortest route between two stops, with its length in km and minutes."""
    stops = city.path(start, goal, weight)
    km = 0.0
    minutes = 0.0
    for a, b in zip(stops, stops[1:]):
        road = city.road(a, b)
        km += road.km
        minutes += City.road_weight(road, "min_normal")
    return {"stops": stops, "km": km, "min_normal": minutes, "weight": weight}