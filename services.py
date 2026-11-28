"""Service layer: the only entry point that demo.py and experiments.py use.

Each lens adds its functions here (solve_search, play_games, solve_mdp,
train_agent), so the demo, the experiments and the tests share one way in.
"""
from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

from search.heuristics import HEURISTICS
from search.problem import make_problem
from search.search import astar, bfs, dfs, greedy, ucs
from world.city import City
from world.config import Config, ConfigError, Rider, load_config, validate

ALGORITHMS = ("dfs", "bfs", "ucs", "greedy", "astar")
NEEDS_HEURISTIC = ("greedy", "astar")


# ------------------------------------------------------------------ the world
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


# ------------------------------------------------------------------ live changes
def with_changes(config: Config, instance: str | None = None,
                 riders: dict[str, tuple[str, str]] | None = None,
                 roads: dict[tuple[str, str], float] | None = None) -> Config:
    """A copy of the config with live-demo changes applied, validated again.

    riders: {"r2": ("sassine", "dora")} moves rider r2, or adds it if the id is new.
    roads:  {("hamra", "verdun"): 10} sets that road's minutes without a jam.
    The original config is frozen and never changes.
    """
    new = config
    if riders:
        if instance is None:
            raise ConfigError("moving or adding a rider needs a search instance")
        current = list(new.search_instances[instance])
        for rid, (pickup, dropoff) in riders.items():
            rider = Rider(rid, pickup, dropoff)
            ids = [r.id for r in current]
            if rid in ids:
                current[ids.index(rid)] = rider          # move an existing rider
            else:
                current.append(rider)                    # add a new rider
        instances = dict(new.search_instances)
        instances[instance] = tuple(current)
        new = replace(new, search_instances=instances)
    if roads:
        changed = []
        for road in new.roads:
            key = (road.a, road.b) if (road.a, road.b) in roads else (road.b, road.a)
            if key in roads:
                minutes = roads[key]
                road = replace(road, min_normal=minutes, min_jam=max(road.min_jam, minutes))
            changed.append(road)
        unknown = [k for k in roads if not any({r.a, r.b} == set(k) for r in new.roads)]
        if unknown:
            raise ConfigError(f"no road between {unknown[0][0]} and {unknown[0][1]}")
        new = replace(new, roads=tuple(changed))
    validate(new)
    return new


# ------------------------------------------------------------------ Lens 1: search
def solve_search(config: Config, city: City, instance: str, algo: str,
                 heuristic: str = "max") -> dict:
    """Run one search algorithm on one instance; return its plan and its numbers."""
    if algo not in ALGORITHMS:
        raise ValueError(f"unknown algorithm '{algo}', use one of {ALGORITHMS}")
    problem = make_problem(config, city, instance)
    h_name = heuristic if algo in NEEDS_HEURISTIC else "-"
    runs = {
        "dfs": lambda: dfs(problem),
        "bfs": lambda: bfs(problem),
        "ucs": lambda: ucs(problem),
        "greedy": lambda: greedy(problem, HEURISTICS[heuristic](problem)),
        "astar": lambda: astar(problem, HEURISTICS[heuristic](problem)),
    }
    start = time.perf_counter()
    result = runs[algo]()
    seconds = time.perf_counter() - start
    route = [problem.start] + [a.target for a in result.actions if a.kind == "drive"]
    return {
        "lens": "search", "instance": instance, "algo": algo, "heuristic": h_name,
        "expanded": result.expanded, "cost": result.cost, "seconds": seconds,
        "actions": [str(a) for a in result.actions], "route": route,
    }