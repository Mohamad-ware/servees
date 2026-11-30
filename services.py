"""Service layer: the only entry point that demo.py and experiments.py use.

Each lens adds its functions here (solve_search, play_games, solve_mdp,
train_agent), so the demo, the experiments and the tests share one way in.
"""
from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

from game.agents import DRIVERS, Counter, make_rival, play_game
from game.game import RIVAL, US, ServeesGame, random_riders
from mdp.mdp import ShiftMDP
from mdp.policy_iteration import policy_iteration
from mdp.task import DeliveryTaskMDP, lens1_plan
from mdp.value_iteration import Solution, value_iteration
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



# ------------------------------------------------------------------ Lens 2: the game
def game_for(config: Config, city: City, scene: str | None = None, seed: int = 0,
             rival_start: str | None = None, first: int | None = None) -> ServeesGame:
    """A fixed scene from the config, or random riders drawn from the demand data with `seed`."""
    g = config.game
    if scene is not None:
        if scene not in g.scenes:
            raise ConfigError(f"no game scene '{scene}'; have {list(g.scenes)}")
        riders, start = g.scenes[scene].riders, g.scenes[scene].rival_start
    else:
        riders, start = random_riders(config, seed, g.riders_per_game), g.rival_start
    rival_start = rival_start or start
    if rival_start not in city.ids:
        raise ConfigError(f"unknown rival start '{rival_start}'")
    first = seed % 2 if first is None else first          # alternate who moves first
    return ServeesGame(config, city, riders, config.car.start, rival_start, first)


def play_one(game: ServeesGame, driver: str, rival: str, depth: int, seed: int) -> dict:
    """Play one game; return its result as one row of the results format."""
    counter = Counter()
    record = play_game(game, DRIVERS[driver](depth, counter), make_rival(rival, depth, seed))
    return {
        "lens": "game", "instance": f"depth{depth}", "algo": driver, "heuristic": f"rival-{rival}",
        "expanded": counter.nodes, "cost": record.utility, "seed": seed,
        "log": record.log, "earned": record.earned,
    }


def play_games(config: Config, city: City, driver: str, rival: str, depth: int,
               seeds: range) -> list[dict]:
    """The same seeds (same riders, same first mover) for every driver/rival pair."""
    return [play_one(game_for(config, city, seed=s), driver, rival, depth, s) for s in seeds]



# ------------------------------------------------------------------ Lens 3: the MDP
def solve_mdp(config: Config, city: City, fuel_scale: float = 1.0, jam_scale: float = 1.0,
              method: str = "value", start=None) -> tuple[ShiftMDP, Solution]:
    """Build the shift MDP (fuel price and jam probabilities scaled) and solve it."""
    model = ShiftMDP(config, city, fuel_scale, jam_scale)
    if method == "value":
        return model, value_iteration(model.arrays, config.mdp.tolerance, start=start)
    if method == "policy":
        return model, policy_iteration(model.arrays, config.mdp.tolerance)
    raise ValueError(f"unknown method '{method}', use 'value' or 'policy'")


def compare_plan_and_policy(config: Config, city: City, instance: str, runs: int,
                            jam_scale: float = 1.0) -> dict:
    """The Lens 1 plan (open loop) and the MDP policy, on the same random jams (same seeds)."""
    problem = make_problem(config, city, instance)
    task = DeliveryTaskMDP(problem, jam_scale)
    solution = value_iteration(task.arrays, config.mdp.tolerance)
    plan, planned = lens1_plan(problem)
    open_loop = [task.run_plan(plan, seed) for seed in range(runs)]
    closed_loop = [task.run_policy(solution.policy, seed) for seed in range(runs)]
    start = task.index[problem.initial_state()]
    return {"instance": instance, "planned_minutes": planned,
            "expected_policy_minutes": -solution.values[start],
            "open_loop": open_loop, "policy": closed_loop}


def policy_moves(model: ShiftMDP, solution: Solution, load: tuple[str, ...] = ()) -> dict[str, str]:
    """For a car carrying `load`: the stop the policy drives to from each stop (itself = wait).

    Stops in `load` are left out: a rider going there would already have got off."""
    moves = {}
    for stop in model.stops:
        if stop in load:
            continue
        s = model.state(stop, load)
        action = model.action_name(s, int(solution.policy[s]))
        moves[stop] = stop if action == "wait" else action.split()[1]
    return moves