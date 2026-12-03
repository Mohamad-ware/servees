"""Service layer: the only entry point that demo.py and experiments.py use.

Each lens adds its functions here (solve_search, play_games, solve_mdp,
train_agent), so the demo, the experiments and the tests share one way in.
"""
from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from game.agents import DRIVERS, Agent, Counter, make_rival, optimal_rival, play_game
from game.game import RIVAL, US, WAITING, WITH_US, ServeesGame, random_riders
from mdp.mdp import ShiftMDP
from mdp.policy_iteration import evaluate_policy, policy_iteration
from mdp.task import DeliveryTaskMDP, lens1_plan
from mdp.value_iteration import Solution, value_iteration
from rl.model_based import Experience, collect, solve_learned
from rl.qlearning import rollout_return, train_q
from search.heuristics import HEURISTICS
from search.problem import make_problem
from search.search import astar, bfs, dfs, greedy, ucs
from stats import mean_ci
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


# ---------------------------------------------------------------- Lens 4: learning
# Three learning rates and three exploration rates: the short sweep from the plan.
Q_ALPHAS = (0.1, 0.3, 0.5)
Q_EPSILONS = (0.05, 0.2, 0.5)


def _action_at(model: ShiftMDP, policy: np.ndarray, stop: str) -> str:
    """Name of the action `policy` takes with an empty car at `stop`."""
    state = model.state(stop)
    return model.action_name(state, int(policy[state]))


def _score_policy(model: ShiftMDP, policy: np.ndarray, start: int, tolerance: float,
                  exact: bool, shift_minutes: float, seed: int, rollouts: int,
                  rollout_minutes: float) -> float:
    """Expected return of `policy` from `start`: exact when asked, otherwise a mean of rollouts."""
    if exact:
        values = evaluate_policy(model.arrays, policy, tolerance)
        return float(values[start])
    total = 0.0
    for i in range(rollouts):
        total += rollout_return(model, policy, shift_minutes, seed + i, rollout_minutes)
    return total / rollouts


def train_agent(config: Config, city: City, episodes: int = 120, mb_episodes: int = 60,
                seeds: int = 10, alpha: float = 0.2, epsilon: float = 0.2,
                q_checkpoints: list[int] | None = None, mb_checkpoints: list[int] | None = None,
                sweep: bool = True, sweep_episodes: int = 40, sweep_seeds: int = 3,
                exact: bool = True, rollouts: int = 4, rollout_minutes: float = 400.0,
                prepared: tuple[ShiftMDP, Solution] | None = None,
                progress=None) -> dict:
    """Q-learning and model-based learning on the shift, scored against value iteration.

    `prepared` is an already solved (model, solution), so a caller that just solved
    the MDP does not solve it again. Curves are one list of returns per seed.
    """
    shift = float(config.shift.length_minutes)
    if prepared is None:
        model, optimal = solve_mdp(config, city)
    else:
        model, optimal = prepared
    start = model.state(config.car.start)
    optimal_return = float(optimal.values[start])
    if q_checkpoints is None:
        q_checkpoints = [max(1, episodes // 3), max(1, 2 * episodes // 3), episodes]
    if mb_checkpoints is None:
        mb_checkpoints = [max(1, mb_episodes // 3), max(1, 2 * mb_episodes // 3), mb_episodes]
    q_checkpoints = sorted({c for c in q_checkpoints if 1 <= c <= episodes})
    mb_checkpoints = sorted({c for c in mb_checkpoints if 1 <= c <= mb_episodes})
    if episodes not in q_checkpoints:
        q_checkpoints.append(episodes)
    if mb_episodes not in mb_checkpoints:
        mb_checkpoints.append(mb_episodes)

    q_curves: list[list[float]] = []
    mb_curves: list[list[float]] = []
    agree_q_visited, agree_q_all, agree_mb = [], [], []
    visited_counts = []
    final_q: list[np.ndarray] = []
    final_mb: list[np.ndarray] = []

    for seed in range(seeds):
        if progress:
            progress(f"  seed {seed + 1}/{seeds}: Q-learning for {episodes} episodes")
        trained = train_q(model, shift, episodes, alpha, epsilon, seed, q_checkpoints)
        q_row = []
        for mark in q_checkpoints:
            q_row.append(_score_policy(model, trained["policies"][mark], start, config.mdp.tolerance,
                                       exact, shift, 10_000 + seed * 100 + mark, rollouts, rollout_minutes))
        q_curves.append(q_row)
        policy_q = trained["final"]
        final_q.append(policy_q)
        visited = trained["visits"] > 0
        visited_counts.append(int(visited.sum()))
        agree_q_all.append(float(np.mean(policy_q == optimal.policy)))
        agree_q_visited.append(float(np.mean(policy_q[visited] == optimal.policy[visited])) if visited.any() else 0.0)

        if progress:
            progress(f"  seed {seed + 1}/{seeds}: model-based, {mb_episodes} random episodes")
        experience, warm, done = Experience(), None, 0
        mb_row, policy_mb = [], None
        for mark in mb_checkpoints:
            collect(model, shift, mark - done, seed * 1000 + mark, experience)
            done = mark
            _, learned, _ = solve_learned(config, experience, config.mdp.tolerance, start=warm)
            warm = learned.values
            policy_mb = learned.policy
            mb_row.append(_score_policy(model, policy_mb, start, config.mdp.tolerance,
                                        exact, shift, 20_000 + seed * 100 + mark, rollouts, rollout_minutes))
        mb_curves.append(mb_row)
        final_mb.append(policy_mb)
        agree_mb.append(float(np.mean(policy_mb == optimal.policy)))

    sweep_rows = []
    if sweep:
        if progress:
            progress("  sweep of the learning rate and the exploration rate")
        for rate in Q_ALPHAS:
            for explore in Q_EPSILONS:
                returns = []
                for seed in range(sweep_seeds):
                    trained = train_q(model, shift, sweep_episodes, rate, explore,
                                      50_000 + seed, [sweep_episodes])
                    returns.append(_score_policy(model, trained["final"], start, config.mdp.tolerance,
                                                 False, shift, 30_000 + seed, rollouts, rollout_minutes))
                mean, half = mean_ci(returns) if len(returns) >= 2 else (returns[0], 0.0)
                sweep_rows.append({"alpha": rate, "epsilon": explore, "mean": mean, "half": half})

    q_final = [row[-1] for row in q_curves]
    mb_final = [row[-1] for row in mb_curves]
    return {
        "n_states": model.arrays.n_states,
        "optimal_return": optimal_return,
        "optimal_action": _action_at(model, optimal.policy, config.car.start),
        "q_action": _action_at(model, final_q[0], config.car.start),
        "mb_action": _action_at(model, final_mb[0], config.car.start),
        "q_checkpoints": q_checkpoints,
        "mb_checkpoints": mb_checkpoints,
        "q_curves": q_curves,
        "mb_curves": mb_curves,
        "gap_q": optimal_return - sum(q_final) / len(q_final),
        "gap_mb": optimal_return - sum(mb_final) / len(mb_final),
        "mean_q": sum(q_final) / len(q_final),
        "mean_mb": sum(mb_final) / len(mb_final),
        "agreement_q_visited": sum(agree_q_visited) / len(agree_q_visited),
        "agreement_q_all": sum(agree_q_all) / len(agree_q_all),
        "agreement_mb": sum(agree_mb) / len(agree_mb),
        "states_visited": int(sum(visited_counts) / len(visited_counts)),
        "seeds": seeds,
        "episodes": episodes,
        "mb_episodes": mb_episodes,
        "alpha": alpha,
        "epsilon": epsilon,
        "exact": exact,
        "sweep": sweep_rows,
        "model": model,
        "optimal_policy": optimal.policy,
    }


# --------------------------------------------------------- Phase 5: one scene, four drivers
def _plan_agent(plan: list[str], id_to_index: dict[str, int]) -> Agent:
    """Follow a Lens 1 plan inside the game. Skip a rider the rival has already taken."""
    cursor = [0]

    def act(game: ServeesGame, state) -> object:
        legal = {str(move): move for move in game.moves(state)}
        while cursor[0] < len(plan):
            kind, target = plan[cursor[0]].split()
            if kind in ("pickup", "dropoff"):
                move = f"{kind} {id_to_index[target]}"
                if move in legal:
                    cursor[0] += 1
                    return legal[move]
                idx = id_to_index[target]
                aboard = state.status[idx]
                gone = (kind == "pickup" and aboard != WAITING) or (kind == "dropoff" and aboard != WITH_US)
                if gone:                              # 1 is WITH_US: the rider is not ours to drop
                    cursor[0] += 1
                    continue
                goal = game.riders[idx].pickup if kind == "pickup" else game.riders[idx].dropoff
                hop = game.city.path(state.stops[US], goal)
                if len(hop) >= 2 and f"drive {hop[1]}" in legal:
                    return legal[f"drive {hop[1]}"]
                break
            if f"drive {target}" in legal:
                cursor[0] += 1
                return legal[f"drive {target}"]
            hop = game.city.path(state.stops[US], target)
            if len(hop) >= 2 and f"drive {hop[1]}" in legal:
                return legal[f"drive {hop[1]}"]
            break
        if "wait" in legal:
            return legal["wait"]
        return next(iter(legal.values()))

    return act


def _route_of(start: str, log: list, player: int) -> list[str]:
    """Stops one car visited, in order, taken from a game log."""
    route = [start]
    for who, _, move in log:
        if who == player and move.startswith("drive "):
            route.append(move.split()[1])
    return route


def _names(ids: list[str]) -> str:
    """'c1, c2', or 'nobody' when the list is empty."""
    return ", ".join(ids) if ids else "nobody"


def _dropped(log: list, riders, player: int) -> list[str]:
    """Rider ids `player` actually delivered."""
    taken = []
    for who, _, move in log:
        if who == player and move.startswith("dropoff"):
            taken.append(riders[int(move.split()[1])].id)
    return taken


def compare_lenses(config: Config, city: City, rl: dict | None = None,
                   jam_runs: int = 40) -> dict:
    """The comparison scene through search, the game, the MDP and, if given, the learners.

    Scene, from the config: our car empty at its start (Hamra), riders at Cola and
    Sassine, the rival one stop from Cola. `rl` is a train_agent result; without it
    the RL row says the learner was not run.
    """
    if "comparison" not in config.search_instances:
        raise ConfigError("search instance 'comparison' is missing from the config")
    if "comparison" not in config.game.scenes:
        raise ConfigError("game scene 'comparison' is missing from the config")

    search = solve_search(config, city, "comparison", "astar", "max")
    jammed = compare_plan_and_policy(config, city, "comparison", jam_runs)
    with_jams = sum(jammed["open_loop"]) / jam_runs

    depth = config.game.depth
    scene = game_for(config, city, "comparison", seed=0, first=US)
    ids = {rider.id: i for i, rider in enumerate(scene.riders)}
    scripted = play_game(scene, _plan_agent(list(search["actions"]), ids), optimal_rival(depth))
    rival_took = _names(_dropped(scripted.log, scene.riders, RIVAL))
    we_took = _names(_dropped(scripted.log, scene.riders, US))

    played = play_one(game_for(config, city, "comparison", seed=0, first=US),
                      "minimax", "optimal", depth, 0)
    our_first = next(move for player, _, move in played["log"] if player == US)
    adv_ours = _names(_dropped(played["log"], scene.riders, US))
    adv_theirs = _names(_dropped(played["log"], scene.riders, RIVAL))

    model, solution = solve_mdp(config, city)
    mdp_action = _action_at(model, solution.policy, config.car.start)
    mdp_value = float(solution.values[model.state(config.car.start)])
    mdp_target = config.car.start if mdp_action == "wait" else mdp_action.split()[1]

    rival_at = config.game.scenes["comparison"].rival_start
    us, them = scripted.earned
    rows = [
        {
            "driver": "Search",
            "decides": (f"A* on the two known riders, clear roads: {search['cost']:g} min. "
                        f"Plan: {', '.join(search['actions'])}."),
            "misses": (f"The same plan takes {with_jams:.1f} min once jams are random "
                       f"({jam_runs} runs; it promised {search['cost']:g}). "
                       f"Played against the rival at {rival_at}, this fixed plan delivers "
                       f"{we_took} and the rival delivers {rival_took} "
                       f"(us {us:,.0f} LBP, rival {them:,.0f} LBP)."),
        },
        {
            "driver": "Adversarial",
            "decides": (f"Minimax at depth {depth}, first move '{our_first}'. "
                        f"We deliver {adv_ours}, the rival delivers {adv_theirs}. "
                        f"Utility {played['cost']:+,.0f} LBP "
                        f"(us {played['earned'][0]:,.0f}, rival {played['earned'][1]:,.0f})."),
            "misses": ("No jam is drawn and no later rider appears, so the choice cannot answer "
                       "either of those. It only answers who reaches these two riders first."),
        },
        {
            "driver": "MDP",
            "decides": (f"Value iteration, empty car at {config.car.start}: '{mdp_action}' "
                        f"(value {mdp_value:,.0f} LBP)."),
            "misses": (f"The rival at {rival_at} is not part of the state, and neither is the fact that "
                       f"c1 is waiting at Cola and c2 at Sassine. The action would be the same with no rival."),
        },
    ]
    rl_target = None
    if rl is None:
        rows.append({
            "driver": "RL",
            "decides": "Not trained in this run.",
            "misses": "A learner only knows the situations its episodes happened to visit.",
        })
    else:
        rows.append({
            "driver": "RL",
            "decides": (f"Model-based learning chooses '{rl['mb_action']}' at {config.car.start}; "
                        f"Q-learning chooses '{rl['q_action']}'. "
                        f"Value iteration chooses '{rl['optimal_action']}'. "
                        f"Mean return: model-based {rl['mean_mb']:,.0f} LBP, "
                        f"Q-learning {rl['mean_q']:,.0f} LBP, optimal {rl['optimal_return']:,.0f} LBP."),
            "misses": (f"Gap to the optimal return: model-based {rl['gap_mb']:,.0f} LBP, "
                       f"Q-learning {rl['gap_q']:,.0f} LBP "
                       f"({rl['seeds']} seeds, Q {rl['episodes']} episodes, "
                       f"model-based {rl['mb_episodes']} episodes). "
                       f"Q-learning agrees with value iteration on "
                       f"{rl['agreement_q_visited']:.0%} of the states it visited "
                       f"({rl['states_visited']:,} of {rl['n_states']:,}) and on "
                       f"{rl['agreement_q_all']:.0%} of all states. "
                       f"Model-based agrees on {rl['agreement_mb']:.0%} of all states. "
                       f"Rare loads it barely saw stay close to the untrained action."),
        })
        rl_target = config.car.start if rl["mb_action"] == "wait" else rl["mb_action"].split()[1]

    return {
        "rows": rows,
        "search_route": search["route"],
        "search_cost": search["cost"],
        "rival_route": _route_of(rival_at, scripted.log, RIVAL),
        "our_game_route": _route_of(config.car.start, played["log"], US),
        "rival_game_route": _route_of(rival_at, played["log"], RIVAL),
        "mdp_moves": policy_moves(model, solution),
        "mdp_target": mdp_target,
        "rl_target": rl_target,
        "mdp_value": mdp_value,
        "model": model,
        "solution": solution,
    }