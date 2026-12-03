"""Live demo. Every parameter comes from the config file or a flag.

Examples:
    python demo.py --config config/morning.json
    python demo.py --config config/evening.json --from hamra --to dora
    python demo.py --instance demo --algo astar --heuristic max
    python demo.py --instance demo --algo all
    python demo.py --instance demo --rider r2=badaro:hamra --road hamra-verdun=10
    python demo.py --game comparison --driver expectimax --rival optimal
    python demo.py --game random --seed 3 --depth 2 --rival random
        python demo.py --mdp --fuel-scale 2
    python demo.py --mdp --load hamra,dora --jam-scale 1.5
    python demo.py --mdp --compare demo --runs 200
    python demo.py --rl
    python demo.py --compare-lenses
    python demo.py --ui
"""
from __future__ import annotations

import argparse
import sys

import matplotlib.pyplot as plt

import services
import viz
from search.heuristics import HEURISTICS
from world.city import WEIGHTS
from world.config import ConfigError


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line flags."""
    p = argparse.ArgumentParser(description="Servees: one Beirut shift, four drivers")
    p.add_argument("--config", default="config/morning.json", help="world config file")
    # Phase 0: map and shortest routes
    p.add_argument("--from", dest="start", help="stop id where a route starts, e.g. hamra")
    p.add_argument("--to", dest="goal", help="stop id where a route ends, e.g. dora")
    p.add_argument("--weight", default="min_normal", choices=WEIGHTS,
                   help="what 'shortest' means for --from/--to")
    # Lens 1: search
    p.add_argument("--instance", help="search instance from the config: tiny, demo or large")
    p.add_argument("--algo", default="astar", choices=services.ALGORITHMS + ("all",),
                   help="search algorithm, or 'all' for a comparison table")
    p.add_argument("--heuristic", default="max", choices=list(HEURISTICS),
                   help="heuristic for greedy and A*")
    # Lens 2: the game
    p.add_argument("--game", help="'random' (riders drawn from the demand data) or a scene "
                                  "from the config, e.g. comparison")
    p.add_argument("--seed", type=int, default=0, help="which random game (riders, first mover)")
    p.add_argument("--driver", default="minimax", choices=["minimax", "expectimax"],
                   help="our car's search: assumes an optimal or a random rival")
    p.add_argument("--rival", default="optimal", choices=["optimal", "random"],
                   help="what the rival really does")
    p.add_argument("--depth", type=int, help="game search depth (default: from the config)")
    p.add_argument("--rival-start", help="move the rival's car to this stop")
    p.add_argument("--first", choices=["us", "rival"], help="who moves first on equal clocks")
        # Lens 3: the MDP
    p.add_argument("--mdp", action="store_true", help="solve the shift MDP and draw its policy")
    p.add_argument("--method", default="value", choices=["value", "policy"],
                   help="value iteration or policy iteration")
    p.add_argument("--fuel-scale", type=float, default=1.0, help="multiply the fuel price")
    p.add_argument("--jam-scale", type=float, default=1.0, help="multiply every jam probability")
    p.add_argument("--load", default="", help="destinations on board for the drawn policy, "
                                              "e.g. hamra,dora (default: empty car)")
    p.add_argument("--compare", metavar="INSTANCE",
                   help="also run the Lens 1 plan of this instance against the MDP policy")
    p.add_argument("--runs", type=int, default=200, help="random runs for --compare")
    # Lens 4 and the comparison scene. The demo uses a short learner; the ten-seed
    # curves are produced by experiments.py --rl, which is what the report cites.
    p.add_argument("--rl", action="store_true", help="train a short Q-learning and model-based run")
    p.add_argument("--episodes", type=int, default=25, help="Q-learning episodes for --rl")
    p.add_argument("--seeds", type=int, default=1, help="seeds for --rl (the report uses 10, via experiments.py)")
    p.add_argument("--compare-lenses", action="store_true",
                   help="run the comparison scene through all four drivers")
    p.add_argument("--ui", action="store_true", help="open the matplotlib window")
    # Live changes (the instructor's 'move an item' and 'change a cost')
    p.add_argument("--rider", action="append", default=[], metavar="ID=FROM:TO",
                   help="move rider ID (or add it if new), e.g. r2=sassine:dora; repeatable")
    p.add_argument("--road", action="append", default=[], metavar="A-B=MINUTES",
                   help="set a road's minutes without a jam, e.g. hamra-verdun=10; repeatable")
    # Output
    p.add_argument("--save", help="save the figure to this file instead of only showing it")
    p.add_argument("--no-show", action="store_true", help="do not open a window")
    return p.parse_args(argv)


def parse_riders(items: list[str]) -> dict[str, tuple[str, str]]:
    """['r2=sassine:dora'] -> {'r2': ('sassine', 'dora')}"""
    riders = {}
    for item in items:
        rid, trip = item.split("=")
        pickup, dropoff = trip.split(":")
        riders[rid] = (pickup, dropoff)
    return riders


def parse_roads(items: list[str]) -> dict[tuple[str, str], float]:
    """['hamra-verdun=10'] -> {('hamra', 'verdun'): 10.0}"""
    roads = {}
    for item in items:
        ends, minutes = item.split("=")
        a, b = ends.split("-")
        roads[(a, b)] = float(minutes)
    return roads


def run_search(args: argparse.Namespace, config, city) -> list[str] | None:
    """Solve the chosen instance; print the result; return the route to draw."""
    if args.algo == "all":
        print(f"{'algo':8s}{'heuristic':11s}{'cost (min)':>11s}{'expanded':>10s}")
        runs = [("dfs", "-"), ("bfs", "-"), ("ucs", "-")]
        runs += [(a, h) for a in ("greedy", "astar") for h in ("solo", "mst", "max", "sum")]
        for algo, h in runs:
            r = services.solve_search(config, city, args.instance, algo, h if h != "-" else "max")
            print(f"{algo:8s}{r['heuristic']:11s}{r['cost']:>11g}{r['expanded']:>10d}")
        return None
    r = services.solve_search(config, city, args.instance, args.algo, args.heuristic)
    label = args.algo if r["heuristic"] == "-" else f"{args.algo} ({r['heuristic']})"
    print(f"{label} on '{args.instance}': {r['cost']:g} min, "
          f"{r['expanded']} states expanded, {len(r['actions'])} actions")
    print("  plan: " + ", ".join(r["actions"]))
    return r["route"]


def run_game(args: argparse.Namespace, config, city) -> tuple[list[str], list[str]]:
    """Play one game; print every move; return both cars' routes to draw."""
    depth = args.depth or config.game.depth
    first = None if args.first is None else (0 if args.first == "us" else 1)
    scene = None if args.game == "random" else args.game
    game = services.game_for(config, city, scene, args.seed, args.rival_start, first)
    print(f"Game '{args.game}' (seed {args.seed}): us at {game.start.stops[0]}, "
          f"rival at {game.start.stops[1]}, depth {depth}")
    print("  riders: " + ", ".join(f"{r.pickup}->{r.dropoff}" for r in game.riders))
    r = services.play_one(game, args.driver, args.rival, depth, args.seed)
    routes: list[list[str]] = [[game.start.stops[0]], [game.start.stops[1]]]
    for player, clock, move in r["log"]:
        print(f"  {clock:5.1f} min  {'us   ' if player == 0 else 'rival'}  {move}")
        if move.startswith("drive "):
            routes[player].append(move.split()[1])
    us, them = r["earned"]
    print(f"Result ({args.driver} vs {args.rival} rival): us {us:,.0f} LBP, rival {them:,.0f} LBP, "
          f"utility {r['cost']:+,.0f} LBP; our search visited {r['expanded']:,} nodes")
    return routes[0], routes[1]

def run_mdp(args: argparse.Namespace, config, city):
    """Solve the shift MDP, print the policy for one load, optionally compare with Lens 1."""
    model, sol = services.solve_mdp(config, city, args.fuel_scale, args.jam_scale, args.method)
    load = tuple(x for x in args.load.split(",") if x)
    print(f"Shift MDP: {model.arrays.n_states:,} states, {args.method} iteration: "
          f"{sol.iterations} {'sweeps' if args.method == 'value' else 'rounds'} "
          f"(fuel x{args.fuel_scale:g}, jams x{args.jam_scale:g})")
    print(f"  value of an empty car at {config.car.start}: "
          f"{sol.values[model.state(config.car.start)]:,.0f} LBP")
    moves = services.policy_moves(model, sol, load)
    who = "empty car" if not load else "car carrying riders to " + ", ".join(load)
    print(f"  policy, {who}:")
    for stop, target in moves.items():
        print(f"    at {stop:12s} -> {'WAIT' if target == stop else 'drive to ' + target}")
    if args.compare:
        r = services.compare_plan_and_policy(config, city, args.compare, args.runs, args.jam_scale)
        plan_avg = sum(r["open_loop"]) / args.runs
        pol_avg = sum(r["policy"]) / args.runs
        print(f"Lens 1 plan for '{args.compare}' promises {r['planned_minutes']:g} min without jams;")
        print(f"  with random jams ({args.runs} runs): plan {plan_avg:.1f} min, "
              f"MDP policy {pol_avg:.1f} min")
    title = f"MDP policy, {who} ({config.name}, fuel x{args.fuel_scale:g}, jams x{args.jam_scale:g})"
    return viz.draw_policy(config, city, moves, title)



def main(argv: list[str] | None = None) -> None:
    """Load the world, apply live changes, run what the flags ask, draw the map."""
    args = parse_args(argv)
    config, _ = services.load_world(args.config)
    try:
        config = services.with_changes(config, args.instance,
                                       parse_riders(args.rider), parse_roads(args.road))
    except ConfigError as e:                     # a bad live change: say why, no traceback
        sys.exit(f"Live change refused: {e}")
    city = services.City(config)
    print(f"Loaded '{config.name}': {len(city.ids)} stops, {len(config.roads)} roads")

    route, rival_route, label = None, None, "shortest route"
    if args.ui:
        import ui
        ui.launch(config, city)
        return

    if args.rl or args.compare_lenses:
        rl = services.train_agent(
            config, city, episodes=args.episodes, mb_episodes=max(10, args.episodes // 2),
            seeds=args.seeds, q_checkpoints=[args.episodes], mb_checkpoints=[max(10, args.episodes // 2)],
            sweep=False, exact=False, rollouts=2, rollout_minutes=150, progress=print,
        )
        print(f"Optimal return {rl['optimal_return']:,.0f} LBP ({rl['optimal_action']})")
        print(f"Q-learning: {rl['mean_q']:,.0f} LBP, gap {rl['gap_q']:,.0f}, action {rl['q_action']}")
        print(f"Model-based: {rl['mean_mb']:,.0f} LBP, gap {rl['gap_mb']:,.0f}, action {rl['mb_action']}")
        print("Full 10-seed figure: python experiments.py --rl")
        if args.compare_lenses:
            scene = services.compare_lenses(config, city, rl=rl, jam_runs=20)
            for row in scene["rows"]:
                print(f"\n{row['driver']}")
                print(f"  {row['decides']}")
                print(f"  misses: {row['misses']}")
            fig = viz.draw_comparison(config, city, scene["search_route"], scene["rival_route"],
                                      scene["mdp_target"], scene["rl_target"])
        else:
            fig = viz.plot_learning(rl["q_checkpoints"], rl["q_curves"], rl["mb_checkpoints"],
                                    rl["mb_curves"], rl["optimal_return"], rl["seeds"])
        if args.save:
            fig.savefig(args.save, dpi=150, bbox_inches="tight")
            print(f"Saved {args.save}")
        if not args.no_show:
            plt.show()
        return

    if args.mdp:
        try:
            fig = run_mdp(args, config, city)
        except (KeyError, ValueError) as e:      # e.g. --load with an unknown stop or too many riders
            sys.exit(f"Live change refused: --load {args.load!r} is not a valid load ({e})")
        if args.save:
            fig.savefig(args.save, dpi=150, bbox_inches="tight")
            print(f"Saved {args.save}")
        if not args.no_show:
            plt.show()
        return    

    if args.game:
        try:
            route, rival_route = run_game(args, config, city)
        except ConfigError as e:
            sys.exit(f"Live change refused: {e}")
        label = "our route"
    elif args.instance:
        route = run_search(args, config, city)
    elif args.start and args.goal:
        r = services.shortest_route(city, args.start, args.goal, args.weight)
        route = r["stops"]
        print(f"Shortest route by {args.weight}: {' -> '.join(route)}")
        print(f"  {r['km']:.1f} km, {r['min_normal']:g} min without jams")

    fig = viz.draw_map(config, city, route, rival_route, label)
    if args.save:
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"Saved {args.save}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()