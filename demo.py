"""Live demo. Every parameter comes from the config file or a flag.

Examples:
    python demo.py --config config/morning.json
    python demo.py --config config/evening.json --from hamra --to dora
    python demo.py --instance demo --algo astar --heuristic max
    python demo.py --instance demo --algo all
    python demo.py --instance demo --rider r2=badaro:hamra --road hamra-verdun=10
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

    route = None
    if args.instance:
        route = run_search(args, config, city)
    elif args.start and args.goal:
        r = services.shortest_route(city, args.start, args.goal, args.weight)
        route = r["stops"]
        print(f"Shortest route by {args.weight}: {' -> '.join(route)}")
        print(f"  {r['km']:.1f} km, {r['min_normal']:g} min without jams")

    fig = viz.draw_map(config, city, route)
    if args.save:
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"Saved {args.save}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()