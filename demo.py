"""Live demo. Every parameter comes from the config file or a flag.

Examples:
    python demo.py --config config/morning.json
    python demo.py --config config/evening.json --from hamra --to dora
    python demo.py --config config/morning.json --save figures/map_morning.png
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt

import services
import viz
from world.city import WEIGHTS


def parse_args() -> argparse.Namespace:
    """Read the command-line flags."""
    p = argparse.ArgumentParser(description="Servees: one Beirut shift, four drivers")
    p.add_argument("--config", default="config/morning.json", help="world config file")
    p.add_argument("--from", dest="start", help="stop id where a route starts, e.g. hamra")
    p.add_argument("--to", dest="goal", help="stop id where a route ends, e.g. dora")
    p.add_argument("--weight", default="min_normal", choices=WEIGHTS,
                   help="what 'shortest' means for --from/--to")
    p.add_argument("--save", help="save the figure to this file instead of only showing it")
    p.add_argument("--no-show", action="store_true", help="do not open a window")
    return p.parse_args()


def main() -> None:
    """Load the world, print a summary, draw the map."""
    args = parse_args()
    config, city = services.load_world(args.config)
    print(f"Loaded '{config.name}': {len(city.ids)} stops, {len(config.roads)} roads")

    route = None
    if args.start and args.goal:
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