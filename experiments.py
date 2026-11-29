"""Regenerate every result of the report from fixed seeds.

    python experiments.py --all       every lens done so far
    python experiments.py --search    Lens 1 only
    python experiments.py --game      Lens 2 only (--games N to change the games per cell)

Each lens writes results/<lens>.csv (one row per run, the columns from the plan),
a text summary, and its figures. Nothing in the report is typed by hand.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # draw to files, never open a window

import services
import viz
from game.alphabeta import alphabeta
from game.expectimax import expectimax
from game.minimax import minimax
from search.checks import report
from search.exhaustive import exhaustive_optimum
from search.heuristics import HEURISTICS
from search.problem import count_reachable, make_problem
from stats import mean_ci

ROOT = Path(__file__).parent
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
COLUMNS = ["lens", "instance", "algo", "heuristic", "expanded", "cost", "seed", "commit"]
SEED = 0                                    # search is deterministic; kept for the common format


def git_commit() -> str:
    """Short hash of the code that produced the results (so every row is traceable)."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write rows with the plan's fixed columns."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_search(config_path: str = "config/morning.json") -> list[str]:
    """Lens 1: every algorithm and heuristic on demo and large; the done-when checks."""
    config, city = services.load_world(config_path)
    commit, instances = git_commit(), ["demo", "large"]
    runs = [("dfs", "-"), ("bfs", "-"), ("ucs", "-")]
    runs += [(a, h) for a in ("greedy", "astar") for h in ("solo", "mst", "max", "sum")]

    rows, timing = [], {}
    for instance in instances:
        for algo, h in runs:
            r = services.solve_search(config, city, instance, algo, h if h != "-" else "max")
            r.update(seed=SEED, commit=commit)
            rows.append(r)
            timing[(instance, algo, r["heuristic"])] = r["seconds"]
    write_csv(RESULTS / "search.csv", rows)

    def find(instance, algo, h="-"):
        return next(r for r in rows if r["instance"] == instance and r["algo"] == algo
                    and r["heuristic"] == h)

    optimum = {i: find(i, "ucs")["cost"] for i in instances}
    lines = [f"Lens 1: search results (commit {commit}). Regenerate: python experiments.py --search", ""]

    lines.append("State space size (reachable states, measured by BFS):")
    sizes = {}
    for name in ("tiny", "demo", "large"):
        p = make_problem(config, city, name)
        sizes[name] = count_reachable(p)
        lines.append(f"  {name:6s} {len(p.riders)} riders: {sizes[name]:>7,} "
                     f"(upper bound 12 x 3^{len(p.riders)} = {12 * 3 ** len(p.riders):,})")

    lines += ["", "Admissibility and consistency (exact h* of every state):"]
    for name in ("tiny", "demo"):
        lines.append(f"  -- {name}")
        lines += ["  " + l for l in report(make_problem(config, city, name), HEURISTICS).splitlines()]

    truth = exhaustive_optimum(make_problem(config, city, "demo"))[0]
    lines += ["", "Done-when checks for Phase 1:"]
    checks = [
        (f"large instance has >= 10,000 reachable states ({sizes['large']:,})", sizes["large"] >= 10_000),
        (f"exhaustive solver, UCS and A* agree on demo ({truth:g} min)",
         truth == optimum["demo"] == find("demo", "astar", "max")["cost"]),
    ]
    for i in instances:
        u, a = find(i, "ucs"), find(i, "astar", "max")
        saving = 1 - a["expanded"] / u["expanded"]
        checks.append((f"{i}: A* (max) cost {a['cost']:g} = UCS cost {u['cost']:g}, "
                       f"{a['expanded']:,} vs {u['expanded']:,} expanded ({saving:.0%} fewer, need >= 50%)",
                       a["cost"] == u["cost"] and saving >= 0.5))
    slowest = max(t for (i, _, _), t in timing.items() if i == "demo")
    checks.append((f"demo instance: slowest algorithm takes {slowest:.2f} s (live demo needs seconds)",
                   slowest < 5))
    lines += [f"  [{'PASS' if ok else 'FAIL'}] {text}" for text, ok in checks]
    (RESULTS / "search_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig = viz.plot_search_expansions(rows, instances, optimum)
    fig.savefig(FIGURES / "search_expansions.png", dpi=150, bbox_inches="tight")
    return lines

# Written down BEFORE the first run (plan, Phase 2). The report shows them next to the results.
PREDICTIONS = {
    ("minimax", "optimal"): "should do best: it plans for exactly this rival",
    ("minimax", "random"): "safe but too cautious: may skip riders the rival would never contest",
    ("expectimax", "optimal"): "at risk: it expects a random rival and can be blocked",
    ("expectimax", "random"): "should do best: its model of the rival is right",
}


def run_game(games: int = 100, config_path: str = "config/morning.json") -> list[str]:
    """Lens 2: the 2 x 2 experiment, the pruning table and the done-when checks."""
    config, city = services.load_world(config_path)
    depth, commit, seeds = config.game.depth, git_commit(), range(games)
    lines = [f"Lens 2: game results (commit {commit}, depth {depth}, {games} games per cell, "
             f"seeds 0-{games - 1}). Regenerate: python experiments.py --game", ""]

    # 1. The 2 x 2 experiment: the SAME seeds (riders, first mover) in all four cells.
    rows, utilities, cells = [], {}, {}
    for driver in ("minimax", "expectimax"):
        for rival in ("optimal", "random"):
            played = services.play_games(config, city, driver, rival, depth, seeds)
            for r in played:
                r["commit"] = commit
            rows += played
            utilities[(driver, rival)] = [r["cost"] for r in played]
            cells[(driver, rival)] = mean_ci(utilities[(driver, rival)])
    write_csv(RESULTS / "game_2x2.csv", rows)

    lines.append("2 x 2 experiment: our fares minus the rival's, thousand LBP (mean +- 95% CI)")
    for (driver, rival), (mean, half) in cells.items():
        wins = sum(u > 0 for u in utilities[(driver, rival)])
        lines.append(f"  {driver:10s} vs {rival:7s} rival: {mean / 1000:+7.0f} +- {half / 1000:4.0f}"
                     f"   (won {wins}/{games})   prediction: {PREDICTIONS[(driver, rival)]}")
    lines.append("Paired difference, minimax - expectimax on the same games:")
    for rival in ("optimal", "random"):
        diff = [a - b for a, b in zip(utilities[("minimax", rival)], utilities[("expectimax", rival)])]
        mean, half = mean_ci(diff)
        verdict = "excludes 0" if abs(mean) > half else "includes 0: not significant"
        lines.append(f"  vs {rival:7s} rival: {mean / 1000:+6.0f} +- {half / 1000:4.0f}  ({verdict})")

    # 2. Pruning: nodes visited from the start of the first 10 games, at depths 2 to 5.
    lines += ["", "Pruning: average nodes visited at the start of 10 games",
              "  depth   minimax   alpha-beta   alpha-beta + ordering   same value"]
    all_equal = True
    for d in (2, 3, 4, 5):
        counts, equal = [0, 0, 0], True
        for s in range(10):
            g = services.game_for(config, city, seed=s)
            results = [minimax(g, g.start, d), alphabeta(g, g.start, d),
                       alphabeta(g, g.start, d, ordering=True)]
            counts = [c + r.nodes for c, r in zip(counts, results)]
            equal &= results[0].value == results[1].value == results[2].value
        all_equal &= equal
        lines.append(f"  {d:5d} {counts[0] / 10:9.0f} {counts[1] / 10:12.0f} {counts[2] / 10:23.0f}"
                     f"   {'yes' if equal else 'NO'}")

    # 3. Speed of one decision at the demo depth (the live demo needs seconds).
    slowest = 0.0
    for s in range(10):
        g = services.game_for(config, city, seed=s)
        for search in (lambda: alphabeta(g, g.start, depth, ordering=True),
                       lambda: expectimax(g, g.start, depth)):
            start = time.perf_counter()
            search()
            slowest = max(slowest, time.perf_counter() - start)

    lines += ["", "Done-when checks for Phase 2:"]
    checks = [
        (f"2 x 2 experiment with {games} games per cell (brief: at least 30)", games >= 30),
        ("alpha-beta (with and without ordering) returns the minimax root value at depths 2-5",
         all_equal),
        (f"slowest single decision at depth {depth}: {slowest:.2f} s (live demo needs seconds)",
         slowest < 5),
    ]
    lines += [f"  [{'PASS' if ok else 'FAIL'}] {text}" for text, ok in checks]
    (RESULTS / "game_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig = viz.plot_game_2x2(cells, games)
    fig.savefig(FIGURES / "game_2x2.png", dpi=150, bbox_inches="tight")
    return lines



def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Regenerate the report's results")
    p.add_argument("--all", action="store_true", help="every lens done so far")
    p.add_argument("--search", action="store_true", help="Lens 1: search")
    p.add_argument("--game", action="store_true", help="Lens 2: the game")
    p.add_argument("--games", type=int, default=100, help="games per cell of the 2 x 2 table")
    args = p.parse_args(argv)
    if not (args.all or args.search or args.game):
        p.error("choose --all or a lens, e.g. --search")
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    start = time.perf_counter()
    if args.all or args.search:
        print("\n".join(run_search()) + "\n")
    if args.all or args.game:
        print("\n".join(run_game(args.games)) + "\n")
    print(f"Done in {time.perf_counter() - start:.1f} s. Results in results/, figures in figures/")
    
if __name__ == "__main__":
    main()