"""Regenerate every result of the report from fixed seeds.

    python experiments.py --all       every lens done so far
    python experiments.py --search    Lens 1 only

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
from search.checks import report
from search.exhaustive import exhaustive_optimum
from search.heuristics import HEURISTICS
from search.problem import count_reachable, make_problem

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


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Regenerate the report's results")
    p.add_argument("--all", action="store_true", help="every lens done so far")
    p.add_argument("--search", action="store_true", help="Lens 1: search")
    args = p.parse_args(argv)
    if not (args.all or args.search):
        p.error("choose --all or a lens, e.g. --search")
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    start = time.perf_counter()
    if args.all or args.search:
        print("\n".join(run_search()))
    print(f"\nDone in {time.perf_counter() - start:.1f} s. "
          "Wrote results/search.csv, results/search_summary.txt, figures/search_expansions.png")


if __name__ == "__main__":
    main()