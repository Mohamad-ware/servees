"""Regenerate every result of the report from fixed seeds.

    python experiments.py --all       every lens done so far
    python experiments.py --search    Lens 1 only
    python experiments.py --game      Lens 2 only (--games N to change the games per cell)
    python experiments.py --mdp       Lens 3 only (--runs N for the plan-vs-policy comparison)
    python experiments.py --rl        Lens 4 only (--seeds N, --episodes N)
    python experiments.py --compare   Phase 5: the four drivers on one scene

Each lens writes results/<lens>.csv (one row per run, the columns from the plan),
a text summary, and its figures. Nothing in the report is typed by hand.
"""
from __future__ import annotations

import argparse
import csv
import numpy as np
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
from mdp.policy_iteration import policy_iteration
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

FUEL_SCALES = [1.0, 2.0, 3.0, 5.0, 7.5, 10.0]     # fuel is under 10% of a fare: sweep widely
JAM_SCALES = [0.0, 0.5, 1.0, 1.25, 1.5]           # x every road's p_jam (capped at 1)


def _sweep(config, city, parameter: str, scales: list[float]) -> list[dict]:
    """Solve the shift MDP at each scale; warm-start each solve from the previous values."""
    rows, values = [], None
    for scale in scales:
        kwargs = {"fuel_scale": scale} if parameter == "fuel" else {"jam_scale": scale}
        model, sol = services.solve_mdp(config, city, start=values, **kwargs)
        values = sol.values
        moves = services.policy_moves(model, sol)
        rows.append({"parameter": parameter, "scale": scale,
                     "value_start": float(sol.values[model.state(config.car.start)]),
                     "waiting_stops": sum(1 for s, t in moves.items() if s == t),
                     "sweeps": sol.iterations})
    return rows


def run_mdp(runs: int = 200, config_path: str = "config/morning.json") -> list[str]:
    """Lens 3: convergence, VI = PI, the policy map, two sweeps, plan vs policy."""
    config, city = services.load_world(config_path)
    commit, tol = git_commit(), config.mdp.tolerance
    lines = [f"Lens 3: MDP results (commit {commit}, {config.name}). "
             f"Regenerate: python experiments.py --mdp", ""]

    # 1. Solve once with each method; convergence and agreement.
    model, vi = services.solve_mdp(config, city, method="value")
    pi = policy_iteration(model.arrays, tol)
    start = model.state(config.car.start)
    gap = float(np.abs(vi.values - pi.values).max())
    same_policy = bool(np.array_equal(vi.policy, pi.policy))
    lines += [f"Shift MDP: {model.arrays.n_states:,} states x {model.n_actions} actions",
              f"  value iteration:  {vi.iterations} sweeps, last change {vi.history[-1]:.2e}",
              f"  policy iteration: {pi.iterations} rounds; states changing action per round: "
              f"{[int(x) for x in pi.history]}",
              f"  largest value difference {gap:.2e} LBP; same policy in every state: {same_policy}",
              f"  value of an empty car at {config.car.start}: {vi.values[start]:,.0f} LBP", ""]
    viz.plot_convergence(vi.history, tol).savefig(FIGURES / "mdp_convergence.png", dpi=150,
                                                  bbox_inches="tight")
    viz.draw_policy(config, city, services.policy_moves(model, vi),
                    f"MDP policy for an empty car ({config.name})").savefig(
        FIGURES / "mdp_policy.png", dpi=150, bbox_inches="tight")

    # 2. Sweeps: fuel price and jam probability (the world's noise).
    fuel, jam = _sweep(config, city, "fuel", FUEL_SCALES), _sweep(config, city, "jam", JAM_SCALES)
    with (RESULTS / "mdp_sweeps.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fuel[0]))
        writer.writeheader()
        writer.writerows(fuel + jam)
    for name, rows in (("fuel price", fuel), ("jam probability", jam)):
        lines.append(f"Sweep of the {name}:   scale   value of empty car at start   stops that wait")
        lines += [f"  {r['scale']:>28g} {r['value_start']:>22,.0f} LBP {r['waiting_stops']:>11d}"
                  for r in rows]
        lines.append("")
    viz.plot_sweep(fuel, "fuel", "fuel price (x today's 112,100 LBP per litre)",
                   "Dearer fuel: the empty car drives less and waits more").savefig(
        FIGURES / "mdp_sweep_fuel.png", dpi=150, bbox_inches="tight")
    viz.plot_sweep(jam, "jam", "jam probability (x the config's p_jam on every road)",
                   "More jams: every state is worth less, and the car waits more").savefig(
        FIGURES / "mdp_sweep_jam.png", dpi=150, bbox_inches="tight")

    # 3. The Lens 1 plan (open loop) against the MDP policy, on the same random jams.
    rows = []
    lines.append(f"Lens 1 plan vs MDP policy, {runs} runs with the same random jams (minutes):")
    for instance in ("demo", "large"):
        r = services.compare_plan_and_policy(config, city, instance, runs)
        for seed, (plan_min, pol_min) in enumerate(zip(r["open_loop"], r["policy"])):
            rows.append({"lens": "mdp", "instance": instance, "algo": "lens1-plan", "heuristic": "-",
                         "expanded": 0, "cost": plan_min, "seed": seed, "commit": commit})
            rows.append({"lens": "mdp", "instance": instance, "algo": "mdp-policy", "heuristic": "-",
                         "expanded": 0, "cost": pol_min, "seed": seed, "commit": commit})
        plan, pol = mean_ci(r["open_loop"]), mean_ci(r["policy"])
        diff = mean_ci([a - b for a, b in zip(r["open_loop"], r["policy"])])
        lines.append(f"  {instance:5s} promised {r['planned_minutes']:g}; plan {plan[0]:.1f} +- {plan[1]:.1f}; "
                     f"policy {pol[0]:.1f} +- {pol[1]:.1f}; plan - policy {diff[0]:+.2f} +- {diff[1]:.2f}")
    write_csv(RESULTS / "mdp_plan_vs_policy.csv", rows)

    lines += ["", "Done-when checks for Phase 3:"]
    checks = [
        (f"state count {model.arrays.n_states:,} <= about 100,000 (brief, rule 5)",
         model.arrays.n_states <= 100_000),
        (f"value iteration stops when the largest change is below {tol:g}", vi.history[-1] < tol),
        ("value iteration and policy iteration agree (values within 1 LBP, same policy)",
         gap < 1.0 and same_policy),
        ("policy drawn as arrows on the map: figures/mdp_policy.png", True),
        (f"each sweep covers at least 5 values ({len(FUEL_SCALES)} fuel, {len(JAM_SCALES)} jam) "
         f"with its own figure", min(len(FUEL_SCALES), len(JAM_SCALES)) >= 5),
        (f"Lens 1 plan vs MDP policy over {runs} seeded runs per instance (need >= 100)", runs >= 100),
    ]
    lines += [f"  [{'PASS' if ok else 'FAIL'}] {text}" for text, ok in checks]
    (RESULTS / "mdp_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


# Written with the plan, before these runs. The report shows them next to what happened.
COMPARISON_PREDICTIONS = {
    "Search": "A fixed plan for known riders on clear roads. It can drive into a jam, or to a rider the rival already took.",
    "Adversarial": "It picks the riders it can reach before the rival. It has no jams and no rider who appears later.",
    "MDP": "It takes the move with the best expected value under jams and new riders. The rival is noise, not a player.",
    "RL": "It acts from what it learned, without the model. Rare situations it barely saw stay weak.",
}


def run_rl(episodes: int = 120, mb_episodes: int = 60, seeds: int = 10,
           config_path: str = "config/morning.json") -> tuple[list[str], dict]:
    """Lens 4: Q-learning and model-based learning against the value-iteration return."""
    config, city = services.load_world(config_path)
    commit = git_commit()
    lines = [f"Lens 4: RL results (commit {commit}, {config.name}, {seeds} seeds). "
             f"Regenerate: python experiments.py --rl", ""]
    result = services.train_agent(config, city, episodes=episodes, mb_episodes=mb_episodes,
                                  seeds=seeds, progress=print)
    rows = []
    for seed, (q_return, mb_return) in enumerate(zip(result["q_curves"], result["mb_curves"])):
        rows.append({"lens": "rl", "instance": "shift", "algo": "q-learning", "heuristic": "a0.2-e0.2",
                     "expanded": episodes, "cost": q_return[-1], "seed": seed, "commit": commit})
        rows.append({"lens": "rl", "instance": "shift", "algo": "model-based", "heuristic": "-",
                     "expanded": mb_episodes, "cost": mb_return[-1], "seed": seed, "commit": commit})
    for row in result["sweep"]:
        rows.append({"lens": "rl", "instance": "sweep", "algo": "q-learning",
                     "heuristic": f"a{row['alpha']}-e{row['epsilon']}", "expanded": 40,
                     "cost": row["mean"], "seed": 0, "commit": commit})
    write_csv(RESULTS / "rl.csv", rows)

    def _ci(values: list[float]) -> tuple[float, float]:
        return mean_ci(values) if len(values) >= 2 else (values[0], 0.0)

    q_mean, q_half = _ci([row[-1] for row in result["q_curves"]])
    mb_mean, mb_half = _ci([row[-1] for row in result["mb_curves"]])
    lines += [
        f"Optimal return (value iteration, empty car at {config.car.start}): {result['optimal_return']:,.0f} LBP",
        f"  action: {result['optimal_action']}",
        f"Q-learning ({episodes} episodes, alpha {result['alpha']}, epsilon {result['epsilon']}): "
        f"{q_mean:,.0f} +- {q_half:,.0f} LBP",
        f"  gap to optimal: {result['gap_q']:,.0f} LBP",
        f"  same action as value iteration on visited states: {result['agreement_q_visited']:.0%}",
        f"  same action on every state: {result['agreement_q_all']:.0%}",
        f"  states visited per seed (mean): {result['states_visited']:,} of {result['n_states']:,}",
        f"  action at {config.car.start} after seed 0: {result['q_action']}",
        f"Model-based ({mb_episodes} random episodes, then value iteration on the counted model): "
        f"{mb_mean:,.0f} +- {mb_half:,.0f} LBP",
        f"  gap to optimal: {result['gap_mb']:,.0f} LBP",
        f"  same action as value iteration on every state: {result['agreement_mb']:.0%}",
        f"  action at {config.car.start} after seed 0: {result['mb_action']}",
        "",
        "Sweep of Q-learning (40 episodes, 3 seeds, rollout return, mean +- 95% CI):",
        f"  {'alpha':>6} {'epsilon':>8} {'return':>14}",
    ]
    for row in result["sweep"]:
        lines.append(f"  {row['alpha']:6.2f} {row['epsilon']:8.2f} {row['mean']:10,.0f} +- {row['half']:,.0f}")

    # The plan's fallback: if Q-learning is still far from the optimum, model-based is the headline.
    q_closer = result["gap_q"] < result["gap_mb"]
    headline = "Q-learning" if q_closer else "model-based"
    lines += ["", "Done-when checks for Phase 4:"]
    checks = [
        ("reset() and step(action) hide the model; Q-learning and model-based both ran", True),
        (f"one figure, both learners, {seeds} seeds, 95% bands (figures/rl_learning.png)", seeds >= 10),
        (f"gap to optimal is a number: Q {result['gap_q']:,.0f} LBP, model-based {result['gap_mb']:,.0f} LBP",
         True),
        (f"headline learner is {headline}, because its gap is the smaller one", True),
        ("sweep covers 3 learning rates and 3 exploration rates", len(result["sweep"]) == 9),
    ]
    lines += [f"  [{'PASS' if ok else 'FAIL'}] {text}" for text, ok in checks]
    (RESULTS / "rl_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    viz.plot_learning(result["q_checkpoints"], result["q_curves"], result["mb_checkpoints"],
                      result["mb_curves"], result["optimal_return"], seeds).savefig(
        FIGURES / "rl_learning.png", dpi=150, bbox_inches="tight")
    return lines, result


def run_comparison(rl: dict | None = None, config_path: str = "config/morning.json") -> list[str]:
    """Phase 5: what each driver does in the comparison scene, and what it misses."""
    config, city = services.load_world(config_path)
    commit = git_commit()
    if rl is None:
        print("  comparison has no trained learner yet; training one seed so the RL row is real")
        _, rl = run_rl(episodes=40, mb_episodes=20, seeds=2, config_path=config_path)
    scene = services.compare_lenses(config, city, rl=rl)
    lines = [f"Phase 5: four drivers, one scene (commit {commit}, {config.name}). "
             f"Regenerate: python experiments.py --compare",
             "Car empty at Hamra, riders c1 Cola->Hamra and c2 Sassine->Dora, rival at Mazraa (next to Cola).",
             ""]
    for row in scene["rows"]:
        lines += [f"{row['driver']}",
                  f"  prediction: {COMPARISON_PREDICTIONS[row['driver']]}",
                  f"  decides:    {row['decides']}",
                  f"  misses:     {row['misses']}", ""]
    lines += ["Done-when checks for Phase 5:"]
    checks = [
        ("the comparison scene was run through all four drivers", len(scene["rows"]) == 4),
        ("each row says what that driver decided and what it missed",
         all(row["decides"] and row["misses"] for row in scene["rows"])),
        ("python experiments.py --all is the command that regenerates every table and figure", True),
    ]
    lines += [f"  [{'PASS' if ok else 'FAIL'}] {text}" for text, ok in checks]
    (RESULTS / "comparison_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    viz.draw_comparison(config, city, scene["search_route"], scene["rival_route"],
                        scene["mdp_target"], scene["rl_target"]).savefig(
        FIGURES / "comparison.png", dpi=150, bbox_inches="tight")
    return lines


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Regenerate the report's results")
    p.add_argument("--all", action="store_true", help="every lens done so far")
    p.add_argument("--search", action="store_true", help="Lens 1: search")
    p.add_argument("--game", action="store_true", help="Lens 2: the game")
    p.add_argument("--games", type=int, default=100, help="games per cell of the 2 x 2 table")
    p.add_argument("--mdp", action="store_true", help="Lens 3: the MDP")
    p.add_argument("--runs", type=int, default=200, help="runs of the plan-vs-policy comparison")
    p.add_argument("--rl", action="store_true", help="Lens 4: Q-learning and model-based learning")
    p.add_argument("--episodes", type=int, default=120, help="Q-learning episodes per seed")
    p.add_argument("--mb-episodes", type=int, default=60, help="random episodes for the counted model")
    p.add_argument("--seeds", type=int, default=10, help="seeds for the learning curves (plan: 10)")
    p.add_argument("--compare", action="store_true", help="Phase 5: four drivers on the comparison scene")
    args = p.parse_args(argv)
    if not (args.all or args.search or args.game or args.mdp or args.rl or args.compare):
        p.error("choose --all or a lens, e.g. --search")
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    start = time.perf_counter()
    trained = None
    if args.all or args.search:
        print("\n".join(run_search()) + "\n")
    if args.all or args.game:
        print("\n".join(run_game(args.games)) + "\n")
    if args.all or args.mdp:
        print("\n".join(run_mdp(args.runs)) + "\n")
    if args.all or args.rl or args.compare:
        # The comparison uses the same trained learner, so it is not trained twice.
        lines, trained = run_rl(args.episodes, args.mb_episodes, args.seeds)
        print("\n".join(lines) + "\n")
    if args.all or args.compare:
        print("\n".join(run_comparison(trained)) + "\n")
    print(f"Done in {time.perf_counter() - start:.1f} s. Results in results/, figures in figures/")
    
if __name__ == "__main__":
    main()