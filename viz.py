"""All matplotlib drawing for the project (maps now; policies and curves later)."""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from stats import mean_ci
from world.city import City
from world.config import Config


def draw_map(config: Config, city: City, route: list[str] | None = None,
             rival_route: list[str] | None = None, route_label: str = "shortest route",
             ax: Axes | None = None) -> Figure:
    """Draw stops and roads; road colour shows jam probability, routes are drawn on top.

    Pass `ax` to draw into an existing window (the UI). Otherwise a new figure is made.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 7))
    else:
        fig = ax.figure
        ax.clear()
    cmap = plt.get_cmap("RdYlGn_r")            # green = rarely jammed, red = often jammed

    # 1. Roads: one line each, coloured by p_jam, labelled with normal minutes.
    for r in config.roads:
        (x1, y1), (x2, y2) = city.coords[r.a], city.coords[r.b]
        ax.plot([x1, x2], [y1, y2], color=cmap(r.p_jam), linewidth=3, zorder=1)
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, f"{r.min_normal:g}'",
                fontsize=8, ha="center", va="center", zorder=3,
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.8})

    # 2. Route (optional): a thick blue line through its stops.
    if route:
        xs = [city.coords[s][0] for s in route]
        ys = [city.coords[s][1] for s in route]
        ax.plot(xs, ys, color="tab:blue", linewidth=7, alpha=0.45, zorder=2, label=route_label)
    if rival_route:
        xs = [city.coords[s][0] for s in rival_route]
        ys = [city.coords[s][1] for s in rival_route]
        ax.plot(xs, ys, color="tab:purple", linewidth=4, alpha=0.6, zorder=2, linestyle="--",
                label="rival's route")

    # 3. Stops: dot size grows with passenger rate, so busy hubs stand out.
    rate = {d.at: d.lambda_per_hour for d in config.demand}
    for sid in city.ids:
        x, y = city.coords[sid]
        size = 60 + 40 * rate.get(sid, 0.0)
        colour = "gold" if sid == config.car.start else "black"
        ax.scatter([x], [y], s=size, color=colour, edgecolor="black", zorder=4)
        ax.annotate(city.names[sid], (x, y), xytext=(0, 9), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, zorder=5,
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85})

    _finish(ax, config, cmap)
    return fig


def _finish(ax: Axes, config: Config, cmap) -> None:
    """Title, colour bar, equal-distance scaling and labels."""
    # 1 degree of longitude is shorter than 1 degree of latitude at Beirut's latitude.
    mean_lat = sum(loc.lat for loc in config.locations) / len(config.locations)
    ax.set_aspect(1 / math.cos(math.radians(mean_lat)))
    ax.set_title(f"Servees map: {config.name} (shift starts {config.shift.start})")
    ax.set_xlabel("longitude\n(numbers on roads = minutes without a jam; "
                  "dot size = passengers per hour; gold = car start)")
    ax.set_ylabel("latitude")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    ax.figure.colorbar(sm, ax=ax, shrink=0.7, label="probability of a jam")
    ax.margins(x=0.06, y=0.15)                 # room for labels at the edges
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper right")



#  Lens 1: search
OPTIMAL_COLOUR = "#257de0"        # blue: the run returned the optimal cost
NOT_OPTIMAL_COLOUR = "#9c9c9c"    # grey + hatching: it did not (never colour alone)


def plot_search_expansions(rows: list[dict], instances: list[str], optimum: dict[str, float]) -> Figure:
    """Expanded states per algorithm, one panel per instance, log scale.

    A bar is blue when that run found the optimal cost, grey and hatched when it did not.
    """
    fig, axes = plt.subplots(1, len(instances), figsize=(12, 5.2), sharey=True)
    for ax, instance in zip(axes, instances):
        runs = [r for r in rows if r["instance"] == instance]
        labels = [r["algo"] if r["heuristic"] == "-" else f"{r['algo']} ({r['heuristic']})" for r in runs]
        values = [int(r["expanded"]) for r in runs]
        good = [float(r["cost"]) == optimum[instance] for r in runs]
        y = list(range(len(runs)))[::-1]                     # first run at the top
        for yi, v, ok in zip(y, values, good):
            ax.barh(yi, v, height=0.6, color=OPTIMAL_COLOUR if ok else NOT_OPTIMAL_COLOUR,
                    hatch=None if ok else "///", edgecolor="white", linewidth=0)
        for yi, v, r in zip(y, values, runs):               # value at the bar's tip
            ax.text(v * 1.12, yi, f"{v:,}  ·  {float(r['cost']):g} min", va="center",
                    fontsize=8.5, color="#191919")
        ax.set_xscale("log")
        ax.set_xlim(10, max(values) * 12)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_yticks(y, labels)
        ax.set_title(f"{instance}: optimum {optimum[instance]:g} min", fontsize=11, loc="left")
        ax.set_xlabel("states expanded (log scale)")
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=OPTIMAL_COLOUR),
               plt.Rectangle((0, 0), 1, 1, facecolor=NOT_OPTIMAL_COLOUR, hatch="///", edgecolor="white")]
    fig.legend(handles, ["returns the optimal cost", "does not"], loc="upper right", frameon=False,
               ncols=2, fontsize=9)
    fig.suptitle("A* with h_max finds the optimum while expanding 99% fewer states than UCS",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig



# ---------------------------------------------------------------- Lens 2: the game
DRIVER_COLOURS = {"minimax": "#257de0", "expectimax": "#f47230"}   # blue, orange


def plot_game_2x2(cells: dict[tuple[str, str], tuple[float, float]], games: int) -> Figure:
    """Mean utility (thousand LBP) with its 95% interval, per rival and per driver."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    rivals = ["optimal", "random"]
    names = {"optimal": "rival plays to beat us", "random": "rival moves at random"}
    for k, driver in enumerate(["minimax", "expectimax"]):
        for i, rival in enumerate(rivals):
            mean, half = cells[(driver, rival)]
            x = i + (k - 0.5) * 0.28                           # the two drivers side by side
            ax.errorbar(x, mean / 1000, yerr=half / 1000, fmt="o", markersize=8, capsize=6,
                        color=DRIVER_COLOURS[driver], elinewidth=2,
                        label=driver if i == 0 else None)
            ax.text(x + 0.05, mean / 1000, f"{mean / 1000:+,.0f}k", va="center", fontsize=9,
                    color="#191919")
    ax.axhline(0, color="#9c9c9c", linewidth=1)
    ax.set_xticks(range(len(rivals)), [names[r] for r in rivals])
    ax.set_xlim(-0.6, len(rivals) - 0.4)
    ax.set_ylabel("our fares minus the rival's (thousand LBP)")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(title="our driver", frameon=False, loc="upper left")
    ax.set_title("Expectimax earns more against a random rival; against a rival who plays\n"
                 f"to beat us, both drivers lose (mean and 95% interval, {games} games per cell)",
                 fontsize=11, loc="left")
    fig.tight_layout()
    return fig



# ---------------------------------------------------------------- Lens 3: the MDP
def draw_policy(config: Config, city: City, actions: dict[str, str], title: str,
                ax: Axes | None = None) -> Figure:
    """The map with one arrow per stop: where the MDP policy drives from there.

    `actions` maps each stop to the stop it drives to, or to itself when the policy waits
    (drawn as a ring around the stop)."""
    fig = draw_map(config, city, ax=ax)
    ax = fig.axes[0] if ax is None else ax
    for stop, target in actions.items():
        x, y = city.coords[stop]
        if target == stop:                                   # wait here
            ax.scatter([x], [y], s=520, facecolors="none", edgecolors="#f47230", linewidths=2.5,
                       zorder=6)
            continue
        tx, ty = city.coords[target]
        ax.annotate("", xy=(x + 0.7 * (tx - x), y + 0.7 * (ty - y)), xytext=(x, y), zorder=6,
                    arrowprops={"arrowstyle": "-|>", "color": "#257de0", "lw": 2.5,
                                "mutation_scale": 18})
    handles = [plt.Line2D([], [], color="#257de0", lw=2.5, marker=">", label="drive towards"),
               plt.Line2D([], [], color="#f47230", lw=0, marker="o", markersize=12,
                          markerfacecolor="none", markeredgewidth=2.5, label="wait here")]
    ax.legend(handles=handles, loc="upper right")
    ax.set_title(title)
    return fig


def plot_convergence(history: list[float], tolerance: float) -> Figure:
    """Largest value change per sweep of value iteration, on a log scale, down to the tolerance."""
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(range(1, len(history) + 1), history, color="#257de0", linewidth=2)
    ax.axhline(tolerance, color="#9c9c9c", linewidth=1, linestyle="--")
    ax.text(len(history) * 0.75, tolerance * 3, f"stop below {tolerance:g}", ha="right",
            fontsize=9, color="#666666")
    ax.set_yscale("log")
    ax.set_xlabel("sweep of value iteration")
    ax.set_ylabel("largest change of any value (LBP, log scale)")
    ax.grid(color="#e6e6e6", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"Value iteration converges geometrically: {len(history)} sweeps to "
                 f"reach {tolerance:g}", fontsize=11, loc="left")
    fig.tight_layout()
    return fig



def plot_sweep(rows: list[dict], parameter: str, label: str, finding: str) -> Figure:
    """One sweep, two panels sharing the x axis: the value of the start state, and how many
    stops an empty car waits at. Two measures with different units -> two panels, not two axes."""
    xs = [r["scale"] for r in rows]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    left.plot(xs, [r["value_start"] / 1000 for r in rows], marker="o", color="#257de0", linewidth=2)
    left.set_ylabel("value of an empty car at the start (thousand LBP)")
    right.plot(xs, [r["waiting_stops"] for r in rows], marker="o", color="#257de0", linewidth=2)
    right.set_ylabel("stops where an empty car waits (of 12)")
    right.set_ylim(0, 12.5)
    for ax in (left, right):
        ax.set_xlabel(label)
        ax.grid(color="#e6e6e6", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(finding, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def _band(curves: list[list[float]], index: int) -> tuple[float, float]:
    """Mean and 95% half-width across seeds at one checkpoint. One seed has no interval."""
    column = [row[index] for row in curves]
    if len(column) < 2:
        return column[0], 0.0
    return mean_ci(column)


def plot_learning(q_x: list[int], q_curves: list[list[float]], mb_x: list[int],
                  mb_curves: list[list[float]], optimal: float, seeds: int) -> Figure:
    """Both learners against the value-iteration return. Bands are 95% across seeds."""
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    series = (
        (q_x, q_curves, "#f47230", "Q-learning"),
        (mb_x, mb_curves, "#257de0", "model-based"),
    )
    for xs, curves, color, label in series:
        means, halves = [], []
        for i in range(len(xs)):
            mean, half = _band(curves, i)
            means.append(mean / 1000)
            halves.append(half / 1000)
        ax.plot(xs, means, color=color, marker="o", linewidth=2, label=label)
        low = [m - h for m, h in zip(means, halves)]
        high = [m + h for m, h in zip(means, halves)]
        ax.fill_between(xs, low, high, color=color, alpha=0.18)
    ax.axhline(optimal / 1000, color="#191919", linestyle="--", linewidth=1.2,
               label="value iteration")
    ax.set_xlabel("episodes of experience")
    ax.set_ylabel("return from an empty car at Hamra (thousand LBP)")
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title(f"Model-based learning reuses value iteration on a counted model; "
                 f"Q-learning does not see the model\n({seeds} seeds, band = 95% interval)",
                 fontsize=11, loc="left")
    fig.tight_layout()
    return fig


def _arrow(ax: Axes, city: City, origin: str, target: str, color: str, label: str) -> None:
    """One arrow on the map, from a stop toward another (or a ring, when the action is to wait)."""
    x, y = city.coords[origin]
    if target == origin:
        ax.scatter([x], [y], s=520, facecolors="none", edgecolors=color, linewidths=2.5, zorder=6,
                   label=label)
        return
    tx, ty = city.coords[target]
    ax.annotate("", xy=(x + 0.72 * (tx - x), y + 0.72 * (ty - y)), xytext=(x, y), zorder=6,
                arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2.4, "mutation_scale": 16})
    ax.plot([], [], color=color, lw=2.4, label=label)       # so the arrow shows up in the legend


def draw_comparison(config: Config, city: City, search_route: list[str], rival_route: list[str],
                    mdp_target: str, rl_target: str | None, ax: Axes | None = None) -> Figure:
    """The comparison scene: the search plan, the rival's path, and the MDP and RL first moves."""
    fig = draw_map(config, city, search_route, rival_route, "search plan", ax=ax)
    axes = ax if ax is not None else fig.axes[0]
    start = config.car.start
    _arrow(axes, city, start, mdp_target, "#f47230", "MDP from " + start)
    if rl_target is not None:
        _arrow(axes, city, start, rl_target, "#1a7f37", "RL (model-based) from " + start)
    handles, labels = axes.get_legend_handles_labels()
    axes.legend(handles, labels, loc="upper right", fontsize=8)
    axes.set_title("Comparison scene: empty car at Hamra, riders at Cola and Sassine, rival near Cola")
    return fig