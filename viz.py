"""All matplotlib drawing for the project (maps now; policies and curves later)."""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from world.city import City
from world.config import Config


def draw_map(config: Config, city: City, route: list[str] | None = None) -> Figure:
    """Draw stops and roads; road colour shows jam probability, a route is drawn on top."""
    fig, ax = plt.subplots(figsize=(12, 7))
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
        ax.plot(xs, ys, color="tab:blue", linewidth=7, alpha=0.45, zorder=2, label="shortest route")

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