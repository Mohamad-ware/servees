"""A window on the four drivers. Matplotlib only: the brief allows no web framework.

    python ui.py
    python ui.py --config config/evening.json
    python demo.py --ui

Buttons along the bottom switch lens. Search, the game and the comparison scene
are the morning (or evening) scene from the plan: empty car at Hamra, a rider at
Cola, a rider at Sassine, the rival next to Cola. The MDP button draws the policy.
The RL button trains a short learner (one seed) so the window stays usable; the
ten-seed figure is what experiments.py --rl writes.
"""
from __future__ import annotations

import argparse
import textwrap

import matplotlib.pyplot as plt
from matplotlib.widgets import Button

import services
import viz
from world.city import City
from world.config import Config


def _wrap(text: str, width: int = 44) -> str:
    """Break a paragraph so it fits the side panel."""
    chunks = [textwrap.fill(part, width) for part in text.split("\n")]
    return "\n\n".join(chunks)


class App:
    """Holds the world and anything expensive we have already computed."""

    def __init__(self, config: Config, city: City) -> None:
        self.config = config
        self.city = city
        self.scene = None
        self.rl = None

    def explain(self, kind: str) -> str:
        """The sentence the side panel shows for this lens."""
        if kind == "map":
            return (f"{self.config.name.capitalize()} shift, car starts at {self.config.car.start}. "
                    "Road colour is the chance of a jam. Dot size is how often riders appear. "
                    "Choose a driver below.")
        self._ensure_scene(with_rl=kind == "rl")
        row = {"search": 0, "game": 1, "mdp": 2, "rl": 3, "compare": None}[kind]
        if row is None:
            parts = [f"{item['driver']}\n{item['decides']}\nMisses: {item['misses']}" for item in self.scene["rows"]]
            return "\n\n".join(parts)
        item = self.scene["rows"][row]
        return f"{item['driver']}\n\n{item['decides']}\n\nMisses: {item['misses']}"

    def _ensure_scene(self, with_rl: bool) -> None:
        """Solve the scene once. RL is optional because its short training takes longer."""
        if with_rl and self.rl is None:
            self.rl = services.train_agent(
                self.config, self.city, episodes=25, mb_episodes=15, seeds=1,
                q_checkpoints=[25], mb_checkpoints=[15], sweep=False, exact=False,
                rollouts=2, rollout_minutes=150, progress=print,
            )
            self.scene = None                      # the old scene had no learner
        if self.scene is None:
            self.scene = services.compare_lenses(self.config, self.city, rl=self.rl, jam_runs=20)

    def paint(self, kind: str, ax) -> None:
        """Draw this lens onto `ax`."""
        if kind == "map":
            viz.draw_map(self.config, self.city, ax=ax)
            return
        self._ensure_scene(with_rl=kind in ("rl", "compare"))
        scene = self.scene
        if kind == "search":
            viz.draw_map(self.config, self.city, scene["search_route"], route_label="A* plan", ax=ax)
            ax.set_title(f"Search: A* delivers both riders in {scene['search_cost']:g} min with no jams")
        elif kind == "game":
            viz.draw_map(self.config, self.city, scene["our_game_route"], scene["rival_game_route"],
                         "our minimax route", ax=ax)
            ax.set_title("Adversarial: minimax against a rival who plays to beat us")
        elif kind == "mdp":
            viz.draw_policy(self.config, self.city, scene["mdp_moves"],
                            "MDP: where an empty car drives from each stop", ax=ax)
        elif kind == "rl":
            target = scene["rl_target"] or self.config.car.start
            viz.draw_comparison(self.config, self.city, scene["search_route"], scene["rival_route"],
                                scene["mdp_target"], target, ax=ax)
            ax.set_title("RL: the model-based action at Hamra, next to the search plan")
        else:
            viz.draw_comparison(self.config, self.city, scene["search_route"], scene["rival_route"],
                                scene["mdp_target"], scene["rl_target"], ax=ax)


def launch(config: Config, city: City) -> None:
    """Open the window and wait until it is closed."""
    app = App(config, city)
    fig = plt.figure(figsize=(14, 8))
    try:
        fig.canvas.manager.set_window_title("Servees")
    except Exception:
        pass                                              # a headless backend has no window title
    ax_map = fig.add_axes([0.05, 0.14, 0.60, 0.78])
    ax_text = fig.add_axes([0.68, 0.14, 0.30, 0.78])
    keep = [ax_map, ax_text]
    buttons = []
    labels = [("Map", "map"), ("Search", "search"), ("Game", "game"),
              ("MDP", "mdp"), ("RL", "rl"), ("Compare", "compare")]

    def show(kind: str) -> None:
        for extra in list(fig.axes):
            if extra not in keep and extra not in buttons:
                extra.remove()
        if kind in ("mdp", "rl", "compare"):
            ax_text.clear()
            ax_text.set_axis_off()
            ax_text.text(0, 0.5, "Working. The MDP solve takes a few seconds.",
                         transform=ax_text.transAxes, va="center", fontsize=11)
            fig.canvas.draw_idle()
            plt.pause(0.05)
        app.paint(kind, ax_map)
        ax_text.clear()
        ax_text.set_axis_off()
        ax_text.text(0, 1, _wrap(app.explain(kind)), transform=ax_text.transAxes,
                     va="top", ha="left", fontsize=9, linespacing=1.35)
        fig.canvas.draw_idle()

    for i, (label, kind) in enumerate(labels):
        axis = fig.add_axes([0.05 + i * 0.155, 0.03, 0.14, 0.06])
        button = Button(axis, label)
        button.on_clicked(lambda _event, name=kind: show(name))
        buttons.append(axis)
    show("map")
    plt.show()


def main(argv: list[str] | None = None) -> None:
    """Load a config and open the window."""
    parser = argparse.ArgumentParser(description="Servees UI")
    parser.add_argument("--config", default="config/morning.json")
    args = parser.parse_args(argv)
    config, city = services.load_world(args.config)
    launch(config, city)


if __name__ == "__main__":
    main()
