"""Model-based learning: estimate the unknown probabilities, then reuse value iteration.

The driver already knows the map: which roads exist, how long they take when they
are clear and when they are jammed, and the fare. What is hidden, and what we
estimate from the transitions step() returns, is
  p_jam   on each road,        counted from the trips that took the jam time
  lambda  at each stop,        fit to how often a free seat was taken
  the mix of destinations      counted from the riders who did hail
We then build a ShiftMDP from those estimates and solve it with the Phase 3
value iteration. No probability is read off the true model.
"""
from __future__ import annotations

import math
from dataclasses import replace

from mdp.mdp import ShiftMDP
from mdp.value_iteration import Solution, value_iteration
from world.city import City
from world.config import Config, validate


class Experience:
    """Counts collected from one driver's own trips."""

    def __init__(self) -> None:
        self.drives: dict[frozenset[str], list[int]] = {}    # road -> [clear trips, jammed trips]
        self.hails: dict[str, list[tuple[float, int]]] = {}  # stop -> (minutes waited with a free seat, hailed?)
        self.destinations: dict[str, dict[str, int]] = {}    # stop -> destination -> how many riders

    def add(self, info: dict, city: City) -> None:
        """One transition the driver actually lived through."""
        origin, arrived = info["stop"], info["arrived"]
        if origin != arrived:                                   # a drive, not a wait
            road = city.road(origin, arrived)
            gap_jam = abs(info["minutes"] - road.min_jam)
            gap_clear = abs(info["minutes"] - road.min_normal)
            jammed = gap_jam < gap_clear                        # the time tells us which one happened
            key = frozenset((origin, arrived))
            counts = self.drives.setdefault(key, [0, 0])
            counts[1 if jammed else 0] += 1
        if info["free_seats"] > 0:                              # a full car cannot tell us the hail rate
            self.hails.setdefault(arrived, []).append((info["minutes"], 0 if info["hailed"] is None else 1))
        if info["hailed"] is not None:
            per_stop = self.destinations.setdefault(arrived, {})
            per_stop[info["hailed"]] = per_stop.get(info["hailed"], 0) + 1

    @property
    def steps(self) -> int:
        return sum(sum(c) for c in self.drives.values()) + sum(len(v) for v in self.hails.values())


def estimate_lambda(observations: list[tuple[float, int]]) -> float:
    """Passenger rate per hour that best matches the hails we saw.

    A visit of t minutes hails with probability 1 - exp(-lambda * t / 60), and at most
    one rider boards (the MDP's own rule). We pick lambda on a grid by that likelihood.
    No observations -> 0, which is a prior, not a number copied from the config.
    """
    if not observations or sum(hailed for _, hailed in observations) == 0:
        return 0.0

    def negative_log_likelihood(lam: float) -> float:
        loss = 0.0
        for minutes, hailed in observations:
            p = 1.0 - math.exp(-lam * minutes / 60.0)
            p = min(max(p, 1e-9), 1.0 - 1e-9)                  # log(0) is not a likelihood
            loss -= hailed * math.log(p) + (1 - hailed) * math.log(1.0 - p)
        return loss

    best, best_loss = 0.0, negative_log_likelihood(0.0)
    lam = 0.25
    while lam <= 30.0:                                         # busier than any stop in the config
        loss = negative_log_likelihood(lam)
        if loss < best_loss:
            best, best_loss = lam, loss
        lam += 0.25
    return best


def estimate_config(config: Config, experience: Experience) -> Config:
    """A config whose p_jam, lambda and destination mix are the counts above.

    Roads we never drove keep p_jam = 1/2 (one pseudo-count each way). Destinations
    we never saw keep one pseudo-count, so the probabilities still sum to 1.
    Durations, fares and the map are unchanged.
    """
    roads = []
    for road in config.roads:
        clear, jammed = experience.drives.get(frozenset((road.a, road.b)), [0, 0])
        p_jam = (jammed + 1) / (clear + jammed + 2)            # Laplace, stays inside (0, 1)
        roads.append(replace(road, p_jam=p_jam))

    demand = []
    for stop in config.demand:
        lam = estimate_lambda(experience.hails.get(stop.at, []))
        seen = experience.destinations.get(stop.at, {})
        weights = {dest: seen.get(dest, 0) + 1 for dest in stop.destinations}
        total = sum(weights.values())
        demand.append(replace(stop, lambda_per_hour=lam, destinations={d: w / total for d, w in weights.items()}))

    learned = replace(config, roads=tuple(roads), demand=tuple(demand))
    validate(learned)
    return learned


def solve_learned(config: Config, experience: Experience, tolerance: float,
                  start=None) -> tuple[ShiftMDP, Solution, Config]:
    """Value iteration on the model the counts imply. `start` warm-starts the values."""
    learned = estimate_config(config, experience)
    model = ShiftMDP(learned, City(learned))
    solution = value_iteration(model.arrays, tolerance, start=start)
    return model, solution, learned


def collect(model: ShiftMDP, shift_minutes: float, episodes: int, seed: int,
            into: Experience | None = None) -> Experience:
    """Drive at random for `episodes` episodes and record what happens. Random, so every road is seen."""
    from rl.env import ShiftEnv

    experience = Experience() if into is None else into
    env = ShiftEnv(model, shift_minutes, seed)
    for _ in range(episodes):
        env.reset()
        over = False
        while not over:
            legal = env.legal()
            action = int(legal[int(env.rng.integers(len(legal)))])
            _, _, over, info = env.step(action)
            experience.add(info, model.city)
    return experience
