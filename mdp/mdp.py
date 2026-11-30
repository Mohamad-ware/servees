"""Lens 3: a servees shift as a Markov decision process (S, A, T, R, gamma).

The car no longer knows its riders in advance and roads no longer take a fixed time.

  S      (car stop, destinations of the riders on board). The riders on board are a
         multiset of at most `seats` destinations: 1,820 loads x 12 stops = 21,840 states.
  A      drive to a neighbouring stop, or wait `wait_minutes` where the car is.
  T      a drive takes its normal minutes, or its jam minutes with probability p_jam.
         On arrival, every rider going to that stop gets off. Then, if a seat is free,
         a new rider hails the car with probability 1 - exp(-lambda * minutes / 60)
         (Poisson arrivals at the stop's rate), with a destination drawn from the
         stop's demand. Waiting works the same way, without driving.
  R      one fare per rider dropped off, minus the fuel burnt on the road driven.
  gamma  per MINUTE: a reward tau minutes later is worth gamma^tau now, so a jam
         costs value twice: it delays every future fare and it burns the same fuel.

Simplifications (justified in the report): at most one new rider per stop visit; one
fare per rider (the double "servicein" fare would need the pickup stop in the state);
no rival (that is Lens 2). The arrays are built once, so every sweep of value iteration
is a few numpy operations.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from world.city import City
from world.config import Config


@dataclass
class TabularMDP:
    """Any finite MDP as arrays. For state s and action a, outcome k leads to
    next_state[s, a, k] with probability prob[s, a, k], reward reward[s, a, k],
    and discount[s, a, k] on the value of the next state."""
    next_state: np.ndarray      # (S, A, K) int
    prob: np.ndarray            # (S, A, K) float, sums to 1 over k for every valid (s, a)
    reward: np.ndarray          # (S, A, K) float
    discount: np.ndarray        # (S, A, K) float in (0, 1]
    valid: np.ndarray           # (S, A) bool: which actions exist in which state
    terminal: np.ndarray        # (S,) bool: states whose value is fixed at 0

    @property
    def n_states(self) -> int:
        return self.prob.shape[0]


class ShiftMDP:
    """Builds the arrays of the shift MDP and translates between states and their meaning."""

    def __init__(self, config: Config, city: City, fuel_scale: float = 1.0,
                 jam_scale: float = 1.0) -> None:
        self.config, self.city = config, city
        self.stops = city.ids
        self.seats = config.car.seats
        self.fuel_scale, self.jam_scale = fuel_scale, jam_scale
        # Every load: a sorted tuple of destination indices, at most `seats` long.
        self.loads: list[tuple[int, ...]] = [()]
        for k in range(1, self.seats + 1):
            self.loads += list(itertools.combinations_with_replacement(range(len(self.stops)), k))
        self._load_index = {load: i for i, load in enumerate(self.loads)}
        # Actions: one slot per possible neighbour, plus "wait" in the last slot.
        self.n_actions = max(len(city.neighbours(s)) for s in self.stops) + 1
        self.WAIT = self.n_actions - 1
        self.arrays = self._build()

    # --- states ---------------------------------------------------------------------
    def state(self, stop: str, destinations: tuple[str, ...] = ()) -> int:
        """Index of the state "car at `stop` carrying riders to `destinations`"."""
        load = tuple(sorted(self.stops.index(d) for d in destinations))
        return self.stops.index(stop) * len(self.loads) + self._load_index[load]

    def describe(self, s: int) -> tuple[str, tuple[str, ...]]:
        """(stop, destinations on board) of state index s."""
        stop, load = divmod(s, len(self.loads))
        return self.stops[stop], tuple(self.stops[i] for i in self.loads[load])

    def action_name(self, s: int, a: int) -> str:
        stop, _ = self.describe(s)
        return "wait" if a == self.WAIT else f"drive {self.city.neighbours(stop)[a]}"

    # --- the arrays -----------------------------------------------------------------
    def _build(self) -> TabularMDP:
        cfg, city = self.config, self.city
        gamma, wait = cfg.mdp.gamma_per_minute, cfg.mdp.wait_minutes
        fare = cfg.economics.fare
        fuel_per_km = cfg.car.fuel_L_per_100km / 100 * cfg.economics.fuel_price_per_L * self.fuel_scale
        rate = {d.at: d.lambda_per_hour for d in cfg.demand}
        demand = {d.at: d.destinations for d in cfg.demand}
        S, A = len(self.stops) * len(self.loads), self.n_actions
        K = 2 * (1 + max(len(v) for v in demand.values()))      # 2 durations x (no rider + each destination)
        next_state = np.zeros((S, A, K), dtype=np.int64)
        prob, reward = np.zeros((S, A, K)), np.zeros((S, A, K))
        discount, valid = np.ones((S, A, K)), np.zeros((S, A), dtype=bool)

        for stop in self.stops:
            # What each action does from this stop: (slot, target stop, [(prob, minutes)], fuel cost)
            options = []
            for a, nb in enumerate(city.neighbours(stop)):
                road = city.road(stop, nb)
                p_jam = min(1.0, road.p_jam * self.jam_scale)
                options.append((a, nb, [(1 - p_jam, road.min_normal), (p_jam, road.min_jam)],
                                road.km * fuel_per_km))
            options.append((self.WAIT, stop, [(1.0, wait)], 0.0))

            for load in self.loads:
                s = self.state(stop, tuple(self.stops[i] for i in load))
                for a, target, durations, fuel in options:
                    valid[s, a] = True
                    t = self.stops.index(target)
                    staying = tuple(i for i in load if i != t)          # riders who get off at target
                    gain = (len(load) - len(staying)) * fare - fuel
                    free = self.seats - len(staying)
                    k = 0
                    for p_time, minutes in durations:
                        if p_time == 0:
                            continue
                        p_hail = 1 - math.exp(-rate[target] * minutes / 60) if free > 0 else 0.0
                        outcomes = [(1 - p_hail, staying)]                 # nobody hails the car
                        for dest, p_dest in demand[target].items():        # one rider hails it
                            outcomes.append((p_hail * p_dest, tuple(sorted(staying + (self.stops.index(dest),)))))
                        for p_new, new_load in outcomes:
                            if p_new == 0:
                                continue
                            next_state[s, a, k] = t * len(self.loads) + self._load_index[new_load]
                            prob[s, a, k] = p_time * p_new
                            reward[s, a, k] = gain
                            discount[s, a, k] = gamma ** minutes
                            k += 1
        return TabularMDP(next_state, prob, reward, discount, valid, np.zeros(S, dtype=bool))