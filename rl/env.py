"""Lens 4: the shift MDP behind reset() and step(action).

The agent sees which state it is in and the reward it just got. It does not see
the probabilities, the jam rates or the passenger rates. Those stay inside this
file. A fare is paid only when a rider gets off, the same rule as the MDP, so
picking a rider up and never delivering them earns nothing.
"""
from __future__ import annotations

import math

import numpy as np

from mdp.mdp import ShiftMDP


class ShiftEnv:
    """One infinite-horizon shift, sampled from the true model, cut off after the shift length.

    The cutoff is only so an episode ends. It is not a terminal state of the MDP:
    the discount keeps running, and a learner may still bootstrap at the last step.
    """

    def __init__(self, model: ShiftMDP, shift_minutes: float, seed: int | None = None) -> None:
        self.model = model
        self.shift_minutes = shift_minutes
        self.rng = np.random.default_rng(seed)
        self.state = 0
        self.minutes = 0.0

    def reset(self, seed: int | None = None, stop: str | None = None) -> int:
        """Empty car at `stop` (the config start if omitted). A seed restarts the generator."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.minutes = 0.0
        start = stop or self.model.config.car.start
        self.state = self.model.state(start, ())
        return self.state

    def legal(self, state: int | None = None) -> np.ndarray:
        """Action indices that exist in this state (a drive to a neighbour, or wait)."""
        s = self.state if state is None else state
        return np.flatnonzero(self.model.arrays.valid[s])

    def step(self, action: int) -> tuple[int, float, bool, dict]:
        """Take `action`. Return (next state, reward, episode over, what the driver could see)."""
        s = self.state
        arrays = self.model.arrays
        if not arrays.valid[s, action]:
            raise ValueError(f"action {action} is not legal in state {s}")
        probs = arrays.prob[s, action]
        total = float(probs.sum())
        k = int(self.rng.choice(probs.shape[0], p=probs / total))   # one outcome, in proportion to T
        nxt = int(arrays.next_state[s, action, k])
        reward = float(arrays.reward[s, action, k])
        discount = float(arrays.discount[s, action, k])
        gamma = self.model.config.mdp.gamma_per_minute
        minutes = 0.0 if discount >= 1.0 else math.log(discount) / math.log(gamma)
        stop, load_before = self.model.describe(s)
        arrived, load_after = self.model.describe(nxt)
        staying = tuple(d for d in load_before if d != arrived)     # riders whose stop this is get off
        extra = list(load_after)
        for dest in staying:                                        # what is left was a new hail
            extra.remove(dest)
        hailed = extra[0] if extra else None
        self.state = nxt
        self.minutes += minutes
        done = self.minutes >= self.shift_minutes
        info = {
            "minutes": minutes,
            "discount": discount,
            "stop": stop,
            "arrived": arrived,
            "load_before": load_before,
            "load_after": load_after,
            "free_seats": self.model.seats - len(staying),
            "hailed": hailed,
            "action": action,
        }
        return nxt, reward, done, info
