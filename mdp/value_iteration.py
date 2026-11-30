"""Value iteration, written by us (brief section 3, Lens 3).

Repeat the Bellman optimality update on every state at once:
    Q(s, a) = sum over outcomes k of  prob * (reward + discount * V(next state))
    V(s)    = max over the actions a that exist in s of Q(s, a)
until no value changes by more than `tolerance`. Because every discount is below 1,
each sweep shrinks the distance to the true values (a contraction), so it converges.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mdp.mdp import TabularMDP


@dataclass
class Solution:
    """Values, the greedy policy, and how the solver got there."""
    values: np.ndarray                  # V(s) for every state
    policy: np.ndarray                  # the chosen action index in every state
    iterations: int                     # sweeps (value iteration) or improvements (policy iteration)
    history: list[float] = field(default_factory=list)   # largest change per sweep (convergence)


def q_values(mdp: TabularMDP, values: np.ndarray) -> np.ndarray:
    """Q(s, a) for every state and action; actions that do not exist get -infinity."""
    q = (mdp.prob * (mdp.reward + mdp.discount * values[mdp.next_state])).sum(axis=2)
    q[~mdp.valid] = -np.inf
    return q


def greedy_policy(mdp: TabularMDP, values: np.ndarray) -> np.ndarray:
    """The best action in every state for these values (ties: the lowest action index)."""
    return q_values(mdp, values).argmax(axis=1)


def value_iteration(mdp: TabularMDP, tolerance: float, max_sweeps: int = 100_000,
                    start: np.ndarray | None = None) -> Solution:
    """Bellman updates until the largest change is below `tolerance`."""
    values = np.zeros(mdp.n_states) if start is None else start.copy()
    history = []
    for sweep in range(1, max_sweeps + 1):
        new = q_values(mdp, values).max(axis=1)
        new[mdp.terminal] = 0.0                       # terminal states keep value 0
        change = float(np.abs(new - values).max())
        history.append(change)
        values = new
        if change < tolerance:
            return Solution(values, greedy_policy(mdp, values), sweep, history)
    raise RuntimeError(f"value iteration did not converge in {max_sweeps} sweeps")