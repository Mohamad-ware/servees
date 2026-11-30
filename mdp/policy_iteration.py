"""Policy iteration, written by us (brief section 3, Lens 3).

Start from any policy, then repeat two steps until the policy stops changing:
  1. policy evaluation:  V = the value of following the current policy for ever
                         (the Bellman update WITHOUT the max, repeated until stable)
  2. policy improvement: in every state, switch to the action that is best for V
A policy only changes when another action is strictly better, so it can never
cycle, and there are finitely many policies: it stops, at an optimal policy.
"""
from __future__ import annotations

import numpy as np

from mdp.mdp import TabularMDP
from mdp.value_iteration import Solution, q_values

IMPROVE_MARGIN = 1e-9       # an action must beat the current one by more than this to replace it


def evaluate_policy(mdp: TabularMDP, policy: np.ndarray, tolerance: float,
                    start: np.ndarray | None = None, max_sweeps: int = 100_000) -> np.ndarray:
    """V of `policy`: repeat V(s) = sum_k prob * (reward + discount * V(next)) for a = policy(s)."""
    rows = np.arange(mdp.n_states)
    prob = mdp.prob[rows, policy]                     # (S, K): only the chosen action
    reward, discount = mdp.reward[rows, policy], mdp.discount[rows, policy]
    nxt = mdp.next_state[rows, policy]
    values = np.zeros(mdp.n_states) if start is None else start.copy()
    for _ in range(max_sweeps):
        new = (prob * (reward + discount * values[nxt])).sum(axis=1)
        new[mdp.terminal] = 0.0
        if np.abs(new - values).max() < tolerance:
            return new
        values = new
    raise RuntimeError("policy evaluation did not converge (is the policy proper?)")


def policy_iteration(mdp: TabularMDP, tolerance: float,
                     start_policy: np.ndarray | None = None) -> Solution:
    """Evaluate, improve, repeat until no state changes its action."""
    if start_policy is None:
        policy = mdp.valid.argmax(axis=1)             # the first action that exists in each state
    else:
        policy = start_policy.copy()
    values = None
    history = []
    for round_ in range(1, 10_000):
        values = evaluate_policy(mdp, policy, tolerance / 10, start=values)
        q = q_values(mdp, values)
        best = q.argmax(axis=1)
        rows = np.arange(mdp.n_states)
        better = q[rows, best] > q[rows, policy] + IMPROVE_MARGIN     # strictly better only
        history.append(float(better.sum()))           # how many states changed their action
        if not better.any():
            return Solution(values, policy, round_, history)
        policy = np.where(better, best, policy)
    raise RuntimeError("policy iteration did not stop")