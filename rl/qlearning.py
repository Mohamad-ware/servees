"""Tabular Q-learning, written by us (brief section 3, Lens 4).

After each real transition (s, a, r, s') the update is
    Q(s, a) <- Q(s, a) + alpha * (r + discount * max_a' Q(s', a') - Q(s, a))
where `discount` is gamma raised to the minutes the transition took, the same
discount the MDP uses. With probability epsilon the car picks a legal action
at random; otherwise it picks the best Q it has so far. Ties go to the lowest
action index, the same rule as value iteration, so the two policies can be
compared action by action.
"""
from __future__ import annotations

import numpy as np

from mdp.mdp import ShiftMDP
from rl.env import ShiftEnv


def greedy_policy(q: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Best action in every state. Actions that do not exist get -infinity, so they lose."""
    masked = np.where(valid, q, -np.inf)
    return masked.argmax(axis=1).astype(np.int64)


def _choose(q_row: np.ndarray, legal: np.ndarray, epsilon: float, rng: np.random.Generator) -> int:
    """Epsilon-greedy among the legal actions only."""
    if rng.random() < epsilon:
        return int(legal[int(rng.integers(len(legal)))])
    best = legal[np.argmax(q_row[legal])]          # argmax on a tie returns the first, i.e. the lowest index
    return int(best)


def train_q(model: ShiftMDP, shift_minutes: float, episodes: int, alpha: float, epsilon: float,
            seed: int, checkpoints: list[int]) -> dict:
    """Learn Q for `episodes` episodes. Return the table, visit counts, and the policy at each checkpoint.

    Checkpoints are episode counts (1-based). The policy saved there is the greedy one, so a
    caller can score it without learning any further.
    """
    n_states, n_actions = model.arrays.n_states, model.n_actions
    q = np.zeros((n_states, n_actions))
    visits = np.zeros(n_states, dtype=np.int64)     # how many times each state was updated
    valid = model.arrays.valid
    env = ShiftEnv(model, shift_minutes, seed)
    rng = np.random.default_rng(seed)
    saved: dict[int, np.ndarray] = {}
    wanted = set(checkpoints)

    for episode in range(1, episodes + 1):
        state = env.reset()
        over = False
        while not over:
            legal = env.legal(state)
            action = _choose(q[state], legal, epsilon, rng)
            nxt, reward, over, info = env.step(action)
            # The shift length only ends the episode. The MDP itself has no terminal state,
            # so the last step still bootstraps from the next state's best action.
            future = float(np.max(q[nxt, env.legal(nxt)]))
            target = reward + info["discount"] * future
            q[state, action] += alpha * (target - q[state, action])
            visits[state] += 1
            state = nxt
        if episode in wanted:
            saved[episode] = greedy_policy(q, valid)

    if episodes not in saved:
        saved[episodes] = greedy_policy(q, valid)
    return {"q": q, "visits": visits, "policies": saved, "final": saved[max(saved)]}


def rollout_return(model: ShiftMDP, policy: np.ndarray, shift_minutes: float, seed: int,
                   max_minutes: float) -> float:
    """Discounted return of following `policy`, one random shift, from the empty car at the start."""
    env = ShiftEnv(model, shift_minutes, seed)
    state = env.reset()
    total, scale = 0.0, 1.0
    while env.minutes < max_minutes and scale > 1e-4:
        action = int(policy[state])
        state, reward, _, info = env.step(action)
        total += scale * reward
        scale *= info["discount"]
    return total
