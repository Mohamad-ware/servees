# Modelling log

Every modelling choice, with its reason. It feeds the report and the oral.

## Lens 1: Search

**Problem.** A servees car starts at Hamra with 4 seats and must deliver a known
list of riders, each with a pickup stop and a drop-off stop, in the least
driving time. Roads take their normal (no-jam) minutes: Lens 1 assumes no
randomness and no rival.

**State = (car stop, status of each rider).** Status is waiting, on board or
delivered.
- Minimal: no clock (the path cost already holds the time), no seat count (it
  follows from the riders on board), no route history.
- Upper bound: 12 x 3^n states for n riders; the 4-seat limit makes some of
  them unreachable.

| Instance | Riders | Upper bound 12 x 3^n | Reachable (measured) |
|---|---|---|---|
| tiny  | 3 | 324    | 324    |
| demo  | 5 | 2,916  | 2,904  |
| large | 7 | 26,244 | 25,056 |

**Actions.** Drop off a rider at their destination; pick up a waiting rider at
this stop if a seat is free; drive to a neighbouring stop. Listed in that fixed
order so every run is reproducible.

**Step cost.** A drive costs the road's normal minutes; pick-up and drop-off
cost 0, because the time a rider takes to board is the same in every plan.

**Goal.** Every rider delivered.

**Assumptions.** Riders are known in advance and wait until picked up; the car
does not have to return anywhere; the seat limit comes from the config.

## Lens 4: Reinforcement learning

The environment is the Phase 3 shift MDP. The learner does not receive its
probabilities. It receives `reset()` and `step(action)`, plus what a driver
would notice: the stop, who is on board, the minutes the trip took, the reward,
and whether someone hailed.

**Q-learning.** One number per state and legal action. The update uses the same
per-minute discount as value iteration (`gamma` to the power of the minutes just
spent). Epsilon-greedy, ties broken toward the lowest action index, as in value
iteration, so the two policies can be compared cell by cell.

**Model-based.** Count jams on each road, fit lambda at each stop to the hails
seen while a seat was free, and count destinations. Roads never driven keep
`p_jam = 1/2`. Then value iteration (the Phase 3 function) solves that counted
model. Durations and fares are the map; the probabilities are not copied from
the file.

**What we score.** The return of each greedy policy from an empty car at Hamra,
against the value-iteration return. Agreement is the fraction of states where
both policies pick the same action. Q-learning is also scored only on the states
it actually visited, because an unvisited state still has the untrained action.

**Episode cutoff.** The shift length ends an episode. It is not a terminal state:
the MDP is infinite-horizon, so the last step still bootstraps.

## Phase 5: the comparison scene

One situation, four drivers. It lives in the config, not in the code:

- search instance `comparison`: c1 Cola to Hamra, c2 Sassine to Dora, car at Hamra
- game scene `comparison`: the same two riders, rival at Mazraa (the stop next to Cola)

Search returns a fixed clear-road plan. We then time that plan with random jams,
and we play it against the rival. The game (minimax) only sees the rival. The MDP
only sees jams and future riders. RL only sees what its episodes covered. The
sentences in `results/comparison_summary.txt` are those four decisions and the
four misses, filled from the run.
