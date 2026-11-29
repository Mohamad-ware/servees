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
