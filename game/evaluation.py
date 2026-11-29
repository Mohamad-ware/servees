"""The evaluation function: how good a non-final state looks for US, in LBP.

Used when the search reaches its depth limit before the game is over.
It must agree with the utility at the end of the game, and it estimates
what is still to come from three things a servees driver would look at:

  1. fares already earned           exact: earned[us] - earned[rival]
  2. riders already on board         their full fare, if the car can still reach
                                     the drop-off before the shift ends
  3. riders still waiting            half a fare to whichever car can reach them
                                     FIRST (its clock + shortest drive); half,
                                     because the other car may still change course
"""
from __future__ import annotations

from game.game import RIVAL, US, WAITING, WITH_RIVAL, WITH_US, GameState, ServeesGame

WAITING_WEIGHT = 0.5        # how sure we are that the closer car really gets a waiting rider


def evaluate(game: ServeesGame, state: GameState) -> float:
    """Estimated final utility (our fares minus the rival's) from this state."""
    if game.is_terminal(state):
        return game.utility(state)                     # exact at the end of the game
    d = game.city.distance
    end = game.settings.shift_minutes
    value = game.utility(state)                        # 1. fares already earned
    for rider, st in zip(game.riders, state.status):
        fare = game.rider_fare(rider)
        if st in (WITH_US, WITH_RIVAL):                # 2. on board: delivered if time allows
            p = US if st == WITH_US else RIVAL
            if state.clocks[p] + d(state.stops[p], rider.dropoff) <= end:
                value += fare if p == US else -fare
        elif st == WAITING:                            # 3. waiting: who gets there first?
            arrive = [state.clocks[p] + d(state.stops[p], rider.pickup) for p in (US, RIVAL)]
            winner = US if arrive[US] < arrive[RIVAL] else RIVAL if arrive[RIVAL] < arrive[US] else None
            if winner is not None and arrive[winner] + d(rider.pickup, rider.dropoff) <= end:
                value += WAITING_WEIGHT * fare if winner == US else -WAITING_WEIGHT * fare
    return value