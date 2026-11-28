"""One generic graph search, written by us (brief section 3, Lens 1).

DFS, BFS, UCS, greedy and A* are the SAME function with a different fringe.
Two rules from the brief:
  - goal test when a node is REMOVED from the fringe (not when it is generated),
  - a closed set: a state is expanded at most once.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

from search.fringe import PriorityFringe, Queue, Stack

Heuristic = Callable[[Any], float]


@dataclass(frozen=True)
class Node:
    """A state plus how we reached it: the parent node, the action, the path cost g."""
    state: Any
    parent: Optional["Node"]
    action: Any
    g: float


@dataclass
class SearchResult:
    """What a search returns; `expanded` is the number the report compares."""
    cost: float               # path cost of the plan found (inf if none)
    actions: list             # the plan, from the start
    expanded: int             # states taken off the fringe and expanded
    generated: int            # nodes pushed onto the fringe


def graph_search(problem, fringe) -> SearchResult:
    """Generic graph search. `problem` needs initial_state(), is_goal(s), successors(s)."""
    fringe.push(Node(problem.initial_state(), None, None, 0.0))
    generated = 1
    closed: set = set()
    expanded = 0
    while len(fringe) > 0:
        node = fringe.pop()
        if node.state in closed:              # already expanded by a cheaper/earlier path
            continue
        if problem.is_goal(node.state):       # goal test on REMOVAL
            return SearchResult(node.g, _plan(node), expanded, generated)
        closed.add(node.state)                # closed set: never expand this state again
        expanded += 1
        for action, nxt, cost in problem.successors(node.state):
            if nxt not in closed:
                fringe.push(Node(nxt, node, action, node.g + cost))
                generated += 1
    return SearchResult(float("inf"), [], expanded, generated)


def _plan(node: Node) -> list:
    """Walk the parent links back to the start and return the actions in order."""
    actions = []
    while node.parent is not None:
        actions.append(node.action)
        node = node.parent
    actions.reverse()
    return actions


# --- The five algorithms: only the fringe changes ---------------------------------------
def dfs(problem) -> SearchResult:
    return graph_search(problem, Stack())


def bfs(problem) -> SearchResult:
    return graph_search(problem, Queue())


def ucs(problem) -> SearchResult:
    return graph_search(problem, PriorityFringe(lambda n: n.g))


def greedy(problem, h: Heuristic) -> SearchResult:
    return graph_search(problem, PriorityFringe(lambda n: h(n.state)))


def astar(problem, h: Heuristic) -> SearchResult:
    return graph_search(problem, PriorityFringe(lambda n: n.g + h(n.state)))