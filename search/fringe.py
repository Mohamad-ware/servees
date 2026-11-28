""" The fringe is the only thing that differs between the search algorithms
The strategy is that the graph_search() take a fringe and never asks which kind it is """

from __future__ import annotations

import heapq
import itertools
from collections import deque
from typing import Callable, Generic, TypeVar

T=TypeVar("T")  # the type of the items in the fringe

class Stack(Generic[T]):
    """ Last in first out"""

    def __init__(self) -> None:
        self.items: list[T] = []

    def push(self, item: T) -> None:
        self.items.append(item)

    def pop(self) -> T:
        return self.items.pop()
    def __len__(self) -> int:
        return len(self.items)

class Queue(Generic[T]):
    """ First in first out"""

    def __init__(self) -> None:
        self.items: deque[T] = deque()

    def push(self, item: T) -> None:
        self.items.append(item)

    def pop(self) -> T:
        return self.items.popleft()

    def __len__(self) -> int:
        return len(self.items)

class PriorityFringe(Generic[T]):
    """ Smallest key first; equal keys come out in the order they went in"""

    def __init__(self, key: Callable[[T], float]) -> None:
        self.key = key
        self._heap: list[tuple[float, int, T]] = []
        self._counter = itertools.count()  # unique sequence count

    def push(self, item: T) -> None:
        heapq.heappush(self._heap, (self.key(item), next(self._counter), item))

    def pop(self) -> T:
        return heapq.heappop(self._heap)[2]

    def __len__(self) -> int:
        return len(self._heap)
