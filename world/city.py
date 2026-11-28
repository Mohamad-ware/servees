"""The Servees map: stops, roads and all-pairs shortest distances.

Built once from a Config. Every lens asks the City for neighbours,
road data and shortest distances instead of reading the JSON itself.
"""
from __future__ import annotations

import numpy as np

from world.config import Config, Road

# The three ways to measure a road. Each gets its own shortest-distance table.
WEIGHTS = ("km", "min_normal", "min_expected")


class City:
    """The map of one config, with shortest distances precomputed."""

    def __init__(self, config: Config) -> None:
        """Index the stops, store the roads and run Floyd-Warshall for every weight."""
        # Stop ids in file order; index[id] gives the row/column in the matrices.
        self.ids: list[str] = config.location_ids()
        self.index: dict[str, int] = {sid: i for i, sid in enumerate(self.ids)}
        self.names: dict[str, str] = {loc.id: loc.name for loc in config.locations}
        self.coords: dict[str, tuple[float, float]] = {
            loc.id: (loc.lon, loc.lat) for loc in config.locations   # (x, y) for plotting
        }

        # Roads stored both ways, so road(a, b) and road(b, a) both work.
        self._roads: dict[tuple[str, str], Road] = {}
        self._neighbours: dict[str, list[str]] = {sid: [] for sid in self.ids}
        for r in config.roads:
            self._roads[(r.a, r.b)] = r
            self._roads[(r.b, r.a)] = r
            self._neighbours[r.a].append(r.b)
            self._neighbours[r.b].append(r.a)

        # One distance table and one next-hop table per weight.
        self._dist: dict[str, np.ndarray] = {}
        self._next: dict[str, np.ndarray] = {}
        for w in WEIGHTS:
            dist, nxt = floyd_warshall(self._edge_matrix(w))
            self._dist[w] = dist
            self._next[w] = nxt

    # ------------------------------------------------------------------ roads
    def neighbours(self, stop: str) -> list[str]:
        """Stops reachable from `stop` by one road, in config order."""
        return list(self._neighbours[stop])

    def road(self, a: str, b: str) -> Road:
        """The road between two neighbouring stops (KeyError if there is none)."""
        return self._roads[(a, b)]

    @staticmethod
    def road_weight(r: Road, weight: str) -> float:
        """Length of one road under a weight. min_expected = (1-p)*normal + p*jam."""
        if weight == "km":
            return r.km
        if weight == "min_normal":
            return r.min_normal
        if weight == "min_expected":
            return (1 - r.p_jam) * r.min_normal + r.p_jam * r.min_jam
        raise ValueError(f"unknown weight '{weight}', use one of {WEIGHTS}")

    def _edge_matrix(self, weight: str) -> np.ndarray:
        """n x n matrix: 0 on the diagonal, road length if a road exists, else infinity."""
        n = len(self.ids)
        m = np.full((n, n), np.inf)
        np.fill_diagonal(m, 0.0)
        for (a, b), r in self._roads.items():
            m[self.index[a], self.index[b]] = self.road_weight(r, weight)
        return m

    # -------------------------------------------------------- shortest paths
    def distance(self, a: str, b: str, weight: str = "min_normal") -> float:
        """Shortest distance from a to b."""
        return float(self._dist[weight][self.index[a], self.index[b]])

    def path(self, a: str, b: str, weight: str = "min_normal") -> list[str]:
        """The stops on a shortest path from a to b, both ends included."""
        i, j = self.index[a], self.index[b]
        nxt = self._next[weight]
        if nxt[i, j] < 0:
            raise ValueError(f"no path from {a} to {b}")
        stops = [a]
        while i != j:                      # follow the next-hop table one step at a time
            i = int(nxt[i, j])
            stops.append(self.ids[i])
        return stops

    def distance_matrix(self, weight: str = "min_normal") -> np.ndarray:
        """A copy of the full shortest-distance table (rows/columns in self.ids order)."""
        return self._dist[weight].copy()


def floyd_warshall(edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All-pairs shortest paths.

    edges[i, j] is the direct road length (inf if no road, 0 on the diagonal).
    Returns (dist, nxt):
      dist[i, j] = length of the shortest path from i to j
      nxt[i, j]  = the first stop after i on that path (-1 if unreachable)

    Idea: after step k, dist[i, j] is the shortest path that may pass only
    through stops 0..k. Adding stop k either helps (i -> k -> j is shorter)
    or it does not. After the last k, every stop is allowed: true shortest paths.
    Runs in O(n^3).
    """
    n = edges.shape[0]
    dist = edges.copy()

    # Before any step, the first stop after i towards j is j itself (direct road).
    nxt = np.full((n, n), -1, dtype=int)
    for i in range(n):
        for j in range(n):
            if dist[i, j] < np.inf:
                nxt[i, j] = j

    for k in range(n):                     # allow stop k as an intermediate stop
        for i in range(n):
            for j in range(n):
                through_k = dist[i, k] + dist[k, j]
                if through_k < dist[i, j]:
                    dist[i, j] = through_k
                    nxt[i, j] = nxt[i, k]  # go towards k first
    return dist, nxt