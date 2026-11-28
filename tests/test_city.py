"""Tests for world/city.py: Floyd-Warshall gives true shortest distances."""
from pathlib import Path

import numpy as np
import pytest

from world.city import WEIGHTS, City, floyd_warshall
from world.config import load_config

CONFIG_DIR = Path(__file__).parent.parent / "config"


@pytest.fixture(scope="module", params=["morning", "evening"])
def city(request) -> City:
    """One City per config, built once and shared by the tests below."""
    return City(load_config(CONFIG_DIR / f"{request.param}.json"))


# ---------------------------------------------------------------- floyd_warshall alone
def test_floyd_warshall_finds_shorter_indirect_path():
    # 0-1 costs 10 directly, but 0-2-1 costs 1 + 2 = 3.
    edges = np.array([[0, 10, 1],
                      [10, 0, 2],
                      [1, 2, 0]], dtype=float)
    dist, nxt = floyd_warshall(edges)
    assert dist[0, 1] == 3
    assert nxt[0, 1] == 2            # first step from 0 towards 1 is stop 2


def test_floyd_warshall_unreachable_stays_infinite():
    inf = np.inf
    edges = np.array([[0, inf],
                      [inf, 0]])
    dist, nxt = floyd_warshall(edges)
    assert dist[0, 1] == inf
    assert nxt[0, 1] == -1


# ---------------------------------------------------------------- properties on the real map
@pytest.mark.parametrize("weight", WEIGHTS)
def test_distance_to_self_is_zero(city, weight):
    for s in city.ids:
        assert city.distance(s, s, weight) == 0


@pytest.mark.parametrize("weight", WEIGHTS)
def test_distances_are_symmetric(city, weight):
    d = city.distance_matrix(weight)
    assert np.allclose(d, d.T)          # roads are two-way


@pytest.mark.parametrize("weight", WEIGHTS)
def test_triangle_inequality(city, weight):
    d = city.distance_matrix(weight)
    n = len(city.ids)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                assert d[i, j] <= d[i, k] + d[k, j] + 1e-9


@pytest.mark.parametrize("weight", WEIGHTS)
def test_never_longer_than_direct_road(city, weight):
    for a in city.ids:
        for b in city.neighbours(a):
            direct = City.road_weight(city.road(a, b), weight)
            assert city.distance(a, b, weight) <= direct + 1e-9


@pytest.mark.parametrize("weight", WEIGHTS)
def test_path_is_real_and_has_the_right_length(city, weight):
    for a in city.ids:
        for b in city.ids:
            stops = city.path(a, b, weight)
            assert stops[0] == a and stops[-1] == b
            total = 0.0
            for x, y in zip(stops, stops[1:]):
                total += City.road_weight(city.road(x, y), weight)   # KeyError if not a road
            assert total == pytest.approx(city.distance(a, b, weight))


def test_expected_minutes_between_normal_and_jam(city):
    for a in city.ids:
        for b in city.neighbours(a):
            r = city.road(a, b)
            assert r.min_normal <= City.road_weight(r, "min_expected") <= r.min_jam


# ---------------------------------------------------------------- one value checked by hand
def test_hamra_to_dora_by_hand():
    # 7 (Hamra-Downtown) + 3 (Downtown-Gemmayzeh) + 3 (Gemmayzeh-Mar Mikhael) + 5 (Mar Mikhael-Dora)
    city = City(load_config(CONFIG_DIR / "morning.json"))
    assert city.path("hamra", "dora") == ["hamra", "downtown", "gemmayzeh", "mar_mikhael", "dora"]
    assert city.distance("hamra", "dora") == 18
    assert city.distance("hamra", "dora", "km") == pytest.approx(2.4 + 1.1 + 1.0 + 2.7)