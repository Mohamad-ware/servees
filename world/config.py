"""Load a Servees world from a JSON file and check that it is valid.

Every other part of the project gets the world through load_config(),
so a broken config is caught here, once, with a clear message.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

# Probabilities are floats, so "sums to 1" means "within this tolerance".
PROB_TOLERANCE = 1e-6


class ConfigError(ValueError):
    """Raised when a config file is missing data or breaks a rule."""


# ---------------------------------------------------------------------------
# Data classes: one per part of the JSON file.
# frozen=True means the values cannot be changed after loading, so no lens
# can accidentally modify the world that the other lenses also use.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Location:
    """A servees stop on the map."""
    id: str
    name: str
    lat: float
    lon: float


@dataclass(frozen=True)
class Road:
    """A two-way road between two neighbouring stops."""
    a: str
    b: str
    km: float
    min_normal: float
    min_jam: float
    p_jam: float


@dataclass(frozen=True)
class Demand:
    """Passengers appearing at one stop, and where they want to go."""
    at: str
    lambda_per_hour: float
    destinations: dict[str, float]


@dataclass(frozen=True)
class Economics:
    """Money: fare, double-fare rule and fuel price (all in LBP)."""
    currency: str
    fare: float
    servicein_km: float
    fuel_price_per_L: float


@dataclass(frozen=True)
class Car:
    """The driver's car."""
    seats: int
    fuel_L_per_100km: float
    start: str


@dataclass(frozen=True)
class Shift:
    """When the shift starts and how long it lasts."""
    start: str
    length_minutes: int

@dataclass(frozen=True)
class Rider:
    """One passenger for the search lens: picked up at `pickup`, dropped at `dropoff`."""
    id: str
    pickup: str
    dropoff: str



@dataclass(frozen=True)
class Config:
    """The whole world, as read from one JSON file."""
    name: str
    shift: Shift
    car: Car
    economics: Economics
    locations: tuple[Location, ...]
    roads: tuple[Road, ...]
    demand: tuple[Demand, ...]
    search_instances: dict[str, tuple[Rider, ...]]   # instance name -> its riders

    def location_ids(self) -> list[str]:
        """Return the stop ids in file order."""
        return [loc.id for loc in self.locations]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_config(path: str | Path) -> Config:
    """Read a JSON config file, build a Config, validate it and return it."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")

    # utf-8-sig also accepts files saved with an invisible BOM (some Windows editors add one).
    with path.open(encoding="utf-8-sig") as f:
        raw = json.load(f)

    try:
        config = Config(
            name=raw["name"],
            shift=Shift(**raw["shift"]),
            car=Car(**raw["car"]),
            economics=Economics(**raw["economics"]),
            locations=tuple(Location(**x) for x in raw["locations"]),
            roads=tuple(Road(**x) for x in raw["roads"]),
            demand=tuple(Demand(**x) for x in raw["demand"]),
            search_instances={
                name: tuple(Rider(id=r["id"], pickup=r["from"], dropoff=r["to"]) for r in riders)
                for name, riders in raw["search"]["instances"].items()
            },
        )
    except KeyError as e:          # a required key is missing
        raise ConfigError(f"{path.name}: missing key {e}") from e
    except TypeError as e:         # an unknown or missing field in one entry
        raise ConfigError(f"{path.name}: bad entry ({e})") from e

    validate(config)
    return config


# ---------------------------------------------------------------------------
# Validation: every rule from Phase 0 and the AI taming protocol
# ---------------------------------------------------------------------------
def validate(config: Config) -> None:
    """Check every rule; raise ConfigError with the first problem found."""
    ids = config.location_ids()
    known = set(ids)

    # 1. Stop ids are unique.
    if len(known) != len(ids):
        raise ConfigError("two locations have the same id")

    # 2. Car and economics: no negative costs, at least one seat.
    if config.car.seats < 1:
        raise ConfigError("car must have at least 1 seat")
    if config.car.start not in known:
        raise ConfigError(f"car starts at unknown location '{config.car.start}'")
    if config.car.fuel_L_per_100km < 0:
        raise ConfigError("fuel consumption must be >= 0")
    eco = config.economics
    if eco.fare < 0 or eco.fuel_price_per_L < 0 or eco.servicein_km < 0:
        raise ConfigError("fare, fuel price and servicein_km must be >= 0")
    if config.shift.length_minutes <= 0:
        raise ConfigError("shift length must be > 0")

    # 3. Roads: known ends, no loops or duplicates, positive costs, valid probability.
    seen_pairs: set[frozenset[str]] = set()
    for r in config.roads:
        label = f"road {r.a}-{r.b}"
        if r.a not in known or r.b not in known:
            raise ConfigError(f"{label}: unknown location")
        if r.a == r.b:
            raise ConfigError(f"{label}: a road cannot start and end at the same place")
        pair = frozenset((r.a, r.b))          # a-b and b-a are the same road
        if pair in seen_pairs:
            raise ConfigError(f"{label}: listed twice")
        seen_pairs.add(pair)
        if r.km <= 0 or r.min_normal <= 0:
            raise ConfigError(f"{label}: km and min_normal must be > 0")
        if r.min_jam < r.min_normal:
            raise ConfigError(f"{label}: a jam cannot be faster than normal")
        if not 0.0 <= r.p_jam <= 1.0:
            raise ConfigError(f"{label}: p_jam must be between 0 and 1")

    # 4. Demand: known stops, rate >= 0, destinations form a probability distribution.
    for d in config.demand:
        label = f"demand at {d.at}"
        if d.at not in known:
            raise ConfigError(f"{label}: unknown location")
        if d.lambda_per_hour < 0:
            raise ConfigError(f"{label}: lambda must be >= 0")
        for dest, p in d.destinations.items():
            if dest not in known:
                raise ConfigError(f"{label}: unknown destination '{dest}'")
            if dest == d.at:
                raise ConfigError(f"{label}: passenger cannot go to where they are")
            if p < 0:
                raise ConfigError(f"{label}: negative probability for {dest}")
        total = sum(d.destinations.values())
        if abs(total - 1.0) > PROB_TOLERANCE:
            raise ConfigError(f"{label}: destination probabilities sum to {total}, not 1")

    # 5. The map is connected: every stop can be reached from the first one.
    if not _is_connected(ids, config.roads):
        raise ConfigError("the map is not connected: some stops cannot be reached")
    
    # 6. Search instances: at least one rider each, unique ids, real trips between known stops.
    if not config.search_instances:
        raise ConfigError("search: at least one instance is needed")
    for name, riders in config.search_instances.items():
        label = f"search instance '{name}'"
        if not riders:
            raise ConfigError(f"{label}: needs at least one rider")
        rider_ids = [r.id for r in riders]
        if len(set(rider_ids)) != len(rider_ids):
            raise ConfigError(f"{label}: two riders have the same id")
        for r in riders:
            if r.pickup not in known or r.dropoff not in known:
                raise ConfigError(f"{label}: rider {r.id} uses an unknown stop")
            if r.pickup == r.dropoff:
                raise ConfigError(f"{label}: rider {r.id} is picked up where they are dropped off")


def _is_connected(ids: list[str], roads: tuple[Road, ...]) -> bool:
    """Breadth-first search from the first stop; True if it reaches every stop."""
    neighbours: dict[str, list[str]] = {i: [] for i in ids}
    for r in roads:                      # roads are two-way
        neighbours[r.a].append(r.b)
        neighbours[r.b].append(r.a)

    reached = {ids[0]}
    queue = deque([ids[0]])
    while queue:
        current = queue.popleft()        # take the oldest stop first (FIFO)
        for n in neighbours[current]:
            if n not in reached:
                reached.add(n)
                queue.append(n)
    return len(reached) == len(ids)