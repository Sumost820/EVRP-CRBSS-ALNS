"""EVRP instance reader. Node IDs follow the depot / charge / swap / customer / depot order."""

import ast
from dataclasses import dataclass
from math import dist, isfinite
from pathlib import Path


@dataclass
class Instance:
    source: int
    sink: int
    customers: tuple
    charge_stations: tuple
    swap_stations: tuple
    names: list
    distance: list
    travel_time: list
    infeasible: list
    ready: list
    due: list
    service: list
    demand: list
    swap_times: list
    charging_points: dict
    battery_capacity: float
    load_capacity: float
    consumption_rate: float
    speed: float
    chargers_per_station: int
    charge_vehicle_count: int = 10
    swap_vehicle_count: int = 10
    swap_cost: float = 3.0

    def node_label(self, node):
        if node in self.charge_stations:
            return self.names[node] + "(charge)"
        if node in self.swap_stations:
            return self.names[node] + "(swap)"
        return self.names[node]


@dataclass(frozen=True)
class InputNode:
    name: str
    xy: tuple
    demand: float
    ready: float
    due: float
    service: float
    swap: float = 0.0
    segments: tuple = ()


def load_instance(path, chargers_per_station=2):
    if chargers_per_station < 1:
        raise ValueError("chargers_per_station must be positive")
    groups = {"d": [], "f": [], "c": []}
    params = {"Q": 79.69, "C": 200.0, "r": 1.0, "v": 1.0}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines()[1:]:
        parts = line.split()
        if not parts:
            continue
        if len(parts) >= 8 and parts[1] in groups:
            name, kind = parts[:2]
            x, y, demand, ready, due, service = map(float, parts[2:8])
            swap, segments = 0.0, ()
            if kind == "f":
                swap = float(parts[8])
                segments = tuple(ast.literal_eval(line[line.index("["):]))
                if not isfinite(swap) or swap < 0:
                    raise ValueError(f"Invalid swapping time for {name}")
            groups[kind].append(InputNode(name, (x, y), demand, ready, due, service, swap, segments))
        elif parts[0] in params:
            params[parts[0]] = float(line.split("/")[1])
        elif parts[0] != "g":
            raise ValueError(f"Unrecognized instance record: {line}")

    if len(groups["d"]) != 1 or not groups["c"]:
        raise ValueError("Expected one depot and at least one customer")
    if any(not isfinite(x) or x <= 0 for x in params.values()):
        raise ValueError("Capacity, speed and consumption rate must be positive")
    depot, = groups["d"]
    stations = groups["f"]
    nodes = [depot, *stations, *stations, *groups["c"], depot]
    n = len(stations)
    sink = len(nodes) - 1
    station_ids = range(1, 2*n + 1)
    customers = range(2*n + 1, sink)
    q = params["Q"]
    charging_points = {}
    for i, station in enumerate(stations, 1):
        points = [(0.0, 0.0)]
        for k, (level, slope) in enumerate(station.segments, 1):
            if k == len(station.segments) and abs(level - q) <= 0.000501:
                level = q
            prev_level, prev_time = points[-1]
            if not isfinite(level) or not isfinite(slope) or level <= prev_level or slope <= 0:
                raise ValueError(f"Invalid charging curve for {station.name}")
            points.append((level, prev_time + (level - prev_level) * slope))
        if abs(points[-1][0] - q) > 1e-8 * max(1, q):
            raise ValueError(f"Charging curve for {station.name} must end at battery capacity")
        charging_points[i] = tuple(points)
    distance = [[dist(a.xy, b.xy) for b in nodes] for a in nodes]
    travel = [[d / params["v"] for d in row] for row in distance]
    demand = [p.demand if i in customers else 0.0 for i, p in enumerate(nodes)]
    service = [p.service for p in nodes]
    service[sink] = 0.0
    infeasible = [
        [i == j or i == sink or j == 0 or (i == 0 and j == sink)
         or (i in station_ids and j in station_ids)
         or (i in customers and j in customers and demand[i] + demand[j] > params["C"])
         or distance[i][j] * params["r"] > q
         or a.ready + service[i] + travel[i][j] > b.due
         for j, b in enumerate(nodes)] for i, a in enumerate(nodes)
    ]
    return Instance(
        source=0, sink=sink, customers=tuple(customers), charge_stations=tuple(range(1, n+1)),
        swap_stations=tuple(range(n+1, 2*n+1)), names=[p.name for p in nodes],
        distance=distance, travel_time=travel, infeasible=infeasible, ready=[p.ready for p in nodes],
        due=[p.due for p in nodes], service=service, demand=demand,
        swap_times=[p.swap if n < i <= 2*n else 0.0 for i, p in enumerate(nodes)],
        charging_points=charging_points, battery_capacity=q, load_capacity=params["C"],
        consumption_rate=params["r"], speed=params["v"], chargers_per_station=chargers_per_station,
    )
