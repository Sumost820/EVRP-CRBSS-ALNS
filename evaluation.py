"""Complete customer orders with replenishment stops, then schedule the full fleet."""

from collections import OrderedDict
from dataclasses import dataclass
from math import fsum
from time import perf_counter

import gurobipy as gp

from energy import find_path
from schedule import Visit, schedule_paths


def route_cost(data, path):
    """Use the same distance and swap fee for local estimates and verified solutions."""
    swaps = sum(node in data.swap_stations for node in path)
    distance = fsum(data.distance[i][j] for i, j in zip(path, path[1:]))
    return distance + data.swap_cost * swaps, bool(swaps)


@dataclass(frozen=True, slots=True)
class Route:
    path: tuple[int, ...]
    vehicle_type: str
    cost: float
    visits: list[Visit]


@dataclass(frozen=True, slots=True)
class Solution:
    objective: float
    routes: list[Route]


class Evaluator:
    def __init__(self, instance):
        self.data = instance
        self.customers = set(instance.customers)
        self.paths = OrderedDict()
        self.env = None

    def __enter__(self):
        self.env = gp.Env(params={"OutputFlag": 0})
        return self

    def __exit__(self, *exc_info):
        self.env.dispose()
        self.env = None

    def route_path(self, order, allow_swap, deadline):
        key = (order, allow_swap)
        if key in self.paths:
            self.paths.move_to_end(key)
            return self.paths[key]
        path = find_path(self.data, order, allow_swap, deadline)
        # Search is deterministic; deadline exits raise TimeoutError and are never cached.
        self.paths[key] = path
        if len(self.paths) > 20_000:
            self.paths.popitem(last=False)
        return path

    def replenishment_path(self, order, swaps_available, deadline):
        """Prefer a charging-only witness, then admit swapping if the fleet allows it."""
        path = self.route_path(order, False, deadline)
        if path is None and swaps_available:
            path = self.route_path(order, True, deadline)
        return path

    def __call__(self, orders, time_limit_seconds):
        deadline = perf_counter() + time_limit_seconds
        data = self.data
        if len(orders) > data.charge_vehicle_count + data.swap_vehicle_count:
            return None
        covered = [n for order in orders for n in order]
        if len(covered) != len(self.customers) or set(covered) != self.customers:
            return None
        available_swaps = data.swap_vehicle_count
        paths = []
        for order in orders:
            if not order or sum(data.demand[n] for n in order) > data.load_capacity + 1e-8:
                return None
            if perf_counter() >= deadline:
                return None
            order = tuple(order)
            try:
                path = self.replenishment_path(order, available_swaps > 0, deadline)
            except TimeoutError:
                return None
            if path is None:
                return None
            if any(n in data.swap_stations for n in path):
                available_swaps -= 1
            paths.append(path)

        schedules = schedule_paths(data, paths, self.env, deadline)
        if schedules is None:
            return None
        available_charge = data.charge_vehicle_count
        routes = []
        for path, visits in zip(paths, schedules):
            cost, needs_swap = route_cost(data, path)
            if needs_swap or available_charge == 0:
                vehicle_type = "S"
            else:
                vehicle_type = "C"
                available_charge -= 1
            routes.append(Route(path, vehicle_type, cost, visits))
        return Solution(fsum(route.cost for route in routes), routes)
