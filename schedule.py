"""Joint schedule for fixed vehicle paths with nonlinear charging and shared equipment."""

from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter

import gurobipy as gp
from gurobipy import GRB

from energy import interpolate


@dataclass(frozen=True, slots=True)
class Visit:
    node: int
    arrival: float
    start: float
    departure: float
    arrival_energy: float
    departure_energy: float
    charger_id: int


def schedule_paths(data, paths, env, deadline):
    """Return one common schedule, or None when this trial supplies no witness."""
    horizon = data.due[data.sink]
    capacity = data.battery_capacity
    with gp.Model(env=env) as model:
        model.Params.Threads = 1
        model.Params.FeasibilityTol = 1e-8
        model.Params.IntFeasTol = 1e-8
        model.Params.SolutionLimit = 1
        variables = []
        equipment = defaultdict(list)
        for r, path in enumerate(paths):
            route_vars = []
            for pos, node in enumerate(path):
                arrival = model.addVar(lb=max(0, data.ready[node]), ub=data.due[node])
                energy = model.addVar(ub=capacity, lb=0 if pos else capacity)
                if pos:
                    prev = path[pos - 1]
                    _, _, last_end, _, last_energy, _ = route_vars[-1]
                    model.addConstr(arrival >= last_end + data.travel_time[prev][node])
                    model.addConstr(energy == last_energy - data.distance[prev][node] * data.consumption_rate)

                plugs = []
                if node in data.charge_stations or node in data.swap_stations:
                    start = model.addVar(ub=horizon)
                    finish = model.addVar(ub=horizon)
                    model.addConstr(start >= arrival)
                    if node in data.charge_stations:
                        out = model.addVar(ub=capacity)
                        model.addConstr(out >= energy)
                        levels, times = zip(*data.charging_points[node])
                        h_in = model.addVar(ub=times[-1])
                        h_out = model.addVar(ub=times[-1])
                        model.addGenConstrPWL(energy, h_in, levels, times)
                        model.addGenConstrPWL(out, h_out, levels, times)
                        model.addConstr(finish == start + h_out - h_in)
                    else:
                        out = capacity
                        model.addConstr(finish == start + data.swap_times[node])
                    equipment[node].append((r, pos))
                else:
                    start = arrival
                    finish = arrival + data.service[node]
                    out = energy
                    model.addConstr(finish <= horizon)
                route_vars.append((arrival, start, finish, energy, out, plugs))
            variables.append(route_vars)

        for node, visits in equipment.items():
            charging = node in data.charge_stations
            plug_count = min(data.chargers_per_station, len(visits))
            active = []
            if charging:
                for j, (r, pos) in enumerate(visits):
                    _, start, finish, _, _, plugs = variables[r][pos]
                    plugs.extend(model.addVar(vtype=GRB.BINARY) for _ in range(plug_count))
                    model.addConstr(gp.quicksum(plugs) == 1)
                    if j == 0:
                        model.addConstr(plugs[0] == 1)
                    used = model.addVar(vtype=GRB.BINARY)
                    model.addConstr(finish - start <= horizon * used)
                    active.append(used)
            for i, (r1, p1) in enumerate(visits):
                for j in range(i + 1, len(visits)):
                    r2, p2 = visits[j]
                    if r1 == r2:
                        continue
                    _, start1, finish1, _, _, plugs1 = variables[r1][p1]
                    _, start2, finish2, _, _, plugs2 = variables[r2][p2]
                    first = model.addVar(vtype=GRB.BINARY)
                    if charging:
                        for plug1, plug2 in zip(plugs1, plugs2):
                            inactive = 4 - plug1 - plug2 - active[i] - active[j]
                            model.addConstr(start2 >= finish1 - horizon * (1 - first + inactive))
                            model.addConstr(start1 >= finish2 - horizon * (first + inactive))
                    else:
                        model.addConstr((first == 1) >> (start2 >= finish1))
                        model.addConstr((first == 0) >> (start1 >= finish2))
        remaining = deadline - perf_counter()
        if remaining <= 0:
            return None
        model.Params.TimeLimit = remaining
        model.optimize()
        if not model.SolCount:
            if model.Status not in (GRB.TIME_LIMIT, GRB.INFEASIBLE, GRB.INF_OR_UNBD):
                raise RuntimeError(f"Gurobi scheduling terminated with status {model.Status}")
            return None

        def value(expr):
            if isinstance(expr, gp.Var):
                return expr.X
            if isinstance(expr, gp.LinExpr):
                return expr.getValue()
            return expr

        result = []
        for path, route_vars in zip(paths, variables):
            visits = []
            for node, (arr, start, end, energy, out, plugs) in zip(path, route_vars):
                plug = next((k for k, x in enumerate(plugs, 1) if x.X > 0.5), -1)
                visits.append(Visit(node, value(arr), value(start), value(end), value(energy), value(out), plug))
            result.append(visits)
    if not valid_schedule(data, result):
        raise RuntimeError("Gurobi returned a schedule outside the numerical feasibility tolerance")
    return result


def valid_schedule(data, schedule, tol=1e-5):
    """Recompute timing, energy transitions and machine occupancy from numeric values."""
    capacity = data.battery_capacity
    occupied = defaultdict(list)
    for route in schedule:
        if abs(route[0].arrival_energy - capacity) > tol:
            return False
        for k, v in enumerate(route):
            n = v.node
            if not max(0, data.ready[n]) - tol <= v.arrival <= data.due[n] + tol:
                return False
            if v.start < v.arrival - tol or v.departure > data.due[data.sink] + tol:
                return False
            if not (-tol <= v.arrival_energy <= capacity + tol and -tol <= v.departure_energy <= capacity + tol):
                return False
            duration = data.service[n]
            if n in data.charge_stations:
                if not 1 <= v.charger_id <= data.chargers_per_station or v.departure_energy < v.arrival_energy - tol:
                    return False
                curve = data.charging_points[n]
                duration = interpolate(curve, v.departure_energy) - interpolate(curve, v.arrival_energy)
            elif n in data.swap_stations:
                duration = data.swap_times[n]
                if abs(v.departure_energy - capacity) > tol:
                    return False
            elif abs(v.departure_energy - v.arrival_energy) > tol or abs(v.start - v.arrival) > tol:
                return False
            if abs(v.departure - v.start - duration) > tol:
                return False
            if (n in data.charge_stations or n in data.swap_stations) and v.departure - v.start > tol:
                occupied[n, v.charger_id].append((v.start, v.departure))
            if k:
                prev = route[k - 1]
                if v.arrival < prev.departure + data.travel_time[prev.node][n] - tol:
                    return False
                required = data.distance[prev.node][n] * data.consumption_rate
                if abs(v.arrival_energy - prev.departure_energy + required) > tol:
                    return False
    for uses in occupied.values():
        uses.sort()
        if any(end > start + tol for (_, end), (start, _) in zip(uses, uses[1:])):
            return False
    return True
