"""Piecewise-linear earliest departure times indexed by minimum required energy."""

from bisect import bisect_left
from math import inf
from time import perf_counter


def interpolate(points, x):
    """Interpolate on the curve, including its endpoints."""
    k = bisect_left(points, (x,))
    if k == 0:
        return points[0][1]
    if k == len(points):
        return points[-1][1]
    a, t = points[k - 1]
    b, u = points[k]
    return t + (u - t) * (x - a) / (b - a)


def simplify(points):
    result = []
    for x, t in points:
        if result and x <= result[-1][0] + 1e-10:
            continue
        while len(result) >= 2:
            (a, s), (b, u) = result[-2:]
            if abs((u - s) * (x - b) - (t - u) * (b - a)) >= 1e-9:
                break
            result.pop()
        result.append((x, t))
    return result


def propagate(data, origin, target, departure, latest, service):
    if data.infeasible[origin][target]:
        return []
    energy = data.distance[origin][target] * data.consumption_rate
    duration = service + data.travel_time[origin][target]
    if departure[-1][0] + 1e-9 < energy or departure[0][1] + duration > latest + 1e-9:
        return []
    ready = data.ready[target]
    initial = interpolate(departure, energy) + duration
    if initial > latest + 1e-9:
        return []
    prev_x, prev_t = 0.0, initial
    result = [(0.0, max(initial, ready))]
    for q, t in departure:
        x = q - energy
        if x <= 1e-10:
            continue
        t += duration
        if prev_t < ready < t:
            result.append((prev_x + (x - prev_x) * (ready - prev_t) / (t - prev_t), ready))
        if t > latest:
            if prev_t < latest:
                result.append((prev_x + (x - prev_x) * (latest - prev_t) / (t - prev_t), latest))
            break
        result.append((x, max(t, ready)))
        prev_x, prev_t = x, t
    return simplify(result)


def charge(arrival, curve):
    # Earliest departure at y = H(y) + min_{u <= y} [arrival(u) - H(u)].
    # Retain crossings where the affine difference first improves its running minimum.
    grid = sorted({x for x, _ in arrival} | {x for x, _ in curve})
    result = []
    best = inf
    prev_x = prev_h = prev_diff = None
    for x in grid:
        h = interpolate(curve, x)
        if x <= arrival[-1][0]:
            diff = interpolate(arrival, x) - h
            if prev_diff is not None and prev_diff > best > diff:
                fraction = (prev_diff - best) / (prev_diff - diff)
                result.append((prev_x + fraction * (x - prev_x), best + prev_h + fraction * (h - prev_h)))
            best = min(best, diff)
            prev_diff = diff
        result.append((x, h + best))
        prev_x, prev_h = x, h
    return simplify(result)


def dominates(first, second):
    if first[-1][0] < second[-1][0]:
        return False
    return (all(interpolate(first, x) <= t + 1e-9 for x, t in second) and
            all(t <= interpolate(second, x) + 1e-9 for x, t in first if x < second[-1][0]))


def find_path(data, customers, allow_swap, deadline):
    """Search direct arcs first, then physical stations in input order."""
    stops = (data.source, *customers, data.sink)
    capacity = data.battery_capacity
    latest = [data.due[node] for node in stops]
    direct_distance = 0.0
    direct_allowed = True
    for i in range(len(stops) - 2, -1, -1):
        a, b = stops[i:i + 2]
        latest[i] = min(latest[i], latest[i + 1] - data.travel_time[a][b] - data.service[a])
        if latest[i] + 1e-8 < data.ready[a]:
            return None
        direct_distance += data.distance[a][b]
        direct_allowed = direct_allowed and not data.infeasible[a][b]
    if direct_allowed and direct_distance * data.consumption_rate <= capacity + 1e-9:
        return stops

    path = [data.source]
    tried = [[] for _ in stops]

    def extend(i, energy):
        if perf_counter() >= deadline:
            raise TimeoutError
        if i == len(stops) - 1:
            return True
        if len(tried[i]) >= 8 or any(dominates(other, energy) for other in tried[i]):
            return False
        tried[i].append(energy)
        a, b = stops[i:i + 2]
        direct = propagate(data, a, b, energy, latest[i + 1], data.service[a])
        if direct:
            path.append(b)
            if extend(i + 1, direct):
                return True
            path.pop()

        for charge_node, swap_node in zip(data.charge_stations, data.swap_stations):
            for node in ((charge_node, swap_node) if allow_swap else (charge_node,)):
                finish_by = latest[i + 1] - data.travel_time[node][b]
                arrival = propagate(data, a, node, energy, min(data.due[node], finish_by), data.service[a])
                if not arrival:
                    continue
                if node == swap_node:
                    finish = arrival[0][1] + data.swap_times[node]
                    if finish > finish_by + 1e-8:
                        continue
                    departure = [(0.0, finish), (capacity, finish)]
                else:
                    departure = charge(arrival, data.charging_points[node])
                next_arrival = propagate(data, node, b, departure, latest[i + 1], 0)
                if next_arrival:
                    path.extend((node, b))
                    if extend(i + 1, next_arrival):
                        return True
                    del path[-2:]
        return False

    start = data.ready[data.source]
    if extend(0, [(0.0, start), (capacity, start)]):
        return tuple(path)
    return None
