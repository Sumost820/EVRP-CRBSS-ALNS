"""ALNS destroy and repair operators on customer sequences."""

from dataclasses import dataclass
from functools import lru_cache
from math import inf
from time import perf_counter

from evaluation import Evaluator, route_cost


TOL = 1e-7


@dataclass(frozen=True, slots=True)
class RouteInfo:
    nodes: tuple[int, ...]          # Includes both depots.
    load: float
    distance: float
    earliest_departure: tuple[float, ...]
    latest_start: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class RouteEstimate:
    cost: float
    needs_swap: bool


class CustomerOperators:
    """Filter moves by load and time windows, then optionally price replenishment."""

    def __init__(self, instance, rng, check_clock, *, replenishment_path=None, deadline=inf,
                 search_depth=1):
        self.instance = instance
        self.rng = rng
        self.check_clock = check_clock
        self.deadline = deadline
        self.replenishment_path = replenishment_path or Evaluator(instance).replenishment_path
        self.fleet = instance.charge_vehicle_count + instance.swap_vehicle_count
        self.search_depth = search_depth
        self.removal_checks = self.insertion_checks = 0
        # The same unchanged routes occur in many consecutive search iterations.
        self._info = lru_cache(maxsize=8192)(self._build_route_info)
        self._position = lru_cache(maxsize=65536)(self._best_position)
        self._estimate = lru_cache(maxsize=20000)(self._route_estimate)
        customers = instance.customers
        distance_scale = max(1.0, max((instance.distance[a][b] for a in customers for b in customers), default=0))
        ready = [instance.ready[c] for c in customers]
        demand = [instance.demand[c] for c in customers]
        window_scale = max(1.0, max(ready) - min(ready)) if ready else 1.0
        demand_scale = max(1.0, max(demand) - min(demand)) if demand else 1.0
        self.relatedness = {
            a: {
                b: 9 * instance.distance[a][b] / distance_scale
                + 3 * abs(instance.ready[a] - instance.ready[b]) / window_scale
                + 2 * abs(instance.demand[a] - instance.demand[b]) / demand_scale
                for b in customers
            }
            for a in customers
        }

    def _build_route_info(self, order):
        data = self.instance
        nodes = (data.source, *order, data.sink)
        departure = [data.ready[data.source]]
        distance = 0.0
        for a, b in zip(nodes, nodes[1:]):
            start = max(data.ready[b], departure[-1] + data.travel_time[a][b])
            departure.append(start + data.service[b])
            distance += data.distance[a][b]
        latest = [data.due[node] for node in nodes]
        for i in range(len(nodes) - 2, -1, -1):
            a, b = nodes[i:i + 2]
            latest[i] = min(latest[i], latest[i + 1] - data.service[a] - data.travel_time[a][b])
        return RouteInfo(nodes, sum(data.demand[c] for c in order), distance,
                         tuple(departure), tuple(latest))

    def direct_distance(self, plan):
        return sum(self._info(order).distance for order in plan)

    def _route_estimate(self, order):
        """Use the same single-route witness as the evaluator. No shared devices are reserved."""
        if not order:
            return RouteEstimate(0.0, False)
        self.check_clock()
        data = self.instance
        try:
            path = self.replenishment_path(order, data.swap_vehicle_count > 0, self.deadline)
        except TimeoutError:
            self.check_clock()
            raise
        if path is None:
            return None
        return RouteEstimate(*route_cost(data, path))

    def _positions(self, order, customer):
        """Insertion positions meeting the direct travel, load and time-window bounds."""
        data = self.instance
        info = self._info(order)
        if info.load + data.demand[customer] > data.load_capacity + TOL:
            return
        for index, (a, b) in enumerate(zip(info.nodes, info.nodes[1:])):
            start = max(data.ready[customer], info.earliest_departure[index] + data.travel_time[a][customer])
            if start > data.due[customer] + TOL:
                continue
            arrival_at_b = start + data.service[customer] + data.travel_time[customer][b]
            if arrival_at_b > info.latest_start[index + 1] + TOL:
                continue
            cost = info.distance + data.distance[a][customer] + data.distance[customer][b] - data.distance[a][b]
            yield index, cost

    def _best_position(self, order, customer):
        best_index, best_cost = -1, inf
        for index, cost in self._positions(order, customer):
            if cost < best_cost - TOL:
                best_index, best_cost = index, cost
        return best_index, best_cost

    def _insertion_row(self, plan, customer):
        self.check_clock()
        row = [self._position(order, customer) for order in plan]
        if len(plan) < self.fleet:
            row.append(self._position((), customer))
        return row

    @staticmethod
    def _insert(plan, route, index, customer):
        if route == len(plan):
            plan.append((customer,))
        else:
            order = plan[route]
            plan[route] = order[:index] + (customer,) + order[index:]

    def initial(self, attempt):
        """Build a customer plan while retaining a replenishment path for each route."""
        pending = list(self.instance.customers)
        self.rng.shuffle(pending)
        if attempt % 3 == 0:
            pending.sort(key=self.instance.due.__getitem__)
        elif attempt % 3 == 2:
            pending.sort(key=self.instance.distance[self.instance.source].__getitem__, reverse=True)
        plan = []
        needs_swap = []
        remaining_swap_vehicles = self.instance.swap_vehicle_count
        for customer in pending:
            self.check_clock()
            candidates = []
            orders = [*plan, ()] if len(plan) < self.fleet else plan
            for route, order in enumerate(orders):
                old_distance = self._info(order).distance
                for position, cost in self._positions(order, customer):
                    candidates.append((cost - old_distance, route, position))
            for _, route, position in sorted(candidates):
                self.check_clock()
                order = orders[route]
                updated = order[:position] + (customer,) + order[position:]
                # Replacing a route releases its current vehicle before assigning the new order.
                previous_swap = needs_swap[route] if order else False
                available = remaining_swap_vehicles + int(previous_swap)
                try:
                    path = self.replenishment_path(updated, available > 0,
                                                   min(self.deadline, perf_counter() + 2.0))
                except TimeoutError:
                    self.check_clock()
                    continue
                if path is None:
                    continue
                uses_swap = any(node in self.instance.swap_stations for node in path)
                remaining_swap_vehicles = available - int(uses_swap)
                if order:
                    plan[route] = updated
                    needs_swap[route] = uses_swap
                else:
                    plan.append(updated)
                    needs_swap.append(uses_swap)
                break
            else:
                return None
        return plan

    def _biased_index(self, count):
        return min(count - 1, int(count * self.rng.random() ** 6))

    def _worst_removal(self, plan, count):
        data = self.instance
        removed = []
        for _ in range(count):
            self.check_clock()
            savings = []
            for route, order in enumerate(plan):
                nodes = self._info(order).nodes
                extra = 0.0
                if self.search_depth > 1:
                    old = self._estimate(order)
                    if old is not None:
                        extra = old.cost - self._info(order).distance
                for i, customer in enumerate(order):
                    a, b = nodes[i], nodes[i + 2]
                    shortcut = data.distance[a][b] if len(order) > 1 else 0
                    saving = data.distance[a][customer] + data.distance[customer][b] - shortcut
                    savings.append((saving + extra, route, i))
            savings.sort(key=lambda entry: entry[0], reverse=True)
            if self.search_depth > 1:
                # The bypass distance is an optimistic bound on the new route cost.
                priced = []
                for _, r, i in savings[:self.search_depth]:
                    seq = plan[r]
                    self.removal_checks += 1
                    old = self._estimate(seq)
                    new = self._estimate(seq[:i] + seq[i + 1:])
                    if old is not None and new is not None:
                        priced.append((old.cost - new.cost, r, i))
                if priced:
                    savings = sorted(priced, key=lambda entry: entry[0], reverse=True)
            _, route, index = savings[self._biased_index(len(savings))]
            order = plan[route]
            removed.append(order[index])
            if len(order) == 1:
                del plan[route]
            else:
                plan[route] = order[:index] + order[index + 1:]
        return removed

    def _remove(self, plan, operator, count):
        if operator == 1:
            return self._worst_removal(plan, count)
        pool = list(self.instance.customers)
        self.rng.shuffle(pool)
        if operator == 0:
            removed = pool[:count]
        else:
            removed = [pool.pop()]
            while len(removed) < count:
                pivot = self.rng.choice(removed)
                pool.sort(key=self.relatedness[pivot].__getitem__)
                removed.append(pool.pop(self._biased_index(len(pool))))
        removed_set = set(removed)
        remaining_routes = []
        for order in plan:
            kept = tuple(c for c in order if c not in removed_set)
            if kept:
                remaining_routes.append(kept)
        plan[:] = remaining_routes
        return removed

    def _priced_insertion(self, plan, customer, estimates):
        """Compare actual incremental costs for a shortlist of positions, including new routes."""
        self.check_clock()
        options = []
        used = sum(e.needs_swap for e in estimates if e is not None)
        orders = [*plan, ()] if len(plan) < self.fleet else plan
        for r, order in enumerate(orders):
            old = estimates[r] if order else self._estimate(())
            old_cost = old.cost if old is not None else self._info(order).distance
            for pos, distance in self._positions(order, customer):
                options.append((distance - old_cost, r, pos, old_cost))
        best = None
        # Expand beyond the shortlist only if it offered no usable placement.
        for rank, (bound, r, pos, old_cost) in enumerate(sorted(options)):
            if best is not None and (rank >= self.search_depth or bound >= best[0] - TOL):
                break
            self.insertion_checks += 1
            order = orders[r]
            old = estimates[r] if order else self._estimate(())
            updated = order[:pos] + (customer,) + order[pos:]
            new = self._estimate(updated)
            if new is None:
                continue
            released = int(old is not None and old.needs_swap)
            if used - released + new.needs_swap > self.instance.swap_vehicle_count:
                continue
            delta = new.cost - old_cost
            if best is None or delta < best[0] - TOL:
                best = (delta, r, pos, new)
        return best

    def _repair(self, plan, pending, k):
        self.rng.shuffle(pending)
        rows = [self._insertion_row(plan, customer) for customer in pending]
        estimates = [self._estimate(order) for order in plan] if self.search_depth > 1 else None
        while pending:
            self.check_clock()
            selected = -1
            highest_priority, highest_regret, cheapest = -1, -1.0, inf
            old_costs = [self._info(order).distance for order in plan] + [0.0]
            for i, row in enumerate(rows):
                ranked = sorted((cost - old_costs[route], route)
                                for route, (position, cost) in enumerate(row) if position >= 0)
                if not ranked:
                    continue
                first, route = ranked[0]
                count = min(k, len(ranked))
                priority = k - count
                regret = sum(delta - first for delta, _ in ranked[1:k]) if count == k else 0
                better_tie = (regret > highest_regret + TOL
                              or (abs(regret - highest_regret) <= TOL and first < cheapest - TOL))
                if priority > highest_priority or (priority == highest_priority and better_tie):
                    selected, best_route = i, route
                    highest_priority, highest_regret, cheapest = priority, regret, first
            if selected == -1:
                return False
            # Greedy/regret selects the next customer. In deep mode the actual
            # placement can differ from the best direct-distance insertion.
            if estimates is not None:
                move = self._priced_insertion(plan, pending[selected], estimates)
                if move is None:
                    return False
                _, best_route, position, updated = move
                if best_route == len(plan):
                    estimates.append(updated)
                else:
                    estimates[best_route] = updated
            else:
                position = rows[selected][best_route][0]
            opened = best_route == len(plan)
            rows.pop(selected)
            self._insert(plan, best_route, position, pending.pop(selected))
            # Only the changed route needs new positions. A newly opened route
            # also exposes a fresh empty route whenever fleet capacity permits.
            for customer, row in zip(pending, rows):
                row[best_route] = self._position(plan[best_route], customer)
                if opened and len(plan) < self.fleet:
                    row.append(self._position((), customer))
        return True

    def propose(self, current, destroy, k, q):
        plan = current.copy()
        removed = self._remove(plan, destroy, q)
        return plan if self._repair(plan, removed, k) else None
