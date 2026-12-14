"""Adaptive large neighborhood search for a fleet of electric delivery vehicles."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

from operators import CustomerOperators

if TYPE_CHECKING:
    from evaluation import Solution


HISTORY_FIELDS = (
    "iteration", "elapsed_seconds", "event", "destroy", "repair", "removed_count",
    "candidate_objective", "current_objective", "best_objective", "provisional_distance",
    "accepted", "improved", "iterations_since_improvement",
)
DESTROY_NAMES = ("random-removal", "worst-removal", "shaw-removal")
REPAIR_NAMES = ("greedy-insertion", "regret-2", "regret-3")
TOL = 1e-7


class _Deadline(Exception):
    pass


@dataclass
class OperatorStat:
    name: str
    uses: int = 0
    weight: float = 1.0
    segment_uses: int = 0
    segment_score: float = 0.0

    def update_weight(self):
        if self.segment_uses:
            mean_reward = self.segment_score / self.segment_uses
            self.weight = max(0.01, 0.9 * self.weight + 0.1 * mean_reward)
        self.segment_uses = 0
        self.segment_score = 0.0


@dataclass
class SearchResult:
    best: Solution | None
    elapsed: float
    status: str
    iterations: int
    iterations_since_improvement: int
    global_checks: int
    feasible_candidates: int
    operators: list[OperatorStat]
    removal_checks: int
    insertion_checks: int


@dataclass
class _Trial:
    event: str
    objective: float | None = None
    accepted: bool = False
    improved: bool = False
    reward: int = 0
    provisional_distance: float | None = None


def run_alns(instance, evaluator, *, seed=1, max_iterations=200_000, stagnation_limit=50_000,
             time_limit=7_200.0, on_iteration=None, search_depth=1) -> SearchResult:
    """Invoke on_iteration with one history row for initialization and every completed iteration."""
    if time_limit <= 0 or not math.isfinite(time_limit):
        raise ValueError("time_limit must be positive and finite")
    if max_iterations < 0 or stagnation_limit < 0:
        raise ValueError("Iteration limits must be nonnegative")
    if type(search_depth) is not int or search_depth < 1:
        raise ValueError("search_depth must be a positive integer")
    if not instance.customers:
        raise ValueError("The instance must have at least one customer")

    started = perf_counter()
    deadline = started + time_limit
    rng = random.Random(seed)

    def check_clock():
        if perf_counter() >= deadline:
            raise _Deadline

    destroy_ops = [OperatorStat(name) for name in DESTROY_NAMES]
    repair_ops = [OperatorStat(name) for name in REPAIR_NAMES]

    def draw(group):
        idx, = rng.choices(range(len(group)), weights=[op.weight for op in group], k=1)
        group[idx].uses += 1
        group[idx].segment_uses += 1
        return idx

    visited = set()
    current_plan = None
    current_key = None
    current_cost = math.inf
    best = None
    temperature = 0.0
    global_checks = feasible_candidates = 0

    def consider(proposal, restart):
        nonlocal current_plan, current_key, current_cost, best, temperature
        nonlocal global_checks, feasible_candidates
        if proposal is None:
            return _Trial("construction_failed" if restart else "repair_failed")
        key = tuple(sorted(proposal))
        if best is not None and key == current_key:
            return _Trial("same_plan")

        previous_cost = current_cost
        acceptance_limit = previous_cost - temperature * math.log(max(1e-15, rng.random()))
        budget = min(2.0 if best is not None else 5.0, deadline - perf_counter())
        if budget <= 0:
            raise _Deadline
        global_checks += 1
        candidate = evaluator(key, budget)
        if candidate is None:
            distance = operators.direct_distance(proposal) if restart else None
            return _Trial("no_verified_solution", provisional_distance=distance)

        feasible_candidates += 1
        objective = candidate.objective
        first_feasible = best is None
        improved = first_feasible or objective < best.objective - TOL
        if not improved and objective > acceptance_limit + TOL:
            return _Trial("rejected", objective)
        unseen = key not in visited
        visited.add(key)
        current_plan, current_key, current_cost = proposal, key, objective
        if improved:
            best = candidate
        if first_feasible or temperature == 0:
            temperature = max(1e-8, -0.05 * objective / math.log(0.5))
        if improved:
            reward = 33
        elif unseen and objective < previous_cost - TOL:
            reward = 9
        else:
            reward = 13 if unseen else 0
        return _Trial("new_best" if improved else "accepted", objective, True, improved, reward)

    iterations = stagnant = 0
    attempts = 0
    n = len(instance.customers)
    min_removed = max(1, math.ceil(0.10 * n))
    max_removed = max(min_removed, math.floor(0.30 * n))

    def record(trial, destroy="", repair="", removed_count=0):
        if on_iteration is None:
            return
        on_iteration({
            "iteration": iterations,
            "elapsed_seconds": perf_counter() - started,
            "event": trial.event,
            "destroy": destroy,
            "repair": repair,
            "removed_count": removed_count,
            "candidate_objective": trial.objective,
            "current_objective": current_cost if best is not None else None,
            "best_objective": best.objective if best is not None else None,
            "provisional_distance": trial.provisional_distance,
            "accepted": trial.accepted,
            "improved": trial.improved,
            "iterations_since_improvement": stagnant,
        })

    status = "ITERATION_LIMIT"
    try:
        operators = CustomerOperators(instance, rng, check_clock, deadline=deadline,
                                      search_depth=search_depth,
                                      replenishment_path=getattr(evaluator, "replenishment_path", None))
        trial = consider(operators.initial(attempts), restart=True)
        attempts += 1
        record(trial)
        while iterations < max_iterations:
            check_clock()
            next_iteration = iterations + 1
            destroy_name = repair_name = ""
            q = 0
            if best is None:
                trial = consider(operators.initial(attempts), restart=True)
                attempts += 1
            else:
                d, r = draw(destroy_ops), draw(repair_ops)
                destroy_name, repair_name = destroy_ops[d].name, repair_ops[r].name
                q = rng.randint(min_removed, max_removed)
                proposal = operators.propose(current_plan, d, r + 1, q)
                trial = consider(proposal, restart=False)
                destroy_ops[d].segment_score += trial.reward
                repair_ops[r].segment_score += trial.reward
            iterations = next_iteration
            stagnant = 0 if trial.improved else stagnant + 1
            temperature *= 0.99975
            if iterations % 100 == 0:
                for op in (*destroy_ops, *repair_ops):
                    op.update_weight()
            record(trial, destroy_name, repair_name, q)
            if stagnation_limit > 0 and stagnant >= stagnation_limit:
                status = "STAGNATION_LIMIT"
                break
    except _Deadline:
        status = "TIME_LIMIT"
        if attempts == 0:
            record(_Trial("initialization_timeout"))
    return SearchResult(best, perf_counter() - started, status, iterations, stagnant,
                        global_checks, feasible_candidates, destroy_ops + repair_ops,
                        operators.removal_checks, operators.insertion_checks)
