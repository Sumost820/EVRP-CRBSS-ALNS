"""Small, deterministic destroy/repair and batch-reuse checks."""

import csv
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from operators import CustomerOperators
from run_alns import SEARCH_VERSION
from run_alns_batch import read_result
from search import run_alns


def operators(depth, paths, *, charge_count=0, swap_count=1):
    # Customers 1, 2 and 3 lie on a line. Node 4 is an off-route swap station.
    x = [0, 1, 2, 3, 7, 0]
    distances = [[abs(a - b) for b in x] for a in x]
    data = SimpleNamespace(
        source=0, sink=5, customers=(1, 2, 3), swap_stations=(4,),
        charge_vehicle_count=charge_count, swap_vehicle_count=swap_count, swap_cost=3,
        distance=distances, travel_time=distances, load_capacity=10,
        ready=[0] * 6, due=[100] * 6, demand=[0, 1, 1, 1, 0, 0], service=[0] * 6,
    )
    return CustomerOperators(data, random.Random(1), lambda: None, search_depth=depth,
                             replenishment_path=lambda seq, allow, end: paths.get(seq, (0, *seq, 5)))


class DepthTests(unittest.TestCase):
    def test_classic_tie_and_second_position(self):
        paths = {(2, 1): (0, 2, 4, 1, 5)}
        for k in (1, 2, 3):
            for depth, expected in [(1, (2, 1)), (2, (1, 2))]:
                plan = [(1,)]
                op = operators(depth, paths)
                self.assertTrue(op._repair(plan, [2], k))
                self.assertEqual(plan, [expected])
                self.assertEqual(op.insertion_checks, 0 if depth == 1 else 2)

    def test_infeasible_shortlist_can_expand(self):
        # Both cheapest positions fail the energy check. The third is feasible.
        op = operators(2, {(1, 2, 3): None, (1, 3, 2): None})
        plan = [(1, 2)]
        self.assertTrue(op._repair(plan, [3], 1))
        self.assertEqual(plan, [(3, 1, 2)])
        self.assertEqual(op.insertion_checks, 3)

    def test_swap_vehicle_is_released_when_a_route_is_replaced(self):
        paths = {(1,): (0, 4, 1, 5), (2, 1): (0, 4, 2, 1, 5), (1, 2): None}
        op = operators(2, paths)
        self.assertTrue(op._repair([(1,)], [2], 1))
        # The swap vehicle on route 1 cannot also be assigned to a second route.
        paths.update({(2, 1): None, (2, 3): (0, 4, 2, 3, 5), (3, 2): (0, 4, 3, 2, 5)})
        op = operators(2, paths, charge_count=1)
        self.assertFalse(op._repair([(1,), (3,)], [2], 1))

    def test_removal_accounts_for_lost_replenishment_options(self):
        # Removing customer 3 saves direct distance but requires a costly detour.
        paths = {(1, 2): (0, 4, 1, 2, 5)}
        plan = [(1, 2, 3)]
        self.assertEqual(operators(1, paths)._worst_removal(plan.copy(), 1), [3])
        op = operators(3, paths)
        self.assertNotEqual(op._worst_removal(plan, 1), [3])
        self.assertEqual(op.removal_checks, 3)

    def test_invalid_depth(self):
        for value in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                run_alns(None, None, search_depth=value)

    def test_batch_reuse_separates_versions_and_depths(self):
        args = SimpleNamespace(seed=1, chargers=2, iterations=5, stagnation=0, seconds=10, search_depth=1)
        row = dict(instance="test", inputSha256="hash", seed=1, chargersPerStation=2,
                   iterationLimit=5, stagnationLimit=0, timeLimit=10, hasSolution=0, status="ITERATION_LIMIT")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "iterations.csv").touch()
            for fields in ({}, {"searchDepth": 3, "searchVersion": SEARCH_VERSION}):
                with (folder / "result.csv").open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=[*row, *fields])
                    writer.writeheader()
                    writer.writerow({**row, **fields})
                for depth in (1, 2, 3):
                    args.search_depth = depth
                    found = read_result(folder, Path("test.txt"), "hash", args)
                    self.assertEqual(found is not None, depth == fields.get("searchDepth", 1))


if __name__ == "__main__":
    unittest.main()
