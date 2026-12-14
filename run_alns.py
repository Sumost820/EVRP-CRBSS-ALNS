"""运行单个算例。可在下方修改算例路径和参数，也可以使用命令行参数。"""

import argparse
import csv
from datetime import datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import perf_counter

from evaluation import Evaluator
from instance import load_instance
from search import HISTORY_FIELDS, run_alns


PROJECT_DIR = Path(__file__).resolve().parent
INSTANCE = "RC75-2-10.txt"
INSTANCE_FILE = PROJECT_DIR / "data" / "N75" / INSTANCE
CHARGERS_PER_STATION = 2
SEED = 2
MAX_ITERATIONS = 50000
STAGNATION_LIMIT = 12500
TIME_LIMIT_SECONDS = 1200
PRINT_EVERY = 100
SEARCH_DEPTH = 3  # 1 preserves the original distance-based search.
SEARCH_VERSION = "replenishment-v1"
RESULTS_DIR = PROJECT_DIR / "results"


def default_output(depth):
    return RESULTS_DIR if depth == 1 else RESULTS_DIR / f"depth_{depth}"


def search_version(depth):
    return "classic" if depth == 1 else SEARCH_VERSION


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--instance", type=Path, default=INSTANCE_FILE, help="算例文件地址")
    p.add_argument("--chargers", type=int, default=CHARGERS_PER_STATION)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--iterations", type=int, default=MAX_ITERATIONS, help="最大迭代代数")
    p.add_argument("--stagnation", type=int, default=STAGNATION_LIMIT, help="连续无改进代数，0 表示关闭")
    p.add_argument("--seconds", type=float, default=TIME_LIMIT_SECONDS, help="搜索时限（秒）")
    p.add_argument("--print-every", type=int, default=PRINT_EVERY, help="控制台每隔多少代打印一次")
    p.add_argument("--search-depth", type=int, default=SEARCH_DEPTH,
                   help="1 沿用原算法，较大值对多个移除与插入位置比较含补能的路线成本")
    p.add_argument("--output", type=Path, help="结果根目录")
    args = p.parse_args()
    if args.search_depth < 1:
        p.error("搜索深度必须为正整数")
    if args.output is None:
        args.output = default_output(args.search_depth)
    if not args.instance.is_file():
        p.error(f"找不到算例文件 {args.instance}")
    if not isfinite(args.seconds) or args.seconds <= 0 or args.iterations < 1 or args.chargers < 1:
        p.error("时限、迭代上限和每站桩数必须为正数")
    if args.stagnation < 0 or args.print_every < 1:
        p.error("无改进代数必须非负，打印间隔必须为正数")
    return args


def write_solution(folder, instance, solution):
    with (folder / "routes.csv").open("w", newline="", encoding="utf-8-sig") as paths, \
            (folder / "schedule.csv").open("w", newline="", encoding="utf-8-sig") as schedule:
        routes_writer, visits_writer = csv.writer(paths), csv.writer(schedule)
        routes_writer.writerow(["RouteID", "Type", "Cost", "Path", "NamedPath"])
        visits_writer.writerow(["route", "position", "node", "arrival", "start", "departure",
                                "arrivalEnergy", "departureEnergy", "chargerId"])
        for rid, route in enumerate(solution.routes, 1):
            named_path = " -> ".join(instance.node_label(n) for n in route.path)
            routes_writer.writerow([rid, route.vehicle_type, route.cost,
                                    "-".join(map(str, route.path)) + "-", named_path])
            print(f"  {rid:2d}  {route.vehicle_type}  {route.cost:10.4f}  {named_path}")
            for pos, v in enumerate(route.visits):
                visits_writer.writerow([rid, pos, v.node, v.arrival, v.start, v.departure,
                                        v.arrival_energy, v.departure_energy, v.charger_id])


def main():
    args = arguments()
    started = perf_counter()
    input_hash = sha256(args.instance.read_bytes()).hexdigest()
    instance = load_instance(args.instance, args.chargers)
    folder = args.output.resolve() / args.instance.stem / f"seed_{args.seed}"
    if folder.exists():
        folder = folder.with_name(folder.name + datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))
    folder.mkdir(parents=True)
    print(f"算例 {args.instance.resolve()}\n搜索深度 {args.search_depth}\n结果目录 {folder}", flush=True)

    with (folder / "iterations.csv").open("w", newline="", encoding="utf-8-sig") as log:
        writer = csv.DictWriter(log, fieldnames=HISTORY_FIELDS)
        writer.writeheader()

        def record(row):
            writer.writerow(row)
            if row["improved"] or row["iteration"] % args.print_every == 0:
                best = row["best_objective"]
                best_text = f"{best:.4f}" if best is not None else "尚无可行解"
                print(f"第 {row['iteration']:>6} 代  已用 {row['elapsed_seconds']:.2f} 秒  "
                      f"最好目标 {best_text}  连续无改进 {row['iterations_since_improvement']} 代", flush=True)
                log.flush()

        with Evaluator(instance) as evaluator:
            result = run_alns(instance, evaluator, seed=args.seed, max_iterations=args.iterations,
                              stagnation_limit=args.stagnation, time_limit=args.seconds, on_iteration=record,
                              search_depth=args.search_depth)
    best = result.best
    swaps = None
    distance = None
    if best is not None:
        swaps = sum(n in instance.swap_stations for route in best.routes for n in route.path)
        distance = sum(instance.distance[a][b] for route in best.routes for a, b in zip(route.path, route.path[1:]))
        print(f"最终可行目标 {best.objective:.6f}，共 {len(best.routes)} 条路线")
        write_solution(folder, instance, best)
    else:
        print("本次预算内未找到可行解。")
    wall_seconds = perf_counter() - started
    summary = {
        "instance": args.instance.stem, "inputFile": str(args.instance.resolve()),
        "inputSha256": input_hash, "status": result.status,
        "hasSolution": int(best is not None), "objective": best.objective if best is not None else None,
        "runtime": result.elapsed, "wallSeconds": wall_seconds, "routeCount": len(best.routes) if best else 0,
        "chargersPerStation": args.chargers, "seed": args.seed, "timeLimit": args.seconds,
        "iterationLimit": args.iterations, "iterations": result.iterations, "stagnationLimit": args.stagnation,
        "iterationsSinceImprovement": result.iterations_since_improvement, "globalChecks": result.global_checks,
        "feasibleCandidates": result.feasible_candidates, "distanceCost": distance, "swapVisits": swaps,
        "swapCost": swaps * instance.swap_cost if swaps is not None else None,
        "searchVersion": search_version(args.search_depth),
        "searchDepth": args.search_depth, "removalChecks": result.removal_checks,
        "insertionChecks": result.insertion_checks,
    }
    with (folder / "result.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary)
        writer.writeheader()
        writer.writerow(summary)
    print(f"{result.status}，完成 {result.iterations} 代，搜索用时 {result.elapsed:.2f} 秒，"
          f"总用时 {wall_seconds:.2f} 秒。\n结果目录 {folder}")
    return 0 if best is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
