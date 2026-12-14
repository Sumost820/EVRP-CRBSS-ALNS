"""顺序调用 run_alns.py，每完成一个算例就写入批测汇总。"""

import argparse
import csv
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys

import run_alns as single


DATA_DIR = single.INSTANCE_FILE.parent
FILE_PATTERN = "*.txt"
SUMMARY_FIELDS = ("instance", "run", "status", "hasSolution", "objective", "runtime",
                  "iterations", "routeCount", "chargersPerStation", "seed", "resultDirectory", "error",
                  "searchVersion", "searchDepth", "removalChecks", "insertionChecks")


def read_result(folder, case, digest, args):
    if not (folder / "result.csv").is_file():
        return None
    try:
        with (folder / "result.csv").open(encoding="utf-8-sig", newline="") as stream:
            row, = csv.DictReader(stream)
        # Logs created before the depth option are all from the original algorithm.
        row.setdefault("searchDepth", "1")
        row.setdefault("searchVersion", "classic")
        if not (row["instance"] == case.stem and row["inputSha256"] == digest
                and int(row["searchDepth"]) == args.search_depth
                and row["searchVersion"] == single.search_version(args.search_depth)
                and int(row["seed"]) == args.seed and int(row["chargersPerStation"]) == args.chargers
                and int(row["iterationLimit"]) == args.iterations and int(row["stagnationLimit"]) == args.stagnation
                and float(row["timeLimit"]) == args.seconds and row["hasSolution"] in ("0", "1")
                and row["status"] in ("ITERATION_LIMIT", "STAGNATION_LIMIT", "TIME_LIMIT")):
            return None
        files = ["iterations.csv"]
        if row["hasSolution"] == "1":
            float(row["objective"])
            files.extend(["routes.csv", "schedule.csv"])
        return row if all((folder / name).is_file() for name in files) else None
    except (OSError, ValueError, KeyError, csv.Error):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--pattern", default=FILE_PATTERN, help="例如 C75-1-*.txt")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--search-depth", type=int, default=single.SEARCH_DEPTH)
    parser.add_argument("--chargers", type=int, default=single.CHARGERS_PER_STATION)
    parser.add_argument("--seed", type=int, default=single.SEED)
    parser.add_argument("--iterations", type=int, default=single.MAX_ITERATIONS)
    parser.add_argument("--stagnation", type=int, default=single.STAGNATION_LIMIT)
    parser.add_argument("--seconds", type=float, default=single.TIME_LIMIT_SECONDS)
    parser.add_argument("--fresh", action="store_true", help="全部重新运行")
    args = parser.parse_args()
    cases = sorted((p for p in args.data_dir.glob(args.pattern) if p.is_file()),
                   key=lambda p: [int(s) if s.isdigit() else s.casefold() for s in re.split(r"(\d+)", p.name)])
    if not cases:
        parser.error(f"没有找到算例：{args.data_dir} / {args.pattern}")
    if not (0 < args.seconds < float("inf") and args.iterations > 0 and args.chargers > 0 and args.stagnation >= 0):
        parser.error("请检查时限、迭代数、桩数和停滞代数")

    if args.search_depth < 1:
        parser.error("搜索深度必须为正整数")
    output = (args.output or single.default_output(args.search_depth)).resolve()
    batches = output / "batches"
    earlier = [output, *sorted(batches.glob("batch_*"), reverse=True)]
    batch = batches / datetime.now().strftime("batch_%Y%m%d_%H%M%S_%f")
    batch.mkdir(parents=True)
    summary = batch / "summary.csv"
    print(f"共 {len(cases)} 个算例，汇总文件 {summary}", flush=True)
    failures = 0
    with summary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for i, case in enumerate(cases, 1):
            print(f"[{i}/{len(cases)}] {case.stem}", flush=True)
            relative = Path(case.stem) / f"seed_{args.seed}"
            folder = batch / relative
            run = "new"
            error = ""
            try:
                digest = sha256(case.read_bytes()).hexdigest()
                row = None
                if not args.fresh:
                    for root in earlier:
                        row = read_result(root / relative, case, digest, args)
                        if row is not None:
                            folder, run = root / relative, "reused"
                            break
                if row is None:
                    command = [sys.executable, "-X", f"utf8={sys.flags.utf8_mode}", str(Path(single.__file__).resolve()),
                               "--instance", str(case.resolve()), "--output", str(batch),
                               "--chargers", str(args.chargers), "--seed", str(args.seed),
                               "--iterations", str(args.iterations), "--stagnation", str(args.stagnation),
                               "--seconds", str(args.seconds), "--search-depth", str(args.search_depth)]
                    code = subprocess.run(command).returncode
                    row = read_result(folder, case, digest, args)
                    if row is None or code != (0 if row["hasSolution"] == "1" else 2):
                        raise RuntimeError(f"退出码 {code}，未取得与本次运行一致的完整结果")
            except (OSError, RuntimeError) as exc:
                failures += 1
                row = {"instance": case.stem, "status": "RUN_ERROR", "seed": args.seed,
                       "chargersPerStation": args.chargers, "searchDepth": args.search_depth,
                       "searchVersion": single.search_version(args.search_depth)}
                error = str(exc)
            writer.writerow({**row, "run": run, "resultDirectory": str(folder), "error": error})
            stream.flush()
            print(f"  {run}  {row['status']}  {error}", flush=True)
    print(f"批测结束，运行错误 {failures} 个。汇总文件 {summary}")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
