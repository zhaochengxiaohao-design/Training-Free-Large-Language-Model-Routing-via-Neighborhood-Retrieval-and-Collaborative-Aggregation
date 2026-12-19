#!/usr/bin/env python3
"""Run the five-seed LLMRouterBench Performance and Performance-Cost experiments."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--metric-tolerance", type=float, default=1e-4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 2 or args.threads < 1 or args.batch_size < 0:
        parser.error("workers must be 1–2; threads positive; batch-size nonnegative")

    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        parser.error(f"Output directory is not empty: {out}; choose a new path or use --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(args.threads)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    jobs = [(benchmark, seed) for benchmark in ("performance", "performance_cost")
            for seed in (42, 2024, 2025, 3407, 999)]

    def run_one(job: tuple[str, int]) -> dict:
        benchmark, seed = job
        command = [sys.executable, str(CODE / "main.py"),
                   "--benchmark", benchmark, "--seed", str(seed),
                   "--input", str(ROOT / "inputs" / f"{benchmark}.npz"),
                   "--output-dir", str(out),
                   "--expected-csv", str(ROOT / "expected" / "paper_seed_metrics.csv"),
                   "--metric-tolerance", str(args.metric_tolerance),
                   "--batch-size", str(args.batch_size)]
        if args.overwrite:
            command.append("--overwrite")
        log = logs / f"{benchmark}_seed{seed}.log"
        with log.open("w", encoding="utf-8") as stream:
            process = subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                                     stderr=subprocess.STDOUT, check=False)
        return {"benchmark": benchmark, "seed": seed, "exit_code": process.returncode,
                "log": str(log.relative_to(out))}

    statuses = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_one, job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            statuses.append(row)
            print(json.dumps(row), flush=True)
    (out / "run_status.json").write_text(json.dumps(statuses, indent=2) + "\n", encoding="utf-8")

    import aggregate
    import protocol
    protocol.BENCHMARKS = ("performance", "performance_cost")
    aggregate.BENCHMARKS = protocol.BENCHMARKS
    summary_rows = aggregate.aggregate_results(out)
    summary = aggregate.compare_summary(summary_rows,
        ROOT / "expected" / "paper_main_summary.csv", args.metric_tolerance)
    summary_dir = out / "summary"
    summary_dir.mkdir(exist_ok=True)
    import csv
    with (summary_dir / "five_seed_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader(); writer.writerows(summary_rows)
    (summary_dir / "five_seed_summary.json").write_text(
        json.dumps({"benchmarks": list(protocol.BENCHMARKS), "seeds": list(protocol.SEEDS),
                    "expected_comparison": summary, "rows": summary_rows},
                   indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    passed = all(x["exit_code"] == 0 for x in statuses) and summary["all_passed"]
    print(json.dumps({"summary": str(summary_dir / "five_seed_summary.json"),
                      "all_expected_checks_passed": passed,
                      "failed_job_comparisons": sum(x["exit_code"] != 0 for x in statuses)}, ensure_ascii=False))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
