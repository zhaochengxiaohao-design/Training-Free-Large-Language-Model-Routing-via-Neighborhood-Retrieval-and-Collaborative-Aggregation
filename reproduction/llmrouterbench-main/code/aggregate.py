#!/usr/bin/env python3
"""Aggregate complete five-seed formal results, including infeasible CostSave."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from compare import METHOD_ALIASES
from protocol import BENCHMARKS, FORMULAS, PROFILE, PROTOCOL_VERSION, SEEDS, SETTING, formal_methods


def aggregate_results(result_dir: Path):
    rows = []
    for benchmark in BENCHMARKS:
        records = []
        for seed in SEEDS:
            path = result_dir / f"{benchmark}_seed{seed}.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            if (record.get("benchmark") != benchmark or record.get("seed") != seed or
                record.get("profile") != PROFILE or record.get("protocol") != PROTOCOL_VERSION):
                raise ValueError(f"Unexpected protocol in {path}")
            if set(record["methods"]) != set(formal_methods(benchmark)):
                raise ValueError(f"All six formal methods are required for {path}")
            for method in formal_methods(benchmark):
                expected_view = SETTING[benchmark]["avengers_view" if method.startswith("avengers") else "view"]
                if record["method_views"][method] != expected_view or record["formula_versions"][method] != FORMULAS[method]:
                    raise ValueError(f"Mixed formula/view version in {path}/{method}")
            records.append(record)
        for method in formal_methods(benchmark):
            metrics = ("AvgAcc",) if benchmark == "performance" else ("AvgAcc", "PerfGain", "CostSave", "AvgCost_at_star", "CostSave_zero_if_infeasible")
            feasible_count = 0 if benchmark == "performance" else sum(record["methods"][method]["costsave_feasible"] for record in records)
            for metric in metrics:
                values = [record["methods"][method].get("CostSave" if metric == "CostSave_zero_if_infeasible" else metric)
                          for record in records]
                if metric == "CostSave_zero_if_infeasible":
                    values = [0.0 if value is None else value for value in values]
                observed = np.asarray([float(value) for value in values if value is not None], dtype=np.float64)
                if not np.isfinite(observed).all():
                    raise ValueError(f"Nonfinite result {benchmark}/{method}/{metric}")
                mean = None if not len(observed) else float(observed.mean())
                sd = None if not len(observed) else float(observed.std(ddof=0))
                variance = None if not len(observed) else float(observed.var(ddof=0))
                rows.append(dict(benchmark=benchmark, method=method, metric=metric,
                    representation=records[0]["method_views"][method], mean=mean,
                    sd_population=sd, variance_population=variance,
                    n_observed=int(len(observed)), n_expected=5, n_feasible_seeds=int(feasible_count),
                    aggregation=("feasible_seeds_only" if metric == "CostSave" else
                                 "conservative_infeasible_zero" if metric == "CostSave_zero_if_infeasible" else "all_five_seeds"),
                    display="N/A" if mean is None else f"{mean:.2f} ± {sd:.2f}"))
    return rows


def compare_summary(rows, path: Path, tolerance=1e-4):
    actual = {(row["benchmark"], row["method"], row["metric"]): row for row in rows}
    checks = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for expected in csv.DictReader(handle):
            method = METHOD_ALIASES.get(expected["method"], expected["method"])
            key = expected["benchmark"], method, expected["metric"]
            if key not in actual:
                # Reported values are not rerunnable here. Every reproduced
                # paper row, however, must be checked rather than skipped.
                if expected.get("status", "").startswith("reported"):
                    continue
                checks.append(dict(benchmark=key[0], method=key[1], metric=key[2],
                                   field="row", status="missing_reproduced_expectation", passed=False))
                continue
            value = actual[key]
            for field in ("mean", "sd_population", "variance_population"):
                text = expected.get(field, "").strip()
                exp = None if not text or text.lower() in ("n/a", "none", "null", "nan") else float(text)
                got = value[field]
                delta = None if exp is None or got is None else float(got - exp)
                passed = got is exp if exp is None or got is None else math.isfinite(exp) and abs(delta) <= tolerance
                checks.append(dict(benchmark=key[0], method=key[1], metric=key[2], field=field,
                                   expected=exp, actual=got, delta=delta, passed=bool(passed)))
            for field in ("n_observed", "n_expected", "n_feasible_seeds"):
                if expected.get(field, "").strip():
                    checks.append(dict(benchmark=key[0], method=key[1], metric=key[2], field=field,
                        expected=int(expected[field]), actual=value[field], passed=int(expected[field]) == value[field]))
    return dict(tolerance=tolerance, checks=checks, all_passed=bool(checks) and all(row["passed"] for row in checks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-summary")
    parser.add_argument("--metric-tolerance", type=float, default=1e-4)
    args = parser.parse_args()
    rows = aggregate_results(Path(args.result_dir))
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    with (output / "five_seed_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    result = dict(seeds=list(SEEDS), variance_ddof=0, rows=rows)
    if args.expected_summary:
        result["expected_comparison"] = compare_summary(rows, Path(args.expected_summary), args.metric_tolerance)
    (output / "five_seed_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(output=str(output / "five_seed_summary.csv"),
        comparison_passed=result.get("expected_comparison", {}).get("all_passed"))))
    return 2 if args.expected_summary and not result["expected_comparison"]["all_passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
