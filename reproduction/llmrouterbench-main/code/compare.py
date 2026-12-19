"""Compare actual seed metrics against traceable paper-source CSV rows."""
from __future__ import annotations

import csv
import math
from pathlib import Path

METHOD_ALIASES = {"inductive_positive_pearson_item_cf": "item_cf",
                  "confidence_fusion": "confidence", "adaptive_fusion": "adaptive"}
SCALAR_METRICS = ("AvgAcc", "PerfGain", "CostSave", "AvgCost_at_star")


def _number(value):
    if value is None or str(value).strip().lower() in ("", "n/a", "na", "none", "null", "nan"):
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Expected numeric values must be finite or explicitly N/A")
    return result


def expected_values(path: Path, benchmark: str, seed: int, methods):
    result = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            setting = row.get("benchmark", row.get("setting"))
            if setting != benchmark or int(row.get("seed", "-1")) != seed:
                continue
            method = METHOD_ALIASES.get(row.get("method", ""), row.get("method", ""))
            if method not in methods:
                continue
            if "metric" in row:
                items = [(row["metric"], _number(row.get("value")))]
            else:
                items = [(metric, _number(row[metric])) for metric in SCALAR_METRICS if metric in row]
            for metric, value in items:
                if metric not in SCALAR_METRICS or (benchmark == "performance" and metric != "AvgAcc"):
                    continue
                key = method, metric
                if key in result:
                    raise ValueError(f"Duplicate expected row for {benchmark}/{seed}/{key}")
                result[key] = dict(value=value, source_record=row.get("source_record", row.get("source", "")),
                                   source_choices=row.get("source_choices", ""))
    return result


def compare_results(path: Path, result: dict, tolerance: float = 1e-4):
    if tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError("Comparison tolerance must be finite and nonnegative")
    expected = expected_values(path, result["benchmark"], result["seed"], result["methods"])
    rows = []
    wanted = ("AvgAcc",) if result["benchmark"] == "performance" else SCALAR_METRICS
    for method, metrics in result["methods"].items():
        if not any(key[0] == method for key in expected):
            rows.append(dict(method=method, metric=None, status="no_paper_reference",
                             passed=None, blocking=False))
            continue
        for metric in wanted:
            key = method, metric
            actual = metrics[metric]
            if key not in expected:
                rows.append(dict(method=method, metric=metric, actual=actual,
                                 expected=None, status="missing_expected", passed=False))
                continue
            ref = expected[key]
            exp = ref["value"]
            delta = None if actual is None or exp is None else float(actual - exp)
            passed = actual is exp if (actual is None or exp is None) else abs(delta) <= tolerance
            same_display = (actual is exp if actual is None or exp is None else
                            format(actual, ".2f") == format(exp, ".2f"))
            rows.append(dict(method=method, metric=metric, actual=actual, expected=exp,
                             delta=delta, within_tolerance=passed, same_two_decimal_display=same_display,
                             status="pass" if passed else "numeric_mismatch", passed=passed,
                             source_record=ref["source_record"], source_choices=ref["source_choices"]))
    checked = [row for row in rows if row["passed"] is not None]
    return dict(expected_csv=str(path), tolerance=tolerance, rows=rows,
                n_numeric_checks=len(checked),
                methods_without_reference=[row["method"] for row in rows if row["passed"] is None],
                all_passed=bool(checked) and all(row["passed"] for row in checked))
