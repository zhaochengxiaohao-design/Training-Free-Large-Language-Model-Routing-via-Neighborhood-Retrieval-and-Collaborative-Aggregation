#!/usr/bin/env python3
"""Run the six frozen formal methods from portable preprocessed arrays."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import socket
import time
from pathlib import Path

import numpy as np

from avengers import formal_routes
from compare import compare_results
from data import array_hash, file_hash, load_benchmark
from metrics import evaluate_choice, evaluate_curve, metric_summary, reference_anchor, route_alpha
from predictors import predict_methods
from protocol import (ADAPTIVE, ALPHA_PRIMARY, ALPHA_SENSITIVITY, BENCHMARKS, FORMULAS,
                      PROFILE, PROTOCOL_VERSION, PROX_K, PROX_TAU, SEEDS, SETTING, formal_methods)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def versions():
    packages = {}
    for name in ("numpy", "scikit-learn", "scipy", "torch"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return packages


def run(args):
    started = time.perf_counter()
    methods = tuple(args.methods or formal_methods(args.benchmark))
    allowed = set(formal_methods(args.benchmark))
    if len(set(methods)) != len(methods) or not set(methods) <= allowed:
        raise ValueError(f"Frozen methods for {args.benchmark} are {sorted(allowed)}")
    input_path, output = Path(args.input).resolve(), Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    stem = f"{args.benchmark}_seed{args.seed}"
    result_path = output / f"{stem}.json"
    if result_path.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite {result_path}; use a new directory")
    loaded = load_benchmark(input_path, args.benchmark, args.seed)
    train, test = loaded.train, loaded.test
    family = args.benchmark == "routerbench"
    regular = tuple(method for method in methods if not method.startswith("avengers"))
    predictions, cost_heads, predictor_audit = ({}, {}, {})
    if regular:
        predictions, cost_heads, predictor_audit = predict_methods(
            train.x, test.x, train.y, train.c, train.y_reference, args.benchmark,
            regular, device=args.device, batch_size=args.batch_size)
    result = dict(protocol=PROTOCOL_VERSION, benchmark=args.benchmark, seed=args.seed,
                  profile=PROFILE, methods={}, curves=[], parameters={}, method_views={},
                  formula_versions={}, method_references={}, predictor_audit=predictor_audit)
    result["reference"] = reference_anchor(args.benchmark, loaded.models, test.y, test.c, test.datasets)
    route_arrays = {}
    for method in methods:
        cluster = method.startswith("avengers")
        reference_precision = method in ("query_knn", "item_cf")
        labels = test.y_reference if reference_precision else test.y
        anchor = reference_anchor(args.benchmark, loaded.models, labels, test.c, test.datasets)
        result["method_references"][method] = anchor
        result["method_views"][method] = SETTING[args.benchmark]["avengers_view" if cluster else "view"]
        result["formula_versions"][method] = FORMULAS[method]
        if cluster:
            choices, axis, parameters = formal_routes(train.x_avengers, test.x_avengers,
                train.y, train.c, args.benchmark, args.seed)
            result["parameters"][method] = parameters
        else:
            pred, cmat = predictions[method], cost_heads[method]
            if args.benchmark == "performance":
                choices = np.argmax(pred, axis=1).astype(np.int16)[None, :]
                axis = np.asarray([], dtype=np.float64)
            else:
                axis = np.asarray(ALPHA_PRIMARY, dtype=np.float64)
                choices = np.asarray([route_alpha(pred, cmat, alpha) for alpha in ALPHA_PRIMARY], dtype=np.int16)
            params = dict(SETTING[args.benchmark])
            params.pop("avengers_view")
            if method == "adaptive":
                params.update(ADAPTIVE[args.benchmark])
                params["peer"] = "signed Pearson softmax with mean-level correction"
            elif method == "confidence":
                params["peer"] = "positive Pearson residual Item-CF"
                params["adaptive_parameters_read"] = []
                params["gate"] = "(R/Z)*clip(1-4V,0,1)"
                result["formula_versions"]["confidence_peer"] = FORMULAS["confidence_peer"]
            elif method == "proxrouter":
                params.update(k=PROX_K, tau=PROX_TAU, cost_k=PROX_K, cost_tau=PROX_TAU)
            params["numeric_path"] = "reference_float64_v5" if reference_precision else (
                "query_float32_peer_and_gate_float64" if method == "confidence" else "formal_float32_v1")
            result["parameters"][method] = params
        route_arrays[method] = choices
        route_arrays[method + "_alphas"] = axis
        if args.benchmark == "performance":
            metrics = evaluate_choice(choices[0], labels, test.c, test.datasets, family)
            result["methods"][method] = dict(AvgAcc=metrics["AvgAcc"], choice_sha256=metrics["choice_sha256"])
        else:
            rows = evaluate_curve(method, choices, axis, labels, test.c, test.datasets, family,
                                  "avengers_0.01" if cluster else "primary_0.02")
            result["curves"].extend(rows)
            result["methods"][method] = metric_summary(rows, anchor)
            if args.include_sensitivity and not cluster:
                sensitivity_axis = np.asarray(ALPHA_SENSITIVITY, dtype=np.float64)
                sensitivity_choices = np.asarray([route_alpha(predictions[method], cost_heads[method], alpha)
                                                   for alpha in ALPHA_SENSITIVITY], dtype=np.int16)
                sensitivity_rows = evaluate_curve(method, sensitivity_choices, sensitivity_axis, labels,
                                                   test.c, test.datasets, family, "sensitivity_0.05")
                result["curves"].extend(sensitivity_rows)
                result["methods"][method]["sensitivity_0.05"] = metric_summary(sensitivity_rows, anchor)
                route_arrays[method + "_sensitivity"] = sensitivity_choices
                route_arrays[method + "_sensitivity_alphas"] = sensitivity_axis
        result["methods"][method]["all_choices_sha256"] = array_hash(choices)
    result["data"] = dict(input_sha256=file_hash(input_path), layout=loaded.layout,
        input_metadata=loaded.metadata, models=loaded.models.tolist(),
        model_axis_sha256=array_hash(loaded.models),
        train_index_sha256=array_hash(loaded.train_index), test_index_sha256=array_hash(loaded.test_index),
        train_label_sha256=array_hash(train.y), test_label_sha256=array_hash(test.y),
        train_reference_label_sha256=array_hash(train.y_reference), test_reference_label_sha256=array_hash(test.y_reference),
        train_cost_sha256=array_hash(train.c), test_cost_sha256=array_hash(test.c),
        train_ids_sha256=array_hash(train.ids), test_ids_sha256=array_hash(test.ids),
        n_train=len(train.y), n_test=len(test.y), n_models=len(loaded.models))
    code_root = Path(__file__).resolve().parent
    result["provenance"] = dict(host=socket.gethostname(), pid=os.getpid(), python=platform.python_version(),
        dependencies=versions(), device=args.device, batch_size=args.batch_size,
        threads={name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        code_sha256={path.name: file_hash(path) for path in sorted(code_root.glob("*.py"))})
    result["audit"] = dict(formal_full_observation=True, test_outcomes_used_only_for_evaluation=True,
        fixed_profile_no_parameter_selection=True, confidence_uses_independent_itemcf=True,
        performance_cost_anchor="GPT-5", routerbench_anchor="same-split task-family Best Single",
        alpha_extrema="descriptive test-curve statistics, not deployment parameter selection")
    result["runtime_seconds"] = float(time.perf_counter() - started)
    choices_path = output / f"{stem}_choices.npz"
    np.savez_compressed(choices_path, **route_arrays, models=loaded.models,
        test_ids=test.ids, test_datasets=test.datasets, train_index=loaded.train_index,
        test_index=loaded.test_index)
    result["raw_choices"] = choices_path.name
    result["raw_choices_sha256"] = file_hash(choices_path)
    comparison = None
    if args.expected_csv:
        comparison = compare_results(Path(args.expected_csv), result, args.metric_tolerance)
        result["expected_comparison"] = comparison
        write_json(output / f"{stem}_comparison.json", comparison)
    write_json(result_path, result)
    write_csv(output / f"{stem}_curve.csv", result["curves"],
        ["method", "alpha", "grid", "AvgAcc", "AvgCost", "raw_cost", "choice_sha256"])
    metric_rows = [dict(benchmark=args.benchmark, seed=args.seed, method=method,
                       metric=metric, value=value, source_record=result_path.name)
                   for method, metrics in result["methods"].items()
                   for metric, value in metrics.items() if not isinstance(value, (dict, list))]
    write_csv(output / f"{stem}_metrics.csv", metric_rows,
              ["benchmark", "seed", "method", "metric", "value", "source_record"])
    print(json.dumps(dict(output=str(result_path), runtime_seconds=result["runtime_seconds"],
                         comparison_passed=None if comparison is None else comparison["all_passed"])))
    return 0 if comparison is None or comparison["all_passed"] else 2


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    result.add_argument("--seed", type=int, choices=SEEDS, required=True)
    result.add_argument("--profile", choices=(PROFILE,), default=PROFILE)
    result.add_argument("--input", required=True, help="Global NPZ with frozen split indices or one-seed NPZ")
    result.add_argument("--methods", nargs="+", help="Default: all six benchmark-appropriate formal methods")
    result.add_argument("--output-dir", required=True)
    result.add_argument("--device", default="numpy", help="numpy or an explicit PyTorch device; no silent fallback")
    result.add_argument("--batch-size", type=int, default=512, help="Cosine matrix query rows per batch; 0 means original full matrix")
    result.add_argument("--include-sensitivity", action="store_true")
    result.add_argument("--expected-csv", help="Traceable long/wide seed metrics; comparison failure returns exit code 2")
    result.add_argument("--metric-tolerance", type=float, default=1e-4)
    result.add_argument("--overwrite", action="store_true", help="Explicitly replace this new run's result files")
    return result


if __name__ == "__main__":
    arguments = parser().parse_args()
    if arguments.batch_size < 0:
        raise SystemExit("--batch-size must be nonnegative")
    raise SystemExit(run(arguments))
