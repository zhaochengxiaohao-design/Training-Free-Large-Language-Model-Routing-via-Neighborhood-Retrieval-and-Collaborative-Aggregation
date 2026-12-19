"""Small analytic checks. No benchmark prediction or encoder inference is run."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aggregate import aggregate_results, compare_summary
from avengers import (COST_CONFIG, PERFORMANCE_CONFIG, balance_scores,
                      query_cluster_weights, route_rankings)
from compare import compare_results
from data import load_benchmark
from metrics import macro_avgacc, metric_summary, reference_anchor, route_alpha
from predictors import (knn_reference, neighbor_consensus, positive_pearson_item_cf,
                        predict_methods, top_neighbours)
from protocol import (ADAPTIVE, ALPHA_PRIMARY, ALPHA_SENSITIVITY, AVENGERS_GRID,
                      BENCHMARKS, FORMULAS, PROFILE, PROTOCOL_VERSION, SEEDS, SETTING,
                      formal_methods)


def test_frozen_parameters_and_grids():
    assert ADAPTIVE["performance"] == dict(kappa=4.0, K0=20.0, A=40.0, tau_M=0.1)
    assert ADAPTIVE["performance_cost"] == ADAPTIVE["routerbench"] == dict(
        kappa=0.707106781187, K0=60.0, A=10.0, tau_M=2.0)
    assert (PERFORMANCE_CONFIG.n_clusters, PERFORMANCE_CONFIG.top_k) == (16, 1)
    assert (COST_CONFIG.n_clusters, COST_CONFIG.top_k) == (25, 3)
    assert PERFORMANCE_CONFIG.n_init == COST_CONFIG.n_init == 10
    assert PERFORMANCE_CONFIG.beta == COST_CONFIG.beta == 9
    assert PERFORMANCE_CONFIG.max_router == COST_CONFIG.max_router == 1
    assert len(ALPHA_PRIMARY) == 51 and len(ALPHA_SENSITIVITY) == 21 and len(AVENGERS_GRID) == 101
    assert np.allclose(np.diff(ALPHA_PRIMARY), 0.02)
    assert np.allclose(np.diff(AVENGERS_GRID), 0.01)
    assert all(grid[0] == 0 and grid[-1] == 1 for grid in (ALPHA_PRIMARY, ALPHA_SENSITIVITY, AVENGERS_GRID))


def test_consensus_agreement_disagreement_and_fractional_scores():
    indices = np.array([[0, 1]]); similarities = np.ones((1, 2), np.float32)
    mask = np.ones((2, 1), bool)
    peer = np.array([[0.2]])
    result, gate = neighbor_consensus(np.array([[0.5]]), peer, indices, similarities,
                                      np.array([[0.0], [1.0]]), mask, 2, 0.1)
    assert gate.item() == 0.0 and result.item() == 0.2
    result, gate = neighbor_consensus(np.array([[0.25]]), peer, indices, similarities,
                                      np.array([[0.25], [0.25]]), mask, 2, 0.1)
    assert gate.item() == 1.0 and result.item() == 0.25


def test_consensus_coverage_hidden_labels_and_zero_weights():
    indices = np.array([[0, 1]]); similarities = np.ones((1, 2), np.float32)
    mask = np.array([[True], [False]])
    query, peer = np.array([[0.0]]), np.array([[0.8]])
    first, gate = neighbor_consensus(query, peer, indices, similarities,
                                     np.array([[0.0], [np.nan]]), mask, 2, 0.1)
    second, _ = neighbor_consensus(query, peer, indices, similarities,
                                   np.array([[0.0], [1e100]]), mask, 2, 0.1)
    assert gate.item() == 0.5 and first.item() == 0.4
    np.testing.assert_array_equal(first, second)
    for empty_mask, zero_similarity in ((np.zeros_like(mask), similarities),
                                         (mask, np.full_like(similarities, -1000))):
        result, empty_gate = neighbor_consensus(query, peer, indices, zero_similarity,
                                                np.array([[0.0], [np.nan]]), empty_mask, 2, 0.1)
        assert empty_gate.item() == 0.0
        np.testing.assert_array_equal(result, peer)


def test_independent_itemcf_positive_and_negative_correlations():
    query = np.array([[0.8, 0.2]])
    negative = np.array([[0.0, 1.0], [1.0, 0.0]])
    np.testing.assert_allclose(positive_pearson_item_cf(query, negative, np.ones_like(negative, bool)), [[0.5, 0.5]])
    positive = np.array([[0.0, 0.0], [1.0, 1.0]])
    np.testing.assert_allclose(positive_pearson_item_cf(query, positive, np.ones_like(positive, bool)), [[0.2, 0.8]])


def test_hidden_costs_do_not_enter_predictions():
    indices = np.array([[0, 1]]); similarities = np.ones((1, 2), np.float32)
    mask = np.array([[True], [False]])
    a, _ = knn_reference(indices, similarities, [[3.0], [np.nan]], mask, 2, 0.1, default=0)
    b, _ = knn_reference(indices, similarities, [[3.0], [1e100]], mask, 2, 0.1, default=0)
    np.testing.assert_array_equal(a, b)
    assert a.item() == 3.0


def test_confidence_does_not_read_adaptive_parameters(monkeypatch):
    x_train = np.array([[1, 0], [0, 1], [0.6, 0.8]], np.float32)
    x_test = np.array([[0.4, 0.9]], np.float32)
    labels = np.array([[0, 1], [1, 0], [0.5, 0.8]], np.float32)
    costs = np.array([[2, 3], [1, 2], [3, 5]], np.float64)
    first = predict_methods(x_train, x_test, labels, costs, labels.astype(float), "performance",
                            ("confidence",), batch_size=0)
    monkeypatch.setitem(ADAPTIVE, "performance", dict(kappa=999.0, K0=999.0, A=999.0, tau_M=999.0))
    second = predict_methods(x_train, x_test, labels, costs, labels.astype(float), "performance",
                             ("confidence",), batch_size=0)
    np.testing.assert_array_equal(first[0]["confidence"], second[0]["confidence"])
    assert second[2]["confidence"]["adaptive_parameters_read"] == []


def test_batched_neighbours_preserve_order_and_zero_vectors():
    x_train = np.array([[1, 0], [0, 1], [-1, 0], [0, 0]], np.float32)
    x_test = np.array([[1, 0], [0, 1], [-1, 0]], np.float32)
    all_at_once = top_neighbours(x_train, x_test, 3, batch_size=0, return_reference=True)
    batches = top_neighbours(x_train, x_test, 3, batch_size=1, return_reference=True)
    for left, right in zip(all_at_once, batches):
        np.testing.assert_array_equal(left, right)
    assert np.isfinite(all_at_once[1]).all()


def test_avengers_vectorized_rule_matches_original_loop():
    x = np.array([[1, 0], [0, 1], [0.8, 0.6]], np.float32)
    centers = np.array([[0.8, 0.1], [0.1, 0.9], [-0.7, -0.2]], np.float32)
    ranks = np.array([[1, 0, 2], [2, 1, 0], [0, 2, 1]], np.int16)
    closest, probabilities = query_cluster_weights(x, centers, COST_CONFIG)
    expected = []
    for clusters, probabilities_for_query in zip(closest, probabilities):
        scores = np.zeros(3, np.float64)
        for cluster, probability in zip(clusters, probabilities_for_query):
            scores[ranks[cluster]] += float(probability) / np.arange(1, 4, dtype=np.float64)
        expected.append(np.argsort(-scores, kind="stable")[0])
    np.testing.assert_array_equal(route_rankings(closest, probabilities, ranks), expected)
    scores = balance_scores(np.array([[0, 1]], np.float32), np.array([[2, 4]], np.float64), 0.5, 0.5)
    np.testing.assert_allclose(scores, [0.25, 0.5])


def test_task_family_macro_and_fixed_anchor():
    # Each MMLU evaluation name alone would receive equal weight; the main
    # RouterBench result instead weights the MMLU family once.
    labels = np.array([[1, 0], [1, 0], [0, 1]], np.float64)
    datasets = np.array(["mmlu-a", "mmlu-b", "gsm8k"])
    choice = np.zeros(3, int)
    assert macro_avgacc(choice, labels, datasets, True) == 50.0
    assert macro_avgacc(choice, labels, datasets, False) == pytest.approx(100 * 2 / 3)
    costs = np.ones((3, 2), np.float64)
    # GPT-5 remains the anchor even when a different model scores better.
    anchor = reference_anchor("performance_cost", ["other", "gpt-5"], labels, costs, datasets)
    assert anchor["model_index"] == 1 and anchor["AvgAcc"] == pytest.approx(100 / 3)
    best = reference_anchor("routerbench", ["other", "gpt-5"], labels, costs, datasets)
    assert best["model_index"] == 0  # tied family mean -> frozen model-axis order


def test_infeasible_costsave_is_none_and_ratio_uses_same_cost_axis():
    rows = [dict(alpha=0.0, AvgAcc=40.0, AvgCost=1.0), dict(alpha=1.0, AvgAcc=60.0, AvgCost=3.0)]
    unavailable = metric_summary(rows, dict(AvgAcc=70.0, AvgCost=4.0))
    assert unavailable["CostSave"] is None and unavailable["alpha_dagger"] is None
    assert unavailable["n_feasible_alpha"] == 0
    available = metric_summary(rows, dict(AvgAcc=50.0, AvgCost=4.0))
    assert available["PerfGain"] == pytest.approx(20.0)
    assert available["CostSave"] == 25.0 and available["alpha_dagger"] == 1.0


def test_query_cost_normalization_and_stable_route_ties():
    pred = np.array([[0.4, 0.8], [0.8, 0.4]], np.float32)
    costs = np.array([[2, 6], [7, 3]], np.float64)
    assert route_alpha(pred, costs, 0.0).tolist() == [0, 1]
    assert route_alpha(pred, costs, 1.0).tolist() == [1, 0]
    assert route_alpha(pred, costs, 0.5).tolist() == [0, 0]
    np.testing.assert_array_equal(route_alpha(pred, costs, 0.6), route_alpha(pred, costs * 10 + 100, 0.6))


def input_arrays():
    return dict(X=np.array([[1, 0], [0, 1], [0.3, 0.7]], np.float32),
        X_avengers=np.array([[1, 0], [0, 1], [0.3, 0.7]], np.float32),
        Y=np.array([[0.1, 0.9], [0.3, 0.7], [0.5, 0.5]], np.float64),
        C=np.ones((3, 2), np.float64), present=np.ones((3, 2), bool),
        datasets=np.array(["a", "a", "b"]), ids=np.array(["row0", "row1", "row2"]),
        models=np.array(["model1", "model2"]), split_train_42=np.array([1, 0]),
        split_test_42=np.array([2]), metadata_json=np.asarray(json.dumps(dict(
            benchmark="performance", view="gte:lasttok4__prompt", avengers_view="gte:last_tok__noprompt"))))


def test_data_contract_preserves_split_row_order_and_raw_score_precision(tmp_path):
    path = tmp_path / "tiny.npz"; np.savez(path, **input_arrays())
    loaded = load_benchmark(path, "performance", 42)
    assert loaded.train.ids.tolist() == ["row1", "row0"]
    assert loaded.train.y.dtype == np.float32 and loaded.train.y_reference.dtype == np.float64
    assert loaded.train.y_reference[0, 0] == 0.3


@pytest.mark.parametrize("error", ["wrong_view", "overlap", "hidden_cell"])
def test_data_contract_rejects_wrong_view_overlap_and_missing_formal_cells(tmp_path, error):
    data = input_arrays()
    if error == "wrong_view":
        data["metadata_json"] = np.asarray(json.dumps(dict(benchmark="performance", view="lasttok4__noprompt", avengers_view="last_tok__noprompt")))
    elif error == "overlap":
        data["split_test_42"] = np.array([0])
    else:
        data["present"][0, 0] = False
    path = tmp_path / "bad.npz"; np.savez(path, **data)
    with pytest.raises(ValueError):
        load_benchmark(path, "performance", 42)


def test_expected_comparison_keeps_additional_baseline_separate(tmp_path):
    path = tmp_path / "expected.csv"
    path.write_text("benchmark,seed,method,metric,value,source\nperformance,42,adaptive,AvgAcc,70.0,paper.csv\n")
    result = dict(benchmark="performance", seed=42, methods=dict(adaptive=dict(AvgAcc=70.0), query_knn=dict(AvgAcc=71.0)))
    check = compare_results(path, result)
    assert check["all_passed"] and check["methods_without_reference"] == ["query_knn"]
    assert check["rows"][0]["source_record"] == "paper.csv"
    result["methods"]["adaptive"]["AvgAcc"] = 70.01
    assert not compare_results(path, result)["all_passed"]


def test_summary_comparison_maps_itemcf_and_rejects_missing_reproduced_rows(tmp_path):
    expected = tmp_path / "expected_summary.csv"
    expected.write_text("benchmark,method,metric,mean,sd_population,variance_population,status\n"
                        "performance,inductive_positive_pearson_item_cf,AvgAcc,70,1,1,verified_reproduced\n")
    actual = [dict(benchmark="performance", method="item_cf", metric="AvgAcc", mean=70.0,
                   sd_population=1.0, variance_population=1.0)]
    check = compare_summary(actual, expected)
    assert check["all_passed"] and len(check["checks"]) == 3
    assert not compare_summary([], expected)["all_passed"]


def test_five_seed_population_variance_and_infeasible_sensitive_aggregate(tmp_path):
    for benchmark in BENCHMARKS:
        for position, seed in enumerate(SEEDS):
            methods, views, formulas = {}, {}, {}
            for method in formal_methods(benchmark):
                methods[method] = dict(AvgAcc=float(position))
                views[method] = SETTING[benchmark]["avengers_view" if method.startswith("avengers") else "view"]
                formulas[method] = FORMULAS[method]
                if benchmark != "performance":
                    methods[method].update(PerfGain=float(position), AvgCost_at_star=1.0,
                        CostSave=None if position >= 3 else float(position), costsave_feasible=position < 3)
            record = dict(benchmark=benchmark, seed=seed, profile=PROFILE, protocol=PROTOCOL_VERSION,
                          methods=methods, method_views=views, formula_versions=formulas)
            (tmp_path / f"{benchmark}_seed{seed}.json").write_text(json.dumps(record))
    rows = aggregate_results(tmp_path)
    accuracy = next(row for row in rows if row["benchmark"] == "performance" and row["method"] == "adaptive")
    assert accuracy["mean"] == 2.0 and accuracy["variance_population"] == 2.0
    assert accuracy["sd_population"] == pytest.approx(np.sqrt(2))
    costsave = next(row for row in rows if row["benchmark"] == "routerbench" and row["method"] == "adaptive" and row["metric"] == "CostSave")
    assert costsave["n_observed"] == costsave["n_feasible_seeds"] == 3 and costsave["mean"] == 1.0
    conservative = next(row for row in rows if row["benchmark"] == "routerbench" and row["method"] == "adaptive" and row["metric"] == "CostSave_zero_if_infeasible")
    assert conservative["n_observed"] == 5 and conservative["mean"] == 0.6
