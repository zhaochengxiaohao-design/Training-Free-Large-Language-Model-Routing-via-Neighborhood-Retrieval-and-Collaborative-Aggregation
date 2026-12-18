"""Train-free routing over a fully observed reference pool."""

from typing import NamedTuple, Optional

import numpy as np

from .decision import argmax_perf, route_alpha_costmat
from .predictors import (
    adaptive_prediction,
    cost_float32_kernel,
    knn_float32,
    softmax_adaptive_peer,
    top_neighbours,
)
from .protocol import ADAPTIVE, SETTING


class RoutingResult(NamedTuple):
    model_indices: np.ndarray
    predicted_accuracy: np.ndarray
    predicted_cost: Optional[np.ndarray]


def route(
    train_embeddings,
    query_embeddings,
    train_scores,
    train_costs=None,
    *,
    benchmark="performance",
    alpha=None,
    batch_size=512,
):
    """Select one model per query using reference embeddings and model outcomes.

    Score and cost columns must follow the same candidate model order. Pass alpha
    in [0, 1] for accuracy–cost routing, or leave it unset to maximize accuracy.
    """
    if benchmark not in SETTING:
        raise ValueError(f"Unknown benchmark setting: {benchmark}")
    if alpha is not None and not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 0:
        raise ValueError("batch_size must be a nonnegative integer")

    train = np.asarray(train_embeddings, dtype=np.float32)
    queries = np.asarray(query_embeddings, dtype=np.float32)
    scores = np.asarray(train_scores, dtype=np.float32)
    if train.ndim != 2 or queries.ndim != 2 or train.shape[1] != queries.shape[1]:
        raise ValueError("Reference and query embeddings must have the same feature dimension")
    if any(d == 0 for d in (*train.shape, len(queries))):
        raise ValueError("Reference and query embeddings must be nonempty")
    if not np.isfinite(train).all() or not np.isfinite(queries).all():
        raise ValueError("Embeddings must be finite")
    if scores.ndim != 2 or scores.shape[0] != len(train) or scores.shape[1] == 0:
        raise ValueError("Scores must have one row per reference and one column per model")
    if not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Scores must be finite and lie in [0, 1]")

    costs = None
    if train_costs is not None:
        costs = np.asarray(train_costs, dtype=np.float64)
        if costs.shape != scores.shape or not np.isfinite(costs).all() or np.any(costs < 0):
            raise ValueError("Costs must match the score matrix and be finite and nonnegative")
    elif alpha is not None:
        raise ValueError("Accuracy–cost routing requires reference costs")

    cfg = SETTING[benchmark]
    params = ADAPTIVE[benchmark]
    idx, sim = top_neighbours(
        train, queries, max(cfg["k"], cfg["cost_k"]), batch_size=batch_size
    )
    query_scores = knn_float32(idx, sim, scores, cfg["k"], cfg["tau"])
    peer_scores = softmax_adaptive_peer(query_scores, scores, params["tau_M"])
    accuracy = adaptive_prediction(query_scores, peer_scores, scores, sim, benchmark)

    predicted_cost = None
    if costs is not None:
        predicted_cost = cost_float32_kernel(idx, sim, costs, cfg["cost_k"], cfg["cost_tau"])
    available = np.ones_like(accuracy, dtype=bool)
    if alpha is None:
        indices = argmax_perf(accuracy, available)
    else:
        indices = route_alpha_costmat(accuracy, predicted_cost, alpha, available)
    return RoutingResult(indices, accuracy, predicted_cost)
