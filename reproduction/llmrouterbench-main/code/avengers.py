"""Full-pool public LLMRouterBench Avengers protocol, frozen to v7 16/25.

No encoder inference, kNN cost head, or parameter selection is used here.
KMeans and rank aggregation preserve the validated v7 floating-point path.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from protocol import AVENGERS_GRID


@dataclass(frozen=True)
class AvengersConfig:
    method: str
    n_clusters: int
    top_k: int
    n_init: int = 10
    beta: float = 9.0
    max_router: int = 1
    min_accuracy_threshold: float = 0.0


PERFORMANCE_CONFIG = AvengersConfig("avengers", 16, 1)
COST_CONFIG = AvengersConfig("avengers_pro", 25, 3)


def config_for(benchmark: str) -> AvengersConfig:
    if benchmark not in ("performance", "performance_cost", "routerbench"):
        raise ValueError(benchmark)
    return PERFORMANCE_CONFIG if benchmark == "performance" else COST_CONFIG


def l2_normalize(value):
    value = np.asarray(value)
    if value.dtype not in (np.float32, np.float64):
        value = value.astype(np.float32)
    return value / np.maximum(np.linalg.norm(value, axis=1, keepdims=True), 1e-12)


def stable_descending(value):
    return np.argsort(-np.asarray(value, dtype=np.float64), kind="stable")


def fit_clusters(x_train, seed, config):
    from sklearn.cluster import KMeans
    normalized = l2_normalize(x_train)
    if len(normalized) < config.n_clusters:
        raise ValueError("Formal Avengers pool has fewer rows than the frozen cluster count")
    fitted = KMeans(n_clusters=config.n_clusters, random_state=int(seed),
                    n_init=config.n_init, algorithm="lloyd")
    labels = fitted.fit_predict(normalized)
    if len(np.unique(labels)) != config.n_clusters:
        raise ValueError("Fewer distinct populated clusters than the frozen protocol requires")
    return labels.astype(np.int32), np.asarray(fitted.cluster_centers_, dtype=normalized.dtype), float(fitted.inertia_)


def performance_rankings(labels, y_train):
    labels = np.asarray(labels, int)
    ranks = np.empty((int(labels.max()) + 1, y_train.shape[1]), dtype=np.int16)
    for cluster in range(len(ranks)):
        ranks[cluster] = stable_descending(np.asarray(y_train)[labels == cluster].mean(axis=0))
    return ranks


def balance_scores(cluster_y, cluster_cost, performance_weight, cost_sensitivity):
    if not np.isclose(float(performance_weight) + float(cost_sensitivity), 1.0):
        raise ValueError("Avengers performance and cost weights must sum to one")
    # Do not eagerly cast labels to float64: near-tied cluster rankings depend
    # on the source float32 mean. Costs retain the original float64 precision.
    accuracy = np.asarray(cluster_y).mean(axis=0)
    avg_cost = np.asarray(cluster_cost).mean(axis=0)
    maximum, minimum = float(accuracy.max()), float(accuracy.min())
    max_cost = float(avg_cost.max())
    normalized = (accuracy - minimum) / (maximum - minimum) if maximum > minimum else np.ones_like(accuracy)
    cost_score = 1.0 - avg_cost / max_cost if max_cost > 0 else np.ones_like(avg_cost)
    score = float(performance_weight) * normalized + float(cost_sensitivity) * cost_score
    return np.where(accuracy >= 0.0, score, 0.0)


def balance_rankings(labels, y_train, c_train, weight):
    labels = np.asarray(labels, int)
    ranks = np.empty((int(labels.max()) + 1, y_train.shape[1]), dtype=np.int16)
    for cluster in range(len(ranks)):
        members = labels == cluster
        scores = balance_scores(y_train[members], c_train[members], float(weight), round(1.0 - float(weight), 2))
        ranks[cluster] = stable_descending(scores)
    return ranks


def query_cluster_weights(x_test, centers, config):
    normalized = l2_normalize(x_test)
    distances = 1.0 - normalized @ np.asarray(centers, dtype=normalized.dtype).T
    closest = np.argsort(distances, axis=1, kind="stable")[:, :config.top_k]
    selected = np.take_along_axis(distances, closest, axis=1)
    logits = -float(config.beta) * selected
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return closest, probabilities


def route_rankings(closest, probabilities, rankings):
    """Vectorize queries, retaining the source's cluster-addition order and ties."""
    m = rankings.shape[1]
    reciprocal = 1.0 / np.arange(1, m + 1, dtype=np.float64)
    scores = np.zeros((len(closest), m), dtype=np.float64)
    rows = np.arange(len(closest))[:, None]
    for position in range(closest.shape[1]):
        chosen_rank = rankings[closest[:, position]]
        scores[rows, chosen_rank] += probabilities[:, position, None].astype(np.float64) * reciprocal[None, :]
    return np.argsort(-scores, axis=1, kind="stable")[:, 0].astype(np.int16)


def formal_routes(x_train, x_test, y_train, c_train, benchmark, seed):
    config = config_for(benchmark)
    labels, centers, inertia = fit_clusters(x_train, seed, config)
    closest, probabilities = query_cluster_weights(x_test, centers, config)
    if benchmark == "performance":
        rankings = performance_rankings(labels, y_train)
        choices = route_rankings(closest, probabilities, rankings)[None, :]
        axis = np.asarray([], dtype=np.float64)
    else:
        choices = np.asarray([route_rankings(closest, probabilities, balance_rankings(
            labels, y_train, c_train, weight)) for weight in AVENGERS_GRID], dtype=np.int16)
        axis = np.asarray(AVENGERS_GRID, dtype=np.float64)
    return choices, axis, dict(config=asdict(config), inertia=inertia,
        aggregation="softmax(-beta*cosine_distance_to_unnormalized_centroid) times reciprocal rank",
        cost_head="training_cluster_mean_cost", clusters_populated=int(len(np.unique(labels))))
