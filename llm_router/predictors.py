"""Query retrieval, collaborative aggregation, and adaptive evidence fusion."""
from __future__ import annotations

import numpy as np

from .protocol import ADAPTIVE, SETTING


def l2_normalize32(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float32)
    norm = np.linalg.norm(value, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return value / norm


def top_neighbours(x_train, x_test, k: int, *, batch_size=512):
    train, query = l2_normalize32(x_train), l2_normalize32(x_test)
    count = min(int(k), len(train))
    if count < 1:
        raise ValueError("Neighbour pool is empty")
    step = int(batch_size) if batch_size else len(query)
    if step < 1:
        raise ValueError("batch_size must be nonnegative and the query pool nonempty")
    indices, similarities = [], []
    for start in range(0, len(query), step):
        scores = query[start:start + step] @ train.T
        partial = np.argpartition(-scores, count - 1, axis=1)[:, :count]
        rows = np.arange(len(scores))[:, None]
        values = scores[rows, partial]
        order = np.argsort(-values, axis=1, kind="quicksort")
        indices.append(np.take_along_axis(partial, order, 1))
        similarities.append(np.take_along_axis(values, order, 1))
    return np.concatenate(indices), np.concatenate(similarities)


def knn_float32(indices, similarities, values, k, tau):
    """Estimate scores from neighboring reference queries."""
    if tau <= 0:
        raise ValueError("Temperature must be positive")
    neighbours = indices[:, :k]
    weights = np.exp(-(1.0 - similarities[:, :k]) / max(float(tau), 1e-6))[:, :, None]
    # Preserve the source's model-shaped denominator, including its summation.
    present = np.ones_like(values, dtype=bool)[neighbours]
    numerator = (weights * values[neighbours] * present).sum(axis=1)
    denominator = (weights * present).sum(axis=1)
    return numerator / np.where(denominator > 0, denominator, 1.0)


def cost_float32_kernel(indices, similarities, costs, k, tau):
    prediction = knn_float32(indices, similarities, np.asarray(costs, np.float64), k, tau)
    weights = np.exp(-(1.0 - similarities[:, :k]) / max(float(tau), 1e-6))
    absent = weights.sum(axis=1) <= 0
    prediction[absent] = np.asarray(costs, np.float64).mean(axis=0)
    return prediction


def softmax_adaptive_peer(query, labels, tau_m):
    """Pool peer predictions using signed Pearson weights and align their mean levels."""
    output = np.empty_like(query, dtype=np.float64)
    for target in range(labels.shape[1]):
        peers = [j for j in range(labels.shape[1]) if j != target]
        if not peers:
            output[:, target] = labels[:, target].mean()
            continue
        a = labels[:, target] - labels[:, target].mean()
        b = labels[:, peers] - labels[:, peers].mean(axis=0, keepdims=True)
        denominator = np.linalg.norm(a) * np.linalg.norm(b, axis=0)
        correlation = np.divide(a @ b, denominator, out=np.zeros(len(peers)), where=denominator > 1e-12)
        logits = correlation / max(float(tau_m), 1e-8)
        logits -= logits.max()
        weights = np.exp(logits)
        weights /= max(weights.sum(), 1e-12)
        prediction = query[:, peers] @ weights
        level = labels[:, peers].mean(axis=0) @ weights
        output[:, target] = np.clip(prediction * (labels[:, target].mean() / max(abs(level), 1e-6)), 0, 1)
    return output.astype(np.float32)


def adaptive_prediction(query, peer, labels, similarities, benchmark):
    """Combine the local score with the collaborative prior according to query support."""
    cfg, params = SETTING[benchmark], ADAPTIVE[benchmark]
    weights = np.exp(-(1.0 - similarities[:, :cfg["k"]]) / cfg["tau"])
    reliability = weights.sum(axis=1)
    n = float(len(labels))
    beta = n / (n + params["K0"])
    output = np.empty_like(query, dtype=float)
    for target in range(labels.shape[1]):
        peers = [j for j in range(labels.shape[1]) if j != target]
        pool = float(labels[:, peers].mean()) if peers else float(labels[:, target].mean())
        mu0 = (n * float(labels[:, target].mean()) + params["A"] * pool) / (n + params["A"])
        p0 = beta * peer[:, target] + (1.0 - beta) * mu0
        output[:, target] = (reliability * query[:, target] + params["kappa"] * p0) / (
            reliability + params["kappa"])
    return np.clip(output, 0, 1).astype(np.float32)
