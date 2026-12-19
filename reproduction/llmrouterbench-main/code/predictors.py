"""Formal predictors preserving the numerical paths of their recorded sources.

The adaptive peer and the independent confidence peer are deliberately separate.
Prediction functions receive training arrays only; test outcomes are not inputs.
"""
from __future__ import annotations

import numpy as np

from protocol import ADAPTIVE, PROX_K, PROX_TAU, SETTING


def l2_normalize32(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float32)
    norm = np.linalg.norm(value, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return value / norm


def top_neighbours(x_train, x_test, k: int, *, device="numpy", stable_ties=False,
                   return_reference=False, batch_size=512):
    train, query = l2_normalize32(x_train), l2_normalize32(x_test)
    count = min(int(k), len(train))
    if count < 1:
        raise ValueError("Neighbour pool is empty")
    if device != "numpy":
        # Torch is optional and never selected silently. The cloud CPU default
        # is NumPy; unavailable requested devices fail rather than change paths.
        import torch
        train_tensor = torch.from_numpy(np.ascontiguousarray(train)).to(device)
        query_tensor = torch.from_numpy(np.ascontiguousarray(query)).to(device)
        indices, similarities = [], []
        step = int(batch_size) if batch_size else max(1, int(2e8 // len(train)))
        for start in range(0, len(query), step):
            sim, idx = torch.topk(query_tensor[start:start + step] @ train_tensor.T, count, dim=1)
            indices.append(idx.cpu().numpy()); similarities.append(sim.cpu().numpy())
        result = np.concatenate(indices), np.concatenate(similarities)
        return (*result, *result) if return_reference else result
    step = int(batch_size) if batch_size else len(query)
    if step < 1:
        raise ValueError("batch_size must be nonnegative and the query pool nonempty")
    primary_i, primary_s, reference_i, reference_s = [], [], [], []
    for start in range(0, len(query), step):
        scores = query[start:start + step] @ train.T
        partial = np.argpartition(-scores, count - 1, axis=1)[:, :count]
        rows = np.arange(len(scores))[:, None]
        values = scores[rows, partial]
        order = np.argsort(-values, axis=1, kind="stable" if stable_ties else "quicksort")
        primary_i.append(np.take_along_axis(partial, order, 1))
        primary_s.append(np.take_along_axis(values, order, 1))
        if return_reference:
            reference_order = np.argsort(-values, axis=1, kind="stable")
            reference_i.append(np.take_along_axis(partial, reference_order, 1))
            reference_s.append(np.take_along_axis(values, reference_order, 1))
    result = np.concatenate(primary_i), np.concatenate(primary_s)
    return (*result, np.concatenate(reference_i), np.concatenate(reference_s)) if return_reference else result


def _safe_values(values, present):
    value, mask = np.asarray(values, dtype=np.float64), np.asarray(present, dtype=bool)
    if value.shape != mask.shape or not np.isfinite(value[mask]).all():
        raise ValueError("Observed training cells must be finite and match the mask")
    return value, mask, np.where(mask, value, 0.0)


def column_means(values, present, default=0.5):
    _, mask, safe = _safe_values(values, present)
    n = mask.sum(axis=0)
    return np.divide(safe.sum(axis=0), n, out=np.full(safe.shape[1], float(default)), where=n > 0)


def knn_float32(indices, similarities, values, k, tau):
    """v1/v2 full-pool query primitive: float32 weights and denominator."""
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


def knn_reference(indices, similarities, values, present, k, tau, default=0.5):
    """v5 masked primitive: float64 kernel, observed-column mean fallback."""
    if tau <= 0:
        raise ValueError("Temperature must be positive")
    _, mask, safe = _safe_values(values, present)
    neighbours = indices[:, :k]
    weights = np.exp(-(1.0 - np.asarray(similarities[:, :k], np.float64)) / float(tau))[:, :, None]
    numerator = (weights * safe[neighbours]).sum(axis=1)
    denominator = (weights * mask[neighbours]).sum(axis=1)
    fallback = column_means(values, present, default=default)
    prediction = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    return np.where(denominator > 0, prediction, fallback[None, :]), denominator


def softmax_adaptive_peer(query, labels, tau_m):
    """Signed Pearson softmax and level correction, exactly the v1 formal path."""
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
        weights = np.exp(logits); weights /= max(weights.sum(), 1e-12)
        prediction = query[:, peers] @ weights
        level = labels[:, peers].mean(axis=0) @ weights
        output[:, target] = np.clip(prediction * (labels[:, target].mean() / max(abs(level), 1e-6)), 0, 1)
    return output.astype(np.float32)


def adaptive_prediction(query, peer, labels, indices, similarities, benchmark):
    cfg, params = SETTING[benchmark], ADAPTIVE[benchmark]
    weights = np.exp(-(1.0 - similarities[:, :cfg["k"]]) / cfg["tau"])
    reliability = weights.sum(axis=1)
    n = float(len(labels)); beta = n / (n + params["K0"])
    output = np.empty_like(query, dtype=float)
    for target in range(labels.shape[1]):
        peers = [j for j in range(labels.shape[1]) if j != target]
        pool = float(labels[:, peers].mean()) if peers else float(labels[:, target].mean())
        mu0 = (n * float(labels[:, target].mean()) + params["A"] * pool) / (n + params["A"])
        p0 = beta * peer[:, target] + (1.0 - beta) * mu0
        output[:, target] = (reliability * query[:, target] + params["kappa"] * p0) / (
            reliability + params["kappa"])
    return np.clip(output, 0, 1).astype(np.float32)


def positive_pearson_item_cf(query, labels, present):
    """Independent parameter-free residual Item-CF, not the adaptive peer."""
    query = np.asarray(query, np.float64)
    raw, mask, safe = _safe_values(labels, present)
    global_mean = float(safe.sum() / mask.sum()) if mask.any() else 0.5
    means = column_means(raw, mask, default=global_mean)
    similarities = np.zeros((raw.shape[1], raw.shape[1]), dtype=np.float64)
    for left in range(raw.shape[1]):
        for right in range(left + 1, raw.shape[1]):
            common = mask[:, left] & mask[:, right]
            if common.sum() < 2:
                continue
            x, y = raw[common, left], raw[common, right]
            x, y = x - x.mean(), y - y.mean()
            denominator = np.linalg.norm(x) * np.linalg.norm(y)
            if denominator > 1e-12:
                correlation = max(float(x @ y / denominator), 0.0)
                similarities[left, right] = similarities[right, left] = correlation
    output = np.empty_like(query)
    for target in range(raw.shape[1]):
        weight = similarities[target].copy(); weight[target] = 0.0
        total = float(weight.sum())
        output[:, target] = means[target] if total <= 0 else means[target] + (
            (query - means[None, :]) @ weight / total)
    return np.clip(output, 0, 1)


def neighbor_consensus(query, peer, indices, similarities, labels, present, k, tau):
    """Coverage × neighbour agreement; reads no adaptive-fusion constants."""
    if tau <= 0:
        raise ValueError("Temperature must be positive")
    _, mask, safe = _safe_values(labels, present)
    neighbours = indices[:, :k]
    weights = np.exp(-(1.0 - np.asarray(similarities[:, :k], np.float64)) / float(tau))
    weighted = weights[:, :, None] * mask[neighbours]
    reliability = weighted.sum(axis=1)
    total = weights.sum(axis=1, keepdims=True)
    disagreement = (weighted * (safe[neighbours] - np.asarray(query)[:, None, :]) ** 2).sum(axis=1)
    variance = np.divide(disagreement, reliability, out=np.zeros_like(disagreement), where=reliability > 0)
    coverage = np.divide(reliability, total, out=np.zeros_like(reliability), where=total > 0)
    gate = coverage * np.clip(1.0 - 4.0 * variance, 0, 1)
    return np.clip(gate * query + (1.0 - gate) * peer, 0, 1), gate


def predict_methods(x_train, x_test, y_train, c_train, y_reference, benchmark, methods,
                    device="numpy", batch_size=512):
    """Return predictions, separate cost heads, and compact numerical audit data."""
    cfg = SETTING[benchmark]
    need_reference = any(method in methods for method in ("query_knn", "item_cf"))
    nearest = top_neighbours(x_train, x_test, max(cfg["k"], PROX_K, cfg["cost_k"]),
                             device=device, return_reference=need_reference, batch_size=batch_size)
    indices, similarities = nearest[:2]
    present = np.ones_like(y_train, bool)
    predictions, costs, audit = {}, {}, {}
    if any(method in methods for method in ("adaptive", "confidence", "proxrouter")):
        query32 = np.nan_to_num(knn_float32(indices, similarities, y_train, cfg["k"], cfg["tau"]), nan=0.5)
        cost_main = cost_float32_kernel(indices, similarities, c_train, cfg["cost_k"], cfg["cost_tau"])
        if "adaptive" in methods:
            peer = softmax_adaptive_peer(query32, y_train, ADAPTIVE[benchmark]["tau_M"])
            predictions["adaptive"] = adaptive_prediction(query32, peer, y_train, indices, similarities, benchmark)
            costs["adaptive"] = cost_main
        if "confidence" in methods:
            query64 = query32.astype(np.float64)
            # This fixes the legacy default's incorrect reuse of adaptive p_M.
            independent_peer = positive_pearson_item_cf(query64, y_train, present)
            predictions["confidence"], gate = neighbor_consensus(
                query64, independent_peer, indices, similarities, y_train, present, cfg["k"], cfg["tau"])
            costs["confidence"] = cost_main
            audit["confidence"] = dict(mean_query_weight=float(gate.mean()),
                adaptive_parameters_read=[], peer="positive_pearson_residual")
        if "proxrouter" in methods:
            predictions["proxrouter"] = np.clip(knn_float32(indices, similarities, y_train, PROX_K, PROX_TAU), 0, 1)
            costs["proxrouter"] = cost_float32_kernel(indices, similarities, c_train, PROX_K, PROX_TAU)
    if any(method in methods for method in ("query_knn", "item_cf")):
        # Both orders come from the same partial top-k before tie sorting.
        # Sorting an already-quicksorted list would lose the v5 tie order.
        ref_indices, ref_sim = nearest[2:]
        query64, _ = knn_reference(ref_indices, ref_sim, y_reference, present, cfg["k"], cfg["tau"])
        cost_ref, _ = knn_reference(ref_indices, ref_sim, c_train, present, cfg["cost_k"], cfg["cost_tau"], default=0)
        if "query_knn" in methods:
            predictions["query_knn"] = np.clip(query64, 0, 1); costs["query_knn"] = cost_ref
        if "item_cf" in methods:
            predictions["item_cf"] = positive_pearson_item_cf(query64, y_reference, present)
            costs["item_cf"] = cost_ref
    for method, value in predictions.items():
        if not np.isfinite(value).all() or np.any(value < 0) or np.any(value > 1):
            raise ValueError(f"Nonfinite/out-of-range prediction for {method}")
        if not np.isfinite(costs[method]).all() or np.any(costs[method] < 0):
            raise ValueError(f"Invalid cost prediction for {method}")
    return predictions, costs, audit
