"""LLMRouterBench metrics; RouterBench uses these with task-family aggregation."""
from __future__ import annotations

import numpy as np

from data import array_hash
from protocol import task_family


def macro_avgacc(choice, labels, datasets, family=False):
    choice = np.asarray(choice, dtype=int)
    if choice.shape != (len(labels),) or np.any(choice < 0) or np.any(choice >= labels.shape[1]):
        raise ValueError("Routing choices do not match the evaluation model/query axes")
    score = np.asarray(labels)[np.arange(len(choice)), choice]
    groups = np.asarray([task_family(name) for name in datasets]) if family else np.asarray(datasets)
    return float(np.mean([score[groups == group].mean() for group in np.unique(groups)]) * 100.0)


def reference_anchor(benchmark, models, labels, costs, datasets):
    if benchmark == "performance":
        return None
    family = benchmark == "routerbench"
    scores = [macro_avgacc(np.full(len(labels), j), labels, datasets, family) for j in range(labels.shape[1])]
    if benchmark == "performance_cost":
        matches = [j for j, model in enumerate(models) if str(model).strip().lower() == "gpt-5"]
        if len(matches) != 1:
            raise ValueError("Performance-Cost requires exactly one GPT-5 evaluation anchor")
        index, kind = matches[0], "GPT-5"
    else:
        index, kind = int(np.argmax(scores)), "Best Single"
    result = dict(kind=kind, model_index=index, model=str(models[index]),
                  AvgAcc=float(scores[index]), AvgCost=float(np.asarray(costs)[:, index].mean()))
    if result["AvgAcc"] <= 0 or result["AvgCost"] <= 0:
        raise ValueError("Anchor must have positive accuracy and cost to define ratios")
    return result


def route_alpha(prediction, predicted_cost, alpha):
    """Normalize predicted performance and predicted cost within each query."""
    minimum, maximum = prediction.min(axis=1, keepdims=True), prediction.max(axis=1, keepdims=True)
    accuracy = (prediction - minimum) / np.where(maximum > minimum, maximum - minimum, 1.0)
    low, high = predicted_cost.min(axis=1, keepdims=True), predicted_cost.max(axis=1, keepdims=True)
    cost = (predicted_cost - low) / np.where(high > low, high - low, 1.0)
    utility = float(alpha) * accuracy + (1.0 - float(alpha)) * (1.0 - cost)
    return np.argmax(utility, axis=1).astype(np.int16)


def evaluate_choice(choice, labels, costs, datasets, family):
    selected_cost = np.asarray(costs)[np.arange(len(choice)), np.asarray(choice, dtype=int)]
    return dict(AvgAcc=macro_avgacc(choice, labels, datasets, family),
                AvgCost=float(selected_cost.mean()), raw_cost=float(selected_cost.sum()),
                choice_sha256=array_hash(np.asarray(choice, dtype=np.int16)))


def evaluate_curve(method, choices, axis, labels, costs, datasets, family, grid="primary"):
    if len(choices) != len(axis):
        raise ValueError("Route/alpha axes differ")
    return [dict(method=method, alpha=float(alpha), grid=grid,
                 **evaluate_choice(choice, labels, costs, datasets, family))
            for choice, alpha in zip(choices, axis)]


def metric_summary(rows, anchor):
    accuracy = np.asarray([row["AvgAcc"] for row in rows], dtype=float)
    cost = np.asarray([row["AvgCost"] for row in rows], dtype=float)
    if not len(rows) or not np.isfinite(accuracy).all() or not np.isfinite(cost).all():
        raise ValueError("Cost curves must be nonempty and finite")
    star = int(np.argmax(accuracy))
    feasible = np.flatnonzero(accuracy >= float(anchor["AvgAcc"]) - 1e-10)
    dagger = int(feasible[np.argmin(cost[feasible])]) if len(feasible) else None
    return dict(AvgAcc=float(accuracy[star]), AvgCost_at_star=float(cost[star]),
                PerfGain=float(100.0 * (accuracy[star] / anchor["AvgAcc"] - 1.0)),
                CostSave=None if dagger is None else float(100.0 * (1.0 - cost[dagger] / anchor["AvgCost"])),
                costsave_feasible=bool(len(feasible)), n_feasible_alpha=int(len(feasible)),
                alpha_star=float(rows[star]["alpha"]),
                alpha_dagger=None if dagger is None else float(rows[dagger]["alpha"]),
                anchor_AvgAcc=float(anchor["AvgAcc"]), anchor_AvgCost=float(anchor["AvgCost"]))
