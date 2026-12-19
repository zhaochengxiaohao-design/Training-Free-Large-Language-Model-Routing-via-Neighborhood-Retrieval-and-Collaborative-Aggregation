"""Frozen formal-experiment protocol; no parameter selection is performed."""
from __future__ import annotations

SEEDS = (42, 2024, 2025, 3407, 999)
BENCHMARKS = ("performance", "performance_cost", "routerbench")
PROFILE = "manual_best_v2"
PROTOCOL_VERSION = "minimal_formal_main_v1_independent_confidence"
SETTING = {
    "performance": dict(view="lasttok4__prompt", avengers_view="last_tok__noprompt",
                        k=200, tau=0.05, cost_k=50, cost_tau=0.1),
    "performance_cost": dict(view="lasttok4__noprompt", avengers_view="lasttok4__noprompt",
                             k=200, tau=0.1, cost_k=50, cost_tau=0.1),
    "routerbench": dict(view="routerbench_native384", avengers_view="routerbench_native384",
                        k=200, tau=0.1, cost_k=50, cost_tau=0.1),
}
ADAPTIVE = {
    "performance": dict(kappa=4.0, K0=20.0, A=40.0, tau_M=0.1),
    "performance_cost": dict(kappa=0.707106781187, K0=60.0, A=10.0, tau_M=2.0),
    "routerbench": dict(kappa=0.707106781187, K0=60.0, A=10.0, tau_M=2.0),
}
PROX_K = 100
PROX_TAU = 0.05
ALPHA_PRIMARY = tuple(round(i * 0.02, 2) for i in range(51))
ALPHA_SENSITIVITY = tuple(round(i * 0.05, 2) for i in range(21))
AVENGERS_GRID = tuple(round(i / 100.0, 2) for i in range(101))
FORMULAS = {
    "adaptive": "paper_adaptive_p0_latest_grid_v2_float32_formal",
    "confidence": "neighbor_consensus_positive_pearson_itemcf_v2",
    "confidence_peer": "positive_pearson_itemcf_parameter_free_v1",
    "query_knn": "expdist_query_k200_reference_float64_v5",
    "item_cf": "inductive_positive_pearson_residual_v1",
    "proxrouter": "knn_prox_cosine_k100_tau005_llmrouterbench_cost_adaptation",
    "avengers": "llmrouterbench_avengers_16_25_official_float32_v7_1",
    "avengers_pro": "llmrouterbench_avengers_16_25_official_float32_v7_1",
}


def formal_methods(benchmark: str) -> tuple[str, ...]:
    if benchmark not in BENCHMARKS:
        raise ValueError(f"Unsupported benchmark: {benchmark}")
    cluster = "avengers" if benchmark == "performance" else "avengers_pro"
    return ("adaptive", "confidence", cluster, "proxrouter", "query_knn", "item_cf")


def normalize_view(view: str) -> str:
    text = str(view)
    return text[4:] if text.startswith("gte:") else text


def task_family(name: str) -> str:
    text = str(name)
    if text.lower().startswith("mmlu-"):
        return "mmlu"
    if text.lower().startswith("mtbench"):
        return "mtbench"
    return text
