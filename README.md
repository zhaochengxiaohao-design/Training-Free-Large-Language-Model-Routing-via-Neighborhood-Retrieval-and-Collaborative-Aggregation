# Training-Free Large Language Model Routing via Neighborhood Retrieval and Collaborative Aggregation

Core implementation of the proposed training-free router. For each query, the router retrieves similar reference queries, estimates each candidate model’s accuracy from observed outcomes, combines the query-neighborhood estimate with a collaborative estimate from other models, and selects a model. In cost-aware settings, it also estimates each candidate’s cost for the query.

**Paper:** [Find “Training-Free Large Language Model Routing via Neighborhood Retrieval and Collaborative Aggregation” on ScienceDirect](https://www.sciencedirect.com/search?qs=Training-free%20large%20language%20model%20routing%20via%20neighborhood%20retrieval%20and%20collaborative%20aggregation)

![Router method overview](docs/routing-overview.svg)

## Scope

This repository provides the full-history core router:

- Cosine nearest-neighbor retrieval over caller-supplied embeddings.
- Kernel-weighted estimates of model accuracy from reference outcomes.
- Correlation-weighted collaborative estimates across candidate models.
- Support-weighted fusion of query-neighborhood and collaborative evidence.
- Optional query-level cost estimates and accuracy–cost model selection.
- Python API and command-line interface.

The code does not train a router or an embedding model. It expects the caller to provide embeddings and observed reference outcomes. Every candidate must have an observed score for every reference query. This release does not implement cold-start probes, partial-label routing, ablations, figure generation, or the full evaluation pipeline used for the paper.

## Repository layout

- <code>llm_router/predictors.py</code> implements neighbor search, query-neighborhood estimates, Pearson-weighted peer estimates, and adaptive fusion.
- <code>llm_router/decision.py</code> implements accuracy-only and accuracy–cost selection.
- <code>llm_router/protocol.py</code> contains the fixed parameter profiles used by the main experiments.
- <code>llm_router/__init__.py</code> validates inputs and connects prediction to model selection.
- <code>llm_router/__main__.py</code> provides the NPZ command-line interface.

## Installation

Python 3.9 or later is required.

    python -m pip install .

The only runtime dependency is NumPy.

## Quick start

    from llm_router import route

    result = route(
        train_embeddings=[
            [1.0, 0.0],
            [0.0, 1.0],
            [0.8, 0.2],
            [0.2, 0.8],
        ],
        query_embeddings=[[0.9, 0.1]],
        train_scores=[
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
    )

    print(result.model_indices.tolist())  # [0]
    print(result.predicted_accuracy)

The returned model index is zero-based and points to a column in <code>train_scores</code>. Keep the candidate-model order identical in the score and cost matrices.

## Python API

    route(
        train_embeddings,
        query_embeddings,
        train_scores,
        train_costs=None,
        *,
        benchmark="performance",
        alpha=None,
        batch_size=512,
    )

| Argument | Shape | Description |
| --- | --- | --- |
| <code>train_embeddings</code> | [n_reference, d] | Embeddings for the fully observed reference queries. |
| <code>query_embeddings</code> | [n_query, d] | Embeddings for queries to route. Reference and query vectors must use the same encoder and feature representation. |
| <code>train_scores</code> | [n_reference, n_models] | Observed model outcomes. Values must be finite and lie in [0, 1]. |
| <code>train_costs</code> | [n_reference, n_models] or None | Nonnegative observed costs aligned with <code>train_scores</code>. Required for cost-aware routing. |
| <code>benchmark</code> | string | Selects one of the fixed profiles below. |
| <code>alpha</code> | [0, 1] or None | Accuracy weight for cost-aware routing. If omitted, the router selects by predicted accuracy. |
| <code>batch_size</code> | nonnegative integer | Number of query vectors processed in one similarity-matrix batch. Use 0 to process all queries together. |

The result is a <code>RoutingResult</code> with selected <code>model_indices</code>, the <code>predicted_accuracy</code> matrix, and <code>predicted_cost</code> when reference costs are provided.

When cost-aware routing is enabled, <code>alpha=1</code> selects the model with the highest predicted accuracy, and <code>alpha=0</code> selects the model with the lowest predicted cost. Intermediate values balance the two after normalizing accuracy and cost across candidates for each query.

## Command line

The CLI reads an NPZ archive containing these arrays:

- <code>train_embeddings</code>
- <code>query_embeddings</code>
- <code>train_scores</code>
- <code>train_costs</code> when using <code>--alpha</code>

For example:

    python -m llm_router inputs.npz \
      --benchmark performance_cost \
      --alpha 0.5 \
      --output routes.npz

The output archive contains <code>model_indices</code> and <code>predicted_accuracy</code>, plus <code>predicted_cost</code> when costs were supplied. Input arrays are loaded with pickle disabled. The CLI refuses to overwrite an existing output file.

## Method

For query $q$ and reference query $i$, the implementation L2-normalizes their embeddings and computes cosine similarity $s_{qi}=x_q^\top x_i$. It retrieves the $k$ references with the largest similarities and assigns them exponential weights:

$$
w_{qi}=\exp\left(-\frac{1-s_{qi}}{\tau}\right).
$$

For model $m$, the query-neighborhood estimate is the weighted mean of its observed reference outcomes:

$$
\hat p_Q(m\mid q)=
\frac{\sum_{i\in N_k(q)}w_{qi}y_{im}}
{\sum_{i\in N_k(q)}w_{qi}}.
$$

The collaborative branch computes Pearson correlations between the target model’s reference-outcome vector and those of the other models. A softmax over these correlations, with temperature $\tau_M$, weights the other models’ query-neighborhood estimates. The resulting peer estimate is rescaled to match the target model’s mean outcome on the reference pool.

Let $N$ be the number of reference queries. The support-adjusted prior is

$$
\beta=\frac{N}{N+K_0},\qquad
\mu_0=\frac{N\bar y_m+A\bar y_{-m}}{N+A},\qquad
p_0=\beta\hat p_M+(1-\beta)\mu_0,
$$

and the two estimates are fused as

$$
\hat p(m\mid q)=
\frac{R_q\hat p_Q(m\mid q)+\kappa p_0}{R_q+\kappa},
\qquad R_q=\sum_{i\in N_k(q)}w_{qi}.
$$

In a cost-aware setting, the predicted cost uses a separate neighbor count $k_c$:

$$
\hat c(m\mid q)=
\frac{\sum_{i\in N_{k_c}(q)}w_{qi}c_{im}}
{\sum_{i\in N_{k_c}(q)}w_{qi}}.
$$

The router min–max normalizes predicted accuracy and cost across the candidates for each query and selects

$$
\arg\max_m\left[
\alpha\,\widetilde p(m\mid q)
+(1-\alpha)\bigl(1-\widetilde c(m\mid q)\bigr)
\right].
$$

All candidate costs must use comparable units. For example, do not mix dollars per query with token counts unless they have been converted to a common cost measure.

This implementation uses a fully observed reference pool. It does not implement the paper’s partial-observation or cold-start protocol.

## Fixed profiles

| Profile | $k$ | $\tau$ | Cost neighbors | Cost temperature | $\kappa$ | $K_0$ | $A$ | $\tau_M$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <code>performance</code> | 200 | 0.05 | 50 | 0.10 | 4 | 20 | 40 | 0.10 |
| <code>performance_cost</code> | 200 | 0.10 | 50 | 0.10 | 0.707106781187 | 60 | 10 | 2.00 |
| <code>routerbench</code> | 200 | 0.10 | 50 | 0.10 | 0.707106781187 | 60 | 10 | 2.00 |

These are fixed profiles carried over from the project’s main-experiment configuration. The package does not search for or tune parameters.

## Data and reproduction status

The benchmark matrices, original query-embedding caches, and full evaluation artifacts are not included. To use this router, provide embeddings and reference outcomes in the formats above. Reproducing every table and figure in the paper also requires benchmark-specific preprocessing, data splits, baselines, and evaluation code, which are outside this release.

### Note on the project archive

I regret that an error occurred while compressing the original data and code, and that I did not discover it promptly. As a result, the files uploaded to my personal Google Drive are incomplete. Some original file formats could not be uploaded to Google Drive, and I no longer have local backups of the missing files. This repository contains the code and project materials I have been able to recover and represents the fullest reconstruction currently available to me. The original benchmark inputs and embedding caches are not included, so this release alone cannot reproduce every result, table, or figure in the paper. I apologize for the incomplete archive and the limitations this creates.
