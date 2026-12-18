# Training-Free Large Language Model Routing via Neighborhood Retrieval and Collaborative Aggregation

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy 1.24+](https://img.shields.io/badge/NumPy-1.24%2B-4DABCF?logo=numpy&logoColor=white)](https://numpy.org/)
[![Core router](https://img.shields.io/badge/Release-core%20router-18836F)](#release-scope)

**Paper:** [Find the article on ESWA / ScienceDirect](https://www.sciencedirect.com/search?qs=Training-free%20large%20language%20model%20routing%20via%20neighborhood%20retrieval%20and%20collaborative%20aggregation)

**Benchmark and data:** [LLMRouterBench project](https://github.com/ynulihao/LLMRouterBench) · [ACL Anthology paper](https://aclanthology.org/2026.findings-acl.1881/)

<p align="center">
  <img src="docs/paper-figure-1.png" alt="Figure 1 from the paper: overall pipeline of query-neighborhood retrieval, model-neighborhood collaboration, adaptive evidence fusion, cost estimation, and routing" width="100%">
</p>

<p align="center"><em>Figure 1 from the paper. The marks in the observation table are schematic illustrations, not benchmark records.</em></p>

## Contents

- [Release scope](#release-scope)
- [Method](#method)
- [Install and run](#install-and-run)
- [Input format](#input-format)
- [Fixed profiles](#fixed-profiles)
- [Repository layout](#repository-layout)
- [Benchmark, data, and reproduction](#benchmark-data-and-reproduction)

## Release scope

This repository provides the fully observed core router. It does not include the original benchmark matrices, embedding caches, or the full evaluation pipeline, so it cannot reproduce every paper table or figure on its own.

## Method

For each query, the router retrieves similar reference queries and estimates each candidate model’s accuracy from their observed outcomes. It also estimates a collaborative prior from the target model’s correlation with other models. A support-weighted fusion combines these two accuracy estimates. For cost-aware routing, a separate neighbor estimate supplies per-query costs, and the router selects a model using the requested accuracy–cost weight.

This is a training-free inference path. It uses caller-provided embeddings and reference outcomes; it does not train a router or an embedding model. Every candidate model must have an observed score for each reference query. Cold-start probes and partial-label routing are not implemented in this release.

<details>
<summary>Mathematical formulation</summary>

For query $q$ and reference query $i$, the implementation L2-normalizes their embeddings and computes cosine similarity $s_{qi}=x_q^\top x_i$. It retrieves the $k$ references with the largest similarities and assigns them weights

$$
w_{qi}=\exp\left(-\frac{1-s_{qi}}{\tau}\right).
$$

For candidate model $m$, the query-neighborhood estimate is

$$
\hat p_Q(m\mid q)=
\frac{\sum_{i\in N_k(q)}w_{qi}y_{im}}
{\sum_{i\in N_k(q)}w_{qi}}.
$$

The collaborative branch computes Pearson correlations between the target model’s reference-outcome vector and the vectors of the other models. A softmax with temperature $\tau_M$ weights their query-neighborhood estimates. The resulting peer estimate is rescaled to the target model’s mean outcome on the reference pool.

Let $N$ be the number of reference queries. The support-adjusted prior is

$$
\beta=\frac{N}{N+K_0},\qquad
\mu_0=\frac{N\bar y_m+A\bar y_{-m}}{N+A},\qquad
p_0=\beta\hat p_M+(1-\beta)\mu_0,
$$

and the fused estimate is

$$
\hat p(m\mid q)=
\frac{R_q\hat p_Q(m\mid q)+\kappa p_0}{R_q+\kappa},
\qquad R_q=\sum_{i\in N_k(q)}w_{qi}.
$$

In cost-aware routing, the cost estimate uses its own neighbor count $k_c$

$$
\hat c(m\mid q)=
\frac{\sum_{i\in N_{k_c}(q)}w_{qi}c_{im}}
{\sum_{i\in N_{k_c}(q)}w_{qi}}.
$$

The router min–max normalizes predicted accuracy and cost across candidates for each query and selects

$$
\arg\max_m\left[
\alpha\,\widetilde p(m\mid q)
+(1-\alpha)\bigl(1-\widetilde c(m\mid q)\bigr)
\right].
$$

All candidate costs must use comparable units.

</details>

## Install and run

Python 3.9 or later is required. NumPy is the only runtime dependency.

    python -m pip install .

For a prepared NPZ input archive:

    python -m llm_router prepared-split.npz --benchmark performance_cost --alpha 0.5 --output routes.npz

The output archive contains <code>model_indices</code> and <code>predicted_accuracy</code>, plus <code>predicted_cost</code> when costs were supplied. Inputs are read with pickle disabled, and the command refuses to overwrite an existing output file.

## Input format

The CLI expects a NumPy NPZ archive containing the following arrays:

| Array | Shape | Meaning |
| --- | --- | --- |
| <code>train_embeddings</code> | [n_reference, d] | Embeddings of the fully observed reference queries. |
| <code>query_embeddings</code> | [n_query, d] | Embeddings for queries to route. Use the same encoder and embedding view as for the references. |
| <code>train_scores</code> | [n_reference, n_models] | Observed model outcomes, finite and within [0,1]. |
| <code>train_costs</code> | [n_reference, n_models] | Optional nonnegative costs, aligned with the score matrix. Required when <code>--alpha</code> is used. |

The candidate-model columns in <code>train_scores</code> and <code>train_costs</code> must have the same order. Costs must use comparable units. This NPZ format is the input contract for this package; it is not a file supplied in the LLMRouterBench download.

## Fixed profiles

| Profile | $k$ | $\tau$ | Cost neighbors | Cost temperature | $\kappa$ | $K_0$ | $A$ | $\tau_M$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <code>performance</code> | 200 | 0.05 | 50 | 0.10 | 4 | 20 | 40 | 0.10 |
| <code>performance_cost</code> | 200 | 0.10 | 50 | 0.10 | 0.707106781187 | 60 | 10 | 2.00 |
| <code>routerbench</code> | 200 | 0.10 | 50 | 0.10 | 0.707106781187 | 60 | 10 | 2.00 |

These fixed values are carried over from the project’s main-experiment configuration. This package does not tune parameters.

## Repository layout

| Path | Purpose |
| --- | --- |
| <code>llm_router/predictors.py</code> | Neighbor retrieval, local score estimates, peer aggregation, and adaptive fusion. |
| <code>llm_router/decision.py</code> | Accuracy-only and accuracy–cost model selection. |
| <code>llm_router/protocol.py</code> | Fixed experiment parameter profiles. |
| <code>llm_router/__init__.py</code> | Input validation and public <code>route</code> function. |
| <code>llm_router/__main__.py</code> | NPZ command-line interface. |
| <code>docs/paper-figure-1.png</code> | Figure 1 rendered from the manuscript PDF. |

## Benchmark, data, and reproduction

The experiment data source is [LLMRouterBench](https://github.com/ynulihao/LLMRouterBench). This repository does not contain its raw benchmark records, the project’s cached query embeddings, or a converter from the upstream release to this package’s NPZ input format. Prepare the arrays described above from the benchmark data before running the router. No synthetic benchmark records or mock score matrices are included.

Reproducing every result in the paper additionally requires the original preprocessing, splits, baselines, and evaluation scripts. These are not part of this core implementation.

### Note on the project archive

I regret that an error occurred while compressing the original data and code, and that I did not discover it promptly. As a result, the files uploaded to my personal Google Drive are incomplete. Some original file formats could not be uploaded to Google Drive, and I no longer have local backups of the missing files. This repository contains the code and project materials I have been able to recover and represents the fullest reconstruction currently available to me. The original benchmark inputs and embedding caches are not included, so this release alone cannot reproduce every result, table, or figure in the paper. I apologize for the incomplete archive and the limitations this creates.
