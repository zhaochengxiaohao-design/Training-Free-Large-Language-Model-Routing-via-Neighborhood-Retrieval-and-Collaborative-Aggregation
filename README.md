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

## Main experimental results

The values below are taken from the paper’s full-observation experiments. Reproduced results are five-seed means with population standard deviations. LLMRouterBench values labelled “published” are quoted from that benchmark and were not rerun in this repository.

| Benchmark | Fusion router | Comparison |
| --- | --- | --- |
| LLMRouterBench · Performance | **73.08 ± 0.53 AvgAcc** | 15 datasets, 20 models. Reproduced Avengers: 71.99 ± 0.55. |
| LLMRouterBench · Performance–Cost | **+5.56 ± 1.02% PerfGain** at `θ*`; **+49.38 ± 4.76% CostSave** at `θ†` | GPT-5 anchor: AvgAcc 65.95, total cost $125.60. CostSave feasible in 5/5 seeds. |
| RouterBench | **75.89 ± 1.77 AvgAcc** | Second among evaluated routers, 0.27 percentage points behind confidence fusion on unrounded means. CostSave: 24.85 ± 4.31% on 4/5 feasible seeds; conservative mean with infeasible seeds set to zero: 19.88%. |

PerfGain and CostSave in the Performance–Cost row are measured at separate operating points. On RouterBench, conditional CostSave averages only feasible seeds. The conservative mean counts infeasible seeds as zero.

<details>
<summary>Full comparison tables</summary>

### LLMRouterBench · Performance

15 datasets and 20 models. Reported systems are cited benchmark values; other rows are reproduced on the five evaluation seeds.

| Method | AvgAcc (%) | Source or note |
| --- | ---: | --- |
| Lowest-cost single model | 43.84 | Reproduced reference |
| Random router | 48.47 | Reproduced reference |
| Highest-cost single model | 59.56 | Reproduced reference |
| RouterDC | 61.33 | Published value |
| Best single model | 68.01 | Reproduced reference |
| Item-CF | 68.01 ± 1.06 | Reproduced |
| Confidence fusion | 68.99 ± 1.10 | Reproduced |
| GraphRouter | 70.29 | Published value |
| EmbedLLM | 71.24 | Published value |
| MODEL-SAT | 71.88 | Published value |
| Avengers (reproduced) | 71.99 ± 0.55 | Published result: 71.94 |
| ProxRouter | 72.44 ± 0.66 | Reproduced |
| kNN ablation | 73.07 ± 0.80 | Collaborative source removed |
| **Fusion router** | **73.08 ± 0.53** | Adaptive evidence fusion |
| Dataset-level oracle | 73.74 | Hindsight reference |
| Per-query oracle | 91.65 | Upper bound over the recorded candidates |

### LLMRouterBench · Performance–Cost

10 datasets, 13 flagship models, and a GPT-5 anchor (AvgAcc 65.95, total cost $125.60). Published values retain their reported operating points; reproduced entries are five-seed means with population standard deviations.

| Router / operating point | PerfGain (%) | CostSave (%) |
| --- | ---: | ---: |
| Avengers-Pro (published) | +4.00 | +31.70 |
| GraphRouter (published) | +2.80 | −19.70 |
| RouteLLM (published) | +2.60 | +11.40 |
| FrugalGPT (published) | −9.50 | N/A |
| HybridLLM (published) | −12.70 | N/A |
| OpenRouter (reported service) | −24.70 | N/A |
| Item-CF | −3.51 ± 0.57 | N/A |
| Confidence fusion | +3.39 ± 0.62 | +15.20 ± 3.18 |
| Avengers-Pro (reproduced) | +3.87 ± 0.86 | +32.58 ± 4.30 |
| ProxRouter | +5.11 ± 0.56 | +46.30 ± 8.25 |
| kNN ablation | **+5.59 ± 0.99** | **+50.06 ± 4.11** |
| Fusion router | +5.56 ± 1.02 | +49.38 ± 4.76 |

Reproduced CostSave is N/A when the GPT-5 accuracy anchor is not reached. All reproduced methods have 5/5 feasible seeds except Item-CF, which has 0/5. PerfGain and CostSave can refer to separate points on a method’s accuracy–cost curve.

### RouterBench

| Method | AvgAcc (%) | PerfGain (%) | CostSave (%) on feasible seeds | Feasible seeds | Conservative CostSave (%), infeasible = 0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Avengers-Pro | 75.52 ± 1.65 | −0.03 ± 0.23 | 26.63 ± 4.06 | 3/5 | 15.98 ± 13.42 |
| ProxRouter | 74.00 ± 0.97 | −2.03 ± 1.08 | 21.76 | 1/5 | 4.35 ± 8.70 |
| Confidence fusion | **76.17 ± 1.59** | **+0.83 ± 0.14** | 24.58 ± 4.93 | **5/5** | **24.58 ± 4.93** |
| **Fusion router** | 75.89 ± 1.77 | +0.46 ± 0.57 | 24.85 ± 4.31 | 4/5 | 19.88 ± 10.66 |

RouterBench uses five seeds, native 384-dimensional embeddings, and task-family macro averaging. The ProxRouter conditional CostSave is based on its single feasible seed. The conservative CostSave uses all five seeds and assigns zero to infeasible seeds.

</details>

## Contents

- [Main experimental results](#main-experimental-results)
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
