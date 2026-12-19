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
- [Reproduce the LLMRouterBench main experiments](#reproduce-the-llmrouterbench-main-experiments)
- [Release scope](#release-scope)
- [Method](#method)
- [Install](#install)
- [Prepare benchmark data](#prepare-benchmark-data)
- [Input format](#input-format)
- [Run](#run)
- [Fixed profiles](#fixed-profiles)
- [Repository layout](#repository-layout)
- [Benchmark, data, and reproduction](#benchmark-data-and-reproduction)

## Release scope

This repository provides the core router and, in `reproduction/llmrouterbench-main/`, frozen inputs and a runner for the two full-observation LLMRouterBench settings. RouterBench's original frozen feature file, cold-start/probe inputs, and figure assets are not included, so the bundle does not reproduce every paper table or figure.

## Reproduce the LLMRouterBench main experiments

The focused reproduction package runs all five seeds for Performance and Performance-Cost. It includes the processed input arrays, evaluation code, reference metrics, and SHA256 provenance. See [`reproduction/llmrouterbench-main/README.md`](reproduction/llmrouterbench-main/README.md) for setup and commands.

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

## Install

Python 3.9 or later is required. NumPy is the only runtime dependency.

    python -m pip install .

## Prepare benchmark data

The router needs a reference set with model outcomes and one embedding per reference and query. This repository does not include the benchmark records or the paper’s embedding caches. In a workspace separate from this router checkout, download the public pre-collected results linked from the [LLMRouterBench Data Download section](https://github.com/ynulihao/LLMRouterBench#data-download). No API collection is needed when using that bundle:

    cd /path/to/workspace
    git clone https://github.com/ynulihao/LLMRouterBench.git
    export LLMROUTERBENCH_ROOT="$(pwd)/LLMRouterBench"
    cd "$LLMROUTERBENCH_ROOT"
    python -m pip install -r requirements.txt

Set <code>BENCH_ARCHIVE</code> to the downloaded archive’s actual path, then extract it into the benchmark checkout:

    mkdir -p results
    export BENCH_ARCHIVE=/path/to/downloaded-results.tar.gz
    tar -xzf "$BENCH_ARCHIVE" -C results

The files should appear under <code>results/bench/</code>. They contain per-query model scores and costs. In the benchmark checkout, use its Avengers-Pro adaptor to create aligned train/test JSONL files. Make a 70/30 split for one seed:

    python -m baselines.adaptors.avengerspro_adaptor \
      --config config/baseline_config.yaml \
      --seed 42 --split-ratio 0.7 \
      --output-dir "$LLMROUTERBENCH_ROOT/prepared/performance_seed42"

For Performance–Cost, use its config and a separate output directory:

    python -m baselines.adaptors.avengerspro_adaptor \
      --config config/baseline_config_performance_cost.yaml \
      --seed 42 --split-ratio 0.7 \
      --output-dir "$LLMROUTERBENCH_ROOT/prepared/performance_cost_seed42"

Each output directory contains <code>seed42_split0.7/train.jsonl</code> and <code>seed42_split0.7/test.jsonl</code>. To generate both settings for all five paper seeds, run the two adaptor commands for each seed:

    for seed in 42 2024 2025 3407 999; do
      python -m baselines.adaptors.avengerspro_adaptor \
        --config config/baseline_config.yaml --seed "$seed" --split-ratio 0.7 \
        --output-dir "$LLMROUTERBENCH_ROOT/prepared/performance_seed$seed"
      python -m baselines.adaptors.avengerspro_adaptor \
        --config config/baseline_config_performance_cost.yaml --seed "$seed" --split-ratio 0.7 \
        --output-dir "$LLMROUTERBENCH_ROOT/prepared/performance_cost_seed$seed"
    done

For comparison with the paper, use the selected 15 Performance datasets and 20 models, or 10 Performance–Cost datasets and 13 flagship models. The input to this router must contain per-query scores, not benchmark summary tables.

The official adaptor fills missing model outcomes with zero. The router treats every supplied score as observed. Check the raw records before packing, and do not let placeholder zeros stand in for missing outcomes.

### Create embeddings

Embed reference and query sets separately, keeping each JSONL file’s row order unchanged. Use the same frozen encoder, text view, and embedding dimension for both arrays. L2 normalization is optional because the router normalizes vectors before retrieval.

For a general run, the [GTE-Qwen2-7B model card](https://huggingface.co/Alibaba-NLP/gte-Qwen2-7B-instruct) gives the following embedding example. This standard Sentence Transformers output is suitable for a new run, but does not reproduce the paper’s exact cached view:

    from sentence_transformers import SentenceTransformer
    import json
    import numpy as np
    import os

    encoder = SentenceTransformer(
        "Alibaba-NLP/gte-Qwen2-7B-instruct",
        trust_remote_code=True,
    )
    encoder.max_seq_length = 8192

    def queries(path):
        with open(path, encoding="utf-8") as stream:
            return [json.loads(line)["query"] for line in stream if line.strip()]

    root = os.environ["LLMROUTERBENCH_ROOT"]
    for seed in (42, 2024, 2025, 3407, 999):
        for setting in ("performance", "performance_cost"):
            split_dir = f"{root}/prepared/{setting}_seed{seed}/seed{seed}_split0.7"
            train_x = encoder.encode(
                queries(f"{split_dir}/train.jsonl"),
                batch_size=4, convert_to_numpy=True, normalize_embeddings=True,
            )
            query_x = encoder.encode(
                queries(f"{split_dir}/test.jsonl"),
                batch_size=4, convert_to_numpy=True, normalize_embeddings=True,
            )
            np.save(f"{root}/prepared/{setting}_seed{seed}_train_embeddings.npy", train_x)
            np.save(f"{root}/prepared/{setting}_seed{seed}_query_embeddings.npy", query_x)

The GTE-Qwen2 model has 7 billion parameters. Generating embeddings requires its weights, compatible Transformers dependencies, and sufficient memory. You can also use another fixed encoder consistently for both splits. This standard Sentence Transformers embedding is for a new run and does not reproduce the paper’s cached embedding view.

To run the embedding example above, install its optional dependency in the embedding environment:

    python -m pip install sentence-transformers

To match the paper’s LLMRouterBench experiments, use its 3,584-dimensional GTE views: average the final four layers’ last-token embeddings, with the templated-prompt view for Performance and the raw-query view for Performance–Cost. The Sentence Transformers example above uses a different pooling path. The official adaptor’s <code>query</code> field contains the prompt, so the paper’s raw-query view must be generated from the original query text and joined back by dataset and index.

The paper evaluates RouterBench separately. Its input is the public zero-shot file from [withmartian/routerbench](https://huggingface.co/datasets/withmartian/routerbench), using native 384-dimensional embeddings and splits stratified by evaluation name. The LLMRouterBench adaptor commands above do not prepare RouterBench inputs. That dataset is distributed as a pickle file and needs a separate trusted-data conversion into the NPZ format below.

### Pack aligned arrays into the router’s NPZ format

In the same shell where <code>LLMROUTERBENCH_ROOT</code> was set, switch back to this repository’s root. The command below packs the Performance split:

    cd /path/to/Training-Free-Large-Language-Model-Routing-via-Neighborhood-Retrieval-and-Collaborative-Aggregation
    python examples/prepare_npz.py \
      --train-jsonl "$LLMROUTERBENCH_ROOT/prepared/performance_seed42/seed42_split0.7/train.jsonl" \
      --query-jsonl "$LLMROUTERBENCH_ROOT/prepared/performance_seed42/seed42_split0.7/test.jsonl" \
      --train-embeddings "$LLMROUTERBENCH_ROOT/prepared/performance_seed42_train_embeddings.npy" \
      --query-embeddings "$LLMROUTERBENCH_ROOT/prepared/performance_seed42_query_embeddings.npy" \
      --output "$LLMROUTERBENCH_ROOT/prepared/performance_seed42.npz"

For Performance–Cost, pack its matching split, embeddings, and reference costs:

    python examples/prepare_npz.py \
      --train-jsonl "$LLMROUTERBENCH_ROOT/prepared/performance_cost_seed42/seed42_split0.7/train.jsonl" \
      --query-jsonl "$LLMROUTERBENCH_ROOT/prepared/performance_cost_seed42/seed42_split0.7/test.jsonl" \
      --train-embeddings "$LLMROUTERBENCH_ROOT/prepared/performance_cost_seed42_train_embeddings.npy" \
      --query-embeddings "$LLMROUTERBENCH_ROOT/prepared/performance_cost_seed42_query_embeddings.npy" \
      --include-costs \
      --output "$LLMROUTERBENCH_ROOT/prepared/performance_cost_seed42.npz"

The packer checks row counts, feature dimensions, score ranges, candidate-model columns, and train/test ID overlap. It stores model names and query IDs as metadata. Do not reorder embeddings independently from their JSONL rows. Test scores and costs are not copied into the router input.

## Input format

The NPZ fields consumed by the CLI are:

| Array | Shape | Meaning |
| --- | --- | --- |
| <code>train_embeddings</code> | [n_reference, d] | Embeddings aligned row-for-row with the reference JSONL. |
| <code>query_embeddings</code> | [n_query, d] | Embeddings aligned row-for-row with the query JSONL. |
| <code>train_scores</code> | [n_reference, n_models] | Reference outcomes, finite and within [0, 1]. Fractional scores are retained. |
| <code>train_costs</code> | [n_reference, n_models] | Optional nonnegative costs aligned with scores; needed for <code>--alpha</code>. |

Keep held-out scores and costs in separate files for evaluation. The router must not receive them as inputs.

## Run

From the root of this repository, run a Performance split:

    mkdir -p results
    python -m llm_router "$LLMROUTERBENCH_ROOT/prepared/performance_seed42.npz" \
      --benchmark performance \
      --output results/performance_seed42.npz

Run a Performance–Cost split at one accuracy–cost weight:

    python -m llm_router "$LLMROUTERBENCH_ROOT/prepared/performance_cost_seed42.npz" \
      --benchmark performance_cost \
      --alpha 0.5 \
      --output results/performance_cost_seed42_alpha_050.npz

The output contains selected <code>model_indices</code>, predicted accuracy for each candidate, and predicted costs for cost-aware runs. Run once per <code>alpha</code> value to trace a curve, using a distinct output file each time. The paper’s Performance–Cost curve uses 51 values from 0 to 1 in steps of 0.02.

Repeat the commands for each seed NPZ. The CLI returns predictions, not paper metrics. To calculate AvgAcc, PerfGain, or CostSave, compare its selected model indices with the held-out scores and costs kept separately. Reproducing the paper also requires its preprocessing, splits, embedding views, baselines, and evaluation workflow.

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
| <code>examples/prepare_npz.py</code> | Packs aligned benchmark JSONL records and precomputed embeddings into an NPZ input. |
| <code>docs/paper-figure-1.png</code> | Figure 1 rendered from the manuscript PDF. |

## Benchmark, data, and reproduction

The experiment data source is [LLMRouterBench](https://github.com/ynulihao/LLMRouterBench). This repository does not contain its raw benchmark records, the project’s cached query embeddings, or a converter from the upstream release to this package’s NPZ input format. Prepare the arrays described above from the benchmark data before running the router. No synthetic benchmark records or mock score matrices are included.

Reproducing every result in the paper additionally requires the original preprocessing, splits, baselines, and evaluation scripts. These are not part of this core implementation.

### Note on the project archive

I regret that an error occurred while compressing the original data and code, and that I did not discover it promptly. As a result, the files uploaded to my personal Google Drive are incomplete. Some original file formats could not be uploaded to Google Drive, and I no longer have local backups of the missing files. This repository contains the code and project materials I have been able to recover and represents the fullest reconstruction currently available to me. The original benchmark inputs and embedding caches are not included, so this release alone cannot reproduce every result, table, or figure in the paper. I apologize for the incomplete archive and the limitations this creates.
