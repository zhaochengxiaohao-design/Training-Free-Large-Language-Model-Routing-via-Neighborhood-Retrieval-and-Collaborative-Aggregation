# Route your own queries

[Repository home](../README.md) · [Run the paper experiments](../reproduction/llmrouterbench-main/README.md)

The `llm_router` package selects a candidate model for each query using frozen embeddings and a reference set with observed model outcomes. It runs locally with Python 3.9+ and NumPy.

## Install

From the repository root:

```bash
python -m pip install .
```

## Prepare the input

Provide an NPZ archive with the following arrays. Use the same encoder and embedding view for reference and query rows. Keep score and cost columns in the same candidate model order.

| Array | Shape | Contents |
| --- | --- | --- |
| `train_embeddings` | `[n_reference, d]` | Reference query embeddings |
| `query_embeddings` | `[n_query, d]` | Embeddings for the queries to route |
| `train_scores` | `[n_reference, n_models]` | Fully observed reference outcomes in `[0, 1]`, including fractional scores |
| `train_costs` | `[n_reference, n_models]` | Nonnegative reference costs in consistent units, required when passing `--alpha` |

The [NPZ packer](../examples/prepare_npz.py) builds this archive from aligned JSONL and NPY files. Each JSONL row needs `dataset` and `index`. Reference rows also need complete `records` for the candidate pool and `usages` with costs for cost-aware routing. Keep held-out outcomes and costs separately for scoring.

```bash
python examples/prepare_npz.py \
  --train-jsonl train.jsonl --query-jsonl test.jsonl \
  --train-embeddings train_embeddings.npy --query-embeddings test_embeddings.npy \
  --include-costs --output split.npz
```

The [LLMRouterBench data download instructions](https://github.com/ynulihao/LLMRouterBench#data-download) link to the pre-collected outcomes. Extract the archive under `results/` in the benchmark checkout so the records are under `results/bench/`. From that checkout, the Avengers-Pro adaptor creates a 70/30 split:

```bash
python -m baselines.adaptors.avengerspro_adaptor \
  --config config/baseline_config.yaml \
  --seed 42 --split-ratio 0.7 --output-dir prepared/performance_seed42
```

The JSONL files appear in `prepared/performance_seed42/seed42_split0.7/`. For Performance–Cost, use `config/baseline_config_performance_cost.yaml` and a separate output directory. Inspect the underlying records for missing outcomes before packing, since the adaptor can fill missing values with zero. Embed each split using a fixed encoder such as [GTE-Qwen2-7B](https://huggingface.co/Alibaba-NLP/gte-Qwen2-7B-instruct), preserving JSONL row order. For the paper's exact embedding views and split indices, use the frozen inputs through the [reproduction guide](../reproduction/llmrouterbench-main/README.md).

## Run the router

For accuracy-only routing, leave `--alpha` unset.

```bash
python -m llm_router split.npz --benchmark performance --output choices.npz
```

For cost-aware routing, set an accuracy weight between zero and one:

```bash
python -m llm_router split.npz --benchmark performance_cost \
  --alpha 0.5 --output choices_alpha_050.npz
```

The output stores `model_indices`, `predicted_accuracy`, and, when reference costs are supplied, `predicted_cost`. You can also call the same router from Python through [`llm_router.route`](../llm_router/__init__.py).

## Fixed profiles

| Profile | $k$ | $\tau$ | Cost neighbors | Cost temperature | $\kappa$ | $K_0$ | $A$ | $\tau_M$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <code>performance</code> | 200 | 0.05 | 50 | 0.10 | 4 | 20 | 40 | 0.10 |
| <code>performance_cost</code> | 200 | 0.10 | 50 | 0.10 | 0.707106781187 | 60 | 10 | 2.00 |
| <code>routerbench</code> | 200 | 0.10 | 50 | 0.10 | 0.707106781187 | 60 | 10 | 2.00 |

These fixed values are carried over from the project’s main-experiment configuration. This package does not tune parameters.

## Routing equations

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
