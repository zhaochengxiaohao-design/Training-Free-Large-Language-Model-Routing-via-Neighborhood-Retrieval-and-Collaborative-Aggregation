# Training-Free Large Language Model Routing via Neighborhood Retrieval and Collaborative Aggregation

Core implementation of the proposed router in the fully observed setting. It retrieves similar reference queries, combines the resulting scores with collaborative estimates from other candidate models, and selects one model per query. For cost-aware routing, it also estimates each candidate's query cost from nearby references.

## Installation

Python 3.9 or later is required.

```sh
python -m pip install .
```

## Example

```python
from llm_router import route

result = route(
    train_embeddings=[[1, 0], [0, 1], [0.8, 0.2], [0.2, 0.8]],
    query_embeddings=[[0.9, 0.1]],
    train_scores=[[1, 0], [0, 1], [1, 0], [0, 1]],
)
print(result.model_indices.tolist())  # [0]
```

Supply a complete score matrix with one row per reference query and one column per candidate model. All embeddings must use the same encoder and feature representation. Model indices are zero-based and follow the score matrix's column order.

For accuracy–cost routing, pass a matching `train_costs` matrix, choose `benchmark="performance_cost"` or `"routerbench"`, and set `alpha` between 0 and 1. At `alpha=0` the router selects the lowest predicted cost. At `alpha=1` it selects the highest predicted accuracy. With `alpha` unset the API selects by accuracy.

The command line accepts an NPZ file containing `train_embeddings`, `query_embeddings`, `train_scores`, and, when needed, `train_costs`.

```sh
python -m llm_router inputs.npz --benchmark performance_cost --alpha 0.5 --output routes.npz
```

The result contains `model_indices` and `predicted_accuracy`, plus `predicted_cost` when reference costs are provided.

## Configurations

| Setting | Query neighbors | Query temperature | κ | K₀ | A | τ_M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Performance | 200 | 0.05 | 4 | 20 | 40 | 0.10 |
| Performance–Cost | 200 | 0.10 | 0.707106781187 | 60 | 10 | 2.00 |
| RouterBench | 200 | 0.10 | 0.707106781187 | 60 | 10 | 2.00 |

The cost estimator uses 50 neighbors and a temperature of 0.10. This release runs the proposed method on user-supplied embeddings and reference outcomes. Reproducing the published tables additionally requires the benchmark inputs and evaluation workflow.
