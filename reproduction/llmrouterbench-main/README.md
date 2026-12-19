# Reproduce the LLMRouterBench main experiments

[Repository home](../../README.md) · [Paper](https://doi.org/10.1016/j.eswa.2026.135279) · [中文](README_ZH.md)

This package evaluates the full-observation Performance and Performance–Cost settings using the paper's frozen features, model outcomes, costs, and splits for seeds `42`, `2024`, `2025`, `3407`, and `999`. It runs locally on CPU with NumPy and scikit-learn. RouterBench and the cold-start and probe experiments are separate evaluations described in the paper.

## Setup

Install Python 3.11+ and Git LFS. From a fresh checkout:

```bash
git lfs install
git clone https://github.com/zhaochengxiaohao-design/Training-Free-Large-Language-Model-Routing-via-Neighborhood-Retrieval-and-Collaborative-Aggregation.git
cd Training-Free-Large-Language-Model-Routing-via-Neighborhood-Retrieval-and-Collaborative-Aggregation
git lfs pull
python -m venv .venv
source .venv/bin/activate
python -m pip install -r reproduction/llmrouterbench-main/code/requirements.txt
```

If you already cloned the repository, start with `git lfs pull` from its root. The two inputs total about 268 MB. On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

## Run both settings

```bash
python reproduction/llmrouterbench-main/run_main_experiments.py
```

The runner executes six methods for each benchmark and seed. Results are written to `reproduction/llmrouterbench-main/results/`. For a fresh run, pass a new path with `--output-dir`.

| Output | Contents |
| --- | --- |
| `<setting>_seed<seed>_metrics.csv` | Per-seed metrics |
| `<setting>_seed<seed>_choices.npz` | Selected models and split indices |
| `<setting>_seed<seed>_curve.csv` | Performance–Cost operating points |
| `<setting>_seed<seed>_comparison.json` | Per-seed comparison with paper values |
| `summary/five_seed_summary.csv` | Means and population standard deviations |
| `run_status.json`, `logs/` | Job exit codes and logs |

The default comparison tolerance is `1e-4` in the reported metric units. Inspect the comparison files if the runner exits with code `2`. Small numerical differences across environments can affect routing near ties. The logs distinguish completed runs with metric differences from jobs that failed to execute.

## Run adaptive fusion for one seed

```bash
python reproduction/llmrouterbench-main/code/main.py \
  --benchmark performance --seed 42 --methods adaptive \
  --input reproduction/llmrouterbench-main/inputs/performance.npz \
  --output-dir results/adaptive_performance_seed42 \
  --expected-csv reproduction/llmrouterbench-main/expected/paper_seed_metrics.csv
```

For Performance–Cost, use `--benchmark performance_cost`, `inputs/performance_cost.npz` under this package, and a new output directory.

## Inputs and reference metrics

| Input | Queries | Candidate models | Fusion features |
| --- | ---: | ---: | --- |
| [`inputs/performance.npz`](inputs/performance.npz) | 11,467 | 20 | GTE last-4 with the templated prompt |
| [`inputs/performance_cost.npz`](inputs/performance_cost.npz) | 12,448 | 13 | GTE last-4 with the raw query |

Both inputs preserve the paper's query and model order, scores, costs, and train/test indices. Performance also contains the separate last-token view used by the Avengers baseline. The published files use relative identifiers in source metadata. [The data manifest](inputs/DATA_MANIFEST.json) records the original and packaged SHA256 values and hashes of the unchanged data arrays.

The [`expected/`](expected/) directory contains the reference metrics used by both entry points. Performance reports macro-average accuracy. Performance–Cost reports PerfGain and CostSave against the GPT-5 anchor at their respective operating points.
