# Reproduce the LLMRouterBench main experiments

This package runs the paper's full-observation adaptive-fusion experiments for the two LLMRouterBench settings: **Performance** and **Performance-Cost**. It includes the routing implementation and two frozen input files, with the five official seeds and expected seed-level and summary metrics.

The inputs contain query features, benchmark scores, costs, model names, query identifiers, datasets, and frozen split indices. They do not contain the original query text or encoder weights. The source released with this package is the data expected by the runner; no live model or embedding API is called.

## Install

Python 3.10 or later is recommended. Install the Git LFS client before cloning because each frozen input exceeds GitHub's regular-file size limit:

```bash
git lfs install
git clone https://github.com/zhaochengxiaohao-design/Training-Free-Large-Language-Model-Routing-via-Neighborhood-Retrieval-and-Collaborative-Aggregation.git
cd Training-Free-Large-Language-Model-Routing-via-Neighborhood-Retrieval-and-Collaborative-Aggregation
git lfs pull
python -m venv .venv
source .venv/bin/activate
python -m pip install -r reproduction/llmrouterbench-main/code/requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Run all ten jobs

```bash
python reproduction/llmrouterbench-main/run_main_experiments.py \
  --output-dir reproduction/llmrouterbench-main/results \
  --workers 1 --threads 4
```

The runner executes all five seeds for both settings, saves per-seed metrics, curves, route choices, logs, and a five-seed summary. Use a new output directory for a fresh run. `--overwrite` explicitly replaces results in an existing directory.

Each seed is compared with the checked-in reference metrics at a tolerance of `1e-4`. A nonzero exit code means one or more values differ from the archived reference; inspect the comparison JSON and run logs. Floating-point tie handling can vary across numerical-library versions. A comparison failure does not mean the program failed to execute.

## Run one seed

```bash
python reproduction/llmrouterbench-main/code/main.py \
  --benchmark performance --seed 42 \
  --input reproduction/llmrouterbench-main/inputs/performance.npz \
  --output-dir reproduction/llmrouterbench-main/results_seed42 \
  --expected-csv reproduction/llmrouterbench-main/expected/paper_seed_metrics.csv
```

Replace `performance` with `performance_cost` to run the cost setting.

## Scope and provenance

The frozen arrays preserve the original model and query axes, outcomes, costs, and official split indices. Absolute machine paths inside the input metadata have been replaced with relative source identifiers; all numeric and categorical NPZ arrays were verified unchanged. `inputs/DATA_MANIFEST.json` records the original local file SHA256 values and the published-package hashes.

This package covers the full-observation Performance and Performance-Cost comparisons. It does not include RouterBench inputs or the paper's cold-start, probe-budget, matrix-completion, and supplementary experiments. For benchmark background, see the [LLMRouterBench project](https://github.com/ynulihao/LLMRouterBench) and its [ACL Anthology paper](https://aclanthology.org/2026.findings-acl.1881/).
