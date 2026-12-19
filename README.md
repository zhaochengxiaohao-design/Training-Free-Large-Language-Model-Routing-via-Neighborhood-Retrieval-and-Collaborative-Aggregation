# Training-Free Large Language Model Routing via Neighborhood Retrieval and Collaborative Aggregation

Zhaocheng Liu, Yunfei Yin, Jiaxu Meng, Zeyu Wang, Zepeng Zeng, and Yuhan Zhang

*Expert Systems with Applications*, 337, 135279 (2027)

[Paper](https://doi.org/10.1016/j.eswa.2026.135279) · [Reproduction guide](reproduction/llmrouterbench-main/README.md) · [Full results](docs/paper-results.md) · [Use the router](docs/using-the-router.md) · [中文复现指南](reproduction/llmrouterbench-main/README_ZH.md)

This repository implements a training-free router that uses past model outcomes to choose an LLM for each query. It combines scores from similar queries with estimates from correlated models. The amount of evidence in the retrieved neighborhood controls how much weight each estimate gets. A separate cost estimate supports routing at a chosen accuracy–cost trade-off.

<p align="center">
  <img src="docs/paper-figure-1.png" alt="Routing pipeline with query retrieval, collaborative aggregation, adaptive fusion, and model selection" width="900">
</p>

## Quick start

Reproduce both LLMRouterBench settings from the bundled frozen inputs. Use Python 3.11+ and Git LFS. The two input files total about 268 MB. Run the following from the repository root:

```bash
git lfs pull
python -m pip install -r reproduction/llmrouterbench-main/code/requirements.txt
python reproduction/llmrouterbench-main/run_main_experiments.py
```

The runner evaluates Performance and Performance–Cost across five seeds and saves metrics, route choices, curves, and logs under `reproduction/llmrouterbench-main/results/`. The [reproduction guide](reproduction/llmrouterbench-main/README.md) covers setup, a single-seed run, and how to interpret metric comparisons. For custom embeddings and outcomes, see the [standalone router guide](docs/using-the-router.md).

## Paper results

Adaptive fusion under full observation. Values are means ± population standard deviations over five seeds.

| Setting | AvgAcc (%) | PerfGain (%) | CostSave (%) |
| --- | ---: | ---: | ---: |
| LLMRouterBench Performance | 73.08 ± 0.53 | — | — |
| LLMRouterBench Performance–Cost | — | +5.56 ± 1.02 | +49.38 ± 4.76 |
| RouterBench | 75.89 ± 1.77 | +0.46 ± 0.57 | 24.85 ± 4.31 |

The two Performance–Cost metrics describe separate operating points against the GPT-5 anchor. RouterBench CostSave averages the four feasible seeds. The [full results](docs/paper-results.md) include baseline comparisons and aggregation details.

## Citation

```bibtex
@article{liu2027trainingfree,
  title   = {Training-free large language model routing via neighborhood retrieval and collaborative aggregation},
  author  = {Liu, Zhaocheng and Yin, Yunfei and Meng, Jiaxu and Wang, Zeyu and Zeng, Zepeng and Zhang, Yuhan},
  journal = {Expert Systems with Applications},
  volume  = {337},
  pages   = {135279},
  year    = {2027},
  doi     = {10.1016/j.eswa.2026.135279}
}
```

The main reproduction package uses data from [LLMRouterBench](https://github.com/ynulihao/LLMRouterBench). See its [benchmark paper](https://aclanthology.org/2026.findings-acl.1881/) for the dataset and evaluation protocol.
