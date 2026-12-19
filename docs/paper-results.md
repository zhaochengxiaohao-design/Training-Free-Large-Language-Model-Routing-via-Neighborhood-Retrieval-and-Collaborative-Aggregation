# Paper results

[Repository home](../README.md) · [Paper](https://doi.org/10.1016/j.eswa.2026.135279) · [Run the LLMRouterBench experiments](../reproduction/llmrouterbench-main/README.md)

These tables record the paper's full-observation experiments. Reproduced results are means and population standard deviations over five seeds. Published rows retain the values and operating points reported by LLMRouterBench. The release bundles the frozen inputs for LLMRouterBench Performance and Performance–Cost. The RouterBench table is provided for reference.

## LLMRouterBench · Performance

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

## LLMRouterBench · Performance–Cost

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

## RouterBench

| Method | AvgAcc (%) | PerfGain (%) | CostSave (%) on feasible seeds | Feasible seeds | Conservative CostSave (%), infeasible = 0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Avengers-Pro | 75.52 ± 1.65 | −0.03 ± 0.23 | 26.63 ± 4.06 | 3/5 | 15.98 ± 13.42 |
| ProxRouter | 74.00 ± 0.97 | −2.03 ± 1.08 | 21.76 | 1/5 | 4.35 ± 8.70 |
| Confidence fusion | **76.17 ± 1.59** | **+0.83 ± 0.14** | 24.58 ± 4.93 | **5/5** | **24.58 ± 4.93** |
| **Fusion router** | 75.89 ± 1.77 | +0.46 ± 0.57 | 24.85 ± 4.31 | 4/5 | 19.88 ± 10.66 |

RouterBench uses five seeds, native 384-dimensional embeddings, and task-family macro averaging. The ProxRouter conditional CostSave is based on its single feasible seed. The conservative CostSave uses all five seeds and assigns zero to infeasible seeds.
