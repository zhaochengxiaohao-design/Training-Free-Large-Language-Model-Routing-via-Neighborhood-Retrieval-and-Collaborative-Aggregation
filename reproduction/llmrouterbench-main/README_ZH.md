# LLMRouterBench 主实验复现

[仓库首页](../../README.md) · [论文](https://doi.org/10.1016/j.eswa.2026.135279) · [English](README.md)

这里可以复现论文在完整观测条件下的 Performance 和 Performance–Cost 实验。冻结输入包含查询特征、模型分数、费用，以及 `42`、`2024`、`2025`、`3407`、`999` 五个种子的划分。程序使用 NumPy 和 scikit-learn 在本地 CPU 上运行。RouterBench、冷启动和探测实验的设置见论文。

## 安装

准备 Python 3.11+ 和 Git LFS。首次使用时执行：

```bash
git lfs install
git clone https://github.com/zhaochengxiaohao-design/Training-Free-Large-Language-Model-Routing-via-Neighborhood-Retrieval-and-Collaborative-Aggregation.git
cd Training-Free-Large-Language-Model-Routing-via-Neighborhood-Retrieval-and-Collaborative-Aggregation
git lfs pull
python -m venv .venv
source .venv/bin/activate
python -m pip install -r reproduction/llmrouterbench-main/code/requirements.txt
```

已克隆仓库时，从仓库根目录的 `git lfs pull` 开始即可。两份输入合计约 268 MB。Windows PowerShell 可用 `.\.venv\Scripts\Activate.ps1` 激活环境。

## 运行两项主实验

```bash
python reproduction/llmrouterbench-main/run_main_experiments.py
```

程序在两个设置的每个种子上运行六种方法，默认写入 `reproduction/llmrouterbench-main/results/`。再次运行时用 `--output-dir` 指定新的目录。

| 输出文件 | 内容 |
| --- | --- |
| `<设置>_seed<种子>_metrics.csv` | 逐种子指标 |
| `<设置>_seed<种子>_choices.npz` | 逐查询选模结果和划分索引 |
| `<设置>_seed<种子>_curve.csv` | Performance–Cost 各权重的结果 |
| `<设置>_seed<种子>_comparison.json` | 与论文逐种子参考值的比较 |
| `summary/five_seed_summary.csv` | 五种子均值和总体标准差 |
| `run_status.json`、`logs/` | 任务退出码和日志 |

默认按指标原单位使用 `1e-4` 的比较容差。退出码为 `2` 时，可查看比较文件和日志。不同环境的浮点计算可能影响接近并列时的选模，日志可区分已跑完但指标有差异的任务与执行失败的任务。

## 单独运行自适应融合

```bash
python reproduction/llmrouterbench-main/code/main.py \
  --benchmark performance --seed 42 --methods adaptive \
  --input reproduction/llmrouterbench-main/inputs/performance.npz \
  --output-dir results/adaptive_performance_seed42 \
  --expected-csv reproduction/llmrouterbench-main/expected/paper_seed_metrics.csv
```

运行成本设置时，使用 `--benchmark performance_cost`，输入换成本目录下的 `inputs/performance_cost.npz`，并指定新的输出目录。

## 输入与参考指标

| 输入 | 查询数 | 候选模型数 | 融合特征 |
| --- | ---: | ---: | --- |
| [`inputs/performance.npz`](inputs/performance.npz) | 11,467 | 20 | GTE 最后四层末 token 池化，带模板提示 |
| [`inputs/performance_cost.npz`](inputs/performance_cost.npz) | 12,448 | 13 | GTE 最后四层末 token 池化，使用原查询 |

两个输入保留论文的查询与模型顺序、分数、费用和训练／测试索引。Performance 还保留 Avengers 基线所用的末 token 特征。发布文件的来源元数据采用相对标识，原文件、发布文件和各数据数组的 SHA256 见[数据清单](inputs/DATA_MANIFEST.json)。

[`expected/`](expected/) 保存逐种子和汇总参考指标。Performance 使用宏平均准确率，Performance–Cost 分别在对应的权重下计算相对 GPT-5 参照模型的 PerfGain 和 CostSave。
