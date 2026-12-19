# LLMRouterBench 主实验复现

本目录用于复现论文在 LLMRouterBench 两个设置上的完整观测主实验：**Performance** 与 **Performance-Cost**。包含路由代码、两份冻结输入、五个官方随机种子的划分，以及逐种子和汇总期望指标。

输入包含查询特征、基准分数、成本、模型名、查询 ID、数据集名和固定划分索引；不含原始查询文本或编码器权重。运行时不调用在线模型或嵌入服务。

## 安装

两个 NPZ 文件均超过 GitHub 普通文件大小限制，需要 Git LFS：

```bash
git lfs install
git clone https://github.com/zhaochengxiaohao-design/Training-Free-Large-Language-Model-Routing-via-Neighborhood-Retrieval-and-Collaborative-Aggregation.git
cd Training-Free-Large-Language-Model-Routing-via-Neighborhood-Retrieval-and-Collaborative-Aggregation
git lfs pull
python -m venv .venv
source .venv/bin/activate
python -m pip install -r reproduction/llmrouterbench-main/code/requirements.txt
```

建议 Python 3.10 或更高版本。Windows 环境请用 `.venv\Scripts\activate` 激活。

## 运行十个种子任务

```bash
python reproduction/llmrouterbench-main/run_main_experiments.py \
  --output-dir reproduction/llmrouterbench-main/results \
  --workers 1 --threads 4
```

程序会对两种设置各运行五个种子，保存逐种子指标、成本曲线、路由选择、日志和五种子汇总。新运行请使用新的输出目录；只有添加 `--overwrite` 才会覆盖该目录已有结果。

逐种子结果与仓库内参考值按 `1e-4` 容差比较。非零退出码表示至少一个指标与历史参考值有差异，请查看比较 JSON 和运行日志。数值库版本可能改变接近并列时的选择；比较未通过不等于程序没有完成运行。

## 单独运行一个种子

```bash
python reproduction/llmrouterbench-main/code/main.py \
  --benchmark performance --seed 42 \
  --input reproduction/llmrouterbench-main/inputs/performance.npz \
  --output-dir reproduction/llmrouterbench-main/results_seed42 \
  --expected-csv reproduction/llmrouterbench-main/expected/paper_seed_metrics.csv
```

将 `performance` 改为 `performance_cost` 可运行成本设置。

## 数据来源和范围

冻结数组保留原模型顺序、查询顺序、答案分数、费用及官方划分。为了移除原始文件中的本机绝对路径，发布副本只规范化了输入元数据中的来源路径；所有 NPZ 数据数组均逐项核对，内容未改。原文件及发布副本的 SHA256 见 `inputs/DATA_MANIFEST.json`。

本包只覆盖完整观测条件下的 Performance 和 Performance-Cost 主对比，不包含 RouterBench 输入、冷启动、探测预算、矩阵补全及其他补充实验。基准资料见 [LLMRouterBench 项目](https://github.com/ynulihao/LLMRouterBench) 和 [ACL Anthology 论文](https://aclanthology.org/2026.findings-acl.1881/)。
