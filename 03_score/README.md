# DAG 步骤必要性与可学习度

## 一次计算必要性与 RSR 可学习度

在仓库根目录运行，使用下文相同的 PyTorch 和 Transformers 环境。

```powershell
python 03_score/compute_dag_learnability.py dag-output/dag.json dag-output/scored.jsonl --model Qwen/Qwen2.5-0.5B
```

也可把输入改成 `dag-output/necessity.jsonl`，复用同一学生模型和同一 `--scope` 的必要性结果。仅复用图和文本未变的记录。模型标识、评价范围或节点 ID 不匹配时会记录错误。要更换模型或重新计算权重，请使用原始 DAG。输出保留原图及 `necessity`，新增 `learnability`。超长或无有效推理的记录返回 `L: null` 和错误信息，汇总时排除。

### DAG 局部可学习度

依据 [Rank-Surprisal Ratio 第 3.4 节式 (7)](https://arxiv.org/pdf/2601.14249#page=6) 和 [官方 rsr_cal.py](https://github.com/UmeanNever/RankSurprisalRatio/blob/59a7c4cdbbb7c26b93f91472da5d79498e29b5c0/rsr_cal.py) 改编，附 [MIT 许可证](RankSurprisalRatio-LICENSE.txt)。这里用节点级 RSR 替代论文草稿 §4.3.3 的高斯难度函数，保留直接父节点条件和必要性加权。

1. 对每个步骤，按原始顺序拼接问题和该节点的直接父步骤。没有父步骤时只使用问题。排除答案节点、独立分支和非直接祖先，沿用必要性评分的答案清理规则。模型只对当前步骤的 token 计分，每个 token 都能看到当前步骤中此前的真实 token。
2. 每个目标 token 的排名为 1 加上严格高于目标 logit 的词表项数，默认截断到 100，可用 `--rank-clip` 调整。惊奇度取负自然对数概率。沿用原论文的求和方式，`RSR_i = sum(clipped_rank) / max(sum(surprisal), 1e-12)`。原始 RSR 越小，预期越适合学生学习。
3. 为匹配综合分的正向加权，本项目定义 `L_i = 1 / (1 + RSR_i)`，以 `L = sum(N_i * L_i) / sum(N_i)` 聚合。映射与加权均为 DAG 适配方案。纯答案节点清理后无 token 时排除；若剩余节点必要性全为零，改用等权均值，并记录 `uniform_zero_weight`。

路径分数在 `learnability.L`。例如在 `learnability.nodes.v3` 可查看实际使用的 `parent_ids`、`tokens`、`avg_rank_clip`、`avg_surprisal`、`rsr`、`L_i` 与 `N_i`。同题比较时固定学生模型、范围和排名上限。

## 单独计算步骤必要性

[compute_dag_necessity.py](compute_dag_necessity.py) 对应 [论文方法 §4.3.2](../paper.md)。每条输入代表一条候选解答，例如同一题的 Easy 和 Hard 各占一行。程序只做学生模型前向计算，保留原图和原始字段，另写一份 JSONL。

## 运行

在仓库根目录使用已安装 PyTorch 的环境。以下示例用 Qwen2.5-0.5B Base，也可将 `--model` 换成本地学生模型目录。输入为 [build_dag.py](../02_dag/build_dag.py) 输出的 JSONL，文件扩展名可以是 `.json`。输出路径须为新文件。

```powershell
python -m pip install "transformers>=4.51,<5"
python 03_score/compute_dag_necessity.py dag-output/dag.json dag-output/necessity.jsonl --model Qwen/Qwen2.5-0.5B
```

- 默认 `--scope all` 使用全部 step 节点，包括独立推导、验证和探索。加 `--scope selected` 只评价 `selected_proof.node_ids` 中的证明子图，要求包含所有前置节点。同一次路径比较应保持范围、模型和提示格式一致。
- 默认优先使用 CUDA，可指定 `--device cpu` 或 `--device cuda:0`。默认使用模型上下文上限，`--max-length` 可进一步限制总 token 数。超长记录保留 `N: null` 和 `error`，避免两组条件因分别截断而看到不同的题目或推理片段。汇总时排除这些记录。
- 每条图最多需要一次完整前向和每个推理节点各一次删除前向。原图、题目与答案节点始终保留。

## 从 PIR 到结构化删除

依据 Xiao 等人的 [LIMOPro §2.2，式 (1)–(3)](https://arxiv.org/pdf/2505.19187#page=4)，改编自 GAIR-NLP/LIMOPro 的 [calculate_cie.py](https://github.com/GAIR-NLP/LIMOPro/blob/7f18718bdeb2ae99bca7dd7f3a72095bfe3ee394/CIE/calculate_cie.py) 和 [cie.py](https://github.com/GAIR-NLP/LIMOPro/blob/7f18718bdeb2ae99bca7dd7f3a72095bfe3ee394/CIE/cie.py)。附 [Apache-2.0 许可证](LIMOPro-LICENSE.txt)。

1. 上游按文本组删除，保存删除前后的答案困惑度及比值。这里按节点 ID 删除，沿 `direct_dependency` 递归移除全部后继。若 v1 和 v2 共同支持 v3，v3 支持 v4，删除 v1 会移除 v1、v3、v4，保留 v2 和无关分支。分数反映整组依赖的影响，不能解释为 v1 单独的因果效应。
2. 按 `order` 排序，用 `Problem`、`Reasoning`、`Answer` 三段拼接。标准答案依次取首个非空的 `gold_answer`、`answer`、`gold`、答案节点文本。按文本规则去掉独立答案行和与标准答案匹配的常见 Final、Answer、答案、boxed 结尾。保留中间演算，不做数学等价判断。单纯复述答案的叶节点贡献为零，仍参与平均。
3. 固定答案 token 序列，只计算其平均负对数似然（NLL）。即使答案也出现在题目中，计分位置始终是末尾追加的答案。直接取 NLL 差，等价于论文的对数困惑度比。
4. §4.3.2 未指定指数归一化的具体形式，这里取 `N_i = 1 - exp(-max(delta, 0))`。路径分数取所有被评节点的算术平均。

## 输出

| 字段 | 含义 |
| --- | --- |
| `necessity.N` | 路径必要性，越大表示删除节点及依赖后继时，学生模型对正确答案的置信度平均下降越明显 |
| `necessity.nodes.v1.removed_ids` | 针对 v1 的实际删除集合，按原顺序排列 |
| `necessity.nodes.v1.delta` | `nll_without - nll_full`。正数表示该结构有帮助，负数表示删除后正确答案更容易预测 |
| `necessity.nodes.v1.N_i` | 正向贡献归一化后的节点分数，供后续局部可学习性加权 |
| `necessity.cleaned_ids` | 评分前清理过的节点，便于抽查答案重复 |
| `necessity.answer_tokens` | 参与对照的标准答案 token 数 |
