# 论文基线复现记录

本目录还包含可直接接入 HCOT 数据流程的数据筛选 baseline：

- [DEITA](deita/) 复现 `complexity × quality` 排序和余弦相似度迭代去重。
- [Superfiltering](superfiltering/) 复现弱模型 IFD 打分和高 IFD 选样。
- [MoRSD](morsd/) 复现正确性过滤、推理多样性筛选和 rationale difficulty 选样。

## 图构建基线

`graph_methods/` contains the pinned source snapshots and project adapters for `LCoT2Tree`, `Mapping the Minds`, and `CoT2Graph`. The adapter returns comparable `nodes` and `edges` records for the graph-size experiments. It does not include model weights, datasets, or credentials.

在本目录运行 `python check_results.py`，只用 Python 标准库即可从逐题记录复算两组实验的汇总值。检查结果一致性不代表论文方法已经验证。

## [MI-Distillation](https://arxiv.org/abs/2608.29623)

[训练与推理代码](mi-distillation/) · [逐题判分](mi-distillation/results/by_question.csv) · [完整指标](mi-distillation/results/summary.json)

| MATH-500 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 | 平均 pass@1 |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 31.0% | 31.2% | 30.6% | 31.8% | 31.15% |
| 随机选样 | 28.2% | 29.6% | 29.2% | 28.4% | 28.85% |
| SeqLSS | 29.6% | 29.2% | 27.4% | 28.4% | 28.65% |

在 MATH 训练集中抽取 48 道难度 1–2 的题，使用 DeepSeek-R1-Distill-Qwen-1.5B 和 Qwen2.5-Math-1.5B-Instruct 做六档插值。288 条候选中 84 条合格，覆盖 35 题。生成上限为 512 个新词元，纯推理教师的 48 条均被截断。两组各用 35 条样本全参数微调 3 轮。相较原论文的 32B 教师、3B 学生和 7,500 道训练题，规模明显缩小。

每组用种子 42–45 评测完整 500 题，温度 0.6，top-p 0.95，最多生成 8192 个新词元。按题配对重采样 10,000 次，SeqLSS 相对随机选样的差值为 −0.20 个百分点，95% 区间为 [−2.25, 1.85]。该设置下未观察到稳定提升。

### 复跑

在 Linux、Python 3.12 和 CUDA 环境运行。原机使用 PyTorch 2.12.1+cu130 和 Transformers 5.18.0。先安装适合显卡的 PyTorch，以下命令从本目录执行。数据来自 SevenAIGmbH/MATH-lighteval 和 HuggingFaceH4/MATH-500。模型清单随代码提供，权重由脚本从 ModelScope 获取。

```bash
cd mi-distillation
python -m pip install -r requirements-mini.txt
git clone https://github.com/yslanprime/MI-Distillation.git official
git -C official checkout 0bc95cf87108c974f62f461cd5a1252b8bef1132
curl -fL https://huggingface.co/datasets/SevenAIGmbH/MATH-lighteval/resolve/0530c78699ea5e8eb5530600900e1f328b48acad/data/train-00000-of-00001.parquet -o train.parquet
curl -fL https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl -o test.jsonl
bash run.sh
python audit.py rerun
```

原始基线第 1 轮曾单独运行，剩余 3 轮合批。重新运行默认一次生成 4 轮，批量与硬件差异可能影响采样。完整生成文本、模型和原始训练集未上传。运行后可用 `python verify.py rerun` 检查新生成的完整记录。

## [ReCEval](https://aclanthology.org/2023.emnlp-main.622/)

[历史实验脚本](receval/modern_receval.py) · [逐链结果](receval/scores.json) · [作者代码](https://github.com/archiki/ReCEval/tree/bc023421f4f8c748111643c1772693cd33686032)

使用 EntailmentBank v2 Task 2 全部 340 条测试记录。历史配置中的 500 是读取上限。NLI 采用 DeBERTa-v3-base-mnli-fever-anli，语言模型采用 Qwen2.5-0.5B 基座。以原链标记为 1、扰动链为 0 计算 Somers’ D。

| 脚本字段 | 历史值 | 实际含义 |
|---|---:|---|
| intra | −0.0024 | 前提及最多 8 条历史结论对当前结论的蕴含概率 |
| inter | 0.3398 | 拼接上下文与历史结论后的蕴含概率 |
| info | −0.5206 | 有无历史时当前结论平均对数概率之差 |

**仅供诊断。** 规则解析器按 `[INFER]` 切分，会把相邻步骤的前提和结论错配。扰动时还会重建整条链。inter 未实现论文要求的逐对最大矛盾概率取补，info 没有对最终答案计算条件信息增益，也没有训练 PVI 模型。历史代码保留这些行为以便核对既有记录，不能把这些数值当作论文的复现成绩。

在独立环境安装 PyTorch、Transformers、NumPy、SciPy 和 SentencePiece。以下命令从本目录执行，使用 [EntailmentBank 镜像](https://huggingface.co/datasets/sxiong/entailmentbank)（Dalvi 等，CC BY 4.0）。

```bash
cd receval
curl -fL https://huggingface.co/datasets/sxiong/entailmentbank/resolve/8c6c148f7a21c21ff037a42d9a22446c9d42debc/task2/test.jsonl -o task2_test.jsonl
python modern_receval.py --limit 340 --lm Qwen/Qwen2.5-0.5B --output rerun.json
```
