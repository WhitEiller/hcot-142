# hcot-142

按论文方法组织 Long-CoT 数据筛选实验。先生成不同复杂度的候选推理，再构建推理依赖图，最后由目标学生模型对候选路径评分。[论文方法](paper.md)

## 1. 生成候选推理

对应论文 §4.1。教师模型根据原题、完整参考推理、标准答案和档位提示词生成候选解答。

| 数据集 | 入口 | 生成档位 |
| --- | --- | --- |
| OpenR1-SFT-Math-20k | [batch-hard-after-pairs.py](01_path/openr1-math-rewrite/batch-hard-after-pairs.py) | 默认生成 Easy、Middle，加入 `--hard-after-pairs` 后补齐 Hard |
| Math-CoT-20k | [batch-easy-hard.py](01_path/math-cot-rewrite/batch-easy-hard.py) | Easy、Hard，依次运行 `--phase short` 和 `--phase long` |

脚本读取同目录的 `prompts.json`，调用本机的 OpenAI 兼容接口 `http://127.0.0.1:8000`，校验回答格式和最终答案。结果按题目和档位写入 SQLite，完成后在运行目录的 `dataset/` 下导出 JSONL。每题记录包含 `row_id`、`question`、`gold_answer` 和按档位索引的 `rewrites`。

OpenR1 从脚本同目录读取 `OpenR1-SFT-Math-20k-train.jsonl`。Math-CoT 从脚本所在目录的上一级读取 `datasets/jasonrqh/Math-CoT-20k/Math-CoT-20k.parquet`，并使用随代码提供的 token 长度索引。自动接续脚本使用 AutoDL 上的运行目录和模型配置。[AutoDL 接续脚本](01_path/math-cot-rewrite/run-math-cot-after-openr1.sh)

## 2. DAG 转换

对应论文 §4.2。CoT2DAG 先切分推理文本，再合并语义连续的片段、识别直接依赖并连接问题和答案节点。

将生成结果按档位展开为每条候选路径一行。对通过自动检查的档位，用题目 ID 和档位组成唯一的 `tag`，保留 `question`，将 `gold_answer` 写入 `answer`，再把 `rewrites[档位].response.steps` 中的 `text` 按顺序用空行拼接为 `prediction`。转换脚本输出 `process1.json` 和带 `reasoning_dag` 的 `dag.json`，两者均为 JSONL。[输入样例与运行命令](02_dag/README.md)

## 3. 评分

对应论文 §4.3–4.4。论文对每个候选 DAG 计算目标学生模型的连贯性 `C`、必要性 `N` 和局部可学习性 `L`，再按综合分为每题选择一条路径。

| 当前脚本 | 输入与用途 |
| --- | --- |
| [compute_dag_necessity.py](03_score/compute_dag_necessity.py) | 读取 `dag.json`，计算 §4.3.2 的节点必要性 `N_i` 和路径必要性 `N` |
| [compute_dag_learnability.py](03_score/compute_dag_learnability.py) | 读取原图或已有必要性结果，计算直接父节点条件下的 RSR 和必要性加权可学习度 `L` |
| [compute_step_ifd.py](03_score/compute_step_ifd.py) | 读取 PRM800K JSONL 的 `question` 和 `label.steps`，计算线性推理步骤的 IFD 指标 |
| [compute_superfilter_ifd_gpt2.py](03_score/compute_superfilter_ifd_gpt2.py) | 读取包含 `instruction`、`input`、`output` 的 JSON 对象数组，用 GPT-2 计算整条回答的 IFD 基线 |

步骤必要性和基于 RSR 的局部可学习度已接入 DAG。[运行方法、输出字段和公式](03_score/README.md) 提供了使用示例。连贯性和综合排序尚未接入。

## 4. 数据选择基线

[`baseline_runs/`](baseline_runs/) 收录 MI-Distillation、ReCEval、DEITA、Superfiltering 和 MoRSD 的复现实验入口。DEITA 和 Superfiltering 可直接筛选已有候选数据，MoRSD 额外按教师正确性、推理多样性和学生模型的 rationale difficulty 选择蒸馏样本。
