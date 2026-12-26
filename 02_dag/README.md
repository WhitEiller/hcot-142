# 2. CoT2DAG

## 紧凑构图（可选）

V5 使用 `python -B 02_dag/budget_dag.py ../HCOT-Data/Math-CoT-20k ../HCOT-Data/Math-CoT-20k/03_dag_budget_v5`。以 V4 为输入，保持 Easy 原样。默认通过 `--middle 3 --hard 4` 指定全量每组的平均节点预算。程序在各组内按候选合并代价分配预算，受限时保留可行的节点数量。预算仅描述节点数量，不代表独立测得的压缩性能或推理质量。

构图按相邻位置合并连续计算、共享前提、并行输入或辅助说明。不得合并独立答案端点，保护带 Check 标记的节点和已标注的替代关系。每个原多步证明至少保留两个节点。输出校验映射后的路径集合、证明闭包和文本覆盖。附属文本进入同一节点可能改变后续打分。使用 `counts.csv` 对齐基线时应单独统计共同样本。

V4 使用 `python -B 02_dag/compact_dag.py ../HCOT-Data/Math-CoT-20k ../HCOT-Data/Math-CoT-20k/03_dag_functional_v4 --mode refined --allow-single`。Easy 直接复用 V3 压缩优先规则。Middle 和 Hard 在此基础上合并连续运算和共同公式的专用输入，并把仅解释一个父节点且没有后继的相邻 Explain 片段附回该节点。合并后的组最多含 7 个原节点，文本最多 1800 字符。明确标为 OR、UNKNOWN 的联合前提不折叠。自动判定依赖公式符号和文本线索，需结合语义抽查。

附属解释保留在文本和 `attached_explanations` 来源映射中。比较证明时只校验去掉这些附注的原有证明节点。V4 保留 V3 已有的无推理边样本，若需按边评分应单独报告可评价覆盖率。

V3 参考 Graph-Based Chain-of-Thought Pruning 的 Insert/Merge 构图思路。此处用原图、步骤标签和文本规则判定，不调用新模型，也不剪枝。先合并可确认的专用联合前提，再按原顺序合并同一目标的连续推导。多前提结论与父组分开，保护检查步骤、分支和外部复用点。每组最多 5 个原节点，合并文本上限 1200 字符。原始操作记录在 `construction.original_actions`。

在项目根目录运行以下命令。第一条优先压缩，第二条保留每个原多步证明的至少一条推理边。单节点图不适合直接做父子边消融。

```powershell
python -B 02_dag/compact_dag.py ../HCOT-Data/Math-CoT-20k ../HCOT-Data/Math-CoT-20k/03_dag_functional_v3_min --mode functional --allow-single
python -B 02_dag/compact_dag.py ../HCOT-Data/Math-CoT-20k ../HCOT-Data/Math-CoT-20k/03_dag_functional_v3 --mode functional
```


联合依赖版使用 `python 02_dag/compact_dag.py ../HCOT-Data/Math-CoT-20k ../HCOT-Data/Math-CoT-20k/03_dag_joint_v2 --mode joint`。该模式独立于下方的串联合并。在原图上识别共同服务同一结论的前提组。父节点需连续、上游相同、仅供同一结论使用，且均非独立答案支撑点或受保护步骤。合并后保留结论和来源编号，去除重复边。替代与不确定关系保留各个父节点。

原图没有显式 AND/OR 标签。可用 `--annotations labels.json` 提供按原图子节点标注的关系，例如 `{"mathcot-13-easy":{"v3":"AND"}}`。允许 AND、OR、UNKNOWN，未标注处依赖词语和数值运算线索推断，可能误判。OR 只用于保护分支，原有证明生成器仍按祖先闭包处理。统计中的 tasks 为去重前的逻辑请求估算，按 2 × 推理节点数 + 推理边数 + 1 计算，不能代表 GPU 耗时。

在仓库根目录运行 `python 02_dag/compact_dag.py ../HCOT-Data/Math-CoT-20k ../HCOT-Data/Math-CoT-20k/03_dag_compact_v1`。输入为原始改写记录和两组已构建的图。输出目录单独存放两份 JSONL、逐题计数与统计摘要。

仅合并相邻且前者只有一个推理子节点、后者只有一个推理父节点的串联步骤。原答案支撑点不能继续向后合并，检查标签及关键词标记的独立步骤保留。每组最多 3 个原图节点，合并后不超过 600 字符。每个新节点保留原节点编号和片段来源。展开后校验文本、问答路径与候选证明。新图的节点编号已变化，旧节点评分不能直接复用。

与基线比较时，将 `counts.csv` 用 gzip 压缩为 `compact_counts.csv.gz`，在包含原实验 `report.py`、`paths.jsonl.gz` 和 `results.db` 的目录中运行 `python compact_report.py`。脚本校验原始路径哈希并生成共同样本统计 `compact_matched.csv`。

这个目录保留两段核心流程：

1. 将带有 Long-CoT 的 JSONL 数据切分并构造成问题到答案的推理 DAG。
2. 将构造出的 DAG 渲染为独立的 SVG/HTML 可视化页面。

## 文件说明

- `split_thought.py`：从 `prediction` 的 `<think>...</think>` 或纯文本推理中切分片段，生成 `process1.json`。
- `build_dag.py`：调用 OpenAI 兼容接口，完成语义合并、直接依赖识别、答案支撑节点识别和候选证明选择，生成 `dag.json`。
- `visualize_dag.py`：读取 `dag.json`，计算拓扑布局并生成 `dag.html`。
- `openai_client.py`：OpenAI 兼容客户端配置。
- `requirements.txt`：运行所需 Python 依赖。

## 输入格式

每行一个 JSON 对象，至少包含：

```json
{
  "tag": "sample-001",
  "question": "Given x + y = 10 and x - y = 2, find x.",
  "prediction": "<think>...reasoning...</think>\nx = 6.",
  "answer": "x = 6."
}
```

## 运行完整流程

在仓库根目录打开 PowerShell，将 `candidates.jsonl` 换成整理后的候选路径文件。

```powershell
python -m pip install -r 02_dag_conversion/requirements.txt

New-Item -ItemType Directory -Force -Path dag-output | Out-Null
python 02_dag_conversion/split_thought.py candidates.jsonl dag-output
python 02_dag_conversion/build_dag.py dag-output
python 02_dag_conversion/visualize_dag.py dag-output/dag.json dag-output/dag.html
```

输出文件：

```text
dag-output/process1.json  # 切分后的 CoT，JSONL
dag-output/dag.json       # 含 reasoning_dag 的 JSONL
dag-output/dag.html       # 第一条 DAG 的可视化
```

## LLM 配置

`openai_client.py` 使用 OpenAI 兼容接口。可以通过环境变量覆盖默认配置：

```powershell
$env:OPENAI_BASE_URL = "http://localhost:11434/v1"
$env:OPENAI_API_KEY = "ollama"
$env:OPENAI_MODEL = "qwen3.8:latest"
```

如果只需要查看已有 `dag.json`，可直接运行可视化步骤，不需要调用模型：

```powershell
python 02_dag_conversion/visualize_dag.py dag-output/dag.json dag-output/dag.html
```
