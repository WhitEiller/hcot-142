# 2. CoT2DAG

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
