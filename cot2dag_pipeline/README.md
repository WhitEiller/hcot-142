# CoT to DAG Pipeline

这个目录保留两段核心流程：

1. 将带有 Long-CoT 的 JSONL 数据切分并构造成问题到答案的推理 DAG。
2. 将构造出的 DAG 渲染为独立的 SVG/HTML 可视化页面。

## 文件说明

- `split_thought.py`：从 `prediction` 的 `<think>...</think>` 中切分推理片段，生成 `process1.json`。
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

在本目录的上一级目录执行：

```powershell
pip install -r cot2dag_pipeline/requirements.txt

python cot2dag_pipeline/split_thought.py <input.jsonl> <output_dir>
python cot2dag_pipeline/build_dag.py <output_dir>
python cot2dag_pipeline/visualize_dag.py <output_dir>/dag.json <output_dir>/dag.html
```

输出文件：

```text
<output_dir>/process1.json  # 切分后的 CoT
<output_dir>/dag.json       # 推理 DAG
<output_dir>/dag.html       # DAG 可视化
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
python cot2dag_pipeline/visualize_dag.py <existing_dag.json> <dag.html>
```
