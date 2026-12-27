# Graph construction baselines

This directory contains the three non-CoT2DAG graph construction baselines used by the project.

| Method | Implementation | Main operation |
|---|---|---|
| `LCoT2Tree` | `methods.py:tree` | Extract a reasoning sketch, assign text fragments to sketch steps, then build a tree |
| `Mapping the Minds` | `methods.py:minds` | Cluster paragraph units and classify pairwise semantic relations |
| `CoT2Graph` | `methods.py:cotgraph` | Segment the trace, classify ordered step pairs, prune weak edges, and compress repeated steps |

## Layout

- `methods.py` contains the project adapter and strict output validation.
- `vendor/LCoT2Tree` is the pinned tree baseline source.
- `vendor/LLM-MindMap` is the pinned Mapping the Minds source.
- `vendor/LLM-StructReasoning-EMNLP26` is the pinned CoT2Graph source.
- `sources.json` records the source repositories and commit IDs used for the snapshots.

The source snapshots are included for reproducibility. They do not include model weights, datasets, API keys, or generated results.

## Use from the comparison runner

The existing comparison runner expects a local `vendor/` directory. To use these files in a new run, copy `methods.py` and the `vendor/` directory into the run directory, then provide an `ask(stage, prompt, parser, limit, ...)` callback and call one of:

```python
from methods import methods

graph = methods["LCoT2Tree"](row, ask, embedder)
graph = methods["Mapping the Minds"](row, ask, embedder)
graph = methods["CoT2Graph"](row, ask, embedder)
```

Each function returns a dictionary containing `nodes` and `edges`. `row` must contain `prediction` and, for `CoT2Graph`, `question` and `answer` fields. The callback is responsible for batching model calls, caching responses, and handling retries. This keeps model serving separate from the graph algorithm.

## Dependencies

Install the requirements in `requirements.txt`. The baselines use an instruction-tuned language model for structured outputs. The default prompts and thresholds are inherited from the pinned source implementations and the project comparison adapter.

```bash
python -m pip install -r requirements.txt
```

`LCoT2Tree` and `Mapping the Minds` require the adapter's prompt model. `Mapping the Minds` additionally uses `sentence-transformers` with `all-mpnet-base-v2` for unit embeddings. `CoT2Graph` uses the segmentation and edge prompts in its vendored source tree.

## Attribution

These are third-party research implementations adapted only at the project boundary. See `sources.json` and each vendored README or license file for attribution. The adapter does not claim ownership of the vendored code.
