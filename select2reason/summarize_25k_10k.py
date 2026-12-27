from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterator


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def distribution(values: list[float]) -> dict[str, float]:
    return {
        "min": min(values),
        "median": statistics.median(values),
        "mean": statistics.mean(values),
        "max": max(values),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def result_metrics(path: Path, trained: bool) -> dict[str, float] | None:
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    output = {
        "eval_loss": float(raw["eval_loss"]),
        "eval_perplexity": math.exp(float(raw["eval_loss"])),
    }
    if trained:
        output.update(
            train_loss=float(raw["train_loss"]),
            train_runtime_seconds=float(raw["train_runtime"]),
            total_flos=float(raw["total_flos"]),
        )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--gpu", required=True, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.output_dir
    files = {
        "pool": root / "pool_25k.jsonl",
        "eval": root / "shared_eval.jsonl",
        "rollouts": root / "rollouts.jsonl",
        "labeled": root / "difficulty_labeled.jsonl",
        "ranking": root / "ranking.jsonl",
        "selected": root / "selected_10k.jsonl",
    }
    for path in files.values():
        if not path.exists():
            raise FileNotFoundError(path)

    labeled = list(read_jsonl(files["labeled"]))
    selected = list(read_jsonl(files["selected"]))
    difficulties = [float(row["difficulty"]) for row in labeled]
    selected_difficulties = [
        float(row["select2reason"]["difficulty"]) for row in selected
    ]
    selected_lengths = [
        float(row["select2reason"]["normalized_trace_length"]) for row in selected
    ]
    rollout_tokens = [
        int(length)
        for row in labeled
        for length in row.get("rollout_token_lengths", [])
    ]
    difficulty_counts = Counter(f"{value:.2f}" for value in difficulties)
    base = result_metrics(root / "eval_base" / "all_results.json", False)
    trained = result_metrics(root / "train_10k" / "all_results.json", True)
    comparison = None
    if base is not None and trained is not None:
        comparison = {
            "perplexity_reduction_vs_base_fraction": 1
            - trained["eval_perplexity"] / base["eval_perplexity"],
            "eval_loss_reduction_vs_base": base["eval_loss"] - trained["eval_loss"],
        }

    summary = {
        "scope": "OpenR1-Math-220k random 25k Select2Reason to 10k",
        "model": args.model,
        "physical_gpu": args.gpu,
        "sampling": {"pool_size": len(labeled), "seed": 3407, "max_tokens": 4096},
        "selection": {
            "selected_size": len(selected),
            "selected_fraction": len(selected) / len(labeled),
            "rollouts_per_problem": 4,
            "difficulty": "1 - correct rollouts / 4",
            "joint_rank": "0.25 * difficulty_rank + 0.75 * length_rank",
            "difficulty_counts": dict(sorted(difficulty_counts.items())),
            "difficulty_all": distribution(difficulties),
            "difficulty_selected": distribution(selected_difficulties),
            "selected_trace_steps": distribution(selected_lengths),
            "rollout_tokens": distribution([float(value) for value in rollout_tokens]),
            "rollout_total_tokens": sum(rollout_tokens),
        },
        "results": {"base": base, "selected_10k": trained},
        "comparison": comparison,
        "sha256": {name: sha256(path) for name, path in files.items()},
    }
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    result_rows = "尚未执行 Base/10k teacher-forced 验证。"
    if base is not None and trained is not None:
        result_rows = (
            "| Base | {0:.6f} | {1:.6f} |\n"
            "| Select2Reason 10k | {2:.6f} | {3:.6f} |"
        ).format(
            base["eval_loss"],
            base["eval_perplexity"],
            trained["eval_loss"],
            trained["eval_perplexity"],
        )
    markdown = f"""# OpenR1 25k → Select2Reason 10k

- 随机候选池：{len(labeled):,}，seed 3407
- 每题 rollout：4
- 已选训练集：{len(selected):,}（{len(selected) / len(labeled):.2%}）
- 打分：0.25 × 难度排名 + 0.75 × 教师推理长度排名
- 难度分布：{dict(sorted(difficulty_counts.items()))}

| 模型 | Eval loss | Eval perplexity |
| --- | ---: | ---: |
{result_rows}
"""
    (root / "summary.md").write_text(markdown, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
