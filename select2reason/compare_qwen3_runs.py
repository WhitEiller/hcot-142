from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any, Iterator


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def distribution(values: list[float]) -> dict[str, float]:
    return {
        "min": min(values),
        "median": statistics.median(values),
        "mean": statistics.mean(values),
        "max": max(values),
    }


def metrics(path: Path, trained: bool) -> dict[str, float]:
    raw = read_json(path)
    result = {
        "eval_loss": float(raw["eval_loss"]),
        "eval_perplexity": math.exp(float(raw["eval_loss"])),
    }
    if trained:
        result.update(
            train_loss=float(raw["train_loss"]),
            train_runtime_seconds=float(raw["train_runtime"]),
            total_flos=float(raw["total_flos"]),
        )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Select2Reason Qwen3 runs")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--gpu", required=True, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.output_dir
    files = {
        "full_train": root / "full_train.jsonl",
        "eval": root / "shared_eval.jsonl",
        "rollouts": root / "rollouts.jsonl",
        "labeled": root / "difficulty_labeled.jsonl",
        "ranking": root / "ranking.jsonl",
        "selected": root / "selected_top10.jsonl",
    }
    labeled = list(read_jsonl(files["labeled"]))
    selected = list(read_jsonl(files["selected"]))
    full_count = sum(1 for _ in read_jsonl(files["full_train"]))
    eval_count = sum(1 for _ in read_jsonl(files["eval"]))
    results = {
        "base": metrics(root / "eval_base" / "all_results.json", False),
        "top10": metrics(root / "train_top10" / "all_results.json", True),
        "full": metrics(root / "train_full" / "all_results.json", True),
    }
    base_ppl = results["base"]["eval_perplexity"]
    top_ppl = results["top10"]["eval_perplexity"]
    full_ppl = results["full"]["eval_perplexity"]
    difficulties = [float(row["difficulty"]) for row in labeled]
    selected_difficulties = [float(row["select2reason"]["difficulty"]) for row in selected]
    lengths = [float(row["select2reason"]["normalized_trace_length"]) for row in selected]
    rollout_tokens = [
        int(length)
        for row in labeled
        for length in row.get("rollout_token_lengths", [])
    ]
    summary = {
        "scope": "Select2Reason direct-answer Qwen3 comparison",
        "model": args.model,
        "physical_gpu": args.gpu,
        "selection": {
            "difficulty": "1 - correct direct-answer rollouts / 4",
            "joint_rank": "0.25 * difficulty_rank + 0.75 * length_rank",
            "full_samples": full_count,
            "selected_samples": len(selected),
            "selected_fraction": len(selected) / full_count,
            "eval_samples": eval_count,
            "difficulty_all": distribution(difficulties),
            "difficulty_selected": distribution(selected_difficulties),
            "selected_trace_steps": distribution(lengths),
            "rollout_tokens": distribution([float(value) for value in rollout_tokens])
            if rollout_tokens
            else None,
            "rollout_total_tokens": sum(rollout_tokens),
        },
        "results": results,
        "comparison": {
            "top10_perplexity_reduction_vs_base_fraction": 1 - top_ppl / base_ppl,
            "full_perplexity_reduction_vs_base_fraction": 1 - full_ppl / base_ppl,
            "full_perplexity_reduction_vs_top10_fraction": 1 - full_ppl / top_ppl,
            "full_to_top10_runtime_ratio": (
                results["full"]["train_runtime_seconds"]
                / results["top10"]["train_runtime_seconds"]
            ),
            "top10_to_full_flops_ratio": (
                results["top10"]["total_flos"] / results["full"]["total_flos"]
            ),
        },
        "sha256": {name: sha256(path) for name, path in files.items()},
    }
    with (root / "comparison.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    markdown = f"""# Select2Reason Qwen3 full comparison

- Full training pool: {full_count:,}
- Selected Top 10%: {len(selected):,}
- Shared evaluation set: {eval_count:,}
- Difficulty: four direct-answer Qwen3-4B-Base rollouts judged by math_verify
- Rank: 0.25 difficulty rank + 0.75 deduplicated teacher-trace length rank

| Group | Eval loss | Eval perplexity | Train time (s) | FLOPs |
| --- | ---: | ---: | ---: | ---: |
| Untrained base | {results['base']['eval_loss']:.6f} | {base_ppl:.6f} | n/a | n/a |
| Select2Reason Top 10% | {results['top10']['eval_loss']:.6f} | {top_ppl:.6f} | {results['top10']['train_runtime_seconds']:.2f} | {results['top10']['total_flos']:.6g} |
| Full pool | {results['full']['eval_loss']:.6f} | {full_ppl:.6f} | {results['full']['train_runtime_seconds']:.2f} | {results['full']['total_flos']:.6g} |

Top 10% perplexity reduction versus base: {summary['comparison']['top10_perplexity_reduction_vs_base_fraction']:.2%}.

Full-pool perplexity reduction versus base: {summary['comparison']['full_perplexity_reduction_vs_base_fraction']:.2%}.

Full-pool perplexity reduction versus Top 10%: {summary['comparison']['full_perplexity_reduction_vs_top10_fraction']:.2%}.
"""
    (root / "comparison.md").write_text(markdown, encoding="utf-8")
    print(f"Wrote {root / 'comparison.json'} and {root / 'comparison.md'}")


if __name__ == "__main__":
    main()
