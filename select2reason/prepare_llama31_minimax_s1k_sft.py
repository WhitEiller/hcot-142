#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq


def load_jsonl(path, prefix, subject_filter=None):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            item = json.loads(line)
            if subject_filter is not None and str(item.get("subject", "")) != subject_filter:
                continue
            problem = str(item.get("problem", "")).strip()
            solution = str(item.get("solution", "")).strip()
            if problem and solution:
                rows.append({
                    "id": f"{prefix}-{item.get('unique_id', index)}",
                    "problem": problem,
                    "solution": solution,
                    "answer": str(item.get("answer", "")),
                    "source": prefix,
                })
    return rows


def load_s1k(path):
    rows = []
    for index, item in enumerate(pq.read_table(path).to_pylist()):
        problem = str(item.get("question", "")).strip()
        solution = str(item.get("solution", "")).strip()
        if problem and solution:
            rows.append({
                "id": f"s1k-{index:04d}",
                "problem": problem,
                "solution": solution,
                "answer": "",
                "source": "s1K",
            })
    return rows


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            output = dict(row)
            output["conversations"] = [
                {"from": "human", "value": row["problem"]},
                {"from": "gpt", "value": row["solution"]},
            ]
            handle.write(json.dumps(output, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--competition", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--s1k", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--eval-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    competition = load_jsonl(args.competition, "MiniMax-M3-AIME-AMC")
    benchmark = load_jsonl(args.benchmark, "MiniMax-M3-MATH500", "MATH-500")
    s1k = load_s1k(args.s1k)
    rows = competition + benchmark + s1k
    random.Random(args.seed).shuffle(rows)
    eval_size = max(1, round(len(rows) * args.eval_ratio))
    eval_rows, train_rows = rows[:eval_size], rows[eval_size:]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "train.jsonl", train_rows)
    write_jsonl(args.output_dir / "eval.jsonl", eval_rows)
    summary = {
        "records_total": len(rows),
        "records_train": len(train_rows),
        "records_eval": len(eval_rows),
        "source_counts": {
            "MiniMax-M3-AIME-AMC": len(competition),
            "MiniMax-M3-MATH500": len(benchmark),
            "s1K": len(s1k),
        },
        "seed": args.seed,
        "eval_ratio": args.eval_ratio,
        "format": "sharegpt conversations",
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "dataset_info.json").write_text(json.dumps({
        "llama31_minimax_s1k_train": {
            "file_name": "train.jsonl", "formatting": "sharegpt",
            "messages": "conversations"
        },
        "llama31_minimax_s1k_eval": {
            "file_name": "eval.jsonl", "formatting": "sharegpt",
            "messages": "conversations"
        }
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
