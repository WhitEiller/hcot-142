#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path

from math_verify import LatexExtractionConfig, parse, verify


def verified(row):
    source = row.get("source", "")
    if source not in {"MiniMax-M3-AIME-AMC", "MiniMax-M3-MATH500"}:
        return True
    answer = str(row.get("answer", "")).strip()
    solution = str(row.get("solution", "")).strip()
    if not answer or not solution:
        return False
    try:
        gold = parse(f"$\\boxed{{{answer}}}$", extraction_config=[LatexExtractionConfig()])
        prediction = parse(solution, extraction_config=[LatexExtractionConfig()])
        return bool(gold and prediction and verify(gold, prediction))
    except Exception:
        return False


def read_rows(path):
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--competition-repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    original_train = read_rows(args.input_dir / "train.jsonl")
    original_eval = read_rows(args.input_dir / "eval.jsonl")
    kept, removed = [], []
    for row in original_train:
        if verified(row):
            kept.append(row)
        else:
            removed.append(row)

    weighted = []
    source_counts = {}
    for row in kept:
        source = row.get("source", "unknown")
        source_counts[source] = source_counts.get(source, 0) + 1
        repeats = args.competition_repeats if source == "MiniMax-M3-AIME-AMC" else 1
        weighted.extend([row] * repeats)
    random.Random(args.seed).shuffle(weighted)
    write_rows(args.output_dir / "train.jsonl", weighted)
    write_rows(args.output_dir / "eval.jsonl", original_eval)

    summary = {
        "original_train": len(original_train),
        "clean_train_unique": len(kept),
        "removed_invalid_train": len(removed),
        "weighted_train_rows": len(weighted),
        "original_eval": len(original_eval),
        "competition_repeats": args.competition_repeats,
        "kept_source_counts": source_counts,
        "removed_ids": [row.get("id") for row in removed],
        "seed": args.seed,
        "verification": "math_verify against answer for MiniMax competition/MATH rows",
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "dataset_info.json").write_text(json.dumps({
        "llama31_clean_weighted_train": {"file_name": "train.jsonl", "formatting": "sharegpt", "messages": "conversations"},
        "llama31_clean_weighted_eval": {"file_name": "eval.jsonl", "formatting": "sharegpt", "messages": "conversations"},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
