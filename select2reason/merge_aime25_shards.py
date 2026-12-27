#!/usr/bin/env python3
"""Merge disjoint AIME 2025 evaluation shards and recompute final metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate_aime25_hf import summarize


def read_jsonl(path):
    with path.open(encoding="utf-8") as input_file:
        return [json.loads(line) for line in input_file if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("shard_dirs", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    by_id = {}
    for shard_dir in args.shard_dirs:
        for record in read_jsonl(shard_dir / "results.jsonl"):
            by_id[record["unique_id"]] = record
    records = [by_id[key] for key in sorted(by_id)]
    if len(records) != 30:
        raise ValueError(f"Expected 30 unique AIME 2025 results, found {len(records)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "results.jsonl").open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = summarize(records, elapsed_seconds=0.0)
    completed = [record for record in records if record["stop_reason"] != "missing_failed"]
    natural_eos = [record for record in records if record["stop_reason"] == "eos"]
    summary.update(
        {
            "completed_count": len(completed),
            "missing_failed_count": len(records) - len(completed),
            "accuracy_excluding_missing_failed": (
                sum(record["correct"] for record in completed) / len(completed)
                if completed
                else 0.0
            ),
            "mean_response_tokens_excluding_missing_failed": (
                sum(record["response_tokens"] for record in completed) / len(completed)
                if completed
                else 0.0
            ),
            "natural_eos_count": len(natural_eos),
            "accuracy_natural_eos_only": (
                sum(record["correct"] for record in natural_eos) / len(natural_eos)
                if natural_eos
                else 0.0
            ),
            "mean_response_tokens_natural_eos_only": (
                sum(record["response_tokens"] for record in natural_eos) / len(natural_eos)
                if natural_eos
                else 0.0
            ),
        }
    )
    summary["source_shards"] = [str(path.resolve()) for path in args.shard_dirs]
    summary["elapsed_seconds_this_run"] = None
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
