#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def normalize_solution(value: Any) -> str:
    text = str(value).strip()
    return text.replace("<think>", "").replace("</think>", "").strip()


def convert(source: Path, destination: Path) -> dict[str, int]:
    total = 0
    changed = 0
    empty = 0
    with destination.open("w", encoding="utf-8") as output_handle:
        with source.open(encoding="utf-8") as input_handle:
            for line in input_handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                original = str(record.get("solution", ""))
                normalized = normalize_solution(original)
                if normalized != original.strip():
                    changed += 1
                if not normalized:
                    empty += 1
                record["solution"] = normalized
                output_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                total += 1
    return {"records": total, "changed": changed, "empty_solutions": empty}


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "train": ("selected_10k.jsonl", "train.jsonl"),
        "eval": ("shared_eval.jsonl", "eval.jsonl"),
    }
    summary = {}
    for split, (source_name, destination_name) in files.items():
        summary[split] = convert(
            args.source_dir / source_name,
            args.output_dir / destination_name,
        )

    dataset_info = {
        "qwen3_instruct2507_select2reason_10k": {
            "file_name": "train.jsonl",
            "formatting": "alpaca",
            "columns": {"prompt": "problem", "response": "solution"},
        },
        "qwen3_instruct2507_select2reason_eval": {
            "file_name": "eval.jsonl",
            "formatting": "alpaca",
            "columns": {"prompt": "problem", "response": "solution"},
        },
    }
    (args.output_dir / "dataset_info.json").write_text(
        json.dumps(dataset_info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "preparation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
