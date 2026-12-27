#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path

from math_verify import LatexExtractionConfig, parse, verify


def is_correct(row):
    answer = str(row.get("answer", "")).strip()
    solution = str(row.get("solution", "")).strip()
    if not answer or not solution:
        return False
    try:
        gold = parse(f"$\\boxed{{{answer}}}$", extraction_config=[LatexExtractionConfig()])
        pred = parse(solution, extraction_config=[LatexExtractionConfig()])
        return bool(gold and pred and verify(gold, pred))
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.open(encoding="utf-8") if line.strip()]
    rows = [row for row in rows if row.get("source") == "MiniMax-M3-AIME-AMC" and is_correct(row)]
    if len(rows) != 83:
        raise RuntimeError(f"Expected 83 verified competition rows, found {len(rows)}")
    expanded = rows * args.repeats
    random.Random(args.seed).shuffle(expanded)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "train.jsonl").open("w", encoding="utf-8") as handle:
        for row in expanded:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.output / "eval.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows[:4]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.output / "dataset_info.json").write_text(json.dumps({
        "competition83_repeat15_train": {"file_name": "train.jsonl", "formatting": "sharegpt", "messages": "conversations"},
        "competition83_repeat15_eval": {"file_name": "eval.jsonl", "formatting": "sharegpt", "messages": "conversations"},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "summary.json").write_text(json.dumps({
        "verified_unique_rows": len(rows), "repeat_factor": args.repeats,
        "train_rows": len(expanded), "eval_rows": 4, "source": "MiniMax-M3-AIME-AMC",
        "seed": args.seed,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"verified={len(rows)} repeats={args.repeats} train={len(expanded)}")


if __name__ == "__main__":
    main()
