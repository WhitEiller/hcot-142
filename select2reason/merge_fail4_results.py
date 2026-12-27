from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", required=True, type=Path)
    parser.add_argument("--shard-dir", required=True, type=Path)
    parser.add_argument("--labeled-output", required=True, type=Path)
    parser.add_argument("--failed-output", required=True, type=Path)
    parser.add_argument("--summary-output", required=True, type=Path)
    args = parser.parse_args()

    sources = [args.fast, *sorted(args.shard_dir.glob("labeled_*.jsonl"))]
    distribution: Counter[int] = Counter()
    total = 0
    failed = 0
    records_with_timeout = 0
    timeout_comparisons = 0
    internal_timeout_warnings = 0

    for log_path in args.shard_dir.glob("shard_*.log"):
        with log_path.open(encoding="utf-8", errors="replace") as log_handle:
            internal_timeout_warnings += sum(
                line.strip() == "Timeout during comparison" for line in log_handle
            )

    with args.labeled_output.open("w", encoding="utf-8") as labeled_handle, args.failed_output.open(
        "w", encoding="utf-8"
    ) as failed_handle:
        for source in sources:
            for record in iter_jsonl(source):
                judgments = [bool(value) for value in record["rollout_correctness"]]
                correct_count = sum(judgments)
                timeout_count = int(record.get("math_verify_timeout_count", 0))
                distribution[correct_count] += 1
                total += 1
                timeout_comparisons += timeout_count
                records_with_timeout += timeout_count > 0
                line = json.dumps(record, ensure_ascii=False) + "\n"
                labeled_handle.write(line)
                if correct_count == 0:
                    failed_handle.write(line)
                    failed += 1

    summary = {
        "total_records": total,
        "correct_rollouts_distribution": {
            f"{correct}/4": distribution[correct] for correct in range(5)
        },
        "failed_4_of_4": failed,
        "failed_4_of_4_rate": failed / total if total else 0.0,
        "records_with_math_verify_timeout": records_with_timeout,
        "math_verify_timeout_comparisons": timeout_comparisons,
        "math_verify_internal_timeout_warnings": internal_timeout_warnings,
        "timeout_policy": "A timed-out comparison is recorded as incorrect and separately counted.",
        "internal_timeout_note": (
            "math_verify catches its own comparison timeout and returns False, so warnings cannot "
            "be attributed to individual records after labeling."
        ),
    }
    args.summary_output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
