from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from select2reason.answers import answers_equal, extract_answer


def is_simple(answer: str) -> bool:
    value = re.sub(r"[\s$]", "", answer)
    patterns = (
        r"[-+]?\d+(?:\.\d+)?",
        r"[-+]?\\frac\{[-+]?\d+\}\{[-+]?\d+\}",
        r"[-+]?\d+/[-+]?\d+",
        r"[A-Ea-e]",
    )
    return any(re.fullmatch(pattern, value) for pattern in patterns)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--resolved", required=True, type=Path)
    parser.add_argument("--complex", required=True, type=Path)
    args = parser.parse_args()
    resolved_count = complex_count = failed_count = 0
    with args.input.open(encoding="utf-8") as source, args.resolved.open(
        "w", encoding="utf-8"
    ) as resolved, args.complex.open("w", encoding="utf-8") as complex_handle:
        for index, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            gold = str(record.get("answer", ""))
            predictions = [extract_answer(str(text)) for text in record["rollouts"]]
            judgments: list[bool | None] = []
            for prediction in predictions:
                if answers_equal(prediction, gold):
                    judgments.append(True)
                elif is_simple(prediction) and is_simple(gold):
                    judgments.append(False)
                else:
                    judgments.append(None)
            record["rollout_answers"] = predictions
            record["rollout_correctness_fast"] = judgments
            if None in judgments:
                complex_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                complex_count += 1
            else:
                record["rollout_correctness"] = judgments
                record["rollout_accuracy"] = sum(judgments) / 4
                record["difficulty"] = 1.0 - record["rollout_accuracy"]
                resolved.write(json.dumps(record, ensure_ascii=False) + "\n")
                resolved_count += 1
                failed_count += judgments == [False, False, False, False]
            if index % 10000 == 0:
                print(
                    f"Processed {index} | resolved={resolved_count} | complex={complex_count} | "
                    f"resolved_failed4={failed_count}",
                    flush=True,
                )
    print(
        f"Completed: resolved={resolved_count}, complex={complex_count}, "
        f"resolved_failed4={failed_count}",
        flush=True,
    )


if __name__ == "__main__":
    main()
