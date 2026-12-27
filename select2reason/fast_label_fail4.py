from __future__ import annotations

import argparse
import json
import re
import signal
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from pathlib import Path

from select2reason.answers import answers_equal, extract_answer, math_verify_answers_equal


class ComparisonTimeout(Exception):
    pass


def _alarm_handler(signum: int, frame: object) -> None:
    raise ComparisonTimeout()


def judge_one(item: tuple[dict, list[str]]) -> dict:
    record, rollouts = item
    gold = str(record.get("answer", ""))
    predictions = [extract_answer(str(text)) for text in rollouts]
    judgments: list[bool] = []
    timeout_count = 0
    for text, prediction in zip(rollouts, predictions):
        if answers_equal(prediction, gold):
            judgments.append(True)
            continue
        simple = re.sub(r"[ $\\{}]", "", prediction)
        if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", simple):
            judgments.append(False)
            continue
        try:
            signal.signal(signal.SIGALRM, _alarm_handler)
            signal.alarm(8)
            judgments.append(bool(math_verify_answers_equal(str(text), gold)))
            signal.alarm(0)
        except ComparisonTimeout:
            signal.alarm(0)
            judgments.append(False)
            timeout_count += 1
        except Exception:
            signal.alarm(0)
            judgments.append(False)
    output = dict(record)
    output["difficulty"] = 1.0 - sum(judgments) / len(judgments)
    output["rollout_accuracy"] = sum(judgments) / len(judgments)
    output["rollout_answers"] = predictions
    output["rollout_correctness"] = judgments
    output["difficulty_judge"] = "fast_exact_then_math_verify"
    output["math_verify_timeout_count"] = timeout_count
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--failed-output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with args.input.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                rows.append((record, record["rollouts"]))
    failed = 0
    with args.output.open("w", encoding="utf-8") as labeled, args.failed_output.open("w", encoding="utf-8") as failed_handle:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            iterator = iter(rows)
            futures: dict[Future[dict], None] = {}

            def submit_next() -> bool:
                try:
                    item = next(iterator)
                except StopIteration:
                    return False
                futures[pool.submit(judge_one, item)] = None
                return True

            for _ in range(min(args.workers * 4, len(rows))):
                submit_next()
            index = 0
            while futures:
                finished, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in finished:
                    futures.pop(future)
                    record = future.result()
                    index += 1
                    line = json.dumps(record, ensure_ascii=False) + "\n"
                    labeled.write(line)
                    if record["rollout_correctness"] == [False, False, False, False]:
                        failed_handle.write(line)
                        failed += 1
                    if index <= 10 or index % 1000 == 0:
                        labeled.flush()
                        failed_handle.flush()
                        print(f"Labeled {index}/{len(rows)} | failed_4={failed}", flush=True)
                    submit_next()
    print(f"Completed {len(rows)} records; selected {failed} four-failure records.", flush=True)


if __name__ == "__main__":
    main()
