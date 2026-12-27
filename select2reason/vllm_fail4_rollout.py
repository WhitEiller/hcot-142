from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any


SYSTEM_PROMPT = (
    "Do not reason or think step by step. Answer immediately. Your entire response must be "
    "exactly one line in the form \\boxed{FINAL_ANSWER}. Do not restate the problem, "
    "explain, or show any work."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate resumable four-sample vLLM rollouts")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8022/v1")
    parser.add_argument("--model", default="qwen3-4b-base")
    parser.add_argument("--workers", default=16, type=int)
    parser.add_argument("--rollouts", default=4, type=int)
    parser.add_argument("--temperature", default=0.6, type=float)
    parser.add_argument("--top-p", default=0.95, type=float)
    parser.add_argument("--max-tokens", default=64, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--retries", default=5, type=int)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def completed_ids(path: Path, rollouts: int) -> set[str]:
    if not path.exists():
        return set()
    completed: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            identifier = str(record["uuid"])
            outputs = record.get("rollouts")
            if not isinstance(outputs, list) or len(outputs) != rollouts:
                raise ValueError(f"Incomplete record at line {line_number}: {identifier}")
            if identifier in completed:
                raise ValueError(f"Duplicate completed UUID: {identifier}")
            completed.add(identifier)
    return completed


def request_rollouts(
    record: dict[str, Any], args: argparse.Namespace, source_index: int
) -> dict[str, Any]:
    payload = json.dumps(
        {
            "model": args.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": str(record["problem"])},
            ],
            "n": args.rollouts,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "seed": args.seed + source_index,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        args.endpoint.rstrip("/") + "/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_error: Exception | None = None
    for attempt in range(1, args.retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                result = json.load(response)
            choices = sorted(result["choices"], key=lambda choice: int(choice["index"]))
            if len(choices) != args.rollouts:
                raise ValueError(f"Expected {args.rollouts} choices, received {len(choices)}")
            output = dict(record)
            output["rollouts"] = [str(choice["message"]["content"]) for choice in choices]
            output["rollout_finish_reasons"] = [choice.get("finish_reason") for choice in choices]
            output["rollout_usage"] = result.get("usage", {})
            return output
        except (OSError, ValueError, KeyError, urllib.error.HTTPError) as error:
            last_error = error
            if attempt < args.retries:
                time.sleep(min(30, 2**attempt))
    raise RuntimeError(f"Rollout failed after {args.retries} attempts: {last_error}")


def main() -> None:
    args = parse_args()
    if args.workers < 1 or args.rollouts < 1 or args.max_tokens < 1:
        raise ValueError("workers, rollouts, and max-tokens must be positive")
    records = read_jsonl(args.input)
    done = completed_ids(args.output, args.rollouts)
    pending = [
        (index, record)
        for index, record in enumerate(records)
        if str(record["uuid"]) not in done
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"Loaded {len(records)} records; resuming with {len(done)} completed and "
        f"{len(pending)} pending.",
        flush=True,
    )
    if not pending:
        return

    completed_now = 0
    pending_iterator = iter(pending)
    maximum_outstanding = args.workers * 4
    with args.output.open("a", encoding="utf-8", buffering=1) as output_handle:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures: dict[Future[dict[str, Any]], tuple[int, dict[str, Any]]] = {}

            def submit_next() -> bool:
                try:
                    index, record = next(pending_iterator)
                except StopIteration:
                    return False
                futures[executor.submit(request_rollouts, record, args, index)] = (index, record)
                return True

            for _ in range(min(maximum_outstanding, len(pending))):
                submit_next()

            while futures:
                finished, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in finished:
                    index, record = futures.pop(future)
                    result = future.result()
                    output_handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                    output_handle.flush()
                    completed_now += 1
                    if completed_now <= 10 or completed_now % 25 == 0:
                        print(
                            f"Completed {len(done) + completed_now}/{len(records)} | "
                            f"record={index + 1} | uuid={record['uuid']}",
                            flush=True,
                        )
                    submit_next()


if __name__ == "__main__":
    main()
