from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def assistant_solution(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "assistant" and str(message.get("content", "")).strip():
            return str(message["content"])
    raise ValueError("record has no non-empty assistant message")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--failed-input", required=True, type=Path)
    parser.add_argument("--raw-parquet-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-length", type=int, default=4096)
    args = parser.parse_args()

    metadata: dict[str, dict[str, Any]] = {}
    with args.failed_input.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if int(record["token_length"]) <= args.max_length:
                metadata[str(record["uuid"])] = {
                    "token_length": int(record["token_length"]),
                    "prompt_token_length": int(record["prompt_token_length"]),
                    "response_token_length": int(record["response_token_length"]),
                    "rollout_correctness": record["rollout_correctness"],
                    "difficulty": float(record["difficulty"]),
                }

    parquet_files = sorted(args.raw_parquet_dir.glob("train-*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"no train parquet files under {args.raw_parquet_dir}")

    target_ids = set(metadata)
    value_set = pa.array(sorted(target_ids), type=pa.string())
    records: dict[str, dict[str, Any]] = {}
    for parquet_file in parquet_files:
        table = pq.read_table(
            parquet_file,
            columns=["uuid", "problem", "answer", "messages", "source"],
        )
        table = table.filter(pc.is_in(table["uuid"], value_set=value_set))
        for raw in table.to_pylist():
            uuid = str(raw["uuid"])
            if uuid in records or uuid not in metadata:
                continue
            records[uuid] = {
                "uuid": uuid,
                "source": raw["source"],
                "problem": raw["problem"],
                "answer": raw["answer"],
                "solution": assistant_solution(raw["messages"]),
                **metadata[uuid],
            }
        print(f"Read {parquet_file.name}: recovered={len(records)}/{len(metadata)}", flush=True)

    missing = target_ids - records.keys()
    if missing:
        raise RuntimeError(f"raw join incomplete: missing {len(missing)} of {len(metadata)} records")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        for uuid in metadata:
            handle.write(json.dumps(records[uuid], ensure_ascii=False) + "\n")
    print(f"Prepared {len(records)} complete <= {args.max_length}-token SFT records.")


if __name__ == "__main__":
    main()
