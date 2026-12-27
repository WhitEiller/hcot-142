from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import load_from_disk


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare an OpenR1 pool for Select2Reason")
    parser.add_argument("--prepared-dataset", required=True, type=Path)
    parser.add_argument("--raw-parquet-dir", required=True, type=Path)
    parser.add_argument("--train-output", required=True, type=Path)
    parser.add_argument("--eval-output", required=True, type=Path)
    parser.add_argument("--max-length", default=4096, type=int)
    parser.add_argument(
        "--length-field",
        choices=("token_length", "prompt_token_length"),
        default="token_length",
    )
    parser.add_argument("--omit-solution", action="store_true")
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-eval-samples", type=int)
    parser.add_argument("--sample-seed", default=42, type=int)
    return parser.parse_args()


def select_metadata(
    split: Any,
    max_length: int,
    length_field: str,
    limit: int | None,
    seed: int,
    exclude_ids: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    candidates: list[tuple[str, dict[str, Any]]] = []
    seen_ids: set[str] = set()
    for source_index, row in enumerate(split):
        if int(row[length_field]) > max_length:
            continue
        uuid = str(row["uuid"])
        if (
            uuid.lower() in {"", "nan", "none"}
            or uuid in seen_ids
            or (exclude_ids is not None and uuid in exclude_ids)
        ):
            continue
        seen_ids.add(uuid)
        candidates.append(
            (
                uuid,
                {
                    "token_length": int(row["token_length"]),
                    "prompt_token_length": int(row["prompt_token_length"]),
                    "response_token_length": int(row["response_token_length"]),
                    "prepared_source_index": source_index,
                },
            )
        )
    if limit is not None:
        if limit > len(candidates):
            raise ValueError(
                f"requested {limit} samples, but only {len(candidates)} satisfy the length limit"
            )
        candidates = random.Random(seed).sample(candidates, limit)
    return dict(candidates)


def assistant_solution(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "assistant" and str(message.get("content", "")).strip():
            return str(message["content"])
    raise ValueError("record has no non-empty assistant message")


def write_pools(
    parquet_files: list[Path],
    train_metadata: dict[str, dict[str, Any]],
    eval_metadata: dict[str, dict[str, Any]],
    train_output: Path,
    eval_output: Path,
    include_solution: bool,
) -> tuple[int, int]:
    train_output.parent.mkdir(parents=True, exist_ok=True)
    eval_output.parent.mkdir(parents=True, exist_ok=True)
    target_ids = set(train_metadata) | set(eval_metadata)
    value_set = pa.array(sorted(target_ids), type=pa.string())
    train_count = 0
    eval_count = 0
    written_ids: set[str] = set()

    with train_output.open("w", encoding="utf-8", newline="\n") as train_handle, eval_output.open(
        "w", encoding="utf-8", newline="\n"
    ) as eval_handle:
        for parquet_file in parquet_files:
            table = pq.read_table(
                parquet_file,
                columns=["uuid", "problem", "answer", "messages", "source"],
            )
            table = table.filter(pc.is_in(table["uuid"], value_set=value_set))
            for raw in table.to_pylist():
                uuid = str(raw["uuid"])
                if uuid in written_ids:
                    continue
                metadata = train_metadata.get(uuid) or eval_metadata.get(uuid)
                if metadata is None:
                    continue
                record = {
                    "uuid": uuid,
                    "source": raw["source"],
                    "problem": raw["problem"],
                    "answer": raw["answer"],
                    **metadata,
                }
                if include_solution:
                    record["solution"] = assistant_solution(raw["messages"])
                line = json.dumps(record, ensure_ascii=False) + "\n"
                if uuid in train_metadata:
                    train_handle.write(line)
                    train_count += 1
                else:
                    eval_handle.write(line)
                    eval_count += 1
                written_ids.add(uuid)
            print(f"Read {parquet_file.name}: train={train_count}, eval={eval_count}", flush=True)

    return train_count, eval_count


def main() -> None:
    args = parse_args()
    if args.max_length < 2:
        raise ValueError("max-length must be at least 2")
    dataset = load_from_disk(str(args.prepared_dataset))
    if "train" not in dataset or "validation" not in dataset:
        raise ValueError("prepared dataset must contain train and validation splits")
    eval_metadata = select_metadata(
        dataset["validation"],
        args.max_length,
        args.length_field,
        args.max_eval_samples,
        args.sample_seed + 1,
    )
    train_metadata = select_metadata(
        dataset["train"],
        args.max_length,
        args.length_field,
        args.max_train_samples,
        args.sample_seed,
        set(eval_metadata),
    )
    if not train_metadata or not eval_metadata:
        raise ValueError("length filtering left an empty train or evaluation split")

    parquet_files = sorted(args.raw_parquet_dir.glob("train-*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"no train parquet files under {args.raw_parquet_dir}")
    train_count, eval_count = write_pools(
        parquet_files,
        train_metadata,
        eval_metadata,
        args.train_output,
        args.eval_output,
        not args.omit_solution,
    )
    if train_count != len(train_metadata) or eval_count != len(eval_metadata):
        raise RuntimeError(
            f"raw join was incomplete: train {train_count}/{len(train_metadata)}, "
            f"eval {eval_count}/{len(eval_metadata)}"
        )
    print(f"Prepared train={train_count}, eval={eval_count}")


if __name__ == "__main__":
    main()
