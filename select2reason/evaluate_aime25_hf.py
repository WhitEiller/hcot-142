#!/usr/bin/env python3
"""Evaluate Select2Reason-Qwen-7B on the 30-problem AIME 2025 set."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=16384)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_jsonl(path):
    with path.open(encoding="utf-8") as input_file:
        return [json.loads(line) for line in input_file if line.strip()]


def last_boxed(text):
    marker = "\\boxed{"
    start = text.rfind(marker)
    while start >= 0:
        depth = 1
        content_start = start + len(marker)
        for position in range(content_start, len(text)):
            if text[position] == "{":
                depth += 1
            elif text[position] == "}":
                depth -= 1
                if depth == 0:
                    return text[content_start:position].strip()
        start = text.rfind(marker, 0, start)
    return None


def normalize_aime_answer(value):
    if value is None:
        return None
    value = str(value).strip()
    try:
        number = int(value)
    except ValueError:
        return value.replace(" ", "")
    return str(number)


def summarize(records, elapsed_seconds):
    total = len(records)
    correct = sum(record["correct"] for record in records)
    response_lengths = [record["response_tokens"] for record in records]
    generated_lengths = [record["generated_tokens_including_stop"] for record in records]
    return {
        "evaluated": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "accuracy_percent": correct / total * 100 if total else 0.0,
        "mean_response_tokens": statistics.fmean(response_lengths) if response_lengths else 0.0,
        "median_response_tokens": statistics.median(response_lengths) if response_lengths else 0.0,
        "min_response_tokens": min(response_lengths, default=0),
        "max_response_tokens": max(response_lengths, default=0),
        "mean_generated_tokens_including_stop": statistics.fmean(generated_lengths) if generated_lengths else 0.0,
        "boxed_answer_rate": sum(record["predicted_answer"] is not None for record in records) / total if total else 0.0,
        "max_tokens_count": sum(record["stop_reason"] == "max_tokens" for record in records),
        "elapsed_seconds_this_run": elapsed_seconds,
    }


def write_outputs(results_path, summary_path, records, started_at):
    with results_path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = summarize(records, time.monotonic() - started_at)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the BF16 7B evaluation.")
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be positive")

    all_rows = [row for row in read_jsonl(args.dataset) if row.get("subject") == "AIME 2025"]
    rows = all_rows[args.start_index : args.end_index]
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("No AIME 2025 rows found in the dataset.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "results.jsonl"
    summary_path = args.output_dir / "summary.json"
    config_path = args.output_dir / "eval_config.json"
    existing = [] if args.overwrite or not results_path.exists() else read_jsonl(results_path)
    completed = {record["unique_id"] for record in existing}
    pending = [row for row in rows if row["unique_id"] not in completed]

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        local_files_only=True,
    )
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    eos_token_ids = model.generation_config.eos_token_id
    if isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]
    eos_token_ids = list(dict.fromkeys(eos_token_ids or [tokenizer.eos_token_id]))
    max_context = int(model.config.max_position_embeddings)

    config = {
        "model": str(args.model.resolve()),
        "dataset": str(args.dataset.resolve()),
        "dataset_rows": len(rows),
        "dataset_total_rows": len(all_rows),
        "start_index": args.start_index,
        "end_index": args.end_index,
        "model_revision": "2fb8b9d2eccf9a83dd1f7d154970ed6ae7485daf",
        "dtype": "bfloat16",
        "attention": "sdpa",
        "decoding": "greedy",
        "max_context_tokens": max_context,
        "requested_max_new_tokens": args.max_new_tokens,
        "system_prompt": SYSTEM_PROMPT,
        "eos_token_ids": eos_token_ids,
        "token_length_definition": "decoded response token IDs excluding terminal EOS/pad tokens",
        "resumed_rows": len(existing),
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    records = existing
    started_at = time.monotonic()
    for row in pending:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["problem"]},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        prompt_tokens = inputs.input_ids.shape[1]
        max_new_tokens = min(args.max_new_tokens, max_context - prompt_tokens)
        if max_new_tokens < 1:
            raise ValueError(f"Prompt exceeds the context window: {row['unique_id']}")

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                eos_token_id=eos_token_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
        generated_ids = output[0, prompt_tokens:].tolist()
        response_ids = list(generated_ids)
        while response_ids and response_ids[-1] in set(eos_token_ids + [tokenizer.pad_token_id]):
            response_ids.pop()
        response = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
        prediction = last_boxed(response)
        normalized_prediction = normalize_aime_answer(prediction)
        normalized_gold = normalize_aime_answer(row["answer"])
        stop_reason = "eos" if generated_ids and generated_ids[-1] in eos_token_ids else "max_tokens"
        record = {
            "unique_id": row["unique_id"],
            "problem": row["problem"],
            "gold_answer": row["answer"],
            "predicted_answer": prediction,
            "normalized_prediction": normalized_prediction,
            "correct": normalized_prediction == normalized_gold,
            "response": response,
            "prompt_tokens": prompt_tokens,
            "response_tokens": len(response_ids),
            "generated_tokens_including_stop": len(generated_ids),
            "stop_reason": stop_reason,
        }
        records.append(record)
        summary = write_outputs(results_path, summary_path, records, started_at)
        print(
            f"[{len(records):02d}/{len(rows):02d}] {row['unique_id']} "
            f"correct={record['correct']} tokens={record['response_tokens']} "
            f"accuracy={summary['accuracy_percent']:.2f}% mean_tokens={summary['mean_response_tokens']:.1f}",
            flush=True,
        )

    summary = write_outputs(results_path, summary_path, records, started_at)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
