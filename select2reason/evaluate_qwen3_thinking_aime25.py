#!/usr/bin/env python3
"""Pass@1 competition-math evaluation for Qwen3 Thinking base or LoRA."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

PROMPT_SUFFIX = "\n\nPlease reason step by step and put the final answer within \\boxed{}."


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--subject", default="AIME 2025")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-seq-length", type=int, default=16384)
    parser.add_argument("--max-new-tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=3407)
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
        begin = start + len(marker)
        for index in range(begin, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    return text[begin:index].strip()
        start = text.rfind(marker, 0, start)
    return None


def normalize(value):
    if value is None:
        return None
    value = str(value).strip()
    try:
        return str(int(value))
    except ValueError:
        return value.replace(" ", "")


def summarize(records, elapsed):
    count = len(records)
    lengths = [record["response_tokens"] for record in records]
    return {
        "evaluated": count,
        "correct": sum(record["correct"] for record in records),
        "accuracy": sum(record["correct"] for record in records) / count if count else 0.0,
        "mean_response_tokens": statistics.fmean(lengths) if lengths else 0.0,
        "median_response_tokens": statistics.median(lengths) if lengths else 0.0,
        "boxed_rate": sum(record["predicted_answer"] is not None for record in records) / count if count else 0.0,
        "max_tokens_count": sum(record["stop_reason"] == "max_tokens" for record in records),
        "elapsed_seconds_this_run": elapsed,
    }


def write_outputs(output_dir, records, started_at):
    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = summarize(records, time.monotonic() - started_at)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main():
    args = parse_args()
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template
    import torch
    from peft import PeftModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(args.model),
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        local_files_only=True,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="qwen3-thinking")
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
    FastLanguageModel.for_inference(model)

    rows = [row for row in read_jsonl(args.dataset) if row.get("subject") == args.subject]
    if not rows:
        raise ValueError(f"No rows found for subject {args.subject!r} in {args.dataset}")
    if args.limit is not None:
        rows = rows[: args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "results.jsonl"
    records = [] if args.overwrite or not results_path.exists() else read_jsonl(results_path)
    completed = {record["unique_id"] for record in records}
    started_at = time.monotonic()

    for row_index, row in enumerate(rows):
        if row["unique_id"] in completed:
            continue
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["problem"] + PROMPT_SUFFIX}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        available = args.max_seq_length - inputs.input_ids.shape[1]
        torch.manual_seed(args.seed + row_index)
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=min(args.max_new_tokens, available),
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                use_cache=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        generated = output[0, inputs.input_ids.shape[1]:].tolist()
        response_ids = list(generated)
        while response_ids and response_ids[-1] in {tokenizer.eos_token_id, tokenizer.pad_token_id}:
            response_ids.pop()
        response = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
        prediction = last_boxed(response)
        records.append(
            {
                "unique_id": row["unique_id"],
                "gold_answer": row["answer"],
                "predicted_answer": prediction,
                "correct": normalize(prediction) == normalize(row["answer"]),
                "response": response,
                "response_tokens": len(response_ids),
                "stop_reason": "eos" if generated and generated[-1] == tokenizer.eos_token_id else "max_tokens",
            }
        )
        summary = write_outputs(args.output_dir, records, started_at)
        print(
            f"[{len(records):02d}/{len(rows):02d}] correct={records[-1]['correct']} "
            f"tokens={records[-1]['response_tokens']} accuracy={summary['accuracy']:.2%}",
            flush=True,
        )

    config = vars(args) | {
        "model": str(args.model.resolve()),
        "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "chat_template": "qwen3-thinking",
        "enable_thinking": True,
        "decoding": "sampling",
    }
    (args.output_dir / "eval_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(write_outputs(args.output_dir, records, started_at), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
