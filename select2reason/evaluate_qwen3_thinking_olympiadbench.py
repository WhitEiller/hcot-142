#!/usr/bin/env python3
"""Evaluate Qwen3 Thinking + optional LoRA on text-only OlympiadBench math."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-seq-length", type=int, default=16384)
    parser.add_argument("--max-new-tokens", type=int, default=16384)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=3407)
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
    import pyarrow.parquet as pq
    import torch
    from peft import PeftModel
    from evalscope.benchmarks.olympiad_bench.utils import MathJudger, OlympiadBenchPrompter

    rows = pq.read_table(args.dataset).to_pylist()
    end_index = min(args.end_index or len(rows), len(rows))
    rows = rows[args.start_index:end_index]
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("Selected OlympiadBench shard is empty")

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

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "results.jsonl"
    records = [] if args.overwrite or not results_path.exists() else read_jsonl(results_path)
    completed = {record["dataset_index"] for record in records}
    started_at = time.monotonic()
    prompter = OlympiadBenchPrompter()
    judger = MathJudger()

    for local_index, row in enumerate(rows):
        dataset_index = args.start_index + local_index
        if dataset_index in completed:
            continue
        prompt = prompter.make_prompt(
            problem=row["question"],
            language=row["language"],
            subject=row["subject"],
            question_type=row["question_type"],
            answer_type=row["answer_type"],
            is_multiple_answer=row["is_multiple_answer"],
            unit=row["unit"],
        )
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        available = args.max_seq_length - inputs.input_ids.shape[1]
        torch.manual_seed(args.seed + dataset_index)
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=min(args.max_new_tokens, available),
                do_sample=False,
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
        gold = row["final_answer"][0] if row["final_answer"] else ""
        precision = row["error"] or 1e-8
        if isinstance(precision, str) and "," in precision:
            precision = [float(value) if value else 1e-8 for value in precision.split(",")]
        else:
            precision = float(precision)
        try:
            correct = bool(prediction is not None and judger.judge(prediction, gold, precision))
        except Exception:
            correct = False
        records.append(
            {
                "dataset_index": dataset_index,
                "id": row["id"],
                "subfield": row["subfield"],
                "answer_type": row["answer_type"],
                "gold_answer": gold,
                "predicted_answer": prediction,
                "correct": correct,
                "response": response,
                "response_tokens": len(response_ids),
                "stop_reason": "eos" if generated and generated[-1] == tokenizer.eos_token_id else "max_tokens",
            }
        )
        summary = write_outputs(args.output_dir, records, started_at)
        print(
            f"[{len(records):03d}/{len(rows):03d}] index={dataset_index} "
            f"correct={correct} tokens={len(response_ids)} accuracy={summary['accuracy']:.2%}",
            flush=True,
        )

    config = vars(args) | {
        "model": str(args.model.resolve()),
        "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "dataset": str(args.dataset.resolve()),
        "benchmark_subset": "OE_TO_maths_en_COMP",
        "selected_rows": len(rows),
        "chat_template": "qwen3-thinking",
        "enable_thinking": True,
        "decoding": "greedy",
        "judge": "EvalScope OlympiadBench MathJudger",
    }
    (args.output_dir / "eval_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(write_outputs(args.output_dir, records, started_at), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
