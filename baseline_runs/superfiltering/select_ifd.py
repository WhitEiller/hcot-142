import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as functional
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPT = "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:"


def load_records(path):
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def save_jsonl(path, records):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")


def format_prompt(record):
    instruction = str(record.get("instruction", ""))
    input_text = str(record.get("input", ""))
    if input_text:
        instruction += "\n\n" + input_text
    return PROMPT.format(instruction=instruction)


@torch.inference_mode()
def mean_target_loss(model, tokenizer, context, target, device, max_length):
    context_ids = tokenizer.encode(context, add_special_tokens=False)
    target_ids = tokenizer.encode(target, add_special_tokens=False)
    if not target_ids:
        return math.nan
    target_ids = target_ids[-max_length + 1:]
    context_ids = context_ids[-(max_length - len(target_ids)):]
    tokens = context_ids + target_ids
    encoded = torch.tensor([tokens], dtype=torch.long, device=device)
    logits = model(encoded, use_cache=False).logits[:, :-1]
    labels = encoded[:, 1:]
    losses = functional.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="none")
    start = max(len(context_ids) - 1, 0)
    return float(losses[start:].mean().cpu())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--model_name_or_path", default="gpt2")
    parser.add_argument("--sample_rate", type=float)
    parser.add_argument("--data_size", type=int)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--local_files_only", action="store_true")
    args = parser.parse_args()
    if args.data_size is None and args.sample_rate is None:
        parser.error("provide --data_size or --sample_rate")
    records = load_records(args.data_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, local_files_only=args.local_files_only, torch_dtype=torch.float16 if args.device.startswith("cuda") else torch.float32).to(args.device).eval()
    scored = []
    for index, record in enumerate(records):
        output = str(record.get("output", ""))
        direct = mean_target_loss(model, tokenizer, "### Response:", output, args.device, args.max_length)
        conditioned = mean_target_loss(model, tokenizer, format_prompt(record), output, args.device, args.max_length)
        score = conditioned / direct if math.isfinite(direct) and direct > 0 and math.isfinite(conditioned) else math.nan
        scored.append(dict(record, index=index, ifd_score=score))
    scored = [record for record in scored if math.isfinite(record["ifd_score"])]
    scored.sort(key=lambda record: record["ifd_score"], reverse=True)
    limit = args.data_size if args.data_size is not None else int(len(scored) * args.sample_rate)
    save_jsonl(args.output_path, scored[:limit])
    print(json.dumps({"input": len(records), "scored": len(scored), "selected": min(limit, len(scored))}, ensure_ascii=False))


if __name__ == "__main__":
    main()

