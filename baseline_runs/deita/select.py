import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_records(path):
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def save_records(path, records):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.suffix == ".json":
        destination.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    destination.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")


def score_value(record, field):
    value = record.get(field, 0.0)
    if isinstance(value, list):
        return sum(float(item) for item in value)
    return float(value)


def record_text(record):
    return "\n".join(str(record.get(key, "")) for key in ("instruction", "input", "output"))


@torch.inference_mode()
def embed(records, model, tokenizer, device, max_length, batch_size):
    vectors = []
    for start in range(0, len(records), batch_size):
        texts = [record_text(record) for record in records[start:start + batch_size]]
        encoded = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        hidden = model.model(**encoded, use_cache=False).last_hidden_state.float()
        mask = encoded.attention_mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        vectors.append(torch.nn.functional.normalize(pooled, dim=-1).cpu())
    return torch.cat(vectors) if vectors else torch.empty((0, model.config.hidden_size))


def select(records, vectors, data_size, threshold, complexity_field, quality_field):
    ranked = sorted(
        range(len(records)),
        key=lambda index: score_value(records[index], complexity_field) * score_value(records[index], quality_field),
        reverse=True,
    )
    if not ranked or data_size == 0:
        return []
    selected = [ranked[0]]
    selected_vectors = [vectors[ranked[0]]]
    for index in ranked[1:]:
        if len(selected) >= data_size:
            break
        similarity = torch.stack(selected_vectors) @ vectors[index]
        if not bool((similarity > threshold).any()):
            selected.append(index)
            selected_vectors.append(vectors[index])
    if len(selected) < data_size:
        used = set(selected)
        for index in ranked:
            if index not in used:
                selected.append(index)
                used.add(index)
            if len(selected) >= data_size:
                break
    return [records[index] for index in selected[:data_size]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--data_size", type=int, required=True)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--complexity_field", default="complexity_scores")
    parser.add_argument("--quality_field", default="quality_scores")
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--local_files_only", action="store_true")
    args = parser.parse_args()
    records = load_records(args.data_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, local_files_only=args.local_files_only, torch_dtype=torch.bfloat16).to(args.device).eval()
    vectors = embed(records, model, tokenizer, args.device, args.max_length, args.batch_size)
    selected = select(records, vectors, args.data_size, args.threshold, args.complexity_field, args.quality_field)
    save_records(args.output_path, selected)
    print(json.dumps({"input": len(records), "selected": len(selected), "threshold": args.threshold}, ensure_ascii=False))


if __name__ == "__main__":
    main()

