import argparse
import json
import math
import random
import re
from pathlib import Path

import torch
import torch.nn.functional as functional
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


def first_value(record, fields):
    for field in fields:
        value = record.get(field)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def parse_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"1", "true", "yes", "y", "correct", "pass"}


def normalized_text(value):
    return re.sub(r"\s+", " ", str(value).strip().lower())


def record_question(record, field):
    if field:
        return str(record.get(field, "")).strip()
    return first_value(record, ("question", "instruction", "problem", "prompt"))


def record_rationale(record, field):
    if field:
        return str(record.get(field, "")).strip()
    return first_value(record, ("rationale", "reasoning", "prediction", "response", "output"))


def record_answer(record, field):
    if field:
        return str(record.get(field, "")).strip()
    return first_value(record, ("answer", "gold_answer", "gold", "final_answer", "label"))


def is_correct(record, correct_field, prediction_field, gold_field):
    if correct_field and correct_field in record:
        return parse_bool(record[correct_field])
    if prediction_field and gold_field and prediction_field in record and gold_field in record:
        return normalized_text(record[prediction_field]) == normalized_text(record[gold_field])
    if "answer_validation" in record:
        return str(record["answer_validation"]).strip().lower() in {"correct", "verified", "pass", "true"}
    return True


def causal_context(question, rationale):
    if rationale:
        return f"Question:\n{question}\n\nReasoning:\n{rationale}\n\nAnswer:"
    return f"Question:\n{question}\n\nAnswer:"


def target_nll(model, tokenizer, context, target, device, max_length):
    context_ids = tokenizer.encode(context, add_special_tokens=False)
    target_ids = tokenizer.encode(target, add_special_tokens=False)
    if not target_ids:
        return math.nan
    target_ids = target_ids[-max_length + 1:]
    context_limit = max_length - len(target_ids)
    context_ids = context_ids[-context_limit:] if context_limit else []
    tokens = context_ids + target_ids
    if len(tokens) < 2:
        return math.nan
    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, :-1]
    labels = input_ids[:, 1:]
    losses = functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="none"
    )
    target_start = max(len(context_ids) - 1, 0)
    target_losses = losses[target_start:]
    if target_losses.numel() == 0:
        return math.nan
    return float(target_losses.mean().cpu())


@torch.inference_mode()
def score_rationale(record, model, tokenizer, args):
    question = record_question(record, args.question_field)
    rationale = record_rationale(record, args.rationale_field)
    answer = record_answer(record, args.answer_field)
    direct = target_nll(
        model,
        tokenizer,
        causal_context(question, ""),
        answer,
        args.device,
        args.max_length,
    )
    conditioned = target_nll(
        model,
        tokenizer,
        causal_context(question, rationale),
        answer,
        args.device,
        args.max_length,
    )
    if not math.isfinite(direct) or direct <= 0 or not math.isfinite(conditioned):
        return math.nan
    return math.exp(conditioned - direct)


def rationale_tokens(text):
    return re.findall(r"\w+|[^\w\s]", text.lower(), flags=re.UNICODE)


def ngram_set(text, order):
    tokens = rationale_tokens(text)
    if not tokens:
        return set()
    if len(tokens) < order:
        return {tuple(tokens)}
    return {tuple(tokens[index:index + order]) for index in range(len(tokens) - order + 1)}


def jaccard(first, second):
    union = first | second
    return len(first & second) / max(len(union), 1)


def diversity_select(records, group_field, max_per_group, ngram_order, seed):
    groups = {}
    for index, record in enumerate(records):
        key = str(record.get(group_field, "")) if group_field else normalized_text(record["_morsd_question"])
        groups.setdefault(key, []).append(index)
    rng = random.Random(seed)
    kept = []
    for indices in groups.values():
        active = list(indices)
        token_sets = {index: ngram_set(records[index]["_morsd_rationale"], ngram_order) for index in active}
        while len(active) > max_per_group:
            pair = max(
                ((active[left], active[right]) for left in range(len(active)) for right in range(left + 1, len(active))),
                key=lambda pair: jaccard(token_sets[pair[0]], token_sets[pair[1]]),
            )
            active.remove(rng.choice(pair))
        kept.extend(active)
    return [records[index] for index in kept]


def difficulty_select(records, group_field, selected_per_group):
    groups = {}
    for record in records:
        key = str(record.get(group_field, "")) if group_field else normalized_text(record["_morsd_question"])
        groups.setdefault(key, []).append(record)
    selected = []
    for group in groups.values():
        selected.extend(sorted(group, key=lambda record: record["rd_score"])[:selected_per_group])
    return selected


def main():
    parser = argparse.ArgumentParser(description="MoRSD accuracy, diversity, and rationale-difficulty selection")
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--diverse_output_path")
    parser.add_argument("--scores_output_path")
    parser.add_argument("--question_field")
    parser.add_argument("--rationale_field")
    parser.add_argument("--answer_field")
    parser.add_argument("--correct_field", default="correct")
    parser.add_argument("--prediction_field")
    parser.add_argument("--gold_field")
    parser.add_argument("--group_field")
    parser.add_argument("--selected_per_group", type=int, default=3)
    parser.add_argument("--max_per_group", type=int, default=6)
    parser.add_argument("--ngram_order", type=int, default=3)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep_incorrect", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    args = parser.parse_args()
    if args.selected_per_group < 1 or args.max_per_group < 1 or args.max_length < 2:
        parser.error("selected_per_group and max_per_group must be positive, and max_length must be at least 2")
    if args.selected_per_group > args.max_per_group:
        parser.error("selected_per_group cannot exceed max_per_group")

    records = load_records(args.data_path)
    prepared = []
    for index, record in enumerate(records):
        item = dict(record)
        item["_morsd_index"] = index
        item["_morsd_question"] = record_question(item, args.question_field)
        item["_morsd_rationale"] = record_rationale(item, args.rationale_field)
        item["_morsd_correct"] = is_correct(item, args.correct_field, args.prediction_field, args.gold_field)
        prepared.append(item)
    accurate = prepared if args.keep_incorrect else [record for record in prepared if record["_morsd_correct"]]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, local_files_only=args.local_files_only)
    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        local_files_only=args.local_files_only,
        torch_dtype=dtype,
    ).to(args.device).eval()
    scored = []
    for record in accurate:
        score = score_rationale(record, model, tokenizer, args)
        if math.isfinite(score):
            record["rd_score"] = score
            scored.append(record)
    diverse = diversity_select(scored, args.group_field, args.max_per_group, args.ngram_order, args.seed)
    selected = difficulty_select(diverse, args.group_field, args.selected_per_group)
    transient = {"_morsd_index", "_morsd_question", "_morsd_rationale", "_morsd_correct"}
    for collection in (scored, diverse, selected):
        for record in collection:
            for field in transient:
                record.pop(field, None)
    save_records(args.output_path, selected)
    if args.diverse_output_path:
        save_records(args.diverse_output_path, diverse)
    if args.scores_output_path:
        save_records(args.scores_output_path, scored)
    print(json.dumps({
        "input": len(records),
        "accurate": len(accurate),
        "scored": len(scored),
        "diverse": len(diverse),
        "selected": len(selected),
        "selected_per_group": args.selected_per_group,
        "max_per_group": args.max_per_group,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
