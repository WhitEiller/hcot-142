import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute PRM800K Step-IFD scores and whole question->CoT+answer IFD."
    )
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--save_path", required=True)
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=-1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def get_device(device_arg):
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def get_dtype(dtype_arg, device):
    if dtype_arg == "float16":
        return torch.float16
    if dtype_arg == "bfloat16":
        return torch.bfloat16
    if dtype_arg == "float32":
        return torch.float32
    return torch.bfloat16 if device == "cuda" else torch.float32


def iter_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def completed_indices(path):
    done = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                done.add(json.loads(line)["input_index"])
            except Exception:
                continue
    return done


def chosen_completion(step):
    chosen = step.get("chosen_completion")
    completions = step.get("completions") or []
    if chosen is None:
        return None
    if isinstance(chosen, int) and 0 <= chosen < len(completions):
        return completions[chosen]
    return None


def extract_steps(item):
    steps = []
    for step in item.get("label", {}).get("steps", []):
        completion = chosen_completion(step)
        if completion is None:
            return None
        text = (completion.get("text") or "").strip()
        rating = completion.get("rating")
        if not text:
            return None
        steps.append({"text": text, "rating": rating})
    return steps


def format_question(question):
    problem = question.get("problem") or ""
    return f"Problem:\n{problem.strip()}\n\nReasoning:\n"


def format_answer(question):
    answer = question.get("ground_truth_answer")
    if answer is None:
        answer = question.get("pre_generated_answer")
    if answer is None:
        return ""
    return f"Answer:\n{str(answer).strip()}"


def join_steps(steps):
    if not steps:
        return ""
    return "\n".join(step.strip() for step in steps).strip() + "\n"


def encode_no_special(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


@torch.no_grad()
def target_nll(tokenizer, model, context, target, max_length, device):
    context_ids = encode_no_special(tokenizer, context)
    target_ids = encode_no_special(tokenizer, target)
    if not target_ids:
        return None, 0, 0, 0

    original_context_len = len(context_ids)
    original_target_len = len(target_ids)
    room_for_context = max_length - len(target_ids)
    truncated_context = 0
    truncated_target = 0
    if room_for_context <= 1:
        keep_target = max_length - 1
        truncated_target = max(0, len(target_ids) - keep_target)
        target_ids = target_ids[-keep_target:]
        truncated_context = len(context_ids)
        context_ids = []
    else:
        keep_context = min(len(context_ids), room_for_context)
        truncated_context = len(context_ids) - keep_context
        context_ids = context_ids[-keep_context:]

    input_ids = context_ids + target_ids
    context_len = len(context_ids)
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

    outputs = model(input_tensor)
    logits = outputs.logits[:, :-1, :]
    labels = input_tensor[:, 1:]
    losses = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        reduction="none",
    ).reshape(labels.shape)

    target_start_in_labels = max(context_len - 1, 0)
    target_losses = losses[:, target_start_in_labels:]
    if target_losses.numel() == 0:
        return None, 0, truncated_context, truncated_target
    return (
        float(target_losses.mean().detach().cpu()),
        int(target_losses.numel()),
        truncated_context,
        truncated_target,
    )


def whole_cot_answer_score(tokenizer, model, question_context, steps, answer, max_length, device):
    cot_answer = join_steps([s["text"] for s in steps]) + "\n" + answer
    direct_context = "Reasoning:\n"
    nll_direct, direct_tokens, trunc_ctx_direct, trunc_tgt_direct = target_nll(
        tokenizer, model, direct_context, cot_answer, max_length, device
    )
    nll_with_question, question_tokens, trunc_ctx_q, trunc_tgt_q = target_nll(
        tokenizer, model, question_context, cot_answer, max_length, device
    )
    if nll_direct is None or nll_with_question is None:
        return None
    raw_delta = nll_direct - nll_with_question
    return {
        "target": "cot_plus_answer",
        "nll_direct": nll_direct,
        "nll_with_question": nll_with_question,
        "raw_delta_direct_minus_question": raw_delta,
        "ifd_sigmoid": sigmoid(raw_delta),
        "ifd_ratio_question_over_direct": nll_with_question / nll_direct if nll_direct else None,
        "target_tokens_direct": direct_tokens,
        "target_tokens_with_question": question_tokens,
        "truncated_context_direct": trunc_ctx_direct,
        "truncated_target_direct": trunc_tgt_direct,
        "truncated_context_with_question": trunc_ctx_q,
        "truncated_target_with_question": trunc_tgt_q,
    }


def score_sample(tokenizer, model, item, max_length, device):
    question = item.get("question") or {}
    question_context = format_question(question)
    answer = format_answer(question)
    steps = extract_steps(item)
    if not steps or not answer:
        return None

    whole_score = whole_cot_answer_score(
        tokenizer, model, question_context, steps, answer, max_length, device
    )
    if whole_score is None:
        return None

    scored_steps = []
    previous = []
    for idx, step in enumerate(steps):
        step_text = step["text"]
        prev_text = join_steps(previous)

        nll_step_prev, step_tokens_1, trunc_ctx_1, trunc_tgt_1 = target_nll(
            tokenizer, model, "Reasoning:\n" + prev_text, step_text, max_length, device
        )
        nll_step_q_prev, step_tokens_2, trunc_ctx_2, trunc_tgt_2 = target_nll(
            tokenizer, model, question_context + prev_text, step_text, max_length, device
        )
        nll_answer_before, answer_tokens_1, trunc_ctx_3, trunc_tgt_3 = target_nll(
            tokenizer, model, question_context + prev_text, answer, max_length, device
        )
        nll_answer_after, answer_tokens_2, trunc_ctx_4, trunc_tgt_4 = target_nll(
            tokenizer,
            model,
            question_context + prev_text + step_text + "\n",
            answer,
            max_length,
            device,
        )
        nll_step_with_answer, step_tokens_3, trunc_ctx_5, trunc_tgt_5 = target_nll(
            tokenizer,
            model,
            question_context + prev_text + "\n" + answer + "\nReasoning step:\n",
            step_text,
            max_length,
            device,
        )

        if None in (
            nll_step_prev,
            nll_step_q_prev,
            nll_answer_before,
            nll_answer_after,
            nll_step_with_answer,
        ):
            return None

        forward_raw = nll_step_prev - nll_step_q_prev
        causal_raw = nll_answer_before - nll_answer_after
        backward_raw = nll_step_q_prev - nll_step_with_answer
        forward = sigmoid(forward_raw)
        causal = sigmoid(causal_raw)
        backward = sigmoid(backward_raw)
        step_ifd = forward * causal * backward

        scored_steps.append(
            {
                "index": idx,
                "text": step_text,
                "rating": step["rating"],
                "token_counts": {
                    "step_without_question": step_tokens_1,
                    "step_with_question": step_tokens_2,
                    "answer_before": answer_tokens_1,
                    "answer_after": answer_tokens_2,
                    "step_with_answer": step_tokens_3,
                },
                "truncation": {
                    "step_without_question_context": trunc_ctx_1,
                    "step_without_question_target": trunc_tgt_1,
                    "step_with_question_context": trunc_ctx_2,
                    "step_with_question_target": trunc_tgt_2,
                    "answer_before_context": trunc_ctx_3,
                    "answer_before_target": trunc_tgt_3,
                    "answer_after_context": trunc_ctx_4,
                    "answer_after_target": trunc_tgt_4,
                    "step_with_answer_context": trunc_ctx_5,
                    "step_with_answer_target": trunc_tgt_5,
                },
                "nll": {
                    "step_given_previous": nll_step_prev,
                    "step_given_question_previous": nll_step_q_prev,
                    "answer_before_step": nll_answer_before,
                    "answer_after_step": nll_answer_after,
                    "step_given_question_previous_answer": nll_step_with_answer,
                },
                "raw_deltas": {
                    "forward": forward_raw,
                    "answer_causal": causal_raw,
                    "backward": backward_raw,
                },
                "scores": {
                    "forward_coherence": forward,
                    "answer_causal_influence": causal,
                    "backward_coverage": backward,
                    "step_ifd": step_ifd,
                },
            }
        )
        previous.append(step_text)

    mean_step_ifd = sum(s["scores"]["step_ifd"] for s in scored_steps) / len(scored_steps)
    mean_forward = sum(s["scores"]["forward_coherence"] for s in scored_steps) / len(scored_steps)
    mean_answer_causal = (
        sum(s["scores"]["answer_causal_influence"] for s in scored_steps) / len(scored_steps)
    )
    mean_backward = sum(s["scores"]["backward_coverage"] for s in scored_steps) / len(scored_steps)
    return {
        "source_file": item.get("_source_file"),
        "problem": question.get("problem"),
        "ground_truth_answer": question.get("ground_truth_answer"),
        "finish_reason": item.get("label", {}).get("finish_reason"),
        "num_steps": len(scored_steps),
        "ifd_metrics": {
            "forward_coherence": mean_forward,
            "answer_causal_influence": mean_answer_causal,
            "backward_coverage": mean_backward,
            "cot_answer_ifd": whole_score["ifd_sigmoid"],
        },
        "mean_step_ifd": mean_step_ifd,
        "min_step_ifd": min(s["scores"]["step_ifd"] for s in scored_steps),
        "max_step_ifd": max(s["scores"]["step_ifd"] for s in scored_steps),
        "whole_cot_answer_ifd": whole_score,
        "steps": scored_steps,
    }


def main():
    args = parse_args()
    device = get_device(args.device)
    dtype = get_dtype(args.dtype, device)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path, use_fast=True, trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    data = list(iter_jsonl(args.data_path))
    end_idx = args.end_idx if args.end_idx != -1 else len(data)
    selected = list(enumerate(data[args.start_idx:end_idx], start=args.start_idx))
    if args.limit > 0:
        selected = selected[: args.limit]

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    done = completed_indices(save_path) if args.resume else set()
    mode = "a" if args.resume else "w"

    skipped = 0
    with save_path.open(mode, encoding="utf-8") as out:
        for input_index, item in tqdm(selected, desc="scoring"):
            if input_index in done:
                continue
            result = score_sample(tokenizer, model, item, args.max_length, device)
            if result is None:
                skipped += 1
                continue
            result["input_index"] = input_index
            result["model"] = args.model_name_or_path
            result["max_length"] = args.max_length
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()

    print(f"saved: {save_path}")
    print(f"requested: {len(selected)}")
    print(f"already_done: {len(done)}")
    print(f"skipped: {skipped}")


if __name__ == "__main__":
    main()
