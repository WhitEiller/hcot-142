import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPT_DICT = {
    "prompt_input": (
        "Below is an instruction that describes a task, paired with an input that provides further context. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:"
    ),
    "prompt_no_input": (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Response:"
    ),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Compute Cherry IFD scores with GPT-2.")
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--save_path", required=True)
    parser.add_argument("--model_name_or_path", default="gpt2")
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=-1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "float16", "float32"], default="auto")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def get_device(device_arg):
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def get_dtype(dtype_arg, device):
    if dtype_arg == "float16":
        return torch.float16
    if dtype_arg == "float32":
        return torch.float32
    return torch.float16 if device == "cuda" else torch.float32


def format_prompt(item):
    instruction = item.get("instruction", "")
    input_text = item.get("input", "")
    if input_text == "":
        return PROMPT_DICT["prompt_no_input"].format_map({"instruction": instruction})
    return PROMPT_DICT["prompt_input"].format_map(
        {"instruction": instruction, "input": input_text}
    )


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


@torch.no_grad()
def target_mean_loss(tokenizer, model, context, target, max_length, device):
    context_ids = encode(tokenizer, context)
    target_ids = encode(tokenizer, target)
    if not target_ids:
        return math.nan, 0, 0

    room_for_context = max_length - len(target_ids)
    truncated_target = 0
    if room_for_context <= 1:
        truncated_target = len(target_ids) - (max_length - 1)
        target_ids = target_ids[-(max_length - 1) :]
        context_ids = []
    else:
        context_ids = context_ids[-room_for_context:]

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

    target_start = max(context_len - 1, 0)
    target_losses = losses[:, target_start:]
    if target_losses.numel() == 0:
        return math.nan, 0, truncated_target
    return float(target_losses.mean().detach().cpu()), int(target_losses.numel()), truncated_target


def completed_indices(path):
    done = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                done.add(json.loads(line)["index"])
            except Exception:
                continue
    return done


def main():
    args = parse_args()
    device = get_device(args.device)
    dtype = get_dtype(args.dtype, device)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path, local_files_only=args.local_files_only
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=dtype,
        local_files_only=args.local_files_only,
        use_safetensors=False,
    ).to(device)
    model.eval()

    with open(args.data_path, encoding="utf-8") as f:
        data = json.load(f)

    end_idx = len(data) if args.end_idx == -1 else min(args.end_idx, len(data))
    indices = list(range(args.start_idx, end_idx))
    if args.limit:
        indices = indices[: args.limit]

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    done = completed_indices(save_path) if args.resume else set()
    mode = "a" if args.resume else "w"

    with save_path.open(mode, encoding="utf-8") as out:
        for idx in tqdm(indices, desc="Computing IFD"):
            if idx in done:
                continue
            item = data[idx]
            output = item.get("output", "")
            prompt = format_prompt(item)
            direct_context = "### Response:"

            loss_direct, direct_tokens, trunc_direct = target_mean_loss(
                tokenizer, model, direct_context, output, args.max_length, device
            )
            loss_conditioned, conditioned_tokens, trunc_conditioned = target_mean_loss(
                tokenizer, model, prompt, output, args.max_length, device
            )

            if math.isfinite(loss_direct) and loss_direct > 0 and math.isfinite(loss_conditioned):
                ifd_score = loss_conditioned / loss_direct
            else:
                ifd_score = math.nan

            scored = dict(item)
            scored.update(
                {
                    "index": idx,
                    "ifd_score": ifd_score,
                    "loss_direct": loss_direct,
                    "loss_conditioned": loss_conditioned,
                    "direct_answer_tokens": direct_tokens,
                    "conditioned_answer_tokens": conditioned_tokens,
                    "truncated_direct_target_tokens": trunc_direct,
                    "truncated_conditioned_target_tokens": trunc_conditioned,
                    "model": args.model_name_or_path,
                    "max_length": args.max_length,
                }
            )
            out.write(json.dumps(scored, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
