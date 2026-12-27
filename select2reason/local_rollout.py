from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterator

import torch


DEFAULT_SYSTEM_PROMPT = (
    "Do not reason or think step by step. Answer immediately. Your entire response must be "
    "exactly one line in the form \\boxed{FINAL_ANSWER}. Do not restate the problem, "
    "explain, or show any work."
)
DIRECT_SUFFIX = (
    "\n\nDo not reason or think step by step. Answer immediately with exactly one line: "
    "\\boxed{FINAL_ANSWER}. Do not include reasoning, explanation, or a restatement of "
    "the problem."
)


def first_boxed_answer(text: str) -> tuple[str, bool]:
    match = re.search(r"\\boxed\s*\{", text)
    if match is None:
        return text.strip(), False
    depth = 1
    for index in range(match.end(), len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[match.start() : index + 1].strip(), True
    return text.strip(), False


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_number}: expected an object")
                yield value


def completed_ids(path: Path, id_field: str, rollouts: int) -> set[str]:
    if not path.exists():
        return set()
    completed: set[str] = set()
    for record in read_jsonl(path):
        identifier = str(record[id_field])
        if identifier in completed:
            raise ValueError(f"duplicate completed id {identifier!r}")
        outputs = record.get("rollouts")
        if not isinstance(outputs, list) or len(outputs) != rollouts:
            raise ValueError(f"incomplete rollout record for {identifier!r}")
        completed.add(identifier)
    return completed


def batches(records: list[dict[str, Any]], size: int) -> Iterator[list[dict[str, Any]]]:
    for offset in range(0, len(records), size):
        yield records[offset : offset + size]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate resumable local Qwen rollouts")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--question-field", default="problem")
    parser.add_argument("--id-field", default="uuid")
    parser.add_argument("--rollouts", default=4, type=int)
    parser.add_argument("--batch-size", default=1, type=int)
    parser.add_argument("--temperature", default=0.6, type=float)
    parser.add_argument("--top-p", default=0.95, type=float)
    parser.add_argument("--max-new-tokens", default=64, type=int)
    parser.add_argument("--max-prompt-tokens", default=4096, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--template", choices=("tokenizer", "default"), default="tokenizer")
    return parser.parse_args()


def format_default_prompt(
    tokenizer: Any,
    system_prompt: str,
    question: str,
) -> str:
    eos = tokenizer.eos_token
    if not eos:
        raise ValueError("default template requires an EOS token")
    return (
        f"System: {system_prompt}{eos}\n"
        f"Human: What is 2+2?{DIRECT_SUFFIX}{eos}\n"
        f"Assistant:\\boxed{{4}}{eos}\n"
        f"Human: {question}{DIRECT_SUFFIX}{eos}\n"
        "Assistant:"
    )


def main() -> None:
    args = parse_args()
    if args.rollouts < 1 or args.batch_size < 1 or args.max_new_tokens < 1:
        raise ValueError("rollouts, batch-size, and max-new-tokens must be positive")

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=True
    )
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        quantization_config=quantization,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model.eval()

    done = completed_ids(args.output, args.id_field, args.rollouts)
    initial_completed = len(done)
    pending = [record for record in read_jsonl(args.input) if str(record[args.id_field]) not in done]
    total = initial_completed + len(pending)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.output.exists() else "w"
    eos_ids = [tokenizer.eos_token_id]
    if args.template == "tokenizer":
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in eos_ids:
            eos_ids.append(im_end_id)

    with args.output.open(mode, encoding="utf-8", newline="\n") as handle:
        for batch_index, batch in enumerate(batches(pending, args.batch_size)):
            if args.template == "default":
                prompts = [
                    format_default_prompt(
                        tokenizer,
                        args.system_prompt,
                        str(record[args.question_field]),
                    )
                    for record in batch
                ]
            else:
                prompts = [
                    tokenizer.apply_chat_template(
                        [
                            {"role": "system", "content": args.system_prompt},
                            {
                                "role": "user",
                                "content": "What is 2+2?" + DIRECT_SUFFIX,
                            },
                            {"role": "assistant", "content": "\\boxed{4}"},
                            {
                                "role": "user",
                                "content": str(record[args.question_field]) + DIRECT_SUFFIX,
                            },
                        ],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for record in batch
                ]
            encoded = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_prompt_tokens,
            )
            encoded = {name: value.to(model.device) for name, value in encoded.items()}
            torch.manual_seed(args.seed + initial_completed + batch_index * args.batch_size)
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_new_tokens=args.max_new_tokens,
                    num_return_sequences=args.rollouts,
                    eos_token_id=eos_ids,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )
            prompt_width = encoded["input_ids"].shape[1]
            continuations = generated[:, prompt_width:]
            raw_texts = tokenizer.batch_decode(continuations, skip_special_tokens=True)
            extracted = [first_boxed_answer(text) for text in raw_texts]
            texts = [text for text, _ in extracted]
            boxed_flags = [boxed for _, boxed in extracted]
            for row_index, record in enumerate(batch):
                start = row_index * args.rollouts
                outputs = texts[start : start + args.rollouts]
                output = dict(record)
                output["rollouts"] = outputs
                output["rollout_token_lengths"] = [
                    len(tokenizer.encode(text, add_special_tokens=False)) for text in outputs
                ]
                output["rollout_boxed_extracted"] = boxed_flags[start : start + args.rollouts]
                handle.write(json.dumps(output, ensure_ascii=False) + "\n")
            handle.flush()
            done.update(str(record[args.id_field]) for record in batch)
            print(f"Completed {len(done)}/{total}", flush=True)


if __name__ == "__main__":
    main()
