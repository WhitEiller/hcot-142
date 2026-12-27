#!/usr/bin/env python3
"""Unsloth Qwen3-4B Thinking LoRA on OpenMathReasoning-mini."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--max-samples", type=int, default=5000)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=3407)
    return parser.parse_args()


def main():
    args = parse_args()
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(args.model),
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        load_in_8bit=False,
        full_finetuning=False,
        local_files_only=True,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="qwen3-thinking")
    model = FastLanguageModel.get_peft_model(
        model,
        r=32,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=32,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
        use_rslora=False,
        loftq_config=None,
    )

    parquet_path = args.dataset / "data" / "cot-00000-of-00001.parquet"
    dataset = load_dataset("parquet", data_files=str(parquet_path), split="train")
    dataset = dataset.filter(
        lambda row: bool(row["problem"].strip())
        and "<think>" in row["generated_solution"]
        and "</think>" in row["generated_solution"]
    )
    dataset = dataset.shuffle(seed=args.seed)
    if args.max_samples > 0:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))

    def format_batch(batch):
        conversations = [
            [
                {"role": "user", "content": problem},
                {"role": "assistant", "content": solution},
            ]
            for problem, solution in zip(batch["problem"], batch["generated_solution"])
        ]
        return {
            "text": [
                tokenizer.apply_chat_template(
                    conversation,
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=True,
                )
                for conversation in conversations
            ]
        }

    dataset = dataset.map(format_batch, batched=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args) | {
        "model": str(args.model.resolve()),
        "dataset": str(args.dataset.resolve()),
        "filtered_train_samples": len(dataset),
        "chat_template": "qwen3-thinking",
        "enable_thinking": True,
        "response_only_loss": True,
        "lora_rank": 32,
        "lora_alpha": 32,
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    training_args = SFTConfig(
        output_dir=str(args.output_dir / "checkpoints"),
        dataset_text_field="text",
        max_length=args.max_seq_length,
        eos_token=tokenizer.eos_token,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        warmup_ratio=0.03,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        logging_steps=1,
        save_steps=args.save_steps,
        save_total_limit=2,
        optim="adamw_8bit",
        weight_decay=0.001,
        lr_scheduler_type="cosine",
        seed=args.seed,
        data_seed=args.seed,
        bf16=True,
        fp16=False,
        report_to="none",
        packing=False,
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=training_args,
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    first_batch = next(iter(trainer.get_train_dataloader()))
    supervised_tokens = int((first_batch["labels"] != -100).sum().item())
    if supervised_tokens == 0:
        raise RuntimeError("Response-only masking produced no supervised tokens")
    print(f"Response-only mask check: {supervised_tokens} supervised tokens", flush=True)
    result = trainer.train()
    adapter_dir = args.output_dir / "final_adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    metrics = dict(result.metrics) | {
        "train_samples": len(dataset),
        "first_batch_supervised_tokens": supervised_tokens,
    }
    (args.output_dir / "train_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
