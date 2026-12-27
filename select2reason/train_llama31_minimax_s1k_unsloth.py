#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only
import torch
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer


USER_HEADER = "<|start_header_id|>user<|end_header_id|>\n\n"
ASSISTANT_HEADER = "<|start_header_id|>assistant<|end_header_id|>\n\n"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--eval-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-num-proc", type=int, default=4)
    parser.add_argument("--resume-from-checkpoint")
    return parser.parse_args()


def select_independent_pad_token(tokenizer):
    if tokenizer.pad_token_id is not None and tokenizer.pad_token_id != tokenizer.eos_token_id:
        return
    vocabulary = tokenizer.get_vocab()
    for index in range(256):
        candidate = f"<|reserved_special_token_{index}|>"
        candidate_id = vocabulary.get(candidate)
        if candidate_id is not None and candidate_id != tokenizer.eos_token_id:
            tokenizer.pad_token = candidate
            return
    raise RuntimeError("No existing reserved token is available for an independent PAD token")


def normalize_conversation(conversation):
    role_map = {"human": "user", "gpt": "assistant", "user": "user", "assistant": "assistant"}
    messages = []
    for message in conversation:
        role = role_map.get(str(message.get("from", message.get("role", ""))))
        content = str(message.get("value", message.get("content", ""))).strip()
        if role is None or not content:
            raise ValueError(f"Invalid conversation message: {message}")
        messages.append({"role": role, "content": content})
    if [message["role"] for message in messages] != ["user", "assistant"]:
        raise ValueError(f"Expected one user/assistant turn, received: {messages}")
    return messages


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")
    select_independent_pad_token(tokenizer)
    if tokenizer.eos_token != "<|eot_id|>":
        raise RuntimeError(f"Unexpected Llama-3.1 EOS token: {tokenizer.eos_token!r}")
    if tokenizer.eos_token_id == tokenizer.pad_token_id:
        raise RuntimeError("EOS and PAD token IDs must differ")
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.eos_token_id = tokenizer.eos_token_id
        model.generation_config.pad_token_id = tokenizer.pad_token_id

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
        use_rslora=True,
        loftq_config=None,
    )

    datasets = load_dataset(
        "json",
        data_files={"train": str(args.train_file), "validation": str(args.eval_file)},
    )

    def format_examples(batch):
        texts = []
        for conversation in batch["conversations"]:
            messages = normalize_conversation(conversation)
            texts.append(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
        return {"text": texts}

    datasets = datasets.map(
        format_examples,
        batched=True,
        num_proc=args.dataset_num_proc,
        desc="Applying the Unsloth Llama-3.1 template",
    )
    first_text = datasets["train"][0]["text"]
    first_ids = tokenizer(first_text, add_special_tokens=False)["input_ids"]
    if not first_ids or first_ids[-1] != tokenizer.eos_token_id:
        raise RuntimeError("Formatted training example does not end with the EOS token")

    use_bf16 = torch.cuda.is_bf16_supported()
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        args=SFTConfig(
            output_dir=str(args.output_dir),
            dataset_text_field="text",
            eos_token=tokenizer.eos_token,
            max_length=args.max_seq_length,
            packing=False,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            warmup_steps=38,
            weight_decay=0.01,
            optim="adamw_8bit",
            lr_scheduler_type="cosine",
            bf16=use_bf16,
            fp16=not use_bf16,
            logging_steps=5,
            logging_first_step=True,
            save_strategy="epoch",
            save_total_limit=2,
            eval_strategy="epoch",
            dataset_num_proc=args.dataset_num_proc,
            dataloader_num_workers=0,
            seed=args.seed,
            data_seed=args.seed,
            report_to="none",
        ),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part=USER_HEADER,
        response_part=ASSISTANT_HEADER,
        num_proc=args.dataset_num_proc,
    )

    masked_example = trainer.train_dataset[0]
    labels = masked_example["labels"]
    supervised_positions = [index for index, label in enumerate(labels) if label != -100]
    if not supervised_positions:
        raise RuntimeError("Response-only masking removed all labels")
    if labels[supervised_positions[-1]] != tokenizer.eos_token_id:
        raise RuntimeError("The assistant EOS token was masked from the loss")

    trainable, total = model.get_nb_trainable_parameters()
    run_config = {
        **vars(args),
        "train_file": str(args.train_file.resolve()),
        "eval_file": str(args.eval_file.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "template": "unsloth llama-3.1",
        "assistant_only_loss": True,
        "train_rows": len(datasets["train"]),
        "eval_rows": len(datasets["validation"]),
        "trainable_parameters": trainable,
        "total_parameters": total,
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "first_example_tokens": len(first_ids),
        "first_example_supervised_tokens": len(supervised_positions),
        "bf16": use_bf16,
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(run_config, ensure_ascii=False, indent=2, default=str))

    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    final_adapter = args.output_dir / "final_adapter"
    trainer.save_model(str(final_adapter))
    tokenizer.save_pretrained(str(final_adapter))
    trainer.save_metrics("train", result.metrics)
    trainer.save_state()
    metrics = trainer.evaluate()
    trainer.save_metrics("eval", metrics)


if __name__ == "__main__":
    main()
