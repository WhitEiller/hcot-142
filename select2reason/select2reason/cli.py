from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .answers import answers_equal, extract_answer, math_verify_answers_equal
from .io import get_field, read_jsonl, write_jsonl
from .ranking import annotate_record, rank_items, selection_size
from .traces import normalized_trace_length


DEFAULT_SYSTEM_PROMPT = (
    "Do not reason or think step by step. Answer immediately. Your entire response must be "
    "exactly one line in the form \\boxed{FINAL_ANSWER}. Do not restate the problem, "
    "explain, or show any work."
)


def _rollout_once(
    endpoint: str,
    model: str,
    question: str,
    api_key: str | None,
    system_prompt: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> str:
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/v1/chat/completions",
        data=payload,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            value = json.load(response)
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"rollout server returned HTTP {error.code}: {body}") from error
    return str(value["choices"][0]["message"]["content"])


def command_rollout(args: argparse.Namespace) -> None:
    records = list(read_jsonl(args.input))
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None

    def process(item: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any]]:
        index, record = item
        question = str(get_field(record, args.question_field))
        outputs = [
            _rollout_once(
                args.endpoint,
                args.model,
                question,
                api_key,
                args.system_prompt,
                args.temperature,
                args.top_p,
                args.max_tokens,
            )
            for _ in range(args.rollouts)
        ]
        output = dict(record)
        output["rollouts"] = outputs
        return index, output

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        processed = executor.map(process, enumerate(records))
        write_jsonl(args.output, (record for _, record in processed))


def command_label(args: argparse.Namespace) -> None:
    output: list[dict[str, Any]] = []
    for record in read_jsonl(args.input):
        ground_truth = get_field(record, args.answer_field)
        rollouts = get_field(record, args.rollouts_field)
        if not isinstance(rollouts, list) or not rollouts:
            raise ValueError("rollouts field must be a non-empty list")
        predictions = []
        judgments = []
        for rollout in rollouts:
            text = rollout if isinstance(rollout, str) else get_field(rollout, args.text_field)
            predictions.append(extract_answer(str(text)))
            if args.judge == "math_verify":
                judgment = math_verify_answers_equal(str(text), ground_truth)
                if judgment is None and not args.allow_unparseable_gold:
                    raise ValueError(f"math_verify could not parse ground truth: {ground_truth!r}")
                judgments.append(bool(judgment))
            else:
                judgments.append(answers_equal(predictions[-1], ground_truth))
        correct = sum(judgments)
        labeled = dict(record)
        labeled[args.output_field] = 1.0 - correct / len(predictions)
        labeled["rollout_accuracy"] = correct / len(predictions)
        labeled["rollout_answers"] = predictions
        labeled["rollout_correctness"] = judgments
        labeled["difficulty_judge"] = args.judge
        output.append(labeled)
    write_jsonl(args.output, output)


def command_select(args: argparse.Namespace) -> None:
    records = list(read_jsonl(args.input))
    difficulties = [float(get_field(record, args.difficulty_field)) for record in records]
    lengths = [
        normalized_trace_length(str(get_field(record, args.response_field)), args.step_strategy)
        for record in records
    ]
    ranked = rank_items(difficulties, lengths, args.weight)
    count = selection_size(len(records), args.fraction, args.count)
    def annotate(item: Any) -> dict[str, Any]:
        record = dict(records[item.source_index])
        for field in args.drop_field:
            record.pop(field, None)
        return annotate_record(record, item)

    selected = [annotate(item) for item in ranked[:count]]
    write_jsonl(args.output, selected)
    if args.ranking_output:
        write_jsonl(
            args.ranking_output,
            (annotate(item) for item in ranked),
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="select2reason", description="Reproduce the Select2Reason selection pipeline"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    rollout = commands.add_parser("rollout", help="sample base-model solutions")
    rollout.add_argument("--input", required=True)
    rollout.add_argument("--output", required=True)
    rollout.add_argument("--endpoint", default="http://127.0.0.1:8000")
    rollout.add_argument("--model", required=True)
    rollout.add_argument("--question-field", default="problem")
    rollout.add_argument("--api-key-env", default=None)
    rollout.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    rollout.add_argument("--rollouts", type=int, default=4)
    rollout.add_argument("--workers", type=int, default=8)
    rollout.add_argument("--temperature", type=float, default=0.6)
    rollout.add_argument("--top-p", type=float, default=0.95)
    rollout.add_argument("--max-tokens", type=int, default=16384)
    rollout.set_defaults(handler=command_rollout)

    label = commands.add_parser("label", help="derive difficulty from rollout accuracy")
    label.add_argument("--input", required=True)
    label.add_argument("--output", required=True)
    label.add_argument("--answer-field", default="answer")
    label.add_argument("--rollouts-field", default="rollouts")
    label.add_argument("--text-field", default="text")
    label.add_argument("--output-field", default="difficulty")
    label.add_argument("--judge", choices=("exact", "math_verify"), default="exact")
    label.add_argument("--allow-unparseable-gold", action="store_true")
    label.set_defaults(handler=command_label)

    select = commands.add_parser("select", help="apply the joint ranker")
    select.add_argument("--input", required=True)
    select.add_argument("--output", required=True)
    select.add_argument("--ranking-output")
    select.add_argument("--difficulty-field", default="difficulty")
    select.add_argument("--response-field", default="solution")
    select.add_argument(
        "--step-strategy", choices=("paragraph", "line", "sentence"), default="paragraph"
    )
    size = select.add_mutually_exclusive_group()
    size.add_argument("--fraction", type=float, default=0.10)
    size.add_argument("--count", type=int)
    select.add_argument("--weight", type=float, default=0.25)
    select.add_argument("--drop-field", action="append", default=[])
    select.set_defaults(handler=command_select)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    args.handler(args)


if __name__ == "__main__":
    main()
