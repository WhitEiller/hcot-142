"""Adapt LIMOPro CIE/calculate_cie.py and CIE/cie.py to CoT2DAG.
Modified for structured deletion, fixed answer targets and log-space PIR.
See README.md for the upstream revision and scoring conventions.
"""

import argparse
import inspect
import json
import math
import re
from pathlib import Path


FINAL_MARKER = re.compile(
    r"(?:\b(?:the\s+)?(?:final\s+answer|answer|final)\b(?:\s+is)?|(?:最终)?答案(?:是|为)?)"
    r"[\s*:：]*", re.IGNORECASE
)


def canonical_answer(text):
    text = text.strip().rstrip(".。").strip()
    for left, right in [("**", "**"), ("$$", "$$"), ("$", "$"), (r"\(", r"\)"),
                        (r"\[", r"\]"), (r"\boxed{", "}"), (r"\fbox{", "}")]:
        if text.startswith(left) and text.endswith(right):
            text = text[len(left):-len(right)].strip()
    return re.sub(r"\s+", "", text)


def clean_step(text, answer):
    """Strip explicit copies of the gold answer, preserving intermediate calculations."""
    gold = canonical_answer(answer)
    kept = []
    for line in text.strip().splitlines():
        if line.strip() == "END_SOLUTION" or canonical_answer(line) == gold:
            continue
        for match in FINAL_MARKER.finditer(line):
            if canonical_answer(line[match.end():]) == gold:
                line = line[:match.start()].rstrip(" *")
                break
        for match in re.finditer(r"\\(?:boxed|fbox)\{", line):
            if canonical_answer(line[match.start():].rstrip(".。 ").rstrip("$")) == gold:
                line = line[:match.start()].rstrip(" $")
                break
        kept.append(line)
    return "\n".join(kept).strip()


def prepare_graph(item, scope):
    graph = item["reasoning_dag"]
    nodes = {node["id"]: node for node in graph["nodes"]}
    if len(nodes) != len(graph["nodes"]):
        raise ValueError("Duplicate node ID")
    question = str(item.get("question") or nodes["question"]["text"]).strip()
    answer = next((str(value).strip() for value in (
        item.get("gold_answer"), item.get("answer"), item.get("gold"),
        nodes.get("answer", {}).get("text")
    ) if value is not None and str(value).strip()), "")
    if not question or not answer:
        raise ValueError("Missing question or gold answer")

    order = {key: node["order"] for key, node in nodes.items() if node["type"] == "step"}
    if not order or len(set(order.values())) != len(order):
        raise ValueError("Expected reasoning steps with unique order")
    selected = set(order) if scope == "all" else set(graph["selected_proof"]["node_ids"])
    if not selected or not selected <= order.keys():
        raise ValueError("Invalid selected_proof.node_ids")
    children = {key: set() for key in selected}
    for edge in graph["edges"]:
        source, target = edge["source"], edge["target"]
        if source not in nodes or target not in nodes:
            raise ValueError(f"Unknown endpoint {source} -> {target}")
        if edge["relation"] in ("question_context", "supports_answer"):
            continue
        if (edge["relation"] != "direct_dependency" or source not in order
                or target not in order or order[source] >= order[target]):
            raise ValueError(f"Invalid dependency {source} -> {target}")
        if target in selected:
            if source not in selected:
                raise ValueError("selected_proof is missing a required parent")
            children[source].add(target)

    steps = {key: nodes[key]["text"].strip() for key in sorted(selected, key=order.get)}
    descendants = {}
    for key in reversed(steps):
        descendants[key] = {key}
        for child in children[key]:
            descendants[key].update(descendants[child])
    return question, answer, steps, descendants


def score_graph(item, answer_nll, scope="all"):
    """One shared full-graph baseline and one counterfactual per reasoning node."""
    question, answer, original, descendants = prepare_graph(item, scope)
    steps = {key: clean_step(text, answer) for key, text in original.items()}

    def context(removed):
        reasoning = "\n".join(text for key, text in steps.items() if text and key not in removed)
        return f"Problem:\n{question}\n\nReasoning:\n{reasoning}\n\nAnswer:\n"

    full = context(set())
    baseline, tokens = answer_nll(full, answer)
    results = {}
    for key in steps:
        removed = descendants[key]
        reduced = context(removed)
        without = baseline if reduced == full else answer_nll(reduced, answer)[0]
        delta = without - baseline
        if not math.isfinite(delta):
            raise ValueError(f"Non-finite log probability for {key}")
        results[key] = {
            "removed_ids": [node_id for node_id in steps if node_id in removed],
            "nll_without": without,
            "delta": delta,
            "N_i": -math.expm1(-max(delta, 0.0)),
        }
    return {
        "scope": scope,
        "answer_tokens": tokens,
        "nll_full": baseline,
        "cleaned_ids": [key for key in steps if steps[key] != original[key]],
        "nodes": results,
        "N": math.fsum(result["N_i"] for result in results.values()) / len(results),
    }


def make_target_scorer(model, tokenizer, max_length, metric):
    """Apply a metric to aligned logits and labels of the appended target only."""
    import torch

    supports_tail = "logits_to_keep" in inspect.signature(model.forward).parameters
    device = model.get_input_embeddings().weight.device

    @torch.inference_mode()
    def score_target(context, text):
        prefix = tokenizer.encode(context, add_special_tokens=False)
        target = tokenizer.encode(text, add_special_tokens=False)
        if not prefix or not target:
            raise ValueError("Empty context or target tokens")
        length = len(prefix) + len(target)
        if length > max_length:
            raise ValueError(f"{length} tokens exceeds limit {max_length}, refusing to truncate")
        ids = torch.tensor([prefix + target], dtype=torch.long, device=device)
        kwargs = {"logits_to_keep": len(target)} if supports_tail else {}
        logits = model(input_ids=ids[:, :-1], use_cache=False, **kwargs).logits
        return metric(logits[0, -len(target):, :], ids[0, -len(target):])

    return score_target


def make_answer_nll(model, tokenizer, max_length):
    import torch

    def mean_nll(logits, targets):
        return torch.nn.functional.cross_entropy(logits.float(), targets).item(), len(targets)

    return make_target_scorer(model, tokenizer, max_length, mean_nll)


def scoring_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("input", type=Path, help="JSONL from 02_dag/build_dag.py")
    parser.add_argument("output", type=Path, help="New scored JSONL file")
    parser.add_argument("--model", required=True, help="Student causal LM directory or HF model ID")
    parser.add_argument("--scope", choices=["all", "selected"], default="all")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-length", type=int)
    return parser


def load_student(parser, args):
    if not args.input.is_file() or args.output.exists():
        parser.error("Provide an existing input and a new output path")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = "auto" if device.startswith("cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    limit = getattr(model.config, "max_position_embeddings", None) or tokenizer.model_max_length
    if args.max_length is not None:
        limit = min(limit, args.max_length)
    return model, tokenizer, limit


def score_file(args, score_item, field, score_key):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored = skipped = 0
    with args.input.open(encoding="utf-8-sig") as source, args.output.open("x", encoding="utf-8") as out:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            try:
                result = score_item(item)
                scored += 1
            except (KeyError, ValueError) as error:
                result = {"scope": args.scope, score_key: None, "error": str(error)}
                skipped += 1
                print(f"Line {number}: {error}", flush=True)
            item[field] = {"model": args.model, **result}
            out.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            out.flush()
    print(f"Scored {scored}, skipped {skipped}")
    if skipped and not scored:
        raise SystemExit(1)


def main():
    parser = scoring_parser("Score DAG reasoning necessity with LIMOPro PIR")
    args = parser.parse_args()
    nll = make_answer_nll(*load_student(parser, args))
    score_file(args, lambda item: score_graph(item, nll, args.scope), "necessity", "N")


if __name__ == "__main__":
    main()
