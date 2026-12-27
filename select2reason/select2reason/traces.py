from __future__ import annotations

import re


THINK_PATTERN = re.compile(r"<think>(.*?)</think>", flags=re.IGNORECASE | re.DOTALL)


def extract_reasoning_trace(response: str) -> str:
    matches = THINK_PATTERN.findall(response)
    return matches[-1].strip() if matches else response.strip()


def split_steps(trace: str, strategy: str = "paragraph") -> list[str]:
    if strategy == "line":
        pieces = trace.splitlines()
    elif strategy == "paragraph":
        pieces = re.split(r"(?:\r?\n)\s*(?:\r?\n)+", trace)
        if len(pieces) == 1:
            pieces = trace.splitlines()
    elif strategy == "sentence":
        pieces = re.split(r"(?<=[.!?。！？])\s+", trace)
    else:
        raise ValueError(f"unknown step strategy: {strategy}")
    return [piece.strip() for piece in pieces if piece.strip()]


def deduplicate_steps(steps: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for step in steps:
        if step not in seen:
            seen.add(step)
            result.append(step)
    return result


def normalized_trace_length(response: str, strategy: str = "paragraph") -> int:
    trace = extract_reasoning_trace(response)
    return len(deduplicate_steps(split_steps(trace, strategy)))

