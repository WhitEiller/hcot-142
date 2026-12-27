from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation


def extract_last_boxed(text: str) -> str | None:
    starts = list(re.finditer(r"\\boxed\s*\{", text))
    if not starts:
        return None
    start = starts[-1].end()
    depth = 1
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start:index]
    return None


def extract_answer(text: str) -> str:
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed
    matches = re.findall(
        r"(?:final answer|answer|答案)\s*(?:is|为|是)?\s*[:：]?\s*([^\n]+)",
        text,
        flags=re.IGNORECASE,
    )
    return matches[-1] if matches else text.strip().splitlines()[-1] if text.strip() else ""


def normalize_answer(answer: object) -> str:
    value = str(answer).strip()
    value = value.replace("$", "").replace("\\,", "").replace(" ", "")
    value = value.rstrip("。.,;；")
    if value.startswith("{") and value.endswith("}"):
        value = value[1:-1]
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", value):
        try:
            return str(Decimal(value).normalize())
        except InvalidOperation:
            pass
    return value.casefold()


def answers_equal(candidate: object, ground_truth: object) -> bool:
    return normalize_answer(candidate) == normalize_answer(ground_truth)


def math_verify_answers_equal(candidate: object, ground_truth: object) -> bool | None:
    try:
        from math_verify import parse, verify
    except ImportError as error:
        raise RuntimeError(
            "math_verify is required for --judge math_verify; use an existing environment "
            "that provides it"
        ) from error
    gold_text = str(ground_truth).strip()
    gold = parse(gold_text)
    if not gold:
        gold = parse(r"\boxed{" + gold_text + "}")
    if not gold:
        return None
    prediction = parse(str(candidate))
    if not prediction:
        return False
    return bool(verify(gold, prediction))
