from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any, Sequence


@dataclass(frozen=True)
class RankedItem:
    source_index: int
    difficulty: float
    normalized_length: int
    difficulty_rank: float
    length_rank: float
    joint_rank: float


def descending_average_ranks(values: Sequence[float | int]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: (-values[index], index))
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and values[order[end]] == values[order[position]]:
            end += 1
        average_rank = ((position + 1) + end) / 2
        for ordered_index in order[position:end]:
            ranks[ordered_index] = average_rank
        position = end
    return ranks


def rank_items(
    difficulties: Sequence[float], lengths: Sequence[int], weight: float = 0.25
) -> list[RankedItem]:
    if len(difficulties) != len(lengths):
        raise ValueError("difficulty and length arrays must have equal size")
    if not 0 <= weight <= 1:
        raise ValueError("weight must be in [0, 1]")
    difficulty_ranks = descending_average_ranks(difficulties)
    length_ranks = descending_average_ranks(lengths)
    ranked = [
        RankedItem(
            source_index=index,
            difficulty=float(difficulties[index]),
            normalized_length=int(lengths[index]),
            difficulty_rank=difficulty_ranks[index],
            length_rank=length_ranks[index],
            joint_rank=weight * difficulty_ranks[index]
            + (1 - weight) * length_ranks[index],
        )
        for index in range(len(difficulties))
    ]
    return sorted(ranked, key=lambda item: (item.joint_rank, item.source_index))


def selection_size(total: int, fraction: float | None, count: int | None) -> int:
    if count is not None:
        if count < 1:
            raise ValueError("count must be positive")
        return min(total, count)
    if fraction is None or not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    return min(total, ceil(total * fraction))


def annotate_record(record: dict[str, Any], ranked: RankedItem) -> dict[str, Any]:
    output = dict(record)
    output["select2reason"] = {
        "difficulty": ranked.difficulty,
        "normalized_trace_length": ranked.normalized_length,
        "difficulty_rank": ranked.difficulty_rank,
        "length_rank": ranked.length_rank,
        "joint_rank": ranked.joint_rank,
    }
    return output
