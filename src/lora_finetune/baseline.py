"""Keyword-lookup baseline: the cheap alternative the fine-tuned model has to justify itself to."""
from __future__ import annotations

import json
import re
from collections import Counter

from lora_finetune.metrics import precision_recall_f1

Row = tuple[str, set[str]]


def to_row(example: dict) -> Row:
    """Instruction example -> (lowercased job description, gold skills)."""
    user, assistant = (m["content"] for m in example["messages"])
    return user.split("Job description:\n", 1)[1].lower(), set(json.loads(assistant))


def _predict(text: str, patterns: list[tuple[str, re.Pattern[str]]]) -> set[str]:
    return {skill for skill, pattern in patterns if pattern.search(text)}


def _macro_f1(rows: list[Row], patterns: list[tuple[str, re.Pattern[str]]]) -> float:
    return sum(precision_recall_f1(_predict(t, patterns), g)[2] for t, g in rows) / len(rows)


def dictionary_predictions(
    train: list[Row],
    val: list[Row],
    test: list[Row],
    min_counts: tuple[int, ...] = (1, 2, 3, 5, 8, 12, 20),
) -> tuple[list[set[str]], int]:
    """Match skills seen in training labels; the frequency cut-off is picked on val, not test."""
    counts = Counter(skill for _, gold in train for skill in gold)
    compiled = {s: re.compile(rf"(?<!\w){re.escape(s)}(?!\w)") for s in counts}

    def patterns(min_count: int) -> list[tuple[str, re.Pattern[str]]]:
        return [(s, compiled[s]) for s, c in counts.items() if c >= min_count]

    best = max(min_counts, key=lambda m: _macro_f1(val, patterns(m)))
    return [_predict(text, patterns(best)) for text, _ in test], best
