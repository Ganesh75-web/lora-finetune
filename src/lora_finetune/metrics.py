"""Skill-set parsing + precision/recall/F1 for the skill-extraction task."""
from __future__ import annotations

import json
import re


def parse_skills_json(text: str) -> set[str]:
    """Parse a JSON array of skills out of model output (tolerant of prose)."""
    text = text.strip()
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        text = match.group(0)
    try:
        arr = json.loads(text)
    except json.JSONDecodeError:
        return set()
    if not isinstance(arr, list):
        return set()
    return {str(s).strip().lower() for s in arr if str(s).strip()}


def precision_recall_f1(
    pred: set[str], gold: set[str]
) -> tuple[float, float, float]:
    """Return (precision, recall, f1). Both-empty is a perfect match."""
    if not pred and not gold:
        return 1.0, 1.0, 1.0
    if not pred or not gold:
        return 0.0, 0.0, 0.0
    tp = len(pred & gold)
    precision = tp / len(pred)
    recall = tp / len(gold)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1
