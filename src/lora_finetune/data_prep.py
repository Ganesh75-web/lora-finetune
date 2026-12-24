"""SQLite -> instruction JSONL for QLoRA skill extraction.

Robust to all three ``skills_json`` shapes seen in the wild:
  * ``["Python", "PyTorch"]``                       — list of strings (task spec)
  * ``[{"name": "Python"}, ...]``                   — list of dicts with ``name``
  * ``{"skills": [{"name": "LLM", ...}, ...]}``  — real jd-intel format
"""
from __future__ import annotations

import html
import json
import random
import re
import sqlite3
from pathlib import Path

PROMPT_TEMPLATE = (
    "You are a job-description skill extractor.\n"
    "Extract all technical skills, tools, frameworks, and platforms "
    "mentioned in the job description below.\n"
    "Return ONLY a JSON array of lowercase skill strings. No explanation.\n"
    "\n"
    "Job description:\n"
    "{description}"
)


def clean_description(text: str) -> str:
    """Strip the (often double-escaped) HTML that job boards return.

    Raw postings run ~2,100 tokens, half of it markup, which pushed the label past the
    training context window for most rows.
    """
    for _ in range(3):
        unescaped = html.unescape(text)
        if unescaped == text:
            break
        text = unescaped
    text = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", text)
    text = re.sub(r"(?i)<li\b[^>]*>", "\n- ", text)
    text = re.sub(r"(?i)<br\s*/?>|</(p|div|h\d|ul|ol|li|tr)>", "\n", text)
    text = re.sub(r"</?[a-zA-Z][^>]*>", " ", text)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    return re.sub(r"\s*\n\s*", "\n", text).strip()


def _shingles(text: str, k: int = 8) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + k]) for i in range(max(1, len(words) - k + 1))}


def drop_near_duplicates(
    train: list[dict], heldout: list[dict], threshold: float = 0.5
) -> list[dict]:
    """Remove training rows whose posting is nearly the same as a held-out one.

    Companies repost the same job, so a random split leaks. Held-out rows are never touched.
    """
    held = [_shingles(ex["messages"][0]["content"]) for ex in heldout]
    kept = []
    for ex in train:
        own = _shingles(ex["messages"][0]["content"])
        if all(len(own & h) <= threshold * len(own | h) for h in held):
            kept.append(ex)
    return kept


def _extract_skill_names(parsed: object) -> list[str]:
    """Pull skill name strings out of any of the supported shapes."""
    if isinstance(parsed, dict):
        # {"skills": [...]} -> recurse on the value; fall back to a top-level "name".
        skills = parsed.get("skills")
        if skills is not None:
            return _extract_skill_names(skills)
        if "name" in parsed:
            return _extract_skill_names([parsed])
        return []
    if not isinstance(parsed, list):
        return []
    out: list[str] = []
    for item in parsed:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict) and "name" in item:
            name = item["name"]
            if isinstance(name, str):
                out.append(name)
    return out


def row_to_instruction(row: tuple) -> dict:
    description, skills_json = row[0], row[1]
    parsed = json.loads(skills_json)
    skills = _extract_skill_names(parsed)
    normalized = sorted({s.strip().lower() for s in skills if s and s.strip()})
    prompt = PROMPT_TEMPLATE.format(description=clean_description(description))
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": json.dumps(normalized)},
        ]
    }


def export_jsonl(db_path: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    rows = con.execute(
        "SELECT description, skills_json FROM jobs "
        "WHERE skills_json IS NOT NULL AND description IS NOT NULL"
    ).fetchall()
    con.close()
    all_path = out_dir / "all.jsonl"
    with all_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row_to_instruction(row)) + "\n")
    return all_path


def split_dataset(
    all_path: Path, seed: int = 42
) -> tuple[list[dict], list[dict], list[dict]]:
    lines = all_path.read_text(encoding="utf-8").strip().split("\n")
    items = [json.loads(line) for line in lines if line.strip()]
    rng = random.Random(seed)
    rng.shuffle(items)
    n = len(items)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    train = items[:n_train]
    val = items[n_train : n_train + n_val]
    test = items[n_train + n_val :]
    return train, val, test


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="jd-intel SQLite -> instruction JSONL")
    parser.add_argument(
        "--db",
        default=r"C:\Users\vardh\Desktop\jd-intel\jd_intel.db",
        help="Path to jd-intel SQLite DB",
    )
    parser.add_argument("--out", default="data/processed", help="Output dir")
    args = parser.parse_args()
    out = Path(args.out)
    all_path = export_jsonl(Path(args.db), out)
    train, val, test = split_dataset(all_path)
    n_before = len(train)
    train = drop_near_duplicates(train, val + test)
    print(f"dropped {n_before - len(train)} train rows that near-duplicate val/test")
    for name, data in [("train", train), ("val", val), ("test", test)]:
        p = out / f"{name}.jsonl"
        p.write_text("\n".join(json.dumps(x) for x in data) + "\n", encoding="utf-8")
        print(f"{name}: {len(data)} rows -> {p}")


if __name__ == "__main__":
    main()
