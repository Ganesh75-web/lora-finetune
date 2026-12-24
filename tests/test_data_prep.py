import json
import sqlite3
from pathlib import Path

import pytest

from lora_finetune.data_prep import (
    clean_description,
    drop_near_duplicates,
    export_jsonl,
    row_to_instruction,
    split_dataset,
)


@pytest.fixture
def mini_db(tmp_path: Path):
    db = tmp_path / "test.db"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE jobs (id INTEGER PRIMARY KEY, description TEXT, skills_json TEXT)"
    )
    con.execute(
        "INSERT INTO jobs VALUES (1, 'Need Python and PyTorch.', '[\"Python\", \"PyTorch\"]')"
    )
    # Real jd-intel shape: {"skills": [{"name": ..., "category": ...}, ...]}
    con.execute(
        "INSERT INTO jobs VALUES (2, 'LLM fine-tuning role.', "
        "'{\"skills\": [{\"name\": \"LLM\", \"category\": \"llm_genai\"}, "
        "{\"name\": \"fine-tuning\", \"category\": \"training\"}]}\')"
    )
    con.commit()
    con.close()
    return db


def test_row_to_instruction_format():
    row = ("Need Python.", '["Python", "SQL"]')
    obj = row_to_instruction(row)
    assert obj["messages"][0]["role"] == "user"
    assert "Extract all technical skills" in obj["messages"][0]["content"]
    # Impl lowercases per the prompt contract ("lowercase skill strings").
    assert "python" in obj["messages"][1]["content"]


def test_row_to_instruction_handles_real_skills_json():
    # jd-intel stores {"skills": [{"name": ...}]} — must extract names, not dict keys.
    row = (
        "Senior ML role.",
        '{"skills": [{"name": "PyTorch", "category": "x"}, {"name": "AWS"}]}',
    )
    obj = row_to_instruction(row)
    content = json.loads(obj["messages"][1]["content"])
    assert content == ["aws", "pytorch"]


def test_export_and_split(mini_db: Path, tmp_path: Path):
    out_dir = tmp_path / "processed"
    export_jsonl(mini_db, out_dir)
    train, val, test = split_dataset(out_dir / "all.jsonl", seed=42)
    assert len(train) + len(val) + len(test) == 2


def test_clean_description_strips_double_escaped_html():
    raw = "&lt;p&gt;Use &lt;b&gt;C++&lt;/b&gt; &amp;amp; Python&lt;/p&gt;&lt;li&gt;SQL&lt;/li&gt;"
    assert clean_description(raw) == "Use C++ & Python\n- SQL"


def test_clean_description_keeps_plain_text_and_comparisons():
    assert clean_description("latency < 5 ms and > 3 years of Go") == (
        "latency < 5 ms and > 3 years of Go"
    )


def _example(text: str) -> dict:
    return row_to_instruction((text, "[]"))


def test_drop_near_duplicates_removes_reposts_only():
    words = [f"word{i}" for i in range(200)]
    posting = " ".join(words)
    repost = " ".join([*words[:-1], "changed"])
    unrelated = " ".join(f"other{i}" for i in range(200))
    train = [_example(repost), _example(unrelated)]
    assert drop_near_duplicates(train, [_example(posting)]) == [_example(unrelated)]
