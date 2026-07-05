import json
import sqlite3
from pathlib import Path

import pytest

from lora_finetune.data_prep import (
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
