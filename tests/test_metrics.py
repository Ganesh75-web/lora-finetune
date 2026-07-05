from lora_finetune.metrics import parse_skills_json, precision_recall_f1


def test_parse_skills_json():
    assert parse_skills_json('["Python", "sql"]') == {"python", "sql"}


def test_parse_skills_json_extracts_from_text():
    # Models sometimes wrap output in prose — pull the JSON array out.
    assert parse_skills_json('Here you go: ["python", "aws"]') == {"python", "aws"}


def test_parse_skills_json_garbage():
    assert parse_skills_json("no json here") == set()


def test_f1_perfect():
    _, _, f1 = precision_recall_f1({"python", "sql"}, {"python", "sql"})
    assert f1 == 1.0


def test_f1_partial():
    p, r, f1 = precision_recall_f1({"python", "aws"}, {"python", "sql"})
    assert p == 0.5
    assert r == 0.5
    assert f1 == 0.5


def test_f1_empty_both():
    _, _, f1 = precision_recall_f1(set(), set())
    assert f1 == 1.0
