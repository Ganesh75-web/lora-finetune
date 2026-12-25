import json

import pytest

from eval.run_eval import compare_models, compute_macro_f1, run_eval
from lora_finetune.data_prep import row_to_instruction


def test_compute_macro_f1():
    preds = ['["python", "sql"]', '["aws"]']
    golds = ['["Python", "SQL"]', '["gcp"]']
    f1 = compute_macro_f1(preds, golds)
    # First row perfect (1.0), second row no overlap (0.0) -> macro 0.5.
    assert 0.0 <= f1 <= 1.0
    assert f1 == 0.5


def test_compare_models_improvement():
    table = compare_models(base_f1=0.35, finetuned_f1=0.48)
    assert table["delta_f1"] == 0.13
    assert table["pass"] is True


def test_compare_models_no_improvement():
    table = compare_models(base_f1=0.40, finetuned_f1=0.45)
    assert table["delta_f1"] == 0.05
    assert table["pass"] is False


def test_live_eval_refuses_placeholder_predictions():
    with pytest.raises(RuntimeError, match="trained adapter"):
        run_eval(smoke=False)


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def _live_fixture(tmp_path, gold):
    ex = row_to_instruction(("Python and SQL", '["python", "sql"]'))
    for split in ("train", "val", "test"):
        _write_jsonl(tmp_path / f"{split}.jsonl", [ex])
    preds = tmp_path / "predictions.jsonl"
    row = {"gold": gold, "base": "none", "base_fewshot": '["sql"]'}
    row["finetuned"] = '["python", "sql"]'
    _write_jsonl(preds, [row])
    return preds


def test_live_eval_scores_real_predictions(tmp_path, monkeypatch):
    monkeypatch.setattr("eval.run_eval.RESULTS_PATH", tmp_path / "results.json")
    report = run_eval(predictions=_live_fixture(tmp_path, ["python", "sql"]), data_dir=tmp_path)
    f1 = {name: s["f1"] for name, s in report["systems"].items()}
    assert f1 == {"base": 0.0, "base_fewshot": 0.6667, "finetuned": 1.0, "dictionary": 1.0}
    assert report["systems"]["base"]["unparseable"] == 1
    assert report["pass"] is True


def test_live_eval_rejects_misaligned_predictions(tmp_path):
    with pytest.raises(RuntimeError, match="line up"):
        run_eval(predictions=_live_fixture(tmp_path, ["java"]), data_dir=tmp_path)
