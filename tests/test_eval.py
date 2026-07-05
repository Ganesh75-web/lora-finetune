import pytest

from eval.run_eval import compare_models, compute_macro_f1, run_eval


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
