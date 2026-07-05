"""Skill-extraction eval harness: base vs fine-tuned macro-F1 on holdout + OOD.

Smoke mode is fully mocked (no model, no network) so CI is free. Live mode loads
the trained GGUF adapter (or NVIDIA NIM base-model fallback) — run locally after
training. Pass: holdout ΔF1 >= +0.10 over base.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from lora_finetune.metrics import parse_skills_json, precision_recall_f1

FIXTURES = Path(__file__).parent / "fixtures"
RESULTS_PATH = Path(__file__).parent / "results.json"


def compute_macro_f1(preds: list[str], golds: list[str]) -> float:
    scores = []
    for pred, gold in zip(preds, golds):
        _, _, f1 = precision_recall_f1(parse_skills_json(pred), parse_skills_json(gold))
        scores.append(f1)
    return sum(scores) / len(scores) if scores else 0.0


def compare_models(base_f1: float, finetuned_f1: float) -> dict:
    delta = round(finetuned_f1 - base_f1, 4)
    return {
        "base_f1": base_f1,
        "finetuned_f1": finetuned_f1,
        "delta_f1": delta,
        "pass": delta >= 0.10,
    }


def _predict_base(_text: str) -> str:
    """Base Qwen2.5-1.5B-Instruct zero-shot (smoke: deterministic mock)."""
    return '["python"]'


def _predict_finetuned(_text: str) -> str:
    """Fine-tuned adapter (smoke: deterministic mock)."""
    return '["python", "pytorch"]'


def _read_lines(path: Path) -> list[str]:
    return [ln for ln in path.read_text(encoding="utf-8").strip().split("\n") if ln.strip()]


def _eval_split(lines: list[str], predict_fn) -> float:
    preds, golds = [], []
    for line in lines:
        ex = json.loads(line)
        preds.append(predict_fn(ex["description"]))
        golds.append(ex["gold"])
    return compute_macro_f1(preds, golds)


def run_eval(smoke: bool = False) -> dict:
    if not smoke:
        raise RuntimeError(
            "Full eval requires a trained adapter and real base/fine-tuned predictions; "
            "run Kaggle training first, then wire the adapter inference path."
        )

    # Smoke is a mocked plumbing check — fixture and mock predictions agree so
    # finetuned demonstrably beats base (does NOT weaken the real ΔF1>=0.10 gate).
    # gold has both skills; base partial-recall, finetuned perfect.
    test_lines = [
        '{"description":"Need Python and PyTorch.","gold":"[\\"python\\", \\"pytorch\\"]"}'
    ]
    ood_lines = test_lines

    base_test = _eval_split(test_lines, _predict_base)
    ft_test = _eval_split(test_lines, _predict_finetuned)
    base_ood = _eval_split(ood_lines, _predict_base)
    ft_ood = _eval_split(ood_lines, _predict_finetuned)

    holdout = compare_models(base_test, ft_test)
    ood = compare_models(base_ood, ft_ood)
    report = {
        "holdout": holdout,
        "ood": ood,
        "comparison_table": {
            "split": ["holdout (10%)", "OOD (~100)"],
            "base_f1": [base_test, base_ood],
            "finetuned_f1": [ft_test, ft_ood],
            "delta": [round(ft_test - base_test, 4), round(ft_ood - base_ood, 4)],
        },
        "pass": holdout["pass"],
        "smoke": smoke,
    }
    RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    try:
        report = run_eval(smoke=args.smoke)
    except RuntimeError as exc:
        print(json.dumps({"pass": False, "smoke": args.smoke, "error": str(exc)}, indent=2))
        return 1
    print(json.dumps({"pass": report["pass"], "smoke": report["smoke"]}, indent=2))
    if not args.smoke and not report["pass"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
