"""Skill-extraction eval harness: base vs fine-tuned macro-F1 on the holdout split.

Smoke mode is fully mocked (no model, no network) so CI is free. Live mode scores the
predictions written by ``colab/train_qlora.py``. Pass: holdout ΔF1 >= +0.10 over base.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from lora_finetune.baseline import dictionary_predictions, to_row
from lora_finetune.metrics import parse_skills_json, precision_recall_f1

ROOT = Path(__file__).parent
RESULTS_PATH = ROOT / "results.json"
SMOKE_RESULTS_PATH = ROOT / "results.smoke.json"
SYSTEMS = ("base", "base_fewshot", "finetuned")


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


def score(preds: list[set[str]], golds: list[set[str]]) -> dict:
    per_row = [precision_recall_f1(p, g) for p, g in zip(preds, golds, strict=True)]
    n = len(per_row)
    return {
        "precision": round(sum(r[0] for r in per_row) / n, 4),
        "recall": round(sum(r[1] for r in per_row) / n, 4),
        "f1": round(sum(r[2] for r in per_row) / n, 4),
    }


def paired_delta_ci(
    a: list[set[str]], b: list[set[str]], golds: list[set[str]], n_boot: int = 5000
) -> list[float]:
    """95% bootstrap interval for macro-F1(b) - macro-F1(a), resampling job descriptions."""
    diffs = [
        precision_recall_f1(y, g)[2] - precision_recall_f1(x, g)[2] for x, y, g in zip(a, b, golds)
    ]
    rng = random.Random(0)
    means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(n_boot))
    return [round(means[int(n_boot * 0.025)], 4), round(means[int(n_boot * 0.975)], 4)]


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _smoke_report() -> dict:
    # Mocked plumbing check: gold has both skills, base finds one, fine-tuned finds both.
    golds = ['["python", "pytorch"]']
    holdout = compare_models(
        compute_macro_f1(['["python"]'], golds), compute_macro_f1(['["python", "pytorch"]'], golds)
    )
    return {"holdout": holdout, "pass": holdout["pass"], "smoke": True}


def _live_report(predictions: Path, data_dir: Path) -> dict:
    rows = _read_jsonl(predictions)
    train, val, test = (
        [to_row(ex) for ex in _read_jsonl(data_dir / f"{split}.jsonl")]
        for split in ("train", "val", "test")
    )
    golds = [set(r["gold"]) for r in rows]
    if golds != [g for _, g in test]:
        raise RuntimeError("predictions do not line up with the holdout split; re-run inference")

    preds = {s: [parse_skills_json(r[s]) for r in rows] for s in SYSTEMS}
    preds["dictionary"], min_count = dictionary_predictions(train, val, test)
    systems = {name: score(p, golds) for name, p in preds.items()}
    for name in SYSTEMS:
        systems[name]["unparseable"] = sum("[" not in r[name] or "]" not in r[name] for r in rows)
    systems["dictionary"]["min_count"] = min_count

    holdout = compare_models(systems["base"]["f1"], systems["finetuned"]["f1"])
    return {
        "holdout": holdout,
        "n_test": len(rows),
        "n_train": len(train),
        "systems": systems,
        "finetuned_delta_ci95": {
            other: paired_delta_ci(preds[other], preds["finetuned"], golds)
            for other in ("base", "base_fewshot", "dictionary")
        },
        "pass": holdout["pass"],
        "smoke": False,
    }


def run_eval(
    smoke: bool = False,
    predictions: Path | None = None,
    data_dir: Path = Path("data/processed"),
) -> dict:
    if smoke:
        report, path = _smoke_report(), SMOKE_RESULTS_PATH
    elif predictions is None:
        raise RuntimeError(
            "Full eval requires a trained adapter and real base/fine-tuned predictions; "
            "run colab/run.sh first, then pass --predictions."
        )
    else:
        report, path = _live_report(predictions, data_dir), RESULTS_PATH
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    try:
        report = run_eval(args.smoke, args.predictions, args.data)
    except RuntimeError as exc:
        print(json.dumps({"pass": False, "smoke": args.smoke, "error": str(exc)}, indent=2))
        return 1
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
