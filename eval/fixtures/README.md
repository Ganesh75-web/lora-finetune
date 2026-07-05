# Eval fixtures

PLACEHOLDER samples. After training, regenerate from the real holdout split
(`data/processed/test.jsonl`) and a freshly-scraped OOD set (IDs disjoint from
all 1,483 training JDs). Each line: `{"description": "...", "gold": "[\"skill\", ...]"}`.

Live eval command (post-training): `python eval/run_eval.py` (no `--smoke`).
