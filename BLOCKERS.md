# Status — lora-finetune

**2026-12-24: trained and evaluated. Not published.** The Kaggle GPU block was cleared by training
on Colab. The +0.10 F1 gate passes, but a keyword lookup beats the model; see
[README](README.md#results).

## Decide before publishing
Publishing the adapter as a "skill extractor" would oversell it. The case study is the useful part.

## Only if the adapter is published
1. Merge, convert to GGUF Q4_K_M, and upload adapter + GGUF to HF Hub. Needs `HF_TOKEN`.
2. Fix `space/app.py` first: its prompt differs from the one used in training, and its repo name
   (`vardh/...`) differs from the planned `wargunashes/...`.

## Not done
- **Out-of-distribution eval.** The planned set of fresh postings was never collected;
  `eval/fixtures/*.jsonl` are placeholders.

## Known issue
- GitHub Actions did not run on this account when last checked (2026-07-06), so the CI badge may
  show "no status".
