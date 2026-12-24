# lora-finetune — QLoRA JD skill extractor

[![CI](https://github.com/vardhineediganesh877-ui/lora-finetune/actions/workflows/ci.yml/badge.svg)](https://github.com/vardhineediganesh877-ui/lora-finetune/actions/workflows/ci.yml)
[![repo](https://img.shields.io/badge/repo-vardhineediganesh877--ui%2Flora--finetune-blue)](https://github.com/vardhineediganesh877-ui/lora-finetune)

QLoRA fine-tune of **Qwen2.5-1.5B-Instruct** to pull technical skills out of job descriptions,
tested against the cheap alternative: a keyword lookup.

**Result: fine-tuning worked, and keyword lookup still won.** The fine-tuned model went from 0.12
to 0.71 F1, clearing its +0.10 target. A lookup table built from the same training labels
scored 0.88. For this task and these labels, I would ship the lookup.

## Results

149 held-out job descriptions, macro-averaged F1 per posting:

| System | Precision | Recall | F1 |
|---|---:|---:|---:|
| Qwen 1.5B, zero-shot | 0.11 | 0.21 | 0.12 |
| Qwen 1.5B, 3 examples in the prompt | 0.12 | 0.17 | 0.13 |
| **Qwen 1.5B, fine-tuned** | 0.76 | 0.70 | **0.71** |
| **Keyword lookup** | 0.97 | 0.84 | **0.88** |

The fine-tuned model trails the lookup by 0.14 to 0.22 F1 (95% bootstrap interval). This is one
training run with one seed. Full numbers: [eval/results.json](eval/results.json).

**Why the lookup wins.** The labels come from the jd-intel pipeline, which matches a fixed skill
list and asks an LLM (GLM-4.6 by default) only for what the list missed. The model was mostly learning to copy a
lookup table. On the 138 test labels that were *not* on that list, where a model should earn its
keep, it found 10.

**The untrained baselines are understated.** Greedy decoding ran without Qwen's default repetition
penalty, and the untrained model often looped until it was cut off. Giving it credit for partial
output moves it to 0.11 (zero-shot) and 0.17 (few-shot), against 0.72 for the fine-tuned model, so
the conclusion holds. Treat the exact gap as approximate.

## Two data bugs found before training

- **61% of training examples would have lost some or all of their answer.** Postings were stored as escaped HTML at about 2,100
  tokens each, and the answer came last, so the planned 2,048-token limit cut into it in 720 of 1,186 rows.
  Stripping the markup halves the length, and long postings now lose their own tail instead.
- **The test set leaked.** Companies repost jobs, and 15 of 149 test postings were near-copies of
  training ones. 156 training rows that closely matched a validation or test posting were removed,
  leaving 1,030. The test set did not change.

## What would make the model worth it
Better labels, not a bigger model: a few hundred postings labelled without the skill list and
checked by hand, scored on the skills a lookup cannot know in advance.

## Architecture
```
jd-intel SQLite (1,483 job descriptions)
  → data_prep (strip HTML, 80/10/10 split, drop near-duplicates of val/test)
  → colab/train_qlora.py (4-bit NF4, LoRA r=16, loss on the answer only)
  → adapter + predictions for base, few-shot and fine-tuned
  → eval/run_eval.py (scores them next to the keyword lookup, with bootstrap intervals)
```

## Skills demonstrated (mapped to JD-corpus demand)

| Skill | Demand % (1,483 AI/ML JDs) | Where in this repo |
|---|---|---|
| fine-tuning | 11% genai | `recipes/qlora-skills.yaml`, `colab/train_qlora.py` |
| PyTorch | 11% overall · 17% aiml | `colab/train_qlora.py` (transformers/PEFT) |
| HF transformers | core ML | `colab/train_qlora.py` |
| PEFT / LoRA | fine-tuning stack | LoRA config r=16 α=32, NF4 4-bit |
| datasets & eval | ML engineering | `src/lora_finetune/data_prep.py`, `eval/` |
| LLM | 23% | Qwen2.5-Instruct fine-tune |
| CI/CD · Docker | 13% | `.github/workflows/ci.yml`, `Dockerfile` |

## Run locally
```powershell
pip install -e ".[dev]"                       # CPU-only, Windows-safe
python -m lora_finetune.data_prep --db PATH/TO/jd_intel.db   # -> data/processed/*.jsonl
python -m pytest -q                           # data prep, baseline, metrics, eval
python eval/run_eval.py --smoke               # checks the scorer on made-up data
```

## Reproduce the training
Needs a signed-in [Colab CLI](https://github.com/googlecolab/google-colab-cli) in Linux or WSL.
```bash
bash colab/run.sh outputs/colab-l4 L4 120        # smoke run, training, inference
python eval/run_eval.py --predictions outputs/colab-l4/predictions.jsonl
```
Training took 44 minutes on an L4 and inference another 32, about 4 compute units in all. The
runner stops the GPU when it finishes or fails, and after 120 minutes regardless. See `DESIGN.md`.

## How it was built (agent-driven note)
Built by Claude Code via TDD micro-steps. Heavy GPU deps (bitsandbytes/peft) are
isolated behind the `[train]` extra so local + CI stay Windows-safe and free.
Skill parsing is robust to the real jd-intel `{"skills":[{"name":...}]}` shape
plus the bare-array forms.
