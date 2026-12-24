# lora-finetune — system design

## Problem
Recruiters want evidence of model fine-tuning, not just prompting. This phase
QLoRA fine-tunes a small instruct model on 1,483 real labeled JDs to produce a
specialized skill extractor, then publishes the adapter + a CPU-servable GGUF
and runs a rigorous base-vs-finetuned eval.

## Task
Input: a job description (free text).
Output: a JSON array of lowercase skill strings.
Metric: macro-averaged per-JD F1 of extracted skill set vs `skills_json` ground truth.

## Constraints
- Low-cost infra: Colab L4 (~4 compute units per run), HF Spaces CPU-basic, HF Hub free.
- Windows dev host: heavy GPU deps (bitsandbytes/trl) don't install locally — they
  live behind the `[train]` extra and run only on the Colab VM.
- Data: jd-intel SQLite, `skills_json` column in real shape
  `{"skills": [{"name": ..., "category": ..., "requirement": ...}, ...]}` (NOT a
  bare string array — `data_prep._extract_skill_names` normalizes all three shapes).

## Architecture
```
jd-intel SQLite (1,483 labeled JDs)
   ↓ data_prep: strip HTML, split 80/10/10 (seed=42), drop train rows close to val/test
instruction JSONL  (Qwen chat template, JSON-array target)
   ↓ QLoRA on a Colab GPU (colab/run.sh → colab/train_qlora.py)
Qwen2.5-1.5B-Instruct + LoRA adapter (r=16, α=32, NF4 4-bit)
   ↓ [not done] merge_and_unload → convert_hf_to_gguf.py → llama-quantize Q4_K_M
HF Hub adapter repo + GGUF repo
   ↓ llama-cpp-python on HF Space (CPU, n_threads=4, n_ctx=2048)
live demo
```

## Model choice (DC3)
Default **Qwen2.5-1.5B-Instruct**: ~6-8 GB VRAM at 4-bit/seq-2048/batch-4, trains
~45-90 min on P100, comfortable headroom for the +10 F1 target. 3B is a stretch
goal only if the first 1.5B run finishes well under budget.

## QLoRA hyperparameter rationale
- `r=16, α=32` (α/r=2): standard sweet spot for instruction-style adaptation.
- NF4 + double-quant + bfloat16 compute: best quality/VRAM trade-off for QLoRA.
- `lr=2e-4, cosine, warmup 0.03`: TRL/PEFT community defaults for 1.5B QLoRA SFT.
- `paged_adamw_8bit`: avoids OOM on long sequences via paged optimizer state.
- 2 epochs: enough to specialize on 1.5k examples without overfit (eval_steps=200).

## Eval strategy (DC3)
- **Holdout**: 149 JDs (10% test split, never in train/val).
- **OOD (not done)**: ~50-100 fresh JDs scraped post-hoc, IDs disjoint from all 1,483 — guards
  against memorization and measures generalization to new postings.
- **Comparison**: base `Qwen2.5-1.5B-Instruct` zero-shot and 3-shot vs fine-tuned, plus a
  keyword lookup built from the training labels. The lookup is the bar that matters.
- **Pass gate**: holdout ΔF1 ≥ +0.10 over base (NOT weakened; smoke uses mocked
  predictions on a self-consistent fixture).
- **Judge**: deterministic set-F1 (no LLM-as-judge spend).

## Trade-offs
- **GGUF over raw adapter for serving**: Q4_K_M is ~1 GB for 1.5B — fits free CPU
  Spaces; llama-cpp-python gives sub-second decode. Adapter-only would need a GPU
  endpoint (not free).
- **Split deps into extras**: keeps `pip install -e ".[dev]"` Windows-safe and CI
  fast; training deps isolated to the Colab VM that actually needs them.
- **Robust skill parsing**: `_extract_skill_names` + `parse_skills_json` handle
  string-list, dict-list-with-name, and the real nested dict shape, so the same
  code works against the unit-test fixture and the production DB.

## What runs where
| Stage | Where | Gated on |
|---|---|---|
| data_prep, metrics, eval harness, ruff, pytest, eval --smoke | local + CI | nothing external |
| QLoRA training + inference (colab/run.sh) | Colab GPU | compute units |
| GGUF merge + convert (not done) | any machine | trained adapter |
| adapter + GGUF publish | HF Hub | `HF_TOKEN` |
| live demo | HF Space CPU | published GGUF |
| full holdout eval | local | predictions from the Colab run |
