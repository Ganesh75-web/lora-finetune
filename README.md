# lora-finetune — QLoRA JD skill extractor

[![CI](https://github.com/vardhineediganesh877-ui/lora-finetune/actions/workflows/ci.yml/badge.svg)](https://github.com/vardhineediganesh877-ui/lora-finetune/actions/workflows/ci.yml)
[![repo](https://img.shields.io/badge/repo-vardhineediganesh877--ui%2Flora--finetune-blue)](https://github.com/vardhineediganesh877-ui/lora-finetune)
[![Adapter](https://img.shields.io/badge/%F0%9F%A4%97%20Adapter-blocked%20(Kaggle%20GPU%20quota)-lightgrey)](https://huggingface.co/wargunashes/qwen2.5-1.5b-jd-skills-lora)
[![GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-blocked%20(Kaggle%20GPU%20quota)-lightgrey)](https://huggingface.co/wargunashes/qwen2.5-1.5b-jd-skills-gguf)

QLoRA fine-tunes **Qwen2.5-1.5B-Instruct** on 1,483 labeled JDs from
[jd-intel](../..) for skill extraction. Publishes a LoRA adapter + merged
**GGUF Q4_K_M** to HF Hub, with a live CPU demo via `llama-cpp-python`.

> **Status:** code, data prep, eval harness, recipe, and the GitHub repo are
> complete. The training → publish → live-eval chain is **gated on Kaggle GPU**:
> a 2026-07-06 probe (`enable_gpu:true` kernel returned `torch 2.10.0+cpu`,
> `cuda_available:false`) confirmed no GPU is currently granted to the account
> (quota/access). See [`BLOCKERS.md`](BLOCKERS.md).

## What it does
Takes a job description, returns a JSON array of technical skills. The local
package handles data prep (SQLite → instruction JSONL) and the base-vs-finetuned
F1 eval harness; training runs on Kaggle GPU.

## Architecture
```
jd-intel SQLite (1,483 JDs)
  → data_prep (80/10/10 split, robust skills_json parsing)
  → instruction JSONL (Qwen chat template)
  → Kaggle QLoRA (manual: kaggle/notebook_template.py; forge not built)
  → merge + GGUF Q4_K_M convert
  → HF Hub adapter + GGUF
  → HF Space inference (llama-cpp-python, CPU)
```

## Skills demonstrated (mapped to JD-corpus demand)

| Skill | Demand % (1,483 AI/ML JDs) | Where in this repo |
|---|---|---|
| fine-tuning | 11% genai | `recipes/qlora-skills.yaml`, `kaggle/notebook_template.py` |
| PyTorch | 11% overall · 17% aiml | training stack (transformers/PEFT) |
| HF transformers | core ML | `kaggle/notebook_template.py` |
| PEFT / LoRA | fine-tuning stack | LoRA config r=16 α=32, NF4 4-bit |
| datasets & eval | ML engineering | `src/lora_finetune/data_prep.py`, `eval/` |
| LLM | 23% | Qwen2.5-Instruct fine-tune |
| CI/CD · Docker | 13% | `.github/workflows/ci.yml`, `Dockerfile` |

## Eval results
Pass gate: holdout **ΔF1 ≥ +0.10** over base zero-shot. See
[eval/results.json](eval/results.json) (smoke currently; live numbers land after
the Kaggle training run).

## Run locally
```powershell
pip install -e ".[dev]"                       # CPU-only, Windows-safe
python -m lora_finetune.data_prep             # SQLite -> data/processed/*.jsonl
python -m pytest -q                           # data_prep + metrics + eval unit tests
python eval/run_eval.py --smoke               # mocked harness, zero spend
```

## Training (Kaggle GPU — manual)
```powershell
# forge is NOT built for this portfolio — run the Kaggle notebook directly:
#   1. upload kaggle/notebook_template.py + data/processed/*.jsonl to a Kaggle kernel
#   2. run on P100/T4 (~2-4h) -> adapter -> outputs/qlora-skills/adapter
#   3. merge + convert_hf_to_gguf.py + llama-quantize Q4_K_M  (cells in the plan)
#   4. huggingface_hub upload adapter + GGUF to the target repos
```
Needs `HF_TOKEN` + Kaggle GPU quota. See `DESIGN.md` and `plan/FORGE-STRATEGY.md`.

## How it was built (agent-driven note)
Built by Claude Code via TDD micro-steps. Heavy GPU deps (bitsandbytes/trl) are
isolated behind the `[train]` extra so local + CI stay Windows-safe and free.
Skill parsing is robust to the real jd-intel `{"skills":[{"name":...}]}` shape
plus the bare-array forms. NVIDIA NIM is the optional base-model eval fallback
only; Groq/Gemini are optional fallbacks.
