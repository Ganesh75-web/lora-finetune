# BLOCKERS — lora-finetune

External / manual steps that cannot run in local CI (require live GPU, accounts,
or spend). Listed here per the standalone execution contract. Local code, tests,
data-prep pipeline, recipe, eval harness (smoke), Dockerfile, and CI config are
all complete and green.

## 1. Kaggle GPU training (QLoRA)
- **Blocked on**: Kaggle account + GPU quota (P100/T4, ~2-4h) + `KAGGLE_API_TOKEN`.
- **What's ready**: `recipes/qlora-skills.yaml`, `kaggle/notebook_template.py`,
  `kaggle/requirements.txt`, `data/processed/{train,val,test}.jsonl` (1,483 rows,
  real split 1186/148/149) generated locally.
- **To run**: upload `kaggle/notebook_template.py` + the processed JSONL to
  Kaggle and run the kernel on GPU (`forge train` is **not built** — the manual
  Kaggle path is the chosen fallback; see `plan/FORGE-STRATEGY.md`). Outputs
  adapter to `outputs/qlora-skills/adapter`.

## 2. GGUF merge + quantize (Kaggle)
- **Blocked on**: trained adapter from step 1.
- **What's ready**: merge + `convert_hf_to_gguf.py` + `llama-quantize Q4_K_M` cells
  documented in `plan/tasks-phase3-lora-finetune.md` Task 6.

## 3. HF Hub publish (adapter + GGUF)
- **Blocked on**: `HF_TOKEN` + artifacts from steps 1-2.
- **Target repos**: `vardh/qwen2.5-1.5b-jd-skills-lora`, `vardh/qwen2.5-1.5b-jd-skills-gguf`.

## 4. HF Space deploy
- **Blocked on**: published GGUF from step 3.
- **What's ready**: `space/app.py`, `space/requirements.txt`.
- **To run**: push `space/` to a new HF Space repo (`vardh/jd-skill-extractor`)
  manually (`forge deploy-space` is **not built** — manual push is the chosen
  fallback; see `plan/FORGE-STRATEGY.md`).

## 5. Full holdout + OOD eval (live)
- **Blocked on**: trained model from step 1 plus real base/adaptor inference wiring.
- **What's ready**: `eval/run_eval.py --smoke`, metric functions, and placeholder
  `eval/fixtures/{holdout,ood}_sample.jsonl`. Non-smoke eval intentionally exits
  non-zero until it uses real base/fine-tuned predictions. Real fixtures generated
  post-train; OOD set scraped fresh (IDs disjoint from all 1,483).
- **Pass gate**: holdout ΔF1 ≥ +0.10 (NOT weakened).

## 6. GitHub repo
- **To run**: `gh repo create vardh/lora-finetune --public --source . --push`
  + add `HF_TOKEN` secret.
