# BLOCKERS — lora-finetune

**Status (2026-07-06): GATED on Kaggle GPU.** GitHub repo is published; the entire
ML chain (QLoRA train → adapter → GGUF → HF Hub → Space → live ΔF1 eval) depends on
a GPU-trained adapter, and a live Kaggle probe confirmed **no GPU is available to
this account right now** (quota/access). Per the execution contract
("stop and report if credentials/quota block the step"), this project is parked
here until Kaggle GPU quota resets / GPU access is enabled.

## Resume checklist — do NOT start until ALL preconditions hold
1. **GPU.** Re-run the probe kernel `ganeshvardhineedi/gpu-quota-probe`
   (`enable_gpu: true`). Proceed **only** if `torch` reports a CUDA build AND
   `cuda_available: true` (`device_count > 0`, `nvidia-smi` present). If it still
   reports `torch 2.10.0+cpu` / `cuda_available: false`, stop — no GPU was granted.
2. **`HF_TOKEN`.** Present in the session (`$env:HF_TOKEN = "hf_..."`) AND set as
   the `HF_TOKEN` GitHub secret on this repo. Needed only for publish/deploy
   (steps 3-4 below), which are downstream of the GPU block.
3. **Then run, in order:** train (QLoRA → adapter) → merge + GGUF Q4_K_M →
   publish adapter + GGUF to HF Hub (`wargunashes/qwen2.5-1.5b-jd-skills-lora`,
   `wargunashes/qwen2.5-1.5b-jd-skills-gguf`) → deploy Space
   `wargunashes/jd-skill-extractor` → wire real base/finetuned predictions into
   `eval/run_eval.py` and run the live eval.
   **Pass gate — NOT weakened: holdout ΔF1 ≥ +0.10.** No fake/CPU training; the
   non-smoke eval exits non-zero on purpose until it uses real predictions.

## Live GPU probe (2026-07-06) — the gating finding
Pushed a private `enable_gpu: true` kernel (`ganeshvardhineedi/gpu-quota-probe`)
that only checks device allocation. Result (from kernel stdout log):

```
GPU_VERDICT_JSON {"torch": "2.10.0+cpu", "cuda_built": null,
                  "cuda_available": false, "device_count": 0,
                  "gpu_name": "NONE", "nvidia_smi_present": false}
```

Kaggle ran the GPU-requested kernel on a **CPU-only** image (`torch 2.10.0+cpu`,
no `nvidia-smi`, `device_count 0`). Kaggle only delivers a CPU image to a
`enable_gpu:true` kernel when it cannot grant a GPU — i.e. weekly GPU quota is
exhausted or GPU access is not enabled for the account. The kernel push itself
succeeded (auth via `KAGGLE_API_TOKEN` / `~/.kaggle/access_token`, user
`ganeshvardhineedi`); the block is **GPU allocation, not credentials**.

→ Because bitsandbytes NF4 4-bit + CUDA matmul cannot run on CPU, the QLoRA
training step is currently unrunnable. Nothing downstream can produce real
artifacts until a GPU is granted.

## Completed (non-GPU) deliverable
| Step | Result |
| --- | --- |
| GitHub repo | https://github.com/vardhineediganesh877-ui/lora-finetune (public, default branch `main`) |
| Kaggle auth | `KAGGLE_API_TOKEN` verified working (user `ganeshvardhineedi`, `ACCESS_TOKEN` method) |
| **Kaggle dataset** | `ganeshvardhineedi/jd-skills` (private, v2, `ready`) — `train/val/test.jsonl` (1186/148/149). The notebook's `/kaggle/input/jd-skills/*.jsonl` paths now resolve. URL: https://www.kaggle.com/datasets/ganeshvardhineedi/jd-skills |
| Local code | data prep, metrics, eval harness (smoke), recipe, Dockerfile, CI config — all green |

## Remaining steps (all gated on Kaggle GPU)
1. **Kaggle GPU training (QLoRA).** Blocked on Kaggle GPU quota/access. Ready:
   `recipes/qlora-skills.yaml`, `kaggle/notebook_template.py`,
   `kaggle/requirements.txt`, and the **`ganeshvardhineedi/jd-skills` dataset
   (uploaded, ready)**. To run when GPU available: pin the dataset to the kernel
   (so `/kaggle/input/jd-skills/{train,val,test}.jsonl` resolves), run the
   notebook on P100/T4 (~2-4h) → adapter.
2. **GGUF merge + quantize.** Blocked on adapter from step 1. Merge +
   `convert_hf_to_gguf.py` + `llama-quantize Q4_K_M` cells documented in
   `plan/tasks-phase3-lora-finetune.md` Task 6.
3. **HF Hub publish (adapter + GGUF).** Blocked on `HF_TOKEN` (not in this
   session's env; deferred — downstream of GPU) + artifacts from steps 1-2.
   Target repos: `wargunashes/qwen2.5-1.5b-jd-skills-lora`,
   `wargunashes/qwen2.5-1.5b-jd-skills-gguf`.
4. **HF Space deploy.** Blocked on published GGUF from step 3. `space/app.py` +
   `space/requirements.txt` ready. Target Space: `wargunashes/jd-skill-extractor`.
5. **Full holdout + OOD eval (live).** Blocked on trained model + real
   base/adapter inference wiring. `eval/run_eval.py --smoke`, metrics, and
   placeholder `eval/fixtures/{holdout,ood}_sample.jsonl` ready; non-smoke eval
   intentionally exits non-zero until it uses real predictions. **Pass gate:
   holdout ΔF1 ≥ +0.10 (NOT weakened).**
6. **GitHub secret `HF_TOKEN`** — not yet set (not in env this session); needed
   only for steps 3-4, which are downstream of the GPU block.

## External caveats (same as other portfolio projects)
- **GitHub Actions does not trigger** on `vardhineediganesh877-ui` (account-level):
  the `ci` workflow is `active`/enabled, but pushes produce 0 runs. The CI badge
  will show "no status". Not fixable from project code.
- `forge` not built; manual `git`/`gh`/Kaggle path used (see `plan/FORGE-STRATEGY.md`).
