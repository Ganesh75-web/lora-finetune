"""QLoRA fine-tune + holdout inference, run on a Colab GPU by ``colab/run.sh``.

Differs from ``kaggle/notebook_template.py`` in two ways that matter: long job descriptions are
trimmed instead of the answer that follows them, and loss is computed on the answer only.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from importlib.metadata import version
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_LEN = 2048
SEED = 42

parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--smoke", action="store_true", help="few rows, 2 steps: checks the plumbing")
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
set_seed(SEED)
started = time.time()


def load(split: str) -> list[dict]:
    lines = (args.data / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


train, val, test = load("train"), load("val"), load("test")
if args.smoke:
    # Longest rows first, so the smoke run also proves the full run fits in memory.
    train.sort(key=lambda ex: -len(ex["messages"][0]["content"]))
    train, val, test = train[:32], val[:8], test[:8]

tokenizer = AutoTokenizer.from_pretrained(MODEL)
IM_END = tokenizer.convert_tokens_to_ids("<|im_end|>")


def ids(text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def prompt_ids(messages: list[dict], budget: int) -> list[int]:
    """Chat-formatted prompt; if over budget, trims the tail of the last job description."""
    def render(content: str) -> list[int]:
        turns = [*messages[:-1], {"role": "user", "content": content}]
        return ids(tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True))

    content = messages[-1]["content"]
    out = render(content)
    while len(out) > budget:
        content_ids = ids(content)
        content = tokenizer.decode(content_ids[: len(content_ids) - (len(out) - budget) - 4])
        out = render(content)
    return out


def encode(ex: dict) -> dict:
    user, assistant = ex["messages"]
    answer = ids(assistant["content"]) + [IM_END]
    prompt = prompt_ids([user], MAX_LEN - len(answer))
    return {"input_ids": prompt + answer, "labels": [-100] * len(prompt) + answer}


def collate(rows: list[dict]) -> dict:
    width = max(len(r["input_ids"]) for r in rows)

    def pad(key: str, value: int) -> torch.Tensor:
        return torch.tensor([r[key] + [value] * (width - len(r[key])) for r in rows])

    mask = [[1] * len(r["input_ids"]) + [0] * (width - len(r["input_ids"])) for r in rows]
    return {
        "input_ids": pad("input_ids", tokenizer.pad_token_id),
        "labels": pad("labels", -100),
        "attention_mask": torch.tensor(mask),
    }


train_enc, val_enc = [encode(ex) for ex in train], [encode(ex) for ex in val]
sample = train_enc[0]
print("label check:", tokenizer.decode([t for t in sample["labels"] if t != -100]))
print(f"longest training row: {max(len(r['input_ids']) for r in train_enc)} tokens")

model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    ),
    device_map={"": 0},
)
model = prepare_model_for_kbit_training(model)
model = get_peft_model(
    model,
    LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    ),
)
model.print_trainable_parameters()

trainer = Trainer(
    model=model,
    train_dataset=train_enc,
    eval_dataset=val_enc,
    data_collator=collate,
    args=TrainingArguments(
        output_dir=str(args.out / "checkpoints"),
        num_train_epochs=2,
        max_steps=2 if args.smoke else -1,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        bf16=True,
        optim="paged_adamw_8bit",
        logging_steps=1 if args.smoke else 10,
        eval_strategy="epoch",
        save_strategy="no",
        remove_unused_columns=False,
        report_to="none",
        seed=SEED,
    ),
)
trainer.train()
train_seconds = time.time() - started
model.save_pretrained(args.out / "adapter")
print(f"trained in {train_seconds:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")

model.eval()
model.gradient_checkpointing_disable()
model.config.use_cache = True

# Few-shot baseline: three mid-length training examples with a typical number of skills.
pool = [
    ex
    for ex in train
    if len(ex["messages"][0]["content"]) < 5000
    and 3 <= len(json.loads(ex["messages"][1]["content"])) <= 8
]
if args.smoke:
    pool = train
shots = [m for ex in random.Random(SEED).sample(pool, 3) for m in ex["messages"]]


@torch.inference_mode()
def generate(name: str, prefix: list[dict], batch_size: int) -> list[str]:
    t0 = time.time()
    budget = MAX_LEN if not prefix else MAX_LEN + 6000
    prompts = [prompt_ids([*prefix, ex["messages"][0]], budget) for ex in test]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outputs = [""] * len(prompts)
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        width = max(len(prompts[i]) for i in batch)
        pads = [width - len(prompts[i]) for i in batch]
        pad_id = tokenizer.pad_token_id
        input_ids = torch.tensor([[pad_id] * p + prompts[i] for p, i in zip(pads, batch)])
        mask = torch.tensor([[0] * p + [1] * (width - p) for p in pads])
        out = model.generate(
            input_ids=input_ids.cuda(),
            attention_mask=mask.cuda(),
            max_new_tokens=512,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            # Qwen's default of 1.1 penalises copying skills from the text. Without it the
            # untrained model tends to loop, which lowers its score; see README.
            repetition_penalty=1.0,
            pad_token_id=pad_id,
            eos_token_id=IM_END,
        )
        for i, row in zip(batch, out[:, width:]):
            outputs[i] = tokenizer.decode(row, skip_special_tokens=True)
    print(f"{name}: {len(outputs)} outputs in {time.time() - t0:.0f}s, e.g. {outputs[0][:150]!r}")
    return outputs


finetuned = generate("finetuned", [], 16)
with model.disable_adapter():
    base = generate("base", [], 16)
    fewshot = generate("base_fewshot", shots, 4)

with (args.out / "predictions.jsonl").open("w", encoding="utf-8") as f:
    for ex, b, s, t in zip(test, base, fewshot, finetuned, strict=True):
        gold = json.loads(ex["messages"][1]["content"])
        f.write(json.dumps({"gold": gold, "base": b, "base_fewshot": s, "finetuned": t}) + "\n")

run = {
    "model": MODEL,
    "gpu": torch.cuda.get_device_name(0),
    "n_train": len(train),
    "train_seconds": round(train_seconds),
    "total_seconds": round(time.time() - started),
    "versions": {p: version(p) for p in ("torch", "transformers", "peft", "bitsandbytes")},
    "log": trainer.state.log_history,
}
(args.out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
(args.out / "DONE").touch()
print("ALL DONE")
