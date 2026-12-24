"""SUPERSEDED by ``colab/train_qlora.py``; never run. Kept for reference.

It truncates from the right, which cuts the answer off long examples, and trains on the prompt too.

QLoRA fine-tunes Qwen2.5-1.5B-Instruct on the JD skill-extraction JSONL.
Run on a Kaggle P100/T4 (or any >=8GB-VRAM GPU). Heavy deps come from the
``[train]`` extra — see ``kaggle/requirements.txt``.
"""
import os

os.environ.setdefault("HF_TOKEN", os.environ.get("HF_TOKEN", ""))

from datasets import load_dataset  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype="bfloat16",
    bnb_4bit_use_double_quant=True,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL, token=os.environ["HF_TOKEN"])
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODEL, quantization_config=bnb, device_map="auto", token=os.environ["HF_TOKEN"]
)

lora = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules="all-linear",
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora)

ds = load_dataset(
    "json",
    data_files={
        "train": "/kaggle/input/jd-skills/train.jsonl",
        "val": "/kaggle/input/jd-skills/val.jsonl",
    },
)


def fmt(ex):
    text = tokenizer.apply_chat_template(ex["messages"], tokenize=False)
    return {"text": text}


ds = ds.map(fmt)

trainer = SFTTrainer(
    model=model,
    train_dataset=ds["train"],
    eval_dataset=ds["val"],
    processing_class=tokenizer,
    args=SFTConfig(
        output_dir="/kaggle/working/qlora-skills",
        num_train_epochs=2,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        max_seq_length=2048,
        logging_steps=10,
        save_steps=200,
        eval_strategy="steps",
        eval_steps=200,
        bf16=True,
        optim="paged_adamw_8bit",
        report_to="none",
    ),
)
trainer.train()
model.save_pretrained("/kaggle/working/adapter")
tokenizer.save_pretrained("/kaggle/working/adapter")
