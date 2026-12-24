"""lora-finetune — QLoRA JD skill extractor (data prep + eval tooling).

Training runs on a Colab GPU (see ``colab/train_qlora.py``); this package
holds the local, testable pieces: data prep (SQLite -> instruction JSONL) and
the skill-extraction metric/eval harness.
"""
__version__ = "0.1.0"
