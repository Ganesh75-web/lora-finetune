"""HF Space demo — fine-tuned JD skill extractor (GGUF Q4_K_M on CPU).

Deployed to a CPU-basic HF Space. Loads the published GGUF once (cold start
~2-3 min) and serves skill extraction via llama-cpp-python.
"""
import json

import gradio as gr
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

MODEL_REPO = "vardh/qwen2.5-1.5b-jd-skills-gguf"
MODEL_FILE = "model-Q4_K_M.gguf"

PROMPT_TEMPLATE = (
    "<|im_start|>system\n"
    "You extract skills from job descriptions. "
    "Return ONLY a JSON array of lowercase skill strings.\n"
    "<|im_start|>user\n{description}\n<|im_start|>assistant\n"
)

_llm = None


def load_model():
    global _llm
    if _llm is None:
        path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
        _llm = Llama(model_path=path, n_ctx=2048, n_threads=4, verbose=False)
    return _llm


def extract_skills(description: str) -> str:
    if not description.strip():
        return "[]"
    model = load_model()
    prompt = PROMPT_TEMPLATE.format(description=description.strip())
    out = model(prompt, max_tokens=256, temperature=0.1, stop=["<|im_start|>", "<|im_end|>"])
    text = out["choices"][0]["text"].strip()
    try:
        return json.dumps(json.loads(text), indent=2)
    except json.JSONDecodeError:
        return text


with gr.Blocks(title="JD Skill Extractor") as demo:
    gr.Markdown("# Fine-tuned JD Skill Extractor (GGUF Q4_K_M on CPU)")
    inp = gr.Textbox(label="Job description", lines=8)
    out = gr.Code(label="Extracted skills (JSON)", language="json")
    gr.Button("Extract").click(extract_skills, inputs=inp, outputs=out)

if __name__ == "__main__":
    demo.launch()
