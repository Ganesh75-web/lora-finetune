# lora-finetune CI/dev image (CPU only — training runs on a Colab GPU).
# HF Space demo has its own image under space/.
FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY eval ./eval
COPY tests ./tests

RUN pip install --no-cache-dir -e ".[dev]"

CMD ["pytest", "-q"]
