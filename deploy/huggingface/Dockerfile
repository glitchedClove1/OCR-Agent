# Hugging Face Space (Docker, free CPU tier) for the public demo: sample receipts only, no uploads.
# Built from the files deploy/push_space.py uploads: this folder + ocr_agent/ + examples/ + requirements.txt.

# Ollama (same version as development), minus its GPU libraries: the free tier has no GPU.
FROM ollama/ollama:0.35.0 AS ollama
RUN find /usr/lib/ollama -mindepth 1 -maxdepth 1 \( -iname '*cuda*' -o -iname '*rocm*' -o -iname '*vulkan*' \) \
        -exec rm -rf {} +

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ollama /usr/bin/ollama /usr/bin/ollama
COPY --from=ollama /usr/lib/ollama /usr/lib/ollama

# Spaces run the container as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    OLLAMA_MODELS=/home/user/ollama-models OLLAMA_HOST=127.0.0.1:11434 \
    PYTHONUNBUFFERED=1 GRADIO_ANALYTICS_ENABLED=False
WORKDIR /home/user/app

# Python packages: PaddlePaddle (CPU build) from Paddle's own server, then the rest.
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user paddlepaddle==3.4.0 \
        -i https://www.paddlepaddle.org.cn/packages/stable/cpu/ \
    && pip install --no-cache-dir --user -r requirements.txt

# Bake the models into the image, so a restart does not download them again:
# the LLM (2.5 GB) and the PaddleOCR mobile models (~20 MB).
RUN ollama serve > /tmp/ollama.log 2>&1 & \
    for i in $(seq 1 30); do ollama list > /dev/null 2>&1 && break; sleep 1; done; \
    ollama pull qwen3:4b
COPY --chown=user ocr_agent ocr_agent
RUN python -c "from ocr_agent.ocr import OcrEngine; OcrEngine('mobile', device='cpu')"

COPY --chown=user examples examples
COPY --chown=user start.sh .
EXPOSE 7860
CMD ["bash", "start.sh"]
