---
title: Receipt OCR Agent
emoji: 🧾
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
startup_duration_timeout: 1h
license: mit
short_description: Receipt photo to checked JSON with PaddleOCR and qwen3:4b
---

# Receipt OCR Agent: live demo

Photo → PaddleOCR → local LLM (qwen3:4b via Ollama) → JSON, with arithmetic checks and retries.

This Space runs on a free CPU. At startup it reads the sample receipts live with the full pipeline, then shows
the results; it does not accept uploads. To read your own receipts, run the project on your own computer.

Code, benchmark results and methodology: https://github.com/glitchedClove1/OCR-Agent
This Space is deployed automatically from that repository (`deploy/huggingface/`).
