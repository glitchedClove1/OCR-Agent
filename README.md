# Receipt OCR Agent

[![tests](https://github.com/glitchedClove1/OCR-Agent/actions/workflows/tests.yml/badge.svg)](https://github.com/glitchedClove1/OCR-Agent/actions/workflows/tests.yml)

Turns a photo of a shop receipt into clean JSON (items, subtotal, tax, total, cash, change), **fully offline
on a 4 GB laptop GPU**, and checks its own arithmetic before answering.

```
photo ──► PaddleOCR (PP-OCRv5 mobile) ──► text lines ──► local LLM (qwen3:4b via Ollama) ──► JSON
                                                              ▲                                 │
                                                              └── "your numbers don't add up" ◄─┘
                                                                  Python checks, up to 2 retries
```

```console
$ python -m ocr_agent extract receipt.jpg
{
  "file": "receipt.jpg",
  "receipt": {
    "items": [{"name": "REAL GANACHE", "count": 1, "price": 16500},
              {"name": "EGG TART", "count": 1, "price": 13000},
              {"name": "PIZZA TOAST", "count": 1, "price": 16000}],
    "subtotal": null, "tax": null, "service": null, "discount": null,
    "total": 45500, "cash": 50000, "change": 4500
  },
  "checks_passed": true,
  "ocr_seconds": 1.1, "llm_seconds": 7.9
}
```

`checks_passed: false` means the amounts on the answer don't add up (items → subtotal → total,
cash − total = change) even after retries: that receipt should be looked at by a person.

## Results

Benchmark: [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (Indonesian shop receipts,
real photos). All tuning was done on the **validation** split; the **test** split was run **once**, end to end,
with frozen settings, so the test column is the honest number.

| Field (accuracy over 100 receipts) | Validation | **Test** | Target |
|---|---|---|---|
| Total | 96 % | **88 %** (87 % strict¹) | ≥ 90 % |
| Subtotal | 94 % | **93 %** | |
| Tax | 94 % | **94 %** | ≥ 85 % |
| Service charge | 100 % | **100 %** | |
| Discount | 97 % | **94 %** | ≥ 90 % |
| Cash / change | 98 / 94 % | **94 / 93 %** | |
| Line items F1² | 0.75 | **0.67** | ≥ 0.60 |
| OCR character error rate | 4.9 % | **6.7 %** | |
| Time per receipt (RTX 3050 Laptop) | | **9.5 s** (OCR 1.1 + LLM 8.4) | |
| Peak GPU memory (OCR + LLM together) | | **3.9 GB** of 4 GB | |

¹ "Strict" only counts CORD's `total_price` label; the headline also accepts CORD's `total_etc` label when
`total_price` is missing (one test receipt). Decided on principle, before re-scoring.
² An item counts as correct only if its name (≥ 80 % similar), count and price all match.

**Why total is below target on test** (13 misses, analysed after the run, not used for tuning):
5 are OCR misreads of the total line itself (no language model can recover them), 4 are receipts that print no
labelled total in CORD's answer key, 3 are genuine model errors, e.g. `9.500,00` read as 950 000.

## How it got there

Every change was measured on validation and kept only if it helped (full log: 68 decisions in
[CLAUDE.md](CLAUDE.md), plain-language reports in [docs/](docs/)).

| Step | Total | Item F1 | s / receipt |
|---|---|---|---|
| qwen3:1.7b, first prompt | 82 % | 0.48 | 4.6 |
| + 2 worked examples from the train split + "PB1 = tax" | 86 % | 0.60 | 5.6 |
| switch to qwen3:4b (same prompt) | 95 % | 0.72 | 20.9 |
| force all layers onto the GPU (`num_gpu=99`) | 95 % | 0.70 | 8.0 |
| + label list, line-total and topping rules | **96 %** | **0.75** | 6.8 |

Things that were tried and **dropped** because the numbers said so: a longer "rule-heavy" prompt v2 (the
model left every amount empty), qwen3 "thinking" mode (21× slower and *less* accurate: it invented amounts
that add up instead of copying printed ones), llama3.2:3b, flash attention / 8-bit KV cache, the server OCR
model (same accuracy, 3× slower, doesn't fit next to the LLM), a "printed 0 is 0" rule (tax −4 points).

## Run it

Requirements: Python 3.12, [Ollama](https://ollama.com), and ideally an NVIDIA GPU with ≥ 4 GB
(CPU works, slower). Developed and tested on Windows 11; the Python code is cross-platform, but the
helper scripts in `scripts/*.ps1` are PowerShell.

```powershell
# 1. Environment
python -m venv .venv; .venv\Scripts\activate

# 2. PaddlePaddle comes from Paddle's own package server (PyPI doesn't carry these builds). Pick one:
pip install paddlepaddle-gpu==3.4.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu129/   # NVIDIA GPU, CUDA 12.9
pip install paddlepaddle==3.4.0     -i https://www.paddlepaddle.org.cn/packages/stable/cpu/     # CPU only

# 3. Everything else
pip install -r requirements.txt

# 4. The language model (2.5 GB) and its server
ollama pull qwen3:4b
.\scripts\start_ollama.ps1               # or: ollama serve

# 5. Use it (the OCR models, ~20 MB, download automatically on first use)
python -m ocr_agent extract photo1.jpg photo2.jpg --out answers.json
python -m ocr_agent extract photo.jpg --ocr-device cpu   # CPU build, or if the GPU is busy
python -m ocr_agent demo                                 # web page on http://127.0.0.1:7860
```

Reproduce the benchmark (needs the CORD dataset, 2.2 GB):

```powershell
python scripts/download_cord.py                                     # into data/cord-v2/
python -m ocr_agent eval --split validation --config mobile        # OCR only
python scripts/endtoend_run.py --split validation                  # OCR + LLM, end to end
python scripts/compare_extraction.py results/runs/<run1> results/runs/<run2>
python -m pytest                                                    # unit tests (no GPU or dataset needed)
```

## Code map

| File | What it does |
|---|---|
| [ocr_agent/pipeline.py](ocr_agent/pipeline.py) | `PRODUCTION` settings + photo → JSON for the `extract` command |
| [ocr_agent/ocr.py](ocr_agent/ocr.py) | PaddleOCR wrapper (configs, GPU/CPU) |
| [ocr_agent/text.py](ocr_agent/text.py) | Boxes → reading-order lines, with tilt correction |
| [ocr_agent/extract.py](ocr_agent/extract.py) | Prompt, worked examples, LLM call, arithmetic checks, retries |
| [ocr_agent/postprocess.py](ocr_agent/postprocess.py) | Python clean-up of amounts using the OCR text as evidence |
| [ocr_agent/schema.py](ocr_agent/schema.py) | The JSON shape (Pydantic), also forced on the LLM as structured output |
| [ocr_agent/fields.py](ocr_agent/fields.py), [metrics.py](ocr_agent/metrics.py) | Scoring against CORD (field accuracy, item F1, CER/WER) |
| [ocr_agent/evaluate.py](ocr_agent/evaluate.py) | Benchmark runs → `results/runs/<stamp>_<split>_<config>/` |
| [scripts/](scripts/) | Comparison tables, error reports, end-to-end runs, Ollama start/stop |

## How this was built

I built this with an AI coding assistant (Claude Code) as a pair programmer. I set the goals and made every
design decision: dataset, OCR engine, models, scoring rules, and what to keep or drop. For each one I was
shown the options with their trade-offs and the measured numbers. Some long experiment batches ran
unattended under my standing approval, and I reviewed them afterwards through written reports.

- The full decision log is in [CLAUDE.md](CLAUDE.md): 68 decisions, each with the options considered and the
  numbers behind the choice.
- Plain-language reports are in [docs/](docs/).

## Limitations

- Tested on Indonesian receipts (CORD) only; currencies with real decimals (e.g. Tunisian dinar, 3 decimals)
  are not handled by the "drop the cents" rule yet.
- Merchant name and date are extracted but **not scored**: CORD blurs shop details, so there is no answer key.
- 35 % of test receipts still fail the arithmetic checks after retries: they are flagged, not fixed.
- OCR misses about 1 in 5 small isolated digits (item counts), which caps item accuracy.
- Planned next: a tool-calling version where the model can ask to re-read a region of the photo when its
  checks fail, instead of only retrying on the same text.
