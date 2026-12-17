# Receipt OCR: an LLM pipeline that checks its own arithmetic

[![tests](https://github.com/glitchedClove1/OCR-Agent/actions/workflows/tests.yml/badge.svg)](https://github.com/glitchedClove1/OCR-Agent/actions/workflows/tests.yml)
[![live demo](https://img.shields.io/badge/live%20demo-sample%20receipts-2ea44f)](https://glitchedclove1.github.io/OCR-Agent/)

Turns a photo of a shop receipt into clean JSON (items, subtotal, tax, total, cash, change), **fully offline
on a 4 GB laptop GPU**. Two pretrained models do the reading: PaddleOCR turns the photo into text, and a local
LLM (qwen3:4b) fills in the fields. Python then checks the arithmetic, and when the amounts don't add up, the
LLM is told what is wrong and tries again.

```
photo ──► PaddleOCR (PP-OCRv5 mobile) ──► text lines ──► local LLM (qwen3:4b via Ollama) ──► JSON
                                                              ▲                                 │
                                                              └── "your numbers don't add up" ◄─┘
                                                                  Python checks, up to 2 retries
```

![The local demo page: a CORD receipt photo on the left; on the right "The amounts add up", the item and every amount read correctly](docs/demo.png)

*The local demo (`python -m ocr_agent demo`) on a CORD validation receipt.*

**[Live demo page](https://glitchedclove1.github.io/OCR-Agent/):** three sample receipts, read by the real pipeline on a CPU machine each time the app is deployed (GitHub Actions → GitHub Pages). To read your own
photos, run it locally (below).

```console
$ python -m ocr_agent extract examples/cord_val_000_simple.jpg
{
  "file": "examples\\cord_val_000_simple.jpg",
  "ocr_text": "1 REAL GANACHE 16,500\n1 EGG TART 13,000\n1 PIZZA TOAST 16,000\nTOTAL 45,500\nCASH 50,000\nCHANGE 4,500",
  "receipt": {
    "merchant": null, "date": null,
    "items": [{"name": "REAL GANACHE", "count": 1, "price": 16500},
              {"name": "EGG TART", "count": 1, "price": 13000},
              {"name": "PIZZA TOAST", "count": 1, "price": 16000}],
    "subtotal": null, "tax": null, "service": null, "discount": null,
    "total": 45500, "cash": 50000, "change": 4500
  },
  "checks_passed": true, "check_errors": [], "attempts": 1,
  "ocr_seconds": 7.96, "llm_seconds": 13.03
}
```
(Real output, shortened to fit. The first photo includes loading both models; after that a receipt takes about
1 s of OCR plus 7–8 s of LLM.)

`checks_passed: false` means the amounts in the answer don't add up (items → subtotal → total,
cash − total = change) even after retries, so a person should check that receipt. Amounts that appear
nowhere in the OCR text are listed under `not_found_on_receipt`. A photo with no numbers in it (blank page,
selfie) gets "No receipt text found" instead of a made-up answer.

**Pipeline, not autonomous agent.** The steps above are fixed by the code; the LLM does one job (text →
fields) and never chooses what to do next. A tool-calling **agent** version, where the model decides when to
re-read parts of the photo or use a calculator, was also built and measured. With a 4B model it was slower
and no more accurate, so it is not used ([methodology](docs/methodology.md), §4).

## Results

Benchmark: [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (Indonesian shop receipts,
real photos). All tuning was done on the **validation** split. The **test** split is only used to report
numbers, end to end (live OCR + LLM), with frozen settings.

| Field (accuracy over 100 receipts) | Validation | **Test, final** | Test, first run | Target |
|---|---|---|---|---|
| Total | 96 % | **89 %** (88 % strict¹) | 88 % | ≥ 90 % ✗ |
| Subtotal | 92 % | **90 %** | 93 % | |
| Tax | 94 % | **96 %** | 94 % | ≥ 85 % ✓ |
| Service charge | 100 % | **100 %** | 100 % | |
| Discount | 98 % | **94 %** | 94 % | ≥ 90 % ✓ |
| Cash / change | 98 / 94 % | **94 / 93 %** | 94 / 93 % | |
| Line items F1² | 0.74 | **0.68** | 0.67 | ≥ 0.60 ✓ |
| Receipts whose amounts add up | 76 % | **68 %** | 65 % | |
| OCR character error rate | 4.9 % | **6.7 %** | | |
| Time per receipt (RTX 3050 Laptop, 4 GB) | 6.7 s | **9.8 s** (OCR 1.4 + LLM 8.4) | 9.5 s | |
| Peak GPU memory (OCR + LLM together) | | **3.9 GB** of 4 GB | 3.9 GB | |

¹ "Strict" counts only CORD's `total_price` label. The headline also accepts CORD's `total_etc` label when
`total_price` is missing (one test receipt), a rule decided on principle before re-scoring.
² An item counts as correct only if its name (≥ 80 % similar), count and price all match.

**About these numbers.** All settings were chosen on validation; test was only used for reporting. The test
split was run twice: a planned run, then one more after two small fixes inspired by an error in that first
run, so the final run is slightly optimistic and both are shown. Differences of 1–3 points are within chance.
The [methodology](docs/methodology.md) has the details: how each field is scored, what was tried and dropped
(including a tool-calling agent that did not earn its cost), and why the total misses its target.

## Run it

Requirements: Python 3.12, [Ollama](https://ollama.com), and ideally an NVIDIA GPU with ≥ 4 GB
(CPU works, slower). Developed and tested on Windows 11; the Python code is cross-platform, but the
helper scripts in `scripts/*.ps1` are PowerShell. The steps below were checked on the development machine and
against the package servers, but not yet from scratch on a second computer.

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
| [ocr_agent/agent.py](ocr_agent/agent.py) | Tool-calling variant (explored, not in production; see methodology) |
| [ocr_agent/demo.py](ocr_agent/demo.py) | The local web demo |
| [ocr_agent/schema.py](ocr_agent/schema.py) | The JSON shape (Pydantic), also forced on the LLM as structured output |
| [ocr_agent/fields.py](ocr_agent/fields.py), [metrics.py](ocr_agent/metrics.py) | Scoring against CORD (field accuracy, item F1, CER/WER) |
| [ocr_agent/evaluate.py](ocr_agent/evaluate.py) | Benchmark loop; your runs go to `results/runs/` |
| [ocr_agent/stats.py](ocr_agent/stats.py) | Paired bootstrap: is a difference between two runs more than chance? |
| [scripts/](scripts/) | Dataset download, Ollama start/stop, end-to-end benchmark runs, run comparison (with `--ci`) |
| [results/](results/) | The benchmark runs behind the numbers above |
| [docs/methodology.md](docs/methodology.md) | How it works, how it is scored, what was tried |

## How this was built

I built this with an AI coding assistant (Claude Code) as a pair programmer. I set the goals and made every
design decision (dataset, OCR engine, models, scoring rules, what to keep or drop) after seeing the options,
their trade-offs and the measured numbers.

## Limitations

- Tested on Indonesian receipts (CORD) only. Currencies with 3 decimals (e.g. Tunisian dinar: `12.500` =
  12.5 dinars) are read as whole numbers. Supporting them needs a schema change and labelled local receipts.
- Merchant name and date are extracted but **not scored**: CORD blurs shop details, so there is no answer key.
- 32 % of test receipts still fail the arithmetic checks after retries. They are flagged, not fixed.
- OCR misses about 1 in 5 small isolated digits, and wrong item counts are the most common item error.
- The LLM is not bit-for-bit repeatable on the GPU, even at temperature 0 (2 of 100 answers differed between
  identical runs).
