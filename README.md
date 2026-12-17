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

![The local demo page: a CORD receipt photo on the left; on the right "The amounts add up", the item and every amount read correctly](docs/demo.png)

*The local demo (`python -m ocr_agent demo`) on a CORD validation receipt.*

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

**About the two test runs.** The first run (16 Dec) was the planned one-time test. Looking at its errors
afterwards showed one genuine model mistake: `9.500,00` was read as 950 000. That led to two small Python
fixes (P1: amounts printed with cents; P2: minus signs), which were then measured on train and validation
receipts, not on test. Because the idea came from a test error, the final run (17 Dec, same frozen
settings plus P1/P2, run once) is slightly optimistic, so both runs are shown.

**How sure are these numbers?** One receipt is one point. The model is also not perfectly repeatable on a
GPU: two identical validation runs differed on 2 of 100 answers. So differences of 1–3 points between the
two test runs are within chance (paired bootstrap, `scripts/compare_extraction.py --ci`). Only the
receipt fixed by P1 is a known, explained change.

**Why total is below target on test** (from the first run's misses, analysed after the run, not used for
tuning):
- 5 are OCR misreads of the total line itself;
- 4 are receipts with no labelled total in CORD's answer key;
- 3 are genuine model errors (one of which P1 now fixes).

## How it got there

Every change was measured on validation and kept only if it helped (full log: 70 decisions in
[CLAUDE.md](CLAUDE.md), plain-language reports in [docs/](docs/)).

| Step (validation) | Total | Item F1 | s / receipt |
|---|---|---|---|
| qwen3:1.7b, first prompt | 82 % | 0.48 | 4.6 |
| + 2 worked examples from the train split + "PB1 = tax" | 86 % | 0.60 | 5.6 |
| switch to qwen3:4b (same prompt) | 95 % | 0.72 | 20.9 |
| force all layers onto the GPU (`num_gpu=99`) | 95 % | 0.70 | 8.0 |
| + label list, line-total and topping rules | **96 %** | **0.75** | 6.8 |
| + Python fixes P1 (`9.500,00`) and P2 (minus signs), end to end | 96 % | 0.74 | 6.7 |

The prompt rules helped together (item F1 +0.05, 95 % range +0.01 to +0.08), but each rule's own gain is within
chance. P1 is invisible on validation (no such receipts): on 43 train receipts that print totals with cents,
it raised total accuracy from 86 % to 95 %. P2 raised the share of receipts whose amounts add up from 74 % to 76 %.

Things that were tried and **dropped** because the numbers said so:
- **Prompt v2**, a longer "rule-heavy" prompt: the model left every amount empty.
- **qwen3 "thinking" mode:** 21× slower and *less* accurate. It invented amounts that add up instead of
  copying the printed ones.
- **llama3.2:3b.**
- **Flash attention / 8-bit KV cache.**
- **The server OCR model:** same accuracy, 3× slower, and it doesn't fit next to the LLM.
- **A "printed 0 is 0" rule:** tax −4 points.
- **A tool-calling agent ("version B").** When the checks fail, it zooms into the photo, re-reads the amount
  lines and recalculates. The re-reading itself works: it recovered a `15,000` the first OCR pass read as
  `15,00`. But the 4B model rarely chose to call the tools itself (never, once its long free-text reasoning was
  capped), and the full validation run failed the
  rule set in advance: subtotal −2 points, only +2 points of receipts adding up, 17 s per receipt.
  [docs/agent_b.md](docs/agent_b.md) has the details. It stays available with `scripts/endtoend_run.py --agent`.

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
| [ocr_agent/agent.py](ocr_agent/agent.py) | Version B, the tool-calling agent (explored, not in production) |
| [ocr_agent/demo.py](ocr_agent/demo.py) | The local web demo |
| [ocr_agent/schema.py](ocr_agent/schema.py) | The JSON shape (Pydantic), also forced on the LLM as structured output |
| [ocr_agent/fields.py](ocr_agent/fields.py), [metrics.py](ocr_agent/metrics.py) | Scoring against CORD (field accuracy, item F1, CER/WER) |
| [ocr_agent/evaluate.py](ocr_agent/evaluate.py) | Benchmark runs → `results/runs/<stamp>_<split>_<config>/` |
| [ocr_agent/stats.py](ocr_agent/stats.py) | Paired bootstrap: is a difference between two runs more than chance? |
| [scripts/](scripts/) | End-to-end runs, comparison tables (with `--ci`), error reports, robustness check, dataset download, Ollama start/stop |

## How this was built

I built this with an AI coding assistant (Claude Code) as a pair programmer. I set the goals and made every
design decision: dataset, OCR engine, models, scoring rules, and what to keep or drop. For each one I was
shown the options with their trade-offs and the measured numbers. Some long experiment batches ran
unattended under my standing approval, and I reviewed them afterwards through written reports.

- The full decision log is in [CLAUDE.md](CLAUDE.md): 70 decisions, each with the options considered and the
  numbers behind the choice.
- Plain-language reports are in [docs/](docs/).

## Limitations

- Tested on Indonesian receipts (CORD) only. Currencies with 3 decimals (e.g. Tunisian dinar: `12.500` =
  12.5 dinars) are read as whole numbers. Supporting them needs a schema change and labelled local receipts.
- Merchant name and date are extracted but **not scored**: CORD blurs shop details, so there is no answer key.
- 32 % of test receipts still fail the arithmetic checks after retries. They are flagged, not fixed.
- OCR misses about 1 in 5 small isolated digits, and wrong item counts are the most common item error.
- The LLM is not bit-for-bit repeatable on the GPU, even at temperature 0 (2 of 100 answers differed between
  identical runs).
