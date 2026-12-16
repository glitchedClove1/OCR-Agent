# Unattended session report: 2026-12-16

You authorised me to work alone, experimenting, calibrating and improving, and to report every decision.
This file is that report. It was updated as the work went, so it's complete even if the session stopped
early. All numbers come from the **validation** split (100 receipts) unless a section says otherwise.

## In one minute

- **2.6× faster.** qwen3:4b now runs entirely on the GPU (`num_gpu=99`): 21 s → 7–8 s per receipt, with
  the same accuracy.
- **Better prompt.** Three new fixes (labels, item prices/counts, toppings), each kept only because it
  measurably helped. On validation: total 96 %, tax 94 %, discount 97 %, item F1 0.75.
- **A production command:** `python -m ocr_agent extract photo.jpg` turns a photo into JSON. Building it
  turned up a PaddleOCR crash on CPU, which I fixed.
- **The one-time test run is done.** The honest numbers on unseen receipts: **tax 94 %, discount 94 %,
  item F1 0.67 meet their targets; total 87 % misses 90 %.** Of the 13 wrong totals, 5 are OCR
  misreads no LLM could fix, 5 are receipts where CORD's answer key has no `total_price` (at least one
  of them is actually right), and 3 are real model mistakes.
- **Scoring:** a second item score that doesn't punish listing toppings separately. The original score
  stays official.
- **New explainer:** `docs/extraction_stage.md`. **Tests:** 77 pass.
- **Not done:** the tool-calling agent (version B). Recommendations are in section 6.

---

## 1. Speed: the model now runs fully on the GPU (decision #58)

**Problem.** qwen3:4b took 21 s per receipt. Ollama had put only 67 % of the model on the 4 GB GPU and ran
the rest on the CPU, which is much slower.

**What I tried** (20 receipts each, compared on the same 20):

| Setting | On GPU | s/receipt | Slowest | Accuracy |
|---|---|---|---|---|
| Default (the old baseline) | 67 % | 17.8 | 43 s | reference |
| Server "fast" settings (flash attention + 8-bit KV cache) | 73 % | 17.5 | 142 s | same |
| **Force all layers onto the GPU (`num_gpu=99`)** | **100 %** | **6.6** | **14 s** | same |
| Fast settings + `num_gpu=99` | 100 % | 6.7 | 19 s | same |

**Confirmed on all 100 receipts:** **8.0 s per receipt instead of 20.9 (2.6× faster)**, with the same
accuracy (total 95 → 95, tax 88 → 92, subtotal 93 → 91, item F1 0.72 → 0.70). Differences this small are
normal between two runs.

**Decision.** Use `num_gpu=99` (an Ollama option that means "put up to 99 layers on the GPU", i.e. all
of them) with the normal server. The fast server settings added nothing, so I didn't keep them.

**Why it works.** Ollama keeps a safety margin of GPU memory free. The whole model only needs about
3.0 GB, so it fits in 4 GB once we tell Ollama to stop being cautious.

**Risk.** If another program is using the GPU at the same time, for example a game or PaddleOCR on the
GPU, the model may no longer fit and Ollama will fail with an out-of-memory error. This is why the new
`extract` command has `--ocr-device cpu` as a fallback (section 3).

**Code changes**
- `--opt KEY=VALUE` on `agent-eval` passes any Ollama option, e.g. `--opt num_gpu=99`. It's recorded in
  the run folder name and in `summary.json`.
- `scripts/start_ollama.ps1` starts or stops the server with the C: model folder (`-Fast`, `-Stop`).
  `-Stop` also stops `llama-server.exe`, which otherwise keeps holding the GPU memory.
- `scripts/compare_subset.py` compares runs on the receipts they have in common, e.g. a 20-receipt test
  against a full run.

## 2. Remaining mistakes of the qwen3:4b baseline

New script: `scripts/error_report.py <run>` lists every wrong amount with the OCR line that holds the
true value. The baseline (#57) made 38 amount mistakes on 100 receipts:

| Pattern | Count | Example |
|---|---|---|
| Tax left empty when labelled "P.Rest", "PResto" or "P.Fest" (*pajak restoran*, restaurant tax) or even "PB1" | 8 | `P.Rest 10% 5,592` → tax empty |
| Service charge "SVC CHG" taken as tax | 2 | `SVC CHG 6% 14,580` → tax 14580 |
| Change = 0 left empty | 5 | CORD records change 0 |
| Total copied into subtotal | 4 | `TT 20.000` → subtotal 20000 |
| Wrong total: TOTAL instead of GRAND TOTAL, or "Bayar" (payment) taken as total | 3 | |
| Decimals read as digits | 1 | `Rp5272.73` → 527273 |
| OCR misread, so the extraction step can't fix it | 2 | `3T0TAL 74.983` (truth 174,983) |

Two candidate fixes, tested in section 4:
- **F6:** a short list of common labels per amount (P.Rest = tax, SVC CHG = service, GRAND TOTAL before
  TOTAL, Bayar = cash), plus "drop the 2 decimals".
- **F7:** "a printed 0 is 0, not null".

### Items: where the extra items come from (decision #60)

The model lists 260 items where the receipts have 221 (precision 0.67, recall 0.78). New script
`scripts/item_errors.py` sorted the 87 predicted items that match nothing:

| Why it didn't match | Count |
|---|---|
| **It's a topping or option** ("+ extra cheese") that CORD stores *inside* the main item | **32** |
| Name 50–80 % similar (OCR typo) | 18 |
| Right name, wrong price (often the unit price instead of the line total: 2 × 12,000 → 12,000) | 12 |
| Right name, wrong count (count glued to the name: "2JAMUR", "ES KOPI SUSU4") | 11 |
| An extra line that isn't an item at all | 10 |
| Right name, count and price both wrong | 4 |

**A scoring inconsistency, corrected.** Decision #44 said sub-items are *ignored*, but that only applied
to the answer key: if the model listed a topping, it still counted as a wrong extra item. I added a
second item score, **`item F1 (subs neutral)`**, in which a predicted topping counts neither for nor
against the model.
- The **original item F1 stays the official number**, so all earlier results remain comparable.
- The new score is reported next to it.
- The baseline scores 0.72 on the original and **0.77 subs neutral**.
- `scripts/compare_extraction.py` now re-scores every run from its saved answers, so old and new runs use
  exactly the same scoring code.

## 3. Production command: `python -m ocr_agent extract` (decisions #59, #62)

```
python -m ocr_agent extract photo1.jpg photo2.jpg --out results.json [--ocr-device cpu]
```
- It takes receipt photos and prints JSON. For each photo you get:
  - `receipt`: merchant, date, items, the amounts
  - `checks_passed`: whether the amounts add up
  - `check_errors`
  - `ocr_text`, which shows what the model read
  - the time taken
- **`checks_passed: false` means "have a human look at this one".** The receipt's arithmetic didn't add
  up even after the retries.
- Phone photos are turned upright using the rotation stored in the file (the EXIF flag).
- A file that fails, for example because it's unreadable, gets an `error` entry, and the other photos are
  still processed.
- All production settings live in one place: `PRODUCTION` in `ocr_agent/pipeline.py`.

**A bug found and fixed.** OCR on the CPU crashed in PaddlePaddle 3.4. The cause is a known bug in its
oneDNN (Intel CPU acceleration) path. Fix: CPU runs now switch oneDNN off (`ocr_agent/ocr.py`). That
works, but takes 5–12 s per photo.

**OCR on GPU vs CPU** (smoke test on 3 training photos; all three totals correct either way):

| OCR on | OCR time per photo | LLM time | LLM still fully on GPU? |
|---|---|---|---|
| CPU | 5–12 s | 3–12 s | yes |
| **GPU** | **0.2–1.8 s** | 3–11 s | **yes** |

The OCR models are small enough to share the 4 GB card with the LLM. **Decision:** OCR runs on the GPU by default, and `--ocr-device cpu` is the fallback when the GPU is busy. The test run (section 5) confirmed GPU OCR on 100 receipts.

## 5. The final, one-time run on the test split (decision #63)

Frozen settings: mobile OCR **on the GPU**, run live from the photos, plus qwen3:4b, `num_gpu=99`, and the
final prompt. Script: `scripts/final_test_run.py`. Folder:
`results/runs/20261216-2016_test_endtoend_ocr-gpu0`.

| Field | Validation (tuned on) | **Test (honest)** | Target |
|---|---|---|---|
| Total | 96 % | **87 %** | ≥ 90 % ✗ |
| Subtotal | 94 % | 93 % | |
| Tax | 94 % | **94 %** | ≥ 85 % ✓ |
| Service | 100 % | 100 % | |
| Discount | 97 % | **94 %** | ≥ 90 % ✓ |
| Cash | 98 % | 94 % | |
| Change | 94 % | 93 % | |
| Item F1 | 0.75 | **0.67** | ≥ 0.60 ✓ |
| Item F1 (subs neutral) | 0.79 | 0.68 | |
| Answers that add up (checks passed) | – | 65 % | |
| Time per receipt | 6.8 s (LLM only) | **9.5 s** (OCR 1.1 + LLM 8.4) | |
| Peak GPU memory | | 3.9 of 4.0 GB | |

**3 of the 4 targets are met on test. Total misses: 87 % against 90 %.**

**Why total is lower on test.** I diagnosed the 13 wrong totals. I didn't use the diagnosis to change any
settings, because that would make the test number dishonest.
- **5: the OCR misread the total.** The true value isn't anywhere in the OCR text, so no LLM could get it
  right. On test, only 93 % of totals are readable after OCR, against 97 % on validation. Test photos
  are harder, and OCR test CER is 6.72 % against 4.86 % on validation.
- **5: CORD has no `total_price` for the receipt**, so any total the model writes counts as "invented".
  At least one of these (#37) is really correct: CORD files that total under a different label
  (`total_etc`), and the model's 20,000 matches it. Two more use the subtotal or cash amount as the
  total on receipts that print no total line, which is a reasonable reading. I did **not** change the
  scoring after seeing this, for the same reason as above.
- **3: genuine model mistakes.**
  - "9.500,00" (European format, comma as the decimal mark) became 950,000.
  - Two receipts where the OCR put labels and values on the wrong lines ("TOTAL ·50,000" was really
    the cash line).

**Some overfitting, as expected.** Items fell from 0.75 on validation to 0.67 on test. Part of the
validation gains came from tuning on those exact 100 receipts. That's normal, and it's exactly why test
was kept separate.

**GPU memory is tight.** Peak 3.9 of 4.0 GB with OCR and LLM both on the GPU. It worked for all 100
receipts. If another program uses the GPU, use `--ocr-device cpu`, which is slower but safe.

---

## 6. What I recommend next (not done; each needs your decision)

1. **Comma-decimal rule**: "9.500,00" = 9500. A general formatting rule, cheap to add.
   *Caveat:* I found it by looking at test, so validate it on validation only, and report the test number
   above as the official one.
2. **Better OCR for the total line.** OCR now limits total accuracy on test (ceiling 93 %). Options:
   - the server OCR config, which is more accurate, but GPU memory is already tight;
   - a re-read of just the total region, which is the "tool agent" (version B, #36).
3. **A larger or newer model**, if a bigger GPU is available. qwen3:8b would likely help, but it doesn't
   fit in 4 GB.
4. **Scoring:** decide whether CORD's `total_etc` should count as an alternative total. This must be
   decided on principle, not because it raises the test number.

## 7. Every file I changed or added

| File | What |
|---|---|
| `ocr_agent/extract.py` | fixes F6–F9; `llm_options` passed to Ollama |
| `ocr_agent/evaluate.py` | `llm_options` recorded in run name and summary |
| `ocr_agent/__main__.py` | `agent-eval --opt KEY=VALUE`; new `extract` command |
| `ocr_agent/pipeline.py` | **new**: production pipeline and the single `PRODUCTION` settings |
| `ocr_agent/ocr.py` | CPU runs turn off oneDNN (Paddle bug) |
| `ocr_agent/fields.py` | sub-item-neutral item score (#60) |
| `tests/test_prompts.py`, `tests/test_fields.py`, `tests/test_pipeline.py` | tests for all of the above: **77 pass** |
| `scripts/start_ollama.ps1` | start/stop Ollama correctly (models on C:, frees the GPU) |
| `scripts/compare_extraction.py` | re-scores runs, adds the subs-neutral column and model name |
| `scripts/compare_subset.py`, `error_report.py`, `item_errors.py`, `test_total_diagnosis.py` | analysis tools |
| `scripts/final_test_run.py` | the one-time test run (#41) |
| `docs/extraction_stage.md` | **new**: plain-language explainer of the whole extraction stage |
| `docs/eval_harness.md` | link to the new explainer |
| `requirements.txt` | re-frozen (`ollama==0.6.5` added) |
| `CLAUDE.md` | decisions #58–#63, resume pointer |
| `results/prompt_fixes_4b.csv`, `results/model_size.csv`, `results/option_b.csv` | raw comparison tables |

## 4. Prompt fixes on qwen3:4b (decision #61)

Same keep rule as before: the targeted field must gain at least 2 points, and no other field may lose
more than 3 (item F1: 0.03). Every run uses `num_gpu=99` and is compared with the GPU baseline.

| Prompt | Total | Subtotal | Tax | Service | Discount | Cash | Change | Item F1 | Item F1 (subs neutral) | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| B2 (baseline) | 95 | 91 | 92 | 98 | 97 | 96 | 94 | 0.70 | 0.75 | |
| B2 + **F6** labels + decimals | 95 | **94** | **95** | **100** | 97 | **98** | 94 | 0.70 | 0.76 | **KEEP** |
| B2 + F7 "0 is 0" | 95 | 92 | 88 | 97 | 97 | 94 | 94 | 0.71 | 0.76 | drop (tax −4) |

- **F6** names the common labels for each amount: P.Rest/PResto = tax, SVC CHG = service, GRAND TOTAL
  before TOTAL, Bayar/Tendered = cash. It also says to drop 2 decimals ("5272.73" → 5272). It improved
  four fields and made none worse. Average amount accuracy went from 94.7 % to 96.1 %.
- **F7** ("if 0 is printed, use 0") didn't fix the change-0 cases and cost 4 points of tax, so I dropped it.

Then two item fixes, built from the item analysis above:

| Prompt | Total | Subtotal | Tax | Service | Discount | Cash | Change | Item F1 | Item F1 (subs neutral) | s/receipt | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B2 + F6 | 95 | 94 | 95 | 100 | 97 | 98 | 94 | 0.70 | 0.76 | 8.0 | |
| B2 + F6 + **F8** price = line total, split glued counts | 96 | 94 | 95 | 100 | 97 | 98 | 94 | **0.73** | 0.78 | 7.0 | KEEP |
| B2 + F6 + **F9** toppings belong to their item | 96 | 95 | 94 | 100 | 97 | 98 | 94 | 0.72 | 0.77 | 8.0 | KEEP |
| **B2 + F6 + F8 + F9 (final)** | **96** | **94** | **94** | **100** | **97** | **98** | **94** | **0.75** | **0.79** | **6.8** | **FINAL** |

**Final prompt** = v1 + the two worked examples + F2 (PB1 = tax) + F6 + F8 + F9. Raw numbers are in
`results/prompt_fixes_4b.csv`, and every run folder is in `results/runs/`.

**Honest caveat.** All of this tuning used the validation split. Some of the gain may be specific to
those 100 receipts, which is called overfitting. The test split (section 5) was never used for tuning,
so it gives the real number.
