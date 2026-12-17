# Methodology

How the receipt reader works, how it is measured, and what was tried on the way. The README has the headline
numbers; this page explains where they come from.

## 1. Data and fair testing

The benchmark is [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2): photos of Indonesian shop
receipts with an answer key per receipt (every printed word with its box, plus the structured fields). It has
800 train, 100 validation and 100 test receipts.

- **Train** is used only as a source of worked examples for the prompt and to measure rules that never fire
  on validation (P1 below).
- **Validation** is where every setting was compared and chosen.
- **Test** is only used to report numbers, end to end (live OCR + LLM), with frozen settings. It was run twice;
  see §5 for why.

CORD blurs shop names and dates, so merchant and date are extracted but cannot be scored.

## 2. The pipeline

### 2.1 OCR: PaddleOCR PP-OCRv5 mobile

| Setting | Value | Why |
|---|---|---|
| Model | PP-OCRv5 **mobile** (detection + recognition) | Same accuracy as the server model on validation (CER 4.86 vs 4.89 %), 3× faster, and it fits on a 4 GB GPU next to the LLM. The server model does not. |
| Detection image size | longest side capped at 2,000 px | Larger photos (some are > 3,500 px) ran out of GPU memory. Recognition still reads crops from the full-resolution photo. |
| Detection box threshold | 0.4 (PaddleOCR default 0.6) | Small isolated digits (item counts like "1") were often not detected at all. 0.4 cut missed digits from 80 to 64 on validation and lowered CER from 5.11 to 4.86 %. |
| Orientation / unwarping | off | Not needed on this data. |

**Reading order with tilt correction.** OCR returns boxes, not lines. The photo's tilt is estimated from the
top edges of the boxes (a length-weighted median, ignoring edges steeper than 30°). Box positions are rotated
level, then boxes that overlap vertically by at least 50 % of the shorter one are joined into a line, left to
right. On tilted photos this matters: validation CER fell from 6.18 to 5.11 %.

### 2.2 Extraction: qwen3:4b via Ollama

The OCR text (all lines, in reading order) goes to a local LLM, which returns the receipt as JSON:
merchant, date, items (name, count, price), subtotal, tax, service, discount, total, cash and change.

- **Model:** qwen3:4b, with thinking mode off and temperature 0. Ollama's structured output forces the
  answer into the JSON schema (`ocr_agent/schema.py`). `num_gpu=99` keeps every layer on the GPU. Without it
  a third of the model ran on the CPU and a receipt took about 21 s instead of 7.
- **Prompt:** a short base prompt, plus the fixes below, each switched on by a flag in `ocr_agent/extract.py`.

| Flag | What it adds |
|---|---|
| `EX` | Two solved receipts from the **train** split as worked examples (OCR text in, correct JSON out). |
| `F2` | "PB1" (Indonesian restaurant tax) is tax. |
| `F6` | A list of the labels each amount appears under (e.g. SVC CHG = service, Bayar/Tendered = cash), and "drop 2 decimals". |
| `F8` | An item's price is its line total; a count glued to a name ("2JAMUR") is split off. |
| `F9` | Toppings and options belong to the item above them, not to new items. |
| `P1` | Python, after the model: an amount the model read 100× too big (`9.500,00` → 950 000) is snapped back to the printed value. It only fires when the printed amount has an unmistakable cents format (`9.500,00`, `1,234.50`, `46636.00`), because a looser version wrongly "fixed" `15,00` (an OCR misread of `15,000`). |
| `P2` | Python, after the model: minus signs are dropped (amounts are stored positive) before the checks. |

Production uses `EX F2 F6 F8 F9 P1 P2` (`PRODUCTION` in `ocr_agent/pipeline.py`). Other flags (F1, F3–F5, F7)
were tried and dropped; they stay in the code so the experiments can be re-run.

### 2.3 Checks and retries

Python then checks the arithmetic. Each check passes if any valid form holds:

- the items add up to the subtotal (or to the total if there is no subtotal);
- subtotal + tax + service − discount = total (or subtotal = total, when tax is included);
- cash − total = change.

Amounts count as equal within 1 % of the total, because shops round. If a check fails, the errors go back to
the model, which gets up to 2 retries. If the checks still fail, the answer is returned with
`checks_passed: false` so a person can review it.

Two more safety nets:
- if the OCR text holds no digit at all (blank page, selfie), the model is not called;
- amounts printed nowhere in the OCR text are listed under `not_found_on_receipt`.

## 3. How it is scored

**OCR: character error rate (CER).** Both the OCR output and the answer key are turned into reading-order
text, whitespace is normalised, and the edit distance is pooled over the split (all edits ÷ all reference
characters). CORD only labels part of each receipt (the store header, for example, is not labelled), so the
headline CER keeps only predicted boxes that cover at least 50 % of a labelled word. A raw CER without this
filter is also saved as a diagnostic.

**Fields: accuracy over all 100 receipts.** A field is right if the value matches the answer key, or if both
are empty. Predicting an amount the receipt does not have counts as wrong. Before comparing, amounts are
normalised: currency and spaces removed, a trailing separator with exactly 2 digits treated as cents and
dropped, other `.` and `,` treated as thousands separators. When CORD has no `total_price` but has `total_etc`
(a printed total filed under another label), that counts as the total; the stricter rule is also reported.

**Line items: F1, pooled over the split.** A predicted item is correct only if its name is at least 80 %
similar to a true item (case and spaces ignored), and its count and price match exactly. A missing count means
1. CORD stores toppings and options as sub-items. A variant of the metric that counts a predicted sub-item
neither right nor wrong is also reported ("subs neutral"); the headline uses the strict one.

**Checks passed:** the share of receipts whose final answer passes all arithmetic checks. It is not an
accuracy measure (an empty answer passes trivially), but it is what a user sees: which receipts need review.

## 4. What was tried

Every change was measured on validation and kept only if it helped.

| Step (validation) | Total | Item F1 | s / receipt |
|---|---|---|---|
| qwen3:1.7b, base prompt | 82 % | 0.48 | 4.6 |
| + worked examples (`EX`) + "PB1 = tax" (`F2`) | 86 % | 0.60 | 5.6 |
| switch to qwen3:4b, same prompt | 95 % | 0.72 | 20.9 |
| all layers on the GPU (`num_gpu=99`) | 95 % | 0.70 | 8.0 |
| + label list, line-total and topping rules (`F6 F8 F9`) | **96 %** | **0.75** | 6.8 |
| + Python fixes `P1` and `P2`, end to end with live OCR | 96 % | 0.74 | 6.7 |

The three prompt rules helped together (item F1 +0.05, 95 % range +0.01 to +0.08), but each rule's own gain
is within chance. P1 never fires on validation (no receipts in that format). On the 43 train receipts that
print their total with cents, it raised total accuracy from 86 % to 95 %, and nothing got worse.

**Dropped, because the numbers said so:**

- **llama3.2:3b:** total 59 % against 82 % for qwen3:1.7b, and slower.
- **qwen3 thinking mode:** 21× slower and less accurate (total 69 vs 86 % on the same 36 receipts). It
  computed amounts that add up instead of copying the printed ones.
- **A longer, rule-heavy prompt:** the 1.7B model left every amount empty on half the receipts.
- **Flash attention and an 8-bit KV cache:** no speed-up.
- **"A printed 0 is 0" (`F7`):** tax −4 points.

**A tool-calling agent (version B, `ocr_agent/agent.py`).** When the checks fail, version B lets the model
call tools:
- `reread_lines` cuts lines out of the photo, enlarges them and runs OCR again;
- `calculate` does exact arithmetic.

The re-reading works: on one validation receipt the first pass read `Total: 15,00`, and the re-read found
`15,000`. But with tools switched on, the 4B model wrote long free-text reasoning and sometimes invented a
receipt. Once that free text was capped and dropped, it never chose to call a tool itself, so the re-reads
came from a Python fallback. A full validation run was judged against a rule fixed before the run: no field
may drop by more than 1 point, at least +3 points of receipts must pass the checks, and it must stay under
12 s per receipt.

| | Version A (production) | Version B |
|---|---|---|
| Total / tax | 96 / 94 % | 97 / 96 % |
| Subtotal | 92 % | 90 % |
| Receipts passing the checks | 76 % | 78 % |
| Time per receipt | 6.7 s | 17.3 s |

It failed all three conditions, so production stays version A. Version B can still be run with
`python scripts/endtoend_run.py --agent`. The lesson: a 4B model on a 4 GB GPU does not reliably choose to use
tools.

## 5. The test runs, and how sure the numbers are

**Two test runs.** The first test run (16 Dec) was the planned one-time run. Its errors were then examined, and
one was a genuine model mistake: `9.500,00` read as 950 000. That led to P1 and P2, which were measured on
train and validation, not on test. Because the idea came from a test error, the second run (17 Dec, frozen
settings plus P1/P2, run once) is slightly optimistic. Both are shown in the README.

**Chance.** One receipt is one point. The model is also not bit-for-bit repeatable on a GPU, even at
temperature 0: two identical validation runs differed on 2 of 100 answers. Differences between runs are
therefore tested with a paired bootstrap over receipts (`ocr_agent/stats.py`,
`scripts/compare_extraction.py --ci`), which gives a 95 % range for each change. All differences between the
two test runs fall within chance, except the one receipt P1 fixed.

**Why total misses its 90 % target on test** (from the first run's misses, analysed after the run):
- 5 receipts: the OCR misread the total line itself;
- 4 receipts: CORD's answer key has no labelled total;
- 3 receipts: genuine model errors, one of which P1 now fixes.

## 6. The saved runs

The runs behind the README numbers are in [results/](../results/). Each has a `summary.json` (settings,
scores, speed, memory) and the per-receipt outputs. Any two runs can be compared with
`python scripts/compare_extraction.py <run1> <run2> --ci` (needs the dataset for re-scoring).
