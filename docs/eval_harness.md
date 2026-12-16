# The evaluation harness, explained

> The extraction stage (LLM, prompt, field scoring, final results) is explained in
> [extraction_stage.md](extraction_stage.md).

> Status (2026-12-05): **built, not yet run.** All modules in §8 exist; the PaddleOCR models still
> have to be downloaded before the first benchmark. Decisions #12–15 in `CLAUDE.md` fix the main
> choices. Anything marked **(proposed)** or **(open)** still needs your approval before it is coded.
> The data description in section 3.3 has been checked against all 1,000 CORD receipts.

---

## 1. What a harness is and why this project needs one

An **evaluation harness** is the part of the project that answers one question with numbers:
*"How good is the system right now, and did my last change make it better or worse?"*

It does four things, always in the same way:

1. **Loads** a fixed set of receipts whose correct answers are known (the *ground truth*).
2. **Runs** the system on each receipt (first just PaddleOCR, later the full OCR + LLM agent).
3. **Scores** each output against the ground truth with fixed metrics.
4. **Saves** the scores to `results/`, so two runs can be compared side by side.

Why it matters for this project:

- **Comparisons you can trust.** Decision #8 says we compare *PaddleOCR configurations* (server vs
  mobile models, preprocessing...). A comparison only means something if every configuration is
  run on the same images and scored by the same code. The harness guarantees that.
- **Working rule 2** ("report metrics after every change") is impossible without it.
- **Portfolio value.** "I built an agent" is weak. "I built an agent, and here is a table showing that
  self-correction lifted total-amount accuracy from X % to Y % on CORD's test split" is what recruiters
  remember. The harness produces that table.

---

## 2. The big picture

```
  data/cord-v2/data/*.parquet
            │
            ▼
 ┌─────────────────────┐   one receipt at a time:
 │ 1. LOADER (pyarrow) │── image bytes + ground_truth JSON string
 └─────────────────────┘
            │
            ├──────────────────────────────┐
            ▼                              ▼
 ┌─────────────────────┐        ┌──────────────────────────┐
 │ 2. SYSTEM UNDER TEST│        │ 3. GROUND-TRUTH BUILDER  │
 │  PaddleOCR (config) │        │  valid_line → GT text    │
 │  (later: + agent)   │        │  gt_parse  → GT fields   │
 └─────────────────────┘        └──────────────────────────┘
            │ predicted text/boxes          │ reference text/fields
            │ (+ JSON fields, later)        │
            └──────────────┬────────────────┘
                           ▼
                ┌──────────────────────┐
                │ 4. METRICS           │  CER, WER, field exact match,
                │                      │  line-item F1, latency, RAM/VRAM
                └──────────────────────┘
                           ▼
                ┌──────────────────────┐
                │ 5. REPORT            │  results/<run>.json  (summary)
                │                      │  results/<run>.csv   (per receipt)
                └──────────────────────┘
```

You start it with one command (decision #15):

```powershell
.\.venv\Scripts\python.exe -m ocr_agent eval --split test --config <name>
```

`--split` picks which part of CORD to use (section 3.2). `--config` picks which PaddleOCR setup to run,
e.g. `server` or `mobile`. The format of these configurations is still **(open)**.

---

## 3. The data: CORD v2

### 3.1 What it is

CORD (Consolidated Receipt Dataset) is a set of photos of real Indonesian shop and restaurant receipts,
published by NAVER Clova. Each photo comes with two kinds of labels: what text is written where, and what
that text *means* (item name, price, total...). It is a standard benchmark, so our numbers can be
compared with published work.

### 3.2 The three splits, and why we must not cheat with them

| Split | Receipts | What we use it for |
|---|---|---|
| `train` | 800 | Not needed while we don't train models. Could later supply few-shot examples for the LLM prompt. |
| `validation` | 100 | **Tuning.** Try variants here (thresholds, preprocessing, prompts) and pick the best. |
| `test` | 100 | **Final, headline numbers.** Run it after choices are made, not to make them. |

The rule: **never choose settings by looking at test scores.** If you try 10 variants on `test` and
keep the best, the winning number is partly luck fitted to those exact 100 images, so it overstates how
the system does on new receipts. Recruiters who know ML will ask about this. "Tuned on validation,
reported on test" is the correct answer.

### 3.3 What one row of the parquet file contains

Each row has two columns (confirmed from `dataset_infos.json`):

- `image`: the receipt photo (JPEG/PNG bytes).
- `ground_truth`: **one string** containing JSON. Below is a real one: test receipt `image_id` 13,
  trimmed to 2 of its labelled lines. It was checked on 2026-12-04 by reading all 1,000 receipts; the
  full statistics are in `results/cord_inspect.json`.

```jsonc
{
  "gt_parse": {                                   // the MEANING: what we score fields against
    "menu": [                                     // line items
      {"nm": "BASO KUAH", "unitprice": "43.636", "cnt": "1", "price": "43.636"},
      {"nm": "A.MINERAL GELAS", "unitprice": "3,000", "cnt": "1", "price": "3,000"}
    ],
    "sub_total": {"subtotal_price": ["46.636", "46.636"], "tax_price": "4.664"},
    "total": {"total_price": "51.300", "cashprice": "52.000", "changeprice": "700"}
  },
  "valid_line": [                                 // the TEXT and WHERE it is: what we score OCR against
    {"category": "menu.nm", "group_id": 3, "sub_group_id": 0,
     "words": [
       {"text": "BASO", "row_id": 1481446, "is_key": 0,
        "quad": {"x1": 132, "y1": 558, "x2": 200, "y2": 558, "x3": 200, "y3": 590, "x4": 132, "y4": 590}},
       {"text": "KUAH", "row_id": 1481446, "is_key": 0, "quad": {"...": "..."}}
     ]},
    {"category": "menu.cnt", "group_id": 3, "sub_group_id": 0,
     "words": [{"text": "1", "row_id": 1481446, "is_key": 0, "quad": {"...": "..."}}]}
  ],
  "meta": {"version": "2.0.0", "split": "test", "image_id": 13,
           "image_size": {"width": 864, "height": 1296}},
  "roi": {"...": "outline of the receipt paper in the photo"},
  "repeating_symbol": [["... '==' separator lines, with boxes ..."]],
  "dontcare": []
}
```

What the inspection found (test split, unless noted):

- **No merchant name, no date. Confirmed.** None of the 24 label categories in any split refers to a
  store, address, phone, date or time. So decision #14 stands: those fields can be *extracted* but not
  *measured* on CORD.
- **Only part of the printed text is labelled.** `valid_line` holds only text in those 24 categories
  (items, subtotals, totals, payment). Anything else printed on the receipt (header, date, cashier,
  "THANK YOU", `==` separators) has no text in the ground truth. PaddleOCR *will* read it. Section 4.5
  explains why this matters a lot for CER.
- **Prices come in many formats, in one dataset.** Most common: `61,000` (83×), `135,000` (34×),
  `61.000` (33×), `Rp 61.000`, `5,000`, `61000`, and occasionally **decimals** like `46636.00`. Some
  are just `-`. Commas and dots each act as thousands separators on different receipts.
- **A value can be a list.** `subtotal_price` above is `["46.636", "46.636"]` because it is printed twice.
  The loader must handle a string *or* a list.
- **`menu` is not always a list.** 39 of 100 test receipts have a single item stored as a plain object
  `{...}` instead of a list `[{...}]`. The loader turns both into a list.
- **Items don't always have every field.** Of 251 test items, all 251 have a name (`nm`), 246 a `price`,
  only **220 a count (`cnt`)**. Some have `unitprice` (67), `discountprice`, or nested sub-items
  (`sub`, 22: e.g. "extra cheese" under a burger).
- **Fields aren't always present.** Test receipts with a total: 95 of 100. With a subtotal: 65. With a
  tax line: 43. Items per receipt: 1–11, mean 2.5.
- **`quad`** gives the four corners of a word's box (x1,y1 = top-left, then clockwise). Four points
  rather than a rectangle, because photos can be tilted.
- **`row_id`** groups words printed on the same line. The ids are large arbitrary numbers (`1481446`), so
  they say *which* words share a line but **not the line order**. Rows are ordered by their vertical
  position instead (section 4.1).

### 3.4 How the loader reads it (decision #12)

`pyarrow` opens the parquet files and yields one receipt at a time, without unpacking the 2.2 GB
dataset anywhere. Reading one at a time matters: your laptop has 7.4 GB RAM, and loading all 800
training images at once would waste a large share of it. For each receipt the loader hands back:
an id, the decoded image, and the parsed `ground_truth` dict.

---

## 4. Scoring OCR: CER and WER (decision #13)

### 4.1 Turning both sides into plain text

OCR output is a bag of boxes, each with some text. To compare it with the ground truth, both sides are
first turned into one **plain-text version of the receipt**, read the way a human reads it:

- **Ground truth:** group the `valid_line` words by `row_id`; order the rows top to bottom by their
  average y (the `row_id` numbers themselves carry no order); inside each row, sort words left to
  right by the x of their box; join the words with spaces; join the rows with newlines.
- **Prediction:** PaddleOCR has no `row_id`. Its boxes are grouped into rows by **vertical position**:
  boxes whose vertical centres are close count as one line. Then they are sorted left to right the same way.
  How close is "close" is a threshold, **(open)**: e.g. "the boxes overlap by at least half their height".

Example. Ground truth after this step:

```
ICE TEA 2 16.000
NASI GORENG 1 35.000
TOTAL 56.100
```

PaddleOCR output after the same step:

```
ICE TEA 2 16.000
NASI G0RENG 1 35.000
TOTAL 56,100
```

The cost of this approach (why it was chosen, and what it gets wrong): if OCR reads every word
correctly but groups a line differently (e.g. it merges two lines), the score goes down even though the
reading was right. The rejected alternative, box-matched scoring, avoids that but is much more code and
has its own threshold. Whole-receipt CER is the standard metric in OCR papers, so our numbers can be
compared with theirs.

### 4.2 CER: Character Error Rate

CER counts the **smallest number of single-character edits** needed to turn the prediction into the
reference (this count is the *Levenshtein distance*), divided by the reference length:

```
CER = (S + D + I) / N
  S = substitutions  (wrong character)
  D = deletions      (a character the OCR missed)
  I = insertions     (an extra character the OCR invented)
  N = number of characters in the reference
```

In the example above, `G0RENG` has one substitution (`0` for `O`) and `56,100` has one (`,` for `.`).
That is 2 edits. With about 50 characters in the reference, CER ≈ 2/50 = **4 %**.

- Lower is better. 0 % means a perfect transcription.
- CER **can exceed 100 %** if the OCR invents a lot of text. That's not a bug.
- `jiwer.cer(reference, prediction)` computes it.

### 4.3 WER: Word Error Rate

The same formula, counted in **words** instead of characters. In the example, 2 of 10 reference words
are wrong (`G0RENG`, `56,100`), so WER = **20 %**.

WER is always much higher than CER for the same output, because one wrong character spoils a whole
word. Report both: CER shows reading precision, WER shows how many words a human would need to fix.

### 4.4 Text normalisation before scoring (open)

Should `Total` vs `TOTAL`, or double spaces, count as errors? The usual choice: collapse repeated
whitespace and keep case and punctuation (punctuation matters on receipts: `56.100` vs `56,100` is a
real error). This is **(open)**, for you to confirm.

### 4.5 The unlabelled-text problem (open)

Section 3.3 showed that the ground-truth text covers only the labelled parts of the receipt. PaddleOCR
reads *everything*: header, date, cashier name, "THANK YOU", separator lines. In the CER formula all
that extra text counts as **insertions**, even though it was read correctly:

```
Reference (labelled only):  BASO KUAH 1 43.636 ...                     ~60 chars
Prediction (whole receipt): RM SEDERHANA / 12-03-2019 14:22 / KASIR: ANI /
                            BASO KUAH 1 43.636 ... / TERIMA KASIH       ~150 chars
→ CER could reach 100 %+ with every character read perfectly
```

A CER like that measures *how much unlabelled text the receipt has*, not *how well PaddleOCR reads*.
Three ways to handle it, for you to choose:

- **Filter:** before scoring, keep only predicted boxes that overlap a labelled word box. The CER then
  measures reading quality on the labelled text. Detection errors elsewhere on the receipt are not
  counted.
- **Raw:** score everything as is. Simple, but the number is inflated and hard to interpret.
- **Both:** filtered CER as the headline, raw CER as a diagnostic. The gap between them shows how much
  unlabelled text there was.

---

## 5. Scoring fields (decision #14)

### 5.1 When this applies

**Field scores need structured JSON output**, which PaddleOCR alone does not produce: it only gives
text. So:

- **First benchmark (PaddleOCR only):** CER, WER, latency and memory only. No field scores.
- **Once the agent exists** (or any step that turns text into JSON): field scores too.

### 5.2 Exact match on total, subtotal and tax

For each receipt, compare the predicted value with the `gt_parse` value:

| Field | Ground-truth location in `gt_parse` |
|---|---|
| total | `total.total_price` |
| subtotal | `sub_total.subtotal_price` |
| tax | `sub_total.tax_price` |

Before comparing, both sides go through **numeric normalisation**, so that formatting differences are
not scored as errors. The real data (section 3.3) shows why a plain "keep the digits" rule fails:

```
"51.300"      → 51300     dot = thousands separator
"Rp 51,300"   → 51300     comma = thousands separator
"46636.00"    → 46636     ← "keep digits" would give 4663600, 100× too big
"-"           → (empty)   treated as "no value"
```

**(proposed)** rule: remove currency text and spaces; if the value ends in a separator followed by
exactly **2** digits, those are decimals (cents) and are dropped; all other dots and commas are
thousands separators. If a ground-truth value is a list (`["46.636", "46.636"]`), any of its values
counts as a match.

The score per field is **accuracy** = receipts where it matches ÷ receipts where the field exists in
the ground truth (test split: total 95, subtotal 65, tax 43).

Watch out:
- **Missing fields.** 57 of 100 test receipts have no tax line. Those receipts are left out of the tax
  denominator rather than counted as correct. Whether a *predicted* tax on a no-tax receipt counts as a
  false alarm is **(open)**.
- **Other currencies.** The 2-digit-decimal rule fits rupiah. For TND (3 decimals, e.g. `12.500` =
  twelve and a half dinars) it would be wrong; that's a concern for the CLI, not for scoring on CORD.

### 5.3 Line-item F1

A receipt has several items; the prediction might get some right, miss some, and invent others.
F1 measures this as a single number.

**Proposed rule:** an item counts as correct only if its **name, count and price all match** after
normalisation (names compared ignoring case and extra spaces; count and price as numbers).
Then, per receipt:

```
TP (true positives)  = predicted items that match a ground-truth item (each GT item used once)
Precision = TP / number of predicted items      "of what I output, how much was right?"
Recall    = TP / number of ground-truth items   "of what was there, how much did I find?"
F1        = 2 · Precision · Recall / (Precision + Recall)
```

Worked example: ground truth has 4 items. The system outputs 3, of which 2 are fully correct and 1 has a
wrong price.

```
Precision = 2/3 = 0.67    Recall = 2/4 = 0.50    F1 = 2·0.67·0.50 / 1.17 = 0.57
```

Why F1 rather than plain accuracy: you can't game it. Outputting nothing gives recall 0; outputting
everything gives terrible precision. Only a system that finds the right items, and only those, scores high.

Real-data complications (section 3.3): 31 of 251 test items have **no count**, and 22 have **sub-items**.
**(open):** for an item with no `cnt`, match on name + price only, or treat the count as 1? Score
sub-items as separate items, or ignore them?

**(open):** whether a near-miss name (`NASI G0RENG` vs `NASI GORENG`) should count as a match.
Strict exact match is the simplest and most common choice; a fuzzy name match (e.g. ≥ 90 % similar)
is kinder to OCR typos. Also **(open)**: averaging per receipt, then over receipts, vs counting all
items across the split together. They give slightly different numbers.

---

## 6. Speed and memory

Measured on every run, because "it works but takes 40 s per receipt on a 4 GB GPU" matters:

| Metric | How it is measured (proposed) | Why it matters |
|---|---|---|
| Seconds per receipt, per stage | `time.perf_counter()` around each stage | Shows where time goes (OCR vs agent) |
| Model load time | Timed once, reported separately | The first receipt is slow because models load. Mixing it in would distort the average |
| Peak GPU memory | Paddle's own counters: *allocated* (what the models actually used) and *reserved* (what Paddle held from the GPU, always ≥ allocated). `nvidia-smi` was dropped: on Windows laptop GPUs it usually can't report memory per process | Your GPU has 4 GB, and later Ollama has to share it |
| Peak RAM | `psutil`: the process's peak working set (the most RAM it held at any moment) | Your laptop has 7.4 GB |

A **warm-up** (running one receipt before timing starts) is the usual way to keep model loading out of
the average. Whether to do this is **(open)**.

---

## 7. What a run produces

Each run gets **its own folder** (decision #21):

```
results/runs/20261205-1030_test_server/
├── summary.json        the numbers you quote
├── receipts.csv        one row per receipt
└── predictions.jsonl   raw OCR output (text + boxes) for every receipt
```

`predictions.jsonl` is what makes this layout worth it. If a scoring rule changes later (say the line
threshold), the run can be **re-scored from the saved predictions** in seconds, without running
PaddleOCR again for minutes.

**Summary JSON:** the numbers you quote:

```jsonc
{
  "run": "test_server_20261205-1030",
  "split": "test", "config": "server", "n_receipts": 100,
  "versions": {"paddle": "3.4.0", "paddleocr": "3.8.0"},
  "ocr":    {"cer": 0.061, "wer": 0.182},
  "fields": null,                      // filled in once something outputs JSON
  "speed":  {"model_load_s": 9.4, "ocr_s_per_receipt": 1.3},
  "memory": {"peak_vram_mb": 1830, "peak_ram_mb": 2410}
}
```
*(numbers above are invented to show the shape, not results)*

**Per-receipt CSV:** one row per receipt (`image_id, cer, wer, ocr_seconds, ...`). This is where you
**find failures**: sort by CER, open the worst receipts, and see *why* they fail (blur, tilt, thermal
fading, a long receipt cut off...). That inspection is what suggests the next configuration to try.

Every summary records the library versions and the config, so an old result can always be traced
back to how it was produced.

---

## 8. Code layout (decision #20)

Flat, one file per job. The same files will be reused by the `extract` command and the agent:

```
ocr_agent/
├── __init__.py
├── data.py       ✅ built   CORD loader: parquet → Receipt(image_id, image, gt_parse, words)   §3.4
├── text.py       ✅ built   reading order, line grouping, whitespace norm, labelled filter   §4.1, §4.4, §4.5
├── metrics.py    ✅ built   CER/WER with raw edit counts; pooled and mean summaries          §4.2–4.3
├── ocr.py        ✅ built   PaddleOCR wrapper + named configs: server, mobile (decision #24)
├── evaluate.py   ✅ built   loop over receipts, warm-up, timing, memory, writes the run folder §6, §7
└── __main__.py   ✅ built   CLI: `python -m ocr_agent eval --split test --config server [--limit N]`
tests/
├── test_metrics.py   the worked examples of this document, checked in code
├── test_text.py      line grouping, reading order, the filter
└── test_data.py      the loader against the real CORD files
```

Run the tests from the project folder with `.\.venv\Scripts\python.exe -m pytest`. They pass on
2026-12-04 (17 tests, about 1.5 s). They exist so you can show that the scoring itself is correct:
a bug in the scoring code would make every number in the project meaningless.

How the pieces map to the decisions:

| Code | What it does | Decision |
|---|---|---|
| `data.iter_receipts()` | Streams receipts 8 at a time; turns a single-object `menu` into a list | #12 |
| `data.quad_to_box()` | 4 tilted corners → the enclosing rectangle | — |
| `text.gt_lines()` | GT words grouped by `row_id`, rows ordered by y | #13, #17 |
| `text.group_lines()` | Prediction boxes join a line at ≥ 50% vertical overlap (`MIN_LINE_OVERLAP`) | #17 |
| `text.normalize_whitespace()` | All whitespace runs → one space | #18 |
| `text.filter_to_labelled()` | Keeps predicted boxes covering ≥ 50% of a labelled word's box (`MIN_LABEL_COVERAGE`) | #16 |
| `metrics.char_errors()` / `word_errors()` | jiwer edit counts (S, D, I) + reference length | #13 |
| `metrics.pooled_rate()` / `mean_rate()` | Split-level summary, two ways (§4.6) | open |

### Pooled vs mean CER (open)

A split-level CER can be summarised two ways, and `metrics.py` computes both:

- **Pooled**: all edits on all receipts ÷ all reference characters. Long receipts weigh more. This is
  the usual "corpus CER" in papers.
- **Mean**: the average of the 100 per-receipt CERs. Every receipt weighs the same, so a few short,
  badly read receipts pull it up.

Which one is the headline number is **(open)**.

---

## 9. Still open (each needs your decision)

Decided 2026-12-04 (see `CLAUDE.md` #16–21): unlabelled text → both filtered and raw; line grouping →
≥ 50% vertical overlap; whitespace-only normalisation; warm-up + unit tests; flat layout; one folder
per run.

Decided 2026-12-05 (#22–27): headline CER is **pooled**; filter threshold stays **50%** (checked
visually: it drops the blurred store header and keeps labelled text); first configs are **server** and
**mobile** with extras off; configs are compared on **validation**; detection sees photos shrunk to at
most **2000 px** (the server model ran out of GPU memory on 4000 px photos); positions are
**straightened** before line grouping (§4.7).

---

## 11. First results (validation, 2026-12-05)

| Config | CER | WER | Raw CER | s / receipt | GPU memory (used / held) | RAM |
|---|---|---|---|---|---|---|
| mobile | 5.11 % | 22.6 % | 9.5 % | 0.18 | 0.3 / 0.7 GB | 2.1 GB |
| server | 5.07 % | 21.5 % | 8.9 % | 0.52 | 2.6 / 5.2 GB* | 2.9 GB |

\* More than the 4 GB card: Windows lends the GPU ordinary RAM when it's full, which is slower.

How to read this: server is barely more accurate (0.04 CER points) but about 3× slower and uses about 10×
the GPU memory. That matters later, when an Ollama model has to share the same 4 GB.

What the pictures (`scripts/inspect_run.py --draw`) showed:
- **Small isolated digits are often missed.** Item counts like "1" or "2", printed alone, often get no
  box at all. This is a *detection* problem, and the likely next thing to work on.
- **Crumpled receipts** (e.g. image 4) have curved lines that one straightening angle can't fix. They
  stay the worst-scoring receipts.

### Missed-digit experiment (decisions #30–32)

16 validation runs lowering the detection thresholds (`results/digit_experiment.csv`). Winners, now
the defaults: mobile `box_thresh` 0.4 (CER 5.11 → 4.86 %, missed digits 80 → 64); server pixel
`thresh` 0.2 + `box_thresh` 0.4 (5.07 → 4.89 %, 38 → 32). Only about 1 in 5 missed digits came back;
the rest are left for the agent stage.

### The test number (decisions #33–34)

Mobile, run **once** on the 100 test receipts: **CER 6.72 %**, WER 27.1 %, raw CER 13.4 %,
0.21 s per receipt, 1.0 GB GPU memory held, 2.2 GB RAM. This is the number to report.

It is worse than validation (4.86 %) because the test photos are harder: 7 receipts score above 20 %
CER versus 2 on validation. The worst are curled receipts held in a hand (read correctly, but the
curve mixes up line order) and faint, over-exposed dot-matrix print (real misreads). A gap like
this is exactly why choices are made on validation and test is only run once: reporting the
validation number would have overstated the system by about 2 points. Tilt correction, decided on
validation, also helped on test (8.10 % → 6.72 %), so it is a real improvement, not one fitted to
the validation receipts.

### 4.7 Tilt correction (decision #27)

If a photo is tilted by a few degrees, the right end of a printed line sits higher or lower than its
left end. On a wide receipt that's more than one line spacing, so a price ends up grouped with the
label of the line above. Fix: measure the tilt from the top edges of all text boxes (median angle,
long boxes weigh more, anything steeper than 30° ignored), rotate every position back to level, then
group into lines. This is done for ground truth and prediction alike. Measured effect: CER 6.18 → 5.11 %
(mobile) and 6.45 → 5.07 % (server); 12 receipts improve, 2–4 crumpled ones get slightly worse.

**Needed later, once something outputs JSON fields:**

| # | Question | Section |
|---|---|---|
| 5 | Number normalisation rule (the 2-decimal rule) | 5.2 |
| 6 | Predicted tax on a receipt with no tax: false alarm or ignored? | 5.2 |
| 7 | Line items: missing count, sub-items, strict vs fuzzy names, per-receipt vs pooled F1 | 5.3 |

Done: `pyarrow` 26.0.1 + `jiwer` 4.0.0 installed 2026-12-04 (took 6 min on a slow connection).

---

## 10. Glossary

| Term | Meaning |
|---|---|
| Ground truth (GT) | The known-correct answer the output is compared with |
| Split | A fixed subset of the dataset (train / validation / test) |
| Parquet | A compressed, column-based file format for tables; `pyarrow` reads it |
| Quad | The four corner points of a word's box in the image |
| Levenshtein distance | Minimum number of insertions, deletions and substitutions to turn one string into another |
| CER / WER | Character / Word Error Rate: Levenshtein distance ÷ reference length |
| Exact match | 1 if prediction equals ground truth (after normalisation), else 0 |
| Precision / Recall / F1 | Share of outputs that are right / share of truths that were found / their harmonic mean |
| Normalisation | Cleaning both sides the same way before comparing, so formatting isn't scored as error |
| Warm-up | An untimed first run, so one-time model loading doesn't distort average speed |
| Peak VRAM / RAM | The most GPU / system memory used at any moment during the run |
