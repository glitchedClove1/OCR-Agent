# OCR Agent — project brief for Claude Code

Receipt-reading agent for Momtez Fadhloun's portfolio (EPI-Digital School, AI & Data Science).
Target audience: recruiters / AI engineering internship applications in Tunisia.

## Working rules (MUST follow)

1. **Consult the user for EVERY decision** in the pipeline: libraries, model choices, preprocessing,
   prompts, schemas, thresholds, file layout, what to install. Present 2–4 options with trade-offs
   and wait for an explicit choice. Do not pick defaults silently.
2. **Always report results and performance metrics** after every experiment or change, so the user
   can decide how to proceed. Save raw numbers to `results/` (JSON/CSV) and summarize them in chat
   as a small table, including what changed versus the previous run.
3. Ask before installing anything or running long jobs (state the estimated time and disk usage).
4. Keep a decision log: append each decision to the "Decisions" section below, with the date,
   the options considered, the metrics that informed it, and the choice made.

## Decisions so far (2026-11-30)

| # | Decision | Choice |
|---|----------|--------|
| 1 | Document type | Receipts (merchant, date, line items, subtotal, tax, total → JSON) |
| 2 | Architecture | Hybrid: an OCR engine reads the image; an Ollama LLM agent (tool calling) structures the result, checks arithmetic and retries/re-OCRs when it is wrong |
| 3 | First deliverable | Python package + CLI (e.g. `python -m ocr_agent extract receipt.jpg`) |
| 4 | Purpose | Portfolio / internship applications |
| 5 | Benchmark dataset | CORD v2 (`naver-clova-ix/cord-v2`, Hugging Face): 800 train / 100 val / 100 test receipt photos with line items |
| 6 | Metrics to track | OCR CER/WER · field accuracy (merchant, date, total, tax exact match; line-item F1) · agent behaviour (steps, tool calls, self-corrections, validation pass rate) · latency per stage + peak RAM/VRAM |
| 7 | Where things run | Natively on the user's Windows machine (NVIDIA GPU, PowerShell) |
| 8 | OCR engine | PaddleOCR (PP-OCRv5) only. The comparison is between Paddle configurations (e.g. server vs mobile models, preprocessing variants), not between engines |
| 9 | Python env | `venv` + `pip`, `.venv` inside the project, with `requirements.txt` |
| 10 | Python version | 3.12.13 (uv-managed interpreter). System default 3.14.7 is too new for PaddleOCR. Options were 3.12 GPU / 3.12 CPU / both |
| 11 | Paddle build | GPU only: `paddlepaddle-gpu==3.4.0`, CUDA 12.9 wheel (index `paddlepaddle.org.cn/packages/stable/cu129/`). Considered 3.3.1·cu126 and 3.4.0·cu130. Hardware: RTX 3050 Laptop 4 GB VRAM, driver 621.24 (CUDA 13.5), 7.4 GB RAM |
| 12 | Harness data loader (2026-12-04) | `pyarrow`, reading the parquet files directly (~30 MB install). Rejected: HF `datasets` (~2 GB extra cache), extracting to image files |
| 13 | OCR scoring (2026-12-04) | Reading-order text: sort `valid_line` words by row, then x; join into lines; whole-receipt CER/WER with `jiwer`. Rejected: box-matched word scoring, both |
| 14 | Field scoring (2026-12-04) | CORD's own fields: exact match on total / subtotal / tax after numeric normalisation, plus line-item F1 (name, count, price). **Merchant and date dropped**: CORD masks store info, so it has no ground truth for them. Rejected: adding a hand-labelled set, changing dataset |
| 15 | Harness layout (2026-12-04) | Inside the package: `ocr_agent/eval/`, run with `python -m ocr_agent eval --split test --config <name>`, writing `results/<run>.json` plus a per-receipt CSV. Rejected: standalone `bench/` scripts |
| 16 | Unlabelled text (2026-12-04) | CORD inspection (`results/cord_inspect.json`): `valid_line` only holds 24 labelled categories (no header/date/etc.), so raw CER counts correctly read extra text as insertions. Choice: **both**: headline CER/WER on predicted boxes overlapping a labelled word box + raw CER as diagnostic. Rejected: filter only, raw only |
| 17 | Line grouping (2026-12-04) | Predicted boxes share a line if vertical overlap ≥ 50% of the shorter box's height. GT rows grouped by `row_id`, ordered by mean y (row_id values carry no order). Rejected: centre distance, tuning on validation |
| 18 | Text normalisation (2026-12-04) | Whitespace only (collapse + trim); case and punctuation still count. Rejected: + case-insensitive, + strip punctuation |
| 19 | Timing + tests (2026-12-04) | One untimed warm-up receipt, model load time reported separately. Unit tests for the metrics code with pytest. File naming (§7) and code layout (§8) proposals **not approved**, see #20–21 |
| 20 | Code layout (2026-12-04) | Flat by concern: `ocr_agent/{__main__, data, ocr, text, metrics, evaluate}.py`, tests in `tests/`, run with `python -m pytest`. Rejected: `ocr_agent/eval/` subpackage, src/ layout + pyproject, single eval module |
| 21 | Run outputs (2026-12-04) | Folder per run: `results/runs/<YYYYMMDD-HHMM>_<split>_<config>/{summary.json, receipts.csv, predictions.jsonl}`. Raw predictions are kept so runs can be re-scored without re-running OCR. Rejected: flat files, timestamp-first files, user-named runs |
| 22 | Headline CER (2026-12-05) | **Pooled** (all edits ÷ all reference chars, as in papers). Mean per-receipt CER also saved in summary.json. User accepted recommendation |
| 23 | Filter threshold (2026-12-05) | Keep 50% (`text.MIN_LABEL_COVERAGE`). Verify visually after the first run by drawing kept/dropped boxes on a few receipts. User accepted recommendation |
| 24 | First OCR configs (2026-12-05) | Two baseline runs: PP-OCRv5 **server** and **mobile**, with doc orientation, unwarping and textline orientation all **off**. Later: switch extras on one at a time, on the validation split. User accepted recommendation |
| 25 | Split for comparisons (2026-12-05) | Configs are compared on **validation**; only the chosen config runs on **test**, once, for the reported number. Rejected: comparing on test. Model download (186 MB) approved |
| 26 | Detection resolution (2026-12-05) | Server OOM'd on 4 GB GPU (11/100 val photos > 3500 px). Both configs: `text_det_limit_type="max"`, `text_det_limit_side_len=2000` (detection only; recognition still reads full-res crops). Rejected: cap 1500, dropping server |
| 27 | Tilt correction (2026-12-05) | 10/100 mobile-val receipts lost > 2 CER points to word order on tilted photos. Estimate tilt from box top edges (length-weighted median, ignoring > 30°), rotate positions level before line grouping, for GT and predictions. Rejected: accept + order-free diagnostic, box-matched scoring |
| 28 | Setting overrides (2026-12-05) | CLI `--set key=value` (repeatable) overrides one PaddleOCR setting per run; the override goes into the run folder name and `summary.json`. Rejected: named configs in code, a `--sweep` option |
| 29 | Missed-word metric (2026-12-05) | Every run reports labelled words with no predicted box (≥ 50 % coverage), split by kind (single digit / short number / price-number / single char / word), plus total extra boxes (dropped by the filter); `receipts.csv` gets `n_words_missed` |
| 30 | Missed-digit experiment (2026-12-05) | On validation, both mobile and server. A: `text_det_box_thresh` 0.6 (default) / 0.5 / 0.4 / 0.3. B: same values with `text_det_thresh` 0.2 instead of 0.3. Keep the better of A and B. Rejected for now: PP-OCRv6 (would need #8 changed) |
| 31 | "Better" criterion (2026-12-05) | Lowest filtered pooled CER; within 0.1 points → fewer missed single digits wins; reject any setting whose raw CER rises > 0.5 points vs the default |
| 32 | New detection defaults (2026-12-05) | Experiment winners adopted in `ocr.CONFIGS`: mobile `text_det_box_thresh=0.4` (val CER 5.11 → 4.86 %, digits missed 80 → 64); server `text_det_thresh=0.2` + `text_det_box_thresh=0.4` (5.07 → 4.89 %, 38 → 32) |
| 33 | Chosen config (2026-12-05) | **mobile**: same val CER as server (4.86 vs 4.89 %), 3× faster, ~8× less GPU memory (leaves room for Ollama). Rejected: server (fewer missed digits, but > 4 GB VRAM) |
| 34 | Next step (2026-12-05) | Run mobile once on **test** for the reported OCR number. Remaining missed digits (mostly item counts) left to the agent stage (e.g. infer count from price × count = line total). Rejected: more detection experiments first |
| 35 | Agent LLMs to compare (2026-12-05) | **llama3.2:3b** (on F:) vs **qwen3:1.7b** (downloaded, 1.27 GB), compared on validation. Rejected: qwen3:0.6b (likely too weak), gemma3:1b (no tool calling), using one model without comparing |
| 36 | Agent design (2026-12-05) | **Both**: (A) plain extraction: one LLM call fills the JSON, Python checks arithmetic, errors fed back for a limited number of retries; (B) tool-calling agent on top (e.g. check_totals, reread_region, submit). Measure B against A |
| 37 | Ollama client (2026-12-05) | Official `ollama` Python package. Rejected: raw HTTP with `requests` |
| 38 | Receipt JSON fields (2026-12-05) | merchant, date, items [{name, count, price}], subtotal, tax, service, discount, total, cash, change. Merchant/date extracted but not scorable on CORD. Rejected: #1 fields only, scored fields only |
| 39 | LLM input (2026-12-05) | Raw (unfiltered) OCR text of the whole receipt as plain lines in reading order (tilt-corrected). Rejected for now: lines with positions; confidence marks (reconsider for the tool agent) |
| 40 | Checks + retries (2026-12-05) | Python checks, each passing if any valid form holds: items sum = subtotal (or total if no subtotal); subtotal + tax + service − discount = total (or subtotal = total, tax included); cash − total = change. On failure the errors go back to the model; **2 retries** max |
| 41 | Agent input + evaluation mode (2026-12-05) | The agent takes OCR output (list of TextBox) as input, whatever its source. Production CLI `extract` runs OCR live → agent. Model/prompt comparisons and tuning run on **saved OCR** (`predictions.jsonl` of the mobile validation run) so only the LLM side changes. Final report: one **end-to-end live** run (OCR + agent) on test, giving total s/receipt and peak VRAM with both on the GPU. The tool agent (B) uses live OCR for its re-read tool |
| 42 | Amount normalisation (2026-12-05) | Strip currency/spaces; a trailing separator + exactly 2 digits = cents, dropped; every other `.`/`,` = thousands separator; `-` = no value; a GT list (`["46.636","46.636"]`) matches if any value matches. Rejected: digits only |
| 43 | Absent fields (2026-12-05) | A predicted amount for a field the receipt doesn't have counts as a mistake; each field's accuracy is over all receipts ("right value, or rightly empty"). Applies to subtotal, tax, service, discount, total, cash, change. Rejected: score only receipts that have the field |
| 44 | Line-item matching (2026-12-05) | Item correct if name ≥ 80 % similar (fuzzy, case/space-insensitive) AND count exact AND price exact. Missing count = 1 (both sides). CORD sub-items (`sub`) ignored. F1 pooled over the split (all TP / all predicted / all GT). Rejected: skip count, score sub-items, exact names, mean F1 |
| 45 | Prompt v1 (2026-12-05) | Original prompt + 3 fixes from the first check: count is never part of a price; subtotal only if a subtotal line is printed (never copy the total); use JSON null, not the text "null". User approved recommendations |
| 46 | Check tolerance (2026-12-05) | Amounts "add up" if within **1 % of the total** (rounding, e.g. 18,181 + 1,818 = 19,999 vs total 20,000). Rejected: exact (0) |
| 47 | Temperature (2026-12-05) | 0, so the same input gives the same answer and runs are repeatable |
| 48 | Structured output (2026-12-05) | On: Ollama `format=` ReceiptData JSON schema |
| 49 | qwen3 thinking (2026-12-05) | Benchmark qwen3:1.7b with thinking **off and on** (2 runs) next to llama3.2:3b. **Outcome: thinking OFF.** Thinking-on run stopped after 36/100 receipts at user's OK: 92 s/receipt (21× slower) and worse on the same 36 receipts (total 69 % vs 86 %, all-7-amounts 25 % vs 31 %, item F1 equal 0.64). It passes checks more often (72 % vs 47 %) while being less accurate: it seems to compute amounts that add up instead of copying printed ones |
| 50 | Agent model (2026-12-05) | **qwen3:1.7b, thinking off.** Val (100): total 82 % vs llama 59 %, item F1 0.48 vs 0.34, 6.0 vs 16.1 s/receipt, 1.6 vs 2.2 GB VRAM. Rejected: llama3.2:3b |
| 51 | Next step (2026-12-05) | Prompt v2 on validation: what is / isn't an item, PB1 = tax, "%" is a rate not an amount, more useful retry feedback. Rejected for now: going straight to the tool agent (B) |
| 52 | Prompt v2 + targets (2026-12-05) | Error analysis of qwen v1 (val): total left empty 10×, tax missed mostly on "PB1" lines (18 empty + 6 wrong), discount invented on 35 receipts ("50%" → 50, 0 as placeholder), "EGG TART" copied from the prompt's own example into 7 receipts. Prompt v2: no item example, explicit not-an-item list, label lists per amount (PB1 = tax), "%" is a rate, null not 0. Retry message v2 adds "find the OCR lines and copy exactly; look for the label". **Targets (val):** total ≥ 90 % (OCR ceiling 97 %), tax ≥ 85 % (ceiling 100 %), discount ≥ 90 %, item F1 ≥ 0.60 |
| 53 | Prompt strategy after v2 failed (2026-12-05) | **A:** back to v1, add fixes one at a time (F1 drop EGG TART example, F2 PB1 = tax, F3 "%" is a rate / null not 0, F4 not-an-item lines, F5 v2 retry hint), each a validation run, kept only if it helps. **Then B** (1–2 worked examples from the *train* split) if A stalls before the #52 targets. Keep rule (set by Claude, flagged to user): targeted field +≥ 2 pts (item F1 +≥ 0.02) and no other field −> 3 pts. Rejected for now: Python label extraction (C), bigger model (D) |
| 54 | Option B: worked examples (2026-12-05) | A stalled (best total 85 %, best item F1 0.53; ±10-pt swings from single sentences). **B:** v1 prompt + 2 solved receipts from the **train** split (OCR text in → CORD answer key as JSON out): ex. 1 with item counts, a PB1 tax line, subtotal/total/cash/change; ex. 2 simple with no tax/subtotal/discount. Item names checked for no overlap with validation; examples shown to user before running. Runs: **B1** = v1 + examples, **B2** = v1 + F2 + examples, compared with v1. **Corrected keep rule:** item F1 also must not drop by > 0.03 (the #53 rule only protected amount fields, so F3 was wrongly kept) |
| 55 | Worked examples chosen (2026-12-08) | **Train 106** (PB1 misread "P81", subtotal/total/cash/change) + **train 477** (no tax/subtotal/discount; TL/CG labels; "2X 24,000" unit-price line). Counts not printed in the OCR → **null** (matches the prompt rule), not CORD's "1". Switched on with fix flag `EX`. Rejected: 511 (no cash/change), 590 (stray "1" line) |
| 56 | Bigger model test (2026-12-15) | B2 (v1+EX+F2) met tax/discount/item-F1 targets but total 86 and subtotal 74 (model computes subtotal = item sum when none is printed). User suspects the 1.7B model is the bottleneck. GPU is an **RTX 3050 Laptop, 4 GB VRAM**: models above ~4B spill to CPU. Test: **qwen3:4b** (~2.5 GB) with the B2 prompt unchanged, so only the model changes. Rejected for now: qwen3:8b 20-receipt test, phi4-mini, gemma3:4b, LayoutLMv3 fine-tune, hosted API. Subtotal fix (3rd example train 511 / grounding check) and "B2 = new baseline" still open |
| 57 | New baseline (2026-12-15) | **qwen3:4b, thinking off, prompt B2 (v1 + F2 + worked examples EX).** Val: total 95, subtotal 93, tax 88, service 98, discount 98, cash 96, change 94, item F1 0.72; meets all #52 targets. Cost 20.9 s/receipt (only 67 % of the model on the 4 GB GPU). Subtotal fix dropped (93 % without it). Next tests deferred to a later session: speed (OLLAMA_FLASH_ATTENTION / KV cache q8_0), then tool agent, `extract` CLI, final test run. Rejected: qwen3:1.7b as the production model |
| 58 | GPU placement (2026-12-16, unattended session, user pre-authorised all actions) | Ollama option **`num_gpu=99`** (all layers on GPU): 20-receipt test 17.8 → 6.6 s/receipt, accuracy unchanged, 3.0 GB VRAM. Rejected: OLLAMA_FLASH_ATTENTION + KV q8_0 (73 % on GPU, no speedup; no extra gain with num_gpu). New `--opt KEY=VALUE` on agent-eval; `scripts/start_ollama.ps1` |
| 59 | Production CLI (2026-12-16) | `python -m ocr_agent extract <images> [--out f.json]` in `ocr_agent/pipeline.py`: PRODUCTION settings (mobile OCR, qwen3:4b, think off, B2 prompt, num_gpu=99), EXIF rotation applied, OCR device default changed to **GPU** by #62 (CPU fallback `--ocr-device cpu`), per-file errors don't stop the batch, output includes checks_passed for human review |
| 60 | Sub-item scoring (2026-12-16) | 32 of 87 unmatched predicted items are CORD sub-items (toppings/options). #44 ignored sub-items only on the GT side, so predicting them counted as false positives. Added a second metric **item F1 (subs neutral)**: a predicted item ≥ 80 % similar to a GT sub-item name (and matching no main item) counts neither way. Original item F1 stays the official metric. qwen3:4b baseline: 0.72 → 0.77 subs-neutral. `compare_extraction.py` now re-scores runs from outputs.jsonl |
| 61 | Prompt fixes on qwen3:4b (2026-12-16) | Error analysis of #57 → F6 (label list per amount: P.Rest/PResto = tax, SVC CHG = service, GRAND TOTAL before TOTAL, Bayar/Tendered = cash; drop 2 decimals), F7 ("0 is 0"), F8 (price = line total; split count glued to name), F9 (toppings/options belong to their item). Val vs B2 (num_gpu=99): F6 subtotal/tax +3, service/cash +2 → KEEP; F7 tax −4 → drop; F8 item F1 +0.03 → KEEP; F9 +0.02 → KEEP. **Final prompt = EX+F2+F6+F8+F9**: total 96, subtotal 94, tax 94, service 100, discount 97, cash 98, change 94, item F1 0.75 (subs-neutral 0.79), 6.8 s/receipt. `results/prompt_fixes_4b.csv`. Caveat: all tuned on validation; test is the honest number |
| 62 | OCR device in production (2026-12-16) | Paddle 3.4 CPU inference crashes in oneDNN (`ConvertPirAttribute2RuntimeAttribute not support`) → CPU runs set `enable_mkldnn=False` (works, 5–12 s/photo). OCR on **GPU** next to the LLM works: 0.2–1.8 s/photo, LLM stays 100 % on GPU. Final test run uses gpu:0; `extract` default = gpu:0 |
| 63 | **Final test result** (2026-12-16, one run, frozen settings) | End-to-end on **test** (live OCR on GPU + qwen3:4b, prompt EX+F2+F6+F8+F9): total **87 %** (target 90 ✗), subtotal 93, tax **94** ✓, service 100, discount **94** ✓, cash 94, change 93, item F1 **0.67** ✓ (subs-neutral 0.68), checks passed 65 %. 9.5 s/receipt (OCR 1.1 + LLM 8.4), peak GPU 3.9 of 4.0 GB. Total diagnosis (not used for tuning): OCR ceiling 93 % (5 OCR misreads), 5 receipts with no CORD total_price (e.g. #37 stores it as total_etc; model's value matches), 3 genuine model errors ("9.500,00" comma decimals; OCR label/value misalignment). Run: `results/runs/20261216-2016_test_endtoend_ocr-gpu0`. Scoring NOT changed after seeing test |
| 64 | Comma-decimal amounts (2026-12-16, 2nd unattended session, user pre-authorised all actions) | Python fix **P1** (`ocr_agent/postprocess.py`), not a prompt rule: if an amount the model gives is not printed on the receipt but amount ÷ 100 is printed **with 2 decimals in an unmistakable format** (`9.500,00`, `1,234.50`, `46636.00`), take the printed one. First version (any ÷100 match) fired only wrongly on validation (#85: OCR "15,00" for 15,000 → 15), hence the format guard. Validation has no such receipts (fires 0×, no harm). Evidence from **train** (end-to-end, live OCR): the 43 receipts whose total is printed with decimals (excl. examples 106/477): total 86 → **95 %**, subtotal 81 → 86, cash 70 → 72, change 79 → 81, nothing worse (results/p1_snap.csv). **ADOPTED** into PRODUCTION. Rejected: prompt rule (small model ignored F6's decimal rule), applying on test first |
| 65 | `total_etc` as total (2026-12-16, user approved before leaving) | When CORD has no `total_price` but has `total_etc`, that is the total (`fields.gt_amounts`). The old rule is still reported as **total_strict**. Train: 1 of 21 receipts without total_price has total_etc; test: 1 of 5 (#37). Re-scoring the saved test outputs (not a re-run): total 87 → **88 %** (strict 87 %). The other 4 test receipts print no labelled total in CORD's key; null is right there, so strict scoring stays fair |
| 66 | Tool-calling agent B (2026-12-17, unattended) | `ocr_agent/agent.py`: A's first attempt unchanged; on failed checks the model gets `reread_lines` (zoomed re-OCR of photo lines) and `calculate`. Smoke test #85: re-read found 15,000, fixed. **v1 failed** on validation (stopped at 32/100, `_PARTIAL`): with tools on, qwen3 ignores think=False, writes thousands of tokens of free text, then invents a receipt (6/8 agent receipts wrong, 52 s/receipt). **v2**: tool phase capped at 300 tokens, free text dropped, Python fallback re-reads the amount lines when the model calls no tool. On the 9 hard receipts: fields right 58 vs A 59, checks passed 3 vs 0, ~28 s on those receipts; the model itself called **no** tools (all re-reads by the fallback). **NOT adopted yet**: production stays A + P1. Open for the last day: full validation run of v2 (~15 min) or drop B and present it as an explored, documented idea |
| 67 | Portfolio packaging (2026-12-16, user approved) | Local **git** repo (branch main; data/, .venv/, viz images ignored; run outputs kept as evidence; nothing pushed: `gh` not installed, the user pushes). **README.md** (pipeline diagram, val vs test table, history of what helped, how to run, limitations). **Demo**: `python -m ocr_agent demo` (Gradio 6.33.1, 127.0.0.1 only) with 3 CORD validation photos in `examples/` (CC BY 4.0). `Pipeline` class in pipeline.py keeps OCR loaded. `eval` and `final_test_run.py` now default to **validation** so test can't be re-run by accident |
| 68 | Last-day plan choices (2026-12-17, user: "go with your recommendations") | `docs/plan_2026-12-18.md`. **D1** agent B: one full validation run, adopt only if no field drops > 1 pt, checks passed +≥ 3 pts, < 12 s/receipt (rule fixed before the run). **D2** one final test run of the frozen system, reported next to #63 with the disclosure that P1 was inspired by a test error. **D3** keep CLAUDE.md + reports in the repo, add a 'How this was built' note to the README. **D4** MIT licence. **D5** no Tunisian photos: future work. Permissions: final test run once, package installs. **Not** permitted: pushing to GitHub (commit locally only), fresh-clone venv test (done without downloads instead), deleting files. Backup before starting: `Documents\Projects\ocr-agent-backup-2026-12-17` (everything incl. .venv, minus data/; 5.4 GB) |
| 69 | Last day, measurements (2026-12-17) | **H1 chance between runs:** same settings, same OCR (100/100 identical): answers differ on 2/100 (`…1209_…_repeat` vs `…2337`), fields move ≤ 1 pt, item F1 ±0.01; saved-OCR vs live-OCR runs differed on 7/100. On 12-05 qwen3:1.7b re-runs were identical, so the 4B/full-GPU setup is not bit-repeatable at temperature 0. **I3 error margins** (`ocr_agent/stats.py`, `compare_extraction.py --ci`, paired bootstrap): the individual prompt fixes F6/F8/F9 of #61 are each within chance; only their combined item F1 gain is shown (+0.05, 95 % range +0.01…+0.08). **P2 ADOPTED** (minus signs dropped before checks): checks passed 74 → 76 %, first try 71 → 73 %, 7.0 → 6.7 s/receipt, all fields within ±1 pt (`…1222_…P1P2`). **H6** amounts printed nowhere in the OCR text: 4 of 350 (1.1 %), 2 right → output flag `not_found_on_receipt` only (I2). **H7** scorer audit, 14 receipts with item misses: no scorer bug; misses are real (counts most often, then prices, split names, OCR). **H9** odd amount formats pinned by tests; known limits: 1 decimal digit, 3-decimal currencies. Bug fixes F1 (UTF-8 print, save --out first), F3/F4 (README install: Paddle from its own index, `scripts/download_cord.py`; requirements.txt without Paddle/CUDA pins), F6 (no OCR digits → no model call), F9 (no personal path in start_ollama.ps1), F10 (LF outputs), F5 (`final_test_run.py` → `endtoend_run.py`). MIT licence. README 'How this was built' |
| 70 | Agent B verdict + freeze (2026-12-17) | **F7 experiment** (9 hard receipts, switches T1 `/no_think`, T2 800-token cap, both): the model called **no** tool in any variant (hypothesis 'the cap blocks tool calls' refuted); T2 doubles time. **Full validation, agent B (fallback re-reads) vs A+P2** (`…1257_…agentB…`): total +1, tax +2, subtotal **−2**, discount −1, checks passed 76 → 78 %, **17.3 s/receipt**, longest prompt 3,755 tokens (near the ~4,096 window, H3). D1 rule (no field −>1, checks +≥3, <12 s) fails on all three → **NOT adopted**; kept as a documented option (`endtoend_run.py --agent`). **H8** crops checked by eye: right lines, full width, readable. **H4** robustness (`scripts/robustness_check.py`, `results/robustness.json`): no crash; blank/noise/text-only → 'no receipt text' (F6 guard); 4000×6000, transparent PNG, EXIF-rotated read correctly; two receipts in one photo flagged by the checks; GPU peak 3.75 GB. **Frozen production = A + EX F2 F6 F8 F9 P1 P2**, qwen3:4b, num_gpu=99, mobile OCR on GPU; then the one final test run (D2) |
| 71 | **Final test result** (2026-12-17, D2: one run of the frozen system) | `results/runs/20261217-1331_test_endtoend_p1+EXF2F6F8F9P1P2_ocr-gpu0_final`: total **89 %** (strict 88; target 90 ✗ by one receipt), subtotal 90, tax **96** ✓, service 100, discount **94** ✓, cash 94, change 93, item F1 **0.68** ✓ (subs-neutral 0.69), checks passed 68 % (first try 63), 9.8 s/receipt (OCR 1.4 + LLM 8.4), GPU peak 3.89 GB, longest prompt 2,069 tokens (H3 fine for A). P1/P2 changed 2 receipts (#67 `9.500,00` now right; #91 item sign). Versus #63 all differences are within chance (paired bootstrap; subtotal −3 has range −7…0 and no P1/P2 change touched a subtotal). Disclosure in README: P1 was inspired by a #63 test error, so this run is slightly optimistic; both test runs shown. Demo tested end to end through its API (server + `gradio_client`, receipt #85 photo: all amounts right); API endpoint named `read_receipt`. README: real example output, final table, agent B as a documented negative result, error margins. Nothing pushed (user's choice) |
| 72 | Wrap-up (2026-12-17, user approved) | Demo screenshot taken by the user (`docs/demo.png`, in the README). Real fresh-machine install test **skipped** (user's choice; README says the steps were tested on the dev machine only). `docs/plan_2026-12-18.md` kept **local only** (gitignored). **Pushed** to https://github.com/glitchedClove1/OCR-Agent (`main`, commit 912c521); GitHub Actions tests pass. Left for the user: repo description/topics + pin on github.com; Ollama app Settings → Model location = `C:\Users\epicc\.ollama\models` |

## Current state

> **Resume here:** read `docs/session_report_2026-12-17-final.md` (last day: decisions #68–#71, final test result, what's left). Production = `PRODUCTION` in `ocr_agent/pipeline.py` (A + EX F2 F6 F8 F9 P1 P2). The test split has now been used twice (#63, #71): do not tune on it, and don't run it again. Pushed to GitHub (`glitchedClove1/OCR-Agent`, #72), CI green; `docs/plan_2026-12-18.md` is deliberately local only (gitignored).

- Project folder: `C:\Users\epicc\Documents\Projects\ocr-agent`
- `scripts/check_env.ps1`: read-only environment check, writes `results/env.json`
  (Python versions, GPU/VRAM, CUDA driver, CPU, RAM, disk, Ollama models, dataset files).
- CORD v2 downloaded and verified 2026-11-30 (6 parquet files in `data/cord-v2/data`, 2.2 GB,
  sizes + SHA-256 match the HF manifest; 800/100/100 train/val/test; columns `image`, `ground_truth`). Fetched via
  `python -c "from huggingface_hub import snapshot_download; snapshot_download('naver-clova-ix/cord-v2', repo_type='dataset', local_dir='data/cord-v2')"`
  (`huggingface-cli` was not on PATH; newer huggingface_hub renamed it to `hf`).
- `.venv` exists (3.12.13) with paddlepaddle-gpu 3.4.0 (cu129). 2026-12-04: user re-confirmed keeping this build.
- `scripts/setup_venv.ps1` ran OK 2026-12-04: paddleocr 3.8.0 + paddlex 3.8.0 installed, `paddle.utils.run_check()`
  passes on gpu:0 (CUDA 12.9 runtime, cuDNN 9.9, compute capability 8.6), `.venv` = 5.21 GB, `requirements.txt` frozen.
  paddleocr pulled numpy down 2.5.5 → 2.3.5. Script fix: PS 5.1 + `$ErrorActionPreference="Stop"` + `2>&1` turned a
  Paddle UserWarning on stderr into a fatal error, so the self-check now runs under "Continue".
- 2026-12-04: installed `pyarrow` 26.0.1, `jiwer` 4.0.0 (+ rapidfuzz), `pytest` 9.2.0 (`requirements.txt` not re-frozen yet).
- Harness built 2026-12-05: `ocr_agent/{data,text,metrics,ocr,evaluate,__main__}.py` + `tests/` (17 pass,
  `python -m pytest`). Not yet run on real OCR: needs PaddleOCR models (PP-OCRv5 server det 84.2 MB +
  rec 80.9 MB, mobile det 4.7 MB + rec 16.1 MB = 186 MB, auto-downloaded to `%USERPROFILE%\.paddlex\official_models`).
  Models downloaded 2026-12-05. Later variant idea: `en_PP-OCRv5_mobile_rec` (English-only rec, 7.6 MB).
- Validation baselines 2026-12-05 (after #26 + #27; filtered, pooled):
  | config | CER | WER | raw CER | s/receipt | VRAM alloc / reserved | RAM |
  |---|---|---|---|---|---|---|
  | mobile (`20261205-1828_validation_mobile`) | 5.11 % | 22.6 % | 9.5 % | 0.183 | 274 / 653 MB | 2.1 GB |
  | server (`20261205-1829_validation_server`) | 5.07 % | 21.5 % | 8.9 % | 0.524 | 2638 / 5179 MB | 2.9 GB |
  Server's reserved VRAM exceeds the 4 GB card: Windows spills into shared system RAM (slower, max 1.8 s).
  Older runs `…1822_validation_mobile` (6.18 %, before #26/#27) and `…1821_validation_server` (OOM, partial) are superseded.
- Effects measured with `scripts/inspect_run.py` (re-scores saved predictions, `--draw N` saves box pictures to `<run>/viz/`):
  tilt correction ON vs OFF: mobile 6.18 → 5.11 %, server 6.45 → 5.07 %; 12 receipts improve > 2 pts, 2–4 get worse
  (curved/crumpled paper, e.g. image 4). The 2000 px cap did not change mobile CER (6.18 % with tilt off, as before).
- Visual check (#23): the 50 % filter drops the blurred store header and keeps labelled text. Next finding to
  investigate: small isolated digits (item counts "1", "2") are often **not detected** at all (e.g. image 11).
- Server vs mobile choice (which one goes to test) not made yet. User chose to fix missed digits first (2026-12-05).
- Missed-word analysis (validation, word = labelled word with no predicted box covering ≥ 50 % of it):
  mobile misses 86/2186 words, **80 of them single digits (28 % of all 289 single digits)**; server 43 words,
  38 single digits (13 %). Words, prices, multi-char numbers ≈ 0 %. Mostly `menu.cnt` (item counts): this will
  hurt line-item F1 later. Missed chars = 1.0 % (mobile) / 0.6 % (server) of all chars: CER upside ≤ ~1 point.
  Detection defaults (PaddleX OCR.yaml): thresh 0.3, box_thresh 0.6, unclip_ratio 1.5, rec score_thresh 0.0
  (recognition drops nothing, so misses happen at detection). Note: that yaml's default models are
  PP-OCRv6_medium_det/rec; we override to v5 per #8.
- Missed-digit experiment (#30) done 2026-12-05: 16 validation runs, table in `results/digit_experiment.csv`
  (`scripts/compare_runs.py`). Winners by #31:
  - mobile: **A, box_thresh 0.4** (thresh 0.3): CER 5.11 → 4.86 %, digits missed 80 → 64, raw CER 9.54 → 9.74 %,
    extra boxes 190 → 272. (box 0.3 tied on CER and digits; 0.4 picked for fewer junk boxes, flagged to user.)
    B's best allowed (box 0.5): 5.04 %. B box 0.4/0.3 rejected (raw CER +0.56/+0.62 pts).
  - server: **B, thresh 0.2 + box_thresh 0.4**: CER 5.07 → 4.89 %, digits missed 38 → 32, raw 8.88 → 9.31 %.
    A's best allowed (box 0.5): 4.97 %, 34 digits (A box 0.4/0.3 rejected on raw CER).
  - Lower thresholds only partly fix digits: mobile still misses 64/289 (22 %), server 32/289 (11 %).
  - Applied to `CONFIGS` (#32).
- **TEST RESULT (reported number), 2026-12-05, mobile (#33), `results/runs/20261205-1917_test_mobile`:**
  filtered pooled CER **6.72 %**, WER 27.1 %, raw CER 13.4 %, 0.207 s/receipt, VRAM 454 MB alloc / 1048 reserved,
  RAM 2.2 GB, single digits missed 67/291. Run once; do not tune on test.
  Test is harder than validation (val 4.86 %): 7 receipts > 20 % CER vs 2, median 4.9 % vs 4.0 %. Worst cases:
  curled paper held in a hand (image 68: read correctly, order wrong) and faint over-exposed dot-matrix print
  (image 89: real misreads). Tilt correction generalised: test CER 8.10 % off → 6.72 % on.
  `docs/eval_harness.md` explains it for the user (design, worked metric examples, open questions in §9).
  Keep it in sync when harness decisions change.
- No package code has been written yet.

## Next steps (each needs a user decision first)

Steps 1–4 (environment, venv, harness, OCR baseline on test) are done as of 2026-12-05.

5. Agent stage: turn OCR text into receipt JSON. Needs Ollama, so the F: drive issue (see Context)
   becomes relevant now: ask the user before touching it. Decisions to bring: Ollama model, tools,
   prompt, JSON schema, validation rules (e.g. price × count = line total, which can also recover
   missed item counts).
6. Field scoring (docs §5): the open questions there (number normalisation, tax false alarms,
   line-item matching rules) must be decided before the agent is benchmarked.
7. Optional OCR follow-ups, each on validation: textline orientation / unwarping (#24), the
   remaining missed digits, curled receipts.

## Context

- The user already has Ollama with qwen3:0.6b, llama3.2:3b and gemma3:1b (from an Agentic AI lab).
  Larger tool-calling models may be proposed, but ask first.
- **2026-12-05 ~20:00: models moved to C: at the user's request.** All 4 models copied (not moved: originals
  still on F:) to `C:\Users\epicc\.ollama\models`, all 18 blobs SHA-256-verified. User env `OLLAMA_MODELS` changed
  from `F:\Ollama-Models` to that C: folder. **Gotcha:** the Ollama desktop app keeps its own "model location" in
  `%LOCALAPPDATA%\Ollama\db.sqlite` and still points at F:, overriding the env var. Not edited. So the server is
  run directly instead: `$env:OLLAMA_MODELS=...; Start-Process ollama.exe -ArgumentList serve -WindowStyle Hidden`
  (log confirms the C: path and CUDA on the RTX 3050). User should change Settings → Model location in the app to
  make it permanent. The old notes below describe the F: period.
- Ollama 0.35.0 works since 2026-12-05 once F: is plugged in (`OLLAMA_MODELS=F:\Ollama-Models`). F: once gave
  "fatal device hardware error" until the user re-plugged it, then **failed again ~10 min later** (directory
  listing works, every file read fails; Ollama sees 0 models; qwen3:1.7b pull got HTTP 500, nothing saved).
  The drive is unreliable: if Ollama fails, check F: first. `ollama` Python package 0.6.5 is installed.
  User chose to keep using F: (2026-12-05). Retry of the qwen3:1.7b pull succeeded (1.27 GB, 6.5 min), so
  F: now holds qwen3:1.7b, llama3.2:3b, gemma3:1b, qwen3:0.6b.
  F: failed a 3rd and 4th time the same evening (during `ollama show`, then mid-way through the first extraction check).
- Version A built 2026-12-05: `ocr_agent/{schema,fields,extract}.py`, `evaluate.run_extraction`, CLI
  `python -m ocr_agent agent-eval --ocr-run <dir> --model <m> [--limit N] [--think true|false]`; 58 tests pass.
  Settings approved as #45–49 (`extract.REL_TOLERANCE=0.01`, `TEMPERATURE=0`, prompt v1, structured output).
- First check (llama3.2:3b, val receipt 0 only, then F: failed; partial folder `20261205-1944_validation_extractA_llama3.2-3b_n3`,
  no summary): 71.6 s for one receipt (likely model loading from the failing drive), merchant/date returned as the
  string "null", count 16 copied from price "16,500" (checks can't catch it), subtotal filled with the total on a
  receipt without a subtotal (scored wrong by #43). Arithmetic checks passed, so no retry happened.
- **Version A validation results (prompt v1, saved mobile OCR, 100 receipts), 2026-12-05:**
  | model | total | subtot | tax | service | discount | cash | change | item P / R / F1 (pred/gt) | checks 1st → final | s/rcpt | VRAM |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | llama3.2:3b (`…1958_…llama3.2-3b`) | 59 % | 59 % | 70 % | 91 % | 88 % | 88 % | 79 % | 24 / 56 / 0.34 (519/221) | 36 → 36 % | 16.1 | 2.2 GB |
  | qwen3:1.7b think off (`…2025_…think-False`) | 82 % | 88 % | 75 % | 86 % | 65 % | 84 % | 89 % | 44 / 53 / 0.48 (264/221) | 47 → 48 % | 6.0 | 1.6 GB |
  qwen3:1.7b (thinking off) is the front-runner; model choice not yet confirmed by the user. Shared weaknesses:
  invented items (precision 24–44 %), retries almost never fix a failed check (+0–1 pt), qwen invents discounts
  (65 %, e.g. "50%" → 50), PB1 (Indonesian restaurant tax) not recognised as tax.
- **Prompt v2 FAILED** (`20261205-2145_validation_extractA_qwen3-1.7b_p2_think-False`, 6 min, 3.6 s/receipt):
  total 82 → 48 %, subtotal 88 → 36 %, tax 75 → 58 %, cash 84 → 53 %, change 89 → 62 %, discount 65 → 94 %,
  item F1 0.48 → 0.47. Cause: on 48/100 receipts the model leaves ALL amounts null; it put "TOTAL"/"CHANGE"/"CASH"
  in items and item text into merchant/date (img 0). The long rule-heavy prompt overwhelms the 1.7B model.
  Note: "checks passed" rose to 63 % only because empty amounts give the checks nothing to compare, so pass rate
  is misleading when fields are null. `extract.py` currently holds v2 (PROMPT_VERSION=2); v1 text is in
  the earlier run's summary.json ("prompt").
- **Decision #53 option A done** (`scripts/prompt_ablation.py`, `results/prompt_ablation.csv`, 47 min, qwen3:1.7b val):
  | step | total | subtot | tax | service | discount | cash | change | item F1 | verdict |
  |---|---|---|---|---|---|---|---|---|---|
  | v1 re-run | 82 | 88 | 75 | 86 | 65 | 84 | 89 | 0.48 | identical to the first v1 run → runs are deterministic |
  | +F1 | 78 | 83 | 76 | 89 | 56 | 84 | 87 | 0.35 | drop: the example HELPS items |
  | +F2 | 75 | 86 | **91** | 92 | **87** | 86 | 88 | 0.48 | drop (total −7); best mean of the 7 amounts (86.4 vs 81.3) |
  | +F3 | **85** | 88 | 76 | 89 | 72 | 85 | 88 | 0.43 | kept by the script, BUT item F1 −0.05: the rule only protected amount fields (flaw) |
  | +F3+F4 | 75 | 79 | 77 | 89 | 63 | 85 | 87 | **0.53** | drop |
  | +F3+F5 | 84 | 86 | 76 | 89 | 71 | 85 | 89 | 0.43 | drop |
  Fields swing ±10 pts with one-sentence changes: the 1.7B model is brittle. A stalled below every #52 target.
  **Option B (#54/#55, 2026-12-09)**, worked examples (train 106 + 477), `results/option_b.csv`:
  | prompt | total | subtotal | tax | service | discount | cash | change | item F1 | s/rcpt |
  |---|---|---|---|---|---|---|---|---|---|
  | v1 | 82 | 88 | 75 | 86 | 65 | 84 | 89 | 0.48 | 4.6 |
  | B1 = v1+EX | 84 | 71 | 78 | 83 | 91 | 90 | 91 | 0.58 | 6.2 |
  | B2 = v1+EX+F2 | 86 | 74 | **93** | 89 | **92** | 89 | 88 | **0.60** | 5.6 |
  B2 meets tax, discount and item F1 targets; total 86 (target 90). Subtotal fell 88→74: on ~22 receipts with **no printed
  subtotal** the model fills in the sum of item prices in its *first* answer (copies example 1, where subtotal = item sum).
  The 13 s/receipt seen in the paused 12-08 run did not recur (B1 6.2 s).
  **Model size (#56, 2026-12-15)**, same B2 prompt, `results/model_size.csv`:
  | model | total | subtotal | tax | service | discount | cash | change | item F1 | s/rcpt |
  |---|---|---|---|---|---|---|---|---|---|
  | qwen3:1.7b | 86 | 74 | 93 | 89 | 92 | 89 | 88 | 0.60 | 5.6 |
  | **qwen3:4b** | **95** | **93** | 88 | **98** | **98** | **96** | **94** | **0.72** | 20.9 (max 150) |
  qwen3:4b meets **all four #52 targets**. Checks passed 62 % (1.7b: 51 %). Only 67 % of the model (2.2 of 3.4 GB)
  sits on the 4 GB GPU, the rest runs on CPU: the likely cause of the 3.7× slowdown. Start the server with
  `Start-Process "$env:LOCALAPPDATA\Programs\Ollama\ollama app.exe"` (running the `ollama` CLI from the shell can hang
  because the app it spawns inherits the output handle); then use the HTTP API on 127.0.0.1:11434.
  Models on F: qwen3:0.6b (0.49 GB, tools + thinking, 40k ctx), gemma3:1b (0.76 GB, **no tool calling**),
  llama3.2:3b (1.88 GB, tools, 131k ctx), all Q4_K_M. `%USERPROFILE%\.ollama\models` on C: only holds a 2 GB
  partial download (unusable).
- Related past work: the user's internship repo `glitchedClove1/receiptOCR-HTR` (receipt OCR/HTR),
  and a "ScanSpend" receipt expense-tracker concept from a marketing class.
- Default answer language: English.
