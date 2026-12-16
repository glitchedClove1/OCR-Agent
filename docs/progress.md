# Progress and obstacles (handoff, 2026-12-05; updated 2026-12-08 and 2026-12-15)

## Update 2026-12-16

An unattended session finished the main roadmap: speed fix, prompt fixes F6/F8/F9, the `extract` command, and the one-time test run. **Read `docs/session_report_2026-12-16.md` first.** Test result: total 87 % (target 90, missed), tax 94 %, discount 94 %, item F1 0.67.

## Update 2026-12-15

**All four targets are met.** The new baseline (decision #57) is **qwen3:4b, thinking off, prompt B2**
(v1 + F2 PB1 sentence + the two worked examples, `--fixes EX,F2`).

| Model (prompt B2, validation) | Total | Subtotal | Tax | Service | Discount | Cash | Change | Item F1 | s/receipt |
|---|---|---|---|---|---|---|---|---|---|
| qwen3:1.7b | 86 | 74 | 93 | 89 | 92 | 89 | 88 | 0.60 | 5.6 |
| **qwen3:4b** | **95** | **93** | 88 | **98** | **98** | **96** | **94** | **0.72** | 20.9 |
| Target | ≥ 90 | | ≥ 85 | | ≥ 90 | | | ≥ 0.60 | |

- How we got here:
  - The two worked examples (B1/B2, `results/option_b.csv`) fixed the invented discounts and improved items.
  - The bigger model (`results/model_size.csv`) then fixed total and the invented subtotals.
- Run folders:
  - `results/runs/20261209-1324_..._qwen3-1.7b_p1+EXF2_...`
  - `results/runs/20261215-0039_..._qwen3-4b_p1+EXF2_...`
- **Speed problem:** the GPU is an RTX 3050 Laptop with 4 GB, and only 67 % of qwen3:4b (2.2 of 3.4 GB)
  sits on it; the rest runs on CPU. Slowest receipt: 150 s.
- qwen3:4b is installed in `C:\Users\epicc\.ollama\models` (about 2.5 GB download). When a pull goes
  through the API, use the streaming Python client: a non-streaming PowerShell request timed out after
  30 min. Ollama resumes a pull from the parts it has already finished.

**Next steps (ask the user before each, as usual):**
1. **Speed test:** restart the server with `$env:OLLAMA_FLASH_ATTENTION="1"; $env:OLLAMA_KV_CACHE_TYPE="q8_0"`,
   run 20 receipts (`--limit 20`, about 5 min) and check `/api/ps` to see whether the whole model now fits
   on the GPU. If it's faster, do a full 100-receipt run to confirm accuracy is unchanged.
2. Tool-calling agent (version B, #36).
3. Production `python -m ocr_agent extract <image>` command.
4. One end-to-end run on **test** (#41).
5. Update `docs/eval_harness.md` (agent stage) and re-freeze `requirements.txt`.

To stop Ollama completely, also stop its model runner (`llama-server.exe`), which keeps the model in GPU
memory after `ollama.exe` is stopped:
`Get-Process ollama*, llama-server -ErrorAction SilentlyContinue | Stop-Process -Force`

Run command for the baseline:
```
python -m ocr_agent agent-eval --ocr-run results/runs/20261205-1858_validation_mobile_box_thresh-0.4 --model qwen3:4b --think false --fixes EX,F2
```

## Update 2026-12-08: resume here

- **Examples approved (decision #55):** train 106 + train 477, with null for counts that aren't printed.
  They're implemented in `ocr_agent/extract.py` (`EXAMPLES`, `example_messages()`) and switched on with
  the fix flag **`EX`**. Tests added in `tests/test_prompts.py`; **70 tests pass**.
- New script `scripts/compare_extraction.py` prints extraction runs side by side, with the change versus
  the first run and the #52 targets. It can also save a CSV.
- **B1 was paused at the user's request** after 67/100 receipts (about 15 min). The partial folder is
  `results/runs/20261208-0916_validation_extractA_qwen3-1.7b_p1+EX_think-False_PARTIAL`, with no
  summary. A run can't resume midway, so **start B1 again from scratch**. **B2 has not started.**
- **Watch out: B1 was about 3× slower** than earlier prompts (about 13 s/receipt vs 4–5 s; some receipts
  took over 60 s with 3 attempts). Expect about 22 min per run, about 45 min for both. When it finishes,
  check whether the slowdown comes from retries (more failed checks) or from long answers.
- Commands to resume (start the Ollama server first, see Obstacles below):
  ```
  python -m ocr_agent agent-eval --ocr-run results/runs/20261205-1858_validation_mobile_box_thresh-0.4 --model qwen3:1.7b --think false --fixes EX
  python -m ocr_agent agent-eval --ocr-run results/runs/20261205-1858_validation_mobile_box_thresh-0.4 --model qwen3:1.7b --think false --fixes EX,F2
  python scripts/compare_extraction.py results/runs/20261205-2155_validation_extractA_qwen3-1.7b_p1_think-False results/runs/<B1> results/runs/<B2> --csv results/option_b.csv
  ```
  The first run in `compare_extraction.py` is the v1 baseline.

Snapshot for picking up in a new session. The decision log (#1–54) and the full results tables live in
`CLAUDE.md`. The OCR harness is explained in `docs/eval_harness.md`.

## Where we are

| Stage | Status |
|---|---|
| Environment (venv, Paddle GPU, CORD v2 data) | Done |
| OCR evaluation harness + tests | Done (67 tests pass) |
| OCR config choice | Done: `mobile` (PP-OCRv5 mobile, box_thresh 0.4, max side 2000). **Test CER 6.72 %** |
| Agent model choice | Done: **qwen3:1.7b, thinking off** (6 s/receipt, 1.6 GB VRAM) |
| Field scoring (amounts + items) | Done (`ocr_agent/fields.py`) |
| Extraction version A: prompt tuning | **In progress.** Option A (one fix at a time) stalled; option B (worked examples) is approved and its examples await sign-off |
| Version B (tool-calling agent) | Not started |
| Production `extract` CLI, final test run, docs update | Not started |

## Targets (decision #52, validation split)

total ≥ 90 % · tax ≥ 85 % · discount ≥ 90 % · item F1 ≥ 0.60

**OCR ceiling** (the value can be read in the OCR text): total 97 %, tax 100 %. The gap is on the LLM side.

## Results so far (qwen3:1.7b, validation, 100 receipts)

| Prompt | Total | Subtotal | Tax | Service | Discount | Cash | Change | Item F1 |
|---|---|---|---|---|---|---|---|---|
| v1 (baseline) | 82 | 88 | 75 | 86 | 65 | 84 | 89 | 0.48 |
| v2 (rewrite) | failed: all amounts left null on 48/100 receipts | | | | | | | |
| v1 + F1 (no example) | 78 | 83 | 76 | 89 | 56 | 84 | 87 | 0.35 |
| v1 + F2 (PB1 = tax) | 75 | 86 | **91** | 92 | 87 | 86 | 88 | 0.48 |
| v1 + F3 ("%" is a rate) | **85** | 88 | 76 | 89 | 72 | 85 | 88 | 0.43 |
| v1 + F3 + F4 (not-items) | 75 | 79 | 77 | 89 | 63 | 85 | 87 | **0.53** |
| v1 + F3 + F5 (retry hint) | 84 | 86 | 76 | 89 | 71 | 85 | 89 | 0.43 |

Raw numbers: `results/prompt_ablation.csv` and `results/runs/*`.

**What we learned**
- The 1.7B model is **brittle**: one added sentence moves fields by ±10 points in unpredictable directions.
  Rewording the prompt has stopped paying off.
- The worked example already in v1 ("1 EGG TART 13,000") helps: removing it cut item F1 from 0.48 to
  0.35. Small models learn more from examples than from rules, which is the case for option B.
- The keep rule had a flaw: it protected the amount fields but not item F1, so it kept F3 even though
  items got worse. Corrected in #54: item F1 also must not drop by more than 0.03.

## Next step: option B, worked examples (decision #54)

Show the model two solved **train-split** receipts as fake earlier turns (user: OCR text → assistant:
JSON), then give it the real receipt.

**Chosen examples (waiting for the user's approval):**

Example 1: **train 106**, with tax, subtotal, cash and change. The OCR misreads PB1 as "P81".
```
Toblerone BanCheese 28,182
1 Roast Beef Crepes 15,455
SubTotal: 43,637
P81 4364
Total: 48,001
cash: 100,000
Change: 51,999
```
```json
{"merchant": null, "date": null,
 "items": [{"name": "Toblerone BanCheese", "count": null, "price": 28182},
           {"name": "Roast Beef Crepes", "count": 1, "price": 15455}],
 "subtotal": 43637, "tax": 4364, "service": null, "discount": null,
 "total": 48001, "cash": 100000, "change": 51999}
```

Example 2: **train 477**, with no tax, subtotal or discount. It has the short labels TL and CG, and a
"2X 24,000" unit-price line.
```
CAPPUCCINO .28,000
2X 24,000
ORANGE JUICE .48,000
TL 76.000
CASH .100,000
CG ·24,000
```
```json
{"merchant": null, "date": null,
 "items": [{"name": "CAPPUCCINO", "count": null, "price": 28000},
           {"name": "ORANGE JUICE", "count": 2, "price": 48000}],
 "subtotal": null, "tax": null, "service": null, "discount": null,
 "total": 76000, "cash": 100000, "change": 24000}
```

- Neither example has an item name ≥ 80 % similar to any validation item name.
- Counts that aren't printed are shown as null, not CORD's "1", to match the prompt's rule. Scoring
  treats null as 1, so this has no effect on scores.
- Backups for example 2: train 511 (donuts, counts, TOTAL only) and train 590 (paid by card).
- Open question: neither example has a shop name or date, so the model may leave those null more often.
  Neither field is scored.

**To do once the examples are approved**
1. Add the examples to `ocr_agent/extract.py` (an option to switch them on, a label such as `p1+EX`)
   and add a test in `tests/test_prompts.py`.
2. Run **B1** = v1 + examples and **B2** = v1 + F2 + examples on the saved validation OCR
   (`results/runs/20261205-1858_validation_mobile_box_thresh-0.4`). That's about 8 minutes each.
3. Compare both with v1 against the targets, then save the table to `results/` and to CLAUDE.md.
4. If B also falls short, the options rejected for now are back on the table: **C**, Python extracts
   labelled amounts (TOTAL, PB1…) and the LLM only does the items; **D**, a bigger model; or moving on
   to the tool-calling agent (#36).

**Later**
- Tool-calling agent, version B (#36), with a `reread_region` tool that runs live OCR.
- Production `python -m ocr_agent extract <image>` command.
- One end-to-end live run on **test** (#41), the only time the agent touches test.
- Add the agent stage to `docs/eval_harness.md`, and re-freeze `requirements.txt` (ollama was added).

## Obstacles and how they were handled

| Obstacle | Status / workaround |
|---|---|
| **F: drive unreliable** ("fatal device hardware error") | Models copied to `C:\Users\epicc\.ollama\models` (SHA-256 checked). The user wants to be told whenever F: can't be reached |
| **Ollama app ignores `OLLAMA_MODELS`**: its own setting in `%LOCALAPPDATA%\Ollama\db.sqlite` still points to F: | Run the server directly: `$env:OLLAMA_MODELS="C:\Users\epicc\.ollama\models"; Start-Process "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" -ArgumentList serve -WindowStyle Hidden`. **User action:** set Ollama app → Settings → Model location to the C: folder. Don't open the app during runs |
| `ollama` CLI hangs when called from the shell | Use the Python client (`ollama.Client()`) only |
| PowerShell 5.1 treats native stderr (Paddle warnings) as fatal under `$ErrorActionPreference="Stop"` | Use `"Continue"` around Paddle calls; avoid `2>&1` |
| Inline Python with quotes breaks in PowerShell | Put scripts in files |
| Server OCR config ran out of GPU memory on 4000 px photos | Detection limited to a max side of 2000 (#26) |
| Wrong reading order on tilted photos | Tilt correction (#27) |
| Prompt v2 made the model leave amounts empty | Went back to v1 + small fixes (#53), then examples (#54) |
| Small model is brittle to prompt wording | Option B (examples); C/D/tool agent as fallbacks |
| CORD has no merchant or date labels | Those fields aren't scored |

## Practical notes for the next session
- Python: `.\.venv\Scripts\python.exe` (3.12). Tests: `.\.venv\Scripts\python.exe -m pytest`.
- Single extraction run:
  `python -m ocr_agent agent-eval --ocr-run results/runs/20261205-1858_validation_mobile_box_thresh-0.4 --model qwen3:1.7b --think false --fixes F2`
- Runs are deterministic (temperature 0): a re-run of v1 matched exactly.
- Working rules (CLAUDE.md): consult the user on every decision with options, report metrics after every
  experiment, ask before installs or long runs, and log every decision in CLAUDE.md.
