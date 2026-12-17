# Report: the last day (17 December 2026)

You said: "go with your recommendations, execute the plan". The plan is `docs/plan_2026-12-18.md`.
You allowed:
- one final test run;
- package installs (none were needed).

You did **not** allow:
- pushing to GitHub. Everything is committed locally only.
- a fresh install test with a new environment. I did a lighter version without downloads.
- deleting files. The few scratch files I made are in the session's temporary folder.

## In one minute

- **Backup first:** `Documents\Projects\ocr-agent-backup-2026-12-17`, everything except the dataset (5.4 GB).
- **Final test result** (frozen system, run once):

| Field | Result | Target |
|---|---|---|
| Total | **89 %** | 90 % — missed by one receipt |
| Tax | **96 %** | ✓ |
| Discount | **94 %** | ✓ |
| Item F1 | **0.68** | ✓ |

  It takes 9.8 s per receipt, and GPU memory peaks at 3.9 GB of 4 GB.
- **Agent B (tool calling) is not adopted.** The rule fixed before its run failed on all three conditions.
  It's kept as a documented experiment.
- **Fixed:** 7 confirmed bugs, plus one new Python fix adopted (P2, minus signs).
- **Checked:** 8 of the 9 planned bug hunts. Nothing serious turned up, and each has a measured answer
  below.
- **README:** it now shows real output, both test runs with an honest note, error margins, what failed
  (including agent B), a "How this was built" section and an MIT licence.
- **Tests:** 103 unit tests pass.

## 1. Decisions applied (your "go with your recommendations")

| | Decision | What happened |
|---|---|---|
| D1 | Agent B: one full validation run, adopt only if no field drops > 1 point, ≥ +3 points of receipts pass the checks, < 12 s per receipt | Ran. Failed all three conditions → **not adopted** (section 3) |
| D2 | One final test run of the frozen system, shown next to the 16 Dec run, with a disclosure | Done once (section 4) |
| D3 | Keep CLAUDE.md and the reports public; add "How this was built" to the README | Done. **Please read that section**: it speaks in your voice |
| D4 | MIT licence | `LICENSE`, copyright Momtez Fadhloun |
| D5 | No Tunisian photos | Listed as a limitation and future work |

## 2. Bug fixes

| ID | Problem | Fix | Checked by |
|---|---|---|---|
| F1 | `extract photo.jpg > out.json` crashed on non-Latin text (e.g. "出"), and `--out` was never saved | Save first, print as UTF-8 | New test reproduces the old crash; real run through a pipe works |
| F2 | Minus signs (change = −4500) failed the arithmetic checks and wasted retries | **P2**: drop signs before the checks. Measured first (section 3), then adopted | Validation run |
| F3 | README install failed: `paddlepaddle-gpu 3.4.0` isn't on PyPI | README installs Paddle from its own server (GPU or CPU build); `requirements.txt` no longer lists Paddle or its CUDA libraries | Checked on both package servers |
| F4 | README said the dataset downloads by itself; it doesn't | `scripts/download_cord.py` + README step | |
| F5 | Stale text: decision count, a hand-made example, the script name | Real example output; `final_test_run.py` renamed `endtoend_run.py` | |
| F6 | A blank or non-receipt photo went to the model anyway | If OCR finds no digit at all → "No receipt text found", and the model is not called | Robustness check (H4) |
| F9 | `start_ollama.ps1` contained your user folder | Uses `%USERPROFILE%` (same folder on your PC) | |
| F10 | Windows line endings in run files | Fixed | |

F7 (agent B never calling tools) was investigated rather than fixed: see section 3.

## 3. Experiments (all on validation, except the train runs for P1 last night)

**How much results move by chance (H1).**
- I ran last night's exact settings again. The OCR text was identical on 100 of 100 receipts, but **2 answers
  differed**. Fields moved by at most 1 point.
- On 5 Dec the smaller model was perfectly repeatable, so the 4B model, or running it fully on the GPU, isn't
  bit-for-bit repeatable.
- I added **error margins** (`compare_extraction.py --ci`) to judge differences fairly.
- Applied to the 16 Dec prompt fixes:
  - Together they clearly helped items: +0.05, with a 95 % range of +0.01 to +0.08.
  - Each fix *on its own* is within chance, so the docs now say "probably helped", not "proven".

**P2 (minus signs): adopted.**
- Receipts passing the checks went from 74 % to **76 %**; the first try went from 71 % to 73 %.
- Time per receipt went from 7.0 s to 6.7 s.
- All fields stayed within ±1 point.

**Agent B: not adopted.**
- **Switches tried first, on 9 hard receipts:** qwen3's `/no_think` switch and a larger token limit. The
  model still never called a tool itself, so my guess that the token cap blocked the calls was wrong. The
  larger limit only doubled the time.
- **Full validation run against version A:**
  - total +1 point, tax +2;
  - subtotal **−2**, discount −1;
  - receipts passing the checks +2 points;
  - **17.3 s** per receipt, against 6.7.
- It also came close to the model's context limit: 3,755 of about 4,096 tokens.
- **Verdict:** a clear "no" under the rule. The re-reading itself works: the crops I checked are the right
  lines, sharp and readable. But a 4B model doesn't reliably *choose* to use tools. The README presents this
  as a documented negative result, which is a good interview story.

## 4. Final test run (D2)

`results/runs/20261217-1331_test_endtoend_p1+EXF2F6F8F9P1P2_ocr-gpu0_final`, run once, settings frozen and
committed first.

| | Test, 16 Dec | **Test, final** | Target |
|---|---|---|---|
| Total (strict) | 88 % (87) | **89 %** (88) | 90 ✗ |
| Subtotal | 93 % | 90 % | |
| Tax | 94 % | **96 %** | 85 ✓ |
| Discount | 94 % | **94 %** | 90 ✓ |
| Cash / change | 94 / 93 % | 94 / 93 % | |
| Item F1 | 0.67 | **0.68** | 0.60 ✓ |
| Receipts whose amounts add up | 65 % | 68 % | |
| Time per receipt | 9.5 s | 9.8 s | |

- **P1 and P2 changed only 2 receipts.** #67 is the `9.500,00` receipt, now right; #91 had a minus sign on an
  item.
- **The other differences are chance,** including subtotal −3: no fix touched a subtotal, and its error range
  includes 0.
- **The README says openly** that P1 was inspired by an error seen in the first test run, so the final number
  is slightly optimistic, and it shows both runs.
- **The test split has now been used twice. It must not be run again.**

## 5. Bug hunts

| | Question | Answer |
|---|---|---|
| H1 | Are results repeatable? | Not exactly: 2 of 100 answers differ between identical runs (section 3) |
| H2 | Can someone else install it? | Partly checked (no-download version): a clean clone has all 235 files, 100 tests pass there (3 dataset tests skip as designed), and every file the README links to exists. The real new-environment install is still untested |
| H3 | Do long conversations overflow the model's memory? | Version A: longest prompt 2,069 tokens, safe. Agent B: 3,755, close to the limit (another reason not to adopt it) |
| H4 | Awkward photos? | 7 cases, no crash. Blank / noise / text-only → "No receipt text found". 4000×6000, transparent PNG and a sideways phone photo are read correctly. Two receipts in one photo give a mixed answer, but the checks flag it. `results/robustness.json` |
| H5 | GPU memory | Peak 3.75–3.9 GB of 4 GB in every run. Not tested with a browser open on the same GPU |
| H6 | Does the model invent amounts? | Rarely: 4 of 350 amounts (1 %) are printed nowhere, and 2 of those are correct. These are now listed in the output as `not_found_on_receipt` |
| H7 | Is the scorer right? | 14 receipts checked by hand: no scorer bug. Item misses are real, with wrong counts the most common |
| H8 | Does agent B zoom into the right place? | Yes, checked by eye on several crops |
| H9 | Odd amount formats | Pinned by tests. Two known limits are documented: a single decimal digit, and 3-decimal currencies |

## 6. Demo

- I couldn't open a browser, so I tested it end to end another way:
  - started the real demo server;
  - sent it a sample photo through Gradio's own API client;
  - got back the right items and amounts, and "✅ The amounts add up";
  - then stopped the server.
- Its API endpoint is now called `read_receipt` (see "Use via API" at the bottom of the page).
- **Still for you:** open `python -m ocr_agent demo` in a browser once, and take a screenshot for the README.

## 7. What's left for you

1. **Read the README**, especially "How this was built" (your voice) and "About the two test runs".
2. **Push to GitHub** when you're happy: `git push` (8 new commits since last night). The private plan
   (`docs/plan_2026-12-18.md`) is uncommitted on purpose: commit it, delete it, or add it to `.gitignore`.
3. **Demo screenshot or GIF** for the README.
4. **Repository details on github.com:** description, topics, pin it on your profile.
5. **Optional:** a real install test on a clean machine or folder (H2), and setting the Ollama app's model
   location to C:.

## 8. Files

- **New:**
  - `LICENSE`;
  - `ocr_agent/stats.py`;
  - `scripts/download_cord.py`, `scripts/robustness_check.py`;
  - `tests/test_cli.py`;
  - `results/robustness.json`;
  - 9 new run folders in `results/runs/`;
  - `docs/session_report_2026-12-17-final.md` (this file).
- **Changed:**
  - `README.md`, `CLAUDE.md` (decisions #68–#71);
  - `requirements.txt`, `.gitignore`;
  - `ocr_agent/{__main__, extract, agent, pipeline, postprocess, demo, evaluate}.py`;
  - `scripts/{endtoend_run (renamed), compare_extraction, start_ollama.ps1}`;
  - `docs/{agent_b, extraction_stage}.md`;
  - tests.
- **Production settings:** `ocr_agent/pipeline.py`, `PRODUCTION`, which now includes P2.
