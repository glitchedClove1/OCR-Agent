# Session report: 16–17 December 2026 (second unattended session)

You approved before leaving: the `total_etc` scoring change, package installs, local git commits, and
unlimited validation runs. The test split was **not** run again; its saved outputs were only re-scored once,
for the `total_etc` change.

## In one minute

- The project is now a **git repository** (branch `main`, one commit per step). It isn't on GitHub yet: that needs you.
- New **README.md** with a pipeline diagram, a results table, how to run it, and limitations.
- New **demo web page**: `python -m ocr_agent demo` lets you drop a photo and see the items, amounts, checks
  and JSON. It comes with 3 sample receipts.
- **P1 fix:** amounts printed like `9.500,00` are no longer read as 950 000. On 43 train receipts with such
  amounts, the total went from 86 % to **95 %**. Now part of production.
- **Scoring:** CORD's `total_etc` now counts as the total when `total_price` is missing. The honest test
  total goes from 87 % to **88 %**; the old strict number is still reported next to it.
- **Tool-calling agent (version B):** built. The first version made things worse, and I found and fixed why.
  It is **not adopted yet**: one full validation run is still needed (about 15 min).
- **Automatic tests on GitHub** are ready (they start once you push). There are now **91 unit tests**.

## 1. Git and GitHub

- `git init` in the project, with a `.gitignore` that leaves out the dataset (2.2 GB), `.venv`, and the debug
  pictures of each run. Run outputs (14 MB) **are** kept, as evidence for every number in the README.
- Commits are made under your name, from your global git settings. Nothing was pushed.
- `gh` (the GitHub tool) is not installed. To publish:
  1. Create an empty repository on github.com (no README), e.g. `receipt-ocr-agent`.
  2. In the project folder: `git remote add origin https://github.com/<you>/receipt-ocr-agent.git`, then
     `git push -u origin main`.
- `.github/workflows/tests.yml` then runs the unit tests on every push. It uses a light
  `requirements-test.txt` (no Paddle, no Ollama, no dataset), checked in a clean Python 3.12 environment:
  89 tests pass there (2 dataset tests are skipped, as intended).

## 2. README and demo

- [README.md](../README.md) covers:
  - what the project does, with a diagram;
  - an example of the output;
  - validation vs test results with the targets;
  - a step-by-step table of what improved the numbers, and what was tried and dropped;
  - how to run it, a code map, and limitations.
  - Please read it once: it is what recruiters will see.
- Demo: `python -m ocr_agent demo` opens <http://127.0.0.1:7860>, on your computer only. It shows:
  - a green "amounts add up" or orange "check by hand" box;
  - the items table and the amounts table;
  - the JSON, and the OCR text the model saw.
- I installed **Gradio 6.33.1** for the demo. Before installing, I checked that it would not change any
  existing package (numpy, pydantic and Paddle stayed the same). `requirements.txt` was re-frozen.
- `examples/` holds 3 receipt photos from CORD's **validation** split (licence CC BY 4.0, credited in
  `examples/README.md`).
- **Not yet done:** I haven't opened the demo in a browser with the real model. The page builds and its logic
  passes tests with a fake model. Try it tomorrow (Ollama must be running).

## 3. P1: the `9.500,00` fix (decision #64)

- **Problem:** the model turned `9.500,00` into 950 000. This was one of the 3 genuine model errors on test.
- **Fix:** a few lines of Python after the model answers, not a longer prompt. If an amount isn't printed on
  the receipt, but amount ÷ 100 is printed *with cents*, use the printed one.
- **What went wrong first:** my first version also matched `15,00`. On validation receipt #85 the OCR had
  lost a zero from `15,000`, and the fix turned a wrong 1500 into an even wronger 15. I tightened it to clear
  "cents" formats only: `9.500,00`, `1,234.50`, `46636.00`.
- **How it was measured:** validation has no such receipts, so the fix never fires there (no harm, no proof).
  I found the 43 **train** receipts whose total is printed with cents and ran them with and without the fix:

| | without P1 | with P1 |
|---|---|---|
| total | 86 % | **95 %** |
| subtotal | 81 % | **86 %** |
| cash / change | 70 / 79 % | 72 / 81 % |
| tax, service, discount, items | same | same |

  Saved in `results/p1_snap.csv`. **Kept**, and now part of `PRODUCTION`.
- Full validation, end to end with production settings + P1: total 96, subtotal 93, tax 94, discount 98,
  cash 98, change 94, item F1 0.74. That's 7.0 s per receipt, with 74 % of receipts passing the checks.
  It matches the earlier numbers, so P1 broke nothing.

## 4. `total_etc` scoring (decision #65, approved by you)

- CORD sometimes files the printed total under `total_etc` instead of `total_price`. That label now counts.
- It only changes 1 test receipt: total **87 → 88 %**, still under the 90 % target. The strict number is
  shown as `total_strict` everywhere.
- The other 4 test receipts without a `total_price` print no labelled total at all, so "no total" is the right
  answer there. I didn't loosen anything else.

## 5. Tool-calling agent, version B (decision #66): built, not adopted yet

- **Idea:** version A's first try stays the same. Only when the amounts don't add up, the model can:
  - **zoom into lines of the photo and read them again**, to catch OCR mistakes;
  - use a **calculator**.
  Plain explainer: [docs/agent_b.md](agent_b.md).
- **Smoke test, receipt #85:** the OCR read `Total: 15,00`. The model asked to re-read lines 5–7, got
  `Total: 15,000`, fixed the total, and the checks passed. This is exactly the intended behaviour.
- **First full run: failed.** I stopped it at 32/100 receipts; the folder is marked `_PARTIAL`.
  - When tools are offered, qwen3 ignores the "don't think out loud" setting. It wrote thousands of words of
    reasoning, then answered with an **invented receipt**, the same fake numbers each time.
  - That happened on 6 of the 8 receipts where B was used, and it took 52 s per receipt.
- **Fix (v2):**
  - The tool step is capped at 300 tokens.
  - The model's free text is thrown away; only real tool calls are kept.
  - If the model calls no tool, Python itself zooms into the amount lines and gives the model the re-read
    text.
- **Check of v2 on the 9 hardest receipts:**

| | Version A | Version B v2 |
|---|---|---|
| Fields correct (of 63) | 59 | 58 |
| Checks passed (of 9) | 0 | 3 |
| Seconds on these receipts | ~7 | ~28 |

  - So it no longer does harm and passes the checks more often. Receipt #85 is now fully right.
  - But the model **never chose to call a tool itself**: every re-read came from the Python fallback. A 4B
    model is weak at tool calling.
- Production stays **A + P1**.

## 6. Plan for the last day (your decisions)

1. **Version B:** run v2 on the full validation set (about 15 min) and decide. Or present it in the README as an
   explored idea with its honest finding ("a 4B model rarely calls tools; a Python fallback does the
   re-reading"). **I recommend running it, then deciding.**
2. **Publish:** create the GitHub repository and push (2 minutes, see section 1). Then add the tests badge to
   the README.
3. **Try the demo** in the browser, and take a screenshot or GIF for the README.
4. **Optional:** a few Tunisian receipt photos for a "real world" section. Amounts there have 3 decimals
   (TND), which the current rules don't handle, so expect mistakes and describe them honestly.
5. **Final check:** re-read the README numbers and decide whether the README example output should be replaced
   by a real run (it currently shows the right shape with values from validation receipt #0).

## 7. Files changed or added

| File | What |
|---|---|
| `.gitignore`, `.gitattributes` | git setup |
| `README.md` | new |
| `ocr_agent/postprocess.py` | new: P1 snap |
| `ocr_agent/extract.py` | P1 flag wired into extraction |
| `ocr_agent/fields.py` | `total_etc` rule + `total_strict` |
| `ocr_agent/pipeline.py` | `Pipeline` class; P1 in `PRODUCTION` |
| `ocr_agent/agent.py` | new: version B |
| `ocr_agent/demo.py` | new: web demo; `__main__.py` gets the `demo` command; `eval` defaults to validation |
| `scripts/final_test_run.py` | defaults to **validation**; `--ids`, `--add-fix`, `--drop-fix`, `--agent`, `--tag` |
| `scripts/snap_offline.py` | new: measures P1 on saved runs |
| `scripts/compare_extraction.py` | `total_strict` column; reads end-to-end runs |
| `tests/test_postprocess.py`, `test_agent.py`, `test_demo.py` | new (91 tests in total, all pass) |
| `requirements.txt`, `requirements-test.txt` | re-frozen with gradio; light test list |
| `.github/workflows/tests.yml` | GitHub test runs |
| `examples/` | 3 CORD photos + credit |
| `docs/agent_b.md` | explainer for P1 and B |
| `CLAUDE.md` | decisions #64–#67, resume pointer |
| `results/p1_snap.csv` + new run folders | evidence |

New runs:
- `20261216-2321_train_…_decimals` and `…2328_train_…P1_decimals`: P1 test
- `20261216-2337_validation_endtoend_…P1`: full validation, production
- `20261216-2335_…agentB…_smoke`, `20261216-2349_…agentB…_PARTIAL` and `20261217-0022_…agentB…_fixcheck`:
  version B
