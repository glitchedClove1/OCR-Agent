# Benchmark runs

The runs behind the numbers in the main README, all on CORD v2 (100 receipts each).

| Folder | What it is |
|---|---|
| [test_final/](test_final/) | **Headline result.** Final system, end to end (live OCR + LLM) on the test split. |
| [test_first_run/](test_first_run/) | First test run, before the P1/P2 fixes (see docs/methodology.md §5). |
| [validation_final/](validation_final/) | Final system, end to end on the validation split. |
| [test_ocr_only/](test_ocr_only/) | OCR alone on the test split: character error rate, missed words, speed. |
| [validation_ocr_only/](validation_ocr_only/) | OCR alone on the validation split. |

Each folder has a `summary.json` (settings, scores, speed, memory) and the per-receipt outputs:
`outputs.jsonl` for end-to-end runs, `predictions.jsonl` + `receipts.csv` for OCR runs.

Your own runs are written to `results/runs/` (not versioned).
