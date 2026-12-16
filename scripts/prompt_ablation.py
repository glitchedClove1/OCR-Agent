"""Decision #53: add prompt fixes to v1 one at a time on validation, keep each only if it helps.

    python scripts/prompt_ablation.py --ocr-run results/runs/<mobile val run> --model qwen3:1.7b

Step 0 re-runs plain v1 to see how much two identical runs differ (noise). Then for each fix, in order:
run (kept fixes + this fix); keep it if its target metric improves by >= 2 points (item F1 by >= 0.02)
and no other amount field drops by more than 3 points versus the current best. Results table:
results/prompt_ablation.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ocr_agent.evaluate import run_extraction  # noqa: E402
from ocr_agent.schema import AMOUNT_FIELDS  # noqa: E402

ORDER = ["F1", "F2", "F3", "F4", "F5"]
TARGET = {"F1": "item_f1", "F2": "tax", "F3": "discount", "F4": "item_f1", "F5": "total"}
MIN_GAIN, MAX_DROP = 0.02, 0.03


def metrics(run_dir: Path) -> dict:
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    m = dict(s["fields"]["accuracy"])
    m["item_f1"] = s["fields"]["items"]["f1"]
    m["s_per_receipt"] = s["speed"]["s_per_receipt"]
    m["checks_final"] = s["agent"]["passed_checks_final"]
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr-run", type=Path, required=True)
    ap.add_argument("--model", default="qwen3:1.7b")
    args = ap.parse_args()

    log = []

    def record(step, fixes, run_dir, m, verdict):
        row = {"step": step, "fixes": "+".join(sorted(fixes)) or "v1", "run": run_dir.name, "verdict": verdict,
               **{k: m[k] for k in [*AMOUNT_FIELDS, "item_f1", "checks_final", "s_per_receipt"]}}
        log.append(row)
        print(f"{step:10s} {row['fixes']:16s} total {m['total']:.0%} tax {m['tax']:.0%} disc {m['discount']:.0%} "
              f"F1 {m['item_f1']:.2f} -> {verdict}", flush=True)

    kept: set[str] = set()
    base_dir = run_extraction(args.ocr_run, args.model, think=False, fixes=frozenset())
    best = metrics(base_dir)
    record("0 baseline", kept, base_dir, best, "baseline (re-run of v1)")

    for fix in ORDER:
        trial = frozenset(kept | {fix})
        run_dir = run_extraction(args.ocr_run, args.model, think=False, fixes=trial)
        m = metrics(run_dir)
        target = TARGET[fix]
        gain = m[target] - best[target]
        drops = {f: best[f] - m[f] for f in AMOUNT_FIELDS if f != target and best[f] - m[f] > MAX_DROP}
        if gain >= MIN_GAIN and not drops:
            kept.add(fix)
            best = m
            verdict = f"KEEP ({target} {gain:+.2f})"
        else:
            reason = f"{target} {gain:+.2f}" + (f", drops {', '.join(f'{k} -{v:.2f}' for k, v in drops.items())}" if drops else "")
            verdict = f"drop ({reason})"
        record(fix, trial, run_dir, m, verdict)

    out = Path("results/prompt_ablation.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    print(f"\nkept fixes: {sorted(kept) or 'none'}; table saved to {out}")


if __name__ == "__main__":
    main()
