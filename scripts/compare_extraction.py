"""Put extraction runs side by side, with the change versus the first run and the #52 targets.

    python scripts/compare_extraction.py results/runs/<baseline> results/runs/<run2> ... [--csv results/x.csv] [--ci]

--ci adds, under each run, the 95 % range of its change vs the baseline (paired bootstrap, ocr_agent/stats.py).
A change marked * is outside the range luck alone produces; unmarked changes may be luck (plan H1/I3).
Runs must cover the same receipts for --ci.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

FIELDS = ["total", "total_strict", "subtotal", "tax", "service", "discount", "cash", "change"]
TARGETS = {"total": 0.90, "tax": 0.85, "discount": 0.90, "item_f1": 0.60}   # decision #52


_GT: dict = {}
_ROWS: dict = {}     # run name -> {image_id: per-receipt score}, for --ci


def rescore(run_dir: Path, split: str) -> dict:
    """Score the saved answers again with the current scoring code, so old and new runs are comparable."""
    from ocr_agent.data import iter_receipts
    from ocr_agent.fields import score_fields, summarise_fields
    from ocr_agent.schema import ReceiptData
    if split not in _GT:
        _GT[split] = {r.image_id: r.gt_parse for r in iter_receipts(split)}
    rows = []
    for line in open(run_dir / "outputs.jsonl", encoding="utf-8"):
        o = json.loads(line)
        data = ReceiptData.model_validate(o["data"]) if o["data"] else None
        rows.append(score_fields(data, _GT[split][o["image_id"]]))
        _ROWS.setdefault(run_dir.name, {})[o["image_id"]] = rows[-1]
    return summarise_fields(rows)


def row(run_dir: Path) -> dict:
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    fields = rescore(run_dir, s["split"])
    prod = s.get("production")            # end-to-end runs (scripts/final_test_run.py) store settings here
    model = (s.get("model") or (prod or {}).get("model", "?")).replace("qwen3:", "q")
    llm_opts = (s.get("settings") or prod or {}).get("llm_options", {})
    opts = "".join(f" {k}={v}" for k, v in llm_opts.items())
    label = s.get("prompt_label") or (prod or {}).get("fixes", "?")
    r = {"run": run_dir.name, "prompt": f"{"e2e " if prod else ""}{model} {label}{opts}"}
    r.update({f: fields["accuracy"][f] for f in FIELDS})
    r["item_f1"] = fields["items"]["f1"]
    r["item_f1_subs_neutral"] = fields["items"]["f1_subs_neutral"]
    r["checks_final"] = (s["agent"]["passed_checks_final"] if isinstance(s.get("agent"), dict)
                         else s.get("checks_passed"))
    r["s_per_receipt"] = s["speed"].get("s_per_receipt") or s["speed"].get("total_s_per_receipt")
    return r


def ci_cell(base_run: str, run: str, col: str) -> str:
    from ocr_agent.stats import field_accuracy, item_f1, paired_bootstrap
    a, b = _ROWS[base_run], _ROWS[run]
    if set(a) != set(b):
        return "n/a"
    if col == "item_f1_subs_neutral":
        return ""
    ma, mb = (item_f1(a), item_f1(b)) if col == "item_f1" else (field_accuracy(a, col), field_accuracy(b, col))
    d, lo, hi = paired_bootstrap(sorted(a), ma, mb)
    star = "*" if lo > 0 or hi < 0 else " "
    if col == "item_f1":
        return f"[{lo:+.2f},{hi:+.2f}]{star}"
    return f"[{lo * 100:+.0f},{hi * 100:+.0f}]{star}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path, help="first run = baseline")
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--ci", action="store_true", help="95 %% range of each change vs the baseline")
    args = ap.parse_args()
    rows = [row(p) for p in args.runs]
    base = rows[0]
    cols = [*FIELDS, "item_f1", "item_f1_subs_neutral"]
    print(f"{'prompt':28s}" + "".join(f"{c[:14]:>15s}" for c in cols) + f"{'s/rcpt':>8s}")
    for r in rows:
        cells = []
        for c in cols:
            v, d = r[c], r[c] - base[c]
            txt = f"{v:.2f}" if c.startswith("item_f1") else f"{v:.0%}"
            if r is not base:
                txt += f" ({d:+.2f})" if c.startswith("item_f1") else f" ({d * 100:+.0f})"
            cells.append(f"{txt:>15s}")
        print(f"{r['prompt']:28s}" + "".join(cells) + f"{r['s_per_receipt']:8.1f}")
        if args.ci and r is not base:
            print(f"{'  95 % range of change':28s}" + "".join(f"{ci_cell(base['run'], r['run'], c):>15s}" for c in cols))
    print(f"{'target':28s}" + "".join(f"{(f'{TARGETS[c]:.2f}' if c == 'item_f1' else f'{TARGETS[c]:.0%}') if c in TARGETS else '':>15s}"
                                    for c in cols))
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"saved {args.csv}")


if __name__ == "__main__":
    main()
