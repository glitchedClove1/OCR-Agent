"""Put extraction runs side by side, with the change versus the first run and the #52 targets.

    python scripts/compare_extraction.py results/runs/<baseline> results/runs/<run2> ... [--csv results/x.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

FIELDS = ["total", "subtotal", "tax", "service", "discount", "cash", "change"]
TARGETS = {"total": 0.90, "tax": 0.85, "discount": 0.90, "item_f1": 0.60}   # decision #52


_GT: dict = {}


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
    return summarise_fields(rows)


def row(run_dir: Path) -> dict:
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    fields = rescore(run_dir, s["split"])
    model = s.get("model", "?").replace("qwen3:", "q")
    opts = "".join(f" {k}={v}" for k, v in s["settings"].get("llm_options", {}).items())
    r = {"run": run_dir.name, "prompt": f"{model} {s.get('prompt_label', '?')}{opts}"}
    r.update({f: fields["accuracy"][f] for f in FIELDS})
    r["item_f1"] = fields["items"]["f1"]
    r["item_f1_subs_neutral"] = fields["items"]["f1_subs_neutral"]
    r["checks_final"] = s["agent"]["passed_checks_final"]
    r["s_per_receipt"] = s["speed"]["s_per_receipt"]
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path, help="first run = baseline")
    ap.add_argument("--csv", type=Path)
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
