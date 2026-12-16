"""Put several runs side by side.

    python scripts/compare_runs.py "results/runs/*_validation_mobile_box_thresh-*" [--csv results/x.csv]

Prints one row per run (sorted by config, then headline CER) and optionally saves the table as CSV.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path


def row(run_dir: Path) -> dict | None:
    path = run_dir / "summary.json"
    if not path.exists():
        return None  # unfinished or crashed run
    s = json.loads(path.read_text(encoding="utf-8"))
    params, det = s["ocr_params"], s.get("detection", {})
    digits = det.get("missed_words", {}).get("single digit", {})
    return {
        "run": run_dir.name,
        "config": s["config"],
        "thresh": params.get("text_det_thresh", 0.3),
        "box_thresh": params.get("text_det_box_thresh", 0.6),
        "cer": s["ocr"]["filtered"]["cer"],
        "wer": s["ocr"]["filtered"]["wer"],
        "cer_raw": s["ocr"]["raw"]["cer"],
        "digits_missed": digits.get("missed"),
        "digits_total": digits.get("total"),
        "words_missed": det.get("missed_words_total", {}).get("missed"),
        "extra_boxes": det.get("extra_boxes"),
        "s_per_receipt": s["speed"]["ocr_s_per_receipt"],
        "vram_reserved_mb": s["memory"].get("peak_reserved_mb"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", nargs="+")
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()
    dirs = sorted({Path(p) for pat in args.pattern for p in glob.glob(pat)})
    rows = [r for r in (row(d) for d in dirs) if r]
    rows.sort(key=lambda r: (r["config"], r["thresh"], -r["box_thresh"]))
    cols = ["config", "thresh", "box_thresh", "cer", "wer", "cer_raw", "digits_missed", "words_missed",
            "extra_boxes", "s_per_receipt", "vram_reserved_mb"]
    print(" | ".join(f"{c:>14}" for c in cols))
    for r in rows:
        print(" | ".join(f"{(f'{r[c]:.4f}' if isinstance(r[c], float) and c.startswith(('cer', 'wer')) else r[c])!s:>14}"
                         for c in cols))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nsaved {args.csv}")


if __name__ == "__main__":
    main()
