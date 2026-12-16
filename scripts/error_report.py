"""List every wrong amount field of an extraction run, with the OCR lines that show the true value.

    python scripts/error_report.py results/runs/<extraction run> [--field tax] [--summary]

Kinds of mistakes:
  empty     - the receipt prints the amount, the model left it null
  invented  - the receipt has no such amount, the model filled one in
  wrong     - both have a value, they differ
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ocr_agent.evaluate import load_predictions  # noqa: E402
from ocr_agent.extract import ocr_text  # noqa: E402
from ocr_agent.fields import gt_amounts, parse_amount  # noqa: E402
from ocr_agent.data import iter_receipts  # noqa: E402
from ocr_agent.schema import AMOUNT_FIELDS  # noqa: E402


def lines_with(text: str, value: int) -> list[str]:
    out = []
    for line in text.splitlines():
        digits = [int("".join(c for c in tok if c.isdigit())) for tok in line.split() if any(c.isdigit() for c in tok)]
        if value in digits or any(parse_amount(tok) == value for tok in line.split()):
            out.append(line.strip())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--field", choices=AMOUNT_FIELDS)
    ap.add_argument("--summary", action="store_true", help="only the counts")
    args = ap.parse_args()

    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    ocr_root = Path("results/runs") / summary["ocr_run"]
    _, boxes = load_predictions(ocr_root)
    gts = {r.image_id: gt_amounts(r.gt_parse) for r in iter_receipts(summary["split"])}
    kinds = Counter()
    for line in open(args.run / "outputs.jsonl", encoding="utf-8"):
        o = json.loads(line)
        data = o["data"] or {}
        text = ocr_text(boxes[o["image_id"]])
        for f in [args.field] if args.field else AMOUNT_FIELDS:
            gt, pred = gts[o["image_id"]][f], parse_amount(data.get(f))
            if (pred in gt) if gt else pred is None:
                continue
            kind = "empty" if pred is None else "invented" if not gt else "wrong"
            kinds[(f, kind)] += 1
            if not args.summary:
                print(f"#{o['image_id']:3d} {f:9s} {kind:8s} model={pred} truth={sorted(gt) or None}")
                for v in sorted(gt):
                    for ln in lines_with(text, v)[:2]:
                        print(f"        truth line: {ln}")
                if pred is not None:
                    for ln in lines_with(text, pred)[:2]:
                        print(f"        model line: {ln}")
    print("\nmistakes by field and kind:")
    for (f, k), n in sorted(kinds.items()):
        print(f"  {f:9s} {k:8s} {n}")


if __name__ == "__main__":
    main()
