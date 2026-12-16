"""Diagnose (not tune!) the total mistakes of the end-to-end test run: was the true total even in the OCR text?

    python scripts/test_total_diagnosis.py results/runs/<..._test_endtoend_...>
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ocr_agent.data import iter_receipts  # noqa: E402
from ocr_agent.fields import gt_amounts, parse_amount  # noqa: E402


def in_text(text: str, value: int) -> bool:
    return any(parse_amount(tok) == value or int(re.sub(r"\D", "", tok) or -1) == value
               for tok in text.split() if re.search(r"\d", tok))


def main() -> None:
    run = Path(sys.argv[1])
    gts = {r.image_id: gt_amounts(r.gt_parse) for r in iter_receipts("test")}
    kinds, ceiling, n = Counter(), 0, 0
    for line in open(run / "outputs.jsonl", encoding="utf-8"):
        o = json.loads(line)
        n += 1
        gt = gts[o["image_id"]]["total"]
        pred = parse_amount((o["data"] or {}).get("total"))
        readable = (not gt) or any(in_text(o["ocr_text"], v) for v in gt)
        ceiling += readable
        if (pred in gt) if gt else pred is None:
            continue
        kind = "empty" if pred is None else "invented" if not gt else "wrong"
        kinds[(kind, "true total in OCR text" if readable else "true total NOT in OCR text (OCR error)")] += 1
        print(f"#{o['image_id']:3d} {kind:8s} model={pred} truth={sorted(gt) or None} readable={readable}")
    print(f"\nOCR ceiling for total: {ceiling}/{n}")
    for k, v in sorted(kinds.items()):
        print(f"  {v:3d}  {k[0]:8s} {k[1]}")


if __name__ == "__main__":
    main()
