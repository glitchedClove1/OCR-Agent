"""Classify item mistakes of an extraction run.

    python scripts/item_errors.py results/runs/<extraction run> [--show 30]

For each predicted item that matches no ground-truth item, says why: name found but count or price differs,
the item is a CORD sub-item (CORD's answer key ignores sub-items in scoring), or no similar name at all.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from rapidfuzz import fuzz

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ocr_agent.data import iter_receipts  # noqa: E402
from ocr_agent.fields import NAME_SIMILARITY, SimpleItem, _norm_name, gt_items, match_items, parse_amount, parse_count  # noqa: E402,E501


def sub_names(gt_parse: dict) -> list[str]:
    names = []
    for it in gt_parse.get("menu") or []:
        subs = it.get("sub") or []
        for s in subs if isinstance(subs, list) else [subs]:
            nm = s.get("nm") if isinstance(s, dict) else None
            if nm:
                names.append(_norm_name(nm if isinstance(nm, str) else " ".join(nm)))
    return names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--show", type=int, default=25)
    args = ap.parse_args()
    split = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))["split"]
    gts = {r.image_id: r.gt_parse for r in iter_receipts(split)}
    kinds, shown = Counter(), 0
    for line in open(args.run / "outputs.jsonl", encoding="utf-8"):
        o = json.loads(line)
        gp = gts[o["image_id"]]
        gt = gt_items(gp)
        subs = sub_names(gp)
        pred = [SimpleItem(_norm_name(i["name"]), parse_count(i.get("count")), parse_amount(i.get("price")))
                for i in (o["data"] or {}).get("items", []) if i.get("name")]
        for p in pred:
            if match_items([p], gt):
                continue
            best = max(gt, key=lambda g: fuzz.ratio(p.name, g.name), default=None)
            sim = fuzz.ratio(p.name, best.name) / 100 if best else 0
            if sim >= NAME_SIMILARITY:
                kind = "right name, count differs" if best.price == p.price else \
                       "right name, price differs" if best.count == p.count else "right name, count+price differ"
            elif any(fuzz.ratio(p.name, s) / 100 >= NAME_SIMILARITY for s in subs):
                kind = "is a sub-item (topping/option)"
            elif sim >= 0.5:
                kind = "name 50-80 % similar (OCR/typo)"
            else:
                kind = "no similar item (extra line)"
            kinds[kind] += 1
            if shown < args.show and kind in ("no similar item (extra line)", "right name, count differs",
                                              "right name, price differs"):
                shown += 1
                print(f"#{o['image_id']:3d} {kind:32s} pred={p}  closest={best}")
    print("\nunmatched predicted items:")
    for k, n in kinds.most_common():
        print(f"  {n:4d}  {k}")


if __name__ == "__main__":
    main()
