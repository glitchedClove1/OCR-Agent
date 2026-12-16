"""Offline check of the amount snap (decision #64) on a finished extraction run: no LLM, no GPU.

Re-scores the saved answers with and without ocr_agent.postprocess.snap_amounts and prints every change.
Note: offline it can't show the knock-on effect on retries (the snap runs after the last attempt here).

    python scripts/snap_offline.py results/runs/<run> [<run> ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ocr_agent.data import iter_receipts  # noqa: E402
from ocr_agent.fields import score_fields, summarise_fields  # noqa: E402
from ocr_agent.postprocess import snap_amounts  # noqa: E402
from ocr_agent.schema import AMOUNT_FIELDS, ReceiptData  # noqa: E402


def ocr_text_of(o: dict) -> str:
    if o.get("ocr_text") is not None:
        return o["ocr_text"]
    users = [m["content"] for m in o.get("transcript", []) if m["role"] == "user"
             and m["content"].startswith("OCR text:\n")]
    return users[-1][len("OCR text:\n"):] if users else ""


def main() -> None:
    for run in map(Path, sys.argv[1:]):
        split = json.loads((run / "summary.json").read_text(encoding="utf-8"))["split"]
        gts = {r.image_id: r.gt_parse for r in iter_receipts(split)}
        before, after = [], []
        for line in open(run / "outputs.jsonl", encoding="utf-8"):
            o = json.loads(line)
            data = ReceiptData.model_validate(o["data"]) if o.get("data") else None
            gt = gts[o["image_id"]]
            before.append(score_fields(data, gt))
            if data is not None:
                data, changes = snap_amounts(data, ocr_text_of(o))
                for c in changes:
                    print(f"  #{o['image_id']}: {c}")
            after.append(score_fields(data, gt))
        b, a = summarise_fields(before), summarise_fields(after)
        print(f"\n{run.name}")
        print("  field      before  after")
        for f in AMOUNT_FIELDS:
            print(f"  {f:9s}  {b['accuracy'][f]:.2f}    {a['accuracy'][f]:.2f}")
        print(f"  item F1    {b['items']['f1']:.4f}  {a['items']['f1']:.4f}\n")


if __name__ == "__main__":
    main()
