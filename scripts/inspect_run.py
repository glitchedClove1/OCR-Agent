"""Re-score a saved run without re-running OCR, and draw boxes for visual checks.

    python scripts/inspect_run.py results/runs/<run_folder> [--draw N]

Prints CER/WER with tilt correction on vs off (decision #27) and, with --draw, saves N pictures to
<run_folder>/viz/: blue = labelled ground-truth words, green = PaddleOCR boxes kept by the filter,
red = PaddleOCR boxes dropped by the filter (decision #23). Picks the worst receipts by CER plus one
typical receipt.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ocr_agent.data import iter_receipts  # noqa: E402
from ocr_agent.metrics import char_errors, pooled_rate, word_errors  # noqa: E402
from ocr_agent.text import TextBox, filter_to_labelled, gt_lines, pred_lines, to_scoring_text  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--draw", type=int, default=0)
    args = ap.parse_args()

    summary = json.loads((args.run_dir / "summary.json").read_text(encoding="utf-8"))
    preds = {}
    for line in open(args.run_dir / "predictions.jsonl", encoding="utf-8"):
        d = json.loads(line)
        preds[d["image_id"]] = [TextBox(b["text"], tuple(b["box"]), b["score"],
                                        tuple(map(tuple, b["poly"])) if b.get("poly") else None)
                                for b in d["boxes"]]

    receipts = {r.image_id: r for r in iter_receipts(summary["split"]) if r.image_id in preds}
    results = {True: ([], []), False: ([], [])}
    per_receipt = []
    for image_id, boxes in preds.items():
        r = receipts[image_id]
        kept = filter_to_labelled(boxes, r.words)
        cer_by_mode = {}
        for deskew in (True, False):
            gt = to_scoring_text(gt_lines(r.words, deskew=deskew))
            hyp = to_scoring_text(pred_lines(kept, deskew=deskew))
            c, w = char_errors(gt, hyp), word_errors(gt, hyp)
            results[deskew][0].append(c)
            results[deskew][1].append(w)
            cer_by_mode[deskew] = c.rate
        per_receipt.append((cer_by_mode[True], cer_by_mode[False], image_id))

    print(f"{args.run_dir.name}  (filtered, pooled)")
    for deskew in (False, True):
        cs, ws = results[deskew]
        print(f"  tilt correction {'ON ' if deskew else 'OFF'}: CER {pooled_rate(cs):.4f}  WER {pooled_rate(ws):.4f}")
    fixed = sum(1 for on, off, _ in per_receipt if off - on > 0.02)
    worse = sum(1 for on, off, _ in per_receipt if on - off > 0.02)
    print(f"  receipts improved by > 2 CER points: {fixed}, made worse by > 2 points: {worse}")
    worst = sorted(per_receipt, reverse=True)[:5]
    print("  worst receipts now (image_id, CER on, CER off):",
          [(i, round(on, 3), round(off, 3)) for on, off, i in worst])

    if args.draw:
        out = args.run_dir / "viz"
        out.mkdir(exist_ok=True)
        ranked = sorted(per_receipt, reverse=True)
        picks = [i for _, _, i in ranked[: args.draw - 1]] + [ranked[len(ranked) // 2][2]]
        for image_id in picks:
            r, boxes = receipts[image_id], preds[image_id]
            kept = {id(b) for b in filter_to_labelled(boxes, r.words)}
            img = r.image()
            draw = ImageDraw.Draw(img)
            lw = max(2, img.width // 400)
            for w in r.words:
                draw.rectangle(w.box, outline=(0, 90, 255), width=lw)
            for b in boxes:
                draw.rectangle(b.box, outline=(0, 170, 0) if id(b) in kept else (230, 0, 0), width=lw)
            img.thumbnail((1000, 1000))
            path = out / f"receipt_{image_id}.png"
            img.save(path)
            print(f"  saved {path}")


if __name__ == "__main__":
    main()
