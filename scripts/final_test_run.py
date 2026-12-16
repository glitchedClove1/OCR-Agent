"""Decision #41: the one end-to-end run on the TEST split (live OCR + extraction, production settings).

    python scripts/final_test_run.py [--ocr-device cpu|gpu:0] [--limit N]

Uses exactly what `python -m ocr_agent extract` uses (ocr_agent/pipeline.py PRODUCTION), scores the fields
against CORD, and writes results/runs/<stamp>_test_endtoend_<device>/ (summary.json, outputs.jsonl).
Run it once, with the final settings: test numbers must not be used to tune anything.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ocr_agent.data import iter_receipts  # noqa: E402
from ocr_agent.extract import extract, ocr_text, prompt_label  # noqa: E402
from ocr_agent.fields import score_fields, summarise_fields  # noqa: E402
from ocr_agent.ocr import OcrEngine  # noqa: E402
from ocr_agent.pipeline import PRODUCTION  # noqa: E402


def gpu_used_mb() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr-device", default="cpu")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    started = datetime.now()
    run_dir = Path("results/runs") / f"{started:%Y%m%d-%H%M}_{args.split}_endtoend_ocr-{args.ocr_device.replace(':', '')}"
    if args.limit:
        run_dir = run_dir.with_name(run_dir.name + f"_n{args.limit}")
    run_dir.mkdir(parents=True)
    engine = OcrEngine(PRODUCTION["ocr_config"], device=args.ocr_device)
    rows, ocr_s, llm_s, peak = [], [], [], 0
    with open(run_dir / "outputs.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(iter_receipts(args.split, limit=args.limit), start=1):
            t0 = time.perf_counter()
            boxes = engine.read(r.image())
            ocr_s.append(time.perf_counter() - t0)
            res = extract(boxes, PRODUCTION["model"], think=PRODUCTION["think"], fixes=PRODUCTION["fixes"],
                          llm_options=PRODUCTION["llm_options"])
            llm_s.append(res.seconds)
            s = score_fields(res.data, r.gt_parse)
            rows.append(s)
            peak = max(peak, gpu_used_mb() or 0)
            f.write(json.dumps({"image_id": r.image_id, "data": res.data.model_dump() if res.data else None,
                                "ocr_text": ocr_text(boxes), "attempts": res.attempts,
                                "passed_checks": res.passed_checks, "ocr_seconds": round(ocr_s[-1], 2),
                                "llm_seconds": round(res.seconds, 2), "correct": s["correct"],
                                "items": [s["items_tp"], s["items_pred"], s["items_gt"]]},
                               ensure_ascii=False) + "\n")
            if i % 10 == 0:
                print(f"  {i} receipts", flush=True)
    n = len(rows)
    summary = {
        "run": run_dir.name, "kind": "end-to-end (decision #41)", "split": args.split, "n_receipts": n,
        "started": started.isoformat(timespec="seconds"),
        "production": {**PRODUCTION, "fixes": prompt_label(PRODUCTION["fixes"])}, "ocr_device": args.ocr_device,
        "fields": summarise_fields(rows),
        "speed": {"ocr_s_per_receipt": round(sum(ocr_s) / n, 2), "llm_s_per_receipt": round(sum(llm_s) / n, 2),
                  "total_s_per_receipt": round((sum(ocr_s) + sum(llm_s)) / n, 2),
                  "llm_s_max": round(max(llm_s), 2)},
        "memory": {"gpu_peak_mb_whole_card": peak},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str),
                                          encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n_receipts", "fields", "speed", "memory")}, indent=2))
    print(f"Saved {run_dir}")


if __name__ == "__main__":
    main()
