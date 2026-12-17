"""End-to-end run: live OCR + extraction (version A, or agent B with --agent), scored against CORD.

Formerly scripts/final_test_run.py. Decision #41 used it on the TEST split (#63); it defaults to validation,
so the test split is only used when asked for explicitly with --split test. Test numbers must never be used
to tune anything.

    python scripts/endtoend_run.py [--split validation|train|test] [--ocr-device gpu:0|cpu] [--limit N]
                                   [--ids 29,58,...] [--add-fix P2] [--drop-fix P1] [--agent] [--tag name]

Starts from the production settings (ocr_agent/pipeline.py PRODUCTION), and writes
results/runs/<stamp>_<split>_endtoend[_agentB]_<prompt label>_ocr-<device>[_<tag>]/ (summary.json, outputs.jsonl).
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
from ocr_agent.agent import run_agent  # noqa: E402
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
    ap.add_argument("--ocr-device", default="gpu:0")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--ids", help="comma-separated image ids: only these receipts")
    ap.add_argument("--add-fix", action="append", default=[])
    ap.add_argument("--drop-fix", action="append", default=[])
    ap.add_argument("--tag", default="", help="extra text for the run folder name")
    ap.add_argument("--agent", action="store_true", help="version B: tool-calling agent (ocr_agent/agent.py)")
    args = ap.parse_args()
    fixes = (set(PRODUCTION["fixes"]) | set(args.add_fix)) - set(args.drop_fix)
    ids = {int(x) for x in args.ids.split(",")} if args.ids else None

    started = datetime.now()
    run_dir = Path("results/runs") / f"{started:%Y%m%d-%H%M}_{args.split}_endtoend{"_agentB" if args.agent else ""}_{prompt_label(fixes)}_ocr-{args.ocr_device.replace(':', '')}"
    if args.tag:
        run_dir = run_dir.with_name(run_dir.name + "_" + args.tag)
    if args.limit:
        run_dir = run_dir.with_name(run_dir.name + f"_n{args.limit}")
    run_dir.mkdir(parents=True)
    engine = OcrEngine(PRODUCTION["ocr_config"], device=args.ocr_device)
    rows, ocr_s, llm_s, peak = [], [], [], 0
    passed, first_ok, used, tool_counts = [], [], [], {}
    with open(run_dir / "outputs.jsonl", "w", encoding="utf-8", newline="\n") as f:
        receipts = (r for r in iter_receipts(args.split) if ids is None or r.image_id in ids)
        for i, r in enumerate(receipts, start=1):
            if args.limit and i > args.limit:
                break
            t0 = time.perf_counter()
            image = r.image()
            boxes = engine.read(image)
            ocr_s.append(time.perf_counter() - t0)
            if args.agent:
                res = run_agent(image, boxes, engine, PRODUCTION["model"], think=PRODUCTION["think"],
                                fixes=frozenset(fixes), llm_options=PRODUCTION["llm_options"])
            else:
                res = extract(boxes, PRODUCTION["model"], think=PRODUCTION["think"], fixes=frozenset(fixes),
                              llm_options=PRODUCTION["llm_options"])
            llm_s.append(res.seconds)
            passed.append(res.passed_checks)
            first_ok.append(res.data is not None and not res.first_check_errors)
            used.append(bool(getattr(res, "used_agent", False)))
            for c in getattr(res, "tool_calls", []) or []:
                tool_counts[c["name"]] = tool_counts.get(c["name"], 0) + 1
            s = score_fields(res.data, r.gt_parse)
            rows.append(s)
            peak = max(peak, gpu_used_mb() or 0)
            f.write(json.dumps({"image_id": r.image_id, "data": res.data.model_dump() if res.data else None,
                                "ocr_text": ocr_text(boxes), "attempts": res.attempts,
                                "passed_checks": res.passed_checks, "snap_changes": res.snap_changes, "call_prompt_tokens": res.call_prompt_tokens, "first_check_errors": res.first_check_errors,
                                "tool_calls": getattr(res, "tool_calls", None), "used_agent": getattr(res, "used_agent", None), "ocr_seconds": round(ocr_s[-1], 2),
                                "llm_seconds": round(res.seconds, 2), "correct": s["correct"],
                                "items": [s["items_tp"], s["items_pred"], s["items_gt"]]},
                               ensure_ascii=False) + "\n")
            if i % 10 == 0:
                print(f"  {i} receipts", flush=True)
    n = len(rows)
    summary = {
        "run": run_dir.name, "kind": "end-to-end", "split": args.split, "n_receipts": n,
        "started": started.isoformat(timespec="seconds"),
        "production": {**PRODUCTION, "fixes": prompt_label(fixes)}, "ocr_device": args.ocr_device,
        "ids": sorted(ids) if ids else None, "agent": "B (tools)" if args.agent else "A",
        "fields": summarise_fields(rows),
        "speed": {"ocr_s_per_receipt": round(sum(ocr_s) / n, 2), "llm_s_per_receipt": round(sum(llm_s) / n, 2),
                  "total_s_per_receipt": round((sum(ocr_s) + sum(llm_s)) / n, 2),
                  "llm_s_max": round(max(llm_s), 2)},
        "memory": {"gpu_peak_mb_whole_card": peak},
        "checks_passed": round(sum(passed) / n, 4),
        "checks_passed_first_try": round(sum(first_ok) / n, 4),
        "agent_used_on": sum(used), "tool_calls": tool_counts,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str),
                                          encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n_receipts", "fields", "speed", "memory")}, indent=2))
    print(f"Saved {run_dir}")


if __name__ == "__main__":
    main()
