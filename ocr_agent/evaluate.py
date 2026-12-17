"""The benchmark loop (docs/eval_harness.md Â§6â€“7).

For one split and one OCR config:
  1. load the models (timed separately), run one untimed warm-up receipt (decision #19),
  2. for every receipt: OCR it (timed), build GT and predicted text, score CER/WER
     filtered (headline, decision #16) and raw (diagnostic),
  3. write results/runs/<YYYYMMDD-HHMM>_<split>_<config>/ with summary.json, receipts.csv,
     predictions.jsonl (decision #21).
"""
from __future__ import annotations

import csv
import json
import platform
import time
from collections import Counter
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import psutil

from . import __version__
from .data import Receipt, iter_receipts
from .metrics import ErrorCounts, char_errors, mean_rate, pooled_rate, word_errors
from .ocr import OcrEngine, override_label
from .text import (MAX_TILT_DEG, MIN_LABEL_COVERAGE, MIN_LINE_OVERLAP, TextBox, filter_to_labelled,
                   gt_lines, missed_words, pred_lines, to_scoring_text, word_kind)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "runs"

CSV_COLUMNS = ["image_id", "n_boxes", "n_boxes_kept", "n_words_missed", "gt_chars",
               "cer", "wer", "cer_raw", "wer_raw", "ocr_seconds"]
WORD_KINDS = ["single digit", "short number", "price/number", "single char", "word"]


def score_receipt(receipt: Receipt, boxes: list[TextBox]) -> dict:
    """All per-receipt numbers. Kept separate from OCR so saved predictions can be re-scored."""
    gt = to_scoring_text(gt_lines(receipt.words))
    kept = filter_to_labelled(boxes, receipt.words)
    filtered = to_scoring_text(pred_lines(kept))
    raw = to_scoring_text(pred_lines(boxes))
    missed = missed_words(boxes, receipt.words)
    return {
        "image_id": receipt.image_id,
        "n_boxes": len(boxes),
        "n_boxes_kept": len(kept),
        "missed_kinds": [word_kind(w.text) for w in missed],          # decision #29
        "all_kinds": [word_kind(w.text) for w in receipt.words],
        "gt_chars": len(gt),
        "char": char_errors(gt, filtered), "word": word_errors(gt, filtered),
        "char_raw": char_errors(gt, raw), "word_raw": word_errors(gt, raw),
        "texts": {"gt": gt, "filtered": filtered, "raw": raw},
    }


def _gpu_memory_mb() -> dict:
    import paddle
    if not paddle.device.is_compiled_with_cuda():
        return {}
    return {"peak_allocated_mb": round(paddle.device.cuda.max_memory_allocated() / 2**20),
            "peak_reserved_mb": round(paddle.device.cuda.max_memory_reserved() / 2**20)}


def _summarise(rows: list[dict]) -> dict:
    def block(key_c: str, key_w: str) -> dict:
        cs: list[ErrorCounts] = [r[key_c] for r in rows]
        ws: list[ErrorCounts] = [r[key_w] for r in rows]
        return {"cer": round(pooled_rate(cs), 4), "wer": round(pooled_rate(ws), 4),        # decision #22
                "cer_mean": round(mean_rate(cs), 4), "wer_mean": round(mean_rate(ws), 4)}
    return {"filtered": block("char", "word"), "raw": block("char_raw", "word_raw")}


def _missed_summary(rows: list[dict]) -> dict:
    """Decision #29: labelled words no predicted box covers, by kind, plus extra (filtered-out) boxes."""
    missed, total = Counter(), Counter()
    for r in rows:
        missed.update(r["missed_kinds"])
        total.update(r["all_kinds"])
    return {
        "missed_words": {k: {"missed": missed[k], "total": total[k]} for k in WORD_KINDS if total[k]},
        "missed_words_total": {"missed": sum(missed.values()), "total": sum(total.values())},
        "extra_boxes": sum(r["n_boxes"] - r["n_boxes_kept"] for r in rows),
    }


def load_predictions(ocr_run: Path) -> tuple[dict, dict[int, list[TextBox]]]:
    """Saved OCR of an earlier run (decision #41): summary + {image_id: boxes}."""
    summary = json.loads((ocr_run / "summary.json").read_text(encoding="utf-8"))
    boxes = {}
    for line in open(ocr_run / "predictions.jsonl", encoding="utf-8"):
        d = json.loads(line)
        boxes[d["image_id"]] = [TextBox(b["text"], tuple(b["box"]), b["score"],
                                        tuple(map(tuple, b["poly"])) if b.get("poly") else None)
                                for b in d["boxes"]]
    return summary, boxes


def run_extraction(ocr_run: Path, model: str, limit: int | None = None, think: bool | None = None,
                   fixes: frozenset[str] = frozenset(), out_root: Path = RESULTS_DIR,
                   llm_options: dict | None = None) -> Path:
    """Version A (extract.py) on the saved OCR of `ocr_run`, scored against CORD fields (docs Â§5)."""
    import ollama
    from .extract import FIXES, MAX_RETRIES, REL_TOLERANCE, TEMPERATURE, build_prompt, extract, prompt_label
    from .fields import score_fields, summarise_fields

    ocr_summary, boxes_by_id = load_predictions(ocr_run)
    split = ocr_summary["split"]
    started = datetime.now()
    fixes = frozenset(fixes)
    build_prompt(fixes)  # fail early on unknown fixes
    name = f"{started:%Y%m%d-%H%M}_{split}_extractA_{model.replace(':', '-')}_{prompt_label(fixes)}"
    if think is not None:
        name += f"_think-{think}"
    for k, v in sorted((llm_options or {}).items()):
        name += f"_{k}-{v}"
    if limit:
        name += f"_n{limit}"
    run_dir = out_root / name
    run_dir.mkdir(parents=True, exist_ok=False)
    client = ollama.Client()

    rows, outs, ids = [], [], []
    with open(run_dir / "outputs.jsonl", "w", encoding="utf-8", newline="\n") as out_f:
        for i, receipt in enumerate(iter_receipts(split, limit=limit), start=1):
            res = extract(boxes_by_id[receipt.image_id], model, client=client, think=think, fixes=fixes,
                          llm_options=llm_options)
            s = score_fields(res.data, receipt.gt_parse)
            rows.append(s)
            outs.append(res)
            ids.append(receipt.image_id)
            out_f.write(json.dumps({"image_id": receipt.image_id,
                                    "data": res.data.model_dump() if res.data else None,
                                    "attempts": res.attempts, "check_errors": res.check_errors,
                                    "first_check_errors": res.first_check_errors,
                                    "invalid_json": res.invalid_json, "seconds": round(res.seconds, 2),
                                    "correct": s["correct"], "items": [s["items_tp"], s["items_pred"], s["items_gt"]],
                                    "transcript": res.transcript}, ensure_ascii=False) + "\n")
            if i % 10 == 0:
                print(f"  {i} receipts, last {res.seconds:.1f} s, {res.attempts} attempt(s)", flush=True)

    with open(run_dir / "receipts.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["image_id", "attempts", "passed_checks", "invalid_json", "seconds", "items_tp", "items_pred",
                "items_gt"] + [f"ok_{k}" for k in rows[0]["correct"]]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for o, r, rid in zip(outs, rows, ids):
            w.writerow({"image_id": rid, "attempts": o.attempts, "passed_checks": o.passed_checks,
                        "invalid_json": o.invalid_json, "seconds": round(o.seconds, 2), "items_tp": r["items_tp"],
                        "items_pred": r["items_pred"], "items_gt": r["items_gt"],
                        **{f"ok_{k}": v for k, v in r["correct"].items()}})

    n = len(outs)
    try:
        loaded = [m for m in client.ps().models if m.model == model]
        vram_mb = round(loaded[0].size_vram / 2**20) if loaded else None
    except Exception:  # noqa: BLE001 - memory info is nice to have, not essential
        vram_mb = None
    summary = {
        "run": run_dir.name, "kind": "extraction A", "split": split, "model": model, "think": think,
        "n_receipts": n, "started": started.isoformat(timespec="seconds"),
        "ocr_run": ocr_run.name, "ocr_config": ocr_summary["config"],
        "settings": {"max_retries": MAX_RETRIES, "rel_tolerance": REL_TOLERANCE, "temperature": TEMPERATURE,
                     "structured_output": True, "llm_options": llm_options or {}},
        "prompt_label": prompt_label(fixes), "fixes": {f: FIXES[f] for f in sorted(fixes)},
        "prompt": build_prompt(fixes),
        "versions": {"ocr_agent": __version__, "ollama-python": version("ollama")},
        "fields": summarise_fields(rows),
        "agent": {
            "passed_checks_first_try": round(sum(o.attempts == 1 and o.passed_checks for o in outs) / n, 4),
            "passed_checks_final": round(sum(o.passed_checks for o in outs) / n, 4),
            "mean_attempts": round(sum(o.attempts for o in outs) / n, 3),
            "receipts_retried": sum(o.attempts > 1 for o in outs),
            "invalid_json_answers": sum(o.invalid_json for o in outs),
            "no_valid_json": sum(o.data is None for o in outs),
        },
        "speed": {"s_per_receipt": round(sum(o.seconds for o in outs) / n, 2),
                  "s_max": round(max(o.seconds for o in outs), 2),
                  "prompt_tokens_mean": round(sum(o.prompt_tokens for o in outs) / n),
                  "output_tokens_mean": round(sum(o.output_tokens for o in outs) / n)},
        "memory": {"llm_vram_mb": vram_mb},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return run_dir


def run(split: str, config: str, limit: int | None = None, device: str = "gpu:0",
        overrides: dict | None = None, out_root: Path = RESULTS_DIR) -> Path:
    started = datetime.now()
    overrides = dict(overrides or {})
    name = f"{started:%Y%m%d-%H%M}_{split}_{config}"
    if overrides:
        name += "_" + override_label(overrides)  # decision #28: the change is visible in the name
    if limit:
        name += f"_n{limit}"                      # partial runs are visibly marked
    run_dir = out_root / name
    run_dir.mkdir(parents=True, exist_ok=False)
    proc = psutil.Process()

    t0 = time.perf_counter()
    engine = OcrEngine(config, device=device, overrides=overrides)
    model_load_s = time.perf_counter() - t0

    receipts = iter_receipts(split, limit=limit)
    first = next(receipts)
    t0 = time.perf_counter()
    engine.read(first.image())                          # warm-up, result discarded (decision #19)
    warmup_s = time.perf_counter() - t0

    rows, ocr_times = [], []
    with open(run_dir / "predictions.jsonl", "w", encoding="utf-8", newline="\n") as pred_f, \
         open(run_dir / "receipts.csv", "w", newline="", encoding="utf-8") as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for i, receipt in enumerate([first, *receipts], start=1):
            image = receipt.image()
            t0 = time.perf_counter()
            boxes = engine.read(image)
            ocr_s = time.perf_counter() - t0
            ocr_times.append(ocr_s)

            row = score_receipt(receipt, boxes)
            rows.append(row)
            pred_f.write(json.dumps({"image_id": receipt.image_id, "ocr_seconds": round(ocr_s, 4),
                                     "boxes": [{"text": b.text, "box": b.box, "poly": b.poly,
                                                "score": round(b.score, 4)} for b in boxes],
                                     "texts": row["texts"]}, ensure_ascii=False) + "\n")
            writer.writerow({"image_id": row["image_id"], "n_boxes": row["n_boxes"],
                             "n_boxes_kept": row["n_boxes_kept"],
                             "n_words_missed": len(row["missed_kinds"]), "gt_chars": row["gt_chars"],
                             "cer": round(row["char"].rate, 4), "wer": round(row["word"].rate, 4),
                             "cer_raw": round(row["char_raw"].rate, 4),
                             "wer_raw": round(row["word_raw"].rate, 4), "ocr_seconds": round(ocr_s, 3)})
            if i % 10 == 0:
                print(f"  {i} receipts, last {ocr_s:.2f} s", flush=True)

    mem = proc.memory_info()
    summary = {
        "run": run_dir.name,
        "split": split, "config": config, "n_receipts": len(rows),
        "started": started.isoformat(timespec="seconds"),
        "ocr_params": engine.params,
        "overrides": engine.overrides,
        "harness": {"line_overlap": MIN_LINE_OVERLAP, "label_coverage": MIN_LABEL_COVERAGE,
                    "deskew": True, "max_tilt_deg": MAX_TILT_DEG,
                    "headline": "filtered, pooled", "warmup": True},
        "versions": {"ocr_agent": __version__, "paddlepaddle-gpu": version("paddlepaddle-gpu"),
                     "paddleocr": version("paddleocr"), "jiwer": version("jiwer"),
                     "python": platform.python_version()},
        "ocr": _summarise(rows),
        "detection": _missed_summary(rows),
        "fields": None,  # filled in once something outputs JSON (docs Â§5)
        "speed": {"model_load_s": round(model_load_s, 2), "warmup_s": round(warmup_s, 2),
                  "ocr_s_per_receipt": round(sum(ocr_times) / len(ocr_times), 3),
                  "ocr_s_max": round(max(ocr_times), 3), "total_ocr_s": round(sum(ocr_times), 1)},
        "memory": {**_gpu_memory_mb(),
                   "peak_ram_mb": round(getattr(mem, "peak_wset", mem.rss) / 2**20)},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return run_dir
