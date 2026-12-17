"""Command line: python -m ocr_agent {extract,demo,eval,agent-eval} ...  (see README.md)"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data import SPLITS
from .ocr import CONFIGS, parse_override


def _print_utf8(text: str) -> None:
    """Print any character. On Windows, output redirected to a file or pipe uses the ANSI code page
    (cp1252), which crashed on OCR text such as '出'. Switch stdout to UTF-8 when possible."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ocr_agent")
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser("eval", help="benchmark an OCR config on a CORD split")
    ev.add_argument("--split", choices=SPLITS, default="validation")  # test only when asked
    ev.add_argument("--config", choices=sorted(CONFIGS), required=True)
    ev.add_argument("--limit", type=int, default=None, help="only the first N receipts (quick checks)")
    ev.add_argument("--device", default="gpu:0", help="gpu:0 or cpu")
    ev.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="override one PaddleOCR setting, e.g. --set text_det_box_thresh=0.4 (repeatable)")

    ag = sub.add_parser("agent-eval", help="benchmark extraction (version A) on the saved OCR of an earlier run")
    ag.add_argument("--ocr-run", type=Path, required=True, help="folder of an OCR run, e.g. results/runs/<...>")
    ag.add_argument("--model", required=True, help="Ollama model, e.g. llama3.2:3b")
    ag.add_argument("--limit", type=int, default=None)
    ag.add_argument("--think", choices=["true", "false"], default=None,
                    help="qwen3 only: let the model reason before answering (default: model's own default)")
    ag.add_argument("--fixes", default="", help="prompt v1 fixes to apply, e.g. F1,F2")
    ag.add_argument("--opt", dest="llm_options", action="append", default=[], metavar="KEY=VALUE",
                    help="Ollama model option, e.g. --opt num_gpu=99 --opt num_ctx=4096 (repeatable)")

    ex = sub.add_parser("extract", help="read receipt photos and print their data as JSON (production settings)")
    ex.add_argument("images", nargs="+", type=Path, help="receipt photos (jpg/png)")
    ex.add_argument("--out", type=Path, help="also save the JSON to this file")
    ex.add_argument("--ocr-device", default="gpu:0", help="gpu:0 (default, 1 s/photo) or cpu (5-12 s/photo, use if the GPU is busy)")
    ex.add_argument("--model", default=None, help="override the Ollama model (default: production model)")

    dm = sub.add_parser("demo", help="local web page: drop a photo, see the JSON and the checks")
    dm.add_argument("--ocr-device", default="gpu:0")
    dm.add_argument("--port", type=int, default=7860)
    dm.add_argument("--static", type=Path, metavar="DIR",
                    help="instead of a web server: read the sample receipts and write a static page to DIR")
    dm.add_argument("--commit", default="", help=argparse.SUPPRESS)

    args = parser.parse_args()
    if args.command == "demo":
        if args.static:
            from .demo import EXAMPLES_DIR
            from .site import build_site
            device = "cpu" if args.ocr_device == "gpu:0" else args.ocr_device
            print(f"wrote {build_site(args.static, EXAMPLES_DIR, device, args.commit)}")
            return
        from .demo import main as demo_main
        demo_main(args.ocr_device, args.port)
        return
    if args.command == "extract":
        missing = [str(p) for p in args.images if not p.is_file()]
        if missing:
            parser.error(f"file(s) not found: {', '.join(missing)}")
        from .pipeline import extract_images
        results = extract_images(args.images, ocr_device=args.ocr_device, model=args.model)
        text = json.dumps(results if len(results) > 1 else results[0], indent=2, ensure_ascii=False)
        if args.out:                       # save first: printing can't lose the results
            args.out.write_text(text, encoding="utf-8")
        _print_utf8(text)
        return
    if args.command == "agent-eval":
        from .evaluate import run_extraction
        think = None if args.think is None else args.think == "true"
        fixes = frozenset(f.strip().upper() for f in args.fixes.split(",") if f.strip())
        try:
            llm_options = dict(parse_override(o) for o in args.llm_options)
        except ValueError as e:
            parser.error(str(e))
        run_dir = run_extraction(args.ocr_run, args.model, limit=args.limit, think=think, fixes=fixes,
                                 llm_options=llm_options)
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        print(f"\nSaved {run_dir}")
        print(json.dumps({k: summary[k] for k in ("n_receipts", "fields", "agent", "speed", "memory")}, indent=2))
        return
    if args.command == "eval":
        try:
            overrides = dict(parse_override(o) for o in args.overrides)
        except ValueError as e:
            parser.error(str(e))
        from .evaluate import run  # heavy imports only when needed
        run_dir = run(args.split, args.config, limit=args.limit, device=args.device, overrides=overrides)
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        print(f"\nSaved {run_dir}")
        print(json.dumps({k: summary[k] for k in ("n_receipts", "overrides", "ocr", "detection",
                                                    "speed", "memory")}, indent=2))


if __name__ == "__main__":
    main()
