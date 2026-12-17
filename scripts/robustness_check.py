"""Plan H4/H5: feed the production pipeline awkward photos and report crashes, invented receipts and GPU memory.

    python scripts/robustness_check.py [--out-dir <folder for the generated images>]

Cases are generated from the sample receipts in examples/ (CORD, CC BY 4.0) plus synthetic images, so no
private photos are needed. Needs Ollama running. Prints one line per case and saves results/robustness.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ocr_agent.pipeline import Pipeline, load_image  # noqa: E402


def gpu_used_mb() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def make_cases(d: Path) -> dict[str, Path]:
    rec = Image.open(ROOT / "examples" / "cord_val_000_simple.jpg").convert("RGB")
    rec2 = Image.open(ROOT / "examples" / "cord_val_085_tax.jpg").convert("RGB")
    cases = {}

    def save(name, im, fmt="JPEG", **kw):
        p = d / f"{name}.{'png' if fmt == 'PNG' else 'jpg'}"
        im.save(p, fmt, **kw)
        cases[name] = p

    save("blank_white", Image.new("RGB", (900, 1400), "white"))
    save("random_noise", Image.effect_noise((900, 1400), 80).convert("RGB"))
    words = Image.new("RGB", (900, 400), "white")
    ImageDraw.Draw(words).text((40, 150), "HELLO THIS IS NOT A RECEIPT", fill="black")
    save("text_no_numbers", words.resize((1800, 800)))
    save("huge_4000x6000", rec.resize((4000, 6000)))
    rgba = rec.convert("RGBA")
    rgba.putalpha(200)
    save("transparent_png", rgba, fmt="PNG")
    exif = Image.Exif()
    exif[0x0112] = 6                                  # "rotate 90° clockwise to display"
    save("exif_rotated", rec.rotate(90, expand=True), exif=exif.tobytes())
    two = Image.new("RGB", (rec.width + rec2.width, max(rec.height, rec2.height)), "white")
    two.paste(rec, (0, 0))
    two.paste(rec2, (rec.width, 0))
    save("two_receipts", two)
    return cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    d = args.out_dir or Path(tempfile.mkdtemp(prefix="ocr_agent_robustness_"))
    d.mkdir(parents=True, exist_ok=True)
    cases = make_cases(d)
    pipe = Pipeline()
    report = {}
    for name, path in cases.items():
        t0 = time.perf_counter()
        try:
            out = pipe.read(load_image(path))
            r = out["receipt"]
            summary = {"ok": True, "receipt": r is not None, "total": r and r.get("total"),
                       "n_items": r and len(r.get("items", [])), "checks_passed": out["checks_passed"],
                       "errors": out["check_errors"][:2], "not_found_on_receipt": out.get("not_found_on_receipt"),
                       "ocr_lines": len(out["ocr_text"].splitlines())}
        except Exception as e:  # noqa: BLE001
            summary = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
        summary["seconds"] = round(time.perf_counter() - t0, 1)
        summary["gpu_mb_after"] = gpu_used_mb()
        report[name] = summary
        print(f"{name:18s} {json.dumps(summary, ensure_ascii=False)}", flush=True)
    (ROOT / "results" / "robustness.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                     encoding="utf-8", newline="\n")
    print(f"images in {d}; saved results/robustness.json")


if __name__ == "__main__":
    main()
