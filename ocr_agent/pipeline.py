"""Production pipeline: receipt photo -> OCR -> LLM extraction with checks -> JSON (decision #59).

    python -m ocr_agent extract photo1.jpg photo2.png [--out results.json] [--ocr-device cpu]

Uses the project's chosen settings (PRODUCTION below). OCR runs on the GPU by default next to the LLM
(decision #62: tested on 100 receipts, peak 3.9 of 4 GB). If another program uses the GPU, pass
--ocr-device cpu (slower: 5-12 s per photo).
"""
from __future__ import annotations

import time
from pathlib import Path

from PIL import Image, ImageOps

# The configuration that met every validation target (decisions #33, #57, #58, #61, see CLAUDE.md).
PRODUCTION = {
    "ocr_config": "mobile",
    "model": "qwen3:4b",
    "think": False,
    "fixes": frozenset({"EX", "F2", "F6", "F8", "F9", "P1", "P2"}),   # prompt v1 + examples + label/item fixes + P1 decimals (#64) + P2 signs (#69)
    "llm_options": {"num_gpu": 99},     # all layers on the GPU: 2.7x faster than Ollama's default split
}


def load_image(path: Path) -> Image.Image:
    """Open a photo and apply its EXIF rotation (phones store portrait photos sideways + a rotate flag)."""
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


class Pipeline:
    """OCR engine loaded once, then any number of photos -> result dicts (used by the CLI and the demo)."""

    def __init__(self, ocr_device: str = "gpu:0", model: str | None = None, llm_options: dict | None = None):
        from .ocr import OcrEngine
        self.model = model or PRODUCTION["model"]
        self.llm_options = PRODUCTION["llm_options"] if llm_options is None else llm_options
        self.engine = OcrEngine(PRODUCTION["ocr_config"], device=ocr_device)

    def read(self, image: Image.Image) -> dict:
        """One photo (already EXIF-rotated) -> OCR text, receipt JSON, checks. Raises on failure."""
        from .extract import extract, ocr_text
        out: dict = {}
        t0 = time.perf_counter()
        boxes = self.engine.read(image)
        out["ocr_seconds"] = round(time.perf_counter() - t0, 2)
        out["ocr_text"] = ocr_text(boxes)
        res = extract(boxes, self.model, think=PRODUCTION["think"], fixes=PRODUCTION["fixes"],
                      llm_options=self.llm_options)
        out.update({
            "receipt": res.data.model_dump() if res.data else None,
            "checks_passed": res.passed_checks,      # False = the amounts don't add up: review by hand
            "check_errors": res.check_errors,
            "attempts": res.attempts,
            "llm_seconds": round(res.seconds, 2),
        })
        if res.snap_changes:
            out["amount_corrections"] = res.snap_changes
        from .postprocess import unverified_amounts
        unverified = unverified_amounts(res.data, out["ocr_text"])
        if unverified:
            out["not_found_on_receipt"] = unverified     # plan I2: check these amounts by hand
        return out


def extract_images(paths: list[Path], ocr_device: str = "gpu:0", model: str | None = None,
                   llm_options: dict | None = None) -> list[dict]:
    """Run the full pipeline on each image; returns one result dict per image (never raises per image)."""
    pipe = Pipeline(ocr_device, model, llm_options)
    results = []
    for path in paths:
        out: dict = {"file": str(path)}
        try:
            out.update(pipe.read(load_image(path)))
        except Exception as e:  # noqa: BLE001 - one bad file must not stop the batch
            out["error"] = f"{type(e).__name__}: {e}"
        results.append(out)
    return results
