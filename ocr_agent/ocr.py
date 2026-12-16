"""PaddleOCR wrapper with named configurations (decisions #8, #24, #26, #28).

A "config" is a set of PaddleOCR settings. The benchmark runs the same receipts through each config
and compares the scores. Everything not listed here stays at PaddleOCR 3.8's default value; the
exact settings used are written into every run's summary.json. Single settings can be overridden
per run from the command line with `--set key=value`.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from .text import TextBox

# The optional pre-processing steps, all OFF for the baseline (decision #24):
#   doc orientation = turn the whole photo upright, unwarping = flatten curled paper,
#   textline orientation = fix individual upside-down text lines.
EXTRAS_OFF = {
    "use_doc_orientation_classify": False,
    "use_doc_unwarping": False,
    "use_textline_orientation": False,
}

# Detection looks for text on a shrunk copy of the photo whose longest side is at most 2000 px
# (decision #26: the server model ran out of the 4 GB GPU memory on 4000 px photos). Recognition
# still reads its cut-outs from the full-resolution photo.
DETECTION_SIZE = {"text_det_limit_type": "max", "text_det_limit_side_len": 2000}

# Detection thresholds chosen by the missed-digit experiment (decisions #30-#32, validation split,
# results/digit_experiment.csv). PaddleOCR defaults were text_det_thresh 0.3, text_det_box_thresh 0.6.
#   thresh     = per-pixel "is this text?" score needed to join a blob
#   box_thresh = average score a blob needs to become a box (lower keeps small digits like "1")

CONFIGS: dict[str, dict] = {
    # bigger, more accurate, slower (download: det 84.2 MB + rec 80.9 MB)
    "server": {"text_detection_model_name": "PP-OCRv5_server_det",
               "text_recognition_model_name": "PP-OCRv5_server_rec", **EXTRAS_OFF, **DETECTION_SIZE,
               "text_det_thresh": 0.2, "text_det_box_thresh": 0.4},   # val CER 5.07 -> 4.89 %
    # small, fast; the project's chosen config (decision #33) (download: det 4.7 MB + rec 16.1 MB)
    "mobile": {"text_detection_model_name": "PP-OCRv5_mobile_det",
               "text_recognition_model_name": "PP-OCRv5_mobile_rec", **EXTRAS_OFF, **DETECTION_SIZE,
               "text_det_box_thresh": 0.4},                            # val CER 5.11 -> 4.86 %
}


class OcrEngine:
    """Loads one configuration once, then reads any number of images with it."""

    def __init__(self, config: str, device: str = "gpu:0", overrides: dict | None = None):
        if config not in CONFIGS:
            raise ValueError(f"unknown config {config!r}; choose from {sorted(CONFIGS)}")
        from paddleocr import PaddleOCR  # imported here: slow import, only needed when OCR runs

        self.config = config
        self.overrides = dict(overrides or {})          # from `--set key=value` (decision #28)
        self.params = {**CONFIGS[config], **self.overrides}
        extra = {}
        if device.startswith("cpu"):
            # Paddle 3.4's oneDNN CPU path crashes on these models ("ConvertPirAttribute2RuntimeAttribute
            # not support"), so CPU runs use the plain CPU kernels (decision #62).
            extra["enable_mkldnn"] = False
        self._ocr = PaddleOCR(device=device, **extra, **self.params)

    def read(self, image: Image.Image) -> list[TextBox]:
        """One image in, a list of (text, box, confidence, tilted outline) out."""
        bgr = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])  # Paddle expects BGR
        result = self._ocr.predict(bgr)[0]
        texts, scores = result["rec_texts"], result["rec_scores"]
        boxes = np.asarray(result["rec_boxes"]).reshape(-1, 4)    # rows of x_min, y_min, x_max, y_max
        polys = np.asarray(result["rec_polys"]).reshape(-1, 4, 2)  # 4 corners each, for tilt (#27)
        return [TextBox(text=str(t), box=tuple(float(v) for v in b), score=float(s),
                        poly=tuple((float(x), float(y)) for x, y in p))
                for t, b, s, p in zip(texts, boxes, scores, polys)]


def parse_override(text: str) -> tuple[str, object]:
    """'text_det_box_thresh=0.4' -> ('text_det_box_thresh', 0.4). Numbers and true/false are converted."""
    key, sep, raw = text.partition("=")
    if not sep or not key.strip():
        raise ValueError(f"expected key=value, got {text!r}")
    raw = raw.strip()
    if raw.lower() in ("true", "false"):
        return key.strip(), raw.lower() == "true"
    for cast in (int, float):
        try:
            return key.strip(), cast(raw)
        except ValueError:
            pass
    return key.strip(), raw


def override_label(overrides: dict) -> str:
    """Short folder-name suffix, e.g. {'text_det_box_thresh': 0.4} -> 'box_thresh-0.4'."""
    return "_".join(f"{k.removeprefix('text_det_').removeprefix('text_rec_')}-{v}"
                    for k, v in overrides.items())
