"""Load CORD v2 receipts straight from the local parquet files (decision #12).

One receipt at a time, so the 2.2 GB dataset never has to fit in RAM (the laptop has 7.4 GB).
See docs/eval_harness.md §3 for what the ground truth looks like and its quirks.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq
from PIL import Image

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "data" / "cord-v2"
SPLITS = ("train", "validation", "test")

Box = tuple[float, float, float, float]  # axis-aligned: (x_min, y_min, x_max, y_max) in pixels
Poly = tuple[tuple[float, float], ...]   # 4 corners: top-left, top-right, bottom-right, bottom-left


def quad_to_poly(quad: dict) -> Poly:
    """CORD's quad (x1,y1 = top-left, then clockwise) as 4 (x, y) corners. Keeps the tilt."""
    return tuple((float(quad[f"x{i}"]), float(quad[f"y{i}"])) for i in range(1, 5))


def poly_to_box(poly: Poly) -> Box:
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def quad_to_box(quad: dict) -> Box:
    """The upright rectangle that encloses CORD's 4 corner points."""
    return poly_to_box(quad_to_poly(quad))


@dataclass
class Word:
    """One labelled word from `valid_line`: what is written, where, on which printed line."""
    text: str
    box: Box
    row_id: int
    category: str  # e.g. "menu.nm", "total.total_price"
    poly: Poly | None = None  # the tilted outline; used to measure the photo's tilt (decision #27)


@dataclass
class Receipt:
    image_id: int
    split: str
    image_bytes: bytes
    gt_parse: dict                      # the field ground truth; `menu` is always a list here
    words: list[Word] = field(default_factory=list)

    def image(self) -> Image.Image:
        return Image.open(io.BytesIO(self.image_bytes)).convert("RGB")


def _as_list(value) -> list:
    """CORD stores a single item as a plain object and several as a list; always return a list."""
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def parse_ground_truth(gt: dict, split: str, image_bytes: bytes) -> Receipt:
    gt_parse = dict(gt["gt_parse"])
    gt_parse["menu"] = _as_list(gt_parse.get("menu"))
    words = [
        Word(text=w["text"], box=quad_to_box(w["quad"]), row_id=w["row_id"], category=line["category"],
             poly=quad_to_poly(w["quad"]))
        for line in gt.get("valid_line", [])
        for w in line["words"]
    ]
    return Receipt(image_id=gt["meta"]["image_id"], split=split, image_bytes=image_bytes,
                   gt_parse=gt_parse, words=words)


def split_files(split: str, root: Path = DEFAULT_ROOT) -> list[Path]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    files = sorted((root / "data").glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files for split {split!r} in {root / 'data'}")
    return files


def iter_receipts(split: str, root: Path = DEFAULT_ROOT, limit: int | None = None) -> Iterator[Receipt]:
    """Yield receipts of one split in file order. `limit` stops early (handy for quick checks)."""
    count = 0
    for path in split_files(split, root):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=["image", "ground_truth"]):
            for image, gt_string in zip(batch.column("image").to_pylist(),
                                        batch.column("ground_truth").to_pylist()):
                image_bytes = image["bytes"] if isinstance(image, dict) else image
                yield parse_ground_truth(json.loads(gt_string), split, image_bytes)
                count += 1
                if limit is not None and count >= limit:
                    return
