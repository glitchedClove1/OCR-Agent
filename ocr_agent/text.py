"""Turn boxes of text into one reading-order string (docs/eval_harness.md §4).

Ground truth and prediction go through the same steps so they can be compared fairly:
  - measure the photo's tilt and rotate positions level (decision #27),
  - group into printed lines (GT: by row_id; prediction: by vertical overlap, decision #17),
  - order lines top to bottom and words left to right,
  - normalise whitespace only (decision #18).
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from statistics import mean
from typing import Sequence

from .data import Box, Poly, Word, poly_to_box

MIN_LINE_OVERLAP = 0.5     # decision #17: same line if vertical overlap >= 50% of the shorter height
MIN_LABEL_COVERAGE = 0.5   # decisions #16/#23: a predicted box "overlaps a labelled word" if it
                           # covers at least 50% of that word's box area (see §4.5)
MAX_TILT_DEG = 30.0        # decision #27: edges steeper than this are ignored when measuring tilt
                           # (stray vertical text, noise); the photo itself is assumed < 30° off level


@dataclass
class TextBox:
    """One piece of OCR output: the text, where it was read, and the model's confidence."""
    text: str
    box: Box                   # upright rectangle around it
    score: float = 1.0
    poly: Poly | None = None   # the tilted outline PaddleOCR found (4 corners, from top-left, clockwise)


# ---------- geometry ----------

def _height(b: Box) -> float:
    return max(b[3] - b[1], 1e-6)


def _y_center(b: Box) -> float:
    return (b[1] + b[3]) / 2


def vertical_overlap(a: Box, b: Box) -> float:
    """Shared vertical extent of two boxes, as a fraction of the shorter box's height (0..1)."""
    shared = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, shared) / min(_height(a), _height(b))


def intersection_area(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def _box_poly(b: Box) -> Poly:
    return ((b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3]))


# ---------- tilt correction (decision #27) ----------

def estimate_tilt(polys: Sequence[Poly]) -> float:
    """The photo's tilt in radians, from the top edges of the text outlines.
    Each outline's top edge (top-left → top-right corner) gives one angle; the answer is the median
    angle weighted by edge length, because long lines of text show the tilt more reliably than short
    ones. Positive = text slopes downward to the right (in image coordinates, y grows downward)."""
    samples = []
    for p in polys:
        (x0, y0), (x1, y1) = p[0], p[1]
        length = math.hypot(x1 - x0, y1 - y0)
        angle = math.atan2(y1 - y0, x1 - x0)
        if length > 0 and abs(math.degrees(angle)) <= MAX_TILT_DEG:
            samples.append((angle, length))
    if not samples:
        return 0.0
    samples.sort()
    half, acc = sum(w for _, w in samples) / 2, 0.0
    for angle, w in samples:
        acc += w
        if acc >= half:
            return angle
    return samples[-1][0]


def level_box(poly: Poly, tilt: float) -> Box:
    """Rotate an outline by -tilt (around the image origin) and return the upright box around it.
    Only relative positions matter for grouping, so the rotation centre doesn't."""
    c, s = math.cos(-tilt), math.sin(-tilt)
    return poly_to_box(tuple((x * c - y * s, x * s + y * c) for x, y in poly))


# ---------- normalisation ----------

def normalize_whitespace(text: str) -> str:
    """Decision #18: every run of whitespace (spaces, tabs, line breaks) becomes one space; trim ends.
    Case and punctuation are kept, because '56.100' vs '56,100' is a real error on a receipt."""
    return " ".join(text.split())


# ---------- reading order ----------

def gt_lines(words: Sequence[Word], deskew: bool = True) -> list[str]:
    """Ground truth: words sharing a row_id form a line. row_id values carry no order, so lines are
    sorted by their average vertical centre, and words inside a line by their left edge, both measured
    after levelling the photo."""
    polys = [w.poly or _box_poly(w.box) for w in words]
    tilt = estimate_tilt(polys) if deskew else 0.0
    level = {id(w): level_box(p, tilt) for w, p in zip(words, polys)}
    rows: dict[int, list[Word]] = defaultdict(list)
    for w in words:
        rows[w.row_id].append(w)
    ordered = sorted(rows.values(), key=lambda ws: mean(_y_center(level[id(w)]) for w in ws))
    return [" ".join(w.text for w in sorted(ws, key=lambda w: level[id(w)][0])) for ws in ordered]


def group_lines(boxes: Sequence[TextBox], min_overlap: float = MIN_LINE_OVERLAP,
                deskew: bool = True) -> list[list[TextBox]]:
    """Prediction: level the photo, then walk boxes from top to bottom; a box joins the current line
    if it overlaps the line's average extent vertically by >= min_overlap, otherwise it starts a new
    line. Words inside a line are sorted left to right."""
    polys = [t.poly or _box_poly(t.box) for t in boxes]
    tilt = estimate_tilt(polys) if deskew else 0.0
    items = sorted(((level_box(p, tilt), t) for p, t in zip(polys, boxes)), key=lambda it: _y_center(it[0]))
    lines: list[list[tuple[Box, TextBox]]] = []
    for lb, tb in items:
        if lines:
            cur = lines[-1]
            line_box = (0.0, mean(b[1] for b, _ in cur), 0.0, mean(b[3] for b, _ in cur))
            if vertical_overlap(lb, line_box) >= min_overlap:
                cur.append((lb, tb))
                continue
        lines.append([(lb, tb)])
    return [[tb for _, tb in sorted(line, key=lambda it: it[0][0])] for line in lines]


def pred_lines(boxes: Sequence[TextBox], min_overlap: float = MIN_LINE_OVERLAP,
               deskew: bool = True) -> list[str]:
    return [" ".join(t.text for t in line) for line in group_lines(boxes, min_overlap, deskew)]


def to_scoring_text(lines: Sequence[str]) -> str:
    """The single string CER/WER is computed on."""
    return normalize_whitespace("\n".join(lines))


# ---------- missed labelled words (decision #29) ----------

def word_kind(text: str) -> str:
    """Rough kind of a labelled word, to see *what* detection misses."""
    if re.fullmatch(r"\d", text):
        return "single digit"
    if re.fullmatch(r"[\d.,x]{2,3}", text):
        return "short number"
    if re.fullmatch(r"[\d.,\-Rp ]+", text):
        return "price/number"
    if len(text) == 1:
        return "single char"
    return "word"


def _covers(box: Box, word_box: Box, min_coverage: float) -> bool:
    word_area = max((word_box[2] - word_box[0]) * (word_box[3] - word_box[1]), 1e-6)
    return intersection_area(box, word_box) / word_area >= min_coverage


def missed_words(boxes: Sequence[TextBox], words: Sequence[Word],
                 min_coverage: float = MIN_LABEL_COVERAGE) -> list[Word]:
    """Labelled words that no predicted box covers: detection never found them."""
    return [w for w in words if not any(_covers(tb.box, w.box, min_coverage) for tb in boxes)]


# ---------- the decision #16 filter ----------

def filter_to_labelled(boxes: Sequence[TextBox], words: Sequence[Word],
                       min_coverage: float = MIN_LABEL_COVERAGE) -> list[TextBox]:
    """Keep only predicted boxes that cover at least `min_coverage` of some labelled word's box.
    Drops text CORD never labelled (header, date, 'THANK YOU'...), so the headline CER measures
    reading quality rather than how much unlabelled text a receipt has."""
    return [tb for tb in boxes if any(_covers(tb.box, w.box, min_coverage) for w in words)]
