"""Reading order, line grouping and the labelled-text filter (docs/eval_harness.md §4.1, §4.5)."""
import math

import pytest

from ocr_agent.data import Word, poly_to_box
from ocr_agent.text import (TextBox, estimate_tilt, filter_to_labelled, group_lines, gt_lines,
                            pred_lines, to_scoring_text, vertical_overlap)


def test_vertical_overlap():
    assert vertical_overlap((0, 0, 1, 10), (0, 5, 1, 15)) == 0.5
    assert vertical_overlap((0, 0, 1, 10), (0, 20, 1, 30)) == 0.0
    assert vertical_overlap((0, 0, 1, 10), (0, 2, 1, 6)) == 1.0  # small box fully inside


def test_gt_lines_ignore_row_id_order():
    # row_id 900 is printed ABOVE row_id 5: order must come from y, not from the id
    words = [
        Word("TOTAL", (10, 200, 60, 220), row_id=5, category="total.total_price"),
        Word("56.100", (100, 200, 160, 220), row_id=5, category="total.total_price"),
        Word("TEA", (60, 100, 90, 120), row_id=900, category="menu.nm"),
        Word("ICE", (10, 100, 50, 120), row_id=900, category="menu.nm"),
    ]
    assert gt_lines(words) == ["ICE TEA", "TOTAL 56.100"]


def test_pred_lines_group_by_overlap_and_sort_left_to_right():
    boxes = [
        TextBox("35.000", (300, 52, 360, 70)),   # same line as NASI GORENG, slightly lower
        TextBox("NASI GORENG", (10, 50, 120, 68)),
        TextBox("ICE TEA", (10, 10, 80, 28)),
        TextBox("16.000", (300, 11, 360, 29)),
    ]
    assert pred_lines(boxes) == ["ICE TEA 16.000", "NASI GORENG 35.000"]


def test_boxes_overlapping_less_than_half_are_separate_lines():
    boxes = [TextBox("A", (0, 0, 10, 10)), TextBox("B", (20, 6, 30, 16))]  # 40 % overlap
    assert len(group_lines(boxes)) == 2


def test_filter_keeps_only_text_over_labelled_words():
    words = [Word("TOTAL", (10, 200, 60, 220), 1, "total.total_price")]
    header = TextBox("RM SEDERHANA", (10, 10, 200, 30))        # nothing labelled up there
    total = TextBox("TOTAL 56.100", (8, 198, 170, 222))        # covers the labelled word
    assert filter_to_labelled([header, total], words) == [total]


def _tilted(text, x, y, w, h, deg):
    """A word box at (x, y), rotated by `deg` around the origin, like on a tilted photo."""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    poly = tuple((px * c - py * s, px * s + py * c) for px, py in corners)
    return TextBox(text, poly_to_box(poly), poly=poly)


def test_estimate_tilt_recovers_the_angle():
    boxes = [_tilted("A", 10, 10 + 30 * i, 200, 20, -4) for i in range(5)]
    assert math.degrees(estimate_tilt([b.poly for b in boxes])) == pytest.approx(-4, abs=0.01)


def test_tilted_receipt_keeps_labels_with_their_values():
    # 4° tilt, lines 30 px apart, label at the left and price 500 px to the right: the right end of
    # each line rises ~35 px, i.e. more than one line spacing (the receipt-2 failure on validation)
    boxes = []
    for i, (label, price) in enumerate([("SUBTOTAL", "18,181"), ("TOTAL", "20,000"), ("CASH", "100,000")]):
        boxes += [_tilted(label, 10, 100 + 30 * i, 80, 20, -4), _tilted(price, 510, 100 + 30 * i, 70, 20, -4)]
    assert pred_lines(boxes, deskew=False) != ["SUBTOTAL 18,181", "TOTAL 20,000", "CASH 100,000"]
    assert pred_lines(boxes) == ["SUBTOTAL 18,181", "TOTAL 20,000", "CASH 100,000"]


def test_steep_boxes_are_ignored_for_tilt():
    flat = [_tilted("A", 10, 10, 200, 20, 0)]
    vertical = [_tilted("B", 300, 10, 200, 20, 80)]
    assert estimate_tilt([b.poly for b in flat + vertical]) == pytest.approx(0)


def test_scoring_text_joins_lines_with_single_spaces():
    assert to_scoring_text(["ICE  TEA", "TOTAL 56.100 "]) == "ICE TEA TOTAL 56.100"
