"""Loader checks against the real CORD files (skipped if the dataset isn't downloaded)."""
import pytest

from ocr_agent.data import DEFAULT_ROOT, iter_receipts, quad_to_box
from ocr_agent.text import gt_lines

pytestmark = pytest.mark.skipif(not (DEFAULT_ROOT / "data").exists(), reason="CORD v2 not downloaded")


def test_quad_to_box_encloses_tilted_quad():
    quad = {"x1": 10, "y1": 12, "x2": 50, "y2": 10, "x3": 52, "y3": 30, "x4": 11, "y4": 32}
    assert quad_to_box(quad) == (10, 10, 52, 32)


def test_test_split_has_100_receipts_with_list_menus():
    receipts = list(iter_receipts("test"))
    assert len(receipts) == 100
    assert all(isinstance(r.gt_parse["menu"], list) and r.gt_parse["menu"] for r in receipts)
    assert all(r.words for r in receipts)


def test_receipt_13_matches_the_doc_example():
    r = next(r for r in iter_receipts("test") if r.image_id == 13)
    assert r.gt_parse["menu"][0]["nm"] == "BASO KUAH"
    assert r.gt_parse["total"]["total_price"] == "51.300"
    assert gt_lines(r.words)[0].startswith("BASO KUAH")
    assert r.image().size == (864, 1296)
