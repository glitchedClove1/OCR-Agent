"""The --set override parsing (decision #28) and the missed-word counter (decision #29)."""
import pytest

from ocr_agent.data import Word
from ocr_agent.ocr import override_label, parse_override
from ocr_agent.text import TextBox, missed_words, word_kind


def test_parse_override_converts_types():
    assert parse_override("text_det_box_thresh=0.4") == ("text_det_box_thresh", 0.4)
    assert parse_override("text_det_limit_side_len=1500") == ("text_det_limit_side_len", 1500)
    assert parse_override("use_doc_unwarping=true") == ("use_doc_unwarping", True)
    assert parse_override("text_det_limit_type=max") == ("text_det_limit_type", "max")


def test_parse_override_rejects_garbage():
    with pytest.raises(ValueError):
        parse_override("no_equals_sign")


def test_override_label_is_short_and_readable():
    assert override_label({"text_det_box_thresh": 0.4, "text_det_thresh": 0.2}) == "box_thresh-0.4_thresh-0.2"


@pytest.mark.parametrize("text, kind", [("1", "single digit"), ("12", "short number"), ("41,000", "price/number"),
                                        ("Rp 61.000", "price/number"), ("@", "single char"), ("Chicken", "word")])
def test_word_kind(text, kind):
    assert word_kind(text) == kind


def test_missed_words_finds_the_undetected_digit():
    words = [Word("Chicken", (10, 10, 80, 30), 1, "menu.nm"), Word("1", (200, 10, 210, 30), 1, "menu.cnt")]
    boxes = [TextBox("Chicken", (8, 8, 82, 32))]
    assert [w.text for w in missed_words(boxes, words)] == ["1"]
