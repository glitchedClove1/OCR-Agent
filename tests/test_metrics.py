"""Checks that the scoring code computes what docs/eval_harness.md says it does.
Run from the project folder:  .\\.venv\\Scripts\\python.exe -m pytest
"""
import math

import pytest

from ocr_agent.metrics import ErrorCounts, cer, char_errors, mean_rate, pooled_rate, wer, word_errors

# The worked example from docs/eval_harness.md §4.1–4.3
GT = "ICE TEA 2 16.000\nNASI GORENG 1 35.000\nTOTAL 56.100"
PRED = "ICE TEA 2 16.000\nNASI G0RENG 1 35.000\nTOTAL 56,100"


def test_doc_example_cer():
    c = char_errors(GT, PRED)
    assert (c.substitutions, c.deletions, c.insertions) == (2, 0, 0)  # O→0, .→,
    assert c.ref_len == len("ICE TEA 2 16.000 NASI GORENG 1 35.000 TOTAL 56.100")
    assert cer(GT, PRED) == pytest.approx(2 / c.ref_len)


def test_doc_example_wer():
    c = word_errors(GT, PRED)
    assert c.ref_len == 10
    assert c.substitutions == 2
    assert wer(GT, PRED) == pytest.approx(0.2)


def test_perfect_reading_is_zero():
    assert cer(GT, GT) == 0 and wer(GT, GT) == 0


def test_line_breaks_and_extra_spaces_are_not_errors():
    # decision #18: whitespace only normalisation
    assert cer("TOTAL 56.100\nCASH 60.000", "TOTAL   56.100 CASH 60.000 ") == 0


def test_case_and_punctuation_still_count():
    assert cer("TOTAL", "Total") > 0
    assert cer("56.100", "56,100") > 0


def test_insertions_can_push_cer_above_one():
    # §4.2: inventing lots of text gives CER > 100 %
    assert cer("AB", "AB CD EF GH") > 1


def test_empty_cases():
    assert char_errors("", "") == ErrorCounts(0, 0, 0, 0)
    assert char_errors("ABC", "").deletions == 3 and cer("ABC", "") == 1.0
    assert math.isinf(cer("", "X"))


def test_pooled_vs_mean():
    short = ErrorCounts(1, 0, 0, 10)    # 10 %
    long = ErrorCounts(1, 0, 0, 90)     # ~1.1 %
    assert pooled_rate([short, long]) == pytest.approx(2 / 100)
    assert mean_rate([short, long]) == pytest.approx((0.1 + 1 / 90) / 2)
