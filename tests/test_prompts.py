"""Prompt assembly for decision #53: v1 + fixes, one at a time."""
import json
import re

import pytest

from ocr_agent.extract import EXAMPLES, PROMPT_V1, build_prompt, check_receipt, example_messages, prompt_label
from ocr_agent.schema import AMOUNT_FIELDS, ReceiptData


def test_no_fixes_is_exactly_v1():
    p = build_prompt()
    assert "{" not in p                       # all placeholders removed
    assert "EGG TART" in p
    p_v1 = PROMPT_V1
    for key in ("F2", "F3", "F4", "F6", "F7", "F8", "F9"):
        p_v1 = p_v1.replace("{" + key + "}", "")
    assert p == p_v1


def test_f1_removes_the_example():
    assert "EGG TART" not in build_prompt({"F1"})
    assert "never part of a price." in build_prompt({"F1"})


@pytest.mark.parametrize("fix, phrase", [("F2", "PB1"), ("F3", "is a rate"), ("F4", "are not items"),
                                         ("F6", "SVC CHG"), ("F7", "not null."), ("F8", "2JAMUR"),
                                         ("F9", "Topping")])
def test_each_fix_adds_its_sentence(fix, phrase):
    assert phrase not in build_prompt()
    assert phrase in build_prompt({fix})


def test_unknown_fix_rejected():
    with pytest.raises(ValueError):
        build_prompt({"F99"})


def test_labels():
    assert prompt_label(set()) == "p1"
    assert prompt_label({"F2", "F1"}) == "p1+F1F2"
    assert prompt_label({"F2", "EX"}) == "p1+EXF2"


# ---------- decision #55: worked examples ----------

def test_examples_off_by_default():
    assert example_messages(frozenset()) == []
    assert build_prompt({"EX"}) == build_prompt()      # EX adds turns, not prompt text


def test_examples_are_valid_and_add_up():
    msgs = example_messages({"EX"})
    assert [m["role"] for m in msgs] == ["user", "assistant"] * len(EXAMPLES)
    for m in msgs[1::2]:
        data = ReceiptData.model_validate(json.loads(m["content"]))
        assert check_receipt(data) == []                 # the examples obey our own checks


def test_examples_amounts_are_printed_in_their_ocr_text():
    for text, answer in EXAMPLES:
        printed = {int(re.sub(r"\D", "", tok)) for tok in text.split() if re.search(r"\d", tok)}
        for f in AMOUNT_FIELDS:
            if answer[f] is not None:
                assert answer[f] in printed, f
