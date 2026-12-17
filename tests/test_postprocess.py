from ocr_agent.extract import build_prompt
from ocr_agent.postprocess import printed_amounts, snap_amounts
from ocr_agent.schema import Item, ReceiptData


def test_printed_amounts_marks_decimal_formats():
    allv, cents = printed_amounts("TOTAL 9.500,00\nCASH 10.000\nX 46636.00\nTotal: 15,00")
    assert {9500, 10000, 46636, 15} <= allv
    assert cents == {9500, 46636}          # '15,00' is not an unmistakable decimal amount


def test_snap_fixes_x100_amounts():
    d = ReceiptData(total=950000, cash=1000000, items=[Item(name="KOPI", price=950000)])
    fixed, changes = snap_amounts(d, "KOPI 9.500,00\nTOTAL 9.500,00\nCASH 10.000,00")
    assert fixed.total == 9500 and fixed.cash == 10000 and fixed.items[0].price == 9500
    assert len(changes) == 3
    assert d.total == 950000               # original untouched


def test_snap_leaves_printed_and_unclear_amounts_alone():
    text = "Total: 15,00\nSUB 1.500.000\nCASH 20,000"
    d = ReceiptData(total=1500, subtotal=1500000, cash=20000, change=None)
    fixed, changes = snap_amounts(d, text)
    assert fixed == d and changes == []


def test_p1_does_not_change_prompt():
    assert build_prompt({"EX", "F2"}) == build_prompt({"EX", "F2", "P1"})


def test_drop_signs():
    from ocr_agent.postprocess import drop_signs
    d = ReceiptData(total=45500, cash=50000, change=-4500, items=[Item(name="DISC", price=-2000)])
    fixed, changes = drop_signs(d)
    assert fixed.change == 4500 and fixed.items[0].price == 2000 and len(changes) == 2
    assert d.change == -4500                     # original untouched


def test_has_receipt_text():
    from ocr_agent.postprocess import has_receipt_text
    assert not has_receipt_text("")
    assert not has_receipt_text("HELLO WORLD")
    assert has_receipt_text("TOTAL 15,000")


def test_p2_does_not_change_prompt():
    assert build_prompt({"EX"}) == build_prompt({"EX", "P2"})


def test_extract_skips_model_when_no_text():
    from ocr_agent.extract import NO_TEXT, extract

    class NoCalls:
        def chat(self, **kw):
            raise AssertionError("the model must not be called")

    res = extract([], "fake", client=NoCalls())
    assert res.data is None and res.check_errors == [NO_TEXT] and res.attempts == 0


def test_signs_dropped_before_checks():
    import json
    from types import SimpleNamespace as NS
    from ocr_agent.extract import extract
    from ocr_agent.text import TextBox
    answer = {"items": [], "total": 45500, "cash": 50000, "change": -4500}

    class OneAnswer:
        calls = 0

        def chat(self, **kw):
            self.calls += 1
            return NS(message=NS(content=json.dumps(answer)), prompt_eval_count=1, eval_count=1)

    boxes = [TextBox("TOTAL 45,500", (0, 0, 100, 20))]
    client = OneAnswer()
    res = extract(boxes, "fake", client=client, fixes=frozenset({"P2"}))
    assert res.passed_checks and res.data.change == 4500 and client.calls == 1     # no wasted retry
    client = OneAnswer()
    res = extract(boxes, "fake", client=client)                                   # without P2: retries
    assert not res.passed_checks and client.calls == 3


def test_unverified_amounts():
    from ocr_agent.postprocess import unverified_amounts
    d = ReceiptData(total=15000, cash=20000, items=[Item(name="KOPI", price=13636)])
    assert unverified_amounts(d, "KOPI 13,636\nTOTAL 15,000\nCASH 20,000") == []
    assert unverified_amounts(d, "KOPI 13,636\nTOTAL 15,00\nCASH 20,000") == ["total"]
    assert unverified_amounts(None, "") == []
