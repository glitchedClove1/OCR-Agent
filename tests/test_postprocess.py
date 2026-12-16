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
