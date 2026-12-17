"""Field scoring (decisions #42-#44) and the version-A arithmetic checks (decision #40)."""
import pytest

from ocr_agent.extract import check_receipt
from ocr_agent.fields import gt_amounts, gt_items, parse_amount, parse_count, score_fields, summarise_fields
from ocr_agent.schema import Item, ReceiptData

# validation receipt 0 (docs example) in CORD form
GT0 = {"menu": [{"nm": "REAL GANACHE", "cnt": "1", "price": "16,500"},
                {"nm": "EGG TART", "cnt": "1", "price": "13,000"},
                {"nm": "PIZZA TOAST", "cnt": "1", "price": "16,000"}],
       "total": {"total_price": "45,500", "cashprice": "50,000", "changeprice": "4,500"}}


@pytest.mark.parametrize("text, value", [("45,500", 45500), ("45.500", 45500), ("Rp 45.500", 45500),
                                         ("46636.00", 46636), ("Rp 999999.99", 999999), ("-", None),
                                         ("", None), (None, None), ("-5,000", 5000), (45500, 45500),
                                         ("1,818", 1818), ("700", 700)])
def test_parse_amount(text, value):
    assert parse_amount(text) == value


@pytest.mark.parametrize("text, value", [("2", 2), ("2x", 2), ("x 3", 3), ("1.00", 1), (None, 1), ("", 1)])
def test_parse_count(text, value):
    assert parse_count(text) == value


def test_gt_lists_and_missing_fields():
    gt = {"menu": [], "sub_total": {"subtotal_price": ["46.636", "46.636"], "tax_price": "4.664"}}
    a = gt_amounts(gt)
    assert a["subtotal"] == {46636} and a["tax"] == {4664} and a["total"] == set()


def test_sub_items_ignored_and_missing_count_is_one():
    gt = {"menu": [{"nm": "BURGER", "price": "30,000", "sub": {"nm": "CHEESE", "price": "0"}}]}
    assert [(i.name, i.count, i.price) for i in gt_items(gt)] == [("BURGER", 1, 30000)]


def perfect():
    return ReceiptData(items=[Item(name="REAL GANACHE", count=1, price=16500),
                              Item(name="EGG TART", count=1, price=13000),
                              Item(name="PIZZA TOAST", count=None, price=16000)],
                       total=45500, cash=50000, change=4500)


def test_perfect_answer_scores_everything():
    s = score_fields(perfect(), GT0)
    assert all(s["correct"].values())
    assert (s["items_tp"], s["items_pred"], s["items_gt"]) == (3, 3, 3)


def test_invented_tax_is_a_mistake():
    data = perfect().model_copy(update={"tax": 4100})
    assert score_fields(data, GT0)["correct"]["tax"] is False


def test_fuzzy_name_ok_but_wrong_price_not():
    data = perfect()
    data.items[0].name = "REAL GANACHF"          # OCR typo: still a match
    data.items[1].price = 13500                  # wrong price: not a match
    assert score_fields(data, GT0)["items_tp"] == 2


def test_no_json_scores_only_rightly_empty_fields():
    s = score_fields(None, GT0)
    assert s["correct"]["tax"] and not s["correct"]["total"] and s["items_pred"] == 0


def test_pooled_item_f1():
    rows = [score_fields(perfect(), GT0), score_fields(ReceiptData(), GT0)]
    items = summarise_fields(rows)["items"]
    assert (items["tp"], items["predicted"], items["ground_truth"]) == (3, 3, 6)
    assert items["f1"] == pytest.approx(2 * 1 * 0.5 / 1.5, abs=1e-4)


def test_checks_pass_on_consistent_receipt():
    assert check_receipt(perfect()) == []


def test_checks_catch_wrong_change_and_items():
    bad = perfect().model_copy(update={"change": 5500})
    bad.items[0].price = 15500
    errs = check_receipt(bad)
    assert len(errs) == 2 and any("change" in e for e in errs)


def test_rounding_within_one_percent_passes():
    # validation receipt 2: 18,181 + 1,818 = 19,999 vs printed total 20,000 (decision #46)
    r = ReceiptData(items=[Item(name="S-Ovaltine", count=1, price=20000)], subtotal=18181, tax=1818, total=20000)
    assert check_receipt(r) == []


def test_two_percent_off_still_fails():
    r = ReceiptData(subtotal=19600, total=20000, tax=0)
    assert len(check_receipt(r)) == 1


def test_tax_included_receipt_passes():
    # validation receipt 2 style: items = total, tax printed but already included
    r = ReceiptData(items=[Item(name="S-Ovaltine", count=1, price=20000)], subtotal=20000, tax=1818, total=20000)
    assert check_receipt(r) == []


def test_predicted_sub_item_is_neutral():
    """Decision #60: a topping CORD stores as a sub-item counts neither as right nor as an extra item."""
    gt = {"menu": [{"nm": "LATTE", "cnt": "1", "price": "30,000",
                    "sub": {"nm": "EXTRA SHOT", "price": "5,000"}}],
          "total": {"total_price": "35,000"}}
    data = ReceiptData(items=[Item(name="LATTE", count=1, price=30000),
                              Item(name="EXTRA SHOT", count=1, price=5000),
                              Item(name="NAPKIN", count=1, price=0)], total=35000)
    s = score_fields(data, gt)
    assert (s["items_tp"], s["items_pred"], s["items_pred_sub"]) == (1, 3, 1)
    items = summarise_fields([s])["items"]
    assert items["precision"] == pytest.approx(1 / 3, abs=1e-3)
    assert items["precision_subs_neutral"] == 0.5          # NAPKIN still counts as an extra item


def test_total_etc_is_total_when_total_price_missing():
    from ocr_agent.fields import gt_amounts, score_fields
    from ocr_agent.schema import ReceiptData
    gt = {"total": {"total_etc": "70,000", "cashprice": "70,000"}}
    assert gt_amounts(gt)["total"] == {70000}
    assert gt_amounts(gt, strict=True)["total"] == set()
    s = score_fields(ReceiptData(total=70000), gt)
    assert s["correct"]["total"] is True and s["total_strict"] is False
    # total_price wins when both exist
    assert gt_amounts({"total": {"total_price": "5", "total_etc": "7"}})["total"] == {5}


def test_parse_amount_odd_formats():
    """Plan H9: odd formats seen on receipts. Scoring rules #42 are frozen; these pin today's behaviour."""
    from ocr_agent.fields import parse_amount
    cases = {"0": 0, "-": None, "FREE": None, "15 000": 15000, "Rp15.000,-": 15000, "45.500,-": 45500,
             "(2,000)": 2000, "-4,500": 4500, "100.000.00": 100000, "9.500,00": 9500, "Rp. 0000": 0}
    for text, want in cases.items():
        assert parse_amount(text) == want, text


def test_parse_amount_known_limits():
    """Known limits (README 'Limitations'): one decimal digit is not read as decimals, and 3-decimal
    currencies such as the Tunisian dinar (12.500 TND = 12.5 dinars) read as whole numbers."""
    from ocr_agent.fields import parse_amount
    assert parse_amount("1,234.5") == 12345
    assert parse_amount("12.500 TND") == 12500
