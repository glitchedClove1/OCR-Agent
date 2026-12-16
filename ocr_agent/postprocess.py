"""Python clean-up of the model's answer, using the OCR text as evidence (decision #64).

Snap ("P1"): the model sometimes keeps the 2 decimals of a printed amount, e.g. "9.500,00" -> 950000
instead of 9500. If an amount the model gives is NOT printed anywhere on the receipt, but the same
amount divided by 100 IS printed, we take the printed one. Nothing else is touched: an amount that is
printed, or whose /100 isn't printed either, is left as the model gave it.
"""
from __future__ import annotations

import re

from .fields import parse_amount
from .schema import AMOUNT_FIELDS, ReceiptData

_NUMBER = re.compile(r"\d[\d.,]*\d|\d")


# Unmistakable "amount with 2 decimals": '9.500,00' / '1,234.50' (thousands groups + decimals) or
# '46636.00' (4+ digits + decimals). Not '15,00', which on CORD is usually OCR dropping a 0 of '15,000'.
_CENTS = re.compile(r"\d{1,3}(?:[.,]\d{3})+[.,]\d{2}|\d{4,}[.,]\d{2}")


def printed_amounts(ocr_text: str) -> tuple[set[int], set[int]]:
    """(all amounts readable in the OCR text, the subset printed with 2 decimals), read the way the
    scorer reads amounts: '9.500,00' -> 9500 (with decimals), '45.500' -> 45500."""
    all_, with_cents = set(), set()
    for tok in _NUMBER.findall(ocr_text):
        v = parse_amount(tok)
        if v is not None:
            all_.add(v)
            if _CENTS.fullmatch(tok):
                with_cents.add(v)
    return all_, with_cents


def _snap(value: int | None, printed: set[int], with_cents: set[int]) -> int | None:
    """Only the exact mistake we target: model kept the decimals of an amount printed WITH decimals."""
    if value is None or value in printed or value % 100:
        return value
    return value // 100 if value // 100 in with_cents else value


def snap_amounts(data: ReceiptData, ocr_text: str) -> tuple[ReceiptData, list[str]]:
    """Return (fixed copy, list of changes as readable strings)."""
    printed, with_cents = printed_amounts(ocr_text)
    fixed = data.model_copy(deep=True)
    changes = []
    for f in AMOUNT_FIELDS:
        old = getattr(fixed, f)
        new = _snap(old, printed, with_cents)
        if new != old:
            setattr(fixed, f, new)
            changes.append(f"{f}: {old} -> {new}")
    for it in fixed.items:
        new = _snap(it.price, printed, with_cents)
        if new != it.price:
            changes.append(f"item {it.name!r} price: {it.price} -> {new}")
            it.price = new
    return fixed, changes
