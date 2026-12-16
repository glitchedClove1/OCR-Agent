"""Field scoring: compare the agent's JSON with CORD's gt_parse (docs/eval_harness.md §5, decisions #42-#44)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from rapidfuzz import fuzz

from .schema import AMOUNT_FIELDS, ReceiptData

NAME_SIMILARITY = 0.80  # decision #44: item names match if >= 80 % similar

# where each JSON field lives in CORD's gt_parse
GT_LOCATION = {
    "subtotal": ("sub_total", "subtotal_price"),
    "tax": ("sub_total", "tax_price"),
    "service": ("sub_total", "service_price"),
    "discount": ("sub_total", "discount_price"),
    "total": ("total", "total_price"),
    "cash": ("total", "cashprice"),
    "change": ("total", "changeprice"),
}


# ---------- amounts (decision #42) ----------

def parse_amount(text) -> int | None:
    """'45,500' / '45.500' / 'Rp 45.500' -> 45500; '46636.00' -> 46636 (2 trailing digits = cents);
    '-', '' or no digits -> None. Signs and brackets are dropped: a discount is stored as a positive amount."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return int(round(abs(text)))
    s = re.sub(r"[^\d.,]", "", str(text))
    if not re.search(r"\d", s):
        return None
    m = re.fullmatch(r"(.*?)[.,](\d{2})", s)
    if m and re.search(r"\d", m.group(1)):
        s = m.group(1)                          # drop the cents
    digits = re.sub(r"\D", "", s)
    return int(digits) if digits else None


def _as_list(v) -> list:
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def _section(gt_parse: dict, key: str) -> dict:
    sec = gt_parse.get(key) or {}
    if isinstance(sec, list):                    # one CORD receipt stores sub_total as a list
        sec = sec[0] if sec else {}
    return sec


def _amount_set(values) -> set[int]:
    return {v for v in (parse_amount(x) for x in _as_list(values)) if v is not None}


def gt_amounts(gt_parse: dict, strict: bool = False) -> dict[str, set[int]]:
    """For each field, the set of acceptable values (empty set = the receipt doesn't have it).
    Decision #65: when CORD has no total_price but has total_etc (a printed total filed under another
    label), total_etc is the total. strict=True gives the old rule (total_price only)."""
    out = {}
    for field, (section, key) in GT_LOCATION.items():
        out[field] = _amount_set(_section(gt_parse, section).get(key))
    if not strict and not out["total"]:
        out["total"] = _amount_set(_section(gt_parse, "total").get("total_etc"))
    return out


# ---------- line items (decision #44) ----------

def _norm_name(name: str) -> str:
    return " ".join(str(name).upper().split())


def parse_count(text) -> int:
    """'2' / '2x' / 'x2' / '2.00' -> 2; missing or unreadable -> 1 (decision #44: no count = one item)."""
    if text is None:
        return 1
    if isinstance(text, (int, float)):
        return int(round(text)) or 1
    m = re.search(r"\d+(?:[.,]\d+)?", str(text))
    return int(round(float(m.group().replace(",", ".")))) if m else 1


@dataclass(frozen=True)
class SimpleItem:
    name: str
    count: int
    price: int | None


def gt_items(gt_parse: dict) -> list[SimpleItem]:
    """Main items of CORD's menu; sub-items (`sub`) are ignored (decision #44)."""
    items = []
    for it in _as_list(gt_parse.get("menu")):
        name = it.get("nm")
        if isinstance(name, list):
            name = " ".join(map(str, name))
        if not name:
            continue
        price = _as_list(it.get("price"))
        items.append(SimpleItem(_norm_name(name), parse_count(_as_list(it.get("cnt"))[0] if it.get("cnt") else None),
                                parse_amount(price[0]) if price else None))
    return items


def gt_sub_names(gt_parse: dict) -> list[str]:
    """Names of CORD sub-items (toppings/options nested under a main item), normalised."""
    names = []
    for it in _as_list(gt_parse.get("menu")):
        for s in _as_list(it.get("sub")):
            nm = s.get("nm") if isinstance(s, dict) else None
            if isinstance(nm, list):
                nm = " ".join(map(str, nm))
            if nm:
                names.append(_norm_name(nm))
    return names


def count_sub_items(pred: list[SimpleItem], gt: list[SimpleItem], subs: list[str]) -> int:
    """Predicted items that match no main item but are >= 80 % similar to a CORD sub-item name.
    Decision #60: these are neither right nor wrong (CORD's sub-items are ignored on both sides)."""
    n = 0
    for p in pred:
        if subs and not match_items([p], gt) and \
                max(fuzz.ratio(p.name, s) for s in subs) / 100 >= NAME_SIMILARITY:
            n += 1
    return n


def pred_items(data: ReceiptData) -> list[SimpleItem]:
    return [SimpleItem(_norm_name(i.name), parse_count(i.count), parse_amount(i.price)) for i in data.items if i.name]


def match_items(pred: list[SimpleItem], gt: list[SimpleItem]) -> int:
    """Number of predicted items matching a distinct GT item: same count, same price, name >= 80 % similar.
    Each GT item can be matched once; best name similarity first."""
    candidates = []
    for pi, p in enumerate(pred):
        for gi, g in enumerate(gt):
            if p.count == g.count and p.price == g.price:
                sim = fuzz.ratio(p.name, g.name) / 100
                if sim >= NAME_SIMILARITY:
                    candidates.append((sim, pi, gi))
    used_p, used_g, tp = set(), set(), 0
    for _, pi, gi in sorted(candidates, reverse=True):
        if pi not in used_p and gi not in used_g:
            used_p.add(pi)
            used_g.add(gi)
            tp += 1
    return tp


# ---------- one receipt ----------

def score_fields(data: ReceiptData | None, gt_parse: dict) -> dict:
    """Per-receipt field results. `data` None = the agent produced no valid JSON (everything absent)."""
    data = data or ReceiptData()
    gt = gt_amounts(gt_parse)
    correct = {}
    for f in AMOUNT_FIELDS:
        pred = parse_amount(getattr(data, f))
        correct[f] = (pred in gt[f]) if gt[f] else (pred is None)   # decision #43
    strict = gt_amounts(gt_parse, strict=True)["total"]
    pred_total = parse_amount(data.total)
    correct_total_strict = (pred_total in strict) if strict else (pred_total is None)
    p_items, g_items = pred_items(data), gt_items(gt_parse)
    return {"correct": correct, "total_strict": correct_total_strict, "has": {f: bool(gt[f]) for f in AMOUNT_FIELDS},
            "items_tp": match_items(p_items, g_items), "items_pred": len(p_items), "items_gt": len(g_items),
            "items_pred_sub": count_sub_items(p_items, g_items, gt_sub_names(gt_parse))}


def summarise_fields(rows: list[dict]) -> dict:
    """Split-level: accuracy per field over all receipts, plus pooled line-item precision/recall/F1."""
    n = len(rows)
    acc = {f: round(sum(r["correct"][f] for r in rows) / n, 4) for f in AMOUNT_FIELDS} if n else {}
    tp = sum(r["items_tp"] for r in rows)
    npred = sum(r["items_pred"] for r in rows)
    ngt = sum(r["items_gt"] for r in rows)
    p = tp / npred if npred else 0.0
    rc = tp / ngt if ngt else 0.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    # decision #60: same, but predicted CORD sub-items (toppings/options) count neither way
    nsub = sum(r.get("items_pred_sub", 0) for r in rows)
    p2 = tp / (npred - nsub) if npred - nsub else 0.0
    f1_2 = 2 * p2 * rc / (p2 + rc) if p2 + rc else 0.0
    if n:
        acc["total_strict"] = round(sum(r.get("total_strict", r["correct"]["total"]) for r in rows) / n, 4)
    return {"accuracy": acc,
            "receipts_with_field": {f: sum(r["has"][f] for r in rows) for f in AMOUNT_FIELDS},
            "items": {"precision": round(p, 4), "recall": round(rc, 4), "f1": round(f1, 4),
                      "tp": tp, "predicted": npred, "ground_truth": ngt,
                      "predicted_sub_items": nsub, "precision_subs_neutral": round(p2, 4),
                      "f1_subs_neutral": round(f1_2, 4)}}
