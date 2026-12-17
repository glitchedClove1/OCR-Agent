"""Version A of the agent: plain extraction with Python checks and retries (decisions #36, #39, #40).

    OCR boxes -> plain text lines -> LLM fills ReceiptData JSON -> Python checks the arithmetic
    -> if a check fails, the errors go back to the LLM -> at most MAX_RETRIES more tries.

The LLM is forced to answer in the ReceiptData shape (Ollama structured output). Everything the run
did (attempts, check errors, tokens, seconds) is returned so the benchmark can report it.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from pydantic import ValidationError

from .postprocess import drop_signs, has_receipt_text, snap_amounts
from .schema import ReceiptData
from .text import TextBox, pred_lines

MAX_RETRIES = 2          # decision #40
REL_TOLERANCE = 0.01     # decision #46: amounts "add up" if within 1 % of the total (shops round)
TEMPERATURE = 0.0        # decision #47: same input -> same answer, so runs are repeatable

# ---------- prompts ----------
# v1 = decision #45. v2 = decision #52, failed (models left all amounts empty), kept below for the record.
# Decision #53: v1 + fixes added one at a time; build_prompt() assembles the variant.

PROMPT_V1 = """You read receipts. You get the OCR text of one receipt, line by line, top to bottom.
OCR text can contain reading mistakes and text that is not part of the purchase (shop header, address,
thank-you notes). Fill in the JSON fields:

- merchant: the shop name if printed, else null.
- date: the date as printed, else null.
- items: every purchased item, in order. name = item name as printed; count = quantity if printed,
  else null; price = the amount printed for that line (normally count x unit price).
  The count is the small number in front of or beside the name. It is never part of a price:
  in "1 EGG TART 13,000" the count is 1 and the price is 13000.{F4}{F8}{F9}
- subtotal, tax, service, discount, total, cash, change: the amount printed for each, else null.
  Only fill subtotal if a line labelled as a subtotal is printed; never copy the total into it.
  discount is a positive number even if printed with a minus sign.{F2}{F3}{F6}{F7}

Amounts are whole numbers without separators or currency: "45.500", "45,500" and "Rp 45.500" all
become 45500. Copy numbers from the text; never invent an amount that is not printed.
For a missing value use JSON null, not the text "null"."""

FIXES = {
    "F1": "drop the EGG TART example (the model copied it into other receipts)",
    "F2": "tax is often labelled PB1 / Pajak / PPN",
    "F3": "a percentage is a rate, not an amount; null, not 0",
    "F4": "summary and payment lines are not items",
    "F5": "more helpful retry message",
    "EX": "two worked examples from the train split (decisions #54, #55)",
    "F6": "common labels per amount (P.Rest = tax, SVC CHG = service, GRAND TOTAL first, Bayar = cash) + drop cents",
    "F7": "a printed 0 is 0, not null",
    "F8": "price is the line total; a count glued to the name is split off",
    "F9": "topping/option lines belong to their item, they are not separate items",
    "P1": "Python, not prompt: an amount printed with 2 decimals (9.500,00) that the model read x100 is snapped back (decision #64)",
    "P2": "Python, not prompt: minus signs dropped from amounts before the checks (plan F2)",
    "T1": "agent B only: qwen3's /no_think switch in the tool step (plan F7)",
    "T2": "agent B only: tool step capped at 800 tokens instead of 300 (plan F7)",
}

# Decision #55: train receipts 106 and 477. OCR text = what our mobile OCR config produced for them;
# answer = CORD's answer key, with counts that aren't printed set to null (the prompt's own rule).
EXAMPLES = [
    ("Toblerone BanCheese 28,182\n1 Roast Beef Crepes 15,455\nSubTotal: 43,637\nP81 4364\nTotal: 48,001\n"
     "cash: 100,000\nChange: 51,999",
     {"merchant": None, "date": None,
      "items": [{"name": "Toblerone BanCheese", "count": None, "price": 28182},
                {"name": "Roast Beef Crepes", "count": 1, "price": 15455}],
      "subtotal": 43637, "tax": 4364, "service": None, "discount": None,
      "total": 48001, "cash": 100000, "change": 51999}),
    ("CAPPUCCINO .28,000\n2X 24,000\nORANGE JUICE .48,000\nTL 76.000\nCASH .100,000\nCG ·24,000",
     {"merchant": None, "date": None,
      "items": [{"name": "CAPPUCCINO", "count": None, "price": 28000},
                {"name": "ORANGE JUICE", "count": 2, "price": 48000}],
      "subtotal": None, "tax": None, "service": None, "discount": None,
      "total": 76000, "cash": 100000, "change": 24000}),
]


def example_messages(fixes) -> list[dict]:
    """Fake earlier turns (OCR text in -> correct JSON out) shown before the real receipt when EX is on."""
    if "EX" not in fixes:
        return []
    msgs = []
    for text, answer in EXAMPLES:
        msgs.append({"role": "user", "content": "OCR text:\n" + text})
        msgs.append({"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)})
    return msgs
_F1_EXAMPLE = '\n  in "1 EGG TART 13,000" the count is 1 and the price is 13000.'
_INSERTS = {
    "F2": "\n  tax is often labelled PB1 (Indonesian restaurant tax), Pajak or PPN.",
    "F3": '\n  A percentage such as "10%" is a rate, never an amount. Use null, not 0, for an amount that is not printed.',
    "F4": "\n  Lines for total, subtotal, tax, service, discount, payment, change or item counts are not items.",
    "F6": ("\n  Common labels: tax = PB1, P.Rest, PResto, Pajak, PPN, Tax; service = SVC CHG, Service, SC;"
           "\n  total = GRAND TOTAL (take it over TOTAL when both are printed), TOTAL, TT;"
           "\n  cash = CASH, Tunai, Tendered, Bayar (money paid, never the total); change = CHANGE, Kembali, CG."
           "\n  If an amount has 2 decimals (\"5272.73\"), drop them: 5272."),
    "F7": "\n  If the receipt prints 0 for an amount (\"CHANGE 0\"), the value is 0, not null.",
    "F8": ("\n  If a line shows a unit price and a line total (\"2 x 12,000 24,000\"), price is the line total, 24000."
           "\n  If the count is stuck to the name (\"2JAMUR\", \"ES KOPI SUSU4\"), split it: name JAMUR, count 2."),
    "F9": ("\n  Topping or option lines printed under an item (often starting with \"+\" or \"-\", or with no"
           "\n  price) belong to that item: do not list them as separate items."),
}
NO_TEXT = "No receipt text found: the OCR read no numbers in this photo."


def clean_answer(data: ReceiptData, text: str, fixes) -> tuple[ReceiptData, list[str]]:
    """Python clean-ups of one answer (P2 signs, then P1 decimals). Returns (data, readable changes)."""
    changes: list[str] = []
    if "P2" in fixes:
        data, c = drop_signs(data)
        changes += c
    if "P1" in fixes:
        data, c = snap_amounts(data, text)
        changes += c
    return data, changes


RETRY_HINT = ("Find the OCR lines that hold these amounts and copy them exactly as printed. If total or "
              "another amount is null, look for its label.")


def build_prompt(fixes: frozenset[str] | set[str] = frozenset()) -> str:
    unknown = set(fixes) - set(FIXES)
    if unknown:
        raise ValueError(f"unknown fixes {sorted(unknown)}; choose from {sorted(FIXES)}")
    text = PROMPT_V1
    if "F1" in fixes:
        text = text.replace(":" + _F1_EXAMPLE, ".")
    for key in _INSERTS:
        text = text.replace("{" + key + "}", _INSERTS[key] if key in fixes else "")
    return text


def prompt_label(fixes) -> str:
    return "p1" + ("+" + "".join(sorted(fixes)) if fixes else "")


PROMPT_V2_FAILED = """You extract data from the OCR text of one receipt (Indonesian shops, amounts in rupiah). The text is
read line by line, top to bottom, and can contain reading mistakes and lines that are not part of the purchase.
Use JSON null for anything not printed (never the text "null", never 0 as a placeholder).

merchant: shop name if printed, else null.      date: the date as printed, else null.

items: only purchased products, in order. NOT items: total, subtotal, tax, service, discount, payment,
change, item counts ("ITEMS: 3", "QTY"), card numbers, header/footer text, lines that are only a number
or a percentage.
  - name: product name as printed, without its count and price.
  - count: the quantity printed with the item ("2", "2x", "x2"), else null. Never taken from a price.
  - price: the amount for that line (count x unit price). If two amounts are printed, take the
    line total (usually the right-most).

Take each amount only from a line with a matching label:
  total: TOTAL, Grand Total, Total Bayar, Jumlah. Almost every receipt prints one: look for it.
  subtotal: SUBTOTAL, Sub Total. Never copy the total into it.
  tax: TAX, PB1, Pajak, PPN. PB1 is Indonesian restaurant tax: "PB1 10% 1,500" means tax 1500.
  service: SERVICE, Service Charge, SC.
  discount: DISCOUNT, DISC, Potongan, Promo. "50%" or "10%" is a rate, never an amount.
  cash: CASH, Tunai.     change: CHANGE, Kembali, Kembalian.

Amounts are whole numbers without separators or currency: "45.500", "45,500" and "Rp 45.500" all
become 45500. Copy amounts exactly as printed; never calculate or invent one."""


def ocr_text(boxes: list[TextBox]) -> str:
    """Decision #39: raw OCR of the whole receipt as plain lines in (tilt-corrected) reading order."""
    return "\n".join(pred_lines(boxes))


def check_receipt(r: ReceiptData, rel_tol: float = REL_TOLERANCE) -> list[str]:
    """Decision #40 arithmetic checks. Each passes if any valid form holds. Returns readable errors.
    Two amounts count as equal if they differ by at most rel_tol of the total (decision #46)."""
    errors = []
    prices = [i.price for i in r.items if i.price is not None]
    scale = r.total or r.subtotal or sum(prices) or 0
    tol = abs(scale) * rel_tol
    near = lambda a, b: abs(a - b) <= tol  # noqa: E731
    items_sum = sum(prices)
    if prices:
        targets = [t for t in (r.subtotal, r.total) if t is not None]
        if targets and not any(near(items_sum, t) for t in targets):
            errors.append(f"The item prices add up to {items_sum}, but subtotal is {r.subtotal} and total is "
                          f"{r.total}. One of them should equal the sum of the item prices.")
    if r.subtotal is not None and r.total is not None:
        expected = r.subtotal + (r.tax or 0) + (r.service or 0) - (r.discount or 0)
        if not (near(expected, r.total) or near(r.subtotal, r.total)):
            errors.append(f"subtotal {r.subtotal} + tax {r.tax or 0} + service {r.service or 0} - discount "
                          f"{r.discount or 0} = {expected}, but total is {r.total}.")
    if r.cash is not None and r.total is not None and r.change is not None:
        if not near(r.cash - r.total, r.change):
            errors.append(f"cash {r.cash} - total {r.total} = {r.cash - r.total}, but change is {r.change}.")
    return errors


@dataclass
class ExtractionResult:
    data: ReceiptData | None             # final answer (None if the model never produced valid JSON)
    attempts: int = 0                    # LLM calls made (1 = no retry needed)
    check_errors: list[str] = field(default_factory=list)   # errors left after the last attempt
    first_check_errors: list[str] = field(default_factory=list)
    invalid_json: int = 0                # answers that didn't fit the schema
    seconds: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    transcript: list[dict] = field(default_factory=list)
    snap_changes: list[str] = field(default_factory=list)   # P1 corrections made on the final answer
    call_prompt_tokens: list[int] = field(default_factory=list)   # prompt size of every model call (plan H3)

    @property
    def passed_checks(self) -> bool:
        return self.data is not None and not self.check_errors


def extract(boxes: list[TextBox], model: str, client=None, max_retries: int = MAX_RETRIES,
            think: bool | None = None, fixes: frozenset[str] = frozenset(),
            llm_options: dict | None = None) -> ExtractionResult:
    """Run version A on one receipt's OCR output, with prompt v1 + the given fixes (decision #53)."""
    import ollama
    client = client or ollama.Client()
    text = ocr_text(boxes)
    messages = [{"role": "system", "content": build_prompt(fixes)}, *example_messages(fixes),
                {"role": "user", "content": "OCR text:\n" + text}]
    res = ExtractionResult(data=None)
    if not has_receipt_text(text):            # plan F6: blank / non-receipt photo -> don't ask the model
        res.check_errors = [NO_TEXT]
        res.first_check_errors = [NO_TEXT]
        return res
    t0 = time.perf_counter()
    for attempt in range(1, max_retries + 2):
        res.attempts = attempt
        kwargs = {"think": think} if think is not None else {}
        resp = client.chat(model=model, messages=messages, format=ReceiptData.model_json_schema(),
                           options={"temperature": TEMPERATURE, **(llm_options or {})}, **kwargs)
        res.prompt_tokens += resp.prompt_eval_count or 0
        res.output_tokens += resp.eval_count or 0
        res.call_prompt_tokens.append(resp.prompt_eval_count or 0)
        content = resp.message.content or ""
        messages.append({"role": "assistant", "content": content})
        try:
            data = ReceiptData.model_validate(json.loads(content))
        except (json.JSONDecodeError, ValidationError) as e:
            res.invalid_json += 1
            feedback = f"Your answer was not valid JSON for the schema: {str(e)[:300]}. Answer again."
        else:
            data, res.snap_changes = clean_answer(data, text, fixes)
            res.data = data
            res.check_errors = check_receipt(data)
            if attempt == 1:
                res.first_check_errors = list(res.check_errors)
            if not res.check_errors:
                break
            hint = (RETRY_HINT + " Then answer") if "F5" in fixes else "Re-read the OCR text and answer"
            feedback = ("Your numbers don't add up:\n- " + "\n- ".join(res.check_errors) +
                        f"\n{hint} again with corrected JSON. If the receipt itself "
                        "is inconsistent, keep the amounts as printed.")
        if attempt <= max_retries:
            messages.append({"role": "user", "content": feedback})
    res.seconds = time.perf_counter() - t0
    res.transcript = messages
    return res
