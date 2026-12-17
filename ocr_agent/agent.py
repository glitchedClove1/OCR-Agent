"""Version B: tool-calling agent on top of version A (decisions #36, #66).

    1. Version A's first attempt, unchanged (same prompt, same examples). If the arithmetic checks pass,
       stop: B costs nothing extra on receipts A already gets right.
    2. If the checks fail, instead of a plain "try again", the model gets the errors, the OCR text with
       line numbers, and two tools:
         - reread_lines(first, last): crop those lines from the PHOTO, zoom in, run OCR again
           (catches misreads such as "15,00" for "15,000" and digits the first OCR pass missed);
         - calculate(expression): exact arithmetic (small models add badly).
       After at most MAX_TOOL_CALLS tool calls it must answer with corrected JSON (structured output),
       which is checked again. At most MAX_ROUNDS rounds, the same budget as version A's retries.
"""
from __future__ import annotations

import ast
import json
import operator
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image
from pydantic import ValidationError

from .extract import (NO_TEXT, TEMPERATURE, ExtractionResult, build_prompt, check_receipt, clean_answer,
                      example_messages)
from .postprocess import has_receipt_text
from .fields import parse_amount
from .schema import AMOUNT_FIELDS, ReceiptData
from .text import TextBox, group_lines

MAX_ROUNDS = 2          # same budget as version A's MAX_RETRIES
MAX_TOOL_CALLS = 4      # per round
ZOOM = 2.0              # re-read magnification
TOOL_PHASE_TOKENS = 300  # cap: with tools on, qwen3 writes long free-text reasoning that drifts (#66)
MAX_SIDE = 2000         # never send a crop bigger than the OCR detection limit (decision #26)

TOOL_INSTRUCTIONS = """Your numbers don't add up:
{errors}

Before answering again, find out why. The OCR text may have misread a number (a dropped 0, a
missing digit, a wrong label), so you can look at the photo again:
- reread_lines(first, last): zoom into lines first..last of the receipt photo and read them again.
  Use it on the lines that hold the amounts that don't add up.
- calculate(expression): exact arithmetic, e.g. "13636 + 1364".
The receipt text with line numbers:
{numbered}

Call the tools you need (at most {max_calls} calls), then reply DONE."""

FINAL_ASK = ("Now answer with the corrected receipt JSON. Use the re-read text where it is clearer than the "
             "first OCR. If the receipt itself is inconsistent, keep the amounts as printed.")


# ---------- tools ----------

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calculate(expression: str) -> str:
    """Safe arithmetic on + - * / and parentheses. Thousands separators like 13,636 are accepted."""
    expr = str(expression).replace(",", "").replace("x", "*").replace("X", "*")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("only numbers and + - * / ( ) are allowed")

    try:
        v = ev(ast.parse(expr, mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError) as e:
        return f"error: {e}"
    return str(int(v)) if float(v).is_integer() else f"{v:.2f}"


@dataclass
class Line:
    text: str
    box: tuple[float, float, float, float]      # x0, y0, x1, y1 in photo pixels (union of its boxes)


def numbered_lines(boxes: list[TextBox]) -> list[Line]:
    """Same lines, same order as version A's OCR text (text.group_lines), with their position."""
    out = []
    for line in group_lines(boxes):
        xs0, ys0, xs1, ys1 = zip(*(t.box for t in line))
        out.append(Line(" ".join(t.text for t in line), (min(xs0), min(ys0), max(xs1), max(ys1))))
    return out


def crop_lines(image: Image.Image, lines: list[Line], first: int, last: int) -> Image.Image:
    """Crop lines first..last (1-based, inclusive) across the whole receipt width, padded, zoomed."""
    sel = lines[first - 1:last]
    x0 = min(l.box[0] for l in lines)
    x1 = max(l.box[2] for l in lines)
    y0 = min(l.box[1] for l in sel)
    y1 = max(l.box[3] for l in sel)
    pad = max(8.0, 0.6 * (y1 - y0) / max(len(sel), 1))
    box = (max(0, int(x0 - pad)), max(0, int(y0 - pad)),
           min(image.width, int(x1 + pad)), min(image.height, int(y1 + pad)))
    crop = image.crop(box)
    zoom = min(ZOOM, MAX_SIDE / max(crop.size))
    if zoom > 1:
        crop = crop.resize((int(crop.width * zoom), int(crop.height * zoom)), Image.LANCZOS)
    return crop


AMOUNT_LABEL = re.compile(r"total|sub|tax|pb1|ppn|pajak|svc|service|disc|cash|tunai|change|kembali|bayar|"
                          r"\btt\b|\bcg\b|\btl\b", re.I)


def amount_spans(lines: list[Line], data: ReceiptData | None, max_spans: int = 2,
                 max_len: int = 6) -> list[tuple[int, int]]:
    """1-based (first, last) spans of lines that hold amounts: an amount label, or a number the model used
    for subtotal/tax/.../change. Neighbouring lines are merged; at most max_spans spans of max_len lines."""
    values = {v for v in (getattr(data, f) for f in AMOUNT_FIELDS) if v} if data else set()
    hits = []
    for i, l in enumerate(lines, start=1):
        nums = {parse_amount(tok) for tok in re.findall(r"\d[\d.,]*\d|\d", l.text)}
        if AMOUNT_LABEL.search(l.text) or nums & values:
            hits.append(i)
    spans: list[list[int]] = []
    for i in hits:
        if spans and i - spans[-1][1] <= 2 and i - spans[-1][0] < max_len:
            spans[-1][1] = i
        else:
            spans.append([i, i])
    spans.sort(key=lambda s: -(s[1] - s[0]))
    return [tuple(s) for s in sorted(spans[:max_spans])]


TOOLS = [
    {"type": "function", "function": {
        "name": "reread_lines",
        "description": "Zoom into lines first..last of the receipt photo and read them again with OCR.",
        "parameters": {"type": "object", "required": ["first", "last"], "properties": {
            "first": {"type": "integer", "description": "first line number (from the numbered text)"},
            "last": {"type": "integer", "description": "last line number, inclusive (at most first + 5)"}}}}},
    {"type": "function", "function": {
        "name": "calculate",
        "description": "Exact arithmetic with + - * / and parentheses, e.g. '13636 + 1364'.",
        "parameters": {"type": "object", "required": ["expression"], "properties": {
            "expression": {"type": "string"}}}}},
]


@dataclass
class AgentResult(ExtractionResult):
    tool_calls: list[dict] = field(default_factory=list)   # [{"name", "arguments", "result"}]
    used_agent: bool = False                               # True if step 2 ran (A's first answer failed)
    auto_rereads: int = 0                                  # fallback re-reads done by Python, not the model


def run_agent(image: Image.Image, boxes: list[TextBox], ocr_engine, model: str, client=None,
              think: bool | None = False, fixes: frozenset[str] = frozenset(),
              llm_options: dict | None = None) -> AgentResult:
    import ollama
    client = client or ollama.Client()
    lines = numbered_lines(boxes)
    text = "\n".join(l.text for l in lines)
    numbered = "\n".join(f"{i}: {l.text}" for i, l in enumerate(lines, start=1))
    opts = {"temperature": TEMPERATURE, **(llm_options or {})}
    tool_opts = {**opts, "num_predict": 800 if "T2" in fixes else TOOL_PHASE_TOKENS}
    kw = {"think": think} if think is not None else {}
    schema = ReceiptData.model_json_schema()
    messages = [{"role": "system", "content": build_prompt(fixes)}, *example_messages(fixes),
                {"role": "user", "content": "OCR text:\n" + text}]
    res = AgentResult(data=None)
    t0 = time.perf_counter()

    def answer() -> None:
        """One structured-output call; parses, snaps (P1), checks."""
        res.attempts += 1
        resp = client.chat(model=model, messages=messages, format=schema, options=opts, **kw)
        res.prompt_tokens += resp.prompt_eval_count or 0
        res.call_prompt_tokens.append(resp.prompt_eval_count or 0)
        res.output_tokens += resp.eval_count or 0
        content = resp.message.content or ""
        messages.append({"role": "assistant", "content": content})
        try:
            data = ReceiptData.model_validate(json.loads(content))
        except (json.JSONDecodeError, ValidationError):
            res.invalid_json += 1
            if res.data is None:
                res.check_errors = ["no valid JSON"]
            return
        data, res.snap_changes = clean_answer(data, text, fixes)
        res.data = data
        res.check_errors = check_receipt(data)

    def tool(name: str, args: dict) -> str:
        try:
            if name == "calculate":
                return calculate(args.get("expression", ""))
            if name == "reread_lines":
                first, last = int(args.get("first", 1)), int(args.get("last", args.get("first", 1)))
                first, last = max(1, first), min(len(lines), max(first, last), first + 5)
                if first > len(lines):
                    return f"error: the receipt has {len(lines)} lines"
                crop = crop_lines(image, lines, first, last)
                if os.environ.get("OCR_AGENT_SAVE_CROPS"):          # debug (plan H8): look at what was re-read
                    d = Path(os.environ["OCR_AGENT_SAVE_CROPS"]); d.mkdir(parents=True, exist_ok=True)
                    crop.save(d / f"crop_{len(list(d.glob('*.png'))):03d}_lines{first}-{last}.png")
                from .text import pred_lines
                reread = pred_lines(ocr_engine.read(crop))
                return f"Lines {first}-{last} read again (zoomed):\n" + ("\n".join(reread) or "(no text found)")
            return f"error: unknown tool {name}"
        except Exception as e:  # noqa: BLE001 - a tool error goes back to the model, it doesn't crash the run
            return f"error: {type(e).__name__}: {e}"

    if not has_receipt_text(text):            # plan F6
        res.check_errors = res.first_check_errors = [NO_TEXT]
        return res
    answer()
    res.first_check_errors = list(res.check_errors)
    for _ in range(MAX_ROUNDS):
        if res.data is not None and not res.check_errors:
            break
        res.used_agent = True
        errors = "\n".join(f"- {e}" for e in res.check_errors)
        messages.append({"role": "user", "content": TOOL_INSTRUCTIONS.format(
            errors=errors, numbered=numbered, max_calls=MAX_TOOL_CALLS) + (" /no_think" if "T1" in fixes else "")})
        round_calls = 0
        for _ in range(MAX_TOOL_CALLS + 1):
            resp = client.chat(model=model, messages=messages, tools=TOOLS, options=tool_opts, **kw)
            res.prompt_tokens += resp.prompt_eval_count or 0
            res.call_prompt_tokens.append(resp.prompt_eval_count or 0)
            res.output_tokens += resp.eval_count or 0
            calls = resp.message.tool_calls or []
            if not calls:
                break        # its free text is dropped (#66: long free text drifted into invented receipts)
            messages.append({"role": "assistant", "content": "",
                             "tool_calls": [c.model_dump() for c in calls]})
            round_calls += len(calls[:MAX_TOOL_CALLS])
            for c in calls[:MAX_TOOL_CALLS]:
                out = tool(c.function.name, dict(c.function.arguments or {}))
                res.tool_calls.append({"name": c.function.name, "arguments": dict(c.function.arguments or {}),
                                       "result": out})
                messages.append({"role": "tool", "content": out, "tool_name": c.function.name})
            if len(res.tool_calls) >= MAX_TOOL_CALLS * MAX_ROUNDS:
                break
        if round_calls == 0:
            # Fallback (#66): the model used no tool, so Python re-reads the lines that hold the amounts.
            reread = [tool("reread_lines", {"first": a, "last": b}) for a, b in amount_spans(lines, res.data)]
            res.auto_rereads += len(reread)
            if reread:
                messages.append({"role": "user", "content": "I zoomed into the photo and read the amount lines "
                                 "again:\n\n" + "\n\n".join(reread)})
        messages.append({"role": "user", "content": FINAL_ASK})
        answer()
    res.seconds = time.perf_counter() - t0
    res.transcript = messages
    return res
