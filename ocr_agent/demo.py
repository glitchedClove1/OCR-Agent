"""Local web demo: drop a receipt photo, get the JSON, the items table and the arithmetic check result.

    python -m ocr_agent demo [--ocr-device cpu] [--port 7860]

Runs on this computer only (127.0.0.1); nothing is uploaded anywhere. Needs Ollama running with qwen3:4b.
The public demo page is static instead (ocr_agent/site.py, `demo --static`): sample receipts only.
"""
from __future__ import annotations

from pathlib import Path

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"

_pipe = None


def _get_pipe(ocr_device: str):
    global _pipe
    if _pipe is None:
        from .pipeline import Pipeline
        _pipe = Pipeline(ocr_device=ocr_device)
    return _pipe


def _fmt(v) -> str:
    return "" if v is None else f"{v:,}"


def analyse(image, ocr_device: str = "gpu:0"):
    """Gradio callback: PIL image -> (status markdown, items rows, amounts rows, JSON, OCR text)."""
    from PIL import ImageOps
    if image is None:
        return "Upload a receipt photo first.", [], [], None, ""
    try:
        out = _get_pipe(ocr_device).read(ImageOps.exif_transpose(image).convert("RGB"))
    except Exception as e:  # noqa: BLE001
        msg = f"**Error:** {type(e).__name__}: {e}"
        if "connect" in str(e).lower():
            msg += "\n\nIs Ollama running? Start it with `.\\scripts\\start_ollama.ps1`."
        return msg, [], [], None, ""
    if out["receipt"] is None:                # no receipt text or no valid answer
        reason = "; ".join(out["check_errors"]) or "The model gave no valid answer."
        return f"### ⚠️ {reason}", [], [], None, out["ocr_text"]
    r = out["receipt"]
    secs = f"OCR {out['ocr_seconds']} s + LLM {out['llm_seconds']} s, {out['attempts']} attempt(s)"
    if out["checks_passed"]:
        status = f"### ✅ The amounts add up\n{secs}"
    else:
        status = ("### ⚠️ The amounts don't add up: check this receipt by hand\n" +
                  "\n".join(f"- {e}" for e in out["check_errors"]) + f"\n\n{secs}")
    if out.get("not_found_on_receipt"):
        status += "\n\nNot found on the receipt (check by hand): " + ", ".join(out["not_found_on_receipt"])
    if out.get("amount_corrections"):
        status += "\n\nCorrected from the printed text: " + "; ".join(out["amount_corrections"])
    items = [[i["name"], "" if i["count"] is None else i["count"], _fmt(i["price"])] for i in r.get("items", [])]
    amounts = [[k, _fmt(r.get(k))] for k in ("subtotal", "tax", "service", "discount", "total", "cash", "change")
               if r.get(k) is not None]
    return status, items, amounts, r, out["ocr_text"]


def build(ocr_device: str = "gpu:0"):
    import gradio as gr
    with gr.Blocks(title="Receipt OCR Agent") as app:
        gr.Markdown("# Receipt OCR Agent\nPhoto → PaddleOCR → local LLM (qwen3:4b) → JSON, with arithmetic "
                    "checks and retries. Everything runs on this computer.")
        with gr.Row():
            with gr.Column(scale=1):
                img = gr.Image(type="pil", label="Receipt photo", height=520)
                btn = gr.Button("Read receipt", variant="primary")
                examples = sorted(str(p) for p in EXAMPLES_DIR.glob("*.jpg"))
                if examples:
                    gr.Examples(examples, inputs=img, label="CORD sample receipts (CC BY 4.0)")
            with gr.Column(scale=1):
                status = gr.Markdown()
                items = gr.Dataframe(headers=["item", "count", "price"], label="Items", interactive=False)
                amounts = gr.Dataframe(headers=["field", "amount"], label="Amounts", interactive=False)
                with gr.Accordion("JSON", open=False):
                    js = gr.JSON()
                with gr.Accordion("OCR text (what the LLM saw)", open=False):
                    ocr = gr.Textbox(lines=12, show_label=False)
        btn.click(lambda im: analyse(im, ocr_device), inputs=img, outputs=[status, items, amounts, js, ocr],
                  api_name="read_receipt")     # "Use via API" at the bottom of the page
    return app


def main(ocr_device: str = "gpu:0", port: int = 7860) -> None:
    build(ocr_device).launch(server_name="127.0.0.1", server_port=port)
