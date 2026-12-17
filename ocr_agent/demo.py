"""Web demo: drop a receipt photo, get the JSON, the items table and the arithmetic check result.

    python -m ocr_agent demo [--ocr-device cpu] [--port 7860]     # local: any photo, this computer only
    python -m ocr_agent demo --hosted                              # public: sample receipts only

Local mode runs on this computer only (127.0.0.1); nothing is uploaded anywhere.
Hosted mode (the Hugging Face Space, deploy/huggingface/) takes no uploads: at startup it reads each sample
receipt live with the full pipeline (the warm-up), then serves those results.
Both need Ollama running with qwen3:4b.
"""
from __future__ import annotations

from pathlib import Path
import time

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"

_pipe = None


def _get_pipe(ocr_device: str, llm_options: dict | None = None):
    global _pipe
    if _pipe is None:
        from .pipeline import Pipeline
        _pipe = Pipeline(ocr_device=ocr_device, llm_options=llm_options)
    return _pipe


def _fmt(v) -> str:
    return "" if v is None else f"{v:,}"


def analyse(image, ocr_device: str = "gpu:0", llm_options: dict | None = None):
    """Gradio callback: PIL image -> (status markdown, items rows, amounts rows, JSON, OCR text)."""
    from PIL import ImageOps
    if image is None:
        return "Upload a receipt photo first.", [], [], None, ""
    try:
        out = _get_pipe(ocr_device, llm_options).read(ImageOps.exif_transpose(image).convert("RGB"))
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


# ---------- hosted mode: sample receipts only, read live once at startup ----------

SAMPLE_LABELS = {"simple": "Simple receipt", "tax": "Receipt with tax", "decimals": "Amounts printed with decimals"}
REPO_URL = "https://github.com/glitchedClove1/OCR-Agent"


def sample_label(path: Path) -> str:
    return SAMPLE_LABELS.get(path.stem.rsplit("_", 1)[-1], path.stem)


def warm_up(paths: list[Path], ocr_device: str = "cpu", llm_options: dict | None = None) -> dict:
    """Read every sample with the full pipeline (loads both models). Returns {label: (path, outputs, seconds)}."""
    from PIL import Image
    cache = {}
    for path in paths:
        t0 = time.perf_counter()
        outputs = analyse(Image.open(path), ocr_device, llm_options)
        secs = time.perf_counter() - t0
        cache[sample_label(path)] = (str(path), outputs, secs)
        print(f"warm-up: {path.name} read in {secs:.0f} s", flush=True)
    return cache


def build_hosted(cache: dict):
    import gradio as gr
    total = sum(c[2] for c in cache.values())
    labels = list(cache)
    with gr.Blocks(title="Receipt OCR Agent") as app:
        gr.Markdown(
            "# Receipt OCR Agent\nPhoto → PaddleOCR → local LLM (qwen3:4b, via Ollama) → JSON, with arithmetic "
            "checks and retries.\n\n"
            f"This page runs on a free 2-core CPU, with no GPU. When it started, it read each sample receipt below "
            f"live with the full pipeline ({total / 60:.0f} min in total; about 10 s per receipt on a 4 GB laptop "
            f"GPU). Pick a sample to see what it read. To read your own receipts, run it on your computer: "
            f"[GitHub repository]({REPO_URL}).")
        with gr.Row():
            with gr.Column(scale=1):
                pick = gr.Radio(labels, value=labels[0], label="Sample receipt (CORD v2, CC BY 4.0)")
                img = gr.Image(type="filepath", label="Receipt photo", height=520, interactive=False)
            with gr.Column(scale=1):
                status = gr.Markdown()
                items = gr.Dataframe(headers=["item", "count", "price"], label="Items", interactive=False)
                amounts = gr.Dataframe(headers=["field", "amount"], label="Amounts", interactive=False)
                with gr.Accordion("JSON", open=False):
                    js = gr.JSON()
                with gr.Accordion("OCR text (what the LLM saw)", open=False):
                    ocr = gr.Textbox(lines=12, show_label=False)

        def show(label):
            path, outs, secs = cache[label]
            return (path, outs[0] + f"\n\n*Read live at startup on CPU in {secs:.0f} s.*", *outs[1:])

        outputs = [img, status, items, amounts, js, ocr]
        pick.change(show, inputs=pick, outputs=outputs, api_name=False)
        app.load(show, inputs=pick, outputs=outputs, api_name=False)
    return app


def main(ocr_device: str = "gpu:0", port: int = 7860, hosted: bool = False) -> None:
    if not hosted:
        build(ocr_device).launch(server_name="127.0.0.1", server_port=port)
        return
    samples = sorted(EXAMPLES_DIR.glob("*.jpg"))
    cache = warm_up(samples, ocr_device, llm_options={})   # CPU host: Ollama's default placement
    build_hosted(cache).launch(server_name="0.0.0.0", server_port=port)
