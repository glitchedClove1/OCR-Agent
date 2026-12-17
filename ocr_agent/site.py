"""Static live-demo page: read the sample receipts with the full pipeline, then write one HTML page.

    python -m ocr_agent demo --static site/

The GitHub Action "deploy-demo" runs this on a CPU machine (the warm-up) and publishes site/ to GitHub Pages.
The page takes no uploads: it shows what the pipeline read from the samples during that deploy.
"""
from __future__ import annotations

import html
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

AMOUNTS = ("subtotal", "tax", "service", "discount", "total", "cash", "change")
SAMPLE_LABELS = {"simple": "Simple receipt", "tax": "Receipt with tax", "decimals": "Amounts printed with decimals"}
REPO_URL = "https://github.com/glitchedClove1/OCR-Agent"


def sample_label(path: Path) -> str:
    return SAMPLE_LABELS.get(path.stem.rsplit("_", 1)[-1], path.stem)


def read_samples(paths: list[Path], pipe) -> list[dict]:
    """The warm-up: every sample through the full pipeline. Returns one record per sample."""
    from .pipeline import load_image
    records = []
    for path in paths:
        t0 = time.perf_counter()
        try:
            out = pipe.read(load_image(path))
        except Exception as e:  # noqa: BLE001 - show the failure on the page instead of publishing nothing
            out = {"error": f"{type(e).__name__}: {e}"}
        secs = time.perf_counter() - t0
        print(f"warm-up: {path.name} read in {secs:.0f} s", flush=True)
        records.append({"path": path, "label": sample_label(path), "seconds": secs, "out": out})
    return records


def _e(x) -> str:
    return html.escape("" if x is None else str(x))


def _amount(v) -> str:
    return "" if v is None else f"{v:,}"


def _card(rec: dict, image_name: str) -> str:
    out, secs = rec["out"], rec["seconds"]
    if "error" in out:
        status = f'<p class="bad">Error: {_e(out["error"])}</p>'
        body = ""
    elif out.get("receipt") is None:
        status = f'<p class="bad">{_e("; ".join(out.get("check_errors", [])) or "No valid answer.")}</p>'
        body = ""
    else:
        r = out["receipt"]
        if out["checks_passed"]:
            status = '<p class="ok">✅ The amounts add up</p>'
        else:
            errs = "".join(f"<li>{_e(x)}</li>" for x in out["check_errors"])
            status = f'<p class="bad">⚠️ The amounts don\'t add up: check by hand</p><ul>{errs}</ul>'
        notes = []
        if out.get("amount_corrections"):
            notes.append("Corrected from the printed text: " + _e("; ".join(out["amount_corrections"])))
        if out.get("not_found_on_receipt"):
            notes.append("Not found on the receipt: " + _e(", ".join(map(str, out["not_found_on_receipt"]))))
        items = "".join(f"<tr><td>{_e(i['name'])}</td><td>{_e(i['count'])}</td><td class=n>{_amount(i['price'])}</td></tr>"
                        for i in r.get("items", []))
        amounts = "".join(f"<tr><td>{k}</td><td class=n>{_amount(r[k])}</td></tr>" for k in AMOUNTS
                          if r.get(k) is not None)
        body = (("".join(f'<p class="note">{n}</p>' for n in notes)) +
                f"<h4>Items</h4><table><tr><th>item</th><th>count</th><th>price</th></tr>{items}</table>"
                f"<h4>Amounts</h4><table>{amounts}</table>"
                f"<details><summary>JSON</summary><pre>{_e(json.dumps(r, indent=2, ensure_ascii=False))}</pre></details>"
                f"<details><summary>OCR text (what the LLM saw)</summary><pre>{_e(out['ocr_text'])}</pre></details>")
        status += (f'<p class="time">OCR {out["ocr_seconds"]} s + LLM {out["llm_seconds"]} s, '
                   f'{out["attempts"]} attempt(s); {secs:.0f} s in total on CPU</p>')
    return (f'<section><h2>{_e(rec["label"])}</h2><div class="row">'
            f'<a href="{image_name}"><img src="{image_name}" alt="{_e(rec["label"])} photo"></a>'
            f'<div class="result">{status}{body}</div></div></section>')


def render(records: list[dict], out_dir: Path, commit: str = "") -> Path:
    """Write out_dir/index.html plus the sample photos."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cards = []
    for rec in records:
        name = rec["path"].name
        shutil.copy2(rec["path"], out_dir / name)
        cards.append(_card(rec, name))
    when = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    built = f"commit <code>{_e(commit[:7])}</code>, " if commit else ""
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Receipt OCR Agent: live demo</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#1f2328;line-height:1.5}}
header p{{max-width:780px}} section{{border-top:1px solid #d0d7de;padding:1.2rem 0}}
.row{{display:flex;gap:2rem;flex-wrap:wrap}} img{{width:330px;max-width:100%;border:1px solid #d0d7de;border-radius:6px}}
.result{{flex:1;min-width:300px}} table{{border-collapse:collapse;margin-bottom:.5rem}}
td,th{{border:1px solid #d0d7de;padding:.25rem .6rem;text-align:left}} td.n{{text-align:right;font-variant-numeric:tabular-nums}}
.ok{{color:#1a7f37;font-weight:600}} .bad{{color:#9a6700;font-weight:600}} .time,.note,footer{{color:#59636e;font-size:.9rem}}
pre{{background:#f6f8fa;padding:.6rem;overflow:auto;font-size:.85rem}} h4{{margin:.8rem 0 .3rem}}
</style></head><body>
<header><h1>Receipt OCR Agent: live demo</h1>
<p>Photo → PaddleOCR → local LLM (qwen3:4b via Ollama) → JSON, with arithmetic checks and retries.
Every result below was produced by the real pipeline, run live on a GitHub Actions CPU machine (no GPU)
when this page was deployed ({built}{when}). On a 4 GB laptop GPU it takes about 10 s per receipt.</p>
<p>To read your own receipts, run it on your computer: <a href="{REPO_URL}">GitHub repository</a>.</p></header>
{"".join(cards)}
<footer><p>Sample photos: CORD v2 validation split (Park et al., 2019), CC BY 4.0.</p></footer>
</body></html>
"""
    index = out_dir / "index.html"
    index.write_text(page, encoding="utf-8")
    return index


def build_site(out_dir: Path, examples_dir: Path, ocr_device: str = "cpu", commit: str = "") -> Path:
    from .pipeline import Pipeline
    pipe = Pipeline(ocr_device=ocr_device, llm_options={})   # CPU machine: Ollama's default placement
    records = read_samples(sorted(examples_dir.glob("*.jpg")), pipe)
    if all("error" in r["out"] for r in records):
        raise SystemExit("every sample failed: not publishing")
    return render(records, out_dir, commit)
