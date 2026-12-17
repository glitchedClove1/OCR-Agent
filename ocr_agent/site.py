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
SAMPLE_LABELS = {"simple": "Simple receipt", "tax": "Receipt with tax", "service": "Receipt with service charge and tax"}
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


# Headline results from the README (final test run, CORD v2 test split, 100 receipts).
STATS = [("89 %", "total correct"), ("96 %", "tax correct"), ("0.68", "line-item F1"),
         ("9.8 s", "per receipt on a 4 GB laptop GPU")]
STEPS = [("Photo", "any phone picture"), ("PaddleOCR", "PP-OCRv5 mobile"), ("qwen3:4b", "local LLM via Ollama"),
         ("Python checks", "retry if amounts don't add up"), ("JSON", "items, tax, total…")]


def _card(rec: dict, image_name: str) -> str:
    out, secs = rec["out"], rec["seconds"]
    chips, body = "", ""
    if "error" in out:
        badge = f'<span class="badge err">Error</span><p class="why">{_e(out["error"])}</p>'
    elif out.get("receipt") is None:
        badge = ('<span class="badge warn">No answer</span>'
                 f'<p class="why">{_e("; ".join(out.get("check_errors", [])) or "No valid answer.")}</p>')
    else:
        r = out["receipt"]
        if out["checks_passed"]:
            badge = '<span class="badge ok">✓ The amounts add up</span>'
        else:
            errs = "".join(f"<li>{_e(x)}</li>" for x in out["check_errors"])
            badge = ('<span class="badge warn">⚠ The amounts don\'t add up: check by hand</span>'
                     f'<ul class="why">{errs}</ul>')
        chips = (f'<div class="chips"><span>OCR {out["ocr_seconds"]:.1f} s</span><span>LLM {out["llm_seconds"]:.1f} s</span>'
                 f'<span>{out["attempts"]} attempt{"s" if out["attempts"] != 1 else ""}</span>'
                 f'<span>{secs:.0f} s on CPU</span></div>')
        notes = []
        if out.get("amount_corrections"):
            notes.append("Corrected from the printed text: " + _e("; ".join(out["amount_corrections"])))
        if out.get("not_found_on_receipt"):
            notes.append("Not found on the receipt: " + _e(", ".join(map(str, out["not_found_on_receipt"]))))
        items = "".join(f"<tr><td>{_e(i['name'])}</td><td class=n>{'–' if i['count'] is None else _e(i['count'])}</td>"
                        f"<td class=n>{_amount(i['price'])}</td></tr>" for i in r.get("items", []))
        amounts = "".join(f'<div class="kv{" total" if k == "total" else ""}"><span>{k}</span>'
                          f"<b>{_amount(r[k])}</b></div>" for k in AMOUNTS if r.get(k) is not None)
        body = ("".join(f'<p class="note">{n}</p>' for n in notes) +
                f'<h4>Items</h4><table><thead><tr><th>item</th><th class=n>count</th><th class=n>price</th></tr>'
                f"</thead><tbody>{items}</tbody></table>"
                f'<h4>Amounts</h4><div class="amounts">{amounts}</div>'
                f"<details><summary>JSON output</summary><pre>{_e(json.dumps(r, indent=2, ensure_ascii=False))}</pre></details>"
                f"<details><summary>OCR text (what the LLM saw)</summary><pre>{_e(out['ocr_text'])}</pre></details>")
    return (f'<article class="card"><a class="photo" href="{image_name}">'
            f'<img src="{image_name}" alt="{_e(rec["label"])} photo" loading="lazy"></a>'
            f'<div class="result"><h3>{_e(rec["label"])}</h3>{badge}{chips}{body}</div></article>')


CSS = """
:root{--bg:#f4f6fb;--card:#fff;--text:#1d2433;--muted:#5d6779;--line:#e3e7ef;--accent:#4f46e5;--accent2:#0ea5e9;
--ok:#15803d;--okbg:#dcfce7;--warn:#a16207;--warnbg:#fef3c7;--err:#b91c1c;--errbg:#fee2e2;--code:#f6f8fb}
@media (prefers-color-scheme:dark){:root{--bg:#0f141c;--card:#171e29;--text:#e6e9ef;--muted:#9aa4b4;--line:#2a3343;
--code:#111823;--okbg:#14321f;--ok:#4ade80;--warnbg:#3a2e0d;--warn:#fbbf24;--errbg:#3b1515;--err:#f87171}}
*{box-sizing:border-box}
body{margin:0;font-family:Inter,system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--bg);color:var(--text);line-height:1.55}
.wrap{max-width:1100px;margin:0 auto;padding:0 1.25rem}
header{background:linear-gradient(135deg,#1e1b4b 0%,#3730a3 55%,#0369a1 100%);color:#fff;padding:3rem 0 5.5rem}
header .tag{display:inline-block;font-size:.8rem;letter-spacing:.06em;text-transform:uppercase;background:rgba(255,255,255,.14);
padding:.25rem .7rem;border-radius:999px}
header h1{font-size:clamp(2rem,4vw,2.8rem);margin:.8rem 0 .4rem;line-height:1.15}
header p{max-width:720px;color:#dbe4ff;margin:.3rem 0}
.buttons{margin-top:1.4rem;display:flex;gap:.7rem;flex-wrap:wrap}
.btn{color:#1e1b4b;background:#fff;text-decoration:none;font-weight:600;padding:.55rem 1.1rem;border-radius:8px}
.btn.ghost{background:transparent;color:#fff;border:1px solid rgba(255,255,255,.45)}
.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;box-shadow:0 10px 30px rgba(15,23,42,.08);padding:1.4rem}
.lift{margin-top:-3.5rem}
.steps{display:flex;align-items:stretch;gap:.4rem;flex-wrap:wrap}
.step{flex:1;min-width:140px;background:var(--code);border:1px solid var(--line);border-radius:10px;padding:.7rem .8rem}
.step b{display:block}.step small{color:var(--muted)}
.arrow{align-self:center;color:var(--accent);font-weight:700}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.9rem;margin-top:1.1rem}
.stat{border-radius:10px;padding:.9rem 1rem;background:linear-gradient(135deg,rgba(79,70,229,.10),rgba(14,165,233,.10));border:1px solid var(--line)}
.stat b{font-size:1.7rem;display:block;color:var(--accent)}.stat span{color:var(--muted);font-size:.9rem}
.caption{color:var(--muted);font-size:.85rem;margin:.8rem 0 0}
h2{margin:2.6rem 0 .3rem}.lead{color:var(--muted);margin:0 0 1.2rem;max-width:760px}
.card{display:grid;grid-template-columns:300px 1fr;gap:1.6rem;background:var(--card);border:1px solid var(--line);border-radius:14px;
box-shadow:0 6px 20px rgba(15,23,42,.06);padding:1.3rem;margin-bottom:1.3rem}
@media (max-width:760px){.card{grid-template-columns:1fr}}
.photo img{width:100%;border-radius:10px;border:1px solid var(--line);display:block}
.result h3{margin:0 0 .6rem;font-size:1.25rem}
.badge{display:inline-block;font-weight:600;padding:.3rem .75rem;border-radius:999px;font-size:.92rem}
.badge.ok{background:var(--okbg);color:var(--ok)}.badge.warn{background:var(--warnbg);color:var(--warn)}
.badge.err{background:var(--errbg);color:var(--err)}
.why{color:var(--warn);font-size:.9rem;margin:.5rem 0 0;padding-left:1.1rem}
.chips{display:flex;gap:.4rem;flex-wrap:wrap;margin:.7rem 0 .2rem}
.chips span{font-size:.8rem;color:var(--muted);border:1px solid var(--line);border-radius:6px;padding:.1rem .5rem}
h4{margin:1rem 0 .4rem;font-size:.8rem;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}
table{border-collapse:collapse;width:100%;font-size:.95rem}
th{text-align:left;font-weight:600;color:var(--muted);border-bottom:2px solid var(--line);padding:.35rem .5rem}
td{border-bottom:1px solid var(--line);padding:.35rem .5rem}.n{text-align:right;font-variant-numeric:tabular-nums}
.amounts{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:.5rem}
.kv{display:flex;justify-content:space-between;border:1px solid var(--line);border-radius:8px;padding:.4rem .7rem;font-variant-numeric:tabular-nums}
.kv span{color:var(--muted)}.kv.total{border-color:var(--accent);background:rgba(79,70,229,.08)}
.note{font-size:.88rem;color:var(--muted)}
details{margin-top:.8rem;border:1px solid var(--line);border-radius:8px;padding:.4rem .8rem}
summary{cursor:pointer;font-weight:600;font-size:.9rem}
pre{background:var(--code);border-radius:6px;padding:.7rem;overflow:auto;font-size:.82rem}
footer{color:var(--muted);font-size:.88rem;padding:2rem 0 3rem;border-top:1px solid var(--line);margin-top:2rem}
footer a,.lead a{color:var(--accent)}
"""


def render(records: list[dict], out_dir: Path, commit: str = "") -> Path:
    """Write out_dir/index.html plus the sample photos."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cards = []
    for rec in records:
        name = rec["path"].name
        shutil.copy2(rec["path"], out_dir / name)
        cards.append(_card(rec, name))
    when = datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC")
    built = f" (commit <code>{_e(commit[:7])}</code>)" if commit else ""
    steps = '<span class="arrow">→</span>'.join(f'<div class="step"><b>{a}</b><small>{b}</small></div>' for a, b in STEPS)
    stats = "".join(f'<div class="stat"><b>{v}</b><span>{k}</span></div>' for v, k in STATS)
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Receipt OCR: live demo</title>
<meta name="description" content="Receipt photo to checked JSON with PaddleOCR and a local LLM: live results.">
<style>{CSS}</style></head><body>
<header><div class="wrap">
<span class="tag">Live demo · LLM pipeline · runs fully offline</span>
<h1>Receipt OCR</h1>
<p>Turns a photo of a shop receipt into clean JSON (items, subtotal, tax, total, cash, change), and checks its
own arithmetic before answering. Everything runs locally on a 4 GB laptop GPU, with no cloud API.</p>
<div class="buttons"><a class="btn" href="{REPO_URL}">View on GitHub</a>
<a class="btn ghost" href="{REPO_URL}/blob/main/docs/methodology.md">How it was built and measured</a></div>
</div></header>
<main class="wrap">
<div class="panel lift"><div class="steps">{steps}</div>
<div class="stats">{stats}</div>
<p class="caption">Results on the held-out test split of CORD v2 (100 real receipt photos), end to end.</p></div>
<h2>Sample receipts, read live</h2>
<p class="lead">Each receipt below was read by the real pipeline on a GitHub Actions machine with only a CPU,
the last time this page was deployed: {when}{built}. That's why it is slower than on a GPU. When the
amounts don't add up, the receipt is flagged for a person to check instead of being trusted.</p>
{"".join(cards)}
</main>
<footer><div class="wrap">Built by Momtez Fadhloun · <a href="{REPO_URL}">source code</a> (MIT) ·
sample photos from CORD v2 (Park et al., 2019), CC BY 4.0.</div></footer>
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
