"""The static demo page: warm-up records -> HTML."""
from PIL import Image

from ocr_agent import site

RECEIPT = {"merchant": None, "date": None, "items": [{"name": "KOPI <hot>", "count": 2, "price": 19000}],
           "subtotal": None, "tax": None, "service": None, "discount": None, "total": 19000, "cash": 20000,
           "change": 1000}


class FakePipe:
    def __init__(self, outs):
        self.outs = list(outs)

    def read(self, image):
        out = self.outs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def ok(passed=True):
    return {"ocr_seconds": 1.0, "llm_seconds": 2.0, "attempts": 1, "ocr_text": "KOPI 19,000\nTOTAL 19,000",
            "receipt": RECEIPT, "checks_passed": passed, "check_errors": [] if passed else ["cash 1 - total 2 = -1"]}


def samples(tmp_path, names):
    for n in names:
        Image.new("RGB", (10, 10)).save(tmp_path / n)
    return [tmp_path / n for n in names]


def test_page_shows_each_sample(tmp_path):
    paths = samples(tmp_path, ["cord_val_000_simple.jpg", "cord_val_085_tax.jpg"])
    records = site.read_samples(paths, FakePipe([ok(True), ok(False)]))
    page = site.render(records, tmp_path / "site", commit="abcdef123").read_text(encoding="utf-8")
    assert "Simple receipt" in page and "Receipt with tax" in page
    assert "The amounts add up" in page and "don't add up" in page and "cash 1 - total 2" in page
    assert "19,000" in page and "KOPI &lt;hot&gt;" in page          # values shown, HTML escaped
    assert "abcdef1" in page and (tmp_path / "site" / "cord_val_085_tax.jpg").is_file()
    assert "<input" not in page                                     # no uploads


def test_failed_sample_is_shown_not_fatal(tmp_path):
    paths = samples(tmp_path, ["a_simple.jpg", "b_tax.jpg"])
    records = site.read_samples(paths, FakePipe([RuntimeError("ollama down"), ok()]))
    page = site.render(records, tmp_path / "site").read_text(encoding="utf-8")
    assert "RuntimeError: ollama down" in page and "The amounts add up" in page
