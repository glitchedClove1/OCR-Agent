from PIL import Image

from ocr_agent import demo


class FakePipe:
    def __init__(self, passed):
        self.passed = passed

    def read(self, image):
        return {"ocr_seconds": 1.0, "llm_seconds": 2.0, "attempts": 1, "ocr_text": "KOPI 9,500\nTOTAL 9,500",
                "checks_passed": self.passed, "check_errors": [] if self.passed else ["cash 1 - total 2 = -1"],
                "receipt": {"items": [{"name": "KOPI", "count": None, "price": 9500}], "subtotal": None,
                            "tax": None, "service": None, "discount": None, "total": 9500, "cash": None,
                            "change": None}}


def test_analyse_formats_tables(monkeypatch):
    monkeypatch.setattr(demo, "_pipe", FakePipe(True))
    status, items, amounts, js, ocr = demo.analyse(Image.new("RGB", (10, 10)))
    assert "add up" in status and "don't" not in status
    assert items == [["KOPI", "", "9,500"]]
    assert amounts == [["total", "9,500"]]
    assert js["total"] == 9500 and "TOTAL" in ocr


def test_analyse_flags_failed_checks(monkeypatch):
    monkeypatch.setattr(demo, "_pipe", FakePipe(False))
    status, *_ = demo.analyse(Image.new("RGB", (10, 10)))
    assert "don't add up" in status and "cash 1" in status


def test_analyse_without_image():
    assert "Upload" in demo.analyse(None)[0]


def test_analyse_no_receipt_text(monkeypatch):
    class Empty:
        def read(self, image):
            return {"ocr_seconds": 0.5, "llm_seconds": 0.0, "attempts": 0, "ocr_text": "",
                    "checks_passed": False, "check_errors": ["No receipt text found: the OCR read no numbers."],
                    "receipt": None}
    monkeypatch.setattr(demo, "_pipe", Empty())
    status, items, amounts, js, ocr = demo.analyse(Image.new("RGB", (10, 10)))
    assert "No receipt text" in status and items == [] and js is None


def test_warm_up_reads_every_sample(monkeypatch, tmp_path):
    monkeypatch.setattr(demo, "_pipe", FakePipe(True))
    paths = []
    for name in ("cord_val_000_simple.jpg", "cord_val_085_tax.jpg"):
        Image.new("RGB", (10, 10)).save(tmp_path / name)
        paths.append(tmp_path / name)
    cache = demo.warm_up(paths)
    assert list(cache) == ["Simple receipt", "Receipt with tax"]
    path, outputs, secs = cache["Receipt with tax"]
    assert path.endswith("085_tax.jpg") and "add up" in outputs[0] and secs >= 0


def test_hosted_demo_has_no_upload(monkeypatch, tmp_path):
    gr = __import__("pytest").importorskip("gradio")
    monkeypatch.setattr(demo, "_pipe", FakePipe(True))
    Image.new("RGB", (10, 10)).save(tmp_path / "x_simple.jpg")
    app = demo.build_hosted(demo.warm_up([tmp_path / "x_simple.jpg"]))
    images = [b for b in app.blocks.values() if isinstance(b, gr.Image)]
    assert images and all(not b.interactive for b in images)
