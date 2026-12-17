import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run(code: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True)


def test_print_utf8_survives_redirected_output():
    """Plan F1: OCR text like '出' crashed `extract` when its output went to a file or pipe on Windows."""
    r = _run("from ocr_agent.__main__ import _print_utf8; _print_utf8('Total 15,000 \u51fa')")
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    assert "出".encode("utf-8") in r.stdout
