"""Download the CORD v2 benchmark (2.2 GB, CC BY 4.0) into data/cord-v2/, where ocr_agent.data looks for it.

    python scripts/download_cord.py

Only needed to reproduce the benchmark numbers; `python -m ocr_agent extract` and the demo don't need it.
Same command that fetched the copy used for every result in this repo (2026-11-30).
"""
from pathlib import Path

from huggingface_hub import snapshot_download

TARGET = Path(__file__).resolve().parent.parent / "data" / "cord-v2"

if __name__ == "__main__":
    snapshot_download("naver-clova-ix/cord-v2", repo_type="dataset", local_dir=TARGET)
    print(f"CORD v2 saved in {TARGET}")
