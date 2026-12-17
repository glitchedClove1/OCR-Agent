"""Deploy the public demo to a Hugging Face Space (Docker, free CPU tier).

    HF_TOKEN=hf_... python deploy/push_space.py <user>/<space-name>

Creates the Space if needed, uploads deploy/huggingface/ (Dockerfile, start.sh, Space README) plus the code,
sample photos and requirements, and Hugging Face rebuilds it. The GitHub Action "deploy-demo" runs this.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent


def stage(dest: Path) -> None:
    shutil.copytree(ROOT / "deploy" / "huggingface", dest, dirs_exist_ok=True)
    shutil.copytree(ROOT / "ocr_agent", dest / "ocr_agent", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "examples", dest / "examples")
    shutil.copy2(ROOT / "requirements.txt", dest)


def main() -> None:
    if len(sys.argv) != 2 or "/" not in sys.argv[1]:
        sys.exit(__doc__)
    space, token = sys.argv[1], os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set (a Hugging Face token with write access).")
    api = HfApi(token=token)
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp))
        api.upload_folder(folder_path=tmp, repo_id=space, repo_type="space", delete_patterns=["*"],
                          commit_message=f"Deploy {os.environ.get('GITHUB_SHA', 'local')[:7]}")
    print(f"Deployed: https://huggingface.co/spaces/{space} (Hugging Face is now rebuilding it)")


if __name__ == "__main__":
    main()
