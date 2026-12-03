"""Download only config.json of each family's real repo into spikes/seam/configs/ (no weights).

Rerun: CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python spikes/seam/fetch_configs.py
"""
from __future__ import annotations

import json
import pathlib
import shutil

from huggingface_hub import hf_hub_download

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "configs"

REPOS = {
    "qwen3_8b": "Qwen/Qwen3-8B",
    "gemma4_31b": "google/gemma-4-31B",
    "gemma4_12b": "google/gemma-4-12B",
    "gemma4_e2b": "google/gemma-4-E2B",
    "granite41_8b": "ibm-granite/granite-4.1-8b",
    "qwen36_27b": "Qwen/Qwen3.6-27B",
    "qwen36_35b_a3b": "Qwen/Qwen3.6-35B-A3B",
    "gemma4_26b_a4b": "google/gemma-4-26B-A4B",
}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for key, repo in REPOS.items():
        try:
            p = hf_hub_download(repo, "config.json")
        except Exception as e:  # gated or missing
            print(f"{key}: {repo}: FAILED {type(e).__name__}: {e}")
            continue
        dst = OUT / f"{key}.json"
        shutil.copyfile(p, dst)
        cfg = json.loads(dst.read_text(encoding="utf-8"))
        print(f"{key}: {repo}: model_type={cfg.get('model_type')} architectures={cfg.get('architectures')}")


if __name__ == "__main__":
    main()
