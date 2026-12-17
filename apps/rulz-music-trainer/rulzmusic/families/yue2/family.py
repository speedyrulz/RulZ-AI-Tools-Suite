"""The YuE2 family: YuE2-3B from the Comfy-Org repack (AR and NAR experts, VAE and tokenizer in one bf16 file), the
community audio tokenizer head and MERT-v2-FullSong for the training tokens. Weights CC BY-NC 4.0."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from ...core.stage import Family
from .stage import YuE2Files, YuE2Settings, YuE2Stage

CHECKPOINT_REPO = "Comfy-Org/YuE2"
CHECKPOINT_FILE = "checkpoints/yue2_3b_bf16.safetensors"
HEAD_REPO = "Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4"
MERT_REPO = "m-a-p/MERT-v2-FullSong"
LICENSE_NAME = "CC BY-NC 4.0"
LICENSE_URL = "https://huggingface.co/m-a-p/YuE2-3B"
DOWNLOAD_GB = 8.2  # the bf16 checkpoint 7.8 GB, MERT about 0.4 GB, the head 0.17 GB


class LicenseNotAccepted(PermissionError):
    """YuE2's weights are non-commercial: used only after that was confirmed."""


def _setting(cfg: Any, name: str, default: Any = None) -> Any:
    value = cfg.get(name) if isinstance(cfg, dict) else getattr(cfg, name, None)
    return default if value is None else value


class YuE2Family(Family):
    name = "yue2"
    label = "YuE2"
    license_note = (f"Model weights: {LICENSE_NAME}, non-commercial ({LICENSE_URL}); model code MIT, vendored from "
                    "ai-toolkit (github.com/ostris/ai-toolkit); training tokens from the community tokenizer head "
                    f"{HEAD_REPO} and {MERT_REPO}.")
    gated = False
    variants = ("3b",)

    def __init__(self, settings: YuE2Settings | None = None, files: YuE2Files | None = None) -> None:
        self.settings = settings or YuE2Settings()
        self.files = files
        self.stages = {"acoustic": YuE2Stage(self.settings, files)}

    def resolve(self, cfg: Any, local_only: bool = False) -> YuE2Files:
        """Local files: `model_dir` holding yue2_3b_bf16.safetensors (and optionally the head file), else the Hugging
        Face downloads. Refused unless `license_accepted` is True."""
        if _setting(cfg, "license_accepted", False) is not True:
            raise LicenseNotAccepted(f"YuE2's weights are under {LICENSE_NAME} (non-commercial): accept that in the "
                                     "WebUI before the model is downloaded or used")
        head_name = _setting(cfg, "tokenizer_head", self.settings.tokenizer_head)
        folder = _setting(cfg, "model_dir")
        cache = _setting(cfg, "hf_cache_dir")
        if folder is not None:
            root = Path(folder)
            ckpt = next((p for p in (root / "yue2_3b_bf16.safetensors", root / CHECKPOINT_FILE) if p.is_file()), None)
            if ckpt is None:
                raise FileNotFoundError(f"YuE2 folder {root} has no yue2_3b_bf16.safetensors")
            head = root / head_name
            if head.is_file():
                return YuE2Files(ckpt, head, MERT_REPO)
        else:
            from huggingface_hub import hf_hub_download

            ckpt = Path(hf_hub_download(CHECKPOINT_REPO, CHECKPOINT_FILE, cache_dir=cache, local_files_only=local_only))
        from huggingface_hub import hf_hub_download, snapshot_download

        head = Path(hf_hub_download(HEAD_REPO, head_name, cache_dir=cache, local_files_only=local_only))
        mert = snapshot_download(MERT_REPO, cache_dir=cache, local_files_only=local_only)
        return YuE2Files(Path(ckpt), head, mert)

    def configure(self, cfg: Any) -> YuE2Files:
        self.files = self.resolve(cfg)
        self.stages = {"acoustic": YuE2Stage(self.settings, self.files)}
        return self.files
