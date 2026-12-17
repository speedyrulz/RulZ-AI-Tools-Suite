"""The HeartMuLa family: HeartMuLa-oss-3B-happy-new-year, HeartCodec-oss-20260123 (decoder and quantizer),
HeartCodec-oss-encoder (training tokens) and HeartMuLaGen's tokenizer. All Apache-2.0; about 24.5 GB to download
(the 3B model is released in float32)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ...core.stage import Family
from .stage import HeartMuLaFiles, HeartMuLaSettings, HeartMuLaStage

MODEL_REPO = "HeartMuLa/HeartMuLa-oss-3B-happy-new-year"
CODEC_REPO = "HeartMuLa/HeartCodec-oss-20260123"
ENCODER_REPO = "HeartMuLa/HeartCodec-oss-encoder"
GEN_REPO = "HeartMuLa/HeartMuLaGen"
LICENSE_NAME = "Apache-2.0"
DOWNLOAD_GB = 24.5
# local folder names: heartlib's own ckpt layout (README) and the repo names
LOCAL = {"model": ("HeartMuLa-oss-3B", "HeartMuLa-oss-3B-happy-new-year"),
         "codec": ("HeartCodec-oss", "HeartCodec-oss-20260123"),
         "encoder": ("HeartCodec-oss-encoder",)}


def _setting(cfg: Any, name: str, default: Any = None) -> Any:
    value = cfg.get(name) if isinstance(cfg, dict) else getattr(cfg, name, None)
    return default if value is None else value


class HeartMuLaFamily(Family):
    name = "heartmula"
    label = "HeartMuLa"
    license_note = (f"Model weights and code: {LICENSE_NAME} (github.com/HeartMuLa/heartlib); model and codec code "
                    "adapted from heartlib.")
    gated = False
    variants = ("3b",)

    def __init__(self, settings: HeartMuLaSettings | None = None, files: HeartMuLaFiles | None = None) -> None:
        self.settings = settings or HeartMuLaSettings()
        self.files = files
        self.stages = {"acoustic": HeartMuLaStage(self.settings, files)}

    def resolve(self, cfg: Any, local_only: bool = False) -> HeartMuLaFiles:
        """`model_dir` laid out as heartlib's ckpt folder (HeartMuLa-oss-3B/, HeartCodec-oss/,
        HeartCodec-oss-encoder/, tokenizer.json), else the four Hugging Face repositories."""
        folder = _setting(cfg, "model_dir")
        if folder is not None:
            root = Path(folder)

            def find(kind: str) -> Path:
                for name in LOCAL[kind]:
                    if (root / name).is_dir():
                        return root / name
                raise FileNotFoundError(f"HeartMuLa folder {root} has no {' or '.join(LOCAL[kind])} folder")

            tok = root / "tokenizer.json"
            if not tok.is_file():
                raise FileNotFoundError(f"HeartMuLa folder {root} has no tokenizer.json")
            return HeartMuLaFiles(find("model"), find("codec"), find("encoder"), tok)
        from huggingface_hub import hf_hub_download, snapshot_download

        cache = _setting(cfg, "hf_cache_dir")

        def snap(repo: str) -> Path:
            return Path(snapshot_download(repo, cache_dir=cache, local_files_only=local_only,
                                          allow_patterns=["*.json", "*.safetensors"]))

        tok = Path(hf_hub_download(GEN_REPO, "tokenizer.json", cache_dir=cache, local_files_only=local_only))
        return HeartMuLaFiles(snap(MODEL_REPO), snap(CODEC_REPO), snap(ENCODER_REPO), tok)

    def configure(self, cfg: Any) -> HeartMuLaFiles:
        self.files = self.resolve(cfg)
        self.stages = {"acoustic": HeartMuLaStage(self.settings, self.files)}
        return self.files
