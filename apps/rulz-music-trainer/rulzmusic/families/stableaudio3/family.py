"""The Stable Audio 3 family: the three base models, their licence, where the files are, and SAME as the codec."""
from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from ...core.stage import Family
from .stage import (DOWNSAMPLING, LATENT_CHANNELS, SAMPLE_RATE, TEXT_FOLDER, VARIANTS, SA3Files, SA3Settings,
                    StableAudio3Stage, resolve_device)

REPOS = {v: f"stabilityai/stable-audio-3-{v}" for v in VARIANTS}
LABELS = {"small-music-base": "Small (music)", "small-sfx-base": "Small (sound effects)", "medium-base": "Medium"}
# Everything a base repo holds except svd_bases.pt (only the lora-xs adapters need it)
ALLOW_PATTERNS = ("model.safetensors", "model_config.json", "LICENSE.md", "LICENSE_GEMMA.md", "NOTICE", "README.md",
                  f"{TEXT_FOLDER}/*")

LICENSE_NAME = "Stability AI Community License"
LICENSE_URL = "https://stability.ai/license"
REGISTER_URL = "https://stability.ai/community-license"
ENTERPRISE_URL = "https://stability.ai/enterprise"
USE_POLICY_URL = "https://stability.ai/use-policy"
GEMMA_URL = "https://ai.google.dev/gemma/terms"
POWERED_BY = "Powered by Stability AI"
# The attribution sentence of LICENSE.md section IV.a, character for character (the file has two spaces after ©)
LICENSE_NOTICE = ("This Stability AI Model is licensed under the Stability AI Community License, Copyright ©  "
                  "Stability AI Ltd. All Rights Reserved")
GEMMA_NOTICE = "Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms"
NOTICE_TEXT = f"{LICENSE_NOTICE}\n\n{POWERED_BY}\n\n{GEMMA_NOTICE}\n"
CHANGED_TEXT = ("Changed: a LoRA (adapter) trained with RulZ Music Trainer on the user's own audio; the base model files "
                "are unchanged.")


class LicenseNotAccepted(PermissionError):
    """Stable Audio 3 is used only after the licence was confirmed in the WebUI."""


def _setting(cfg: Any, name: str, default: Any = None) -> Any:
    value = cfg.get(name) if isinstance(cfg, dict) else getattr(cfg, name, None)
    return default if value is None else value


def redirect_text_encoder(model_config: dict, text_dir: Path) -> dict:
    """A copy of model_config.json with the T5Gemma conditioner loading from `text_dir`. The base configs point it at
    the tuned repo, which is gated; its `t5gemma-b-b-ul2` folder is in the base repo too, so the gate is never
    needed."""
    config = copy.deepcopy(model_config)
    for entry in config["model"]["conditioning"]["configs"]:
        if entry.get("type") == "t5gemma":
            entry["config"].pop("repo_id", None)
            entry["config"].pop("subfolder", None)
            entry["config"]["model_path"] = str(text_dir)
    return config


def files_in(folder: str | Path, variant: str) -> SA3Files:
    """The SA3Files of a base model's local folder (model.safetensors, model_config.json, LICENSE.md and the
    t5gemma-b-b-ul2 folder must be there)."""
    root = Path(folder)
    missing = [n for n in ("model.safetensors", "model_config.json", "LICENSE.md", TEXT_FOLDER)
               if not (root / n).exists()]
    if missing:
        raise FileNotFoundError(f"Stable Audio 3 folder {root} lacks {', '.join(missing)}")
    config_path = root / "model_config.json"
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    text_dir = root / TEXT_FOLDER
    return SA3Files(variant, root, config_path, root / "model.safetensors", text_dir, root / "LICENSE.md",
                    redirect_text_encoder(raw, text_dir))


class StableAudio3Codec:
    """SAME (SAME-S for Small, SAME-L for Medium): 44.1 kHz stereo <-> latents [B, T, 256] at 4096x downsampling.
    Loaded from the pretransform tensors of model.safetensors only (the official load_autoencoder), in float32."""

    sample_rate = SAMPLE_RATE
    channels = 2
    latent_rate = SAMPLE_RATE / DOWNSAMPLING
    latent_channels = LATENT_CHANNELS

    def __init__(self, config_path: str | Path | None = None, ckpt_path: str | Path | None = None,
                 device: str = "auto", autoencoder: torch.nn.Module | None = None, chunked: bool | None = None) -> None:
        self.config_path = None if config_path is None else Path(config_path)
        self.ckpt_path = None if ckpt_path is None else Path(ckpt_path)
        self.device_name = device
        self._autoencoder = autoencoder
        if chunked is None and self.config_path is not None and self.config_path.is_file():
            config = json.loads(self.config_path.read_text(encoding="utf-8"))
            chunked = bool(config["model"]["pretransform"].get("chunked", False))
        # the config's pretransform "chunked" (true for all three base models): how the official AutoencoderPretransform
        # encodes the training audio of train_lora.py --data_dir, and how the official sampler decodes
        self.chunked = bool(chunked)

    @property
    def autoencoder(self) -> torch.nn.Module:
        if self._autoencoder is None:
            if self.config_path is None or self.ckpt_path is None:
                raise RuntimeError("StableAudio3Codec has neither model files nor an autoencoder")
            from .vendor.loading_utils import load_autoencoder

            device = str(resolve_device(self.device_name))
            self._autoencoder = load_autoencoder(str(self.config_path), str(self.ckpt_path), device=device)
            self._autoencoder.eval().requires_grad_(False)
        elif self._offloaded:  # kept in system RAM by offload(): back to the device, no disk read
            self._autoencoder.to(str(resolve_device(self.device_name)))
        self._offloaded = False
        return self._autoencoder

    _offloaded = False

    def release(self) -> None:
        if self.ckpt_path is not None:
            self._autoencoder = None
            self._offloaded = False

    def offload(self) -> None:
        """Move SAME to system RAM, freeing its VRAM, without dropping it: the next encode or decode moves it back
        instead of reading model.safetensors again (render sets during training). Only for SAME loaded from model
        files; an autoencoder passed in stays where it is."""
        if self.ckpt_path is not None and self._autoencoder is not None:
            self._autoencoder.to("cpu")
            self._offloaded = True

    @torch.no_grad()
    def encode(self, wave: torch.Tensor, chunked: bool | None = None) -> torch.Tensor:
        """Audio [C, S] or [B, C, S] at 44.1 kHz -> latents [B, T, 256] float32 on the CPU, T = ceil(S / 4096): padded
        with silence to whole frames (preprocess_audio_list_for_encoder), then encoded as the official
        AutoencoderPretransform.encode does for training audio: chunked (128 frames, 32 overlapping, the last chunk
        anchored to the end) when the model config says so, which keeps memory flat whatever the song's length. The
        official pre_encode_dataset.py encodes whole songs instead (`chunked=False`), which needs memory growing with
        the length (about 27 GB for 4 minutes with SAME-L). Songs shorter than one chunk are encoded whole either way.
        SAME's encoder adds mask_noise * randn to its new tokens (SAME-L 0.001), so each encode is one random draw."""
        ae = self.autoencoder
        param = next(ae.parameters())
        audio = list(wave) if wave.ndim == 3 else [wave]
        batch = ae.preprocess_audio_list_for_encoder([a.float() for a in audio], [SAMPLE_RATE] * len(audio))
        latents = ae.encode_audio(batch.to(param.device, param.dtype), chunked=self.chunked if chunked is None
                                  else bool(chunked))
        return latents.float().cpu().transpose(1, 2)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Latents [B, T, 256] -> audio [B, 2, T * 4096] float32 on the CPU, clamped to [-1, 1]. Chunked (128 frames,
        32 overlapping) when the model config's pretransform says so, as the official sampler decodes."""
        ae = self.autoencoder
        param = next(ae.parameters())
        wave = ae.decode_audio(latents.transpose(1, 2).to(param.device, param.dtype), chunked=self.chunked)
        return wave.float().cpu().clamp(-1.0, 1.0)


class StableAudio3Family(Family):
    """Stable Audio 3 Small (music, sound effects) and Medium, base models: a rectified-flow DiT over SAME latents
    with T5Gemma text and a seconds_total condition. The acoustic stage trains a LoRA or DoRA-rows adapter on the DiT."""

    name = "stableaudio3"
    label = "Stable Audio 3"
    license_note = (f"Model weights: {LICENSE_NAME} ({LICENSE_URL}); text encoder: Gemma Terms of Use ({GEMMA_URL}); "
                    "model code MIT (vendored from github.com/Stability-AI/stable-audio-3). " + POWERED_BY + ".")
    gated = False
    variants = VARIANTS
    LICENSE_NAME = LICENSE_NAME
    LICENSE_URL = LICENSE_URL
    REGISTER_URL = REGISTER_URL
    GEMMA_URL = GEMMA_URL
    NOTICE_TEXT = NOTICE_TEXT
    POWERED_BY = POWERED_BY

    def __init__(self, settings: SA3Settings | None = None, files: SA3Files | None = None) -> None:
        self.settings = settings or SA3Settings()
        self.files = files
        self._make_stage()

    def _make_stage(self) -> None:
        f = self.files
        self.codec = StableAudio3Codec(None if f is None else f.config_path, None if f is None else f.ckpt_path,
                                       self.settings.device)
        self.stages = {"acoustic": StableAudio3Stage(self.settings, f, codec=self.codec)}

    def resolve(self, cfg: Any) -> SA3Files:
        """Local files for the variant in `cfg` (a dict or object with `variant`, `license_accepted`, and optionally
        `model_dir` or `hf_cache_dir`). Refused unless `license_accepted` is True. A `model_dir` is used as it is;
        otherwise the base repo is downloaded to the Hugging Face cache without svd_bases.pt. The T5Gemma
        conditioner is pointed at the repo's own t5gemma-b-b-ul2 folder (never at the gated tuned repo)."""
        if _setting(cfg, "license_accepted", False) is not True:
            raise LicenseNotAccepted(f"Stable Audio 3 is under the {LICENSE_NAME} ({LICENSE_URL}): accept it in the "
                                     "WebUI before the model is downloaded or used")
        variant = _setting(cfg, "variant", self.settings.variant)
        if variant not in self.variants:
            raise ValueError(f"variant must be one of {', '.join(self.variants)}, not {variant!r}")
        folder = _setting(cfg, "model_dir")
        if folder is None:
            from huggingface_hub import snapshot_download

            folder = snapshot_download(REPOS[variant], allow_patterns=list(ALLOW_PATTERNS),
                                       cache_dir=_setting(cfg, "hf_cache_dir"))
        return files_in(folder, variant)

    def configure(self, cfg: Any) -> SA3Files:
        """Resolve the files and give the stage and codec their paths."""
        files = self.files = self.resolve(cfg)
        self.settings = replace(self.settings, variant=files.variant)
        self._make_stage()
        return files


def local_files(model: dict, variant: str) -> SA3Files:
    """The files of a run's base model that are already on this PC (its `model_dir`, else the Hugging Face cache),
    without downloading anything: Keep uses this after the run was trained."""
    folder = model.get("model_dir")
    if folder is None:
        from huggingface_hub import snapshot_download

        folder = snapshot_download(REPOS[variant], allow_patterns=list(ALLOW_PATTERNS),
                                   cache_dir=model.get("hf_cache_dir"), local_files_only=True)
    return files_in(folder, variant)
