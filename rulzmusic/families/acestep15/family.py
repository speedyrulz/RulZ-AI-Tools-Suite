"""The ACE-Step 1.5 family: where its model files are, how audio becomes latents and back, and its stages."""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils.weight_norm import WeightNorm

from ...core.config import setting
from ...core.stage import Family
from .stage import (LATENT_RATE, SAMPLE_RATE, VARIANTS, AceStepAcousticStage, AceStepFiles, AceStepSettings,
                    resolve_device, torch_dtype)

MAIN_REPO = "ACE-Step/Ace-Step1.5"
# The 2B turbo model is a folder of MAIN_REPO (DIT_FOLDERS["turbo"]); every other variant has a repo of its own. The XL
# repos hold the weights in four float32 shards (about 20 GB) next to config.json and silence_latent.pt.
DIT_REPOS = {"base": "ACE-Step/acestep-v15-base", "sft": "ACE-Step/acestep-v15-sft",
             "xl-base": "ACE-Step/acestep-v15-xl-base", "xl-sft": "ACE-Step/acestep-v15-xl-sft",
             "xl-turbo": "ACE-Step/acestep-v15-xl-turbo"}
DIT_FOLDERS = {"base": "", "sft": "", "turbo": "acestep-v15-turbo", "xl-base": "", "xl-sft": "", "xl-turbo": ""}
DIT_PATTERNS = ("config.json", "model.safetensors", "model-*.safetensors", "model.safetensors.index.json",
                "silence_latent.pt")
VAE_FOLDER = "vae"
TEXT_FOLDER = "Qwen3-Embedding-0.6B"
CHUNK_SECONDS = 30
OVERLAP_SAMPLES = 96000  # 2 s at 48 kHz, as in ACE-Step's tiled_vae_encode
HOP = int(SAMPLE_RATE // LATENT_RATE)  # 1920 audio samples per latent frame


def _need(folder: Path, names: tuple[str, ...], what: str) -> Path:
    missing = [n for n in names if not (folder / n).exists()]
    if missing:
        raise FileNotFoundError(f"{what} folder {folder} lacks {', '.join(missing)}")
    return folder


class AceStepCodec:
    """The Oobleck VAE (diffusers AutoencoderOobleck): 48 kHz stereo <-> latents [B, T, 64] at 25 frames per second."""

    sample_rate = SAMPLE_RATE
    channels = 2

    def __init__(self, vae_dir: str | Path | None = None, dtype: str = "bfloat16", device: str = "auto",
                 vae: torch.nn.Module | None = None) -> None:
        self.vae_dir = None if vae_dir is None else Path(vae_dir)
        self.dtype_name, self.device_name = dtype, device
        self._vae = vae

    @property
    def vae(self) -> torch.nn.Module:
        if self._vae is None:
            if self.vae_dir is None:
                raise RuntimeError("AceStepCodec has neither a vae_dir nor a vae")
            from diffusers import AutoencoderOobleck

            self._vae = AutoencoderOobleck.from_pretrained(str(self.vae_dir), torch_dtype=torch_dtype(self.dtype_name))
            self._vae.to(resolve_device(self.device_name)).eval()
        elif self._offloaded:  # kept in system RAM by offload(): back to the device, no disk read
            self._vae.to(resolve_device(self.device_name))
        self._offloaded = False
        return self._vae

    _offloaded = False

    def release(self) -> None:
        if self.vae_dir is not None:
            self._vae = None
            self._offloaded = False

    def offload(self) -> None:
        """Move the VAE to system RAM, freeing its VRAM, without dropping it: the next encode or decode moves it back
        instead of reading it from disk again (render sets during training). Only for a VAE loaded from `vae_dir`; one
        passed in stays where it is."""
        if self.vae_dir is None or self._vae is None or self._offloaded:
            return
        self._offloaded = True
        self._vae.to("cpu")
        # diffusers' Oobleck uses the old weight_norm hook: each forward leaves the computed weight as a plain tensor
        # attribute, which .to() does not move (about half the VAE would stay in VRAM). The next forward replaces it.
        for module in self._vae.modules():
            for hook in module._forward_pre_hooks.values():
                if isinstance(hook, WeightNorm):
                    setattr(module, hook.name, getattr(module, hook.name).detach().to("cpu"))

    @torch.no_grad()
    def encode(self, wave: torch.Tensor, chunk_seconds: float = CHUNK_SECONDS, overlap: int = OVERLAP_SAMPLES,
               deterministic: bool = False) -> torch.Tensor:
        """Audio [B, C, S] (or [C, S]) -> latents [B, T, 64] float32 on the CPU, in overlapping chunks that are
        trimmed and joined (ACE-Step's tiled_vae_encode, MIT). `deterministic` takes the distribution's mode
        instead of a sample."""
        if wave.ndim == 2:
            wave = wave.unsqueeze(0)
        vae = self.vae
        device, dtype = next(vae.parameters()).device, next(vae.parameters()).dtype

        def run(chunk: torch.Tensor) -> torch.Tensor:
            dist = vae.encode(chunk.to(device, dtype=dtype)).latent_dist
            return (dist.mode() if deterministic else dist.sample()).float().cpu()

        chunk_size = int(chunk_seconds * self.sample_rate)
        total = wave.shape[-1]
        if total <= chunk_size:
            return run(wave).transpose(1, 2)
        stride = chunk_size - 2 * overlap
        if stride <= 0:
            raise ValueError(f"chunk of {chunk_size} samples must exceed twice the overlap ({overlap})")
        if stride % HOP or overlap % HOP:
            raise ValueError(f"chunk stride ({stride}) and overlap ({overlap}) must be multiples of the VAE hop ({HOP} "
                             "samples), so chunk joins fall on whole latent frames")
        pieces: list[torch.Tensor] = []
        for i in range(math.ceil(total / stride)):
            core_start, core_end = i * stride, min(i * stride + stride, total)
            win_start, win_end = max(0, core_start - overlap), min(total, core_end + overlap)
            latent = run(wave[:, :, win_start:win_end])
            # exact integer frame indices: win_start is a multiple of the hop; a partial last hop is one frame
            first = (core_start - win_start) // HOP
            last = -(-(core_end - win_start) // HOP)
            pieces.append(latent[:, :, first:last])
        return torch.cat(pieces, dim=-1).transpose(1, 2)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Latents [B, T, 64] -> audio [B, 2, S] float32 on the CPU, clamped to [-1, 1]."""
        vae = self.vae
        param = next(vae.parameters())
        wave = vae.decode(latents.transpose(1, 2).to(param.device, param.dtype)).sample
        return wave.float().cpu().clamp(-1.0, 1.0)


class AceStep15Family(Family):
    """ACE-Step 1.5 (2B and XL): flow-matching DiT over 64-channel latents; the acoustic stage trains an adapter on its
    decoder. Widths and layer counts are never assumed here: they come from each variant's config.json."""

    name = "acestep15"
    label = "ACE-Step 1.5"
    license_note = "Model weights MIT; model code Apache-2.0 (vendored from the official Hugging Face repositories)."
    gated = False
    variants = VARIANTS

    def __init__(self, settings: AceStepSettings | None = None, files: AceStepFiles | None = None) -> None:
        self.settings = settings or AceStepSettings()
        self.files = files
        self.codec = AceStepCodec(None if files is None else files.vae_dir, self.settings.vae_dtype,
                                  self.settings.device)
        self.stages = {"acoustic": AceStepAcousticStage(self.settings, files, codec=self.codec)}

    def resolve(self, cfg: Any) -> AceStepFiles:
        """Local files for the variant in `cfg` (a dict or object with `variant`, and optionally `dit_dir`, `vae_dir`,
        `text_encoder_dir`, `hf_cache_dir`). A folder that is not given comes from the Hugging Face cache, downloading
        only the needed files there."""
        variant = setting(cfg, "variant", self.settings.variant)
        if variant not in self.variants:
            raise ValueError(f"variant must be one of {self.variants}, not {variant!r}")
        cache_dir = setting(cfg, "hf_cache_dir")
        dit_dir, vae_dir = setting(cfg, "dit_dir"), setting(cfg, "vae_dir")
        text_dir = setting(cfg, "text_encoder_dir")
        main_root: Path | None = None

        def main_repo(patterns: list[str]) -> Path:
            nonlocal main_root
            from huggingface_hub import snapshot_download

            main_root = Path(snapshot_download(MAIN_REPO, allow_patterns=patterns, cache_dir=cache_dir))
            return main_root

        if dit_dir is None:
            if variant == "turbo":
                dit_dir = main_repo([f"{DIT_FOLDERS['turbo']}/{p}" for p in DIT_PATTERNS]) / DIT_FOLDERS["turbo"]
            else:
                from huggingface_hub import snapshot_download

                dit_dir = snapshot_download(DIT_REPOS[variant], allow_patterns=list(DIT_PATTERNS), cache_dir=cache_dir)
        if vae_dir is None:
            vae_dir = main_repo([f"{VAE_FOLDER}/*"]) / VAE_FOLDER
        if text_dir is None:
            text_dir = main_repo([f"{TEXT_FOLDER}/*"]) / TEXT_FOLDER
        dit_dir = _need(Path(dit_dir), ("config.json",), "DiT")
        if not (dit_dir / "model.safetensors").exists() and not (dit_dir / "model.safetensors.index.json").exists():
            raise FileNotFoundError(f"DiT folder {dit_dir} has no model.safetensors")
        silence = _need(dit_dir, ("silence_latent.pt",), "DiT") / "silence_latent.pt"
        return AceStepFiles(variant, dit_dir, _need(Path(vae_dir), ("config.json",), "VAE"),
                            _need(Path(text_dir), ("config.json",), "text encoder"), silence)

    def configure(self, cfg: Any) -> AceStepFiles:
        """Resolve the files and give the acoustic stage and codec their paths."""
        files = self.files = self.resolve(cfg)
        self.settings = replace(self.settings, variant=files.variant)
        self.codec = AceStepCodec(files.vae_dir, self.settings.vae_dtype, self.settings.device)
        self.stages = {"acoustic": AceStepAcousticStage(self.settings, files, codec=self.codec)}
        return files

