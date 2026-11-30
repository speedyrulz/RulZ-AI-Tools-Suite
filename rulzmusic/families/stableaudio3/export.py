"""Export of a Stable Audio 3 adapter: four files written together.

- `<name>.safetensors`, the ComfyUI layout (ComfyUI's generic key path; its StableAudio3 model holds the DiT as
  `diffusion_model`): `diffusion_model.<module>.lora_A.weight` [r, in] and `.lora_B.weight` [out, r] in float16,
  `.alpha` (the LoRA alpha; ComfyUI scales by alpha / rank) and, for DoRA-rows, `.dora_scale` [out, 1] (Conv1d
  [out, 1, 1]) in float32, the shape that makes ComfyUI's weight_decompose use the output (row) axis. `<module>` is the
  module path inside the official DiffusionTransformer (for example `transformer.layers.0.self_attn.to_qkv`).
  ComfyUI's DoRA normalises by the base weight's row norm where the official forward uses the adapted weight's, so a
  DoRA file is only close there; plain LoRA is exact. Conditioner adapters have no ComfyUI key and are left out.
- `<name>_sa3.safetensors`, the official layout (stable_audio_3 save_lora_safetensors): the keys
  `model.<module>.parametrizations.weight.0.lora_A` / `lora_B` / `magnitude` (and `conditioners.<module>...` for the
  conditioner) in float16, the DoRA row norms `...baked_vnorm_row` in float32, and `lora_config` in the metadata.
- `<name>.NOTICE.txt` (the licence's attribution notice, "Powered by Stability AI", the Gemma notice and what was
  changed) and `<name>.LICENSE.md` (a copy of the base model's LICENSE.md), which the licence requires beside a
  shared derivative.

Both weight files carry the licence and notice in their metadata too.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ... import __version__
from ...common.atomic import save_safetensors
from ...core.cache import atomic_write_bytes
from .family import CHANGED_TEXT, LICENSE_NAME, LICENSE_URL, NOTICE_TEXT, POWERED_BY, REPOS
from .stage import SA3Settings

log = logging.getLogger("rulzmusic")

TRAINER_NAME = "RulZ Music Trainer"
COMFY_PREFIX = "diffusion_model."
DIT_PREFIX = "model."  # official keys of the DiT are relative to DiTWrapper
PARAM_INFIX = ".parametrizations.weight.0."
BAKED_SUFFIX = "baked_vnorm_row"
PARTS = ("lora_A", "lora_B", "magnitude")


def notice_text() -> str:
    """The Notice file of an export: the base model's attribution notice and how the materials were changed."""
    return f"{NOTICE_TEXT}\n{CHANGED_TEXT}\n"


def _lora_items(module: nn.Module) -> dict[str, torch.Tensor]:
    from .vendor.models.lora import get_lora_state_dict

    return {k: v.detach().float().cpu().clone() for k, v in get_lora_state_dict(module).items()}


def live_state_dict(model: nn.Module, settings: SA3Settings) -> dict[str, torch.Tensor]:
    """The adapter tensors of a live model under their official keys, float32 on the CPU."""
    out = _lora_items(model.model)
    if settings.include_conditioner:
        out.update(_lora_items(model.conditioner))
    return out


def live_baked_norms(model: nn.Module, settings: SA3Settings) -> dict[str, torch.Tensor]:
    """DoRA-rows: the official baked row norms ||W0 + (alpha / rank) * B A||_row of every adapted layer."""
    if settings.adapter != "dora-rows":
        return {}
    from .vendor.models.lora import get_dora_norm_state_dict

    out = {k: v.detach().float().cpu() for k, v in get_dora_norm_state_dict(model.model).items()}
    if settings.include_conditioner:
        out.update({k: v.detach().float().cpu() for k, v in get_dora_norm_state_dict(model.conditioner).items()})
    return out


def live_weight_ndims(model: nn.Module) -> dict[str, int]:
    """The number of dimensions of each adapted base weight (2 for Linear, 3 for Conv1d), by official module key."""
    out: dict[str, int] = {}
    for root, prefix in ((model.model, ""), (model.conditioner, "")):
        for name, module in root.named_modules():
            params = getattr(module, "parametrizations", None)
            if params is not None and hasattr(params, "weight"):
                out[prefix + name] = int(params.weight.original.ndim)
    return out


def baked_norm(weight: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor, scaling: float) -> torch.Tensor:
    """LoRAParametrization.baked_vnorm_row from loose tensors: the row norms of W0 + scaling * (B @ A), in float32."""
    w0 = weight.detach().reshape(weight.shape[0], -1).to(torch.float32)
    delta = torch.matmul(lora_b.detach(), lora_a.detach()).to(torch.float32)
    return torch.linalg.norm(w0 + scaling * delta, dim=1)


def split_key(key: str) -> tuple[str, str] | None:
    """(module, part) of an official adapter key, or None for another key."""
    if PARAM_INFIX not in key:
        return None
    module, part = key.split(PARAM_INFIX, 1)
    return module, part


def official_lora_config(settings: SA3Settings, baked: dict[str, torch.Tensor]) -> dict[str, Any]:
    config = settings.lora_config()
    if baked:
        config["baked_norms"] = len(baked)
        config["norm_base"] = REPOS[settings.variant]
    return config


def metadata(settings: SA3Settings, meta: dict, layout: str) -> dict[str, str]:
    """Metadata strings of both weight files: the licence and notice, the base model and adapter, the trainer and the
    run's own entries (`meta`, stored as `rulzmusic_<name>`)."""
    out = {
        "format": "pt",
        "license": LICENSE_NAME,
        "license_url": LICENSE_URL,
        "notice": notice_text(),
        "powered_by": POWERED_BY,
        "rulzmusic_layout": layout,
        "rulzmusic_family": "stableaudio3",
        "rulzmusic_base_model": REPOS[settings.variant],
        "rulzmusic_variant": settings.variant,
        "rulzmusic_adapter": settings.adapter,
        "rulzmusic_rank": str(settings.rank),
        "rulzmusic_alpha": str(settings.alpha),
        "rulzmusic_trainer": TRAINER_NAME,
        "rulzmusic_trainer_version": __version__,
    }
    for key, value in meta.items():
        if key != "trainer":
            out[f"rulzmusic_{key}"] = value if isinstance(value, str) else json.dumps(value, default=str)
    return out


def comfy_state_dict(tensors: dict[str, torch.Tensor], settings: SA3Settings,
                     ndims: dict[str, int]) -> dict[str, torch.Tensor]:
    """The ComfyUI layout of the official adapter tensors (see the module docstring)."""
    out: dict[str, torch.Tensor] = {}
    skipped: set[str] = set()
    for key, value in tensors.items():
        parsed = split_key(key)
        if parsed is None or parsed[1] not in PARTS:
            continue
        module, part = parsed
        if not module.startswith(DIT_PREFIX):
            skipped.add(module)
            continue
        stem = COMFY_PREFIX + module[len(DIT_PREFIX):]
        if part == "lora_A":
            out[f"{stem}.lora_A.weight"] = value.reshape(value.shape[0], -1).to(torch.float16).contiguous()
            out[f"{stem}.alpha"] = torch.tensor(float(settings.alpha), dtype=torch.float32)
        elif part == "lora_B":
            out[f"{stem}.lora_B.weight"] = value.reshape(value.shape[0], -1).to(torch.float16).contiguous()
        else:  # magnitude [out]: ComfyUI reads the row axis from a scale shaped like the weight's first axis
            extra = max(1, ndims.get(module, 2) - 1)
            out[f"{stem}.dora_scale"] = value.reshape(-1, *([1] * extra)).to(torch.float32).contiguous()
    if skipped:
        log.info("ComfyUI file: %d conditioner adapter(s) have no ComfyUI key and are left out (%s)", len(skipped),
                 ", ".join(sorted(skipped)[:3]))
    return out


def official_state_dict(tensors: dict[str, torch.Tensor], baked: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """save_lora_safetensors' tensors: float16, except the baked norms (float32)."""
    out = {k: v.to(torch.float16).contiguous() if v.is_floating_point() else v for k, v in tensors.items()}
    out.update({k: v.to(torch.float32).contiguous() for k, v in baked.items()})
    return out


def write_exports(out_dir: Path, name: str, tensors: dict[str, torch.Tensor], baked: dict[str, torch.Tensor],
                  ndims: dict[str, int], settings: SA3Settings, meta: dict, license_path: Path) -> dict[str, Path]:
    """Write the four files of an export into `out_dir`; returns {"lora", "sa3_lora", "notice", "license"}."""
    if not any(split_key(k) for k in tensors):
        raise ValueError("nothing to export: no adapter tensors")
    if name in (".", "..") or Path(name).name != name or "/" in name or "\\" in name:
        raise ValueError("name must be a file name")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"lora": out_dir / f"{name}.safetensors", "sa3_lora": out_dir / f"{name}_sa3.safetensors",
             "notice": out_dir / f"{name}.NOTICE.txt", "license": out_dir / f"{name}.LICENSE.md"}
    license_bytes = Path(license_path).read_bytes()
    official_meta = metadata(settings, meta, "stable-audio-3")
    official_meta["lora_config"] = json.dumps(official_lora_config(settings, baked))
    save_safetensors(official_state_dict(tensors, baked), paths["sa3_lora"], metadata=official_meta)
    comfy = comfy_state_dict(tensors, settings, ndims)
    if not comfy:
        raise ValueError("no DiT adapter to write in the ComfyUI layout")
    save_safetensors(comfy, paths["lora"], metadata=metadata(settings, meta, "comfyui"))
    atomic_write_bytes(paths["notice"], notice_text().encode("utf-8"))
    atomic_write_bytes(paths["license"], license_bytes)
    return paths
