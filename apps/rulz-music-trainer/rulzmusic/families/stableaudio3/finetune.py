"""Stable Audio 3 full fine-tune (M10): which layers are trained, the VRAM reserve estimate and the LoRA export.

The DiT's own bare Linear layers are trained by rotating windows (rulzmusic.common.finetune); this module holds
what is Stable Audio 3 specific:

- targets: root "model" is `model.model` (the DiT wrapper; names as the official LoRA selection sees them, for
  example `model.transformer.layers.0.self_attn.to_qkv`, which is also the official file's module key) and, only with `include_conditioner`, root "conditioner" is
  `model.conditioner` (its names start with `conditioners.`). The official include patterns (`settings.targets`,
  substring match with bracket expansion) and the official exclude (`seconds_total` unless the conditioner is on)
  select exactly the layers the LoRA path would adapt. Conv1d layers (pre/post-process, 1x1) are not Linear and are
  skipped; they are counted in a log line.
- export: extracted factors become plain LoRA tensors under the official keys
  (`model.<module>.parametrizations.weight.0.lora_A` / `lora_B`) and go through the existing `write_exports` (ComfyUI
  file, official file, notice and licence). Factors may have a lower rank on a layer (capped at min(out, in)):
  The official loader has one rank and alpha for the whole file and loads tensors of that shape, so lower-rank
  layers are zero-padded up to the file's largest rank (the padding adds nothing), and alpha = that rank (scale 1)
  in `lora_config`. The ComfyUI file takes the same padded tensors with `.alpha` = that rank on every layer (its
  scale is alpha / lora_A rows), so both files give the same update. A factor whose own alpha differs from its rank
  has its scale folded into lora_B first.
"""
from __future__ import annotations

import hashlib
import logging
import struct
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from ...common.finetune import DeltaIdentity, FineTuneError, LoraFactors
from . import export
from .stage import EXCLUDE_CONDITIONER, SA3Settings

log = logging.getLogger("rulzmusic")

FAMILY = "stableaudio3"
ROOT_DIT = "model"
ROOT_COND = "conditioner"
# Planning figures for the reserve estimate (an estimate, not a measurement; see reserve_bytes)
ACTIVATION_BYTES_PER_TOKEN_DIM = 34  # bytes per token and model dim per block in bf16 without checkpointing (a
#                                      common transformer rule of thumb: 34 s h bytes per layer)
ACTIVATION_SAFETY = 1.5
RENDER_RESIDENT_BYTES = {"small-music-base": 2 * 2**30, "small-sfx-base": 2 * 2**30, "medium-base": 4 * 2**30}
MARGIN_BYTES = 2**30
FALLBACK_DIMS = {"small-music-base": (1024, 16), "small-sfx-base": (1024, 16), "medium-base": (1536, 24)}


def finetune_enabled(cfg: Any) -> bool:
    """Whether a run config (dict or object) has finetune.enabled on."""
    ft = cfg.get("finetune") if isinstance(cfg, Mapping) else getattr(cfg, "finetune", None)
    if ft is None:
        return False
    value = ft.get("enabled") if isinstance(ft, Mapping) else getattr(ft, "enabled", False)
    return value is True


def _selected(name: str, settings: SA3Settings, *, conditioner: bool) -> bool:
    """The official add_lora selection of one module name: include patterns, and the exclude (DiT only)."""
    from .vendor.models.lora.model import _matches_any

    include = list(settings.targets) or None
    if include is not None and not _matches_any(name, include):
        return False
    if not conditioner and not settings.include_conditioner and _matches_any(name, list(EXCLUDE_CONDITIONER)):
        return False
    return True


def discover(model: nn.Module, settings: SA3Settings) -> tuple[dict[str, nn.Module], list[tuple[str, str]], int]:
    """(roots, ordered slots, number of Conv1d layers skipped) of a loaded model, selected as the official LoRA is.
    A layer that already carries a parametrization (an adapter) is refused: fine-tune needs the bare model."""
    roots: dict[str, nn.Module] = {ROOT_DIT: model.model}
    parts = [(ROOT_DIT, model.model, False)]
    if settings.include_conditioner:
        roots[ROOT_COND] = model.conditioner
        parts.append((ROOT_COND, model.conditioner, True))
    slots: list[tuple[str, str]] = []
    skipped = 0
    for rid, net, cond in parts:
        for name, mod in net.named_modules():
            if not isinstance(mod, (nn.Linear, nn.Conv1d)) or not _selected(name, settings, conditioner=cond):
                continue
            if hasattr(mod, "parametrizations"):
                raise FineTuneError(f"{rid}:{name} already has an adapter: a full fine-tune needs the bare model")
            if isinstance(mod, nn.Conv1d):
                skipped += 1
            else:
                slots.append((rid, name))
    return roots, slots, skipped


def checkpoint_fingerprint(ckpt_path: Path | None, variant: str, precision: str) -> str:
    """sha256 over the checkpoint's safetensors header (tensor names, dtypes, shapes, offsets), its size, the variant
    and the precision the base is loaded in. Reads a few KB, not the file."""
    digest = hashlib.sha256(f"{variant}|{precision}|".encode("utf-8"))
    if ckpt_path is None:
        digest.update(b"no-checkpoint")
        return "unresolved:" + digest.hexdigest()[:16]
    path = Path(ckpt_path)
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        digest.update(f.read(n))
    digest.update(str(path.stat().st_size).encode("ascii"))
    return "sha256:" + digest.hexdigest()


def identity(settings: SA3Settings, ckpt_path: Path | None) -> DeltaIdentity:
    return DeltaIdentity(FAMILY, settings.variant, checkpoint_fingerprint(ckpt_path, settings.variant,
                                                                          settings.model_dtype))


def reserve_bytes(settings: SA3Settings, model_config: dict | None, max_frames: int) -> int:
    """ESTIMATE (not measured) of the GPU bytes a fine-tune needs besides the trained window and the resident
    trunk: the DiT's saved activations for the longest crop (`max_frames` latent frames plus the memory tokens;
    34 bytes per token and model dim per block in bf16, double in float32, no checkpointing assumed) times a 1.5
    safety factor, the encoders a render during training keeps resident (SAME and the text encoder: 2 GiB Small, 4
    GiB Medium) and 1 GiB for fragmentation. Model width and depth come from the model config (a per-variant guess
    when none is loaded). Always > 0."""
    dim, depth = FALLBACK_DIMS[settings.variant]
    memory_tokens = 0
    try:
        cfg = ((model_config or {})["model"]["diffusion"]["config"])
        dim, depth = int(cfg.get("embed_dim", dim)), int(cfg.get("depth", depth))
        memory_tokens = int(cfg.get("num_memory_tokens", 0) or 0)
    except (KeyError, TypeError, ValueError):
        pass
    width = 4 if settings.model_dtype in ("float32", "fp32") else 2
    tokens = int(max_frames) + memory_tokens
    activations = tokens * dim * depth * ACTIVATION_BYTES_PER_TOKEN_DIM * (width // 2)
    total = int(activations * ACTIVATION_SAFETY) + RENDER_RESIDENT_BYTES[settings.variant] + MARGIN_BYTES
    return max(total, 1)


def _official_module(root: str, name: str) -> str:
    if root in (ROOT_DIT, ROOT_COND):  # names already carry the official prefix ("model." / "conditioners.")
        return name
    raise FineTuneError(f"unknown fine-tune root {root!r} for Stable Audio 3")


def _tensors_of(layers: Mapping[tuple[str, str], LoraFactors]) -> tuple[dict[str, torch.Tensor], int, int]:
    """(official tensors in float32 padded to the file's rank, file rank, conditioner layers)."""
    top = max(f.down.shape[0] for f in layers.values())
    tensors: dict[str, torch.Tensor] = {}
    cond = 0
    for (root, name), lf in layers.items():
        k = int(lf.down.shape[0])
        if lf.up.shape[1] != k or lf.rank != k:
            raise FineTuneError(f"{root}:{name}: factors of rank {lf.rank} have shapes {tuple(lf.down.shape)} and "
                                f"{tuple(lf.up.shape)}")
        module = _official_module(root, name)
        cond += root == ROOT_COND
        down = lf.down.detach().float().cpu()
        up = lf.up.detach().float().cpu()
        scale = float(lf.alpha) / k
        if scale != 1.0:  # fold: the files carry scale 1 (alpha = rank)
            up = up * scale
        if k < top:  # the official loader has one rank: zero rows/columns add nothing
            down = torch.cat([down, down.new_zeros(top - k, down.shape[1])], dim=0)
            up = torch.cat([up, up.new_zeros(up.shape[0], top - k)], dim=1)
        tensors[f"{module}{export.PARAM_INFIX}lora_A"] = down.contiguous()
        tensors[f"{module}{export.PARAM_INFIX}lora_B"] = up.contiguous()
    return tensors, top, cond


def export_factors(factors: Mapping[int, Mapping[tuple[str, str], LoraFactors]], out_dir: Path, name: str, *,
                   step: int, final: bool, partial: bool, meta: dict, settings: SA3Settings,
                   license_path: Path | None, license_text: str | None = None) -> list[Path]:
    """One LoRA per rank through write_exports; see the module docstring. Needs no model. The licence is copied from
    `license_path` when that file exists, else written from `license_text` (the text stored in the delta file at
    training time); with neither it is refused (nothing is downloaded)."""
    if (license_path is None or not Path(license_path).is_file()) and not license_text:
        raise FineTuneError("the Stability AI Community License text is not available (no model files and none stored "
                            "in the delta file): extract on the PC that trained it, or train again")
    out: list[Path] = []
    for rank in sorted(factors):
        layers = factors[rank]
        if not layers:
            raise FineTuneError(f"no layer to export at rank {rank}")
        tensors, top, cond = _tensors_of(layers)
        run = replace(settings, adapter="lora", rank=top, alpha=float(top), include_conditioner=cond > 0)
        if run.targets:  # the official loader only loads layers its include patterns select
            from .vendor.models.lora.model import _matches_any

            if not all(_matches_any(n, list(run.targets)) for (_, n) in layers):
                run = replace(run, targets=())
        info = dict(meta)
        info.update({"finetune": True, "finetune_rank": rank, "finetune_step": step, "finetune_final": final,
                     "finetune_partial": partial, "finetune_layers": len(layers),
                     "finetune_layers_with_lower_rank": sum(f.down.shape[0] < top for f in layers.values())})
        if cond:
            info["finetune_conditioner_layers"] = cond
            info["finetune_conditioner_in_comfyui_file"] = False
            log.warning("fine-tune export r%d: %d conditioner layer(s) were trained; the ComfyUI file has no key "
                        "for the conditioner and leaves them out. The official _sa3 file holds them.", rank, cond)
        stem = f"{name}-ft-r{rank}" if final else f"{name}-ft-step{int(step):06d}-r{rank}"
        if license_path is not None and Path(license_path).is_file():
            paths = export.write_exports(Path(out_dir), stem, tensors, {}, {}, run, info, Path(license_path))
        else:
            with tempfile.TemporaryDirectory() as tmp:
                lic = Path(tmp) / "LICENSE.md"
                lic.write_text(str(license_text), encoding="utf-8", newline="")
                paths = export.write_exports(Path(out_dir), stem, tensors, {}, {}, run, info, lic)
        out.extend(paths[k] for k in ("lora", "sa3_lora", "notice", "license"))
    return out
