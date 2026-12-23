"""Keep: export a Stable Audio 3 checkpoint without building the model.

The checkpoint's `trainable.safetensors` holds the adapter under the loop's names, `dit.model.<official key>` for the
DiT and `dit.conditioner.<official key>` for the conditioner. Plain LoRA needs nothing else. DoRA-rows' official file
carries the adapted row norms, which need the base weights of the adapted layers: only those tensors are read from the
variant's model.safetensors, one key at a time on the CPU (never the whole model).
"""
from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from ...core.ema import checkpoint_weights_file
from . import export
from .stage import SA3Settings, torch_dtype

# loop name prefix -> official key prefix: the loop names the wrapper's parameters "dit.<name>"; the official keys
# are relative to the DiTWrapper ("model.<path>") and to the conditioner ("conditioners.<path>")
LOOP_PREFIXES = {"dit.model.": "", "dit.conditioner.": ""}
BASE_PREFIXES = {"model.": "model.model.", "conditioners.": "conditioner.conditioners."}  # official -> checkpoint


def settings_of(cfg: Any) -> SA3Settings:
    model = dict(getattr(cfg, "model", None) or {})
    fields = {f.name for f in dataclasses.fields(SA3Settings)}
    values = {k: v for k, v in model.items() if k in fields}
    if isinstance(values.get("targets"), list):
        values["targets"] = tuple(values["targets"])
    return SA3Settings(**values)


def official_tensors(trainable: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The checkpoint's adapter tensors under their official keys (float32)."""
    out: dict[str, torch.Tensor] = {}
    for key, value in trainable.items():
        prefix = next((p for p in LOOP_PREFIXES if key.startswith(p)), None)
        parsed = export.split_key(key)
        if prefix is None or parsed is None or parsed[1] not in export.PARTS:
            raise ValueError(f"unexpected checkpoint parameter: {key}")
        out[LOOP_PREFIXES[prefix] + key[len(prefix):]] = value.float()
    if not out:
        raise ValueError("checkpoint contains no adapters")
    return out


def base_key(module: str) -> str:
    """The model.safetensors key of an adapted layer's weight (official module key -> checkpoint key)."""
    for official, stored in BASE_PREFIXES.items():
        if module.startswith(official):
            return stored + module[len(official):] + ".weight"
    raise ValueError(f"unknown adapter module: {module}")


def stored_key(key: str, keys: set[str]) -> str | None:
    """`key` as model.safetensors names it: itself, or a key with one more dotted part (the official loader's
    remap_state_dict_keys drops one part of a checkpoint key that the model does not have)."""
    if key in keys:
        return key
    for candidate in keys:
        parts = candidate.split(".")
        if len(parts) == key.count(".") + 2 and any(
                ".".join(parts[:i] + parts[i + 1:]) == key for i in range(1, len(parts))):
            return candidate
    return None


def base_weights(ckpt: str | Path, modules: list[str], dtype: torch.dtype) -> Iterator[tuple[str, torch.Tensor]]:
    """(module, base weight) of `modules`, one at a time so only one is in memory, read from model.safetensors on the CPU and cast to the
    training dtype (the norms are taken from the weights as training held them)."""
    with safe_open(str(ckpt), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for module in modules:
            key = stored_key(base_key(module), keys)
            if key is None:
                raise KeyError(f"{ckpt} has no {base_key(module)} (the adapted layer {module})")
            yield module, f.get_tensor(key).to(dtype)


def baked_norms(tensors: dict[str, torch.Tensor], weights: dict[str, torch.Tensor],
                settings: SA3Settings) -> dict[str, torch.Tensor]:
    scaling = settings.alpha / settings.rank
    out = {}
    for module, weight in weights.items():
        a = tensors[f"{module}{export.PARAM_INFIX}lora_A"]
        b = tensors[f"{module}{export.PARAM_INFIX}lora_B"]
        out[f"{module}{export.PARAM_INFIX}{export.BAKED_SUFFIX}"] = export.baked_norm(weight, a, b, scaling)
    return out


def export_from_checkpoint(run: str | Path, step: int, name: str | None, cfg: Any) -> dict:
    """Write the four export files of `checkpoint-<step>` into the run folder; returns {"lora", "sa3_lora",
    "notice", "license", "step"}. The four files are installed as one set (export.write_exports), so a failed export
    leaves an earlier Keep of the same name as it was."""
    from ...runsettings import resolve_rights
    from .family import local_files

    run = Path(run)
    if step < 1:
        raise ValueError("step must be positive")
    checkpoint = run / "checkpoints" / f"checkpoint-{step:06d}"
    if not (checkpoint / "state.json").is_file():
        raise FileNotFoundError(f"checkpoint is incomplete or missing state.json: {checkpoint}")
    settings = settings_of(cfg)
    tensors = official_tensors(load_file(str(checkpoint_weights_file(checkpoint)), device="cpu"))
    name = name or f"{cfg.name}-chosen"
    from ...export_checkpoint import check_export_name

    check_export_name(name)
    files = local_files(dict(cfg.model or {}), settings.variant)
    modules = sorted({export.split_key(k)[0] for k in tensors})
    baked: dict[str, torch.Tensor] = {}
    ndims: dict[str, int] = {}
    row_norms: dict[str, torch.Tensor] = {}
    if settings.adapter == "dora-rows":
        for m, w in base_weights(files.ckpt_path, modules, torch_dtype(settings.model_dtype)):
            baked.update(baked_norms(tensors, {m: w}, settings))
            ndims[m] = int(w.ndim)
            row_norms[m] = export.row_norm(w)
    rights = resolve_rights(cfg)
    meta = {"trainer": export.TRAINER_NAME, "steps": step, "rights_source": rights["source"],
            "rights_note": rights["note"], "chosen_step": step}
    final = export.write_exports(run, name, tensors, baked, ndims, settings, meta, files.license_path, row_norms)
    return {**{k: str(v) for k, v in final.items()}, "step": step}
