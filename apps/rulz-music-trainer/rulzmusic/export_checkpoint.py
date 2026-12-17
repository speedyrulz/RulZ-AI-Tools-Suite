"""Export an ACE-Step checkpoint without loading the base model."""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import re
import shutil
import sys
import uuid
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from .common.lora import LoRALinear, factorization
from .core.ema import checkpoint_weights_file
from .families.acestep15.export import is_plain_lora, save_ace_peft, save_peft_folder
from .families.acestep15.stage import AceStepSettings
from .train import RunConfig, resolve_rights

EXPORT_NAME_MAX = 120  # exports add to a run's name (`<run>-chosen`, `<run>-ft-step000100-r64`)
_RESERVED = re.compile(r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\..*)?")


def check_export_name(name: object) -> str:
    """`name` itself when it can be the stem of an export file, else ValueError. A run's name may hold spaces and the
    like (a YAML or CLI config), so this refuses only what is not a plain file name or what Windows cannot hold: a path,
    ':' (on NTFS `a:b` writes an alternate data stream), control characters, <>"|?*, a trailing dot or space, a reserved
    device name (CON, NUL, COM1 ..., also with an extension), an empty name and more than 120 characters."""
    bad = (not isinstance(name, str) or not name or name in (".", "..") or Path(name).name != name
           or "/" in name or "\\" in name or len(name) > EXPORT_NAME_MAX
           or any(ord(c) < 0x20 or c in ':<>"|?*' for c in name) or name[-1] in ". "
           or _RESERVED.fullmatch(name) is not None)
    if bad:
        raise ValueError(f"name {name!r} must be a plain file name: no path, ':', control characters, <>\"|?*, trailing "
                         f"dot or space, device name such as CON or NUL, up to {EXPORT_NAME_MAX} characters")
    return name


def export_checkpoint(run: str | Path, step: int, name: str | None = None) -> dict:
    """Export a complete checkpoint and return its output paths and step, with a ComfyUI workflow next to the LoRA
    ("workflow", only when there is a LoRA; None when it could not be written: the LoRA files are what counts)."""
    result = _export_checkpoint(run, step, name)
    if result.get("lora"):
        result["workflow"] = None
        try:
            from .comfy_workflow import write_workflow

            path = write_workflow(_run_config(Path(run)), result["lora"])
            result["workflow"] = str(path) if path is not None else None
        except Exception as e:  # noqa: BLE001
            logging.getLogger("rulzmusic").warning("could not write the ComfyUI workflow: %s", e)
    return result


def _run_config(run: Path) -> RunConfig:
    config = run / "run_config.json"
    if config.is_file():
        return RunConfig.from_dict(json.loads(config.read_text(encoding="utf-8")))
    if (run / "config.yaml").is_file():
        return RunConfig.from_yaml(run / "config.yaml")
    raise FileNotFoundError(f"no run_config.json or config.yaml in {run}")


def _export_checkpoint(run: str | Path, step: int, name: str | None = None) -> dict:
    run = Path(run)
    config = run / "run_config.json"
    if config.is_file():
        cfg = RunConfig.from_dict(json.loads(config.read_text(encoding="utf-8")))
    elif (run / "config.yaml").is_file():
        cfg = RunConfig.from_yaml(run / "config.yaml")
    else:
        raise FileNotFoundError(f"no run_config.json or config.yaml in {run}")
    if cfg.family != "acestep15":
        from importlib import import_module
        from .families import family_module

        module = family_module(cfg.family)
        keep = import_module(f"{module.__name__}.keep")
        return keep.export_from_checkpoint(run, step, name, cfg)
    fields = {f.name for f in dataclasses.fields(AceStepSettings)}
    settings = AceStepSettings(**{k: v for k, v in cfg.model.items() if k in fields})
    if step < 1:
        raise ValueError("step must be positive")
    checkpoint = run / "checkpoints" / f"checkpoint-{step:06d}"
    if not (checkpoint / "state.json").is_file():
        raise FileNotFoundError(f"checkpoint is incomplete or missing state.json: {checkpoint}")
    tensors = load_file(str(checkpoint_weights_file(checkpoint)), device="cpu")  # the weight average when it has one
    adapters = _rebuild_adapters(tensors, settings)
    name = name or f"{cfg.name}-chosen"
    check_export_name(name)
    single, folder = run / f"{name}.safetensors", run / f"{name}_peft"
    rights = resolve_rights(cfg)
    meta = dict(variant=settings.variant, trainer="RulZ Music Trainer", steps=step,
                rights_source=rights["source"], rights_note=rights["note"], chosen_step=step)
    if is_plain_lora(adapters):
        _write_both(run, single, folder, lambda path: save_ace_peft(adapters, path, **meta),
                    lambda path: save_peft_folder(adapters, path, **meta))
        return {"lora": str(single), "peft_folder": str(folder), "step": step}
    # LoKr and DoRA: PEFT cannot hold them, so there is only the single file (it loads in ComfyUI)
    # an older kept PEFT folder of the same name would no longer match the new file: it goes with the old pair
    _write_both(run, single, None, lambda path: save_ace_peft(adapters, path, **meta), None, drop=folder)
    return {"lora": str(single), "peft_folder": None, "step": step}


CHECKPOINT_PARTS = {"lora": ("lora_down.weight", "lora_up.weight"), "lokr": ("lokr_w1", "lokr_w2")}


def _rebuild_adapters(tensors: dict[str, torch.Tensor], settings: AceStepSettings) -> dict[str, LoRALinear]:
    """The adapter wrappers a checkpoint's trainable tensors describe, without the base model: each wraps a stand-in
    Linear on the meta device, and the tensors are copied in. DoRA's magnitude comes from the checkpoint's own
    `dora_scale`, never from the base weight's column norms (the stand-in has no data to read)."""
    prefix = "dit.decoder."  # stage.load_trainable returns {"dit": model} and injects into model.decoder
    parts = CHECKPOINT_PARTS[settings.adapter] + (("dora_scale",) if settings.dora else ())
    known = {p for kind in CHECKPOINT_PARTS.values() for p in kind} | {"dora_scale"}
    found: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in tensors.items():
        suffix = next((p for p in known if key.endswith("." + p)), None)
        if not key.startswith(prefix) or suffix is None:
            raise ValueError(f"unexpected checkpoint parameter: {key}")
        module = key[len(prefix):-(len(suffix) + 1)]
        if not module or module.rsplit(".", 1)[-1] not in settings.targets:
            raise ValueError(f"unexpected checkpoint module: {module}")
        found.setdefault(module, {})[suffix] = tensor
    adapters = {}
    for module, got in found.items():
        if set(got) != set(parts):
            raise ValueError(f"incomplete or mismatched {settings.adapter} tensors (the run config needs {parts}): "
                             f"{module} has {sorted(got)}")
        adapters[module] = _rebuild_adapter(module, got, settings)
    if not adapters:
        raise ValueError("checkpoint contains no adapters")
    return adapters


def _rebuild_adapter(module: str, got: dict[str, torch.Tensor], settings: AceStepSettings) -> LoRALinear:
    if settings.adapter == "lora":
        a, b = got["lora_down.weight"], got["lora_up.weight"]
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != settings.rank or b.shape[1] != settings.rank:
            raise ValueError(f"invalid LoRA shapes or rank: {module}")
        in_features, out_features = a.shape[1], b.shape[0]
    else:
        a, b = got["lokr_w1"], got["lokr_w2"]
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError(f"invalid LoKr shapes: {module}")
        out_features, in_features = a.shape[0] * b.shape[0], a.shape[1] * b.shape[1]
        if (factorization(out_features, settings.lokr_factor), factorization(in_features, settings.lokr_factor)) != (
                (a.shape[0], b.shape[0]), (a.shape[1], b.shape[1])):
            raise ValueError(f"invalid LoKr shapes or factor {settings.lokr_factor}: {module}")
    # DoRA is switched on after building: its constructor would read the (meta) base weight for the magnitude
    adapter = LoRALinear(nn.Linear(in_features, out_features, bias=False, device="meta"), settings.rank,
                         settings.alpha, kind=settings.adapter, factor=settings.lokr_factor)
    with torch.no_grad():
        for part, tensor in zip(CHECKPOINT_PARTS[settings.adapter], (a, b)):
            target = adapter.adapter_params()[part.split(".")[0]]  # lora_down.weight -> lora_down
            if tuple(target.shape) != tuple(tensor.shape):
                raise ValueError(f"invalid {settings.adapter} shape of {part}: {module}")
            target.copy_(tensor)
        if settings.dora:
            scale = got["dora_scale"]
            if tuple(scale.shape) != (in_features,):
                raise ValueError(f"invalid dora_scale shape (expected [{in_features}]): {module}")
            adapter.dora = True
            adapter.dora_scale = nn.Parameter(scale.detach().float().clone())
    return adapter


def _write_both(run: Path, single: Path, folder: Path | None, write_single, write_folder,
                drop: Path | None = None) -> None:
    """Write the single file and the PEFT folder (none when `folder` is None) so that an earlier kept pair is never
    lost: the new pair is written beside the final names, the old pair is moved to backups, the new pair moved in, and
    the backups deleted only when both are in place. Any failure on the way puts the old pair back. `drop` is an old
    output with no new counterpart (a PEFT folder when the new export has none): it is removed with the old pair."""
    tag = uuid.uuid4().hex[:8]
    new_single, old_single = run / f".{single.name}.new-{tag}", run / f".{single.name}.old-{tag}"
    new_folder = old_folder = None
    old_drop = run / f".{drop.name}.old-{tag}" if drop is not None else None
    if folder is not None:
        new_folder, old_folder = run / f".{folder.name}.new-{tag}", run / f".{folder.name}.old-{tag}"
    moved: list[tuple[Path, Path]] = []  # (backup, final) of the old outputs moved aside
    placed: list[Path] = []  # new outputs already moved to their final names
    try:
        write_single(new_single)
        if folder is not None:
            write_folder(new_folder)
        for final, backup in ((single, old_single), (folder, old_folder), (drop, old_drop)):
            if final is not None and final.exists():
                os.replace(final, backup)
                moved.append((backup, final))
        if folder is not None:
            os.replace(new_folder, folder)
            placed.append(folder)
        os.replace(new_single, single)
        placed.append(single)
    except BaseException:
        for path in placed:  # take the half-placed new pair out again
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
        for backup, final in moved:
            if backup.exists() and not final.exists():
                os.replace(backup, final)
        raise
    finally:
        for leftover in (new_single, new_folder):
            if leftover is None:
                continue
            if leftover.is_dir():
                shutil.rmtree(leftover, ignore_errors=True)
            elif leftover.exists():
                leftover.unlink(missing_ok=True)
    for backup, _ in moved:  # both new outputs are in place: the old pair can go
        if backup.is_dir():
            shutil.rmtree(backup, ignore_errors=True)
        else:
            backup.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--name")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(export_checkpoint(args.run, args.step, args.name)))
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
