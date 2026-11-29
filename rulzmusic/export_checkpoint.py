"""Export an ACE-Step checkpoint without loading the base model."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import sys
import uuid
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from .common.lora import LoRALinear
from .families.acestep15.export import save_ace_peft, save_peft_folder
from .families.acestep15.stage import AceStepSettings
from .train import RunConfig, resolve_rights


def export_checkpoint(run: str | Path, step: int, name: str | None = None) -> dict:
    """Export a complete checkpoint and return its output paths and step."""
    run = Path(run)
    config = run / "run_config.json"
    if config.is_file():
        cfg = RunConfig.from_dict(json.loads(config.read_text(encoding="utf-8")))
    elif (run / "config.yaml").is_file():
        cfg = RunConfig.from_yaml(run / "config.yaml")
    else:
        raise FileNotFoundError(f"no run_config.json or config.yaml in {run}")
    if cfg.family != "acestep15":
        raise ValueError("checkpoint export supports acestep15 only")
    fields = {f.name for f in dataclasses.fields(AceStepSettings)}
    settings = AceStepSettings(**{k: v for k, v in cfg.model.items() if k in fields})
    if step < 1:
        raise ValueError("step must be positive")
    checkpoint = run / "checkpoints" / f"checkpoint-{step:06d}"
    if not (checkpoint / "state.json").is_file():
        raise FileNotFoundError(f"checkpoint is incomplete or missing state.json: {checkpoint}")
    tensors = load_file(str(checkpoint / "trainable.safetensors"), device="cpu")
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    prefix = "dit.decoder."  # stage.load_trainable returns {"dit": model} and injects into model.decoder
    for key, tensor in tensors.items():
        suffix = next((s for s in ("lora_down.weight", "lora_up.weight") if key.endswith("." + s)), None)
        if not key.startswith(prefix) or suffix is None:
            raise ValueError(f"unexpected checkpoint parameter: {key}")
        module = key[len(prefix):-(len(suffix) + 1)]
        if not module or module.rsplit(".", 1)[-1] not in settings.targets:
            raise ValueError(f"unexpected checkpoint module: {module}")
        pairs.setdefault(module, {})[suffix] = tensor
    adapters = {}
    for module, pair in pairs.items():
        if set(pair) != {"lora_down.weight", "lora_up.weight"}:
            raise ValueError(f"incomplete LoRA pair: {module}")
        a, b = pair["lora_down.weight"], pair["lora_up.weight"]
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != settings.rank or b.shape[1] != settings.rank:
            raise ValueError(f"invalid LoRA shapes or rank: {module}")
        adapter = LoRALinear(nn.Linear(a.shape[1], b.shape[0], device="meta"), settings.rank, settings.alpha)
        with torch.no_grad():
            adapter.lora_down.weight.copy_(a)
            adapter.lora_up.weight.copy_(b)
        adapters[module] = adapter
    if not adapters:
        raise ValueError("checkpoint contains no LoRA adapters")
    name = name or f"{cfg.name}-chosen"
    if name in (".", "..") or Path(name).name != name or "/" in name or "\\" in name:
        raise ValueError("name must be a file name")
    single, folder = run / f"{name}.safetensors", run / f"{name}_peft"
    rights = resolve_rights(cfg)
    meta = dict(variant=settings.variant, trainer="RulZ Music Trainer", steps=step,
                rights_source=rights["source"], rights_note=rights["note"], chosen_step=step)
    _write_both(run, single, folder, lambda path: save_ace_peft(adapters, path, **meta),
                lambda path: save_peft_folder(adapters, path, **meta))
    return {"lora": str(single), "peft_folder": str(folder), "step": step}


def _write_both(run: Path, single: Path, folder: Path, write_single, write_folder) -> None:
    """Write the single file and the PEFT folder so that an earlier kept pair is never lost: the new pair is written
    beside the final names, the old pair is moved to backups, the new pair moved in, and the backups deleted only when
    both are in place. Any failure on the way puts the old pair back."""
    tag = uuid.uuid4().hex[:8]
    new_single, new_folder = run / f".{single.name}.new-{tag}", run / f".{folder.name}.new-{tag}"
    old_single, old_folder = run / f".{single.name}.old-{tag}", run / f".{folder.name}.old-{tag}"
    moved: list[tuple[Path, Path]] = []  # (backup, final) of the old outputs moved aside
    placed: list[Path] = []  # new outputs already moved to their final names
    try:
        write_single(new_single)
        write_folder(new_folder)
        for final, backup in ((single, old_single), (folder, old_folder)):
            if final.exists():
                os.replace(final, backup)
                moved.append((backup, final))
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
