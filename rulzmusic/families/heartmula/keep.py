"""Keep: export a HeartMuLa checkpoint (its weight average when it has one) without loading the model."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from safetensors.torch import load_file

from ...core.ema import checkpoint_weights_file
from .export import TRAINER_NAME, pairs_from_checkpoint, write_lora
from .stage import HeartMuLaSettings


def settings_of(cfg: Any) -> HeartMuLaSettings:
    model = dict(getattr(cfg, "model", None) or {})
    fields = {f.name for f in dataclasses.fields(HeartMuLaSettings)}
    return HeartMuLaSettings(**{k: v for k, v in model.items() if k in fields})


def export_from_checkpoint(run: str | Path, step: int, name: str | None, cfg: Any) -> dict:
    from ...export_checkpoint import check_export_name
    from ...runsettings import resolve_rights

    run = Path(run)
    if step < 1:
        raise ValueError("step must be positive")
    checkpoint = run / "checkpoints" / f"checkpoint-{step:06d}"
    if not (checkpoint / "state.json").is_file():
        raise FileNotFoundError(f"checkpoint is incomplete or missing state.json: {checkpoint}")
    pairs = pairs_from_checkpoint(load_file(str(checkpoint_weights_file(checkpoint)), device="cpu"))
    name = name or f"{cfg.name}-chosen"
    check_export_name(name)
    rights = resolve_rights(cfg)
    meta = {"trainer": TRAINER_NAME, "steps": step, "rights_source": rights["source"], "rights_note": rights["note"],
            "chosen_step": step}
    paths = write_lora(run, name, pairs, settings_of(cfg), meta)
    return {"lora": str(paths["lora"]), "peft_folder": str(paths["peft_folder"]), "step": step}
