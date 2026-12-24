"""What a run folder holds, without torch: the settings it ran with and its checkpoints.

Try it, Continue (rulzmusic.resume), Reuse settings (webui/formstore.py) and the checkpoint export read a run through here. A run folder can hold its
settings twice: `run_config.json`, which the trainer writes with every default filled in, and `config.yaml`, which the
WebUI wrote to start it. `run_config.json` wins (it is what really ran); `config.yaml` is read only when there is none.
"""
from __future__ import annotations

import json
from pathlib import Path

from .runsettings import RunConfig


def run_config(run: str | Path) -> RunConfig:
    """The settings of a run folder: `run_config.json`, else `config.yaml` (FileNotFoundError when it has neither)."""
    run = Path(run)
    if (run / "run_config.json").is_file():
        return RunConfig.from_dict(json.loads((run / "run_config.json").read_text(encoding="utf-8")))
    if (run / "config.yaml").is_file():
        return RunConfig.from_yaml(run / "config.yaml")
    raise FileNotFoundError(f"{run} is not a run folder (no run_config.json or config.yaml)")


def has_settings(run: str | Path) -> bool:
    """Whether `run_config` finds a settings file in the folder."""
    return (Path(run) / "run_config.json").is_file() or (Path(run) / "config.yaml").is_file()


def checkpoint_dir(run: str | Path, step: int) -> Path:
    return Path(run) / "checkpoints" / f"checkpoint-{step:06d}"


def checkpoints(run: str | Path) -> list[int]:
    """The steps of a run's complete checkpoints, oldest first."""
    folder = Path(run) / "checkpoints"
    steps = []
    for p in folder.glob("checkpoint-*") if folder.is_dir() else []:
        try:
            step = int(p.name.split("-", 1)[1])
        except ValueError:
            continue
        if (p / "state.json").is_file():
            steps.append(step)
    return sorted(steps)
