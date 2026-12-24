"""Continue a run (the Monitor's Continue button): the config of a new run that goes on from an earlier one. No torch.

A LoRA run continues from one of its checkpoints through `resume_from`, which restores the weights, the optimizer, the
step and the random numbers, so finishing a stopped run gives what the uninterrupted run would have given. A full
fine-tune has no checkpoints: it continues from its delta file (`finetune.resume`) with a fresh optimizer and a new
schedule. Either way the result is a new run folder; nothing here or in the trainer writes to the old one.

`find` reads the run and refuses what no choice can repair (its dataset is not on this computer, it was copied from
vast.ai). `continuation` applies the choices and refuses the ones that cannot work; it reads no dataset, so a dialog
can ask it at every keystroke. `prepare` is `continuation` plus the held-out check, which reads the dataset folder.
Every refusal is a ValueError holding a sentence for the user.
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from . import probes
from .core.config import DELTA_FILE, LoopConfig, lr_at
from .runfolder import checkpoint_dir, checkpoints, run_config
from .runsettings import (FILE_KEYS, RunConfig, check_finetune_config, check_loop_for_family, check_resume,
                          loop_settings, run_songs, scan_dataset, song_edits)

APP = Path(__file__).resolve().parents[1]  # the trainer runs in this folder: relative paths in a config start here
INSTANCE_ROOT = "/workspace/"  # where the app and its data live on a rented machine


def can_continue(run: str | Path) -> bool:
    """Whether a run folder holds something to go on from: a complete checkpoint or a fine-tune's delta file."""
    return bool(checkpoints(run)) or (Path(run) / DELTA_FILE).is_file()


@dataclass
class Source:
    """A run that can be continued."""
    run: Path
    config: RunConfig
    loop: LoopConfig  # its training settings, defaults filled in
    dataset: Path
    steps: list[int]  # the steps of its checkpoints, oldest first; empty for a fine-tune
    finetune: bool

    @property
    def newest(self) -> int:
        return self.steps[-1] if self.steps else 0

    @property
    def can_finish(self) -> bool:
        """Whether the run ended before its last step (a fine-tune cannot be resumed exactly, so it never can)."""
        return not self.finetune and self.newest < self.loop.steps

    @property
    def more_steps(self) -> int:
        """The number of steps to suggest for more training: the new total, 50% above the old one. For a fine-tune
        the steps to add: as many as before, so that its windows get as many turns."""
        return self.loop.steps if self.finetune else max(round(self.loop.steps * 1.5), self.newest + 1)


def _loop(cfg: RunConfig) -> LoopConfig:
    return LoopConfig.from_dict(loop_settings(cfg, check_finetune_config(cfg)))


def _from_instance(run: Path, cfg: RunConfig) -> bool:
    """Whether the config holds a rented machine's paths: `datasets/<name>` with `output/<job>` (what a send writes),
    or a folder under /workspace. Not when that output folder is this very run and the dataset is there too: then the
    run was trained in this app folder. (A copy put into this app's own output folder has only the first of the two.)"""
    dataset, out = (PurePosixPath(str(p).replace("\\", "/")) for p in (cfg.dataset, cfg.output_dir))
    try:
        if (APP / cfg.output_dir).resolve() == run.resolve() and (APP / cfg.dataset).is_dir():
            return False
    except OSError:
        pass
    sent = dataset.parts[:1] == ("datasets",) and out.parts[:1] == ("output",)
    return sent or (str(dataset).startswith(INSTANCE_ROOT) and not Path(cfg.dataset).is_dir())


def find(run: str | Path) -> Source:
    """The run in folder `run` as something to continue, or a ValueError saying why it cannot be."""
    run = Path(run).absolute()
    try:
        cfg = run_config(run)
        loop = _loop(cfg)
    except (OSError, ValueError, TypeError, yaml.YAMLError) as e:
        raise ValueError(f"The settings of {run.name} cannot be read: {e}") from e
    if _from_instance(run, cfg):
        raise ValueError(f"{run.name} was trained on vast.ai: its settings name that machine's folders "
                         f"({cfg.dataset}), so it cannot be continued on this computer.")
    dataset = APP / cfg.dataset  # an absolute path stays as it is
    if not dataset.is_dir():
        raise ValueError(f"The dataset folder {cfg.dataset} is not there any more. Put it back to continue this run.")
    if not scan_dataset(dataset):
        raise ValueError(f"The dataset folder {cfg.dataset} holds no songs any more.")
    run_songs(dataclasses.replace(cfg, dataset=str(dataset))).check()
    for key in (*FILE_KEYS, "model_dir"):
        path = (cfg.model or {}).get(key)
        if path and key != "hf_cache_dir" and not (APP / str(path)).exists():
            raise ValueError(f"The run used its own model files, and {path} is not there any more.")
    finetune = bool((cfg.finetune or {}).get("enabled"))
    steps = [] if finetune else checkpoints(run)
    if finetune and not (run / DELTA_FILE).is_file():
        raise ValueError(f"{run.name} is a full fine-tune without a saved delta file, so there is nothing to continue "
                         "from.")
    if not finetune and not steps:
        raise ValueError(f"{run.name} has no complete checkpoint, so there is nothing to continue from.")
    return Source(run, cfg, loop, dataset, steps, finetune)


def new_name(source: Source, output_root: str | Path) -> str:
    """A free run name for the continuation (`next_name` of the run's)."""
    return next_name(source.run.name, output_root)


def next_name(run_name: str, output_root: str | Path) -> str:
    """A free run name after `run_name`: `<name>-2`, or the next number when the run is a numbered one itself.
    Only a number that follows the name of another run counts as such: the 8 of a race's `my-race-rank-8` stays."""
    from .webui.jobs import job_taken, safe_job_name, suggest_free_name

    name = safe_job_name(run_name)
    stem = re.sub(r"-\d+$", "", name)
    if stem == name or not job_taken(output_root, stem):
        stem = name
    first = stem[:62].rstrip(".-_") + "-2"
    return suggest_free_name(output_root, first)


def continuation(source: Source, new_dir: str | Path, *, checkpoint: int | None = None, steps: int | None = None,
                 lr: float | None = None, scheduler: str | None = None, hf_cache_dir: str = "") -> dict[str, Any]:
    """The config (a plain dict) of the run that goes on in `new_dir`. `checkpoint`: the step to go on from (None: the
    newest). `steps`: the new total, or for a fine-tune the steps to add. `lr`, `scheduler`: as in `train`. What is
    None stays as it was, so without any choice the run is finished as it was started. `hf_cache_dir` (the WebUI's
    setting) replaces the run's own when it is set."""
    new_dir = Path(new_dir)
    if new_dir.resolve() == source.run.resolve():
        raise ValueError("A run is continued in a new folder, never in its own.")
    cfg = {k: v for k, v in dataclasses.asdict(source.config).items() if v is not None}
    cfg.update(name=new_dir.name, output_dir=str(new_dir), dataset=str(source.dataset))
    cfg.pop("resume_from", None)  # the checkpoint this run itself came from
    train = cfg["train"] = dict(cfg.get("train") or {})
    train.update({k: v for k, v in (("steps", steps), ("lr", lr), ("lr_scheduler", scheduler)) if v is not None})
    if hf_cache_dir.strip():
        cfg["model"] = {**(cfg.get("model") or {}), "hf_cache_dir": hf_cache_dir.strip()}
    if source.finetune:
        cfg["finetune"] = {**cfg["finetune"], "resume": str(source.run / DELTA_FILE)}
    else:
        start = source.newest if checkpoint is None else checkpoint
        cfg["resume_from"] = str(checkpoint_dir(source.run, start))
    new = RunConfig.from_dict(cfg)
    check_resume(new)
    loop = _loop(new)
    check_loop_for_family(new.family, loop)
    if source.finetune and loop.steps < 1:
        raise ValueError("Give at least 1 step to add.")
    if not source.finetune and loop.steps <= start:
        raise ValueError(f"The new total must be above {start}: the checkpoint is already at step {start}, so with "
                         f"{loop.steps} steps nothing would be trained.")
    if steps is not None and loop.warmup_steps > loop.steps:
        raise ValueError(f"The run warms up for {loop.warmup_steps} steps: give at least that many.")
    if loop.lr <= 0:
        raise ValueError("The learning rate must be above 0.")
    return cfg


def new_loop(cfg: dict[str, Any]) -> LoopConfig:
    """The training settings of a `continuation` as the trainer reads them: defaults filled in, also for a setting that
    is there but blank."""
    return _loop(RunConfig.from_dict(cfg))


def start_lr(source: Source, cfg: dict[str, Any], checkpoint: int | None = None) -> tuple[float, float]:
    """The learning rate of the first new step of a `continuation`, and what the old run's schedule gives there."""
    first = 0 if source.finetune else source.newest if checkpoint is None else checkpoint
    return lr_at(new_loop(cfg), first), lr_at(source.loop, first)


def prepare(source: Source, new_dir: str | Path, **choices: Any) -> dict[str, Any]:
    """`continuation`, plus the trainer's own check that no song the old run held out would now be trained on. A
    fine-tune's trainer cannot make that check (a delta file holds no list), so its list is written into the config,
    but only when the trainer would not come to the same one: a list in the config hides the dataset's Held out ticks.
    When the old run came from a delta itself, its list may be such a written one, so the ticks count as well."""
    cfg = continuation(source, new_dir, **choices)
    if cfg.get("probes") is not None:
        path = probes.state_path(source.run) if source.finetune else probes.resume_state_path(cfg["resume_from"])
        state = probes.read_state(path) if path is not None else None
        listed = cfg["probes"].get("held_out")
        exclude, _ = song_edits(source.dataset, cfg.get("exclude"), {})
        named = listed
        if listed is not None and source.finetune and (source.config.finetune or {}).get("resume"):
            named = [*listed, *(probes.dataset_held_out(source.dataset) or [])]
        held = probes.resume_held_out(source.dataset, named, state, exclude)
        if source.finetune and held != probes.held_out_songs(source.dataset, listed, exclude):
            cfg["probes"] = {**cfg["probes"], "held_out": held}
    return cfg
