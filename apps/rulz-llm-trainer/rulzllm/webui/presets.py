"""Reusing settings: the form kept across restarts, named presets, and an earlier run's config. No NiceGUI in here.

Two per-install files sit next to the settings file (same folder, same atomic write and move-aside rule):

- `.webui_form.json`: the Data and Train pages' form. The run name and the output folder are not restored: a new start
  takes a free name, and the output folder belongs to Settings.
- `.webui_presets.json`: `{name: {form key: value}}` with the keys of `PRESET_KEYS` only, so a preset never changes
  which data a run trains on.

Whatever comes from a file is checked by `clean` (known key, expected type, allowed choice) before it reaches the form:
a select given a value outside its options would break its page.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

from rulzllm import config as rcfg
from rulzllm import starting

from . import runconfig, settings
from .jobs import suggest_free_name

log = logging.getLogger(__name__)

FORM_FILE = ".webui_form.json"
PRESETS_FILE = ".webui_presets.json"
CONFIG_FILE = "config.yaml"
NAME_LIMIT = 64
NOT_RESTORED = ("name", "output_root")

PRESET_KEYS = (
    "model_path", "base_format", "model_revision", "max_tokens",
    "rank", "alpha", "rslora", "targets", "target_list", "exclude",
    "epochs", "max_steps", "tokens_per_step", "lr", "warmup_steps", "schedule", "weight_decay", "max_grad_norm", "seed",
    "eval_every", "save_every", "keep_checkpoints", "keep_best", "early_stop",
    "vram_limit_gb", "tile_mlp", "activation_offload", "keep_blocks", "keep_blocks_n", "block_swap", "loss", "ce_chunk",
    "export_gguf", "logits_check", "export_best",
    "gpu_mode", "gpu_primary", "gpu_second", "gpu_balance", "gpu_split_plan",
)

_TEXT = {"model_path", "model_revision", "held_out_ids", "target_list", "exclude", "gpu_split_plan", "eval_probes",
         "start_run"}
_SWITCHES = {"rslora", "activation_offload", "export_gguf", "logits_check", "keep_best", "export_best",
             "drop_duplicates", "held_out_stable", "start_unchecked"}
_CHOICES = {
    "base_format": runconfig.BASE_FORMAT_CHOICES, "long_sessions": runconfig.LONG_SESSION_CHOICES,
    "targets": runconfig.TARGET_CHOICES, "schedule": runconfig.SCHEDULE_CHOICES, "loss": runconfig.LOSS_CHOICES,
    "keep_blocks": ("auto", "n"), "gpu_mode": runconfig.GPU_MODE_CHOICES, "gpu_balance": runconfig.BALANCE_CHOICES,
    "start_data": runconfig.START_DATA_CHOICES,
}
_CARDS = {"gpu_primary", "gpu_second"}
_NUMBERS = {
    "max_tokens", "held_out_every", "text_window", "text_overlap", "rank", "alpha", "epochs", "max_steps",
    "tokens_per_step", "lr", "warmup_steps", "weight_decay", "max_grad_norm", "seed", "eval_every", "save_every",
    "keep_checkpoints", "vram_limit_gb", "tile_mlp", "keep_blocks_n", "block_swap", "ce_chunk", "eval_probe_every",
    "eval_max_new_tokens", "eval_pairs_every", "early_stop", "start_step",
}
# None here is a choice, not a lost value
_MAY_BE_EMPTY = {"max_steps", "vram_limit_gb", "gpu_second", "early_stop", "start_step"}

_lock = threading.Lock()


class LoadError(ValueError):
    """Why an earlier run's settings could not be read; the message is shown to the user."""


def _usable(key: str, value: Any) -> bool:
    if value is None:
        return key in _MAY_BE_EMPTY
    if key in _TEXT:
        return isinstance(value, str)
    if key in _SWITCHES:
        return isinstance(value, bool)
    if key in _CHOICES:
        return isinstance(value, str) and value in _CHOICES[key]
    if isinstance(value, bool):
        return False
    if key in _CARDS:
        return isinstance(value, int) and value >= 0
    if key in _NUMBERS and isinstance(value, (int, float)):
        try:
            return math.isfinite(value)
        except OverflowError:
            return False
    return False


def clean(values: Mapping[str, Any]) -> dict[str, Any]:
    """The entries of `values` that the form can hold, as a copy that shares no list or dict with it. The run name and
    the output folder are never part of it."""
    out: dict[str, Any] = {}
    for key, value in values.items():
        if key == "sources" and isinstance(value, list):
            rows = [{"path": s["path"], "kind": s["kind"]} for s in value
                    if isinstance(s, dict) and isinstance(s.get("path"), str) and isinstance(s.get("kind"), str)
                    and s["kind"] in runconfig.KIND_CHOICES]
            if rows:
                out[key] = rows
        elif key == "eval_pairs" and isinstance(value, list):
            out[key] = [p for p in value if isinstance(p, str)]
        elif _usable(key, value):
            out[key] = value
    return out


# ------------------------------------------------------------------------------------------------------------------
# The two files
# ------------------------------------------------------------------------------------------------------------------

def _folder(folder: Path | None) -> Path:
    return Path(folder) if folder is not None else settings.app_dir()


def _read(path: Path) -> dict | None:
    """The file's JSON object; {} when there is none; None when it is there but cannot be read now (so that nothing
    writes over it). A damaged file is moved aside and counts as none."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}
    except UnicodeDecodeError:
        text = ""
    except OSError as e:
        log.warning("Could not read %s: %s", path, e)
        return None
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        data = None
    if not isinstance(data, dict):
        settings._move_aside(path)  # noqa: SLF001
        return {}
    return data


def _write(path: Path, data: dict) -> None:
    """Temp file, then rename, as the settings file is written."""
    body = json.dumps(data, indent=2).encode("utf-8")
    tmp = path.with_name(path.name + ".tmp")
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            tmp.write_bytes(body)
            settings._replace_retrying(tmp, path)  # noqa: SLF001
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise


def load_form(folder: Path | None = None) -> dict[str, Any] | None:
    """The saved form's usable values; the caller lays them over the defaults. None when the file is there but cannot
    be read (another program holds it, also after a second of trying): it must not be written over. Never raises."""
    try:
        for attempt in range(10):
            data = _read(_folder(folder) / FORM_FILE)
            if data is not None:
                break
            time.sleep(0.1)
        else:
            return None
        return clean({k: v for k, v in data.items() if k not in NOT_RESTORED})
    except Exception:  # noqa: BLE001  (a saved form must never stop the app)
        log.warning("The saved form could not be used; defaults are shown.", exc_info=True)
        return {}


def save_form(snapshot: dict[str, Any], folder: Path | None = None) -> bool:
    """Write `clean(form)`. False (and a warning) when it could not be written: a page must keep working."""
    try:
        _write(_folder(folder) / FORM_FILE, snapshot)
    except (OSError, TypeError, ValueError) as e:
        log.warning("Could not save the form: %s", e)
        return False
    return True


def list_presets(folder: Path | None = None) -> dict[str, dict]:
    """`{name: stored values}`, sorted by name; empty when the file is missing, damaged or unreadable."""
    data = _read(_folder(folder) / PRESETS_FILE) or {}
    return {name: data[name] for name in sorted(data, key=str.casefold) if isinstance(data[name], dict)}


def _presets_for_change(folder: Path | None) -> tuple[Path, dict]:
    path = _folder(folder) / PRESETS_FILE
    data = _read(path)
    if data is None:  # writing now would lose the presets that cannot be read
        raise OSError(f"{path} cannot be read right now")
    return path, data


def save_preset(name: str, form: Mapping[str, Any], folder: Path | None = None) -> str:
    """Store the form's preset keys as `name` (replacing one of that name) and return the name as stored. Raises
    ValueError for an unusable name and OSError when the file cannot be written."""
    name = str(name or "").strip()
    if not name or len(name) > NAME_LIMIT:
        raise ValueError(f"A preset name has 1 to {NAME_LIMIT} characters.")
    path, data = _presets_for_change(folder)
    data[name] = clean({k: form[k] for k in PRESET_KEYS if k in form})
    _write(path, data)
    return name


def delete_preset(name: str, folder: Path | None = None) -> None:
    path, data = _presets_for_change(folder)
    if data.pop(name, None) is not None:
        _write(path, data)


def apply_preset(form: dict[str, Any], values: Mapping[str, Any]) -> list[str]:
    """Set exactly the preset keys of `form`, in place: the preset's value, else the default. Everything else stays.
    While the run continues from an earlier one, the fields that run locks stay too; returns those the preset would
    have changed."""
    defaults = runconfig.form_defaults()
    stored = clean(values)
    new = {k: stored.get(k, defaults[k]) for k in PRESET_KEYS}
    locked = runconfig.START_LOCKED if str(form.get("start_run") or "").strip() else ()
    kept = [k for k in locked if k in new and new[k] != form.get(k)]
    form.update({k: v for k, v in new.items() if k not in locked})
    return kept


# ------------------------------------------------------------------------------------------------------------------
# An earlier run's settings
# ------------------------------------------------------------------------------------------------------------------

def read_run_config(run_dir: str | Path) -> dict:
    """The run's config.yaml as a dict. Raises LoadError with the reason."""
    import yaml

    path = Path(run_dir) / CONFIG_FILE
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise LoadError(f"{path} is not there.") from None
    except (OSError, UnicodeDecodeError, yaml.YAMLError, ValueError, RecursionError) as e:
        raise LoadError(f"{path} cannot be read: {e}") from None
    if not isinstance(raw, dict):
        raise LoadError(f"{path} does not hold a run config.")
    return raw


def _there(name: str, cwd: str | Path | None) -> bool:
    """Whether a file or folder the run named still exists; a relative path is also looked for where the trainer
    runs."""
    try:
        path = Path(name)
        return path.exists() or (not path.is_absolute() and cwd is not None and (Path(cwd) / path).exists())
    except (OSError, ValueError):
        return False


def use_run(form: dict[str, Any], run_dir: str | Path, output_root: str | Path, *, cwd: str | Path | None = None,
            llama_cpp_dir: str | None = None, reserved: Collection[str] = (),
            continue_from: bool = False) -> list[tuple[str, str]]:
    """Fill `form` in place with the settings of the run in `run_dir`, under a free run name and the current output
    folder. `continue_from`: the new run starts from the best checkpoint of that run, on all rows; else it repeats the
    run, its own starting point included. Returns what to tell the user as (`"info"` or `"warn"`, text). Raises
    LoadError and leaves `form` alone when the run's config cannot be used or it has no checkpoint to continue from."""
    raw = read_run_config(run_dir)
    try:
        cfg = rcfg.from_dict(raw)
        new = runconfig.form_from_dict(raw, str(output_root))
    except (rcfg.ConfigError, TypeError, ValueError, AttributeError, OverflowError) as e:
        raise LoadError(f"{Path(run_dir) / CONFIG_FILE} is not a usable config: {e}") from None
    new["name"] = suggest_free_name(output_root, cfg.name, reserved)  # (queued names count)

    notes = [("info", f"Loaded the settings of {Path(run_dir).name}. The new run is named {new['name']}.")]
    if continue_from:
        parent = Path(run_dir).resolve()
        try:
            step = starting.pick(parent)
        except starting.StartRefused as e:
            raise LoadError(str(e)) from None
        new.update(start_run=str(parent), start_step=step, start_data="all", start_unchecked=False)
        notes.append(("info", f"The new run continues from {parent.name}, step {step}: it starts with that LoRA "
                              f"instead of the base model. {parent.name} is not changed. Choose another checkpoint "
                              "under Starting point."))
    elif new["start_run"]:
        if cwd is not None and not Path(new["start_run"]).is_absolute():  # as the trainer reads a relative path
            new["start_run"] = str(Path(cwd) / new["start_run"])
        step = "the best checkpoint" if new["start_step"] is None else f"step {new['start_step']}"
        notes.append(("info", f"It continues from {Path(new['start_run']).name}, {step}, as that run did."))
        why = runconfig.start_problem(new, Path(output_root) / new["name"])
        if why:
            notes.append(("warn", runconfig.plain_start(why)))
    ids = len(cfg.data.held_out.ids or [])
    if ids:
        notes.append(("info", f"Its held-out ids came along ({ids}); they are on the Data page."))
    for source in cfg.data.sources:
        if not _there(source.path, cwd):
            notes.append(("warn", f"Data source not found: {source.path}"))
    if cfg.eval.probes and not _there(cfg.eval.probes, cwd):
        notes.append(("warn", f"Probes file not found: {cfg.eval.probes}"))
    for pairs in cfg.eval.pairs:
        if not _there(pairs, cwd):
            notes.append(("warn", f"Preference pairs file not found: {pairs}"))
    notes += [("warn", text) for text in runconfig.dropped_settings(cfg, llama_cpp_dir=llama_cpp_dir)]
    form.clear()
    form.update(new)
    return notes


__all__ = ["FORM_FILE", "PRESETS_FILE", "PRESET_KEYS", "LoadError", "apply_preset", "clean", "delete_preset",
           "list_presets", "load_form", "read_run_config", "save_form", "save_preset", "use_run"]
