"""Reuse settings: the Train page's form kept between starts, named presets of it, and loading a past run's settings
into it. No torch.

Never kept or loaded: what continues an earlier run (a fine-tune's delta, fixed held-out songs), the Race group (a
forgotten one would be sent to vast.ai as several paid runs) and a licence acceptance.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import yaml

from .. import resume, runfolder
from . import settings as settings_mod
from . import statefile
from .jobs import job_taken, safe_job_name
from .runconfig import clean_form, form_defaults, form_from_config, output_root_of

FORM_FILE = ".webui_form.json"
PRESETS_FILE = ".webui_presets.json"
VERSION = 1
NOT_KEPT = ("ft_resume", "probes_held_out", "race_setting", "race_values")
NOT_IN_PRESETS = ("name", "dataset", "output_root")  # so that a preset works on any dataset


def _read(file: str, key: str) -> dict[str, Any]:
    """The object under `key` in a state file of the app folder, {} without one. A damaged file is kept under another
    name and the user is told. OSError when the file cannot be read now (then it must not be written over)."""
    path = settings_mod.app_dir() / file
    try:
        data = statefile.read(path, VERSION)
        value = {} if data is None else data.get(key)
        if not isinstance(value, dict):
            raise statefile.Damaged(f"no {key}")
    except statefile.Damaged:
        kept = statefile.set_aside(path)
        settings_mod.warn(f"The saved {key} file was damaged. It was kept as {kept}.")
        return {}
    return value


# ------------------------------------------------------------------------------------------------- the remembered form

def remembered(form: dict[str, Any], default_output: str) -> dict[str, Any]:
    """What `write_form` saves. `default_output`: the Settings page's output folder at this moment."""
    return {"values": {k: form[k] for k in form_defaults() if k in form and k not in NOT_KEPT},
            "default_output": default_output}


def write_form(data: dict[str, Any]) -> None:
    statefile.write(settings_mod.app_dir() / FORM_FILE, VERSION, {"form": data})


def read_form(default_output: str) -> dict[str, Any]:
    """The values to lay over `form_defaults` at start. The dataset only when its folder is still there; the output
    folder only while the Settings page's is the one it was saved under (a newer choice there wins)."""
    data = _read(FORM_FILE, "form")
    saved = data.get("values")
    if not isinstance(saved, dict):
        return {}
    values = clean_form({k: v for k, v in saved.items() if k not in NOT_KEPT})[0]
    if not (values.get("dataset") and Path(values["dataset"]).is_dir()):
        values.pop("dataset", None)
    if data.get("default_output") != default_output or not values.get("output_root"):
        values.pop("output_root", None)
    return values


# ------------------------------------------------------------------------------------------------------------ presets

def presets() -> dict[str, dict]:
    return {name: value for name, value in _read(PRESETS_FILE, "presets").items() if isinstance(value, dict)}


def _write_presets(data: dict[str, dict]) -> None:
    statefile.write(settings_mod.app_dir() / PRESETS_FILE, VERSION, {"presets": data})


def save_preset(name: str, form: dict[str, Any]) -> None:
    skip = NOT_KEPT + NOT_IN_PRESETS
    _write_presets({**presets(), name: {k: form[k] for k in form_defaults() if k in form and k not in skip}})


def delete_preset(name: str) -> None:
    _write_presets({k: v for k, v in presets().items() if k != name})


# ------------------------------------------------------------------------------------------------- loading into a form

def _replace(form: dict[str, Any], values: dict[str, Any]) -> None:
    """Put `values` (a whole form) in place of the page's. An acceptance of YuE2's licence stays only when the page
    was already on YuE2 with it: none ever comes with what is loaded."""
    accepted = form.get("family") == values["family"] == "yue2" and form.get("license_accepted") is True
    form.clear()
    form.update(values)
    if accepted:
        form["license_accepted"] = True


def _hidden(values: dict[str, Any]) -> list[str]:
    """A sentence for a loaded value the Train page has no field for (a line in its Model card shows it)."""
    if values["timestep_mode"] == "reference":
        return []
    return [f"Timestep mode {values['timestep_mode']} was loaded. This page has no field for it: a line in the Model "
            "card shows it, with a button that sets it back to the default."]


def load_preset(form: dict[str, Any], name: str) -> dict[str, Any]:
    """Load a preset into `form` and return the note for the page: {"title", "lines"}."""
    saved = presets().get(name)
    if saved is None:
        raise ValueError(f"The preset {name} is not there any more.")
    skip = NOT_KEPT + NOT_IN_PRESETS
    good, dropped = clean_form({k: v for k, v in saved.items() if k not in skip})
    values = {**form_defaults(), **good, **{k: form.get(k, "") for k in NOT_IN_PRESETS}}
    lines = ["Not loaded, because this version does not offer the saved value: "
             + ", ".join(k.replace("_", " ") for k in dropped) + "."] if dropped else []
    _replace(form, values)
    return {"title": f"Loaded the preset {name}. Run name, dataset and output folder are as they were.",
            "lines": lines + _hidden(values)}


def read_run(run: str | Path, form: dict[str, Any], hf_cache_dir: str = "") -> tuple[dict[str, Any], dict[str, Any]]:
    """A past run's settings as a whole form, and the note for the page. `form` is the one on the page: its output
    folder stays, and its dataset when the run's is not on this computer. Changes nothing: `use_run` does."""
    run = Path(run)
    try:
        cfg = dataclasses.asdict(runfolder.run_config(run))
        values, notes = form_from_config(cfg, hf_cache_dir)
    except (OSError, ValueError, TypeError, yaml.YAMLError) as e:
        raise ValueError(f"The settings of {run.name} cannot be read: {e}") from e
    values["output_root"] = form.get("output_root", "")
    root = output_root_of(values)
    name = safe_job_name(run.name)
    values["name"] = resume.next_name(name, root) if job_taken(root, name) else name
    title = f"Loaded the settings of {run.name}. New run name: {values['name']}. The output folder is as it was."
    dataset = resume.APP / cfg["dataset"]  # an absolute path stays as it is
    if dataset.is_dir():
        values["dataset"] = str(dataset)
    else:
        values["dataset"] = form.get("dataset", "")
        notes.insert(0, f"The dataset folder {cfg['dataset']} is not on this computer, so the Dataset folder field "
                        "is as it was. Check it.")
    return values, {"title": title, "lines": notes + _hidden(values)}


def use_run(form: dict[str, Any], loaded: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    """Put what `read_run` read into `form` and return the note."""
    values, note = loaded
    _replace(form, values)
    return note
