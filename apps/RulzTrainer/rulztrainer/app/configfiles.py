"""Config files and the classic page's saved state, shared by the classic Train tab (webui.py) and the new UI's routes
(trainroutes.py; docs/new-ui-contract.md, "Config files"): one copy of each rule, plain functions (no page, no dialog).

- path_gate: the one place that decides what a typed path may be used for, on both pages (the owner's rule of
  2026-12-09: a Load appends the newer options only to a .yaml / .yml file, a Save writes only a .yaml / .yml file).
- loaded_message: the sentence a Load or a config upload ends with, and the newer options a Load appends to its file.
- save_config: write a config file, never over one that is there unless asked to.
- classic_to_draft / draft_to_classic / classic_text: the classic page's saved state (.webui_form.json, the engine's
  fields at its top level) and the draft's whole state (draft.Draft.whole_state: the engine's fields under "engine"),
  each way."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

from rulztrainer.config import TrainConfig

APP_ROOT = Path(__file__).resolve().parents[2]  # apps/RulzTrainer (webui.ROOT)
# the engine's page state (rules.RulesEngine.page_state) without the Advanced state: at the classic file's top level,
# under "engine" in the draft's
ENGINE_KEYS = ("preset_snapshot", "prodigyplus_held", "save_path_typed", "last_save_path", "hf_source_by_family",
               "turbo_none_by_family", "explicit_arch")
# what the classic file keeps of the page around the form, which the draft has none of: kept from the file there
CLASSIC_PAGE_KEYS = ("advanced", "wizard_set_up", "wizard_goal")
EXAMPLE_REFUSAL = "configs/example.yaml ships with RulZ AI Trainer; save under another name."
SAVE_EXTENSION_REFUSAL = "Save a config as a .yaml or .yml file."
APPEND_EXTENSION_REFUSAL = "Only a .yaml or .yml file gets the newer options added."
CONFIG_SUFFIXES = (".yaml", ".yml")
UPLOAD_MAX = 2_000_000  # bytes: the classic upload's max_file_size
APPENDED_NOTE = "The newer options added to the file stay in it."
PATH_KINDS = ("load", "append", "save", "dataset")


def is_config_name(path: str) -> bool:
    """Whether the path's file name ends in .yaml or .yml (any case)."""
    return re.split(r"[\\/]", str(path))[-1].lower().endswith(CONFIG_SUFFIXES)


def path_gate(kind: str, path: str) -> tuple[bool, str | None, str]:
    """The one place that decides what a path typed on either page (or sent to the new UI's routes) may be used for:
    (ok, error code, text).

    - "load": a config file to read (the Config file box's Load, draft/load): any path, as before.
    - "append": a file a Load that worked may add the newer options to: only a .yaml / .yml file (any case); for any
      other name the options take their defaults without being added (a JSON settings file stays JSON).
    - "save": a file the Train tab's Save, the Wizard's Save config or draft/save writes: only a .yaml / .yml file,
      else "extension" with SAVE_EXTENSION_REFUSAL.
    - "dataset": a folder the "add a folder" buttons or train/datasets add to the list: any path, as before.

    The owner's rule of 2026-12-09 (both pages); configs/example.yaml is refused by its own check. UNC paths are
    taken as before."""
    if kind not in PATH_KINDS:
        raise ValueError(f"unknown path kind {kind!r}")
    if kind == "save" and not is_config_name(path):
        return False, "extension", SAVE_EXTENSION_REFUSAL
    if kind == "append" and not is_config_name(path):
        return False, "extension", APPEND_EXTENSION_REFUSAL
    return True, None, ""


def is_repo_example(path: str, root: Path | None = None) -> bool:
    """configs/example.yaml ships with the repo; never modify it (a local change would block `git pull`). A relative
    path is the app folder's (webui._is_repo_example)."""
    root = APP_ROOT if root is None else Path(root)
    p = Path(path)
    p = p if p.is_absolute() else root / p
    try:
        return p.resolve() == (root / "configs" / "example.yaml").resolve()
    except OSError:
        return False


def config_file_name(job_name: str) -> str:
    """A job name as a file name that is safe on every system (the classic Download's)."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", job_name).strip(" .")
    return f"{name or 'config'}.yaml"


def _names(missing: list[str]) -> str:
    return ", ".join(missing[:12]) + (f" and {len(missing) - 12} more" if len(missing) > 12 else "")


def loaded_message(kind: str, where: str, cfg: TrainConfig, missing: list[str], unknown: list[str], *,
                   is_example: bool = False, append: Callable | None = None) -> dict:
    """What a Load that worked says, and does to its file: kind "path" (the Config file box's Load: the options the
    file lacks are appended to it with their defaults, TrainConfig.append_missing, unless it is the repo's
    configs/example.yaml, path_gate("append") refuses its name (not .yaml / .yml) or the append fails) or "upload" (a
    config picked in the browser: never appended). Call it only after the form took the config (a load that fails
    appends nothing).

    {"message": the classic status text, "appended": [keys added to the file], "defaults": [keys that took their
    defaults without being added], "ignored": [keys this version no longer has], "notify": the classic page's extra
    notice or None, "note": APPENDED_NOTE when lines were appended (an Undo of the load leaves them), else ""}."""
    out = {"appended": [], "defaults": [], "ignored": list(unknown), "notify": None, "note": ""}
    if kind == "upload":
        msg = f"Loaded {where}"
        if missing:
            msg += f". {len(missing)} newer options use their defaults"
            out["defaults"] = list(missing)
        if unknown:
            msg += f". Ignored options this version no longer has: {', '.join(unknown)}"
        out["message"] = msg
        return out
    if kind != "path":
        raise ValueError(f"unknown load kind {kind!r}")
    msg = f"Loaded {where}"
    if missing:
        names = _names(missing)
        if is_example or not path_gate("append", where)[0]:
            msg += f". {len(missing)} newer options use their defaults: {names}"
            out["defaults"] = list(missing)
        else:
            try:
                (append or TrainConfig.append_missing)(where, cfg, missing)
                msg += f". Added {len(missing)} newer options to the file with their defaults: {names}"
                out["appended"], out["note"] = list(missing), APPENDED_NOTE
            except OSError as e:
                msg += f". {len(missing)} newer options use their defaults ({names}); could not add them to the " \
                       f"file: {e}"
                out["defaults"] = list(missing)
        out["notify"] = (f"{len(missing)} options are new since this config was saved; they are now in the form with "
                         "their defaults")
    if unknown:
        msg += f". Ignored options this version no longer has: {', '.join(unknown)}"
    out["message"] = msg
    return out


def save_config(cfg: TrainConfig, path: str, replace: bool = False) -> dict:
    """Write cfg to path (relative to the working folder, as cfg.save opens it; missing folders are made), as the
    classic Save and the wizard's Save config do once the person said yes: a file that is already there is written
    over only with `replace`. {"ok": True, "path"} when written; {"ok": False, "code": "exists", "path"} when a file
    is there and replace is false; {"ok": False, "code": "extension", "path", "message"} for a name path_gate("save")
    refuses (nothing written; the callers check it first, with their own way of saying it). An OSError of the write
    is raised (the classic page does not catch it)."""
    ok, code, text = path_gate("save", path)
    if not ok:
        return {"ok": False, "code": code, "path": path, "message": text}
    if not replace and Path(path).is_file():
        return {"ok": False, "code": "exists", "path": path}
    cfg.save(path)
    return {"ok": True, "code": None, "path": path}


# ---- the run-set file beside a saved config (release 3b): configs/<name>.runset.json holds the several-seeds choice
RUN_SET_SUFFIX = ".runset.json"
RUN_SET_KEY = "rulztrainer_run_set"


def run_set_path(config_path) -> Path:
    """configs/<name>.runset.json for configs/<name>.yaml (or .yml): the same folder, the name's stem."""
    p = Path(config_path)
    return p.with_name(p.stem + RUN_SET_SUFFIX)


def _is_run_set_file(path: Path) -> bool:
    """Whether the file is one of ours: JSON that holds RUN_SET_KEY."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):  # (a file that cannot be decoded is not ours)
        return False
    return isinstance(data, dict) and RUN_SET_KEY in data


def read_run_set(config_path) -> tuple[dict, str]:
    """(run_as, notice) for a Load of a .yaml / .yml config: the run-set file beside it as {"mode": "seeds", "seeds"},
    one run ({"mode": "one", "seeds": ""}, no notice) when there is no such file or the config is not a .yaml / .yml
    file, one run with a notice when the file cannot be used (not JSON, not ours, a version this one does not know, a
    seeds text that is not one)."""
    from . import seeds

    one = dict(seeds.ONE)
    if not is_config_name(str(config_path)):
        return one, ""
    path = run_set_path(config_path)
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return one, ""
    except UnicodeDecodeError:
        return one, f"{path.name} could not be used (it is not UTF-8 text): the run set is one run."
    except OSError as e:
        return one, f"{path.name} could not be read ({e}): the run set is one run."
    try:
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get(RUN_SET_KEY) != 1:
            raise ValueError("it is not a run-set file of this version")
        text = data.get("seeds")
        if not isinstance(text, str) or len(text) > seeds.SEEDS_TEXT_MAX:
            raise ValueError("its seeds are not text of a usable length")
        seeds.parse_again_seeds(text)
    except ValueError as e:
        return one, f"{path.name} could not be used ({e}): the run set is one run."
    return {"mode": "seeds", "seeds": text}, ""


def write_run_set(config_path, run_as: dict) -> str:
    """After a config was saved as .yaml / .yml: its run-set file follows the draft's run set. Mode seeds writes the file
    (whole or not at all); mode one deletes a file of that exact name only when it is ours (holds RUN_SET_KEY). A file
    of that name that is not ours is never written over or deleted. Returns a notice ("" when all went as asked)."""
    import os

    path = run_set_path(config_path)
    try:
        if (run_as or {}).get("mode") == "seeds":
            if path.exists() and not _is_run_set_file(path):
                return f"{path.name} is there and is not a run-set file of this app: left alone, so the seeds were not " \
                       "saved with the config."
            import tempfile

            text = json.dumps({RUN_SET_KEY: 1, "seeds": run_as.get("seeds") or ""}, indent=1)
            fd, name = tempfile.mkstemp(dir=str(path.parent), prefix=path.stem + ".", suffix=".tmp")  # (unique, new)
            replaced = False
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(text)
                os.replace(name, path)
                replaced = True
            finally:
                if not replaced:  # (only the temp file this call made)
                    try:
                        os.unlink(name)
                    except OSError:
                        pass
        elif path.exists() and _is_run_set_file(path):
            path.unlink()
    except OSError as e:
        return f"The config was saved, but its run-set file {path.name} could not be updated: {e}"
    return ""


def classic_to_draft(classic: dict) -> dict:
    """The classic page's saved state as a state draft.Draft.replace takes: its form and loaded config as they are,
    the engine's fields (only those the file has: an older file stays restore's own) under "engine", the Identity
    preset's note in "kept", and the setup Wizard's record as the draft's Guide record ("guide", release 3a):
    wizard_set_up, wizard_goal, wizard_model_auto and wizard_kinds as set_up, goal, model_auto and kinds (the draft
    checks each again: no goal is character, a goal text it does not know leaves the draft not set up (below), a family values' record that does not fit the form's
    family is noted afresh). Whose each value is and the Advanced switch are not carried (the file has no record of
    whose a value is: Draft.from_classic_checked decides it, the family values the Wizard put in and that still hold
    them the app's; the draft has no Advanced switch)."""
    if not isinstance(classic, dict) or not isinstance(classic.get("form"), dict):
        raise ValueError("the classic page's saved settings have no form")
    engine = {k: classic[k] for k in ENGINE_KEYS if k in classic}
    note = classic.get("preset_note")
    kept = {"preset_note": note} if isinstance(note, str) and note else {}
    # (no goal: a file from before the goal was saved, character as the classic restore_goal reads it; a goal text the
    # Guide does not know: not this version's set-up record, so it comes over not set up. The classic page always
    # writes a known goal, Wizard.restore_goal)
    from .guide import WIZARD_GOALS

    goal = classic.get("wizard_goal")
    set_up = bool(classic.get("wizard_set_up", False)) and (goal is None or goal in WIZARD_GOALS)
    guide = {"set_up": set_up, "goal": goal,
             "model_auto": classic.get("wizard_model_auto"), "kinds": classic.get("wizard_kinds")}
    return {"form": dict(classic["form"]), "base": classic.get("base"), "engine": engine, "kept": kept,
            "guide": guide}


def draft_to_classic(state: dict, existing: dict | None) -> dict:
    """The draft's whole state (Draft.whole_state) as the classic page's saved state: the form, the loaded config and
    the engine's fields at the top level, the Identity preset's note; from the classic file as it is (`existing`,
    None when there is none): the Advanced switch. The Wizard's flags: a draft the Guide set up (release 3a) gives
    its own (wizard_set_up true, wizard_goal, wizard_model_auto with only the family values that are still the app's,
    wizard_kinds), so the classic Wizard gives back on a model switch what the draft would; a draft never set up keeps
    the file's set-up flag and goal (none: false, absent) and writes no wizard_model_auto: the classic page's Wizard
    notes the family on its reload and applies nothing."""
    existing = existing if isinstance(existing, dict) else {}
    engine = state.get("engine") or {}
    guide = state.get("guide") if isinstance(state.get("guide"), dict) else {}
    out = {"form": state["form"], "base": state.get("base"),
           "advanced": bool(existing.get("advanced", False)),
           "wizard_set_up": bool(existing.get("wizard_set_up", False))}
    if "wizard_goal" in existing:
        out["wizard_goal"] = existing["wizard_goal"]
    if guide.get("set_up") is True:
        out["wizard_set_up"] = True
        out["wizard_goal"] = guide.get("goal") or "character"
        auto = guide.get("model_auto")
        if isinstance(auto, dict) and isinstance(auto.get("applied"), dict):
            owners = set(state.get("origins") or ())
            applied = {k: v for k, v in auto["applied"].items() if k not in owners}
            out["wizard_model_auto"] = {"family": auto.get("family"), "applied": applied,
                                        "prev": {k: v for k, v in (auto.get("prev") or {}).items() if k in applied}}
        if isinstance(guide.get("kinds"), dict):
            out["wizard_kinds"] = guide["kinds"]
    out["preset_note"] = str((state.get("kept") or {}).get("preset_note") or "")
    for k in ENGINE_KEYS:
        if k in engine:
            out[k] = engine[k]
    return out


def classic_text(state: dict, existing: dict | None) -> str:
    """The text draft/to-classic writes to .webui_form.json (draft_to_classic, as the page's own JSON)."""
    return json.dumps(draft_to_classic(state, existing), indent=1, default=str)
