"""people.json: the people you pressed Recommend for, so the page can be filled for them again.

An entry: {"name", "folders", "trigger", "model", "variant", "goal", "focus", "target", "vram_gb", "base_config",
"time"}. The same person is the same trigger word and the same dataset folders; an entry saved with no trigger word is
filled in by the next one with its folders. The job name is not kept. Nothing here goes to Ask AI, and removing an entry
removes no photo.
"""
from __future__ import annotations

import json
import math
import os
import time
import uuid
from pathlib import Path

from . import jsonstore, settings

PEOPLE_NAME = "people.json"
DAMAGED = "The saved people cannot be read: people.json is damaged. It is kept aside at the next save."
UNREADABLE = "The saved people cannot be read right now: people.json is locked or unreadable."
_CHOICES = {"goal": ("likeness", "balanced", "quick"), "focus": ("face", "face_body"), "target": ("local", "vast")}
_DEFAULTS = {"goal": "balanced", "focus": "face_body", "target": "local"}


def people_path() -> Path:
    return settings.config_dir() / PEOPLE_NAME


def _text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def norm(folder) -> str:
    return os.path.normcase(os.path.normpath(str(folder)))


def norm_set(folders) -> frozenset:
    return frozenset(norm(f) for f in folders)


def default_name(trigger: str, folders: list) -> str:
    return trigger or (Path(folders[0]).name or str(folders[0]) if folders else "")


def _parse_entry(value) -> dict | None:
    if not isinstance(value, dict):
        return None
    folders = value.get("folders") if isinstance(value.get("folders"), list) else []
    folders = [f.strip() for f in folders if isinstance(f, str) and f.strip() and "\n" not in f and "\0" not in f]
    model = _text(value.get("model"))
    if not folders or not model:
        return None
    trigger = _text(value.get("trigger"))
    out = {"name": _text(value.get("name")) or default_name(trigger, folders), "folders": folders, "trigger": trigger,
           "model": model, "variant": _text(value.get("variant")), "base_config": _text(value.get("base_config"))}
    for key, allowed in _CHOICES.items():
        out[key] = value.get(key) if value.get(key) in allowed else _DEFAULTS[key]
    for key in ("vram_gb", "time"):
        number = value.get(key)
        fine = isinstance(number, (int, float)) and not isinstance(number, bool) and 0 < number < math.inf
        out[key] = float(number) if fine else None
    return out


store = jsonstore.Store(people_path, _parse_entry)


def read() -> tuple[dict, str]:
    """({id: entry}, what is wrong with the file or ""). Reads the file."""
    path = people_path()
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}, ""
    except UnicodeError:
        return {}, DAMAGED
    except OSError:
        return {}, UNREADABLE
    try:
        return store._parse(text), ""
    except (ValueError, RecursionError):
        return {}, DAMAGED


def find(data: dict, folders: list, trigger: str) -> str | None:
    """The id of the entry with this trigger word and these folders."""
    wanted = norm_set(folders)
    return next((key for key, e in data.items()
                 if e["trigger"] == trigger.strip() and norm_set(e["folders"]) == wanted), None)


def remember(entry: dict) -> str:
    """Save or update the person of `entry` (a renamed one keeps the name) and return the id. Raises OSError."""
    found: list[str] = []

    def edit(data: dict) -> None:
        # saved with no trigger word and recommended again (the scan fills it from the folder): the same person
        key = find(data, entry["folders"], entry["trigger"]) or find(data, entry["folders"], "")
        name = data[key]["name"] if key else ""
        if key and not data[key]["trigger"] and name == default_name("", data[key]["folders"]):
            name = ""  # never renamed: named after the trigger word it has now
        key = key or uuid.uuid4().hex
        data[key] = _parse_entry({**entry, "name": name, "time": time.time()})
        if data[key] is None:
            del data[key]
        found.append(key)

    store.change(edit)
    return found[0]


def rename(key: str, name: str) -> None:
    def edit(data: dict) -> None:
        if key in data and name.strip():
            data[key]["name"] = name.strip()

    store.change(edit)


def delete(key: str) -> None:
    store.change(lambda data: data.pop(key, None))


def options(data: dict) -> dict:
    """{id: what the select shows}, by name; two equal names also show their folder."""
    names = [e["name"].casefold() for e in data.values()]
    out = {}
    for key, e in sorted(data.items(), key=lambda item: (item[1]["name"].casefold(), item[0])):
        twice = names.count(e["name"].casefold()) > 1
        out[key] = f"{e['name']} ({e['folders'][0]})" if twice else e["name"]
    return out
