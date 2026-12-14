"""Saved checklists: a description and its checklist kept under a name, so a later search can pick it
instead of asking the model again. One JSON file (AppSettings.checklists_path):

    {"version": 1, "checklists": [{"name", "prompt", "tag_id", "rubric", "saved_at"}, ...]}

Every call reads the file and (for changes) writes it back under one lock, so the file is the only
copy. The calls do disk work: run them in a worker thread."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

from image_detection.rubrics import TAG_ID_RE

from .storage import REPLACE_TRIES, _unlink_quietly, json_bytes

log = logging.getLogger("crawler_app.checklists")

VERSION = 1
MAX_CHECKLISTS = 200
NAME_MAX = 80
PROMPT_MAX = 300
RUBRIC_MAX = 2000
_FIELDS = ("name", "prompt", "tag_id", "rubric", "saved_at")


class ChecklistError(Exception):
    """A request that cannot be done; `status` is the HTTP status the route answers with."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def clean_name(name: object) -> str:
    text = name.strip() if isinstance(name, str) else ""
    if not text:
        raise ChecklistError(422, "Give the checklist a name.")
    if len(text) > NAME_MAX:
        raise ChecklistError(422, f"The name can be at most {NAME_MAX} characters.")
    return text


def _clean(name: object, prompt: object, tag_id: object, rubric: object) -> tuple[str, str, str, str]:
    name = clean_name(name)
    prompt = prompt.strip() if isinstance(prompt, str) else ""
    if not prompt or len(prompt) > PROMPT_MAX:
        raise ChecklistError(422, f"The description must be 1 to {PROMPT_MAX} characters.")
    rubric = rubric.strip() if isinstance(rubric, str) else ""
    if not rubric or len(rubric) > RUBRIC_MAX:
        raise ChecklistError(422, f"The checklist must be 1 to {RUBRIC_MAX} characters.")
    if not isinstance(tag_id, str) or not TAG_ID_RE.fullmatch(tag_id):
        raise ChecklistError(422, "The tag name must be snake_case: lowercase letters, digits, underscores (max 64).")
    return name, prompt, tag_id, rubric


def _entry_ok(e: Any) -> bool:
    """An entry that would pass a save (and has its saved_at)."""
    if not isinstance(e, dict) or not all(isinstance(e.get(k), str) for k in _FIELDS):
        return False
    try:
        return _clean(e["name"], e["prompt"], e["tag_id"], e["rubric"]) == (e["name"], e["prompt"], e["tag_id"], e["rubric"])
    except ChecklistError:
        return False


def _is_other_version(doc: dict) -> bool:
    """A file that says it is another version number (a missing or non-number version is just damage)."""
    v = doc.get("version")
    return type(v) is int and v != VERSION


class ChecklistStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    # ---- file ------------------------------------------------------------------------

    def _load(self, for_write: bool = False) -> list[dict[str, str]]:
        """The saved entries. No file = none. A version 1 file that cannot be read as a checklist file
        (damaged, or with an invalid entry) is moved aside (never deleted, never overwritten) and the list
        starts empty. A file of another version is left alone: its valid entries are listed, and
        `for_write` (the caller is about to save, rename or delete) refuses with 409."""
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return []
        except OSError as e:
            raise ChecklistError(500, f"Could not read the saved checklists: {e}")
        try:
            doc = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            doc = None
        if isinstance(doc, dict) and isinstance(doc.get("checklists"), list):
            if _is_other_version(doc):
                if for_write:
                    raise ChecklistError(
                        409, "The saved checklists were written by a newer version of the app; update it to change them."
                    )
                return [{k: e[k] for k in _FIELDS} for e in doc["checklists"] if _entry_ok(e)]
            if all(_entry_ok(e) for e in doc["checklists"]):
                return [{k: e[k] for k in _FIELDS} for e in doc["checklists"]]
        aside = self.path.with_name(f"{self.path.name}.bad-{time.strftime('%Y%m%d-%H%M%S')}")
        n = 2
        while aside.exists():  # two bad files in one second
            aside = self.path.with_name(f"{self.path.name}.bad-{time.strftime('%Y%m%d-%H%M%S')}-{n}")
            n += 1
        try:
            os.replace(self.path, aside)
        except OSError as e:
            # Not moved, so the next save would overwrite it: refuse instead.
            raise ChecklistError(500, f"The saved checklists file is damaged and could not be moved aside: {e}")
        log.warning("%s could not be read as a checklist file; moved to %s and starting empty", self.path, aside.name)
        return []

    def _write(self, entries: list[dict[str, str]]) -> None:
        """Atomic: written beside the file, then put in place (retried while a reader holds it, as
        matches.json is)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".part")
        try:
            tmp.write_bytes(json_bytes({"version": VERSION, "checklists": entries}, indent=2))
            for attempt in range(REPLACE_TRIES):
                try:
                    os.replace(tmp, self.path)
                    return
                except PermissionError:
                    if attempt == REPLACE_TRIES - 1:
                        raise
                    time.sleep(0.05)
        except OSError as e:
            _unlink_quietly(tmp)
            raise ChecklistError(500, f"Could not save the checklists: {e}")
        except BaseException:
            _unlink_quietly(tmp)
            raise

    @staticmethod
    def _find(entries: list[dict[str, str]], name: str) -> int:
        folded = name.casefold()
        return next((i for i, e in enumerate(entries) if e["name"].casefold() == folded), -1)

    # ---- the calls -------------------------------------------------------------------

    def list_all(self) -> list[dict[str, str]]:
        with self._lock:
            entries = self._load()
        return sorted(entries, key=lambda e: (e["name"].casefold(), e["name"]))

    def save(self, name: str, prompt: str, tag_id: str, rubric: str, overwrite: bool = False) -> dict[str, str]:
        name, prompt, tag_id, rubric = _clean(name, prompt, tag_id, rubric)
        entry = {"name": name, "prompt": prompt, "tag_id": tag_id, "rubric": rubric,
                 "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with self._lock:
            entries = self._load(for_write=True)
            i = self._find(entries, name)
            if i >= 0:
                if not overwrite:
                    raise ChecklistError(409, f"A saved checklist named '{entries[i]['name']}' already exists.")
                entries[i] = entry
            else:
                if len(entries) >= MAX_CHECKLISTS:
                    raise ChecklistError(409, f"You can keep at most {MAX_CHECKLISTS} saved checklists. Delete one first.")
                entries.append(entry)
            self._write(entries)
        return entry

    def rename(self, name: str, new_name: str) -> dict[str, str]:
        new_name = clean_name(new_name)
        with self._lock:
            entries = self._load(for_write=True)
            i = self._find(entries, name if isinstance(name, str) else "")
            if i < 0:
                raise ChecklistError(404, "No saved checklist with that name.")
            j = self._find(entries, new_name)
            if j >= 0 and j != i:  # changing only the capitals of its own name is fine
                raise ChecklistError(409, f"A saved checklist named '{entries[j]['name']}' already exists.")
            entries[i] = {**entries[i], "name": new_name}
            self._write(entries)
            return entries[i]

    def delete(self, name: str) -> None:
        with self._lock:
            entries = self._load(for_write=True)
            i = self._find(entries, name if isinstance(name, str) else "")
            if i < 0:
                raise ChecklistError(404, "No saved checklist with that name.")
            del entries[i]
            self._write(entries)
