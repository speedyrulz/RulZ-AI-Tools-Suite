"""The files this app keeps in the user's Google Drive that are not a run's own (docs/drive-to-rentals-contract.md,
section 5): ~/.rulztrainer/drive_library.json, one file for every program on this PC.

{"version": 1, "items": {uid: item}}; an item is {"kind": "lora" | "dataset" | "cache", "name", "id", "parent", "size",
"sha256", "at", "state": "uploading" | "ready", ...}, and its uid the first 16 hex of the file's SHA-256. The library is
the only owner of a file's id, size, sha256 and parent: every other record holds the uid. It holds no password, and no
text of this module holds a file id.

Writes are made under a lock that every program shares, through a temporary file. A file that cannot be used is never
written over: problem() says why, every writer raises LibraryError, and only rebuild() starts a new one, keeping the
damaged file beside it. Reading such a library finds nothing in it.

Standard library only: rulz_fleet.py imports this module without PyTorch."""
from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

from .ckptnames import SUFFIX, split_expert
from .train_queue import QueueLock, read_object, replace_file

ENV = "RULZ_DRIVE_LIBRARY_FILE"  # another place for the library (tests)
VERSION = 1
KINDS = ("lora", "dataset", "cache")
STATES = ("uploading", "ready")
LORA_KINDS = ("loras", "best")  # the kinds of a run's files (rulz_fleet) that are LoRAs
FIELDS = ("id", "name", "parent", "size", "sha256")  # an entry: what names a file in Drive
CONFIG_MAX = 256 * 1024  # characters of a run's settings, as JSON, that are kept with its LoRA

_ID = re.compile(r"[A-Za-z0-9_-]{8,200}")  # rulz_drive.ID
_SHA = re.compile(r"[0-9a-f]{64}")
_VALUE = re.compile(r"drive-lora:([0-9a-f]{16})/([^/\\\x00-\x1f\x7f]+)")

DAMAGED = ("The Google Drive library on this PC (drive_library.json) is damaged, so nothing is written over it. "
           "Rebuild it from Google Drive; the damaged file is kept beside the new one.")
NEWER = "The Google Drive library on this PC was written by a newer RulZ AI Trainer: update this one."
BUSY = "The Google Drive library on this PC cannot be opened right now: try again."
UNWRITABLE = "The Google Drive library on this PC cannot be written."
NOT_THERE = "That file is not in the Google Drive library (any more)."
BAD_ENTRY = "That file cannot be recorded in the Google Drive library."
TAKEN = "This file is in the Google Drive library already."
NO_PASSWORDS = "The Google Drive library keeps no password."
# what rulz_drive.problem() found, in words
PROBLEMS = {"": "", "missing": "Google Drive no longer has it", "trashed": "it is in the trash of Google Drive",
            "moved": "it was renamed or moved in Google Drive", "unsure": "Google does not say its checksum",
            "differs": "Google Drive has other bytes"}


class LibraryError(ValueError):
    """What could not be done with the library; its text may be shown."""


def uid_of(sha256: str) -> str:
    """A file's uid: the first 16 hex of its SHA-256."""
    sha = sha256.lower() if isinstance(sha256, str) else ""
    if not _SHA.fullmatch(sha):
        raise LibraryError("That is not a file's checksum.")
    return sha[:16]


def parse_lora(value) -> tuple[str, str] | None:
    """(uid, file name) of a setting's value "drive-lora:<uid>/<file name>"; None for every other value. The one place
    that recognises it: asked before a value is looked for as a file."""
    found = _VALUE.fullmatch(value.strip()) if isinstance(value, str) else None
    return (found[1], found[2]) if found and found[2] not in (".", "..") else None


def lora_value(uid: str, name: str) -> str:
    """The setting's value for a LoRA in Google Drive; parse_lora reads it back."""
    value = f"drive-lora:{uid}/{name}"
    if parse_lora(value) != (uid, name):
        raise LibraryError("That file's name cannot be used as a setting.")
    return value


def _entry_ok(entry) -> bool:
    """Whether a record has all that names a file in Drive, in the right shape."""
    return (isinstance(entry, dict)
            and all(isinstance(entry.get(k), str) for k in ("id", "name", "parent", "sha256"))
            and bool(_ID.fullmatch(entry["id"]) and entry["name"] and _SHA.fullmatch(entry["sha256"]))
            and type(entry.get("size")) is int and entry["size"] >= 0)


def _item_ok(uid: str, item) -> bool:
    return (_entry_ok(item) and item.get("kind") in KINDS and item.get("state") in STATES
            and uid == item["sha256"][:16])


def _bare(entry: dict) -> dict:
    return {k: entry[k] for k in FIELDS}


def _when(value) -> float:
    """A time of a record; 0 for anything that is not one."""
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return value if ok else 0


def _no_password(fields: dict) -> None:
    if any("password" in str(k).lower() for k in fields):
        raise LibraryError(NO_PASSWORDS)


def _run_loras(record):
    """The LoRAs a Fleet run's record has in Google Drive (confirmed files only). The names came from an instance, so
    only .safetensors files are LoRAs."""
    files = record.get("drive_files") if isinstance(record, dict) else None
    for entry in (files.values() if isinstance(files, dict) else ()):
        kinds = entry.get("kinds") if isinstance(entry, dict) else None
        if (isinstance(kinds, list) and any(k in LORA_KINDS for k in kinds) and _entry_ok(entry)
                and entry["name"].endswith(SUFFIX)):
            yield entry


def _about(record: dict) -> dict:
    """What is kept of a run with its LoRA: its job name and, for test images, its settings."""
    out = {"job": str(record.get("job") or "")[:200]}
    config = record.get("config")
    if isinstance(config, dict) and config:
        config = {k: v for k, v in config.items() if "password" not in str(k).lower()}
        with contextlib.suppress(TypeError, ValueError, RecursionError):
            if len(json.dumps(config)) <= CONFIG_MAX:
                out["config"] = config
    return out


def _row(entry: dict, at, origin: str) -> dict:
    """A LoRA as it is listed: no id and no folder."""
    return {"uid": entry["sha256"][:16], "name": entry["name"], "size": entry["size"], "at": _when(at), "from": origin,
            "pair": split_expert(entry["name"].removesuffix(SUFFIX))[1] is not None}


def _write_file(path: Path, data: dict) -> None:
    """The library written whole, to disk before it takes the old one's place; owner-only where there are file modes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")  # (callers hold the lock)
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, indent=1))
            f.flush()
            os.fsync(f.fileno())
        replace_file(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


def _rulz_drive():
    """scripts/vast/rulz_drive.py, which is a script beside its helpers, not a package."""
    vast = str(Path(__file__).resolve().parents[1] / "scripts" / "vast")
    if vast not in sys.path:
        sys.path.append(vast)
    import rulz_drive

    return rulz_drive


class Library:
    """Safe to use from several threads and programs. Every read is of the file as it is now."""

    def __init__(self, path=None):
        """path: the library's file (default: RULZ_DRIVE_LIBRARY_FILE, else ~/.rulztrainer/drive_library.json)."""
        self.path = Path(path or os.environ.get(ENV) or Path.home() / ".rulztrainer" / "drive_library.json")
        self.lock = QueueLock(self.path.with_suffix(".lock"), strict=True)

    def __repr__(self) -> str:
        return "<Library>"

    # ------------------------------------------------ the file

    def _load(self) -> tuple[dict, str]:
        """(the items as the file holds them, ""); ({}, why) when a file is there and cannot be used. No file is an
        empty library."""
        try:
            if not self.path.exists():
                return {}, ""
            data = read_object(self.path)
        except OSError:
            return {}, BUSY
        except (ValueError, RecursionError):
            return {}, DAMAGED
        version, items = data.get("version"), data.get("items")
        if type(version) is int and version > VERSION:
            return {}, NEWER
        return (items, "") if version == VERSION and isinstance(items, dict) else ({}, DAMAGED)

    @contextlib.contextmanager
    def _locked(self):
        try:
            self.lock.__enter__()
        except OSError:
            raise LibraryError(UNWRITABLE) from None
        try:
            yield
        finally:
            self.lock.__exit__(None, None, None)

    def _store(self, items: dict) -> None:
        try:
            _write_file(self.path, {"version": VERSION, "items": items})
        except OSError:
            raise LibraryError(UNWRITABLE) from None
        except (TypeError, ValueError, RecursionError):
            raise LibraryError(BAD_ENTRY) from None

    @contextlib.contextmanager
    def _edit(self):
        """The items, read under the lock and written back when the block ends without an error and changed something.
        Items this version cannot read are written back as they were."""
        with self._locked():
            items, why = self._load()
            if why:
                raise LibraryError(why)
            before = json.dumps(items)
            yield items
            try:
                changed = json.dumps(items) != before
            except (TypeError, ValueError, RecursionError):
                raise LibraryError(BAD_ENTRY) from None
            if changed:
                self._store(items)

    def problem(self) -> str:
        """Why the library cannot be used now, safe to show; "" when it can."""
        return self._load()[1]

    # ------------------------------------------------ reading

    def items(self, kind: str | None = None) -> dict[str, dict]:
        """{uid: item, with its "uid"}, newest first; only of one kind when given. It holds file ids: never an answer
        of a route as it is."""
        rows = [(uid, item) for uid, item in self._load()[0].items()
                if _item_ok(uid, item) and (kind is None or item["kind"] == kind)]
        rows.sort(key=lambda row: _when(row[1].get("at")), reverse=True)
        return {uid: {**item, "uid": uid} for uid, item in rows}

    def get(self, uid: str) -> dict | None:
        """The item of a uid, whatever its state; None when there is none."""
        return self.items().get(uid)

    def entry(self, uid: str) -> dict | None:
        """{"id", "name", "parent", "size", "sha256"} of a file that is whole in Drive ("ready"), else None."""
        item = self.get(uid)
        return _bare(item) if item and item["state"] == "ready" else None

    def loras(self, runs) -> list[dict]:
        """The LoRAs in Google Drive: the library's and those in these Fleet run records, newest first, one row for each
        file: {"uid", "name", "size", "at", "from" ("library" or the run's job), "pair" (one of a high / low noise
        pair)}. A file in both is the library's. No row holds a file id."""
        rows: dict[str, dict] = {}
        for run in runs or ():
            for entry in _run_loras(run):
                row = _row(entry, entry.get("at"), str(run.get("job") or ""))
                if row["uid"] not in rows or row["at"] > rows[row["uid"]]["at"]:
                    rows[row["uid"]] = row
        for uid, item in self.items("lora").items():
            if item["state"] == "ready":
                rows[uid] = _row(item, item.get("at"), "library")
        return sorted(rows.values(), key=lambda row: (row["at"], row["name"]), reverse=True)

    def lora_entry(self, uid: str, runs=()) -> dict | None:
        """entry() for a row of loras(runs), whichever of the two it came from."""
        item = self.get(uid)
        if item and item["kind"] == "lora" and item["state"] == "ready":
            return _bare(item)
        found = [e for run in runs or () for e in _run_loras(run) if e["sha256"][:16] == uid]
        return _bare(max(found, key=lambda e: _when(e.get("at")))) if found else None

    def check(self, items: dict, drive) -> dict[str, str]:
        """Which of these files ({uid: item or entry}) Google still holds as recorded, asked now: {uid: "" or why not}.
        rulz_drive.DriveError when Google cannot be asked, which says nothing about any file."""
        out: dict[str, str] = {}
        folders: dict[str, list[str]] = {}
        for uid, item in items.items():
            if not _entry_ok(item):
                out[uid] = "its record cannot be used"
            elif item.get("state") == "uploading":
                out[uid] = "it is still being uploaded"
            else:
                folders.setdefault(item["parent"], []).append(item["id"])
        seen: dict = {}
        for folder, ids in folders.items():
            seen.update(drive.confirm(ids, folder=folder or None))
        for uid, item in items.items():
            if uid not in out:
                out[uid] = PROBLEMS[_rulz_drive().problem(item, seen.get(item["id"]))]
        return out

    # ------------------------------------------------ writing

    def add(self, kind: str, entry: dict, state: str, **more) -> str:
        """Record a file of Drive and give its uid. An item of the same file is replaced, and keeps what the new one
        does not say; a "ready" one is not replaced by the upload of another copy (LibraryError), so that its id is not
        lost when that upload fails."""
        if kind not in KINDS or state not in STATES or not _entry_ok(entry):
            raise LibraryError(BAD_ENTRY)
        _no_password(more)
        uid = uid_of(entry["sha256"])
        item = {**more, **_bare(entry), "kind": kind, "state": state,
                "at": more.get("at") or entry.get("at") or round(time.time())}
        with self._edit() as items:
            old = items.get(uid)
            if _item_ok(uid, old):
                if (old["sha256"], old["kind"]) != (item["sha256"], kind):
                    raise LibraryError("Another file of the Google Drive library has the same short id.")
                if (old["state"], state) == ("ready", "uploading") and old["id"] != item["id"]:
                    raise LibraryError(TAKEN)
                item = {**old, **item}
            items[uid] = item
        return uid

    def update(self, uid: str, **fields) -> None:
        """Change fields of an item. LibraryError when there is none, or the change would make it unusable."""
        _no_password(fields)
        with self._edit() as items:
            old = items.get(uid)
            if not _item_ok(uid, old):
                raise LibraryError(NOT_THERE)
            item = {**old, **fields}
            if not _item_ok(uid, item):
                raise LibraryError(BAD_ENTRY)
            items[uid] = item

    def drop(self, uid: str) -> None:
        """Forget an item; nothing when there is none. The file in Drive is the caller's to delete."""
        with self._edit() as items:
            items.pop(uid, None)

    def keep_run(self, record: dict) -> int:
        """Record a Fleet run's LoRAs in Google Drive, with the run's job and settings: called before the run's record
        is removed. A file the library has whole already stays as it is (it learns what it did not know of the run).
        Gives the number of the run's LoRAs, 0 without a look at the library when it has none. LibraryError when the
        library cannot be written."""
        found = list(_run_loras(record))
        if not found:
            return 0
        about = _about(record)
        with self._edit() as items:
            for entry in found:
                uid = entry["sha256"][:16]
                old = items.get(uid)
                if _item_ok(uid, old) and old["sha256"] != entry["sha256"]:
                    continue  # (another file with the same short id: never replaced)
                if _item_ok(uid, old) and old["state"] == "ready":
                    items[uid] = {**about, **old}
                else:
                    items[uid] = {**about, **_bare(entry), "kind": "lora", "state": "ready",
                                  "at": _when(entry.get("at")) or round(time.time())}
        return len(found)

    def rebuild(self, drive) -> int:
        """Take into the library the files of Drive that carry this app's mark (Drive.marked()) and are not in it, and
        give their number. A damaged library is kept beside the new one under another name. Google is asked first:
        rulz_drive.DriveError leaves everything as it was."""
        found = self._marked(drive)
        with self._locked():
            items, why = self._load()
            if why == DAMAGED:
                self._keep_damaged()
            elif why:
                raise LibraryError(why)
            new = [uid for uid, item in found.items() if not _item_ok(uid, items.get(uid))
                   or (items[uid]["state"], items[uid]["id"]) == ("uploading", item["id"])]
            if new or why:
                for uid in new:  # (an upload that is settled here keeps what it knew)
                    items[uid] = {**(items[uid] if _item_ok(uid, items.get(uid)) else {}), **found[uid]}
                self._store(items)
        return len(new)

    @staticmethod
    def _marked(drive) -> dict[str, dict]:
        """The items that Drive.marked() describes. Left out: marks of other things (a lent copy), and a file whose
        bytes are no longer the ones of its mark."""
        out: dict[str, dict] = {}
        for entry in drive.marked():
            marks = entry.get("marks") if isinstance(entry, dict) else None
            if (isinstance(marks, dict) and marks.get("rulz") in KINDS and _entry_ok(entry)
                    and marks.get("uid") == entry["sha256"][:16]):
                out.setdefault(marks["uid"], {**_bare(entry), "kind": marks["rulz"], "state": "ready",
                                              "at": _when(entry.get("at")) or round(time.time())})
        return out

    def _keep_damaged(self) -> None:
        """Copy the damaged file beside itself (never over an earlier copy). A copy, not a move: a crash before the new
        library is there leaves the damaged one in place, still reported."""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        target, n = self.path.with_name(f"{self.path.stem}.damaged-{stamp}{self.path.suffix}"), 1
        while target.exists():
            n += 1
            target = self.path.with_name(f"{self.path.stem}.damaged-{stamp}-{n}{self.path.suffix}")
        try:
            shutil.copy2(self.path, target)
        except OSError:
            raise LibraryError(UNWRITABLE) from None
