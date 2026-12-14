#!/usr/bin/env python3
# Copied from rulztrainer 4.33.0 apps/RulzTrainer/scripts/vast/rulz_machines.py
# Adapted for RulZ Music Trainer: only APP (the `app` written into an entry) differs.
"""The vast.ai machines the user never wants offered again (ignored) and the ones they like (favorites), shared by
every RulZ app that searches vast.ai offers (docs/vast-ignore-contract.md, which this file follows exactly). What is
marked is a machine: vast.ai's `machine_id`, not an offer id (those change every listing). A machine is either
ignored or a favorite, never both. Entries never expire; the user removes them.

    python scripts/vast/rulz_machines.py list
    python scripts/vast/rulz_machines.py ignore 12345 --note "slow download"
    python scripts/vast/rulz_machines.py favorite 23456 --note "fast" --dph 0.82
    python scripts/vast/rulz_machines.py unignore 12345
    python scripts/vast/rulz_machines.py unfavorite 23456

The file is read fresh at every search. A file that cannot be read gives empty lists for filtering plus an error the
app shows once; writing refuses to replace a damaged or newer file. Standard library only."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

APP = "music-trainer"  # MT: the catalog id written into `app` for an entry this app adds
VERSION = 1
FILE_NAME = "vast-machines.json"
ENV_NAME = "RULZ_VAST_MACHINES_FILE"
NOTE_LIMIT = 200
LOCK_WAIT = 3.0  # seconds a writer waits for another writer's lock
LOCK_RETRY = 0.1
LOCK_STALE = 30.0  # a lock file older than this is a dead writer's
RENAME_TRIES = 5
RENAME_RETRY = 0.1
ERROR_READ = "The vast.ai machine list could not be read: {}."
ERROR_WRITE = "The vast.ai machine list was not changed: {}."


class MachinesError(Exception):
    """The list could not be read or changed; the message is one sentence for the screen."""


def machine_id(v) -> int | None:
    """A positive integer machine id, else None (0, missing, negative, a bool, a float with a fraction, text that is
    not plain digits). A JSON key is a string: "12345" is machine 12345."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v if v > 0 else None
    if isinstance(v, float):
        return int(v) if math.isfinite(v) and v > 0 and v == int(v) else None
    if isinstance(v, str):  # only ASCII digits, positive value: "012" is machine 12, " 12" is nothing
        return int(v) if v.isascii() and v.isdigit() and int(v) > 0 else None
    return None


def _price(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
        return None
    return float(v)


def path() -> Path:
    """RULZ_VAST_MACHINES_FILE when set and not empty, else the per-user file (Windows: %APPDATA%\\RulZ AI Tools Suite,
    elsewhere $XDG_CONFIG_HOME/rulz-ai-tools-suite)."""
    override = os.environ.get(ENV_NAME)
    if override and override.strip():
        return Path(override)
    if os.name == "nt":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "RulZ AI Tools Suite" / FILE_NAME
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "rulz-ai-tools-suite" / FILE_NAME


def _parse(text: str) -> dict:
    """The file's content as a dict, or MachinesError saying why it cannot be used."""
    try:
        data = json.loads(text)
    except ValueError:
        raise MachinesError("it is not valid JSON") from None
    if not isinstance(data, dict):
        raise MachinesError("it is not a JSON object")
    version = data.get("version", VERSION)
    if isinstance(version, bool) or not isinstance(version, int):
        raise MachinesError("its version is not a number")
    if version > VERSION:
        raise MachinesError(f"it is version {version}, newer than this app understands ({VERSION})")
    for name in ("ignored", "favorites"):
        if not isinstance(data.get(name, {}), dict):
            raise MachinesError(f"its {name} list is not an object")
    return data


def _load(p: Path) -> dict | None:
    """The parsed file, None when it does not exist, MachinesError when it is there but unusable."""
    try:
        raw = p.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as e:
        raise MachinesError(f"the file cannot be opened ({type(e).__name__})") from None
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise MachinesError("it is not UTF-8 text") from None
    return _parse(text)


def _view(mid: int, entry) -> dict:
    e = entry if isinstance(entry, dict) else {}

    def text(k):
        v = e.get(k)
        return v if isinstance(v, str) else ""

    return {"machine_id": mid, "added": text("added"), "note": text("note"), "app": text("app"), "gpu": text("gpu"),
            "host_id": machine_id(e.get("host_id")) or 0, "dph": _price(e.get("dph"))}


def _views(data: dict | None, name: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for key, entry in ((data or {}).get(name) or {}).items():
        mid = machine_id(key)
        if mid is not None and isinstance(entry, dict) and mid not in out:  # a value that is no object is skipped
            out[mid] = _view(mid, entry)
    return out


def snapshot() -> tuple[dict[int, dict], dict[int, dict], str]:
    """(ignored, favorites, error): {machine id: entry view} for each list. A machine in both is ignored only. A
    missing file is two empty lists; a file that cannot be used is two empty lists and the error sentence
    "The vast.ai machine list could not be read: <reason>." Never raises."""
    try:
        data = _load(path())
    except MachinesError as e:
        return {}, {}, ERROR_READ.format(e)
    ignored = _views(data, "ignored")
    favorites = {m: v for m, v in _views(data, "favorites").items() if m not in ignored}
    return ignored, favorites, ""


def ids() -> tuple[set[int], dict[int, dict], str]:
    """(ignored machine ids, favorites by id, error): what a search needs."""
    ignored, favorites, error = snapshot()
    return set(ignored), favorites, error


def _newest(views: dict[int, dict]) -> list[dict]:
    return sorted(views.values(), key=lambda e: (e["added"], e["machine_id"]), reverse=True)


def entries() -> tuple[list[dict], list[dict], str]:
    """(ignored entries, favorite entries, error), newest first, for the Settings lists."""
    ignored, favorites, error = snapshot()
    return _newest(ignored), _newest(favorites), error


# ---------------------------------------------------------------- writing


class _Lock:
    """vast-machines.json.lock next to the file, created exclusively with a random token in it; retried every
    LOCK_RETRY seconds for LOCK_WAIT. A lock older than LOCK_STALE is taken over by renaming it to
    <lock>.stale-<pid>-<random> (only one rename can succeed) and deleting that; it is never deleted by its own name.
    Released only if it still holds our token."""

    def __init__(self, p: Path):
        self.path = p.with_name(p.name + ".lock")
        self.token = f"{os.getpid()}-{random.randrange(16 ** 12):012x}"
        self.held = False

    def _take_over_stale(self) -> bool:
        """True when our rename took the stale lock over; False when it failed or the renamed file turned out to be
        a live lock (the caller waits and retries). Live means another app replaced the stale lock just before our
        rename: its lock is put back with an exclusive hard link (fails if a new lock exists already) and the renamed
        name is removed. Without a stat or hard links, the renamed file is deleted as before."""
        stale = self.path.with_name(f"{self.path.name}.stale-{os.getpid()}-{random.randrange(16 ** 6):06x}")
        try:
            os.rename(self.path, stale)
        except OSError:  # someone else took it over (or deleted it), or it cannot be renamed
            return False
        try:
            live = time.time() - stale.stat().st_mtime <= LOCK_STALE
        except OSError:  # cannot tell: treat it as the stale lock
            live = False
        if live:
            try:
                os.link(stale, self.path)
            except FileExistsError:  # a new lock is there already: leave it, wait
                pass
            except (OSError, AttributeError):  # no hard links here: delete it as before
                live = False
        try:
            stale.unlink()
        except OSError:
            pass
        return not live

    def __enter__(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise MachinesError(ERROR_WRITE.format(f"the folder cannot be created ({type(e).__name__})")) from None
        deadline = time.monotonic() + LOCK_WAIT
        while True:
            try:
                fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if time.monotonic() >= deadline:  # every retry path, stale takeover included, gives up here
                    raise MachinesError("Another app is changing the vast.ai machine list. Try again in a "
                                        "moment.") from None
                try:
                    if time.time() - self.path.stat().st_mtime > LOCK_STALE:
                        if self._take_over_stale():
                            continue
                except FileNotFoundError:
                    continue
                except OSError:
                    pass
                time.sleep(LOCK_RETRY)
                continue
            except OSError as e:
                raise MachinesError(ERROR_WRITE.format(f"it cannot be locked ({type(e).__name__})")) from None
            try:
                try:
                    os.write(fd, self.token.encode("ascii"))
                finally:
                    os.close(fd)
            except OSError as e:  # a lock that cannot hold its token is not left behind
                try:
                    self.path.unlink()
                except OSError:
                    pass
                raise MachinesError(ERROR_WRITE.format(f"it cannot be locked ({type(e).__name__})")) from None
            self.held = True
            return self

    def __exit__(self, *exc):
        if self.held:
            try:
                if self.path.read_text(encoding="ascii") == self.token:
                    self.path.unlink()
            except (OSError, UnicodeDecodeError):
                pass
            self.held = False
        return False


def _write(p: Path, data: dict) -> None:
    tmp = p.with_name(f"{p.name}.tmp-{os.getpid()}-{random.randrange(16 ** 6):06x}")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        for attempt in range(RENAME_TRIES):
            try:
                os.replace(tmp, p)
                return
            except PermissionError:
                if attempt == RENAME_TRIES - 1:
                    raise
                time.sleep(RENAME_RETRY)
    except OSError as e:
        raise MachinesError(ERROR_WRITE.format(f"it could not be saved ({type(e).__name__})")) from None
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _change(edit) -> dict:
    """Under the lock: re-read, refuse a damaged or newer file, apply `edit(data)` (returns a dict; `changed` False
    means nothing to write), write. Returns what edit gave."""
    p = path()
    with _Lock(p):
        try:
            data = _load(p)
        except MachinesError as e:
            raise MachinesError(ERROR_WRITE.format(e)) from None
        data = {"version": VERSION} if data is None else data
        for name in ("ignored", "favorites"):
            if not isinstance(data.get(name), dict):
                data[name] = {}
        result = edit(data)
        if result.get("changed", True):
            data.setdefault("version", VERSION)
            _write(p, data)
        return result


def _keys_of(table: dict, mid: int) -> list:
    return [k for k in table if machine_id(k) == mid]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _mark(into: str, other: str, mid, note, gpu, host_id, app, dph) -> dict:
    n = machine_id(mid)
    if n is None:
        raise MachinesError("This offer has no machine id, so it cannot be marked.")
    note = note.strip()[:NOTE_LIMIT] if isinstance(note, str) else ""

    def edit(data: dict):
        table, rival = data[into], data[other]
        dropped = _keys_of(rival, n)
        for k in dropped:  # a machine is on one list only
            del rival[k]
        keys = _keys_of(table, n)
        if keys:
            keys.sort(key=lambda k: not isinstance(table[k], dict))  # an object first
            entry = table[keys[0]]
            fixed = len(keys) > 1
            for k in keys[1:]:  # every key that means this id is changed: one entry is left
                del table[k]
            if not isinstance(entry, dict):
                entry = table[keys[0]] = {"added": _now()}
                fixed = True
            changed = bool(dropped) or fixed
            if note and entry.get("note") != note:
                entry["note"] = note
                changed = True
            return {"entry": entry, "changed": changed}
        entry = {"added": _now(), "note": note, "app": app}
        if isinstance(gpu, str) and gpu.strip():
            entry["gpu"] = gpu.strip()[:80]
        host = machine_id(host_id)
        if host is not None:
            entry["host_id"] = host
        price = _price(dph) if into == "favorites" else None
        if price is not None:
            entry["dph"] = round(price, 4)
        table[str(n)] = entry
        return {"entry": entry}

    return _view(n, _change(edit)["entry"])


def ignore(mid, note: str = "", gpu: str = "", host_id=None, app: str = APP) -> dict:
    """Ignore a machine (and take it off the favorites). A machine already ignored keeps its `added`; its note
    changes only when a new non-empty one is given. An id that is not a positive integer is refused."""
    return _mark("ignored", "favorites", mid, note, gpu, host_id, app, None)


def favorite(mid, note: str = "", gpu: str = "", host_id=None, dph=None, app: str = APP) -> dict:
    """Make a machine a favorite (and take it off the ignored list). `dph` is its total $/hour now. A machine
    already a favorite keeps its `added` and `dph`."""
    return _mark("favorites", "ignored", mid, note, gpu, host_id, app, dph)


def _unmark(name: str, mid) -> bool:
    n = machine_id(mid)
    if n is None:
        raise MachinesError("That is not a machine id.")

    def edit(data: dict):
        keys = _keys_of(data[name], n)
        for k in keys:
            del data[name][k]
        return {"removed": bool(keys), "changed": bool(keys)}

    return bool(_change(edit)["removed"])


def unignore(mid) -> bool:
    """Take a machine off the ignored list. True when it was there."""
    return _unmark("ignored", mid)


def unfavorite(mid) -> bool:
    """Take a machine off the favorites. True when it was there."""
    return _unmark("favorites", mid)


# ---------------------------------------------------------------- command line


def _cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description="vast.ai machines to ignore or favor (shared by all RulZ apps)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    for name in ("ignore", "favorite"):
        a = sub.add_parser(name)
        a.add_argument("machine_id")
        a.add_argument("--note", default="")
        if name == "favorite":
            a.add_argument("--dph", type=float, default=None)
    for name in ("unignore", "unfavorite"):
        sub.add_parser(name).add_argument("machine_id")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "list":
            ignored, favorites, error = entries()
            if error:
                print(json.dumps({"error": error}))
                return 1
            print(json.dumps({"ignored": ignored, "favorites": favorites}, indent=1))
        elif args.cmd == "ignore":
            print(json.dumps(ignore(args.machine_id, args.note), indent=1))
        elif args.cmd == "favorite":
            print(json.dumps(favorite(args.machine_id, args.note, dph=args.dph), indent=1))
        else:
            fn = unignore if args.cmd == "unignore" else unfavorite
            print(json.dumps({"removed": fn(args.machine_id)}))
    except MachinesError as e:
        print(json.dumps({"error": str(e)}))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
