#!/usr/bin/env python3
"""Several vast.ai instances as one fleet, from this computer: watch every instance's run in one place, keep a queue
whose next run goes to the first instance that falls idle, keep every run that was ever seen, download each kind of
file by its own rule, and raise an event when a number crosses a line. For a person at a terminal, for the WebUI's
Fleet tab and for an AI assistant with a shell alike.

    python scripts/vast/rulz_fleet.py instances --refresh       # find the running instances, list them
    python scripts/vast/rulz_fleet.py status                    # every instance, its run, the queue, the watches
    python scripts/vast/rulz_fleet.py queue add --job t1 --from my_lora --set steps=300
    python scripts/vast/rulz_fleet.py queue add --job race1 --config race.yaml --split   # one part per instance
    python scripts/vast/rulz_fleet.py queue add --job t2 --config run.yaml --upload-local-files  # names files here
    python scripts/vast/rulz_fleet.py download probes=during loras=end --every 300
    python scripts/vast/rulz_fleet.py download --to loras=drive --to best=both          # to Google Drive
    python scripts/vast/rulz_fleet.py watch add avg_loss above 0.5 --note "diverging?"
    python scripts/vast/rulz_fleet.py daemon                    # the loop that does the work (or keep the WebUI open)
    python scripts/vast/rulz_fleet.py wait                      # blocks until a watch fires or a run ends
    python scripts/vast/rulz_fleet.py runs --last 20            # past runs; run KEY for one
    python scripts/vast/rulz_fleet.py update 1234 --check       # what an update to the newest RulzTrainer changes
    python scripts/vast/rulz_fleet.py update 1234               # update it and restart its WebUI
    python scripts/vast/rulz_fleet.py reboot 1234               # vast.ai stops and starts its container
    python scripts/vast/rulz_fleet.py webui 1234 --open         # its own WebUI in the browser, signed in

Something has to keep looking for the queue, the downloads and the watches to work: `daemon`, a `wait`, or the WebUI
on this computer (its Fleet tab). Only one of them does the looking at a time (a lock file); the others read what it
wrote. Everything is kept in ~/.rulz_vast/fleet (state.json, events.jsonl, runs/); downloaded files go where
rulz_remote.py pull puts them, ~/.rulz_vast/runs/<instance>/<job>.

This never rents, stops or destroys an instance; it reboots one, or updates its RulzTrainer, only when told to.
Output is JSON. Exit status: 0 fine, 1 refused, 2 wait timed out, 3 nothing reachable."""
from __future__ import annotations

import argparse
import bisect
import copy
import fnmatch
import hashlib
import inspect
import json
import logging
import math
import os
import queue as queue_module
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path, PurePath, PureWindowsPath

HERE = Path(__file__).resolve().parent
for _path in (str(HERE), str(HERE.parents[1])):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import rulz_boot  # noqa: E402
import rulz_drive  # noqa: E402
import rulz_plan  # noqa: E402
import rulz_remote as remote  # noqa: E402
from rulz_ids import VAST  # noqa: E402

from rulztrainer import drivelib, ignoremask, livereq, storage  # noqa: E402  (standard library only)
from rulztrainer.train_queue import QueueLock, file_names, read_object, start_errors  # noqa: E402  (stdlib only)


def config_bytes(config: dict) -> bytes:
    """A run's config as the instance reads it: YAML. It was sent as JSON, which the instance's YAML loader reads
    too, except that JSON writes a small float as `1e-08` and YAML takes an exponent without a decimal point for
    text, so every config with such a default was refused ("'>' not supported between 'str' and 'float'"). YAML's
    own writer puts the point in. Without PyYAML (it comes with the trainer) the JSON goes out as before, and a
    trainer from 3.4.1 reads its numbers back."""
    try:
        import yaml
    except ImportError:
        return json.dumps(config).encode("utf-8")
    return yaml.safe_dump(config, sort_keys=False, allow_unicode=True).encode("utf-8")


DOWNLOAD_KINDS = {"logs": "Logs and settings", "probes": "Probe images", "samples": "Sample images",
                  "maps": "Training maps", "best": "Best LoRA", "loras": "Every LoRA / checkpoint",
                  "states": "Training state (newest)"}
DOWNLOAD_MODES = {"off": "Never", "end": "When the run ends", "during": "While it runs"}
# Training state only: no stored rule, so states_mode picks by rental (while it runs on interruptible, else at the end)
STATES_AUTO = "auto"
STATES_MODES = {STATES_AUTO: "Automatic (by rental type)", **DOWNLOAD_MODES}
# where a kind of file is saved (settings and run records: "download_to", docs/fleet-drive-contract.md); every other
# kind, and one no rule names, goes to this PC
DRIVE_KINDS = ("samples", "maps", "best", "loras", "states")
DESTINATIONS = {"pc": "This PC", "drive": "Google Drive", "both": "Both"}
DEFAULT_SETTINGS = {"poll_every": 20, "download_every": 300, "states_every": 1800, "discover_every": 120, "auto_discover": True,
                    "download": {"logs": "during", "probes": "during", "samples": "end", "maps": "end",
                                 "best": "end", "loras": "off"}}
# what a watch can be set on: a run's numbers (while it runs), its last likeness probe, and the machine
RUN_METRICS = ("step", "total", "progress", "loss", "avg_loss", "lr", "grad_norm", "eta", "elapsed", "step_time",
               "probes", "cost")
PROBE_METRICS = ("face", "body", "combined", "face_ema", "body_ema", "combined_ema", "face_norm_ema",
                 "body_norm_ema", "gold_ema", "best", "best_step", "since_improve", "lr_factor", "copy", "face_clarity",
                 "body_clarity")
MACHINE_METRICS = ("disk_free_gb", "gpu_temp", "gpu_util", "gpu_mem_mb")
METRICS = RUN_METRICS + PROBE_METRICS + MACHINE_METRICS
# the error of a run closed because its instance left the fleet while the run was on record as running (settle_orphans)
ORPHAN_NOTE = "its instance is no longer in the fleet: the run was not watched to its end"
# the events a wait ends on unless told otherwise: the ones somebody has to look at
WAIT_KINDS = ("watch", "run_done", "run_failed", "run_ended", "run_lost", "dispatch_failed", "instance_down",
              "instance_gone", "download_failed", "queue_empty", "update_failed", "send_failed", "send_alert",
              "drive_waiting", "drive_failed")
EVENT_KINDS = WAIT_KINDS + ("run_started", "run_continued", "dispatched", "instance_up", "instance_added", "instance_rebooting",
                            "instance_rebooted", "instance_updated", "send_started", "instance_stopped_after_run",
                            "instance_destroyed_after_run", "drive_fell_back")
# a kind of file that is only asked for by name (rulz_send.py's check before a destroy), never a rule of its own
MANUAL_KINDS = ("tree",)
RECENT_KEPT = 30
SENT_FILES_KEPT = 500  # where each file sent for a run came from (state.json sent_files), the newest kept
FILLS_PER_TICK = 3  # runs whose settings and probes are fetched per instance and look
PULL_RETRIES = 5
STALE_DOWNLOAD = 60.0  # a download entry not updated for this long (seconds) has stopped answering
DRIVE_BEAT = 15.0  # seconds between two updates of a Google Drive upload's entry while nothing else changes it
DRIVE_WAIT_FIRST, DRIVE_WAIT_MOST = 60.0, 1800.0  # seconds to the next try when Google could not take a file
DRIVE_WAIT_LIMIT = 3600.0  # seconds an after-run action waits for a Google that cannot be asked or takes nothing
DRIVE_CHANGED_FREE = 3  # final uploads in a row that ended with "the file changed" before the next one counts
DRIVE_HASH_FILES, DRIVE_HASH_BYTES = 50, 2 * 10 ** 9  # files, and their bytes, hashed in one call
DRIVE_NAMES_KEPT = 5  # names of files that are not in Google Drive kept on a run's record (the count is whole)
DRIVE_FILE = ("id", "parent", "name", "size", "mtime", "sha256", "began")  # what a record keeps of a file in Drive
# seconds between two sweeps of lent Drive copies: while this program has a lend, and else (contract, section 2)
LENT_SWEEP_LIVE, LENT_SWEEP_IDLE = 60.0, 600.0
DISPATCH_STALE = 900.0  # a dispatch that has not reported for this long is taken for dead
# a rebooting instance may be out of reach, or not "running" on vast.ai, this long before that counts as usual
REBOOT_GRACE = 900.0
POLL_DEADLINE = 300.0  # seconds one poll_all waits for its looks (a snapshot call times out at 120 s, twice with a retry)
UPDATE_STALE = 3600.0  # an update this computer started and never heard back from is taken for over after this
# an update cut off by a dropped connection that no look has seen begin (the instance writes its record after the
# fetch, which may take up to 300 s) is taken for one that never began after this
UPDATE_SETTLE = 420.0
PORTAL_PORT = 7870  # the WebUI's Instance Portal port in the container (the template's PORTAL_CONFIG)


DRIVE_BUSY = "An upload of this run to Google Drive is already going; it finishes on its own."


def destinations(rec: dict | None, settings: dict) -> dict:
    """Where each of DRIVE_KINDS of a run goes: its own rule, else the general one, else this PC."""
    out = dict.fromkeys(DRIVE_KINDS, "pc")
    for rules in (settings.get("download_to"), (rec or {}).get("download_to")):
        if isinstance(rules, dict):
            out.update({k: rules[k] for k in DRIVE_KINDS if isinstance(rules.get(k), str) and rules[k] in DESTINATIONS})
    return out


def drive_kinds(rec: dict, settings: dict) -> list[str]:
    """The kinds of a run's files that are saved in Google Drive when it ends; the training state has its own flags."""
    to, modes = destinations(rec, settings), {**settings["download"], **(rec.get("download") or {})}
    return [k for k in DRIVE_KINDS if k != "states" and to[k] != "pc" and modes.get(k, "off") != "off"]


def pc_kinds(rec: dict, settings: dict) -> list[str]:
    """The kinds of a run's files that come to this PC when it ends; the training state has its own flags."""
    to, modes = destinations(rec, settings), {**settings["download"], **(rec.get("download") or {})}
    return [k for k in DOWNLOAD_KINDS if k != "states" and modes.get(k, "off") != "off" and to.get(k) != "drive"]


def want_final(rec: dict, settings: dict) -> None:
    """Ask for a run's files (once more): the part of this PC, and the part of Google Drive when it has one."""
    rec.update(final_pull=True, pull_fails=0)
    if drive_kinds(rec, settings):
        rec.update(drive_final=True, drive_fails=0)
        rec.pop("drive_done", None)
        rec.pop("drive_changed", None)
    elif rec.get("drive_final"):
        rec["drive_final"] = False


def drive_entry(entry) -> bool:
    """Whether a file of a run's Google Drive record has all that is compared."""
    return (isinstance(entry, dict) and all(isinstance(entry.get(k), str) for k in ("id", "name", "parent", "sha256"))
            and type(entry.get("size")) is int and bool(rulz_drive.ID.fullmatch(entry["id"])))


def drive_marks(row: dict, kinds) -> dict | None:
    """What a run's file is marked with in Google Drive: a LoRA is one that the library offers, so that a library that
    is rebuilt finds it again (drivelib.Library.rebuild). None for every other file."""
    if not set(kinds) & set(drivelib.LORA_KINDS) or not str(row["path"]).endswith(drivelib.SUFFIX):
        return None
    return {"rulz": "lora", "uid": drivelib.uid_of(row["sha256"])}


def drive_verdict(entry: dict | None, row: dict | None, seen: dict | None) -> str:
    """Why a file of an instance is not proven to be in Google Drive; "" when it is. entry: the run's record of it. row:
    the file on the instance as it was hashed just now. seen: what Google says about the entry's id just now."""
    if not drive_entry(entry):
        return "it was never saved there"
    if not row:
        return "the instance could not read it whole"
    if (row.get("size"), row.get("sha256")) != (entry["size"], entry["sha256"]):
        return "it changed on the instance since"
    found = rulz_drive.problem(entry, seen)
    return {"": "", "missing": "Google Drive no longer has it", "trashed": "it is in the trash of Google Drive",
            "moved": "it was renamed or moved in Google Drive",
            "unsure": "Google does not say its checksum"}.get(found, "Google Drive has other bytes")


SENDS_OVER = ("done", "failed", "cancelled")  # rulz_send.FINAL, which cannot be imported here


def drive_retire(rec: dict, entries) -> None:
    """Note files of a run's own Google Drive record that a newer one replaced: they are removed there next, unless a
    send still needs one. (Records of older versions have no size and sha256: those are removed as before.)"""
    old = rec.setdefault("drive_old", [])
    known = {e.get("id") for e in old}
    old += [{k: e[k] for k in ("id", "name", "parent", "size", "sha256")} for e in entries
            if drive_entry(e) and e["id"] not in known]
    if not old:
        rec.pop("drive_old")


def past_limit(snap: dict | None) -> bool:
    """Whether an instance's look says that its own hour limit is used up (a workflow rented it, contract section 15): it
    then runs for a short time after a start, to save files, and takes no new run. It stays so for good."""
    return rulz_boot.cap_reached(rulz_boot.timer_state((snap or {}).get("boot_timer")))


PAST_LIMIT = ("Instance {} has used up its hour limit: it only runs for a short time after a start, so that files can be "
              "saved, and takes no new run.")


class Refused(Exception):
    """A request that can't be carried out; its message is the answer."""


class StateDamaged(Refused):
    """The Fleet's state file exists but cannot be read or parsed (and has no good backup): nothing is written over
    it, since that would replace the queue, instances, races and watches with empty defaults."""


LOG = logging.getLogger("rulz_fleet")
STATE_READ_TRIES = 10  # reads of state.json (50 ms apart) before it counts as damaged: Windows refuses a read mid-replace


def state_shape_ok(data: dict) -> bool:
    """Whether the parts _read fills in have the types it expects (a hand edit or a damaged write can leave
    {"queue": null}: that is a damaged file too, not something to crash on)."""
    kinds = {"instances": dict, "ignored": list, "queue": dict, "watches": list, "settings": dict, "readers": dict}
    if any(name in data and not isinstance(data[name], kind) for name, kind in kinds.items()):
        return False
    queue = data.get("queue") or {}
    if any(name in queue and not isinstance(queue[name], list) for name in ("waiting", "active", "recent")):
        return False
    settings = data.get("settings") or {}
    if "download" in settings and not isinstance(settings["download"], dict):
        return False
    return not ("seq" in data and (not isinstance(data["seq"], int) or isinstance(data["seq"], bool)))


WINDOWS = os.name == "nt"


def move_to_recycle_bin(path) -> bool:
    """Move a file or folder to the Recycle Bin and return True. Raises OSError when it did not work.

    On Windows this is SHFileOperationW with FOF_ALLOWUNDO (no new dependency). Windows deletes for good, not into
    the bin, for a path on a network share or a drive with no bin, and when the item is bigger than the bin's
    limit; it still reports success then. Elsewhere there is no bin: the folder is removed outright and the answer
    is False."""
    target = Path(path).resolve()
    if not WINDOWS:
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        return False
    import ctypes
    from ctypes import wintypes

    class ShFileOp(ctypes.Structure):
        _pack_ = 1 if ctypes.sizeof(ctypes.c_void_p) == 4 else 8
        _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", wintypes.LPCWSTR),
                    ("pTo", wintypes.LPCWSTR), ("fFlags", ctypes.c_ushort), ("fAnyOperationsAborted", wintypes.BOOL),
                    ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wintypes.LPCWSTR)]

    FO_DELETE, FOF_SILENT, FOF_NOCONFIRMATION, FOF_ALLOWUNDO, FOF_NOERRORUI = 3, 0x4, 0x10, 0x40, 0x400
    op = ShFileOp()
    op.hwnd, op.wFunc, op.pTo = None, FO_DELETE, None
    op.pFrom = str(target) + "\0"  # the list ends with a second NUL (ctypes adds the first)
    op.fFlags = FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_NOERRORUI | FOF_SILENT
    code = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    if code != 0:
        raise OSError(f"Windows could not move it to the Recycle Bin (error code {code:#x}).")
    if op.fAnyOperationsAborted:
        raise OSError("Moving it to the Recycle Bin was stopped before it finished.")
    return True


def folder_bytes(path) -> int:
    """The size of a folder's files in bytes (a file that cannot be read counts as nothing)."""
    total = 0
    for here, _, names in os.walk(path):
        for name in names:
            try:
                total += os.path.getsize(os.path.join(here, name))
            except OSError:
                pass
    return total


def folder_mb(path) -> float:
    """The size of a folder's files in MB (one decimal)."""
    return round(folder_bytes(path) / 1e6, 1)


def file_sha256(path: Path, beat=None) -> str:
    """The SHA-256 of a file, read in blocks. beat(): called after each one."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
            if beat:
                beat()
    return h.hexdigest()


def home_folder() -> Path | None:
    """This computer's home folder (the person's own), None when it cannot be told."""
    try:
        return Path.home().resolve()
    except (RuntimeError, OSError, KeyError):
        return None


def folder_guard(path, label: str = "") -> None:
    """Refused for a folder that is never uploaded whole to an instance: a drive or filesystem root, the home folder,
    or a folder that holds the home folder. Asked before such a folder is hashed or sent."""
    try:
        p = Path(path).resolve()
    except (OSError, ValueError):
        p = Path(os.path.abspath(path))
    home = home_folder()
    if p.parent == p or str(p) == p.anchor:
        reason = "a drive or the root of a filesystem"
    elif home is not None and p == home:
        reason = "your home folder"
    elif home is not None and p in home.parents:
        reason = "a folder that holds your home folder"
    else:
        return
    raise Refused(f"{label + ': ' if label else ''}{path} is {reason}, and a folder like that is never uploaded to an "
                  "instance: name the folder that holds only the files the run needs.")


def network_path(value) -> bool:
    """A Windows network or device path, told by its text alone: \\\\host\\share\\x, //host/share/x, \\\\?\\..., \\\\.\\...
    Such a string from the settings is never looked up or resolved here: on Windows that can reach the host over SMB
    and hand it the person's credentials, and an instance can write one into a run's record. Judged after the
    surrounding spaces (the Train form strips them, so " \\\\host\\share" is a network path there)."""
    return rulz_plan.network_text(value)


def queue_stopped(snap: dict) -> dict | None:
    """{"job", "error"}: the run that could not start and paused the instance's own queue; None when none did."""
    queue = snap.get("queue") or {}
    for entry_id, error in start_errors(queue).items():
        job = next(e.get("job") for e in queue["waiting"] if str(e.get("id")) == entry_id)
        return {"job": str(job or ""), "error": file_names(error)}
    return None


def refuse_network(label: str, value) -> Refused:
    return Refused(f"{label}: {value}: network paths are not uploaded; copy the file to this computer first.")


LOCAL_MODES = ("upload", "refuse", "keep")  # Fleet.plan's `local`: what the config's own paths on this computer do
PAST_RUN_NOTE = ("These settings come from a past run's record, which the instance wrote, so {what} of this computer "
                 "named in them {verb} not uploaded")


def refuse_local(label: str, key: str, value) -> Refused:
    """The refusal for a setting of a past run's record that names a file of this computer (Fleet.plan local="refuse")."""
    return Refused(f"{label} names {value} on this computer. " + PAST_RUN_NOTE.format(what="files", verb="are")
                   + f": pick the file on the Train tab and queue from there, or type {key}=<its path> under Changes "
                   "(--set with the command line).")


def uploads_of(entries: list[dict], push=()) -> list[dict]:
    """What queuing these entries uploads from this computer beyond the folders the person named to send (`push`): the
    files and folders of each entry's `files` (optional ones too) and each pushed folder the settings named (the
    regularisation folder), each once: [{"path", "size" (bytes), "kind" ("file" or "folder")}]. Folder sizes are
    counted here, so call it off a page's thread."""
    given = set()
    for p in push or ():
        try:
            given.add(Path(p).resolve())
        except (OSError, ValueError):
            given.add(Path(p))
    rows, seen = [], set()
    for entry in entries:
        for rec in entry.get("files") or []:
            if rec["path"] not in seen:
                seen.add(rec["path"])
                rows.append({"path": rec["path"], "size": int(rec.get("size") or 0), "kind": rec.get("kind") or "file"})
        for p in entry.get("push") or []:
            try:
                there = Path(p).resolve()
            except (OSError, ValueError):
                there = Path(p)
            if there in given or str(p) in seen:
                continue
            seen.add(str(p))
            rows.append({"path": str(p), "size": folder_bytes(p), "kind": "folder"})
    return rows


def upload_list_text(uploads: list[dict]) -> str:
    """uploads_of's rows for a terminal: one line per file or folder (its full path, kind and size) and the total."""
    return "\n".join(f"  {u['path']} ({u['kind']}, {storage.human_size(u['size'])})" for u in uploads) + \
        f"\n  {storage.human_size(sum(u['size'] for u in uploads))} in all ({len(uploads)} item" \
        f"{'s' if len(uploads) != 1 else ''})"


def try_lock(path: Path):
    """An open file holding an OS lock on it, or None when another process (or object) holds it. The OS drops the
    lock when the holder dies."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+b")  # noqa: SIM115
    try:
        if sys.platform == "win32":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def number(value) -> float | None:
    """A finite number as a float; None for anything else (text, a list, NaN, Infinity, an integer of hundreds of
    digits)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


class Unreadable(ValueError):
    """An instance's answer does not have the shape this file reads; its message is the reason."""


ANSWER_DEPTH = 50  # lists and objects inside each other in an instance's answer
RUN_KEY_MAX = 220  # characters: a run's file name, with what _write_json adds to it, has to fit in 255
# the numbers and the other fields of a run (a job line, the running job, a status, a run's record) that readers rely on
RUN_NUMBERS = ("step", "total", "loss", "avg_loss", "lr", "eta", "elapsed", "step_time", "probes_count", "best",
               "best_step", "modified", "cost", "started", "first_seen", "ended")
RUN_FIELDS = {"error": str, "stage": str, "last_probe": dict, "config": dict, "probes": list, "losses": list}


def plain(value, depth: int = 0):
    """What an instance sent, with None for a number JSON or a chart cannot carry: NaN, Infinity (Python's JSON reader
    takes both), an integer over 64 bits."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, int):
        return value if -2 ** 63 <= value < 2 ** 63 else None
    if isinstance(value, (list, dict)):
        if depth >= ANSWER_DEPTH:
            raise Unreadable("its answer could not be read: it is nested too deeply")
        if isinstance(value, list):
            return [plain(v, depth + 1) for v in value]
        return {k: plain(v, depth + 1) for k, v in value.items()}
    return value


def tidy_run(rec: dict) -> dict:
    """The run without the numbers and fields of another type (changed in place). Records too: one written before the
    instances' answers were checked can hold anything, and must not stop the whole list."""
    for name in RUN_NUMBERS:
        if rec.get(name) is not None and number(rec[name]) is None:
            rec.pop(name)
    for name, kind in RUN_FIELDS.items():
        if rec.get(name) is not None and not isinstance(rec[name], kind):
            rec.pop(name)
    return rec


def run_series(data: dict) -> tuple[list, list]:
    """(losses, probes) of an instance's answer: the [step, value] points and the probe rows that can be drawn."""
    losses, probes = data.get("losses"), data.get("probes")
    return ([p for p in (losses if isinstance(losses, list) else [])
             if isinstance(p, list) and len(p) == 2 and None not in (number(p[0]), number(p[1]))],
            [p for p in (probes if isinstance(probes, list) else []) if isinstance(p, dict)])


def read_snapshot(raw) -> dict:
    """An instance's snapshot, checked once here so that nothing below has to. A single wrong number or text is left
    out; Unreadable when a part has another shape than every agent sends."""
    def wrong(name):
        return Unreadable(f"its answer could not be read: `{name}` is not what RulZ AI Trainer sends")

    def objects(name, holder, *keys):
        for key in keys:
            if holder.get(key) is not None and not isinstance(holder[key], dict):
                raise wrong(name + key)

    def rows(name, holder, *keys):
        for key in keys:
            value = holder.get(key)
            if value is not None and not (isinstance(value, list) and all(isinstance(v, dict) for v in value)):
                raise wrong(name + key)

    if not isinstance(raw, dict):
        raise Unreadable("its answer could not be read: it is not a JSON object")
    snap = plain(raw)
    objects("", snap, "job", "update", "queue", "series", "trainer", "watchdog", "autostop", "boot_timer",
            "dataset_marks")
    rows("", snap, "jobs", "gpus")
    if snap.get("datasets") is not None and not isinstance(snap["datasets"], list):
        raise wrong("datasets")
    rows("queue.", snap.get("queue") or {}, "waiting", "recent")
    objects("update.", snap.get("update") or {}, "from", "to")
    objects("job.", snap.get("job") or {}, "last_probe")
    for line in [*(snap.get("jobs") or []), *([snap["job"]] if snap.get("job") else [])]:
        for key in ("job", "state"):
            if line.get(key) is not None and not isinstance(line[key], str):
                raise wrong(f"jobs.{key}")
        if not isinstance(line.get("run_id"), (str, int, type(None))):
            raise wrong("jobs.run_id")
        tidy_run(line)
    for gpu in snap.get("gpus") or []:
        for key in ("temperature", "utilization", "memory_used_mb", "memory_total_mb"):
            if number(gpu.get(key)) is None:
                gpu.pop(key, None)
        if not isinstance(gpu.get("name"), str):
            gpu.pop("name", None)
    for key in ("disk_free_gb", "disk_total_gb", "booted", "now"):
        if number(snap.get(key)) is None:
            snap.pop(key, None)
    series = snap.get("series")
    if series:
        series["losses"], series["probes"] = run_series(series)
    return snap


def metrics_of(snap: dict, dollars_per_hour=None) -> dict:
    """The numbers a watch can read from one look at an instance: the machine's always, the run's while one runs."""
    out = {"disk_free_gb": number(snap.get("disk_free_gb"))}
    gpus = snap.get("gpus") or []
    for metric, key, pick in (("gpu_temp", "temperature", max), ("gpu_util", "utilization", min),
                              ("gpu_mem_mb", "memory_used_mb", max)):
        known = [g[key] for g in gpus if number(g.get(key)) is not None]
        if known:  # (a reading that the driver does not give is not 0: a watch for an idle GPU would fire)
            out[metric] = pick(known)
    job = snap.get("job") or {}
    if snap.get("job_running") and job:
        for key in ("step", "total", "loss", "avg_loss", "lr", "grad_norm", "eta", "elapsed", "step_time"):
            out[key] = number(job.get(key))
        if out.get("step") is not None and out.get("total"):
            out["progress"] = round(100.0 * out["step"] / out["total"], 2)
        out["probes"] = number(job.get("probes_count"))
        last = job.get("last_probe") or {}
        for key in PROBE_METRICS:
            out[key] = number(last.get(key))
        if dollars_per_hour and out.get("elapsed") is not None:
            out["cost"] = round(out["elapsed"] / 3600.0 * float(dollars_per_hour), 3)
    return {k: v for k, v in out.items() if v is not None}


def run_key(instance, line: dict) -> str:
    """A run's name in the history: its instance and the trainer's run id (job name and start time), so a job
    name used again is a new run."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", f"{instance}-{line.get('run_id') or line.get('job') or 'job'}")


def race_parts(config: dict, parts: int) -> list[list[str]]:
    """A race's configuration names dealt into `parts` hands, one hand per instance."""
    rows = config.get("race_configs") or []
    if not config.get("race") or len(rows) < 2:
        raise Refused("Only a configuration race (race: true, two or more race_configs) can be split.")
    if config.get("race_follow"):
        raise Refused("A relay (race_follow) continues every configuration from each round's winner: it can't be "
                      "split over instances.")
    names = [str(row.get("name") or f"c{i + 1}") for i, row in enumerate(rows)]
    if len(set(names)) != len(names):
        raise Refused(f"The race's configuration names repeat: {', '.join(names)}")
    parts = max(1, min(int(parts), len(names)))
    if parts < 2:
        raise Refused("A split needs two or more instances (or --split N).")
    return [names[i::parts] for i in range(parts)]


def portal_url(scheme, ip, port, path, token) -> str:
    """An instance's WebUI address from what the instance and vast.ai said, refused unless it is a plain http(s)
    address of an IP and a port: the link opens in a browser on this computer, so nothing else may get in."""
    import ipaddress

    try:
        address = ipaddress.ip_address(str(ip).strip())
        port = int(port)
    except (TypeError, ValueError) as e:
        raise Refused(f"Not an address for the WebUI: {ip!r} port {port!r}") from e
    if scheme not in ("http", "https") or not 0 < port < 65536:
        raise Refused(f"Not an address for the WebUI: {scheme!r} port {port}")
    path = path if isinstance(path, str) and re.fullmatch(r"/[A-Za-z0-9._~/-]*", path) else "/"
    host = f"[{address}]" if address.version == 6 else str(address)
    url = f"{scheme}://{host}:{port}{path}"
    return url + (f"?token={urllib.parse.quote(str(token), safe='')}" if token else "")


def path_pieces(value: str, key) -> list[str]:
    """The paths one text of the setting `key` names: an item of several (rulz_plan._JOINED, sample_reference_images:
    up to two separated by ";") piece by piece, without their surrounding spaces and the empty ones left out; any
    other text is one path, as it is."""
    if key in rulz_plan._JOINED and ";" in value:
        return [p.strip() for p in value.split(";") if p.strip()]
    return [value]


def each_path(value: str, key, change) -> str:
    """value with change(path) applied to each path it names (path_pieces): in an item of several, the pieces change
    leaves alone stay exactly as they were (spaces and empty pieces too), the others are put back in their place."""
    if not (key in rulz_plan._JOINED and ";" in value):
        return change(value)
    out = []
    for piece in value.split(";"):
        text = piece.strip()
        new = change(text) if text else text
        out.append(piece if new == text else new)
    return ";".join(out)


def repoint_dataset(config, name: str, new_name: str):
    """config with its paths into datasets/<name> (as point_at_pushed wrote them) reading datasets/<new_name> (an
    item of several paths, rulz_plan._JOINED, piece by piece)."""
    old = f"datasets/{name}"

    def one(value):
        if value == old or value.startswith(old + "/"):
            return f"datasets/{new_name}" + value[len(old):]
        return value

    def swap(value, key=None):
        if isinstance(value, dict):
            return {k: swap(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [swap(v, key) for v in value]
        if isinstance(value, str):
            return each_path(value, key, one)
        return value

    return swap(config)


def lexical_path(value, base=None) -> PurePath:
    """A path told by its text alone (os.path.abspath, against `base` for a relative one when given): the filesystem
    is never asked, so a mapped network drive or an automounted folder named in the settings is never reached.
    ValueError for a text no path can be (an embedded NUL)."""
    text = os.fspath(value)
    if base is not None and not PurePath(text).is_absolute():
        text = os.path.join(os.fspath(base), text)
    return PurePath(os.path.abspath(text))


def own_forms(path) -> list[PurePath]:
    """A folder of this computer the person named (a folder to send, a Hugging Face zip dataset's folder) as given and
    as resolved, to compare the settings' paths with by their text (lexical_path)."""
    forms = []
    for make in (lambda: lexical_path(path), lambda: PurePath(Path(path).resolve())):
        try:
            form = make()
        except (OSError, ValueError, RuntimeError):
            continue
        if form not in forms:
            forms.append(form)
    return forms


def with_device(config: dict) -> dict:
    """The settings with a Training GPU left empty (settings that name a GPU this computer does not list) set to the
    instance's first GPU: a version before 5.29.1 ends the run at once without one. A race row's empty one is not
    given, so the shared one stays. The config itself is returned when nothing changes."""
    def blank(row):
        return isinstance(row, dict) and "device" in row and not str(row["device"] or "").strip()

    rows = config.get("race_configs")
    if isinstance(rows, list) and any(map(blank, rows)):
        config = {**config, "race_configs": [{k: v for k, v in r.items() if k != "device"} if blank(r) else r
                                             for r in rows]}
    return {**config, "device": "cuda:0"} if blank(config) else config


def point_at_pushed(config, push, lexical: bool = False) -> dict:
    """A config whose paths into a pushed folder read where the folder lands on the instance: a dataset that is
    C:\\sets\\anna here is datasets/anna there, wherever the settings name it (the dataset, its face references).
    lexical: the settings came from an instance (Fleet.plan "refuse" / "keep"), so their paths are compared with the
    folders by their text (lexical_path) and never looked up; the folders, this computer's own, may be. An item of
    several paths (rulz_plan._JOINED) is read piece by piece (each_path)."""
    if lexical:
        roots = [(form, Path(p).name) for p in push for form in own_forms(p)]
    else:
        roots = [(Path(p).resolve(), Path(p).name) for p in push]

    def swap(value, key=None):
        if isinstance(value, dict):
            return {k: swap(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [swap(v, key) for v in value]
        if isinstance(value, str):
            return each_path(value, key, one)
        return value

    def one(value):
        if not value or len(value) > 400 or "\n" in value or network_path(value):
            return value  # (a network path is never resolved: it stays, and staging refuses it)
        try:
            path = lexical_path(value) if lexical else Path(value).resolve()
        except (OSError, ValueError):
            return value
        for root, name in roots:
            if path == root:
                return f"datasets/{name}"
            if root in path.parents:
                return f"datasets/{name}/{path.relative_to(root).as_posix()}"
        return value

    return swap(config) if roots else config


def with_reg_folder(config, push) -> list:
    """The folders to send with a run, its regularisation folder (reg_dir) added: one named by its full path on this
    computer cannot be read on an instance, so it goes to datasets/<name> like a dataset, and point_at_pushed then
    reads it there. Left as it is: a relative reg_dir (a folder the instance has), one that is no folder here, and
    one that is, or lies inside, a folder already being sent. Only for settings whose folders may go up (Fleet.plan
    local="upload"); a drive root or the home folder never does (folder_guard)."""
    push = list(push)
    reg = config.get("reg_dir") if isinstance(config, dict) else None
    if (not isinstance(reg, str) or not reg or network_path(reg) or not Path(reg).is_absolute()
            or not Path(reg).is_dir()):
        return push  # (a network path is never looked up: Fleet.plan refuses it)
    path = Path(reg).resolve()
    roots = [Path(p).resolve() for p in push]
    if any(path == root or root in path.parents for root in roots):
        return push
    folder_guard(reg, "reg_dir")
    same = [str(p) for p, root in zip(push, roots) if root.name.lower() == path.name.lower()]
    if same:
        raise Refused(f"The regularisation folder {reg} has the same name as a folder being sent ({same[0]}): both "
                      f"would land in datasets/{path.name} on the instance. Rename one of them.")
    return push + [path]


def drive_lora_refusal(value) -> str:
    """The line for a LoRA in Google Drive (drivelib.parse_lora) where only a file of this computer or of the instance
    can be read; "" for every other value."""
    return rulz_plan.DRIVE_LORA_LINE if drivelib.parse_lora(value) else ""


HF_DATASETS = None  # the datasets folder of the Hugging Face zip sources (rulztrainer.hfzip); None: hfzip's own


def hf_zip_check(config, push, lexical: bool = False) -> tuple[list[str], list[str]]:
    """(refusals, names) for the zip datasets of Hugging Face (rulztrainer.hfzip) and of Google Drive
    (rulztrainer.drivezip) a run's settings or folders to send name. The fleet sends a dataset only as a folder on this
    computer (push), so one whose folder is not here as it was unpacked (not downloaded, an older zip, or files changed
    here since) cannot go that way: a refusal saying to use Send to vast.ai (the instance downloads the zip itself) or
    to download it here first; the same for one named by its full path on this computer and not sent. A relative path
    (datasets/<name>, read like hfzip.source_for_path reads it) that is not sent names the instance's own folder, which
    may be there from an earlier Send: those names are returned, and check_entries refuses the run when the instance
    says it lacks one.
    A Google Drive zip whose folder is on this computer is that plain folder, changed or not; only one without it is
    a zip dataset here.
    lexical: the settings came from an instance (Fleet.plan "refuse" / "keep"), so their paths are compared with the
    zip datasets' folders and the folders to send by their text (lexical_path, a relative one against the datasets
    folder's parent) and never looked up; those folders, this computer's own, may be."""
    if isinstance(config, dict) and not config:
        return [], []
    try:
        from rulztrainer import hfzip

        root = Path(HF_DATASETS) if HF_DATASETS is not None else hfzip.DATASETS_ROOT
        quick = hfzip.list_sources(root, digests=False)
    except Exception:  # noqa: BLE001  (no hfzip here, or its file unreadable: nothing to check)
        return [], []
    in_drive = {src["name"]: src for src in rulz_plan.drive_zips(root, digests=False)
                if not (root / src["name"]).is_dir()}
    quick = quick + list(in_drive.values())
    if not quick:
        return [], []
    if lexical:
        folders = [(src["name"], form) for src in quick for form in own_forms(root / src["name"])]
        pushed = [form for p in push for form in own_forms(p)]
    else:
        folders = [(src["name"], (root / src["name"]).resolve()) for src in quick]
        pushed = []
        for p in push:
            try:
                pushed.append(Path(p).resolve())
            except (OSError, ValueError):
                pass
    found = {}  # name -> how it is named: "pushed", "absolute" or "relative" (the strongest wins)

    rank = {"relative": 0, "absolute": 1, "pushed": 2}

    def note(value, sent):
        if not sent and network_path(value):
            return  # (a network path in the settings is never resolved: staging refuses it)
        try:
            path = Path(value)
            relative = not path.is_absolute()
            if lexical and not sent:  # (the settings' path by its text; a folder being sent is this computer's own)
                path = lexical_path(value, root.parent)
            else:
                path = (root.parent / path if relative else path).resolve()
        except (OSError, ValueError, RuntimeError):
            return
        for name, folder in folders:
            if not (path == folder or folder in path.parents or (sent and path in folder.parents)):
                continue
            if sent or any(path == r or r in path.parents for r in pushed):
                how = "pushed"  # it goes as a folder of this computer
            else:
                how = "relative" if relative else "absolute"
            if rank[how] > rank.get(found.get(name), -1):
                found[name] = how

    def walk(value, key=None):
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, k)
        elif isinstance(value, list):
            for v in value:
                walk(v, key)
        elif isinstance(value, str) and value:
            for piece in path_pieces(value, key):  # (an item of several paths, rulz_plan._JOINED: each of them)
                if len(piece) <= 400 and "\n" not in piece:
                    note(piece, False)

    walk(config)
    for p in push:
        note(str(p), True)
    refusals, names = [], []
    for name, how in sorted(found.items()):
        if name in in_drive:
            if how == "relative":
                names.append(name)
            else:
                refusals.append(f"{name} is a Google Drive zip dataset whose folder is not on this PC: send this run "
                                "with Send to vast.ai.")
            continue
        src = hfzip.source_for_path(str(root / name), root) or {}
        if src.get("here"):
            continue  # on this computer as it was unpacked: an ordinary folder for the fleet
        if how == "relative":
            names.append(name)
        elif src.get("changed_here"):
            refusals.append(f"{name} is a Hugging Face zip dataset whose files changed on this PC since it was "
                            "unzipped: send this run with Send to vast.ai (it uploads the changed folder).")
        else:
            refusals.append(f"{name} is a Hugging Face zip dataset: send this run with Send to vast.ai, or Download "
                            "it here first.")
    return refusals, names


class Lane:
    """Jobs done one after another on a daemon thread: an instance's downloads, or its dispatches. A daemon thread,
    so a wait that ends is not held up by a download still going (files copied in part come again: a pull skips a
    file only at its full size)."""

    def __init__(self, name: str):
        self.jobs: queue_module.Queue = queue_module.Queue()
        self.thread = threading.Thread(target=self._work, name=name, daemon=True)
        self.thread.start()

    def _work(self) -> None:
        while True:
            func = self.jobs.get()
            try:
                func()
            except (Exception, SystemExit) as e:  # noqa: BLE001  (a lane must outlive one failed job; SystemExit is
                # what Remote.agent_json raises for a dropped connection, and it would end the thread without a word)
                print(f"[fleet] {threading.current_thread().name}: {e!r}", file=sys.stderr, flush=True)
            finally:
                self.jobs.task_done()


EVENTS_TAIL = 64  # bytes of the last line read that are compared again before the file is read on (see _EventIndex)
EVENTS_RACY_NS = 200_000_000  # an events.jsonl changed in the last 0.2 s is looked at again, whatever its stamp says


class _EventIndex:
    """events.jsonl as far as it has been read: each complete line's text with its seq and kind, and where the next read
    starts. The file only grows; one that was replaced or cut is read again from its start. `plain` is False when a line
    is not what events() expects (not an object, a seq that is not a whole number, a kind that is not text): such a
    file is read whole, as it always was, so that its answers (and errors) stay the same."""

    def __init__(self):
        self.ident = None  # (st_ino, st_dev) of the file read
        self.stamp = None  # (mtime_ns, size, ino, dev) of the last look
        self.racy = True
        self.offset = 0  # the end of the last complete line
        self.tail = b""  # the bytes just before it
        self.lines: list[str] = []
        self.seqs: list[int] = []
        self.kinds: list[str | None] = []
        self.ordered = True  # seqs never go down: a bisect finds the first line after a seq
        self.plain = True

    def add(self, text: str) -> bool:
        """Keep one line; False when it is not a line events() can answer from the index (then `plain` is off)."""
        try:
            entry = json.loads(text)
        except ValueError:
            return True  # (not an event: left out, as it always was)
        seq = entry.get("seq", 0) if isinstance(entry, dict) else None
        kind = entry.get("kind") if isinstance(entry, dict) else None
        if type(seq) is not int or not (kind is None or isinstance(kind, str)):
            self.plain = False
            return False
        if self.seqs and seq < self.seqs[-1]:
            self.ordered = False
        self.lines.append(text)
        self.seqs.append(seq)
        self.kinds.append(sys.intern(kind) if kind is not None else None)
        return True

    def pick(self, after, kinds, last: int, extra=()) -> list[str]:
        """The texts of the lines with a seq above `after` and (when `kinds` is given) one of the kinds, the last `last`
        of them when that is above 0. `extra`: (text, seq, kind) of the lines after the last newline (not kept)."""
        seqs, kind_of = self.seqs, self.kinds
        first = bisect.bisect_right(seqs, after) if self.ordered else 0
        hit = []
        for i in range(len(seqs) - 1, first - 1, -1):
            if seqs[i] > after and (not kinds or kind_of[i] in kinds):
                hit.append(i)
                if 0 < last == len(hit):
                    break
        hit.reverse()
        out = [self.lines[i] for i in hit]
        out += [text for text, seq, kind in extra if seq > after and (not kinds or kind in kinds)]
        return out[-last:] if last > 0 else out


class Fleet:
    needs_all = False  # whether a download counts as failed when a listed file was not in it (rulz_salad_send.py)

    def __init__(self, home: Path | None = None, pulls: Path | None = None, key: str | None = None,
                 folder: str = remote.REMOTE_DIR, connect=None, list_instances=None, fetch=None, send=None,
                 vast=None, now=time.time, skip_discovery=None, files=None, drive=None,
                 ids=None, library=None):
        self.home = Path(home) if home else remote.STATE / "fleet"
        self.ids = VAST if ids is None else ids  # what an instance id is for this fleet's provider (rulz_ids.py)
        self._pulls_arg = Path(pulls) if pulls else None
        self._home_given = home is not None
        self._pull_cache: tuple | None = None
        self._rental_types: tuple | None = None  # (the stamp of rentals.json, {instance id: type}); see interruptible
        self.key, self.folder, self.now = key, folder, now
        self.connect = connect or self._connect
        self.list_instances = list_instances or remote.list_instances
        self.fetch = fetch or remote.fetch
        self.send = send or remote.send
        self._files = files  # the rulz_files module (model files up to an instance), imported at the first use
        self.vast = vast or remote.vastai  # the vastai CLI: its arguments in, its output out
        # skip_discovery(raw instance) -> True: discover() leaves this instance out (see held_back_labels)
        self.skip_discovery = skip_discovery
        self.lock = QueueLock(self.home / "state.lock")
        self.state_file = self.home / "state.json"
        self.bak_file = self.home / "state.json.bak"  # the last good write
        self.state_problem: str | None = None  # set by _read when state.json cannot be read and has no good backup
        self.state_from_bak = False
        self.downloads_file = self.home / "downloads.json"
        self.downloads_lock = QueueLock(self.home / "downloads.lock")
        self.events_file = self.home / "events.jsonl"
        self._events_index: _EventIndex | None = None  # what events() has read of the file (see events)
        self._events_lock = threading.Lock()
        self.snaps_file = self.home / "snapshots.json"
        self.runs_dir = self.home / "runs"
        self._run_facts: dict[str, tuple] = {}  # run file name -> (its stamp, what runs() filters on); see _left_out
        self._held_runs: set[str] = set()  # runs whose record could not be opened, said in the log (see _unseen_record)
        self.ticker = None  # the open lock file while this object does the looking
        self.remotes: dict[str, object] = {}
        self.lanes: dict[tuple[str, str], Lane] = {}
        self.busy: set[tuple] = set()  # jobs handed to a lane and not done yet
        self.guard = threading.Lock()
        self._drive = drive  # the rulz_drive.Drive (see drive), made at the first use
        self.drive_sleep = time.sleep  # (tests)
        self._library = library  # the drivelib.Library (see library), made at the first use
        self._lent_swept = float("-inf")  # when lent copies were last swept (see sweep_lent_when_due)

    # ---------------------------------------------------------------- where downloads go

    def _pull_settings(self) -> dict:
        """settings.pulls_dir / pulls_roots / move from the state file, read without the lock and kept while the file
        is unchanged (and not just written: a coarse clock could hide a second write)."""
        try:
            st = self.state_file.stat()
        except OSError:
            return {}
        key = (st.st_mtime_ns, st.st_size)
        if self._pull_cache and self._pull_cache[0] == key:
            return self._pull_cache[1]
        data = self._settings_state()
        settings = data.get("settings") if isinstance(data, dict) else None
        found = {k: settings.get(k) for k in ("pulls_dir", "pulls_roots", "move")} if isinstance(settings, dict) else {}
        if time.time() - st.st_mtime > 2:
            self._pull_cache = (key, found)
        return found

    @property
    def pulls(self) -> Path:
        """The folder new downloads go to: the constructor's `pulls`, else the folder chosen on the Fleet page
        (settings.pulls_dir), else the built-in one (home/files for a Fleet with its own home, else remote.PULLS).
        Looked up at each use, so a daemon follows a change without a restart."""
        if self._pulls_arg is not None:
            return self._pulls_arg
        chosen = self._pull_settings().get("pulls_dir")
        if isinstance(chosen, str) and chosen:
            return Path(chosen)
        return self.default_pulls()

    def default_pulls(self) -> Path:
        """The built-in downloads folder (what "Reset to default" goes back to)."""
        return self.home / "files" if self._home_given else remote.PULLS

    def pull_roots(self) -> list[Path]:
        """Every folder this fleet's runs can be in: the current one, remote.PULLS (a process of an older version
        keeps writing there) and the marked folders a "start fresh" left behind. Not a folder moved away from."""
        roots = [self.pulls, self.default_pulls(), remote.PULLS]
        roots += [Path(p) for p in self._pull_settings().get("pulls_roots") or []
                  if isinstance(p, str) and storage.has_marker(p, "downloads")]
        out: list[Path] = []
        for root in roots:
            if not any(storage.same_path(root, r) for r in out):
                out.append(root)
        return out

    def root_of(self, path) -> Path | None:
        """The root a path lies strictly inside (a folder of a run), else None."""
        try:
            target = Path(path).resolve()
        except (OSError, ValueError):
            return None
        for root in self.pull_roots():
            try:  # one root that cannot be resolved (an offline share) does not hide the others
                base = root.resolve()
                if target != base and target.is_relative_to(base):
                    return root
            except (OSError, ValueError):
                continue
        return None

    def resolved_roots(self) -> list[Path]:
        """pull_roots(), each resolved now; one that cannot be resolved (an offline share) is left out. For run_folder
        over many runs (one lookup, not one per run): hold it for one request, never longer."""
        out: list[Path] = []
        for root in self.pull_roots():
            try:
                out.append(root.resolve())
            except (OSError, ValueError):
                continue
        return out

    def pull_folder(self, rec: dict) -> Path:
        """Where a download of this run goes: the run's own folder when it exists inside a trusted root (current,
        default, remote.PULLS or a marked past root), else <current root>/<instance>/<job> (a new run)."""
        folder = rec.get("folder")
        if folder and Path(folder).name == str(rec.get("job")) and self.root_of(folder) is not None \
                and Path(folder).is_dir():
            return Path(folder)
        return self.pulls / self.ids.path(rec["instance"]) / str(rec["job"])

    def pulls_missing(self) -> Path | None:
        """The chosen downloads folder when it is not there (an unplugged drive); None otherwise or when none chosen."""
        chosen = self._pull_settings().get("pulls_dir") if self._pulls_arg is None else None
        return Path(chosen) if isinstance(chosen, str) and chosen and not Path(chosen).is_dir() else None

    def move_state(self) -> dict | None:
        """The journal of a move of the downloads folder, with "active" (its process lives), or None."""
        move = self.read()["settings"].get("move")
        if not isinstance(move, dict) or not move.get("from") or not move.get("to"):
            return None
        return {**move, "active": storage.journal_live(move, "downloads")}

    def _moving(self, fresh: bool = False) -> bool:
        """A live process owns a move journal. fresh: read the state file now (not the cached copy)."""
        if fresh:
            data = self._settings_state()
            settings = data.get("settings") if isinstance(data, dict) else None
            move = settings.get("move") if isinstance(settings, dict) else None
        else:
            move = self._pull_settings().get("move")
        return storage.journal_live(move, "downloads")

    def _settings_state(self) -> dict:
        """The state file as it is, without the lock, for the download-folder settings: state.json.bak (the last
        good write) when state.json is damaged, so a pull never goes to the default folder instead of the chosen one."""
        status, data = self._load_state_file(self.state_file)
        if status == "bad":
            status, data = self._load_state_file(self.bak_file)
        return data if status == "ok" and isinstance(data, dict) else {}

    # ---------------------------------------------------------------- storage

    @staticmethod
    def _load_state_file(path: Path) -> tuple[str, dict | None]:
        """("missing", None) only when the file is not there (a new, empty state); ("ok", data); ("bad", None) when
        it exists but cannot be read (after a few tries: Windows refuses a read while another process replaces the
        file) or is not a JSON object."""
        for attempt in range(STATE_READ_TRIES):
            try:
                raw = path.read_bytes()
            except FileNotFoundError:
                return "missing", None
            except OSError:
                if attempt < STATE_READ_TRIES - 1:
                    time.sleep(0.05)
                continue
            try:
                data = json.loads(raw.decode("utf-8"))
            except (ValueError, RecursionError):  # ValueError includes UnicodeDecodeError; RecursionError: deep nesting
                return "bad", None
            return ("ok", data) if isinstance(data, dict) and state_shape_ok(data) else ("bad", None)
        return "bad", None

    def _read(self) -> dict:
        # Only a missing file means "new, empty state". A damaged state.json is replaced by state.json.bak (the last
        # good write) when that parses; when neither does, read() still returns the defaults (for display) but
        # state_problem is set, and edit() refuses to write them over the file.
        self.state_problem = None
        self.state_from_bak = False
        status, data = self._load_state_file(self.state_file)
        if status == "missing":
            data = {}
        elif status == "bad":
            backup_status, data = self._load_state_file(self.bak_file)
            if backup_status == "ok":
                LOG.warning("%s is damaged: using %s (the last good copy)", self.state_file, self.bak_file.name)
                self.state_from_bak = True
            else:
                data = {}
                self.state_problem = (f"The Fleet's state file {self.state_file} exists but cannot be read or "
                                      f"parsed, and there is no good backup ({self.bak_file.name}), so nothing was "
                                      "changed (it would be overwritten with an empty queue). Fix or move the file "
                                      "by hand, keeping a copy.")
        data.setdefault("instances", {})
        data.setdefault("ignored", [])
        q = data.setdefault("queue", {})
        for name, default in (("paused", False), ("waiting", []), ("active", []), ("recent", [])):
            q.setdefault(name, default)
        data.setdefault("watches", [])
        if not isinstance(data.get("sent_files"), dict):
            data["sent_files"] = {}  # {models/sent/... place on an instance: the file on this computer it was sent from}
        settings = data.setdefault("settings", {})
        for name, default in DEFAULT_SETTINGS.items():
            settings.setdefault(name, copy.deepcopy(default))
        for kind, mode in DEFAULT_SETTINGS["download"].items():
            settings["download"].setdefault(kind, mode)
        data.setdefault("seq", 0)
        data.setdefault("readers", {})
        return data

    def read(self) -> dict:
        with self.lock:
            return self._read()

    @contextmanager
    def edit(self):
        """The state, read under the lock and written back when the block ends, if the block changed it or
        state.json.bak is not the same as state.json (a write of it failed, or it is missing or damaged)."""
        with self.lock:
            data = self._read()
            if self.state_problem:  # never write defaults over a state file that exists but could not be read
                raise StateDamaged(self.state_problem)
            if self.state_from_bak:  # keep the damaged file (a copy) before anything acts on the restored state
                self._keep_damaged_state()
            whole = not self.state_from_bak and self._bak_is_current()
            before = json.dumps(data, default=str) if whole else None
            yield data
            if whole and json.dumps(data, default=str) == before:
                return
            self._write_json(self.state_file, data)
            try:
                self._write_json(self.bak_file, data)  # the last good copy
            except OSError as e:
                LOG.warning("could not write %s: %s", self.bak_file, e)

    def _bak_is_current(self) -> bool:
        try:
            return self.bak_file.read_bytes() == self.state_file.read_bytes()
        except OSError:
            return False

    def _keep_damaged_state(self) -> None:
        """Copy the damaged state.json to state.json.corrupt-<timestamp> (never overwriting an earlier one), once per
        damaged content: an edit that is refused repeats this without a new copy each time."""
        try:
            damaged = self.state_file.read_bytes()
            for kept in self.state_file.parent.glob(f"{self.state_file.name}.corrupt-*"):
                if kept.stat().st_size == len(damaged) and kept.read_bytes() == damaged:
                    return
        except OSError:
            pass  # (then copy: an extra copy is better than none)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(time.time()))
        target = self.state_file.with_name(f"{self.state_file.name}.corrupt-{stamp}")
        n = 1
        while target.exists():
            n += 1
            target = self.state_file.with_name(f"{self.state_file.name}.corrupt-{stamp}-{n}")
        try:
            shutil.copy2(self.state_file, target)
        except OSError as e:
            raise StateDamaged(f"The Fleet's state file {self.state_file} is damaged and could not be copied to "
                               f"{target.name} before it is replaced from {self.bak_file.name}: {e}") from e
        LOG.warning("kept the damaged %s as %s", self.state_file.name, target.name)

    def check_state(self) -> None:
        """Raise StateDamaged when the state file exists but cannot be read (and has no good backup)."""
        with self.lock:
            self._read()
            if self.state_problem:
                raise StateDamaged(self.state_problem)

    @staticmethod
    def _write_json(path: Path, data) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
        for attempt in range(20):  # Windows refuses the replace while another process reads the file
            try:
                tmp.replace(path)
                return
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.05)

    @staticmethod
    def _read_json(path: Path, default=None):
        for _ in range(3):
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return default
            except (OSError, ValueError):
                time.sleep(0.05)
        return default

    def event(self, st: dict, kind: str, **fields) -> dict:
        """Record something that happened (inside an edit). Events are numbered; a reader remembers the last number
        it was given, so none is missed between two waits."""
        st["seq"] += 1
        entry = {"seq": st["seq"], "time": round(self.now(), 1), "kind": kind,
                 **{k: v for k, v in fields.items() if v is not None}}
        self.home.mkdir(parents=True, exist_ok=True)
        with open(self.events_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")
        return entry

    def events(self, after: int = 0, kinds=None, last: int = 0) -> list[dict]:
        """The events with a seq above `after` (of these kinds, the last `last` of them), oldest first, each one a new
        dict. Only what was added to events.jsonl since the last call is read (_events_sync); a half-written last line
        is skipped until it is whole, as it was when the whole file was read each time."""
        texts = self._event_texts(after, kinds, last)
        if texts is None:
            return self._events_whole(after, kinds, last)
        return [json.loads(text) for text in texts]

    def count_events(self, after: int = 0, kinds=None) -> int:
        """len(events(after, kinds)), without making the dicts."""
        texts = self._event_texts(after, kinds, 0)
        return len(self._events_whole(after, kinds, 0)) if texts is None else len(texts)

    def _event_texts(self, after, kinds, last: int) -> list[str] | None:
        """The lines events() answers with; None when the file has to be read whole (an odd line, see _EventIndex).
        An unreadable file answers no lines."""
        try:
            with self._events_lock:
                ix, extra = self._events_sync()
                return ix.pick(after, kinds, last, extra) if ix.plain else None
        except OSError:
            return []

    def _events_sync(self) -> tuple[_EventIndex, list[tuple]]:
        """The index brought up to the end of events.jsonl, and the lines after its last newline (a half-written one,
        parsed here for this answer only: it is read again, whole, once its newline is there). The index starts again
        from the file's start when the file is another one (its file index), is shorter than what was read, or no longer
        has the bytes that were its end. Raises OSError when the file cannot be read (FileNotFoundError forgets it)."""
        at = time.time_ns()
        try:
            st = os.stat(self.events_file)
        except FileNotFoundError:
            self._events_index = None
            raise
        ident = (st.st_ino, st.st_dev) if st.st_ino else None
        stamp = (st.st_mtime_ns, st.st_size, st.st_ino, st.st_dev)
        ix = self._events_index
        if ix is not None and ix.ident == ident and st.st_size >= ix.offset:
            if not ix.plain or (ix.stamp == stamp and not ix.racy and st.st_size == ix.offset):
                return ix, []
        with open(self.events_file, "rb") as f:
            if ix is not None and ix.ident == ident and st.st_size >= ix.offset:
                back = len(ix.tail)
                f.seek(ix.offset - back)
                data = f.read()
                if data[:back] == ix.tail:
                    data = data[back:]
                else:
                    ix = None
            else:
                ix = None
            if ix is None:
                f.seek(0)
                data = f.read()
        cut = data.rfind(b"\n") + 1
        done, rest = data[:cut].decode("utf-8"), data[cut:].decode("utf-8")  # (bad bytes raise, as read_text did)
        fresh = ix is None
        if fresh:
            ix = _EventIndex()
            ix.ident = ident
        for line in done.splitlines():
            if not ix.add(line):
                break
        ix.offset += cut
        ix.tail = (ix.tail + data[:cut])[-EVENTS_TAIL:]
        ix.stamp, ix.racy = stamp, at - stamp[0] < EVENTS_RACY_NS
        self._events_index = ix
        extra = []
        for line in rest.splitlines() if ix.plain else ():
            probe = _EventIndex()
            if not probe.add(line):
                ix.plain = False
            elif probe.seqs:
                extra.append((line, probe.seqs[0], probe.kinds[0]))
        return ix, extra

    def _events_whole(self, after: int, kinds, last: int) -> list[dict]:
        out = []
        try:
            lines = self.events_file.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        for line in lines:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if entry.get("seq", 0) > after and (not kinds or entry.get("kind") in kinds):
                out.append(entry)
        return out[-last:] if last > 0 else out

    def snapshots(self) -> dict:
        """Each instance's last look. One kept before the answers were checked is checked here."""
        kept = self._read_json(self.snaps_file, {})
        out = {}
        for iid, snap in (kept if isinstance(kept, dict) else {}).items():
            try:
                out[iid] = read_snapshot(snap)
            except Unreadable as e:
                try:
                    known = self.ids.parse(iid)
                except ValueError:  # (a key that is no id of this provider: the look is unreadable all the same)
                    known = None
                out[iid] = {"ok": False, "error": str(e), "instance": known}
        return out

    # ---- runs (the history): one file per run

    def run_path(self, key: str) -> Path:
        return self.runs_dir / f"{key}.json"

    def load_run(self, key: str) -> dict | None:
        rec = self._read_json(self.run_path(key))
        return tidy_run(rec) if isinstance(rec, dict) else None

    def _unseen_record(self, key: str) -> tuple[dict | None, bool]:
        """(record, held) of a run that runs() did not list. held: its file is there but cannot be opened just now (a
        virus scan, a backup), so nothing may be written over it. A file that opens but is no record is copied aside."""
        path = self.run_path(key)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return None, False
        except OSError as e:
            if key not in self._held_runs:  # (said once per run)
                self._held_runs.add(key)
                LOG.warning("%s cannot be opened (%s): its run is left as it is until it can.", path, e)
            return None, True
        try:
            rec = json.loads(data)
        except (ValueError, RecursionError):
            rec = None
        if isinstance(rec, dict) and "key" in rec:
            return tidy_run(rec), False
        aside = path.with_name(f"{path.name}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}")  # (runs() reads *.json only)
        try:
            aside.write_bytes(data)
        except OSError as e:
            LOG.warning("the damaged %s could not be copied to %s: %s", path, aside.name, e)
            return None, True
        LOG.warning("%s is damaged: it is kept as %s and a new record is made.", path, aside.name)
        return None, False

    def save_run(self, rec: dict) -> None:
        self._write_json(self.run_path(rec["key"]), rec)

    def update_run(self, key: str, change) -> dict | None:
        with self.lock:
            rec = self.load_run(key)
            if rec is None:
                return None
            change(rec)
            self.save_run(rec)
            return rec

    def _run_stamp(self, path: Path):
        """What tells one version of a run file from another (every write puts a new file in place). None: it cannot be
        told, or it was written in the last 2 s, when a coarse clock could hide a second write."""
        try:
            st = path.stat()
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size, st.st_ino) if time.time() - st.st_mtime > 2 else None

    def runs(self, instance=None, state=None, job: str | None = None, group: str | None = None,
             lost: bool = False) -> list[dict]:
        """Every run on record, newest first. lost: only those lost while vast.ai meant their instance to run. A record
        that does not match is not read again while its file is unchanged: a look asks this several times per instance,
        and the history only grows."""
        out = []
        filtered = instance is not None or state or lost
        for path in self.runs_dir.glob("*.json") if self.runs_dir.is_dir() else []:
            stamp = self._run_stamp(path) if filtered else None  # (before the read: a file replaced meanwhile only
            facts = self._run_facts.get(path.name) if stamp else None  # makes the next call read it again)
            if facts and facts[0] == stamp:
                _, its_instance, its_state, its_lost = facts
                if (instance is not None and its_instance != str(instance)) or (state and its_state != state) \
                        or (lost and not its_lost):
                    continue
            rec = self._read_json(path)
            if not isinstance(rec, dict) or "key" not in rec:
                continue
            tidy_run(rec)
            is_lost = bool(rec.get("lost_at")) and rec.get("lost_intended") == "running"
            if stamp:
                self._run_facts[path.name] = (stamp, str(rec.get("instance")), rec.get("state"), is_lost)
            if instance is not None and str(rec.get("instance")) != str(instance):
                continue
            if state and rec.get("state") != state:
                continue
            if lost and not is_lost:
                continue
            if job and not fnmatch.fnmatch(rec.get("job") or "", job):
                continue
            if group and rec.get("group") != group:
                continue
            out.append(rec)
        return sorted(out, key=lambda r: r.get("ended") or r.get("modified") or r.get("first_seen") or 0, reverse=True)

    def runs_signature(self) -> list:
        """The record files' names and change times: differs whenever runs() would, without reading a run."""
        try:
            return sorted((e.name, e.stat().st_mtime_ns) for e in os.scandir(self.runs_dir) if e.name.endswith(".json"))
        except OSError:
            return []

    def find_run(self, name: str) -> dict:
        """A run by its key, or the newest one with that job name."""
        rec = self.load_run(name)
        if rec is None:
            rec = next(iter(self.runs(job=name)), None)
        if rec is None:
            raise Refused(f"No run {name!r} on record (see runs).")
        return rec

    @contextmanager
    def _leaving(self, rec: dict):
        """Around the removal of a run's record. Before the block: its LoRAs in Google Drive are in the library, so they
        stay in the list. Until the block ends: no upload of this run, by any program, changes what the record names.
        Refused, before the block, while an upload goes and when the library cannot be written."""
        lock = try_lock(self._drive_lock(rec["key"]))
        if lock is None:
            raise Refused(f"{rec.get('job')}: a file of that run is being saved to Google Drive; "
                          "wait for it to finish.")
        try:
            try:
                self.library.keep_run(self.load_run(rec["key"]) or rec)  # (read again: an upload may have just ended)
            except drivelib.LibraryError as e:
                raise Refused(f"{rec.get('job')}: {e} The run stays listed, so that its LoRAs in Google Drive are not "
                              "lost from the list.") from e
            yield
        finally:
            lock.close()

    def forget_run(self, key: str) -> None:
        """Drop a run from the history. Its downloaded files stay, and its LoRAs in Google Drive stay listed."""
        rec = self.find_run(key)
        if rec.get("state") == "running" and self.settle_orphans(rec["key"]):
            rec = self.find_run(rec["key"])  # (its instance left the fleet: nothing looks at it any more)
        if rec.get("state") == "running":
            raise Refused("That run is still going.")
        if self.downloading(rec["key"], "drive"):  # (the record is what knows its files there)
            raise Refused("A file of that run is being saved to Google Drive; wait for it to finish.")
        with self._leaving(rec):
            self.run_path(rec["key"]).unlink(missing_ok=True)

    def run_folder(self, rec: dict, roots: list[Path] | None = None) -> Path | None:
        """The run's downloaded folder when it lies strictly inside one of the downloads roots (the current one,
        remote.PULLS, a marked folder left behind by a "start fresh"), else None (a record can only point at files
        this fleet downloaded). `roots`: resolved_roots(), when many runs are asked about in turn."""
        folder = rec.get("folder")
        if not folder:
            return None
        try:
            target = Path(folder).resolve()
        except (OSError, ValueError):
            return None
        for base in self.resolved_roots() if roots is None else roots:
            if target != base and target.is_relative_to(base):
                return target
        return None

    def downloading(self, key: str, to: str | None = None) -> bool:
        """Whether a download of this run is going now (here or in another program), its uploads to Google Drive
        included. to: only those to this PC ("pc"), or only those to Google Drive ("drive")."""
        marks = {None: ("pull", "pull_states", "drive", "drive_states"), "pc": ("pull", "pull_states"),
                 "drive": ("drive", "drive_states")}[to]
        with self.guard:
            if any((mark, key) in self.busy for mark in marks):
                return True
        return any(e.get("state") == "going" and (to != "drive" and e.get("run") == key or
                                                  to != "pc" and e.get("to") == "drive" and e.get("of") == key)
                   for e in self.downloads())

    def drive_going(self, iid) -> bool:
        """Whether a file of this instance is on its way to Google Drive: an upload of any program of this PC, or one
        the instance's last look showed."""
        snap = self.snapshots().get(str(iid)) or {}
        return bool(snap.get("ok") and snap.get("drive_running")) or any(
            e.get("to") == "drive" and e.get("state") == "going" and str(e.get("instance")) == str(iid)
            for e in self.downloads())

    def delete_run(self, key: str, expect_folder=...) -> dict:
        """Drop a run from the history and move its downloaded folder to the Recycle Bin (not on the instance). Its
        LoRAs in Google Drive stay there and stay listed.

        Refused while the run goes or a download of it goes, when the Drive library cannot be written (nothing is moved
        then), and when the bin move fails (the record stays then).
        Only a folder strictly inside the downloads root is touched: a record that points elsewhere is dropped and
        that folder is left alone ("folder" is None in the answer). A missing folder just drops the record. Where
        there is no Recycle Bin the folder is deleted outright ("binned" False); on a network share Windows deletes
        for good even into the bin. An instance folder left empty is removed too."""
        rec = self.find_run(key)
        if rec.get("state") == "running" and self.settle_orphans(rec["key"]):
            rec = self.find_run(rec["key"])
        if rec.get("state") == "running":
            raise Refused(f"{rec.get('job')}: that run is still going.")
        if self.downloading(rec["key"]):
            raise Refused(f"{rec.get('job')}: a download of this run is going; wait for it to finish.")
        folder = self.run_folder(rec)
        if expect_folder is not ...:  # the folder the person confirmed (None: none): re-read under the lock, briefly
            with self.lock:
                again = self.load_run(rec["key"])
                now = self.run_folder(again) if again is not None else None
            now = str(now) if now is not None and now.is_dir() else None
            if again is None or now != expect_folder or (folder is not None) != (now is not None):
                raise Refused(f"{rec.get('job')}: its folder changed since you looked; nothing was removed.")
        result: dict = {"job": rec.get("job"), "mb": 0.0, "folder": None, "binned": False}
        with self._leaving(rec):
            if folder is not None and folder.exists():
                result["folder"] = str(folder)
                result["mb"] = folder_mb(folder)
                try:
                    result["binned"] = bool(move_to_recycle_bin(folder))
                except OSError as e:
                    raise Refused(f"{rec.get('job')}: its files could not be removed ({e}). "
                                  "The run stays listed.") from e
                parent, root = folder.parent, self.root_of(folder)
                try:
                    if root is not None and parent != root.resolve() and parent.is_relative_to(root.resolve()) \
                            and not any(parent.iterdir()):
                        parent.rmdir()
                except OSError:
                    pass
            self.run_path(rec["key"]).unlink(missing_ok=True)
        return result

    # ---------------------------------------------------------------- instances

    def _connect(self, inst: dict):
        return remote.Remote(self.ids.parse(inst["id"]), self.key, self.folder, conn=inst.get("conn"), remember=False)

    def remote_for(self, inst: dict):
        iid = str(inst["id"])
        with self.guard:
            found = self.remotes.get(iid)
        if found is None:
            found = self.connect(inst)
            with self.guard:
                self.remotes[iid] = found
        conn = getattr(found, "conn", None)
        if conn and conn != inst.get("conn"):
            with self.edit() as st:
                if iid in st["instances"]:
                    st["instances"][iid]["conn"] = conn
            inst["conn"] = conn
        return found

    def instance(self, iid) -> dict:
        inst = self.read()["instances"].get(str(iid))
        if inst is None:
            raise Refused(f"Instance {iid} is not in the fleet (see instances).")
        return inst

    def add_instance(self, iid, label: str = "") -> dict:
        """Take an instance into the fleet by its vast.ai id."""
        iid = str(self.ids.parse(iid))
        try:
            listed = {str(i.get("id")): i for i in self.list_instances()}
        except remote.Unreachable:
            listed = {}
        raw = listed.get(iid) or {}
        with self.edit() as st:
            st["ignored"] = [x for x in st["ignored"] if x != iid]
            inst = st["instances"].setdefault(iid, {"id": self.ids.parse(iid), "enabled": True, "added": self.now()})
            inst.update({k: v for k, v in (("gpu", raw.get("gpu_name")), ("dph", raw.get("dph_total")),
                                           ("status", raw.get("actual_status")), ("label", label or None))
                         if v is not None})
            inst.pop("gone", None)
            return dict(inst)

    def remove_instance(self, iid) -> None:
        """Take an instance out of the fleet (its runs stay on record). Discovery leaves it out from then on."""
        iid = str(iid)
        with self.edit() as st:
            if st["instances"].pop(iid, None) is None:
                raise Refused(f"Instance {iid} is not in the fleet.")
            st["ignored"] = sorted(set(st["ignored"]) | {iid})
        with self.guard:
            self.remotes.pop(iid, None)
        self.settle_orphans()  # (a run still going there is no longer looked at: it must not stay "running")

    def settle_orphans(self, only: str | None = None) -> list[str]:
        """Close the runs still on record as running that no look reaches any more: their instance is not in the
        fleet (it was taken out with remove_instance, or the fleet's state was started afresh), or it is marked gone
        (discover closes a gone instance's runs itself, with an event; this is for a record that says running all the
        same). Such a run would say "running" for good and could never be forgotten or removed. It becomes "lost"
        with the reason as its error, without an event: nothing new happened to the run. Should its instance join the
        fleet again, or come back, the next look takes the run up as it is then (observe). An instance that is in the
        fleet and off, out of reach or rebooting is not this case. Nothing is closed while the state file cannot be
        read. `only`: that record alone. Returns the keys closed."""
        closed: list[str] = []
        with self.lock:
            st = self._read()
            if self.state_problem or self.state_from_bak:
                return closed
            found = [self.load_run(only)] if only else self.runs(state="running")
            for rec in found:
                if not isinstance(rec, dict) or rec.get("state") != "running":
                    continue
                inst = st["instances"].get(str(rec.get("instance")))
                if inst is not None and not inst.get("gone"):
                    continue
                for field in ("auto_continued_at", "auto_continue_note", "auto_continue_tries", "seen_ended_at"):
                    rec.pop(field, None)
                why = ORPHAN_NOTE if inst is None else f"the instance is {inst.get('status') or 'gone'}"
                rec.update(state="lost", ended=self.now(), lost_at=self.now(), lost_intended=None, final_pull=False,
                           error=rec.get("error") or why, **({"drive_final": False} if "drive_final" in rec else {}))
                self.save_run(rec)
                closed.append(rec["key"])
        return closed

    def set_instance(self, iid, **fields) -> dict:
        with self.edit() as st:
            inst = st["instances"].get(str(iid))
            if inst is None:
                raise Refused(f"Instance {iid} is not in the fleet.")
            inst.update(fields)
            return dict(inst)

    def discover(self) -> str:
        """Ask vast.ai which instances are running: new RulzTrainer ones join the fleet, ones that stopped or were
        destroyed are marked gone (and their runs lost). Returns "" or why vast could not be asked."""
        try:
            listed = {str(i.get("id")): i for i in self.list_instances()}
        except remote.Unreachable as e:
            with self.edit() as st:
                st["discovered"] = self.now()
                st["discover_error"] = str(e)
            return str(e)
        running = [i for i in listed.values() if i.get("actual_status") == "running" and not self._held_back(i)]
        running = [i for i in running if not remote.is_music_trainer(i)]  # RulZ Music Trainer's are never adopted
        joining = {str(i["id"]) for i in ([i for i in running if remote.is_rulztrainer(i)] or running)}
        with self.edit() as st:
            st["discovered"] = self.now()
            st.pop("discover_error", None)
            for iid in sorted(joining - set(st["instances"]) - set(st["ignored"])):
                st["instances"][iid] = {"id": self.ids.parse(iid), "enabled": True, "added": self.now(), "auto": True}
                self.event(st, "instance_added", instance=self.ids.parse(iid), gpu=listed[iid].get("gpu_name"))
            for iid, inst in st["instances"].items():
                raw = listed.get(iid)
                status = raw.get("actual_status") if raw else "destroyed"
                if raw:
                    inst.update(gpu=raw.get("gpu_name"), dph=raw.get("dph_total"),
                                intended_status=raw.get("intended_status"))
                inst["status"] = status
                if status == "running":
                    inst.pop("gone", None)
                elif self._rebooting(inst):
                    pass  # stopping and starting again: not gone
                elif not inst.get("gone"):
                    inst["gone"] = self.now()
                    self.event(st, "instance_gone", instance=self.ids.parse(iid), status=status)
                    self._lose_runs(st, iid, status, raw.get("intended_status") if raw else None)
                    with self.guard:
                        self.remotes.pop(iid, None)
        return ""

    def held_back_labels(self) -> set[str]:
        """The labels of instances discovery must not take into the fleet: an open rent (intent) and an instance of a
        send that has not reached it yet (rulz_send.py joins it itself once it is running and ssh answers), also a
        rental made for such a send that its record does not name yet. Read from rentals.json and sends.json beside
        the fleet's folder, so a daemon in another process honours it too."""
        labels: set[str] = set()
        sends = self._read_json(self.home.parent / "sends.json", {})
        open_sends = set()
        for row in (sends.get("sends") if isinstance(sends, dict) else None) or []:
            if isinstance(row, dict) and not row.get("joined") and not row.get("dismissed"):
                open_sends.add(row.get("id"))
                if row.get("label"):
                    labels.add(str(row["label"]))
        rentals = self._read_json(self.home.parent / "rentals.json", {})
        for key in ("intents", "rentals"):
            for row in (rentals.get(key) if isinstance(rentals, dict) else None) or []:
                if isinstance(row, dict) and row.get("label") and (key == "intents" or row.get("send") in open_sends):
                    labels.add(str(row["label"]))
        return labels

    def _held_back(self, raw: dict) -> bool:
        if self.skip_discovery is not None:
            return bool(self.skip_discovery(raw))
        label = raw.get("label")
        return bool(label) and str(label) in self.held_back_labels()

    def _lose_runs(self, st: dict, iid: str, status: str, intended=None) -> None:
        for rec in self.runs(instance=iid, state="running"):
            rec.pop("auto_continued_at", None)
            rec.pop("auto_continue_note", None)
            rec.pop("auto_continue_tries", None)
            rec.pop("seen_ended_at", None)
            rec.update(state="lost", ended=self.now(), lost_at=self.now(), lost_intended=intended, final_pull=False,
                       error=rec.get("error") or f"the instance is {status}",
                       **({"drive_final": False} if "drive_final" in rec else {}))
            self.save_run(rec)
            self.event(st, "run_lost", instance=self.ids.parse(iid), job=rec["job"], run=rec["key"],
                       step=rec.get("step"))

    # ---------------------------------------------------------------- looking

    def poll(self, inst: dict) -> dict:
        """One look at an instance. Never raises: an instance out of reach gives {"ok": False, "error": ...}."""
        started = self.now()
        snap: dict
        try:
            done = self.remote_for(inst).agent("snapshot")
            if done.returncode != 0:
                raise Refused((done.stderr or b"").decode("utf-8", "replace").strip()[-300:]
                              or f"ssh ended with {done.returncode}")
            snap = dict(read_snapshot(json.loads(done.stdout)), ok=True)
        except (Unreadable, RecursionError) as e:  # it answers, so its route stays
            snap = {"ok": False, "error": str(e) if isinstance(e, Unreadable) else "its answer could not be read"}
        except (remote.Unreachable, Refused, SystemExit, ValueError, OSError, subprocess.SubprocessError) as e:
            snap = {"ok": False, "error": str(e)[:300] or type(e).__name__}
            with self.guard:
                self.remotes.pop(str(inst["id"]), None)  # the next look finds the route again
        snap.update(instance=self.ids.parse(inst["id"]), polled=started)
        return snap

    def poll_all(self, instances: list[dict]) -> dict[str, dict]:
        snaps: dict[str, dict] = {}

        def look(inst):
            snaps[str(inst["id"])] = self.poll(inst)

        threads = [threading.Thread(target=look, args=(i,), daemon=True) for i in instances]
        for t in threads:
            t.start()
        # one deadline for the tick: an instance whose look hangs counts as out of reach and the rest go on (its
        # thread is a daemon, so it cannot hold up the exit)
        deadline = time.monotonic() + POLL_DEADLINE
        for t in threads:
            t.join(max(0.0, deadline - time.monotonic()))
        for inst in instances:
            snaps.setdefault(str(inst["id"]), {"ok": False, "instance": self.ids.parse(inst["id"]),
                                               "polled": self.now(), "error": f"no answer within {POLL_DEADLINE:g} s"})
        return dict(snaps)

    def observe(self, st: dict, inst: dict, snap: dict) -> None:
        """Take one look into the record: the instance's reach, its runs' states (a run that ended is closed, its
        last files asked for), and the watches."""
        iid, now = str(inst["id"]), self.now()
        reboot = inst.get("rebooting")
        if reboot and not self._rebooting(inst):  # its grace is over: whatever it is now counts as usual
            inst.pop("rebooting", None)
            reboot = None
        if not snap.get("ok"):
            if reboot:  # stopping and starting: expected, not an instance going down
                reboot["down_seen"] = True
                return
            if not inst.get("down"):
                inst["down"] = now
                inst["error"] = snap.get("error")
                self.event(st, "instance_down", instance=self.ids.parse(iid), error=snap.get("error"))
            return
        rebooted = False
        if reboot:  # back: its container started anew, or (when that can't be told) it was seen out of reach since
            was, booted = reboot.get("booted"), snap.get("booted")
            anew = abs(float(booted) - float(was)) > 5 if was and booted else reboot.get("down_seen")
            if anew:
                inst.pop("rebooting", None)
                rebooted = True
                self.event(st, "instance_rebooted", instance=self.ids.parse(iid))
        if inst.pop("down", None):
            inst.pop("error", None)
            if not rebooted:
                self.event(st, "instance_up", instance=self.ids.parse(iid))
        first_look = not inst.get("last_seen")
        update = snap.get("update") or {}
        self._note_update(st, inst, update, quiet=first_look)
        guard = inst.get("updating")
        if guard and update.get("state") != "running" and (
                update.get("started") not in (None, guard.get("prior")) or now - guard.get("since", 0) > UPDATE_SETTLE):
            # the update ended, or it never began (the instance writes its record within UPDATE_SETTLE): also when
            # this computer lost touch with it (a dropped connection, Ctrl+C, a closed WebUI)
            inst.pop("updating", None)
        inst["last_seen"] = now
        if not inst.get("gpu") and snap.get("gpus"):
            inst["gpu"] = snap["gpus"][0].get("name")
        known = {r["key"]: r for r in self.runs(instance=iid)}
        seen, running_key = set(), None
        for line in snap.get("jobs") or []:
            job_name = str(line.get("job") or "")
            if not job_name or job_name in (".", "..") or Path(job_name).name != job_name:
                continue  # not a plain folder name: never a run of ours (its files would land outside its folder)
            key = run_key(iid, line)
            if key in seen or len(key) > RUN_KEY_MAX:
                continue
            seen.add(key)
            rec, state = known.get(key), line.get("state") or "ended"
            if rec is None:
                rec, held = self._unseen_record(key)
                if held:  # taken up at the next look: a new record here would drop its label, group and rules
                    if state == "running":
                        running_key = key
                    continue
            before = json.dumps(rec, sort_keys=True, default=str) if rec else ""
            if rec is None:
                # a finished run nobody saw running: there before this instance was first looked at (taken into the
                # history as it is), or started and ended between two looks (a run like any other: it is closed)
                ours = first_look is False or line.get("job") in (inst.get("pending") or {})
                rec = {"key": key, "instance": self.ids.parse(iid), "job": line.get("job"),
                       "run_id": line.get("run_id"),
                       "gpu": inst.get("gpu"), "dph": inst.get("dph"), "first_seen": now, "state": state, "fill": True,
                       "imported": state != "running" and not ours}
                if rec["imported"] and state != "lost":
                    # history, not news (no events), but its files are fetched by the download rules like a closed run's
                    want_final(rec, st["settings"])
                if state == "running" or ours:
                    rec["started"] = now - min(max(line.get("elapsed") or 0.0, 0.0), now)
                    rec.update((inst.get("pending") or {}).pop(line.get("job"), {}))
                    self.event(st, "run_started", instance=self.ids.parse(iid), job=rec["job"], run=key,
                               group=rec.get("group"))
                if state != "running" and ours:
                    self._close(st, rec, state, line)
            elif rec.get("state") in ("running", "lost") and state != "running":
                self._close(st, rec, state, line)
            for field in ("step", "total", "avg_loss", "elapsed", "best", "best_step", "error", "modified"):
                if line.get(field) is not None:
                    rec[field] = line[field]
            if rec.get("state") == "lost" and state == "running":
                current_id = (snap.get("job") or {}).get("run_id")
                if current_id != rec.get("run_id"):
                    continue
                if rec.get("error") == ORPHAN_NOTE:  # (its instance is back in the fleet and the run still goes)
                    rec.pop("error")
            rec["state"] = state
            if state == "running":
                running_key = key
            if state == "running" and (snap.get("job") or {}).get("job") == rec["job"]:
                job, series = snap["job"], snap.get("series") or {}
                for field in ("loss", "lr", "eta", "stage", "last_probe", "probes_count", "step_time"):
                    if job.get(field) is not None:
                        rec[field] = job[field]
                rec["losses"], rec["probes"] = series.get("losses") or [], series.get("probes") or []
                for field in ("clock", "clock_racers", "clock_of"):
                    if field in series:
                        rec[field] = series[field]
            if rec.get("dph") and rec.get("elapsed") is not None:
                rec["cost"] = round(float(rec["elapsed"]) / 3600.0 * float(rec["dph"]), 3)
            if json.dumps(rec, sort_keys=True, default=str) != before:
                self.save_run(rec)
        for key, rec in known.items():  # a running run whose folder is gone from the instance
            if key not in seen and rec.get("state") == "running":
                self._close(st, rec, "ended", {})
                rec["state"] = "ended"
                self.save_run(rec)
        job = snap.get("job") or {}
        running = job.get("job") if snap.get("job_running") else None
        self.check_watches(st, inst, running, metrics_of(snap, inst.get("dph")), running_key)

    def _close(self, st: dict, rec: dict, state: str, line: dict) -> None:
        """A run that was running and is not any more."""
        rec.pop("seen_ended_at", None)
        rec.update(ended=self.now(), fill=True, state_pull_fails=0)
        want_final(rec, st["settings"])
        for field in ("drive_state_fails", "drive_state_changed"):
            rec.pop(field, None)
        if rec.get("drive_wait"):  # (its last files get their own hour, and a try at once)
            rec["drive_wait"].update(since=self.now(), next=0)
        kind = {"done": "run_done", "error": "run_failed"}.get(state, "run_ended")
        self.event(st, kind, instance=rec["instance"], job=rec["job"], run=rec["key"], group=rec.get("group"),
                   step=line.get("step", rec.get("step")), total=line.get("total", rec.get("total")),
                   best=line.get("best", rec.get("best")), avg_loss=line.get("avg_loss", rec.get("avg_loss")),
                   error=line.get("error"))

    # ---------------------------------------------------------------- watches

    def add_watch(self, metric: str, op: str, value: float, job: str = "", instance=None, repeat: bool = False,
                  note: str = "", by: str = "") -> dict:
        """Raise an event when a number goes above or below a value. It fires once per run (per instance for the
        machine's numbers) the moment the number is on that side; with repeat it fires again every time the number
        comes back to that side after leaving it."""
        if metric not in METRICS:
            raise Refused(f"No metric {metric!r}. There are: {', '.join(METRICS)}")
        if op not in ("above", "below"):
            raise Refused("A watch is 'above' or 'below' a value.")
        watch = {"id": uuid.uuid4().hex[:8], "metric": metric, "op": op, "value": float(value), "job": job or None,
                 "instance": self.ids.parse(instance) if instance else None, "repeat": bool(repeat),
                 "note": note or None, "by": by or None, "created": self.now(), "fired": 0, "seen": {}}
        with self.edit() as st:
            st["watches"].append(watch)
        return watch

    def remove_watch(self, watch_id: str) -> int:
        with self.edit() as st:
            keep = [w for w in st["watches"] if watch_id != "all" and w["id"] != watch_id]
            removed = len(st["watches"]) - len(keep)
            st["watches"] = keep
        if not removed and watch_id != "all":
            raise Refused(f"No watch {watch_id!r} (see watch list).")
        return removed

    def check_watches(self, st: dict, inst: dict, job: str | None, metrics: dict, run: str | None = None) -> list[dict]:
        fired = []
        iid = self.ids.parse(inst["id"])
        for watch in st["watches"]:
            if watch.get("instance") and watch["instance"] != iid:
                continue
            of_run = watch["metric"] not in MACHINE_METRICS
            if watch.get("job") and not (job and fnmatch.fnmatch(job, watch["job"])):
                continue
            actual = metrics.get(watch["metric"])
            if actual is None:
                continue
            scope = f"{iid}/{run or job or ''}" if of_run else str(iid)
            hit = actual > watch["value"] if watch["op"] == "above" else actual < watch["value"]
            seen = watch.setdefault("seen", {})
            was = seen.get(scope)
            if hit and not was:
                watch["fired"] = watch.get("fired", 0) + 1
                watch["last_fired"] = self.now()
                fired.append(self.event(st, "watch", watch=watch["id"], metric=watch["metric"], op=watch["op"],
                                        value=watch["value"], actual=actual, instance=iid, job=job if of_run else None,
                                        step=metrics.get("step") if of_run else None, note=watch.get("note")))
            if hit:
                seen[scope] = True
            elif watch.get("repeat"):
                seen[scope] = False
            if len(seen) > 200:  # old runs' entries
                for old in list(seen)[:-100]:
                    seen.pop(old)
        return fired

    # ---------------------------------------------------------------- the queue

    def continue_run(self, key, instance=None, local_state=None) -> list[dict]:
        rec = self.find_run(key)
        key = rec["key"]
        if rec.get("state") == "running":
            raise Refused("The run is still running.")
        if rec.get("state") == "done":
            raise Refused("The run finished; start a new one instead.")
        config = rec.get("config") or {}
        if config.get("race") or config.get("finetune"):
            raise Refused("Races and full fine-tunes cannot be continued.")
        if not config:
            raise Refused("The run has no recorded settings.")
        st = self.read()
        if (any(e.get("continued_from") == key for e in st["queue"]["waiting"] + st["queue"]["active"]) or
                any(p.get("continued_from") == key for i in st["instances"].values()
                    for p in (i.get("pending") or {}).values()) or
                any(r.get("continued_from") == key for r in self.runs())):
            raise Refused("A continue for this run is already queued or started.")
        if (instance is None) != (local_state is None):
            raise Refused("Specify both --instance and --from-local, or neither.")
        iid = str(instance if instance is not None else rec.get("instance") or "")
        inst = self.instance(iid)
        if inst.get("gone") or inst.get("status") != "running":
            raise Refused(f"Instance {iid} is not running and reachable.")
        if past_limit(self.snapshots().get(iid)):
            raise Refused(PAST_LIMIT.format(iid))
        target = self.remote_for(inst)
        try:
            if local_state is None:
                listing = target.agent_json("files", rec["job"], "--what", "states")
                files = listing.get("files") or []
                if not files:
                    raise Refused("no complete training state on the instance")
                if remote.listing_problem(files, under=rec["job"]):
                    raise Refused("Invalid training state listing.")
                paths = [f["path"].replace("\\", "/").split("/") for f in files]
                names = {p[-1] for p in paths}  # (adapter_native.safetensors: a DeLoRA / PSOFT / HRA state's own
                #                                  tensors, optional)
                if (len(paths) != len(names) or any(len(p) != 3 for p in paths) or
                        len({p[1] for p in paths}) != 1 or not re.fullmatch(r"state_\d+", paths[0][1]) or
                        names not in ({"train_state.pt", "lora.safetensors"},
                                      {"train_state.pt", "lora.safetensors", "adapter_native.safetensors"})):
                    raise Refused("Invalid training state listing.")
                state = str(listing["base"]).rstrip("/") + "/" + "/".join(paths[0][:2])
            else:
                folder = Path(local_state).resolve()
                lock = folder.parent / f".{folder.name}.lock"
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                try:
                    marker = self._read_json(folder / "pulled.json", {}) or {}
                    listed = any(Path(x.get("path", "")).resolve() == folder for x in rec.get("states_pulled") or [])
                    if marker.get("run") != key and not listed:
                        raise Refused("The local state does not belong to this run.")
                    if not re.fullmatch(r"state_\d+", folder.name) or any(
                            not (folder / n).is_file() for n in ("train_state.pt", "lora.safetensors")):
                        raise Refused("The local folder is not a complete training state.")
                    jobs = target.agent_json("jobs", "--all")
                    if any(j.get("job", "").casefold() == rec["job"].casefold() for j in jobs):
                        raise Refused("The target already has a job folder with that name.")
                    import rulz_files
                    state = f"models/sent/{uuid.uuid4().hex[:12]}/{folder.name}"
                    try:
                        with tempfile.TemporaryDirectory(prefix=".rulz-marker-", dir=folder) as tmp:
                            marker_file = Path(tmp) / "pulled.json"
                            marker_file.write_text(json.dumps(marker or {"v": 1, "run": key}), encoding="utf-8")
                            rulz_files.upload_file(target, marker_file, f"{state}/pulled.json")
                            # train_state.pt last: the agent counts a folder with it as a complete state, so a
                            # DeLoRA / PSOFT / HRA native file cut off mid-upload must not be followed by it
                            for name in ("lora.safetensors", "adapter_native.safetensors", "train_state.pt"):
                                if name == "adapter_native.safetensors" and not (folder / name).is_file():
                                    continue  # (only a DeLoRA, PSOFT or HRA state has it)
                                rulz_files.upload_file(target, folder / name, f"{state}/{name}")
                    except rulz_files.FilesError as e:
                        raise Refused(str(e)) from e
                finally:
                    lock.unlink(missing_ok=True)
        except (SystemExit, remote.Unreachable, OSError, ValueError) as e:
            raise Refused(str(e) or "The instance could not be reached.") from e
        # "keep": the record's paths go as they are, as the run read them (a stale drive path it never read must not
        # stop a continue), and nothing of this computer is uploaded for them; resume_state is the instance's own
        entries = self.plan(rec["job"], config, sets=[f"resume_state={state}"], instance=iid,
                            download=rec.get("download"), label=rec.get("label", ""), local="keep")
        entries[0].update(continued_from=key, continues=rec.get("continues", 0) + 1)
        if rec.get("download_to"):
            entries[0]["download_to"] = dict(rec["download_to"])
        if "auto_continue" in rec:
            entries[0]["auto_continue"] = rec["auto_continue"]
        self.enqueue(entries=entries)
        with self.edit() as st:
            self.event(st, "run_continued", instance=self.ids.parse(iid), job=rec["job"], run=key, **{"from": key})
        return entries

    # ---------------------------------------------------------------- model files of this computer

    def files_module(self):
        """The rulz_files module (its upload and hashing), imported at the first use."""
        if self._files is None:
            import rulz_files
            self._files = rulz_files
        return self._files

    def digest_home(self):
        """Where the hashes of local files are cached: next to this fleet's folder, as Send to vast.ai keeps them."""
        return self.home.parent if self._home_given else None

    def stage_files(self, config: dict, sets: list[str], local: str = "refuse",
                    take_known: bool = False) -> tuple[dict, list[str], list[dict], dict]:
        """(config, sets, files, owners) with every model or reference file named by its place on this computer made readable
        on an instance. The instance cannot read C:/Users/me/x.safetensors: a file that is that setting's standard
        download becomes "auto" (or "", as Send to vast.ai does; the instance downloads it itself), any other file or
        folder goes to models/sent/<sha256[:12]>/<name> (rulz_files.target_for, the place Send uses) and is listed in
        `files` ({"path", "dest", "kind", "size", "sha256"}) for dispatch to upload. Applied to the settings, each
        race row (in a race), and the KEY=VALUE changes (`sets`). Left as they are: relative paths (read on the
        instance), paths that are not on this computer's disk and have no drive (an instance's own), "auto", empty
        values, repo ids, and a value that already is a models/sent place. With take_known (only for a caller that
        shows uploads_of's list and queues on a yes) such a place is listed with "optional" when this computer knows
        the file it came from (sent_files: a past run, queued again for another instance, needs the file there). A path
        with a drive that is not on this computer is refused, a network path always (by its text). Settings of the
        run's pushed folders are already datasets/... A drive root or the home folder is never staged (folder_guard).
        local (Fleet.plan's) says what the config's own paths of this computer do: "upload" stages them as above;
        "refuse" (the settings come from a past run's record, which the instance wrote) answers each path by its text
        alone, never looking it up: one with a drive or a share is refused (a standard download still becoming
        "auto"), any other left as it is; "keep" leaves them as they are and looks nothing up, a models/sent place
        included (a continue takes no file of this computer along). The changes are the person's own, so they are
        staged in "upload" and "refuse"; under "keep" (a continue, whose resume_state the instance named) they are
        left as they are too. A key named again under the changes goes once, its last value (the agent's
        parse_overrides: the last one wins), and a reg_dir of this computer there is refused (a folder goes as a
        dataset folder to send). A text no path call can take (an embedded NUL) is refused.
        The changes go over the config on the instance (and the race rows over those), so a base setting a change
        replaces is not looked at, and a change of model_source decides which model files the run reads. owners:
        {dest: {"base" or the index of a race row}}, which settings name each file (a split race's parts): a base
        setting only race rows read is theirs (rulz_plan.base_reading). Writes nothing: the fleet's state learns where
        a file came from only once it is uploaded (push_files)."""
        if local not in LOCAL_MODES:
            raise Refused(f"Not a way to treat files of this computer: {local!r}")
        mod = self.files_module()
        failure = (OSError, ValueError, getattr(mod, "FilesError", OSError))
        found: dict[str, dict] = {}  # dest -> record
        targets: dict[str, dict] = {}  # local path -> rulz_files.target_for
        known: dict | None = None
        owners: dict[str, set] = {}
        lexical = local != "upload"  # the settings came from an instance: nothing they name is looked at here

        def target_of(path: str) -> dict:
            if path not in targets:
                targets[path] = mod.target_for(path, home=self.digest_home())
            return targets[path]

        def record(path: str, target: dict, optional: bool) -> None:
            rec = found.get(target["dest"])
            if rec is None:
                found[target["dest"]] = {"path": path, "dest": target["dest"], "kind": target["kind"],
                                         "size": target["size"], "sha256": target["sha256"],
                                         **({"optional": True} if optional else {})}
            elif not optional:
                rec.pop("optional", None)
                rec["path"] = path  # (a known sent place met first named another file of that content)

        def stage(value, key: str, readers: list, label: str, owner=frozenset({"base"}), mode="upload"):
            """stage_one for one value; an item of several paths (rulz_plan._JOINED, ";") path by path."""
            if key in rulz_plan._JOINED and isinstance(value, str) and ";" in value:
                pieces = value.split(";")
                new = [stage(p.strip(), key, readers, label, owner, mode) if p.strip() else p for p in pieces]
                return value if new == [p.strip() if p.strip() else p for p in pieces] else ";".join(new)
            try:
                new = stage_one(value, key, readers, label, mode)
            except ValueError as e:  # (an embedded NUL: a text no path call can take)
                raise Refused(f"{label}: {value!r} is not a path this computer can read ({e}).") from e
            if isinstance(new, str) and new in found:
                owners.setdefault(new, set()).update(owner)
            return new

        def standard(readers: list, key: str, path: Path):
            if rulz_plan._standard_of(readers, key, path, lexical):
                return "auto" if key in ("turbo_lora", "turbo_lora_2", "sample_lora", "guidance_lora",
                                         "training_adapter") else ""
            return None

        def stage_one(value, key: str, readers: list, label: str, mode: str):
            if not isinstance(value, str) or not value or value in ("auto", "none"):
                return value
            if drive_lora_refusal(value):  # (by its text, in every mode: no instance has a file of that name)
                raise Refused(f"{label}: {drive_lora_refusal(value)}")
            if mode == "keep":
                return value  # (nothing looked up or hashed: a continue takes no file of this computer along)
            if rulz_plan.REMOTE_RE.fullmatch(value):
                if not take_known:
                    return value
                nonlocal known
                if known is None:
                    known = self.read().get("sent_files") or {}
                source = known.get(value)  # (this computer's own record of what it sent, not the settings)
                try:
                    if (not isinstance(source, str) or not source or network_path(source)
                            or not Path(source).exists()):
                        return value
                    if Path(source).is_dir():
                        folder_guard(source, label)
                    target = target_of(source)
                except (Refused, *failure):
                    return value  # (the instance may have it all the same)
                if target["dest"] == value:
                    record(source, target, True)
                return value
            if network_path(value):  # by its text alone, in every mode that uploads (never looked up: SMB)
                raise refuse_network(label, value)
            path = Path(value)
            if mode == "refuse":
                # the instance wrote it: answered by its text alone and never looked up (a mapped network drive or
                # an automounted folder is another computer): a path with a drive is refused, any other is the
                # instance's own (/workspace/x.safetensors) and left as it is
                if PureWindowsPath(value).drive:
                    instead = standard(readers, key, path)
                    if instead is not None:
                        return instead
                    raise refuse_local(label, key, value)
                return value
            if rulz_plan._absolute(value) and path.exists():
                instead = standard(readers, key, path)
                if instead is not None:
                    return instead
                if path.is_dir():
                    folder_guard(value, label)
                try:
                    target = target_of(str(path.resolve()))
                except failure as e:
                    raise Refused(f"{label}: {value} cannot be read: {getattr(e, 'message', None) or e}") from e
                if not rulz_plan.remote_ok(target["dest"]):
                    raise Refused(f"{label}: {path.name} cannot be sent, its name is not one the instance accepts "
                                  f"({target['dest']}): rename the file.")
                record(str(path.resolve()), target, False)
                return target["dest"]
            if PureWindowsPath(value).drive:
                raise Refused(f"{label}: {value} is not on this computer, so the instance cannot read it.")
            return value

        def name_of(loc) -> str:
            return "".join(f"[{p}]" if isinstance(p, int) else (f".{p}" if i else str(p)) for i, p in enumerate(loc))

        config = copy.deepcopy(config)
        overrides, last = {}, {}  # every change, as the agent reads them (parse_overrides: the last one wins)
        for i, item in enumerate(sets):
            key, sep, text = item.partition("=")
            if sep and key:
                try:
                    overrides[key] = json.loads(text)
                except ValueError:
                    overrides[key] = text
                last[key] = i
        reading = rulz_plan.base_reading(config, overrides)
        for loc, key, value, effective in rulz_plan.local_files(config, overrides):
            readers, owner = ([effective], {loc[1]}) if loc[0] == "race_configs" else reading[key]
            new = stage(value, key, readers, name_of(loc), owner, local)
            if new != value:
                rulz_plan.set_at(config, loc, new)
        effective = {**config, **overrides}
        staged = rulz_plan._MODELS | rulz_plan._REFS
        out = []
        for i, item in enumerate(sets):
            key, sep, text = item.partition("=")
            if not sep or not key or key not in staged | {"reg_dir"}:
                out.append(item)
                continue
            if last[key] != i:
                continue  # (named again further on: only the last one counts on the instance, so only it goes)
            if key == "reg_dir":
                reg = overrides[key]
                if local != "keep" and isinstance(reg, str) and reg:
                    if network_path(reg):
                        raise refuse_network("reg_dir (Changes)", reg)
                    try:
                        here = bool(PureWindowsPath(reg).drive) or (rulz_plan._absolute(reg) and Path(reg).exists())
                    except ValueError as e:
                        raise Refused(f"reg_dir (Changes): {reg!r} is not a path this computer can read ({e}).") from e
                    if here:
                        raise Refused(f"reg_dir (Changes) names {reg}, a folder of this computer the instance cannot "
                                      "read: name it as the dataset folder to send first (--push with the command "
                                      "line).")
                out.append(item)
                continue
            try:
                value, was_json = json.loads(text), True
            except ValueError:
                value, was_json = text, False
            readers, owner = reading.get(key, ([effective], {"base"}))
            items = value if isinstance(value, list) else [value]
            mode = "keep" if local == "keep" else "upload"
            field = rulz_plan._ROWS.get(key)  # (merge_loras: rows whose "path" is the file; the rest of a row stays)

            def changed(v):
                if not field:
                    return stage(v, key, readers, f"{key} (Changes)", owner, mode)
                if not isinstance(v, dict) or not isinstance(v.get(field), str):
                    return v
                path = stage(v[field], key, readers, f"{key} (Changes)", owner, mode)
                return v if path == v[field] else {**v, field: path}
            new = [changed(v) for v in items]
            if new != items:
                value = new if isinstance(value, list) else new[0]
                item = f"{key}=" + (json.dumps(value) if was_json else value)
            out.append(item)
        return config, out, list(found.values()), owners

    def remember_sent(self, dest: str, path: str) -> None:
        """Note where a file now on an instance at dest (models/sent/...) came from on this computer, the newest kept:
        a past run naming that place, queued for another instance, takes the file along (stage_files)."""
        with self.edit() as st:
            sent = st["sent_files"]
            sent.pop(dest, None)
            sent[dest] = str(path)
            for old in list(sent)[:-SENT_FILES_KEPT]:
                sent.pop(old)

    def push_files(self, target, entry: dict) -> None:
        """Upload the local files a queued run names (entry["files"]) to the instance before it starts, unless the
        instance has them: rulz_files.upload_file / upload_tree ask it and resume. A file that is gone or no longer
        hashes to the place it was queued with (changed since) is refused, never uploaded under a stale digest; an
        "optional" one (known to this computer from an earlier run) is then simply skipped, the instance may have it.
        Each file uploaded (or found there already) is remembered in the state's sent_files (remember_sent), and only
        then. A drive root or the home folder is refused (folder_guard), and so is a network path (by its text, before
        anything looks at it: the queue's state is a file a hand can edit), an optional one too. The fresh look must
        give the very content queued (its full sha256 and its kind, not only the place).
        Raises remote.Unreachable (the connection dropped: tried again later) or Refused (this instance refuses)."""
        mod = self.files_module()
        home = self.digest_home()
        for rec in entry.get("files") or []:
            path, dest = rec.get("path"), rec.get("dest")
            if not isinstance(path, str) or not path or not isinstance(dest, str):
                raise Refused("The run's list of files to upload is not one this computer wrote: queue it again.")
            if network_path(path):
                raise refuse_network("A file to upload", path)
            try:
                if Path(path).is_dir():
                    folder_guard(path)
                now = mod.target_for(path, home=home)
            except (OSError, ValueError, mod.FilesError) as e:
                if rec.get("optional"):
                    continue
                if isinstance(e, mod.FilesError) and e.kind == "ssh":
                    raise remote.Unreachable(e.message) from e
                raise Refused(f"{Path(path).name} changed (or is gone) since the run was queued: queue it again. "
                              f"({getattr(e, 'message', None) or e})") from e
            if now["dest"] != dest or now["sha256"] != rec.get("sha256") or now["kind"] != rec.get("kind"):
                if rec.get("optional"):
                    continue
                raise Refused(f"{Path(path).name} changed (or is gone) since the run was queued: queue it again.")
            try:
                if now["kind"] == "folder":
                    mod.upload_tree(target, path, home=home, target=now)
                else:
                    mod.upload_file(target, path, dest, sha256=now["sha256"], home=home)
            except mod.FilesError as e:
                if e.kind == "ssh":
                    raise remote.Unreachable(e.message) from e
                raise Refused(f"{Path(path).name}: {e.message}") from e
            except OSError as e:
                raise Refused(f"{Path(path).name} cannot be read: {e}") from e
            self.remember_sent(dest, path)

    def plan(self, job: str, config: dict, sets=(), preset: str = "", instance=None, push=(), download=None,
             overwrite: bool = False, split: int = 0, label: str = "", entry_id: str = "",
             send: str = "", local: str = "refuse", take_known: bool = False) -> list[dict]:
        """The queue entries a run makes, nothing queued yet and nothing written: one, or with split one per part of a
        race (its configurations dealt over that many instances; the parts are kept together as a group).
        local: what the config's own paths of this computer (its file settings, race rows and reg_dir) do.
        "upload": staged to go up when the run starts (stage_files, with_reg_folder), for settings the person picked
        here (the Train tab, a config file) and only once they confirmed the list (uploads_of). "refuse" (the default):
        the settings come from a past run's record, which the instance wrote, so one naming a path with a drive or a
        share is refused, by its text: in "refuse" and "keep" no path the settings name is looked up on this computer
        (compared with the folders to send and the zip datasets by its text alone). "keep": left exactly as they are
        (a continue). The KEY=VALUE changes (`sets`) are the person's own and staged unless "keep". take_known: a
        models/sent place this computer sent a file to before goes as an optional upload (stage_files); only for a
        caller that shows uploads_of's list and queues on a yes, never with "keep". A run from Send to vast.ai (`send`)
        comes with its files sent and its paths rewritten already: none of this applies to it."""
        if local not in LOCAL_MODES:
            raise Refused(f"Not a way to treat files of this computer: {local!r}")
        if not job or Path(job).name != job:
            raise Refused(f"Not a job name: {job!r}")
        if not isinstance(config, dict) or not config:
            raise Refused("The run has no settings: give --config FILE or --from JOB.")
        config = with_device(config)
        modes = dict(download or {})
        bad = [f"{k}={v}" for k, v in modes.items() if k not in DOWNLOAD_KINDS or v not in DOWNLOAD_MODES]
        if bad:
            raise Refused(f"Not a download rule: {', '.join(bad)}")
        lexical = local != "upload"  # the settings came from an instance: compared by their text, never looked up
        hf_refusals, hf_names = ([], []) if send else hf_zip_check(config, push, lexical=lexical)
        if hf_refusals:  # (Send to vast.ai has the instance download the zip itself: its runs come here with none)
            raise Refused(" ".join(hf_refusals))
        missing = [str(p) for p in push if not Path(p).exists()]
        if missing:
            raise Refused(f"Not found here: {', '.join(missing)}")
        if entry_id and (split or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", entry_id)):
            raise Refused(f"Not an entry id for one run: {entry_id!r}")
        for p in push:
            if Path(p).is_dir():
                folder_guard(p)
        if send:  # (a run from Send to vast.ai comes with its files already sent and its paths rewritten)
            push = with_reg_folder(config, push)
            pointed, sets, files, owners = point_at_pushed(config, push), list(sets), [], {}
        else:
            reg = config.get("reg_dir")
            if local != "keep" and network_path(reg):
                raise refuse_network("reg_dir", reg)
            try:
                push = with_reg_folder(config, push) if local == "upload" else list(push)
                pointed = point_at_pushed(config, push, lexical=lexical)
                reg = pointed.get("reg_dir")
                if local == "refuse" and isinstance(reg, str) and reg and PureWindowsPath(reg).drive:
                    # (by its text alone: a drive may be a mapped share; a path without one is the instance's own)
                    raise Refused(f"reg_dir names {reg} on this computer. "
                                  + PAST_RUN_NOTE.format(what="folders", verb="are")
                                  + ": pick the folder on the Train tab and queue from there, or name it as the dataset "
                                  "folder to send first (--push with the command line).")
                pointed, sets, files, owners = self.stage_files(pointed, list(sets), local,
                                                                take_known and local != "keep")
            except ValueError as e:  # (a text no path call can take, an embedded NUL: never an uncaught error)
                raise Refused(f"A path in the settings cannot be read: {e}") from e
        base = {"config": pointed, "set": sets, "preset": preset or "", "push": [str(Path(p)) for p in push],
                "instance": self.ids.parse(instance) if instance else None, "download": modes,
                "overwrite": bool(overwrite),
                "label": label or "", "added": self.now(), **({"send": send} if send else {}),
                **({"hf_zip": hf_names} if hf_names else {}), **({"files": files} if files else {})}
        if split:
            hands = race_parts(config, split)
            plans = [(f"{job}_{hand[0]}" if len(hand) == 1 else f"{job}_part{i + 1}", hand)
                     for i, hand in enumerate(hands)]
        else:
            plans = [(job, [])]
        def own(rows):
            """The files a part needs: those of the base settings and changes, and of the rows it has (named as
            race_parts names them)."""
            if not split or not files:
                return files
            names = [str(row.get("name") or f"c{i + 1}") for i, row in enumerate(config.get("race_configs") or [])]
            mine = {"base"} | {names.index(n) for n in rows if n in names}
            return [f for f in files if owners.get(f["dest"], {"base"}) & mine]

        # a split's own id (release 4e): the group is the job name and can be used again by a later split, so its
        # parts are joined on this id, kept on every part's entry, Fleet record and imported history record, with the
        # names of all its parts (the ones never downloaded are listed as missing)
        split_tag = {"id": f"{job}-{uuid.uuid4().hex[:12]}", "parts": [name for name, _ in plans]} if split else None
        return [dict(base, id=entry_id or uuid.uuid4().hex[:10], job=name, race_rows=rows,
                     group=job if split else None, **({"split": dict(split_tag)} if split_tag else {}),
                     **({"files": own(rows)} if files else {}))
                for name, rows in plans]

    def enqueue(self, job: str = "", config: dict | None = None, entries: list[dict] | None = None, **options):
        """Queue a run for the first instance that falls idle (or for one instance): plan()'s arguments, or the
        entries it made."""
        entries = entries if entries is not None else self.plan(job, config or {}, **options)
        snaps = self.snapshots() if any(e.get("instance") for e in entries) else {}
        for e in entries:
            if e.get("instance") and past_limit(snaps.get(str(e["instance"]))):
                raise Refused(PAST_LIMIT.format(e["instance"]))
        with self.edit() as st:
            taken = {e["job"] for e in st["queue"]["waiting"] + st["queue"]["active"]}
            clash = [e["job"] for e in entries if e["job"] in taken]
            if clash:
                raise Refused(f"Already queued: {', '.join(clash)}")
            ids = {e["id"] for e in st["queue"]["waiting"] + st["queue"]["active"]}
            if any(e["id"] in ids for e in entries):
                raise Refused(f"Already queued: entry {', '.join(e['id'] for e in entries if e['id'] in ids)}")
            st["queue"]["waiting"] += entries
        return entries

    def queue_edit(self, action: str, entry_id: str = "", delta: int = 0) -> dict:
        with self.edit() as st:
            q = st["queue"]
            ids = [e["id"] for e in q["waiting"]]
            if action in ("pause", "resume"):
                q["paused"] = action == "pause"
            elif action == "clear":
                q["waiting"] = []
            elif action in ("remove", "move"):
                if entry_id not in ids:
                    raise Refused(f"No waiting run with id {entry_id!r}.")
                entry = q["waiting"].pop(ids.index(entry_id))
                if action == "move":
                    q["waiting"].insert(max(0, min(len(ids) - 1, ids.index(entry_id) + delta)), entry)
        return self.queue_view()

    def queue_view(self, st: dict | None = None) -> dict:
        q = (st or self.read())["queue"]

        def line(e):
            cfg = e.get("config") or {}
            return {k: v for k, v in {
                "id": e["id"], "job": e["job"], "instance": e.get("instance"), "group": e.get("group"),
                "race_rows": e.get("race_rows") or None, "steps": cfg.get("steps"), "preset": cfg.get("preset"),
                "set": e.get("set") or None, "push": e.get("push") or None, "label": e.get("label") or None,
                "refused_by": e.get("refused_by") or None, "sent_to": e.get("sent_to"),
                "uncertain_on": e.get("uncertain"), "send": e.get("send")}.items() if v is not None}

        return {"paused": q["paused"], "waiting": [line(e) for e in q["waiting"]],
                "starting": [line(e) for e in q["active"]], "recent": q["recent"][:8]}

    def idle(self, inst: dict, snap: dict | None) -> bool:
        """Free for the next queued run: reachable, its WebUI up (it starts the runs), nothing running or waiting
        there, no LoRA test on (it holds the GPU: the instance would refuse the run), and no dispatch of ours on its
        way."""
        if not inst.get("enabled", True) or inst.get("gone") or inst.get("accept") is False:
            return False
        if self._rebooting(inst) or self._updating(inst, snap):
            return False
        if not snap or not snap.get("ok") or not snap.get("webui_running") or snap.get("job_running"):
            return False
        if (snap.get("queue") or {}).get("waiting") or snap.get("tests_running") or past_limit(snap):
            return False
        sending = inst.get("dispatching")
        if sending and self.now() - sending.get("since", 0) < DISPATCH_STALE:
            return False
        return snap.get("polled", 0) > inst.get("settled", 0)

    @staticmethod
    def _may_take(st: dict, entry: dict, iid: str) -> bool:
        """A run whose start on another instance went unanswered stays that instance's while it may be there, unless
        that instance is gone or switched off (the run then goes to the next free one)."""
        held = entry.get("uncertain")
        if held in (None, iid):
            return True
        other = st["instances"].get(held)
        return other is None or other.get("gone") or not other.get("enabled", True)

    def settle_uncertain(self, st: dict, snaps: dict[str, dict]) -> None:
        """Runs whose start went unanswered (entry "uncertain"), found on their instance by this look: settled as
        sent, never started again. Before observe(), which makes a run's record from the instance's "pending" (the
        entry's download rule, label and group) the first time it sees the run going; the instance may be busy with
        that very run, so this cannot wait for a dispatch."""
        q, now = st["queue"], self.now()
        for entry in list(q["waiting"]):
            held = entry.get("uncertain")
            snap = snaps.get(held) if held else None
            try:
                state = self.found_there(snap, entry["job"], entry.get("uncertain_at"), snap.get("polled")) \
                    if snap and snap.get("ok") else ""
            except (AttributeError, TypeError, ValueError, OverflowError):  # a look this computer cannot read: asked
                # again later (OverflowError: a JSON number too large for a float, its "now")
                state = ""
            if not state:
                continue
            q["waiting"].remove(entry)
            entry.pop("uncertain", None)
            entry.pop("uncertain_at", None)
            live = st["instances"].get(held)
            if live is not None:  # observe() makes the run's record from it in this tick, an ended one's too
                live.setdefault("pending", {})[entry["job"]] = {
                    k: v for k, v in (("entry", entry["id"]), ("group", entry.get("group")),
                                      ("split", entry.get("split")),
                                      ("download", entry.get("download")), ("label", entry.get("label")),
                                      ("download_to", entry.get("download_to")),
                                      ("send", entry.get("send")), ("continued_from", entry.get("continued_from")),
                                      ("continues", entry.get("continues")),
                                      ("auto_continue", entry.get("auto_continue"))) if v or k == "auto_continue" and v is not None}
            note = "the connection dropped after it was sent"
            q["recent"] = ([{"id": entry["id"], "job": entry["job"], "instance": self.ids.parse(held),
                             "group": entry.get("group"),
                             "time": now, "state": state, "note": note}] + q["recent"])[:RECENT_KEPT]
            self.event(st, "dispatched", instance=self.ids.parse(held), job=entry["job"], entry=entry["id"],
                       group=entry.get("group"), state=state, note=note)

    def schedule(self, st: dict, snaps: dict[str, dict]) -> None:
        """After a look: hand each idle instance the first run it may take, and ask for the files that are due."""
        q, now = st["queue"], self.now()
        if not q["paused"]:
            for iid in sorted(st["instances"], key=self.ids.sort):
                inst = st["instances"][iid]
                if not self.idle(inst, snaps.get(iid)):
                    continue
                # a reserved instance (rulz_send.py is setting a run up on it) takes only that send's entry
                entry = next((e for e in q["waiting"] if e.get("instance") in (None, self.ids.parse(iid))
                              and inst.get("reserved") in (None, e.get("send"))
                              and iid not in (e.get("refused_by") or []) and self._may_take(st, e, iid)), None)
                if entry is None:
                    continue
                q["waiting"].remove(entry)
                entry["sent_to"] = self.ids.parse(iid)
                q["active"].append(entry)
                inst["dispatching"] = {"entry": entry["id"], "job": entry["job"], "since": now}
                self.submit(iid, "dispatch", ("dispatch", entry["id"]),
                            lambda inst=dict(inst), entry=copy.deepcopy(entry), snap=snaps[iid]:
                            self.dispatch(inst, entry, snap))
        settings = st["settings"]
        moving = storage.journal_live(settings.get("move"), "downloads")
        for iid, snap in snaps.items():
            inst = st["instances"].get(iid) or {}
            if not snap.get("ok"):
                continue
            recs = self.runs(instance=iid)
            fills = 0
            for rec in sorted(recs, key=lambda r: (r.get("state") != "running", not r.get("final_pull"))):
                key = rec["key"]
                if rec.get("fill") and fills < FILLS_PER_TICK:
                    fills += 1
                    self.submit(iid, "io", ("fill", key), lambda inst=dict(inst), key=key: self.fill(inst, key))
                modes = {**settings["download"], **(rec.get("download") or {})}
                mode = self.states_mode(rec, settings)
                ended = rec.get("state") != "running" and rec.get("ended") and not snap.get("job_running")
                if ended and rec.get("seen_ended_at") is None:
                    self.update_run(key, lambda r: r.setdefault("seen_ended_at", self.now()))
                    rec["seen_ended_at"] = now
                state_final = ended and now - rec["seen_ended_at"] >= 15
                to = destinations(rec, settings)
                if rec.get("drive_final") or set(to.values()) != {"pc"}:
                    self._schedule_drive(iid, inst, rec, settings, state_final)
                if to["states"] != "drive" and not moving and not rec.get("imported") and mode != "off" and not rec.get("state_pull_unsupported"):
                    if state_final and self.state_parts(rec, settings)[0] \
                            and rec.get("state_pull_fails", 0) < PULL_RETRIES:
                        self.submit(iid, "io", ("pull_states", key),
                                    lambda inst=dict(inst), key=key: self.pull_states(inst, key, final=True))
                    elif rec.get("state") == "running" and mode == "during" and \
                            now - rec.get("states_pulled_at", 0) >= settings.get("states_every", 1800):
                        self.submit(iid, "io", ("pull_states", key),
                                    lambda inst=dict(inst), key=key: self.pull_states(inst, key))
                if rec.get("final_pull"):
                    kinds = pc_kinds(rec, settings)
                    if not kinds or rec.get("pull_fails", 0) >= PULL_RETRIES:
                        self.update_run(key, lambda r: r.update(final_pull=False))
                        continue
                    if moving:  # the downloads folder is being moved: new downloads wait
                        continue
                    self.submit(iid, "io", ("pull", key),
                                lambda inst=dict(inst), key=key, kinds=kinds: self.pull(inst, key, kinds, final=True))
                elif rec.get("state") == "running" and not moving \
                        and now - rec.get("pulled_at", 0) >= settings["download_every"]:
                    kinds = [k for k in DOWNLOAD_KINDS if k != "states" and modes.get(k) == "during"
                             and to.get(k) != "drive"]
                    if kinds:
                        self.submit(iid, "io", ("pull", key),
                                    lambda inst=dict(inst), key=key, kinds=kinds: self.pull(inst, key, kinds))

    def _schedule_drive(self, iid: str, inst: dict, rec: dict, settings: dict, state_final: bool) -> None:
        """The Google Drive part of a run, in a lane of its own: a long upload holds up no pull."""
        key, now, kinds = rec["key"], self.now(), drive_kinds(rec, settings)
        if rec.get("final_pull") and kinds and "drive_final" not in rec and "drive_done" not in rec:
            # closed by a program of a version that knows nothing of Google Drive, or before Drive was chosen
            rec = self.update_run(key, lambda r: want_final(r, settings)) or rec
        if rec.get("drive_final") and (not kinds or rec.get("drive_fails", 0) >= PULL_RETRIES):
            rec = self.update_run(key, lambda r: r.update(drive_final=False)) or rec
        if now < ((rec.get("drive_wait") or {}).get("next") or 0):
            return  # Google could not take it: the next try is later

        def push(mark, kinds, final):
            self.submit(iid, "drive", (mark, key), lambda inst=dict(inst): self.drive_push(inst, key, kinds, final))

        running, mode = rec.get("state") == "running", self.states_mode(rec, settings)
        if state_final and self.state_parts(rec, settings)[1] and rec.get("drive_state_fails", 0) < PULL_RETRIES:
            push("drive_states", ["states"], True)
        elif running and mode == "during" and destinations(rec, settings)["states"] != "pc" \
                and now - rec.get("drive_states_at", 0) >= settings.get("states_every", 1800):
            push("drive_states", ["states"], False)
        if rec.get("drive_final"):
            push("drive", kinds, True)
        elif running and now - rec.get("drive_pushed_at", 0) >= settings["download_every"]:
            modes = {**settings["download"], **(rec.get("download") or {})}
            kinds = [k for k in kinds if modes.get(k) == "during"]
            if kinds:
                push("drive", kinds, False)

    def submit(self, iid: str, lane: str, mark: tuple, func) -> bool:
        """Hand a job to one of an instance's lanes, unless the same job is already there."""
        with self.guard:
            if mark in self.busy:
                return False
            self.busy.add(mark)
            worker = self.lanes.get((iid, lane))
            if worker is None:
                worker = self.lanes[(iid, lane)] = Lane(f"fleet-{iid}-{lane}")

        def job():
            try:
                func()
            finally:
                with self.guard:
                    self.busy.discard(mark)

        worker.jobs.put(job)
        return True

    def drain(self, lane: str | None = None) -> None:
        """Wait for the lanes' jobs (all of them, or the dispatches only)."""
        with self.guard:
            workers = [w for (_, name), w in self.lanes.items() if lane in (None, name)]
        for worker in workers:
            worker.jobs.join()

    def start_args(self, entry: dict, dry_run: bool = False) -> list[str]:
        args = ["start", "--job", entry["job"]]
        if entry.get("preset"):
            args += ["--preset", entry["preset"]]
        for item in entry.get("set") or []:
            args += ["--set", item]
        args += unit_overrides(entry.get("config"))
        if painted_push(entry):  # (the dataset may not be there yet: the instance is told before it could look)
            args.append("--ignored-areas")
        if entry.get("race_rows"):
            args += ["--race-rows", ",".join(entry["race_rows"])]
        if entry.get("overwrite"):
            args.append("--overwrite")
        return args + (["--dry-run"] if dry_run else ["--resume-queue"])

    def push_datasets(self, target, entry: dict, snap: dict) -> dict:
        """Send the run's datasets the instance lacks, and return its config pointed at them. Each goes as
        datasets/<name> with the digest of what was sent (remote.dataset_digest) beside it. A folder of that name on
        the instance that was sent from something else (a folder changed here since, or another folder of the same
        name) is left alone, as a run there may be reading it: this one goes beside it as <name>_<digest> and the
        config sent with the run reads that. A folder that has no digest (put there by hand, or sent by an older
        fleet) is taken as it is, and so is one whose local folder is gone. Each folder is checked again first (the
        queue's state is a file a hand can edit): a network path is refused by its text, before anything looks at it,
        and a drive root or the home folder is refused (folder_guard)."""
        config = entry["config"]
        have = set(snap.get("datasets") or [])
        marks = snap.get("dataset_marks")  # None: a look from before marks were kept
        for path in entry.get("push") or []:
            if not isinstance(path, str) or not path:
                raise Refused("The run's list of folders to send is not one this computer wrote: queue it again.")
            if network_path(path):
                raise refuse_network("A folder to send", path)
            folder_guard(path)
            local, name = Path(path), Path(path).name
            if name in have and (marks is None or not local.exists() or not marks.get(name)):
                continue
            digest = remote.dataset_digest(local)
            if name in have and marks.get(name) == digest:
                continue
            if name in have:
                versioned = f"{name}_{digest[:8]}"
                config = repoint_dataset(config, name, versioned)
                name = versioned
                if name in have and marks.get(name) == digest:
                    continue
            self.send(target, [(local, name)], "datasets", hidden=False, staged=True, marks={name: digest})
        return config

    @staticmethod
    def found_there(snap: dict, job: str, since: float | None = None, local_now: float | None = None) -> str:
        """Whether an instance's look shows the run: "queued", "running", or (since: when its start was sent, by this
        computer's clock) started from that instance's queue since then, a run that already ended ("done"); "" when it
        does not. local_now: this computer's time when the look was asked for, to turn `since` into the instance's
        clock (its "now"). A job folder's time is no sign: an earlier run of the same name writes it too."""
        queue = snap.get("queue") or {}
        if job in [w.get("job") for w in (queue.get("waiting") or [])]:
            return "queued"
        if snap.get("job_running") and (snap.get("job") or {}).get("job") == job:
            return "running"
        if since is not None:
            if snap.get("now") and local_now:
                since += float(snap["now"]) - float(local_now)
            for line in queue.get("recent") or []:
                if line.get("job") == job and (line.get("started") or 0) >= since - 30:
                    return "done"
        return ""

    def landed(self, target, job: str, since: float | None = None) -> str | None:
        """Whether a run whose start lost its connection got there anyway (found_there: "queued", "running", or ended
        since), so that it is not sent a second time, there or to another instance; "" when the instance says it did
        not, None when the instance still can't be asked (it may be there: the run stays this instance's until it
        can)."""
        asked = self.now()
        try:
            snap = target.agent_json("snapshot")
        except (SystemExit, remote.Unreachable, ValueError, OSError, subprocess.SubprocessError):
            return None
        try:
            return self.found_there(snap, job, since, asked)
        except (AttributeError, TypeError, ValueError, OverflowError):  # a look this computer cannot read: it may
            # be there (OverflowError: a JSON number too large for a float, its "now")
            return None

    def dispatch(self, inst: dict, entry: dict, snap: dict) -> None:
        """Send a queued run to an instance: its dataset first when it is not there, then the run into that
        instance's own queue. A refusal sends the run on to the next instance; refused by all, it is set aside.
        The start is not sent twice when the connection drops: the run may be there already, in which case asking
        again is refused (the job name is taken) and the run would go on to a second instance."""
        iid = str(inst["id"])
        outcome, message, reply = "refused", "", {}
        started = self.now()
        try:
            target = self.remote_for(inst)
            # a start of this run here whose answer was lost: ask first whether it got there, never start it twice
            known = self.landed(target, entry["job"], entry.get("uncertain_at")) \
                if entry.get("uncertain") == iid else ""
            if known is None:
                raise remote.Unreachable("still out of reach to ask whether the run got there")
            if known:
                done, reply = None, {"state": known}
                outcome, message = "sent", "the connection dropped after it was sent"
            else:
                try:
                    painted = painted_push(entry) if snap.get("ignore_masks") is False else []
                    if painted:  # before anything goes up
                        raise Refused(ignoremask.refusal(painted))
                    self.push_files(target, entry)
                    config = self.push_datasets(target, entry, snap)
                except (remote.Unreachable, Refused, SystemExit, OSError, subprocess.SubprocessError):
                    raise
                except Exception as e:  # noqa: BLE001 - an instance's answer the upload could not use, or a slip here:
                    # the run is refused here (and goes on to the next instance), never left in "active"; nothing has
                    # been started yet, so this can't start it twice
                    raise Refused(f"The run's files could not be sent: {type(e).__name__}: {str(e)[:300]}") from e
                done = target.agent(*self.start_args(entry), config=config_bytes(config), retry=False)
                try:
                    reply = json.loads(done.stdout or b"{}")
                except ValueError:
                    reply = {}
                if not isinstance(reply, dict):  # (the instance may answer anything: a list is no state)
                    reply = {}
                message = (done.stderr or b"").decode("utf-8", "replace").strip()[-400:] \
                    or str(reply.get("message") or "")
            if done is None:
                pass
            elif done.returncode == remote.SSH_FAILED:
                state = self.landed(target, entry["job"], started)
                if state:
                    outcome, reply, message = "sent", {"state": state}, "the connection dropped after it was sent"
                else:  # None: it may be there, so only this instance takes it again (asking first)
                    outcome = "unreachable" if state == "" else "uncertain"
            elif done.returncode == 0 and reply.get("state") in ("running", "queued"):
                outcome = "sent"
            elif reply.get("state") == "queued":  # queued there, but that WebUI is not running to start it
                outcome, message = "sent", reply.get("note") or message
        except remote.Unreachable as e:
            outcome, message = ("uncertain" if entry.get("uncertain") == iid else "unreachable"), str(e)
        except (Refused, SystemExit, OSError, subprocess.SubprocessError) as e:
            outcome, message = "refused", str(e)
        with self.edit() as st:
            q = st["queue"]
            q["active"] = [e for e in q["active"] if e["id"] != entry["id"]]
            live = st["instances"].get(iid)
            if live is not None:
                live.pop("dispatching", None)
                live["settled"] = self.now()
            done_line = {"id": entry["id"], "job": entry["job"], "instance": self.ids.parse(iid),
                         "group": entry.get("group"), "time": self.now()}
            if outcome == "sent":
                if live is not None:
                    live.setdefault("pending", {})[entry["job"]] = {
                        k: v for k, v in (("entry", entry["id"]), ("group", entry.get("group")),
                                          ("split", entry.get("split")),
                                          ("download", entry.get("download")), ("label", entry.get("label")),
                                          ("download_to", entry.get("download_to")),
                                          ("send", entry.get("send")), ("continued_from", entry.get("continued_from")),
                                          ("continues", entry.get("continues")),
                                          ("auto_continue", entry.get("auto_continue"))) if v or k == "auto_continue" and v is not None}
                q["recent"] = ([dict(done_line, state=reply.get("state"), note=message or None)]
                               + q["recent"])[:RECENT_KEPT]
                self.event(st, "dispatched", instance=self.ids.parse(iid), job=entry["job"], entry=entry["id"],
                           group=entry.get("group"), state=reply.get("state"), note=message or None)
                if not q["waiting"] and not q["active"]:
                    self.event(st, "queue_empty")
                return
            entry.pop("sent_to", None)
            if outcome == "uncertain":
                entry.setdefault("uncertain_at", started)
                entry["uncertain"] = iid
            else:
                entry.pop("uncertain", None)
                entry.pop("uncertain_at", None)
            if outcome == "refused":
                entry["refused_by"] = sorted(set(entry.get("refused_by") or []) | {iid})
                entry["refusal"] = message
                others = [i for i, other in st["instances"].items() if other.get("enabled", True)
                          and not other.get("gone") and i not in entry["refused_by"]]
                if entry.get("instance") or not others:
                    q["recent"] = ([dict(done_line, error=message or "refused")] + q["recent"])[:RECENT_KEPT]
                    self.event(st, "dispatch_failed", instance=self.ids.parse(iid), job=entry["job"], entry=entry["id"],
                               group=entry.get("group"), error=message or "refused")
                    return
            q["waiting"].insert(0, entry)  # out of reach, or another instance may take it

    def recover(self) -> None:
        """Runs that were being sent when the last looker died go back to the head of the queue."""
        with self.edit() as st:
            q = st["queue"]
            for entry in reversed(q["active"]):
                sent_to = entry.pop("sent_to", None)
                if sent_to is not None:  # it may have got there before the looker died: asked there first
                    entry["uncertain"] = str(sent_to)
                    entry.setdefault("uncertain_at", entry.get("added") or self.now())
                q["waiting"].insert(0, entry)
            q["active"] = []
            for inst in st["instances"].values():
                inst.pop("dispatching", None)

    # ---------------------------------------------------------------- an instance's lanes

    def fill(self, inst: dict, key: str) -> None:
        """Fetch a run's settings, probes and loss for its record."""
        rec = self.load_run(key)
        if rec is None:
            return
        try:
            sent = self.remote_for(inst).agent_json("record", rec["job"])
            data = plain(sent)
            if isinstance(sent, dict) and "config" in sent:
                data["config"] = sent["config"]  # as it is: a setting may well be infinite (hull_clip)
        except (SystemExit, remote.Unreachable, ValueError, OSError, subprocess.SubprocessError):
            data = None

        def change(r):
            r["fill"] = False
            if not isinstance(data, dict) or not data or (data.get("run_id") or r.get("run_id")) != r.get("run_id"):
                return  # that job folder holds another run by now
            status = tidy_run(data["status"]) if isinstance(data.get("status"), dict) else {}
            r["config"] = tidy_run(data).get("config") or r.get("config") or {}
            r["losses"], r["probes"] = run_series(data)
            for field in ("clock", "clock_racers", "clock_of"):
                if field in data:
                    r[field] = data[field]
            for field in ("step", "total", "loss", "avg_loss", "elapsed", "error", "lr", "last_probe", "saved_count",
                          "samples_count", "probes_count", "likeness", "stage"):
                if status.get(field) is not None:
                    r[field] = status[field]
            likeness = tidy_run(status["likeness"]) if isinstance(status.get("likeness"), dict) else {}
            for field in ("best", "best_step"):
                if likeness.get(field) is not None:
                    r[field] = likeness[field]

        self.update_run(key, change)

    def downloads(self, keep: float = 15.0) -> list[dict]:
        """Recent downloads, including copies that stopped answering. to: "pc", or "drive" for an upload to Google
        Drive, whose `run` is <run>#drive (an older program keeps the two apart by it) and whose `of` is the run."""
        with self.downloads_lock:
            return self._downloads(keep)

    def _downloads(self, keep: float, raw: bool = False) -> list[dict]:
        data = self._read_json(self.downloads_file, {})
        if not isinstance(data, dict):
            return []
        now, found = self.now(), []
        for entry in data.values():
            if not isinstance(entry, dict) or not isinstance(entry.get("updated"), (int, float)):
                continue
            entry = dict(entry)
            age = now - entry["updated"]
            if entry.get("state") == "going" and age > STALE_DOWNLOAD:
                if age > STALE_DOWNLOAD + keep:  # it shows as failed for `keep` s after it went stale, then goes
                    continue
                if not raw:  # (raw: as written, for the writer, so the entry keeps ageing from its last update)
                    entry.update(state="failed", error="stopped answering")
            elif entry.get("state") in ("done", "failed") and age > keep:
                continue
            if not raw:
                entry.setdefault("to", "pc")
            found.append(entry)
        return sorted(found, key=lambda entry: entry["updated"], reverse=True)

    def _download_store(self, entry: dict) -> None:
        """Write an entry into downloads.json (the downloads lock is held)."""
        entries = {item["run"]: item for item in self._downloads(15.0, raw=True) if item.get("run")}
        entries[entry["run"]] = dict(entry)
        self._write_json(self.downloads_file, entries)

    def _download_write(self, entry: dict) -> None:
        with self.downloads_lock:
            self._download_store(entry)

    def _download_begin(self, entry: dict, *, exclusive_run: bool = False) -> bool:
        """Publish a download's first "going" entry unless a live process is moving the downloads folder; the check
        and the write are one step under the downloads lock."""
        with self.downloads_lock:
            if self._moving(fresh=True):
                return False
            if exclusive_run and any(e.get("run") == entry["run"] and e.get("state") == "going"
                                     for e in self._downloads(15.0, raw=True)):
                return False
            self._download_store(entry)
        return True

    def states_mode(self, rec: dict, settings: dict) -> str:
        """Explicit run and fleet rules take precedence over the rental default."""
        if (rec.get("config") or {}).get("race") or (rec.get("config") or {}).get("finetune"):
            return "off"
        for rules in (rec.get("download") or {}, settings.get("download") or {}):
            if "states" in rules:
                return rules["states"]
        return "during" if self.interruptible(rec) else "end"

    def state_parts(self, rec: dict, settings: dict) -> tuple[bool, bool]:
        """Whether an ended run's newest training state still has to be saved (on this PC, in Google Drive). A run that
        has it at its one destination is not asked again when that rule changes."""
        if rec.get("imported") or self.states_mode(rec, settings) == "off" or rec.get("state_pull_unsupported"):
            return False, False
        to, here, there = destinations(rec, settings)["states"], rec.get("states_final"), rec.get("drive_states_final")
        return (to != "drive" and not here and not (to == "pc" and there),
                to != "pc" and not there and not (to == "drive" and here))

    def interruptible(self, rec: dict) -> bool:
        """Whether the run's instance was rented by a bid. A look asks this for every run on record, so rentals.json
        is read again only when it is another version (_run_stamp)."""
        path = self.home.parent / "rentals.json"
        stamp, kept = self._run_stamp(path), self._rental_types
        if stamp is None or kept is None or kept[0] != stamp:
            data = self._read_json(path)
            types: dict[str, object] = {}
            rentals = data.get("rentals") if isinstance(data, dict) else None
            for rental in rentals if isinstance(rentals, list) else []:
                if isinstance(rental, dict):
                    types.setdefault(str(rental.get("id")), rental.get("type"))
            kept = (stamp, types)
            self._rental_types = kept if isinstance(data, dict) else None  # (one that could not be read is no answer)
        return kept[1].get(str(rec.get("instance"))) == "bid"

    def _state_here(self, rec: dict, state_folder: Path, files: dict[str, dict], beat) -> dict | None:
        """This training state's entry on the run's record when this PC has it whole already, else None: every listed
        file is there with its size and SHA-256. The files are read for that: the record and the marker (written before
        the files are put in place) say nothing of what became of them since. beat(): called while they are read."""
        try:
            path = str(state_folder.resolve())
            had = next((s for s in rec.get("states_pulled") or [] if isinstance(s, dict) and s.get("path") == path), None)
            marker = self._read_json(state_folder / "pulled.json") if had else None
            if not isinstance(marker, dict) or marker.get("run") != rec["key"] \
                    or marker.get("sha256") != {name: f["sha256"] for name, f in files.items()} \
                    or any((state_folder / name).stat().st_size != f["size"] for name, f in files.items()):
                return None
            return had if all(file_sha256(state_folder / name, beat) == f["sha256"] for name, f in files.items()) else None
        except OSError:
            return None

    def pull_states(self, inst: dict, key: str, final: bool = False) -> dict:
        """Stage and verify a complete state before publishing it locally. One this PC has already is not fetched
        again (_state_here)."""
        rec = self.load_run(key)
        if not rec or rec.get("state_pull_unsupported"):
            return {}
        folder = self.pull_folder(rec)
        entry = {"run": key, "job": str(rec["job"]), "instance": self.ids.parse(rec["instance"]), "kinds": ["states"],
                 "state": "going", "started": self.now(), "updated": self.now(), "pid": os.getpid(),
                 "files_done": 0, "files_total": 0, "bytes_done": 0, "bytes_total": 0, "speed": 0.0}
        if not self._download_begin(entry, exclusive_run=True):
            return {"error": "The downloads folder is being moved or this run is already downloading."}
        failure, unsupported, soft = None, False, False
        result = {}
        try:
            if folder.parent == self.pulls / self.ids.path(rec["instance"]) and self.pulls_missing() is not None:
                raise OSError("the downloads folder was not found")
            target = self.remote_for(inst)
            try:
                listing = target.agent_json("files", rec["job"], "--what", "states")
            except SystemExit as e:
                if "invalid choice" in str(e) and "states" in str(e):
                    unsupported = True
                raise
            files = listing.get("files")
            problem = remote.listing_problem(files, under=str(rec["job"]))
            if problem:
                raise ValueError(problem)
            if not files:
                if final:
                    if rec.get("states_pulled"):
                        raise ValueError("the instance did not list a previously saved training state")
                    self.update_run(key, lambda r: r.update(states_final=True, state_pull_fails=0,
                                                             states_pulled_at=self.now(),
                                                             state_pull_note="the run saved no training state"))
                    entry.update(state="done", updated=self.now())
                    self._download_write(entry)
                    return {"note": "the run saved no training state"}
                soft = True
                raise ValueError("no complete training state is available")
            parts = [Path(f["path"].replace("\\", "/")).parts for f in files]
            if (len(files) != len({p[-1] for p in parts}) or any(len(p) != 3 for p in parts) or
                    len({p[1] for p in parts}) != 1 or not re.fullmatch(r"state_\d+", parts[0][1]) or
                    {p[2] for p in parts} not in ({"train_state.pt", "lora.safetensors"},
                                                  {"train_state.pt", "lora.safetensors", "adapter_native.safetensors"}) or
                    any(not isinstance(f.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) for f in files)):
                raise ValueError("invalid training state listing")
            step = int(parts[0][1][6:])
            known_steps = [s.get("step") for s in rec.get("states_pulled") or [] if isinstance(s.get("step"), int)]
            if final and known_steps and step < max(known_steps):
                raise ValueError("the instance listed an older training state")
            state_folder = folder / parts[0][1]

            def progress(byte_count, file_count):
                entry["bytes_done"] += byte_count
                entry["files_done"] += file_count
                now = self.now()
                if now - entry["updated"] >= 1:
                    entry.update(updated=now, speed=entry["bytes_done"] / max(now - entry["started"], 0.001))
                    self._download_write(entry)

            had = self._state_here(rec, state_folder, {p[-1]: f for f, p in zip(files, parts)}, lambda: progress(0, 0))
            now = self.now()
            if had is None:
                entry.update(files_total=len(files), bytes_total=sum(f["size"] for f in files))
                self._download_write(entry)
                folder.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix=".rulz-state-", dir=folder.parent) as tmp:
                    stage = Path(tmp)
                    try:
                        args = (target, listing["base"], [f["path"] for f in files], stage)
                        try:
                            inspect.signature(self.fetch).bind(*args, progress=progress)
                        except (TypeError, ValueError):
                            self.fetch(*args)
                        else:
                            self.fetch(*args, progress=progress)
                    except (OSError, subprocess.SubprocessError, tarfile.TarError):
                        soft = True
                        raise
                    for f, p in zip(files, parts):
                        if file_sha256(stage.joinpath(*p)) != f["sha256"]:
                            raise ValueError(f"SHA-256 mismatch for {p[-1]}")
                    if state_folder.is_symlink() or state_folder.resolve().parent != folder.resolve():
                        raise ValueError("unsafe local training state folder")
                    state_folder.mkdir(parents=True, exist_ok=True)
                    now = self.now()
                    metadata = {"v": 1, "run": key, "instance": self.ids.parse(rec["instance"]),
                                "job": rec["job"], "step": step,
                                "sha256": {p[-1]: f["sha256"] for f, p in zip(files, parts)}, "at": now}
                    marker_tmp = stage / "pulled.json"
                    marker_tmp.write_text(json.dumps(metadata), encoding="utf-8")
                    os.replace(marker_tmp, state_folder / "pulled.json")
                    for p in parts:
                        os.replace(stage.joinpath(*p), state_folder / p[-1])
            kept = []
            for old in rec.get("states_pulled") or []:
                try:
                    path = Path(old["path"]).resolve()
                    if path == state_folder.resolve():
                        continue
                    if path.parent != folder.resolve() or not re.fullmatch(r"state_\d+", path.name):
                        kept.append(old)
                        continue
                    marker = json.loads((path / "pulled.json").read_text(encoding="utf-8"))
                    if marker.get("run") == key and int(old.get("step", -1)) < step:
                        lock = path.parent / f".{path.name}.lock"
                        try:
                            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                        except FileExistsError:
                            kept.append(old)
                            continue
                        os.close(fd)
                        try:
                            shutil.rmtree(path)
                        finally:
                            lock.unlink(missing_ok=True)
                    else:
                        kept.append(old)
                except (OSError, ValueError, TypeError, KeyError):
                    kept.append(old)
            kept.append(had or {"path": str(state_folder.resolve()), "step": step, "at": now})
            def success(r):
                r.update(folder=str(folder), states_pulled=kept, states_pulled_at=now, state_pull_fails=0)
                r.pop("state_pull_note", None)
                if final:
                    r["states_final"] = True
            self.update_run(key, success)
            if had is None:
                with self.edit() as st:
                    self.event(st, "state_pulled", instance=self.ids.parse(rec["instance"]), job=rec["job"], run=key,
                               step=step)
            result = {"folder": str(state_folder), "step": step}
        except (SystemExit, remote.Unreachable, ValueError, KeyError, OSError, subprocess.SubprocessError,
                tarfile.TarError) as e:
            failure = str(e)[:300] or type(e).__name__
            def failed(r):
                r["states_pulled_at"] = self.now()
                r["state_pull_note"] = "the instance's agent is older than 4.21.0" if unsupported else failure
                if unsupported:
                    r["state_pull_unsupported"] = True
                elif final or not soft:
                    r["state_pull_fails"] = r.get("state_pull_fails", 0) + 1
            self.update_run(key, failed)
            result = {"error": failure}
        entry.update(state="failed" if failure else "done", updated=self.now())
        if failure:
            entry["error"] = failure
        self._download_write(entry)
        return result

    def pull(self, inst: dict, key: str, kinds: list[str], final: bool = False, *, manual: bool = False,
             only=None) -> dict:
        """Copy a run's files of these kinds here (the ones not here yet at their size). only: of those, the files
        with these paths."""
        rec = self.load_run(key)
        if rec is None:
            return {}
        started = self.now()
        entry = {"run": key, "job": str(rec["job"]), "instance": self.ids.parse(rec["instance"]), "kinds": list(kinds),
                 "manual": manual, "state": "going", "files_done": 0, "files_total": 0, "bytes_done": 0,
                 "bytes_total": 0, "started": started, "updated": started, "speed": 0.0,
                 "fetched": 0, "mb": 0.0, "pid": os.getpid()}
        # "no move journal" and "the going entry is published" are one step under the downloads lock: a mover that
        # writes its journal and then looks for downloads (under the same lock) sees this entry, or this sees its journal
        if not self._download_begin(entry):
            return {"error": "The downloads folder is being moved; downloads wait until that is done."}
        root = self.pulls  # chosen once; the record gets the folder the files really went to (result["folder"])
        folder = self.pull_folder(rec)  # a run keeps downloading into its own folder, wherever that root is
        dest = folder.parent
        result: dict = {"folder": str(folder), "fetched": 0, "mb": 0.0}

        def progress(byte_count, file_count):
            entry["bytes_done"] = min(entry["bytes_total"], entry["bytes_done"] + byte_count)
            entry["files_done"] = min(entry["files_total"], entry["files_done"] + file_count)
            now = self.now()
            if now - entry["updated"] >= 1:
                entry["speed"] = entry["bytes_done"] / max(now - started, 0.001)
                entry["updated"] = now
                self._download_write(entry)

        try:
            if folder.parent == root / self.ids.path(rec["instance"]) and self.pulls_missing() is not None:  # an unplugged drive or an offline share: never made up again
                raise OSError(f"the downloads folder {root} was not found (is the drive connected?)")
            target = self.remote_for(inst)
            listing = target.agent_json("files", rec["job"], *[a for kind in kinds for a in ("--what", kind)])
            problem = remote.listing_problem(listing.get("files"), under=str(rec["job"]))  # before any file here
            if problem:
                raise ValueError(f"nothing was downloaded: {problem}")
            todo = remote.pull_plan(listing["files"], dest)
            if only is not None:
                todo = [f for f in todo if f["path"] in only]
            entry.update(files_total=len(todo), bytes_total=sum(f["size"] for f in todo))
            entry["updated"] = self.now()
            self._download_write(entry)
            missing: set = set()
            if todo:
                args = (target, listing["base"], [f["path"] for f in todo], dest)
                try:
                    inspect.signature(self.fetch).bind(*args, progress=progress)
                except (TypeError, ValueError):
                    left = self.fetch(*args)
                else:
                    left = self.fetch(*args, progress=progress)
                # files asked for that were not in the tar (gone on the instance since the listing) are not counted
                # as fetched; a fetch that returns nothing (a fake, an older one) counts every file, as before
                missing = set(left) if isinstance(left, (list, tuple, set)) else set()
                if missing and self.needs_all:  # (asked for again, from a new list)
                    raise ValueError(f"{len(missing)} listed file(s) did not come, for example {min(missing)}")
            got = [f for f in todo if f["path"] not in missing]
            result.update(fetched=len(got), mb=round(sum(f["size"] for f in got) / 1e6, 1))
            failure = None
        except (SystemExit, remote.Unreachable, ValueError, KeyError, OSError, subprocess.SubprocessError,
                tarfile.TarError) as e:  # TarError: the stream broke (a dropped ssh)
            failure = str(e)[:300] or type(e).__name__

        ended = self.now()
        entry.update(state="done" if failure is None else "failed", updated=ended,
                     speed=entry["bytes_done"] / max(ended - started, 0.001), **{k: result[k] for k in ("fetched", "mb")})
        if failure is None:
            entry.update(files_done=entry["files_total"], bytes_done=entry["bytes_total"])
            entry["speed"] = entry["bytes_done"] / max(ended - started, 0.001)
        else:
            entry["error"] = failure
        self._download_write(entry)
        settings = self.read()["settings"] if final else {}

        def change(r):
            r["pulled_at"] = self.now()
            if failure is None:
                r["folder"] = result["folder"]
                r["downloaded"] = sorted(set(r.get("downloaded") or []) | (set(kinds) - set(MANUAL_KINDS)))
                r["downloaded_files"] = r.get("downloaded_files", 0) + result["fetched"]
                r["downloaded_mb"] = round(r.get("downloaded_mb", 0.0) + result["mb"], 1)
                r.pop("pull_error", None)
                if final and set(pc_kinds(r, settings)) <= set(kinds):  # (else a kind was added meanwhile: once more)
                    r["final_pull"], r["pulled_final"] = False, self.now()
            else:
                r["pull_error"] = failure
                r["pull_fails"] = r.get("pull_fails", 0) + 1

        rec = self.update_run(key, change)
        if failure is not None:
            result["error"] = failure
            if final and rec and rec.get("pull_fails", 0) >= PULL_RETRIES:
                with self.edit() as st:
                    self.event(st, "download_failed", instance=rec["instance"], job=rec["job"], run=key, error=failure)
        return result

    def pull_now(self, key: str, kinds: list[str], to: str = "pc") -> dict:
        """A download asked for by hand: refused while the looker is already pulling this run, or when the run's
        instance is gone. Otherwise like pull(). to: "drive" saves the files in Google Drive instead ({"to": "drive",
        "sent", "mb", "error"?}), "both" does both (that answer is then under "drive")."""
        if to not in DESTINATIONS:
            raise Refused(f"Not a place to save to: {to!r}. There are: {', '.join(DESTINATIONS)}.")
        if to == "pc":
            return self._pull_now(key, kinds)
        here = [k for k in kinds if k not in DRIVE_KINDS]
        if here or not kinds:
            raise Refused(f"Only these can be saved in Google Drive: {', '.join(DRIVE_KINDS)}.")
        self._need_drive()
        if self.downloading(key, "drive"):
            raise Refused(DRIVE_BUSY)
        if to == "drive":
            return self._push_now(key, kinds)
        result = self._pull_now(key, kinds)
        try:
            result["drive"] = self._push_now(key, kinds)
        except Refused as e:  # (another program began one meanwhile; this PC has its files)
            result["drive"] = {"to": "drive", "sent": 0, "mb": 0.0, "error": str(e)}
        return result

    def _pull_now(self, key: str, kinds: list[str], only=None) -> dict:
        rec = self.load_run(key)
        if rec is None:
            raise Refused(f"No run {key!r} on record (see runs).")
        bad = [k for k in kinds if k not in DOWNLOAD_KINDS and k not in MANUAL_KINDS]
        if bad or not kinds or (set(kinds) & set(MANUAL_KINDS) and len(kinds) > 1):
            raise Refused(f"Pick what to download: {', '.join(DOWNLOAD_KINDS)}.")
        if "states" in kinds and len(kinds) != 1:
            raise Refused("Download training states separately from other kinds.")
        iid = str(rec["instance"])
        inst = self.read()["instances"].get(iid)
        if inst is None or inst.get("gone"):
            raise Refused(f"Instance {iid} is gone: its files can no longer be downloaded.")
        if self._moving():
            raise Refused("The downloads folder is being moved; try again when that is done.")
        mark = ("pull_states" if kinds == ["states"] else "pull", key)
        elsewhere = any(e.get("run") == key and e.get("state") == "going" and e.get("pid") not in (None, os.getpid())
                        for e in self.downloads())  # another program (a daemon) is pulling it
        with self.guard:
            if mark in self.busy or elsewhere:
                raise Refused("A download of this run is already going; it finishes on its own.")
            self.busy.add(mark)
        try:
            if kinds == ["states"]:
                return self.pull_states(inst, key)
            return self.pull(inst, key, list(kinds), manual=True, **({} if only is None else {"only": set(only)}))
        finally:
            with self.guard:
                self.busy.discard(mark)

    # ---------------------------------------------------------------- Google Drive (docs/fleet-drive-contract.md)

    @property
    def drive(self) -> rulz_drive.Drive:
        """The user's Google Drive, made at the first use. A PC that never set Drive up reads nothing of it unless a
        rule or a call names it (sweep_lent_when_due)."""
        with self.guard:
            if self._drive is None:
                self._drive = rulz_drive.Drive()
            return self._drive

    @property
    def library(self) -> drivelib.Library:
        """The list of what Google Drive keeps that is no run's own (rulztrainer/drivelib.py), made at the first use.
        A Fleet with a home of its own keeps it there, as it does its downloads."""
        with self.guard:
            if self._library is None:
                own = self._home_given and not os.environ.get(drivelib.ENV)
                self._library = drivelib.Library(self.home / "drive_library.json" if own else None)
            return self._library

    def sweep_lent_when_due(self) -> None:
        """Hand the sweep of lent copies (docs/drive-to-rentals-contract.md, section 2) to a lane of its own when it is
        due: every minute while this program has a lend (Drive.lending, which asks nothing of Google), else every 10
        minutes. Returns at once and never raises: the loop's look comes after it.

        By itself a Fleet opens a PC's sign-in only when it is the user's own (~/.rulz_vast/fleet) and Drive was set
        up: one with another home, or sent elsewhere by RULZ_VAST_HOME (the tests, the demo), sweeps only a Drive that
        was given to it or that it already uses."""
        try:
            if self._drive is None and (self.home != Path.home() / ".rulz_vast" / "fleet"
                                        or not rulz_drive.CONFIG.is_file()):
                return
            every = LENT_SWEEP_IDLE
            with suppress(Exception):  # (not known: the slower of the two)
                every = LENT_SWEEP_LIVE if self.drive.lending() else every
            now = self.now()
            if now - self._lent_swept >= every:
                self._lent_swept = now
                self.submit("", "lent", ("sweep_lent",), self._sweep_lent)
        except Exception as e:  # noqa: BLE001  (a sweep that cannot be handed over holds up no look)
            LOG.warning("lent copies in Google Drive could not be swept (%s)", type(e).__name__)

    def _sweep_lent(self) -> None:
        """One sweep, on its lane (it asks Google), while Drive is connected; then the replaced files of runs that had
        to wait for a lend or a send, which no later upload may come to take away. A failure is logged by its type
        alone and tried again when the next sweep is due."""
        try:
            if self.drive.status()["state"] == "ready":
                self.drive.sweep_lent()
                needed = self._sends_need()
                # (a run whose files all wait for a send is left alone: its lock would make it look busy)
                for key in [r["key"] for r in self.runs() if needed is not None and any(
                        (old.get("sha256") or "")[:16] not in needed for old in r.get("drive_old") or [])]:
                    lock = try_lock(self._drive_lock(key))
                    if lock is not None:  # (else an upload of that run goes, and removes them itself)
                        try:
                            self._drive_drop_old(key)
                        finally:
                            lock.close()
        except Exception as e:  # noqa: BLE001  (its text is not for the log: it may name a file)
            LOG.warning("lent copies in Google Drive could not be swept (%s)", type(e).__name__)

    def _need_drive(self) -> None:
        """Refused unless Google Drive is connected."""
        try:
            state = self.drive.status()["state"]
        except rulz_drive.DriveError as e:
            raise Refused(e.message) from None
        if state != "ready":
            raise Refused(rulz_drive.AGAIN if state == "again" else
                          "Google Drive is not connected: connect it on the GPUs page first.")

    def drive_uses(self) -> list[dict]:
        """The rules that name Google Drive: [{"run": key (None: the general rules), "job", "kinds"}]. Of the runs only
        those that still go, or whose files are not all there yet; and a run that waits to be continued."""
        st = self.read()

        def due(r) -> bool:
            return bool(r.get("state") == "running" or r.get("drive_final") or (
                self._still_there(st, r) and self.drive_open(r, st["settings"])))

        def named(rules) -> list[str]:
            return [k for k, v in destinations({"download_to": rules}, {}).items() if v != "pc"]
        out = [{"run": None, "job": None, "kinds": named(st["settings"].get("download_to"))}]
        out += [{"run": r["key"], "job": r.get("job"), "kinds": named(r.get("download_to"))} for r in self.runs()
                if r.get("download_to") and due(r)]
        out += [{"run": e.get("continued_from") or e.get("entry") or e.get("id"), "job": job,
                 "kinds": named(e.get("download_to"))} for job, e in self._waiting_rules(st)]
        return [u for u in out if u["kinds"]]

    @staticmethod
    def _still_there(st: dict, rec: dict) -> bool:
        """Whether an ended run's files can still be asked for: it was seen to its end, on an instance of the Fleet."""
        inst = st["instances"].get(str(rec.get("instance")))
        return rec.get("state") != "lost" and inst is not None and not inst.get("gone")

    @staticmethod
    def _waiting_rules(st: dict) -> list[tuple[str, dict]]:
        """(job, entry) of the runs with rules of their own that are queued, or sent and not seen going yet."""
        rows = [(e["job"], e) for e in st["queue"]["waiting"] + st["queue"]["active"]]
        rows += [row for inst in st["instances"].values() for row in (inst.get("pending") or {}).items()]
        return [(job, e) for job, e in rows if isinstance(e, dict) and e.get("download_to")]

    def drive_reset(self) -> None:
        """Every rule that names Google Drive goes back to this PC (before it is disconnected). What was still to be
        saved there comes here."""
        def back(holder: dict) -> None:
            rules = holder.get("download_to")
            if isinstance(rules, dict):
                holder["download_to"] = {k: "pc" for k in rules if k in DRIVE_KINDS}
        with self.edit() as st:
            back(st["settings"])
            for _, entry in self._waiting_rules(st):
                back(entry)
        for rec in self.runs():
            if any(v != "pc" for v in destinations(rec, {}).values()):
                self.update_run(rec["key"], back)
        self._drive_moved()

    def _drive_moved(self, keys: list[str] | None = None) -> None:
        """The rules changed: a run whose last files are still to go to Google Drive, or were given up there, is asked
        for again, each kind for the place it has now, so that none is left out."""
        st = self.read()
        settings = st["settings"]

        def again(r):
            want_final(r, settings)
            for field in ("pulled_final", "drive_missing"):  # (true of the places before)
                r.pop(field, None)
        recs = self.runs() if keys is None else [r for r in map(self.load_run, keys) if r]
        for rec in recs:
            if rec.get("drive_final") or rec.get("final_pull") or (
                    rec.get("state") != "running" and "drive_final" in rec and not rec.get("drive_done")
                    and self._still_there(st, rec)):
                self.update_run(rec["key"], again)

    def _push_now(self, key: str, kinds: list[str]) -> dict:
        rec = self.load_run(key)
        if rec is None:
            raise Refused(f"No run {key!r} on record (see runs).")
        if "states" in kinds and len(kinds) != 1:
            raise Refused("Download training states separately from other kinds.")
        iid = str(rec["instance"])
        inst = self.read()["instances"].get(iid)
        if inst is None or inst.get("gone"):
            raise Refused(f"Instance {iid} is gone: its files can no longer be downloaded.")
        mark = ("drive_states" if kinds == ["states"] else "drive", key)
        with self.guard:
            if mark in self.busy:
                raise Refused(DRIVE_BUSY)
            self.busy.add(mark)
        try:
            return self.drive_push(inst, key, list(kinds), manual=True)
        finally:
            with self.guard:
                self.busy.discard(mark)

    def pull_files(self, key: str, paths) -> dict:
        """Only these files (<job>/<path>, as `files` names them) of a run to this PC. Refused as pull_now()."""
        return self._pull_now(key, ["tree"], only=paths)

    @contextmanager
    def _drive_entry(self, rec: dict, kinds: list[str], manual: bool):
        """An upload's entry in downloads.json, kept fresh while Google or the instance takes its time. Gives
        write(**fields)."""
        now = self.now()
        entry = {"run": f"{rec['key']}#drive", "of": rec["key"], "to": "drive", "job": str(rec["job"]),
                 "instance": self.ids.parse(rec["instance"]), "kinds": list(kinds), "manual": manual, "state": "going",
                 "files_done": 0, "files_total": 0, "bytes_done": 0, "bytes_total": 0, "started": now, "updated": now,
                 "speed": 0.0, "fetched": 0, "mb": 0.0, "pid": os.getpid()}
        over, guard = threading.Event(), threading.Lock()

        def write(**fields):
            with guard:
                entry.update(fields, updated=self.now())
                entry["speed"] = entry["bytes_done"] / max(entry["updated"] - now, 0.001)
                self._download_write(entry)

        def beat():
            while not over.wait(DRIVE_BEAT):
                try:
                    write()
                except OSError:  # (the next beat, or the upload's own write, says it)
                    pass
        write()
        thread = threading.Thread(target=beat, name="fleet-drive-beat", daemon=True)
        thread.start()
        try:
            yield write
        finally:
            over.set()
            thread.join()

    def drive_push(self, inst: dict, key: str, kinds: list[str], final: bool = False, *, manual: bool = False) -> dict:
        """Have an instance save a run's files of these kinds (or ["states"]: its newest training state) in Google
        Drive, small files several at a time: {"to": "drive", "sent", "mb", "error"?}. One of these per run, whichever
        program asks. final: every file is hashed again and asked for at Google; else a file on record at its size and
        time is left. Nothing comes to this PC, also when it fails."""
        result: dict = {"to": "drive", "sent": 0, "mb": 0.0}
        if self.load_run(key) is None:
            return result
        lock = try_lock(self._drive_lock(key))
        if lock is None:
            return dict(result, error=DRIVE_BUSY)
        try:
            rec = self.load_run(key)
            if rec is None:
                return result
            trouble, states = None, kinds == ["states"]
            with self._drive_entry(rec, kinds, manual) as write:
                try:
                    (self._drive_state if states else self._drive_files)(inst, rec, kinds, final, manual, result, write)
                except rulz_drive.DriveError as e:
                    trouble = e
                except remote.Unreachable:
                    trouble = rulz_drive.DriveError("ssh", "The instance could not be reached.")
                except (Exception, SystemExit) as e:  # noqa: BLE001  (its text may be the instance's own words)
                    trouble = rulz_drive.DriveError("local", f"The upload to Google Drive failed ({type(e).__name__}).")
                result["mb"] = round(result["mb"], 1)
                self._drive_ended(key, kinds, final, manual, trouble)
                write(state="failed" if trouble else "done", fetched=result["sent"], mb=result["mb"],
                      **({"error": trouble.message} if trouble else {}))
            if trouble:
                result["error"] = trouble.message
            return result
        finally:
            lock.close()

    def _drive_lock(self, key: str) -> Path:
        return self.home / "drive" / f"{self.run_path(key).stem}.lock"

    def _drive_ended(self, key: str, kinds: list[str], final: bool, manual: bool, trouble) -> None:
        """What an upload came to, on the run's record. Google that could not take it now is waited for, longer each
        time, and never counts; a file that keeps changing counts after a few times; everything else counts at once.
        One asked for by hand changes nothing of that; when it went well and the last files were given up before, they
        are asked for once more, which looks at every file and says what is there."""
        now, said, states, settings = self.now(), [], kinds == ["states"], self.read()["settings"]
        fails, changed, error = (("drive_state_fails", "drive_state_changed", "drive_state_error") if states else
                                 ("drive_fails", "drive_changed", "drive_error"))

        def change(r):
            r["drive_states_at" if states else "drive_pushed_at"] = now
            if trouble is None:
                for name in (changed, error, "drive_wait"):
                    r.pop(name, None)
                if final and states:
                    r.update(drive_states_final=True, drive_state_fails=0)
                elif final and set(drive_kinds(r, settings)) <= set(kinds):  # (else a kind was added meanwhile)
                    r.update(drive_final=False, drive_done=now)
                elif manual and states:
                    r.pop(fails, None)
                elif manual and "drive_final" in r and not r.get("drive_done"):
                    r.update(drive_final=True, drive_fails=0)
                return
            r[error] = trouble.message
            if manual or trouble.kind == "cancelled":
                return
            if trouble.waits:
                wait = r.get("drive_wait") or {"since": now, "tries": 0}
                if not wait["tries"]:
                    said.append("drive_waiting")
                pause = min(DRIVE_WAIT_MOST, DRIVE_WAIT_FIRST * 2 ** min(wait["tries"], 10))
                r["drive_wait"] = {**wait, "kind": trouble.kind, "tries": wait["tries"] + 1, "next": now + pause}
                return
            if not final:  # (asked again at its next turn; the tries are for the end of the run)
                return
            if trouble.kind == "changed":
                r[changed] = r.get(changed, 0) + 1
                if r[changed] <= DRIVE_CHANGED_FREE:
                    return
            r[fails] = r.get(fails, 0) + 1
            if r[fails] == PULL_RETRIES:
                said.append("drive_failed")
        rec = self.update_run(key, change)
        if rec and said:
            with self.edit() as st:
                for kind in said:
                    self.event(st, kind, instance=self.ids.parse(rec["instance"]), job=rec["job"], run=key, error=trouble.message)

    def _drive_able(self, rec: dict) -> None:
        """An instance whose last look says nothing of uploads runs a version without them."""
        snap = self.snapshots().get(str(rec["instance"])) or {}
        if snap.get("ok") and "drive_running" not in snap:
            raise rulz_drive.DriveError("instance", "The RulZ AI Trainer on the instance is too old to save files in "
                                                    "Google Drive: update it.")

    def _drive_ready(self) -> None:
        """Before anything is hashed: a sign-in that is there."""
        try:
            state = self.drive.status()["state"]
        except rulz_drive.DriveError as e:  # google_drive.json is damaged: wait, as for any sign-in that is missing
            raise rulz_drive.DriveError("signed_out", e.message) from None
        if state in ("off", "again"):
            raise rulz_drive.DriveError("signed_out", rulz_drive.AGAIN if state == "again" else
                                        rulz_drive.NOT_CONNECTED)

    def _drive_listing(self, target, job: str, kind: str) -> list[dict]:
        """A job's files of one kind on the instance, checked. The texts of an instance stay out of the errors: one may
        repeat what it was given."""
        try:
            files = target.agent_json("files", job, "--what", kind).get("files")
        except (SystemExit, ValueError, AttributeError):
            raise rulz_drive.DriveError("instance", "The instance did not list its files.") from None
        if remote.listing_problem(files, under=job):
            raise rulz_drive.DriveError("instance", "The instance's list of files cannot be used.")
        return files

    def _drive_seen(self, entries) -> dict:
        """What Google holds under the ids of these files now: {id: Drive.confirm()'s answer}."""
        folders: dict[str, list[str]] = {}
        for e in entries:
            folders.setdefault(e["parent"], []).append(e["id"])
        seen: dict = {}
        for folder, ids in folders.items():
            seen.update(self.drive.confirm(ids, folder=folder))
        return seen

    def _drive_settle(self, key: str, listed, states: bool, final: bool) -> None:
        """Before anything new: what became of the uploads that were going when a program ended. One that Google has
        whole is on record now; one it does not have stays noted (send_file goes on with it) unless nothing will."""
        pending = {p: e for p, e in ((self.load_run(key) or {}).get("drive_pending") or {}).items()
                   if ((e or {}).get("kinds") == ["states"]) == states}
        bad = [p for p, e in pending.items() if not drive_entry(e)]
        seen = self._drive_seen([e for p, e in pending.items() if p not in bad])
        for path, entry in pending.items():
            found = "" if path in bad else rulz_drive.problem(entry, seen.get(entry["id"]))
            if path not in bad and not found:
                self._drive_keep(key, path, {**entry, "at": round(self.now())}, entry.get("kinds") or [])
            elif path in bad or found in ("trashed", "moved") or (found == "missing" and final and path not in listed):
                self.update_run(key, lambda r: (r.get("drive_pending") or {}).pop(path, None))

    def _drive_keep(self, key: str, path: str, entry: dict, kinds: list[str], new: bool = True) -> None:
        """A file that Google has confirmed goes on record; the one it replaces is removed there later. new: Google
        took it just now, so nothing waits for Google any more."""
        self._drive_keep_all(key, {path: entry}, {path: kinds}, new)

    def _drive_keep_all(self, key: str, entries: dict, kinds: dict, new: bool = True) -> None:
        """_drive_keep() for several files, {path: its record} and {path: its kinds}, in one write of the run's file."""
        def change(r):
            files, pending = r.setdefault("drive_files", {}), r.get("drive_pending") or {}
            for path, entry in entries.items():
                old = files.get(path)
                files[path] = {**{k: entry.get(k) for k in DRIVE_FILE}, "kinds": list(kinds[path]), "at": entry.get("at")}
                if (pending.get(path) or {}).get("id") == entry["id"]:
                    pending.pop(path)
                if drive_entry(old) and old["id"] != entry["id"]:
                    drive_retire(r, [old])
            if new:
                r.pop("drive_wait", None)
        if self.update_run(key, change) is None:
            raise rulz_drive.DriveError("cancelled", "The run is no longer on record.")

    def _drive_note(self, key: str, records: dict, kinds: dict) -> None:
        """The records of uploads that begin now, {path: record}: written before any of their addresses leaves this
        PC."""
        def change(r):
            rows = r.setdefault("drive_pending", {})
            for path, record in records.items():
                if drive_entry(rows.get(path)) and rows[path]["id"] != record["id"]:
                    drive_retire(r, [rows[path]])  # (nobody follows that one any more: it is removed if it came through)
                rows[path] = {**{k: record.get(k) for k in DRIVE_FILE}, "kinds": list(kinds[path])}
        if self.update_run(key, change) is None:
            raise rulz_drive.DriveError("cancelled", "The run is no longer on record.")

    def _drive_send_small(self, target, rec: dict, rows: list[dict], kinds: dict, result: dict, write,
                          done: dict) -> dict:
        """Several small files to Google Drive in one go (rulz_drive.send_small), on record before their addresses leave
        this PC, and again those that Google has confirmed. {path: "" when it is saved, or the DriveError it failed
        with}; a file that is not in it is still to be sent, by _drive_send."""
        key, last = rec["key"], [0.0]

        def progress(sent):
            now = self.now()
            if now - last[0] >= 1:
                last[0] = now
                write(files_done=done["files"], bytes_done=done["bytes"] + sent)

        said = rulz_drive.send_small(
            self.drive, target, str(rec["job"]),
            [{**row, "to": f"{self.ids.path(rec['instance'])}/{row['path']}",
              "marks": drive_marks(row, kinds[row["path"]])} for row in rows],
            pending=lambda records: self._drive_note(key, records, kinds), progress=progress, sleep=self.drive_sleep)
        saved = {p: e for p, e in said.items() if isinstance(e, dict)}
        if saved:
            self._drive_keep_all(key, saved, kinds)
        result["sent"] += len(saved)
        result["mb"] += sum(e["size"] for e in saved.values()) / 1e6
        return {p: "" if p in saved else e for p, e in said.items()}

    def _drive_send(self, target, rec: dict, path: str, row: dict, kinds: list[str], result: dict, write,
                    done: dict) -> None:
        """One file to Google Drive, on record before its address leaves this PC and again once Google has it. A file
        that changed after it was hashed is hashed and sent once more."""
        key, job = rec["key"], str(rec["job"])

        def pending(record):
            self._drive_note(key, {path: record}, {path: kinds})

        last = [0.0]

        def progress(sent, size):
            now = self.now()
            if now - last[0] >= 1:
                last[0] = now
                write(files_done=done["files"], bytes_done=done["bytes"] + sent)

        for again in (False, True):
            began = ((self.load_run(key) or {}).get("drive_pending") or {}).get(path)
            try:
                entry = rulz_drive.send_file(self.drive, target, job, row, f"{self.ids.path(rec['instance'])}/{path}", pending=pending,
                                             began=began if drive_entry(began) else None, progress=progress,
                                             sleep=self.drive_sleep, marks=drive_marks(row, kinds))
                break
            except rulz_drive.DriveError as e:
                if e.kind != "changed" or again:
                    raise
            row = rulz_drive.hash_files(target, job, [path], sleep=self.drive_sleep)["files"].get(path)
            if row is None:
                raise rulz_drive.DriveError("changed", "The file changes while it is read.")
        self._drive_keep(key, path, entry, kinds)
        result["sent"] += 1
        result["mb"] += row["size"] / 1e6

    @staticmethod
    def _drive_batches(files: list[dict]) -> list[list[str]]:
        """The paths of files, as many per call as can be hashed in a while."""
        out, room = [], 0
        for f in files:
            if not out or len(out[-1]) >= DRIVE_HASH_FILES or f["size"] > room:
                out.append([])
                room = DRIVE_HASH_BYTES
            out[-1].append(f["path"])
            room -= f["size"]
        return out

    @staticmethod
    def _drive_parts(batch: list[str], small: dict) -> list[list[str]]:
        """The paths of a batch in parts: small files ({path: size}) together, as many as go in one call, and every
        other file on its own."""
        out, group, room = [], [], 0
        for path in batch:
            if path not in small:
                out.append([path])
                continue
            if not group or len(group) >= rulz_drive.SMALL_FILES or small[path] > room:
                group, room = [], rulz_drive.SMALL_BYTES
                out.append(group)
            group.append(path)
            room -= small[path]
        return out

    def _drive_files(self, inst: dict, rec: dict, kinds: list[str], final: bool, manual: bool, result: dict,
                     write) -> None:
        """drive_push() for everything but the training state."""
        key, job, target = rec["key"], str(rec["job"]), self.remote_for(inst)
        self._drive_able(rec)
        files: dict[str, dict] = {}
        for kind in kinds:  # one by one: a best LoRA is also in "every LoRA", and the record says both
            for f in self._drive_listing(target, job, kind):
                files.setdefault(f["path"], {**f, "kinds": []})["kinds"].append(kind)
        lost: set[str] = set()
        try:
            self._drive_ready()
            self._drive_settle(key, files, False, final)
            ledger = {p: e for p, e in ((self.load_run(key) or {}).get("drive_files") or {}).items()
                      if p in files and drive_entry(e)}
            if final or manual:  # what is on record is asked for at Google, so that a deleted file is sent again
                seen = self._drive_seen(ledger.values())
                lost = {p for p, e in ledger.items() if rulz_drive.problem(e, seen.get(e["id"])) not in ("", "unsure")}

            def same(f):
                had = ledger.get(f["path"])
                return bool(had) and f["path"] not in lost and (had["size"], had.get("mtime")) == (f["size"],
                                                                                                  f.get("mtime"))

            def saved(row):
                had = ledger.get(row["path"])
                return bool(had) and row["path"] not in lost and (had["size"], had["sha256"]) == (row["size"],
                                                                                                 row["sha256"])
            todo = [f for f in files.values() if final or not same(f)]
            write(files_total=len(todo), bytes_total=sum(f["size"] for f in todo))
            trouble, done = None, {"files": 0, "bytes": 0}
            for batch in self._drive_batches(todo):
                hashed = rulz_drive.hash_files(target, job, batch, sleep=self.drive_sleep)
                began = (self.load_run(key) or {}).get("drive_pending") or {}
                small = {p: r["size"] for p, r in hashed["files"].items() if r["size"] <= rulz_drive.SMALL_BYTES
                         and not saved(r) and p not in began}  # (one that may still go on is followed on its own)
                for part in self._drive_parts(batch, small):
                    sent = self._drive_send_small(target, rec, [hashed["files"][p] for p in part],
                                                  {p: files[p]["kinds"] for p in part}, result, write,
                                                  done) if len(part) > 1 else {}
                    lost -= {p for p, e in sent.items() if not e}
                    for path in part:
                        row, had = hashed["files"].get(path), ledger.get(path)
                        if path in hashed["changed"]:
                            trouble = trouble or rulz_drive.DriveError("changed", "A file changes while it is read.")
                        elif row and path not in sent and saved(row):
                            if (had.get("mtime"), had.get("kinds")) != (row["mtime"], files[path]["kinds"]):
                                self._drive_keep(key, path, {**had, "mtime": row["mtime"]}, files[path]["kinds"],
                                                 new=False)
                        elif row:
                            try:
                                if path not in sent:
                                    self._drive_send(target, rec, path, row, files[path]["kinds"], result, write, done)
                                    lost.discard(path)
                                elif sent[path]:
                                    raise sent[path]
                            except rulz_drive.DriveError as e:
                                if e.waits or e.kind in ("ssh", "cancelled", "local"):
                                    raise
                                if trouble is None or trouble.kind == "changed":  # (the other files get their turn)
                                    trouble = e
                        done["files"] += 1
                        done["bytes"] += files[path]["size"]
                        write(files_done=done["files"], bytes_done=done["bytes"])
            self._drive_drop_old(key)
            if trouble:
                raise trouble
        finally:
            if final:
                self._drive_note_missing(key, files, lost)

    def _drive_note_missing(self, key: str, files: dict, lost=()) -> None:
        """Keep on the run's record which of these files are not in Google Drive (for the text after the run)."""
        def change(r):
            had = r.get("drive_files") or {}
            names = [p for p, f in files.items() if p in lost or (had.get(p) or {}).get("size") != f["size"]]
            r.pop("drive_missing", None)
            if names:
                r["drive_missing"] = {"count": len(names), "names": sorted(names)[:DRIVE_NAMES_KEPT]}
        self.update_run(key, change)

    def _drive_drop_old(self, key: str) -> None:
        """Remove the files that a newer one of this run replaced from Google Drive, for good (its trash would still
        fill it). Only files of this run's own record, and none it still names as saved; one that is being lent to a
        rental, or that a send on its way still has to fetch, waits until that is over (_sweep_lent comes back)."""
        rec = self.load_run(key) or {}
        kept = {e.get("id") for e in (rec.get("drive_files") or {}).values()}
        kept |= {e.get("id") for s in rec.get("drive_states") or [] for e in s["files"].values()}
        kept |= {(e or {}).get("id") for e in (rec.get("drive_pending") or {}).values()}
        over, todo = [], [e for e in rec.get("drive_old") or [] if e["id"] not in kept]
        try:
            lent = self.drive.lent_of(todo) if todo else set()
        except rulz_drive.DriveError:
            return  # (not known: nothing is removed until it is)
        needed = self._sends_need() if todo else set()
        if needed is None:
            return
        for old in rec.get("drive_old") or []:
            if old["id"] in lent or (old["id"] not in kept and (old.get("sha256") or "")[:16] in needed):
                continue
            if old["id"] not in kept:
                try:
                    self.drive.remove(old["id"], old["name"], old["parent"])
                except rulz_drive.DriveError as e:
                    if e.waits or e.kind == "local":
                        break  # asked again after the next upload, and by _sweep_lent
                    # (else the user moved or renamed it, or Google will not: it stays there)
            over.append(old["id"])
        if over:
            def change(r):
                r["drive_old"] = [e for e in r.get("drive_old") or [] if e["id"] not in over]
                if not r["drive_old"]:
                    r.pop("drive_old")
            self.update_run(key, change)

    def _sends_need(self) -> set[str] | None:
        """The uids of the files in Google Drive that a send on its way may still fetch, by the rule of
        SendManager.drive_in_use. Read from sends.json beside the fleet's folder, as in held_back_labels: the sends may
        run in another program, or in none. None: it cannot be read, so any file may be needed."""
        try:
            return {uid for s in read_object(self.home.parent / "sends.json").get("sends") or []
                    if s["state"] not in SENDS_OVER and not s.get("queued") for uid in s.get("drive_uids") or []}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def replaced_file(self, sha256: str) -> dict | None:
        """The entry of a file that its run replaced in Google Drive and that was not removed there yet."""
        return next((e for r in self.runs() for e in r.get("drive_old") or []
                     if e.get("sha256") == sha256 and drive_entry(e)), None)

    def _state_rows(self, target, job: str) -> tuple[int, dict]:
        """(step, {path: {"path", "size", "mtime", "sha256"}}) of the newest complete training state on the instance;
        (-1, {}) when it has none."""
        files = self._drive_listing(target, job, "states")
        if not files:
            return -1, {}
        parts = [tuple(f["path"].replace("\\", "/").split("/")) for f in files]
        names = {p[-1] for p in parts}
        if (len(names) != len(parts) or any(len(p) != 3 for p in parts) or len({p[1] for p in parts}) != 1
                or not re.fullmatch(r"state_\d{1,18}", parts[0][1])
                or names not in ({"train_state.pt", "lora.safetensors"},
                                 {"train_state.pt", "lora.safetensors", "adapter_native.safetensors"})
                or any(not isinstance(f.get("sha256"), str) or not rulz_drive.SHA.fullmatch(f["sha256"])
                       or type(f.get("mtime")) is not int for f in files)):
            raise rulz_drive.DriveError("instance", "The instance's list of its training state cannot be used.")
        return int(parts[0][1][6:]), {f["path"]: {k: f[k] for k in ("path", "size", "mtime", "sha256")} for f in files}

    def _drive_state(self, inst: dict, rec: dict, kinds: list[str], final: bool, manual: bool, result: dict,
                     write) -> None:
        """drive_push() for the newest training state. An older one is removed from Google Drive only after every file
        of the newer one was confirmed and then asked for once more; the last confirmed one is never removed."""
        key, job, target = rec["key"], str(rec["job"]), self.remote_for(inst)
        self._drive_able(rec)
        step, rows = self._state_rows(target, job)
        kept = rec.get("drive_states") or []
        if not rows:
            if final and kept:
                raise rulz_drive.DriveError("instance", "The instance did not list a training state it had before.")
            if final or manual:
                result["note"] = "the run saved no training state"
            return
        if any(s["step"] > step for s in kept):
            raise rulz_drive.DriveError("instance", "The instance listed an older training state.")
        if any(s["step"] == step and set(s["files"]) - set(rows) for s in kept):  # (else the missing one is removed)
            raise rulz_drive.DriveError("instance", "The instance listed a training state with fewer files than before.")
        self._drive_ready()
        self._drive_settle(key, rows, True, final)
        rec = self.load_run(key) or rec
        now_there = next((s["files"] for s in rec.get("drive_states") or [] if s["step"] == step), {})

        def ours(r, path):
            """The file of this state that is on record, when it has these bytes."""
            for entry in ((r.get("drive_files") or {}).get(path), now_there.get(path)):
                if drive_entry(entry) and (entry["size"], entry["sha256"]) == (rows[path]["size"], rows[path]["sha256"]):
                    return entry
            return None

        had = {p: e for p in rows if (e := ours(rec, p))}
        seen = self._drive_seen(had.values())
        whole = {p: e for p, e in had.items() if not rulz_drive.problem(e, seen.get(e["id"]))}
        write(files_total=len(rows), bytes_total=sum(f["size"] for f in rows.values()))
        done = {"files": 0, "bytes": 0}
        for path, row in rows.items():
            if path not in whole:
                self._drive_send(target, rec, path, row, ["states"], result, write, done)
                whole[path] = self.load_run(key)["drive_files"][path]
                if whole[path]["sha256"] != row["sha256"]:
                    raise rulz_drive.DriveError("changed", "The training state changed while it was saved.")
            done["files"] += 1
            done["bytes"] += row["size"]
            write(files_done=done["files"], bytes_done=done["bytes"])
        seen = self._drive_seen(whole.values())
        found = {rulz_drive.problem(e, seen.get(e["id"])) for e in whole.values()} - {""}
        if found:
            raise rulz_drive.DriveError("offline" if found == {"unsure"} else "gone",
                                        "Google Drive no longer has every file of the new training state.")

        def change(r):
            ids = {e["id"] for e in whole.values()}
            files = r.get("drive_files") or {}
            partial = [p for p, e in files.items() if (e or {}).get("kinds") == ["states"]]
            old = [files.pop(p) for p in partial] + [e for s in r.get("drive_states") or [] for e in s["files"].values()]
            r["drive_states"] = [{"step": step, "files": whole, "at": self.now()}]
            drive_retire(r, [e for e in old if e.get("id") not in ids])
        self.update_run(key, change)
        self._drive_drop_old(key)

    # -- before a destroy (rulz_send.py)

    def on_drive(self, rec: dict, settings: dict) -> bool:
        """Whether files of this run are, or were to be, in Google Drive."""
        return bool(rec.get("drive_files") or rec.get("drive_pending") or rec.get("drive_states")
                    or rec.get("drive_final") or rec.get("drive_done")
                    or any(v != "pc" for v in destinations(rec, settings).values()))

    def drive_stuck(self, rec: dict) -> bool:
        """Whether Google has taken nothing of this run for so long that nothing waits for it any more."""
        since = (rec.get("drive_wait") or {}).get("since")
        return since is not None and self.now() - since >= DRIVE_WAIT_LIMIT

    def drive_lacking(self, target, rec: dict, rows: list[dict]) -> dict[str, str]:
        """Which of these files of the instance (`files --what tree`) are not proven to be in Google Drive, and why:
        {path: why}. Proven, asked now: the file on the instance still has the size and SHA-256 of the run's record, and
        Google has a file with its id, name, folder, size and SHA-256, not in the trash. DriveError with `waits` when
        Google cannot be asked, which says nothing about any file."""
        ledger = rec.get("drive_files") or {}
        asked = {f["path"]: ledger[f["path"]] for f in rows if drive_entry(ledger.get(f["path"]))}
        try:
            seen = self._drive_seen(asked.values())
        except rulz_drive.DriveError as e:
            if e.waits:
                raise
            return {f["path"]: e.message for f in rows}
        sizes = {f["path"]: f["size"] for f in rows}
        there = {p: {"path": p, "size": sizes[p]} for p, e in asked.items()
                 if e["size"] == sizes[p] and not rulz_drive.problem(e, seen.get(e["id"]))}
        hashed: dict[str, dict] = {}
        for batch in self._drive_batches(list(there.values())):  # (only what Google has: anything else comes here anyway)
            hashed.update(rulz_drive.hash_files(target, str(rec["job"]), batch, sleep=self.drive_sleep)["files"])
        out = {}
        for f in rows:
            path, entry = f["path"], asked.get(f["path"])
            row = hashed.get(path) if path in there else entry and {**entry, "size": f["size"]}
            why = drive_verdict(entry, row, seen.get(entry["id"]) if entry else None)
            if why:
                out[path] = why
        return out

    def drive_state_lacking(self, target, rec: dict) -> str:
        """The same for the newest training state of the instance: "" when it has none, or every file of it is proven
        to be in Google Drive; else why not."""
        step, rows = self._state_rows(target, str(rec["job"]))
        kept = max(rec.get("drive_states") or [], key=lambda s: s["step"], default=None)
        if not rows or (kept and kept["step"] > step):
            return "the instance did not list a training state it had before" if kept else ""
        files = kept["files"] if kept and kept["step"] == step else {}
        seen = self._drive_seen([e for p, e in files.items() if p in rows and drive_entry(e)])
        return next((why for p, row in rows.items()
                     if (why := drive_verdict(files.get(p), row, seen.get((files.get(p) or {}).get("id"))))), "")

    def drive_meant(self, target, rec: dict, settings: dict) -> set[str]:
        """The files of a run that its rules, or its record, put in Google Drive."""
        out = {*(rec.get("drive_files") or {}), *(rec.get("drive_pending") or {})}
        for kind in drive_kinds(rec, settings):
            out |= {f["path"] for f in self._drive_listing(target, str(rec["job"]), kind)}
        return out

    def drive_fell_back(self, rec: dict, names: list[str], why: str, saved: bool) -> None:
        """Files meant for Google Drive were not proven to be there before a destroy: keep their names for the text after
        the run and, when they were saved on this PC instead (else the instance is kept), say so in an event."""
        self.update_run(rec["key"], lambda r: r.update(drive_missing={"count": len(names),
                                                                      "names": names[:DRIVE_NAMES_KEPT]}))
        if not saved:
            return
        with self.edit() as st:
            self.event(st, "drive_fell_back", instance=self.ids.parse(rec["instance"]), job=rec["job"], run=rec["key"],
                       files=len(names), names=names[:DRIVE_NAMES_KEPT],
                       error=f"Not proven to be in Google Drive ({why}), so saved on this PC before the instance is "
                             f"destroyed: {', '.join(names[:DRIVE_NAMES_KEPT])}"
                             + (f" and {len(names) - DRIVE_NAMES_KEPT} more" if len(names) > DRIVE_NAMES_KEPT else ""))

    def drive_open(self, rec: dict, settings: dict) -> bool:
        """Whether a run has files that were to be saved in Google Drive and are not known to be there: its last upload
        is still to come or was given up, or its newest training state is not there."""
        if rec.get("state") == "running":
            return any(v != "pc" for v in destinations(rec, settings).values())
        files = "drive_final" in rec and not rec.get("drive_done") and bool(drive_kinds(rec, settings))
        return files or self.state_parts(rec, settings)[1]

    def drive_only(self, rec: dict, settings: dict) -> bool:
        """Whether an ended run has nothing to download to this PC because every kind it saves went to Google Drive."""
        to, modes = destinations(rec, settings), {**settings["download"], **(rec.get("download") or {})}
        return bool(rec.get("drive_done")) and not any(
            modes.get(k, "off") != "off" and to.get(k) != "drive" for k in DOWNLOAD_KINDS if k != "states")

    def drive_proven(self, rec: dict) -> None:
        """Every file meant for Google Drive was just proven to be there: what an earlier upload said is over."""
        def change(r):
            r["drive_done"] = self.now()
            for field in ("drive_missing", "drive_error"):
                r.pop(field, None)
        self.update_run(rec["key"], change)

    def not_on_drive(self, rec: dict, settings: dict) -> str:
        """The files of a run that were to be in Google Drive and are not, in words; "" when all are, or none was."""
        left = rec.get("drive_missing")
        if left:
            more = left["count"] - len(left["names"])
            return ", ".join(left["names"]) + (f" and {more} more" if more > 0 else "")
        if drive_kinds(rec, settings) and not rec.get("drive_done") and (rec.get("drive_error") or rec.get("drive_final")):
            return f"files of {rec.get('job')}"
        return ""

    # ---------------------------------------------------------------- changing the downloads folder

    def move_blockers(self, held: bool = False) -> str:
        """Why the downloads folder cannot be changed or moved now ("" when it can): a download is going (an upload to
        Google Drive does not count: it touches no file here). held: the downloads lock is already held by the caller."""
        if any(e.get("state") == "going" and e.get("to") != "drive" for e in (self._downloads(15.0) if held else self.downloads())):
            return "A download is going. Change the folder when it has finished."
        with self.guard:
            if any(m and m[0] in ("pull", "pull_states") for m in self.busy):
                return "A download is going. Change the folder when it has finished."
        return ""

    def plan_pulls_folder(self, text) -> dict:
        """Check a new downloads folder. {"path", "old", "warnings", "files", "bytes", "has_old"}; raises
        storage.StorageError. Nothing is created or changed."""
        old = self.pulls
        new, warnings = storage.validate_root(text, kind="downloads", old=old, default=self.default_pulls(),
                                              trusted=[remote.PULLS])
        files, size = storage.tree_stats(old) if old.is_dir() else (0, 0)
        return {"path": new, "old": old, "warnings": warnings, "files": files, "bytes": size,
                "has_old": storage.has_data(old)}

    @staticmethod
    def _rebase(folder, old, new) -> str | None:
        """folder with the old root's prefix replaced by the new one, None when it is not inside old."""
        try:
            rel = Path(os.path.abspath(str(folder))).relative_to(os.path.abspath(str(old)))
        except ValueError:
            try:
                rel = Path(folder).resolve().relative_to(Path(old).resolve())
            except (ValueError, OSError):
                return None
        return str(Path(new) / rel)

    def _switch_pulls(self, old: Path, new: Path, keep_old: bool, rebase: bool):
        """The function a move calls when the data is safely in `new`: the setting, the roots left behind and (after
        a move) the run records' folders, all under the state lock."""
        def switch():
            with self.edit() as st:
                s = st["settings"]
                if storage.same_path(new, self.default_pulls()):
                    s.pop("pulls_dir", None)
                else:
                    s["pulls_dir"] = str(new)
                roots = [r for r in s.get("pulls_roots") or [] if not storage.same_path(r, new)]
                if keep_old and not storage.same_path(old, self.default_pulls()) \
                        and not storage.same_path(old, remote.PULLS) \
                        and not any(storage.same_path(old, r) for r in roots):
                    roots.append(str(old))
                if roots:
                    s["pulls_roots"] = roots
                else:
                    s.pop("pulls_roots", None)
                if rebase:
                    for path in sorted(self.runs_dir.glob("*.json")) if self.runs_dir.is_dir() else []:
                        rec = self._read_json(path)
                        if isinstance(rec, dict) and rec.get("folder"):
                            moved = self._rebase(rec["folder"], old, new)
                            if moved and moved != rec["folder"]:
                                rec["folder"] = moved
                                self.save_run(rec)
            self._pull_cache = None
        return switch

    def _journal_callbacks(self):
        checked = [False]

        def set_move(journal):
            with self.edit() as st:
                st["settings"]["move"] = journal
            self._pull_cache = None
            if checked[0] or journal.get("phase") != "copying" or journal.get("failed"):
                return
            checked[0] = True
            with self.downloads_lock:  # the journal is in place; a pull publishing its entry now sees it
                blocked = self.move_blockers(held=True)
            if blocked:
                clear_move()
                raise storage.StorageError(blocked)

        def clear_move():
            with self.edit() as st:
                st["settings"].pop("move", None)
            self._pull_cache = None
        return set_move, clear_move

    def apply_pulls_folder(self, text, mode: str = "fresh", progress=None) -> dict:
        """Switch the downloads to the folder `text`. mode "move": the old folder's data goes there; "fresh": the old
        data stays where it is (its runs stay listed and can be opened and removed) and the new folder starts empty.
        Raises storage.StorageError, the setting unchanged, when refused or when a move fails before the switch."""
        with storage.move_guard("downloads"):
            blocked = self.move_blockers()
            if blocked:
                raise storage.StorageError(blocked)
            if self.move_state():
                raise storage.StorageError("An earlier move of the downloads was not finished: resume or cancel it "
                                           "first.")
            plan = self.plan_pulls_folder(text)
            old, new = plan["old"], plan["path"]
            if mode == "move" and plan["has_old"]:
                set_move, clear_move = self._journal_callbacks()
                result = storage.move_folder(old, new, kind="downloads",
                                             switch=self._switch_pulls(old, new, False, True),
                                             set_move=set_move, clear_move=clear_move, progress=progress)
                return {**result, "path": new}
            if plan["has_old"]:
                storage.write_marker(old, "downloads")  # kept as a root the page still reads
            new.mkdir(parents=True, exist_ok=True)
            storage.write_marker(new, "downloads")
            with self.downloads_lock:  # no download can begin between the check and the switch
                blocked = self.move_blockers(held=True)
                if blocked:
                    raise storage.StorageError(blocked)
                self._switch_pulls(old, new, plan["has_old"], False)()
            return {"path": new, "method": "fresh" if plan["has_old"] else "nothing", "files": 0, "bytes": 0,
                    "leftovers": []}

    def resume_pulls_move(self, progress=None) -> dict:
        with storage.move_guard("downloads"):
            journal = self.move_state()
            if not journal:
                raise storage.StorageError("No move to resume.")
            if storage.pid_alive(journal.get("pid")) and int(journal.get("pid") or 0) != os.getpid():
                raise storage.StorageError("That move is still going in another program.")
            old, new = Path(journal["from"]), Path(journal["to"])
            set_move, clear_move = self._journal_callbacks()
            return storage.move_folder(old, new, kind="downloads", switch=self._switch_pulls(old, new, False, True),
                                       set_move=set_move, clear_move=clear_move, journal=journal, progress=progress)

    def cancel_pulls_move(self) -> dict:
        with storage.move_guard("downloads"):
            journal = self.move_state()
            if not journal:
                raise storage.StorageError("No move to cancel.")
            return storage.cancel_move(journal, self._journal_callbacks()[1])

    def stop_run(self, name: str, kill: bool = False, instance=None) -> dict:
        """The WebUI's Stop (or Kill) on the instance that runs this job; name may be an instance id instead. `instance`: only the
        run of this job there, whatever else has its name."""
        st = self.read()
        job = ""
        if instance is None and name in st["instances"]:
            inst = st["instances"][name]
        else:
            runs = self.runs(state="running", instance=instance, **({"job": name} if instance is None else {}))
            rec = next((r for r in runs if instance is None or r.get("job") == name), None)  # (`job` is a pattern: "a [1]" is not one)
            if rec is None:
                raise Refused(f"No running job {name!r} in the fleet.")
            inst = self.instance(rec["instance"])
            job = rec["job"]  # the agent refuses when another job has taken over there
        # no retry on a dropped connection: the Stop may have been delivered, and a second one would hit the next
        # job of that queue (a Kill that worked would be refused as "no job running")
        done = self.remote_for(inst).agent("stop", *(["--kill"] if kill else []), *(["--job", job] if job else []),
                                           retry=False)
        if done.returncode != 0:
            raise Refused((done.stderr or b"").decode("utf-8", "replace").strip() or "stop failed")
        reply = json.loads(done.stdout)
        stopped_job = job or reply.get("job")
        for rec in self.runs(instance=inst["id"], state="running") if stopped_job else []:
            if rec.get("job") == stopped_job:
                self.update_run(rec["key"], lambda r: r.update(stopped_by_user=True))
        return dict(reply, instance=inst["id"])

    def ask_run(self, name: str, what: str, job: str = "") -> dict:
        """Save now or Sample now ("save", "sample") on the instance that runs this job; name may be an instance id
        instead (job: only when that is the one running there). The answer's note says when it is done. Refused when
        the instance said no, remote.Unreachable when its answer was lost."""
        st = self.read()
        if name in st["instances"]:
            inst = st["instances"][name]
        else:
            rec = next(iter(self.runs(state="running", job=name)), None)
            if rec is None:
                raise Refused(f"No running job {name!r} in the fleet.")
            inst, job = self.instance(rec["instance"]), rec["job"]
        done = self.remote_for(inst).agent("ask", what, *(["--job", job] if job else []), retry=False)  # (as stop_run)
        if done.returncode in (remote.SSH_FAILED, remote.TIMED_OUT):  # (it may be there: no word of a refusal)
            why = (done.stderr or b"").decode("utf-8", "replace").strip()
            raise remote.Unreachable(livereq.NO_ANSWER + (f" ({why})" if why else ""))
        if done.returncode != 0:
            raise Refused((done.stderr or b"").decode("utf-8", "replace").strip() or f"{what} now failed")
        return dict(json.loads(done.stdout), instance=inst["id"])

    # ---------------------------------------------------------------- an instance itself: reboot, update, its WebUI

    def _rebooting(self, inst: dict) -> bool:
        reboot = inst.get("rebooting")
        return bool(reboot) and self.now() - reboot.get("since", 0) < REBOOT_GRACE

    def _updating(self, inst: dict, snap: dict | None = None) -> bool:
        """An update going: one this computer started (and has not heard back from), or one the instance reports."""
        mine = inst.get("updating")
        if mine and self.now() - mine.get("since", 0) < UPDATE_STALE:
            return True
        snap = snap or {}
        return snap.get("ok") is not False and (snap.get("update") or {}).get("state") == "running"

    def _note_update(self, st: dict, inst: dict, update: dict, quiet: bool = False) -> None:
        """An update's end, the first time a look or the update's own answer reports it: one event for each."""
        if update.get("state") not in ("done", "failed", "interrupted") or update.get("started") is None:
            return
        if inst.get("update_seen") == update["started"]:
            return
        inst["update_seen"] = update["started"]
        if quiet:  # one that ended before the fleet first looked at this instance
            return
        if update["state"] == "done":
            self.event(st, "instance_updated", instance=self.ids.parse(inst["id"]),
                       version=(update.get("to") or {}).get("version"),
                       was=(update.get("from") or {}).get("version"), note=update.get("note"))
        else:
            self.event(st, "update_failed", instance=self.ids.parse(inst["id"]),
                       error=str(update.get("error") or "it was interrupted before it ended")[-400:])

    @staticmethod
    def _answer(done) -> tuple[dict, str]:
        """A remote command's JSON reply ({} when there is none) and its message, without the agent's [refused]."""
        try:
            reply = json.loads(done.stdout or b"{}")
        except ValueError:
            reply = {}
        message = (done.stderr or b"").decode("utf-8", "replace").strip()
        return (reply if isinstance(reply, dict) else {}), message.removeprefix("[refused] ")

    def _usable(self, iid) -> dict:
        inst = self.instance(iid)
        if inst.get("gone"):
            raise Refused(f"Instance {iid} is {inst.get('status') or 'gone'} on vast.ai.")
        return inst

    def reboot(self, iid, force: bool = False, kill: bool = False) -> dict:
        """Reboot an instance: vast.ai stops and starts its container. Its disk (the install, datasets, models and
        runs) is kept and the GPU stays its own. A run going there is killed without a final save, so that needs kill
        (or force); an update going, a run being sent, a file on its way to Google Drive or a reboot already under way
        need force. The fleet then waits
        for it (REBOOT_GRACE) before an instance out of reach or not running on vast.ai counts as down or gone."""
        iid = str(iid)
        snap = self.snapshots().get(iid) or {}
        running = next(iter(self.runs(instance=iid, state="running")), None)
        job = (running or {}).get("job") or ((snap.get("job") or {}).get("job") if snap.get("job_running") else None)
        # the container's start time, to tell the new one by: only from a recent look (it may have restarted since)
        fresh = snap.get("ok") and self.now() - (snap.get("polled") or 0) < 120
        uploading = self.drive_going(iid)
        with self.edit() as st:  # checked and taken in one go: from here on the queue sends it nothing
            inst = st["instances"].get(iid)
            if inst is None:
                raise Refused(f"Instance {iid} is not in the fleet (see instances).")
            if inst.get("gone"):
                raise Refused(f"Instance {iid} is {inst.get('status') or 'gone'} on vast.ai.")
            if self._rebooting(inst) and not force:
                raise Refused(f"Instance {iid} is already rebooting.")
            if job and not (kill or force):
                raise Refused(f"{job} is running on instance {iid}: a reboot kills it without a final save. Stop the "
                              "run first, or force the reboot.")
            if uploading and not force:
                raise Refused(f"A file of instance {iid} is being saved to Google Drive: wait for it, or force the "
                              "reboot.")
            if self._updating(inst, snap) and not force:
                raise Refused(f"Instance {iid} is updating its RulZ AI Trainer: a reboot now can leave the update half "
                              "done.")
            sending = inst.get("dispatching")
            if sending and self.now() - sending.get("since", 0) < DISPATCH_STALE and not force:
                raise Refused(f"A queued run is being sent to instance {iid} right now: try again in a minute.")
            before = inst.get("rebooting")
            inst["rebooting"] = {"since": self.now(), "booted": snap.get("booted") if fresh else None}
        try:
            said = self.vast("reboot", "instance", iid)
            if "rebooting instance" not in said.lower():  # the CLI says why on stdout and still ends with 0
                raise Refused(f"vast.ai did not reboot instance {iid}: {said.strip()[:300] or 'no answer'}")
        except (Refused, remote.Unreachable) as e:
            with self.edit() as st:
                live = st["instances"].get(iid)
                if live is not None:
                    if before:
                        live["rebooting"] = before
                    else:
                        live.pop("rebooting", None)
            raise Refused(str(e)) from e
        with self.edit() as st:
            live = st["instances"].get(iid)
            if live is not None:
                live["settled"] = self.now()
            self.event(st, "instance_rebooting", instance=self.ids.parse(iid), job=job)
        with self.guard:
            self.remotes.pop(iid, None)  # vast.ai may give it another port when it comes back
        return {"instance": self.ids.parse(iid), "state": "rebooting", "killed": job, "said": said.strip()}

    def check_update(self, iid) -> dict:
        """What an update to the newest RulzTrainer would change on an instance (it fetches the code; nothing on it
        changes). The answer is kept, so the overview can say that a newer version is out."""
        iid = str(iid)
        done = self.remote_for(self._usable(iid)).agent("update", "--check")
        plan, message = self._answer(done)
        if done.returncode != 0 or not plan.get("latest"):
            raise Refused(message or f"The check on instance {iid} failed (exit {done.returncode}).")
        with self.edit() as st:
            live = st["instances"].get(iid)
            if live is not None:
                live["latest"] = {"version": plan["latest"].get("version"), "commit": plan["latest"].get("commit"),
                                  "behind": plan.get("behind"), "of": (plan.get("current") or {}).get("commit"),
                                  "checked": self.now()}
        return plan

    def update_trainer(self, iid, discard: bool = False, force: bool = False, reinstall: bool = False) -> dict:
        """Update an instance's RulzTrainer to the newest and restart its WebUI on it (the agent's update): seconds,
        or minutes when the requirements changed. The queue sends it nothing meanwhile. discard replaces files
        changed there (by rulz_remote.py sync); force updates under a running job."""
        iid = str(iid)
        with self.edit() as st:
            inst = st["instances"].get(iid)
            if inst is None:
                raise Refused(f"Instance {iid} is not in the fleet (see instances).")
            if inst.get("gone"):
                raise Refused(f"Instance {iid} is {inst.get('status') or 'gone'} on vast.ai.")
            if self._rebooting(inst):
                raise Refused(f"Instance {iid} is rebooting: update it once it is back.")
            if self._updating(inst, self.snapshots().get(iid)):
                raise Refused(f"Instance {iid} is already updating.")
            sending = inst.get("dispatching")
            if sending and self.now() - sending.get("since", 0) < DISPATCH_STALE:
                raise Refused(f"A queued run is being sent to instance {iid} right now: try again in a minute.")
            guard = {"since": self.now(), "prior": ((self.snapshots().get(iid) or {}).get("update") or {}).get("started")}
            inst["updating"] = guard
            target = dict(inst)
        flags = [flag for flag, on in (("--discard", discard), ("--force", force), ("--reinstall", reinstall)) if on]
        reply, message, code, settled = {}, "", None, False
        try:
            try:
                target_remote = self.remote_for(target)
                # a cheap first call, reconnecting when the saved route went stale: the update itself is sent once
                # (after a dropped connection it may still be going there), so a 255 from it means just that
                probe = target_remote.run("true", in_folder=False)
                if probe.returncode == remote.SSH_FAILED:
                    raise remote.Unreachable((probe.stderr or b"").decode("utf-8", "replace").strip()
                                             or f"ssh to instance {iid} failed")
            except (remote.Unreachable, SystemExit, OSError, subprocess.SubprocessError) as e:
                message, settled = str(e) or f"Instance {iid} is out of reach.", True  # nothing ran there
            else:
                done = target_remote.agent("update", *flags, retry=False)
                reply, message = self._answer(done)
                code = done.returncode
                settled = code != remote.SSH_FAILED
        finally:  # an answer clears the guard; otherwise (a dropped connection, Ctrl+C) a later look settles it
            with self.edit() as st:
                live = st["instances"].get(iid)
                if live is not None:
                    if settled:
                        live.pop("updating", None)
                    else:
                        live["updating"] = dict(guard, since=self.now(), unsure=True)
                    live["settled"] = self.now()
        if code is None:
            raise Refused(message)
        with self.edit() as st:
            live = st["instances"].get(iid)
            if live is not None:
                self._note_update(st, live, reply)
                now_on = reply.get("to") if reply.get("state") == "done" else \
                    reply.get("current") if reply.get("state") == "current" else None
                if now_on:
                    live["latest"] = {"version": now_on.get("version"), "commit": now_on.get("commit"), "behind": 0,
                                      "of": now_on.get("commit"), "checked": self.now()}
        if code == 0 and reply.get("state") in ("done", "current"):
            return dict(reply, instance=self.ids.parse(iid))
        if code == remote.SSH_FAILED:
            raise Refused(f"Instance {iid} dropped out of reach during the update ({message or 'no answer'}). An "
                          "update that had started goes on there; its card says when it is done.")
        raise Refused(str(reply.get("error") or message or f"The update on instance {iid} failed (exit {code})."))

    def webui_link(self, iid) -> dict:
        """The address of an instance's own WebUI, with the Instance Portal's token in it so the browser is signed in
        (as vast.ai's Open button does). Asked of the instance each time: the token is never kept here."""
        iid = str(iid)
        try:
            info = self.remote_for(self._usable(iid)).agent_json("webui")
        except (SystemExit, ValueError) as e:
            raise Refused(f"Instance {iid} did not say where its WebUI is: {e}") from e
        if not isinstance(info, dict):
            raise Refused(f"Instance {iid} did not say where its WebUI is.")
        port, ip, host_port = info.get("port") or PORTAL_PORT, info.get("ip"), info.get("host_port")
        if not ip or not host_port:  # an older image without vast.ai's variables: the account's listing has them
            try:
                raw = next((i for i in self.list_instances() if str(i.get("id")) == iid), None) or {}
            except (remote.Unreachable, ValueError):
                raw = {}
            mapped = (raw.get("ports") or {}).get(f"{port}/tcp") or []
            ip = ip or str(raw.get("public_ipaddr") or "").strip() or None
            host_port = host_port or (mapped[0].get("HostPort") if mapped and isinstance(mapped[0], dict) else None)
        if not ip or not host_port:
            raise Refused(f"vast.ai maps no public port to instance {iid}'s WebUI (port {port} in the container): "
                          "open it from the instance's Open button on vast.ai instead.")
        return {"instance": self.ids.parse(iid), "url": portal_url(info.get("scheme"), ip, host_port, info.get("path"),
                                                                   info.get("token")),
                "signed_in": bool(info.get("token")), "https": info.get("scheme") == "https",
                "webui_running": info.get("webui_running")}

    # ---------------------------------------------------------------- the loop

    def hold(self) -> bool:
        """Become the one that looks (True when this object is, from now or from before)."""
        if self.ticker is None:
            self.ticker = try_lock(self.home / "tick.lock")
            if self.ticker is not None:
                try:
                    self.recover()
                except BaseException:  # let go (a damaged state file, say), so the next hold recovers first
                    self.ticker.close()
                    self.ticker = None
                    raise
        return self.ticker is not None

    def release(self) -> None:
        if self.ticker is not None:
            self.drain("dispatch")
            self.ticker.close()
            self.ticker = None

    def someone_looks(self) -> bool:
        """Whether a daemon, a wait or a WebUI is doing the looking right now."""
        if self.ticker is not None:
            return True
        probe = try_lock(self.home / "tick.lock")
        if probe is None:
            return True
        probe.close()
        return False

    def active(self, st: dict | None = None) -> bool:
        """Anything to look at: an instance in the fleet, or a run waiting for one."""
        st = st or self.read()
        return bool(st["queue"]["waiting"] or st["queue"]["active"]
                    or any(i.get("enabled", True) for i in st["instances"].values()))

    def tick(self, act: bool = True) -> dict[str, dict]:
        """One look at every instance. act=False only reads and records (runs, events, watches); with act the queue
        moves on and due files are downloaded."""
        self.check_state()  # a damaged state file is "nothing known", never "nothing queued": no look, no ssh
        self.settle_orphans()  # (a run on record as running whose instance left the fleet: no look reaches it)
        st = self.read()
        settings = st["settings"]
        if act and settings.get("auto_discover") and self.now() - st.get("discovered", 0) >= settings["discover_every"]:
            self.discover()
            st = self.read()
        live = [i for i in st["instances"].values() if i.get("enabled", True) and not i.get("gone")]
        snaps = self.poll_all(live)
        with self.edit() as st:
            if act:
                self.settle_uncertain(st, snaps)
            for iid, snap in list(snaps.items()):
                if iid not in st["instances"]:
                    continue
                before = copy.deepcopy(st["instances"][iid])
                try:
                    self.observe(st, st["instances"][iid], snap)
                except (AttributeError, TypeError, ValueError, LookupError, ArithmeticError) as e:
                    # an answer read_snapshot let through: this look failed, and the other instances go on
                    LOG.warning("instance %s: its answer could not be read: %r", iid, e)
                    st["instances"][iid] = before
                    snaps[iid] = {"ok": False, "error": f"its answer could not be read ({type(e).__name__})",
                                  "instance": self.ids.parse(iid), "polled": snap.get("polled")}
                    self.observe(st, before, snaps[iid])
            st["ticked"] = self.now()
            if act:
                self.schedule(st, snaps)
        kept = {k: v for k, v in self.snapshots().items() if k in st["instances"]}
        for iid, snap in snaps.items():
            if snap.get("ok") or iid not in kept:
                kept[iid] = snap
            else:  # out of reach: keep the last good look, marked stale
                kept[iid] = dict(kept[iid], ok=False, error=snap.get("error"), failed=snap.get("polled"))
        self._write_json(self.snaps_file, kept)
        if act:
            self.auto_continue(snaps)
        return snaps

    def auto_continue(self, snaps: dict) -> None:
        st = self.read()
        for rec in self.runs(lost=True):
            iid = str(rec.get("instance"))
            inst, snap = st["instances"].get(iid) or {}, snaps.get(iid) or {}
            if (not rec.get("lost_at") or rec.get("lost_intended") != "running" or
                    not rec.get("auto_continue", self.interruptible(rec)) or rec.get("auto_continued_at") is not None or
                    rec.get("stopped_by_user") or rec.get("continues", 0) >= 3 or rec.get("auto_continue_tries", 0) >= 3 or inst.get("gone") or
                    inst.get("status") != "running" or not snap.get("ok") or snap.get("job_running") or
                    inst.get("dispatching") or inst.get("pending")):
                continue
            try:
                with (self.home.parent / "instance_actions.jsonl").open(encoding="utf-8") as actions:
                    stopped = any(str(a.get("id")) == iid and a.get("action") in ("stop", "destroy") and
                                  a.get("at", 0) >= rec.get("started", rec.get("first_seen", 0))
                                  for a in (json.loads(line) for line in actions))
            except FileNotFoundError:
                stopped = False
            except (OSError, ValueError, TypeError):
                continue  # fail closed if the action history cannot be trusted
            if stopped:
                continue
            if any(e.get("continued_from") == rec["key"] for e in st["queue"]["waiting"] + st["queue"]["active"]) or any(
                    r.get("continued_from") == rec["key"] for r in self.runs()):
                continue
            try:
                status = self.remote_for(inst).agent_json("job", rec["job"])
            except (SystemExit, remote.Unreachable, OSError, ValueError):
                continue
            if not isinstance(status, dict):
                continue
            transient = False
            if (status.get("done") or status.get("error") or
                    not isinstance(status.get("step"), (int, float)) or
                    not isinstance(status.get("total"), (int, float)) or status["step"] >= status["total"]):
                note = "The job is finished, failed, or has no remaining steps."
            else:
                try:
                    self.continue_run(rec["key"])
                    note = None
                except (Refused, SystemExit, remote.Unreachable, OSError, ValueError) as e:
                    note = str(e) or type(e).__name__
                    transient = isinstance(e, (SystemExit, remote.Unreachable, OSError, StateDamaged)) or (
                        isinstance(e, Refused) and isinstance(e.__cause__, (SystemExit, remote.Unreachable, OSError)))
                except (AttributeError, TypeError, LookupError):  # (its list of training states)
                    note = "The instance's answer could not be read."
            def mark(r):
                if transient:
                    r["auto_continue_tries"] = r.get("auto_continue_tries", 0) + 1
                else:
                    r["auto_continued_at"] = self.now()
                if note:
                    r["auto_continue_note"] = note
            self.update_run(rec["key"], mark)

    def step(self, every: float | None = None) -> bool:
        """For a loop: look when this object is the looker, there is something to look at, and a look is due.
        True when it looked. Every loop, looker or not, also sweeps lent Drive copies when that is due."""
        self.sweep_lent_when_due()
        if not self.hold():
            return False
        with self.lock:
            st = self._read()
            problem = self.state_problem
        if problem:  # a damaged state file is "nothing known", never "nothing to look at": say so
            raise StateDamaged(problem)
        if not self.active(st):
            return False
        if self.now() - st.get("ticked", 0) < (every or st["settings"]["poll_every"]):
            return False
        self.tick()
        return True

    def wait(self, reader: str = "cli", kinds=WAIT_KINDS, timeout: float = 0, every: float | None = None,
             sleep=time.sleep) -> list[dict]:
        """Block until an event of these kinds is there that this reader has not been given; [] at the timeout.
        Looks itself while nobody else does."""
        deadline = self.now() + timeout if timeout else None
        while True:
            self.step(every)
            cursor = self.read()["readers"].get(reader, 0)
            fresh = self.events(after=cursor)
            if fresh:
                with self.edit() as st:
                    st["readers"][reader] = fresh[-1]["seq"]
                wanted = [e for e in fresh if e["kind"] in kinds]
                if wanted:
                    return wanted
            if deadline is not None and self.now() >= deadline:
                return []
            sleep(2.0)

    # ---------------------------------------------------------------- views

    def overview(self) -> dict:
        """Every instance with its run, the queue, the watches: what `status` prints and the Fleet tab draws."""
        st, snaps, now = self.read(), self.snapshots(), self.now()
        instances = []
        for iid in sorted(st["instances"], key=self.ids.sort):
            inst, snap = st["instances"][iid], snaps.get(iid) or {}
            job = snap.get("job") or {}
            if inst.get("gone"):
                state = "gone"
            elif not inst.get("enabled", True):
                state = "off"
            elif self._rebooting(inst):
                state = "rebooting"
            elif inst.get("down") or snap.get("ok") is False:
                state = "unreachable"
            elif self._updating(inst, snap):
                state = "updating"
            elif not snap:
                state = "new"
            elif snap.get("job_running"):
                state = "running"
            elif inst.get("dispatching") or (snap.get("queue") or {}).get("waiting"):
                state = "starting"
            else:
                state = "idle"
            line = {"id": self.ids.parse(iid), "label": inst.get("label"), "gpu": inst.get("gpu"),
                    "dph": inst.get("dph"), "state": state, "status": inst.get("status"), "error": inst.get("error"),
                    "accept": inst.get("accept", True), "reserved": inst.get("reserved"),
                    "added": inst.get("added"), "webui_running": snap.get("webui_running"),
                    "disk_free_gb": snap.get("disk_free_gb"), "disk_total_gb": snap.get("disk_total_gb"),
                    "gpus": snap.get("gpus"), "datasets": snap.get("datasets"),
                    "age": round(now - snap["polled"]) if snap.get("polled") else None,
                    "queue": (snap.get("queue") or {}).get("waiting") or None,
                    "queue_stopped": queue_stopped(snap) if state in ("starting", "running", "idle") else None,
                    "trainer": snap.get("trainer") or None, "update": snap.get("update") or None}
            latest, trainer = inst.get("latest") or {}, snap.get("trainer") or {}
            if latest.get("behind") and latest.get("of") and latest.get("of") == trainer.get("commit"):
                line["newer"] = {"version": latest.get("version"), "behind": latest["behind"]}  # from the last check
            if job and state in ("running", "starting", "idle", "updating"):
                line["job"] = {k: job.get(k) for k in ("job", "stage", "step", "total", "loss", "avg_loss", "lr",
                                                       "eta", "elapsed", "error", "done", "last_probe", "step_time",
                                                       "probes_count", "saved_count") if job.get(k) is not None}
                line["job"]["running"] = bool(snap.get("job_running"))
                line["metrics"] = metrics_of(snap, inst.get("dph")) if snap.get("job_running") else None
                line["series"] = snap.get("series")
            instances.append({k: v for k, v in line.items() if v is not None})
        cursor = st["readers"].get("cli", 0)
        return {"looking": self.someone_looks(), "looked": round(now - st["ticked"]) if st.get("ticked") else None,
                "discover_error": st.get("discover_error"), "instances": instances, "queue": self.queue_view(st),
                "watches": [{k: v for k, v in w.items() if k != "seen" and v is not None} for w in st["watches"]],
                "settings": st["settings"], "unread_events": self.count_events(after=cursor, kinds=WAIT_KINDS)}

    def run_line(self, rec: dict) -> dict:
        """A run in a listing."""
        cfg = rec.get("config") or {}
        line = {"key": rec["key"], "job": rec.get("job"), "instance": rec.get("instance"), "gpu": rec.get("gpu"),
                "state": rec.get("state"), "group": rec.get("group"), "step": rec.get("step"),
                "total": rec.get("total"), "avg_loss": rec.get("avg_loss"), "best": rec.get("best"),
                "best_step": rec.get("best_step"), "elapsed": rec.get("elapsed"), "cost": rec.get("cost"),
                "ended": rec.get("ended") or rec.get("modified"), "preset": cfg.get("preset"),
                "optimizer": cfg.get("optimizer"), "learning_rate": cfg.get("learning_rate"),
                "network_type": cfg.get("network_type"), "lora_rank": cfg.get("lora_rank"),
                "downloaded": rec.get("downloaded"), "folder": rec.get("folder"), "error": rec.get("error")}
        return {k: v for k, v in line.items() if v is not None}

    def group(self, name: str) -> dict:
        """A split race's parts side by side, the best likeness first."""
        parts = [self.run_line(r) for r in self.runs(group=name)]
        if not parts:
            raise Refused(f"No runs of a group {name!r} on record yet.")
        parts.sort(key=lambda r: r.get("best") if r.get("best") is not None else float("-inf"), reverse=True)
        waiting = [e["job"] for e in self.read()["queue"]["waiting"] if e.get("group") == name]
        return {"group": name, "leader": parts[0]["job"] if parts[0].get("best") is not None else None,
                "finished": all(p["state"] != "running" for p in parts) and not waiting,
                "waiting": waiting, "parts": parts}

    def set_download(self, modes: dict, every: int | None = None, run: str | None = None,
                     to: dict | None = None) -> dict:
        """Each kind of file's rule (off, end, during), for every run or for one; every: seconds between the
        downloads while a run goes. states=auto removes the stored states rule, so states_mode's rental default
        applies again. to: where a kind is saved, {kind: pc, drive or both}; the kinds that are not in DRIVE_KINDS stay
        on this PC. The answer has the places ("download_to") once one was ever set."""
        bad = [f"{k}={v}" for k, v in modes.items() if k not in DOWNLOAD_KINDS or
               (v not in DOWNLOAD_MODES and not (k == "states" and v == STATES_AUTO))]
        if bad:
            raise Refused(f"Not a download rule: {', '.join(bad)}. Kinds: {', '.join(DOWNLOAD_KINDS)}; "
                          f"rules: {', '.join(DOWNLOAD_MODES)} (states also {STATES_AUTO})")
        to = dict(to or {})
        stay = [k for k in to if k not in DRIVE_KINDS]
        if stay:
            raise Refused(f"Always saved on this PC, or no kind of file: {', '.join(map(str, stay))}. Kinds that can go "
                          f"to Google Drive: {', '.join(DRIVE_KINDS)}.")
        bad = [f"{k}={v}" for k, v in to.items() if not isinstance(v, str) or v not in DESTINATIONS]
        if bad:
            raise Refused(f"Not a place to save to: {', '.join(bad)}. There are: {', '.join(DESTINATIONS)}.")
        if any(v != "pc" for v in to.values()):
            now = destinations(self.find_run(run) if run else None, self.read()["settings"])
            if any(v != "pc" and now[k] == "pc" for k, v in to.items()):  # (one that goes there already is no choice)
                self._need_drive()
        drop = [k for k, v in modes.items() if v == STATES_AUTO]
        modes = {k: v for k, v in modes.items() if v != STATES_AUTO}

        def apply(rules: dict) -> dict:
            rules = {**rules, **modes}
            for k in drop:
                rules.pop(k, None)
            return rules
        if run:
            rec = self.find_run(run)

            def change(r):
                r["download"] = apply(r.get("download") or {})
                if to:
                    r["download_to"] = {**(r.get("download_to") or {}), **to}
            rec = self.update_run(rec["key"], change)
            if to:
                self._drive_moved([rec["key"]])
            return {"run": rec["key"], "download": rec["download"],
                    **({"download_to": rec["download_to"]} if rec.get("download_to") else {})}
        with self.edit() as st:
            st["settings"]["download"] = apply(st["settings"]["download"])
            if to:
                old = st["settings"].get("download_to")
                st["settings"]["download_to"] = {**(old if isinstance(old, dict) else {}), **to}
            if every:
                st["settings"]["download_every"] = max(30, int(every))
            said = {"download": st["settings"]["download"], "every": st["settings"]["download_every"],
                    **({"download_to": destinations(None, st["settings"])} if st["settings"].get("download_to") else {})}
        if to:
            self._drive_moved()
        return said


# ---------------------------------------------------------------- the command line


def show(data) -> None:
    print(json.dumps(data, indent=1, default=str))


def load_config(path: str) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except ValueError:
        pass
    try:
        import yaml
    except ImportError as e:
        raise Refused("Reading a YAML config needs PyYAML here: pip install pyyaml (or give a JSON file).") from e
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise Refused(f"{path} is not a config.")
    return data


def config_from(fleet: Fleet, source: str) -> dict:
    """An earlier run's settings: JOB (the newest run of that name on record) or JOB@INSTANCE (asked there)."""
    job, _, where = source.partition("@")
    if not where:
        rec = next((r for r in fleet.runs(job=job) if r.get("config")), None)
        if rec is not None:
            return rec["config"]
        rec = next(iter(fleet.runs(job=job)), None)
        if rec is None:
            raise Refused(f"No run {job!r} on record: name its instance, {job}@INSTANCE.")
        where = str(rec["instance"])
    try:
        return fleet.remote_for(fleet.instance(where)).agent_json("config", job, "--json")
    except SystemExit as e:
        raise Refused(str(e)) from e


def _unconfirmed_zips(entry: dict, why: str) -> None:
    """Refused for an entry whose settings read a zip dataset (Hugging Face's or Google Drive's) from the instance's own
    datasets folder (entry["hf_zip"], see hf_zip_check) when no dry run confirmed an instance has it; nothing for other
    entries."""
    names = entry.get("hf_zip") or []
    if names:
        raise Refused(f"{entry['job']}: {', '.join(names)} {'is a' if len(names) == 1 else 'are'} zip "
                      f"dataset{'' if len(names) == 1 else 's'} the run reads from the instance's own datasets folder, "
                      f"and no instance confirmed it has {'it' if len(names) == 1 else 'them'} ({why}): send this run "
                      "with Send to vast.ai, or send the dataset's folder from this PC.")


NAME_TRIES = 30  # how many job names check_entries asks an instance about before it gives the refusal back


def free_name_hint(message: str) -> str | None:
    """The free job name an instance's refusal names ("('run_001' is free)"), or None."""
    m = re.search(r"\((['\"])([^'\"]+)\1 is free\)", message or "")
    return m.group(2) if m else None


def name_taken_refusal(message: str) -> bool:
    """Is this refusal of an instance's start about the job name: a run of that name runs or waits there, or its
    folder holds an earlier run's files (rulz_agent.py cmd_start's texts, old installs' included)?"""
    return "is already running or queued" in message or bool(re.search(r"already exists(?::| and holds)", message))


def may_be_renamed(entry: dict) -> bool:
    """May check_entries give this run another job name when its own is taken? Not a run sent with --overwrite (the
    earlier run's folder is moved aside instead), a part of a split race (its name joins it to the other parts), or
    a run that carries on from a training state (it may be the run of that name)."""
    config = entry.get("config") if isinstance(entry.get("config"), dict) else {}
    return not (entry.get("overwrite") or entry.get("group") or entry.get("split")
                or str(config.get("resume_state") or "").strip())


def rename_entry(entry: dict, new: str) -> None:
    """The entry under another job name: its job, its settings' job_name, and the name it came with (renamed_from,
    kept from the first rename)."""
    entry.setdefault("renamed_from", entry["job"])
    entry["job"] = new
    if isinstance(entry.get("config"), dict) and "job_name" in entry["config"]:
        entry["config"] = dict(entry["config"], job_name=new)


# each interval's own steps-or-epochs setting (since 4.149.0) and what a Trainer before it counts that interval in
UNIT_DEFAULTS = {"save_every_unit": "steps", "save_state_every_unit": "steps", "sample_every_unit": "steps",
                 "probe_every_unit": "steps", "training_maps_every_unit": "steps", "region_sweep_every_unit": "epochs"}
UNITS_SINCE = "4.149.0"


def unit_overrides(config) -> list[str]:
    """--set for each interval the run counts otherwise than a Trainer before 4.149.0 would: such a Trainer drops
    the unknown names of a sent config (load_report) and would count the interval in its old unit without a word; an
    explicit --set it refuses instead ("A setting is invalid"), which check_entries turns into "update it first".
    A Trainer from 4.149.0 on takes the same value either way."""
    if not isinstance(config, dict):
        return []
    out = []
    for key, old in UNIT_DEFAULTS.items():
        value = config.get(key)
        if isinstance(value, str) and value != old:
            out += ["--set", f"{key}={value}"]
    return out


def units_refusal(message: str, job: str, iid) -> str:
    """The words for a dry run an older Trainer refused over a unit it does not know, else ""."""
    named = [k for k in UNIT_DEFAULTS if k in message]
    if not named or "invalid" not in message.lower():
        return ""
    return (f"{job} counts an interval in its own unit ({', '.join(named)}), which the Trainer on instance {iid} is "
            f"too old to read (before {UNITS_SINCE}): update it first (GPUs, Update), or count that interval in "
            f"{'epochs' if named == ['region_sweep_every_unit'] else 'steps'}.")


def painted_push(entry: dict) -> list[str]:
    """The names of the folders this run sends whose pictures have ignored areas (ignoremask.py). An older Trainer would
    train the painted parts without a word, so an instance with one refuses the run (rulz_agent.py start). Not the
    regularisation folder, whose masks no version uses."""
    config = entry.get("config")
    reg = config.get("reg_dir") if isinstance(config, dict) else None
    reg = Path(reg).name if isinstance(reg, str) and reg else None
    return [Path(p).name for p in entry.get("push") or [] if isinstance(p, str) and p and not network_path(p)
            and Path(p).name != reg and ignoremask.any_masks(p)]


def check_entries(fleet: Fleet, entries: list[dict], taken=()) -> list[dict]:
    """The trainer's own checks on a reachable instance before anything is queued (start --dry-run). An entry that
    reads a zip dataset from the instance's datasets folder (hf_zip) is refused unless the dry run
    passed (the instance has it).

    Since 4.140.0 a job name that is taken is not refused: the entry is given the next free name (the trainer's own
    numbering, runplan.numbered: run_001, run_002 ...), IN PLACE, before anything is queued, and its plan says so
    ("renamed_from", and a "note" the pages show). Taken: a run of that name waits in the Fleet queue (or is
    an earlier entry of this call), or the one instance the run can go to says a run of that name runs or waits there or its folder holds an
    earlier run's files; the instance is asked again about each new name (NAME_TRIES at most). Not renamed: what
    may_be_renamed names, and a run that several instances could take (another may have the name free, as before).
    taken: more names no new name may be (the sends under way, which are not in the Fleet queue yet)."""
    st = fleet.read()
    held = st.get("queue") or {}
    ours = {e.get("id") for e in entries}
    # (told apart as this PC's folders are told apart on Windows: a run's files are downloaded into one by its name)
    more = {str(n).casefold() for n in taken}
    taken = {str(e.get("job") or "").casefold() for e in (held.get("waiting") or []) + (held.get("active") or [])
             if e.get("id") not in ours}
    plans = []
    for entry in entries:
        may = may_be_renamed(entry)
        came = {k: entry[k] for k in ("job", "config", "renamed_from") if k in entry}
        try:
            plans.append(_checked(fleet, st, entry, taken, may, more))
        except BaseException:  # refused (or the look failed): the entry keeps the name it came with
            entry.pop("renamed_from", None)
            entry.update(came)
            raise
        taken.add(entry["job"].casefold())
    return plans


def _newer_there(fleet: Fleet, pool: list[dict]) -> bool:
    """Is there an instance among these whose Trainer may know ignored areas (by its last look)?"""
    snaps = fleet.snapshots() if pool else {}
    return any((snaps.get(str(i["id"])) or {}).get("ignore_masks") is not False for i in pool)


def _checked(fleet: Fleet, st: dict, entry: dict, taken: set, may: bool, more: set = frozenset()) -> dict:
    """check_entries for one entry: its plan. taken: the names in the Fleet queue and of the entries before it, which
    the entry's own name may not be; more: names a NEW name may not be either (check_entries' taken)."""
    from rulztrainer import runplan

    why = ""
    if entry["job"].casefold() in taken and may:
        why = f"a run called {entry['job']} is already in the Fleet queue"
        rename_entry(entry, next(c for c in runplan.numbered(entry["job"]) if c.casefold() not in taken | more))
    taken = taken | more  # (from here on only new names are picked)
    pool = [i for iid, i in st["instances"].items() if i.get("enabled", True) and not i.get("gone")
            and not i.get("down") and entry.get("instance") in (None, fleet.ids.parse(iid))]

    def said(plan: dict) -> dict:
        """The plan with what happened to the name."""
        if entry.get("renamed_from") and why:
            plan = dict(plan, renamed_from=entry["renamed_from"])
            text = f"named {entry['job']}: {why}"
            plan["note"] = f"{text}. {plan['note']}" if plan.get("note") else text
        return plan

    if not pool:
        _unconfirmed_zips(entry, "no instance in reach to check it on")
        return said({"job": entry["job"], "checked": False, "note": "no instance in reach to check it on"})
    inst = pool[0]
    tries = 0
    while True:
        done = fleet.remote_for(inst).agent(*fleet.start_args(entry, dry_run=True),
                                            config=config_bytes(entry["config"]))
        if done.returncode == 0:
            plan = json.loads(done.stdout)
            return said({"job": entry["job"], "checked": inst["id"], "arch": plan.get("arch"),
                         "steps": plan.get("steps"), "datasets": plan.get("datasets"),
                         "changed": plan.get("changed")})
        message = (done.stderr or b"").decode("utf-8", "replace").strip()
        lacking = [n for n in entry.get("hf_zip") or [] if "Dataset folder not found" in message
                   and re.search(rf"datasets[/\\]{re.escape(n)}(?:[/\\,]|$|\s)", message)]
        if lacking:  # a zip dataset the instance does not have: no push of this computer brings it
            raise Refused(f"{entry['job']} on instance {inst['id']}: " + " ".join(
                f"{n} is a zip dataset that instance does not have: send this run with Send to vast.ai, or send the "
                "dataset's folder from this PC." for n in lacking))
        # the job name is taken on the one instance this run can go to: the next free name, and the instance is
        # asked again (its own free name when it follows the numbering, which skips every taken folder at once)
        if (may and len(pool) == 1 and tries < NAME_TRIES and done.returncode != remote.SSH_FAILED
                and name_taken_refusal(message)):
            tries += 1
            first = entry.get("renamed_from") or entry["job"]
            hint = free_name_hint(message)
            if not (hint and runplan.is_numbered_from(entry["job"], hint) and hint.casefold() not in taken):
                hint = next(c for c in runplan.numbered(entry["job"]) if c.casefold() not in taken)
            why = why or (f"a run called {first} is already running or queued on instance {inst['id']}"
                          if "is already running or queued" in message
                          else f"{first} already has an earlier run's files on instance {inst['id']}")
            rename_entry(entry, hint)
            continue
        # not a reason to refuse: the dataset is pushed at the start, another instance may have the name free, or
        # this one just dropped out of reach
        fine_later = (entry.get("push") and ("Dataset folder not found" in message
                                             or "Regularisation folder not found" in message)) \
            or ("already exists" in message and len(pool) > 1) or done.returncode == remote.SSH_FAILED \
            or (ignoremask.TOO_OLD in message and _newer_there(fleet, pool[1:]))
        if not fine_later:
            raise Refused(units_refusal(message, entry["job"], inst["id"])
                          or f"{entry['job']} on instance {inst['id']}: {message}")
        _unconfirmed_zips(entry, f"instance {inst['id']}: {message[:200]}")
        return said({"job": entry["job"], "checked": inst["id"], "note": message})


def cmd_status(fleet: Fleet, args) -> int:
    if not args.no_poll and not fleet.someone_looks() and fleet.hold():
        try:
            if fleet.read()["settings"].get("auto_discover"):
                fleet.discover()
            fleet.tick(act=False)
        finally:
            fleet.release()
    view = fleet.overview()
    if not args.series:
        for inst in view["instances"]:
            inst.pop("series", None)
            inst.pop("datasets", None)
    show(view)
    return 0


def cmd_instances(fleet: Fleet, args) -> int:
    note = fleet.discover() if args.refresh else ""
    st = fleet.read()
    show({"instances": [{k: v for k, v in inst.items() if k not in ("conn", "pending")}
                        for _, inst in sorted(st["instances"].items(), key=lambda kv: fleet.ids.sort(kv[0]))],
          "ignored": st["ignored"], **({"note": note} if note else {})})
    return 3 if note else 0


def cmd_instance_edit(fleet: Fleet, args) -> int:
    if args.command == "add":
        show(fleet.add_instance(args.id, args.label))
    elif args.command == "remove":
        fleet.remove_instance(args.id)
        show({"removed": args.id})
    else:
        fields = {"enable": {"enabled": True}, "disable": {"enabled": False}, "accept": {"accept": True},
                  "hold": {"accept": False}}[args.command]
        show({k: v for k, v in fleet.set_instance(args.id, **fields).items() if k not in ("conn", "pending")})
    return 0


def cmd_queue(fleet: Fleet, args) -> int:
    action = args.action or "show"
    if action == "add":
        if bool(args.config) == bool(args.base):
            raise Refused("Say what to start from: --config FILE or --from JOB[@INSTANCE] (one of them).")
        config = load_config(args.config) if args.config else config_from(fleet, args.base)
        split = args.split
        if split == -1:  # --split alone: one part per instance in the fleet
            split = len([i for i in fleet.read()["instances"].values() if i.get("enabled", True) and not i.get("gone")])
        download = dict(item.split("=", 1) for item in args.download if "=" in item)
        # a config file is the person's own; a past run's settings were written by the instance (refused, see plan)
        # (a file this computer sent for an earlier run goes along again too, as an optional upload: it is listed)
        wanted = {"job": args.job, "config": config, "sets": args.set, "preset": args.preset,
                  "instance": args.instance, "push": args.push, "download": download, "overwrite": args.overwrite,
                  "split": split, "label": args.label, "local": "upload" if args.config else "refuse",
                  "take_known": True}
        entries = fleet.plan(**wanted)
        uploads = uploads_of(entries, args.push)
        if uploads and not args.upload_local_files:
            raise Refused("This run would upload these from this computer to the instance:\n"
                          + upload_list_text(uploads) + "\nAdd --upload-local-files to send them; nothing was queued.")
        if uploads:  # the flag never stands for a list nobody saw: it is printed before anything is queued
            print("Uploading these from this computer to the instance when the run starts:\n"
                  + upload_list_text(uploads), file=sys.stderr)
        plans = None if args.no_check else check_entries(fleet, entries)
        fleet.enqueue(entries=entries)
        show({"queued": [{"id": e["id"], "job": e["job"], "race_rows": e["race_rows"] or None, "group": e["group"]}
                         for e in entries], "checks": plans, "looking": fleet.someone_looks(),
              "queue": fleet.queue_view(),
              **({"uploads": {"items": uploads, "total": sum(u["size"] for u in uploads)}} if uploads else {})})
        return 0
    if action in ("remove", "move") and not args.id:
        raise Refused(f"queue {action} needs the waiting run's id.")
    show(fleet.queue_view() if action == "show" else fleet.queue_edit(action, args.id or "", args.delta))
    return 0


def cmd_runs(fleet: Fleet, args) -> int:
    recs = fleet.runs(instance=args.instance, state=args.state, job=args.job, group=args.group)
    show([fleet.run_line(r) for r in (recs[:args.last] if args.last > 0 else recs)])
    return 0


def cmd_run(fleet: Fleet, args) -> int:
    rec = fleet.find_run(args.name)
    if args.forget:
        fleet.forget_run(rec["key"])
        show({"forgotten": rec["key"]})
        return 0
    if args.delete:
        show(dict(fleet.delete_run(rec["key"]), deleted=rec["key"]))
        return 0
    if not args.full:
        rec = {k: v for k, v in rec.items() if k not in ("losses", "config", "clock", "clock_racers", "clock_of")}
        rec["probes"] = (rec.get("probes") or [])[-args.probes:] if args.probes > 0 else rec.get("probes")
    show(rec)
    return 0


def cmd_group(fleet: Fleet, args) -> int:
    show(fleet.group(args.name))
    return 0


def cmd_download(fleet: Fleet, args) -> int:
    modes = {}
    for item in args.rules:
        kind, sep, mode = item.partition("=")
        if not sep:
            raise Refused(f"Not KIND=RULE: {item!r}")
        modes[kind] = mode
    to = {}
    for item in args.to:
        kind, sep, where = item.partition("=")
        if not sep:
            raise Refused(f"Not KIND=PLACE: {item!r}")
        to[kind] = where
    if not modes and not to and not args.every:
        st = fleet.read()["settings"]
        show({"download": st["download"], "every": st["download_every"], "kinds": DOWNLOAD_KINDS,
              "rules": DOWNLOAD_MODES, "download_to": destinations(None, st), "places": DESTINATIONS})
        return 0
    show(fleet.set_download(modes, args.every, args.run, to))
    return 0


def cmd_pull(fleet: Fleet, args) -> int:
    rec = fleet.find_run(args.name)
    result = fleet.pull_now(rec["key"], args.what or ["logs"], args.to)
    show(result)
    return 1 if result.get("error") or (result.get("drive") or {}).get("error") else 0


def cmd_watch(fleet: Fleet, args) -> int:
    if args.action == "add":
        if len(args.spec) != 3:
            raise Refused("watch add METRIC above|below VALUE")
        try:
            value = float(args.spec[2])
        except ValueError as e:
            raise Refused(f"Not a number: {args.spec[2]!r}") from e
        show(fleet.add_watch(args.spec[0], args.spec[1], value, job=args.job or "", instance=args.instance,
                             repeat=args.repeat, note=args.note or "", by=args.by or ""))
    elif args.action == "remove":
        if not args.spec:
            raise Refused("watch remove ID (or all)")
        show({"removed": fleet.remove_watch(args.spec[0])})
    else:
        show([{k: v for k, v in w.items() if k != "seen" and v is not None} for w in fleet.read()["watches"]])
    return 0


def cmd_metrics(fleet: Fleet, args) -> int:
    """The numbers a watch can be set on, with each instance's values now."""
    view = fleet.overview()
    snaps, st = fleet.snapshots(), fleet.read()
    show({"metrics": {"run": RUN_METRICS, "last probe": PROBE_METRICS, "machine": MACHINE_METRICS},
          "now": {str(i["id"]): dict(metrics_of(snaps.get(str(i["id"])) or {}, st["instances"][str(i["id"])].get("dph")),
                                     job=(i.get("job") or {}).get("job")) for i in view["instances"]}})
    return 0


def cmd_events(fleet: Fleet, args) -> int:
    show(fleet.events(kinds=args.kind or None, last=args.last))
    return 0


def cmd_wait(fleet: Fleet, args) -> int:
    kinds = tuple(args.on) if args.on else WAIT_KINDS
    if "all" in kinds:
        kinds = EVENT_KINDS
    if not fleet.someone_looks():
        print("[fleet] nobody else is looking: this wait does, until it ends (run `daemon` to keep the queue and "
              "the downloads going between waits)", file=sys.stderr, flush=True)
    try:
        found = fleet.wait(reader=args.reader, kinds=kinds, timeout=args.timeout, every=args.every)
    finally:
        fleet.release()
    show(found)
    return 0 if found else 2


def cmd_daemon(fleet: Fleet, args) -> int:
    if not fleet.hold():
        print("[fleet] another daemon, wait or WebUI is already looking", file=sys.stderr)
        return 1
    print(f"[fleet] looking every {args.every or fleet.read()['settings']['poll_every']} s; Ctrl+C ends it",
          file=sys.stderr, flush=True)
    seen = fleet.read()["seq"]
    # notifications (the WebUI's channels, .rulz_settings.json) without the WebUI; the reader's cursor file keeps
    # the daemon and a running WebUI from sending one event twice
    from rulztrainer import notify, notify_media
    settings_file = HERE.parents[1] / ".rulz_settings.json"
    notifier = notify.Notifier(lambda: notify.load(settings_file))
    reader = notify.FleetEventReader(fleet.home)
    from rulztrainer import jobnotes  # the launcher's job notes: a reader of their own, whether or not a channel exists
    job_notes = jobnotes.FleetNotes(fleet.home)
    try:
        while True:
            fleet.step(args.every)
            for entry in fleet.events(after=seen):
                seen = entry["seq"]
                print(json.dumps(entry, default=str), flush=True)
            try:
                settings = notify.load(settings_file)
                if settings["channels"]:
                    for entry in reader.poll():
                        notifier.post(entry, **notify_media.fleet_media(settings, settings_file, entry, lambda: fleet))
            except Exception as e:  # noqa: BLE001  (a bad channel must not stop the daemon)
                print(f"[fleet] notify: {type(e).__name__}", file=sys.stderr, flush=True)
            job_notes.poll()  # never raises; nothing without the launcher's folder or a Fleet that ran
            time.sleep(1.0)
    except KeyboardInterrupt:
        return 0
    finally:
        fleet.release()


def cmd_tick(fleet: Fleet, args) -> int:
    if not fleet.hold():
        print("[fleet] another daemon, wait or WebUI is already looking", file=sys.stderr)
        return 1
    try:
        snaps = fleet.tick()
        fleet.drain()
    finally:
        fleet.release()
    show({iid: {"ok": s.get("ok"), "job_running": s.get("job_running"), "error": s.get("error")}
          for iid, s in snaps.items()})
    return 0 if all(s.get("ok") for s in snaps.values()) else 3


def cmd_stop(fleet: Fleet, args) -> int:
    show(fleet.stop_run(args.name, args.kill))
    return 0


def cmd_ask(fleet: Fleet, args) -> int:
    show(fleet.ask_run(args.name, args.what))
    return 0


def cmd_continue(fleet: Fleet, args) -> int:
    show(fleet.continue_run(args.run_key, args.instance, args.from_local))
    return 0


def cmd_update(fleet: Fleet, args) -> int:
    if args.check:
        show(fleet.check_update(args.id))
        return 0
    print(f"[fleet] updating instance {args.id}: fetching the newest RulZ AI Trainer, installing what changed, restarting "
          "its WebUI", file=sys.stderr, flush=True)
    show(fleet.update_trainer(args.id, discard=args.discard, force=args.force, reinstall=args.reinstall))
    return 0


def cmd_reboot(fleet: Fleet, args) -> int:
    show(fleet.reboot(args.id, force=args.force, kill=args.kill))
    return 0


def cmd_webui(fleet: Fleet, args) -> int:
    link = fleet.webui_link(args.id)
    if args.open:
        import webbrowser

        webbrowser.open(link["url"])
    show(link)
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--key", help="ssh private key; default: ssh's own choice, or RULZ_VAST_KEY")
    ap.add_argument("--dir", default=os.environ.get("RULZ_VAST_DIR") or remote.REMOTE_DIR,
                    help="the install on the instances")
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name, func, help_=""):
        p = sub.add_parser(name, help=help_ or (func.__doc__ or "").split("\n")[0])
        p.set_defaults(func=func)
        return p

    p = command("status", cmd_status, "every instance with its run, the queue, the watches")
    p.add_argument("--no-poll", action="store_true", help="only what the last look saw")
    p.add_argument("--series", action="store_true", help="with the loss and probe series and the datasets")
    p = command("continue", cmd_continue, "continue an interrupted run")
    p.add_argument("run_key")
    p.add_argument("--instance", type=int)
    p.add_argument("--from-local")
    p = command("instances", cmd_instances, "the fleet's instances")
    p.add_argument("--refresh", action="store_true", help="ask vast.ai first: new instances join, gone ones are marked")
    for name, text in (("add", "take an instance into the fleet"), ("remove", "take it out (its runs stay on record)"),
                       ("enable", "look at it again"), ("disable", "stop looking at it"),
                       ("hold", "keep the queue's runs off it"), ("accept", "let the queue use it again")):
        p = command(name, cmd_instance_edit, text)
        p.add_argument("id")
        if name == "add":
            p.add_argument("--label", default="")
    p = command("queue", cmd_queue, "the fleet's queue: show, add, remove ID, move ID --delta N, pause, resume, clear")
    p.add_argument("action", nargs="?", choices=("show", "add", "remove", "move", "pause", "resume", "clear"))
    p.add_argument("id", nargs="?")
    p.add_argument("--delta", type=int, default=-1, help="move: places down (negative: up)")
    p.add_argument("--job", default="", help="add: the new run's job name")
    p.add_argument("--config", help="add: a local config file (YAML or JSON)")
    p.add_argument("--from", dest="base", metavar="JOB[@INSTANCE]", help="add: an earlier run's settings")
    p.add_argument("--preset", default="")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--instance", type=int, help="add: only this instance may take it")
    p.add_argument("--push", action="append", default=[], metavar="FOLDER",
                   help="add: a local dataset folder to copy to the instance's datasets/ first when it is not there")
    p.add_argument("--download", action="append", default=[], metavar="KIND=RULE",
                   help="add: this run's own download rule (see download)")
    p.add_argument("--split", type=int, nargs="?", const=-1, default=0, metavar="PARTS",
                   help="add: deal a race's configurations over this many instances (alone: one per instance)")
    p.add_argument("--overwrite", action="store_true", help="add: replace an earlier run's folder of that name")
    p.add_argument("--label", default="")
    p.add_argument("--no-check", action="store_true", help="add: skip the trainer's checks on an instance")
    p.add_argument("--upload-local-files", action="store_true",
                   help="add: upload the files of this computer the run names (in a --config file's settings, typed "
                        "with --set, or a models/sent file sent from here before) and the config's regularisation "
                        "folder; without it a run that would upload any is refused with the list. Paths of this "
                        "computer in a past run's settings (--from) are refused, never uploaded")
    p = command("runs", cmd_runs, "every run on record, newest first")
    p.add_argument("--last", type=int, default=30)
    p.add_argument("--state", choices=("running", "done", "error", "ended", "lost"))
    p.add_argument("--job", help="job name, * and ? allowed")
    p.add_argument("--instance", type=int)
    p.add_argument("--group", help="a split race's name")
    p = command("run", cmd_run, "one run on record: its numbers, probes, files")
    p.add_argument("name", help="the run's key, or a job name (its newest run)")
    p.add_argument("--full", action="store_true", help="with its settings and loss series")
    p.add_argument("--probes", type=int, default=8, help="how many of the last probes to show; 0 = all")
    p.add_argument("--forget", action="store_true", help="drop it from the history (downloaded files stay)")
    p.add_argument("--delete", action="store_true",
                   help="drop it from the history and move its downloaded files to the Recycle Bin")
    p = command("group", cmd_group, "a split race's parts side by side, best likeness first")
    p.add_argument("name")
    p = command("download", cmd_download, "each kind of file's download rule: KIND=off|end|during")
    p.add_argument("rules", nargs="*", metavar="KIND=RULE", help=f"kinds: {', '.join(DOWNLOAD_KINDS)}")
    p.add_argument("--every", type=int, help="seconds between downloads while a run goes")
    p.add_argument("--run", help="for this run only")
    p.add_argument("--to", action="append", default=[], metavar="KIND=PLACE",
                   help=f"where a kind is saved: pc, drive (Google Drive, connected on the WebUI's GPUs page) or both; "
                        f"kinds: {', '.join(DRIVE_KINDS)}")
    p = command("pull", cmd_pull, "download a run's files now")
    p.add_argument("name")
    p.add_argument("--what", action="append", choices=tuple(DOWNLOAD_KINDS))
    p.add_argument("--to", choices=tuple(DESTINATIONS), default="pc",
                   help="save them on this PC, in Google Drive (straight from the instance) or both")
    p = command("watch", cmd_watch, "watch add METRIC above|below VALUE; watch list; watch remove ID|all")
    p.add_argument("action", nargs="?", choices=("list", "add", "remove"), default="list")
    p.add_argument("spec", nargs="*")
    p.add_argument("--job", help="only runs with this job name (* and ? allowed)")
    p.add_argument("--instance", type=int)
    p.add_argument("--repeat", action="store_true", help="fire again each time the number comes back to that side")
    p.add_argument("--note", help="carried in the event: what this watch is for")
    p.add_argument("--by", help="who set it")
    command("metrics", cmd_metrics)
    p = command("events", cmd_events, "what happened: watches fired, runs started and ended, dispatches")
    p.add_argument("--last", type=int, default=20)
    p.add_argument("--kind", action="append", choices=EVENT_KINDS)
    p = command("wait", cmd_wait, "block until a watch fires or a run ends; prints the events")
    p.add_argument("--on", action="append", choices=EVENT_KINDS + ("all",), help="repeatable; default: the ones "
                   "that need a look (watch, run_done, run_failed, run_ended, dispatch_failed, ...)")
    p.add_argument("--timeout", type=int, default=0, help="give up after this many seconds (exit 2)")
    p.add_argument("--every", type=int, help="seconds between looks while this wait does the looking")
    p.add_argument("--reader", default="cli", help="whose place in the events to read from")
    p = command("daemon", cmd_daemon, "keep looking: the queue, the downloads and the watches work while this runs")
    p.add_argument("--every", type=int, help="seconds between looks; default: the setting (20)")
    command("tick", cmd_tick, "one look, the queue moved on and due files downloaded")
    p = command("stop", cmd_stop)
    p.add_argument("name", help="a running job's name, or an instance id")
    p.add_argument("--kill", action="store_true", help="kill the process: no final save")
    p = command("ask", cmd_ask, "save the LoRA or render the samples of a running job once, after its current step")
    p.add_argument("what", choices=("save", "sample"))
    p.add_argument("name", help="a running job's name, or an instance id")
    p = command("update", cmd_update, "update an instance's RulZ AI Trainer to the newest and restart its WebUI")
    p.add_argument("id")
    p.add_argument("--check", action="store_true", help="only say what would change (versions, changed files)")
    p.add_argument("--discard", action="store_true",
                   help="replace files changed on the instance (by rulz_remote.py sync) with the newest release's")
    p.add_argument("--force", action="store_true", help="even while a run goes there")
    p.add_argument("--reinstall", action="store_true", help="install the requirements even when they are the same")
    p = command("reboot", cmd_reboot, "reboot an instance: vast.ai stops and starts its container, the disk stays")
    p.add_argument("id")
    p.add_argument("--kill", action="store_true", help="even while a run goes there (it is killed, no final save)")
    p.add_argument("--force", action="store_true",
                   help="whatever goes on there: a run, an update, a run being sent, a reboot under way")
    p = command("webui", cmd_webui, "the address of an instance's own WebUI, with the portal's sign-in token")
    p.add_argument("id")
    p.add_argument("--open", action="store_true", help="open it in this computer's browser")
    return ap


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    fleet = Fleet(key=args.key, folder=args.dir)
    try:
        return args.func(fleet, args)
    except Refused as e:
        print(f"[refused] {e}", file=sys.stderr)
        return 1
    except remote.Unreachable as e:
        print(f"[unreachable] {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
