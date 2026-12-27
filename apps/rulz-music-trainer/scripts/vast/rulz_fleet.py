# Copied from rulztrainer 4.12.2 apps/RulzTrainer/scripts/vast/rulz_fleet.py
# Adapted for RulZ Music Trainer: Send's backend (no tab): MT recognition, MT download kinds, run folders, entry ids
#!/usr/bin/env python3
"""Several vast.ai instances as one fleet, from this computer: watch every instance's run in one place, keep a queue
whose next run goes to the first instance that falls idle, keep every run that was ever seen, download each kind of
file by its own rule, and raise an event when a number crosses a line. For a person at a terminal, for the WebUI's
Fleet tab and for an AI assistant with a shell alike.

    python scripts/vast/rulz_fleet.py instances --refresh       # find the running instances, list them
    python scripts/vast/rulz_fleet.py status                    # every instance, its run, the queue, the watches
    python scripts/vast/rulz_fleet.py queue add --job t1 --from my_lora --set train.steps=300
    python scripts/vast/rulz_fleet.py queue add --config base.yaml --race race.json --split   # MT: one run per instance
    python scripts/vast/rulz_fleet.py download probes=during loras=end --every 300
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
Output is JSON. Exit status: 0 fine, 1 refused, 2 wait timed out, 3 nothing reachable.

MT: in RulZ Music Trainer 0.8.0 this is the backend of Send to vast.ai (no Fleet tab yet): state in ~/.rulz_music_vast,
only instances music_identity recognises join, a sent run downloads into its own run folder in the WebUI's output
folder (<output>/<job>, remote.json beside its files), a run no send started only on request into
<output>/_vast/<instance>/<job>. No probes (RT's likeness metrics) here.
MT 0.9.0: the Fleet tab's backend too. A run queued here (not by a send) reserves its folder in the output folder the
same way (remote.json; record field "own"). Races (MT's model, rulzmusic/race.py) come as plain data from the WebUI
({"name", "setting", "values", "runs": [{"name", "config"}]}, made by rulzmusic/race_plan.py; never imported here):
a whole race is one entry of kind "race" that the agent starts with `start --entry ID --race`; a split race is one
ordinary entry per run (group = the race). The PC's copy of a race is <output>/<race>/remote_race.json, never
race.json; the instance's race.json downloads as remote_race.instance.json beside it. Remove and delete files moves a
run folder to the Recycle Bin (send2trash) only after delete_run's checks."""
from __future__ import annotations

import argparse
import bisect
import copy
import fnmatch
import inspect
import json
import logging
import os
import queue as queue_module
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile  # MT: a race's files are fetched into a folder of the Fleet's own first
import threading
import time
import urllib.parse
import uuid
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _path in (str(HERE),):  # MT: the copies beside this file (no rulztrainer package)
    if _path not in sys.path:
        sys.path.insert(0, _path)

import rulz_remote as remote  # noqa: E402

import _storage as storage  # noqa: E402  (standard library only)  # MT: copy of rulztrainer.storage
import music_identity  # noqa: E402  # MT
from _train_queue import QueueLock  # noqa: E402  (standard library only)  # MT: copy of rulztrainer.train_queue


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


# MT: MT's kinds of a run's files (the agent's files --what): logs = status.json, config.yaml, run_config.json,
# train.log, checkpoints/probes_state.json; samples = samples/**; exports = <name>.safetensors, <name>_peft/**,
# <name>_sa3.safetensors, <name>.NOTICE.txt, <name>.LICENSE.md; checkpoints = checkpoints/checkpoint-*/**
DOWNLOAD_KINDS = {"logs": "Logs and settings", "samples": "Samples", "exports": "Exported LoRA",
                  "checkpoints": "Checkpoints", "delta": "Fine-tune delta"}  # delta = finetune-delta.safetensors (M10)
DOWNLOAD_MODES = {"off": "Never", "end": "When the run ends", "during": "While it runs"}
DEFAULT_SETTINGS = {"poll_every": 20, "download_every": 300, "discover_every": 120, "auto_discover": True,
                    "download": {"logs": "during", "samples": "during", "exports": "end",
                                 "checkpoints": "off", "delta": "off"}}  # MT: MT's defaults (destroy raises "off" to "end")
# what a watch can be set on: a run's numbers (while it runs) and the machine  # MT: no likeness probes
RUN_METRICS = ("loss", "avg_loss", "step", "steps", "eta_seconds", "peak_vram_gb")  # MT: MT's status_brief
PROBE_METRICS = ("drift", "held_out", "wer_change", "pq", "flagged")  # MT: the last probe set's summary (probes.summarize)
MACHINE_METRICS = ("disk_free_gb", "gpu_temp", "gpu_util", "gpu_mem_mb")
METRICS = RUN_METRICS + PROBE_METRICS + MACHINE_METRICS
# the events a wait ends on unless told otherwise: the ones somebody has to look at
WAIT_KINDS = ("watch", "run_done", "run_failed", "run_ended", "run_lost", "dispatch_failed", "instance_down",
              "instance_gone", "download_failed", "queue_empty", "update_failed", "send_failed", "send_alert")
EVENT_KINDS = WAIT_KINDS + ("run_started", "dispatched", "instance_up", "instance_added", "instance_rebooting",
                            "instance_rebooted", "instance_updated", "send_started", "instance_stopped_after_run",
                            "instance_destroyed_after_run", "race_ended")  # MT: race_ended
# a kind of file that is only asked for by name (rulz_send.py's check before a destroy), never a rule of its own
MANUAL_KINDS = ("tree",)
RECENT_KEPT = 30
FILLS_PER_TICK = 3  # runs whose settings and probes are fetched per instance and look
PULL_RETRIES = 5
STALE_DOWNLOAD = 60.0  # a download entry not updated for this long (seconds) has stopped answering
DISPATCH_STALE = 900.0  # a dispatch that has not reported for this long is taken for dead
# a rebooting instance may be out of reach, or not "running" on vast.ai, this long before that counts as usual
REBOOT_GRACE = 900.0
POLL_DEADLINE = 300.0  # seconds one poll_all waits for its looks (a snapshot call times out at 120 s, twice with a retry)
UPDATE_STALE = 3600.0  # an update this computer started and never heard back from is taken for over after this
# an update cut off by a dropped connection that no look has seen begin (the instance writes its record after the
# fetch, which may take up to 300 s) is taken for one that never began after this
UPDATE_SETTLE = 420.0
PORTAL_PORT = music_identity.PORT  # the WebUI's Instance Portal port in the container (the template's PORTAL_CONFIG)  # MT: 7880
RUN_FILE = "remote.json"  # MT: in a sent run's local folder: {"instance", "job", "entry", "send", "label"} (rulz_send)
FOREIGN_DIR = "_vast"  # MT: <output>/_vast/<instance>/<job>: a run no send of this PC started, downloaded on request


def busy_of(snap: dict) -> bool:
    """MT: the agent's one definition of busy (a job, a preparation, an encode, the job lock, an upload or a fetch):
    the snapshot's `busy` ({"busy": bool, "what": [...]}, or a plain bool). A run going counts too."""
    value = (snap or {}).get("busy")
    if isinstance(value, dict):
        value = value.get("busy")
    return bool(value) or bool((snap or {}).get("job_running"))


class Refused(Exception):
    """A request that can't be carried out; its message is the answer."""


class StateDamaged(Refused):
    """MT: the Fleet's state file exists but cannot be read or parsed (and has no good backup): nothing is written."""


LOG = logging.getLogger("rulz_fleet")
STATE_READ_TRIES = 10  # MT: reads of state.json before it counts as damaged (a replace by another process)


def state_shape_ok(data: dict) -> bool:
    """MT (from RT 4.113.1): whether the parts _read fills in have the types it expects (a hand edit or a damaged
    write can leave {"queue": null}: that is a damaged file too, not something to crash on)."""
    kinds = {"instances": dict, "ignored": list, "queue": dict, "watches": list, "settings": dict, "readers": dict,
             "races": dict}  # MT: races too (a damaged backup must not replace them with {})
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


NO_SEND2TRASH = ("Moving files to the Recycle Bin needs the Send2Trash package, which is not installed: run "
                 "pip install -r requirements.txt, or use Forget this run (its files stay).")  # MT


def move_to_recycle_bin(path) -> bool:
    """Move a folder to the Recycle Bin (the system's trash elsewhere) and return True. Raises OSError when it did not
    work, Refused when Send2Trash is missing. MT: send2trash (amendment 8), imported here so the Fleet starts without
    it; nothing is ever removed outright (no fallback)."""
    try:
        from send2trash import send2trash
    except ImportError as e:
        raise Refused(NO_SEND2TRASH) from e
    send2trash(str(Path(path)))
    return True


def network_path(path) -> bool:
    """MT: whether a path lies on a network share: a UNC path, or (Windows) a drive letter whose GetDriveType is
    DRIVE_REMOTE. The Recycle Bin deletes for good there, so delete_run refuses it. A path that cannot be told counts
    as a network path."""
    text = str(path)
    if text.startswith(("\\\\", "//")):
        return True
    if not WINDOWS:
        return False
    try:
        drive = os.path.splitdrive(os.path.abspath(text))[0]
    except (OSError, ValueError):
        return True
    if drive.startswith(("\\\\", "//")):
        return True
    if not drive:
        return False
    try:
        import ctypes

        return ctypes.windll.kernel32.GetDriveTypeW(drive + "\\") == 4  # DRIVE_REMOTE
    except (OSError, AttributeError):
        return True


def is_link(path) -> bool:
    """MT: whether a path is a symbolic link or a junction (or another reparse point), told without following it."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    import stat as stat_module

    if stat_module.S_ISLNK(st.st_mode):
        return True
    return bool(getattr(st, "st_file_attributes", 0) & 0x400)  # FILE_ATTRIBUTE_REPARSE_POINT (a junction)


def own_folder(path) -> bool:
    """MT: a reserved folder this PC may change: a real folder (no link or junction, checked without following),
    not on a network path, whose parent resolves to itself plus its name (<output root>/<job> exactly)."""
    path = Path(path)
    if network_path(path) or is_link(path):
        return False
    try:
        if not os.path.isdir(path):
            return False
        real = path.resolve(strict=True)
        parent = path.parent.resolve(strict=True)
    except (OSError, RuntimeError):
        return False
    return os.path.normcase(str(real)) == os.path.normcase(str(parent / path.name))


JOB_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")  # MT: the agent's and the WebUI's job names
RACE_FILE_PC = "remote_race.json"  # MT: the PC's copy of a race on vast.ai (amendment 9: never race.json here)
RACE_FILE_INSTANCE = "remote_race.instance.json"  # MT: the instance's race.json, downloaded under this name
RACE_FILES = ("race.json", "status.json")  # MT: what a race folder on the instance lists (its runs are own jobs)


def plain_name(name) -> bool:
    """MT: a job, run or race name that is one plain folder name (it becomes a folder here and on the instance)."""
    return isinstance(name, str) and bool(JOB_NAME_RE.fullmatch(name)) and not name.endswith(".")


def race_state_of(line: dict) -> str:
    """MT: a whole race's state for the Fleet from the agent's races line (amendment 3 vocabulary): running while it
    runs; done only when the race is done AND every run is done; error when the runner failed; else ended (stopped,
    cut off, or done with a run that failed or stopped)."""
    state = str((line or {}).get("state") or "")
    if state == "running":
        return "running"
    runs = [r for r in (line or {}).get("runs") or [] if isinstance(r, dict)]
    if state == "done":
        return "done" if runs and all(r.get("state") == "done" for r in runs) else "ended"
    return "error" if state == "error" else "ended"


RACE_FINAL = ("done", "ended", "error", "lost", "removed", "failed")  # MT: a race record's final states
# MT: a whole race that a look shows over with runs still to go (its runner not seen) is settled only when that holds
# this long (a look between two spawns, or one that missed the runner, is no end)
RACE_SETTLE = 300.0
# what vast.ai says of an instance it has lost sight of: the machine may still run (and bill), so its runs are not lost
UNSURE_STATUS = ("offline", "unknown", "", None)


def folder_mb(path) -> float:
    """The size of a folder's files in MB (one decimal)."""
    total = 0
    for here, _, names in os.walk(path):
        for name in names:
            try:
                total += os.path.getsize(os.path.join(here, name))
            except OSError:
                pass
    return round(total / 1e6, 1)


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
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def metrics_of(snap: dict, dollars_per_hour=None) -> dict:
    """The numbers a watch can read from one look at an instance: the machine's always, the run's while one runs."""
    out = {"disk_free_gb": number(snap.get("disk_free_gb"))}
    gpus = snap.get("gpus") or []
    if gpus:
        out["gpu_temp"] = max(g.get("temperature") or 0 for g in gpus)
        out["gpu_util"] = min(g.get("utilization") or 0 for g in gpus)
        out["gpu_mem_mb"] = max(g.get("memory_used_mb") or 0 for g in gpus)
    job = snap.get("job") or {}
    if snap.get("job_running") and job:
        for key in RUN_METRICS:  # MT: MT's numbers (status_brief); steps falls back on RT's total
            out[key] = number(job.get(key))
        if out.get("steps") is None:
            out["steps"] = number(job.get("total"))
        # MT: the last probe set's numbers (job["last_probe"], from probes.summarize); a number the run has not
        # produced stays out, never 0, and "flagged" (a list of memorization hits) is its count
        probe = job.get("last_probe")
        if isinstance(probe, dict):
            for key in PROBE_METRICS:
                value = probe.get(key)
                if isinstance(value, (list, tuple)):
                    value = len(value)
                out[key] = number(value)
    return {k: v for k, v in out.items() if v is not None}


def may_still_run(raw: dict | None) -> bool:
    """MT: whether an instance vast.ai lists as not running may be running all the same: its host is out of vast.ai's
    reach (offline, unless a stop was asked for) or its state is not known. One that is not listed is destroyed."""
    if raw is None or raw.get("actual_status") not in UNSURE_STATUS:
        return False
    return not (raw.get("actual_status") == "offline" and raw.get("intended_status") == "stopped")


def run_key(instance, line: dict) -> str:
    """A run's name in the history: its instance and the trainer's run id (job name and start time), so a job
    name used again is a new run."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", f"{instance}-{line.get('run_id') or line.get('job') or 'job'}")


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


def repoint_dataset(config, name: str, new_name: str):
    """config with its paths into datasets/<name> (as point_at_pushed wrote them) reading datasets/<new_name>."""
    old = f"datasets/{name}"

    def swap(value):
        if isinstance(value, dict):
            return {k: swap(v) for k, v in value.items()}
        if isinstance(value, list):
            return [swap(v) for v in value]
        if isinstance(value, str) and (value == old or value.startswith(old + "/")):
            return f"datasets/{new_name}" + value[len(old):]
        return value

    return swap(config)


def point_at_pushed(config, push) -> dict:
    """A config whose paths into a pushed folder read where the folder lands on the instance: a dataset that is
    C:\\sets\\anna here is datasets/anna there, wherever the settings name it (the dataset, its face references)."""
    roots = [(Path(p).resolve(), Path(p).name) for p in push]

    def swap(value):
        if isinstance(value, dict):
            return {k: swap(v) for k, v in value.items()}
        if isinstance(value, list):
            return [swap(v) for v in value]
        if not isinstance(value, str) or not value or len(value) > 400 or "\n" in value:
            return value
        try:
            path = Path(value).resolve()
        except (OSError, ValueError):
            return value
        for root, name in roots:
            if path == root:
                return f"datasets/{name}"
            if root in path.parents:
                return f"datasets/{name}/{path.relative_to(root).as_posix()}"
        return value

    return swap(config) if roots else config


def with_song_lists(config: dict, push) -> dict:
    """MT 0.29.0: the config with the excluded and trimmed songs of its dataset, when that is a pushed folder: they are in
    the folder's .rulz_dataset.json, which stays here. Lists the config has win. The WebUI's runs get theirs from
    music_plan. Refused when the lists cannot be read or leave no song."""
    where = point_at_pushed(config.get("dataset"), push)
    parts = where.replace("\\", "/").strip("/").split("/") if isinstance(where, str) else []
    folder = next((Path(p) for p in push if parts[:2] == ["datasets", Path(p).name]), None)
    if folder is None or not remote.song_lists_in(folder.joinpath(*parts[2:])):
        return config
    if str(remote.APP) not in sys.path:
        sys.path.append(str(remote.APP))
    try:
        from rulzmusic.runsettings import RunConfig, run_songs
    except ImportError as e:
        raise Refused(f"{folder} has excluded or trimmed songs, and reading them needs PyYAML here: pip install pyyaml") \
            from e
    try:
        songs = run_songs(RunConfig(family=str(config.get("family") or ""), dataset=str(folder.joinpath(*parts[2:])),
                                    output_dir="", exclude=config.get("exclude"), trim=config.get("trim")))
        songs.check()
    except (OSError, ValueError) as e:
        raise Refused(str(e)) from e
    config = {k: v for k, v in config.items() if k not in ("exclude", "trim")}  # empty ones are not sent: see music_plan
    return {**config, **{k: v for k, v in (("exclude", songs.excluded), ("trim", songs.trim)) if v}}


def with_reg_folder(config, push) -> list:
    """The folders to send with a run, its regularisation folder (reg_dir) added: one named by its full path on this
    computer cannot be read on an instance, so it goes to datasets/<name> like a dataset, and point_at_pushed then
    reads it there. Left as it is: a relative reg_dir (a folder the instance has), one that is no folder here, and
    one that is, or lies inside, a folder already being sent."""
    push = list(push)
    reg = config.get("reg_dir") if isinstance(config, dict) else None
    if not isinstance(reg, str) or not reg or not Path(reg).is_absolute() or not Path(reg).is_dir():
        return push
    path = Path(reg).resolve()
    roots = [Path(p).resolve() for p in push]
    if any(path == root or root in path.parents for root in roots):
        return push
    same = [str(p) for p, root in zip(push, roots) if root.name.lower() == path.name.lower()]
    if same:
        raise Refused(f"The regularisation folder {reg} has the same name as a folder being sent ({same[0]}): both "
                      f"would land in datasets/{path.name} on the instance. Rename one of them.")
    return push + [path]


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


RUN_RACY_NS = 200_000_000  # a run file changed in the last 0.2 s is read again next time (see _run_rows)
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
    def __init__(self, home: Path | None = None, pulls: Path | None = None, key: str | None = None,
                 folder: str = remote.REMOTE_DIR, connect=None, list_instances=None, fetch=None, send=None,
                 vast=None, now=time.time, skip_discovery=None):
        self.home = Path(home) if home else remote.STATE / "fleet"
        self._pulls_arg = Path(pulls) if pulls else None
        self._home_given = home is not None
        self._pull_cache: tuple | None = None
        self.key, self.folder, self.now = key, folder, now
        self.connect = connect or self._connect
        self.list_instances = list_instances or remote.list_instances
        self.fetch = fetch or remote.fetch
        self.send = send or remote.send
        self.vast = vast or remote.vastai  # the vastai CLI: its arguments in, its output out
        # skip_discovery(raw instance) -> True: discover() leaves this instance out (see held_back_labels)
        self.skip_discovery = skip_discovery
        self.lock = QueueLock(self.home / "state.lock")
        self.state_file = self.home / "state.json"
        self.bak_file = self.home / "state.json.bak"  # MT: the last good write
        self.state_problem: str | None = None  # MT: set by _read when state.json cannot be read
        self.state_from_bak = False
        self.downloads_file = self.home / "downloads.json"
        self.downloads_lock = QueueLock(self.home / "downloads.lock")
        self.events_file = self.home / "events.jsonl"
        self.snaps_file = self.home / "snapshots.json"
        self.runs_dir = self.home / "runs"
        self._events_index: _EventIndex | None = None  # what events() has read of the file (see events)
        self._events_lock = threading.Lock()
        self._run_files: dict[str, tuple[tuple, str, dict]] = {}  # the run files as last read (see _run_rows)
        self.ticker = None  # the open lock file while this object does the looking
        self.remotes: dict[str, object] = {}
        self.lanes: dict[tuple[str, str], Lane] = {}
        self.busy: set[tuple] = set()  # jobs handed to a lane and not done yet
        self.guard = threading.Lock()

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
        data, from_state = self._settings_state(with_source=True)  # MT (from RT 4.113.1): the backup when damaged
        settings = data.get("settings") if isinstance(data, dict) else None
        found = {k: settings.get(k) for k in ("pulls_dir", "pulls_roots", "move", "output_root")}             if isinstance(settings, dict) else {}  # MT: output_root
        if from_state and time.time() - st.st_mtime > 2:  # MT: never cache what the backup said (keyed on state.json)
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

    def output_root(self) -> Path | None:
        """MT: the WebUI's output folder (settings.output_root, set by a send): sent runs land in <it>/<job>, runs no
        send started in <it>/_vast/<instance>/<job>. None until a send named one."""
        chosen = self._pull_settings().get("output_root")  # MT: read without the lock (callers may hold it)
        return Path(chosen) if isinstance(chosen, str) and chosen else None

    def set_output_root(self, root) -> None:
        """MT: remember the WebUI's output folder (a send's create calls it)."""
        with self.edit() as st:
            st["settings"]["output_root"] = str(Path(root))
        self._pull_cache = None

    def foreign_root(self) -> Path | None:
        """MT: where runs no send of this PC started are downloaded on request: <output root>/_vast."""
        out = self.output_root()
        return out / FOREIGN_DIR if out is not None else None

    def pull_roots(self) -> list[Path]:
        """Every folder this fleet's runs can be in: the current one, remote.PULLS (a process of an older version
        keeps writing there) and the marked folders a "start fresh" left behind. Not a folder moved away from."""
        roots = [self.pulls, self.default_pulls(), remote.PULLS]
        if self.foreign_root() is not None:  # MT: runs no send started, downloaded on request
            roots.append(self.foreign_root())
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

    @staticmethod
    def ours(rec: dict) -> bool:
        """MT: a run (or race) this PC queued: a send's, or one queued on the Fleet tab ("own"). Only these download by
        themselves, into their own reserved folder in the output folder."""
        return bool((rec or {}).get("send") or (rec or {}).get("own"))

    @staticmethod
    def sent_folder_ok(folder, rec: dict) -> bool:
        """MT: a sent run's local folder is trusted when it is named after the job and its remote.json (written by the
        send that started it) names this run's send: a record can only point downloads at a folder its send made.
        0.9.0: a run queued on the Fleet tab ("own") needs a remote.json naming its entry instead."""
        if not folder or not bool((rec or {}).get("send") or (rec or {}).get("own")) \
                or Path(str(folder)).name != str(rec.get("job")):  # MT: ours (a send's or own)
            return False
        try:
            mark = json.loads((Path(folder) / RUN_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(mark, dict) or mark.get("job") != rec.get("job"):
            return False
        if rec.get("send"):
            return mark.get("send") == rec.get("send")
        return bool(rec.get("entry")) and mark.get("entry") == rec.get("entry")  # MT: own

    def pull_folder(self, rec: dict) -> Path:
        """Where a download of this run goes: the run's own folder when it exists inside a trusted root (current,
        default, remote.PULLS or a marked past root), else <current root>/<instance>/<job> (a new run).
        MT: a sent run goes only into its own folder in the output folder (remote.json names its send), never
        anywhere else (Refused when that folder is gone); a run no send started into <output>/_vast/<instance>/<job>."""
        folder = rec.get("folder")
        if self.ours(rec):  # MT: a send's, or one queued on the Fleet tab
            if self.sent_folder_ok(folder, rec):
                return Path(folder)
            raise Refused(f"{rec.get('job')}: its run folder on this PC ({folder or 'none'}) is missing or is not "
                          "this send's (no matching remote.json), so nothing is downloaded.")
        if folder and Path(folder).name == str(rec.get("job")) and self.root_of(folder) is not None \
                and Path(folder).is_dir():
            return Path(folder)
        foreign = self.foreign_root()  # MT
        if foreign is not None:
            return foreign / str(rec["instance"]) / str(rec["job"])
        return self.pulls / str(rec["instance"]) / str(rec["job"])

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

    def _settings_state(self, with_source: bool = False):
        """MT (from RT 4.113.1): the state file as it is, without the lock, for the download-folder settings:
        state.json.bak (the last good write) when state.json is damaged, so a pull never goes to the default folder
        instead of the chosen one."""
        status, data = self._load_state_file(self.state_file)
        from_state = status != "bad"
        if not from_state:
            status, data = self._load_state_file(self.bak_file)
        data = data if status == "ok" and isinstance(data, dict) else {}
        return (data, from_state) if with_source else data

    # ---------------------------------------------------------------- storage

    @staticmethod
    def _load_state_file(path: Path) -> tuple[str, dict | None]:
        """MT: ("missing", None) only when the file is not there (a new, empty state); ("ok", data); ("bad", None)
        when it exists but cannot be read (after a few tries: Windows refuses a read while another process replaces
        the file) or is not a JSON object."""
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
        # MT: only a missing file means "new, empty state". A damaged state.json is replaced by state.json.bak (the
        # last good write) when that parses; when neither does, read() still returns the defaults (for display) but
        # state_problem is set and edit() refuses to write them over the file.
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
        settings = data.setdefault("settings", {})
        for name, default in DEFAULT_SETTINGS.items():
            settings.setdefault(name, copy.deepcopy(default))
        for kind, mode in DEFAULT_SETTINGS["download"].items():
            settings["download"].setdefault(kind, mode)
        data.setdefault("seq", 0)
        data.setdefault("readers", {})
        if not isinstance(data.get("races"), dict):  # MT: races on vast.ai by name (whole and split)
            data["races"] = {}
        return data

    def read(self) -> dict:
        with self.lock:
            return self._read()

    @contextmanager
    def edit(self):
        """The state, read under the lock and written back when the block ends."""
        with self.lock:
            data = self._read()
            if self.state_problem:  # MT: never write defaults over a state file that exists but could not be read
                raise StateDamaged(self.state_problem)
            if self.state_from_bak:  # MT (from RT 4.113.1): keep the damaged file (a copy) before anything acts on
                self._keep_damaged_state()  # the restored state (a dispatch started in the edit, say)
            yield data
            self._write_json(self.state_file, data)
            try:
                self._write_json(self.bak_file, data)  # MT: the last good copy
            except OSError as e:
                LOG.warning("could not write %s: %s", self.bak_file, e)

    def _keep_damaged_state(self) -> None:
        """MT: copy the damaged state.json to state.json.corrupt-<timestamp> (never overwriting an earlier one), once
        per damaged content: an edit that is refused repeats this without a new copy each time."""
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
        """MT: raise StateDamaged when the state file exists but cannot be read (and has no good backup)."""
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
        return self._read_json(self.snaps_file, {}) or {}

    # ---- runs (the history): one file per run

    def run_path(self, key: str) -> Path:
        return self.runs_dir / f"{key}.json"

    def load_run(self, key: str) -> dict | None:
        return self._read_json(self.run_path(key))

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

    def _run_rows(self) -> list[tuple[dict, str, dict | None]]:
        """Every run file as (the fields runs() picks and sorts by, its text, the record when it was parsed just now).
        A file is opened again only when its stamp differs (every write puts a new file in place) or when it was very
        new at the last read, in case a coarse clock hides a second write. A damaged file is never kept."""
        kept, now_kept, out = self._run_files, {}, []  # (swapped whole at the end: threads need no lock)
        for path in self.runs_dir.glob("*.json") if self.runs_dir.is_dir() else []:
            at = time.time_ns()
            try:
                st = os.stat(path)  # (before the read; not a scandir entry's, which has no file index on Windows)
                stamp = (st.st_mtime_ns, st.st_size, st.st_ino, st.st_dev)
            except FileNotFoundError:
                continue
            except OSError:  # (locked for a moment: the read below has its retries, and a run is never left out for it)
                stamp = None
            row = kept.get(path.name)
            if stamp is not None and row is not None and row[0] == stamp:
                now_kept[path.name] = row
                out.append((row[2], row[1], None))
                continue
            text, rec = self._read_run(path)
            if not isinstance(rec, dict) or "key" not in rec:
                continue
            head = {k: rec.get(k) for k in ("instance", "state", "job", "group")}
            head["when"] = rec.get("ended") or rec.get("modified") or rec.get("first_seen") or 0
            if stamp is not None and stamp[2] and at - stamp[0] >= RUN_RACY_NS:
                now_kept[path.name] = (stamp, text, head)
            out.append((head, text, rec))
        self._run_files = now_kept
        return out

    @staticmethod
    def _read_run(path: Path) -> tuple[str, object]:
        """(text, parsed) of a run file, tried as often as _read_json does; ("", None) when it cannot be read."""
        for _ in range(3):
            try:
                text = path.read_text(encoding="utf-8")
                return text, json.loads(text)
            except FileNotFoundError:
                break
            except (OSError, ValueError):
                time.sleep(0.05)
        return "", None

    def runs(self, instance=None, state=None, job: str | None = None, group: str | None = None) -> list[dict]:
        """Every run on record, newest first. Each record is a new dict the caller may change."""
        out = []
        for head, text, rec in self._run_rows():
            if instance is not None and str(head["instance"]) != str(instance):
                continue
            if state and head["state"] != state:
                continue
            if job and not fnmatch.fnmatch(head["job"] or "", job):
                continue
            if group and head["group"] != group:
                continue
            out.append((head["when"], json.loads(text) if rec is None else rec))
        return [rec for _, rec in sorted(out, key=lambda r: r[0], reverse=True)]

    def runs_signature(self) -> list:
        """The record files' names and stamps: differs whenever runs() would, without reading a run."""
        try:
            names = [n for n in os.listdir(self.runs_dir) if n.endswith(".json")]
        except OSError:
            return []
        out = []
        for name in sorted(names):
            try:
                st = os.stat(self.runs_dir / name)
            except FileNotFoundError:  # (gone since the listing)
                continue
            except OSError:
                out.append((name, None))
                continue
            out.append((name, st.st_mtime_ns, st.st_size, st.st_ino))
        return out

    def find_run(self, name: str) -> dict:
        """A run by its key, or the newest one with that job name."""
        rec = self.load_run(name)
        if rec is None:
            rec = next(iter(self.runs(job=name)), None)
        if rec is None:
            raise Refused(f"No run {name!r} on record (see runs).")
        return rec

    def forget_run(self, key: str) -> None:
        """Drop a run from the history. Its downloaded files stay."""
        rec = self._settle_orphan(self.find_run(key))  # MT
        if rec.get("state") == "running":
            raise Refused("That run is still going.")
        self._forget_hold(rec)  # MT
        self.run_path(rec["key"]).unlink(missing_ok=True)  # MT: never a file of it, here or on the instance
        self._mark_fetched(rec)

    def _settle_orphan(self, rec: dict) -> dict:
        """MT: a run on record as running whose instance is not in the fleet: nothing looks at it any more, so vast.ai
        is asked (discover closes it when the instance does not run). One that still runs is refused: it may train."""
        if rec.get("state") != "running" or str(rec.get("instance")) in self.read()["instances"]:
            return rec
        self.discover()
        rec = self.load_run(rec["key"]) or rec
        if rec.get("state") == "running":
            raise Refused(f"{rec.get('job')}: instance {rec.get('instance')} is not in the fleet, and as far as vast.ai "
                          "says the run may still be going there. Add the instance again to follow or stop it.")
        return rec

    def _forget_hold(self, rec: dict) -> None:
        """MT (amendment 1): a run's record stays while its final download is due or going, and while its race is
        not over (the after-run checks read it)."""
        job = rec.get("job")
        if rec.get("final_pull") or self.downloading(rec["key"]):
            raise Refused(f"{job}: its last download is still due or going; it can be forgotten once that is over.")
        race = self.read()["races"].get(rec.get("race") or "") if rec.get("race") else None
        if race is not None and rec.get("entry") in race.get("entries", []) and race.get("state") not in RACE_FINAL:
            raise Refused(f"{job}: its race {race['name']} is not over yet; it can be forgotten once the race is.")

    def _mark_fetched(self, rec: dict) -> None:
        """MT: a forgotten run of a race counts as fetched (race_final, and no record is made for it again)."""
        if not rec.get("race"):
            return
        with self.edit() as st:
            race = st["races"].get(rec["race"])
            if race is not None and rec.get("entry") in race.get("entries", []):
                for run in race["runs"]:
                    if run["name"] == rec.get("job"):
                        run["fetched"] = True

    def run_folder(self, rec: dict) -> Path | None:
        """The run's downloaded folder when it lies strictly inside one of the downloads roots (the current one,
        remote.PULLS, a marked folder left behind by a "start fresh"), else None (a record can only point at files
        this fleet downloaded)."""
        folder = rec.get("folder")
        if not folder:
            return None
        try:
            return Path(folder).resolve() if self.root_of(folder) is not None else None
        except (OSError, ValueError):
            return None

    def downloading(self, key: str) -> bool:
        """Whether a download of this run is going now (here or in another program)."""
        with self.guard:
            if ("pull", key) in self.busy:
                return True
        return any(e.get("run") == key and e.get("state") == "going" for e in self.downloads())

    def delete_check(self, rec: dict) -> Path | None:
        """MT (amendment 8): the run folder Remove and delete files may move to the Recycle Bin, None when the record
        names no folder or the folder is not there (then only the record goes). Refused, nothing touched, unless
        every check holds: the run is not running and no download of it goes; the folder and the output folder are
        not on a network path (UNC, or a mapped drive Windows calls remote: the Recycle Bin deletes for good there);
        the folder, with links and junctions resolved, is exactly <output folder>/<job> and is no link itself; and
        its remote.json names this run's job and instance (and its entry when the record has one). A run no send of
        this PC started (no remote.json) can only be forgotten."""
        job = str(rec.get("job") or "")
        only_forget = "only Forget this run is possible (its files stay)."
        if rec.get("state") == "running":
            raise Refused(f"{job}: that run is still going.")
        if self.downloading(rec["key"]):
            raise Refused(f"{job}: a download of this run is going; wait for it to finish.")
        folder = rec.get("folder")
        if not folder:
            return None
        root = self.output_root()
        if root is None:
            raise Refused(f"{job}: the output folder is not known here, so {only_forget}")
        if network_path(folder) or network_path(root):
            raise Refused(f"{job}: its folder {folder} is on a network drive, where the Recycle Bin deletes for good, "
                          f"so {only_forget}")
        path = Path(folder)
        if is_link(path):  # MT: before anything that follows it (a junction to a share would be contacted)
            raise Refused(f"{job}: its folder {folder} is a link or junction, so {only_forget}")
        try:
            os.lstat(path)
        except FileNotFoundError:
            return None
        except OSError as e:
            raise Refused(f"{job}: its folder {folder} could not be checked ({type(e).__name__}), so {only_forget}") from e
        try:
            real, base = path.resolve(strict=True), root.resolve(strict=True)
        except (OSError, ValueError, RuntimeError) as e:
            raise Refused(f"{job}: its folder {folder} could not be checked ({type(e).__name__}), so {only_forget}") from e
        if network_path(real):
            raise Refused(f"{job}: its folder {folder} leads to a network drive, so {only_forget}")
        if not plain_name(job) or os.path.normcase(str(real)) != os.path.normcase(str(base / job)):
            raise Refused(f"{job}: its folder {folder} is not {base / job} in the output folder, so {only_forget}")
        try:
            mark = json.loads((real / RUN_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            mark = None
        if not isinstance(mark, dict) or mark.get("job") != job or str(mark.get("instance")) != str(rec.get("instance")) \
                or (rec.get("entry") and mark.get("entry") != rec.get("entry")):
            raise Refused(f"{job}: its folder {real} has no {RUN_FILE} naming this run and instance {rec.get('instance')}, "
                          f"so {only_forget}")
        return real

    def delete_run(self, key: str) -> dict:
        """Drop a run from the history and move its downloaded folder to the Recycle Bin (not on the instance: nothing
        there is ever deleted).

        MT (amendment 8): only after delete_check's checks (refused, the record kept, otherwise). Refused when
        Send2Trash is missing or the bin move fails (the record stays then). A record without a folder, or whose folder
        is gone, just drops the record ("folder" None). Nothing else is removed (no empty parent folder either)."""
        rec = self._settle_orphan(self.find_run(key))  # MT
        if rec.get("state") != "running":
            self._forget_hold(rec)  # MT (amendment 1): a race not over, or a last download due, keeps the record
        folder = self.delete_check(rec)
        result: dict = {"job": rec.get("job"), "mb": 0.0, "folder": None, "binned": False}
        if folder is not None:
            result["folder"] = str(folder)
            result["mb"] = folder_mb(folder)
            try:
                result["binned"] = bool(move_to_recycle_bin(folder))
            except OSError as e:
                raise Refused(f"{rec.get('job')}: its files could not be moved to the Recycle Bin ({e}). The run stays "
                              "listed.") from e
        self.run_path(rec["key"]).unlink(missing_ok=True)
        self._mark_fetched(rec)
        return result

    # ---------------------------------------------------------------- instances

    def _connect(self, inst: dict):
        return remote.Remote(int(inst["id"]), self.key, self.folder, conn=inst.get("conn"), remember=False)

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

    @staticmethod
    def rt_of(raw: dict) -> bool:
        """MT (amendment 2): an instance RulZ AI Trainer takes as its own (its marks, none of ours): MT may run there
        (installed beside), but the Fleet never reboots it."""
        image = (str(raw.get("image_uuid") or "") + " " + str(raw.get("image") or "")).strip()
        return not remote.is_music(raw) and music_identity.is_rulz_trainer_marks(
            raw.get("extra_env"), image, str(raw.get("label") or ""))

    def add_instance(self, iid, label: str = "", rt: bool | None = None) -> dict:
        """Take an instance into the fleet by its vast.ai id. MT: rt=True (a send says the instance is RulZ AI
        Trainer's) or RT's marks in vast.ai's listing mark it "rt"; when the listing cannot be read and nobody said,
        "rt" stays unknown (reboot then asks vast.ai again, and refuses when it cannot)."""
        try:
            iid = str(int(iid))
        except (TypeError, ValueError):
            raise Refused(f"Not an instance id (a number): {iid}") from None
        try:
            listed = {str(i.get("id")): i for i in self.list_instances()}
        except remote.Unreachable:
            listed = {}
        raw = listed.get(iid) or {}
        with self.edit() as st:
            st["ignored"] = [x for x in st["ignored"] if x != iid]
            inst = st["instances"].setdefault(iid, {"id": int(iid), "enabled": True, "added": self.now()})
            inst.update({k: v for k, v in (("gpu", raw.get("gpu_name")), ("dph", raw.get("dph_total")),
                                           ("status", raw.get("actual_status")), ("label", label or None))
                         if v is not None})
            if rt or (raw and self.rt_of(raw)):  # MT
                inst["rt"] = True
            elif raw and not inst.get("rt"):
                inst["rt"] = False
            inst.pop("gone", None)
            return dict(inst)

    def remove_instance(self, iid) -> None:
        """Take an instance out of the fleet (its runs stay on record). Discovery leaves it out from then on.
        MT: refused while something there still needs the looks: a run or race going (it trains and bills, and its end
        would never be seen), one being sent, one whose start was not answered, or a last download due. vast.ai is
        asked first whether the instance still runs, and the instance itself when no tick would settle it. On an
        instance that is gone a due download is given up (asked for again if it ever comes back)."""
        iid, unasked = str(iid), ""
        if self._needs_looks(self.read(), iid):
            unasked = self.discover()
            self._look_before_leaving(iid)
        with self.edit() as st:
            inst = st["instances"].get(iid)
            if inst is None:
                raise Refused(f"Instance {iid} is not in the fleet.")
            why = self._needs_looks(st, iid)
            if why:
                raise Refused(f"Instance {iid} stays in the fleet: {why}."
                              + (f" (vast.ai could not be asked about it: {unasked})" if unasked else ""))
            self._lose_runs(st, iid, "no longer in the fleet", for_good=True)
            st["instances"].pop(iid)
            st["ignored"] = sorted(set(st["ignored"]) | {iid})
        with self.guard:
            self.remotes.pop(iid, None)

    def _look_before_leaving(self, iid: str) -> None:
        """MT: one look at an instance about to leave the fleet: no tick looks at one that is switched off, and an
        unanswered start is settled by it (found there, or not there: the run is then free for any instance)."""
        st = self.read()
        inst = st["instances"].get(iid)
        if inst is None or inst.get("gone") or not (self._held_by(st, iid) or not inst.get("enabled", True)):
            return
        snap = self.poll_all([inst])[iid]
        with self.edit() as st:
            if iid not in st["instances"]:
                return
            self.settle_uncertain(st, {iid: snap})
            self.observe(st, st["instances"][iid], snap)
            if snap.get("ok") and snap["polled"] >= st["instances"][iid].get("settled", 0):  # no start since the look
                for entry in self._held_by(st, iid):
                    entry.pop("uncertain", None)
                    entry.pop("uncertain_at", None)

    @staticmethod
    def _held_by(st: dict, iid: str) -> list[dict]:
        """MT: the waiting runs whose start on this instance was not answered: they may be going there."""
        return [e for e in st["queue"]["waiting"] if e.get("uncertain") == iid]

    @staticmethod
    def _surely_gone(inst: dict) -> bool:
        """MT: whether nothing can be going on an instance: vast.ai says it is stopped or destroyed. Not when it only
        lost sight of it ("unsure", see may_still_run)."""
        return bool(inst.get("gone")) and not inst.get("unsure")

    def _needs_looks(self, st: dict, iid: str) -> str:
        """MT: why an instance cannot leave the fleet now, and what to do about it ("" when it can)."""
        inst = st["instances"].get(iid) or {}
        recs = self.runs(instance=iid)
        races = [r for r in st["races"].values() if not r.get("split") and str(r.get("instance")) == iid]
        silent = "the instance does not answer. Wait until it does, or stop or destroy it on vast.ai" \
            if inst.get("gone") or inst.get("down") else ""
        going = [r["name"] for r in races if r.get("state") == "running"] + \
            [r["job"] for r in recs if r.get("state") == "running"] + list(self._unseen(st, iid, recs))
        if going:
            return f"{going[0]} is still going there" + (
                f" as far as is known, and {silent}" if silent else ". Stop it first, or wait for its end")
        held = self._held_by(st, iid)
        if held and not self._surely_gone(inst):
            return (f"the start of {held[0]['job']} there was not answered, so it may be going there. Wait until the "
                    "instance answers, stop or destroy it on vast.ai, or take the run out of the queue first")
        sending = inst.get("dispatching")
        if sending and self.now() - sending.get("since", 0) < DISPATCH_STALE:
            return "a queued run is being sent to it right now, try again when it has started"
        active = next((e for e in st["queue"]["active"] if str(e.get("sent_to")) == iid), None)
        if active and not self._surely_gone(inst):  # a long upload; recover() settles one whose looker died
            return f"{active['job']} is being sent to it, try again when it has started"
        due = [r.get("job") or r.get("name") for r in recs + races if r.get("final_pull")]
        if due and not inst.get("gone"):
            why = f"the last download of {due[0]} is still due"
            if silent:
                return f"{why}, and {silent}"
            if not inst.get("enabled", True):
                return (f"{why}, and the instance is switched off. Switch it on again for the download "
                        f"(rulz_fleet.py enable {iid}), or stop or destroy it on vast.ai")
            return why
        return ""

    def set_instance(self, iid, **fields) -> dict:
        with self.edit() as st:
            inst = st["instances"].get(str(iid))
            if inst is None:
                raise Refused(f"Instance {iid} is not in the fleet.")
            inst.update(fields)
            return dict(inst)

    def discover(self) -> str:
        """Ask vast.ai which instances are running: new RulzTrainer ones join the fleet, ones that stopped or were
        destroyed are marked gone (and their runs lost; MT: not while vast.ai only lost sight of the instance, see
        may_still_run). Returns "" or why vast could not be asked."""
        try:
            listed = {str(i.get("id")): i for i in self.list_instances()}
        except remote.Unreachable as e:
            with self.edit() as st:
                st["discovered"] = self.now()
                st["discover_error"] = str(e)
            return str(e)
        running = [i for i in listed.values() if i.get("actual_status") == "running" and not self._held_back(i)]
        joining = {str(i["id"]) for i in running if remote.is_music(i)}  # MT: ours only, no "or running" fallback
        with self.edit() as st:
            st["discovered"] = self.now()
            st.pop("discover_error", None)
            for iid in sorted(joining - set(st["instances"]) - set(st["ignored"])):
                st["instances"][iid] = {"id": int(iid), "enabled": True, "added": self.now(), "auto": True}
                self.event(st, "instance_added", instance=int(iid), gpu=listed[iid].get("gpu_name"))
            for iid, inst in st["instances"].items():
                raw = listed.get(iid)
                status = raw.get("actual_status") if raw else "destroyed"
                if raw:
                    inst.update(gpu=raw.get("gpu_name"), dph=raw.get("dph_total"))
                    if self.rt_of(raw):  # MT: RulZ AI Trainer's marks: never rebooted from here (amendment 2)
                        inst["rt"] = True
                    elif "rt" not in inst:
                        inst["rt"] = False
                inst["status"] = status
                if status == "running":
                    inst.pop("gone", None)
                    inst.pop("unsure", None)  # MT
                elif self._rebooting(inst):
                    pass  # stopping and starting again: not gone
                else:
                    if not inst.get("gone"):
                        inst["gone"] = self.now()
                        self.event(st, "instance_gone", instance=int(iid), status=status)
                        with self.guard:
                            self.remotes.pop(iid, None)
                    inst["unsure"] = may_still_run(raw)  # MT: at each look (an offline one may turn out destroyed)
                    if not inst["unsure"]:
                        self._lose_runs(st, iid, status, for_good=raw is None)
            # MT: runs and races left open on instances that are not in the fleet
            left = {str(r.get("instance")) for r in self.runs() if r.get("state") == "running" or r.get("final_pull")}
            left |= {str(r.get("instance")) for r in st["races"].values() if not r.get("split")
                     and r.get("instance") is not None and (r.get("state") == "running" or r.get("final_pull"))}
            for iid in sorted(left - set(st["instances"])):
                raw = listed.get(iid)
                if (raw or {}).get("actual_status") != "running" and not may_still_run(raw):
                    self._lose_runs(st, iid, raw.get("actual_status") if raw else "destroyed", for_good=True)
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

    def _unseen(self, st: dict, iid: str, recs: list[dict]) -> dict[str, dict]:
        """MT: the runs started on an instance that no look has shown yet (its "pending" rows without a record), by job
        name. Not a whole race's: its own record says what became of them."""
        have = {(r.get("job"), r.get("entry")) for r in recs}
        rows = (st["instances"].get(iid) or {}).get("pending") or {}
        return {job: row for job, row in rows.items() if (job, row.get("entry")) not in have
                and (st["races"].get(row.get("race") or "") or {"split": True}).get("split")}

    def _lose_runs(self, st: dict, iid: str, status: str, for_good: bool = False) -> None:
        """Close what was going on an instance that does not run any more. MT: with for_good (destroyed, or taken out
        of the fleet) its last downloads still due are given up too: a stopped instance may come back, and keeps them
        due. "pull_lost" has observe() ask for them again should the instance show the run after all."""
        inst, recs = st["instances"].get(iid) or {}, self.runs(instance=iid)
        for job, row in self._unseen(st, iid, recs).items():  # MT: started, and gone before a look showed it
            rec = {"key": run_key(iid, {"run_id": f"{job}-{row.get('entry')}"}), "instance": int(iid), "job": job,
                   "run_id": None, "gpu": inst.get("gpu"), "dph": inst.get("dph"), "first_seen": self.now(),
                   "state": "running", **row}
            inst["pending"].pop(job)
            recs.append(rec)
        given_up = f"the instance is {status}: the last download could not be made"
        for rec in recs:
            if rec.get("state") == "running":
                rec.update(state="lost", ended=self.now(), final_pull=False,
                           error=rec.get("error") or f"the instance is {status}")
                self.save_run(rec)
                self.event(st, "run_lost", instance=int(iid), job=rec["job"], run=rec["key"], step=rec.get("step"))
            elif for_good and rec.get("final_pull"):  # MT
                rec.update(final_pull=False, pull_lost=True, pull_error=given_up)
                self.save_run(rec)
        for race in st["races"].values():
            if race.get("split"):  # MT: its runs there are lost with their records; it ends when none is left to run
                if any(str(r.get("instance")) == str(iid) for r in race["runs"]) and race.get("state") not in RACE_FINAL:
                    self._split_states(st, race)
                    self._race_file(race)
            elif str(race.get("instance")) != str(iid):
                continue
            elif race.get("state") == "running":  # MT: a whole race on that instance is lost with it
                race.update(state="lost", ended=self.now(), final_pull=False, error=f"the instance is {status}")
                for run in race["runs"]:
                    if run.get("state") in ("pending", "running", None):
                        run["state"] = "lost"
                self.event(st, "race_ended", instance=int(iid), race=race["name"], state="lost")
                self._race_file(race)
            elif for_good and race.get("final_pull"):
                race.update(final_pull=False, pull_lost=True, pull_error=given_up)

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
            snap = dict(json.loads(done.stdout), ok=True)
        except (remote.Unreachable, Refused, SystemExit, ValueError, OSError, subprocess.SubprocessError) as e:
            snap = {"ok": False, "error": str(e)[:300] or type(e).__name__}
            with self.guard:
                self.remotes.pop(str(inst["id"]), None)  # the next look finds the route again
        snap.update(instance=int(inst["id"]), polled=started)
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
            snaps.setdefault(str(inst["id"]), {"ok": False, "instance": int(inst["id"]), "polled": self.now(),
                                               "error": f"no answer within {POLL_DEADLINE:g} s"})
        return dict(snaps)

    @staticmethod
    def _record_of(known: dict[str, dict], iid: str, line: dict) -> tuple[str, dict | None]:
        """MT: (key, record or None) of a job line. The trainer writes its run id some seconds after the start (its
        status.json; the line shows the run by its remote_entry.json until then), so a record made before that keeps
        its key and is found again by its run id, or by its queue entry while one of the two has no run id."""
        key, job, rid, entry = run_key(iid, line), line.get("job"), line.get("run_id"), line.get("entry")
        same = [r for r in known.values() if r.get("job") == job]
        rec = next((r for r in same if rid and r.get("run_id") == rid), None) or next(
            (r for r in same if entry and r.get("entry") == entry and not (rid and r.get("run_id"))), None)
        if rec is None and key in known:
            rec = known[key]
            if entry and rec.get("entry") and rec["entry"] != entry:  # an earlier run of that name took the key
                key, rec = run_key(iid, {"run_id": f"{job}-{entry}"}), None
        return (rec["key"] if rec is not None else key), rec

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
                self.event(st, "instance_down", instance=int(iid), error=snap.get("error"))
            return
        rebooted = False
        if reboot:  # back: its container started anew, or (when that can't be told) it was seen out of reach since
            was, booted = reboot.get("booted"), snap.get("booted")
            anew = abs(float(booted) - float(was)) > 5 if was and booted else reboot.get("down_seen")
            if anew:
                inst.pop("rebooting", None)
                rebooted = True
                self.event(st, "instance_rebooted", instance=int(iid))
        if inst.pop("down", None):
            inst.pop("error", None)
            if not rebooted:
                self.event(st, "instance_up", instance=int(iid))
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
        race_names = {str(r.get("name")) for r in snap.get("races") or [] if isinstance(r, dict)}  # MT
        for line in snap.get("jobs") or []:
            job_name = str(line.get("job") or "")
            if not job_name or job_name in (".", "..") or Path(job_name).name != job_name:
                continue  # not a plain folder name: never a run of ours (its files would land outside its folder)
            if job_name in race_names:
                continue  # MT: a race folder is no run (its runs are their own jobs)
            key, rec = self._record_of(known, iid, line)  # MT
            if key in seen:
                continue
            seen.add(key)
            state = line.get("state") or "ended"
            if rec is None:  # MT: a race's run recorded from its reserved name before a look showed it as a job
                rec = next((r for r in known.values() if r.get("synthetic") and r.get("job") == job_name), None)
                if rec is not None:
                    key = rec["key"]
                    seen.add(key)
                    rec["run_id"] = rec.get("run_id") or line.get("run_id")
            before = json.dumps(rec, sort_keys=True, default=str) if rec else ""
            if rec is not None:  # MT
                if line.get("run_id") and not rec.get("run_id"):
                    rec.update(run_id=line["run_id"], fill=True)
                if rec.pop("pull_lost", None):  # its last download was given up: the instance is here after all
                    rec.update(final_pull=self.ours(rec), pull_fails=0)
                waiting = (inst.get("pending") or {}).get(job_name)
                if waiting and waiting.get("entry") == rec.get("entry"):  # on record already
                    inst["pending"].pop(job_name)
            if rec is None:
                # a finished run nobody saw running: there before this instance was first looked at (taken into the
                # history as it is), or started and ended between two looks (a run like any other: it is closed)
                ours = first_look is False or line.get("job") in (inst.get("pending") or {})
                rec = {"key": key, "instance": int(iid), "job": line.get("job"), "run_id": line.get("run_id"),
                       "gpu": inst.get("gpu"), "dph": inst.get("dph"), "first_seen": now, "state": state, "fill": True,
                       "imported": state != "running" and not ours}
                # MT: removed the automatic download of an imported run: a run no send started downloads on request
                if state == "running" or ours:
                    rec["started"] = now - float(line.get("elapsed") or 0)
                    rec.update((inst.get("pending") or {}).pop(line.get("job"), {}))
                    if not self.ours(rec) and line.get("entry"):  # MT: seen before dispatch wrote "pending"
                        queued = next((e for e in st["queue"]["active"] + st["queue"]["waiting"]
                                       if e.get("id") == line["entry"]), None)
                        if queued is not None:
                            rec.update(self.pending_rows(queued).get(line.get("job")) or {})
                    self.event(st, "run_started", instance=int(iid), job=rec["job"], run=key, group=rec.get("group"))
                if state != "running" and ours:
                    self._close(st, rec, state, line)
            elif rec.get("state") == "lost":  # MT: the instance came back: its end, or it goes on
                rec.pop("ended", None)
                rec.pop("error", None)
                if state != "running":
                    self._close(st, rec, state, line)
            elif rec.get("state") == "running" and state != "running":
                self._close(st, rec, state, line)
            for field in ("step", "total", "steps", "avg_loss", "elapsed", "error", "modified"):  # MT: no likeness
                if line.get(field) is not None:
                    rec[field] = line[field]
            if rec.get("total") is None and rec.get("steps") is not None:  # MT: MT's steps is RT's total
                rec["total"] = rec["steps"]
            if line.get("entry") and not rec.get("entry"):  # MT: the agent's remote_entry.json (amendment 1)
                rec["entry"] = line["entry"]
            rec["state"] = state
            if state == "running":
                running_key = key
            if state == "running" and (snap.get("job") or {}).get("job") == rec["job"]:
                job, series = snap["job"], snap.get("series") or {}
                for field in ("loss", "lr", "eta", "eta_seconds", "peak_vram_gb", "stage",
                              "step_time", "last_probe"):  # MT: MT's numbers, the last probe set's summary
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
        self._observe_races(st, iid, snap)  # MT
        job = snap.get("job") or {}
        running = job.get("job") if snap.get("job_running") else None
        self.check_watches(st, inst, running, metrics_of(snap, inst.get("dph")), running_key)

    def _close(self, st: dict, rec: dict, state: str, line: dict) -> None:
        """A run that was running and is not any more."""
        # MT: only a sent run gets its final download by itself (a run no send started downloads on request)
        rec.update(ended=self.now(), final_pull=self.ours(rec), fill=True, pull_fails=0)  # MT: a send's or own run
        kind = {"done": "run_done", "error": "run_failed"}.get(state, "run_ended")
        self.event(st, kind, instance=rec["instance"], job=rec["job"], run=rec["key"], group=rec.get("group"),
                   step=line.get("step", rec.get("step")), total=line.get("total", rec.get("total")),
                   best=line.get("best", rec.get("best")), avg_loss=line.get("avg_loss", rec.get("avg_loss")),
                   error=line.get("error"))

    # ---- MT: races (st["races"][name]): their runs' states in the Fleet's words (pending, running, done, error,
    # ended, lost; "failed" = never started, "removed" = taken out of the queue) and the race's own state

    def _race_of(self, st: dict, entry: dict) -> dict | None:
        race = st["races"].get((entry.get("race") or {}).get("name") or "")
        return race if race is not None and entry["id"] in race.get("entries", []) else None

    def _race_sent(self, st: dict, entry: dict, iid) -> None:
        """MT: an entry of a race reached its instance."""
        race = self._race_of(st, entry)
        if race is None:
            return
        if entry.get("kind") == "race":
            race.update(instance=int(iid), state="running", dispatched=self.now())
            for run in race["runs"]:
                run["instance"] = int(iid)
        else:
            for run in race["runs"]:
                if run.get("entry") == entry["id"]:
                    run["instance"] = int(iid)
            if race.get("state") == "queued":
                race["state"] = "running"
        self._race_file(race)

    def _race_failed(self, st: dict, entry: dict, message: str) -> None:
        """MT: an entry of a race that no instance took (set aside): a whole race failed; a split race's run did."""
        race = self._race_of(st, entry)
        if race is None:
            return
        for run in race["runs"]:
            if entry.get("kind") == "race" or run.get("entry") == entry["id"]:
                if run.get("state") in ("pending", None):
                    run["state"] = "failed"
        if entry.get("kind") == "race":
            race.update(state="failed", error=message, ended=self.now())
        self._settle_split(st, race)
        self._race_file(race)

    def _settle_split(self, st: dict, race: dict) -> None:
        """MT: a split race's state from its runs: running while one waits or runs, else done when every run is done,
        ended otherwise (stopped, failed, removed or lost)."""
        if not race.get("split") or race.get("state") in RACE_FINAL:
            return
        states = [r.get("state") for r in race["runs"]]
        if any(s in ("pending", "running", None) for s in states):
            if any(r.get("instance") is not None for r in race["runs"]) and race.get("state") == "queued":
                race["state"] = "running"
            return
        final = "done" if all(s == "done" for s in states) else \
            "removed" if all(s == "removed" for s in states) else "ended"
        race.update(state=final, ended=self.now())
        self.event(st, "race_ended", race=race["name"], state=final)

    def _split_states(self, st: dict, race: dict) -> None:
        """MT: a split race's runs take their states from their run records, and the race its own from them. One that
        was over with a lost run is taken up again when that run's instance came back."""
        recs = {r.get("job"): r for r in self.runs(group=race["name"]) if r.get("entry") in race.get("entries", [])}
        for run in race["runs"]:
            rec = recs.get(run["name"])
            if rec is not None and run.get("state") not in ("removed", "failed"):
                if race.get("state") in RACE_FINAL and rec.get("state") != run.get("state"):
                    race["state"] = "running"
                    race.pop("ended", None)
                run.update(state=rec.get("state"), instance=rec.get("instance"))
        self._settle_split(st, race)

    def _observe_races(self, st: dict, iid: str, snap: dict) -> None:
        """MT: a look's `races` (the agent's race.json of each race folder) into the race records: a whole race on
        this instance takes its runs' states and its own state from it (race_state_of); a split race's runs take
        theirs from their run records. Only states are taken from the instance."""
        lines = {str(r.get("name")): r for r in snap.get("races") or [] if isinstance(r, dict)}
        words = {"failed": "error", "stopped": "ended"}
        for name, race in st["races"].items():
            before = json.dumps(race, sort_keys=True, default=str)
            if not race.get("split") and str(race.get("instance")) == iid and race.get("entry") \
                    and (lines.get(name) or {}).get("entry") == race["entry"]:  # the instance is here after all
                if race.get("state") == "lost":
                    race["state"] = "running"
                    for field in ("ended", "error"):
                        race.pop(field, None)
                if race.pop("pull_lost", None):
                    race.update(final_pull=self.ours(race), pull_fails=0)
            if race.get("state") in RACE_FINAL and not (
                    race.get("split") and any(r.get("state") == "lost" for r in race["runs"])):
                continue
            if race.get("split"):
                self._split_states(st, race)
            elif str(race.get("instance")) == iid and race.get("state") == "running":
                line = lines.get(name)
                if line is not None and line.get("entry") and race.get("entry") and line["entry"] != race["entry"]:
                    line = None  # another race of that name: not this one
                if line is None and not race.get("seen"):
                    pass  # not there yet (the start's reply came before its first look)
                else:
                    state, unfinished = "ended", True
                    if line is not None:
                        race["seen"] = True
                        states = {str(r.get("name")): str(r.get("state") or "") for r in line.get("runs") or []
                                  if isinstance(r, dict)}
                        for run in race["runs"]:
                            if run["name"] in states:
                                run["state"] = words.get(states[run["name"]], states[run["name"]])
                        race["current"] = line.get("current")
                        state = race_state_of(line)
                        unfinished = any(states.get(r["name"]) in ("pending", "running") for r in race["runs"])
                    if state == "running":
                        race.pop("unsettled", None)
                    elif unfinished and self.now() - race.setdefault("unsettled", self.now()) < RACE_SETTLE:
                        pass  # amendment 1: a look that does not see its runner (or its folder) with runs still to
                        # go is no end yet; it is settled only when that holds for RACE_SETTLE
                    else:
                        for run in race["runs"]:  # cut off: a run that never began, or whose runner is gone
                            if run.get("state") in ("pending", "running", None):
                                run["state"] = "ended"
                        race.pop("unsettled", None)
                        race.update(state=state, ended=self.now(), final_pull=self.ours(race) and line is not None,
                                    pull_fails=0, current=None)
                        self.event(st, "race_ended", instance=int(iid), race=name, state=state)
            if json.dumps(race, sort_keys=True, default=str) != before:
                self._race_file(race)
        self._record_unseen_runs(st, iid)

    def _record_unseen_runs(self, st: dict, iid: str) -> None:
        """MT (amendment 1): a whole race's run that the instance's race.json says is over (done, stopped, failed, or
        cut off) but that no look showed as a job (no status.json yet, or past the snapshot's newest jobs) gets its
        record here, from what this PC reserved (name, instance, entry, folder), with its final download due: the race
        is final only when every reserved run has been fetched. A run already fetched (its record forgotten after
        that) is not made again."""
        for name, race in st["races"].items():
            if race.get("split") or str(race.get("instance")) != iid or not race.get("seen") \
                    or race.get("state") in ("queued", "lost", "removed", "failed"):
                continue
            have = {r.get("job") for r in self.runs(instance=iid) if r.get("entry") in race.get("entries", [])}
            for run in race["runs"]:
                if run.get("state") in ("pending", "running", None) or run.get("fetched") or run["name"] in have:
                    continue
                now = self.now()
                rec = {"key": run_key(iid, {"run_id": f"race-{race.get('entry')}-{run['name']}"}), "instance": int(iid),
                       "job": run["name"], "run_id": None, "entry": race.get("entry"), "race": name, "group": name,
                       "gpu": (st["instances"].get(iid) or {}).get("gpu"), "first_seen": now, "ended": now,
                       "state": run["state"], "synthetic": True, "fill": False, "pull_fails": 0,
                       "final_pull": self.ours(race), "download": race.get("download") or {},
                       "label": race.get("label") or None}
                rec.update({k: v for k, v in (("send", race.get("send")), ("own", race.get("own"))) if v})
                if race.get("folder"):
                    rec["folder"] = str(Path(race["folder"]).parent / run["name"])
                self.save_run({k: v for k, v in rec.items() if v is not None})
                (st["instances"].get(iid) or {}).get("pending", {}).pop(run["name"], None)

    def race_final(self, name: str) -> bool:
        """MT: whether a race is over and every file of it is here: the race is final on the instance (every run
        done, stopped or failed and the runner gone), every run that started has ended and has no final download
        still due or going, and (a whole race) its race folder's files came down. MT (amendment 1): every reserved run
        must have been fetched: one without a record waits for it (_record_unseen_runs makes it from the reserved name
        when the instance says the run is over); a run whose folder never existed there is fetched empty. Only a race
        whose instance is gone (lost) or that never started (removed, failed) has runs nothing can be fetched of.
        False for a race not on record."""
        race = self.read()["races"].get(name)
        if race is None or race.get("state") not in RACE_FINAL:
            return False
        if not race.get("split") and (race.get("final_pull") or self.downloading(f"race:{name}")):
            return False
        recs = {r.get("job"): r for r in self.runs() if r.get("entry") in race.get("entries", [])}
        for run in race["runs"]:
            rec = recs.get(run["name"])
            if rec is None:
                if run.get("fetched") or race.get("state") in ("lost", "removed", "failed") or run.get("state") in (
                        "removed", "failed", "lost"):
                    continue  # fetched before its record was forgotten, or nothing there to fetch
                return False  # it may still run, or its record (and so its final download) is still to come
            if rec.get("state") == "running" or rec.get("final_pull") or self.downloading(rec["key"]):
                return False
        return True

    def pull_race(self, inst: dict, name: str, final: bool = False) -> dict:
        """MT: a whole race's own files (the instance's race.json and status.json) into its race folder here, the
        race.json as remote_race.instance.json (amendment 9: never race.json on this PC). Fetched into a temporary
        folder of the Fleet's own (outside the output folder) and moved from there; only into a race folder whose
        remote_race.json is this race's."""
        race = self.read()["races"].get(name)
        if race is None:
            return {}
        folder = Path(race.get("folder") or "")
        mark = self._mark_read(folder / RACE_FILE_PC) if race.get("folder") else None
        failure, got, stage = None, 0, None
        try:
            if mark is None or mark.get("remote") is not True or folder.name != name \
                    or not set(mark.get("entries") or []) & set(race.get("entries") or []):
                raise OSError(f"{name}: its race folder here ({folder}) is missing or is not this race's")
            target = self.remote_for(inst)
            listing = target.agent_json("files", name, "--what", "logs")
            files = listing.get("files") if isinstance(listing, dict) else None
            problem = remote.listing_problem(files, name)
            if problem:
                raise SystemExit(problem)
            wanted = {f"{name}/{n}": n for n in RACE_FILES}
            paths = [f["path"].replace("\\", "/") for f in files if f["path"].replace("\\", "/") in wanted]
            if paths:
                (self.home / "tmp").mkdir(parents=True, exist_ok=True)
                stage = Path(tempfile.mkdtemp(prefix="race-", dir=self.home / "tmp"))
                self.fetch(target, listing["base"], paths, stage)
                for path in paths:
                    src = stage / path
                    if src.is_file():  # copied beside its place first (the stage may be on another drive), then put
                        place = folder / (RACE_FILE_INSTANCE if wanted[path] == "race.json" else wanted[path])
                        tmp = folder / f".{place.name}.{os.getpid()}.tmp"
                        shutil.copyfile(src, tmp)
                        os.replace(tmp, place)
                        got += 1
        except (SystemExit, remote.Unreachable, ValueError, KeyError, OSError, subprocess.SubprocessError,
                tarfile.TarError) as e:
            failure = str(e)[:300] or type(e).__name__
        finally:
            if stage is not None:
                shutil.rmtree(stage, ignore_errors=True)
        with self.edit() as st:
            live = st["races"].get(name)
            if live is not None:
                live["pulled_at"] = self.now()
                if failure is None:
                    live.pop("pull_error", None)
                    if final:
                        live.update(final_pull=False, pulled_final=self.now())
                else:
                    live["pull_error"] = failure
                    live["pull_fails"] = live.get("pull_fails", 0) + 1
                    if final and live["pull_fails"] >= PULL_RETRIES:
                        live["final_pull"] = False
                        self.event(st, "download_failed", instance=int(inst["id"]), job=name, error=failure)
        return {"fetched": got, **({"error": failure} if failure else {})}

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
                 "instance": int(instance) if instance else None, "repeat": bool(repeat), "note": note or None,
                 "by": by or None, "created": self.now(), "fired": 0, "seen": {}}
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
        iid = int(inst["id"])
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

    @staticmethod
    def race_spec(job: str, race) -> dict:
        """MT: check the WebUI's race (plain data from rulzmusic/race_plan.py: {"name", "setting", "values", "runs":
        [{"name", "config"}]}) for what the Fleet relies on: its name is the job, 2-4 distinct values, one run per value
        with a plain folder name that is neither repeated nor the race's, a config per run, and one held-out song list
        for every run. The setting and values themselves are race_plan's to check. Returns {"name", "setting",
        "values", "runs": [names], "configs": [dicts]}."""
        if not isinstance(race, dict):
            raise Refused("A race comes as {name, setting, values, runs}.")
        name = race.get("name") or job
        if not plain_name(name) or (job and name != job):
            raise Refused(f"Not a race name for the job {job!r}: {name!r}")
        setting, values, runs = race.get("setting"), race.get("values"), race.get("runs")
        if not isinstance(setting, str) or not setting:
            raise Refused("The race names no setting.")
        if not isinstance(values, list) or not 2 <= len(values) <= 4 or \
                len({json.dumps(v, sort_keys=True, default=str) for v in values}) != len(values):
            raise Refused("A race needs 2 to 4 different values.")
        if not isinstance(runs, list) or len(runs) != len(values) or not all(
                isinstance(r, dict) and isinstance(r.get("config"), dict) and r["config"] for r in runs):
            raise Refused("The race needs one run (a name and its settings) for each value.")
        names = [r.get("name") for r in runs]
        if not all(plain_name(n) for n in names) or len({str(n).casefold() for n in names} | {name.casefold()}) \
                != len(names) + 1:
            raise Refused(f"The race's run names must be plain folder names, all different and not the race's: "
                          f"{', '.join(str(n) for n in names)}")
        held = {json.dumps((r["config"].get("probes") or {}).get("held_out") if isinstance(r["config"].get("probes"),
                                                                                           dict) else None,
                           sort_keys=True, default=str) for r in runs}
        if len(held) > 1:
            raise Refused("The race's runs name different held-out songs: they must all be scored on the same ones.")
        return {"name": name, "setting": setting, "values": list(values), "runs": [str(n) for n in names],
                "configs": [copy.deepcopy(r["config"]) for r in runs]}

    def names_taken_there(self, names) -> list[str]:
        """MT: the names among `names` that a job or a race of an instance in the fleet already has (its last look)."""
        wanted = {str(n).casefold(): str(n) for n in names}
        found = []
        for snap in self.snapshots().values():
            there = {str(j.get("job") or "").casefold() for j in snap.get("jobs") or [] if isinstance(j, dict)}
            there |= {str(r.get("name") or "").casefold() for r in snap.get("races") or [] if isinstance(r, dict)}
            found += [wanted[n] for n in wanted if n in there and wanted[n] not in found]
        return found

    def plan(self, job: str, config: dict, sets=(), preset: str = "", instance=None, push=(), download=None,
             overwrite: bool = False, split: bool = False, label: str = "", entry_id: str = "",
             send: str = "", folder: str = "", race: dict | None = None, output_root=None) -> list[dict]:
        """The queue entries a run makes, nothing queued yet (and nothing reserved: enqueue does that).
        MT: folder is a sent run's local folder (its downloads go there; a send reserved it). Without a send, an
        output_root (or the one a send remembered) gives the run its folder <output root>/<job>, reserved by enqueue
        ("own"). race (MT 0.9.0, see race_spec): with split False ONE entry of kind "race" (the base config, the race
        and its run names; job = the race's name; the agent runs the runs one after another); with split True one
        ordinary entry per run (its own config, group = the race; each to the next idle instance). A race needs the
        output folder: the race folder and every run folder are reserved there."""
        if not job or Path(job).name != job:
            raise Refused(f"Not a job name: {job!r}")
        if not isinstance(config, dict) or not config:
            raise Refused("The run has no settings: give --config FILE or --from JOB.")
        if split and race is None:  # MT: only an MT race splits (no race_configs)
            raise Refused("Only a race can be split over the instances.")
        modes = dict(download or {})
        bad = [f"{k}={v}" for k, v in modes.items() if k not in DOWNLOAD_KINDS or v not in DOWNLOAD_MODES]
        if bad:
            raise Refused(f"Not a download rule: {', '.join(bad)}")
        missing = [str(p) for p in push if not Path(p).exists()]
        if missing:
            raise Refused(f"Not found here: {', '.join(missing)}")
        if entry_id and (split or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", entry_id)):
            raise Refused(f"Not an entry id for one run: {entry_id!r}")
        spec = self.race_spec(job, race) if race is not None else None  # MT
        root = Path(output_root) if output_root else (Path(folder).parent if folder else self.output_root())  # MT
        if spec is not None and root is None:
            raise Refused("A race on vast.ai needs the output folder (its runs land there): give output_root.")
        own = not send and root is not None and (spec is not None or output_root is not None)  # MT
        if output_root is not None and self.output_root() != Path(output_root):
            # MT: GPU check 0.9.0: the WebUI's output folder, as a send records it; without it delete_check refused
            # "Remove and delete files" for every run the Fleet tab queued (the output folder was "not known here")
            self.set_output_root(output_root)
        if own:  # MT: a name taken here, or on an instance of the fleet, refuses the plan
            names = [job] + (spec["runs"] if spec else [])
            here = [n for n in names if (root / n).exists() or (root / n).is_symlink()]
            if here:
                raise Refused(f"These names are already in use in the output folder {root}: {', '.join(here)}. "
                              "Pick another name.")
            there = self.names_taken_there(names)
            if there:
                raise Refused(f"These names are already taken on an instance of the fleet: {', '.join(there)}. Pick "
                              "another name.")
        push = with_reg_folder(config, push)
        base = {"config": point_at_pushed(config, push), "set": list(sets), "preset": preset or "", "push": [str(Path(p)) for p in push],
                "instance": int(instance) if instance else None, "download": modes, "overwrite": bool(overwrite),
                "label": label or "", "added": self.now(), **({"send": send} if send else {}),
                **({"folder": str(folder)} if folder else {})}  # MT: the sent run's local folder
        if own:  # MT: reserved by enqueue, downloads by itself into it
            base.update(own=True, reserve=True, folder=str(root / job))
        if spec is None:
            return [dict(base, id=entry_id or uuid.uuid4().hex[:10], job=job, race_rows=[], group=None)]
        race_line = {"name": spec["name"], "setting": spec["setting"], "values": spec["values"], "runs": spec["runs"],
                     "folder": str(root / spec["name"]), "split": bool(split)}  # MT
        if not split:  # MT: a whole race: the base config, its run folders beside the race folder
            whole = copy.deepcopy(base["config"])
            whole.update(output_dir=f"output/{spec['name']}")  # the agent's dry run checks the race's own name
            return [dict(base, config=whole, id=entry_id or uuid.uuid4().hex[:10], job=spec["name"], kind="race",
                         race=race_line, race_rows=[], group=spec["name"], folder=str(root / spec["name"]),
                         folders={n: str(root / n) for n in spec["runs"]})]
        entries = []
        for value, name, cfg in zip(spec["values"], spec["runs"], spec["configs"]):  # MT: a split race
            cfg = point_at_pushed(dict(cfg, name=name, output_dir=f"output/{name}"), push)
            entries.append(dict(base, config=cfg, id=uuid.uuid4().hex[:10], job=name, race_rows=[], group=spec["name"],
                                race=dict(race_line, value=value), folder=str(root / name)))
        return entries

    # ---- MT: reserved folders in the output folder (remote.json, remote_race.json)

    @staticmethod
    def _mark_write(path: Path, data: dict) -> None:
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, path)

    @staticmethod
    def _mark_read(path: Path) -> dict | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def reserve(self, entries: list[dict], send: str = "", label: str = "") -> list[Path]:
        """MT: make each entry's run folder (and a race's race folder and run folders) in the output folder, each with
        its mark: remote.json {"instance", "job", "entry", "send", "label", "race"} in a run folder, remote_race.json
        {"remote": true, ...} in a race folder (amendment 9: never race.json). A folder that is already there refuses
        it all and the folders made here are removed again. Returns the folders made. Used by enqueue (entries queued
        on the Fleet tab) and by a race send's create (send = its id)."""
        made: list[Path] = []
        races: dict[str, dict] = {}
        try:
            for entry in entries:
                race = entry.get("race")
                runs = (entry.get("folders") or {}) if entry.get("kind") == "race" else \
                    {entry["job"]: entry["folder"]} if entry.get("folder") else {}
                for name, path in runs.items():
                    mark = {"instance": entry.get("instance"), "job": name, "entry": entry["id"],
                            "send": send or entry.get("send") or None, "label": label or entry.get("label") or ""}
                    if race:
                        mark["race"] = race["name"]
                    self._reserve_one(Path(path), RUN_FILE, mark, made)
                if race and race["name"] not in races:
                    races[race["name"]] = {"race": race, "entries": [], "instance": entry.get("instance")}
                if race:
                    races[race["name"]]["entries"].append(entry["id"])
            for name, item in races.items():
                race = item["race"]
                whole = not race.get("split")
                self._reserve_one(Path(race["folder"]), RACE_FILE_PC, {
                    "remote": True, "name": name, "setting": race["setting"], "values": race["values"],
                    "split": not whole, "entry": item["entries"][0] if whole else None, "entries": item["entries"],
                    "send": send or None, "instance": item["instance"], "state": "pending", "created": self.now(),
                    "runs": [{"name": n, "state": "pending", "instance": item["instance"]} for n in race["runs"]]}, made)
        except Refused:
            self.unreserve(made)
            raise
        return made

    def _reserve_one(self, path: Path, mark_name: str, mark: dict, made: list) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.mkdir()
        except FileExistsError:
            raise Refused(f"The folder {path} is already in use in the output folder: pick another name.") from None
        except OSError as e:
            raise Refused(f"The folder {path} could not be made: {type(e).__name__}") from None
        made.append(path)
        try:
            self._mark_write(path / mark_name, mark)
        except OSError as e:
            raise Refused(f"The folder {path} could not be written: {type(e).__name__}") from None

    @staticmethod
    def unreserve(folders) -> None:
        """MT: give reserved names back: a folder that holds nothing but its mark (remote.json / remote_race.json) is
        removed; one with anything else in it is left as it is. Never a link or junction, never one on a network
        path, and only a folder whose parent is the folder the mark was made in (nothing is followed)."""
        for path in folders or []:
            try:
                path = Path(path)
                if not own_folder(path):
                    continue
                left = {p.name for p in path.iterdir()}
                if left <= {RUN_FILE, RACE_FILE_PC}:
                    for name in left:
                        (path / name).unlink(missing_ok=True)
                    path.rmdir()
            except OSError:
                pass

    @staticmethod
    def entry_folders(entry: dict) -> list[str]:
        """MT: the local folders an entry reserved (its run folder, or a whole race's run folders and race folder)."""
        if entry.get("kind") == "race":
            return list((entry.get("folders") or {}).values()) + [(entry.get("race") or {}).get("folder")]
        return [entry["folder"]] if entry.get("folder") else []

    def _race_record(self, st: dict, entries: list[dict]) -> None:
        """MT: a race's record in the state (st["races"][name]) for the entries of one race, made when it is queued."""
        for entry in entries:
            race = entry.get("race")
            if not race:
                continue
            rec = st.setdefault("races", {}).get(race["name"])
            if rec is None or rec.get("state") in RACE_FINAL and rec.get("created", 0) < entry.get("added", 0):
                rec = st["races"][race["name"]] = {
                    "name": race["name"], "setting": race["setting"], "values": race["values"],
                    "split": bool(race.get("split")), "entry": None if race.get("split") else entry["id"],
                    "entries": [], "folder": race.get("folder"), "send": entry.get("send"), "own": entry.get("own"),
                    "label": entry.get("label") or "", "download": entry.get("download") or {},
                    "instance": entry.get("instance"), "state": "queued", "created": self.now(),
                    "runs": [{"name": n, "state": "pending", "instance": entry.get("instance"),
                              "entry": entry["id"] if not race.get("split") else None} for n in race["runs"]]}
            if entry["id"] not in rec["entries"]:
                rec["entries"].append(entry["id"])
            for run in rec["runs"]:
                if race.get("split") and run["name"] == entry["job"]:
                    run["entry"] = entry["id"]

    def _race_file(self, race: dict) -> None:
        """MT: bring <output root>/<race>/remote_race.json up to date with the race's record (states, instances),
        only when that file is this race's (its entry, or for a split race one of its entries)."""
        folder = race.get("folder")
        if not folder:
            return
        path = Path(folder) / RACE_FILE_PC
        mark = self._mark_read(path)
        if mark is None or mark.get("remote") is not True or not set(mark.get("entries") or []) & set(race["entries"]):
            return
        mark.update(state=race.get("state"), instance=race.get("instance"),
                    runs=[{"name": r["name"], "state": r.get("state"), "instance": r.get("instance")}
                          for r in race["runs"]])
        try:
            self._mark_write(path, mark)
        except OSError:
            pass

    def _stamp_instance(self, entry: dict, iid: str) -> None:
        """MT: a dispatched entry's run folders name its instance in remote.json (delete_run checks it)."""
        for path in self.entry_folders(entry):
            if not path:
                continue
            mark_path = Path(path) / RUN_FILE
            mark = self._mark_read(mark_path)
            if mark is not None and mark.get("entry") == entry["id"] and mark.get("instance") in (None, int(iid)):
                mark["instance"] = int(iid)
                try:
                    self._mark_write(mark_path, mark)
                except OSError:
                    pass

    def enqueue(self, job: str = "", config: dict | None = None, entries: list[dict] | None = None, **options):
        """Queue a run for the first instance that falls idle (or for one instance): plan()'s arguments, or the
        entries it made. MT: entries planned with a folder of their own ("reserve") get it made here, in the same step
        as the queue's name check (a taken name refuses them all); a race gets its record."""
        entries = entries if entries is not None else self.plan(job, config or {}, **options)
        with self.edit() as st:
            queued = st["queue"]["waiting"] + st["queue"]["active"]
            taken = {n.casefold() for e in queued for n in [e["job"]] + list((e.get("race") or {}).get("runs") or [])}
            clash = [n for e in entries for n in [e["job"]] + list((e.get("race") or {}).get("runs") or [])
                     if n.casefold() in taken]  # MT: a race's run names too
            if clash:
                raise Refused(f"Already queued: {', '.join(clash)}")
            ids = {e["id"] for e in queued}
            if any(e["id"] in ids for e in entries):
                raise Refused(f"Already queued: entry {', '.join(e['id'] for e in entries if e['id'] in ids)}")
            fresh = [e for e in entries if e.get("reserve")]  # MT
            if fresh:
                self.reserve(fresh)
            for e in fresh:
                e.pop("reserve", None)
            self._race_record(st, entries)  # MT
            for race in {(e.get("race") or {}).get("name") for e in entries} - {None}:
                self._race_file(st["races"][race])
            st["queue"]["waiting"] += entries
        return entries

    def queue_edit(self, action: str, entry_id: str = "", delta: int = 0) -> dict:
        with self.edit() as st:
            q = st["queue"]
            ids = [e["id"] for e in q["waiting"]]
            if action in ("pause", "resume"):
                q["paused"] = action == "pause"
            elif action == "clear":
                self._dropped(st, q["waiting"])  # MT
                q["waiting"] = []
            elif action in ("remove", "move"):
                if entry_id not in ids:
                    raise Refused(f"No waiting run with id {entry_id!r}.")
                entry = q["waiting"].pop(ids.index(entry_id))
                if action == "move":
                    q["waiting"].insert(max(0, min(len(ids) - 1, ids.index(entry_id) + delta)), entry)
                else:
                    self._dropped(st, [entry])  # MT
        return self.queue_view()

    def _dropped(self, st: dict, entries: list[dict]) -> None:
        """MT: entries taken out of the queue before they started: a race's record says so (a whole race is
        "removed", a split race's run too), and an entry queued on the Fleet tab gives its reserved names back (a
        send's folder is the send's to free)."""
        for entry in entries:
            race = st["races"].get((entry.get("race") or {}).get("name") or "")
            if race is not None and entry["id"] in race.get("entries", []):
                if entry.get("kind") == "race":
                    race["state"] = "removed"
                for run in race["runs"]:
                    if entry.get("kind") == "race" or run.get("entry") == entry["id"]:
                        run["state"] = "removed"
                if race.get("split") and all(r.get("state") in RACE_FINAL for r in race["runs"]):
                    race["state"] = "removed" if all(r.get("state") == "removed" for r in race["runs"]) else \
                        race.get("state")
                self._race_file(race)
            self._names_back(st, entry)

    def _names_back(self, st: dict, entry: dict) -> None:
        """MT: free the folders an entry queued on the Fleet tab reserved, when it never started (a send's folder is
        the send's to free); a split race's own folder too once none of its runs started."""
        if not entry.get("own") or entry.get("send"):
            return
        self.unreserve(self.entry_folders(entry))
        race = self._race_of(st, entry)
        if race is not None and race.get("split") and all(r.get("state") in ("removed", "failed") for r in race["runs"]):
            self.unreserve([race.get("folder")])

    def queue_view(self, st: dict | None = None) -> dict:
        q = (st or self.read())["queue"]

        def line(e):
            cfg = e.get("config") or {}
            return {k: v for k, v in {
                "id": e["id"], "job": e["job"], "instance": e.get("instance"), "group": e.get("group"),
                "race_rows": e.get("race_rows") or None, "preset": cfg.get("preset"),
                "steps": cfg.get("steps") or (cfg.get("train") or {}).get("steps"),  # MT: train.steps
                "set": e.get("set") or None, "push": e.get("push") or None, "label": e.get("label") or None,
                "refused_by": e.get("refused_by") or None, "sent_to": e.get("sent_to"),
                "uncertain_on": e.get("uncertain"), "send": e.get("send"), "kind": e.get("kind"),  # MT
                "race": {k: v for k, v in (e.get("race") or {}).items() if k != "folder"} or None,  # MT
                "folder": e.get("folder"), "own": e.get("own")}.items() if v is not None}

        return {"paused": q["paused"], "waiting": [line(e) for e in q["waiting"]],
                "starting": [line(e) for e in q["active"]], "recent": q["recent"][:8]}

    def idle(self, inst: dict, snap: dict | None) -> bool:
        """Free for the next queued run: reachable, its WebUI up (it starts the runs), nothing running or waiting
        there, and no dispatch of ours on its way."""
        if not inst.get("enabled", True) or inst.get("gone") or inst.get("accept") is False:
            return False
        if self._rebooting(inst) or self._updating(inst, snap):
            return False
        # MT: MT's agent starts a run itself (no WebUI queue), so the WebUI need not be up; busy (a preparation, an
        # encode, the job lock, an upload) keeps it from being idle as a run does
        if not snap or not snap.get("ok") or busy_of(snap):
            return False
        if (snap.get("queue") or {}).get("waiting"):
            return False
        sending = inst.get("dispatching")
        if sending and self.now() - sending.get("since", 0) < DISPATCH_STALE:
            return False
        return snap.get("polled", 0) > inst.get("settled", 0)

    @staticmethod
    def _may_take(st: dict, entry: dict, iid: str) -> bool:
        """A run whose start on another instance went unanswered stays that instance's while it may be there, unless
        that instance is surely gone (MT: not only out of vast.ai's reach) or switched off (the run then goes to the
        next free one)."""
        held = entry.get("uncertain")
        if held in (None, iid):
            return True
        other = st["instances"].get(held)
        return other is None or Fleet._surely_gone(other) or not other.get("enabled", True)

    def settle_uncertain(self, st: dict, snaps: dict[str, dict]) -> None:
        """Runs whose start went unanswered (entry "uncertain"), found on their instance by this look: settled as
        sent, never started again. Before observe(), which makes a run's record from the instance's "pending" (the
        entry's download rule, label and group) the first time it sees the run going; the instance may be busy with
        that very run, so this cannot wait for a dispatch."""
        q, now = st["queue"], self.now()
        for entry in list(q["waiting"]):
            held = entry.get("uncertain")
            snap = snaps.get(held) if held else None
            state = self.found_there(snap, entry["job"], entry.get("uncertain_at"), snap.get("polled"),
                                     entry=entry["id"]) if snap and snap.get("ok") else ""  # MT: by entry id too
            if not state:
                continue
            q["waiting"].remove(entry)
            entry.pop("uncertain", None)
            entry.pop("uncertain_at", None)
            live = st["instances"].get(held)
            if live is not None:  # observe() makes the run's record from it in this tick, an ended one's too
                live.setdefault("pending", {}).update(self.pending_rows(entry))  # MT: folder, own, a race's runs
            self._race_sent(st, entry, held)  # MT
            self._stamp_instance(entry, held)  # MT
            note = "the connection dropped after it was sent"
            q["recent"] = ([{"id": entry["id"], "job": entry["job"], "instance": int(held), "group": entry.get("group"),
                             "time": now, "state": state, "note": note}] + q["recent"])[:RECENT_KEPT]
            self.event(st, "dispatched", instance=int(held), job=entry["job"], entry=entry["id"],
                       group=entry.get("group"), state=state, note=note)

    def schedule(self, st: dict, snaps: dict[str, dict]) -> None:
        """After a look: hand each idle instance the first run it may take, and ask for the files that are due."""
        q, now = st["queue"], self.now()
        if not q["paused"]:
            for iid in sorted(st["instances"], key=int):
                inst = st["instances"][iid]
                if not self.idle(inst, snaps.get(iid)):
                    continue
                # a reserved instance (rulz_send.py is setting a run up on it) takes only that send's entry
                entry = next((e for e in q["waiting"] if e.get("instance") in (None, int(iid))
                              and inst.get("reserved") in (None, e.get("send"))
                              and iid not in (e.get("refused_by") or []) and self._may_take(st, e, iid)), None)
                if entry is None:
                    continue
                q["waiting"].remove(entry)
                entry["sent_to"] = int(iid)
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
                if not self.ours(rec):  # MT: a run this PC did not queue downloads only on request
                    if rec.get("final_pull"):
                        self.update_run(key, lambda r: r.update(final_pull=False))
                    continue
                modes = {**settings["download"], **(rec.get("download") or {})}
                if rec.get("final_pull"):
                    kinds = [k for k in DOWNLOAD_KINDS if modes.get(k, "off") != "off"]
                    if not kinds or rec.get("pull_fails", 0) >= PULL_RETRIES:
                        self.update_run(key, lambda r: r.update(final_pull=False))
                        continue
                    if moving:  # the downloads folder is being moved: new downloads wait
                        continue
                    self.submit(iid, "io", ("pull", key),
                                lambda inst=dict(inst), key=key, kinds=kinds: self.pull(inst, key, kinds, final=True))
                elif rec.get("state") == "running" and not moving \
                        and now - rec.get("pulled_at", 0) >= settings["download_every"]:
                    kinds = [k for k in DOWNLOAD_KINDS if modes.get(k) == "during"]
                    if kinds:
                        self.submit(iid, "io", ("pull", key),
                                    lambda inst=dict(inst), key=key, kinds=kinds: self.pull(inst, key, kinds))
            for name, race in st["races"].items():  # MT: a whole race's own files (race.json, status.json)
                if race.get("split") or not self.ours(race) or str(race.get("instance")) != iid or moving:
                    continue
                mark = ("pull", f"race:{name}")
                if race.get("final_pull"):
                    self.submit(iid, "io", mark, lambda inst=dict(inst), name=name: self.pull_race(inst, name, True))
                elif race.get("state") == "running" and now - race.get("pulled_at", 0) >= settings["download_every"]:
                    self.submit(iid, "io", mark, lambda inst=dict(inst), name=name: self.pull_race(inst, name))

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
        """MT: the agent's start: the entry id (written into output/<job>/remote_entry.json before the run is spawned,
        so a start whose reply was lost is found again by it) and the config in the piped program. The job is the
        config's output_dir; MT has no presets, --set, races or instance queue.
        0.9.0: a whole race starts with --race, its request in the agent's SENT_CONFIG slot (start_input); its dry run
        is --race --dry-run with the same request (the trainer's check, busy, the entry, the run names; nothing
        written)."""
        race = ["--race"] if entry.get("kind") == "race" else []  # MT
        return ["start", "--entry", entry["id"]] + race + (["--dry-run"] if dry_run else [])

    @staticmethod
    def start_input(entry: dict, config: dict) -> bytes:
        """MT: what the agent's start reads from its SENT_CONFIG slot (rulz_remote.agent_program; never stdin, which
        carries the agent itself): the config as YAML, or for a whole race the JSON
        request {"config", "race": {"name", "setting", "values"}, "runs": [reserved names]} (amendment 4: the agent
        refuses, nothing written, unless make_race's names are these)."""
        if entry.get("kind") != "race":
            return config_bytes(config)
        race = entry["race"]
        return json.dumps({"config": config, "race": {"name": race["name"], "setting": race["setting"],
                                                      "values": race["values"]},
                           "runs": list(race["runs"])}, default=str).encode("utf-8")

    @staticmethod
    def pending_rows(entry: dict) -> dict[str, dict]:
        """MT: what a run's record takes from its queue entry when a look first sees it (inst["pending"], by job
        name): one row for a run, one per reserved run for a whole race (its own folder, group = the race)."""
        fields = {k: v for k, v in (("entry", entry["id"]), ("group", entry.get("group")),
                                    ("download", entry.get("download")), ("label", entry.get("label")),
                                    ("send", entry.get("send")), ("own", entry.get("own"))) if v}
        race = (entry.get("race") or {}).get("name")
        if race:
            fields["race"] = race
        if entry.get("kind") == "race":
            return {name: dict(fields, folder=path) for name, path in (entry.get("folders") or {}).items()}
        return {entry["job"]: dict(fields, **({"folder": entry["folder"]} if entry.get("folder") else {}))}

    def push_datasets(self, target, entry: dict, snap: dict) -> dict:
        """Send the run's datasets the instance lacks, and return its config pointed at them. Each goes as
        datasets/<name> with the digest of what was sent (remote.dataset_digest) beside it. A folder of that name on
        the instance that was sent from something else (a folder changed here since, or another folder of the same
        name) is left alone, as a run there may be reading it: this one goes beside it as <name>_<digest> and the
        config sent with the run reads that. A folder that has no digest (put there by hand, or sent by an older
        fleet) is taken as it is, and so is one whose local folder is gone."""
        config = entry["config"]
        have = set(snap.get("datasets") or [])
        marks = snap.get("dataset_marks")  # None: a look from before marks were kept
        for path in entry.get("push") or []:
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
    def found_there(snap: dict, job: str, since: float | None = None, local_now: float | None = None,
                    entry: str | None = None) -> str:
        """Whether an instance's look shows the run: "queued", "running", or (since: when its start was sent, by this
        computer's clock) started from that instance's queue since then, a run that already ended ("done"); "" when it
        does not. local_now: this computer's time when the look was asked for, to turn `since` into the instance's
        clock (its "now"). A job folder's time is no sign: an earlier run of the same name writes it too.
        MT: with entry, a job line of the look that carries that entry id (the agent's remote_entry.json) is the run:
        "running" while it runs, else "done" (it started and ended between two looks; never started again)."""
        if entry:  # MT
            for line in snap.get("jobs") or []:
                if isinstance(line, dict) and line.get("entry") == entry:
                    return "running" if line.get("state") == "running" else "done"
            for line in snap.get("races") or []:  # MT 0.9.0: a whole race's remote_entry.json is in its race folder
                if isinstance(line, dict) and line.get("entry") == entry:
                    return "running" if line.get("state") == "running" else "done"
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

    def landed(self, target, job: str, since: float | None = None, entry: str | None = None) -> str | None:
        """Whether a run whose start lost its connection got there anyway (found_there: "queued", "running", or ended
        since), so that it is not sent a second time, there or to another instance; "" when the instance says it did
        not, None when the instance still can't be asked (it may be there: the run stays this instance's until it
        can)."""
        asked = self.now()
        try:
            snap = target.agent_json("snapshot")
        except (SystemExit, remote.Unreachable, ValueError, OSError, subprocess.SubprocessError):
            return None
        return self.found_there(snap, job, since, asked, entry=entry)  # MT: by entry id too

    @staticmethod
    def last_json(out: bytes | None) -> dict | None:
        """MT: the last line of an agent's stdout that is a JSON object, else None."""
        for line in reversed((out or b"").decode("utf-8", "replace").splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if isinstance(value, dict):
                return value
        try:  # an object printed over several lines
            value = json.loads((out or b"").decode("utf-8", "replace"))
        except ValueError:
            return None
        return value if isinstance(value, dict) else None

    @staticmethod
    def clean_start_answer(done, parsed: dict | None, entry: dict | None = None) -> bool:
        """MT: whether the agent's reply to start is one the run can be judged by without asking the instance: a
        parsed answer with exit 0 (running or queued), or a refusal the agent made (exit 1 with "[refused]" on stderr
        or {"error"} on stdout; a refused start spawned nothing). Anything else (exit 0 with nothing parseable, or a
        crash) may have started the run. An exit 0 counts only with a documented answer: a state of running or queued,
        a race runner's {"race": <this race's job>, ...}, or an {"error"}; any other object (an answer of an unknown shape,
        another race's name) is asked about."""
        if done.returncode == 0:
            race_started = bool(entry) and entry.get("kind") == "race" and parsed is not None \
                and parsed.get("race") == entry.get("job")
            return bool(parsed) and (parsed.get("state") in ("running", "queued") or race_started
                                     or bool(parsed.get("error")))
        stderr = (done.stderr or b"").decode("utf-8", "replace")
        return "[refused]" in stderr or bool(parsed and parsed.get("error"))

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
            known = self.landed(target, entry["job"], entry.get("uncertain_at"), entry=entry["id"]) \
                if entry.get("uncertain") == iid else ""  # MT: by entry id too
            if known is None:
                raise remote.Unreachable("still out of reach to ask whether the run got there")
            if known:
                done, reply = None, {"state": known}
                outcome, message = "sent", "the connection dropped after it was sent"
            else:
                old = music_identity.songs_too_old(entry["config"], (snap.get("trainer") or {}).get("version"))  # MT 0.29.0
                if old:
                    raise SystemExit(f"Not sent: {old}")
                config = self.push_datasets(target, entry, snap)
                done = target.agent(*self.start_args(entry), config=self.start_input(entry, config),
                                    retry=False)  # MT: a whole race's request is JSON
                parsed = self.last_json(done.stdout)  # MT: the last JSON line (a warning may come before it)
                reply = parsed if parsed is not None else {}
                message = (done.stderr or b"").decode("utf-8", "replace").strip()[-400:] \
                    or str(reply.get("message") or reply.get("error") or "")
                if entry.get("kind") == "race" and done.returncode == 0 and reply.get("race") == entry["job"]:
                    # MT: the race runner started ({"race", "runs", "pid"}). The agent checked the run names before
                    # it spawned anything (amendment 4), so names never fail an entry after a start
                    reply = dict(reply, state="running")
                    if [str(n) for n in reply.get("runs") or []] != list(entry["race"]["runs"]):
                        message = "the instance answered with other run names than the reserved ones"
            if done is None:
                pass
            elif done.returncode == remote.SSH_FAILED:
                state = self.landed(target, entry["job"], started, entry=entry["id"])  # MT: by entry id too
                if state:
                    outcome, reply, message = "sent", {"state": state}, "the connection dropped after it was sent"
                else:  # None: it may be there, so only this instance takes it again (asking first)
                    outcome = "unreachable" if state == "" else "uncertain"
            elif not self.clean_start_answer(done, parsed, entry):
                # MT: an exit 0 with no JSON, or a failure the agent did not say is a refusal ("[refused]" on stderr
                # or {"error"}): the run may have started anyway, so ask before it can go to another instance
                state = self.landed(target, entry["job"], started, entry=entry["id"])
                if state:
                    outcome, reply, message = "sent", {"state": state}, "the instance's answer was lost after the start"
                elif state is None:
                    outcome, message = "uncertain", message or "the instance's answer was not understood"
                else:
                    message = message or "the instance's answer was not understood"
            elif done.returncode == 0 and reply.get("state") in ("running", "queued"):
                outcome = "sent"
            elif reply.get("state") == "queued":  # queued there, but that WebUI is not running to start it
                outcome, message = "sent", reply.get("note") or message
        except remote.Unreachable as e:
            outcome, message = ("uncertain" if entry.get("uncertain") == iid else "unreachable"), str(e)
        except (SystemExit, OSError, subprocess.SubprocessError) as e:
            outcome, message = "refused", str(e)
        with self.edit() as st:
            q = st["queue"]
            q["active"] = [e for e in q["active"] if e["id"] != entry["id"]]
            live = st["instances"].get(iid)
            if live is not None:
                live.pop("dispatching", None)
                live["settled"] = self.now()
            done_line = {"id": entry["id"], "job": entry["job"], "instance": int(iid), "group": entry.get("group"),
                         "time": self.now()}
            if outcome == "sent":
                if live is not None:
                    live.setdefault("pending", {}).update(self.pending_rows(entry))  # MT: folder, own, a race's runs
                self._race_sent(st, entry, iid)  # MT
                self._stamp_instance(entry, iid)  # MT
                q["recent"] = ([dict(done_line, state=reply.get("state"), note=message or None)]
                               + q["recent"])[:RECENT_KEPT]
                self.event(st, "dispatched", instance=int(iid), job=entry["job"], entry=entry["id"],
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
                    self.event(st, "dispatch_failed", instance=int(iid), job=entry["job"], entry=entry["id"],
                               group=entry.get("group"), error=message or "refused")
                    self._race_failed(st, entry, message or "refused")  # MT
                    self._names_back(st, entry)  # MT: so that it can be queued again under its name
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
            data = self.remote_for(inst).agent_json("record", rec["job"])
        except (SystemExit, remote.Unreachable, ValueError, OSError, subprocess.SubprocessError):
            data = None

        def change(r):
            r["fill"] = False
            if not data or (data.get("run_id") or r.get("run_id")) != r.get("run_id"):
                return  # that job folder holds another run by now
            status = data.get("status") or {}
            r["config"] = data.get("config") or r.get("config") or {}
            r["probes"], r["losses"] = data.get("probes") or [], data.get("losses") or []
            for field in ("clock", "clock_racers", "clock_of"):
                if field in data:
                    r[field] = data[field]
            for field in ("step", "total", "steps", "loss", "avg_loss", "elapsed", "error", "lr", "eta_seconds",
                          "peak_vram_gb", "stage", "scores"):  # MT: MT's status; removed RT's likeness
                if status.get(field) is not None:
                    r[field] = status[field]
            if r.get("total") is None and r.get("steps") is not None:  # MT
                r["total"] = r["steps"]

        self.update_run(key, change)

    def downloads(self, keep: float = 15.0) -> list[dict]:
        """Recent downloads, including copies that stopped answering."""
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

    def _download_begin(self, entry: dict) -> bool:
        """Publish a download's first "going" entry unless a live process is moving the downloads folder; the check
        and the write are one step under the downloads lock."""
        with self.downloads_lock:
            if self._moving(fresh=True):
                return False
            self._download_store(entry)
        return True

    def pull(self, inst: dict, key: str, kinds: list[str], final: bool = False, *, manual: bool = False) -> dict:
        """Copy a run's files of these kinds here (the ones not here yet at their size)."""
        rec = self.load_run(key)
        if rec is None:
            return {}
        started = self.now()
        entry = {"run": key, "job": str(rec["job"]), "instance": int(rec["instance"]), "kinds": list(kinds),
                 "manual": manual, "state": "going", "files_done": 0, "files_total": 0, "bytes_done": 0,
                 "bytes_total": 0, "started": started, "updated": started, "speed": 0.0,
                 "fetched": 0, "mb": 0.0, "pid": os.getpid()}
        # "no move journal" and "the going entry is published" are one step under the downloads lock: a mover that
        # writes its journal and then looks for downloads (under the same lock) sees this entry, or this sees its journal
        if not self._download_begin(entry):
            return {"error": "The downloads folder is being moved; downloads wait until that is done."}
        root = self.pulls  # chosen once; the record gets the folder the files really went to (result["folder"])
        try:
            folder = self.pull_folder(rec)  # a run keeps downloading into its own folder, wherever that root is
        except Refused as e:  # MT: a sent run whose own folder is gone: never downloaded anywhere else
            folder, early = None, str(e)
        else:
            early = None
        dest = folder.parent if folder is not None else None
        result: dict = {"folder": str(folder) if folder is not None else None, "fetched": 0, "mb": 0.0}

        def progress(byte_count, file_count):
            entry["bytes_done"] = min(entry["bytes_total"], entry["bytes_done"] + byte_count)
            entry["files_done"] = min(entry["files_total"], entry["files_done"] + file_count)
            now = self.now()
            if now - entry["updated"] >= 1:
                entry["speed"] = entry["bytes_done"] / max(now - started, 0.001)
                entry["updated"] = now
                self._download_write(entry)

        try:
            if early is not None:  # MT
                raise OSError(early)
            if folder.parent == root / str(rec["instance"]) and self.pulls_missing() is not None:  # an unplugged drive or an offline share: never made up again
                raise OSError(f"the downloads folder {root} was not found (is the drive connected?)")
            target = self.remote_for(inst)
            listing = target.agent_json("files", rec["job"], *[a for kind in kinds for a in ("--what", kind)])
            problem = remote.listing_problem(listing.get("files") if isinstance(listing, dict) else None,
                                             str(rec["job"]))  # MT: before any path here is looked at
            if problem:
                raise SystemExit(problem)
            todo = remote.pull_plan(listing["files"], dest)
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
                # MT: files asked for that were not in the tar (rotated away on the instance since the listing) are
                # not counted as fetched; the pull itself still succeeds
                missing = set(left) if isinstance(left, (list, tuple, set)) else set()
            got = [f for f in todo if f["path"] not in missing]
            result.update(fetched=len(got), mb=round(sum(f["size"] for f in got) / 1e6, 1))
            failure = None
        except (SystemExit, remote.Unreachable, ValueError, KeyError, OSError, subprocess.SubprocessError,
                tarfile.TarError) as e:  # TarError: the stream broke (a dropped ssh)
            failure = str(e)[:300] or type(e).__name__
            if rec.get("race") and rec.get("synthetic") and "No job named" in failure:
                failure = None  # MT: a race's run whose folder was never made there (its runner died first): empty
                result["empty"] = True

        ended = self.now()
        entry.update(state="done" if failure is None else "failed", updated=ended,
                     speed=entry["bytes_done"] / max(ended - started, 0.001), **{k: result[k] for k in ("fetched", "mb")})
        if failure is None:
            entry.update(files_done=entry["files_total"], bytes_done=entry["bytes_total"])
            entry["speed"] = entry["bytes_done"] / max(ended - started, 0.001)
        else:
            entry["error"] = failure
        self._download_write(entry)

        def change(r):
            r["pulled_at"] = self.now()
            if failure is None:
                r["folder"] = result["folder"]
                r["downloaded"] = sorted(set(r.get("downloaded") or []) | (set(kinds) - set(MANUAL_KINDS)))
                r["downloaded_files"] = r.get("downloaded_files", 0) + result["fetched"]
                r["downloaded_mb"] = round(r.get("downloaded_mb", 0.0) + result["mb"], 1)
                r.pop("pull_error", None)
                if final:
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

    def pull_now(self, key: str, kinds: list[str]) -> dict:
        """A download asked for by hand: refused while the looker is already pulling this run, or when the run's
        instance is gone. Otherwise like pull()."""
        rec = self.load_run(key)
        if rec is None:
            raise Refused(f"No run {key!r} on record (see runs).")
        bad = [k for k in kinds if k not in DOWNLOAD_KINDS and k not in MANUAL_KINDS]
        if bad or not kinds or (set(kinds) & set(MANUAL_KINDS) and len(kinds) > 1):
            raise Refused(f"Pick what to download: {', '.join(DOWNLOAD_KINDS)}.")
        iid = str(rec["instance"])
        inst = self.read()["instances"].get(iid)
        if inst is None or inst.get("gone"):
            raise Refused(f"Instance {iid} is gone: its files can no longer be downloaded.")
        if self._moving():
            raise Refused("The downloads folder is being moved; try again when that is done.")
        mark = ("pull", key)
        elsewhere = any(e.get("run") == key and e.get("state") == "going" and e.get("pid") not in (None, os.getpid())
                        for e in self.downloads())  # another program (a daemon) is pulling it
        with self.guard:
            if mark in self.busy or elsewhere:
                raise Refused("A download of this run is already going; it finishes on its own.")
            self.busy.add(mark)
        try:
            return self.pull(inst, key, list(kinds), manual=True)
        finally:
            with self.guard:
                self.busy.discard(mark)

    # ---------------------------------------------------------------- changing the downloads folder

    def move_blockers(self, held: bool = False) -> str:
        """Why the downloads folder cannot be changed or moved now ("" when it can): a download is going. held: the
        downloads lock is already held by the caller."""
        if any(e.get("state") == "going" for e in (self._downloads(15.0) if held else self.downloads())):
            return "A download is going. Change the folder when it has finished."
        with self.guard:
            if any(m and m[0] == "pull" for m in self.busy):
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

    def stop_run(self, name: str, kill: bool = False) -> dict:
        """The WebUI's Stop (or Kill) on the instance that runs this job; name may be an instance id instead."""
        st = self.read()
        job = ""
        if name in st["instances"]:
            inst = st["instances"][name]
        else:
            rec = next(iter(self.runs(state="running", job=name)), None)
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
        return dict(json.loads(done.stdout), instance=inst["id"])

    def stop_entry(self, entry: str, kill: bool = False) -> dict:
        """MT: the Monitor's Stop of a sent run: the run record of this entry id (never matched by job name), on its
        instance, while the record says it runs; the agent's stop always gets --job (it refuses when another job has
        taken over there). A refusal is raised as it is: no wider stop is ever tried after it.
        0.9.0: a whole race's entry stops the whole race (the agent's stop --race NAME: STOP in its race folder ends
        the current run cleanly and cancels the rest); a split race's entry is one run and stops that run only."""
        race = next((r for r in self.read()["races"].values()
                     if entry and not r.get("split") and r.get("entry") == entry), None)  # MT
        if race is not None:
            if race.get("state") != "running" or race.get("instance") is None:
                raise Refused(f"The race {race['name']} is not running on vast.ai (as far as the last look saw), so "
                              "nothing was stopped.")
            inst = self.instance(race["instance"])
            done = self.remote_for(inst).agent("stop", "--race", str(race["name"]), retry=False)
            if done.returncode == remote.SSH_FAILED:
                raise Refused(f"Instance {inst['id']} could not be reached, so the race may still run: try Stop "
                              "again in a moment.")
            if done.returncode != 0:  # the agent refuses a race that is not running: it had already ended there
                said = (done.stderr or b"").decode("utf-8", "replace").strip().removeprefix("[refused] ")
                return {"stopped": None, "already_ended": True, "note": said or "the race had already ended",
                        "instance": inst["id"], "race": race["name"]}
            return dict(json.loads(done.stdout or b"{}"), instance=inst["id"], race=race["name"])
        recs = [r for r in self.runs() if entry and r.get("entry") == entry]
        if len(recs) > 1:  # MT: several runs of one entry are a whole race's: never one of them alone
            raise Refused("That entry is a whole race whose record is gone here, so nothing was stopped.")
        rec = recs[0] if recs else None
        if rec is not None and rec.get("race") and not (self.read()["races"].get(rec["race"]) or {}).get("split"):
            raise Refused("That run belongs to a whole race: stop the race.")  # MT
        if rec is None or rec.get("state") != "running":
            raise Refused("That run is not running on vast.ai (as far as the last look saw), so nothing was stopped.")
        inst = self.instance(rec["instance"])
        done = self.remote_for(inst).agent("stop", *(["--kill"] if kill else []), "--job", str(rec["job"]),
                                           retry=False)
        if done.returncode != 0:
            raise Refused((done.stderr or b"").decode("utf-8", "replace").strip().removeprefix("[refused] ")
                          or "stop failed")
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
            self.event(st, "instance_updated", instance=int(inst["id"]), version=(update.get("to") or {}).get("version"),
                       was=(update.get("from") or {}).get("version"), note=update.get("note"))
        else:
            self.event(st, "update_failed", instance=int(inst["id"]),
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
        (or force); an update going, a run being sent or a reboot already under way need force. The fleet then waits
        for it (REBOOT_GRACE) before an instance out of reach or not running on vast.ai counts as down or gone."""
        iid = str(iid)
        known = self.read()["instances"].get(iid)  # MT (amendment 2): never RulZ AI Trainer's instance
        if known is not None and known.get("rt") is not False:
            rt = known.get("rt")
            if rt is None:  # unknown: vast.ai's listing decides, and one that cannot be read refuses
                try:
                    raw = next((i for i in self.list_instances() if str(i.get("id")) == iid), None)
                except (remote.Unreachable, ValueError):
                    raw = None
                rt = True if raw is None else self.rt_of(raw)
            if rt:
                raise Refused(f"Instance {iid} belongs to {music_identity.RT_APP} (or that could not be ruled out): a "
                              f"reboot would kill its runs, so {music_identity.APP} never reboots it.")
        snap = self.snapshots().get(iid) or {}
        running = next(iter(self.runs(instance=iid, state="running")), None)
        job = (running or {}).get("job") or ((snap.get("job") or {}).get("job") if snap.get("job_running") else None)
        # the container's start time, to tell the new one by: only from a recent look (it may have restarted since)
        fresh = snap.get("ok") and self.now() - (snap.get("polled") or 0) < 120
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
            if self._updating(inst, snap) and not force:
                raise Refused(f"Instance {iid} is updating its {music_identity.APP}: a reboot now can leave the update "
                              "half done.")  # MT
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
            self.event(st, "instance_rebooting", instance=int(iid), job=job)
        with self.guard:
            self.remotes.pop(iid, None)  # vast.ai may give it another port when it comes back
        return {"instance": int(iid), "state": "rebooting", "killed": job, "said": said.strip()}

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
        changed there (by rulz_remote.py sync); force updates under a running job.
        MT (amendment 2): the agent's update brings MT's own checkout (REMOTE_DIR) up to date and restarts only the
        supervisor program music_identity.SERVICE ("rulzmusic"); never RulZ AI Trainer's program and never the
        container (no vast.ai call here), so it is safe on an instance shared with RulZ AI Trainer."""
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
            return dict(reply, instance=int(iid))
        if code == remote.SSH_FAILED:
            raise Refused(f"Instance {iid} dropped out of reach during the update ({message or 'no answer'}). An "
                          "update that had started goes on there; its card says when it is done.")
        raise Refused(str(reply.get("error") or message or f"The update on instance {iid} failed (exit {code})."))

    def webui_link(self, iid) -> dict:
        """The address of an instance's own WebUI, with the Instance Portal's token in it so the browser is signed in
        (as vast.ai's Open button does). Asked of the instance each time: the token is never kept here."""
        iid = str(iid)
        if self._usable(iid).get("rt"):  # MT (amendment 2): the Music Trainer's WebUI does not run there
            raise Refused(f"Instance {iid} belongs to {music_identity.RT_APP}: {music_identity.APP}'s WebUI does not "
                          "run there (its runs are followed from this PC).")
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
        return {"instance": int(iid), "url": portal_url(info.get("scheme"), ip, host_port, info.get("path"),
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
                except BaseException:  # MT (from RT 4.113.1): let go (a damaged state file, say), so the next hold
                    self.ticker.close()  # recovers first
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
        if act:
            self.check_state()  # MT: a damaged state file is "nothing known", never "nothing queued"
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
            for iid, snap in snaps.items():
                if iid in st["instances"]:
                    self.observe(st, st["instances"][iid], snap)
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
        return snaps

    def step(self, every: float | None = None) -> bool:
        """For a loop: look when this object is the looker, there is something to look at, and a look is due.
        True when it looked."""
        if not self.hold():
            return False
        with self.lock:
            st = self._read()
            problem = self.state_problem
        if problem:  # MT (from RT 4.113.1): a damaged state file is "nothing known", never "nothing to look at"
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
        for iid in sorted(st["instances"], key=int):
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
            line = {"id": int(iid), "label": inst.get("label"), "gpu": inst.get("gpu"), "dph": inst.get("dph"),
                    "state": state, "status": inst.get("status"), "error": inst.get("error"),
                    "accept": inst.get("accept", True), "reserved": inst.get("reserved"),
                    "rt": inst.get("rt"),  # MT: RulZ AI Trainer's instance (no reboot, no Open WebUI; amendment 2)
                    "webui_running": snap.get("webui_running"),
                    "disk_free_gb": snap.get("disk_free_gb"), "disk_total_gb": snap.get("disk_total_gb"),
                    "gpus": snap.get("gpus"), "datasets": snap.get("datasets"),
                    "age": round(now - snap["polled"]) if snap.get("polled") else None,
                    "queue": (snap.get("queue") or {}).get("waiting") or None,
                    "trainer": snap.get("trainer") or None, "update": snap.get("update") or None}
            latest, trainer = inst.get("latest") or {}, snap.get("trainer") or {}
            if latest.get("behind") and latest.get("of") and latest.get("of") == trainer.get("commit"):
                line["newer"] = {"version": latest.get("version"), "behind": latest["behind"]}  # from the last check
            if job and state in ("running", "starting", "idle", "updating"):
                line["job"] = {k: job.get(k) for k in ("job", "stage", "step", "total", "loss", "avg_loss", "lr",
                                                       "eta", "elapsed", "error", "done", "step_time", "steps",
                                                       "eta_seconds", "peak_vram_gb", "last_probe")
                              if job.get(k) is not None}  # MT: MT's numbers, the last probe set's summary
                line["job"]["running"] = bool(snap.get("job_running"))
                line["metrics"] = metrics_of(snap, inst.get("dph")) if snap.get("job_running") else None
                line["series"] = snap.get("series")
            instances.append({k: v for k, v in line.items() if v is not None})
        cursor = st["readers"].get("cli", 0)
        return {"looking": self.someone_looks(), "looked": round(now - st["ticked"]) if st.get("ticked") else None,
                "discover_error": st.get("discover_error"), "instances": instances, "queue": self.queue_view(st),
                "races": [self.race_line(r) for r in sorted(st["races"].values(), key=lambda r: r.get("created") or 0,
                                                            reverse=True)],  # MT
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

    @staticmethod
    def race_line(race: dict) -> dict:
        """MT: a race in a listing (whole or split): its setting and values, state, instance, runs with their states,
        the entry that stops a whole race."""
        return {k: v for k, v in {
            "name": race["name"], "setting": race.get("setting"), "values": race.get("values"),
            "split": bool(race.get("split")), "state": race.get("state"), "instance": race.get("instance"),
            "entry": race.get("entry"), "entries": race.get("entries"), "current": race.get("current"),
            "folder": race.get("folder"), "send": race.get("send"), "error": race.get("error"),
            "runs_done": sum(1 for r in race["runs"] if r.get("state") in ("done", "error", "ended", "lost", "failed",
                                                                          "removed")),
            "runs_total": len(race["runs"]), "ended": race.get("ended"),
            "runs": [{k: v for k, v in r.items() if v is not None} for r in race["runs"]]}.items() if v is not None}

    def races(self) -> list[dict]:
        """MT: every race on record (whole and split), newest first."""
        return [self.race_line(r) for r in sorted(self.read()["races"].values(),
                                                  key=lambda r: r.get("created") or 0, reverse=True)]

    def group(self, name: str, runs: list[dict] | None = None, st: dict | None = None) -> dict:
        """A race's runs side by side (MT: whole or split, in the race's own order) with each run's state and its
        latest probe summary (style drift, held-out similarity, PQ, memorization flags as the trainer wrote them).
        MT: no winner and no "best" (the owner's 0.4.0 decision: no automatic best marker). A race's run not on
        record yet is listed with its state from the race (pending, failed, removed).
        runs, st: runs() (all of them) and read(), when the caller has them (a page that shows many races)."""
        st = self.read() if st is None else st
        race = st["races"].get(name)
        recs = self.runs(group=name) if runs is None else [r for r in runs if r.get("group") == name]
        if race is not None:
            recs = [r for r in recs if r.get("entry") in race.get("entries", [])] or recs
        by_job: dict[str, dict] = {}
        for rec in recs:  # newest first: the newest record of each run
            by_job.setdefault(str(rec.get("job")), rec)
        order = [r["name"] for r in race["runs"]] if race is not None else sorted(by_job)
        parts = []
        for job in order:
            rec = by_job.get(job)
            if rec is None:
                run = next((r for r in (race or {}).get("runs", []) if r["name"] == job), {})
                parts.append({k: v for k, v in {"job": job, "state": run.get("state") or "pending",
                                                "instance": run.get("instance")}.items() if v is not None})
                continue
            line = self.run_line(rec)
            line.pop("best", None)
            line.pop("best_step", None)
            probes = [p for p in rec.get("probes") or [] if isinstance(p, dict)]
            probe = probes[-1] if probes else rec.get("last_probe")
            if isinstance(probe, dict):
                line["probe"] = line["last_probe"] = probe  # last_probe: the name the Fleet tab reads
            parts.append(line)
        if not parts:
            raise Refused(f"No runs of a race {name!r} on record yet.")
        waiting = [e["job"] for e in st["queue"]["waiting"] if e.get("group") == name]
        out = {"group": name, "finished": all(p.get("state") not in ("running", "pending") for p in parts)
               and not waiting, "waiting": waiting, "parts": parts}
        if race is not None:
            out["race"] = self.race_line(race)
            out["finished"] = out["finished"] and race.get("state") in RACE_FINAL
        return out

    def set_download(self, modes: dict, every: int | None = None, run: str | None = None) -> dict:
        """Each kind of file's rule (off, end, during), for every run or for one; every: seconds between the
        downloads while a run goes."""
        bad = [f"{k}={v}" for k, v in modes.items() if k not in DOWNLOAD_KINDS or v not in DOWNLOAD_MODES]
        if bad:
            raise Refused(f"Not a download rule: {', '.join(bad)}. Kinds: {', '.join(DOWNLOAD_KINDS)}; "
                          f"rules: {', '.join(DOWNLOAD_MODES)}")
        if run:
            rec = self.find_run(run)
            rec = self.update_run(rec["key"], lambda r: r.update(download={**(r.get("download") or {}), **modes}))
            return {"run": rec["key"], "download": rec["download"]}
        with self.edit() as st:
            st["settings"]["download"].update(modes)
            if every:
                st["settings"]["download_every"] = max(30, int(every))
            return {"download": st["settings"]["download"], "every": st["settings"]["download_every"]}


# ---------------------------------------------------------------- the command line


def show(data) -> None:
    print(json.dumps(data, indent=1, default=str))


def load_config(path: str) -> dict:
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as e:
        raise Refused(f"{path} cannot be read as a config: {e}") from e
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict):
        return data
    try:
        import yaml
    except ImportError as e:
        raise Refused("Reading a YAML config needs PyYAML here: pip install pyyaml (or give a JSON file).") from e
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise Refused(f"{path} is not valid YAML: {e}") from e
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


def check_entries(fleet: Fleet, entries: list[dict]) -> list[dict]:
    """The trainer's own checks on a reachable instance before anything is queued (start --dry-run)."""
    st = fleet.read()
    plans = []
    for entry in entries:
        pool = [i for iid, i in st["instances"].items() if i.get("enabled", True) and not i.get("gone")
                and not i.get("down") and entry.get("instance") in (None, int(iid))]
        if not pool:
            plans.append({"job": entry["job"], "checked": False, "note": "no instance in reach to check it on"})
            continue
        old = {i["id"]: music_identity.songs_too_old(entry["config"], ((fleet.snapshots().get(str(i["id"])) or {})
                                                                       .get("trainer") or {}).get("version")) for i in pool}
        inst = next((i for i in pool if not old[i["id"]]), None)  # MT 0.29.0: one that can take excludes and trims
        if inst is None:
            raise Refused(f"{entry['job']} on instance {pool[0]['id']}: {old[pool[0]['id']]}")
        done = fleet.remote_for(inst).agent(*fleet.start_args(entry, dry_run=True),
                                            config=fleet.start_input(entry, entry["config"]))  # MT: a race's request
        if done.returncode == 0:
            try:
                plan = json.loads(done.stdout)
            except ValueError:  # MT: an answer that is not JSON is no check
                plan = None
            if isinstance(plan, dict):  # MT: "ok" says the dry run passed; MT's reply names the family, not an arch
                plans.append({"job": entry["job"], "checked": inst["id"], "ok": True,
                              "arch": plan.get("arch") or plan.get("family"), "steps": plan.get("steps"),
                              "datasets": plan.get("datasets"), "changed": plan.get("changed")})
                continue
            plans.append({"job": entry["job"], "checked": inst["id"], "note": "the instance's check sent no answer"})
            continue
        message = (done.stderr or b"").decode("utf-8", "replace").strip()
        # not a reason to refuse: the dataset is pushed at the start, another instance may have the name free, or
        # this one just dropped out of reach
        fine_later = (entry.get("push") and ("Dataset folder not found" in message
                                             or "Regularisation folder not found" in message)) \
            or ("already exists" in message and len(pool) > 1) or done.returncode == remote.SSH_FAILED
        if not fine_later:
            raise Refused(f"{entry['job']} on instance {inst['id']}: {message}")
        plans.append({"job": entry["job"], "checked": inst["id"], "note": message})
    return plans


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
                        for _, inst in sorted(st["instances"].items(), key=lambda kv: int(kv[0]))],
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


def own_settings(config: dict, job: str, sets) -> dict:
    """MT: a copy of an earlier config for a new run: the KEY=VALUE changes made (train.steps=300; the value read as
    YAML), its name and run folder the new job's. The agent's start takes the config as it is, no --set and no --job."""
    config = copy.deepcopy(config)
    for item in sets:
        key, sep, text = item.partition("=")
        parts = key.strip().split(".")
        if not sep or not all(parts):
            raise Refused(f"Not KEY=VALUE: {item!r}")
        try:
            value = json.loads(text)
        except ValueError:
            try:
                import yaml
            except ImportError:
                value = text
            else:
                try:
                    value = yaml.safe_load(text)
                except yaml.YAMLError as e:
                    raise Refused(f"Not a value: {item!r}") from e
        place = config
        for part in parts[:-1]:
            if place.get(part) is None:
                place[part] = {}
            place = place[part]
            if not isinstance(place, dict):
                raise Refused(f"{key}: {part} is one value, not a section of settings.")
        place[parts[-1]] = value
    if job:
        config.update(name=job, output_dir=f"output/{job}")
    return config


def cmd_queue(fleet: Fleet, args) -> int:
    action = args.action or "show"
    if action == "add":
        if bool(args.config) == bool(args.base):
            raise Refused("Say what to start from: --config FILE or --from JOB[@INSTANCE] (one of them).")
        config = load_config(args.config) if args.config else config_from(fleet, args.base)
        race = load_config(args.race) if args.race else None  # MT: race_plan's plain data, as a JSON/YAML file
        if args.split and race is None:
            raise Refused("--split needs --race FILE (a race made by the WebUI's race planner).")
        if race is None:  # MT
            config = own_settings(config, args.job, args.set)
        elif args.set:
            raise Refused("--set does not go with --race: change the race's own settings.")
        config = with_song_lists(config, args.push)  # MT 0.29.0
        if race is not None and isinstance(race.get("runs"), list):
            race = {**race, "runs": [{**r, "config": with_song_lists(r["config"], args.push)}
                                     if isinstance(r, dict) and isinstance(r.get("config"), dict) else r
                                     for r in race["runs"]]}
        download = dict(item.split("=", 1) for item in args.download if "=" in item)
        wanted = {"job": args.job or (race or {}).get("name") or "", "config": config, "sets": args.set,
                  "instance": args.instance, "push": args.push, "download": download,
                  "split": bool(args.split), "label": args.label, "race": race,
                  "output_root": args.output_root or None}  # MT
        entries = fleet.plan(**wanted)
        plans = None if args.no_check else check_entries(fleet, entries)
        fleet.enqueue(entries=entries)
        show({"queued": [{"id": e["id"], "job": e["job"], "kind": e.get("kind"), "group": e["group"]}  # MT
                         for e in entries], "checks": plans, "looking": fleet.someone_looks(),
              "queue": fleet.queue_view()})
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
    if not modes and not args.every:
        st = fleet.read()["settings"]
        show({"download": st["download"], "every": st["download_every"], "kinds": DOWNLOAD_KINDS,
              "rules": DOWNLOAD_MODES})
        return 0
    show(fleet.set_download(modes, args.every, args.run))
    return 0


def cmd_pull(fleet: Fleet, args) -> int:
    rec = fleet.find_run(args.name)
    result = fleet.pull_now(rec["key"], args.what or ["logs"])
    show(result)
    return 1 if result.get("error") else 0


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
    try:
        while True:
            fleet.step(args.every)
            for entry in fleet.events(after=seen):
                seen = entry["seq"]
                print(json.dumps(entry, default=str), flush=True)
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


def cmd_update(fleet: Fleet, args) -> int:
    if args.check:
        show(fleet.check_update(args.id))
        return 0
    print(f"[fleet] updating instance {args.id}: fetching the newest {music_identity.APP}, installing what changed, "
          "restarting its WebUI", file=sys.stderr, flush=True)  # MT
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
    ap.add_argument("--key", help=f"ssh private key; default: ssh's own choice, or {remote.ENV_KEY}")  # MT
    ap.add_argument("--dir", default=os.environ.get(remote.ENV_DIR) or remote.REMOTE_DIR,
                    help="the install on the instances")
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name, func, help_=""):
        p = sub.add_parser(name, help=help_ or (func.__doc__ or "").split("\n")[0])
        p.set_defaults(func=func)
        return p

    p = command("status", cmd_status, "every instance with its run, the queue, the watches")
    p.add_argument("--no-poll", action="store_true", help="only what the last look saw")
    p.add_argument("--series", action="store_true", help="with the loss and probe series and the datasets")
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
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="add: change a setting, e.g. train.steps=300")  # MT: no --preset (MT has none)
    p.add_argument("--instance", type=int, help="add: only this instance may take it")
    p.add_argument("--push", action="append", default=[], metavar="FOLDER",
                   help="add: a local dataset folder to copy to the instance's datasets/ first when it is not there")
    p.add_argument("--download", action="append", default=[], metavar="KIND=RULE",
                   help="add: this run's own download rule (see download)")
    p.add_argument("--race", help="add: a race (JSON or YAML: name, setting, values, runs) made by the WebUI")  # MT
    p.add_argument("--split", action="store_true",
                   help="add: the race's runs at the same time, one per idle instance (else one after another on one)")
    p.add_argument("--output-root", default="", help="add: the WebUI's output folder (the run folders go there)")
    p.add_argument("--label", default="")
    p.add_argument("--no-check", action="store_true", help="add: skip the trainer's checks on an instance")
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
    p = command("group", cmd_group, "a race's runs side by side with their last probe summary (no winner)")  # MT
    p.add_argument("name")
    p = command("download", cmd_download, "each kind of file's download rule: KIND=off|end|during")
    p.add_argument("rules", nargs="*", metavar="KIND=RULE", help=f"kinds: {', '.join(DOWNLOAD_KINDS)}")
    p.add_argument("--every", type=int, help="seconds between downloads while a run goes")
    p.add_argument("--run", help="for this run only")
    p = command("pull", cmd_pull, "download a run's files now")
    p.add_argument("name")
    p.add_argument("--what", action="append", choices=tuple(DOWNLOAD_KINDS))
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
    p = command("update", cmd_update, f"update an instance's {music_identity.APP} to the newest and restart its WebUI")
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
