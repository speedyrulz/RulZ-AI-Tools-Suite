"""The run queue of this PC: training runs that wait and are started one after another, each with an optional dataset
preparation first. No NiceGUI and no torch in here.

The list is `<app folder>/.webui_queue.json`. watchers.py calls `tick` about every 2 seconds, so the queue goes on
with the browser closed, as long as the app runs. Jobs are started through the same JobManager and PrepJob as the
buttons on the pages, so one GPU job at a time, the job records and the Monitor work as always.

An item is `{"id", "name", "config", "prepare", "train_anyway", "state", "job_dir", "prep_dir", "left", "note"}`.
`config` is fixed when it is added; the dataset is read when it starts. `left` holds the songs its preparation did not
get done: other ones that miss something when it is to train (added while it waited) are prepared first. Its state
goes waiting -> (preparing -> ready ->) running -> done, failed or stopped. The file is read again for every step and
changed only under its lock, so two tabs (or two WebUIs) cannot start an item twice. An item is saved as running
before its trainer starts: a run whose start or end was missed is looked up in its own folder and never started again.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

from ..prep.store import file_lock
from . import prep, statefile
from .jobs import (LOG_FILE, PREP_LOG_FILE, STATUS_FILE, STOP_FILE, JobBusy, JobError, display_state, job_taken,
                   prep_display_state, prep_job_dir, read_status, request_stop, suggest_free_name, tail_lines)
from .runconfig import to_yaml, validate_config
from .settings import app_dir

QUEUE_FILE = ".webui_queue.json"
LOCK_FILE = ".webui_queue.lock"
VERSION = 1
WAITING = ("waiting", "ready")  # ready: its dataset was prepared
ACTIVE = ("preparing", "running")
ENDED = ("done", "failed", "stopped")
SURE_AFTER = 3  # looks in a row that find a job gone without a result, before it counts as cut off
SHOWN_SONGS = 3  # songs named in the note of a preparation with failures
ASK_GPU_AGAIN = 300  # seconds until torch is asked again for the training GPU when it could not say
RESTARTED = "The app was restarted, so the queue is paused."

_GPU_UUID = "import torch\nprint(torch.cuda.get_device_properties(0).uuid)\n"


def _find(data: dict, item_id: str) -> dict | None:
    return next((i for i in data["items"] if i["id"] == item_id), None)


def _first(data: dict, states: tuple[str, ...]) -> dict | None:
    return next((i for i in data["items"] if i["state"] in states), None)


def _folder_key(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(path))  # on Windows "My-Run" and "my-run" are one folder


def _checked(data: dict | None) -> dict:
    """The file's content with every key there; Damaged when an item could not be worked with."""
    data = {"paused": False, "note": "", "other_gpu": False, "items": [], **(data or {})}
    items = data["items"]
    if not isinstance(items, list) or not all(
            isinstance(i, dict) and all(isinstance(i.get(k), str) for k in ("id", "name", "job_dir", "prep_dir"))
            and i.get("state") in WAITING + ACTIVE + ENDED and isinstance(i.get("config"), dict)
            and all(isinstance(i["config"].get(k), str) for k in ("dataset", "output_dir"))
            and isinstance(i.get("prepare"), (dict, type(None)))
            and isinstance(i.get("left", []), list) for i in items):
        raise statefile.Damaged("an item of the queue is not complete")
    return data


class RunQueue:
    def __init__(self, folder: Path | None = None) -> None:
        self.folder = folder
        self.reason = ""  # why the next item is not started, from the last tick
        self._seen = False  # this process has read the file before
        self._saved = ""
        self._unsure = 0  # looks in a row that found the active item's job gone without a result
        self._gpu = ""  # the GPU that trains, once torch has said it
        self._ask_gpu_at = 0.0

    @property
    def path(self) -> Path:
        return (self.folder or app_dir()) / QUEUE_FILE

    # ---- the file
    @contextmanager
    def _lock(self) -> Iterator[None]:
        try:
            with file_lock(self.path.with_name(LOCK_FILE)):
                yield
        except TimeoutError as e:
            raise TimeoutError("The run queue is busy. Try again in a moment.") from e

    def _write(self, data: dict) -> None:
        statefile.write(self.path, VERSION, data)
        self._saved = json.dumps(data)

    def _load_locked(self) -> dict:
        try:
            data = _checked(statefile.read(self.path, VERSION))
        except statefile.Damaged:
            kept = statefile.set_aside(self.path)
            data = {**_checked(None), "paused": True,
                    "note": f"The queue file was damaged. It was kept as {kept} and the queue starts empty."}
            self._write(data)
        self._saved = json.dumps(data)
        if not self._seen and not data["paused"] and _first(data, WAITING + ACTIVE):
            data.update(paused=True, note=RESTARTED)  # nothing starts by itself after a restart
            self._write(data)
        self._seen = True
        return data

    def _load(self) -> dict:
        if self._seen:
            try:
                return _checked(statefile.read(self.path, VERSION))
            except statefile.Damaged:
                pass
        with self._lock():
            return self._load_locked()

    @contextmanager
    def _edit(self) -> Iterator[dict]:
        """The queue as it is now, for a change; saved at the end when it changed."""
        with self._lock():
            data = self._load_locked()
            yield data
            if json.dumps(data) != self._saved:
                self._write(data)

    # ---- what the pages do
    def add(self, cfg: dict[str, Any], prepare: dict[str, Any] | None = None, train_anyway: bool = False) -> tuple[str, bool]:
        """Add a run with these settings. `prepare`: the Prepare card's choices (`prep.run_form`) when its dataset is
        prepared first; `train_anyway`: also train when songs could not be prepared. Returns the run's name, which is a
        new one when a run folder or another queued run has it, and whether the queue is paused. ValueError when the
        settings are not right."""
        errors = validate_config(cfg)
        if errors:
            raise ValueError(" ".join(errors))
        if prepare is not None:
            prep.build_args(prepare)
        item = {"id": uuid.uuid4().hex, "name": "", "config": copy.deepcopy(cfg), "prepare": copy.deepcopy(prepare),
                "train_anyway": bool(train_anyway), "state": "waiting", "job_dir": "", "prep_dir": "", "left": [],
                "note": ""}
        with self._edit() as data:
            self._take_free_name(data, item)
            data["items"].append(item)
            paused = bool(data["paused"])
        return item["name"], paused

    def move(self, item_id: str, up: bool) -> None:
        """Swap a waiting run with the one that waits before or after it."""
        with self._edit() as data:
            items = data["items"]
            waiting = [n for n, i in enumerate(items) if i["state"] in WAITING]
            at = next((k for k, n in enumerate(waiting) if items[n]["id"] == item_id), None)
            to = None if at is None else at + (-1 if up else 1)
            if to is not None and 0 <= to < len(waiting):
                a, b = waiting[at], waiting[to]
                items[a], items[b] = items[b], items[a]

    def remove(self, item_id: str) -> None:
        with self._edit() as data:
            item = _find(data, item_id)
            if item is not None and item["state"] in ACTIVE:
                raise ValueError(f"{item['name']} has started: stop it first.")
            data["items"] = [i for i in data["items"] if i["id"] != item_id]

    def stop_preparing(self, item_id: str) -> None:
        """Ask the preparation of this run to stop after the song it is on, and pause the queue."""
        with self._edit() as data:
            item = _find(data, item_id)
            if item is None or item["state"] != "preparing":
                raise ValueError("The preparation has already ended.")
            request_stop(item["prep_dir"])
            data.update(paused=True, note=_stopped(item))

    def clear_ended(self) -> None:
        with self._edit() as data:
            data["items"] = [i for i in data["items"] if i["state"] not in ENDED]

    def pause(self) -> None:
        with self._edit() as data:
            data.update(paused=True, note="")

    def resume(self) -> None:
        with self._edit() as data:
            data.update(paused=False, note="")

    def set_other_gpu(self, on: bool) -> None:
        """Whether a run may start while Render on this PC works on another GPU than the one that trains."""
        with self._edit() as data:
            data["other_gpu"] = bool(on)

    def view(self) -> dict[str, Any]:
        """What the Monitor's card shows."""
        data = self._load()
        waiting = [i["id"] for i in data["items"] if i["state"] in WAITING]
        rows = []
        for i in data["items"]:
            steps = (i["config"].get("train") or {}).get("steps")
            rows.append({"id": i["id"], "name": i["name"], "state": i["state"], "note": str(i.get("note") or ""),
                         "about": f"{Path(i['config']['dataset']).name}, {steps} steps"
                                  + (", prepared first" if i.get("prepare") else ""),
                         "up": i["id"] in waiting[1:], "down": i["id"] in waiting[:-1],
                         "removable": i["state"] not in ACTIVE, "stoppable": i["state"] == "preparing"})
        return {"paused": bool(data["paused"]), "note": str(data["note"] or ""), "reason": self.reason,
                "other_gpu": bool(data["other_gpu"]), "items": rows}

    def is_running(self, job_dir: str | Path) -> bool:
        """Whether this run folder is the queued run that trains now."""
        item = _first(self._load(), ("running",))
        return item is not None and Path(item["job_dir"]) == Path(job_dir)

    def holds_power(self) -> bool:
        """Whether sleep or shutdown has to wait for the queue: it still has work and is not paused."""
        data = self._load()
        return not data["paused"] and _first(data, WAITING + ACTIVE) is not None

    # ---- the watcher thread
    def tick(self, st: Any, running: Callable[[], list[str]]) -> dict[str, Any]:
        """One step: look after the item that works, or start the next one; never both, so that the watchers see a run
        end before the next one takes its job record. `running()` lists what uses this PC now. Returns `working` (keep
        the PC awake), `started` (the job record of a training started now) and `failed` (events of items that failed
        without a run of their own, which nobody else reports)."""
        out: dict[str, Any] = {"working": False, "started": None, "failed": []}
        try:
            data = self._load()
            item = _first(data, ACTIVE)
            if item is not None:
                self.reason = ""
                self._watch(st, item, out)
            elif data["paused"] or _first(data, WAITING) is None:
                self.reason = ""
            else:
                self.reason = self._busy(running, bool(data["other_gpu"]))
                if not self.reason:
                    self._start_next(st, _first(data, WAITING), out)
        except OSError as e:
            self.reason = f"The queue file cannot be used now: {e}"
        return out

    def _alive(self, st: Any, item: dict) -> bool:
        job, folder = (st.jobs, item["job_dir"]) if item["state"] == "running" else (st.prep, item["prep_dir"])
        if not job.is_running():
            return False
        rec = job.record()
        return rec is None or Path(rec["job_dir"]) == Path(folder)  # None: the record cannot be read just now

    def _watch(self, st: Any, item: dict, out: dict) -> None:
        if self._alive(st, item):
            self._unsure, out["working"] = 0, True
            return
        state, note, stopped, sure, left = self._result(item)
        if not sure:  # a file may be unreadable for a moment, or another WebUI is just starting it
            self._unsure += 1
            if self._unsure < SURE_AFTER:
                out["working"] = True
                return
        self._unsure = 0
        with self._edit() as data:
            now = _find(data, item["id"])
            if now is None or now["state"] != item["state"] or self._alive(st, now):
                return
            if now["state"] == "running":  # keep the songs it trained on that could not be prepared
                note = " ".join(n for n in (now.get("note"), note) if n)
            now.update(state=state, note=note, left=left)
            if stopped:
                data.update(paused=True, note=_stopped(now))
            more = not data["paused"] and _first(data, WAITING) is not None
        out["working"] = more  # no gap to fall asleep in before the next one starts
        if item["state"] == "preparing" and state == "failed":
            out["failed"].append(_failure(item, note))

    def _result(self, item: dict) -> tuple[str, str, bool, bool, list[str]]:
        """What became of an item whose job is gone, from its own files: (its new state, note, stopped by the user,
        certain, songs that were not prepared)."""
        training = item["state"] == "running"
        folder = Path(item["job_dir"] if training else item["prep_dir"])
        status = read_status(folder)
        state = (display_state if training else prep_display_state)(status, False)
        stopped = state == "stopped" or (folder / STOP_FILE).exists()
        if state == "done":
            if training:
                return "done", "", stopped, True, item.get("left") or []
            state, note, left = self._prepared(item)
            return state, note, stopped, True, left
        if state == "failed":
            return "failed", str((status or {}).get("error") or "It failed. See its log."), stopped, True, []
        if stopped:
            return "stopped", "" if training else "Stopped while its dataset was prepared.", True, True, []
        if state != "none":
            note = "It was cut off before it finished."
        elif (folder / STATUS_FILE).exists():
            note = "Its status file cannot be read. See its log."
        else:
            note = (tail_lines(folder / (LOG_FILE if training else PREP_LOG_FILE), 1).strip()
                    or "It did not start, or its folder is gone.")
        return "failed", note, False, False, []

    def _prepared(self, item: dict) -> tuple[str, str, list[str]]:
        """The state and note after a preparation that ended as done, and the songs that miss something: it ends as
        done too when single songs failed."""
        try:
            songs = prep.unprepared(item["config"]["dataset"], item["prepare"], item["config"].get("exclude"))
        except (OSError, ValueError) as e:
            return "failed", f"The prepared songs could not be checked: {e}", []
        if not songs:
            return "ready", "", []
        note = f"{len(songs)} song{'' if len(songs) == 1 else 's'} could not be prepared: {', '.join(songs[:SHOWN_SONGS])}"
        note += f" and {len(songs) - SHOWN_SONGS} more." if len(songs) > SHOWN_SONGS else "."
        trained = bool(item.get("train_anyway"))
        return "ready" if trained else "failed", note + (" Trained anyway." if trained else " Not trained."), songs

    def _busy(self, running: Callable[[], list[str]], other_gpu: bool) -> str:
        try:
            found = list(running())
        except Exception:  # noqa: BLE001  (a damaged job record: whatever it names may still use the GPU)
            found = ["what runs on this PC could not be read"]
        render = self._render(other_gpu)
        return "; ".join(found + ([render] if render else []))

    def _render(self, other_gpu: bool) -> str:
        """The reason when Render on this PC has work or keeps its model on a GPU, else ""."""
        page = sys.modules.get(f"{__package__}.fleet_page")  # not loaded: no helper was ever started
        helpers = getattr(page, "RENDER_HELPERS", None)
        for iid in list(helpers._procs) if helpers is not None else []:
            gpus = helpers.gpu_of(iid)
            if gpus is None:  # it ended
                continue
            status = helpers.read_status(iid) or {}
            state = status.get("state")
            if state in ("idle", "stopped", "not_ready") or (state in ("connecting", "error") and not status.get("job")):
                continue  # no model is loaded
            if not other_gpu:
                return "Render on this PC is using a GPU"
            training = self._training_gpu()
            if training in gpus:
                return "Render on this PC is using the GPU that trains"
            if not training or any(g.startswith("index:") for g in gpus):  # no UUID to compare
                return "Render on this PC is using a GPU that may be the one that trains"
        return ""

    def _training_gpu(self) -> str:
        """The UUID of the GPU a run trains on (torch's device 0), as renderhelper_ctl.gpu_key spells it; "" when torch
        cannot say (it is asked again later). In a child process: the WebUI does not load torch."""
        if not self._gpu and time.monotonic() >= self._ask_gpu_at:
            try:
                self._gpu = subprocess.run([sys.executable, "-c", _GPU_UUID], capture_output=True, text=True, timeout=120,
                                           check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) \
                    .stdout.strip().splitlines()[-1].strip().lower().removeprefix("gpu-")
            except (OSError, subprocess.SubprocessError, IndexError):
                self._ask_gpu_at = time.monotonic() + ASK_GPU_AGAIN
        return self._gpu

    def _take_free_name(self, data: dict, item: dict) -> None:
        """Give the item a name whose run folder is free and that no other item of the queue will use."""
        cfg, folder = item["config"], Path(item["config"]["output_dir"])
        used = {_folder_key(i["config"]["output_dir"]) for i in data["items"]
                if i["id"] != item["id"] and i["state"] in WAITING + ACTIVE}
        name = suggest_free_name(folder.parent, folder.name,
                                 lambda root, n: job_taken(root, n) or _folder_key(Path(root) / n) in used)
        if name != folder.name:
            cfg["output_dir"] = str(folder.parent / name)
        item["name"] = cfg["name"] = name

    def _start_next(self, st: Any, seen: dict, out: dict) -> None:
        """Start `seen`, the item that was the next one when the queue was read."""
        event, state, note, left = None, "ready", "", []
        if seen["state"] == "ready" and seen["prepare"]:  # songs can be new or changed since its preparation
            state, note, left = self._prepared(seen)
        with self._edit() as data:
            item = _first(data, WAITING)
            if data["paused"] or item is None or _first(data, ACTIVE) is not None \
                    or (item["id"], item["state"]) != (seen["id"], seen["state"]):
                return  # another tab or WebUI was quicker
            before, cfg = copy.deepcopy(item), item["config"]
            if item["prepare"] and (item["state"] == "waiting" or Counter(left) - Counter(item.get("left") or [])):
                folder = prep_job_dir(Path(cfg["output_dir"]).parent, cfg["dataset"], prep.utc_stamp())
                item.update(state="preparing", prep_dir=str(folder), note="")
            else:
                self._take_free_name(data, item)
                item.update(state="running", job_dir=cfg["output_dir"], note=note, left=left)
            self._write(data)  # before the start: whatever happens now, it is never started twice
            try:
                if not Path(cfg["dataset"]).is_dir():
                    raise ValueError(f"The dataset folder {cfg['dataset']} does not exist.")
                if state == "failed" and not left:  # the songs could not be checked
                    raise ValueError(note)
                errors = validate_config(cfg)  # the app may be a newer one than when the run was added
                if errors:
                    raise ValueError(" ".join(errors))
                if item["state"] == "preparing":
                    hf_cache = str((cfg.get("model") or {}).get("hf_cache_dir") or "")
                    st.prep.start(folder, cfg["dataset"], prep.build_args(item["prepare"], hf_cache_dir=hf_cache))
                else:
                    out["started"] = st.jobs.start(cfg["output_dir"], to_yaml(cfg))
                out["working"] = True
            except JobBusy as e:  # started by hand at the same moment: this one keeps waiting
                item.clear()
                item.update(before)
                self.reason = str(e)
            except (JobError, OSError, ValueError) as e:
                item.update(state="failed", note=str(e))
                event = _failure(item, str(e))
                out["working"] = _first(data, WAITING) is not None
        if event:
            out["failed"].append(event)


def _stopped(item: dict) -> str:
    return f"You stopped {item['name']}, so the queue is paused."


def _failure(item: dict, note: str) -> dict:
    return {"kind": "run_failed", "run": item["name"], "folder": item["config"]["output_dir"], "detail": note}
