"""Process-wide, local-only completion watcher for the WebUI."""
from __future__ import annotations

import importlib
import json
import logging
import math
import os
from pathlib import Path
import sys
import threading
import time

from .settings import app_dir

log = logging.getLogger(__name__)
SETTLE_SECONDS = 90
COUNTDOWN_SECONDS = 60
GAP_SECONDS = 10  # a longer gap between two ticks (the PC slept; time.monotonic counts on) does not count as waiting
clock = time.monotonic
_lock = threading.RLock()
_tick_lock = threading.Lock()  # one tick at a time; the slow reads happen under it, not under _lock
_blockers = None  # (blockers, clock time) from the last tick, for after_queue_view()
_last_tick = None
_tries = {}
_thread = None
_stop = None
_notifier = None
_reader = None
_job_notes = None  # jobnotes.FleetNotes: the launcher's notes for the Fleet's runs, a reader of their own
_loaded = False
_action = "nothing"
_command = ""
_state = "idle"
_seen_busy = False
_since = None
_notice_busy = False
_notice_since = None
_baseline = False
_jobs = {}
_awake = False  # Windows is kept awake for the run queue (set and released by the watcher thread)
RUN_FIELDS = ("state", "download", "final_pull", "pull_fails")  # what the blockers need of a Fleet run's record
RUN_FILE_AGE = 5  # seconds: a younger file is read every time, a rewrite may leave its time and size the same
_run_files = {}  # path -> (stamp or None = read again, RUN_FIELDS of the record): replaced whole by each _fleet_runs()


def _identity():
    folder = str(Path(__file__).resolve().parents[2] / "scripts" / "vast")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import music_identity
    return music_identity


def _read(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return default
    if not isinstance(data, type(default)):
        raise ValueError("Unexpected state format")
    return data


def _save(action, command):
    path = app_dir() / ".webui_after_queue.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps({"action": action, "command": command}), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _load():
    global _loaded, _action, _command, _state
    if _loaded:
        return
    try:
        data = _read(app_dir() / ".webui_after_queue.json", {})
        action, command = data.get("action"), data.get("command", "")
        if action in ("sleep", "hibernate", "shutdown", "command") and isinstance(command, str):
            _action, _command, _state = action, command, "waiting"
    except (OSError, ValueError, TypeError):
        pass
    _loaded = True


def notifier():
    global _notifier
    with _lock:
        if _notifier is None:
            try:
                notify = importlib.import_module("rulzmusic.notify")
                _notifier = notify.Notifier(app_dir() / ".webui_notify.json")
            except ImportError:
                return None
        return _notifier


def post(event):
    try:
        target = notifier()
        if target is not None:
            target.post(event)
    except Exception as exc:
        log.warning("Notification failed: %s", type(exc).__name__)


def _race_children(record):
    """The race.json runs listed `running` whose process lives. A missing race.json has none; a damaged one raises
    (RaceJob.is_running() reads a damaged file as no children, so a live trainer of a dead runner would look clear)."""
    from . import jobs
    path = Path(record["job_dir"]) / "race.json"
    if not path.exists():
        return []
    data = _read(path, {})
    runs = data.get("runs")
    if not isinstance(runs, list) or any(not isinstance(r, dict) for r in runs):
        raise ValueError("Invalid race.json")
    return [r for r in runs if r.get("state") == "running" and jobs.process_alive(r.get("pid"), r.get("create_time"))]


def _running():
    """What runs on this PC now, as sentences. A record that cannot be read raises."""
    from . import state
    st = state.get()
    found = []
    for name, label in (("jobs", "Training"), ("race", "A race"), ("encoder", "Encoding"),
                        ("prep", "Dataset preparation"), ("tryit", "A Try it render")):
        job = getattr(st, name)
        # JobManager.record() hides damaged files; inspect them before trusting is_running().
        record = _read(job.record_path, {})
        if record and (not record.get("job_dir") or not record.get("pid")):
            raise ValueError("Invalid job record")
        # race.json first: a damaged one raises here, before RaceJob.is_running() reads it as "no children"
        children = _race_children(record) if name == "race" and record else []
        if children or job.is_running():
            found.append(f"{label} is running on this PC")
    # exports run in this process: without the page's module (or while it still loads) there is none
    exports = getattr(sys.modules.get(f"{__package__}.compare_page"), "exports_running", None)
    if exports is not None and exports() > 0:
        found.append("A Compare export is running on this PC")
    return found


def _local():
    from . import state
    found = _running()
    if state.get().queue.holds_power():
        found.append("Queued runs are waiting on this PC")
    return found


def _fleet_runs(folder):
    """The Fleet's run records, RUN_FIELDS only and read-only. The Fleet keeps every run ever made, so only files that
    changed are parsed again; a record that cannot be used raises and is not kept, so it raises on the next look too."""
    global _run_files
    kept, files, runs = _run_files, {}, []
    if folder.exists():
        for path in folder.glob("*.json"):
            info = os.stat(path)  # before the read: a change in between shows as a new stamp next time
            stamp = (info.st_mtime_ns, info.st_size, info.st_ino)
            entry = kept.get(str(path))
            if entry is None or entry[0] != stamp:
                settled = time.time() - info.st_mtime >= RUN_FILE_AGE
                rec = _read(path, {})
                if not rec.get("key") or not rec.get("state"):
                    raise ValueError("Invalid fleet run")
                entry = (stamp if settled else None, {k: rec[k] for k in RUN_FIELDS if k in rec})
            files[str(path)] = entry
            runs.append(entry[1])
    _run_files = files
    return runs


def _fleet():
    home = _identity().state_home() / "fleet"
    st = _read(home / "state.json", {})
    queue = st.get("queue", {})
    if not isinstance(queue, dict) or any(not isinstance(queue.get(k, []), list) for k in ("waiting", "active")):
        raise ValueError("Invalid fleet queue")
    runs = _fleet_runs(home / "runs")
    snaps = _read(home / "snapshots.json", {})
    if any(not isinstance(v, dict) for v in snaps.values()):
        raise ValueError("Invalid fleet snapshots")
    instances = st.get("instances", {})
    if not isinstance(instances, dict) or any(not isinstance(v, dict) for v in instances.values()):
        raise ValueError("Invalid fleet instances")
    # an instance that was stopped or destroyed keeps its last look for good: only one still there counts
    looks = [s for iid, s in snaps.items() if iid in instances and not instances[iid].get("gone")]
    found = []
    if queue.get("waiting"):
        found.append("Fleet queue entries are waiting")
    if queue.get("active") or any(r.get("state") in ("running", "starting") for r in runs) or any(
        s.get("job_running") for s in looks
    ):
        found.append("Fleet runs are training or starting")
    return found, st, runs


def _downloads(st, runs):
    home = _identity().state_home() / "fleet"
    downloads = _read(home / "downloads.json", {})
    if any(not isinstance(v, dict) or not isinstance(v.get("state"), str) for v in downloads.values()):
        raise ValueError("Invalid downloads")
    if any(v.get("state") == "going" for v in downloads.values()):
        return ["Fleet downloads are in progress"]
    settings = st.get("settings", {})
    if not isinstance(settings, dict) or not isinstance(settings.get("download", {}), dict):
        raise ValueError("Invalid download settings")
    defaults = {"logs": "during", "samples": "during", "exports": "end", "checkpoints": "off", "delta": "off"}
    defaults.update(settings.get("download", {}))
    races = st.get("races", {})
    if not isinstance(races, dict):
        raise ValueError("Invalid races")
    for rec in list(runs) + list(races.values()):
        if not isinstance(rec, dict) or not isinstance(rec.get("download", {}), dict):
            raise ValueError("Invalid download rule")
        modes = {**defaults, **rec.get("download", {})}
        if rec.get("final_pull") and rec.get("pull_fails", 0) < 5 and any(v in ("end", "during") for v in modes.values()):
            return ["Fleet downloads are still due"]
    return []


def _sends():
    data = _read(_identity().state_home() / "sends.json", {})
    sends = data.get("sends", [])
    if not isinstance(sends, list) or any(not isinstance(s, dict) or not s.get("state") for s in sends):
        raise ValueError("Invalid sends")
    # rulz_send.py deletes a stop from these lists once it is finished (stopped, gone, stale or started again), so
    # every entry left is unfinished; they outlive the send that asked for them.
    stops = [data.get(name, []) for name in ("stops", "pending_stops")]
    if any(not isinstance(lst, list) or any(not isinstance(x, dict) for x in lst) for lst in stops):
        raise ValueError("Invalid stops")
    found = []
    if any(s["state"] not in ("done", "failed", "cancelled") for s in sends):
        found.append("A send or its after-run action is in progress")
    if any(stops):
        found.append("An instance stop or destroy is still pending")
    return found


def _render():
    from . import fleet_page
    helpers = fleet_page.RENDER_HELPERS
    if helpers is None:
        return []
    with helpers._lock:
        active = [iid for iid, entry in helpers._procs.items() if helpers._alive(entry)]
    for iid in active:
        status = _read(helpers.status_file(iid), {})
        if not status or not status.get("state"):
            raise ValueError("Missing render status")
        if status["state"] == "rendering" or any(g.get("state") == "rendering" for g in status.get("gpus", [])):
            return ["Render on this PC is rendering"]
    return []


def blockers_now():
    out = []
    fleet = None
    for label, func in (("local jobs", _local), ("Fleet", _fleet), ("sends", _sends), ("Render on this PC", _render)):
        try:
            value = func()
            if label == "Fleet":
                fleet = value
                out.extend(value[0])
            else:
                out.extend(value)
        except Exception:
            out.append(f"Could not read {label}")
    try:
        if fleet is None:
            raise ValueError("Fleet unreadable")
        out.extend(_downloads(fleet[1], fleet[2]))
    except Exception:
        out.append("Could not read Fleet downloads")
    return out


def rented_now():
    try:
        from .vastui import WATCH
        account = WATCH.snapshot().get("account") or {}
        rows = [r for r in account.get("instances", []) if r.get("ours")]
        return len(rows), sum(float(r.get("per_hour") or 0) for r in rows)
    except Exception:
        return 0, 0.0


def after_queue_view():
    # Every open Monitor page calls this every 2 s on the event loop: it shows the blockers of the last tick() and
    # never reads the job, Fleet and send files itself, except once before the first tick.
    global _blockers
    with _lock:
        cached = _blockers
    if cached is None:
        fresh = blockers_now()
        with _lock:
            if _blockers is None:
                _blockers = (fresh, clock())
            cached = _blockers
    rented = rented_now()
    with _lock:
        _load()
        remaining = None if _state != "counting" else max(0, math.ceil(COUNTDOWN_SECONDS - (clock() - _since)))
        blockers = list(cached[0])  # empty while waiting = nothing ran yet: the card says the action waits for work
        return {"armed": _action != "nothing", "action": _action, "command": _command, "state": _state,
                "seconds_left": remaining, "blockers": blockers, "rented": rented}


def after_queue_arm(action, command=""):
    global _action, _command, _state, _seen_busy, _since, _loaded
    if action not in ("nothing", "sleep", "hibernate", "shutdown", "command") or not isinstance(command, str):
        raise ValueError("Choose a valid after-queue action")
    with _lock:
        _save(action, command if action != "nothing" else "")
        _action, _command = action, command if action != "nothing" else ""
        _state, _seen_busy, _since, _loaded = ("idle" if action == "nothing" else "waiting"), False, None, True


def after_queue_disarm():
    after_queue_arm("nothing")


def after_queue_cancel():
    after_queue_disarm()


def _run_event(name, rec):
    folder = Path(rec["job_dir"])
    data = _read(folder / ("race.json" if name == "race" else "status.json"), {})
    result = data.get("state", "failed")
    kind = {"done": "run_finished", "finished": "run_finished", "stopped": "run_stopped"}.get(result, "run_failed")
    event = {"kind": kind, "run": folder.name, "folder": str(folder), "detail": str(result)}
    if name == "race":
        runs = data.get("runs", [])
        if not isinstance(runs, list) or any(not isinstance(r, dict) for r in runs):
            raise ValueError("Invalid race.json")
        event["runs"] = [{"run": r.get("name", ""), "result": r.get("state", "unknown")} for r in runs]
    return event


def _local_events():
    global _baseline
    from . import state
    st = state.get()
    for name in ("jobs", "race"):
        # Each job alone: one bad record must not stop the other. The stored state moves on only once the event was
        # built and posted, so a result file that cannot be read this tick is read again on the next one.
        try:
            job = getattr(st, name)
            rec = job.record()
            if not rec:
                continue
            key = (name, rec["job_dir"], rec.get("started"))
            running = job.is_running()
            if _baseline and not running and _jobs.get(key) is True:
                try:
                    event = _run_event(name, rec)
                except Exception as exc:
                    if key not in _tries:  # read again every tick until it works; logged once
                        log.warning("Could not read the result of %s yet: %s", name, type(exc).__name__)
                    _tries[key] = True
                    continue
                post(event)
                job_note(name, event, rec)
            _tries.pop(key, None)
            _jobs[key] = running
        except Exception as exc:
            log.warning("Watcher job %s failed: %s", name, type(exc).__name__)
    _baseline = True


def _run_queue():
    """Let the run queue go one step (runqueue.py), and keep Windows awake while it works."""
    from . import state
    working = False
    try:
        st = state.get()
        step = st.queue.tick(st, _running)
        working = step["working"]
        rec = step["started"]
        if rec:  # seen running: a run that ends before the next tick is still reported by _local_events
            _jobs[("jobs", rec["job_dir"], rec.get("started"))] = True
        for event in step["failed"]:
            post(event)
    finally:
        _keep_awake(working)


def _keep_awake(on):
    global _awake
    if on == _awake:
        return
    _awake = on  # tried once: a refusal is not repeated every tick
    importlib.import_module("rulzmusic.power").keep_awake(on)


def job_note(name, event, rec):
    """The launcher's note for a job of this PC that ended (rulzmusic/jobnotes.py). Never raises, never blocks."""
    try:
        from .. import jobnotes
        jobnotes.post_local_end(name, event.get("kind"), rec.get("job_dir"), rec.get("started"), event.get("runs"))
    except Exception as exc:
        log.warning("Job note failed: %s", type(exc).__name__)


def _fleet_job_notes():
    """The launcher's notes for the Fleet's runs and races that ended, through a reader of their own (the channels'
    reader below is untouched, and runs whether or not a channel exists). Only when the launcher's folder exists."""
    global _job_notes
    from .. import jobnotes
    if not jobnotes.events_folder_exists():
        return
    if _job_notes is None:
        _job_notes = jobnotes.FleetNotes(_identity().state_home() / "fleet")
    _job_notes.poll()


def _fleet_events():
    global _reader
    try:
        notify = importlib.import_module("rulzmusic.notify")
    except ImportError:
        return
    if _reader is None and hasattr(notify, "FleetEventReader"):
        _reader = notify.FleetEventReader(_identity().state_home() / "fleet")
    if _reader is not None:
        for event in _reader.poll():
            post(event)


def _file_holds(action, command):
    """Whether .webui_after_queue.json still holds this armed action (another WebUI process may have fired it, or the
    user disarmed it there). Unreadable counts as no."""
    try:
        data = _read(app_dir() / ".webui_after_queue.json", {})
    except (OSError, ValueError):
        return False
    return data.get("action") == action and data.get("command", "") == command


def _step():
    global _state, _seen_busy, _since, _notice_busy, _notice_since, _blockers, _last_tick
    global _action, _command, _run_files
    with _lock:
        _load()
    # The slow reads (job records, Fleet and send files, processes) happen outside _lock, so after_queue_view() and
    # the arm/disarm buttons never wait for them.
    # The queue comes after _local_events: the end of a run is seen before the next one takes its job record.
    for func in (_local_events, _fleet_events, _fleet_job_notes, _run_queue):
        try:
            func()
        except Exception as exc:
            log.warning("Watcher source failed: %s", type(exc).__name__)
    blockers = blockers_now()
    now = clock()
    events = []
    fire = None
    with _lock:
        _blockers = (list(blockers), now)
        busy = bool(blockers)
        gap = _last_tick is not None and now - _last_tick > GAP_SECONDS
        _last_tick = now
        if gap:
            # The PC slept (or the loop stalled): the time away does not count. The current phase starts again.
            if _notice_since is not None:
                _notice_since = now
            if _action != "nothing" and _state == "settling":
                _since = now
            elif _action != "nothing" and _state == "counting" and not busy:
                _since = now
                events.append({"kind": "after_queue", "action": _action, "seconds": COUNTDOWN_SECONDS})
        if busy:
            _notice_busy, _notice_since = True, None
        elif _notice_busy:
            if _notice_since is None:
                _notice_since = now
            elif now - _notice_since >= SETTLE_SECONDS:
                events.append({"kind": "all_done"})
                _notice_busy, _notice_since = False, None
        if _action != "nothing":
            if busy:
                _seen_busy, _state, _since = True, "waiting", None
            elif _seen_busy and _state == "waiting":
                _state, _since = "settling", now
            elif _state == "settling" and now - _since >= SETTLE_SECONDS:
                _state, _since = "counting", now
                events.append({"kind": "after_queue", "action": _action, "seconds": COUNTDOWN_SECONDS})
            elif _state == "counting" and now - _since >= COUNTDOWN_SECONDS:
                fire = (_action, _command, _since)
    for event in events:
        post({**event, "rented": rented_now()})
    if fire is None:
        return
    # The re-check at 0 s, outside the lock; then nothing may have changed meanwhile (a Cancel wins).
    _run_files = {}  # every run record is read again: this look decides about the power
    late = blockers_now()
    holds = _file_holds(fire[0], fire[1])
    with _lock:
        if (_action, _command, _since) != fire or _state != "counting":
            return
        if late:
            _blockers = (list(late), clock())
            _state, _since = "waiting", None  # paused, still armed: counts down again once the work is done
            return
        if not holds:
            # Another WebUI process fired it or the user disarmed it there: never fire twice, and never overwrite
            # what the other process saved.
            _action, _command, _state, _seen_busy, _since = "nothing", "", "idle", False, None
            return
        after_queue_disarm()  # saved as "nothing" before the action runs: it runs once and is never retried
    try:
        importlib.import_module("rulzmusic.power").run(fire[0], fire[1])
    except Exception as exc:
        log.warning("After-queue action failed: %s", type(exc).__name__)


def tick():
    try:
        with _tick_lock:
            _step()
    except BaseException as exc:
        log.warning("Watcher failed: %s", type(exc).__name__)


def start(app):
    global _thread, _stop, _baseline, _seen_busy, _state, _since, _last_tick
    with _lock:
        if _thread is not None and _thread.is_alive():
            return
        _load()
        _baseline, _seen_busy, _since, _last_tick = False, False, None, None
        _state = "waiting" if _action != "nothing" else "idle"
        _stop = threading.Event()
        stop_event = _stop
        def loop():
            try:
                while not stop_event.is_set():
                    tick()
                    stop_event.wait(2)
            finally:
                _keep_awake(False)
        _thread = threading.Thread(target=loop, name="rulz-music-watchers", daemon=True)
        _thread.start()


def stop():
    global _thread, _stop
    with _lock:
        thread, event = _thread, _stop
        if event is not None:
            event.set()
    if thread is not None and thread is not threading.current_thread():
        thread.join()
    with _lock:
        if _thread is thread:
            _thread, _stop = None, None
