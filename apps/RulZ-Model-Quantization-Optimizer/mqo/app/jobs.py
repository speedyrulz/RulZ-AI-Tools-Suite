"""Jobs the app launched: start, queue, stop, and what their logs say.

Standard library only: the app may run on a Python without the engine's dependencies.

Each job has a folder ``<data>/jobs/<id>/`` with ``job.json`` (the app's record, not an mqo job file), ``log.txt``
(the command's stdout and stderr), and, written by :mod:`mqo.app.child`, ``exit_code`` when it ended and ``stop``
when a stop was requested. The command runs as its own process with its output going to the file, so it keeps
running, and is tracked again, when the app is closed and opened.

Local jobs that load models (a local ``run``, ``verify``, ``calibrate``, ``measure``, ``build``) share one GPU and
the RAM, so they wait in a queue: at most ``max_local`` run at once. vast.ai runs and dry runs start at once.

A run with target ``instance`` uses a machine the user rents. The app never destroys or stops it: no record of such a
job gets a rental's label, :meth:`JobManager._vast_destroy` refuses its id, and when the runner is gone while the job
may still run there, ``mqo own-stop`` ends the job (not the machine) over ssh.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from mqo.app import steps

PROJECT = Path(__file__).resolve().parents[2]
ACTIVE = ("queued", "starting", "running", "stopping")
HEAVY = ("run", "verify", "calibrate", "measure", "build", "depth")
LOG_TAIL = 256 * 1024
OWN_STATE = "own_state.json"  # in the job's folder: what mqo keeps about a run on the user's own instance
LABEL_AGE_S = 30  # how long vast.ai's answer about an instance's label counts
OWN_STOP_TRIES = 3
OWN_STOP_WAIT_S = 30
OWN_STOP_TIMEOUT_S = 150  # ``mqo own-stop`` bounds its one attempt to 90 s

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _k32.GenerateConsoleCtrlEvent.argtypes = (wintypes.DWORD, wintypes.DWORD)
    _k32.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        handle = _k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            return bool(_k32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
        finally:
            _k32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def proc_start(pid: int | None) -> int | None:
    """When the process started, as an opaque number, to tell it from a later process that got the same id.
    None when the process is gone or the start cannot be read."""
    if not pid:
        return None
    if os.name == "nt":
        handle = _k32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return None
        try:
            times = [wintypes.FILETIME() for _ in range(4)]
            if not _k32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
                return None
            return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
        finally:
            _k32.CloseHandle(handle)
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text()
        return int(stat.rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def same_process(pid, start) -> bool:
    """The process ``pid`` is alive and is the one that started at ``start`` (not a later one with a reused id)."""
    if not isinstance(pid, int) or not pid_alive(pid):
        return False
    return start is None or proc_start(pid) == start


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return default


def write_json(path: Path, data) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def default_python() -> str:
    """The ComfyUI venv's Python when there is one (the engine needs ComfyUI's packages), else this one."""
    from mqo.comfy_env import default_root

    root = default_root()
    for candidate in (root / "venv" / "Scripts" / "python.exe", root / "venv" / "bin" / "python",
                      root / ".venv" / "Scripts" / "python.exe", root / ".venv" / "bin" / "python"):
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def vast_label_prefix(job: dict) -> str:
    """The start of the label mqo.remote.vast._label gives a run of this job: mqo-<name>-, then an 8-hex run id."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(job.get("name") or "job")).strip("-")[:40] or "job"
    return f"mqo-{name}-"


def own_instance_id(job) -> int | None:
    """``vast.instance_id`` of a job file: a positive whole number, else ``None``."""
    vast = job.get("vast") if isinstance(job, dict) else None
    value = vast.get("instance_id") if isinstance(vast, dict) else None
    return value if type(value) is int and value > 0 else None


def own_run(rec: dict) -> bool:
    """A job record that runs on the user's own instance (not a dry run, not forced to this PC)."""
    return rec.get("command") == "run" and rec.get("target") == "instance" and not rec.get("dry_run")


def run_dir_for(job: dict, job_path: Path) -> Path:
    """Same rule as mqo.pipeline.run_dir_for (not imported: it pulls in the engine)."""
    out = (job.get("output") or {}).get("dir") or f"runs/{job.get('name', 'run')}"
    p = Path(out)
    return Path(os.path.normpath(p if p.is_absolute() else job_path.parent / p))


# --- what the log says -------------------------------------------------------------------------------------------

_OFFER = re.compile(r"^Offer (\S+): (.+?), \$([\d.]+)/hour; estimate ([\d.]+) hours, \$([\d.]+) \(limit \$([\d.]+)\)")
_CREATED = re.compile(r"^Vast instance (\d+) created \((\S+)\)")
_RATE = re.compile(r"^Instance rate \$([\d.]+)/hour")
_DESTROY_FAILED = re.compile(r"Could not destroy|Destroy failed|Reaper gave up")
# A run on the user's own instance. Its id is "own_instance", never a rental's "instance".
_OWN = re.compile(r"^Your instance (\d+): (.+?), \$([\d.]+)/hour; estimate ([\d.]+) hours, \$([\d.]+) \(limit \$([\d.]+)\)")
_OWN_FOLDER = re.compile(r"^Run folder on your instance: (/root/mqo-own/[0-9a-f]{8})$")
_OWN_LEFT = re.compile(r"^Your instance (\d+) was left running")
_OWN_UNSURE = re.compile(r"^Could not confirm that the job on your instance (\d+) has stopped")
_STEPS = (
    (re.compile(r"\[mqo\] calibration run (\d+)/(\d+)"), "Calibrating"),
    (re.compile(r"\[mqo\] measured (\d+)/(\d+) layers"), "Measuring layers"),
    (re.compile(r"\[mqo\] block-removal test, single blocks, run (\d+)/(\d+)"), "Testing single blocks"),
    (re.compile(r"\[mqo\] block-removal test, sets, run (\d+)/(\d+)"), "Testing sets of blocks"),
)
_PHASES = (
    (re.compile(r"\[mqo\] model-output test"), "Model-output test"),
    (re.compile(r"\[mqo\] timing run"), "Timing run"),
    (re.compile(r"\[mqo\] verify (\S+) seed="), "Verifying"),
    (re.compile(r"\[mqo\] wrote .*report\.json"), "Report written"),
    (re.compile(r"\[mqo\] wrote .*verify\.json"), "Verify written"),
    (re.compile(r"\[mqo\] wrote .*\.safetensors"), "Model built"),
    (re.compile(r"\[mqo\] uploaded "), "Uploading"),
    (re.compile(r"\[mqo\] \d+ quantizable layers"), "Model inspected"),
    (re.compile(r"^Vast instance \d+ created"), "Instance starting"),
    (re.compile(r"^starting$"), "Instance setting up"),
    (re.compile(r"^running$"), "Running on instance"),
    (re.compile(r"^complete$"), "Copying results"),
    (re.compile(r"reached its time or spend limit"), "Cap reached"),
    (re.compile(r"\[mqo\] done: "), "Done"),
)


_WORDS = ("starting", "running", "complete")


def _phase(info: dict, name: str) -> None:
    for key in ("step", "steps", "detail", "moved"):
        info.pop(key, None)
    info["phase"] = name


def _step_info(info: dict, what: str, m: re.Match) -> None:
    """One ``[mqo] step:`` line (docs/CONTRACTS.md)."""
    info.pop("quiet", None)
    if what == "quiet":
        info["quiet"] = int(m.group(1))
    elif what == "upload":
        _phase(info, steps.STEPS["upload"])
        info["moved"] = {"done": int(m.group(4)), "size": int(m.group(5))}
        if int(m.group(2)) > 1:
            info["detail"] = f"file {m.group(1)} of {m.group(2)}"
    elif what == "copied":
        _phase(info, steps.STEPS["copy"])
        if m.group(3) != "?":
            info["moved"] = {"done": int(m.group(2)), "size": int(m.group(3))}
    elif what == "outputs":
        _phase(info, steps.STEPS["outputs"])
        info.update(step=int(m.group(1)), steps=int(m.group(2)))
    elif what not in ("to_upload", "deleted"):
        _phase(info, steps.STEPS[what])
        if what == "delete":
            info["copied"] = True  # the results are here, or cannot be fetched any more


def parse_log(text: str) -> dict:
    """Progress facts from a job log: phase, step counts, and the vast.ai offer, instance and rate."""
    info: dict = {}
    word = 0  # how far the machine's own status words got: the log can repeat them
    for raw in text.splitlines():
        line = raw.strip()
        found = steps.step_line(line)
        if found:
            _step_info(info, *found)
            continue
        if line:
            info.pop("quiet", None)
        if line in _WORDS:
            if _WORDS.index(line) < word:
                continue
            word = _WORDS.index(line) + 1
        m = _OFFER.match(line)
        if m:
            info.update(offer_id=m.group(1), gpu=m.group(2), rate=float(m.group(3)),
                        estimate_hours=float(m.group(4)), estimate_usd=float(m.group(5)), limit_usd=float(m.group(6)))
            info["phase"] = "Offer found"
            continue
        m = _OWN.match(line)
        if m:
            info.update(own_instance=int(m.group(1)), gpu=m.group(2), rate=float(m.group(3)),
                        estimate_hours=float(m.group(4)), estimate_usd=float(m.group(5)), limit_usd=float(m.group(6)))
            info["phase"] = "Instance checked"
            continue
        m = _OWN_FOLDER.match(line)
        if m:
            info.update(run_folder=m.group(1), phase="Instance setting up")
            continue
        for rx, key in ((_OWN_LEFT, "own_left"), (_OWN_UNSURE, "own_unconfirmed")):
            m = rx.match(line)
            if m:
                info["own_instance"] = int(m.group(1))
                info[key] = True
        m = _CREATED.match(line)
        if m:
            # Only the first one is the runner's own: what the rented machine prints comes after it in the same log.
            if "instance" in info:
                continue
            info.update(instance=int(m.group(1)), label=m.group(2))
        m = _RATE.match(line)
        if m:
            info["rate"] = float(m.group(1))
        for rx, name in _STEPS:
            m = rx.search(line)
            if m:
                _phase(info, name)
                info.update(step=int(m.group(1)), steps=int(m.group(2)))
                break
        else:
            for rx, name in _PHASES:
                m = rx.search(line)
                if m:
                    _phase(info, name)
                    if name == "Verifying":
                        info["detail"] = m.group(1)
                    break
        # Only the guard's own stop message: its normal start and warning lines name it as well.
        if line.startswith(("mqo: error:", "[mqo-app] crashed", "mqo: RAM guard stopped the run")):
            info["error"] = line
        if line == "Remote run reached its time or spend limit":  # what mqo.remote.vast prints; the exit code is 0
            info["capped"] = True
        if _DESTROY_FAILED.search(line):
            info["error"] = info["destroy_failed"] = line
    return info


def first_rental(path: Path) -> tuple[int, str] | None:
    """The instance id and label of the first "Vast instance <id> created (<label>)" line of a log. The runner prints it
    before anything the rented machine says, so a later line of that form may be the machine's own words. Read from the
    start of the file: in a long log's tail the first one may be gone."""
    try:
        with open(path, "rb") as f:
            head = f.read(LOG_TAIL)
    except OSError:
        return None
    for line in head.decode("utf-8", errors="replace").split("\n")[:-1]:  # whole lines only
        m = _CREATED.match(line.strip())
        if m:
            return int(m.group(1)), m.group(2)
    return None


def tail(path: Path, limit: int = LOG_TAIL) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - limit))
            data = f.read()
    except OSError:
        return ""
    text = data.decode("utf-8", errors="replace")
    if size > limit:
        text = text.split("\n", 1)[-1]
    return text


def read_log(path: Path, offset: int = -1, tracker: steps.Tracker | None = None) -> dict:
    """Whole lines of the log from byte ``offset`` (the last LOG_TAIL bytes when -1 or out of range).

    ``end`` is the offset to ask for next: a line still being written is left for then. ``times`` says for each line when
    the app first saw it, None when nobody knows."""
    try:
        size = path.stat().st_size
    except OSError:
        return {"text": "", "start": 0, "end": 0, "reset": True}
    reset = offset < 0 or offset > size
    start = max(0, size - LOG_TAIL) if reset else offset
    with open(path, "rb") as f:
        f.seek(start)
        raw = f.read(LOG_TAIL)
    if reset and start > 0:
        cut = raw.find(b"\n")
        start, raw = (start + cut + 1, raw[cut + 1:]) if cut >= 0 else (start, raw)
    cut = raw.rfind(b"\n")
    if cut >= 0:
        raw = raw[:cut + 1]
    elif len(raw) < LOG_TAIL:  # a line longer than LOG_TAIL is sent in pieces
        raw = b""
    return {"text": raw.decode("utf-8", errors="replace"), "start": start, "end": start + len(raw), "reset": reset,
            "size": size, "times": tracker.line_times(start, raw) if tracker is not None else []}


RESULT_FILES = ("report.json", "verify.json", "compare.json", "depth.json", "remote_run.json", "recipe.json",
                "plan.json", "remote_progress.log")


def results(run_dir: Path) -> dict:
    out = {"dir": str(run_dir), "exists": run_dir.is_dir(), "files": []}
    if not run_dir.is_dir():
        return out
    for name in RESULT_FILES:
        p = run_dir / name
        if p.is_file():
            st = p.stat()
            out["files"].append({"name": name, "bytes": st.st_size, "mtime": st.st_mtime})
    remote = read_json(run_dir / "remote_run.json")
    if isinstance(remote, dict):
        out["remote_run"] = {k: remote.get(k) for k in ("gpu", "instance_id", "hours", "cost_usd", "outcome")}
    try:
        out["images"] = sum(1 for _ in run_dir.rglob("*.png"))
    except OSError:
        pass
    return out


# --- the manager -------------------------------------------------------------------------------------------------

def same_args(args: list[str], job_file: str | None) -> list[str]:
    """The arguments with the job file spelled one way: C:\\Jobs\\a.json, C:/jobs/a.json and jobs\\..\\a.json are one
    file, and two runs of one job write to one run folder."""
    return [job_file if job_file and not a.startswith("-") and Path(a).resolve() == Path(job_file) else a
            for a in args]


def describe(command: str, args: list[str]) -> str:
    if os.name == "nt":
        return "mqo " + subprocess.list2cmdline([command, *args])
    return "mqo " + " ".join(shlex.quote(a) for a in [command, *args])


class Conflict(Exception):
    """A request that must not go ahead as it is: the job file is not what the page opened (``changed``), a job is
    using it (``in_use``), or it would rent a machine nobody said yes to (``rents``). ``extra`` goes into the reply."""

    def __init__(self, code: str, message: str, **extra):
        super().__init__(message)
        self.code, self.extra = code, extra


class _LabelUnknown(Exception):
    """vast.ai must be asked for the label of an instance first. ``used``: the job will run on it."""

    def __init__(self, instance: int, used: bool):
        super().__init__(instance)
        self.instance, self.used = instance, used


def rented_job(args: list[str]) -> Path | None:
    """The job file that ``mqo run <args>`` would rent a vast.ai machine for, if its target is vast: read with the
    engine's own argument parser. ``None`` for a dry run, a forced local run and arguments the engine refuses."""
    from mqo.cli import build_parser

    try:
        ns = build_parser().parse_args(["run", *args])
    except SystemExit:
        return None
    if ns.dry_run or ns.force_local:
        return None
    path = Path(ns.job)
    return path if path.is_absolute() else PROJECT / path  # jobs run in the program folder


def rent_refusal(job: dict) -> Conflict:
    vast = job.get("vast") if isinstance(job.get("vast"), dict) else {}
    total, hours = (vast.get(k) if type(vast.get(k)) in (int, float) else None for k in ("max_total_usd", "max_hours"))
    return Conflict("rents", "This rents a machine on vast.ai, which costs money. Confirm it first.",
                    max_total_usd=total, max_hours=hours)


def checked_folder(value: str, data: Path) -> str:
    """A folder for the guided New job's files or results: on this PC, and not one that must not be written to."""
    p = Path(value)
    if value[:2] in ("\\\\", "//", "\\/", "/\\") or not p.is_absolute():
        raise ValueError("give the folder's full path on this PC (not a network path)")
    p = p.resolve()
    for bad in (PROJECT / "examples", data / "jobs"):
        bad = bad.resolve()
        if p == bad or bad in p.parents:
            raise ValueError(f"the folder {bad} is not for your own files")
    if p.is_file():
        raise ValueError(f"not a folder: {p}")
    return str(p)


class JobManager:
    def __init__(self, data_dir: Path, *, entry: str = "mqo.cli:main", poll_s: float = 1.0):
        self.data = Path(data_dir)
        self.jobs_dir = self.data / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.entry = entry
        self.lock = threading.RLock()
        self.procs: dict[str, subprocess.Popen] = {}
        self.jobs: dict[str, dict] = {}
        for d in sorted(self.jobs_dir.iterdir()):
            rec = read_json(d / "job.json")
            if isinstance(rec, dict) and rec.get("id") == d.name:
                self.jobs[d.name] = rec
        self.settings = self._load_settings()
        self._stop = threading.Event()
        self._cleanups: dict[str, threading.Thread] = {}
        self._own_stops: dict[str, threading.Thread] = {}
        self._parsed: dict[str, tuple] = {}
        self._rentals: dict[str, tuple[int, str]] = {}
        self._trackers: dict[str, steps.Tracker] = {}
        self._labels: dict[int, tuple[float, str]] = {}  # what vast.ai said about the user's instances, and when
        self._thread = threading.Thread(target=self._loop, args=(poll_s,), daemon=True, name="mqo-app-jobs")
        self.refresh()

    # settings
    def _load_settings(self) -> dict:
        s = read_json(self.data / "settings.json", {}) or {}
        s.setdefault("python", default_python())
        s.setdefault("max_local", 1)
        return s

    def update_settings(self, changes: dict) -> dict:
        with self.lock:
            if "python" in changes:
                py = str(changes["python"]).strip()
                if not Path(py).is_file():
                    raise ValueError(f"no such Python: {py}")
                self.settings["python"] = py
            if "max_local" in changes:
                n = int(changes["max_local"])
                if not 1 <= n <= 8:
                    raise ValueError("max_local must be 1 to 8")
                self.settings["max_local"] = n
            for key in ("job_dir", "runs_dir"):
                if key in changes:
                    value = str(changes[key] or "").strip()
                    if value:
                        self.settings[key] = checked_folder(value, self.data)
                    else:
                        self.settings.pop(key, None)
            write_json(self.data / "settings.json", self.settings)
            return dict(self.settings)

    def start(self) -> None:
        self._thread.start()
        with self.lock:
            for job_id, rec in self.jobs.items():  # a check for a rental that ended with the app goes on
                if rec.get("vast_label_prefix") and (rec.get("cleanup") or {}).get("state") in ("checking", "cut short"):
                    self._start_cleanup(job_id)
                if (rec.get("own_stop") or {}).get("state") in ("checking", "cut short"):
                    self._start_own_stop(job_id)

    def close(self) -> None:
        self._stop.set()
        # A vast.ai cleanup finishes its current look, and an own-stop its current try, before the app quits.
        for t in [*self._cleanups.values(), *self._own_stops.values()]:
            t.join(30)

    def _start_cleanup(self, job_id: str) -> None:
        t = threading.Thread(target=self._vast_cleanup, args=(job_id,), daemon=True)
        self._cleanups[job_id] = t
        t.start()

    def _start_own_stop(self, job_id: str) -> None:
        running = self._own_stops.get(job_id)
        if running is not None and running.is_alive():
            return
        t = threading.Thread(target=self._own_stop, args=(job_id,), daemon=True)
        self._own_stops[job_id] = t
        t.start()

    # the user's own instances
    def own_instances(self) -> set[int]:
        """Every instance a job here names as the user's own, from the records and their state files.
        The app never destroys one."""
        with self.lock:
            # Not from the logs: a log also holds what a rented machine printed, which could name that rental.
            found = [rec.get("own_instance") for rec in self.jobs.values()]
        for path in self.jobs_dir.glob(f"*/{OWN_STATE}"):
            state = read_json(path)
            if isinstance(state, dict):
                found.append(state.get("instance_id"))
        return {x for x in found if type(x) is int}

    def claimed_instances(self) -> set[int]:
        """The user's own instances that a job here is using now: one job per instance."""
        with self.lock:
            return {rec["own_instance"] for rec in self.jobs.values()
                    if rec["status"] in ACTIVE and own_run(rec) and rec.get("own_instance")}

    # records
    def _save(self, rec: dict) -> None:
        write_json(self.jobs_dir / rec["id"] / "job.json", rec)

    def _dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def get(self, job_id: str) -> dict:
        with self.lock:
            if job_id not in self.jobs:
                raise KeyError(job_id)
            return self.jobs[job_id]

    # creating
    def submit(self, command: str, args: list[str], *, job_file: str | None = None, label: str | None = None,
               rev: str | None = None, rent_ok: bool | None = None) -> dict:
        """Queue ``mqo <command> <args>``. ``job_file`` (an mqo job.json) gives the name, target and run folder.
        With ``rev``, the SHA-256 the job file must still have, the file is read, compared and the job recorded
        without a save of the guided New job in between (:class:`Conflict` when it changed). ``rent_ok`` False refuses
        a run that would rent a vast.ai machine; the server passes what the request says, ``None`` asks nothing.
        An instance that an optimizer job rented is refused as the user's own: the app must stay able to destroy it."""
        while True:
            try:
                if rev is None and rent_ok is None:
                    return self._submit(command, args, job_file, label, None, None)
                with self.lock:  # one read of the job file decides everything, and nothing saves it meanwhile
                    return self._submit(command, args, job_file, label, rev, rent_ok)
            except _LabelUnknown as e:  # asked here, without the lock: the answer can take a while
                try:
                    found = self._own_label(e.instance)
                except Exception as why:  # noqa: BLE001 - whatever it was, nothing is known about the instance
                    if e.used:
                        raise ValueError(f"vast.ai did not say what instance {e.instance} is, so the job was not started: "
                                         f"{why}") from None
                    found = None
                self._labels[e.instance] = (time.monotonic(), found)

    @staticmethod
    def _own_label(instance_id: int) -> str:
        """The label of an instance on the account, '' when it has none (a seam for the tests)."""
        from mqo.app import vastacct

        return next((str(i.get("label") or "") for i in vastacct.instances() if i.get("id") == instance_id), "")

    def _submit(self, command: str, args: list[str], job_file: str | None, label: str | None, rev, rent_ok) -> dict:
        if command not in ("run", "verify", "build", "calibrate", "measure", "depth", "blocks", "check-sources", "inspect",
                           "node-packs"):
            raise ValueError(f"unknown command: {command}")
        name = command
        if command == "blocks" and len(args) > 1:  # the file it works on
            name = Path(args[1]).name
        rented = rented_job(args) if command == "run" and rent_ok is not None else None
        found = None if rented is None or job_file else read_json(rented)
        if rented is not None and (job_file or isinstance(found, dict) and found.get("target") in ("vast", "instance")):
            job_file = str(rented)  # the file the engine will read, also for a typed command
        meta: dict = {"name": label or name, "target": "local", "run_dir": None}
        if rev is not None and not job_file:
            raise ValueError("choose a job file")
        if job_file:
            path = Path(job_file).expanduser().resolve()
            if rev is None:
                job = read_json(path)
            else:
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != rev:
                    raise Conflict("changed", "The job file was changed by something else since it was saved.")
                try:
                    job = json.loads(data.decode("utf-8-sig"))
                except ValueError:
                    job = None
            if not isinstance(job, dict):
                raise ValueError(f"cannot read the job file {path}")
            meta.update(name=label or str(job.get("name") or path.stem), job_file=str(path),
                        target=str(job.get("target") or "local"), run_dir=str(run_dir_for(job, path)))
            if meta["target"] == "instance":
                own = own_instance_id(job)
                if own is not None:  # also for a command that runs on this PC: the app never destroys it
                    used = command == "run" and "--force-local" not in args
                    asked, found = self._labels.get(own, (None, None))
                    if asked is None or time.monotonic() - asked > LABEL_AGE_S or found is None and used:
                        raise _LabelUnknown(own, used)
                    if (found or "").strip().startswith("mqo-"):
                        raise ValueError(f"instance {own} was rented by an optimizer job, which destroys it when it ends. "
                                         "Choose an instance you rented yourself under Where")
                    if found is not None:  # it could be a rental, which the app must stay able to destroy
                        meta["own_instance"] = own
                elif command == "run" and "--force-local" not in args:
                    raise ValueError("the job does not say which instance to use: choose it under Where")
        if rented is not None and job_file and job.get("target") == "vast" and not rent_ok:
            raise rent_refusal(job)
        dry = "--dry-run" in args
        local = meta["target"] not in ("vast", "instance") or "--force-local" in args or command != "run"
        if command == "run" and "--force-local" in args or command != "run" and meta["target"] == "instance":
            meta["target"] = "local"
        wanted = same_args(args, meta.get("job_file"))
        with self.lock:
            for other in self.jobs.values():
                if (other["status"] in ACTIVE and other["command"] == command
                        and other.get("job_file") == meta.get("job_file")
                        and same_args(other["args"], other.get("job_file")) == wanted):
                    raise ValueError(f"the same job is already {other['status']} ({other['id']})")
                if (command == "run" and meta["target"] == "instance" and not dry and other["status"] in ACTIVE
                        and own_run(other) and other.get("own_instance") == meta["own_instance"]):
                    raise ValueError(f"a job on your instance {meta['own_instance']} is already {other['status']} "
                                     f"({other['id']})")
            return self._record(command, args, job_file, meta, job if job_file else None, dry, local)

    def _record(self, command: str, args: list[str], job_file: str | None, meta: dict, job: dict | None, dry: bool,
                local: bool) -> dict:
        """Write the new job's record. The caller holds the lock."""
        job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        rec = {"id": job_id, **meta, "command": command, "args": list(args), "dry_run": dry,
               "heavy": command in HEAVY and local and not dry, "status": "queued", "created": time.time(),
               "started": None, "ended": None, "exit_code": None, "pid": None, "python": self.settings["python"],
               "display": describe(command, args)}
        plan = [] if dry else steps.plan_for(command, meta["target"], job)
        if plan:
            rec["plan"] = plan
            if meta["target"] in steps.REMOTE:
                rec["max_hours"] = steps.limit_hours(job)
        if meta["target"] == "vast" and command == "run" and not dry and job_file:
            # The start of the label mqo.remote.vast._label gives this job's rentals (mqo-<name>-<run id>), so that
            # End at once can find a rental its runner was killed before it could log.
            rec["vast_label_prefix"] = vast_label_prefix(job)
            fixed = (job.get("vast") or {}).get("label")
            if isinstance(fixed, str) and fixed:  # the job names its rental itself
                rec["vast_label"] = fixed
        self._dir(job_id).mkdir(parents=True)
        self.jobs[job_id] = rec
        self._save(rec)
        self.refresh()
        return rec

    def _changed_since_submit(self, rec: dict) -> str | None:
        """Why a run whose job file says something else by now must not start, else ``None``."""
        path = rented_job(rec["args"])
        if rec.get("target") == "instance":
            job = read_json(path or Path(rec["job_file"]))
            if (not isinstance(job, dict) or job.get("target") != "instance"
                    or own_instance_id(job) != rec.get("own_instance")):
                return ("The job file no longer names the instance this job was started for, so it was not run. "
                        "Start it again.")
            return None
        job = None if path is None else read_json(path)
        target = job.get("target") if isinstance(job, dict) else None
        if target == "instance":
            return ("The job file was changed to use your own vast.ai instance after this job was started, so it was "
                    "not run. Start it again.")
        if target == "vast" and rec.get("target") != "vast":
            return ("The job file was changed to rent a vast.ai machine after this job was started for this PC, so it "
                    "was not run. Start it again.")
        return None

    def _env(self) -> dict:
        """The environment of a command the app starts."""
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        env["PYTHONPATH"] = str(PROJECT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        for key in ("MQO_NO_RENT", "MQO_EXPECT_INSTANCE", "MQO_OWN_STATE"):
            env.pop(key, None)
        return env

    def _launch(self, rec: dict) -> None:
        d = self._dir(rec["id"])
        if rec["command"] == "run":  # its file may have changed while it waited
            changed = self._changed_since_submit(rec)
            if changed:
                rec.update(status="failed", ended=time.time(), error=changed)
                self._save(rec)
                return
        cmd = [rec["python"], "-m", "mqo.app.child", "--job-dir", str(d), "--entry", self.entry, "--",
               rec["command"], *rec["args"]]
        env = self._env()
        if rec.get("target") != "vast":  # the job reads its file itself, a moment after the check above
            env["MQO_NO_RENT"] = "1"
        if rec["command"] == "run" and rec.get("target") == "instance":
            env["MQO_EXPECT_INSTANCE"] = str(rec["own_instance"])
            env["MQO_OWN_STATE"] = str((d / OWN_STATE).resolve())
        kwargs: dict = dict(stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT, cwd=str(PROJECT), env=env)
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        rec.update(status="starting", started=time.time())
        try:
            with open(d / "log.txt", "ab") as log:
                log.write(f"[mqo-app] {time.strftime('%Y-%m-%d %H:%M:%S')} {rec['display']}\n".encode())
                log.flush()
                proc = subprocess.Popen(cmd, stdout=log, **kwargs)
        except OSError as e:
            rec.update(status="failed", ended=time.time(), error=f"could not start {rec['python']}: {e}")
            self._save(rec)
            return
        self.procs[rec["id"]] = proc
        rec.update(pid=proc.pid, pid_start=proc_start(proc.pid), status="running")
        self._save(rec)

    # stopping
    def stop(self, job_id: str) -> dict:
        """Ask the job to stop as Ctrl+C would: a vast.ai run destroys its instance before it exits, and a run on the
        user's own instance ends its job there and leaves the instance on."""
        with self.lock:
            rec = self.get(job_id)
            if rec["status"] == "queued":
                rec.update(status="cancelled", ended=time.time())
                self._save(rec)
                return rec
            if rec["status"] not in ("starting", "running", "stopping"):
                return rec
            (self._dir(job_id) / "stop").write_text("stop", encoding="utf-8")
            pid = rec.get("pid")
            if pid and job_id in self.procs:
                try:
                    if os.name == "nt":
                        _k32.GenerateConsoleCtrlEvent(1, int(pid))  # CTRL_BREAK_EVENT to the job's process group
                    else:
                        os.killpg(int(pid), signal.SIGINT)
                except OSError:
                    pass
            rec.update(status="stopping", stop_requested=time.time())
            self._save(rec)
            return rec

    def kill(self, job_id: str) -> dict:
        """End the job's process at once. Only that process: a vast.ai run's detached reaper must live on, and it
        destroys the instance when it sees the process gone. A job on the user's own instance is stopped there once its
        process is gone (:meth:`refresh`)."""
        with self.lock:
            rec = self.get(job_id)
            if rec["status"] == "queued":
                return self.stop(job_id)
            if rec["status"] not in ("starting", "running", "stopping"):
                raise ValueError("the job has already ended")
            proc = self.procs.get(job_id)
            real, real_start = self._real_pid(job_id)
            if real is None and proc is not None and proc.poll() is None:
                # The job has only just started and the interpreter has not written its id yet.
                for _ in range(30):
                    time.sleep(0.1)
                    real, real_start = self._real_pid(job_id)
                    if real is not None:
                        break
            for pid, start in ((real, real_start), (rec.get("pid"), rec.get("pid_start"))):
                if not same_process(pid, start):
                    continue
                try:
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
                    else:
                        os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            if proc is not None:
                try:
                    proc.kill()
                except OSError:
                    pass
            rec["killed"] = True
            if rec.get("vast_label_prefix"):
                rec["cleanup"] = {"state": "checking", "destroyed": []}
                self._start_cleanup(job_id)
            self._save(rec)
        self.refresh()
        return rec

    def _real_pid(self, job_id: str) -> tuple[int | None, int | None]:
        real = read_json(self._dir(job_id) / "pid")
        start = read_json(self._dir(job_id) / "pid_start")
        return (real if isinstance(real, int) else None), (start if isinstance(start, int) else None)

    def _vast_cleanup(self, job_id: str, *, rounds: int = 12, wait_s: float = 15) -> None:
        """After End at once on a vast.ai run. The runner may have been killed while its rental was being made,
        before its reaper started, and then nothing else would destroy the instance. Look for this job's rental on
        the account for a few minutes (a create in flight can still land) and destroy it. A look that the end of the
        app cut short is done again when the app starts (:meth:`start`)."""
        from mqo.app import vastacct

        rec = self.jobs.get(job_id)
        if not rec or rec.get("target") == "instance" or not rec.get("vast_label_prefix"):
            return
        prefix, fixed = rec["vast_label_prefix"], rec.get("vast_label")
        started = rec.get("started") or rec["created"]
        # The id from the log is destroyed only while the account shows it with the label the log gave with it.
        known, known_label = self._rental(job_id) or (None, None)
        destroyed: list[int] = list((rec.get("cleanup") or {}).get("destroyed") or [])
        left: list[dict] = []
        error = None
        cut = held = False

        def fits(label: str) -> bool:
            """A label this job gives: the one its file names, or its prefix and a run id."""
            return (label == fixed and label.startswith("mqo-")) if fixed else (  # the runner refuses any other label
                label.startswith(prefix) and re.fullmatch(r"[0-9a-f]{8}", label[len(prefix):]) is not None)

        def note(state: str) -> None:
            with self.lock:
                rec["cleanup"] = {"state": state, "destroyed": destroyed, "error": error, **({"left": left} if left else {})}
                try:
                    self._save(rec)
                except OSError as e:  # the search matters more than its record
                    print(f"[mqo-app] could not save {job_id}: {e}", file=sys.stderr, flush=True)

        for i in range(rounds):
            try:
                held = False
                # The account first, then the logs: a rental that a new run of the same job made after this list was
                # read is not in it, and one it made before has had the time to reach that run's log.
                instances = self._vast_instances(vastacct)
                with self.lock:
                    others = [self.summary(r) for r in self.jobs.values() if r["id"] != job_id and r["status"] in ACTIVE]
                claimed = {o["progress"].get("instance") for o in others}  # runs of one job can share a label
                # A new run of the same job that has not logged its rental yet: what appeared since it began may be its.
                unlogged = min((o["started"] or o["created"] for o in others if o.get("vast_label_prefix") == prefix
                                and not o["progress"].get("label")), default=None)
                last = (rec.get("ended") or time.time()) + 600  # a later run of the job, in a terminal, is not this one
                own = self.own_instances()
                left = []
                for inst in instances:
                    if inst.get("id") in destroyed or inst.get("id") in own:
                        continue
                    label = str(inst.get("label") or "")
                    if known is not None and inst.get("id") == known:
                        if label != known_label or not fits(label):  # not the machine this job rented: said on the job
                            left.append({"id": known, "label": label})
                            continue
                    else:
                        began = inst.get("start_date")
                        if not fits(label) or inst.get("id") in claimed:
                            continue
                        # When vast.ai does not say when it started, it counts as started with the job: the label is
                        # this job's, and a machine with such a label cannot be the user's own (:meth:`submit`).
                        dated = isinstance(began, (int, float))
                        if dated and not started - 120 <= began <= last:
                            continue
                        if unlogged is not None and (not dated or began >= unlogged - 120):
                            held = True  # looked at again in the next round
                            continue
                    self._vast_destroy(vastacct, int(inst["id"]))
                    destroyed.append(int(inst["id"]))
                error = None
            except Exception as e:  # noqa: BLE001 - reported on the job, then tried again
                error = str(e)
            note("checking")
            if i + 1 < rounds and self._stop.wait(wait_s):
                cut = True  # the app is quitting
                break
        note("failed" if error else "cut short" if cut or held else "done")

    # seams for the tests
    @staticmethod
    def _vast_instances(vastacct) -> list[dict]:
        return vastacct.instances()

    def _vast_destroy(self, vastacct, instance_id: int) -> None:
        """The one way the app destroys an instance by itself. Never one the user rents and picked for a job."""
        if int(instance_id) in self.own_instances():
            raise ValueError(f"instance {instance_id} is your own (a job here names it), so it is not destroyed")
        vastacct.destroy(int(instance_id))

    # stopping a job left running on the user's own instance
    def _own_stop(self, job_id: str) -> None:
        """End the job on the user's instance after its runner is gone (the instance itself is left alone). The result
        is on the record; a run the end of the app cut short is tried again when the app starts (:meth:`start`)."""
        rec = self.jobs.get(job_id)
        if not rec:
            return
        state_file = (self._dir(job_id) / OWN_STATE).resolve()

        def note(state: str, done: int, error: str | None) -> None:
            with self.lock:
                rec["own_stop"] = {"state": state, "tries": done, "error": error}
                try:
                    self._save(rec)
                except OSError as e:
                    print(f"[mqo-app] could not save {job_id}: {e}", file=sys.stderr, flush=True)

        tries = OWN_STOP_TRIES
        for n in range(1, tries + 1):
            found = read_json(state_file)
            if isinstance(found, dict) and found.get("state") == "ended":
                note("stopped", n - 1, None)
                return
            try:
                error = self._run_own_stop(rec, state_file)
            except Exception as e:  # noqa: BLE001 - reported on the job, then tried again
                error = str(e)
            if error is None:
                note("stopped", n, None)
                return
            note("checking" if n < tries else "failed", n, error)
            if n < tries and self._stop.wait(OWN_STOP_WAIT_S):
                note("cut short", n, error)
                return

    def _run_own_stop(self, rec: dict, state_file: Path) -> str | None:
        """One ``mqo own-stop``: ``None`` when the job there is stopped or had ended, else why that is not known. What
        it says goes to the job's log, marked so that it is not read as the job's own lines."""
        env = self._env()
        env["MQO_NO_RENT"] = "1"
        kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        r = subprocess.run([rec["python"], "-m", "mqo", "own-stop", "--state", str(state_file)],
                           stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace",
                           cwd=str(PROJECT), env=env, timeout=OWN_STOP_TIMEOUT_S, **kwargs)
        lines = [line for line in f"{r.stdout}\n{r.stderr}".splitlines() if line.strip()]
        try:
            with open(self._dir(rec["id"]) / "log.txt", "a", encoding="utf-8") as log:
                log.writelines(f"[mqo-app] own-stop: {line}\n" for line in lines)
        except OSError:
            pass
        if r.returncode == 0:
            return None
        return lines[-1] if lines else f"mqo own-stop ended with exit code {r.returncode}"

    def remove(self, job_id: str) -> None:
        import shutil

        with self.lock:
            rec = self.get(job_id)
            if rec["status"] in ACTIVE:
                raise ValueError("stop the job first")
            cleanup = self._cleanups.get(job_id)
            if cleanup is not None and cleanup.is_alive():  # it needs the job's record, and a rental costs money
                raise ValueError("the app is still looking for this job's vast.ai instance; remove it in a few minutes")
            stopping = self._own_stops.get(job_id)
            if stopping is not None and stopping.is_alive():  # it needs the job's state file
                raise ValueError("the app is still stopping the job on your instance; remove it in a few minutes")
            self._cleanups.pop(job_id, None)
            self._own_stops.pop(job_id, None)
            self._parsed.pop(job_id, None)
            self._rentals.pop(job_id, None)
            self._trackers.pop(job_id, None)
            self.jobs.pop(job_id)
            self.procs.pop(job_id, None)
            shutil.rmtree(self._dir(job_id), ignore_errors=True)

    def retry(self, job_id: str, *, rent_ok: bool | None = None) -> dict:
        """The same command again. ``rent_ok``: see :meth:`submit`; the job file may ask for vast.ai by now."""
        rec = self.get(job_id)
        return self.submit(rec["command"], rec["args"], job_file=rec.get("job_file"),
                           label=rec["name"] if not rec.get("job_file") else None, rent_ok=rent_ok)

    # tracking
    def refresh(self) -> None:
        with self.lock:
            for job_id, rec in self.jobs.items():
                if rec["status"] not in ("starting", "running", "stopping"):
                    continue
                proc = self.procs.get(job_id)
                code = proc.poll() if proc is not None else None
                written = read_json(self._dir(job_id) / "exit_code")
                real, real_start = self._real_pid(job_id)
                alive = (code is None if proc is not None else
                         not isinstance(written, int) and same_process(rec.get("pid"), rec.get("pid_start"))) or \
                    same_process(real, real_start)
                self._track(job_id, rec)
                if alive:
                    continue
                if isinstance(written, int):
                    code = written
                self.procs.pop(job_id, None)
                rec.update(exit_code=code, ended=time.time())
                if rec.get("killed"):
                    rec["status"] = "killed"
                elif (code == 0 and (rec.get("vast_label_prefix") or rec.get("target") == "instance")
                        and self._progress(rec).get("capped")):
                    rec.update(status="failed", error="Stopped at its time or spend limit before it was finished")
                elif code == 0:
                    rec["status"] = "succeeded"
                elif code == 130 or rec.get("stop_requested"):
                    rec["status"] = "stopped"
                elif code == 86:
                    rec.update(status="failed", error="stopped by the RAM guard (exit 86)")
                elif code is None:
                    rec.update(status="lost", error="the process ended without an exit code")
                else:
                    rec["status"] = "failed"
                # The runner is gone, and its state file does not say the job on the user's instance has ended.
                state_file = self._dir(job_id) / OWN_STATE
                left = own_run(rec) and state_file.is_file()
                if left:
                    state = read_json(state_file)
                    left = not (isinstance(state, dict) and state.get("state") == "ended")
                if left:
                    rec["own_stop"] = {"state": "checking", "tries": 0, "error": None}
                self._save(rec)
                if left:
                    self._start_own_stop(job_id)
            heavy_running = sum(1 for r in self.jobs.values()
                                if r["heavy"] and r["status"] in ("starting", "running", "stopping"))
            for rec in sorted(self.jobs.values(), key=lambda r: r["created"]):
                if rec["status"] != "queued":
                    continue
                if rec["heavy"]:
                    if heavy_running >= self.settings["max_local"]:
                        continue
                    heavy_running += 1
                self._launch(rec)

    def _loop(self, poll_s: float) -> None:
        while not self._stop.wait(poll_s):
            try:
                self.refresh()
            except Exception as e:  # noqa: BLE001 - the tracker must keep going
                print(f"[mqo-app] refresh failed: {e!r}", file=sys.stderr, flush=True)

    def active(self) -> int:
        with self.lock:
            return sum(1 for r in self.jobs.values() if r["status"] in ACTIVE)

    # views
    def _rental(self, job_id: str) -> tuple[int, str] | None:
        """:func:`first_rental` of the job's log. Kept once found: the first line never changes."""
        if job_id not in self._rentals:
            found = first_rental(self._dir(job_id) / "log.txt")
            if found is None:
                return None
            self._rentals[job_id] = found
        return self._rentals[job_id]

    def _track(self, job_id: str, rec: dict) -> steps.Tracker | None:
        """The job's :class:`mqo.app.steps.Tracker`, up to date with its log; None for a dry run and a command that is
        one step. The caller holds the lock. For an ended job it reads what is left of the log once."""
        tracker = self._trackers.get(job_id)
        if tracker is not None and rec["status"] not in ACTIVE:
            return tracker
        if tracker is None:
            plan = rec.get("plan") or steps.plan_for(rec["command"], rec.get("target"), None)
            if rec.get("dry_run") or not plan or not rec.get("started"):
                return None
            tracker = steps.Tracker(self._dir(job_id), rec.get("target"), plan, started=rec["started"])
        try:
            tracker.read(self._dir(job_id) / "log.txt")
        except Exception as e:  # noqa: BLE001 - it only shows something; the job must be tracked whatever it says
            print(f"[mqo-app] could not read the steps of {job_id}: {e!r}", file=sys.stderr, flush=True)
            return None
        self._trackers[job_id] = tracker
        return tracker

    def _progress(self, rec: dict) -> dict:
        """What the job's log says. The page asks for every job every 1.5 seconds, so the answer for an ended job is
        kept until its log changes."""
        log = self._dir(rec["id"]) / "log.txt"
        key = None
        if rec["status"] not in ACTIVE:
            try:
                st = log.stat()
                key = (st.st_size, st.st_mtime_ns)
            except OSError:
                pass
        kept = self._parsed.get(rec["id"])
        if key is not None and kept is not None and kept[0] == key:
            return dict(kept[1])
        progress = parse_log(tail(log, 64 * 1024))
        if rec.get("vast_label_prefix"):  # the tail of a long log may hold only a later line of that form
            progress.pop("instance", None)
            progress.pop("label", None)
            found = self._rental(rec["id"])
            if found:
                progress["instance"], progress["label"] = found
        if key is not None:
            self._parsed[rec["id"]] = (key, dict(progress))
        return progress

    def summary(self, rec: dict) -> dict:
        out = dict(rec)
        out["progress"] = progress = self._progress(rec)
        # A long job's log scrolls the offer and instance lines out of the tail: keep them on the record.
        seen = {k: progress[k] for k in ("instance", "label", "rate", "gpu", "limit_usd", "own_instance", "run_folder")
                if k in progress}
        if seen and any(rec.get("vast", {}).get(k) != v for k, v in seen.items()):
            rec["vast"] = {**rec.get("vast", {}), **seen}
            self._save(rec)
        for k, v in rec.get("vast", {}).items():
            progress.setdefault(k, v)
        # The rented machine's own "done" comes before its results are here, and a job has ended when its process has.
        if progress.get("phase") == "Done" and rec["status"] != "succeeded":
            if rec.get("target") in steps.REMOTE and not rec["dry_run"]:
                progress["phase"] = "Finishing" if progress.get("copied") else steps.STEPS["copy"]
            elif rec["status"] in ACTIVE:
                progress["phase"] = "Finishing"
        now = rec.get("ended") or time.time()
        out["elapsed"] = (now - rec["started"]) if rec.get("started") else 0
        rate = out["progress"].get("rate")
        # On the user's own instance the cost counts once something was started there (its run folder is logged).
        own = out["progress"].get("own_instance") if own_run(rec) and out["progress"].get("run_folder") else None
        if rate and (out["progress"].get("instance") or own) and not rec["dry_run"]:
            out["cost_so_far"] = rate * out["elapsed"] / 3600  # an upper bound: the instance came a bit later
        if rec.get("run_dir"):
            remote = read_json(Path(rec["run_dir"]) / "remote_run.json")
            # The same instance of the user's can run many jobs into one folder: there the run's own id decides.
            mine = isinstance(remote, dict) and remote.get("instance_id") == (own or out["progress"].get("instance")) and (
                not own or out["progress"]["run_folder"].rsplit("/", 1)[-1] == remote.get("run_id"))
            if mine and remote.get("cost_usd") is not None:
                out["cost_final"] = remote["cost_usd"]
        if rec["status"] == "queued":
            out["queue_note"] = "waiting for a running local job to finish"
        return out

    def list(self) -> list[dict]:
        with self.lock:
            return [self.summary(r) for r in sorted(self.jobs.values(), key=lambda r: r["created"], reverse=True)]

    def detail(self, job_id: str, offset: int = -1) -> dict:
        with self.lock:
            rec = self.get(job_id)
            out = self.summary(rec)
            tracker = self._track(job_id, rec)
            if tracker is not None:
                p = out["progress"]
                out["steps"] = tracker.view(active=rec["status"] in ACTIVE, succeeded=rec["status"] == "succeeded",
                                            ended=rec.get("ended"), hours=rec.get("max_hours"), rate=p.get("rate"),
                                            usd=p.get("limit_usd"))
            out["log"] = read_log(self._dir(job_id) / "log.txt", offset, tracker)
        if rec.get("run_dir"):
            out["results"] = results(Path(rec["run_dir"]))
        return out
