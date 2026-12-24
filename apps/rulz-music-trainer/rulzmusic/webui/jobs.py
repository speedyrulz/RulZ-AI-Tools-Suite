"""Start, watch and stop the trainer process. No NiceGUI in here, so it can be tested on its own.

The contract (_research/m2-contract.md): a run lives in `<output root>/<job>/` with `config.yaml` (written here),
`train.log` (the trainer's stdout and stderr), `status.json` (written by the trainer, atomically) and `STOP` (written
here). The running job is recorded as `{"pid", "job_dir", "started", "create_time"}` in `<app folder>/.webui_job.json`,
so a restarted WebUI finds it again.

Never `os.kill(pid, 0)` on Windows: there it terminates the process. A child this manager started is checked with
`Popen.poll()`; a process found again after a restart with psutil (create time compared with the recorded one, so a
reused process id is not mistaken for the trainer).
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Callable, Sequence

from ..runsettings import check_export_name
from .settings import app_dir, package_root

try:  # a requirement of the app; the fallbacks below keep the module importable without it
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

JOB_FILE = ".webui_job.json"
LOCK_FILE = ".webui_job.lock"
LOCK_GRACE = 30.0  # seconds a lock file without a readable process id is trusted (its writer is between two calls)
CONFIG_FILE = "config.yaml"
LOG_FILE = "train.log"
STATUS_FILE = "status.json"
STOP_FILE = "STOP"
ACTIVE_STATES = ("starting", "downloading", "encoding", "training", "sampling", "scoring", "exporting")
RACE_FILE = "race.json"
REMOTE_RACE_FILE = "remote_race.json"  # MT 0.9.0: the PC's copy of a race on vast.ai (never race.json: nothing local may run it)
ENCODE_RECORD_FILE = ".webui_encode_job.json"  # the encode's own job record (pid, job_dir, started, create_time)
JOB_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class JobError(Exception):
    """A job cannot be started (one is already running, the folder is taken, the name is not usable)."""


class JobBusy(JobError):
    """Nothing is wrong with the job itself: another one runs or is being started. It can start once that has ended."""


# ----------------------------------------------------------------------------------------------------------------
# Names and files
# ----------------------------------------------------------------------------------------------------------------

def safe_job_name(raw: str) -> str:
    """A filesystem-safe job name from free text: spaces become "-", other odd characters go."""
    name = re.sub(r"\s+", "-", (raw or "").strip())
    name = re.sub(r"[^A-Za-z0-9._-]", "", name).strip(".-_")[:64].strip(".-_")
    return name or "run"


def job_name_error(name: str) -> str | None:
    if not JOB_NAME_RE.match(name or ""):
        return "A run name uses letters, digits, dot, dash and underscore only (up to 64), and starts with a letter or digit."
    try:  # the trainer's own rule: no trailing dot, no Windows device name
        check_export_name(name)
    except ValueError as e:
        return str(e)
    return None


def job_taken(output_root: str | Path, name: str) -> bool:
    """Whether `<output root>/<name>` is already in use: anything in it (a finished run, or what a crashed one left:
    config, log, checkpoints, exports) or a file of that name. An empty or missing folder is free."""
    path = Path(os.path.expanduser(output_root)) / name
    if path.is_dir():
        try:
            return any(path.iterdir())
        except OSError:
            return True
    return path.exists()


def suggest_free_name(output_root: str | Path, name: str, taken: Callable[[str | Path, str], bool] | None = None) -> str:
    """`name` itself if it is free, else `name-2`, `name-3`, ... (a long name is cut so the result stays a valid one).
    `taken` is another check than `job_taken` (the run queue's, which also knows the names of the runs that wait)."""
    taken = taken or job_taken
    if not taken(output_root, name):
        return name
    base = re.sub(r"-\d+$", "", name)

    def numbered(n: int) -> str:
        end = f"-{n}"
        return (base if len(base) + len(end) <= 64 else base[:64 - len(end)].rstrip(".-_")) + end

    n = 2
    while taken(output_root, numbered(n)):
        n += 1
    return numbered(n)


def read_status(job_dir: str | Path) -> dict | None:
    """The run's status.json, or None when it is missing, half-written or not a JSON object."""
    try:
        data = json.loads((Path(job_dir) / STATUS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def request_stop(job_dir: str | Path) -> Path:
    """Ask the trainer to save a checkpoint, export and end: an empty STOP file in the run folder."""
    path = Path(job_dir) / STOP_FILE
    path.write_bytes(b"")
    return path


def display_state(status: dict | None, running: bool) -> str:
    """The state to show: the status file's, except that an active state with no process behind it is "interrupted"."""
    if not status:
        return "starting" if running else "none"
    state = str(status.get("state") or "")
    if state in ACTIVE_STATES and not running:
        return "interrupted"
    return state or "none"


def _may_be_run(d: Path) -> bool:
    return d.is_dir() and not d.name.startswith(".") and not (d / RACE_FILE).exists() \
        and not (d / REMOTE_RACE_FILE).exists()  # a race folder is not a run  # MT: a remote race neither


# A status.json holds up to 2000 loss points and all scores, and the Monitor lists the runs every few seconds: what
# list_runs needs of it is kept per file stamp. {output root: {folder name: (stamp, summary)}}; a scan puts a whole new
# inner dict in place (so deleted runs drop out, and scans in two threads cannot mix).
_run_summaries: dict[str, dict[str, tuple[tuple, dict]]] = {}
STAMP_SETTLE_NS = 200_000_000  # a younger file may change again within the file system's clock tick: not kept


def _amount(value) -> float | int | None:
    """A status.json number that can be compared and shown, else None (text, true, NaN)."""
    try:
        ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:  # a whole number too large for a float
        ok = False
    return value if ok else None


def list_runs(output_root: str | Path) -> list[dict]:
    """The run folders under `output_root` that have a status.json, newest first."""
    root = Path(output_root)
    known = _run_summaries.get(str(root), {})
    kept: dict[str, tuple[tuple, dict]] = {}
    runs = []
    try:
        entries = sorted(root.iterdir())
    except OSError:
        _run_summaries.pop(str(root), None)
        return []
    for d in entries:
        if not _may_be_run(d):
            continue
        try:
            st = os.stat(d / STATUS_FILE)  # before the read: a change after it shows as another stamp
        except OSError:
            continue
        stamp = (st.st_mtime_ns, st.st_size, st.st_ino)
        entry = known.get(d.name)
        if entry is None or entry[0] != stamp:
            status = read_status(d)
            if status is None:
                continue
            entry = (stamp, {
                "name": d.name, "path": str(d), "state": str(status.get("state") or ""),
                "step": _amount(status.get("step")) or 0, "steps": _amount(status.get("steps")) or 0,
                "updated": _amount(status.get("updated")) or st.st_mtime,
                "started": _amount(status.get("started")) or 0.0,
            })
        if time.time_ns() - st.st_mtime_ns > STAMP_SETTLE_NS:
            kept[d.name] = entry
        runs.append(dict(entry[1]))  # a copy: the callers add keys
    _run_summaries[str(root)] = kept
    runs.sort(key=lambda r: r["updated"], reverse=True)
    return runs


def has_runs(output_root: str | Path) -> bool:
    """Whether list_runs would find any run; it stops at the first one."""
    try:
        return any(_may_be_run(d) and read_status(d) is not None for d in Path(output_root).iterdir())
    except OSError:
        return False


def list_races(output_root: str | Path) -> list[dict]:
    """The race folders under `output_root` (those holding a race.json), newest first. Each is `{"name", "path",
    "state", "setting", "values", "runs", "updated"}` where `runs` is the race.json list."""
    from .. import race as race_mod

    root = Path(output_root)
    races = []
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return []
    for d in entries:
        if not d.is_dir() or d.name.startswith("."):
            continue
        data = race_mod.read_race(d)
        if data is None:
            continue
        try:
            updated = (d / RACE_FILE).stat().st_mtime
        except OSError:
            updated = 0.0
        races.append({"name": d.name, "path": str(d), "state": str(data.get("state") or ""),
                      "setting": data.get("setting"), "values": data.get("values") or [],
                      "runs": data.get("runs") or [], "updated": updated})
    races.sort(key=lambda r: r["updated"], reverse=True)
    return races


def read_remote_race(folder: str | Path) -> dict | None:
    """The folder's remote_race.json (the PC's copy of a race on vast.ai), or None. Read only: nothing local ever
    runs, adopts or stops a remote race (RaceJob and `python -m rulzmusic.race` must never be pointed at it)."""
    try:
        data = json.loads((Path(folder) / REMOTE_RACE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("runs"), list) else None


def list_remote_races(output_root: str | Path) -> list[dict]:
    """The race folders under `output_root` holding a remote_race.json, newest first. Each has the shape of
    `list_races` plus `"remote": True`, `"instance"` (the instance's id, None until dispatched), `"split"`,
    `"entry"` (a whole race's Fleet entry id) and `"entries"` (every entry of the race)."""
    root = Path(output_root)
    races = []
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return []
    for d in entries:
        if not d.is_dir() or d.name.startswith("."):
            continue
        data = read_remote_race(d)
        if data is None:
            continue
        try:
            updated = (d / REMOTE_RACE_FILE).stat().st_mtime
        except OSError:
            updated = 0.0
        races.append({"name": d.name, "path": str(d), "state": str(data.get("state") or ""),
                      "setting": data.get("setting"), "values": data.get("values") or [],
                      "runs": data.get("runs") or [], "updated": updated, "remote": True,
                      "instance": data.get("instance"), "split": bool(data.get("split")),
                      "entry": data.get("entry"), "entries": list(data.get("entries") or [])})
    races.sort(key=lambda r: r["updated"], reverse=True)
    return races


def safe_relative(rel: str | Path) -> bool:
    """True when `rel` (a path read from a run's status.json) is a plain relative path that stays inside its folder,
    judged from the text alone: no drive, no root, no UNC share (a network path such as //server/share) and no `..`. Run it
    before touching the file system: on Windows even an exists() or resolve() on a UNC path contacts that server and
    can send the user's NTLM credentials to it."""
    text = str(rel)
    if not text or text.startswith(("\\\\", "//")):
        return False
    pure = PureWindowsPath(text)
    if pure.drive or pure.root or PurePosixPath(text.replace("\\", "/")).is_absolute() or ".." in pure.parts:
        return False
    return all(windows_safe_part(p) for p in pure.parts)


# 0.9.0 review: a colon in a part is a Windows alternate data stream (status.json:x writes a hidden stream of
# status.json), and device names open devices (CON reads the console, NUL swallows a write), with any extension
WINDOWS_DEVICES = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", *(f"COM{i}" for i in range(1, 10)),
                   *(f"LPT{i}" for i in range(1, 10)), "COM\u00b9", "COM\u00b2", "COM\u00b3", "LPT\u00b9", "LPT\u00b2",
                   "LPT\u00b3"}


def windows_safe_part(part: str) -> bool:
    """A path part Windows treats as a plain file or folder name: no colon, no control character, not a device name
    (with or without an extension, any case), not ending in a dot or a space."""
    if not part or part in (".",):
        return part == "."
    if ":" in part or any(ord(c) < 32 for c in part) or part[-1] in ". ":
        return False
    return part.split(".", 1)[0].strip().upper() not in WINDOWS_DEVICES


def _unc(path: str | Path) -> bool:
    text = str(path)
    return text.startswith(("\\\\", "//")) or bool(PureWindowsPath(text).drive.startswith(("\\\\", "//")))


def run_folder_target(job_dir: str | Path, path: str | Path) -> Path | None:
    """The folder to show for `path`, only when it lies inside the run folder: a file gives its parent folder, and
    anything outside the run folder (a `..` path, a link out, an absolute path planted in status.json), or that does
    not exist, gives None."""
    if _unc(path) and not _unc(job_dir):  # a share named in status.json: never touch it (see safe_relative)
        return None
    try:
        root = Path(job_dir).resolve()
        target = Path(path).resolve()
        target.relative_to(root)
    except (OSError, ValueError):
        return None
    if target.is_file():
        target = target.parent
    return target if target.is_dir() else None


def tail_lines(path: str | Path, lines: int = 200, max_bytes: int = 262144) -> str:
    """The last `lines` lines of a text file (decoded leniently), reading only its end."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            data = f.read()
    except OSError:
        return ""
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(text.rstrip("\n").split("\n")[-lines:])


# ----------------------------------------------------------------------------------------------------------------
# Processes
# ----------------------------------------------------------------------------------------------------------------

def trainer_command(config: str | Path, job_dir: str | Path) -> list[str]:
    return [sys.executable, "-m", "rulzmusic.train", str(config), "--job-dir", str(job_dir)]


def encode_command(config: str | Path) -> list[str]:
    return [sys.executable, "-m", "rulzmusic.train", str(config), "--encode-only"]


def process_alive(pid: int, create_time: float | None = None) -> bool:
    """Whether process `pid` exists and, when `create_time` is given, is the process created at that time."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if psutil is not None:
        try:
            proc = psutil.Process(pid)
            if proc.status() == psutil.STATUS_ZOMBIE:
                return False
            if create_time is not None and abs(proc.create_time() - create_time) > 2.0:
                return False
            return proc.is_running()
        except psutil.NoSuchProcess:
            return False
        except psutil.AccessDenied:
            return True
    if sys.platform == "win32":  # pragma: no cover - psutil is a requirement
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return code.value == 259  # STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:  # pragma: no cover
        os.kill(pid, 0)
        return True
    except ProcessLookupError:  # pragma: no cover
        return False
    except PermissionError:  # pragma: no cover
        return True


def _create_time(pid: int) -> float | None:
    if psutil is None:
        return None
    try:
        return psutil.Process(pid).create_time()
    except psutil.Error:
        return None


def _popen(cmd: Sequence[str], cwd: Path, log, extra_env: dict | None = None) -> subprocess.Popen:
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", **(extra_env or {})}
    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # Ctrl+C in the WebUI's console spares the run
    return subprocess.Popen(list(cmd), cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                            env=env, **kwargs)


def _kill_started(proc: subprocess.Popen) -> None:
    """MT: end a process this manager just started, with its children (psutil), and reap it."""
    try:
        if psutil is not None:
            try:
                for child in psutil.Process(proc.pid).children(recursive=True):
                    try:
                        child.kill()
                    except psutil.Error:
                        pass
            except psutil.Error:
                pass
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=10)
    except (subprocess.TimeoutExpired, OSError):
        pass


class JobManager:
    """One training job at a time per install. `command` builds the trainer's command line (the tests give it a
    fake trainer); `cwd` is the folder that holds the `rulzmusic` package."""

    def __init__(self, folder: Path | None = None, command: Callable[[Path, Path], Sequence[str]] = trainer_command,
                 cwd: Path | None = None, env: dict | None = None) -> None:
        self.folder = folder
        self.command = command
        self.cwd = cwd or package_root()
        self.env = env
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self.siblings: list[JobManager] = []  # the other kinds of job: only one GPU job runs at a time

    kind = "training"  # how the other kind of job names this one in a refusal
    record_name = JOB_FILE
    log_name = LOG_FILE

    @property
    def record_path(self) -> Path:
        return (self.folder or app_dir()) / self.record_name

    def record(self) -> dict | None:
        try:
            data = json.loads(self.record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) and data.get("job_dir") else None

    def current_job_dir(self) -> Path | None:
        """The job the record names, running or not (the Monitor shows the last job)."""
        rec = self.record()
        return Path(rec["job_dir"]) if rec else None

    def is_running(self) -> bool:
        with self._lock:
            if self._proc is not None:
                if self._proc.poll() is None:
                    return True
                self._proc = None
                return False
        rec = self.record()
        return bool(rec) and process_alive(rec.get("pid"), rec.get("create_time"))

    @contextmanager
    def _start_lock(self):
        """An exclusive lock file next to the job record, held while a job is checked for and started, so two WebUIs
        cannot both start a trainer. It holds the process id; a lock whose process is gone is taken over."""
        path = self.record_path.with_name(LOCK_FILE)
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(2):
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if attempt == 0 and self._lock_is_stale(path):
                    try:
                        path.unlink()
                    except FileNotFoundError:
                        pass
                    continue
                raise JobBusy("Another WebUI is starting a training job right now. Try again in a moment.")
            break
        try:
            os.write(fd, str(os.getpid()).encode("ascii"))
            os.close(fd)
            yield
        finally:
            try:
                path.unlink()
            except OSError:
                pass

    @staticmethod
    def _lock_is_stale(path: Path) -> bool:
        try:
            pid = int(path.read_text(encoding="ascii").strip())
        except (OSError, ValueError):
            try:
                return time.time() - path.stat().st_mtime > LOCK_GRACE
            except OSError:
                return True
        return not process_alive(pid)

    def start(self, job_dir: str | Path, config_text: str) -> dict:
        """Write `config.yaml` in the run folder and start the trainer. Refuses while a job runs (in this or another
        WebUI) and when the folder is not empty: a crashed run's files must never be overwritten."""
        return self._launch(job_dir, config_text, self.command)

    def _launch(self, job_dir: str | Path, config_text: str | None,
                build: Callable[[Path, Path], Sequence[str]], check_taken: bool = True) -> dict:
        job_dir = Path(job_dir)
        error = job_name_error(job_dir.name)
        if error:
            raise JobError(error)
        with self._start_lock():
            if self.is_running():
                raise JobBusy(f"A {self.kind} job is already running. Wait for it to end or stop it first.")
            for other in self.siblings:
                if other.is_running():
                    raise JobBusy(f"A {other.kind} job is running. Wait for it to end or stop it first: "
                                   "one job at a time uses the GPU.")
            if check_taken and job_taken(job_dir.parent, job_dir.name):
                raise JobError(f"The run folder {job_dir} already holds a run (it is not empty). "
                               "Use another run name.")
            job_dir.mkdir(parents=True, exist_ok=True)
            config = job_dir / CONFIG_FILE
            if config_text is not None:
                config.write_bytes(config_text.replace("\r\n", "\n").encode("utf-8"))
            with open(job_dir / self.log_name, "wb") as log:
                proc = _popen(build(config, job_dir), self.cwd, log, self.env)
            rec = {"pid": proc.pid, "job_dir": str(job_dir), "started": time.time(),
                   "create_time": _create_time(proc.pid)}
            with self._lock:
                self._proc = proc
            try:
                self.record_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.record_path.with_name(self.record_name + ".tmp")
                tmp.write_bytes(json.dumps(rec, indent=2).encode("utf-8"))
                os.replace(tmp, self.record_path)
            except Exception as e:  # MT: a trainer running without its record would be untracked: end it, then refuse
                with self._lock:
                    self._proc = None
                _kill_started(proc)
                raise JobError(f"The {self.kind} job could not be recorded ({e}), so it was stopped. "
                               "Check that the folder can be written and try again.") from e
            return rec

    def request_stop(self) -> bool:
        """Write STOP into the running job's folder. False when no job runs."""
        job_dir = self.current_job_dir()
        if job_dir is None or not self.is_running():
            return False
        request_stop(job_dir)
        return True


class EncodeJob:
    """The Dataset page's "Encode": `python -m rulzmusic.train <config> --encode-only` with its log in a file."""

    def __init__(self, command: Callable[[Path], Sequence[str]] = encode_command, cwd: Path | None = None,
                 env: dict | None = None, folder: Path | None = None) -> None:
        self.command = command
        self.cwd = cwd or package_root()
        self.env = env
        self.folder = folder
        self.proc: subprocess.Popen | None = None
        self.log_path: Path | None = None
        self.siblings: list = []  # the other kinds of job: only one GPU job runs at a time
        self.tmp_dirs: list[str] = []  # temp folders of the encodes (config, log), removed by finish()
        self.last_log = ""  # the end of the last ended encode's log
        self._logged: subprocess.Popen | None = None  # the encode last_log was read for

    kind = "encode"
    record_name = ENCODE_RECORD_FILE

    @property
    def record_path(self) -> Path:
        return (self.folder or app_dir()) / self.record_name

    def _write_record(self, config: Path, proc: subprocess.Popen) -> None:
        """`{"pid", "job_dir", "started", "create_time"}` like the other jobs' records (job_dir: the config's folder), so
        a machine's agent sees an encode that no WebUI process owns. Best effort: an encode never fails over it."""
        rec = {"pid": proc.pid, "job_dir": str(Path(config).parent), "started": time.time(),
               "create_time": _create_time(proc.pid)}
        try:
            self.record_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.record_path.with_name(self.record_name + ".tmp")
            tmp.write_bytes(json.dumps(rec, indent=2).encode("utf-8"))
            os.replace(tmp, self.record_path)
        except OSError:
            pass

    def _clear_record(self, pid: int | None) -> None:
        """Remove the record when it is still this encode's (a later encode's record is left alone)."""
        try:
            data = json.loads(self.record_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("pid") == pid:
                self.record_path.unlink()
        except (OSError, ValueError):
            pass

    _lock_is_stale = staticmethod(JobManager._lock_is_stale)

    def start(self, config: Path, log_path: Path) -> None:
        with ExitStack() as stack:
            try:  # the other jobs' lock: the run queue starts its jobs from another thread than the pages do
                stack.enter_context(JobManager._start_lock(self))  # type: ignore[arg-type]
            except OSError:  # as with the record: an app folder that cannot be written stops no encode
                pass
            if self.is_running():
                raise JobBusy("An encode is already running.")
            for other in self.siblings:
                if other.is_running():
                    raise JobBusy(f"A {other.kind} job is running. Wait for it to end or stop it first: "
                                  "one job at a time uses the GPU.")
            self.log_path = log_path
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "wb") as log:
                self.proc = _popen(self.command(config), self.cwd, log, self.env)
            self._write_record(config, self.proc)

    def _recorded(self) -> dict | None:
        """The record while its process lives: an encode of an earlier WebUI (or of another one) still counts."""
        try:
            rec = json.loads(self.record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        alive = isinstance(rec, dict) and process_alive(rec.get("pid"), rec.get("create_time"))
        return rec if alive else None

    def is_running(self) -> bool:
        if self.proc is not None:
            if self.proc.poll() is None:
                return True
            self._clear_record(self.proc.pid)  # ended: its record goes
        return self._recorded() is not None

    @property
    def returncode(self) -> int | None:
        return None if self.proc is None else self.proc.poll()

    def tail(self, lines: int = 200) -> str:
        return tail_lines(self.log_path, lines) if self.log_path else ""

    def finish(self) -> None:
        """Once this WebUI's encode ended: keep the end of its log (read once), then remove its temp folder. It is kept
        here and not on the page, which may have been reloaded meanwhile. Cheap to call again."""
        if self.proc is None or self.proc.poll() is None:
            return
        if self._logged is not self.proc:
            self.last_log = self.tail() or self.last_log
            self._logged = self.proc
        for folder in self.tmp_dirs:
            shutil.rmtree(folder, ignore_errors=True)
        self.tmp_dirs = [d for d in self.tmp_dirs if os.path.isdir(d)]  # still open (Windows): the next call tries again

    def cancel(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            return
        rec = self._recorded()
        if rec is None:
            return
        if psutil is None:  # pragma: no cover - psutil is a requirement
            os.kill(rec["pid"], signal.SIGTERM)
            return
        try:
            psutil.Process(rec["pid"]).terminate()
        except psutil.Error:  # it ended meanwhile
            pass


# ----------------------------------------------------------------------------------------------------------------
# Dataset preparation
# ----------------------------------------------------------------------------------------------------------------

PREP_RECORD_FILE = ".webui_prep_job.json"
PREP_LOG_FILE = "prepare.log"
PREP_DIR = "_prepare"
PREP_ACTIVE_STATES = ("starting", "downloading", "analysing", "separating", "transcribing", "timing", "captioning",
                      "comparing")


def prepare_command(dataset: str | Path, job_dir: str | Path, options: Sequence[str] = ()) -> list[str]:
    return [sys.executable, "-m", "rulzmusic.prepare", str(dataset), "--job-dir", str(job_dir), *options]


def prep_display_state(status: dict | None, running: bool) -> str:
    """Like display_state, for the preparation states (analysing, transcribing, captioning)."""
    if not status:
        return "starting" if running else "none"
    value = str(status.get("state") or "")
    if value in PREP_ACTIVE_STATES and not running:
        return "interrupted"
    return value or "none"


def prep_job_dir(output_root: str | Path, dataset: str | Path, stamp: str) -> Path:
    """`<output root>/_prepare/<dataset name>-<UTC timestamp>`."""
    name = safe_job_name(Path(str(dataset).rstrip("/\\")).name or "dataset")[:40].strip(".-_") or "dataset"
    return Path(output_root) / PREP_DIR / f"{name}-{stamp}"


class PrepJob(JobManager):
    """`python -m rulzmusic.prepare <dataset> --job-dir <dir> ...`: its own job record next to the trainer's, the same
    start lock, and a refusal while the trainer runs (and the reverse: see `JobManager.siblings`). Its run folder holds
    `status.json`, `prepare.log` and STOP, nothing else. `command(dataset, job_dir, options)` builds the command line."""

    kind = "dataset preparation"
    record_name = PREP_RECORD_FILE
    log_name = PREP_LOG_FILE

    def __init__(self, folder: Path | None = None, command: Callable[..., Sequence[str]] = prepare_command,
                 cwd: Path | None = None, env: dict | None = None) -> None:
        super().__init__(folder=folder, command=command, cwd=cwd, env=env)

    def start(self, job_dir: str | Path, dataset: str | Path, options: Sequence[str] = ()) -> dict:  # type: ignore[override]
        return self._launch(job_dir, None, lambda _config, jd: self.command(dataset, jd, list(options)))


# ----------------------------------------------------------------------------------------------------------------
# Try it (rulzmusic.tryit)
# ----------------------------------------------------------------------------------------------------------------

TRYIT_RECORD_FILE = ".webui_tryit_job.json"
TRYIT_LOG_FILE = "tryit.log"
TRYIT_DIR = "tryit"
LORA_FILES_DIR = "_lora_files"  # in the output folder: stands in for the run folder when Try it renders LoRA files


def tryit_command(job_dir: str | Path) -> list[str]:
    return [sys.executable, "-m", "rulzmusic.tryit", str(job_dir)]


def tryit_job_dir(run_dir: str | Path, stamp: str) -> Path:
    """`<run folder>/tryit/<UTC timestamp>`: the renders stay with the run they came from."""
    return Path(run_dir) / TRYIT_DIR / stamp


class TryJob(JobManager):
    """`python -m rulzmusic.tryit <job dir>`: renders the request.json the Try it page wrote. Its own job record, the
    same start lock, and one GPU job at a time with the others. `command(job_dir)` builds the command line."""

    kind = "Try it render"
    record_name = TRYIT_RECORD_FILE
    log_name = TRYIT_LOG_FILE

    def __init__(self, folder: Path | None = None, command: Callable[[Path], Sequence[str]] = tryit_command,
                 cwd: Path | None = None, env: dict | None = None) -> None:
        super().__init__(folder=folder, command=command, cwd=cwd, env=env)

    def start(self, job_dir: str | Path, request: dict) -> dict:  # type: ignore[override]
        job_dir = Path(job_dir)
        text = json.dumps(request, indent=1)

        def build(_config: Path, jd: Path) -> Sequence[str]:
            (jd / "request.json").write_text(text, encoding="utf-8")
            return self.command(jd)

        return self._launch(job_dir, None, build)


# ----------------------------------------------------------------------------------------------------------------
# Races
# ----------------------------------------------------------------------------------------------------------------

RACE_RECORD_FILE = ".webui_race_job.json"
RACE_LOG_FILE = "race.log"


def race_command(race_dir: str | Path) -> list[str]:
    return [sys.executable, "-m", "rulzmusic.race", str(race_dir)]


class RaceJob(JobManager):
    """`python -m rulzmusic.race <race folder>`: the runner that trains the race's runs one after another. Its own job
    record next to the trainer's and the same start lock. `command(race_dir)` builds the runner's command line.

    The job counts as running while the runner process lives **or** a child trainer that `race.json` names lives, so
    a dead runner with a live trainer still blocks a second GPU job."""

    kind = "race"
    record_name = RACE_RECORD_FILE
    log_name = RACE_LOG_FILE

    def __init__(self, folder: Path | None = None, command: Callable[[Path], Sequence[str]] = race_command,
                 cwd: Path | None = None, env: dict | None = None) -> None:
        super().__init__(folder=folder, command=command, cwd=cwd, env=env)

    def start(self, race_dir: str | Path) -> dict:  # type: ignore[override]
        """Start the runner for a race folder that already holds `race.json` (see `rulzmusic.race.make_race`)."""
        from .. import race as race_mod

        race_dir = Path(race_dir)
        if race_mod.read_race(race_dir) is None:
            raise JobError(f"{race_dir} holds no race.json: make the race first.")
        if not self.is_running() and not any(o.is_running() for o in self.siblings):
            try:
                (race_dir / STOP_FILE).unlink()  # a STOP left by an earlier stop must not end this race at once
            except OSError:
                pass
        return self._launch(race_dir, None, lambda _config, rd: self.command(rd), check_taken=False)

    def _runner_alive(self) -> bool:
        return super().is_running()

    def _children(self) -> list[dict]:
        """The runs race.json says are running whose process is alive."""
        from .. import race as race_mod

        race_dir = self.current_job_dir()
        data = race_mod.read_race(race_dir) if race_dir else None
        return [r for r in (data or {}).get("runs", [])
                if r.get("state") == "running" and process_alive(r.get("pid"), r.get("create_time"))]

    def is_running(self) -> bool:
        return self._runner_alive() or bool(self._children())

    def current_run_dir(self) -> Path | None:
        """The race's run that is training now, else the last run that ended (the Monitor shows it), else None."""
        from .. import race as race_mod

        race_dir = self.current_job_dir()
        data = race_mod.read_race(race_dir) if race_dir else None
        runs = (data or {}).get("runs", [])
        for r in runs:
            if r.get("state") == "running":
                return Path(r["job_dir"])
        ended = [r for r in runs if r.get("state") in ("done", "stopped", "failed")]
        return Path(ended[-1]["job_dir"]) if ended else None

    def request_stop(self) -> bool:
        """Write STOP into the race folder, and into the current run's folder too when the runner is gone."""
        race_dir = self.current_job_dir()
        if race_dir is None or not self.is_running():
            return False
        request_stop(race_dir)
        if not self._runner_alive():
            for r in self._children():
                request_stop(r["job_dir"])
        return True
