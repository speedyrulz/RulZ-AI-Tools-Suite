"""Start, watch and stop the trainer and its helper processes. No NiceGUI in here, so it can be tested on its own.

Adapted from RulZ Music Trainer's `webui/jobs.py`. A run lives in `<output root>/<job>/` with `config.yaml` (written
here), `train.log` (the trainer's own log), `console.log` (the process's stdout and
stderr), `status.json` (written by the trainer, atomically) and `STOP`
(written here). Each kind of job has its own record `{"pid", "job_dir", "started", "create_time"}` (and, once the
process has ended while this WebUI was watching, `"exit_code"` and `"ended"`) in `<app folder>/.webui_*job.json`, so a
restarted WebUI finds a running job again.

Never `os.kill(pid, 0)` on Windows: there it terminates the process. A child this manager started is checked with
`Popen.poll()`; a process found again after a restart with psutil (create time compared with the recorded one, so a
reused process id is not mistaken for the trainer).

The kinds of job and their commands (run with the app folder as the working folder):

    training   python -m rulzllm.train <job>/config.yaml --job-dir <job> [--resume]        GPU
    fit check  python -m rulzllm.train <cfg> --fit-check --out <dir>/fit.json              GPU
    export     python -m rulzllm.export <job> --step N --gguf [--check] --out <dir>        GPU group (the logits check
                                                                                           uses a lot of RAM)
    data check python -m rulzllm.prepare <cfg> --out <dir>/report.json                     CPU, may run beside training
                                       --inspect <app folder>/data_inspection
    fit plan   python -m rulzllm.fitplan <cfg>                                             CPU, may run beside training

`force_stop()` ends a helper job's process and its children at once (the fit check and the export cannot read the STOP
file); the record then carries `"forced": true`.

Training, fit check and export refuse to start while another of the three runs: one job at a time uses the GPU (an
export's logits check also needs most of the RAM, and a fit check loads the whole model).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Callable, Collection, Sequence

from .. import keepawake
from ..runlock import HELD_ERRNOS, RUN_LOCK_FILE, is_held
from .settings import app_dir, load as load_settings, package_root

try:  # a requirement of the app; the fallbacks below keep the module importable without it
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

JOB_FILE = ".webui_job.json"
LOCK_FILE = ".webui_job.lock"  # one start lock for the three GPU jobs (training, fit check, export)
CONFIG_FILE = "config.yaml"
LOG_FILE = "train.log"  # written by the trainer itself (its own file handler)
CONSOLE_FILE = "console.log"  # the process's stdout and stderr, kept apart from train.log: two writers on one file garble it
STATUS_FILE = "status.json"
STOP_FILE = "STOP"
CHECKS_DIR = "_checks"  # <output root>/_checks/<kind>-<stamp>/: a check's config, log and result (never a run)
INSPECT_DIR = "data_inspection"  # <app folder>/: the samples of the newest data check, for the Data page
EXPORTS_DIR = "exports"  # <run>/exports/step-<N>-<stamp>/: what the Export page wrote (the trainer's own is export/)
# states the trainer writes (rulzllm.status.STATES); the first group means "a process is working"
ACTIVE_STATES = ("starting", "preparing", "downloading", "loading", "calibrating", "training", "evaluating",
                 "exporting")
FINAL_STATES = ("done", "stopped", "failed")
JOB_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class JobError(Exception):
    """A job cannot be started (one is already running, the folder is taken, the name is not usable)."""


class JobBusy(JobError):
    """Not now: another job runs, or one is being started this moment. Nothing was touched."""


class JobTaken(JobError):
    """The run folder already holds a run. Nothing was touched."""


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
        return ("A run name uses letters, digits, dot, dash and underscore only (up to 64), and starts with a "
                "letter or digit.")
    if not windows_safe_part(name):
        return ("Windows cannot use that run name (a device name such as CON, NUL, AUX, PRN, COM1 or LPT1, with or "
                "without an extension, or a name that ends in a dot). Use another name.")
    return None


def job_taken(output_root: str | Path, name: str) -> bool:
    """Whether `<output root>/<name>` is already in use: anything in it (a finished run, or what a crashed one left:
    config, log, checkpoints, exports) or a file of that name. An empty or missing folder is free, and so is one that
    holds only a lock file no trainer holds (a start that was refused leaves it)."""
    path = Path(output_root) / name
    if path.is_dir():
        try:
            return any(p.name != RUN_LOCK_FILE for p in path.iterdir()) or is_held(path)
        except OSError:
            return True
    return path.exists()


def suggest_free_name(output_root: str | Path, name: str, reserved: Collection[str] = ()) -> str:
    """`name` itself if it is free, else `name-2`, `name-3`, ... (at most 64 characters: a long name is cut). A number
    at the end is counted up only when this function made it: the name before it is taken, and so is the number below. A
    date or a rank (run-20261222, lora-r-16) belongs to the name and stays. `reserved`: names that count as taken
    before their folder exists (the run queue's), in any case: Windows has one folder for run-a and Run-A."""
    waiting = {r.casefold() for r in reserved}

    def taken(n: str) -> bool:
        return n.casefold() in waiting or job_taken(output_root, n)

    if not taken(name):
        return name
    base = name
    m = re.fullmatch(r"(.+)-([1-9][0-9]*)", name)
    if m and int(m[2]) >= 2 and taken(m[1]) and (int(m[2]) == 2 or taken(f"{m[1]}-{int(m[2]) - 1}")):
        base = m[1]
    n = 2
    while True:
        suffix = f"-{n}"
        free = base[:64 - len(suffix)].rstrip("-._") + suffix
        if not taken(free):
            return free
        n += 1


def stamp_now() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def check_dir(output_root: str | Path, kind: str, stamp: str | None = None) -> Path:
    """`<output root>/_checks/<kind>-<stamp>`."""
    return Path(output_root) / CHECKS_DIR / f"{safe_job_name(kind)}-{stamp or stamp_now()}"


def export_dir(job_dir: str | Path, step: int, stamp: str | None = None) -> Path:
    """`<run>/exports/step-<N>-<stamp>`: a fresh folder for each export, so nothing is ever overwritten."""
    return Path(job_dir) / EXPORTS_DIR / f"step-{int(step)}-{stamp or stamp_now()}"


def read_json(path: str | Path) -> dict | None:
    """A JSON object from a file, or None when it is missing, half-written or not an object."""
    for attempt in range(8):
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            break
        except PermissionError:  # on Windows the file is briefly locked while it is replaced: look again
            if attempt == 7:
                return None
            time.sleep(0.01)
        except (OSError, ValueError):
            return None
    return data if isinstance(data, dict) else None


def read_status(job_dir: str | Path) -> dict | None:
    """The run's status.json, or None when it is missing, half-written or not a JSON object."""
    return read_json(Path(job_dir) / STATUS_FILE)


def parse_json_output(text: str) -> dict | None:
    """The JSON object a tool printed among other lines (a log): the whole text, else the last object that starts a
    line. None when there is none."""
    text = (text or "").strip()
    if not text:
        return None
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    starts = [m.start() for m in re.finditer(r"(?m)^\{", text)]
    for pos in reversed(starts):
        try:
            data, _end = decoder.raw_decode(text[pos:])
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return None


def request_stop(job_dir: str | Path) -> Path:
    """Ask the trainer to finish the step, save a checkpoint, export and end: an empty STOP file in the run folder."""
    path = Path(job_dir) / STOP_FILE
    path.write_bytes(b"")
    return path


def display_state(status: dict | None, running: bool, started: float | None = None) -> str:
    """The state to show: the status file's, except that an active state with no process behind it is "interrupted",
    and a final state left by an earlier process while a newer one has just been started (a resume) is "starting"."""
    if not status:
        return "starting" if running else "none"
    value = str(status.get("state") or "")
    if value in ACTIVE_STATES and not running:
        return "interrupted"
    if running and value in FINAL_STATES and started is not None:
        try:
            if float(status.get("updated") or 0.0) < float(started):
                return "starting"
        except (TypeError, ValueError):
            pass
    return value or "none"


_run_rows: dict[str, tuple[tuple[int, int, int], dict]] = {}  # status.json -> ((inode, mtime_ns, size), row)


def _run_row(folder: Path) -> dict | None:
    """One row of list_runs, parsed again only when status.json was replaced (the trainer writes a new file each time,
    so its inode, time or size differs)."""
    path = folder / STATUS_FILE
    try:
        info = path.stat()
    except OSError:
        _run_rows.pop(str(path), None)
        return None
    key = (info.st_ino, info.st_mtime_ns, info.st_size)
    hit = _run_rows.get(str(path))
    if hit is not None and hit[0] == key:
        return hit[1]
    status = read_status(folder)
    if status is None:  # half-written or briefly locked: look again next time
        return None
    updated = status.get("updated")
    if isinstance(updated, bool) or not isinstance(updated, (int, float)) or not 0 < updated < 1e300:
        updated = info.st_mtime  # another tool's file: the runs are sorted by it
    row = {
        "name": folder.name, "path": str(folder), "state": str(status.get("state") or ""),
        "step": status.get("step") or 0, "steps": status.get("steps") or 0,
        "updated": updated, "started": status.get("started") or 0.0,
        "status": {k: status[k] for k in ("state", "updated", "checkpoints") if k in status},
    }
    _run_rows[str(path)] = (key, row)
    return row


def list_runs(output_root: str | Path) -> list[dict]:
    """The run folders under `output_root` that have a status.json, newest first. `status` in a row has the few keys
    of it that display_state and export_page.checkpoint_rows read."""
    root = Path(output_root)
    runs = []
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return []
    for d in entries:
        if not d.is_dir() or d.name.startswith((".", "_")):
            continue
        row = _run_row(d)
        if row is not None:
            runs.append(dict(row))
    runs.sort(key=lambda r: r["updated"], reverse=True)
    return runs


def list_checkpoints(job_dir: str | Path) -> list[int]:
    """The complete `checkpoints/step-N` folders of a run (`trainer_state.json` is written last), oldest first."""
    steps = []
    try:
        entries = list((Path(job_dir) / "checkpoints").iterdir())
    except OSError:
        return []
    for p in entries:
        m = re.fullmatch(r"step-(\d+)", p.name)
        if m and (p / "trainer_state.json").is_file():
            steps.append(int(m.group(1)))
    return sorted(steps)


def has_resume_point(job_dir: str | Path) -> bool:
    """Whether a resume finds a checkpoint: a step-N folder, or a complete one the trainer kept under its temporary
    name because Windows would not let it be renamed (rulzllm.checkpoint.kept_tmp; not imported, it needs torch)."""
    if list_checkpoints(job_dir):
        return True
    try:
        entries = list((Path(job_dir) / "checkpoints").iterdir())
    except OSError:
        return False
    return any(re.fullmatch(r"\.tmp-step-\d+-\d+-[0-9a-f]+", p.name) and (p / "trainer_state.json").is_file()
               for p in entries)


def _gguf_age(path: Path) -> tuple[int, int, str]:
    """Sort key of a GGUF adapter: its step (`<name>-step<N>-lora-f32.gguf`), then the file's time (a copied run folder
    can have lost it), then the name."""
    steps = re.findall(r"-step(\d+)-lora", path.name)
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        mtime = 0
    return (int(steps[-1]) if steps else -1, mtime, path.name)


def export_entry(folder: Path) -> dict:
    """What one export folder holds: `{"name", "path", "peft", "gguf", "check", "updated"}` (see list_exports). The GGUFs
    are newest first: a stopped and resumed run has one of each end, and the pages offer the first."""
    folder = Path(folder)
    peft = sorted(p for p in folder.glob("peft*") if p.is_dir() and (p / "adapter_config.json").is_file())
    ggufs = sorted((p for p in folder.glob("*.gguf") if p.is_file()), key=_gguf_age, reverse=True)
    check = read_json(folder / "logits_check.json")
    # a check of an earlier GGUF says nothing about the newest one. File names only: the run folder may have been moved
    # or copied from another PC (PureWindowsPath splits at both kinds of slash)
    checked = str((check or {}).get("adapter_gguf") or "")
    if checked and ggufs and PureWindowsPath(checked).name != ggufs[0].name:
        check = None
    try:
        updated = folder.stat().st_mtime
    except OSError:
        updated = 0.0
    return {"name": folder.name, "path": str(folder), "peft": str(peft[-1]) if peft else None,
            "gguf": [str(p) for p in ggufs], "check": check, "updated": updated}


def list_exports(job_dir: str | Path) -> list[dict]:
    """What a run has exported, newest first: the trainer's own `export/` and each folder of `exports/`. Each is
    `{"name", "path", "peft", "gguf" (a list of files), "check" (logits_check.json or None), "updated"}`; a folder with
    none of the three is left out."""
    job_dir = Path(job_dir)
    folders = [job_dir / "export"]
    try:
        folders += sorted(p for p in (job_dir / EXPORTS_DIR).iterdir() if p.is_dir())
    except OSError:
        pass
    out = []
    for f in folders:
        if f.is_dir():
            entry = export_entry(f)
            if entry["peft"] or entry["gguf"] or entry["check"]:
                out.append(entry)
    out.sort(key=lambda e: e["updated"], reverse=True)
    return out


def safe_relative(rel: str | Path) -> bool:
    """True when `rel` (a path read from a run's status.json) is a plain relative path that stays inside its folder,
    judged from the text alone: no drive, no root, no UNC share (a network path such as //server/share) and no `..`. Run
    it before touching the file system: on Windows even an exists() or resolve() on a UNC path contacts that server and
    can send the user's NTLM credentials to it."""
    text = str(rel)
    if not text or text.startswith(("\\\\", "//")):
        return False
    pure = PureWindowsPath(text)
    if pure.drive or pure.root or PurePosixPath(text.replace("\\", "/")).is_absolute() or ".." in pure.parts:
        return False
    return all(windows_safe_part(p) for p in pure.parts)


# a colon in a part is a Windows alternate data stream (status.json:x writes a hidden stream of status.json), and
# device names open devices (CON reads the console, NUL swallows a write), with any extension
WINDOWS_DEVICES = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", *(f"COM{i}" for i in range(1, 10)),
                   *(f"LPT{i}" for i in range(1, 10)), "COM¹", "COM²", "COM³", "LPT¹", "LPT²",
                   "LPT³"}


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
# Commands
# ----------------------------------------------------------------------------------------------------------------

def train_command(config: str | Path, job_dir: str | Path, resume: bool = False) -> list[str]:
    cmd = [sys.executable, "-m", "rulzllm.train", str(config), "--job-dir", str(job_dir)]
    return cmd + ["--resume"] if resume else cmd


def prepare_command(config: str | Path, out: str | Path, inspect: str | Path | None = None) -> list[str]:
    cmd = [sys.executable, "-m", "rulzllm.prepare", str(config), "--out", str(out)]
    return cmd + ["--inspect", str(inspect)] if inspect else cmd


def fit_check_command(config: str | Path, out: str | Path) -> list[str]:
    return [sys.executable, "-m", "rulzllm.train", str(config), "--fit-check", "--out", str(out)]


def fitplan_command(config: str | Path, out: str | Path | None = None) -> list[str]:
    cmd = [sys.executable, "-m", "rulzllm.fitplan", str(config)]
    return cmd + ["--out", str(out)] if out else cmd


def export_command(run_dir: str | Path, step: int, out_dir: str | Path, check: bool = False) -> list[str]:
    cmd = [sys.executable, "-m", "rulzllm.export", str(run_dir), "--step", str(int(step)), "--gguf"]
    if check:
        cmd.append("--check")
    return cmd + ["--out", str(out_dir)]


def taskscores_command(run_dir: str | Path, adapter: str | Path | Sequence[str], model: str, *,
                       set_id: str | None = None, per_family: int | None = None, seed: int | None = None,
                       attempts: int = 2, minutes_per_task: float = 5.0, out: str | Path | None = None,
                       scale: Sequence[float] | None = None) -> list[str]:
    """`python -m rulzllm.taskscores`: runs base vs base + adapter practice batches through LLM Suite. `adapter`: one,
    or a list of them (one variant each), with `scale` their strengths in the same order (None: all 1.0)."""
    adapters = [adapter] if isinstance(adapter, (str, Path)) else list(adapter)
    cmd = [sys.executable, "-m", "rulzllm.taskscores", str(run_dir)]
    for one in adapters:
        cmd += ["--adapter", str(one)]
    if scale is not None and any(float(x) != 1.0 for x in scale):
        cmd += [f"--scale={float(x)}" for x in scale]  # with "=": "-1e-05" alone would be read as an option
    cmd += ["--model", str(model), "--attempts", str(int(attempts)), "--minutes-per-task", str(float(minutes_per_task)),
            "--no-verdict"]  # the page works it out itself; the job would seem to run on while it reads the data
    if set_id:
        cmd += ["--set-id", str(set_id)]
    else:
        if per_family is not None:
            cmd += ["--per-family", str(int(per_family))]
        if seed is not None:
            cmd += ["--seed", str(int(seed))]
    if out is not None:
        cmd += ["--out", str(out)]
    return cmd


# ----------------------------------------------------------------------------------------------------------------
# Processes
# ----------------------------------------------------------------------------------------------------------------

def _is_zombie(proc) -> bool:
    """A process that ended but whose parent has not collected it. Windows has none, and `status()` there costs about
    12 ms (it walks the whole process table), which the Monitor's timer would pay on every call."""
    return sys.platform != "win32" and proc.status() == psutil.STATUS_ZOMBIE


def process_alive(pid: int, create_time: float | None = None) -> bool:
    """Whether process `pid` exists and, when `create_time` is given, is the process created at that time. A process
    whose create time cannot be read (access denied: a pid reused by an elevated or system process) is not ours: False.
    A trainer this WebUI started runs as the same user, so it can always be read."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if psutil is not None:
        try:
            proc = psutil.Process(pid)
            started = proc.create_time()  # raises AccessDenied for a pid reused by an elevated or system process
            if create_time is not None and abs(started - create_time) > 2.0:
                return False
            if _is_zombie(proc):
                return False
            return proc.is_running()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return False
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
    else:
        kwargs["start_new_session"] = True  # the same here, and closing the terminal (SIGHUP) spares it too
    return subprocess.Popen(list(cmd), cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                            env=env, **kwargs)


_record_write_lock = threading.Lock()  # threads of this process write records one at a time


def _write_record(path: Path, rec: dict) -> None:
    """Write a job record atomically: a temp file of its own (two writers never share one), then os.replace, one writer
    at a time within this process (a module lock). The replace is retried a few times for what the lock cannot stop:
    on Windows another WebUI, a reader or a virus scanner can briefly hold the target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with _record_write_lock:  # the whole write (temp file and replace): threads here never race each other
        _write_record_locked(path, _record_tmp(path), rec)


def _record_tmp(path: Path) -> Path:
    """A temp file name of this writer's own next to the record (two writers never share one)."""
    return path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")


def _write_record_locked(path: Path, tmp: Path, rec: dict) -> None:
    try:
        tmp.write_bytes(json.dumps(rec, indent=2).encode("utf-8"))
        for attempt in range(15):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 14:
                    raise
                time.sleep(0.02 * (attempt + 1))
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _kill_tree(proc: subprocess.Popen) -> None:
    """Stop a child and everything it started (best effort)."""
    victims = []
    if psutil is not None:
        try:
            victims = psutil.Process(proc.pid).children(recursive=True)
        except psutil.Error:
            victims = []
    for v in victims:
        try:
            v.kill()
        except psutil.Error:
            pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=10)
    except Exception:  # noqa: BLE001
        pass


# seconds: how closely a recorded pid's create time must match before force_stop kills it. Windows reuses pids at once
# and its create times are exact, so it must match exactly; Linux computes them from the boot time, which can read a
# second differently in another process, and hands out pids in order, so a pid comes back only after a full wrap
KILL_CREATE_TIME_TOLERANCE = 0.01 if sys.platform == "win32" else 2.0


def _kill_pid_tree(pid: int, create_time: float) -> bool:
    """Kill process `pid` and everything it started, but only when it is the process created at `create_time` (a reused
    pid is never touched). True when it was killed, False when no such process is running (any more). Raises JobError
    when it could not be ended (access denied)."""
    if psutil is None:
        raise JobError("The process cannot be stopped here: psutil is not installed.")
    try:
        proc = psutil.Process(pid)
        # the record holds psutil's own create time (KILL_CREATE_TIME_TOLERANCE); a reused pid is never killed
        if abs(proc.create_time() - create_time) > KILL_CREATE_TIME_TOLERANCE or _is_zombie(proc):
            return False
    except (psutil.NoSuchProcess, psutil.AccessDenied):  # gone, or not ours (a reused pid of a system process)
        return False
    try:
        victims = [proc, *proc.children(recursive=True)]
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:  # it is ours (checked above); a child we may not list is reported by the wait below
        victims = [proc]
    denied = False
    for v in victims:
        try:
            v.kill()
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied:
            denied = True
    _gone, alive = psutil.wait_procs(victims, timeout=10)
    if alive or denied:
        raise JobError(f"The process {pid} could not be ended (access denied or it did not exit). "
                       "Close it in the Task Manager.")
    return True


class _LockHeld(OSError):
    """Another process holds the lock (any other OSError: the lock file cannot be opened or locked at all)."""


class _OsLock:
    """An exclusive lock the operating system holds for as long as this object's file handle is open: msvcrt.locking
    on Windows, fcntl.flock elsewhere, on a lock file that is never deleted. A process that dies releases it, so there
    is no stale lock to take over. `acquire` raises _LockHeld at once when someone else holds it."""

    def __init__(self, path: Path) -> None:
        self.path, self.fd = path, None

    def acquire(self) -> None:
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR)
        try:
            if sys.platform == "win32":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            os.close(fd)
            if e.errno in HELD_ERRNOS:
                raise _LockHeld(e.errno, str(e)) from None
            raise
        self.fd = fd

    def release(self) -> None:
        if self.fd is None:
            return
        fd, self.fd = self.fd, None
        try:
            if sys.platform == "win32":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        finally:
            os.close(fd)  # on POSIX, closing releases the flock


class JobManager:
    """One job of one kind at a time per install. `command` builds the command line (the tests give it a fake
    trainer); `cwd` is the folder that holds the `rulzllm` package. `siblings` are the other kinds of job that must not
    run beside this one (see the module docstring).

    The base class is the trainer: `start` writes `config.yaml` into a fresh run folder and starts it, `resume` starts
    the same run folder again with `--resume`."""

    kind = "training"  # how a refusal names this kind of job
    record_name = JOB_FILE
    log_name = CONSOLE_FILE
    lock_name: str | None = LOCK_FILE  # None: the kind's own `<record>.lock` (the CPU jobs do not share the GPU lock)
    default_command: Callable[..., Sequence[str]] = staticmethod(train_command)  # type: ignore[assignment]

    def __init__(self, folder: Path | None = None, command: Callable[..., Sequence[str]] | None = None,
                 cwd: Path | None = None, env: dict | None = None) -> None:
        self.folder = folder
        self.command = command or self.default_command
        self.cwd = cwd or package_root()
        self.env = env
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self.siblings: list[JobManager] = []
        self.on_start: Callable[[dict], None] | None = None  # told of each job that was started (its record); quick

    @property
    def record_path(self) -> Path:
        return (self.folder or app_dir()) / self.record_name

    def record(self) -> dict | None:
        data = read_json(self.record_path)
        return data if data and isinstance(data.get("job_dir"), str) and data["job_dir"] else None

    def current_job_dir(self) -> Path | None:
        """The job the record names, running or not (the Monitor shows the last job)."""
        rec = self.record()
        return Path(rec["job_dir"]) if rec else None

    def is_running(self) -> bool:
        with self._lock:
            if self._proc is not None:
                if self._proc.poll() is None:
                    return True
                self._proc = None  # ours has ended; the record may name another WebUI's job: look at it
        rec = self.record()
        if not rec or "exit_code" in rec:
            return False
        create_time = rec.get("create_time")
        if not isinstance(create_time, (int, float)):  # a record with no create time cannot be told from a reused pid
            return False
        return process_alive(rec.get("pid"), create_time)

    def last_exit(self) -> dict | None:
        """`{"job_dir", "exit_code", "mode"}` of the last job when this WebUI saw it end with its process still known
        (it is None for a job that is running, one that ended before a WebUI restart, or no job)."""
        rec = self.record()
        if not rec or "exit_code" not in rec or self.is_running():
            return None
        out = {"job_dir": rec["job_dir"], "exit_code": rec["exit_code"], "mode": rec.get("mode", "")}
        if rec.get("forced"):
            out["forced"] = True  # force_stop ended it: the pages say "stopped", not "failed"
        return out

    @contextmanager
    def _start_lock(self):
        """An operating-system lock on a file next to the job record (never deleted), held while a job is checked for
        and started, so two WebUIs (or two threads) cannot both start a job of this kind. The lock dies with its process:
        nothing is ever taken over."""
        path = self.record_path.with_name(self.lock_name or f"{self.record_name}.lock")
        lock = _OsLock(path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            lock.acquire()
        except _LockHeld:
            raise JobBusy(f"Another WebUI is starting a {self.kind} job right now. Try again in a moment.") from None
        except OSError as e:
            raise JobError(f"The lock file {path} cannot be used ({e}): this app needs to write in that folder.") from e
        try:
            yield
        finally:
            lock.release()

    @contextmanager
    def reserved(self):
        """Hold this kind's start lock while something else is started, so no job of this kind starts meanwhile. JobBusy
        when one runs or is being started. The run queue holds Task scores this way: it has a lock of its own."""
        with self._start_lock():
            if self.is_running():
                raise JobBusy(f"A {self.kind} job is running.")
            yield

    def _refuse_if_busy(self) -> None:
        if self.is_running():
            raise JobBusy(f"A {self.kind} job is already running. Wait for it to end or stop it first.")
        for other in self.siblings:
            if other.is_running():
                raise JobBusy(f"A {other.kind} job is running. Wait for it to end or stop it first: "
                              "one job at a time uses the GPU.")

    def _launch(self, job_dir: str | Path, config_text: str | None, kwargs: dict | None = None, *,
                check_taken: bool = True, append_log: bool = False, mode: str = "", clear_stop: bool = False,
                name_check: bool = True) -> dict:
        job_dir = Path(job_dir)
        error = job_name_error(job_dir.name) if name_check else None
        if error:
            raise JobError(error)
        with self._start_lock():
            self._refuse_if_busy()
            if clear_stop and is_held(job_dir):  # a resume: before STOP goes, which may be meant for that trainer
                raise JobError(f"The run in {job_dir} is still training: it was started outside this WebUI (from the "
                               "command line or another WebUI). Wait for it to end or stop it first.")
            if check_taken and job_taken(job_dir.parent, job_dir.name):
                raise JobTaken(f"The run folder {job_dir} already holds a run (it is not empty). "
                               "Use another run name.")
            made_dir = not job_dir.exists()
            config = job_dir / CONFIG_FILE
            made_config = config_text is not None and not config.exists()
            log_path = job_dir / self.log_name
            made_log = not log_path.exists()
            earlier = read_json(self.record_path)  # what a failed start puts back
            job_dir.mkdir(parents=True, exist_ok=True)
            if config_text is not None:
                try:
                    config.write_bytes(config_text.replace("\r\n", "\n").encode("utf-8"))
                except OSError as e:  # a full disk: a half-written config.yaml must not make the name "taken"
                    self._undo_files(job_dir, made_dir, config if made_config else None, None)
                    raise JobError(f"{config} could not be written ({e}); nothing was started.") from e
            if clear_stop:
                try:
                    (job_dir / STOP_FILE).unlink()  # a STOP left by the earlier stop must not end this run at once
                except OSError:
                    pass
            started = time.time()
            # the record goes first (no pid yet): a record that cannot be written stops the start before anything runs
            try:
                _write_record(self.record_path, {"pid": None, "job_dir": str(job_dir), "started": started,
                                                 "create_time": None, "mode": mode or "start", "starting": True})
            except OSError as e:  # the record itself is as it was: only this start's files go
                self._undo_files(job_dir, made_dir, config if made_config else None, None)
                raise JobError(f"The {self.kind} job could not be recorded ({e}); nothing was started.") from e
            try:
                with open(log_path, "ab" if append_log else "wb") as log:
                    if append_log:
                        log.write(f"\n--- {mode or 'start'} {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n".encode("utf-8"))
                        log.flush()
                    # read at each start, so a change in Settings needs no restart of the WebUI
                    off = {keepawake.ENV: "0"} if load_settings(self.folder).keep_awake == "off" else {}
                    proc = _popen(self.command(config, job_dir, **(kwargs or {})), self.cwd, log,
                                  {**off, **(self.env or {})})
            except OSError as e:  # the process could not be created: undo this start, say why
                self._undo_start(job_dir, earlier, made_dir, config if made_config else None,
                                 log_path if made_log else None)
                raise JobError(f"The {self.kind} job could not be started: {e}") from e
            create_time = _create_time(proc.pid)
            rec = {"pid": proc.pid, "job_dir": str(job_dir), "started": started, "create_time": create_time,
                   "mode": mode or "start"}
            try:
                _write_record(self.record_path, rec)
            except BaseException as e:  # never leave a process nobody tracks
                _kill_tree(proc)
                self._undo_start(job_dir, earlier, made_dir, config if made_config else None,
                                 log_path if made_log else None)
                if isinstance(e, OSError):
                    raise JobError(f"The {self.kind} job could not be recorded ({e}); it was stopped.") from e
                raise
            with self._lock:
                self._proc = proc
            threading.Thread(target=self._watch, args=(proc, rec), daemon=True).start()
            if self.on_start is not None:
                try:
                    self.on_start(dict(rec))
                except Exception:  # noqa: BLE001  (the job runs: whoever listens cannot make it a failed start)
                    pass
            return rec

    def _undo_start(self, job_dir: Path, earlier: dict | None, made_dir: bool, config: Path | None,
                    log_path: Path | None) -> None:
        """Take back a start whose process was never created, or was ended at once: the "starting" record gives way to
        the one before it (or goes), and this start's files go (see _undo_files)."""
        try:
            if earlier is not None:
                _write_record(self.record_path, earlier)
            else:
                self.record_path.unlink()
        except OSError:
            pass
        self._undo_files(job_dir, made_dir, config, log_path)

    @staticmethod
    def _undo_files(job_dir: Path, made_dir: bool, config: Path | None, log_path: Path | None) -> None:
        """Remove only what a failed start wrote: its config.yaml and log (None: not this start's), and the folder when
        this start made it and it is empty again. A folder that already held a run is never touched."""
        for path in (log_path, config):
            if path is not None:
                try:
                    path.unlink()
                except OSError:
                    pass
        if made_dir:
            try:
                job_dir.rmdir()
            except OSError:
                pass

    def _watch(self, proc: subprocess.Popen, rec: dict) -> None:
        """Note the exit code in the record when the process ends (the Monitor shows why a start or resume ended at
        once, e.g. a refused resume, even when the trainer wrote no status). Only a record that still describes this very
        process (pid, create time and start time) is touched: a later job's record is left alone."""
        try:
            code = proc.wait()
        except Exception:  # noqa: BLE001
            return
        # read, compare and write as one step under the module's record lock: a record another writer of this process
        # puts there meanwhile (another job's start) waits for it, and is then never overwritten with ours
        forced = False
        with self._lock, _record_write_lock:
            cur = self.record()
            if cur and all(cur.get(k) == rec.get(k) for k in ("pid", "create_time", "started")):
                forced = bool(cur.get("forced"))
                cur.update(exit_code=int(code), ended=time.time())
                try:
                    _write_record_locked(self.record_path, _record_tmp(self.record_path), cur)
                except OSError:
                    pass
        if self.kind == "training":  # the launcher's note (never raises; nothing without a launcher folder)
            self._job_note(rec, code, forced)

    def _job_note(self, rec: dict, code: int, forced: bool) -> None:
        """Leave the launcher a note that this training run ended (rulzllm/jobnotes.py): done or failed by its
        status.json, a stopped or forced one nothing. Only for a run this WebUI watched end; one that ends after a
        restart of the WebUI has no watcher and leaves none."""
        try:
            from .. import jobnotes
            job_dir = rec.get("job_dir")
            jobnotes.post_training_end(job_dir, rec, int(code), read_status(job_dir) if job_dir else None, forced)
        except Exception:  # noqa: BLE001  (a note must never touch the job)
            pass

    def start(self, job_dir: str | Path, config_text: str) -> dict:
        """Write `config.yaml` in the run folder and start the trainer. Refuses while a job runs (in this or another
        WebUI) and when the folder is not empty: a crashed run's files must never be overwritten."""
        return self._launch(job_dir, config_text, {"resume": False}, mode="start")

    def resume(self, job_dir: str | Path) -> dict:
        """Start an existing run folder again with `--resume` (its `config.yaml` stays as it is; STOP is cleared and the
        log continues)."""
        job_dir = Path(job_dir)
        if not (job_dir / CONFIG_FILE).is_file():
            raise JobError(f"{job_dir} holds no config.yaml: it is not a run folder.")
        return self._launch(job_dir, None, {"resume": True}, check_taken=False, append_log=True, mode="resume",
                            clear_stop=True, name_check=False)  # the folder is there: a command-line run's name counts

    def _amend_record(self, rec: dict, **fields) -> None:
        """Put `fields` into the record, only while it still describes the process `rec` describes (pid, create time and
        start time); a field set to None is removed. Read, compare and write as one step under the same locks as
        `_watch`, so the watcher's own write afterwards keeps these fields."""
        with self._lock, _record_write_lock:
            cur = self.record()
            if cur and all(cur.get(k) == rec.get(k) for k in ("pid", "create_time", "started")):
                for key, value in fields.items():
                    if value is None:
                        cur.pop(key, None)
                    else:
                        cur[key] = value
                try:
                    _write_record_locked(self.record_path, _record_tmp(self.record_path), cur)
                except OSError:
                    pass

    def force_stop(self) -> bool:
        """End the running job's process and everything it started, now (no STOP file, no checkpoint: for the helper
        jobs, which cannot stop themselves; the trainer has `request_stop`). True when a running job was ended, False
        when none was running. A job another WebUI started is found by its record and ended only when it is still the
        very process the record names (pid and create time). The record gets `forced: true`, the exit code and the end
        time, so the pages can say "stopped". Raises JobError when the process could not be ended."""
        with self._lock:
            proc = self._proc
            if proc is not None and proc.poll() is not None:
                self._proc = proc = None
        rec = self.record()
        if proc is not None:
            if rec is not None and rec.get("pid") != proc.pid:
                rec = None  # the record names another job: leave it alone
            if rec is not None:
                self._amend_record(rec, forced=True)  # before the kill: the watcher's exit-code write keeps it
            try:
                kids = psutil.Process(proc.pid).children(recursive=True) if psutil is not None else []
            except psutil.Error:  # type: ignore[union-attr]
                kids = []
            _kill_tree(proc)  # lists the children again (one started meanwhile) and kills them and the job
            for k in kids:  # the ones seen before: _kill_tree finds none when the job ended first
                try:
                    k.kill()
                except psutil.Error:  # type: ignore[union-attr]
                    pass
            alive = psutil.wait_procs(kids, timeout=10)[1] if kids else []  # type: ignore[union-attr]
            if proc.poll() is None or alive:
                if rec is not None:
                    self._amend_record(rec, forced=None)
                raise JobError(f"The {self.kind} job could not be ended (access denied or it did not exit). "
                               "Close it in the Task Manager.")
            if rec is not None:
                self._amend_record(rec, exit_code=int(proc.returncode), ended=time.time(), forced=True)
            return True
        if not rec or "exit_code" in rec:
            return False
        pid, create_time = rec.get("pid"), rec.get("create_time")
        if not isinstance(pid, int) or pid <= 0 or not isinstance(create_time, (int, float)):
            return False  # still starting, or a record that cannot be told from a reused pid
        self._amend_record(rec, forced=True)
        try:
            killed = _kill_pid_tree(pid, create_time)
        except BaseException:
            self._amend_record(rec, forced=None)
            raise
        if not killed:
            self._amend_record(rec, forced=None)
            return False
        self._amend_record(rec, exit_code=-9, ended=time.time(), forced=True)
        return True

    def request_stop(self) -> bool:
        """Write STOP into the running job's folder. False when no job runs."""
        job_dir = self.current_job_dir()
        if job_dir is None or not self.is_running():
            return False
        request_stop(job_dir)
        return True


class ToolJob(JobManager):
    """A helper process that writes a result next to its log in `work_dir` (a data check, a fit plan, a fit check, an
    export). Same record, lock and refusal rules as the trainer, with its own record file. `start(work_dir,
    config_text, **kwargs)` passes `kwargs` to `command(config, work_dir, **kwargs)`; `config_text` None writes no
    config (an export reads the run's own)."""

    kind = "tool"
    log_name = "job.log"

    def start(self, work_dir: str | Path, config_text: str | None = None, **kwargs) -> dict:  # type: ignore[override]
        return self._launch(work_dir, config_text, kwargs, check_taken=False, mode="start")

    def resume(self, *_a, **_k):  # type: ignore[override]
        raise NotImplementedError("only the trainer resumes")

    def result_path(self, name: str) -> Path | None:
        d = self.current_job_dir()
        return d / name if d else None

    def tail(self, lines: int = 80) -> str:
        d = self.current_job_dir()
        return tail_lines(d / self.log_name, lines) if d else ""


class DataCheckJob(ToolJob):
    """`python -m rulzllm.prepare <cfg> --out report.json --inspect <inspect_dir>`: tokenizer only, CPU. Runs beside
    training. The inspection has one folder of its own, so only the newest check's samples are kept."""

    kind = "data check"
    lock_name = None
    record_name = ".webui_prep_job.json"
    log_name = "prepare.log"
    default_command = staticmethod(  # type: ignore[assignment]
        lambda config, work_dir, out, inspect: prepare_command(config, out, inspect))
    result_name = "report.json"

    @property
    def inspect_dir(self) -> Path:
        return (self.folder or app_dir()) / INSPECT_DIR

    def start(self, work_dir, config_text=None, **kwargs):  # type: ignore[override]
        return super().start(work_dir, config_text, out=Path(work_dir) / self.result_name, inspect=self.inspect_dir)

    def result(self) -> dict | None:
        p = self.result_path(self.result_name)
        return read_json(p) if p else None


class FitPlanJob(ToolJob):
    """`python -m rulzllm.fitplan <cfg> --out plan.json`: an estimate with no weights and no GPU. The page reads
    plan.json; when it is missing, the JSON the tool printed into the log (stderr is in it too, so the last object that
    starts a line is taken)."""

    kind = "fit plan"
    lock_name = None
    record_name = ".webui_plan_job.json"
    log_name = "fitplan.log"
    default_command = staticmethod(lambda config, work_dir, out=None: fitplan_command(config, out))  # type: ignore[assignment]  # noqa: E731
    result_name = "plan.json"

    def start(self, work_dir, config_text=None, **kwargs):  # type: ignore[override]
        return super().start(work_dir, config_text, out=Path(work_dir) / self.result_name)

    def result(self) -> dict | None:
        d = self.current_job_dir()
        if d is None:
            return None
        written = read_json(d / self.result_name)
        if written is not None:
            return written
        return parse_json_output((d / self.log_name).read_text(encoding="utf-8", errors="replace")) \
            if (d / self.log_name).is_file() else None


class FitCheckJob(ToolJob):
    """`python -m rulzllm.train <cfg> --fit-check --out fit.json`: loads the model and runs one real step; a GPU job."""

    kind = "fit check"
    record_name = ".webui_fit_job.json"
    log_name = "fit.log"
    default_command = staticmethod(lambda config, work_dir, out: fit_check_command(config, out))  # type: ignore[assignment]  # noqa: E731
    result_name = "fit.json"

    def start(self, work_dir, config_text=None, **kwargs):  # type: ignore[override]
        return super().start(work_dir, config_text, out=Path(work_dir) / self.result_name)

    def result(self) -> dict | None:
        p = self.result_path(self.result_name)
        return read_json(p) if p else None


class ExportJob(ToolJob):
    """`python -m rulzllm.export <run> --step N --gguf [--check] --out <dir>`. `start(out_dir, run_dir=, step=,
    check=)`; the folder holds `export.log` and what the export wrote."""

    kind = "export"
    record_name = ".webui_export_job.json"
    log_name = "export.log"
    default_command = staticmethod(lambda config, work_dir, run_dir, step, check=False: export_command(  # noqa: E731
        run_dir, step, work_dir, check))  # type: ignore[assignment]

    def start(self, out_dir, config_text=None, **kwargs):  # type: ignore[override]
        if not kwargs.get("run_dir") or kwargs.get("step") is None:
            raise JobError("An export needs a run folder and a checkpoint step.")
        if not list_checkpoints(kwargs["run_dir"]) or int(kwargs["step"]) not in list_checkpoints(kwargs["run_dir"]):
            raise JobError(f"The run has no complete checkpoint at step {kwargs['step']}.")
        return super().start(out_dir, None, **kwargs)


class TaskScoresJob(ToolJob):
    """`python -m rulzllm.taskscores`: runs base vs base + adapter on LLM Suite. One at a time; not linked to this
    app's GPU lock because LLM Suite owns its own GPU."""

    kind = "task scores"
    lock_name = None
    record_name = ".webui_taskscores_job.json"
    log_name = "taskscores.log"
    default_command = staticmethod(lambda config, work_dir, run_dir, adapter, model, **kw: taskscores_command(  # noqa: E731
        run_dir, adapter, model, **kw))  # type: ignore[assignment]

    def start(self, work_dir, config_text=None, **kwargs):  # type: ignore[override]
        if not kwargs.get("run_dir") or not kwargs.get("adapter") or not kwargs.get("model"):
            raise JobError("Task scores need a run folder, an exported GGUF adapter and an LLM Suite base model.")
        return super().start(work_dir, None, **kwargs)


def link_jobs(train: JobManager, fit: JobManager, export: JobManager) -> None:
    """The three GPU jobs refuse to start while another of them runs. (Data check and fit plan run beside anything.)"""
    train.siblings = [fit, export]
    fit.siblings = [train, export]
    export.siblings = [train, fit]
