"""The running training job: one JobState, JOB, for the whole process, shared by the classic page (webui.py) and the
new UI's API (rulztrainer/app/api.py).

webui.py starts, stops, kills and reattaches the job (those bodies stay there in this release) and writes JOB's
fields; the readers here change nothing except record_job, which writes the job file. webui's old global names
(_proc, _job_dir, JOB_FILE ...) still read and write JOB from outside webui (forward_names), so code and tests that
set them keep working.

Light to import: webui imports this module at import time.
"""
from __future__ import annotations

import json
import threading
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # apps/RulzTrainer, webui.py's ROOT


class JobState:
    """The job this process looks after (webui.py's module globals until 4.71)."""

    def __init__(self, job_file: Path | None = None):
        self.proc = None  # subprocess.Popen of a job this process started
        self.adopted = None  # psutil.Process of a job an earlier WebUI process started (reattached from job_file)
        self.job_dir: Path | None = None  # the job's folder: set only once its process runs
        # the running job (pid, create time, folder), so a reloaded page or a restarted WebUI reattaches to it
        self.job_file: Path = ROOT / ".webui_job.json" if job_file is None else Path(job_file)
        self.start_lock = threading.RLock()  # the queue's thread and a page may start a run at the same moment
        # the job this WebUI saw running ({"pid", "job_dir"}): when it ends, out-of-memory recovery looks at it
        self.watched: dict = {}
        self.killed_pids: set[int] = set()  # jobs you killed: never a memory failure to recover from


JOB = JobState()

# webui.py's old global name -> JobState field
JOB_NAMES = {"_proc": "proc", "_adopted": "adopted", "_job_dir": "job_dir", "_watched": "watched",
             "_killed_pids": "killed_pids", "_start_lock": "start_lock", "JOB_FILE": "job_file"}


def running(state: JobState = JOB) -> bool:
    """True while the job's process runs. Each field is read once: another thread may swap them meanwhile."""
    proc, adopted = state.proc, state.adopted
    if proc is not None:
        return proc.poll() is None
    if adopted is not None:
        try:
            import psutil

            return adopted.is_running() and adopted.status() != psutil.STATUS_ZOMBIE
        except Exception:  # noqa: BLE001  (process vanished between the checks)
            return False
    return False


def current(state: JobState = JOB) -> tuple[Path | None, bool]:
    """The job's folder and whether its process runs: a start swaps proc, adopted and job_dir one at a time without
    a lock (webui's start_job), so a reader can catch the new process with the old folder. Read again while something
    changed under the read (a start is rare, so this is nearly always one pass). This narrows that race, it does not
    close it: a read that falls wholly between the start's two stores still pairs them, for one pill tick."""
    job_dir, alive = state.job_dir, False
    for _ in range(5):
        job_dir, proc, adopted = state.job_dir, state.proc, state.adopted
        alive = running(state)
        if state.job_dir is job_dir and state.proc is proc and state.adopted is adopted:
            return job_dir, alive
    return job_dir, alive


def job_pid(state: JobState = JOB) -> int | None:
    proc, adopted = state.proc, state.adopted
    if proc is not None:
        return proc.pid
    return adopted.pid if adopted is not None else None


def read_status(job_dir) -> dict | None:
    """A job folder's status.json; None when there is none, or it is locked or torn mid-write."""
    if job_dir is None:
        return None
    p = Path(job_dir) / "status.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # locked or torn mid-write (JSON / Unicode decode errors are ValueErrors)
        return None


def record_job(pid: int, job_dir, job_file: Path | None = None, state: JobState = JOB) -> None:
    """Remember the job on disk (the job file) so a reloaded page or a restarted WebUI can reattach to it."""
    try:
        import psutil

        created = psutil.Process(pid).create_time()
    except Exception:  # noqa: BLE001
        created = None
    data = {"pid": pid, "create_time": created, "job_dir": str(Path(job_dir).resolve())}
    try:
        Path(state.job_file if job_file is None else job_file).write_text(json.dumps(data, indent=1),
                                                                          encoding="utf-8")
    except OSError:
        pass


def read_job_file(job_file: Path | None = None, state: JobState = JOB) -> dict | None:
    """The job file's record ({"pid", "create_time", "job_dir"}), or None when it is missing or unreadable."""
    try:
        data = json.loads(Path(state.job_file if job_file is None else job_file).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def job_names(state: JobState = JOB) -> dict[str, tuple[object, str]]:
    """forward_names's map for the job's old global names: {old name: (state, field)}."""
    return {old: (state, field) for old, field in JOB_NAMES.items()}


def _forwarding(owner, field: str) -> property:
    return property(lambda _module: getattr(owner, field), lambda _module, value: setattr(owner, field, value),
                    doc=f"Reads and writes {type(owner).__name__}.{field}.")


def forward_names(module: types.ModuleType, names: dict[str, tuple[object, str]]) -> types.ModuleType:
    """Make `module.<old name>` read and write `owner.<field>` for each {old name: (owner, field)}, from outside the
    module: `module.x = v`, `setattr(module, "x", v)` and pytest's monkeypatch (with its undo) all reach the owner.

    A module attribute can only be a property on the module's class, so the module gets a subclass of its own. Code
    inside the module must use `owner.field` itself: its bare global names are looked up in the module's dict, which a
    property does not cover. The old globals are taken out of that dict, so a bare use left behind fails loudly
    (NameError) instead of reading a stale value."""
    base = type(module)
    fields = {old: _forwarding(owner, field) for old, (owner, field) in names.items()}
    cls = types.new_class("ForwardingModule", (base,), exec_body=lambda ns: ns.update(fields))
    for old in names:
        module.__dict__.pop(old, None)
    module.__class__ = cls
    return module
