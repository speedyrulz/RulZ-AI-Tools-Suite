# Copied from rulztrainer 4.12.1 apps/RulzTrainer/scripts/vast/rulz_agent.py
# Adapted for RulZ Music Trainer: reads MT's status.json and job records, starts MT runs, no LoRA tests or queue
"""The instance side of rulz_remote.py: reads a RulZ Music Trainer install's runs and starts new ones, as JSON or text.

rulz_remote.py pipes this file over ssh for every call (`cd /workspace/RulzMusicTrainer && python - status`), so it
works on an instance that is already running, whatever its checkout's age, and before the install's own python
environment (venv/) exists: it needs the standard library only (psutil is used where there is one, /proc where not).
Anything that needs the rulzmusic package (checking a run's config) runs venv/bin/python as a subprocess; with no venv
the answer is "not installed". Only `update` changes the install and restarts the WebUI. Keep it ASCII.

It talks to the trainer the way the WebUI does: `start` writes output/<job>/config.yaml and starts
`python -m rulzmusic.train` detached, with the WebUI's own job record (.webui_job.json), so the instance's own WebUI
shows the run; Stop is the job folder's STOP file; a running job is the pid in a job record. One function, busy(),
says whether anything runs: start, the snapshot, the watchdog and the after-run check all use it.

Runs from the install folder (the working directory). Exit status: 0 fine, 1 refused or nothing found."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath

try:
    import music_identity
except ImportError:  # MT: piped over ssh there is no script folder: the install's own copy is in scripts/vast
    sys.path.insert(0, os.path.join(os.getcwd(), "scripts", "vast"))
    try:
        import music_identity
    except ImportError:
        raise SystemExit("[refused] this folder is not a RulZ Music Trainer install: scripts/vast/music_identity.py "
                         "is missing here.")

OUTPUT = Path("output")
# MT: the job records of rulzmusic/webui/jobs.py (pid, job_dir, started, create_time), and its start lock
JOB_FILE = Path(".webui_job.json")  # the trainer
RACE_FILE = Path(".webui_race_job.json")  # a race's runner
LOCK_FILE = Path(".webui_job.lock")  # an O_EXCL file holding the pid of the process that is starting a job
LOCK_GRACE = 30.0  # seconds a lock file without a readable pid is trusted (its writer is between two calls)
ENTRY_FILE = "remote_entry.json"  # MT: {"entry", "started"}: the send's id, written into the run folder before the start
JOB_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")  # rulzmusic.webui.jobs.JOB_NAME_RE
ENTRY_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
NOT_JOBS = {"_history", "_crops"}  # folders under output/ that are not jobs
LOG_FILES = ("status.json", "config.yaml", "run_config.json", "train.log", "checkpoints/probes_state.json")
SENT_CONFIG = ""  # a local config for start, base64: rulz_remote.py writes it into this line of the piped script
CHECK_TIMEOUT = 300.0  # seconds the config check may take (the trainer's modules import torch)
START_SETTLE = 2.0  # seconds start waits to see whether the trainer died at once
# status.json's per-step series and big lists: summed up instead of shown (job --full has them)
STATUS_SERIES = ("losses", "samples", "checkpoints", "scores", "probe_summary", "held_out", "held_loss", "excluded", "trim",
                 "encode")
SERIES_POINTS = 150  # the loss series sent with a snapshot, for rulz_fleet.py's small charts
SERIES_PROBES = 60  # and the score summaries sent with it
# update: where the newest RulZ Music Trainer comes from, and what it keeps on the instance
UPDATE_STATE = OUTPUT / "_update.json"  # output/ is git-ignored: an update leaves both alone
UPDATE_LOG = OUTPUT / "_update.log"
UPDATE_LOCK = OUTPUT / "_update.lock"  # held while an update (or its check) runs: two at once would mix their files
INSTALL_FILES = ("requirements.txt",)  # a change in one of these installs the requirements again
# the WebUI's supervisor service, as provision_music.sh installs it: copied again when it changed
SUPERVISOR_FILES = ((f"scripts/vast/{music_identity.SERVICE}-webui.sh",
                     f"/opt/supervisor-scripts/{music_identity.SERVICE}-webui.sh", 0o755),
                    (f"scripts/vast/{music_identity.SERVICE}.conf",
                     f"/etc/supervisor/conf.d/{music_identity.SERVICE}.conf", 0o644))
WEBUI_SERVICE = music_identity.SERVICE
# webui: the Instance Portal (Caddy) puts the WebUI on this port with its login in front; vast.ai maps it outside
PORTAL_FILE = Path("/etc/portal.yaml")
PORTAL_PORT = music_identity.PORT  # the template's PORTAL_CONFIG: localhost:7880:17880:/:RulzMusic
ENV_FILE = Path("/etc/environment")  # vast.ai's images write the container's variables here
FIRST_PROCESS_ENV = Path("/proc/1/environ")  # and docker starts the container's first process with them

class Refused(Exception):
    """A request that can't be carried out; its message is the answer."""


def show(data) -> None:
    print(json.dumps(data, indent=1, default=str))


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # missing, or torn mid-write
        return default


def read_text(path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    tmp.replace(path)


def live_process(pid, created=None):
    """The psutil.Process with this pid while it runs, else None (a stand-in with the same few methods when there is
    no psutil). A pid only counts with its create time when one is given: pids get reused."""
    try:
        import psutil
    except ImportError:
        return _ProcStub(int(pid)) if pid_running(pid, created) else None
    try:
        proc = psutil.Process(int(pid))
        if created is not None and abs(proc.create_time() - float(created)) > 2.0:  # MT: jobs.py's 2 s
            return None
        return proc if proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE else None
    except (TypeError, ValueError, psutil.Error):
        return None


class _ProcStub:
    """What live_process returns without psutil: terminate, kill and no children."""

    def __init__(self, pid: int):
        self.pid = pid

    def children(self, recursive: bool = False) -> list:
        return []

    def terminate(self) -> None:
        os.kill(self.pid, signal.SIGTERM)

    def kill(self) -> None:
        os.kill(self.pid, getattr(signal, "SIGKILL", signal.SIGTERM))


def process_cmdlines():
    """The command lines of the running processes (psutil, else /proc)."""
    try:
        import psutil
    except ImportError:
        for d in Path("/proc").iterdir() if Path("/proc").is_dir() else ():
            if d.name.isdigit():
                try:
                    yield [a.decode("utf-8", "replace") for a in (d / "cmdline").read_bytes().split(b"\0") if a]
                except OSError:
                    continue
        return
    for proc in psutil.process_iter(["cmdline"]):
        yield proc.info.get("cmdline") or []


def busy(root=None) -> dict:
    """{"busy": bool, "what": [{"kind", "pid", "job_dir"}]}: anything going on in this install that needs the GPU and
    the folder to itself: a live pid in a job record (training, a race and its runs, dataset preparation, an encode:
    pid and create time as rulzmusic/webui/jobs.py checks them), or the start lock held by a live process. The one
    definition (it lives in the watchdog program, which runs alone) behind start, the snapshot, the watchdog and the
    after-run check. Files arriving are not in it: a send's own upload must not stop its start."""
    return embedded_watch().busy(Path(root) if root is not None else Path.cwd())


def arriving() -> bool:
    """MT: whether files are arriving in this install (the watchdog's observation; see its arriving_now)."""
    try:
        return bool(embedded_watch().arriving_now(Path.cwd()))
    except Exception:  # noqa: BLE001  (a look must not fail on it: unclear counts as arriving)
        return True


def job_dir_busy(d: Path, state: dict | None = None) -> bool:
    """Whether busy() names this job folder (as a training run, or a run of a race)."""
    state = busy() if state is None else state
    try:
        mine = d.resolve()
    except OSError:
        return False
    for item in state["what"]:
        if item.get("kind") in ("training", "race-run") and item.get("job_dir"):
            try:
                if Path(item["job_dir"]).resolve() == mine:
                    return True
            except OSError:
                continue
    return False


def running_dir(state: dict | None = None) -> Path | None:
    """The folder of the training run going now (a job record's, or a race's run), else None."""
    state = busy() if state is None else state
    for kind in ("training", "race-run"):
        for item in state["what"]:
            if item.get("kind") == kind and item.get("job_dir") and Path(item["job_dir"]).is_dir():
                return Path(item["job_dir"])
    return None


def current_job_dir() -> Path | None:
    """The folder of the running job, or of the last one the WebUI (or start) recorded."""
    job_dir = (read_json(JOB_FILE) or {}).get("job_dir")
    return Path(job_dir) if job_dir and Path(job_dir).is_dir() else None


def job_dir(name: str | None) -> Path:
    """A job's folder by name; no name means the current job."""
    current = current_job_dir()
    if not name:
        if current is None:
            raise Refused("No job has run yet: name one (see jobs).")
        return current
    if Path(name).name != name or name in (".", ".."):
        raise Refused(f"Not a job name: {name!r}")
    if current is not None and current.name == name:
        return current  # a job with its own output folder
    d = OUTPUT / name
    if not (d / "status.json").is_file() and not (d / "config.yaml").is_file():
        raise Refused(f"No job named {name!r} (see jobs).")
    return d


def webui_running() -> bool:
    return any(a.endswith("webui.py") for line in process_cmdlines() for a in line)


def queue_view() -> dict:
    """MT has no queue of its own (a send's runs wait in the PC's Fleet): always empty, in RT's shape."""
    return {"paused": False, "waiting": [], "recent": []}

# MT: status.json's losses are [step, value] pairs (RT's thin took bare values)
def thin_pairs(pairs: list, limit: int = SERIES_POINTS) -> list[list]:
    """status.json's [step, value] pairs as at most about `limit` points, the last one always among them."""
    rows = [[p[0], round(float(p[1]), 5)] for p in pairs
            if isinstance(p, (list, tuple)) and len(p) == 2 and isinstance(p[1], (int, float))]
    n = len(rows)
    if n <= limit:
        return rows
    stride = -(-n // limit)
    picked = rows[stride - 1::stride]
    if picked[-1:] != rows[-1:]:
        picked.append(rows[-1])
    return picked


# MT: the send's entry id (amendment 1)
def entry_of(d: Path) -> str | None:
    """The send's id for a run started by `start --entry` (remote_entry.json), else None."""
    data = read_json(d / ENTRY_FILE)
    return data.get("entry") if isinstance(data, dict) and isinstance(data.get("entry"), str) else None


# MT: MT's status.json fields (steps, eta_seconds, state, probe_summary), RT's names added; RT's likeness/clock fields removed
def status_brief(status: dict) -> dict:
    """status.json without its series and lists: the numbers to read, the lists' sizes and last entries. Both MT's
    names (steps, eta_seconds, state) and the ones RulZ AI Trainer's Fleet reads (total, eta, stage, done) are given."""
    brief = {k: v for k, v in status.items() if k not in STATUS_SERIES}
    brief["total"], brief["eta"], brief["stage"] = status.get("steps"), status.get("eta_seconds"), status.get("state")
    brief["done"] = status.get("state") == "done"
    brief["elapsed"] = elapsed_of(status)  # the Fleet's cost watch reads it
    saved = status.get("checkpoints") or []
    brief["saved_count"], brief["last_saved"] = len(saved), saved[-1] if saved else None
    brief["samples_count"] = len(status.get("samples") or [])
    summaries = status.get("probe_summary") or []
    brief["probes_count"] = len(summaries)
    if summaries and isinstance(summaries[-1], dict):
        brief["last_probe"] = summaries[-1]  # MT: the last probe set's score summary
    brief["scores_count"] = len(status.get("scores") or [])
    return brief


# MT: status.json has no elapsed: started to updated
def elapsed_of(status: dict) -> float | None:
    started, updated = status.get("started"), status.get("updated")
    if isinstance(started, (int, float)) and isinstance(updated, (int, float)):
        return round(max(0.0, updated - started), 1)
    return None


# MT: no likeness best; entry added
def job_line(d: Path, running: bool, status: dict | None = None) -> dict:
    """One job in a listing. status: its status.json, when the caller has read it (one row, one version of the file)."""
    if status is None:
        status = read_json(d / "status.json", {}) or {}
    line = {"job": d.name, "running": running, "step": status.get("step"), "total": status.get("steps"),
            "steps": status.get("steps"), "done": status.get("state") == "done", "stage": status.get("state"),
            "error": status.get("error"), "avg_loss": status.get("avg_loss"), "elapsed": elapsed_of(status),
            "entry": entry_of(d), "modified": int(d.stat().st_mtime)}
    return {k: v for k, v in line.items() if v is not None}

# ---------------------------------------------------------------- read


def machine_status(state: dict | None = None) -> dict:
    state = busy() if state is None else state
    gpus = []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        for row in out.strip().splitlines():
            name, used, total, util, temp = [c.strip() for c in row.split(",")]
            gpus.append({"name": name, "memory_used_mb": int(used), "memory_total_mb": int(total),
                         "utilization": int(util), "temperature": int(temp)})
    except (OSError, ValueError, subprocess.SubprocessError):
        pass  # no GPU or no driver tool: the list stays empty
    disk = shutil.disk_usage(".")
    active = running_dir(state)
    datasets = Path("datasets")
    names = sorted(p.name for p in datasets.iterdir() if p.is_dir() and not p.name.startswith(".")) \
        if datasets.is_dir() else []  # not .rulz_incoming, where rulz_fleet.py unpacks a dataset before it is whole
    data = {"root": str(Path.cwd()), "webui_running": webui_running(), "gpus": gpus,
            "disk_free_gb": round(disk.free / 1e9, 1), "disk_total_gb": round(disk.total / 1e9, 1),
            "datasets": names,
            "dataset_marks": {n: mark for n in names if (mark := read_text(datasets / n / ".rulz_upload").strip())},
            "job_running": active is not None, "busy": state, "queue": queue_view(), "trainer": install_info(),
            "arriving": arriving(),  # MT: files coming in (the after-run check waits for them; start does not)
            "booted": booted(),
            "now": time.time()}  # the instance's clock, for comparing its file times with the fleet's
    update = update_state()
    if update:
        data["update"] = {k: update.get(k) for k in ("state", "started", "ended", "from", "to", "error", "note")
                          if update.get(k) is not None}
    return data


def trainer_version(text: str) -> str | None:
    found = re.search(r"""^__version__\s*=\s*["']([^"']+)["']""", text or "", re.M)
    return found.group(1) if found else None


def git(*args: str, check: bool = True, timeout: float = 300, cwd=None) -> str:
    """A git command in the checkout (cwd; default the install folder), its output stripped; a failure is a refusal
    (check) or ""."""
    try:
        done = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, stdin=subprocess.DEVNULL, cwd=None if cwd is None else str(cwd))
    except (OSError, subprocess.SubprocessError) as e:
        if check:
            raise Refused(f"git {args[0]}: {e}") from e
        return ""
    if done.returncode != 0:
        if check:
            raise Refused(f"git {args[0]} failed: {(done.stderr or done.stdout).strip()[-400:]}")
        return ""
    return done.stdout.strip()


def git_top() -> Path | None:
    """The git checkout this install is in: its own folder, or (a branch of the whole suite is cloned beside it and
    this folder is a link into it) the clone's root; None when this is no checkout. Nothing is ever initialised."""
    top = git("rev-parse", "--show-toplevel", check=False, timeout=15)
    return Path(top) if top else None


def venv_python() -> Path:
    """The install's own python (provision_music.sh makes it with the image's packages visible)."""
    return Path("venv") / "bin" / "python"

def install_info() -> dict:
    """The RulZ Music Trainer installed here: its version, its commit and branch when the folder is in a git checkout,
    and whether its python environment (venv) and the provisioning mark are there."""
    info = {"version": trainer_version(read_text("rulzmusic/__init__.py"))}
    top = git_top()
    if top is not None:
        info["commit"] = git("rev-parse", "--short=10", "HEAD", check=False, timeout=15, cwd=top)
        head = git("rev-parse", "--abbrev-ref", "HEAD", check=False, timeout=15, cwd=top)
        if info["commit"] and head and head != "HEAD":
            info["branch"] = head
    out = {k: v for k, v in info.items() if v}
    out["venv"] = venv_python().is_file()
    out["provisioned"] = Path(music_identity.PROVISIONED_MARK).is_file()
    return out


def booted() -> float | None:
    """When this container started (its first process). It differs after a reboot, which is how rulz_fleet.py tells
    that one happened without comparing this machine's clock with its own."""
    return embedded_watch().booted()


def update_state() -> dict | None:
    """The last update's record, "interrupted" when it says running but its process is gone."""
    data = read_json(UPDATE_STATE)
    if not isinstance(data, dict):
        return None
    if data.get("state") == "running" and live_process(data.get("pid"), data.get("pid_created")) is None:
        data["state"] = "interrupted"
    return data


def cmd_status(args) -> int:
    state = busy()
    data = machine_status(state)
    current = running_dir(state) or current_job_dir()  # MT: a race's run is in no job record
    if current is not None:
        status = read_json(current / "status.json", {}) or {}
        data["job"] = dict(status_brief(status), job=current.name, run_id=status.get("run_id"), entry=entry_of(current))
    show(data)
    return 0

# MT: removed RT's probe_rows, clock_fields (likeness probes, clocks); score_rows is MT's summary
def loss_points(status: dict) -> list[list]:
    return thin_pairs(status.get("losses") or [])


def score_rows(status: dict, last: int = 0) -> list[dict]:
    """The probe sets' score summaries (status.json's probe_summary), the last `last` of them."""
    rows = [r for r in (status.get("probe_summary") or []) if isinstance(r, dict)]
    return rows[-last:] if last > 0 else rows


# MT: output/* with a status.json (or a remote_entry.json), no race folders
def job_dirs() -> list[Path]:
    """Every job folder (a folder of output/ with a status.json, not a race's), newest first."""
    dirs = [d for d in OUTPUT.iterdir() if d.is_dir() and d.name not in NOT_JOBS and not d.name.startswith(("_", "."))
            and ((d / "status.json").is_file() or (d / ENTRY_FILE).is_file())  # MT: a started run is listed before its status exists
            and not (d / "race.json").exists()] if OUTPUT.is_dir() else []
    return sorted(dirs, key=lambda d: d.stat().st_mtime, reverse=True)


# MT: amendment 3's state mapping
def job_state(status: dict, running: bool) -> str:
    """running, done, error, or ended. running: busy() names the folder. Else MT's own state: done is done, failed is
    error, stopped is ended, and any other (a state still in progress with no live process behind it: killed, the
    machine rebooted) is ended too. Only done counts as a finished run."""
    if running:
        return "running"
    state = (status or {}).get("state")
    if state == "done":
        return "done"
    return "error" if state == "failed" else "ended"


def all_job_dirs() -> list[Path]:
    """Every folder of output/ that can be a job (no limit, with or without a status.json), newest first."""
    dirs = [d for d in OUTPUT.iterdir() if d.is_dir() and not d.name.startswith(("_", ".")) and d.name not in NOT_JOBS
            ] if OUTPUT.is_dir() else []
    return sorted(dirs, key=lambda d: d.stat().st_mtime, reverse=True)


# MT: races (0.9.0): output/<race>/race.json, the folder of a whole race
RACE_LIST_FILES = ("race.json", "status.json")  # a race folder lists these only: its runs are listed as their own jobs


def race_data(d: Path) -> dict | None:
    """The race.json of a race folder, or None when `d` is not one (missing, half-written, no runs list)."""
    data = read_json(d / "race.json")
    return data if isinstance(data, dict) and isinstance(data.get("runs"), list) else None


def race_running(d: Path, data: dict, state: dict) -> bool:
    """Whether busy() names this race: its runner (a race record whose job_dir is the folder) or one of its runs."""
    try:
        mine = d.resolve()
    except OSError:
        return False
    runs = set()
    for run in data.get("runs") or []:
        if not isinstance(run, dict) or not run.get("job_dir"):
            continue
        try:
            runs.add(Path(run["job_dir"]).resolve())
        except (OSError, TypeError):
            continue
    for item in state["what"]:
        if not item.get("job_dir"):
            continue
        try:
            there = Path(item["job_dir"]).resolve()
        except OSError:
            continue
        if (item.get("kind") == "race" and there == mine) or (item.get("kind") == "race-run" and there in runs):
            return True
    return False


def race_state(raw: str | None, running: bool) -> str:
    """The job vocabulary for a race: running while busy() names it, else done / ended (stopped, or never finished) /
    error (the runner failed)."""
    if running:
        return "running"
    return {"done": "done", "failed": "error"}.get(str(raw), "ended")


def race_rows(state: dict | None = None) -> list[dict]:
    """The snapshot's `races`: [{"name", "state", "current", "runs": [{"name", "state"}], "entry"}], newest first."""
    state = busy() if state is None else state
    rows = []
    for d in all_job_dirs():
        data = race_data(d)
        if data is None:
            continue
        runs = [{"name": str(r.get("name")), "state": str(r.get("state") or "")} for r in data["runs"]
                if isinstance(r, dict) and r.get("name")]
        current = next((r["name"] for r in runs if r["state"] == "running"), None)
        rows.append({"name": d.name, "state": race_state(data.get("state"), race_running(d, data, state)),
                     "current": current, "runs": runs, "entry": entry_of(d), "setting": data.get("setting")})
    return rows


# MT: busy() decides which job runs
def cmd_jobs(args) -> int:
    state = busy()
    if getattr(args, "all", False):
        lines = []
        for d in all_job_dirs():
            status = read_json(d / "status.json", {}) or {}
            running = job_dir_busy(d, state)
            lines.append(dict(job_line(d, running, status), run_id=status.get("run_id"), state=job_state(status, running),
                              has_status=(d / "status.json").is_file()))
        show(lines)
        return 0
    show([job_line(d, job_dir_busy(d, state)) for d in job_dirs()])
    return 0


# MT: + busy, entry, run_id; no probes series (score summaries instead), no tests
def cmd_snapshot(args) -> int:
    """Everything rulz_fleet.py reads in one look: the machine, every job with its state, run id and entry, and the
    current job's numbers with its loss series thinned for a small chart."""
    state = busy()
    data = machine_status(state)
    jobs = []
    for d in job_dirs()[:args.jobs]:
        status = read_json(d / "status.json", {}) or {}
        running = job_dir_busy(d, state)
        jobs.append(dict(job_line(d, running, status), run_id=status.get("run_id"), state=job_state(status, running)))
    data["jobs"] = jobs
    data["races"] = race_rows(state)  # MT: whole races (their runs are in jobs too)
    data["tests_running"] = 0  # MT: no LoRA tests; the key stays for the Fleet's reader
    data["watchdog"] = watchdog_block(data["now"])
    data["autostop"] = autostop_block()
    data["boot_timer"] = boot_timer_contact()
    current = running_dir(state) or current_job_dir()  # MT: a race's run is in no job record
    if current is not None:
        status = read_json(current / "status.json", {}) or {}
        data["job"] = dict(status_brief(status), job=current.name, running=job_dir_busy(current, state),
                           run_id=status.get("run_id"), entry=entry_of(current), step_time=None)
        data["series"] = {"losses": loss_points(status), "probes": score_rows(status, SERIES_PROBES)}
    show(data)
    return 0


# MT: run_config.json first (RT read config.yaml with yaml)
def run_config(d: Path) -> dict:
    """The run's settings: run_config.json (what the trainer wrote), else config.yaml when PyYAML is here."""
    data = read_json(d / "run_config.json")
    if isinstance(data, dict):
        return data
    try:
        import yaml

        return yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) or {}
    except (ImportError, OSError, ValueError):
        return {}  # no config kept: the record goes without


def cmd_record(args) -> int:
    """One run for rulz_fleet.py's history: its settings, its numbers, every probe set's summary and the thinned loss."""
    d = job_dir(args.name)
    status = read_json(d / "status.json", {}) or {}
    show({"job": d.name, "run_id": status.get("run_id"), "entry": entry_of(d), "config": run_config(d),
          "status": status_brief(status), "state": job_state(status, job_dir_busy(d)),
          "probes": score_rows(status), "losses": loss_points(status)})
    return 0


def cmd_job(args) -> int:
    d = job_dir(args.name)
    status = read_json(d / "status.json", {}) or {}
    data = status if args.full else status_brief(status)
    show(dict(data, job=d.name, run_id=status.get("run_id"), entry=entry_of(d), folder=str(d),
              files=sorted(p.name for p in d.iterdir() if p.is_file())[:args.files]))
    return 0


# MT: removed cmd_probes (likeness.jsonl) and console.log
def cmd_log(args) -> int:
    path = job_dir(args.name) / "train.log"  # MT: the trainer's stdout and stderr are one log (--console is the same)
    if not path.is_file():
        raise Refused(f"No {path.name} in {path.parent}.")
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if args.grep:
        pattern = re.compile(args.grep)
        lines = [line for line in lines if pattern.search(line)]
    print("\n".join(lines[-args.n:] if args.n > 0 else lines))
    return 0


def cmd_config(args) -> int:
    d = job_dir(args.name)
    if not args.diff and not args.json:
        print((d / "config.yaml").read_text(encoding="utf-8"))
        return 0
    if not args.diff:
        show(run_config(d))
        return 0
    ours, theirs = run_config(d), run_config(job_dir(args.diff))
    show({k: [ours.get(k), theirs.get(k)] for k in sorted(set(ours) | set(theirs)) if ours.get(k) != theirs.get(k)})
    return 0


def cmd_poll(args) -> int:
    """One short look at a job, for wait: where it stands, and whether it ended well."""
    state = busy()
    active = running_dir(state)
    d = active if active is not None and args.name in (None, active.name) else job_dir(args.name)
    status = read_json(d / "status.json", {}) or {}
    show({"job": d.name, "state": job_state(status, job_dir_busy(d, state)), "run_id": status.get("run_id"),
          "entry": entry_of(d), "stage": status.get("state"), "step": status.get("step"), "total": status.get("steps"),
          "loss": status.get("loss"), "avg_loss": status.get("avg_loss"), "eta": status.get("eta_seconds"),
          "error": status.get("error")})
    return 0

def under(d: Path, p: Path) -> bool:
    """Whether p (a real file) lies inside the job folder d, links resolved."""
    try:
        p.resolve().relative_to(d.resolve())
        return True
    except (OSError, ValueError):
        return False


def listing_row(d: Path, p: Path) -> dict | None:
    if not p.is_file() or p.is_symlink() or not under(d, p):
        return None
    st = p.stat()
    return {"path": p.relative_to(d.parent).as_posix(), "size": st.st_size, "mtime": int(st.st_mtime)}


DELTA_FILE = "finetune-delta.safetensors"  # rulzmusic.core.loop.DELTA_FILE (this script runs without the package)


def export_names(d: Path) -> tuple[str, list[str]]:
    """The run's export name (run_config.json's, else "lora") and the paths status.json's exports name (relative to d,
    safe ones only)."""
    name = str((read_json(d / "run_config.json", {}) or {}).get("name") or "lora")
    exports = (read_json(d / "status.json", {}) or {}).get("exports") or {}
    rels = [r for r in exports.values() if isinstance(r, str) and r and not r.startswith(("/", "\\"))
            and ".." not in PurePosixPath(r.replace("\\", "/")).parts and ":" not in r]
    return name, rels


# MT: files kinds are the Fleet's DOWNLOAD_KINDS (logs, samples, exports, checkpoints, delta, tree)
def kind_files(d: Path, kind: str, tag_step: int | None) -> list[Path]:
    """The files of one download kind of a job folder (see DOWNLOAD_KINDS of the Fleet)."""
    def tree(folder: Path) -> list[Path]:
        return sorted(p for p in folder.rglob("*") if p.is_file()) if folder.is_dir() else []

    if kind == "logs":
        return [d / rel for rel in LOG_FILES if (d / rel).is_file()]
    if kind == "samples":
        picked = tree(d / "samples")
        return [p for p in picked if tag_step is None or f"step-{tag_step:06d}" in p.relative_to(d).as_posix()]
    if kind == "exports":
        name, rels = export_names(d)
        picked = [d / f"{name}.safetensors", d / f"{name}_sa3.safetensors", d / f"{name}.NOTICE.txt",
                  d / f"{name}.LICENSE.md", d / f"{name}.workflow.json", *tree(d / f"{name}_peft")]
        for rel in rels:
            if PurePosixPath(rel.replace("\\", "/")).name == DELTA_FILE:
                continue  # the multi-GB delta is status-visible but only the "delta" kind downloads it
            picked += tree(d / rel) if (d / rel).is_dir() else [d / rel]
        return [p for p in picked if p.is_file() and p.name != DELTA_FILE]
    if kind == "delta":  # a full fine-tune's delta file (multi-GB; the LoRAs extracted from it are "exports")
        return [p for p in (d / DELTA_FILE,) if p.is_file()]
    if kind == "checkpoints":
        picked = []
        for folder in sorted((d / "checkpoints").glob("checkpoint-*")):
            if tag_step is None or folder.name == f"checkpoint-{tag_step:06d}":
                picked += tree(folder)
        return picked
    return []


# MT: removed --tests and RT's probes/maps/loras/best kinds
def cmd_files(args) -> int:
    """A job's files to fetch: {"base": folder, "files": [{"path" under base, "size", "mtime"}]}. --what picks logs
    (default), samples, exports, checkpoints, all (those four) or tree (every file of the run); --step keeps that
    step's samples and checkpoint."""
    asked = OUTPUT / args.name if args.name and Path(args.name).name == args.name and args.name not in (".", "..") else None
    d = asked if asked is not None and asked.is_dir() and race_data(asked) is not None else job_dir(args.name)
    if race_data(d) is not None:  # MT: a race folder lists race.json and status.json only (its runs are their own jobs)
        files = [row for row in (listing_row(d, d / name) for name in RACE_LIST_FILES) if row is not None]
        show({"base": str(d.parent.resolve()), "files": files})
        return 0
    what = set(args.what or ["logs"])
    if "tree" in what:  # every file of the run (the check before a destroy)
        if what != {"tree"}:
            raise Refused("--what tree cannot be combined with other kinds")
        show({"base": str(d.parent.resolve()), "files": tree_listing(d)})
        return 0
    kinds = ("logs", "samples", "exports", "checkpoints", "delta") if "all" in what else tuple(k for k in (
        "logs", "samples", "exports", "checkpoints", "delta") if k in what)
    picked: list[Path] = []
    for kind in kinds:
        picked += kind_files(d, kind, args.step)
    files = [row for row in (listing_row(d, p) for p in dict.fromkeys(picked)) if row is not None]
    show({"base": str(d.parent.resolve()), "files": files})
    return 0


# ---------------------------------------------------------------- act


# MT: removed the LoRA tests and their commands, base_config, race_rows, moved_aside and the queue use
def read_sent_config() -> bytes:
    """The run's config as the PC sent it (rulz_remote.py writes it into SENT_CONFIG): the YAML or JSON text."""
    if not SENT_CONFIG:
        raise Refused("start needs the run's config (the PC sends it along).")
    try:
        data = base64.b64decode(SENT_CONFIG)
    except ValueError as e:
        raise Refused(f"The sent config is not readable: {e}") from e
    if len(data) > 1_000_000:
        raise Refused("The sent config is too large.")
    return data


# MT: the trainer's own check runs in venv/bin/python (the agent is standard library only)
def run_check(config: bytes) -> dict:
    """The trainer's own check of a config (python -m rulzmusic.train <file> --check, in the install's venv): its one
    JSON line, {"ok": True, "job", "family", "name", "steps", "dataset", "output_dir", "files", "arch"} or a refusal.
    The file is a temporary one; nothing is created in output/."""
    python = venv_python()
    if not python.is_file():
        raise Refused(f"not installed: {python} is missing here, so the trainer cannot check a run (the install "
                      f"may still be going: {music_identity.REMOTE_DIR}/provision.log).")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "config.yaml"
        path.write_bytes(config)
        try:
            done = subprocess.run([str(python.absolute()), "-m", "rulzmusic.train", str(path), "--check"],
                                  capture_output=True, text=True, encoding="utf-8", errors="replace",
                                  stdin=subprocess.DEVNULL, timeout=CHECK_TIMEOUT, cwd=str(Path.cwd()),
                                  env={**os.environ, "PYTHONUTF8": "1"})
        except (OSError, subprocess.SubprocessError) as e:
            raise Refused(f"The trainer's check did not run: {e}") from e
    answer = None
    for line in reversed((done.stdout or "").strip().splitlines()):
        try:
            answer = json.loads(line)
            break
        except ValueError:
            continue
    if not isinstance(answer, dict):
        raise Refused("The trainer's check gave no answer: " + (done.stderr or done.stdout or "").strip()[-400:])
    if done.returncode != 0 or not answer.get("ok"):
        raise Refused(str(answer.get("error") or "The trainer refused the run."))
    return answer


def job_taken(name: str) -> bool:
    """Whether output/<name> is in use: anything in it, or a file of that name (an empty or missing folder is free)."""
    path = OUTPUT / name
    if path.is_dir():
        try:
            return any(path.iterdir())
        except OSError:
            return True
    return path.exists()


def entry_job(entry: str) -> str | None:
    """The job folder that was started for this entry id, else None."""
    for d in all_job_dirs():
        if entry_of(d) == entry:
            return d.name
    return None


def lock_stale(path: Path) -> bool:
    try:
        pid = int(path.read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        try:
            return time.time() - path.stat().st_mtime > LOCK_GRACE
        except OSError:
            return True
    return not pid_running(pid)


# MT: MT's .webui_job.lock (O_EXCL, holding a pid)
class StartLock:
    """The WebUI's own start lock (.webui_job.lock, created O_EXCL, holding our pid): held while a run is checked for and
    started, so a start here and one from the instance's WebUI cannot both go. A lock whose process is gone is taken over."""

    def __init__(self, path: Path = LOCK_FILE):
        self.path = path

    def __enter__(self):
        for attempt in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if attempt == 0 and lock_stale(self.path):
                    try:
                        self.path.unlink()
                    except FileNotFoundError:
                        pass
                    continue
                raise Refused("A run is being started here right now (the start lock is held): try again in a moment.")
            break
        os.write(fd, str(os.getpid()).encode("ascii"))
        os.close(fd)
        return self

    def __exit__(self, *exc):
        try:
            self.path.unlink()
        except OSError:
            pass
        return False


def trainer_command(job: str) -> list[str]:
    return [str(venv_python().absolute()), "-m", "rulzmusic.train", f"output/{job}/config.yaml", "--job-dir",
            f"output/{job}"]


def spawn_trainer(command: list[str], log_path: Path, env: dict):
    """The trainer, detached (its own session), cwd = the install folder, its output in the run's train.log."""
    flags = {"start_new_session": True} if sys.platform != "win32" else {
        "creationflags": getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    with open(log_path, "wb") as log:
        return subprocess.Popen(command, cwd=str(Path.cwd()), stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, env=env, close_fds=True, **flags)


def busy_message(state: dict) -> str:
    kinds = ", ".join(sorted({str(i.get("kind")) for i in state["what"]})) or "a job"
    return f"{kinds} is running here: wait for it to end or stop it (one job at a time uses the GPU)."


# MT: start --entry writes remote_entry.json, spawns the trainer detached, writes MT's job record; no queue, preset, race rows or overwrite
def cmd_start(args) -> int:  # MT: 0.9.0 --race goes to cmd_start_race, the rest is cmd_start_run (RT's start)
    if getattr(args, "race", False):
        try:
            return cmd_start_race(args)
        except Refused as e:  # MT: a race start answers {"error": sentence} on stdout as well (exit 1, [refused] on stderr)
            show({"error": str(e)})
            raise
    return cmd_start_run(args)


# MT: 0.9.0: the race request ({config, race, runs}) in the sent-config slot (the script itself is stdin over ssh)
def read_race_request() -> dict:
    """`start --race`'s input, JSON: `{"config", "race": {"name", "setting", "values"}, "runs": [names]}`. It comes in
    the sent-config slot (rulz_remote.py writes it there: the script itself is stdin over ssh), else from stdin."""
    text = ""
    if SENT_CONFIG:
        text = read_sent_config().decode("utf-8", "replace")
    else:
        try:
            text = "" if sys.stdin.isatty() else sys.stdin.read()
        except (OSError, ValueError):  # no stdin to read (a harness)
            text = ""
    try:
        data = json.loads(text) if text.strip() else None
    except ValueError as e:
        raise Refused(f"The race request is not readable: {e}") from e
    if not isinstance(data, dict):
        raise Refused("start --race needs the race request (the PC sends it along).")
    race, runs = data.get("race"), data.get("runs")
    if not isinstance(data.get("config"), dict) or not isinstance(race, dict):
        raise Refused("The race request needs a config and a race (name, setting, values).")
    if not isinstance(race.get("name"), str) or not JOB_NAME_RE.match(race["name"]):
        raise Refused(f"Not a race name: {race.get('name')!r}")
    if not isinstance(race.get("setting"), str) or not isinstance(race.get("values"), list):
        raise Refused("The race needs a setting and a list of values.")
    if not isinstance(runs, list) or not runs or not all(isinstance(n, str) and JOB_NAME_RE.match(n) for n in runs):
        raise Refused("The race request must name the reserved run folders (runs).")
    return data


def race_command(race: str) -> list[str]:  # MT: 0.9.0: the race runner, as the WebUI's RaceJob starts it
    return [str(venv_python().absolute()), "-m", "rulzmusic.race", f"output/{race}"]


# MT: 0.9.0: races are made by the install's own rulzmusic.race (--make), request as JSON on its stdin
def make_race_here(request: dict, dry_run: bool = False) -> dict:
    """The race's folders, made by the install's own `python -m rulzmusic.race --make` (the request goes in as JSON on
    stdin: no shell string is built from the config). Its names must equal the reserved ones, else nothing is written.
    The output folder is given as an absolute path, so the runs' folders do not depend on the runner's working
    directory. `dry_run` checks the names and writes nothing. Returns {"race", "runs"}."""
    python = venv_python()
    if not python.is_file():
        raise Refused(f"not installed: {python} is missing here, so the trainer cannot make a race (the install "
                      f"may still be going: {music_identity.REMOTE_DIR}/provision.log).")
    race = request["race"]
    payload = json.dumps({"output_root": str(OUTPUT.absolute()), "name": race["name"], "setting": race["setting"],
                          "values": race["values"], "config": request["config"], "runs": request["runs"],
                          "dry_run": dry_run})
    try:
        done = subprocess.run([str(python.absolute()), "-m", "rulzmusic.race", "--make"], input=payload,
                              capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=CHECK_TIMEOUT, cwd=str(Path.cwd()), env={**os.environ, "PYTHONUTF8": "1"})
    except (OSError, subprocess.SubprocessError) as e:
        raise Refused(f"The race could not be made: {e}") from e
    answer = None
    for line in reversed((done.stdout or "").strip().splitlines()):
        try:
            answer = json.loads(line)
            break
        except ValueError:
            continue
    if not isinstance(answer, dict):
        raise Refused("The race could not be made: " + (done.stderr or done.stdout or "").strip()[-400:])
    if done.returncode != 0 or answer.get("error"):
        raise Refused(str(answer.get("error") or "The trainer refused the race."))
    if answer.get("race") != race["name"] or [str(n) for n in answer.get("runs") or []] != request["runs"]:
        raise Refused("The run names made here are not the reserved ones.")
    return answer


# MT: 0.9.0: a whole race on this instance, started like a single run (entry marker first, then the runner, detached)
def cmd_start_race(args) -> int:
    """Start a whole race from the request the PC sent: the trainer's own check of the base config (--check, as for a
    single run), then the WebUI's start checks. Refused (nothing written) while anything runs here, when the entry was
    started before, or when the run names differ from the reserved ones. Then the race folder gets remote_entry.json
    (before the runner starts), `python -m rulzmusic.race output/<race>` runs detached, and `.webui_race_job.json`
    records it as the WebUI's RaceJob does. Answers {"race", "runs", "pid"}. --dry-run does every check (the trainer's,
    busy, the entry, the names) and starts nothing."""
    for flag, name in ((args.preset, "--preset"), (args.set, "--set"), (args.race_rows, "--race-rows"),
                       (args.overwrite, "--overwrite"), (args.job, "--job")):
        if flag:
            raise Refused(f"{name} is not supported with --race: the request the PC sends is the race.")
    entry = args.entry or ""
    if entry and not ENTRY_RE.match(entry):
        raise Refused(f"Not an entry id: {entry!r}")
    if not entry and not args.dry_run:
        raise Refused("start needs --entry: the send's id for this race.")
    request = read_race_request()
    name, runs = request["race"]["name"], [str(n) for n in request["runs"]]
    request = dict(request, runs=runs, config={k: v for k, v in request["config"].items() if k != "race"})
    facts = run_check(json.dumps(request["config"]).encode("utf-8"))  # the trainer's own checks of the base config
    if args.dry_run:
        if entry and entry_job(entry) is not None:
            raise Refused(f"Entry {entry} already has a run here ({entry_job(entry)!r}): it is not started again.")
        make_race_here(request, dry_run=True)  # refuses on a name that differs or is taken: nothing is written
        state = busy()
        show({"race": name, "runs": runs, "dry_run": True, "arch": facts.get("arch"), "steps": facts.get("steps"),
              "datasets": [facts.get("dataset")], "job_running": state["busy"], "busy": state})
        return 0
    with StartLock():
        state = busy()
        if state["busy"]:
            raise Refused(busy_message(state))
        if entry_job(entry) is not None:
            raise Refused(f"Entry {entry} already has a run here ({entry_job(entry)!r}): it is not started again.")
        made = make_race_here(request)  # refuses on a name that differs: nothing is written then
        race_path = OUTPUT / name
        marker = race_path / ENTRY_FILE
        write_json(marker, {"entry": entry, "started": round(time.time(), 1)})  # before the runner: a lost reply is found by it
        try:
            env = dict(container_env(), PYTHONUNBUFFERED="1", PYTHONUTF8="1", HF_HOME=music_identity.HF_HOME)
            proc = spawn_trainer(race_command(name), race_path / "race.log", env)
        except (OSError, Refused) as e:  # not started after all: leave nothing that would refuse a retry
            for folder in [race_path] + [OUTPUT / n for n in made["runs"]]:
                shutil.rmtree(folder, ignore_errors=True)
            raise Refused(f"Could not start the race: {e}") from e
        created = None
        live = live_process(proc.pid)
        if live is not None:
            try:
                created = live.create_time()
            except Exception:  # noqa: BLE001
                created = None
        write_json(RACE_FILE, {"pid": proc.pid, "job_dir": str(race_path.absolute()), "started": time.time(),
                               "create_time": created})  # the WebUI's own record (jobs.RaceJob): its Monitor shows the race
    deadline = time.time() + START_SETTLE
    while proc.poll() is None and time.time() < deadline:
        time.sleep(0.2)
    code = proc.poll()
    if code not in (None, 0):
        show({"error": f"The race runner ended at once (exit {code}).", "log": tail(race_path / "race.log", 6)})
        return 1
    show({"race": name, "runs": made["runs"], "pid": proc.pid})
    return 0


def cmd_start_run(args) -> int:  # MT: RT's start, renamed: a single run
    """Start a run from the config the PC sent: the trainer's own check (--check), then the checks of the WebUI's start
    (nothing else running, the run folder free), then output/<job>/remote_entry.json and the trainer. --dry-run does
    every check and starts nothing."""
    for flag, name in ((args.preset, "--preset"), (args.set, "--set"), (args.race_rows, "--race-rows"),
                       (args.overwrite, "--overwrite")):
        if flag:
            raise Refused(f"{name} is not supported here: the config the PC sends is the run.")
    config = read_sent_config()
    facts = run_check(config)  # the trainer's own checks; refusals keep their words (Dataset folder not found: ...)
    job = str(facts.get("job") or "")
    if not JOB_NAME_RE.match(job) or (args.job and args.job != job):
        raise Refused(f"The run's folder {facts.get('output_dir')!r} does not match the job name "
                      f"{args.job or job!r}: output_dir must be output/<job>.")
    entry = args.entry or ""
    if entry and not ENTRY_RE.match(entry):
        raise Refused(f"Not an entry id: {entry!r}")
    plan = {"job": job, "arch": facts.get("arch"), "steps": facts.get("steps"), "datasets": [facts.get("dataset")],
            "changed": {}}
    if entry:
        plan["entry"] = entry

    def refuse_taken() -> None:
        if entry and entry_job(entry) is not None:
            raise Refused(f"Entry {entry} already has a run here ({entry_job(entry)!r}): it is not started again.")
        if job_taken(job):
            raise Refused(f"{OUTPUT / job} already exists and holds an earlier run's files: pick a new job name.")

    if args.dry_run:
        refuse_taken()
        state = busy()
        show(dict(plan, dry_run=True, job_running=state["busy"], busy=state, queue=queue_view()))
        return 0
    if not entry:
        raise Refused("start needs --entry: the send's id for this run.")
    with StartLock():
        state = busy()
        if state["busy"]:
            raise Refused(busy_message(state))
        refuse_taken()
        job_path = OUTPUT / job
        job_path.mkdir(parents=True, exist_ok=True)
        marker = job_path / ENTRY_FILE
        write_json(marker, {"entry": entry, "started": round(time.time(), 1)})  # before the trainer: a lost reply is found by it
        try:
            (job_path / "config.yaml").write_bytes(config.replace(b"\r\n", b"\n"))
            env = dict(container_env(), PYTHONUNBUFFERED="1", PYTHONUTF8="1", HF_HOME=music_identity.HF_HOME)
            proc = spawn_trainer(trainer_command(job), job_path / "train.log", env)
        except (OSError, Refused) as e:  # not started after all: nothing is left that would refuse a retry
            for name in (ENTRY_FILE, "config.yaml", "train.log"):
                try:
                    (job_path / name).unlink()
                except OSError:
                    pass
            try:
                job_path.rmdir()
            except OSError:
                pass
            raise Refused(f"Could not start the trainer: {e}") from e
        created = None
        live = live_process(proc.pid)
        if live is not None:
            try:
                created = live.create_time()
            except Exception:  # noqa: BLE001
                created = None
        write_json(JOB_FILE, {"pid": proc.pid, "job_dir": str(job_path.absolute()), "started": time.time(),
                              "create_time": created})  # the WebUI's own record: its Monitor shows the run
    deadline = time.time() + START_SETTLE
    while proc.poll() is None and time.time() < deadline:
        time.sleep(0.2)
    code = proc.poll()
    if code not in (None, 0):
        show(dict(plan, state="failed", message=f"The trainer ended at once (exit {code}).",
                  log=tail(job_path / "train.log", 6)))
        return 1
    show(dict(plan, state="running", pid=proc.pid, id=entry))
    return 0


def kill_tree(proc) -> None:
    """Kill a job and the processes it started, children first (as the WebUI's Kill): the probe process holds a second
    model on the GPU and would go on rendering after a kill of the trainer alone."""
    try:
        children = proc.children(recursive=True)  # before the kill: then they have no parent
    except Exception:  # noqa: BLE001  (gone already, access denied)
        children = []
    for child in children:
        try:
            child.kill()
        except Exception:  # noqa: BLE001  (ended on its own)
            pass
    proc.kill()


# MT: no queue to pause
def cmd_stop_race(args) -> int:
    """MT: `stop --race NAME` writes output/NAME/STOP (the runner ends the current run cleanly and cancels the rest).
    Refused for a name that is not a plain folder name, a folder that is not a race, and a race that is not running."""
    name = args.race
    if not JOB_NAME_RE.match(name) or Path(name).name != name or name in (".", "..", "_history", "_crops"):
        raise Refused(f"Not a race name: {name!r}")
    d = OUTPUT / name
    data = race_data(d) if d.is_dir() and not d.is_symlink() else None
    if data is None:
        raise Refused(f"{name!r} is not a race here (no race.json): nothing was stopped.")
    if not race_running(d, data, busy()):
        raise Refused(f"The race {name!r} is not running: nothing was stopped.")
    (d / "STOP").touch()
    show({"stopped": name})
    return 0


# MT: no queue to pause
def cmd_stop(args) -> int:
    if getattr(args, "race", ""):
        return cmd_stop_race(args)
    data = read_json(JOB_FILE) or {}  # one read: the process and the folder of the same job
    proc = live_process(data.get("pid"), data.get("create_time")) if data.get("pid") is not None else None
    current = Path(data["job_dir"]) if data.get("job_dir") and Path(data["job_dir"]).is_dir() else None
    if proc is None or current is None:
        raise Refused("No job running.")
    if args.job and current.name != args.job:  # the run meant has ended: touch nothing
        raise Refused(f"{args.job!r} is not the running job ({current.name!r} is): nothing was stopped.")
    if not args.kill:
        (current / "STOP").touch()
        show({"job": current.name, "state": "stopping",
              "note": "The trainer saves a checkpoint and exports after the current step, then ends."})
        return 0
    kill_tree(proc)
    show({"job": current.name, "state": "killed", "note": "No final save.", "queue": queue_view()})
    return 0


# MT: removed RT's queue (hold_queue, queue()); always empty
def cmd_queue(args) -> int:
    """MT has no queue: always the empty one. Nothing waits here to be paused, resumed or removed."""
    if args.action == "remove":
        raise Refused(f"No waiting run with id {args.id!r}.")
    show(queue_view())
    return 0

# ---------------------------------------------------------------- the install itself: update, the WebUI's address


class UpdateFailed(Exception):
    pass


def container_env(env_file: Path | None = None, first_process: Path | None = None, own=None) -> dict[str, str]:
    """The container's variables. An ssh session inherits none of what docker started the container with, so they
    come from /etc/environment (where vast.ai's images write them), then the first process's environment, and this
    process's own on top."""
    values: dict[str, str] = {}
    for line in read_text(env_file or ENV_FILE).splitlines():
        name, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and name and not name.startswith("#"):
            values[name.strip()] = value.strip().strip("'\"")
    try:
        raw = (first_process or FIRST_PROCESS_ENV).read_bytes()
    except OSError:  # not Linux, or not allowed
        raw = b""
    for item in raw.split(b"\0"):
        name, sep, value = item.decode("utf-8", "replace").partition("=")
        if sep and name:
            values[name] = value
    values.update(os.environ if own is None else own)
    return values


def public_url(url: str) -> str:
    """A git remote without the user name or token some clones carry in it."""
    return re.sub(r"^([a-z][a-z0-9+.-]*://)[^/@]+@", r"\1", url or "", flags=re.I)


# MT: git in the checkout (git_top), RULZMUSIC_* names, never git init; removed hold_queue
def update_source(branch: str = "") -> tuple[str, str, bool]:
    """Where the newest RulZ Music Trainer comes from, and whether this folder is in a checkout (its HEAD names a
    commit): the checkout's own origin and branch, else the template's (RULZMUSIC_REPO, RULZMUSIC_BRANCH) or the
    identity's own."""
    env = container_env()
    info = install_info()
    top = git_top()
    checkout = bool(info.get("commit"))
    origin = git("remote", "get-url", "origin", check=False, timeout=15, cwd=top) if top is not None else ""
    wanted = music_identity.install_source()
    url = origin or env.get("RULZMUSIC_REPO") or wanted["repo"]
    return url, branch or info.get("branch") or env.get("RULZMUSIC_BRANCH") or wanted["branch"], checkout


def update_plan(branch: str = "") -> dict:
    """Fetch the newest RulZ Music Trainer and say what an update to it would change. The checkout is the install's own
    folder, or the clone this folder is a link into (a branch of the whole suite: the app sits in a sub-folder of it).
    A folder that is in no checkout is refused: nothing is initialised here."""
    top = git_top()
    if top is None:
        raise Refused("This install is in no git checkout, so there is nothing to update (install it again with "
                      f"{music_identity.PROVISION_SCRIPT}).")
    prefix = git("rev-parse", "--show-prefix", check=False, timeout=15)  # "" or "apps/rulz-music-trainer/"
    url, branch, checkout = update_source(branch)
    git("fetch", "--quiet", "--no-tags", "origin", f"+refs/heads/{branch}:refs/remotes/origin/{branch}", cwd=top)
    target = f"origin/{branch}"
    current = install_info()
    latest = {"version": trainer_version(git("show", f"{target}:{prefix}rulzmusic/__init__.py", check=False, cwd=top)),
              "commit": git("rev-parse", "--short=10", target, cwd=top)}
    plan = {"checkout": checkout, "repo": public_url(url), "branch": branch, "current": current,
            "latest": {k: v for k, v in latest.items() if v}, "behind": None, "ahead": None, "up_to_date": False,
            "changed": [], "changed_count": 0, "installs": True}
    if checkout:
        ahead, behind = (int(n) for n in git("rev-list", "--left-right", "--count", f"HEAD...{target}", cwd=top).split())
        changed = [n for n in git("diff", "--name-only", "-z", "HEAD", cwd=top).split("\0") if n.strip()]
        # files here that git does not track (an ignored one, a file put there by hand) but the newest release
        # brings: the update writes over them
        tracked = set(git("ls-files", "-z", cwd=top).split("\0"))
        changed += [n for n in git("ls-tree", "-r", "--name-only", "-z", target, cwd=top).split("\0")
                    if n and n not in tracked and (top / n).exists()]
        files = [prefix + f for f in INSTALL_FILES]
        plan.update(ahead=ahead, behind=behind, changed=changed[:40], changed_count=len(changed),
                    up_to_date=git("rev-parse", "HEAD", cwd=top) == git("rev-parse", target, cwd=top),
                    installs=bool(git("diff", "--name-only", "HEAD", target, "--", *files, cwd=top)),
                    toplevel=str(top), prefix=prefix)
    state = busy()
    active = running_dir(state)
    plan.update(job_running=state["busy"], job=active.name if active is not None else None, busy=state)
    return plan


def copy_service_files(log) -> bool:
    """The WebUI's supervisor files where provision_music.sh put them, when the update changed them. True when it did."""
    changed = False
    for source, target, mode in SUPERVISOR_FILES:
        source, target = Path(source), Path(target)
        if not source.is_file() or not target.parent.is_dir():
            continue
        if target.is_file() and target.read_bytes() == source.read_bytes():
            continue
        shutil.copyfile(source, target)
        os.chmod(target, mode)
        log.write(f"== service: {source} -> {target}\n")
        changed = True
    return changed

def hold_lock(path: Path):
    """An open file holding an OS lock on path, or None when another process holds it. Files Python opens are not
    inherited by the commands an update runs, so the lock ends with this process."""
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


def supervisorctl() -> list[str] | None:
    """The command that restarts the WebUI's service (vast.ai's images run it under supervisor), or None."""
    found = shutil.which("supervisorctl") or next(
        (p for p in ("/usr/local/bin/supervisorctl", "/usr/bin/supervisorctl", "/venv/main/bin/supervisorctl")
         if os.access(p, os.X_OK)), None)  # vast.ai's images pip-install it into /usr/local/bin
    return [found] if found else None


def tail(path: Path, lines: int = 12) -> str:
    return "\n".join(read_text(path).strip().splitlines()[-lines:])


# MT: pip into the venv without torch lines (RT ran install.sh)
def requirements_without_torch(source: Path = Path("requirements.txt")) -> list[str]:
    """requirements.txt without its torch lines (the image's torch is kept), as the lines pip reads."""
    return [line for line in read_text(source).splitlines() if not line.strip().lower().startswith("torch")]


def run_update(plan: dict, reinstall: bool = False) -> int:
    """Put the newest code in place, install the requirements when they changed, renew the supervisor files, and
    restart the WebUI on the new code. A dropped ssh connection does not stop it half way: it goes on, and its
    record (output/_update.json, the log next to it) says how it ended."""
    for name in ("SIGHUP", "SIGPIPE"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_IGN)
    top = Path(plan.get("toplevel") or Path.cwd())
    me = live_process(os.getpid())
    record = {"state": "running", "pid": os.getpid(), "pid_created": me.create_time() if me else None,
              "started": round(time.time(), 1), "branch": plan["branch"], "from": plan["current"],
              "to": plan["latest"], "steps": []}
    write_json(UPDATE_STATE, record)
    restarted, note = False, ""
    with open(UPDATE_LOG, "w", encoding="utf-8") as log:
        def step(name: str, cmd: list[str], fatal: bool = True, cwd=None) -> bool:
            log.write(f"== {name}: {' '.join(cmd)}\n")
            log.flush()
            done = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  cwd=None if cwd is None else str(cwd))
            log.flush()
            record["steps"].append(name)
            if done.returncode != 0 and fatal:
                raise UpdateFailed(f"{name} failed (exit {done.returncode}):\n{tail(UPDATE_LOG)}")
            return done.returncode == 0

        try:
            step("code", ["git", "checkout", "--quiet", "--force", "-B", plan["branch"], f"origin/{plan['branch']}"],
                 cwd=top)
            if plan.get("installs") or reinstall:
                python = venv_python()
                if not python.is_file():
                    raise UpdateFailed(f"{python} is missing: the install is not finished; run "
                                       f"{music_identity.PROVISION_SCRIPT} again.")
                wanted = OUTPUT / "_update_requirements.txt"
                wanted.write_text("\n".join(requirements_without_torch()) + "\n", encoding="utf-8", newline="\n")
                step("requirements", [str(python.absolute()), "-m", "pip", "install", "-q", "-r", str(wanted)])
            service = copy_service_files(log)
            ctl = supervisorctl()
            if ctl is None:
                note = "No supervisorctl here: restart the WebUI yourself to run the new code."
            else:
                if service:
                    step("service", [*ctl, "update"], fatal=False)
                restarted = step("restart", [*ctl, "restart", WEBUI_SERVICE], fatal=False)
                if not restarted:
                    note = f"The code is new, but the WebUI did not restart:\n{tail(UPDATE_LOG, 4)}"
        except (UpdateFailed, OSError, subprocess.SubprocessError) as e:
            record.update(state="failed", ended=round(time.time(), 1), error=str(e)[-800:])
            write_json(UPDATE_STATE, record)
            show(record)
            return 1
    record.update(state="done", ended=round(time.time(), 1), to=install_info(), restarted=restarted,
                  installed="requirements" in record["steps"], note=note or None)
    write_json(UPDATE_STATE, record)
    show(record)
    return 0


def cmd_update(args) -> int:
    """Bring this install to the newest RulZ Music Trainer (the branch it was cloned from) and restart the WebUI on
    it. --check only says what would change. Refuses while a job goes (--force), and when files were changed here
    (--discard replaces them with the newest release's)."""
    last = update_state()
    lock = hold_lock(UPDATE_LOCK)  # kept until this returns; the OS lets go when the process ends
    if lock is None or (last and last.get("state") == "running"):
        going = last and last.get("state") == "running"
        since = f", started {max(0, round((time.time() - (last.get('started') or time.time())) / 60))} min ago" \
            if going else ""  # minutes, not a clock time: this machine's time zone is not the reader's
        raise Refused(f"An update (or its check) is already going here{since}: see {UPDATE_LOG}.")
    plan = update_plan(args.branch)
    # an update that failed or died after the code moved on: the code compares as current, the rest is redone
    plan["unfinished"] = bool(last) and last.get("state") in ("failed", "interrupted")
    if plan["unfinished"]:
        plan["installs"] = True
    if args.check:
        show(plan)
        return 0
    if plan["job_running"] and not args.force:
        raise Refused(f"{plan['job'] or 'a job'} is running: an update changes the code under it. Wait for it to end, "
                      "stop it, or --force.")
    if plan["changed_count"] and not args.discard:
        names = ", ".join(plan["changed"][:5]) + (", ..." if plan["changed_count"] > 5 else "")
        raise Refused(f"{plan['changed_count']} file(s) changed here since the last update ({names}), by "
                      "rulz_remote.py sync perhaps: --discard replaces them with the newest release's.")
    if plan["up_to_date"] and not plan["changed_count"] and not args.reinstall and not plan["unfinished"]:
        show(dict(plan, state="current", note=f"Already the newest {music_identity.APP} "
                                              f"({plan['current'].get('version') or plan['current'].get('commit')})."))
        return 0
    return run_update(plan, args.reinstall)


def portal_entry(text: str, config: str = "") -> tuple[int, str]:
    """The Instance Portal's port and path for RulZ Music Trainer: /etc/portal.yaml, else PORTAL_CONFIG
    (host:external:internal:path:name entries split by |), else the template's port (music_identity.PORT)."""
    try:
        import yaml

        apps = (yaml.safe_load(text or "") or {}).get("applications") or {}
    except Exception:  # noqa: BLE001  (no yaml, or not the file expected: the other sources)
        apps = {}
    for key, app in apps.items() if isinstance(apps, dict) else ():
        if isinstance(app, dict) and music_identity.PORTAL_NAME.lower() in f"{key} {app.get('name') or ''}".lower():  # MT: name
            try:
                return int(app.get("external_port")), str(app.get("open_path") or "/")
            except (TypeError, ValueError):
                break
    for entry in (config or "").split("|"):
        parts = entry.split(":")
        if len(parts) >= 5 and music_identity.PORTAL_NAME.lower() in parts[4].lower() and parts[1].isdigit():  # MT: name
            return int(parts[1]), parts[3] or "/"
    return PORTAL_PORT, "/"


def portal_scheme(port: int, env: dict) -> str:
    """http or https: whether the portal's port answers a TLS handshake, else what ENABLE_HTTPS says."""
    import socket
    import ssl

    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=3) as sock:
            with context.wrap_socket(sock, server_hostname="localhost"):
                return "https"
    except ssl.SSLError:
        return "http"
    except OSError:
        pass
    return "https" if str(env.get("ENABLE_HTTPS", "")).strip().lower() in ("1", "true", "yes") else "http"


def cmd_webui(args) -> int:
    """How this instance's WebUI is reached from outside: the Instance Portal's port for it, the port vast.ai maps
    that to and the public address (when the container knows them), http or https, and the portal's token, which
    signs a browser in when a link carries it as ?token=."""
    env = container_env()
    port, path = portal_entry(read_text(PORTAL_FILE), env.get("PORTAL_CONFIG", ""))
    host_port = env.get(f"VAST_TCP_PORT_{port}", "")
    show({"port": port, "path": path, "scheme": portal_scheme(port, env), "ip": env.get("PUBLIC_IPADDR") or None,
          "host_port": int(host_port) if host_port.isdigit() else None, "token": env.get("OPEN_BUTTON_TOKEN") or None,
          "webui_running": webui_running()})
    return 0


# ---------------------------------------------------------------- files sent from the PC: models/sent

SENT_DIR = Path("models") / "sent"
SENT_RECORDS = SENT_DIR / ".ok"  # one small record per finished file or folder (path, size, sha256)
FETCH_DIR = OUTPUT / "_fetch"  # file-fetch's state files
WATCH_DIR = OUTPUT / "_watchdog"
WATCH_FILE = WATCH_DIR / "watch.py"
WATCH_STATE = WATCH_DIR / "state.json"
WATCH_ALIVE = WATCH_DIR / "alive"  # touched by the PC's manager at each look (amendment 1)
AUTOSTOP_FILE = OUTPUT / "_autostop.json"  # machine.AutoStop's record
WATCH_PROGRAM_NAME = music_identity.WATCH_SERVICE  # MT: the watchdog's supervisor program
WATCH_CONF = Path("/etc/supervisor/conf.d") / f"{WATCH_PROGRAM_NAME}.conf"  # MT: name from the identity
WATCH_START_WAIT = 6.0  # seconds arm waits to see the program write its pid
# the boot timer of the machine's own start command (rulz_boot.py). MT: typed here, not read from music_identity: this
# program is piped to the instance and gets the install's own music_identity, which may be older than these names (a
# test holds them equal to it)
BOOT_DIR = Path("/root/.rulz-music-boot")
BOOT_MARK = ".rulz-music-boot"
RT_BOOT_DIR = Path("/root/.rulz-boot")  # MT: RulZ AI Trainer's own timer, on an instance that app rented
PROC = Path("/proc")
VAST_API = "https://console.vast.ai/api/v0"
HASH_BLOCK = 8 * 1024 * 1024


def sent_parts(rel) -> tuple[str, ...]:
    """The parts of a posix path below models/sent/<12 hex digits>/, or a refusal. Names come from digests and a cleaned
    basename on the PC; nothing here may leave models/sent."""
    if not isinstance(rel, str) or not rel or any(c in rel for c in "\\\0\n\r"):
        raise Refused(f"Not a path below models/sent: {rel!r}")
    parts = PurePosixPath(rel).parts
    if ("/".join(parts) != rel or len(parts) < 4 or parts[:2] != ("models", "sent")
            or not re.fullmatch(r"[0-9a-f]{12}", parts[2]) or any(p in (".", "..", "") for p in parts)):
        raise Refused(f"Not a path below models/sent: {rel!r}")
    return parts


def sent_path(rel: str) -> Path:
    sent_parts(rel)
    full = Path(rel)
    if not full.resolve().is_relative_to(SENT_DIR.resolve()):  # a link that leads out
        raise Refused(f"Not a path below models/sent: {rel!r}")
    return full


def inner_parts(rel) -> tuple[str, ...]:
    """A path inside a sent folder (from the manifest): relative, no '..', no odd characters."""
    if not isinstance(rel, str) or not rel or any(c in rel for c in "\\\0\n\r"):
        raise Refused(f"Not a path inside the folder: {rel!r}")
    parts = PurePosixPath(rel).parts
    if "/".join(parts) != rel or rel.startswith("/") or any(p in (".", "..", "") for p in parts):
        raise Refused(f"Not a path inside the folder: {rel!r}")
    return parts


def sent_record_path(rel: str) -> Path:
    return SENT_RECORDS / (hashlib.sha1(rel.encode("utf-8")).hexdigest()[:24] + ".json")


def sent_record(rel: str) -> dict | None:
    data = read_json(sent_record_path(rel))
    return data if isinstance(data, dict) and data.get("path") == rel else None


def write_sent_record(rel: str, size: int, sha256: str = "", tree: bool = False) -> None:
    write_json(sent_record_path(rel), {"path": rel, "size": size, "sha256": sha256, "tree": tree,
                                       "at": round(time.time())})


def sent_complete(rel: str, size: int | None = None, tree: bool = False) -> bool:
    """Whole and recorded: the final name is there, with a record that agrees."""
    rec, path = sent_record(rel), Path(rel)
    if not rec or bool(rec.get("tree")) != tree:
        return False
    if tree:
        return path.is_dir()
    return path.is_file() and path.stat().st_size == rec.get("size") and (size is None or size == rec.get("size"))


def sha256_file(path, block: int = HASH_BLOCK) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            data = f.read(block)
            if not data:
                return h.hexdigest()
            h.update(data)


def manifest() -> list[list]:
    """The files of a folder being sent, [[path inside it, size, sha256 or ""]], from the sent config."""
    try:
        data = json.loads(base64.b64decode(SENT_CONFIG).decode("utf-8")) if SENT_CONFIG else None
        rows = [[str(r[0]), int(r[1]), str(r[2]) if len(r) > 2 and r[2] else ""] for r in data["files"]]
    except (ValueError, KeyError, TypeError, IndexError, UnicodeError) as e:
        raise Refused(f"The folder's file list is missing or unreadable: {type(e).__name__}") from e
    for row in rows:
        inner_parts(row[0])
    return rows


def cmd_file_state(args) -> int:
    """How much of a file is on this machine: {"path", "done", "have", "size"}. have = bytes of <path>.part (cut back
    to nothing when it is longer than --size). --tree: a folder, its file list in the sent config; done says whether it
    was finished and recorded, missing lists the files absent or of another size."""
    rel = args.path
    path = sent_path(rel)
    if args.tree:
        missing = []
        for name, size, _ in manifest():
            f = path.joinpath(*inner_parts(name))
            if not f.is_file() or f.stat().st_size != size:
                missing.append(name)
        show({"path": rel, "done": sent_complete(rel, tree=True) and not missing, "missing": missing})
        return 0
    if sent_complete(rel, args.size):
        size = path.stat().st_size
        show({"path": rel, "done": True, "have": size, "size": size})
        return 0
    part = Path(rel + ".part")
    have = part.stat().st_size if part.is_file() else 0
    if args.size is not None and have > args.size:  # not a part of this file: start again
        part.unlink()
        have = 0
    show({"path": rel, "done": False, "have": have, "size": None})
    return 0


def cmd_file_done(args) -> int:
    """Close a file: check <path>.part has --size bytes and --sha256, rename it to <path>, record it. --tree: a folder;
    every file of its list (sent config) is checked (size, and sha256 where given and not recorded by its own file-done),
    the stage folder is removed, the folder is recorded. A wrong checksum removes the part (answer state "mismatch",
    exit 1); a part of the wrong length is refused and kept."""
    rel = args.path
    path = sent_path(rel)
    if args.tree:
        path.mkdir(parents=True, exist_ok=True)
        rows, total = manifest(), 0
        for name, size, sha in rows:
            f = path.joinpath(*inner_parts(name))
            if not f.is_file() or f.stat().st_size != size:
                raise Refused(f"{name} is missing or of another size: send the folder again.")
            record = sent_record(f"{rel}/{name}")
            if sha and not (record and record.get("sha256") == sha and record.get("size") == size):
                if sha256_file(f) != sha.lower():
                    f.unlink()  # as a single file's part: file-state then lists it as missing and it is sent again
                    sent_record_path(f"{rel}/{name}").unlink(missing_ok=True)
                    show({"path": rel, "state": "mismatch", "file": name})
                    return 1
            total += size
        for folder, dirs, _ in os.walk(path):  # the stage folders of staged sends, at any depth
            for name in [d for d in dirs if d == ".rulz_incoming"]:
                shutil.rmtree(Path(folder) / name, ignore_errors=True)
                dirs.remove(name)
        write_sent_record(rel, total, args.sha256 or "", tree=True)
        show({"path": rel, "state": "done", "size": total, "files": len(rows)})
        return 0
    if args.size is None or not args.sha256 or not re.fullmatch(r"[0-9a-fA-F]{64}", args.sha256):
        raise Refused("file-done needs --size and a 64 digit --sha256.")
    sha = args.sha256.lower()
    part = Path(rel + ".part")
    if sent_complete(rel, args.size) and (sent_record(rel) or {}).get("sha256") == sha:
        show({"path": rel, "state": "done", "size": args.size})
        return 0
    if path.is_file() and not part.exists():  # renamed by an earlier call whose answer was lost
        if path.stat().st_size == args.size and sha256_file(path) == sha:
            write_sent_record(rel, args.size, sha)
            show({"path": rel, "state": "done", "size": args.size})
            return 0
        path.unlink()
        show({"path": rel, "state": "mismatch"})
        return 1
    if not part.is_file():
        raise Refused(f"Nothing of {rel} has arrived.")
    have = part.stat().st_size
    if have != args.size:
        raise Refused(f"{have} of {args.size} bytes of {rel} are here.")
    if sha256_file(part) != sha:
        part.unlink()
        show({"path": rel, "state": "mismatch"})
        return 1
    os.replace(part, path)
    write_sent_record(rel, args.size, sha)
    show({"path": rel, "state": "done", "size": args.size})
    return 0


# ---------------------------------------------------------------- file-fetch: a signed address downloaded here

FETCH_PROGRAM = r'''#!/usr/bin/env python3
"""Downloads one file from a signed address, detached from the agent that started it (rulz_agent.py file-fetch).
The job (address, size, sha256, destination, state file) arrives as one JSON line on stdin: the address is never on a
command line or on disk. 16 connections fetch 16 MB ranges into a preallocated .fpart; a sidecar .fmap says which
ranges are whole, so a restart goes on. Every hop of a redirect must be an allowed host. A 401 or 403 ends it with the
state "expired": the PC asks for a fresh address and starts it again."""
import hashlib
import json
import os
import re
import signal
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

CHUNK = 16 * 1024 * 1024
CONNECTIONS = 16
TRIES = 6
ALLOW_LOOPBACK = False  # tests only
SLEEP = time.sleep
LOOPBACK = ("127.0.0.1", "localhost", "[::1]", "::1")


class Expired(Exception):
    pass


class Failed(Exception):
    pass


def host_allowed(url):
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    if ALLOW_LOOPBACK and host in LOOPBACK and parts.scheme in ("http", "https"):
        return True
    if parts.scheme != "https":
        return False
    return host == "huggingface.co" or host.endswith(".huggingface.co") or host.endswith(".hf.co")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


OPENER = urllib.request.build_opener(NoRedirect)


def scrub(text):
    return re.sub(r"https?://\S+", "<address>", str(text))[:300]


def open_url(url, headers=None, timeout=60):
    """GET with redirects followed by hand, each hop host-checked. Returns (response, final address)."""
    for _ in range(8):
        if not host_allowed(url):
            raise Failed("The address leads to a host that is not allowed.")
        try:
            return OPENER.open(urllib.request.Request(url, headers=headers or {}), timeout=timeout), url
        except urllib.error.HTTPError as e:
            where = e.headers.get("Location") if e.headers else None
            code = e.code
            e.close()
            if code in (301, 302, 303, 307, 308) and where:
                url = urllib.parse.urljoin(url, where)
                continue
            if code in (401, 403):
                raise Expired("The address has expired.")
            raise Failed("HTTP error %s" % code)
    raise Failed("Too many redirects.")


class Progress:
    def __init__(self, job, size):
        self.job, self.size, self.done = job, size, 0
        self.lock, self.last, self.started = threading.Lock(), 0.0, time.time()
        self.writing = threading.Lock()  # one writer of the state file at a time

    def add(self, n):
        with self.lock:
            self.done += n

    def write(self, state="running", error=None, force=False):
        with self.writing:
            now = time.time()
            if not force and now - self.last < 1.0:
                return
            self.last = now
            data = {"dest": self.job["dest"], "state": state, "done": min(self.done, self.size), "size": self.size,
                    "pid": os.getpid(), "updated": now, "error": error,
                    "speed": round(self.done / max(1.0, now - self.started))}
            try:
                data["created"] = __import__("psutil").Process().create_time()
            except Exception:
                data["created"] = None
            tmp = self.job["state"] + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp, self.job["state"])


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            data = f.read(8 * 1024 * 1024)
            if not data:
                return h.hexdigest()
            h.update(data)


def load_map(mapf, size, count):
    head = ("RULZ1 %d %d\n" % (size, CHUNK)).encode("ascii")
    try:
        with open(mapf, "rb") as f:
            raw = f.read()
        if raw.startswith(head) and len(raw) == len(head) + count:
            return head, bytearray(raw[len(head):])
    except OSError:
        pass
    return head, bytearray(b"0" * count)


def ranged(job, url, part, mapf, size, progress):
    count = max(1, ceil_div(size, CHUNK))
    head, marks = load_map(mapf, size, count)
    if not os.path.isfile(part) or os.path.getsize(part) != size:
        marks = bytearray(b"0" * count)
        with open(part, "wb") as f:
            f.truncate(size)
    with open(mapf, "wb") as f:
        f.write(head + bytes(marks))
    todo = [i for i in range(count) if marks[i:i + 1] != b"1"]
    progress.add(sum(min(size, (i + 1) * CHUNK) - i * CHUNK for i in range(count) if marks[i:i + 1] == b"1"))
    fd = os.open(part, os.O_RDWR | getattr(os, "O_BINARY", 0))
    mfd = os.open(mapf, os.O_RDWR | getattr(os, "O_BINARY", 0))
    lock, stop, errors = threading.Lock(), threading.Event(), []

    def write_at(offset, data):
        if hasattr(os, "pwrite"):
            os.pwrite(fd, data, offset)
        else:
            with lock:
                os.lseek(fd, offset, os.SEEK_SET)
                os.write(fd, data)

    def worker():
        while not stop.is_set():
            with lock:
                if not todo:
                    return
                i = todo.pop(0)
            a, b = i * CHUNK, min(size, (i + 1) * CHUNK) - 1
            for attempt in range(TRIES):
                got = 0
                try:
                    resp, _ = open_url(url, {"Range": "bytes=%d-%d" % (a, b)})
                    with resp:
                        if getattr(resp, "status", 200) != 206:
                            raise Failed("The server ignored the range.")
                        got_range = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", resp.headers.get("Content-Range") or "")
                        if not got_range or tuple(int(x) for x in got_range.groups()) != (a, b, size):
                            raise Failed("The server answered another range than asked.")
                        while not stop.is_set():
                            data = resp.read(1024 * 1024)
                            if not data:
                                break
                            write_at(a + got, data)
                            got += len(data)
                            progress.add(len(data))
                            progress.write()
                    if stop.is_set():
                        return
                    if got != b - a + 1:
                        raise Failed("Short range.")
                    with lock:
                        os.lseek(mfd, len(head) + i, os.SEEK_SET)
                        os.write(mfd, b"1")
                    break
                except Expired as e:
                    errors.append(e)
                    stop.set()
                    return
                except Exception as e:
                    progress.add(-got)
                    if attempt == TRIES - 1:
                        errors.append(e)
                        stop.set()
                        return
                    SLEEP(min(30, 2 ** attempt))

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(min(CONNECTIONS, max(1, len(todo))))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    os.close(fd)
    os.close(mfd)
    if errors:
        raise errors[0]


def ceil_div(a, b):
    return -(-a // b)


def single(url, part, size, progress):
    resp, _ = open_url(url)
    with resp, open(part, "wb") as f:
        while True:
            data = resp.read(1024 * 1024)
            if not data:
                break
            f.write(data)
            progress.add(len(data))
            progress.write()


def run(job):
    """Download job["dest"]; returns the final state name. The state file says how it went."""
    size, dest = int(job["size"]), job["dest"]
    part, mapf = dest + ".fpart", dest + ".fmap"
    progress = Progress(job, size)
    try:
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        progress.write("running", force=True)
        url = job["url"]
        if size == 0:
            open(part, "wb").close()
        else:
            resp, final = open_url(url, {"Range": "bytes=0-0"})
            with resp:
                status = getattr(resp, "status", 200)
                total = (resp.headers.get("Content-Range") or "").rpartition("/")[2]
                length = resp.headers.get("Content-Length")
            if status == 206 and total.isdigit():
                if int(total) != size:
                    raise Failed("The file there is %s bytes, not %d." % (total, size))
                ranged(job, final, part, mapf, size, progress)
            else:
                if length and length.isdigit() and int(length) != size:
                    raise Failed("The file there is %s bytes, not %d." % (length, size))
                single(final, part, size, progress)  # the server ignores ranges: one stream, from the start
        if os.path.getsize(part) != size:
            raise Failed("The download is %d bytes, not %d." % (os.path.getsize(part), size))
        progress.write("running", force=True)
        if sha256_file(part) != job["sha256"].lower():
            for p in (part, mapf):
                if os.path.exists(p):
                    os.remove(p)
            raise Failed("The checksum differs.")
        os.replace(part, dest)
        if os.path.exists(mapf):
            os.remove(mapf)
        rec = job["record"]
        os.makedirs(os.path.dirname(rec), exist_ok=True)
        with open(rec + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"path": job["rel"], "size": size, "sha256": job["sha256"].lower(), "tree": False,
                       "at": round(time.time())}, f)
        os.replace(rec + ".tmp", rec)
        progress.done = size
        progress.write("done", force=True)
        return "done"
    except Expired:
        progress.write("expired", "The address has expired.", force=True)
        return "expired"
    except Exception as e:
        progress.write("failed", scrub(e) or type(e).__name__, force=True)
        return "failed"


def main():
    for name in ("SIGHUP", "SIGPIPE"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_IGN)
    job = json.loads(sys.stdin.readline())
    return 0 if run(job) == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
'''


def embedded(program: str, name: str) -> types.ModuleType:
    """An embedded program's functions, loaded here (the agent is piped, so its programs are not files)."""
    module = types.ModuleType(name)
    exec(compile(program, f"<{name}>", "exec"), module.__dict__)  # noqa: S102  (our own constant)
    return module


def pid_running(pid, created=None) -> bool:
    return embedded_watch().pid_alive(pid, created)  # MT: one definition, with a /proc fallback for no psutil


def fetch_paths(rel: str) -> tuple[Path, Path]:
    key = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:16]
    return FETCH_DIR / f"{key}.json", FETCH_DIR / f"{key}.lock"


def fetch_status(rel: str, size=None) -> dict:
    """{"dest", "state": none | starting | running | done | failed | expired | interrupted, "done", "size", "error"}."""
    rec = sent_record(rel)
    if rec and not rec.get("tree") and Path(rel).is_file() and Path(rel).stat().st_size == rec.get("size"):
        return {"dest": rel, "state": "done", "done": rec["size"], "size": rec["size"]}
    state_path, _ = fetch_paths(rel)
    data = read_json(state_path)
    if not isinstance(data, dict):
        return {"dest": rel, "state": "none", "done": 0, "size": size}
    state = data.get("state")
    if state in ("starting", "running"):
        alive = data.get("pid") is not None and pid_running(data["pid"], data.get("created"))
        if not alive and (data.get("pid") is not None or time.time() - (data.get("updated") or 0) > 30):
            state = "interrupted"
    out = {"dest": rel, "state": state, "done": data.get("done") or 0, "size": data.get("size") or size}
    for key in ("error", "speed"):
        if data.get(key) is not None:
            out[key] = data[key]
    return out


def cmd_file_fetch(args) -> int:
    """Start (or find already going) a detached download of a signed address into models/sent. The address, size and
    checksum come in the sent config (stdin of this program); the child gets them through a pipe. Answers with
    fetch-state's shape; "done" at once when the file is already here."""
    rel = args.path
    sent_path(rel)
    try:
        job = json.loads(base64.b64decode(SENT_CONFIG).decode("utf-8")) if SENT_CONFIG else None
        url, size, sha = str(job["url"]), int(job["size"]), str(job["sha256"]).lower()
    except (ValueError, KeyError, TypeError, UnicodeError) as e:
        raise Refused(f"file-fetch needs {{url, size, sha256}} in the sent config ({type(e).__name__}).") from e
    if size < 0 or not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise Refused("file-fetch needs a size and a 64 digit sha256.")
    fetcher = embedded(FETCH_PROGRAM, "rulz_fetch")
    if not fetcher.host_allowed(url):
        raise Refused("That address is not on an allowed host (huggingface.co, *.huggingface.co, *.hf.co).")
    if sent_complete(rel, size):
        show(fetch_status(rel, size))
        return 0
    state_path, lock_path = fetch_paths(rel)
    lock = hold_lock(lock_path)
    if lock is None:
        show(fetch_status(rel, size))
        return 0
    with lock:
        now = fetch_status(rel, size)
        if now["state"] in ("starting", "running"):
            show(now)
            return 0
        write_json(state_path, {"dest": rel, "state": "starting", "done": 0, "size": size, "pid": None,
                                "updated": time.time()})
        child = {"url": url, "size": size, "sha256": sha, "dest": rel, "rel": rel, "state": str(state_path),
                 "record": str(sent_record_path(rel))}
        flags = {"start_new_session": True} if sys.platform != "win32" else {
            "creationflags": getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
        proc = subprocess.Popen([sys.executable, "-c", FETCH_PROGRAM], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, close_fds=True, **flags)
        proc.stdin.write((json.dumps(child) + "\n").encode("utf-8"))
        proc.stdin.close()
    time.sleep(0.5)
    show(fetch_status(rel, size))
    return 0


def cmd_fetch_state(args) -> int:
    sent_path(args.path)
    show(fetch_status(args.path))
    return 0


# ---------------------------------------------------------------- watchdog

WATCH_PROGRAM = r'''#!/usr/bin/env python3
"""The idle watchdog of a rented vast.ai instance (RulZ Music Trainer). Written by rulz_agent.py (watchdog arm); do not edit.
It only ever stops its own instance: after N idle minutes it asks vast.ai with the container's own API key. Idle means
no job (busy(): a live pid in a job record) and nothing arriving (a growing file below models/sent or
datasets/.rulz_incoming, a running file-fetch, provisioning). Before any run was seen it also fires, unless the PC's
manager touched output/_watchdog/alive in the last 10 minutes. The program reads nothing of the trainer's code."""
import contextlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

POLL = 30.0
RETRY_FIRED = 600.0  # a stop vast.ai accepted but that did not happen is asked again this often
RETRY_AFTER = 300.0  # a stop that failed is asked again this often while the instance is still idle
ALIVE_FRESH = 600.0
ARRIVE_WINDOW = 180.0
REBOOT_SLACK = 5.0
# MT: the trainer's job records (rulzmusic/webui/jobs.py) and its start lock: what busy() reads
RECORDS = (("training", ".webui_job.json"), ("race", ".webui_race_job.json"), ("preparation", ".webui_prep_job.json"),
           ("encode", ".webui_encode_job.json"))
LOCK_NAME = ".webui_job.lock"
LOCK_GRACE = 30.0  # a lock file without a readable pid is trusted this long
CREATE_SLACK = 2.0  # jobs.py's tolerance when it compares a process's create time with the recorded one
RT_ROOT = Path("/workspace/RulzTrainer")  # MT: RT-side: RulZ AI Trainer's install, when the instance is shared
VAST_API = "https://console.vast.ai/api/v0"
ENV_FILE = Path("/etc/environment")
FIRST_PROCESS_ENV = Path("/proc/1/environ")
OWNED = ("pid", "created", "idle_since", "seen_running", "fired", "fired_at", "fired_boot", "booted", "rebooted",
         "spent", "last", "next_try", "seen_at")  # what this program writes; the rest is the agent's
UNSAVED = {}  # path -> (the file as it was read, OWNED values it does not hold): what a full disk did not take


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("%s.%d.%d.tmp" % (path.name, os.getpid(), threading.get_ident()))
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


@contextlib.contextmanager
def locked(folder):
    """An exclusive OS lock on <folder>/lock (where fcntl exists) around a read-modify-write of state.json: the agent
    (arm, disarm) and this program both take it."""
    lock = None
    try:
        import fcntl

        Path(folder).mkdir(parents=True, exist_ok=True)
        lock = open(Path(folder) / "lock", "a+b")
        fcntl.flock(lock, fcntl.LOCK_EX)
    except (ImportError, OSError):  # (a full disk may take no lock file: the look must go on without it)
        pass
    try:
        yield
    finally:
        if lock is not None:
            lock.close()  # (gives the lock back)


def booted():
    """When this container started, as the agent's booted(): its first process's start time."""
    try:
        import psutil

        return round(psutil.Process(1).create_time(), 1)
    except Exception:
        pass
    try:
        fields = Path("/proc/1/stat").read_text().rsplit(")", 1)[1].split()
        start = int(fields[19]) / os.sysconf("SC_CLK_TCK")
        for line in Path("/proc/stat").read_text().splitlines():
            if line.startswith("btime"):
                return round(int(line.split()[1]) + start, 1)
    except Exception:
        pass
    return None


def clk_tck():
    try:
        return os.sysconf("SC_CLK_TCK")
    except (AttributeError, ValueError, OSError):
        return 100


def proc_stat(pid, proc="/proc"):
    """(state letter, start time in seconds since the epoch) of a process from <proc>/<pid>/stat, or None when there is
    no such process or no /proc. MT: what psutil says, for a python that has no psutil (the image's own)."""
    try:
        fields = Path(proc, str(int(pid)), "stat").read_text().rsplit(")", 1)[1].split()
        btime = next(int(line.split()[1]) for line in Path(proc, "stat").read_text().splitlines()
                     if line.startswith("btime"))
        return fields[0], btime + int(fields[19]) / clk_tck()
    except (OSError, ValueError, IndexError, StopIteration, TypeError):
        return None


def pid_alive(pid, created=None, slack=1.0, proc="/proc"):
    try:
        import psutil
    except ImportError:
        # MT: no psutil. A finished job that nobody reaped is a zombie (state Z): os.kill(pid, 0) would call it alive
        # for ever and hold the watchdog off, so /proc says. Without /proc (not Linux) the pid alone.
        info = proc_stat(pid, proc)
        if info is None:
            if Path(proc).is_dir():
                return False
            if os.name == "nt":  # MT: os.kill(pid, 0) is CTRL_C_EVENT on Windows (it interrupted CI's pytest)
                try:
                    import ctypes

                    kernel = ctypes.windll.kernel32
                    handle = kernel.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
                    if not handle:
                        return False
                    try:
                        code = ctypes.c_ulong()
                        return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
                    finally:
                        kernel.CloseHandle(handle)
                except (OSError, TypeError, ValueError, AttributeError):
                    return False
            try:
                os.kill(int(pid), 0)
                return True
            except (OSError, TypeError, ValueError):
                return False
        if info[0] in ("Z", "X"):
            return False
        return created is None or abs(info[1] - float(created)) <= max(slack, CREATE_SLACK)
    try:
        found = psutil.Process(int(pid))
        if created is not None and abs(found.create_time() - float(created)) > slack:
            return False
        return found.is_running() and found.status() != psutil.STATUS_ZOMBIE
    except (TypeError, ValueError, psutil.Error):
        return False


def newest_mtime(folder, fresh_after=None):
    """The newest change time (the later of mtime and ctime: tar restores old mtimes) of anything below folder,
    directories included. The whole folder is scanned, or until something newer than fresh_after is found."""
    newest = None
    for dirpath, dirs, names in os.walk(folder):
        for name in list(dirs) + list(names) + [""]:
            try:
                st = os.stat(os.path.join(dirpath, name))
            except OSError:
                continue
            m = max(st.st_mtime, st.st_ctime)
            newest = m if newest is None else max(newest, m)
            if fresh_after is not None and m >= fresh_after:
                return newest
    return newest


def busy(root, rt_root=None):
    """{"busy": bool, "what": [{"kind", "pid", "job_dir"}]}: what is going on in this install. MT: one definition, here,
    because this program runs alone; the agent's busy() calls it. A live pid (with its create time, within 2 s, as
    rulzmusic/webui/jobs.py checks) in a job record: training, a race (its runner, and the runs race.json says run),
    dataset preparation, an encode; or the start lock held by a live process other than this one. MT: also a RulZ AI
    Trainer run on the same instance (rulz_trainer_busy: rt_root, default RT_ROOT)."""
    root, what = Path(root), []
    for kind, name in RECORDS:
        rec = read_json(root / name, {}) or {}
        if not isinstance(rec, dict):
            continue
        if rec.get("pid") is not None and pid_alive(rec["pid"], rec.get("create_time"), CREATE_SLACK):
            what.append({"kind": kind, "pid": rec["pid"], "job_dir": rec.get("job_dir")})
        if kind == "race" and rec.get("job_dir"):  # a dead runner with a live trainer still blocks the GPU
            race = read_json(Path(rec["job_dir"]) / "race.json", {}) or {}
            for run in (race.get("runs") or []) if isinstance(race, dict) else []:
                if isinstance(run, dict) and run.get("state") == "running" and run.get("pid") is not None \
                        and pid_alive(run["pid"], run.get("create_time"), CREATE_SLACK):
                    what.append({"kind": "race-run", "pid": run["pid"], "job_dir": run.get("job_dir")})
    lock = root / LOCK_NAME
    try:
        text = lock.read_text(encoding="ascii").strip()
        mtime = lock.stat().st_mtime
    except OSError:
        text, mtime = None, None
    if mtime is not None:
        try:
            pid = int(text)
        except (TypeError, ValueError):
            pid = None
        if pid is None:
            if time.time() - mtime <= LOCK_GRACE:  # its writer is between two calls
                what.append({"kind": "lock", "pid": None, "job_dir": None})
        elif pid != os.getpid() and pid_alive(pid):
            what.append({"kind": "lock", "pid": pid, "job_dir": None})
    what += rulz_trainer_busy(RT_ROOT if rt_root is None else rt_root)  # MT: never beside a RulZ AI Trainer run
    return {"busy": bool(what), "what": what}


def rt_webui_running(rt_root):
    """MT: whether RulZ AI Trainer's WebUI runs on this instance (its webui.py, or `-m webui` as its run_webui.sh starts
    it, started in its own install folder)."""
    try:
        import psutil
    except ImportError:
        return False
    try:
        want = str(Path(rt_root).resolve())
        for proc in psutil.process_iter(["cmdline"]):
            args = [str(a) for a in (proc.info.get("cmdline") or [])]
            if not (any(os.path.basename(a) == "webui.py" for a in args[1:]) or ("-m", "webui") in zip(args, args[1:])):
                continue
            if any(a == os.path.join(want, "webui.py") for a in args):
                return True
            try:
                if str(Path(proc.cwd()).resolve()) == want:
                    return True
            except Exception:
                continue
    except Exception:
        return False
    return False


def rulz_trainer_busy(rt_root):
    """MT: a RulZ AI Trainer run on the same instance, read only: its .webui_job.json with a live pid (pid and create
    time), or runs waiting in its queue (its output queue file) while its WebUI runs (it would start them). Missing or
    unreadable files count as nothing."""
    rt_root, what = Path(rt_root), []
    try:
        if not rt_root.is_dir():
            return what
    except OSError:
        return what
    rec = read_json(rt_root / ".webui_job.json", {}) or {}
    if isinstance(rec, dict) and rec.get("pid") is not None \
            and pid_alive(rec["pid"], rec.get("create_time"), CREATE_SLACK):
        what.append({"kind": "rulz-trainer", "pid": rec["pid"], "job_dir": None})
    queue = read_json(rt_root / "output" / "_queue.json", {}) or {}  # MT: RT-side (read only)
    waiting = queue.get("waiting") if isinstance(queue, dict) else None
    if isinstance(waiting, list) and waiting and rt_webui_running(rt_root):
        what.append({"kind": "rulz-trainer-queue", "pid": None, "job_dir": None})
    return what


def fetching(folder, now):
    try:
        files = list(Path(folder).glob("*.json"))
    except OSError:
        return False
    for f in files:
        data = read_json(f, {}) or {}
        if data.get("state") in ("starting", "running"):
            if data.get("pid") is not None and pid_alive(data["pid"], data.get("created")):
                return True
            if data.get("pid") is None and now - (data.get("updated") or 0) < 60:
                return True
    return False


VIEWERS = ("tail", "less", "more", "cat", "grep", "egrep", "vi", "vim", "nano", "head", "watch", "journalctl")
PROVISION_WORDS = ("provision.sh", "provision_music.sh", "provisioner", "install.sh", "download_models.sh")  # MT: + provision_music.sh
PROVISION_MAX_AGE = 7200.0  # a process older than this is not a provisioning that is still going


def provisioning_process(cmdline, name, age):
    """Is this process a setup step still going: younger than 2 hours, not a log viewer (tail -F provisioning.log runs
    for ever), and naming provision.sh, provisioner, install.sh, download_models.sh or `pip install` as a word of its
    arguments?"""
    args = [str(a) for a in (cmdline or [])]
    if not args or age >= PROVISION_MAX_AGE:
        return False
    if os.path.basename(str(name or args[0])) in VIEWERS or os.path.basename(args[0]) in VIEWERS:
        return False
    words = [os.path.basename(a) for a in args[1:]]
    if any(w in PROVISION_WORDS for w in words):
        return True
    pip = any(w in ("pip", "pip3") for w in [os.path.basename(args[0])] + words) or ("-m" in args and "pip" in args)
    return "install" in args[1:] and pip


def provisioning(root, now):
    models = Path(root) / "models"
    log = models / "bucket_download.log"
    try:
        if log.is_file() and not (models / "bucket" / ".download_complete").is_file() \
                and now - log.stat().st_mtime < ARRIVE_WINDOW:
            return True
    except OSError:
        pass
    try:
        import psutil

        for proc in psutil.process_iter(["cmdline", "name", "create_time"]):
            info = proc.info
            if provisioning_process(info.get("cmdline"), info.get("name"), now - (info.get("create_time") or now)):
                return True
    except Exception:
        pass
    return False


def arriving_now(root, now=None):
    """MT: files arriving here: a growing file below models/sent or datasets/.rulz_incoming, a running file-fetch, or
    provisioning. Not part of busy() (a send's own upload must not stop its start); the after-run check reads it."""
    now = time.time() if now is None else now
    root = Path(root)
    for folder in (root / "models" / "sent", root / "datasets" / ".rulz_incoming"):
        newest = newest_mtime(folder, now - ARRIVE_WINDOW) if folder.is_dir() else None
        if newest is not None and now - newest < ARRIVE_WINDOW:
            return True
    return bool(fetching(root / "output" / "_fetch", now) or provisioning(root, now))


def observe(root, now=None):
    """What the machine shows now: the inputs of decide()."""
    now = time.time() if now is None else now
    root = Path(root)
    out = root / "output"
    running = busy(root)["busy"]  # MT: one definition of busy (the job records and the start lock)
    arriving = arriving_now(root, now)  # MT: one definition of files arriving (the snapshot shows it too)
    try:
        alive = (out / "_watchdog" / "alive").stat().st_mtime
    except OSError:
        alive = None
    # MT: no queue and no LoRA tests: the keys stay so that decide() is unchanged
    return {"running": bool(running), "waiting": 0, "paused": False, "tests": False, "arriving": bool(arriving),
            "alive": alive, "booted": booted()}


def decide(now, st, obs):
    """(new state, action): action is "stop" or None. Pure: state and observations in, state out."""
    st = dict(st)
    limit = max(1.0, float(st.get("minutes") or 60)) * 60
    boot, was = obs.get("booted"), st.get("booted")
    if boot is not None:
        if was is not None and abs(boot - was) > REBOOT_SLACK:  # the container restarted: a run that was going ended
            st.update(rebooted=True, idle_since=None)
        if was is None or abs(boot - was) > REBOOT_SLACK:
            st["booted"] = boot
    if st.get("fired"):
        fired_boot = st.get("fired_boot")
        if boot is not None and fired_boot is not None and abs(boot - fired_boot) > REBOOT_SLACK:
            st["spent"] = True  # a restart after the stop: nothing more until re-armed
            return st, None
        if st.get("spent") or st.get("fired_at") is None:
            return st, None
        # vast.ai took the request but the instance did not stop: ask again every RETRY_FIRED while still idle
        waits = obs.get("waiting", 0) > 0 and not (obs.get("paused") and st.get("rebooted"))
        if obs.get("running") or obs.get("tests") or obs.get("arriving") or waits:
            st["fired_at"] = now
            return st, None
        return (st, "stop") if now - st["fired_at"] >= RETRY_FIRED else (st, None)
    if obs.get("running"):
        st.update(seen_running=True, rebooted=False, idle_since=None, next_try=None)
        return st, None
    waits = obs.get("waiting", 0) > 0 and not (obs.get("paused") and st.get("rebooted"))
    busy = bool(obs.get("tests") or obs.get("arriving") or waits)
    if not st.get("seen_running") and not busy and obs.get("alive") is not None and now - obs["alive"] < ALIVE_FRESH:
        busy = True  # a manager that looks in is still working on it
    if busy:
        st.update(idle_since=None, next_try=None)
        return st, None
    if st.get("idle_since") is None:
        st["idle_since"] = now
        return st, None
    if now - st["idle_since"] >= limit and (st.get("next_try") is None or now >= st["next_try"]):
        return st, "stop"
    return st, None


def container_env():
    """The container's variables: /etc/environment, the first process's environment, then this process's own."""
    values = {}
    try:
        for line in ENV_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
            name, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and name and not name.startswith("#"):
                values[name.strip()] = value.strip().strip("'\"")
    except OSError:
        pass
    try:
        raw = FIRST_PROCESS_ENV.read_bytes()
    except OSError:
        raw = b""
    for item in raw.split(b"\0"):
        name, sep, value = item.decode("utf-8", "replace").partition("=")
        if sep and name:
            values[name] = value
    values.update(os.environ)
    return values


def stop_instance(env=None, opener=urllib.request.urlopen):
    """(ok, message): PUT {"state": "stopped"} to this instance with CONTAINER_API_KEY. The key goes in a header only
    and no message carries it or an address."""
    env = container_env() if env is None else env
    label = env.get("VAST_CONTAINERLABEL") or ""
    ident = str(env.get("CONTAINER_ID") or label.removeprefix("C."))
    key = env.get("CONTAINER_API_KEY")
    if not ident.isdigit() or not key:
        return False, "No CONTAINER_ID or CONTAINER_API_KEY here."
    request = urllib.request.Request(
        "%s/instances/%s/" % (VAST_API, ident), data=json.dumps({"state": "stopped"}).encode("utf-8"), method="PUT",
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json", "Accept": "application/json"})
    try:
        with opener(request, timeout=30) as response:
            body = response.read().decode("utf-8", errors="replace")
        try:
            answer = json.loads(body)
        except ValueError:
            answer = {}
        if isinstance(answer, dict) and answer.get("success") is False:
            return False, "vast.ai refused the stop."
        return True, "Stop sent to vast.ai."
    except urllib.error.HTTPError as e:
        return False, "vast.ai answered HTTP %s." % e.code
    except Exception as e:
        return False, "The stop request failed (%s)." % type(e).__name__


def unsaved(path, st):
    """What is only in memory, for st as the file reads now. Nothing once the agent wrote the file (arm, disarm): that
    wins."""
    was, owned = UNSAVED.get(str(path), (None, {}))
    return owned if was == st else {}


def merge_owned(path, new):
    """Never fails on a disk that takes no writes: a full one is no reason to let an idle machine bill on. What could
    not be written is kept in memory for the next look (a new start of this program begins the idle time anew)."""
    cur = read_json(path, {}) or {}
    owned = dict(unsaved(path, cur), **{k: new[k] for k in OWNED if k in new})
    try:
        write_json(path, dict(cur, **owned))
        UNSAVED.pop(str(path), None)
    except OSError:
        UNSAVED[str(path)] = (cur, owned)


def save_owned(path, new):
    with locked(Path(path).parent):
        merge_owned(path, new)


def step(root, now, obs, stop=stop_instance):
    """One look. Marks "fired" before the stop is sent; a failed request un-fires and tries again in RETRY_AFTER."""
    path = Path(root) / "output" / "_watchdog" / "state.json"
    with locked(path.parent):  # a disarm wins: armed is read again here, under the lock, before anything is marked
        st = read_json(path, {}) or {}
        if not st.get("armed"):
            return "disarmed"
        st.update(unsaved(path, st))
        new, action = decide(now, st, obs)
        if action != "stop":
            merge_owned(path, new)
            return None
        new.update(fired=True, fired_at=now, fired_boot=obs.get("booted"), next_try=None)
        merge_owned(path, new)
    ok, message = stop()
    new["last"] = message
    if not ok:
        new.update(fired=False, fired_boot=None, next_try=now + RETRY_AFTER)
    save_owned(path, new)
    return "stopped" if ok else "failed"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(argv[argv.index("--root") + 1]) if "--root" in argv else Path.cwd()
    supervised = "--supervised" in argv
    os.chdir(root)
    path = root / "output" / "_watchdog" / "state.json"
    created = None
    try:
        import psutil

        created = psutil.Process().create_time()
    except Exception:
        pass
    save_owned(path, {"pid": os.getpid(), "created": created, "idle_since": None, "seen_at": time.time()})
    while True:
        st = read_json(path, {}) or {}
        if not st.get("armed"):
            if not supervised:
                return 0
        else:
            try:
                step(root, time.time(), observe(root))
            except Exception as e:  # a bad look must not end the watch
                save_owned(path, {"last": "Look failed (%s)." % type(e).__name__})
        time.sleep(POLL)


if __name__ == "__main__":
    sys.exit(main())
'''

URLOPEN = urllib.request.urlopen  # tests replace it


def own_instance(env: dict) -> tuple[str, str]:
    label = env.get("VAST_CONTAINERLABEL") or ""
    ident = str(env.get("CONTAINER_ID") or label.removeprefix("C."))
    return (ident if ident.isdigit() else ""), env.get("CONTAINER_API_KEY") or ""


def key_check(env: dict | None = None, opener=None) -> tuple[bool, str]:
    """Read this instance with its own API key: (can_stop, reason). The key only goes in a header; the reason never
    carries it or an address."""
    env = container_env() if env is None else env
    ident, key = own_instance(env)
    if not ident:
        return False, "This is not a vast.ai instance (no CONTAINER_ID)."
    if not key:
        return False, "This instance has no CONTAINER_API_KEY."
    request = urllib.request.Request(f"{VAST_API}/instances/{ident}/", method="GET",
                                     headers={"Authorization": f"Bearer {key}", "Accept": "application/json"})
    try:
        with (opener or URLOPEN)(request, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        return False, f"vast.ai answered HTTP {e.code} to the key."
    except Exception as e:  # noqa: BLE001
        return False, f"vast.ai could not be asked ({type(e).__name__})."
    if isinstance(data, dict) and data.get("success") is False:
        return False, "vast.ai refused the key."
    return True, ""


_WATCH_MODULE = None


def embedded_watch() -> types.ModuleType:
    global _WATCH_MODULE
    if _WATCH_MODULE is None:
        _WATCH_MODULE = embedded(WATCH_PROGRAM, "rulz_watch")
    return _WATCH_MODULE


def watch_process_alive(st: dict) -> bool:
    return st.get("pid") is not None and pid_running(st["pid"], st.get("created"))


def autostop_block() -> dict:
    data = read_json(AUTOSTOP_FILE)
    return {"armed": bool(isinstance(data, dict) and data.get("armed"))}


def watchdog_block(now: float | None = None) -> dict:
    """The snapshot's watchdog: {armed (set and its process alive, not fired), idle_since, minutes, fired, ...}."""
    now = time.time() if now is None else now
    st = read_json(WATCH_STATE)
    st = st if isinstance(st, dict) else {}
    alive = watch_process_alive(st)
    try:
        age = round(now - WATCH_ALIVE.stat().st_mtime, 1)
    except OSError:
        age = None
    block = {"armed": bool(st.get("armed")) and alive and not st.get("fired"), "idle_since": st.get("idle_since"),
             "minutes": st.get("minutes"), "fired": bool(st.get("fired")), "alive": alive,
             "supervised": bool(st.get("supervised")), "seen_running": bool(st.get("seen_running")),
             "rebooted": bool(st.get("rebooted")), "can_stop": st.get("can_stop"), "last": st.get("last"),
             "alive_age": age, "autostop_armed": autostop_block()["armed"]}
    if st.get("idle_since") is not None:
        block["idle_seconds"] = round(max(0.0, now - st["idle_since"]), 1)
    return block


def boot_timer_touch(name: str, folder: Path | None = None) -> None:
    """Touch a file the boot timer reads. Only where the timer is: the folder is never made here."""
    folder = BOOT_DIR if folder is None else folder
    try:
        if folder.is_dir():
            (folder / name).touch()
            os.utime(folder / name, None)
    except OSError:
        pass


def boot_timer_contact() -> dict | None:
    """A look of the PC: tells the boot timer so, then reads its state (in this order: the PC writes first) with
    `alive` (its program runs) and `off` (that file is there). None: no timer of ours here. Never fails the snapshot.
    MT: RulZ AI Trainer's timer, when that app rented this instance, is told too (its `contact`, nothing else): its
    own app may be closed while this one works here."""
    boot_timer_touch("contact", RT_BOOT_DIR)
    try:
        if not BOOT_DIR.is_dir():
            return None
        boot_timer_touch("contact")
        state = read_json(BOOT_DIR / "state.json")
        state = state if isinstance(state, dict) else {}
        return dict(state, alive=BOOT_MARK in read_text(PROC / str(state.get("pid")) / "cmdline"),
                    off=(BOOT_DIR / "off").exists())
    except Exception:  # noqa: BLE001
        return None


def boot_timer_off(off: bool) -> None:
    """`off`: the owner wants this machine left running. Taken away again, the wait begins anew (a contact)."""
    if off:
        boot_timer_touch("off")
        return
    boot_timer_touch("contact")
    try:
        (BOOT_DIR / "off").unlink()
    except OSError:
        pass


def watch_conf_text(python: str, root: Path) -> str:
    return (f"[program:{WATCH_PROGRAM_NAME}]\n"
            f"command={python} {(root / WATCH_FILE).as_posix()} --root {root.as_posix()} --supervised\n"
            f"directory={root.as_posix()}\nautostart=true\nautorestart=true\nstartsecs=3\n"
            "stdout_logfile=/dev/null\nredirect_stderr=true\n")


def start_watch_process(root: Path) -> None:
    """The detached program, for an instance without supervisor."""
    flags = {"start_new_session": True} if sys.platform != "win32" else {
        "creationflags": getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    subprocess.Popen([sys.executable, str((root / WATCH_FILE).resolve()), "--root", str(root.resolve())],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=str(root),
                     close_fds=True, **flags)


def ctl_run(ctl: list[str], *words: str) -> bool:
    try:
        return subprocess.run([*ctl, *words], capture_output=True, stdin=subprocess.DEVNULL, timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def update_watch_state(**fields) -> dict:
    """state.json changed under the lock the watchdog takes too (output/_watchdog/lock)."""
    with embedded_watch().locked(WATCH_DIR):
        st = read_json(WATCH_STATE)
        st = st if isinstance(st, dict) else {}
        st.update(fields)
        write_json(WATCH_STATE, st)
    return st


def watchdog_arm(minutes: int) -> dict:
    if not 10 <= minutes <= 1440:
        raise Refused("--idle-minutes must be between 10 and 1440.")
    ok, reason = key_check()
    if not ok:  # nothing to arm that could stop anything; a watchdog already there is left as it is
        return dict(watchdog_block(), can_stop=False, reason=reason)
    root = Path.cwd()
    text = WATCH_PROGRAM
    WATCH_DIR.mkdir(parents=True, exist_ok=True)
    changed = read_text(WATCH_FILE) != text
    if changed:
        tmp = WATCH_FILE.with_name(WATCH_FILE.name + ".tmp")
        tmp.write_text(text, encoding="utf-8", newline="\n")
        tmp.replace(WATCH_FILE)
    ctl = supervisorctl()
    update_watch_state(armed=True, minutes=minutes, armed_at=round(time.time(), 1), fired=False, fired_at=None,
                       fired_boot=None, spent=False, idle_since=None, seen_running=False, rebooted=False,
                       next_try=None, booted=booted(), can_stop=True, supervised=ctl is not None, last="")
    alive = watch_process_alive(read_json(WATCH_STATE) or {})
    if ctl is not None:
        conf = watch_conf_text(sys.executable, root)
        conf_changed = read_text(WATCH_CONF) != conf
        if conf_changed:
            WATCH_CONF.write_text(conf, encoding="utf-8", newline="\n")
        if conf_changed or not alive:
            ctl_run(ctl, "reread")
            ctl_run(ctl, "update")
        if alive and (changed or conf_changed):
            ctl_run(ctl, "restart", WATCH_PROGRAM_NAME)
        elif not alive:
            ctl_run(ctl, "start", WATCH_PROGRAM_NAME)
    elif not alive:
        start_watch_process(root)
    deadline = time.time() + WATCH_START_WAIT
    while time.time() < deadline and not watch_process_alive(read_json(WATCH_STATE) or {}):
        time.sleep(0.3)
    if ctl is not None and not watch_process_alive(read_json(WATCH_STATE) or {}):
        update_watch_state(supervised=False)  # supervisor did not start it: the detached one
        start_watch_process(root)
        time.sleep(1.0)
    boot_timer_off(False)
    return dict(watchdog_block(), can_stop=True)


def watchdog_disarm() -> dict:
    boot_timer_off(True)  # first: the boot timer takes over whenever the watchdog does not guard
    failed = None
    try:
        st = update_watch_state(armed=False, idle_since=None)
    except OSError as e:  # a full disk: the watchdog is ended all the same, or it would stop a machine in use
        failed, st = e, read_json(WATCH_STATE)
        st = st if isinstance(st, dict) else {}
    ctl = supervisorctl()
    if ctl is not None and WATCH_CONF.exists():
        ctl_run(ctl, "stop", WATCH_PROGRAM_NAME)
        try:
            WATCH_CONF.unlink()
        except OSError:
            pass
        ctl_run(ctl, "reread")
        ctl_run(ctl, "update")
    if st.get("pid") is not None:
        try:
            proc = live_process(st["pid"], st.get("created"))
            if proc is not None:
                proc.terminate()
        except ImportError:
            pass
    if failed is not None:  # said last, so that the PC asks again
        raise Refused(f"The watchdog was ended, but that could not be saved: {failed}")
    return watchdog_block()


def cmd_watchdog(args) -> int:
    """arm --idle-minutes N | disarm | status | alive. Answers with the snapshot's watchdog block (arm adds can_stop and,
    when the key can't stop this instance, reason)."""
    if args.action == "arm":
        try:
            show(watchdog_arm(args.idle_minutes))
        except OSError as e:  # a full disk: then the boot timer must guard, also after a disarm switched it off
            boot_timer_off(False)
            raise Refused(f"The watchdog could not be set: {e}")
    elif args.action == "disarm":
        show(watchdog_disarm())
    elif args.action == "alive":
        WATCH_DIR.mkdir(parents=True, exist_ok=True)
        WATCH_ALIVE.touch()
        os.utime(WATCH_ALIVE, None)
        show({"alive": True, "time": time.time()})
    else:
        show(watchdog_block())
    return 0


def tree_listing(d: Path) -> list[dict]:
    """Every file below a job folder except state_* folders, remote_render/, hidden files and folders, *.part files."""
    out = []
    for folder, dirs, names in os.walk(d):
        top = Path(folder) == d
        dirs[:] = sorted(x for x in dirs if not x.startswith(".") and not x.startswith("state_")
                         and not (top and x == "remote_render"))
        for name in sorted(names):
            p = Path(folder) / name
            if name.startswith(".") or name.endswith(".part") or p.is_symlink():
                continue
            st = p.stat()
            out.append({"path": p.relative_to(d.parent).as_posix(), "size": st.st_size, "mtime": int(st.st_mtime)})
    return out


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rulz_agent", description=f"{music_identity.APP}'s runs on this machine")
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name, func, job_name=False):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        if job_name:
            p.add_argument("name", nargs="?", help="job name; default: the running or last job")
        return p

    command("status", cmd_status)
    p = command("jobs", cmd_jobs)
    p.add_argument("--all", action="store_true", help="every folder of output/ that can be a job, with its state")
    p = command("job", cmd_job, True)
    p.add_argument("--full", action="store_true", help="status.json with its per-step series")
    p.add_argument("--files", type=int, default=60, help="how many of the folder's file names to list")
    p = command("log", cmd_log, True)
    p.add_argument("-n", type=int, default=80, help="last n lines; 0 = all")
    p.add_argument("--console", action="store_true", help="the same train.log (the job's stdout and stderr are one log)")
    p.add_argument("--grep", help="only the lines matching this regular expression")
    p = command("config", cmd_config, True)
    p.add_argument("--diff", metavar="OTHER_JOB", help="only the settings that differ, as {key: [this, other]}")
    p.add_argument("--json", action="store_true", help="the settings as JSON")
    p = command("snapshot", cmd_snapshot)
    p.add_argument("--jobs", type=int, default=100, help="how many jobs to list, newest first")
    command("record", cmd_record, True)
    command("poll", cmd_poll, True)
    p = command("files", cmd_files, True)
    p.add_argument("--what", action="append", choices=("logs", "samples", "exports", "checkpoints", "delta", "all", "tree"))
    p.add_argument("--step", type=int, help="only this step's samples and checkpoint")
    p = command("start", cmd_start)
    p.add_argument("--entry", default="", help="the send's id for this run (written into the run folder before the start)")
    p.add_argument("--job", default="", help="the run's job name, when given it must match the config's output_dir")
    # MT: the config the PC sends is the run; these RulZ AI Trainer options are refused, --resume-queue is a no-op
    p.add_argument("--preset", default="", help=argparse.SUPPRESS)
    p.add_argument("--set", action="append", default=[], help=argparse.SUPPRESS)
    p.add_argument("--race-rows", default="", help=argparse.SUPPRESS)
    p.add_argument("--overwrite", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--dry-run", action="store_true", help="check everything, show the plan, start nothing")
    p.add_argument("--race", action="store_true",
                   help="a whole race: the request ({config, race, runs}, JSON) comes in the sent-config slot or on stdin")
    p.add_argument("--resume-queue", action="store_true", help="accepted and ignored: there is no queue")
    p = command("stop", cmd_stop)
    p.add_argument("--job", default="", help="only when this is the running job (nothing is touched otherwise)")
    p.add_argument("--kill", action="store_true", help="kill the process: no final save")
    p.add_argument("--race", default="", metavar="NAME", help="stop this whole race (STOP in its folder)")
    p = command("queue", cmd_queue)
    p.add_argument("action", nargs="?", choices=("show", "pause", "resume", "remove"), default="show")
    p.add_argument("id", nargs="?", help="remove: the waiting run's id")
    p = command("update", cmd_update)
    p.add_argument("--check", action="store_true", help="fetch and say what would change, change nothing")
    p.add_argument("--branch", default="", help="default: the checkout's branch, else RULZMUSIC_BRANCH or the identity's")
    p.add_argument("--discard", action="store_true", help="replace files changed here (by rulz_remote.py sync)")
    p.add_argument("--force", action="store_true", help="even while a run goes")
    p.add_argument("--reinstall", action="store_true", help="install the requirements even when they are the same")
    command("webui", cmd_webui)
    p = command("file-state", cmd_file_state)
    p.add_argument("path", help="posix path below models/sent/<12 hex>/")
    p.add_argument("--size", type=int, help="the file's final size: a longer .part is cut back to nothing")
    p.add_argument("--tree", action="store_true", help="a folder; its file list comes in the sent config")
    p = command("file-done", cmd_file_done)
    p.add_argument("path")
    p.add_argument("--size", type=int)
    p.add_argument("--sha256")
    p.add_argument("--tree", action="store_true", help="a folder; its file list comes in the sent config")
    p = command("file-fetch", cmd_file_fetch)
    p.add_argument("path", help="where the file goes; {url, size, sha256} come in the sent config")
    p = command("fetch-state", cmd_fetch_state)
    p.add_argument("path")
    p = command("watchdog", cmd_watchdog)
    p.add_argument("action", choices=("arm", "disarm", "status", "alive"))
    p.add_argument("--idle-minutes", type=int, default=60, help="arm: idle minutes before the stop (10..1440)")
    return ap


def main(argv=None) -> int:
    sys.path.insert(0, os.getcwd())  # piped over ssh there is no script folder: the repo's modules are here
    args = parser().parse_args(argv)
    try:
        return args.func(args)
    except Refused as e:
        print(f"[refused] {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
