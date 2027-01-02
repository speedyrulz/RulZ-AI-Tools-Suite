#!/usr/bin/env python3
"""The instance side of rulz_remote.py: reads a RulzTrainer install's runs and queues new ones, as JSON or plain text.

rulz_remote.py pipes this file, packed, over ssh for every call (`cd /workspace/RulzTrainer && python - status`), so it
works on an instance that is already running, whatever its checkout's age. Only `update` changes the install and restarts
the WebUI. It needs the standard library, plus psutil, yaml and the repo's own modules where noted; keep it ASCII.

It talks to the trainer the way the WebUI does: a new run goes into output/_queue.json and the WebUI's queue thread
starts it, so the run shows on the Monitor and can never collide with one started from the page; Stop is the job
folder's STOP file; a running job is the pid in .webui_job.json.

Runs from the install folder (the working directory). Exit status: 0 fine, 1 refused or nothing found."""
from __future__ import annotations

import argparse
import base64
import hashlib
import inspect
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath

OUTPUT = Path("output")
JOB_FILE = Path(".webui_job.json")
QUEUE_FILE = OUTPUT / "_queue.json"
NOT_JOBS = {"_history", "_crops"}  # folders under output/ that are not jobs (history.SCAN_DIRS)
LOG_SUFFIXES = {".log", ".yaml", ".yml", ".json", ".jsonl", ".txt", ".csv"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
SAMPLE_SUFFIXES = IMAGE_SUFFIXES | {".mp4", ".webm"}  # a video model's samples are clips, with their sound
SENT_CONFIG = ""  # a local config for start, base64: rulz_remote.agent_program puts it in the place of this line
START_WAIT = 12.0  # seconds a start waits to see the WebUI's queue pick the run up (it looks every 3 s)
# status.json's per-step series: thousands of numbers, summed up instead of shown (job --full has them)
STATUS_SERIES = ("losses", "step_times", "grad_norms", "states", "probes", "samples", "saved")
SERIES_POINTS = 150  # the loss series sent with a snapshot, for rulz_fleet.py's small charts
SERIES_PROBES = 60  # and the probes sent with it
PROBE_COLUMNS = ("step", "face", "body", "combined", "face_ema", "body_ema", "combined_ema", "face_norm_ema",
                 "body_norm_ema", "best", "best_step", "since_improve", "lr_factor", "stage", "gold_ema", "copy", "face_clarity",
                 "body_clarity")
# update: where the newest RulzTrainer comes from (provision.sh's defaults), and what it keeps on the instance
DEFAULT_REPO = "https://github.com/speedyrulz/RulZ-AI-Tools-Suite.git"
DEFAULT_BRANCH = "app/rulz-trainer"  # rebuilt from the suite's apps/RulzTrainer on every change to main
UPDATE_STATE = OUTPUT / "_update.json"  # output/ is git-ignored: an update leaves both alone
UPDATE_LOG = OUTPUT / "_update.log"
UPDATE_LOCK = OUTPUT / "_update.lock"  # held while an update (or its check) runs: two at once would mix their files
# a change in one of these runs install.sh again
INSTALL_FILES = ("requirements.txt", "install.sh", "scripts/fix_onnxruntime.py")
# the WebUI's supervisor service, as provision.sh and the Dockerfile install it: copied again when it changed
SUPERVISOR_FILES = (("scripts/vast/rulztrainer.sh", "/opt/supervisor-scripts/rulztrainer.sh", 0o755),
                    ("scripts/vast/rulztrainer.conf", "/etc/supervisor/conf.d/rulztrainer.conf", 0o644))
# the requirements into the image's /venv/main (its torch kept), as provision.sh does
INSTALL_COMMAND = ["bash", "-c", "[ -f /venv/main/bin/activate ] && . /venv/main/bin/activate; exec bash install.sh system"]
WEBUI_SERVICE = "rulztrainer"
# webui: the Instance Portal (Caddy) puts the WebUI on this port with its login in front; vast.ai maps it outside
PORTAL_FILE = Path("/etc/portal.yaml")
PORTAL_PORT = 7870  # the template's PORTAL_CONFIG: localhost:7870:17870:/:RulzTrainer
ENV_FILE = Path("/etc/environment")  # vast.ai's images write the container's variables here
FIRST_PROCESS_ENV = Path("/proc/1/environ")  # and docker starts the container's first process with them


class Refused(Exception):
    """A request that can't be carried out; its message is the answer."""


def show(data) -> None:
    print(json.dumps(data, indent=1, default=str))


def read_json(path: Path, default=None):
    for wait in (0.01, 0.02, 0.05, 0.1, 0.2, None):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:  # Windows: another process is replacing the file right now, gone in a moment
            if os.name != "nt" or wait is None:
                return default
            time.sleep(wait)
        except (OSError, ValueError):  # missing, or torn mid-write
            return default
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
    """The psutil.Process with this pid while it runs, else None. A pid only counts with its create time when one is
    given: pids get reused."""
    import psutil

    try:
        proc = psutil.Process(int(pid))
        if created is not None and abs(proc.create_time() - float(created)) > 1.0:
            return None
        return proc if proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE else None
    except (TypeError, ValueError, psutil.Error):
        return None


def job_process():
    """The psutil.Process of the job in .webui_job.json while it runs, else None (the WebUI's reattach_job)."""
    data = read_json(JOB_FILE) or {}
    return live_process(data.get("pid"), data.get("create_time")) if data.get("pid") is not None else None


def current_job_dir() -> Path | None:
    """The folder of the running job, or of the last one the WebUI started."""
    job_dir = (read_json(JOB_FILE) or {}).get("job_dir")
    return Path(job_dir) if job_dir and Path(job_dir).is_dir() else None


def running_dir() -> Path | None:
    return current_job_dir() if job_process() is not None else None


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
    import psutil

    for proc in psutil.process_iter(["cmdline"]):
        args = proc.info.get("cmdline") or []
        if any(a.endswith("webui.py") for a in args) or ("-m", "webui") in zip(args, args[1:]):  # (run_webui.sh)
            return True
    return False


def queue():
    from rulztrainer.train_queue import TrainQueue

    return TrainQueue(QUEUE_FILE)


def queue_view() -> dict:
    snap = queue().snapshot()
    return {"paused": snap["paused"],
            "waiting": [{"id": e["id"], "job": e["job"]} for e in snap["waiting"]],
            "recent": [{k: e.get(k) for k in ("id", "job", "started", "error", "message")}
                       for e in snap["recent"][:3]]}


def status_brief(status: dict) -> dict:
    """status.json without its per-step series: the numbers to read, the series' sizes and last entries."""
    brief = {k: v for k, v in status.items() if k not in STATUS_SERIES}
    saved = status.get("saved") or []
    brief["saved_count"], brief["last_saved"] = len(saved), saved[-1] if saved else None
    brief["samples_count"] = len(status.get("samples") or [])
    probes = status.get("probes") or []
    brief["probes_count"] = len(probes)
    if probes:
        brief["last_probe"] = {k: probes[-1].get(k) for k in PROBE_COLUMNS if probes[-1].get(k) is not None}
    return brief


def job_line(d: Path, active: Path | None, status: dict | None = None) -> dict:
    """One job in a listing. status: its status.json when the caller has read it already."""
    if status is None:
        status = read_json(d / "status.json", {}) or {}
    likeness = status.get("likeness") or {}
    line = {"job": d.name, "running": active is not None and d.resolve() == active.resolve(),
            "step": status.get("step"), "total": status.get("total"), "done": status.get("done"),
            "error": status.get("error"), "avg_loss": status.get("avg_loss"), "elapsed": status.get("elapsed"),
            "best": likeness.get("best"), "best_step": likeness.get("best_step"),
            "modified": int(d.stat().st_mtime)}
    return {k: v for k, v in line.items() if v is not None}


# ---------------------------------------------------------------- read


GPU_READINGS = ("memory_used_mb", "memory_total_mb", "utilization", "temperature")


def gpu_rows() -> tuple[list[dict], str]:
    """The GPUs as nvidia-smi names them, and why there are none ("" when there are). A reading that a driver does not
    give (it writes "[N/A]") is left out of its GPU: one of them must not hide the GPU."""
    try:
        done = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
    except (OSError, ValueError, subprocess.SubprocessError) as e:  # (no driver tool, or it hangs)
        return [], f"nvidia-smi could not be read: {type(e).__name__}: {e}"[:300]
    rows = []
    for line in done.stdout.splitlines():
        name, *cells = [c.strip() for c in line.split(",")]
        readings = {key: int(cell) for key, cell in zip(GPU_READINGS, cells) if re.fullmatch(r"-?[0-9]+", cell)}
        if len(cells) == len(GPU_READINGS) and (readings or done.returncode == 0):
            rows.append({"name": name, **readings})
    if rows:
        return rows, ""
    said = " ".join((done.stdout + " " + done.stderr).split())
    return [], f"nvidia-smi showed no GPU (exit {done.returncode}): {said or 'it said nothing'}"[:300]


def machine_status() -> dict:
    gpus, no_gpu = gpu_rows()
    disk = shutil.disk_usage(".")
    active = running_dir()
    datasets = Path("datasets")
    names = sorted(p.name for p in datasets.iterdir() if p.is_dir() and not p.name.startswith("."))         if datasets.is_dir() else []  # not .rulz_incoming, where rulz_fleet.py unpacks a dataset before it is whole
    data = {"root": str(Path.cwd()), "webui_running": webui_running(), "gpus": gpus,
            "disk_free_gb": round(disk.free / 1e9, 1), "disk_total_gb": round(disk.total / 1e9, 1),
            "datasets": names,
            "dataset_marks": {n: mark for n in names if (mark := read_text(datasets / n / ".rulz_upload").strip())},
            "job_running": active is not None, "queue": queue_view(), "trainer": install_info(), "booted": booted(),
            "ignore_masks": knows_ignored_areas(),
            "now": time.time()}  # the instance's clock, for comparing its file times with the fleet's
    if no_gpu:
        data["no_gpu"] = no_gpu  # why the list is empty
    update = update_state()
    if update:
        data["update"] = {k: update.get(k) for k in ("state", "started", "ended", "from", "to", "error", "note")
                          if update.get(k) is not None}
    return data


def trainer_version(text: str) -> str | None:
    found = re.search(r"""^__version__\s*=\s*["']([^"']+)["']""", text or "", re.M)
    return found.group(1) if found else None


def git(*args: str, check: bool = True, timeout: float = 300) -> str:
    """A git command in the install folder, its output stripped; a failure is a refusal (check) or ""."""
    try:
        done = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as e:
        if check:
            raise Refused(f"git {args[0]}: {e}") from e
        return ""
    if done.returncode != 0:
        if check:
            raise Refused(f"git {args[0]} failed: {(done.stderr or done.stdout).strip()[-400:]}")
        return ""
    return done.stdout.strip()


def install_info() -> dict:
    """The RulzTrainer installed here: its version, and its commit and branch when the folder is a git checkout."""
    info = {"version": trainer_version(read_text("rulztrainer/__init__.py"))}
    if Path(".git").is_dir():
        info["commit"] = git("rev-parse", "--short=10", "HEAD", check=False, timeout=15)
        head = read_text(".git/HEAD").strip()
        if info["commit"] and head.startswith("ref: refs/heads/"):
            info["branch"] = head[len("ref: refs/heads/"):]
    return {k: v for k, v in info.items() if v}


def booted() -> float | None:
    """When this container started (its first process). It differs after a reboot, which is how rulz_fleet.py tells
    that one happened without comparing this machine's clock with its own."""
    try:
        import psutil

        return round(psutil.Process(1).create_time(), 1)
    except Exception:  # noqa: BLE001  (no psutil, or no such process: no answer)
        return None


def update_state() -> dict | None:
    """The last update's record, "interrupted" when it says running but its process is gone."""
    data = read_json(UPDATE_STATE)
    if not isinstance(data, dict):
        return None
    if data.get("state") == "running" and live_process(data.get("pid"), data.get("pid_created")) is None:
        data["state"] = "interrupted"
    return data


def cmd_status(args) -> int:
    data = machine_status()
    current = current_job_dir()
    if current is not None:
        data["job"] = dict(status_brief(read_json(current / "status.json", {}) or {}), job=current.name)
    show(data)
    return 0


def thin(values: list, limit: int = SERIES_POINTS, start: int = 1) -> list[list]:
    """A per-step series as at most about `limit` [step, value] points, the last one always among them."""
    n = len(values)
    if n == 0:
        return []
    stride = max(1, -(-n // limit))
    picked = list(range(stride - 1, n, stride))
    if picked[-1:] != [n - 1]:
        picked.append(n - 1)
    return [[start + i, round(float(values[i]), 5)] for i in picked if values[i] is not None]


def clock_fields(status: dict) -> dict:
    """The clock payloads, passed through when their outer shapes are valid."""
    def clock(value):
        return isinstance(value, dict) and isinstance(value.get("rows"), list)

    fields = {}
    if clock(status.get("clock")):
        fields["clock"] = status["clock"]
    racers = status.get("clock_racers")
    if isinstance(racers, dict) and all(isinstance(k, str) and clock(v) for k, v in racers.items()):
        fields["clock_racers"] = racers
    if isinstance(status.get("clock_of"), str):
        fields["clock_of"] = status["clock_of"]
    return fields


def loss_points(status: dict) -> list[list]:
    losses = status.get("losses") or []
    race_step = status.get("race_step") if isinstance(status.get("race"), dict) else None  # (race: null = none)
    step = race_step if isinstance(race_step, int) else status.get("step")
    start = step - len(losses) + 1 if isinstance(step, int) else 1
    return thin(losses, start=start)


def probe_rows(rows: list[dict], last: int = 0) -> list[dict]:
    """The probes' scores without their per-seed lists and image paths."""
    rows = rows[-last:] if last > 0 else rows
    return [{k: (round(r[k], 3) if isinstance(r[k], float) else r[k]) for k in PROBE_COLUMNS if r.get(k) is not None}
            for r in rows]


def job_dirs() -> list[Path]:
    """Every job folder, newest first."""
    dirs = [d for d in OUTPUT.iterdir() if d.is_dir() and d.name not in NOT_JOBS
            and (d / "status.json").is_file()] if OUTPUT.is_dir() else []
    return sorted(dirs, key=lambda d: d.stat().st_mtime, reverse=True)


def job_state(status: dict, running: bool) -> str:
    """running, done, error, or ended: the process is gone without finishing (killed)."""
    if running:
        return "running"
    if status.get("error"):
        return "error"
    return "done" if status.get("done") else "ended"


def all_job_dirs() -> list[Path]:
    """Every folder of output/ that can be a job (no limit, with or without a status.json), newest first."""
    dirs = [d for d in OUTPUT.iterdir() if d.is_dir() and not d.name.startswith(("_", ".")) and d.name not in NOT_JOBS
            ] if OUTPUT.is_dir() else []
    return sorted(dirs, key=lambda d: d.stat().st_mtime, reverse=True)


def cmd_jobs(args) -> int:
    active = running_dir()
    if getattr(args, "all", False):
        lines = []
        for d in all_job_dirs():
            status = read_json(d / "status.json", {}) or {}
            running = active is not None and d.resolve() == active.resolve()
            lines.append(dict(job_line(d, active, status), run_id=status.get("run_id"), state=job_state(status, running),
                              has_status=(d / "status.json").is_file()))
        show(lines)
        return 0
    show([job_line(d, active) for d in job_dirs()])
    return 0


def cmd_snapshot(args) -> int:
    """Everything rulz_fleet.py reads in one look: the machine, every job with its state and run id, and the current
    job's numbers with its loss and probe series thinned for a small chart."""
    data = machine_status()
    active = running_dir()
    jobs = []
    for d in job_dirs()[:args.jobs]:
        status = read_json(d / "status.json", {}) or {}
        running = active is not None and d.resolve() == active.resolve()
        jobs.append(dict(job_line(d, active, status), run_id=status.get("run_id"), state=job_state(status, running)))
    data["jobs"] = jobs
    data["tests_running"] = tests_running_count()
    data["drive_running"] = drive_running_count()
    data["watchdog"] = watchdog_block(data["now"])
    data["autostop"] = autostop_block()
    data["boot_timer"] = boot_timer_contact()
    current = current_job_dir()
    if current is not None:
        status = read_json(current / "status.json", {}) or {}
        times = [t for t in (status.get("step_times") or [])[-20:] if t]
        data["job"] = dict(status_brief(status), job=current.name, running=active is not None,
                           step_time=round(sum(times) / len(times), 3) if times else None)
        data["series"] = {"losses": loss_points(status),
                          "probes": probe_rows(status.get("probes") or [], SERIES_PROBES),
                          **clock_fields(status)}
    show(data)
    return 0


def cmd_record(args) -> int:
    """One run for rulz_fleet.py's history: its settings, its numbers, every probe's scores and the thinned loss."""
    d = job_dir(args.name)
    status = read_json(d / "status.json", {}) or {}
    config = {}
    try:
        import yaml

        config = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) or {}
    except (ImportError, OSError, ValueError):
        pass  # no config kept: the record goes without
    active = running_dir()
    show({"job": d.name, "run_id": status.get("run_id"), "config": config, "status": status_brief(status),
          "state": job_state(status, active is not None and d.resolve() == active.resolve()),
          "probes": probe_rows(status.get("probes") or []), "losses": loss_points(status),
          **clock_fields(status)})
    return 0


def cmd_job(args) -> int:
    d = job_dir(args.name)
    status = read_json(d / "status.json", {}) or {}
    data = status if args.full else status_brief(status)
    show(dict(data, job=d.name, folder=str(d), files=sorted(p.name for p in d.iterdir() if p.is_file())[:args.files]))
    return 0


def cmd_log(args) -> int:
    path = job_dir(args.name) / ("console.log" if args.console else "train.log")
    if not path.is_file():
        raise Refused(f"No {path.name} in {path.parent}.")
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if args.grep:
        pattern = re.compile(args.grep)
        lines = [line for line in lines if pattern.search(line)]
    print("\n".join(lines[-args.n:] if args.n > 0 else lines))
    return 0


def cmd_probes(args) -> int:
    path = job_dir(args.name) / "likeness.jsonl"
    if not path.is_file():
        raise Refused(f"No likeness.jsonl in {path.parent}: this run has no likeness probes.")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:  # the line being written
            continue
    if args.last > 0:
        rows = rows[-args.last:]
    show(rows if args.full else [{k: r[k] for k in PROBE_COLUMNS if r.get(k) is not None} for r in rows])
    return 0


def cmd_config(args) -> int:
    d = job_dir(args.name)
    if not args.diff and not args.json:
        print((d / "config.yaml").read_text(encoding="utf-8"))
        return 0
    import yaml

    if not args.diff:
        show(yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) or {})
        return 0

    ours = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) or {}
    theirs = yaml.safe_load((job_dir(args.diff) / "config.yaml").read_text(encoding="utf-8")) or {}
    try:
        from rulztrainer import configdiff  # standard library only; an older install may not have it yet
    except ImportError:
        show({k: [ours.get(k), theirs.get(k)] for k in sorted(set(ours) | set(theirs))
              if ours.get(k) != theirs.get(k)})
        return 0
    show({k: [x, y] for k, x, y in configdiff.diff(ours, theirs, ignore=())})
    return 0


def cmd_poll(args) -> int:
    """One short look at a job, for wait: where it stands, and whether it ended well."""
    snap = queue().snapshot()
    if args.name in [e["job"] for e in snap["waiting"]]:
        show({"job": args.name, "state": "queued", "paused": snap["paused"]})
        return 0
    active = running_dir()
    d = active if active is not None and args.name in (None, active.name) else job_dir(args.name)
    status = read_json(d / "status.json", {}) or {}
    if d == active:
        state = "running"
    elif status.get("error"):
        state = "error"
    else:
        state = "done" if status.get("done") else "ended"  # ended: the process is gone without finishing (killed)
    show({"job": d.name, "state": state, **{k: status.get(k) for k in ("stage", "step", "total", "loss", "avg_loss",
                                                                       "eta", "error")}})
    return 0


def cmd_files(args) -> int:
    """A job's files to fetch: {"base": folder, "files": [{"path" under base, "size", "mtime"}]}. --what picks logs
    (default), probes, samples, maps (the training_maps folder), loras, best or all; --step keeps that step's images
    and LoRA."""
    if getattr(args, "tests", None):
        if args.name or args.what or args.step is not None:
            raise Refused("--tests cannot be combined with a job, --what or --step")
        d = test_dir(args.tests)
        files = []
        for p in sorted(d.rglob("*")):
            if p.is_file() and not p.is_symlink() and d.resolve() in p.resolve().parents:
                st = p.stat()
                files.append({"path": p.relative_to(d).as_posix(), "size": st.st_size, "mtime": int(st.st_mtime)})
        show({"base": str(d.resolve()), "files": files})
        return 0
    d = job_dir(args.name)
    tag = f"{args.step:06d}" if args.step is not None else None
    what = set(args.what or ["logs"])
    if "tree" in what:  # every file of the run but its resume states (the check before a destroy)
        if what != {"tree"}:
            raise Refused("--what tree cannot be combined with other kinds")
        show({"base": str(d.parent.resolve()), "files": tree_listing(d)})
        return 0
    picked: list[Path] = []
    if what & {"logs", "all"}:  # sub-folders too: a race's race.json, a soup's soup.json (the WebUI's job_logs)
        picked += sorted(p for pattern in ("*", "*/*") for p in d.glob(pattern)
                         if p.is_file() and p.suffix.lower() in LOG_SUFFIXES)
    for kind in ("probes", "samples"):
        if what & {kind, "all"}:
            picked += [p for p in sorted((d / kind).glob("*")) if p.suffix.lower()
                       in (SAMPLE_SUFFIXES if kind == "samples" else IMAGE_SUFFIXES)
                       and (tag is None or tag in p.name)]
    if what & {"maps", "all"}:  # training maps: the picture crops, probes.json and maps.jsonl (all captures, any --step)
        picked += sorted(p for p in (d / "training_maps").glob("*") if p.is_file())
    state_files = set()
    if "states" in what:
        states = []
        for folder in d.glob("state_*"):
            if not re.fullmatch(r"state_\d+", folder.name) or folder.is_symlink() or not folder.is_dir():
                continue
            state, lora = folder / "train_state.pt", folder / "lora.safetensors"
            native = folder / "adapter_native.safetensors"  # a DeLoRA / PSOFT / HRA state's own tensors: carried
            if (state.is_file() and lora.is_file() and not state.is_symlink() and not lora.is_symlink()
                    and time.time() - state.stat().st_mtime >= 10):
                states.append((int(folder.name[6:]), state, lora, native))
        if states:
            _, state, lora, native = max(states, key=lambda item: item[0])
            extra = [native] if native.is_file() and not native.is_symlink() else []
            state_files.update((state, lora, *extra))
            picked += [state, lora, *extra]
    loras = sorted(d.glob("*.safetensors"))
    if what & {"loras", "all"}:
        # (--step: the checkpoints of that step, not the LoRA saved at a timestep switch, <job>_switch<n>_<type>_<step>)
        picked += [p for p in loras if tag is None or (tag in p.name and not re.match(
            r"_switch[12]_.+_\d{6}$", lora_stem(p.stem)[len(d.name):] if p.stem.startswith(d.name) else ""))]
    elif "best" in what:  # (a Wan 2.2 A14B best is two files: <job>_best_high_noise / _low_noise)
        # the run's best and each person's (per-person likeness: <job>_best_<person>, the person key letters and
        # digits only, never face / body), only right after the job's own name, so a job called "my_best_model" does
        # not pick its ordinary checkpoints
        picked += [p for p in loras if lora_stem(p.stem).endswith("_best")
                   or (lora_stem(p.stem).startswith(d.name)
                       and (m := re.fullmatch(r"_best_([A-Za-z0-9]+)", lora_stem(p.stem)[len(d.name):])) is not None
                       and m.group(1).lower() not in ("face", "body"))]
    files = []
    for p in dict.fromkeys(picked):
        st = p.stat()
        item = {"path": p.relative_to(d.parent).as_posix(), "size": st.st_size, "mtime": int(st.st_mtime)}
        if p in state_files:
            item["sha256"] = sha256_file(p)
        files.append(item)
    show({"base": str(d.parent.resolve()), "files": files})
    return 0


def lora_stem(stem: str) -> str:
    """A LoRA file's stem without an expert pair's _high_noise / _low_noise (rulztrainer.ckptnames.split_expert; read
    here too, for an install whose trainer predates it)."""
    try:
        from rulztrainer.ckptnames import split_expert
    except Exception:  # noqa: BLE001
        return re.sub(r"_(high|low)_noise$", "", stem)
    return split_expert(stem)[0]


# ---------------------------------------------------------------- act

TEST_FINAL = {"refused", "done", "stopped", "failed"}


def tests_root():
    root = OUTPUT / "_tests"
    if root.is_symlink() or not root.resolve().is_relative_to(OUTPUT.resolve()):
        raise Refused("Tests folder is outside output")
    return root


def test_dir(test_id, must_exist=True):
    if not isinstance(test_id, str) or not re.fullmatch(r"[a-z0-9-]+", test_id):
        raise Refused(f"Bad test_id: {test_id!r}")
    d = tests_root() / test_id
    if d.is_symlink() or (must_exist and not d.is_dir()):
        raise Refused(f"No test named {test_id!r}")
    return d


def test_status(d):
    status = read_json(d / "status.json") or {}
    if status.get("state") not in TEST_FINAL:
        pid = status.get("pid")
        if (pid is None and time.time() - d.stat().st_mtime > 120) or (
                pid is not None and live_process(pid, created=status.get("pid_created")) is None):
            status = dict(status, state="failed", error="Test process is no longer running")
    return status


def running_tests():
    root = tests_root()
    active = []
    for d in root.iterdir() if root.is_dir() else ():
        if d.is_dir() and not d.is_symlink():
            status = test_status(d)
            if status.get("state") not in TEST_FINAL:
                active.append((d, status))
    return active


def cmd_test_start(args):
    try:
        spec = json.loads(base64.b64decode(SENT_CONFIG).decode("utf-8") if SENT_CONFIG else sys.stdin.read())
    except (ValueError, UnicodeError) as e:
        raise Refused(f"Invalid spec JSON: {e}")
    if not isinstance(spec, dict):
        raise Refused("Spec must be a JSON object")
    refuse_past_limit()
    if spec.get("test_id") is not None:
        test_dir(spec["test_id"], must_exist=False)
    lock = hold_lock(OUTPUT / "_test-start.lock")
    if lock is None:
        raise Refused("Another test start is in progress")
    with lock, CleanupGuard("test-start"):
        return start_test_locked(spec, bool(getattr(args, "keep_done", False)))


def start_test_locked(spec, keep=False):
    """Make and start a test. `keep` (--keep-done, a workflow's): the same id may be started again: one that is done stays
    as it is, one that ended before goes on, and the pictures it finished are kept."""
    if job_process() is not None:
        # Training can use auxiliary GPUs dynamically, including auto placement.
        raise Refused("A training job is running; its GPU use cannot be determined safely")
    test_id = spec.get("test_id")
    d = test_dir(test_id, must_exist=False) if test_id else None
    for other, status in running_tests():
        if other == d:
            show({"test_id": test_id, "state": status.get("state")})
            return 0
        raise Refused(f"Test {other.name} is already running")
    if d is not None and d.exists():
        status = read_json(d / "status.json") or {}
        if keep and status.get("state") == "done":
            show({"test_id": test_id, "state": "done"})
            return 0
        if keep:
            (d / "STOP").unlink(missing_ok=True)
            status.update(error=None, reason=None)
        elif status.get("state") in TEST_FINAL:
            raise Refused(f"Test {test_id} already ran")
        status.update(state="queued", pid=None, pid_created=None)
        write_json(d / "status.json", status)
    else:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "spec.json"
            path.write_text(json.dumps(spec), encoding="utf-8")
            result = subprocess.run([sys.executable, "-m", "rulztrainer.loratest", "new", "--spec", str(path)],
                                    capture_output=True, text=True)
        if result.returncode:
            raise Refused((result.stderr or result.stdout or "Could not create test").strip())
        test_id = result.stdout.strip()
        d = test_dir(test_id)
    try:
        with (d / "run.log").open("ab") as log:
            proc = subprocess.Popen([sys.executable, "-m", "rulztrainer.loratest", "run", str(d),
                                     *(["--keep-done"] if keep else [])],
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        status = read_json(d / "status.json") or {}
        if status.get("pid") is None and status.get("state") not in TEST_FINAL:
            import psutil
            try:
                created = psutil.Process(proc.pid).create_time()
            except psutil.Error:
                created = None
            status.update(pid=proc.pid, pid_created=created)
            write_json(d / "status.json", status)
    except OSError as e:
        raise Refused(f"Could not start test: {e}")
    show({"test_id": test_id, "state": "queued"})
    return 0


def cmd_test_status(args):
    if args.test_id:
        show(test_status(test_dir(args.test_id)))
    else:
        root = tests_root()
        dirs = [p for p in root.iterdir() if p.is_dir() and not p.is_symlink()] if root.is_dir() else []
        entries = [(d, test_status(d), read_json(d / "spec.json") or {}) for d in dirs]
        entries.sort(key=lambda e: (e[1].get("started") or e[2].get("created") or e[0].name, e[0].name), reverse=True)
        show({"tests": [status for _, status, _ in entries]})
    return 0


def cmd_test_stop(args):
    d = test_dir(args.test_id)
    (d / "STOP").touch()
    show({"test_id": args.test_id, "stopping": True})
    return 0


def parse_overrides(items: list[str]) -> dict:
    """KEY=VALUE pairs, the value JSON when it parses (like rulztrainer.train --set)."""
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise Refused(f"Not KEY=VALUE: {item!r}")
        try:
            out[key] = json.loads(value)
        except ValueError:
            out[key] = value
    return out


def base_config(args):
    """The config a new run starts from: a local file sent along, or an earlier job's."""
    from rulztrainer.config import TrainConfig

    if SENT_CONFIG:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.yaml"
            path.write_bytes(base64.b64decode(SENT_CONFIG))
            return TrainConfig.load_report(path)[0]
    if args.base:
        return TrainConfig.load_report(job_dir(args.base) / "config.yaml")[0]
    raise Refused("Say what to start from: --from JOB or --config FILE.")


def race_rows(data: dict, wanted: list[str]) -> dict:
    """A race's config narrowed to the named configurations, for a race split over several machines: two or more
    stay a race among themselves, one alone becomes a plain run with that row's settings (the trainer's own
    variant_configs, so its values are read the way the race reads them)."""
    from rulztrainer.config import TrainConfig

    rows = data.get("race_configs") or []
    named = {str(row.get("name") or f"c{i + 1}"): row for i, row in enumerate(rows)}
    missing = [n for n in wanted if n not in named]
    if not data.get("race") or missing or not wanted:
        raise Refused(f"No race configuration named {', '.join(missing) or '(none given)'}: this config has "
                      f"{', '.join(named) if data.get('race') and named else 'no race'}.")
    if data.get("race_follow"):
        raise Refused("A relay (race_follow) continues every configuration from each round's winner: it can't be "
                      "split over machines.")
    picked = [dict(named[n], name=n) for n in wanted]
    if len(picked) > 1:
        return dict(data, race_configs=picked)
    from rulztrainer import race

    return race.variant_configs(TrainConfig.from_dict(dict(data, race_configs=picked)))[0][1].to_dict()


def moved_aside_name(job_dir: Path) -> Path:
    """Where start --overwrite moves an earlier run's folder: <job>_replaced_<date-time> beside it (a number added if
    that is taken too), so the new run starts in an empty folder and the old run's files stay readable."""
    base = job_dir.with_name(f"{job_dir.name}_replaced_{time.strftime('%Y%m%d-%H%M%S')}")
    out, n = base, 2
    while out.exists():
        out, n = base.with_name(f"{base.name}_{n}"), n + 1
    return out


def knows_ignored_areas() -> bool:
    """Does the install here know the parts of a photo that are painted over (ignored areas)? This script is the sender's
    own copy, so it can say it of an install that is older than them."""
    return Path("rulztrainer/ignoremask.py").is_file()


def has_ignored_areas(folder) -> bool:
    """Whether a dataset folder holds masks of ignored areas (ignoremask.any_masks, which an older install lacks)."""
    return any(n.lower().endswith(".mask") and not n.startswith(".")
               for _, _, names in os.walk(Path(folder) / "ignore_masks") for n in names)


def cmd_start(args) -> int:
    """Queue a run. The checks of the WebUI's queue_run, the trainer's own validate, and refusing to overwrite an
    earlier run's folder."""
    refuse_past_limit()
    active_tests = running_tests()
    if active_tests:
        raise Refused(f"Test {active_tests[0][0].name} is already running")
    from rulztrainer.config import TrainConfig, apply_preset

    data = base_config(args).to_dict()
    before = dict(data)
    if args.preset:
        data = apply_preset(data, args.preset)
    data.update(parse_overrides(args.set))
    if args.race_rows:
        try:
            data = race_rows(data, [n for n in args.race_rows.split(",") if n])
        except (TypeError, ValueError) as e:
            raise Refused(f"A setting is invalid: {e}") from e
    data["job_name"] = args.job
    try:
        cfg = TrainConfig.from_dict(data)
        cfg.validate()  # what the trainer checks first, a race's own checks included
    except (TypeError, ValueError) as e:
        raise Refused(f"A setting is invalid: {e}") from e
    q = queue()
    active = running_dir()
    taken = {e["job"] for e in q.snapshot()["waiting"]} | ({active.name} if active is not None else set())
    try:  # an install from before runplan.py: its WebUI starts into any folder, so the old rule (no folder) stays
        from rulztrainer import runplan
    except ImportError:
        runplan = None
    if (runplan.name_in(cfg.job_name, taken) if hasattr(runplan, "name_in") else cfg.job_name in taken):
        free = f" ({runplan.next_free_name(cfg.job_name, taken, cfg.output_dir)!r} is free)" if runplan else ""
        raise Refused(f"Job name {cfg.job_name!r} is already running or queued{free}.")
    if runplan is None:
        if cfg.job_dir().exists() and not args.overwrite:
            raise Refused(f"{cfg.job_dir()} already exists: pick a new job name, or --overwrite to replace that run.")
        aside = None
    else:
        # the WebUI refuses to start a new run in a folder that holds an earlier run's output (a folder whose run
        # saved nothing is free, and so is carrying that run on from its own state); --overwrite moves the earlier
        # run's folder aside first, so nothing of it is written over. ("already exists": rulz_fleet.py tries another
        # instance on it.)
        free = runplan.job_name_taken(cfg.job_name, cfg.output_dir, cfg.resume_state, taken)
        if free is not None and not args.overwrite:
            raise Refused(f"{cfg.job_dir()} already exists and holds an earlier run's files: pick a new job name "
                          f"({free!r} is free), or --overwrite to move that run's folder aside and start afresh.")
        aside = cfg.job_dir() if free is not None else None
    if not knows_ignored_areas():  # it would train the painted parts without a word, however the run got here
        painted = [Path(sp.path).name for sp in cfg.dataset_specs() if sp.path and has_ignored_areas(sp.path)]
        if painted or args.ignored_areas:
            raise Refused(f"{', '.join(dict.fromkeys(painted)) or 'A dataset of this run'} has pictures with ignored "
                          "areas, and the RulZ AI Trainer on this instance is too old to know them: it would train the "
                          "painted parts too. Update it first (GPUs, Update).")
    missing = [sp.path or "(none picked)" for sp in cfg.dataset_specs() if not sp.path or not Path(sp.path).is_dir()]
    if missing:
        raise Refused(f"Dataset folder not found: {', '.join(missing)}")
    reg = getattr(cfg, "reg_dir", "")  # (an install from before the regularisation dataset has no such setting)
    if reg and not Path(reg).is_dir():
        raise Refused(f"Regularisation folder not found: {reg}")
    plan = {"job": cfg.job_name, "arch": cfg.arch_name(), "steps": cfg.steps,
            "datasets": [sp.path for sp in cfg.dataset_specs()],
            "changed": {k: [before.get(k), v] for k, v in cfg.to_dict().items()
                        if before.get(k) != v and k != "job_name"}}
    if aside is not None:
        plan["moved_aside"] = str(moved_aside_name(aside))
    if args.dry_run:
        show(dict(plan, dry_run=True, job_running=active is not None, queue=queue_view()))
        return 0
    if aside is not None:
        try:
            aside.rename(plan["moved_aside"])
        except OSError as e:  # a file of it is open, no permission: nothing was moved and nothing is queued
            raise Refused(f"Could not move the earlier run's folder {aside} aside ({e}): nothing was queued. Pick a "
                          f"new job name, or close what is reading that folder.") from e
    try:
        if args.resume_queue:
            q.set_paused(False)
        # the duplicate check is made inside the queue's own lock (cmd_start's own check above is not: two starts
        # that overlap could both pass it); an install from before that option is left with the check above
        extra = {"refuse_duplicate": True} if "refuse_duplicate" in inspect.signature(q.add).parameters else {}
        try:
            with CleanupGuard("start"):  # a deletion of downloaded models keeps what the queued runs need
                entry = q.add(cfg.to_dict(), label=cfg.arch_name(), **extra)
        except ValueError as e:  # train_queue.DuplicateJob
            raise Refused(f"Job name {cfg.job_name!r} is already running or queued.") from e
    except BaseException:  # not queued after all: the earlier run goes back under its name
        if aside is not None and not aside.exists():
            try:
                Path(plan["moved_aside"]).rename(aside)
            except OSError:
                pass
        raise
    return report_start(q, entry, plan, active is not None)


def report_start(q, entry: dict, plan: dict, busy: bool) -> int:
    """Say what became of a queued run: it started, it failed to start, or why it is still waiting."""
    plan = dict(plan, id=entry["id"])
    if not webui_running():
        show(dict(plan, state="queued", note="The WebUI is not running, so nothing starts this run: "
                                             "supervisorctl restart rulztrainer"))
        return 1
    deadline = time.time() + START_WAIT
    while not busy and time.time() < deadline:
        snap = q.snapshot()
        done = next((r for r in snap["recent"] if r["id"] == entry["id"]), None)
        if done is not None:  # first: a run that fails to start also leaves the queue paused, with this run waiting
            ok = "started" in done
            show(dict(plan, state="running" if ok else "failed", message=done.get("message")))
            return 0 if ok else 1
        if snap["paused"]:
            break
        time.sleep(0.5)
    snap = q.snapshot()
    note = ("The queue is paused: queue resume starts it." if snap["paused"]
            else "It starts when the runs ahead of it end." if busy else "The WebUI has not picked it up yet.")
    show(dict(plan, state="queued", paused=snap["paused"], position=len(snap["waiting"]), note=note))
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


def cmd_stop(args) -> int:
    data = read_json(JOB_FILE) or {}  # one read: the process and the folder of the same job
    proc = live_process(data.get("pid"), data.get("create_time")) if data.get("pid") is not None else None
    current = Path(data["job_dir"]) if data.get("job_dir") and Path(data["job_dir"]).is_dir() else None
    if proc is None or current is None:
        raise Refused("No job running.")
    if args.job and current.name != args.job:  # the run meant has ended and the queue went on: touch nothing
        raise Refused(f"{args.job!r} is not the running job ({current.name!r} is): nothing was stopped.")
    if not args.kill:
        (current / "STOP").touch()
        show({"job": current.name, "state": "stopping",
              "note": "The trainer saves the LoRA after the current step, then ends."})
        return 0
    q = queue()
    if q.snapshot()["waiting"]:  # as the WebUI's Kill: stopping everything, so the queued runs wait for a resume
        q.set_paused(True)  # (before the kill: else the WebUI could start the next run in between)
    kill_tree(proc)
    show({"job": current.name, "state": "killed", "note": "No final save.", "queue": queue_view()})
    return 0


# rulztrainer/livereq.py's files and answers (this script also runs beside an older trainer, which has no such module)
ASK_FILES = {"save": "SAVE_NOW", "sample": "SAMPLE_NOW"}
ASKED = {"save": "The LoRA will be saved after the current step.",
         "sample": "The samples will be rendered after the current step."}
ASKED_FINETUNE = "The fine-tune will be saved at the end of its cycle, when every window has trained alike."


def cmd_ask(args) -> int:
    """Save now / Sample now of the run going here. The trainer says in its status which of them it takes; one that says
    nothing (still loading, past its last step, or an older version that would never look) is refused."""
    data = read_json(JOB_FILE) or {}  # one read, as cmd_stop
    proc = live_process(data.get("pid"), data.get("create_time")) if data.get("pid") is not None else None
    current = Path(data["job_dir"]) if data.get("job_dir") and Path(data["job_dir"]).is_dir() else None
    if proc is None or current is None:
        raise Refused("No job running.")
    if args.job and current.name != args.job:
        raise Refused(f"{args.job!r} is not the running job ({current.name!r} is): nothing was asked.")
    if (current / "STOP").exists():
        raise Refused("The run is stopping: it saves the LoRA by itself.")
    status = read_json(current / "status.json") or {}
    offered = status.get("requests")
    if not isinstance(offered, dict) or args.what not in offered:
        raise Refused("Only while the run is training its steps, and with a RulZ AI Trainer on the instance that knows "
                      "Save now and Sample now.")
    if offered[args.what]:
        raise Refused(str(offered[args.what]))
    (current / ASK_FILES[args.what]).touch()
    show({"job": current.name, "asked": args.what,
          "note": ASKED_FINETUNE if args.what == "save" and status.get("finetune") else ASKED[args.what]})
    return 0


def cmd_queue(args) -> int:
    q = queue()
    if args.action in ("pause", "resume"):
        if args.action == "resume":
            refuse_past_limit()
        q.set_paused(args.action == "pause")
    elif args.action == "remove" and (not args.id or not q.remove(args.id)):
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


def update_source(branch: str = "") -> tuple[str, str, bool]:
    """Where the newest RulzTrainer comes from, and whether this folder is a checkout (its HEAD names a commit):
    the checkout's own origin and branch, else provision.sh's (RULZ_REPO, RULZ_BRANCH, or their defaults)."""
    env = container_env()
    info = install_info()
    checkout = bool(info.get("commit"))
    origin = git("remote", "get-url", "origin", check=False, timeout=15) if Path(".git").is_dir() else ""
    url = origin or env.get("RULZ_REPO") or DEFAULT_REPO
    return url, branch or info.get("branch") or env.get("RULZ_BRANCH") or DEFAULT_BRANCH, checkout


def update_plan(branch: str = "") -> dict:
    """Fetch the newest RulzTrainer and say what an update to it would change. A folder that is no checkout (a
    Docker image's copy) gets a .git of its own for the fetch; its files stay as they are until the update."""
    url, branch, checkout = update_source(branch)
    if not Path(".git").is_dir():
        git("init", "--quiet")
    if not git("remote", "get-url", "origin", check=False, timeout=15):
        git("remote", "add", "origin", url)
    git("fetch", "--quiet", "--no-tags", "origin", f"+refs/heads/{branch}:refs/remotes/origin/{branch}")
    target = f"origin/{branch}"
    current = install_info()
    latest = {"version": trainer_version(git("show", f"{target}:rulztrainer/__init__.py", check=False)),
              "commit": git("rev-parse", "--short=10", target)}
    plan = {"checkout": checkout, "repo": public_url(url), "branch": branch, "current": current,
            "latest": {k: v for k, v in latest.items() if v}, "behind": None, "ahead": None, "up_to_date": False,
            "changed": [], "changed_count": 0, "installs": True}
    if checkout:
        ahead, behind = (int(n) for n in git("rev-list", "--left-right", "--count", f"HEAD...{target}").split())
        changed = [n for n in git("diff", "--name-only", "-z", "HEAD").split("\0") if n.strip()]
        # files here that git does not track (a sync's new file, an ignored one) but the newest release brings:
        # the update writes over them
        tracked = set(git("ls-files", "-z").split("\0"))
        changed += [n for n in git("ls-tree", "-r", "--name-only", "-z", target).split("\0")
                    if n and n not in tracked and Path(n).exists()]
        plan.update(ahead=ahead, behind=behind, changed=changed[:40], changed_count=len(changed),
                    up_to_date=git("rev-parse", "HEAD") == git("rev-parse", target),
                    installs=bool(git("diff", "--name-only", "HEAD", target, "--", *INSTALL_FILES)))
    active = running_dir()
    plan.update(job_running=active is not None, job=active.name if active is not None else None)
    return plan


def copy_service_files(log) -> bool:
    """The WebUI's supervisor files where provision.sh put them, when the update changed them. True when it did."""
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


class CleanupGuard:
    """Hold the model cleanup lock (rulztrainer.modelstore) around a start's check + announce, so a deletion of
    downloaded models on this rental never runs beside it. A deletion under way is waited for (up to
    modelstore.AUTO_WAIT seconds, said on stderr), then the start is refused. An install from before modelstore has no
    deletion to wait for: nothing is held. activity=True: the work itself holds models (an upload's file-done hashing
    and renaming a sent file): it is registered as modelstore.activity for as long as it lasts, so a deletion is
    refused until it ends (the lock itself is held only while it registers)."""

    def __init__(self, what: str, activity: bool = False):
        self.what = what
        self.activity = activity
        self.guard = None

    def _make(self, modelstore, wait: float):
        if self.activity and hasattr(modelstore, "activity"):
            return modelstore.activity(f"{self.what} (rulz_agent)", wait=wait, patient=True)
        return modelstore.start_guard(wait=wait, patient=True)

    def __enter__(self):
        try:
            from rulztrainer import modelstore
        except ImportError:
            return self
        try:
            self.guard = self._make(modelstore, 2.0)  # a start or the WebUI's queue tick holds it briefly
            self.guard.__enter__()
        except modelstore.CleanupBusy:
            if modelstore.cleanup_running():
                print(f"[{self.what}] downloaded models are being deleted on this machine: waiting for that to end "
                      f"(up to {modelstore.AUTO_WAIT / 60:.0f} min)", file=sys.stderr, flush=True)
            try:
                self.guard = self._make(modelstore, modelstore.AUTO_WAIT)
                self.guard.__enter__()
            except modelstore.CleanupBusy:
                self.guard = None
                raise Refused(f"Not started: {modelstore.busy_message()}") from None
        return self

    def __exit__(self, *exc):
        if self.guard is not None:
            self.guard.__exit__(*exc)
            self.guard = None
        return False


def supervisorctl() -> list[str] | None:
    """The command that restarts the WebUI's service (vast.ai's images run it under supervisor), or None."""
    found = shutil.which("supervisorctl") or next(
        (p for p in ("/usr/local/bin/supervisorctl", "/usr/bin/supervisorctl", "/venv/main/bin/supervisorctl")
         if os.access(p, os.X_OK)), None)  # vast.ai's images pip-install it into /usr/local/bin
    return [found] if found else None


def hold_queue():
    """Pause the WebUI's own queue while the code changes under it (a waiting run would start on new code with old
    packages); returns how to put it back as it was. Never fails an update: no queue, nothing to hold."""
    try:
        q = queue()
        was = bool(q.snapshot()["paused"])
        q.set_paused(True)
    except Exception:  # noqa: BLE001  (an old or broken install: the update goes on without)
        return lambda: None

    def restore() -> None:
        try:
            q.set_paused(was)
        except Exception:  # noqa: BLE001
            pass

    return restore


def tail(path: Path, lines: int = 12) -> str:
    return "\n".join(read_text(path).strip().splitlines()[-lines:])


def run_update(plan: dict, reinstall: bool = False) -> int:
    """Put the newest code in place, install the requirements when they changed, renew the supervisor files, and
    restart the WebUI on the new code. A dropped ssh connection does not stop it half way: it goes on, and its
    record (output/_update.json, the log next to it) says how it ended."""
    for name in ("SIGHUP", "SIGPIPE"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_IGN)
    me = live_process(os.getpid())
    record = {"state": "running", "pid": os.getpid(), "pid_created": me.create_time() if me else None,
              "started": round(time.time(), 1), "branch": plan["branch"], "from": plan["current"],
              "to": plan["latest"], "steps": []}
    write_json(UPDATE_STATE, record)
    restarted, note = False, ""
    restore_queue = hold_queue()
    with open(UPDATE_LOG, "w", encoding="utf-8") as log:
        def step(name: str, cmd: list[str], fatal: bool = True) -> bool:
            log.write(f"== {name}: {' '.join(cmd)}\n")
            log.flush()
            done = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            log.flush()
            record["steps"].append(name)
            if done.returncode != 0 and fatal:
                raise UpdateFailed(f"{name} failed (exit {done.returncode}):\n{tail(UPDATE_LOG)}")
            return done.returncode == 0

        try:
            step("code", ["git", "checkout", "--quiet", "--force", "-B", plan["branch"], f"origin/{plan['branch']}"])
            if plan.get("installs") or reinstall:
                step("requirements", list(INSTALL_COMMAND))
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
        finally:
            restore_queue()
    record.update(state="done", ended=round(time.time(), 1), to=install_info(), restarted=restarted,
                  installed="requirements" in record["steps"], note=note or None)
    write_json(UPDATE_STATE, record)
    show(record)
    return 0


def cmd_update(args) -> int:
    """Bring this install to the newest RulzTrainer (the branch it was cloned from, app/rulz-trainer by default) and
    restart the WebUI on it. --check only says what would change. Refuses while a run goes (--force), and when files
    were changed here, by rulz_remote.py sync say (--discard replaces them with the newest release's)."""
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
        raise Refused(f"{plan['job']} is running: an update changes the code under it. Wait for it to end, stop it, "
                      "or --force.")
    if plan["changed_count"] and not args.discard:
        names = ", ".join(plan["changed"][:5]) + (", ..." if plan["changed_count"] > 5 else "")
        raise Refused(f"{plan['changed_count']} file(s) changed here since the last update ({names}), by "
                      "rulz_remote.py sync perhaps: --discard replaces them with the newest release's.")
    if plan["up_to_date"] and not plan["changed_count"] and not args.reinstall and not plan["unfinished"]:
        show(dict(plan, state="current", note=f"Already the newest RulZ AI Trainer "
                                              f"({plan['current'].get('version') or plan['current'].get('commit')})."))
        return 0
    return run_update(plan, args.reinstall)


def portal_entry(text: str, config: str = "") -> tuple[int, str]:
    """The Instance Portal's port and path for RulzTrainer: /etc/portal.yaml, else PORTAL_CONFIG
    (host:external:internal:path:name entries split by |), else the template's 7870."""
    try:
        import yaml

        apps = (yaml.safe_load(text or "") or {}).get("applications") or {}
    except Exception:  # noqa: BLE001  (no yaml, or not the file expected: the other sources)
        apps = {}
    for key, app in apps.items() if isinstance(apps, dict) else ():
        if isinstance(app, dict) and "rulztrainer" in f"{key} {app.get('name') or ''}".lower():
            try:
                return int(app.get("external_port")), str(app.get("open_path") or "/")
            except (TypeError, ValueError):
                break
    for entry in (config or "").split("|"):
        parts = entry.split(":")
        if len(parts) >= 5 and "rulztrainer" in parts[4].lower() and parts[1].isdigit():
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
WATCH_CONF = Path("/etc/supervisor/conf.d/rulz-watch.conf")
WATCH_PROGRAM_NAME = "rulz-watch"
WATCH_START_WAIT = 6.0  # seconds arm waits to see the program write its pid
# the boot timer of the machine's own start command (contract section 14). This program is piped to the instance on its
# own, so these repeat rulz_boot.py's FOLDER and MARK (a test holds them equal)
BOOT_DIR = Path("/root/.rulz-boot")
BOOT_MARK = ".rulz-boot"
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
    with CleanupGuard("file-state", activity=True):  # (it may cut back a .part: no deletion beside it)
        return file_state(args)


def file_state(args) -> int:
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
    exit 1); a part of the wrong length is refused and kept. Registered as model work for its whole length (hashing a
    large file leaves the part's time alone): no deletion of downloaded models runs beside it."""
    with CleanupGuard("file-done", activity=True):
        return file_done(args)


def file_done(args) -> int:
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
                    f.unlink(missing_ok=True)  # its size is right: a later Send would take it for sent and end here again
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
state "expired": the PC asks for a fresh address and starts it again.
A file lent by Google Drive has one form of address (lent_address_ok), at most 8 connections, and an end of its own: a
file that is not shared (any more) answers 200 with a web page, so for that address a page, a 401, 403 or 404 is
"withheld". It is seen before a byte is written: what has arrived stays, and the PC lends the file again. The id in that
address is as good as the address, so no text here names it."""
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
LENT_CONNECTIONS = 8  # for a file lent by Google Drive
TRIES = 6
ALLOW_LOOPBACK = False  # tests only
SLEEP = time.sleep
LOOPBACK = ("127.0.0.1", "localhost", "[::1]", "::1")
# rulz_drive.lent_address's one form, nothing around it and nothing in another order (a test holds the two together)
LENT = re.compile(r"https://drive\.usercontent\.google\.com(?::443)?/download"
                  r"\?id=[A-Za-z0-9_-]{8,200}&export=download&confirm=t")


class Expired(Exception):
    pass


class Withheld(Expired):
    """Google Drive did not hand out a lent file. Ends the download as Expired does, under a name of its own."""


class Failed(Exception):
    pass


def host_allowed(url):
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    if ALLOW_LOOPBACK and host in LOOPBACK and parts.scheme in ("http", "https"):
        return True
    if parts.scheme != "https":
        return False
    if re.fullmatch(r"civitai-delivery-worker-[a-z0-9-]+\.[a-z0-9]+\.r2\.cloudflarestorage\.com", host):
        return True  # Civitai's download bucket: a model link's file (rulztrainer.modellink.R2_HOST)
    return host == "huggingface.co" or host.endswith(".huggingface.co") or host.endswith(".hf.co")


def lent_address_ok(url):
    """The address of a file lent by Google Drive, in exactly the form this app makes it."""
    if not isinstance(url, str):
        return False
    if ALLOW_LOOPBACK:
        url = re.sub(r"^http://127\.0\.0\.1:[0-9]+/", "https://drive.usercontent.google.com/", url)
    return LENT.fullmatch(url) is not None


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


OPENER = urllib.request.build_opener(NoRedirect)


def scrub(text):
    return re.sub(r"https?://\S+", "<address>", str(text))[:300]


def replace(src, dst):
    """os.replace, waited out while another process has dst open: Windows refuses to replace an open file (fetch-state
    reading the state file), and the reader lets go in a moment."""
    for attempt in range(40):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 39:
                raise
            SLEEP(0.025)


def is_page(headers):
    """The answer is a web page (Google's way to say no, whatever the status): never a file this app lends."""
    return ((headers.get("Content-Type") if headers else None) or "").split(";")[0].strip().lower() == "text/html"


def open_url(url, headers=None, timeout=60):
    """GET with redirects followed by hand, each hop host-checked: from a lent address to a lent address only, and from
    the other hosts never to one. Returns (response, final address). Withheld: Google's no to a lent address."""
    lent = lent_address_ok(url)
    allowed = lent_address_ok if lent else host_allowed
    for _ in range(8):
        if not allowed(url):
            raise Failed("The address leads to a host that is not allowed.")
        try:
            resp = OPENER.open(urllib.request.Request(url, headers=headers or {}), timeout=timeout)
            if lent and is_page(resp.headers):
                resp.close()
                raise Withheld("Google did not hand out the file.")
            return resp, url
        except urllib.error.HTTPError as e:
            where = e.headers.get("Location") if e.headers else None
            code, page = e.code, is_page(e.headers)
            e.close()
            if code in (301, 302, 303, 307, 308) and where:
                where = urllib.parse.urljoin(url, where)
                if not (lent and page) or lent_address_ok(where):  # (a page that leads to a sign-in is a no)
                    url = where
                    continue
            if lent and (page or code in (401, 403, 404)):
                raise Withheld("Google did not hand out the file.")
            if code in (401, 403):
                raise Expired("The address has expired.")
            raise Failed("HTTP error %s" % code)
    raise Failed("Too many redirects.")


def probe(url):
    """The first look: one byte of the file. For a lent address a dropped or late answer is asked again, as a range is
    (a new address means another copy in the user's Drive)."""
    tries = TRIES if lent_address_ok(url) else 1
    for attempt in range(tries):
        try:
            return open_url(url, {"Range": "bytes=0-0"})
        except Expired:
            raise
        except Exception:
            if attempt == tries - 1:
                raise
            SLEEP(min(30, 2 ** attempt))


def error_text(e, url):
    """What the state file says of an error. http.client's own can hold the path of the address, so for a lent one only
    this program's words and the system's are used."""
    if isinstance(e, Failed) or not lent_address_ok(url):
        return scrub(e) or type(e).__name__
    said = getattr(e, "strerror", None)
    return said[:300] if isinstance(said, str) and said else type(e).__name__


class Progress:
    def __init__(self, job, size):
        self.job, self.size, self.done = job, size, 0
        self.lock, self.last, self.started = threading.Lock(), 0.0, time.time()
        self.writing = threading.Lock()  # one writer of the state file at a time: the workers share its .tmp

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
            replace(tmp, self.job["state"])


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

    most = LENT_CONNECTIONS if lent_address_ok(url) else CONNECTIONS
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(min(most, max(1, len(todo))))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    os.close(fd)
    os.close(mfd)
    if errors:
        raise next((e for e in errors if isinstance(e, Withheld)), errors[0])


def ceil_div(a, b):
    return -(-a // b)


def single(url, part, size, progress):
    resp, _ = open_url(url)
    with resp:
        # opening the part empties it, so an answer that is not the lent file for sure is refused before that
        if lent_address_ok(url) and resp.headers.get("Content-Length") != str(size):
            raise Failed("Google's answer is not the file.")
        with open(part, "wb") as f:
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
            resp, final = probe(url)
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
        replace(part, dest)
        if os.path.exists(mapf):
            os.remove(mapf)
        rec = job["record"]
        os.makedirs(os.path.dirname(rec), exist_ok=True)
        with open(rec + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"path": job["rel"], "size": size, "sha256": job["sha256"].lower(), "tree": False,
                       "at": round(time.time())}, f)
        replace(rec + ".tmp", rec)
        progress.done = size
        progress.write("done", force=True)
        return "done"
    except Withheld as e:
        progress.write("withheld", str(e), force=True)
        return "withheld"
    except Expired:
        progress.write("expired", "The address has expired.", force=True)
        return "expired"
    except Exception as e:
        progress.write("failed", error_text(e, job["url"]), force=True)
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
    try:
        return live_process(pid, created) is not None
    except ImportError:  # no psutil: the pid alone
        try:
            os.kill(int(pid), 0)
            return True
        except (OSError, TypeError, ValueError):
            return False


def fetch_paths(rel: str) -> tuple[Path, Path]:
    key = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:16]
    return FETCH_DIR / f"{key}.json", FETCH_DIR / f"{key}.lock"


def fetch_status(rel: str, size=None, again: bool = True) -> dict:
    """{"dest", "state": none | starting | running | done | failed | expired | withheld (Google Drive did not hand out
    the lent file) | interrupted, "done", "size", "error"}."""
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
            if again:  # it may have written its last state and ended between the read above and the look for it
                return fetch_status(rel, size, again=False)
            state = "interrupted"
    out = {"dest": rel, "state": state, "done": data.get("done") or 0, "size": data.get("size") or size}
    for key in ("error", "speed"):
        if data.get(key) is not None:
            out[key] = data[key]
    return out


SMALL_FETCH = 64 * 1024 * 1024  # bytes: file-fetch waits a moment for a file up to this size
SMALL_FETCH_WAIT = 3.0  # seconds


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
    if not (fetcher.host_allowed(url) or fetcher.lent_address_ok(url)):
        raise Refused("That address is not on an allowed host (huggingface.co, *.huggingface.co, *.hf.co, Civitai's "
                      "R2 bucket) and not a file lent by Google Drive.")
    if sent_complete(rel, size):
        show(fetch_status(rel, size))
        return 0
    state_path, lock_path = fetch_paths(rel)
    lock = hold_lock(lock_path)
    if lock is None:
        show(fetch_status(rel, size))
        return 0
    with lock, CleanupGuard("file-fetch"):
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
    now = fetch_status(rel, size)
    end = time.monotonic() + SMALL_FETCH_WAIT
    while size <= SMALL_FETCH and now["state"] in ("starting", "running") and time.monotonic() < end:
        time.sleep(0.1)  # a small file is here in a moment: said in this answer, not in another connection's
        now = fetch_status(rel, size)
    show(now)
    return 0


def cmd_fetch_state(args) -> int:
    sent_path(args.path)
    show(fetch_status(args.path))
    return 0


# ---------------------------------------------------------------- drive-put: a file or cache pack sent to Google Drive

DRIVE_PROGRAM = r'''#!/usr/bin/env python3
"""Sends one file to an upload session of Google Drive, or each file of a list to its own, detached from the agent that
started it (rulz_agent.py drive-put). The job (file, size, mtime, the session's address, state file), or the list of
them, arrives as one JSON line on stdin: the address is never on a command line, on disk or in a text, because whoever
has it can write to that one upload. There is no other credential here. The file is opened once, compared with the size
and time it had when it was hashed, and sent from that handle in pieces; Google's own answer says where the next piece
starts. What Google holds at the end is checked by the PC, never by this program."""
import concurrent.futures
import http.client
import json
import os
import re
import signal
import ssl
import stat
import sys
import time
import urllib.parse

CHUNK = 64 * 1024 * 1024  # bytes per PUT: a multiple of 256 KiB, as Google asks of every piece but the last
BLOCK = 1024 * 1024
TIMEOUT = 120  # seconds one read or write of the connection may take
STALL = 1800.0  # seconds without one more byte confirmed by Google: then it ends, so it never keeps a rental awake
TOGETHER = 4  # files of a list that go up at the same time
HOST = "www.googleapis.com"
PATH = "/upload/drive/v3/files"
ALLOW_LOOPBACK = False  # tests only
SLEEP = time.sleep
CLOCK = time.monotonic
LOOPBACK = ("127.0.0.1", "localhost", "::1")
RATE = ("rateLimitExceeded", "userRateLimitExceeded")  # a 403 that means "later", as 429 does


class End(Exception):
    """The upload is over: state is what the state file says, reason Google's own word for a refusal."""

    def __init__(self, state, text, reason=""):
        super().__init__(text)
        self.state, self.text, self.reason = state, text, reason


def address_allowed(url):
    """https, exactly www.googleapis.com, below /upload/drive/v3/files."""
    if not isinstance(url, str) or len(url) > 8192 or not re.fullmatch(r"[!-~]+", url):
        return False
    try:
        parts = urllib.parse.urlsplit(url)
        port, host = parts.port, (parts.hostname or "").lower()
    except ValueError:
        return False
    if "@" in parts.netloc or parts.fragment or not (parts.path == PATH or parts.path.startswith(PATH + "/")):
        return False
    if any(bad in parts.path for bad in ("\\", "%", "//", "..")):
        return False
    if ALLOW_LOOPBACK and host in LOOPBACK and parts.scheme in ("http", "https"):
        return True
    return parts.scheme == "https" and host == HOST and port in (None, 443)


def replace(src, dst):
    """os.replace, waited out while another process has dst open (Windows only: drive-state reading it)."""
    for attempt in range(40):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 39:
                raise
            time.sleep(0.025)


def reason_of(body):
    """Google's reason word ("storageQuotaExceeded") of an error answer: letters only, never its text."""
    try:
        word = json.loads(body.decode("utf-8"))["error"]["errors"][0]["reason"]
    except (ValueError, KeyError, TypeError, IndexError, RecursionError):
        return ""
    return word if isinstance(word, str) and re.fullmatch(r"[A-Za-z]{1,60}", word) else ""


class Sender:
    def __init__(self, job):
        self.job, self.size = job, int(job["size"])
        parts = urllib.parse.urlsplit(job["address"])
        self.scheme, self.host, self.port = parts.scheme, parts.hostname, parts.port
        self.target = parts.path + ("?" + parts.query if parts.query else "")
        self.conn, self.file, self.first = None, None, None
        self.best = 0  # the bytes Google has confirmed, and since when there were no more
        self.moved = self.started = CLOCK()
        self.tries, self.written = 0, 0.0
        try:
            self.created = __import__("psutil").Process().create_time()
        except Exception:
            self.created = None

    def write(self, state="running", error=None, reason="", force=False):
        now = time.time()
        if not force and 0 <= now - self.written < 1.0:
            return
        self.written = now
        data = {"path": self.job["path"], "id": self.job["id"], "state": state, "done": self.best, "size": self.size,
                "pid": os.getpid(), "created": self.created, "updated": now, "error": error, "reason": reason,
                "speed": round(self.best / max(1.0, CLOCK() - self.started))}
        tmp = self.job["state"] + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f)
            replace(tmp, self.job["state"])
        except OSError:  # a full disk: the upload itself needs none of it, so only the first and last state must be written
            if force:
                raise

    def tick(self):
        if CLOCK() - self.moved > STALL:
            raise End("stalled", "Google took no more bytes for %d minutes." % (STALL // 60))
        self.write()

    def open(self):
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            self.file = os.fdopen(os.open(self.job["file"], flags), "rb", buffering=0)
        except OSError:
            raise End("changed", "The file is not there any more.")
        self.first = os.fstat(self.file.fileno())
        if (not stat.S_ISREG(self.first.st_mode) or self.first.st_size != self.size
                or int(self.first.st_mtime) != int(self.job["mtime"])):
            raise End("changed", "The file changed after it was hashed.")

    def same(self):
        now = os.fstat(self.file.fileno())
        if (now.st_size, now.st_mtime_ns) != (self.first.st_size, self.first.st_mtime_ns):
            raise End("changed", "The file changed while it was sent.")

    def read(self, count):
        try:
            data = self.file.read(count)
        except OSError:
            raise End("failed", "The file could not be read.")
        if not data:
            raise End("changed", "The file got shorter while it was sent.")
        return data

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def put(self, content_range, start=0, length=0):
        """One PUT of length bytes from start: (status, Range header, reason word). http.client follows no redirect."""
        if self.conn is None:
            if self.scheme == "https":
                self.conn = http.client.HTTPSConnection(self.host, self.port, timeout=TIMEOUT,
                                                        context=ssl.create_default_context())
            else:
                self.conn = http.client.HTTPConnection(self.host, self.port, timeout=TIMEOUT)
        conn = self.conn
        conn.putrequest("PUT", self.target, skip_accept_encoding=True)
        conn.putheader("Content-Length", str(length))
        if content_range:
            conn.putheader("Content-Range", content_range)
        conn.endheaders()
        if length:
            self.file.seek(start)
        while length:
            data = self.read(min(BLOCK, length))
            conn.send(data)
            length -= len(data)
            self.tick()
        answer = conn.getresponse()
        body = answer.read(65536)
        out = answer.status, answer.getheader("Range"), reason_of(body)
        if not answer.isclosed():  # more than any answer of Google's: not read, and the connection not used again
            self.close()
        return out

    def pause(self):
        SLEEP(min(60, 2 ** min(self.tries, 6)))
        self.tries += 1

    def there(self, header):
        """How many bytes a 308's Range header says Google has: none without the header."""
        if not header:
            return 0
        m = re.fullmatch(r"bytes=0-(\d{1,19})", header.strip())
        if not m or int(m.group(1)) >= self.size:
            raise End("failed", "Google's answer names bytes this file does not have.")
        return int(m.group(1)) + 1

    def send(self):
        offset = None  # None: ask Google how much is there (a session may have been begun before this program)
        while True:
            self.tick()
            sent = offset is not None
            try:
                if not sent:
                    status, header, reason = self.put("bytes */%d" % self.size)
                elif self.size == 0:  # an empty file: one PUT with no bytes and no range
                    status, header, reason = self.put("")
                else:
                    self.same()
                    count = min(CHUNK, self.size - offset)
                    status, header, reason = self.put("bytes %d-%d/%d" % (offset, offset + count - 1, self.size),
                                                      offset, count)
            except ssl.SSLCertVerificationError:
                raise End("failed", "The server could not prove that it is Google.")
            except (OSError, http.client.HTTPException):  # dropped, or no answer in time
                self.close()
                self.pause()
                offset = None
                continue
            if status in (200, 201):
                self.best = self.size
                return
            if status == 308:
                offset = self.there(header)
                if offset > self.best:
                    self.best, self.moved, self.tries = offset, CLOCK(), 0
                elif sent:  # a piece that brought nothing on: not again at once
                    self.pause()
                if self.size and offset == self.size:  # all is there but not closed yet: asked again
                    self.pause()
                    offset = None
                continue
            if status in (404, 410):
                raise End("expired", "The upload session is over.")
            if status in (408, 429) or status >= 500 or (status == 403 and reason in RATE):
                self.pause()
                offset = None
                continue
            if status in (401, 403):
                raise End("refused", "Google refused the upload.", reason)
            raise End("failed", "Google answered HTTP %d." % status, reason)


def run(job):
    """Send job["file"]; returns the final state name. The state file says how it went. No text here comes from an
    exception: one could hold the address."""
    sender = Sender(job)
    try:
        if not address_allowed(job["address"]):
            raise End("failed", "That address is not Google Drive's.")
        sender.write(force=True)
        sender.open()
        sender.send()
        state, error, reason = "done", None, ""
    except End as e:
        state, error, reason = e.state, e.text, e.reason
    except Exception as e:
        state, error, reason = "failed", "The upload program failed (%s)." % type(e).__name__, ""
    finally:
        sender.close()
        if sender.file is not None:
            sender.file.close()
    sender.write(state, error, reason, force=True)
    return state


def run_all(jobs):
    """Send the files of a list, TOGETHER at a time, each as run() does; returns their final state names. Every state
    file names this program before the first upload, so that a file whose turn has not come does not look given up."""
    for job in jobs:
        Sender(job).write(force=True)
    with concurrent.futures.ThreadPoolExecutor(TOGETHER) as pool:
        return list(pool.map(run, jobs))


def main():
    for name in ("SIGHUP", "SIGPIPE"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_IGN)
    job = json.loads(sys.stdin.readline())
    states = run_all(job) if isinstance(job, list) else [run(job)]
    return 0 if set(states) == {"done"} else 1


if __name__ == "__main__":
    sys.exit(main())
'''

DRIVE_LOCK = FETCH_DIR / "drive.lock"  # held while a drive-put starts its child, a moment
DRIVE_LOCK_WAIT = 15.0  # seconds
DRIVE_STATE_KEPT = 3600.0  # seconds the state of a finished upload stays: the PC then has Google's own answer
DRIVE_ID = re.compile(r"[A-Za-z0-9_-]{8,200}")  # a Google Drive file id
DRIVE_MANY = 100  # files in one drive-put or drive-state


def drive_job(command: str) -> dict:
    """The JSON object a drive command gets in the sent config. No value of it is repeated in a refusal: one is the
    upload session's address."""
    try:
        job = json.loads(base64.b64decode(SENT_CONFIG).decode("utf-8")) if SENT_CONFIG else None
    except (ValueError, UnicodeError, RecursionError):
        job = None
    if not isinstance(job, dict):
        raise Refused(f"{command} needs its job in the sent config.")
    return job


def drive_rel(d: Path, rel) -> tuple[str, ...]:
    """The parts below job folder d of a path as `files` gives it (<job>/<path>), or a refusal."""
    parts = tuple(rel.split("/")) if isinstance(rel, str) else ()
    if (len(parts) < 2 or parts[0] != d.name or any(p in ("", ".", "..") for p in parts)
            or any(c in rel for c in "\\\0\n\r") or (os.name == "nt" and ":" in rel)
            or rel.startswith(CACHEPACK_DIR.as_posix() + "/")):  # (a job called "output": its state would be a pack's)
        raise Refused(f"Not a file of {d.name}: {str(rel)[:200]!r}")
    return parts[1:]


def drive_file(d: Path, rel) -> Path | None:
    """The file at rel (<job>/<path>) in job folder d; None when it is not there. Refused: a path that leaves the
    folder, and a symbolic link anywhere below it."""
    parts = drive_rel(d, rel)
    root = d.resolve()
    full = root.joinpath(*parts)
    if not no_links_below(root, parts) or not full.resolve().is_relative_to(root):
        raise Refused(f"Not a file of {d.name} (a link): {rel[:200]!r}")
    return full if full.is_file() else None


def drive_pack_rel(name: str, rel) -> None:
    """Refused unless rel is the one path cache-pack-state gives for the pack of dataset `name`."""
    if rel != cachepack_zip(name).as_posix():
        raise Refused(f"Not the cache pack of {name}: {str(rel)[:200]!r}")


def drive_pack_file(name: str, rel) -> Path | None:
    """The finished cache pack of dataset `name`; None when there is none (never packed, removed, being made again).
    Refused: another path, and a symbolic link on the way to it."""
    drive_pack_rel(name, rel)
    root = Path.cwd().resolve()
    parts = cachepack_zip(name).parts
    full = root.joinpath(*parts)
    if not no_links_below(root, parts) or not full.resolve().is_relative_to(root):
        raise Refused(f"Not the cache pack of {name} (a link).")
    return full if full.is_file() and cachepack_status(name)["state"] == "done" else None


def drive_source(args):
    """What a drive command is about, a job or the cache pack of a dataset (--cachepack), exactly one of them: (check,
    find). check(rel) refuses a path that is not its own; find(rel) does too and gives the file, None when it is not
    there."""
    if bool(args.name) == bool(args.cachepack):
        raise Refused(f"{args.command} needs a job's name or --cachepack.")
    if args.cachepack:
        name = unzip_name(args.cachepack)
        return lambda rel: drive_pack_rel(name, rel), lambda rel: drive_pack_file(name, rel)
    d = job_dir(args.name)
    return lambda rel: drive_rel(d, rel), lambda rel: drive_file(d, rel)


def drive_hash(path: Path) -> dict | None:
    """{"size", "mtime", "sha256"} read from one open handle; None when the file changed under it."""
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    h, count = hashlib.sha256(), 0
    with os.fdopen(os.open(path, flags), "rb", buffering=0) as f:
        first = os.fstat(f.fileno())
        while True:
            data = f.read(HASH_BLOCK)
            if not data:
                break
            h.update(data)
            count += len(data)
        last = os.fstat(f.fileno())
    if (first.st_size, first.st_mtime_ns) != (last.st_size, last.st_mtime_ns) or count != first.st_size:
        return None
    return {"size": first.st_size, "mtime": int(first.st_mtime), "sha256": h.hexdigest()}


def cmd_drive_hash(args) -> int:
    """Hash files of a job. In the sent config: {"paths": [<job>/<path>, as `files` gives them]}; with --cachepack the
    pack's path as cache-pack-state gives it. Answers {"files": [{"path", "size", "mtime", "sha256"}], "missing": [paths
    not there any more], "changed": [paths written while they were read]}: every path asked for is in exactly one of the
    three."""
    _, find = drive_source(args)
    paths = drive_job("drive-hash").get("paths")
    if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
        raise Refused("drive-hash needs {paths} in the sent config.")
    out = {"files": [], "missing": [], "changed": []}
    for rel in dict.fromkeys(paths):
        path = find(rel)
        try:
            row = drive_hash(path) if path is not None else None
        except FileNotFoundError:
            path = None
        except OSError as e:
            raise Refused(f"{rel[:200]} cannot be read ({type(e).__name__}).") from None
        if path is None:
            out["missing"].append(rel)
        elif row is None:
            out["changed"].append(rel)
        else:
            out["files"].append({"path": rel, **row})
    show(out)
    return 0


def drive_state_path(rel: str) -> Path:
    # in _fetch, like the unzip's: the watchdog counts an upload that is going as arriving, so it never stops the
    # instance in the middle of one
    return FETCH_DIR / f"drive-{hashlib.sha1(('drive:' + rel).encode('utf-8', 'surrogatepass')).hexdigest()[:16]}.json"


def drive_alive(data) -> bool:
    """An upload's state file says it is starting or running, and its program is there."""
    if not isinstance(data, dict) or data.get("state") not in ("starting", "running"):
        return False
    if data.get("pid") is None:
        return time.time() - (data.get("updated") or 0) <= 30
    return pid_running(data["pid"], data.get("created"))


def drive_status(rel: str, again: bool = True) -> dict:
    """{"path", "id" (the Google file the upload is for), "state": none | starting | running | done | expired | refused
    | changed | stalled | failed | interrupted, "done", "size", "error", "reason", "speed"}. "done" says only that
    Google took the last byte: what it holds is for the PC to ask."""
    data = read_json(drive_state_path(rel))
    if not isinstance(data, dict) or data.get("path") != rel:
        return {"path": rel, "id": None, "state": "none", "done": 0, "size": None}
    state = data.get("state")
    if state in ("starting", "running") and not drive_alive(data):
        if again:  # it may have written its last state and ended between the read above and the look for it
            return drive_status(rel, again=False)
        state = "interrupted"
    out = {"path": rel, "id": data.get("id"), "state": state, "done": data.get("done") or 0, "size": data.get("size")}
    for key in ("error", "reason", "speed"):
        if data.get(key):
            out[key] = data[key]
    return out


def drive_running_count() -> int:
    """How many uploads to Google Drive go on now."""
    return sum(drive_alive(read_json(f)) for f in FETCH_DIR.glob("drive-*.json"))


def drive_tidy() -> None:
    """Remove the states of uploads that ended a while ago: a run has thousands of samples, and the watchdog reads every
    file of the folder at each look."""
    for f in FETCH_DIR.glob("drive-*.json"):
        try:
            if time.time() - f.stat().st_mtime > DRIVE_STATE_KEPT and not drive_alive(read_json(f)):
                f.unlink()
        except OSError:
            pass


def drive_list(command: str, rows) -> list:
    """The rows of a drive command that names several files, or a refusal."""
    if not isinstance(rows, list) or not 0 < len(rows) <= DRIVE_MANY:
        raise Refused(f"{command} takes 1 to {DRIVE_MANY} files.")
    return rows


def cmd_drive_put(args) -> int:
    """Start (or find already going) a detached upload of one file of a job, or of a dataset's cache pack (--cachepack),
    to Google Drive. In the sent config: {"path" (<job>/<path>, or cache-pack-state's path of the pack), "size",
    "mtime", "sha256" (all as drive-hash gave them), "id" (the Google file it becomes), "address" (its upload
    session)}; the child gets the address through a pipe. One upload per file at a time: while another one goes, its
    state is the answer (its "id" is another). The same id and address again go on where Google has got to. Answers
    drive-state's shape.
    Several small files at once: {"files": [such an object for each]}, sent by one child; nothing is started when one
    of them is refused. Answers {"files": [drive-state's shape for each, in that order]}."""
    _, find = drive_source(args)
    sent = drive_job("drive-put")
    jobs = drive_list("drive-put", sent["files"]) if "files" in sent else [sent]
    allowed, paths = embedded(DRIVE_PROGRAM, "rulz_drive_put").address_allowed, {}
    for job in jobs:
        size, mtime, sha, fid = (job.get(k) for k in ("size", "mtime", "sha256", "id")) if isinstance(job, dict) else (
            None,) * 4
        if (type(size) is not int or size < 0 or type(mtime) is not int or not isinstance(sha, str)
                or not re.fullmatch(r"[0-9a-f]{64}", sha) or not isinstance(fid, str) or not DRIVE_ID.fullmatch(fid)):
            raise Refused("drive-put needs {path, size, mtime, sha256, id, address} in the sent config.")
        if not allowed(job.get("address")):
            raise Refused("That address is not an upload session of Google Drive (https://www.googleapis.com"
                          "/upload/drive/v3/files).")
        path = find(job.get("path"))
        if job["path"] in paths:
            raise Refused("drive-put takes each file once.")
        paths[job["path"]] = path
    end = time.monotonic() + DRIVE_LOCK_WAIT
    lock = hold_lock(DRIVE_LOCK)
    while lock is None and time.monotonic() < end:
        time.sleep(0.1)
        lock = hold_lock(DRIVE_LOCK)
    if lock is None:
        raise Refused("Another upload is being started right now: try again.")
    with lock:
        children = []
        for job in jobs:
            rel, path = job["path"], paths[job["path"]]
            now = drive_status(rel)
            if now["state"] in ("starting", "running") or (now["state"] == "done" and now["id"] == job["id"]):
                continue
            state_path = drive_state_path(rel)
            begun = {"path": rel, "id": job["id"], "state": "starting", "done": 0, "size": job["size"], "pid": None,
                     "updated": time.time()}
            if path is None:
                write_json(state_path, dict(begun, state="changed", error="The file is not there any more."))
                continue
            write_json(state_path, begun)
            children.append({"path": rel, "file": str(path), "size": job["size"], "mtime": job["mtime"],
                             "id": job["id"], "address": job["address"], "state": str(state_path)})
        if children:
            drive_tidy()
            flags = {"start_new_session": True} if sys.platform != "win32" else {
                "creationflags": getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
            proc = subprocess.Popen([sys.executable, "-c", DRIVE_PROGRAM], stdin=subprocess.PIPE,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True, **flags)
            proc.stdin.write((json.dumps(children if len(children) > 1 else children[0]) + "\n").encode("utf-8"))
            proc.stdin.close()
    if children:
        time.sleep(0.5)

    def look() -> list:
        return [drive_status(rel) for rel in paths]

    now = look()
    end = time.monotonic() + SMALL_FETCH_WAIT
    while (children and sum(job["size"] for job in jobs) <= SMALL_FETCH and time.monotonic() < end
           and any(n["state"] in ("starting", "running") for n in now)):
        time.sleep(0.1)  # a sample is there in a moment: said in this answer, not in another connection's
        now = look()
    show({"files": now} if "files" in sent else now[0])
    return 0


def cmd_drive_state(args) -> int:
    """How an upload of drive-put stands. In the sent config: {"path": as for drive-put}, see drive_status; or {"paths":
    [several]}, which answers {"files": [the same for each, in that order]}."""
    check, _ = drive_source(args)
    sent = drive_job("drive-state")
    rels = drive_list("drive-state", sent["paths"]) if "paths" in sent else [sent.get("path")]
    for rel in rels:
        check(rel)
    now = [drive_status(rel) for rel in rels]
    show({"files": now} if "paths" in sent else now[0])
    return 0


# ---------------------------------------------------------------- dataset-unzip: an hf_zip dataset unpacked here

UNZIP_PROGRAM = r'''#!/usr/bin/env python3
"""Unpacks an hf_zip dataset's zip (downloaded by file-fetch into models/sent) into datasets/<name>, detached from the
agent that started it (rulz_agent.py dataset-unzip). The job (zip, name, password, mark, state file) arrives as one
JSON line on stdin: the password is never on a command line or on disk. It unpacks into datasets/.rulz_incoming/
<name>-<random> with the safety rules of rulztrainer/hfzip.py (the code between the copy marks is the same), writes
the mark (.rulz_upload) into it and renames it to datasets/<name>, which must not exist (a run may be reading a folder
of that name). Then the zip goes. Any failure leaves nothing of the dataset behind."""
import errno
import importlib
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import time
import zipfile
import zlib

PIP_TIMEOUT = 900


# --- copy begins (keep the copy in scripts/vast/rulz_agent.py the same) ---

class ZipRefused(ValueError):
    """A zip that cannot be unpacked; the message is safe to show. kind: zip, password, disk, cancelled, aes, 7z."""

    def __init__(self, message, kind="zip"):
        super().__init__(message)
        self.kind = kind


AES_METHOD = 99
MACOSX = "__MACOSX"
WIN_RESERVED = {"con", "prn", "aux", "nul"} | {"com%d" % i for i in range(1, 10)} | {"lpt%d" % i for i in range(1, 10)}
DISK_MARGIN = 256 * 1024 * 1024
EXTRACT_BLOCK = 1024 * 1024


def member_parts(name, windows=None):
    """The parts of a zip entry's path, [] for one to skip, or ZipRefused for one that could leave the folder."""
    windows = (os.name == "nt") if windows is None else windows
    shown = repr(name[:80])
    if "\0" in name:
        raise ZipRefused("The zip holds a file name with a NUL character (%s): nothing was unpacked." % shown)
    norm = name.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
        raise ZipRefused("The zip holds an absolute path (%s): nothing was unpacked." % shown)
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    for p in parts:
        if p == "..":
            raise ZipRefused("The zip holds a path that leads out of its folder (%s): nothing was unpacked." % shown)
        if ":" in p or any(ord(c) < 32 for c in p):
            raise ZipRefused("The zip holds a file name that is not allowed (%s): nothing was unpacked." % shown)
        if windows and (p.split(".")[0].strip().lower() in WIN_RESERVED or p.endswith((" ", "."))
                        or any(c in '<>"|?*' for c in p)):
            raise ZipRefused("The zip holds a file name Windows cannot use (%s): nothing was unpacked." % shown)
    return parts


def plan_members(infos, windows=None):
    """[(info, parts, is_dir)] of the entries to write: __MACOSX skipped, a single top folder (dotfiles and __MACOSX
    not counted) stripped. ZipRefused for any entry that is not allowed (checked before anything is written)."""
    rows = []
    for info in infos:
        parts = member_parts(info.filename, windows)
        if not parts or parts[0] == MACOSX:
            continue
        mode = (info.external_attr >> 16) & 0o170000
        if mode == 0o120000:
            raise ZipRefused("The zip holds a symbolic link (%r): nothing was unpacked." % info.filename[:80])
        is_dir = info.filename.endswith(("/", "\\")) or mode == 0o040000
        rows.append((info, parts, is_dir))
    tops = set(parts[0] for _, parts, _ in rows if not parts[0].startswith("."))
    if len(tops) == 1:
        top = tops.pop()
        under = [(i, parts, d) for i, parts, d in rows if parts[0] == top]
        if under and all(len(parts) > 1 or d for _, parts, d in under):
            rows = [(i, parts[1:] if parts[0] == top else parts, d) for i, parts, d in rows
                    if not (parts[0] == top and len(parts) == 1)]
    return rows


def open_zip(path):
    """pyzipper's AESZipFile (AES and ZipCrypto) when it is installed, else the standard library's ZipFile."""
    try:
        import pyzipper
        return pyzipper.AESZipFile(path)
    except ImportError:
        return zipfile.ZipFile(path)


def needs_aes(path):
    """True when the zip has AES entries and pyzipper is not installed (the standard library cannot read them)."""
    try:
        import pyzipper  # noqa: F401
        return False
    except ImportError:
        pass
    if is_7z(path):
        return False
    with zipfile.ZipFile(path) as zf:
        return any(i.compress_type == AES_METHOD for i in zf.infolist())


def extract_zip(zip_path, stage, password=None, progress=None, cancel=None, windows=None):
    """Unpack zip_path into the new folder `stage` (it must not exist; its parent must). Every entry is checked before
    anything is written; then the uncompressed size against the free disk; then file by file in 1 MB blocks,
    progress(done_bytes, total_bytes), cancel() -> True stops it. On any failure `stage` is removed and ZipRefused is
    raised (a wrong password: kind "password"). Returns {"files", "bytes"}."""
    stage = str(stage)
    pwd = password.encode("utf-8") if password else None
    try:
        zf = open_zip(zip_path)
    except Exception as e:  # the standard library and pyzipper each have their own BadZipFile
        raise ZipRefused("The file is not a readable zip (%s)." % type(e).__name__)
    made = encrypted = False
    try:
        with zf:
            rows = plan_members(zf.infolist(), windows)
            files = [(i, p) for i, p, d in rows if not d]
            total = sum(i.file_size for i, _ in files)
            encrypted = any(i.flag_bits & 1 for i, _ in files)
            if encrypted and not pwd:
                raise ZipRefused("The zip is password-protected: enter its password.", "password")
            if any(i.compress_type == AES_METHOD for i, _ in files) and zf.__class__ is zipfile.ZipFile:
                raise ZipRefused("The zip uses AES encryption, which needs the pyzipper package (pip install "
                                 "pyzipper).", "aes")
            parent = os.path.dirname(os.path.abspath(stage))
            free = shutil.disk_usage(parent).free
            if total + DISK_MARGIN + total // 50 > free:
                raise ZipRefused("There is not enough disk to unpack it: %.1f GB unpacked, %.1f GB free."
                                 % (total / 1e9, free / 1e9), "disk")
            os.mkdir(stage)
            made = True
            done, touched = 0, time.time()
            for info, parts, is_dir in rows:
                if cancel is not None and cancel():
                    raise ZipRefused("Cancelled.", "cancelled")
                target = os.path.join(stage, *parts)
                if is_dir:
                    os.makedirs(target, exist_ok=True)
                    continue
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with zf.open(info, pwd=pwd) as src, open(target, "wb") as out:
                    while True:
                        block = src.read(EXTRACT_BLOCK)
                        if not block:
                            break
                        out.write(block)
                        done += len(block)
                        if progress is not None:
                            progress(done, total)
                        if cancel is not None and cancel():
                            raise ZipRefused("Cancelled.", "cancelled")
                        if time.time() - touched > 60:  # a stage folder untouched for hours counts as left over
                            touched = time.time()
                            os.utime(stage)
            return {"files": len(files), "bytes": done}
    except ZipRefused:
        if made:
            shutil.rmtree(stage, ignore_errors=True)
        raise
    except BaseException as e:
        if made:
            shutil.rmtree(stage, ignore_errors=True)
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        text = str(e)
        if isinstance(e, RuntimeError) and "password" in text.lower():
            if "required" in text.lower():
                raise ZipRefused("The zip is password-protected: enter its password.", "password")
            raise ZipRefused("The password is wrong.", "password")
        if isinstance(e, (zipfile.BadZipFile, zlib.error, EOFError)) or type(e).__name__ in ("BadZipFile", "BadZipfile"):
            if encrypted:
                raise ZipRefused("The password is wrong, or the zip is damaged (its check failed).", "password")
            raise ZipRefused("The zip is damaged (%s)." % type(e).__name__)
        if isinstance(e, NotImplementedError):
            raise ZipRefused("The zip uses a compression or encryption this program cannot read.")
        if isinstance(e, OSError):
            kind = "disk" if getattr(e, "errno", None) == errno.ENOSPC else "zip"
            raise ZipRefused("A file could not be written (%s)." % (e.strerror or type(e).__name__), kind)
        raise ZipRefused("The zip could not be unpacked (%s)." % type(e).__name__)


# 7z archives (py7zr): the same rules as extract_zip. py7zr writes nothing to disk itself: each file's bytes come to a
# writer of ours (its `factory`), which writes them to the file's checked place in the stage folder.

SEVEN_MAGIC = b"7z\xbc\xaf\x27\x1c"


def is_7z(path):
    """True for a 7z archive (by its first bytes, whatever the file's name)."""
    try:
        with open(path, "rb") as f:
            return f.read(len(SEVEN_MAGIC)) == SEVEN_MAGIC
    except OSError:
        return False


def needs_py7zr(path):
    """True when path is a 7z archive and py7zr is not installed."""
    if not is_7z(path):
        return False
    try:
        import py7zr  # noqa: F401
        return False
    except ImportError:
        return True


class _Member(object):
    """A 7z entry in the shape plan_members reads (filename, external_attr) plus its size and py7zr's own name."""

    def __init__(self, entry, key):
        self.filename = entry.filename
        self.file_size = 0 if entry.is_directory else int(entry.uncompressed or 0)
        mode = 0o040000 if entry.is_directory else 0o100000
        if entry.is_symlink or getattr(entry, "is_junction", False):
            mode = 0o120000
        self.external_attr = mode << 16
        self.key = key


def _seven_key(name):
    """The name py7zr hands its writer factory for an entry (extracting with no path): its own sanitized form."""
    from py7zr.helpers import get_sanitized_output_path
    return get_sanitized_output_path(name, None).as_posix()


def extract_7z(path, stage, password=None, progress=None, cancel=None, windows=None):
    """extract_zip's contract for a 7z archive (py7zr): every entry is checked before anything is written (the same
    names refused, symbolic links refused, a single top folder stripped, __MACOSX skipped), then the disk; each file is
    written to its checked place in 1 MB blocks with progress and cancel; afterwards every planned file must be there at
    its size. On any failure `stage` is removed and ZipRefused is raised (a wrong password: kind "password")."""
    stage = str(stage)
    try:
        import py7zr
        from py7zr.io import Py7zIO, WriterFactory
    except ImportError:
        raise ZipRefused("The archive is a 7z file, which needs the py7zr package (pip install py7zr).", "7z")
    pwd = password or None
    made = encrypted = False
    fh, opened = None, []  # the archive, and the files being written
    try:
        fh = open(path, "rb")  # a file object: py7zr then unpacks in this thread, so our exceptions reach us
        try:
            zf = py7zr.SevenZipFile(fh, password=pwd)
        except py7zr.exceptions.PasswordRequired:
            raise ZipRefused("The 7z archive is password-protected: enter its password.", "password")
        except Exception as e:
            if pwd:  # names encrypted too: a wrong password shows here
                raise ZipRefused("The password is wrong, or the 7z archive is damaged (%s)." % type(e).__name__,
                                 "password")
            raise ZipRefused("The file is not a readable 7z archive (%s)." % type(e).__name__)
        with zf:
            encrypted = bool(getattr(zf, "password_protected", False))
            members, keys = [], set()
            for entry in zf.files:
                if getattr(entry, "is_socket", False):
                    raise ZipRefused("The archive holds a special file (%r): nothing was unpacked."
                                     % entry.filename[:80])
                member_parts(entry.filename, windows)  # its own message first, before py7zr's check of the name
                try:
                    key = _seven_key(entry.filename)
                except Exception:
                    raise ZipRefused("The archive holds a path that is not allowed (%r): nothing was unpacked."
                                     % entry.filename[:80])
                if key in keys and not entry.is_directory:
                    raise ZipRefused("The archive holds the same file name twice (%r): nothing was unpacked."
                                     % entry.filename[:80])
                keys.add(key)
                members.append(_Member(entry, key))
            rows = plan_members(members, windows)
            files = [(i, p) for i, p, d in rows if not d]
            places = dict((i.key, (os.path.join(stage, *p), i.file_size)) for i, p in files)
            total = sum(i.file_size for i, _ in files)
            if encrypted and not pwd:
                raise ZipRefused("The 7z archive is password-protected: enter its password.", "password")
            parent = os.path.dirname(os.path.abspath(stage))
            free = shutil.disk_usage(parent).free
            if total + DISK_MARGIN + total // 50 > free:
                raise ZipRefused("There is not enough disk to unpack it: %.1f GB unpacked, %.1f GB free."
                                 % (total / 1e9, free / 1e9), "disk")
            os.mkdir(stage)
            made = True
            for info, parts, is_dir in rows:
                if is_dir:
                    os.makedirs(os.path.join(stage, *parts), exist_ok=True)
            count = {"done": 0, "touched": time.time()}

            class Writer(Py7zIO):
                """One file's bytes: to its place (None: an entry that is skipped, its bytes dropped)."""

                def __init__(self, place):
                    self.place, self.written, self.out = place, 0, None
                    if place is not None:
                        os.makedirs(os.path.dirname(place[0]), exist_ok=True)
                        self.out = open(place[0], "wb")
                        opened.append(self.out)

                def write(self, data):
                    n = len(data)
                    self.written += n
                    if self.out is not None:
                        if self.written > self.place[1]:
                            raise ZipRefused("The archive is damaged (a file came out larger than it says).")
                        self.out.write(data)
                        count["done"] += n
                        if progress is not None:
                            progress(count["done"], total)
                    if cancel is not None and cancel():
                        raise ZipRefused("Cancelled.", "cancelled")
                    if time.time() - count["touched"] > 60:  # a stage folder untouched for hours counts as left over
                        count["touched"] = time.time()
                        os.utime(stage)
                    return n

                def read(self, size=None):
                    return b""

                def seek(self, offset, whence=0):
                    return 0

                def flush(self):
                    pass

                def size(self):
                    return self.written

                def close(self):
                    if self.out is not None and not self.out.closed:
                        self.out.close()

            class Factory(WriterFactory):
                def create(self, filename):
                    for f in opened:  # py7zr writes the files one after another: the earlier ones are done
                        if not f.closed:
                            f.close()
                    return Writer(places.get(filename))

            zf.extractall(factory=Factory())
            for f in opened:
                f.close()
            for target, size in places.values():
                if not os.path.isfile(target):
                    if size:
                        raise ZipRefused("The archive is damaged (a file did not come out of it).")
                    open(target, "wb").close()  # an empty file: py7zr may have nothing to write for it
                elif os.path.getsize(target) != size:
                    raise ZipRefused("The archive is damaged (a file came out of another size).")
            if progress is not None:
                progress(total, total)
            return {"files": len(files), "bytes": count["done"]}
    except ZipRefused:
        _close_all(fh, opened)
        if made:
            _remove(stage)
        raise
    except BaseException as e:
        _close_all(fh, opened)
        if made:
            _remove(stage)
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        name = type(e).__name__
        if name == "PasswordRequired":
            raise ZipRefused("The 7z archive is password-protected: enter its password.", "password")
        if name == "UnsupportedCompressionMethodError":
            raise ZipRefused("The 7z archive uses a compression or filter this program cannot read (7-Zip's LZMA2, "
                             "LZMA, Deflate, BZip2 and AES-256 work).")
        if isinstance(e, OSError):
            kind = "disk" if getattr(e, "errno", None) == errno.ENOSPC else "zip"
            raise ZipRefused("A file could not be written (%s)." % (e.strerror or name), kind)
        if encrypted:
            raise ZipRefused("The password is wrong, or the 7z archive is damaged (%s)." % name, "password")
        raise ZipRefused("The 7z archive is damaged (%s)." % name)
    finally:
        if fh is not None:
            fh.close()


def _close_all(fh, opened):
    for f in list(opened or ()) + [fh]:
        try:
            if f is not None:
                f.close()
        except Exception:
            pass


# The system's own unzip for ZipCrypto (Python decrypts it at about 1 MB/s; Info-ZIP's unzip and 7-Zip at disk speed).

STALL = 300.0  # seconds the system unzip may go without output or a growing folder before Python takes over
ZIPCRYPTO_RATE = 1.0e6  # bytes per second: Python decrypting ZipCrypto (measured at about 0.8 MB/s)
SEVEN_ZIP_PLACES = ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)")  # environment names of 7-Zip's usual folders


class Fallback(Exception):
    """The system unzip could not be used for this zip: unpack it with Python instead."""


def zip_encryption(path):
    """"aes", "zipcrypto" or "none", from the zip's headers (AES when any entry uses it). ZipRefused for a file that
    is not a readable zip."""
    try:
        with zipfile.ZipFile(path) as zf:
            infos = zf.infolist()
    except Exception as e:
        raise ZipRefused("The file is not a readable zip (%s)." % type(e).__name__)
    if any(i.compress_type == AES_METHOD for i in infos):
        return "aes"
    if any(i.flag_bits & 1 for i in infos):
        return "zipcrypto"
    return "none"


def zipcrypto_only(zip_path):
    """True for a zip with ZipCrypto entries, no AES, only stored or deflated data and no backslash in a name: one
    the system unzip can take."""
    try:
        with zipfile.ZipFile(zip_path) as zf:
            infos = zf.infolist()
    except Exception:
        return False
    return (any(i.flag_bits & 1 for i in infos) and all(i.compress_type in (0, 8) for i in infos)
            and not any("\\" in i.filename for i in infos))


def encrypted_bytes(zip_path):
    """The compressed bytes of the zip's encrypted entries: what Python has to decrypt."""
    try:
        with zipfile.ZipFile(zip_path) as zf:
            return sum(i.compress_size for i in zf.infolist() if i.flag_bits & 1)
    except Exception:
        return 0


def slow_text(size):
    """What to tell the user when Python has to decrypt `size` bytes of ZipCrypto."""
    seconds = size / ZIPCRYPTO_RATE
    if seconds >= 3600:
        minutes = int(round(seconds / 600.0)) * 10
        took = "%d h %d min" % (minutes // 60, minutes % 60) if minutes % 60 else "%d h" % (minutes // 60)
    elif seconds >= 60:
        took = "%d min" % int(round(seconds / 60.0))
    else:
        took = "under a minute"
    return ("old ZipCrypto encryption, unpacking runs at about 1 MB/s (about %s for %.1f GB); AES-256 zips unpack "
            "about 40x faster" % (took, size / 1e9))


def folder_bytes(folder):
    total = 0
    for base, _, names in os.walk(folder):
        for name in names:
            try:
                total += os.lstat(os.path.join(base, name)).st_size
            except OSError:
                pass
    return total


def _remove(folder):
    """shutil.rmtree that also takes read-only files (7-Zip and unzip give a file the zip's read-only flag)."""
    def again(fn, path, _exc):
        try:
            os.chmod(path, 0o700 if os.path.isdir(path) else 0o600)
            fn(path)
        except OSError:
            pass
    if sys.version_info >= (3, 12):
        shutil.rmtree(folder, onexc=again)
    else:
        shutil.rmtree(folder, onerror=again)


def _system_prepare(zip_path, stage):
    """The planned rows and the bytes they hold; Fallback when the whole archive (which the system unzip writes,
    __MACOSX and skipped entries too) does not fit on the disk: Python then writes the planned files only and gives
    the disk verdict."""
    with zipfile.ZipFile(zip_path) as zf:
        infos = zf.infolist()
    rows = plan_members(infos)
    total = sum(i.file_size for i, _, d in rows if not d)
    whole = sum(i.file_size for i in infos if not i.filename.endswith(("/", "\\")))
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(stage))).free
    if whole + DISK_MARGIN + whole // 50 > free:
        raise Fallback()
    return rows, total


def _system_place(rows, raw, stage, total, progress):
    """Each planned file that the system unzip wrote into raw, checked (a regular file of its size) and moved to its
    place in stage. Fallback when one is missing or not a regular file (it names its files differently)."""
    files = 0
    for info, parts, is_dir in rows:
        target = os.path.join(stage, *parts)
        if is_dir:
            os.makedirs(target, exist_ok=True)
            continue
        src = os.path.join(raw, *member_parts(info.filename))
        if os.path.islink(src) or not os.path.isfile(src):
            raise Fallback()
        if os.path.getsize(src) != info.file_size:
            raise ZipRefused("The zip is damaged (a file came out of another size).")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        os.replace(src, target)
        try:  # as Python's route leaves it: writable (a later unpack, delete or caption edit must not fail)
            os.chmod(target, os.stat(target).st_mode | 0o200)
        except OSError:
            pass
        files += 1
    if progress is not None:
        progress(total, total)
    return {"files": files, "bytes": total}


def _echo_off(fd, limit=5.0):
    """Waits until the program on this pseudo-terminal reads a password (echo off), at most `limit` seconds. unzip
    prints its prompt first and then turns echo off, which throws away what was already typed: a password sent in
    between was lost, and unzip waited for it until STALL."""
    import termios
    end = time.time() + limit
    while time.time() < end:
        try:
            if not termios.tcgetattr(fd)[3] & termios.ECHO:
                return
        except termios.error:  # it ended: the next read says so
            return
        time.sleep(0.005)


def system_unzip(zip_path, stage, password, progress=None, unzip="unzip", cancel=None):
    """ZipCrypto through Info-ZIP's unzip (Linux). The password goes to unzip's own prompt through a pseudo-terminal:
    never on a command line, in the environment or on disk. Same rules as extract_zip: every entry is checked first
    (the central directory), then the disk; unzip unpacks into <stage>.raw; each planned file is then checked and moved
    to its place in `stage`. Any failure removes both folders. Fallback (Python unpacks it then, slowly but with the
    final word) when unzip cannot be run, ends with an error of its own, asks for the password again (a wrong one),
    stalls, or names its files differently. cancel() -> True kills it: ZipRefused kind "cancelled"."""
    rows, total = _system_prepare(zip_path, stage)
    import pty
    import select
    raw = stage + ".raw"
    os.mkdir(raw)
    os.mkdir(stage)
    secret = (password or "").encode("utf-8") + b"\n"
    password = None
    try:
        try:
            pid, fd = pty.fork()
        except OSError:
            raise Fallback()
        if pid == 0:  # the child: unzip, quiet, nothing on its command line but the zip and the folder
            try:
                os.execvp(unzip, [unzip, "-q", "-o", zip_path, "-d", raw])
            finally:
                os._exit(127)
        prompts, wrong, stalled, stopped, seen, last = 0, False, False, False, b"", 0.0
        grown, size_seen = time.time(), -1
        try:
            while True:
                if cancel is not None and cancel():
                    stopped = True
                    os.kill(pid, signal.SIGKILL)
                    break
                ready, _, _ = select.select([fd], [], [], 2.0)
                if ready:
                    try:
                        data = os.read(fd, 4096)
                    except OSError:  # EIO: unzip ended and closed the terminal
                        data = b""
                    if not data:
                        break
                    seen = (seen + data)[-512:]
                    low = seen.lower()
                    if low.rstrip().endswith(b"password:") or low.rstrip().endswith(b"reenter:"):
                        prompts += 1
                        seen = b""
                        if prompts > 1:  # asked again: the password is wrong
                            wrong = True
                            os.kill(pid, signal.SIGKILL)
                            break
                        _echo_off(fd)
                        os.write(fd, secret)
                    grown = time.time()
                if time.time() - last > 10.0:
                    last = time.time()
                    now = folder_bytes(raw)
                    if now != size_seen:
                        size_seen, grown = now, time.time()
                    elif time.time() - grown > STALL:  # waiting for something it was never given
                        stalled = True
                        os.kill(pid, signal.SIGKILL)
                        break
                    if progress is not None:
                        progress(min(now, total), total)
        except BaseException:  # (a progress callback that raised, an interrupt): unzip must not live on, waitpid
            try:  # below would wait for it forever (it may be waiting for the password, or blocked on a full pty)
                os.killpg(pid, signal.SIGKILL)  # pty.fork's child leads its own session and process group
            except OSError:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            raise
        finally:
            secret = b""
            try:
                _, status = os.waitpid(pid, 0)
            finally:
                os.close(fd)
        if stopped:
            raise ZipRefused("Cancelled.", "cancelled")
        code = os.waitstatus_to_exitcode(status) if hasattr(os, "waitstatus_to_exitcode") else (status >> 8)
        if wrong or stalled or code != 0:  # Python gives the verdict (a wrong password fails its check at once)
            raise Fallback()
        return _system_place(rows, raw, stage, total, progress)
    except BaseException:
        _remove(stage)
        raise
    finally:
        _remove(raw)
        password = None


def seven_zip_unzip(zip_path, stage, password, progress=None, seven="7z", cancel=None):
    """ZipCrypto through 7-Zip (Windows). The password goes to 7-Zip's own prompt on its standard input (a pipe that
    is closed after one line: it cannot ask twice): never on a command line, in the environment or on disk. The same
    discipline as system_unzip: checks first, 7-Zip unpacks into <stage>.raw, each planned file is checked and moved,
    any failure removes both folders, and Fallback (Python gives the verdict) when 7-Zip ends with an error (a wrong
    password: exit code 2), stalls or names its files differently. cancel() -> True kills it."""
    rows, total = _system_prepare(zip_path, stage)
    raw = stage + ".raw"
    os.mkdir(raw)
    os.mkdir(stage)
    secret = (password or "").encode("ascii") + b"\n"
    password = None
    try:
        try:
            proc = subprocess.Popen([seven, "x", "-tzip", "-y", "-bso0", "-bse0", "-bsp0", "-o" + raw, "--", zip_path],
                                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, ValueError):
            raise Fallback()
        stopped = stalled = False
        try:
            try:
                proc.stdin.write(secret)
                proc.stdin.close()
            except OSError:
                pass
            secret = b""
            last, grown, size_seen = 0.0, time.time(), -1
            while proc.poll() is None:
                if cancel is not None and cancel():
                    stopped = True
                    break
                time.sleep(0.5)
                if time.time() - last > 10.0:
                    last = time.time()
                    now = folder_bytes(raw)
                    if now != size_seen:
                        size_seen, grown = now, time.time()
                    elif time.time() - grown > STALL:
                        stalled = True
                        break
                    if progress is not None:
                        progress(min(now, total), total)
        finally:
            secret = b""
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        if stopped:
            raise ZipRefused("Cancelled.", "cancelled")
        if stalled or proc.returncode != 0:
            raise Fallback()
        return _system_place(rows, raw, stage, total, progress)
    except BaseException:
        _remove(stage)
        raise
    finally:
        _remove(raw)
        password = None


def fast_unzipper(password):
    """(function, program) of the system unzip this machine has for ZipCrypto, else None: Info-ZIP's unzip where
    there is fork and a pseudo-terminal (Linux, macOS), 7-Zip on Windows for a password of plain ASCII characters
    (the code page 7-Zip reads its standard input in is not known)."""
    if hasattr(os, "fork"):
        unzip = shutil.which("unzip")
        return (system_unzip, unzip) if unzip else None
    if os.name != "nt" or not password or not all(32 <= ord(c) < 127 for c in password):
        return None
    seven = None
    for key in SEVEN_ZIP_PLACES:  # 7-Zip's own install first, then whatever PATH has
        base = os.environ.get(key)
        if base and os.path.isfile(os.path.join(base, "7-Zip", "7z.exe")):
            seven = os.path.join(base, "7-Zip", "7z.exe")
            break
    seven = seven or shutil.which("7z")
    return (seven_zip_unzip, seven) if seven else None


def unpack(zip_path, stage, password=None, progress=None, cancel=None, slow=None):
    """extract_zip's contract, faster for ZipCrypto: the system's own unzip where there is one (fast_unzipper), else
    (or after its Fallback) Python. slow(text) is called once when Python is about to decrypt ZipCrypto (about 1 MB/s),
    with the text to show."""
    zip_path, stage = str(zip_path), str(stage)
    if is_7z(zip_path):
        return extract_7z(zip_path, stage, password, progress=progress, cancel=cancel)
    if password and zipcrypto_only(zip_path):
        tool = fast_unzipper(password)
        if tool is not None:
            try:
                return tool[0](zip_path, stage, password, progress, tool[1], cancel=cancel)
            except Fallback:
                pass
    if password and slow is not None:
        try:
            kind = zip_encryption(zip_path)
        except ZipRefused:
            kind = "none"  # extract_zip says what is wrong with it
        if kind == "zipcrypto":
            slow(slow_text(encrypted_bytes(zip_path)))
    return extract_zip(zip_path, stage, password, progress=progress, cancel=cancel)

# --- copy ends ---


class State:
    def __init__(self, job):
        self.job, self.done, self.size, self.last, self.note = job, 0, 0, 0.0, ""

    def write(self, state="running", error=None, kind=None, force=False, files=None):
        now = time.time()
        if not force and now - self.last < 1.0:
            return
        self.last = now
        data = {"name": self.job["name"], "state": state, "done": min(self.done, self.size) if self.size else self.done,
                "size": self.size, "pid": os.getpid(), "updated": now, "error": error, "kind": kind,
                "mark": self.job["mark"]}
        if self.note:  # Python decrypts ZipCrypto (about 1 MB/s): the PC shows this beside the progress
            data["note"] = self.note
        if files is not None:
            data["files"] = files
        try:
            data["created"] = __import__("psutil").Process().create_time()
        except Exception:
            data["created"] = None
        tmp = self.job["state"] + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, self.job["state"])


def ensure_pyzipper(zip_path):
    """An AES zip needs pyzipper: installed once with this Python's pip when it is missing."""
    if not needs_aes(zip_path):
        return
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyzipper"], stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=PIP_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        pass
    importlib.invalidate_caches()
    sys.modules.pop("pyzipper", None)
    if needs_aes(zip_path):
        raise ZipRefused("The zip uses AES encryption and pyzipper could not be installed on the instance.", "aes")


def ensure_py7zr(zip_path):
    """A 7z archive needs py7zr: installed once with this Python's pip when it is missing."""
    if not needs_py7zr(zip_path):
        return
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "py7zr"], stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=PIP_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        pass
    importlib.invalidate_caches()
    for loaded in [m for m in sys.modules if m == "py7zr" or m.startswith("py7zr.")]:
        sys.modules.pop(loaded, None)
    if needs_py7zr(zip_path):
        raise ZipRefused("The archive is a 7z file and py7zr could not be installed on the instance.", "7z")


def run(job):
    """Unpack job["zip"] into datasets/<name>; returns the final state name. The state file says how it went."""
    state = State(job)
    datasets, name, mark = job["datasets"], job["name"], job["mark"]
    final = os.path.join(datasets, name)
    stage = os.path.join(datasets, ".rulz_incoming", "%s-%s" % (name, secrets.token_hex(4)))
    password = job.get("password") or None
    job["password"] = ""
    try:
        state.write("running", force=True)
        os.makedirs(os.path.dirname(stage), exist_ok=True)
        ensure_pyzipper(job["zip"])
        ensure_py7zr(job["zip"])

        def progress(done, total):
            state.done, state.size = done, total
            state.write("running")

        def slow(text):
            state.note = text
            state.write("running", force=True)

        result = unpack(job["zip"], stage, password, progress=progress, slow=slow)
        password = None
        with open(os.path.join(stage, ".rulz_upload"), "w", encoding="utf-8") as f:
            f.write(mark)
        if os.path.lexists(final):
            try:
                with open(os.path.join(final, ".rulz_upload"), encoding="utf-8") as f:
                    same = f.read().strip() == mark
            except OSError:
                same = False
            shutil.rmtree(stage, ignore_errors=True)
            if not same:
                raise ZipRefused("A folder datasets/%s appeared while the zip was unpacked: it was left alone." % name)
        else:
            os.rename(stage, final)
        for p in (job["zip"], job.get("record") or ""):
            if p and os.path.exists(p):
                os.remove(p)
        try:
            os.rmdir(os.path.dirname(job["zip"]))
        except OSError:
            pass
        state.done = state.size = result["bytes"]
        state.write("done", force=True, files=result["files"])
        return "done"
    except ZipRefused as e:
        shutil.rmtree(stage, ignore_errors=True)
        state.write("failed", str(e), e.kind, force=True)
        return "failed"
    except Exception as e:
        shutil.rmtree(stage, ignore_errors=True)
        state.write("failed", re.sub(r"https?://\S+", "<address>", str(e))[:300] or type(e).__name__, "zip",
                    force=True)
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

# The child's program comes as the first line of its stdin (a JSON string), the job as the second: the program is too
# long for a command line on Windows (32767 characters), and on stdin it never shows in a process list either.
UNZIP_BOOT = "import json, sys; exec(compile(json.loads(sys.stdin.readline()), '<rulz_unzip>', 'exec'))"

DATASETS_DIR = Path("datasets")
INCOMING_DIR = DATASETS_DIR / ".rulz_incoming"
UNZIP_MARK = re.compile(r"hfzip:[0-9a-f]{64}")
DATASET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.-]{0,95}")


def unzip_name(name) -> str:
    if not isinstance(name, str) or not DATASET_NAME.fullmatch(name) or name.endswith("."):
        raise Refused(f"Not a dataset name: {name!r}")
    return name


def unzip_paths(name: str) -> tuple[Path, Path]:
    key = hashlib.sha1(("unzip:" + name).encode("utf-8")).hexdigest()[:16]
    return FETCH_DIR / f"unzip-{key}.json", FETCH_DIR / f"unzip-{key}.lock"  # in _fetch: the watchdog sees it arriving


def folder_mark(name: str) -> str:
    return read_text(DATASETS_DIR / name / ".rulz_upload").strip()


def unzip_status(name: str) -> dict:
    """{"name", "state": none | starting | running | done | failed | interrupted, "done", "size", "error", "kind",
    "note" (Python decrypts an old ZipCrypto zip: how slow that is)}."""
    state_path, _ = unzip_paths(name)
    data = read_json(state_path)
    if not isinstance(data, dict):
        return {"name": name, "state": "none", "done": 0, "size": 0}
    state = data.get("state")
    if state in ("starting", "running"):
        alive = data.get("pid") is not None and pid_running(data["pid"], data.get("created"))
        if not alive and (data.get("pid") is not None or time.time() - (data.get("updated") or 0) > 30):
            state = "interrupted"
    if state == "done" and folder_mark(name) != data.get("mark"):
        state = "none"  # removed since
    out = {"name": name, "state": state, "done": data.get("done") or 0, "size": data.get("size") or 0}
    for key in ("error", "kind", "files", "note"):
        if data.get(key) is not None:
            out[key] = data[key]
    return out


def cmd_dataset_unzip(args) -> int:
    """Start (or find already going) the detached unpacking of a zip below models/sent into datasets/<name>; the
    password and the mark come in the sent config (stdin of this program) and go to the child through a pipe. "done"
    at once when datasets/<name> already carries the mark; refused when a folder of that name is there without it
    (never unpacked over: a run may be reading it). Answers unzip-state's shape."""
    name = unzip_name(args.name)
    rel = args.zip
    sent_path(rel)
    try:
        job = json.loads(base64.b64decode(SENT_CONFIG).decode("utf-8")) if SENT_CONFIG else None
        password, mark = str(job.get("password") or ""), str(job["mark"])
    except (ValueError, KeyError, TypeError, AttributeError, UnicodeError) as e:
        raise Refused(f"dataset-unzip needs {{password, mark}} in the sent config ({type(e).__name__}).") from e
    if not UNZIP_MARK.fullmatch(mark):
        raise Refused("dataset-unzip needs a mark hfzip:<sha256>.")
    final = DATASETS_DIR / name
    if final.exists() or final.is_symlink():
        if folder_mark(name) == mark:
            show({"name": name, "state": "done", "done": 0, "size": 0})
            return 0
        raise Refused(f"datasets/{name} is already there with other files: it is not unpacked over.")
    state_path, lock_path = unzip_paths(name)
    lock = hold_lock(lock_path)
    if lock is None:
        show(unzip_status(name))
        return 0
    with lock, CleanupGuard("dataset-unzip"):  # (the zip is in models/sent, which a deletion may clear)
        now = unzip_status(name)
        if now["state"] in ("starting", "running"):
            show(now)
            return 0
        if not sent_complete(rel):
            raise Refused(f"The zip {rel} has not arrived (or was removed).")
        INCOMING_DIR.mkdir(parents=True, exist_ok=True)
        for old in INCOMING_DIR.glob(f"{name}-*"):  # left by an unpacking that was interrupted
            if re.fullmatch(r"[0-9a-f]{8}(\.raw)?", old.name[len(name) + 1:]) and old.is_dir():
                shutil.rmtree(old, ignore_errors=True)
        write_json(state_path, {"name": name, "state": "starting", "done": 0, "size": 0, "pid": None,
                                "updated": time.time(), "mark": mark})
        child = {"zip": rel, "record": str(sent_record_path(rel)), "datasets": str(DATASETS_DIR), "name": name,
                 "password": password, "mark": mark, "state": str(state_path)}
        password = ""
        flags = {"start_new_session": True} if sys.platform != "win32" else {
            "creationflags": getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
        proc = subprocess.Popen([sys.executable, "-c", UNZIP_BOOT], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, close_fds=True, **flags)
        proc.stdin.write((json.dumps(UNZIP_PROGRAM) + "\n" + json.dumps(child) + "\n").encode("utf-8"))
        proc.stdin.close()
        child = None
    time.sleep(0.5)
    show(unzip_status(name))
    return 0


def cmd_unzip_state(args) -> int:
    show(unzip_status(unzip_name(args.name)))
    return 0


UNZIP_STOP_WAIT = 10.0  # seconds unzip-stop waits for a child that is starting to write its pid


def cmd_unzip_stop(args) -> int:
    """Stop the unpacking of datasets/<name> (the PC cancelled its Send): its child (pid and create time from the state
    file) and what it started are killed, its stage folders in datasets/.rulz_incoming are removed. The zip below
    models/sent stays (a later Send unpacks it again); datasets/<name> is never touched: when the child got that far,
    the folder is complete and carries its mark ("state": "done"). Answers unzip-state's shape plus "stopped"."""
    name = unzip_name(args.name)
    state_path, lock_path = unzip_paths(name)
    lock = None
    give_up = time.time() + UNZIP_STOP_WAIT
    while lock is None:  # dataset-unzip holds it while it starts the child: then the child's pid follows soon
        lock = hold_lock(lock_path)
        if lock is None:
            if time.time() > give_up:
                raise Refused(f"The unpacking of {name} is being started right now: try again.")
            time.sleep(0.2)
    stopped = False
    with lock:
        data = read_json(state_path)
        while (isinstance(data, dict) and data.get("state") == "starting" and data.get("pid") is None
               and time.time() < give_up and time.time() - (data.get("updated") or 0) < 30):
            time.sleep(0.2)  # the child has not written its first state yet
            data = read_json(state_path)
        if isinstance(data, dict) and data.get("state") in ("starting", "running") and data.get("pid") is not None:
            try:
                proc = live_process(data["pid"], data.get("created"))
            except ImportError:  # no psutil: nothing is killed on the pid alone
                proc = None
            if proc is not None:
                kill_tree(proc)
                try:
                    proc.wait(timeout=10)
                except Exception:  # noqa: BLE001  (gone already; or still going: its folders are removed anyway)
                    pass
                stopped = True
            data = read_json(state_path)
            if isinstance(data, dict) and data.get("state") in ("starting", "running"):
                write_json(state_path, dict(data, state="failed", error="Stopped from the PC.", kind="cancelled",
                                            updated=time.time()))
        if INCOMING_DIR.is_dir():
            for old in INCOMING_DIR.glob(f"{name}-*"):
                if re.fullmatch(r"[0-9a-f]{8}(\.raw)?", old.name[len(name) + 1:]) and old.is_dir():
                    shutil.rmtree(old, ignore_errors=True)
    show(dict(unzip_status(name), stopped=stopped))
    return 0


# ---------------------------------------------------------------- saved dataset caches: cache-pack, cache-place

PACK_PROGRAM = r'''#!/usr/bin/env python3
"""Packs datasets/<name>/.rulz_cache into output/_cachepack/<name>.rulzcache.zip, detached from the agent that started
it (rulz_agent.py cache-pack). The job (folder, root, zip, state file, password) arrives as one JSON line on stdin: the
password is never on a command line, on disk or in the state file. The zip holds rulzcache.json (each picture of the
dataset by relative path: [size, mtime_ns, sha256], so cache-place can give the pictures of a fresh unzip their old
times back, which makes every cache key the same again) and cache/<every file of .rulz_cache>. AES-256 (pyzipper,
installed once when missing) with the dataset zip's password; a plain zip when the dataset has none. Written as .part
and renamed when whole."""
import errno
import hashlib
import importlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
import zipfile

PIP_TIMEOUT = 900
PYZIPPER = "pyzipper"
PIP_COMMAND = [sys.executable, "-m", "pip", "install", "-q", "pyzipper"]
BLOCK = 8 * 1024 * 1024
DISK_MARGIN = 256 * 1024 * 1024
MANIFEST = "rulzcache.json"
PLACED = "rulzcache_placed.json"
STORED_SUFFIXES = (".safetensors", ".npz", ".pt", ".npy")  # dense already: deflating them costs time for nothing


class PackFailed(Exception):
    """kind: empty, disk, pyzipper, error. The message is safe to show."""

    def __init__(self, message, kind="error"):
        super().__init__(message)
        self.kind = kind


class State:
    def __init__(self, job):
        self.job, self.done, self.size, self.last = job, 0, 0, 0.0

    def write(self, state="running", force=False, **extra):
        now = time.time()
        if not force and now - self.last < 1.0:
            return
        self.last = now
        data = {"name": self.job["name"], "state": state, "done": min(self.done, self.size) if self.size else self.done,
                "size": self.size, "pid": os.getpid(), "updated": now}
        data.update((k, v) for k, v in extra.items() if v is not None)
        try:
            data["created"] = __import__("psutil").Process().create_time()
        except Exception:
            data["created"] = None
        tmp = "%s.%d.tmp" % (self.job["state"], os.getpid())
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, self.job["state"])


def pictures(folder):
    """[(relative posix path, path, size)] of every file below the dataset folder: hidden files and folders left out,
    as hfzip.folder_digest and rulz_remote.dataset_digest walk it (symbolic links too: cache-place never follows one)."""
    rows = []
    for dirpath, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(names):
            if name.startswith("."):
                continue
            path = os.path.join(dirpath, name)
            try:
                st = os.lstat(path)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                rows.append((os.path.relpath(path, folder).replace(os.sep, "/"), path, st.st_size))
    return rows


def cache_files(cache):
    """[(relative posix path, path, size)] of every file below .rulz_cache to pack: symbolic links, the placed record
    and partial files (*.tmp, *.part) left out."""
    rows = []
    if not os.path.isdir(cache) or os.path.islink(cache):
        return rows
    for dirpath, dirs, names in os.walk(cache):
        dirs[:] = sorted(d for d in dirs if not os.path.islink(os.path.join(dirpath, d)))
        for name in sorted(names):
            if name == PLACED or name.endswith((".tmp", ".part")):
                continue
            path = os.path.join(dirpath, name)
            try:
                st = os.lstat(path)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                rows.append((os.path.relpath(path, cache).replace(os.sep, "/"), path, st.st_size))
    return rows


def sha256_of(path, progress=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            data = f.read(BLOCK)
            if not data:
                return h.hexdigest()
            h.update(data)
            if progress:
                progress(len(data))


def load_pyzipper():
    """pyzipper, installed once with this Python's pip when it is missing."""
    try:
        return importlib.import_module(PYZIPPER)
    except ImportError:
        pass
    try:
        subprocess.run(PIP_COMMAND, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=PIP_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        pass
    importlib.invalidate_caches()
    sys.modules.pop(PYZIPPER, None)
    try:
        return importlib.import_module(PYZIPPER)
    except ImportError:
        raise PackFailed("pyzipper could not be installed on the instance (the cache is packed with AES).", "pyzipper")


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


def run(job):
    """Pack the cache; returns the final state name. The state file says how it went."""
    state = State(job)
    password = job.get("password") or ""
    job["password"] = ""
    out = job["zip"]
    part = out + ".part"

    def safe(text):
        text = str(text)
        if password:
            text = text.replace(password, "<password>")
        return re.sub(r"https?://\S+", "<address>", text)[:300]

    def progress(n):
        state.done += n
        state.write("running")

    try:
        state.write("running", force=True)
        for p in (part, out):
            _remove(p)
        folder = job["folder"]
        files = cache_files(os.path.join(folder, ".rulz_cache"))
        if not files:
            raise PackFailed("datasets/%s has no cache to save (.rulz_cache is empty or missing)." % job["name"],
                             "empty")
        pics = pictures(folder)
        cache_bytes = sum(size for _, _, size in files)
        state.size = cache_bytes + sum(size for _, _, size in pics)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        free = shutil.disk_usage(os.path.dirname(out) or ".").free
        if free < cache_bytes + DISK_MARGIN:
            raise PackFailed("Not enough free disk on the instance to pack the cache (%.1f GB needed, %.1f GB free)."
                             % ((cache_bytes + DISK_MARGIN) / 1e9, free / 1e9), "disk")
        zipmod = load_pyzipper() if password else zipfile
        listed = {}
        for rel, path, size in pics:
            try:
                before = os.stat(path)
                sha = sha256_of(path, progress)
                after = os.stat(path)
            except OSError:
                continue  # gone since the walk
            if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
                listed[rel] = [after.st_size, after.st_mtime_ns, sha]  # (one that changed while read: left out)
        manifest = {"version": 1, "dataset": job["name"], "root": job["root"], "made": int(time.time()),
                    "pictures": listed}
        state.write("running", force=True)
        if password:
            zf = zipmod.AESZipFile(part, "w", compression=zipmod.ZIP_DEFLATED, encryption=zipmod.WZ_AES,
                                   encryption_kwargs={"nbits": 256}, strict_timestamps=False)
            zf.setpassword(password.encode("utf-8"))
        else:
            zf = zipfile.ZipFile(part, "w", compression=zipfile.ZIP_DEFLATED, strict_timestamps=False)
        with zf:
            zf.writestr(MANIFEST, json.dumps(manifest, indent=1), compress_type=zipmod.ZIP_DEFLATED)
            for rel, path, size in files:
                kind = zipmod.ZIP_STORED if rel.lower().endswith(STORED_SUFFIXES) else zipmod.ZIP_DEFLATED
                try:
                    zf.write(path, "cache/" + rel, compress_type=kind)
                except FileNotFoundError:
                    pass  # removed since the walk (a run cleaning its cache)
                progress(size)
        password_used = bool(password)
        sha = sha256_of(part)
        size = os.path.getsize(part)
        os.replace(part, out)
        password = ""
        state.done = state.size
        state.write("done", force=True, path=job["rel"], bytes=size, sha256=sha, encrypted=password_used)
        return "done"
    except PackFailed as e:
        _remove(part)
        state.write("failed", force=True, error=safe(e), kind=e.kind)
        return "failed"
    except OSError as e:
        _remove(part)
        full = e.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC))
        state.write("failed", force=True, kind="disk" if full else "error",
                    error="The instance's disk is full: the cache was not packed." if full
                    else safe(e) or type(e).__name__)
        return "failed"
    except Exception as e:
        _remove(part)
        state.write("failed", force=True, error=safe(e) or type(e).__name__, kind="error")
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

# As UNZIP_BOOT: the program comes as the first line of the child's stdin, the job (with the password) as the second.
PACK_BOOT = "import json, sys; exec(compile(json.loads(sys.stdin.readline()), '<rulz_cachepack>', 'exec'))"

CACHE_DIR = ".rulz_cache"  # a dataset's own cache (config.resolved_cache_dir without cache_dir)
CACHEPACK_DIR = OUTPUT / "_cachepack"  # the finished packs, for the PC to pull
CACHE_MANIFEST = "rulzcache.json"
CACHE_PLACED = "rulzcache_placed.json"
CACHEPACK_SUFFIX = ".rulzcache.zip"
KEYED_BY_PATH = ("faces.json", "bodies.json")  # caches whose keys start with the picture's absolute path
SHA256_HEX = re.compile(r"[0-9a-f]{64}")


def cachepack_paths(name: str) -> tuple[Path, Path]:
    key = hashlib.sha1(("cachepack:" + name).encode("utf-8")).hexdigest()[:16]
    # in _fetch, like the unzip's: the watchdog counts a pack that is going as arriving, so it never stops the
    # instance in the middle of one
    return FETCH_DIR / f"cachepack-{key}.json", FETCH_DIR / f"cachepack-{key}.lock"


def cachepack_zip(name: str) -> Path:
    return CACHEPACK_DIR / f"{name}{CACHEPACK_SUFFIX}"


def cachepack_status(name: str, again: bool = True) -> dict:
    """{"name", "state": none | starting | running | done | failed | interrupted, "done", "size", "error", "kind",
    and when done "path", "bytes", "sha256"}."""
    state_path, _ = cachepack_paths(name)
    data = read_json(state_path)
    if not isinstance(data, dict):
        return {"name": name, "state": "none", "done": 0, "size": 0}
    state = data.get("state")
    if state in ("starting", "running"):
        alive = data.get("pid") is not None and pid_running(data["pid"], data.get("created"))
        if not alive and (data.get("pid") is not None or time.time() - (data.get("updated") or 0) > 30):
            if again:  # it may have written its last state and ended between the read and the look for it
                return cachepack_status(name, again=False)
            state = "interrupted"
    if state == "done":
        z = cachepack_zip(name)
        if not z.is_file() or z.stat().st_size != data.get("bytes"):
            state = "none"  # removed (or replaced) since
    out = {"name": name, "state": state, "done": data.get("done") or 0, "size": data.get("size") or 0}
    for key in ("error", "kind") if state != "done" else ("path", "bytes", "sha256"):
        if data.get(key) is not None:
            out[key] = data[key]
    return out


def has_cache_files(cache: Path) -> bool:
    """Is there anything in .rulz_cache that cache-pack would pack?"""
    if not cache.is_dir() or cache.is_symlink():
        return False
    for dirpath, dirs, names in os.walk(cache):
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(dirpath, d))]
        for n in names:
            p = os.path.join(dirpath, n)
            if n != CACHE_PLACED and not n.endswith((".tmp", ".part")) and os.path.isfile(p) and not os.path.islink(p):
                return True
    return False


def cache_listing(cache: Path) -> str:
    """A digest of what cache-pack would pack from this .rulz_cache: each file's relative posix path and size, sorted
    (symbolic links, the placed record and partial files left out, as the pack's cache_files). "" when there is
    nothing. Recorded by cache-place and given again by cache-state: the same listing means the run computed nothing
    new, so the PC does not pack and upload the cache again."""
    if not cache.is_dir() or cache.is_symlink():
        return ""
    rows = []
    for dirpath, dirs, names in os.walk(cache):
        dirs[:] = sorted(d for d in dirs if not os.path.islink(os.path.join(dirpath, d)))
        for n in sorted(names):
            if n == CACHE_PLACED or n.endswith((".tmp", ".part")):
                continue
            path = os.path.join(dirpath, n)
            try:
                st = os.lstat(path)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                rows.append(f"{os.path.relpath(path, cache).replace(os.sep, '/')}\t{st.st_size}")
    if not rows:
        return ""
    return hashlib.sha256("\n".join(sorted(rows)).encode("utf-8", "surrogatepass")).hexdigest()[:32]


def dataset_folder(name: str) -> Path:
    folder = DATASETS_DIR / name
    if folder.is_symlink() or not folder.is_dir():
        raise Refused(f"There is no dataset folder datasets/{name}.")
    return folder


def cmd_cache_pack(args) -> int:
    """Start (or find already going) the detached packing of datasets/<name>/.rulz_cache into
    output/_cachepack/<name>.rulzcache.zip; the password comes in the sent config (stdin of this program) and goes to
    the child through a pipe. A pack is made afresh on each call unless one is going. Answers cache-pack-state's
    shape: "failed" with kind "empty" at once when there is no cache to save."""
    name = unzip_name(args.name)
    try:
        job = json.loads(base64.b64decode(SENT_CONFIG).decode("utf-8")) if SENT_CONFIG else None
        password = str(job.get("password") or "")
    except (ValueError, TypeError, AttributeError, UnicodeError) as e:
        raise Refused(f"cache-pack needs {{password}} in the sent config ({type(e).__name__}).") from e
    folder = dataset_folder(name)
    state_path, lock_path = cachepack_paths(name)
    lock = hold_lock(lock_path)
    if lock is None:
        show(cachepack_status(name))
        return 0
    with lock:
        now = cachepack_status(name)
        if now["state"] in ("starting", "running"):
            show(now)
            return 0
        if not has_cache_files(folder / CACHE_DIR):
            write_json(state_path, {"name": name, "state": "failed", "done": 0, "size": 0, "pid": None,
                                    "updated": time.time(), "kind": "empty",
                                    "error": f"datasets/{name} has no cache to save (.rulz_cache is empty or missing)."})
            show(cachepack_status(name))
            return 0
        write_json(state_path, {"name": name, "state": "starting", "done": 0, "size": 0, "pid": None,
                                "updated": time.time()})
        CACHEPACK_DIR.mkdir(parents=True, exist_ok=True)
        z = cachepack_zip(name)
        child = {"name": name, "folder": str(folder), "root": folder.resolve().as_posix(), "zip": str(z),
                 "rel": z.as_posix(), "state": str(state_path), "password": password}
        password = ""
        flags = {"start_new_session": True} if sys.platform != "win32" else {
            "creationflags": getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
        proc = subprocess.Popen([sys.executable, "-c", PACK_BOOT], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, close_fds=True, **flags)
        proc.stdin.write((json.dumps(PACK_PROGRAM) + "\n" + json.dumps(child) + "\n").encode("utf-8"))
        proc.stdin.close()
        child = None
    time.sleep(0.5)
    show(cachepack_status(name))
    return 0


def cmd_cache_pack_state(args) -> int:
    show(cachepack_status(unzip_name(args.name)))
    return 0


def pack_parts(rel) -> tuple[str, ...]:
    """The parts of a relative posix path read from a pack, or Refused for one that could leave its folder."""
    if (not isinstance(rel, str) or not rel or "\0" in rel or "\\" in rel or rel.startswith("/")
            or re.match(r"^[A-Za-z]:", rel)):
        raise Refused(f"The cache pack names a path that is not allowed ({str(rel)[:80]!r}): nothing was placed.")
    parts = tuple(rel.split("/"))
    if any(p in ("", ".", "..") for p in parts):
        raise Refused(f"The cache pack names a path that leads out of its folder ({rel[:80]!r}): nothing was placed.")
    return parts


def no_links_below(base: Path, parts) -> bool:
    """No part of base/parts[0]/.../parts[-1] that exists is a symbolic link (base itself included)."""
    p = base
    for part in ("",) + tuple(parts):
        p = p / part if part else p
        try:
            if stat.S_ISLNK(os.lstat(p).st_mode):
                return False
        except OSError:
            return True  # missing from here on
    return True


def moved_keys(data: dict, old_root: str, new_root: str) -> dict:
    """A faces.json / bodies.json with each key under old_root (posix) moved under new_root (this system's form)."""
    out = {}
    for key, value in data.items():
        norm = key.replace("\\", "/") if os.sep == "\\" else key
        if norm.startswith(old_root + "/"):
            key = new_root + norm[len(old_root):].replace("/", os.sep)
        out[key] = value
    return out


def read_manifest(pack: Path) -> dict:
    """The pack's rulzcache.json, checked: Refused when it is missing, not ours or names an unsafe path."""
    path = pack / CACHE_MANIFEST
    if path.is_symlink() or not path.is_file():
        raise Refused(f"datasets/{pack.name} has no {CACHE_MANIFEST}: it is not a cache pack.")
    data = read_json(path)
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("pictures"), dict) \
            or not isinstance(data.get("root"), str):
        raise Refused(f"datasets/{pack.name}/{CACHE_MANIFEST} is not a cache pack's manifest (version 1).")
    for rel, row in data["pictures"].items():
        pack_parts(rel)
        if (not isinstance(row, list) or len(row) != 3 or not all(isinstance(v, int) and not isinstance(v, bool)
                                                                   for v in row[:2])
                or not isinstance(row[2], str) or not SHA256_HEX.fullmatch(row[2])):
            raise Refused(f"datasets/{pack.name}/{CACHE_MANIFEST} has a picture row that is not [size, mtime_ns, "
                          f"sha256] ({rel[:80]!r}): nothing was placed.")
    return data


def pack_cache_files(pack: Path) -> list[tuple[str, ...]]:
    """The parts of every file below <pack>/cache to place; Refused for a symbolic link anywhere in it."""
    root = pack / "cache"
    if not os.path.lexists(root):
        return []
    if root.is_symlink() or not root.is_dir():
        raise Refused(f"datasets/{pack.name}/cache is not a folder: nothing was placed.")
    rows = []
    for dirpath, dirs, names in os.walk(root):
        for n in list(dirs) + list(names):
            if os.path.islink(os.path.join(dirpath, n)):
                raise Refused(f"datasets/{pack.name} holds a symbolic link ({n[:80]!r}): nothing was placed.")
        for n in names:
            if n == CACHE_PLACED or n.endswith((".tmp", ".part")):
                continue
            rel = os.path.relpath(os.path.join(dirpath, n), root).replace(os.sep, "/")
            rows.append(pack_parts(rel))
    return sorted(rows)


def cmd_cache_place(args) -> int:
    """Put an unpacked cache pack (datasets/<pack>, unpacked by dataset-unzip) back into datasets/<name>: each listed
    picture with the same size and sha256 gets its recorded mtime back (so the cache keys match again), every cache
    file goes into datasets/<name>/.rulz_cache (one already there is kept), faces.json / bodies.json keys are moved to
    this folder's path when the pack was made elsewhere; then rulzcache_placed.json is written and the pack folder
    removed. Answers that record. Run again (the pack gone, or the same pack): the record that is there."""
    name, pack_name = unzip_name(args.name), unzip_name(args.pack)
    if name == pack_name:
        raise Refused("The cache pack and the dataset cannot be the same folder.")
    folder = dataset_folder(name)
    pack = DATASETS_DIR / pack_name
    cache = folder / CACHE_DIR
    placed_path = cache / CACHE_PLACED
    _, lock_path = cachepack_paths(name)
    lock = hold_lock(lock_path.with_name(lock_path.stem + "-place.lock"))
    if lock is None:
        raise Refused(f"A cache is being placed into datasets/{name} right now: try again.")
    with lock:
        before = read_json(placed_path) if not cache.is_symlink() else None
        if not os.path.lexists(pack):
            if isinstance(before, dict):
                show(before)
                return 0
            raise Refused(f"There is no unpacked cache pack datasets/{pack_name}.")
        if pack.is_symlink() or not pack.is_dir():
            raise Refused(f"datasets/{pack_name} is not a folder: nothing was placed.")
        mark = folder_mark(pack_name)
        if not UNZIP_MARK.fullmatch(mark):
            raise Refused(f"datasets/{pack_name} carries no hfzip mark: it is not an unpacked cache pack (left alone).")
        if isinstance(before, dict) and before.get("mark") == mark:  # placed already; only its removal was missed
            shutil.rmtree(pack, ignore_errors=True)
            show(before)
            return 0
        manifest = read_manifest(pack)
        files = pack_cache_files(pack)
        if os.path.lexists(cache) and (cache.is_symlink() or not cache.is_dir()):
            raise Refused(f"datasets/{name}/{CACHE_DIR} is not a folder: nothing was placed.")
        if not all(no_links_below(cache, parts[:-1]) for parts in files):
            raise Refused(f"datasets/{name}/{CACHE_DIR} holds a symbolic link where the pack's files go: nothing was "
                          f"placed.")
        resolved = folder.resolve()
        root_same = manifest["root"] == resolved.as_posix()
        matched = changed = missing = unrestored = 0
        for rel, (size, mtime_ns, sha) in sorted(manifest["pictures"].items()):
            parts = pack_parts(rel)
            if not no_links_below(folder, parts):
                missing += 1
                continue
            p = folder.joinpath(*parts)
            try:
                st = os.lstat(p)
            except OSError:
                missing += 1
                continue
            if not stat.S_ISREG(st.st_mode):
                missing += 1
            elif st.st_size != size:
                changed += 1
            elif st.st_mtime_ns == mtime_ns:
                matched += 1  # its key is the recorded one already
            elif sha256_file(p) != sha:
                changed += 1
            else:
                os.utime(p, ns=(st.st_atime_ns, mtime_ns))
                try:  # a file system that rounds times (or refuses them) does not give the key back
                    ok = os.lstat(p).st_mtime_ns == mtime_ns
                except OSError:
                    ok = False
                if ok:
                    matched += 1
                else:
                    unrestored += 1
        placed = kept = 0
        cache.mkdir(exist_ok=True)
        for parts in files:
            src, dst = pack.joinpath("cache", *parts), cache.joinpath(*parts)
            if not no_links_below(cache, parts[:-1]):
                raise Refused(f"datasets/{name}/{CACHE_DIR} changed while the cache was placed (a symbolic link).")
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
            except OSError:  # a file where the pack has a folder: its files are left out
                kept += 1
                continue
            if os.path.lexists(dst):
                kept += 1
                continue
            data = read_json(src) if (not root_same and parts[-1] in KEYED_BY_PATH) else None
            if isinstance(data, dict):
                write_json(dst, moved_keys(data, manifest["root"], str(resolved)))
                src.unlink()
            else:
                try:
                    os.rename(src, dst)
                except OSError:  # another file system
                    shutil.move(str(src), str(dst))
            placed += 1
        record = {"mark": mark, "placed": placed, "matched": matched, "changed": changed, "root_same": root_same,
                  "kept": kept, "missing": missing, "unrestored": unrestored, "pictures": len(manifest["pictures"]),
                  "at": time.time(), "listing": cache_listing(cache)}
        if unrestored:
            record["note"] = (f"{unrestored} picture(s) did not take their recorded time (the file system may round "
                              "times): their cache entries are computed again.")
        write_json(placed_path, record)
        shutil.rmtree(pack, ignore_errors=True)
    show(record)
    return 0


def cmd_cache_state(args) -> int:
    name = unzip_name(args.name)
    """{"name", "mark" (of the pack last placed, or ""), "listing" (cache_listing of .rulz_cache now), "placed_listing"
    (the listing right after that pack was placed, or "")}."""
    folder = DATASETS_DIR / name
    rec = read_json(folder / CACHE_DIR / CACHE_PLACED) if folder.is_dir() and not folder.is_symlink() else None
    rec = rec if isinstance(rec, dict) else {}
    show({"name": name, "mark": str(rec.get("mark") or ""),
          "listing": cache_listing(folder / CACHE_DIR) if folder.is_dir() and not folder.is_symlink() else "",
          "placed_listing": str(rec.get("listing") or "")})
    return 0


# ---------------------------------------------------------------- watchdog

WATCH_PROGRAM = r'''#!/usr/bin/env python3
"""RulZ AI Trainer's idle watchdog for a rented vast.ai instance. Written by rulz_agent.py (watchdog arm); do not edit.
It only ever stops its own instance: after N idle minutes it asks vast.ai with the container's own API key. Idle means
no run, no waiting queue entry, no LoRA test, nothing arriving (a growing file below models/sent or
datasets/.rulz_incoming, a running file-fetch, provisioning) and no live job of another RulZ trainer on the machine
(others_busy: a job record .webui_*job.json in a folder beside this install or in /workspace, or a run its race.json
lists, with a live process). Before any run was seen it also fires, unless the PC's manager touched
output/_watchdog/alive in the last 10 minutes. The program reads nothing of the trainer's code."""
import contextlib
import fnmatch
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
TESTS_FINAL = ("refused", "done", "stopped", "failed")
WORKSPACE = Path("/workspace")  # where the RulZ trainers are installed on a rented machine (beside each other)
JOB_RECORDS = ".webui_*job.json"  # a RulZ trainer's job records: training, a race's runner, preparation, encode, ...
CREATE_SLACK = 2.0  # the trainers' tolerance when they compare a process's create time with the recorded one
PROC = "/proc"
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


def proc_stat(pid, proc=None):
    """(state letter, start time in seconds since the epoch) of a process from <proc>/<pid>/stat, or None when there is
    no such process or no /proc: what psutil says, for a python that has no psutil."""
    proc = PROC if proc is None else proc
    try:
        fields = Path(proc, str(int(pid)), "stat").read_text().rsplit(")", 1)[1].split()
        btime = next(int(line.split()[1]) for line in Path(proc, "stat").read_text().splitlines()
                     if line.startswith("btime"))
        return fields[0], btime + int(fields[19]) / clk_tck()
    except (OSError, ValueError, IndexError, StopIteration, TypeError, OverflowError):
        return None


def windows_pid_alive(pid):
    """Without psutil and /proc on Windows: os.kill(pid, 0) there is CTRL_C_EVENT, so the process is asked for its exit
    code instead (259: still running)."""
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
    except (OSError, TypeError, ValueError, AttributeError, OverflowError):
        return False


def pid_alive(pid, created=None, slack=1.0, proc=None):
    """A live process (not a zombie) with this pid and, when created is given, this create time (within slack; within
    CREATE_SLACK at least when read from /proc, whose times are coarser)."""
    try:
        import psutil
    except ImportError:
        proc = PROC if proc is None else proc
        info = proc_stat(pid, proc)
        if info is None:
            if Path(proc).is_dir():
                return False  # no such process (or not one this can read)
            if os.name == "nt":
                return windows_pid_alive(pid)
            try:
                os.kill(int(pid), 0)
                return True
            except (OSError, TypeError, ValueError, OverflowError):
                return False
        if info[0] in ("Z", "X"):  # a finished job nobody reaped: os.kill(pid, 0) would call it alive for ever
            return False
        try:
            return created is None or abs(info[1] - float(created)) <= max(slack, CREATE_SLACK)
        except (TypeError, ValueError):
            return False
    try:
        found = psutil.Process(int(pid))
        if created is not None and not abs(found.create_time() - float(created)) <= slack:  # NaN: no match
            return False
        return found.is_running() and found.status() != psutil.STATUS_ZOMBIE
    except (TypeError, ValueError, OverflowError, psutil.Error):
        return False


def command_line(pid, proc=None):
    """A process's command line as one string, "" when it cannot be read: psutil's, else <proc>/<pid>/cmdline."""
    try:
        import psutil
    except ImportError:
        try:
            raw = Path(PROC if proc is None else proc, str(int(pid)), "cmdline").read_bytes()
            return raw.replace(b"\0", b" ").decode("utf-8", "replace").strip()
        except (OSError, TypeError, ValueError, OverflowError):
            return ""
    try:
        return " ".join(str(a) for a in (psutil.Process(int(pid)).cmdline() or []))
    except Exception:
        return ""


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


def tests_running(tests):
    try:
        folders = [d for d in Path(tests).iterdir() if d.is_dir() and not d.is_symlink()]
    except OSError:
        return False
    for d in folders:
        status = read_json(d / "status.json", {}) or {}
        if status.get("state") in TESTS_FINAL:
            continue
        pid = status.get("pid")
        try:
            young = time.time() - d.stat().st_mtime <= 120
        except OSError:
            continue
        if (pid is None and young) or (pid is not None and pid_alive(pid, status.get("pid_created"))):
            return True
    return False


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
PROVISION_WORDS = ("provision.sh", "provisioner", "install.sh", "download_models.sh")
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


def job_live(path, rec, since):
    """Does this job record (read from the file path) name a job that is going on? Not in a final state, and either its
    pid is alive with the recorded create time (within CREATE_SLACK), or, without a create time, its pid is a live
    python process and the file was written during this start of the container (since; None: not known)."""
    if not isinstance(rec, dict) or rec.get("state") in TESTS_FINAL:
        return False
    pid = rec.get("pid")
    if type(pid) is not int or pid <= 0:
        return False
    if rec.get("create_time") is not None:
        return pid_alive(pid, rec["create_time"], CREATE_SLACK)
    if not pid_alive(pid) or "python" not in command_line(pid):
        return False
    return since is None or os.stat(path).st_mtime >= since


def others_busy(root, places=None):
    """A live job of another RulZ trainer on this machine (RulZ Music Trainer beside this install: its training, a race,
    a preparation, an encode). Looks in every folder below places (default: /workspace and this install's parent
    folder), once per real path and never in this install itself (its own run is observe()'s "running"), at each
    .webui_*job.json there and at the runs of a race's race.json (<folder>/<job_dir>/race.json). Anything missing,
    unreadable or of the wrong shape counts as nothing."""
    own = os.path.normcase(os.path.realpath(str(root)))
    places = [WORKSPACE, Path(root).parent] if places is None else places
    boot = booted()
    since = None if boot is None else boot - REBOOT_SLACK
    seen = set()
    for place in places:
        try:
            names = sorted(os.listdir(str(place)))
        except OSError:
            continue
        for name in names:
            try:
                folder = os.path.realpath(os.path.join(str(place), name))
                key = os.path.normcase(folder)
                if key == own or key in seen or not os.path.isdir(folder):
                    continue
                seen.add(key)
                files = sorted(f for f in os.listdir(folder) if fnmatch.fnmatchcase(f, JOB_RECORDS))
            except (OSError, ValueError):
                continue
            for f in files:
                path = os.path.join(folder, f)
                try:
                    rec = read_json(path)
                    if not isinstance(rec, dict):
                        continue
                    if job_live(path, rec, since):
                        return True
                    job_dir = rec.get("job_dir")
                    if not isinstance(job_dir, str) or not job_dir:
                        continue
                    race = os.path.join(folder, job_dir, "race.json")
                    data = read_json(race) if os.path.isfile(race) else None
                    runs = data.get("runs") if isinstance(data, dict) else None
                    for run in runs if isinstance(runs, list) else []:
                        try:
                            if job_live(race, run, since):
                                return True
                        except Exception:
                            continue
                except Exception:  # one bad record never fails the look
                    continue
    return False


def observe(root, now=None, places=None):
    """What the machine shows now: the inputs of decide(). places: others_busy's (tests)."""
    now = time.time() if now is None else now
    root = Path(root)
    out = root / "output"
    job = read_json(root / ".webui_job.json", {}) or {}
    running = job.get("pid") is not None and pid_alive(job["pid"], job.get("create_time"))
    queue = read_json(out / "_queue.json", {}) or {}
    arriving = False
    for folder in (root / "models" / "sent", root / "datasets" / ".rulz_incoming"):
        newest = newest_mtime(folder, now - ARRIVE_WINDOW) if folder.is_dir() else None
        if newest is not None and now - newest < ARRIVE_WINDOW:
            arriving = True
    arriving = arriving or fetching(out / "_fetch", now) or provisioning(root, now)
    try:
        alive = (out / "_watchdog" / "alive").stat().st_mtime
    except OSError:
        alive = None
    try:
        others = others_busy(root, places)
    except Exception:  # a bad look at the other trainers never fails the whole look
        others = False
    return {"running": bool(running), "waiting": len(queue.get("waiting") or []), "paused": bool(queue.get("paused")),
            "tests": tests_running(out / "_tests"), "arriving": bool(arriving), "alive": alive, "booted": booted(),
            "others": bool(others)}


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
        if obs.get("running") or obs.get("tests") or obs.get("arriving") or obs.get("others") or waits:
            st["fired_at"] = now
            return st, None
        return (st, "stop") if now - st["fired_at"] >= RETRY_FIRED else (st, None)
    if obs.get("running"):
        st.update(seen_running=True, rebooted=False, idle_since=None, next_try=None)
        return st, None
    waits = obs.get("waiting", 0) > 0 and not (obs.get("paused") and st.get("rebooted"))
    # another RulZ trainer's live job holds it as a test does; it is not "a run was seen" (seen_running, rebooted stay)
    busy = bool(obs.get("tests") or obs.get("arriving") or obs.get("others") or waits)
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


def boot_timer_touch(name: str) -> None:
    """Touch a file the boot timer reads. Only where the timer is: the folder is never made here."""
    try:
        if BOOT_DIR.is_dir():
            (BOOT_DIR / name).touch()
            os.utime(BOOT_DIR / name, None)
    except OSError:
        pass


def boot_timer_contact() -> dict | None:
    """A look of the PC: tells the boot timer so, then reads its state (in this order: contract section 14) with
    `alive` (its program runs) and `off` (that file is there). None: no timer on this machine. Never fails the snapshot."""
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


def refuse_past_limit() -> None:
    """A machine that used up its hour limit (contract section 15) runs for a short time after a start, to save files:
    nothing new is started on it, whoever asks. (rulz_boot.cap_reached() is the same rule on the PC.)"""
    state = read_json(BOOT_DIR / "state.json")
    cap, ran = (state.get("cap"), state.get("ran")) if isinstance(state, dict) else (None, None)
    if isinstance(cap, int) and isinstance(ran, (int, float)) and ran >= 60 * cap:
        raise Refused("This machine has used up its hour limit: it only runs for a short time after a start, so that "
                      "files can be saved, and takes no new run or test.")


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
    except OSError as e:  # a full disk: the watchdog is ended all the same, and the PC is told below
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
    if failed is not None:
        raise failed
    return watchdog_block()


def cmd_watchdog(args) -> int:
    """arm --idle-minutes N | disarm | status | alive. Answers with the snapshot's watchdog block (arm adds can_stop and,
    when the key can't stop this instance, reason)."""
    if args.action == "arm":
        try:
            show(watchdog_arm(args.idle_minutes))
        except OSError:  # a full disk: nothing may be left that stops this machine, so the boot timer guards it again
            boot_timer_off(False)
            raise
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


def tests_running_count() -> int:
    try:
        return len(running_tests())
    except (Refused, OSError):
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


PROOF_THREADS = 4  # hashing gives up the interpreter's lock, so several files are read at once


def proof_walk(root: Path) -> tuple[dict[str, tuple], list[dict]]:
    """({path below root: (size, mtime in ns, inode)}, [{"path", "why"}]) of everything below root: hidden files, *.part
    files and training states included, nothing left out. What cannot be proven (a link, a folder that cannot be listed,
    something that is no file) is a problem, never skipped."""
    files, problems = {}, []

    def rel(p):
        return Path(p).relative_to(root).as_posix()

    def failed(e):
        problems.append({"path": rel(e.filename) if e.filename else ".",
                         "why": f"cannot be listed ({type(e).__name__})"})
    for folder, dirs, names in os.walk(root, onerror=failed, followlinks=False):
        for name in list(dirs):
            if (Path(folder) / name).is_symlink():
                dirs.remove(name)
                problems.append({"path": rel(Path(folder) / name), "why": "is a link"})
        for name in names:
            p = Path(folder) / name
            try:
                st = p.lstat()
            except OSError as e:
                problems.append({"path": rel(p), "why": f"cannot be read ({type(e).__name__})"})
                continue
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                problems.append({"path": rel(p), "why": "is a link" if stat.S_ISLNK(st.st_mode) else "is not a file"})
                continue
            files[rel(p)] = (st.st_size, st.st_mtime_ns, st.st_ino)
    return files, problems


def proof_of(root: Path) -> dict:
    """{"v": 1, "complete": True, "files": [{"path", "size", "mtime", "sha256"}], "problems": [{"path", "why"}]} of a
    folder (mtime in ns). A file that changed, came or went while everything was hashed is a problem and not in
    `files`."""
    from concurrent.futures import ThreadPoolExecutor

    before, problems = proof_walk(root)

    def hashed(name):
        try:
            digest = sha256_file(root / name)
            st = (root / name).lstat()
        except OSError as e:
            return name, "", f"cannot be read ({type(e).__name__})"
        same = (st.st_size, st.st_mtime_ns, st.st_ino) == before[name]
        return name, digest, "" if same else "changed while it was read"
    with ThreadPoolExecutor(PROOF_THREADS) as pool:
        done = list(pool.map(hashed, sorted(before)))
    after, again = proof_walk(root)
    known = {p["path"] for p in problems}
    problems += [p for p in again if p["path"] not in known]
    files = []
    for name, digest, why in done:
        if not why and after.get(name) != before[name]:
            why = "changed while the files were checked"
        if why:
            problems.append({"path": name, "why": why})
        else:
            files.append({"path": name, "size": before[name][0], "mtime": before[name][1], "sha256": digest})
    problems += [{"path": name, "why": "appeared while the files were checked"}
                 for name in sorted(set(after) - set(before))]
    return {"v": 1, "complete": True, "files": files, "problems": problems}


def cmd_proof(args) -> int:
    """SHA-256 and size of every file below output/, before the machine is deleted. Which of them have to be on the PC
    is the PC's decision (rulz_proof.py). --list: the same without the hashing, for a quick look whether anything
    changed since. `output`: whether there is such a folder at all."""
    if OUTPUT.is_symlink():
        raise Refused("output/ is a link, so what is in it cannot be proven")
    there = OUTPUT.is_dir()
    done = {"v": 1, "complete": True, "files": [], "problems": []}
    if there and args.list:
        files, done["problems"] = proof_walk(OUTPUT)
        done["files"] = [{"path": name, "size": st[0], "mtime": st[1]} for name, st in sorted(files.items())]
    elif there:
        done = proof_of(OUTPUT)
    show(dict(done, output=there, base=str(OUTPUT.resolve())))
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rulz_agent", description="RulZ AI Trainer's runs on this machine")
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
    p.add_argument("--console", action="store_true", help="console.log (the job's stdout and tracebacks)")
    p.add_argument("--grep", help="only the lines matching this regular expression")
    p = command("probes", cmd_probes, True)
    p.add_argument("--last", type=int, default=0, help="only the last n probes")
    p.add_argument("--full", action="store_true", help="every field, per-seed scores and image paths included")
    p = command("config", cmd_config, True)
    p.add_argument("--diff", metavar="OTHER_JOB", help="only the settings that differ, as {key: [this, other]}")
    p.add_argument("--json", action="store_true", help="the settings as JSON")
    p = command("snapshot", cmd_snapshot)
    p.add_argument("--jobs", type=int, default=100, help="how many jobs to list, newest first")
    command("record", cmd_record, True)
    command("poll", cmd_poll, True)
    p = command("files", cmd_files, True)
    p.add_argument("--tests", metavar="TEST_ID")
    p.add_argument("--what", action="append", choices=("logs", "probes", "samples", "maps", "loras", "best", "all", "tree", "states"))
    p.add_argument("--step", type=int, help="only this step's images and LoRA")
    p = command("proof", cmd_proof)
    p.add_argument("--list", action="store_true")
    p = command("test-start", cmd_test_start)
    p.add_argument("--keep-done", action="store_true",
                   help="start the same test again: what it finished is kept, a done one is left as it is")
    p = command("test-status", cmd_test_status)
    p.add_argument("test_id", nargs="?")
    p = command("test-stop", cmd_test_stop)
    p.add_argument("test_id")
    p = command("start", cmd_start)
    p.add_argument("--job", required=True, help="the new run's job name")
    p.add_argument("--from", dest="base", metavar="JOB", help="start from this job's config")
    p.add_argument("--preset", default="")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--race-rows", default="", metavar="NAME[,NAME]",
                   help="of a race config, keep only these configurations (one alone: a plain run with its settings)")
    p.add_argument("--overwrite", action="store_true",
                   help="start afresh under a name whose folder holds an earlier run (that folder is moved aside)")
    p.add_argument("--ignored-areas", action="store_true",
                   help="a dataset on its way here has ignored areas: refuse when this install is too old to know them")
    p.add_argument("--dry-run", action="store_true", help="check everything, show the plan, queue nothing")
    p.add_argument("--resume-queue", action="store_true", help="also resume the queue when it is paused")
    p = command("stop", cmd_stop)
    p.add_argument("--job", default="", help="only when this is the running job (nothing is touched otherwise)")
    p.add_argument("--kill", action="store_true", help="kill the process: no final save, a waiting queue pauses")
    p = command("ask", cmd_ask)
    p.add_argument("what", choices=tuple(ASK_FILES), help="save the LoRA, or render the samples, after this step")
    p.add_argument("--job", default="", help="only when this is the running job (nothing is touched otherwise)")
    p = command("queue", cmd_queue)
    p.add_argument("action", nargs="?", choices=("show", "pause", "resume", "remove"), default="show")
    p.add_argument("id", nargs="?", help="remove: the waiting run's id")
    p = command("update", cmd_update)
    p.add_argument("--check", action="store_true", help="fetch and say what would change, change nothing")
    p.add_argument("--branch", default="", help="default: the checkout's branch, else RULZ_BRANCH or app/rulz-trainer")
    p.add_argument("--discard", action="store_true", help="replace files changed here (by rulz_remote.py sync)")
    p.add_argument("--force", action="store_true", help="even while a run goes")
    p.add_argument("--reinstall", action="store_true", help="run install.sh even when the requirements are the same")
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
    p = command("drive-hash", cmd_drive_hash)
    p.add_argument("name", nargs="?", help="the job; {paths} come in the sent config")
    p.add_argument("--cachepack", metavar="NAME", help="instead of a job: the finished cache pack of datasets/NAME")
    p = command("drive-put", cmd_drive_put)
    p.add_argument("name", nargs="?", help="the job; {path, size, mtime, sha256, id, address} come in the sent config")
    p.add_argument("--cachepack", metavar="NAME", help="instead of a job: the finished cache pack of datasets/NAME")
    p = command("drive-state", cmd_drive_state)
    p.add_argument("name", nargs="?", help="the job; {path} comes in the sent config")
    p.add_argument("--cachepack", metavar="NAME", help="instead of a job: the finished cache pack of datasets/NAME")
    p = command("dataset-unzip", cmd_dataset_unzip)
    p.add_argument("--zip", required=True, help="the zip below models/sent/<12 hex>/; {password, mark} in the sent config")
    p.add_argument("--name", required=True, help="the dataset folder it becomes: datasets/<name>")
    p = command("unzip-state", cmd_unzip_state)
    p.add_argument("--name", required=True)
    p = command("unzip-stop", cmd_unzip_stop)
    p.add_argument("--name", required=True)
    p = command("cache-pack", cmd_cache_pack)
    p.add_argument("--name", required=True, help="the dataset folder datasets/<name>; {password} in the sent config")
    p = command("cache-pack-state", cmd_cache_pack_state)
    p.add_argument("--name", required=True)
    p = command("cache-place", cmd_cache_place)
    p.add_argument("--name", required=True, help="the dataset folder the cache goes into")
    p.add_argument("--pack", required=True, help="the unpacked cache pack folder in datasets/ (removed when placed)")
    p = command("cache-state", cmd_cache_state)
    p.add_argument("--name", required=True)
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
