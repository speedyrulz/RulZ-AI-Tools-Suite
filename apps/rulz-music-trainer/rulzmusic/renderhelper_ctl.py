# Copied from rulztrainer 4.18.0 apps/RulzTrainer/rulztrainer/renderhelper_ctl.py
# Adapted for RulZ Music Trainer: GPUs are named by UUID (a GPU is refused when another helper uses it by UUID), no sampling-model options, MT state home.
"""Start and stop the "render on this PC" helper (python -m rulzmusic.renderhelper) for the WebUI's Fleet tab.

One helper per vast.ai instance, on one or several GPUs (a GPU belongs to one helper at a time). The helper is a child of the WebUI: its stdin is a pipe that
closes when the WebUI dies (the helper stops on stdin close), and stop_all() ends every helper when the WebUI exits.
No GPU is touched here: --list-gpus and the helper itself are run only when the user asks for them.

The command line and the status file are the contract's section 5 (_research/m7c-contract.md, amendments 3 and 11).
A GPU is identified by its UUID (`--list-gpus` prints it, the Fleet tab stores it): the helper maps it to this boot's
device number itself. A GPU without a UUID (no nvidia-smi) is identified by its index.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # apps/rulz-music-trainer: the helper runs with it as its working folder


def status_dir() -> Path:
    """MT: <state home>/render_helper, the state home of scripts/vast/music_identity.py (never RulZ AI Trainer's)."""
    vast = str(ROOT / "scripts" / "vast")
    if vast not in sys.path:
        sys.path.insert(0, vast)
    import music_identity  # noqa: PLC0415

    return music_identity.state_home() / "render_helper"


GPU_LIST_TTL = 60.0  # seconds a --list-gpus answer is reused
GPU_LIST_TIMEOUT = 90.0  # nvidia-smi is quick; the torch fallback can be slow
STALE_SECONDS = 30.0  # a running helper whose status file is older than this is said to be quiet

# state in the status file -> (short word, Material icon, level); level picks the theme colour (ok/warn/err/"")
STATES = {
    "connecting": ("Connecting", "sync", "warn"),
    "preparing": ("Preparing", "downloading", "warn"),
    "ready": ("Ready", "check_circle", "ok"),
    "idle": ("Ready", "check_circle", "ok"),
    "rendering": ("Rendering", "autorenew", "ok"),
    "not_ready": ("Not ready", "warning", "warn"),
    "stopped": ("Stopped", "stop_circle", ""),
    "error": ("Error", "error", "err"),
}
OFF = ("Stopped", "stop_circle", "")
# state of one GPU of a helper's pool (the status file's gpus) -> (short word, Material icon, level)
GPU_STATES = {
    "loading": ("Loading", "downloading", "warn"),
    "ready": ("Ready", "check_circle", "ok"),
    "rendering": ("Rendering", "autorenew", "ok"),
    "dropped": ("Dropped", "error", "err"),
    "load_failed": ("Not loaded", "warning", "warn"),
}


class Refused(Exception):
    """The helper was not started, and the message says why in plain words."""


def parse_gpus(text: str) -> list[dict]:
    """The helper's --list-gpus output ([{index, name, uuid, pci_bus_id, total_gb, free_gb}]), tolerating log lines before
    the JSON."""
    start = text.find("[")
    if start < 0:
        raise ValueError("no GPU list in the helper's output")
    data = json.loads(text[start:text.rindex("]") + 1])
    out = []
    for g in data:
        out.append({"index": int(g["index"]), "name": str(g.get("name") or f"GPU {g['index']}"),
                    "uuid": str(g.get("uuid") or ""), "pci_bus_id": str(g.get("pci_bus_id") or ""),
                    "total_gb": float(g.get("total_gb") or 0), "free_gb": float(g.get("free_gb") or 0)})
    return out


def gpu_label(g: dict) -> str:
    return f"{g['index']}: {g['name']} ({g['total_gb']:.0f} GB)" if g.get("total_gb") else f"{g['index']}: {g['name']}"


# MT: GPUs are told apart by UUID (RT used the index)
def gpu_key(g: dict) -> str:
    """What identifies a GPU across helpers: its UUID, else (no UUID known) its index."""
    uuid = str(g.get("uuid") or "").strip().lower()
    if uuid:
        return uuid[4:] if uuid.startswith("gpu-") else uuid
    return f"index:{int(g['index'])}"


def status_view(raw: dict | None, running: bool, exit_code: int | None = None, now: float | None = None,
                stopped: bool = False) -> dict:
    """What the card shows: {word, icon, level, text}. A word and an icon always, never colour alone.

    raw is the status file's content (or None when there is none yet); running says whether the process is alive."""
    now = time.time() if now is None else now
    raw = raw or {}
    state = str(raw.get("state") or "")
    if not running:
        if stopped:  # the user turned it off: Windows' terminate() gives exit code 1, which is not an error
            word, icon, level = OFF
            return {"word": word, "icon": icon, "level": level, "text": ""}
        if exit_code not in (None, 0) and state != "stopped":
            word, icon, level = STATES["error"]
            msg = raw.get("message") or f"The helper ended (exit code {exit_code}). See its log."
            return {"word": word, "icon": icon, "level": level, "text": str(msg)}
        word, icon, level = OFF
        return {"word": word, "icon": icon, "level": level, "text": str(raw.get("message") or "")}
    word, icon, level = STATES.get(state, STATES["connecting"])
    parts: list[str] = []
    if raw.get("job"):
        parts.append(str(raw["job"]))
    done = raw.get("rounds_done")
    if isinstance(done, (int, float)) and done:
        parts.append(f"{int(done)} round{'s' if int(done) != 1 else ''} done")
    secs = raw.get("last_seconds")
    if isinstance(secs, (int, float)) and secs:
        parts.append(f"last {secs:.1f} s")
    behind = raw.get("behind")
    if isinstance(behind, (int, float)) and behind:
        parts.append(f"{int(behind)} behind")
    gpus = [g for g in (raw.get("gpus") or []) if isinstance(g, dict)]
    if len(gpus) > 1:
        live = sum(1 for g in gpus if g.get("state") in ("ready", "rendering"))
        parts.append(f"{live} of {len(gpus)} GPUs")
    if raw.get("message"):
        parts.append(str(raw["message"]))
    stamp = raw.get("time")
    if isinstance(stamp, (int, float)) and now - stamp > STALE_SECONDS and state in ("rendering", "ready", "idle"):
        parts.append(f"no news for {int(now - stamp)} s")
        level = "warn"
    return {"word": word, "icon": icon, "level": level, "text": " · ".join(parts),
            "gpus": [{"device": g.get("device", ""), "name": g.get("name", ""),
                      **dict(zip(("word", "icon", "level"), GPU_STATES.get(g.get("state"), ("", "", ""))))}
                     for g in gpus]}


# MT: --gpu-uuid instead of RT's --device list, no sampling-model options
def helper_command(instance, gpus, status_file: Path) -> list[str]:
    """The helper's command line (contract section 5). gpus: {index, uuid, ...} dicts; their UUIDs go as --gpu-uuid (the
    helper maps them to this boot's device numbers), else --device cuda:N."""
    picked = [gpus] if isinstance(gpus, dict) else list(gpus)
    cmd = [sys.executable, "-m", "rulzmusic.renderhelper", "--instance", str(instance)]
    if picked and all(str(g.get("uuid") or "").strip() for g in picked):
        cmd += ["--gpu-uuid", ",".join(str(g["uuid"]).strip() for g in picked)]
    else:
        cmd += ["--device", ",".join(f"cuda:{int(g['index'])}" for g in picked)]
    return cmd + ["--status-file", str(status_file)]


class RenderHelpers:
    """The running helpers of this WebUI: instance id -> process."""

    def __init__(self, folder: Path | None = None, popen=subprocess.Popen, run=subprocess.run):
        self.dir = Path(folder) if folder else status_dir()
        self._popen, self._run = popen, run
        self._procs: dict[str, dict] = {}  # str(instance) -> {proc, gpu, gpu_name, log}
        self._lock = threading.Lock()
        self._gpus: tuple[float, list[dict], str] | None = None

    # ------------------------------------------------------------ GPUs
    def cached_gpus(self) -> list[dict]:
        """The last listing's GPUs (empty before one): never runs anything."""
        with self._lock:
            return list(self._gpus[1]) if self._gpus else []

    def list_gpus(self, force: bool = False) -> tuple[list[dict], str]:
        """(GPUs, error). Asks the helper's CLI (so torch is only imported in a child) and reuses the answer."""
        with self._lock:
            if not force and self._gpus and time.time() - self._gpus[0] < GPU_LIST_TTL:
                return self._gpus[1], self._gpus[2]
        gpus: list[dict] = []
        error = ""
        try:
            r = self._run([sys.executable, "-m", "rulzmusic.renderhelper", "--list-gpus"], cwd=str(ROOT),
                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=GPU_LIST_TIMEOUT, **_quiet())
            if r.returncode != 0:
                tail = (r.stderr or r.stdout or "").strip().splitlines()
                error = tail[-1] if tail else "The GPU list did not work."
            else:
                gpus = parse_gpus(r.stdout)
                if not gpus:
                    error = "No GPU was found on this PC."
        except subprocess.TimeoutExpired:
            error = "Listing this PC's GPUs took too long."
        except (OSError, ValueError, KeyError) as e:
            error = f"Could not list this PC's GPUs: {e}"
        with self._lock:
            self._gpus = (time.time(), gpus, error)
        return gpus, error

    # ------------------------------------------------------------ processes
    def status_file(self, instance) -> Path:
        return self.dir / f"{instance}.json"

    def _alive(self, entry: dict | None) -> bool:
        return bool(entry) and entry["proc"].poll() is None

    def running(self, instance) -> bool:
        with self._lock:
            return self._alive(self._procs.get(str(instance)))

    def gpu_of(self, instance) -> list[str] | None:
        """The GPU keys (UUID, else "index:N") a running helper uses (None when it is not running)."""
        with self._lock:
            e = self._procs.get(str(instance))
            return list(e["gpus"]) if self._alive(e) else None

    def gpu_user(self, gpu, except_instance=None) -> str | None:
        """The instance whose running helper uses this GPU ({index, uuid, ...} or a key), if any."""
        key = gpu if isinstance(gpu, str) else gpu_key(gpu)
        with self._lock:
            for iid, e in self._procs.items():
                if iid != str(except_instance) and key in e["gpus"] and self._alive(e):
                    return iid
        return None

    # MT: start(instance, gpus) takes {index, uuid, name} dicts; the conflict check is by UUID
    def start(self, instance, gpus) -> list[str]:
        """Start the helper for an instance on one GPU ({index, uuid, name, ...}) or several (a list of them); returns its
        command line. A GPU another helper uses (by UUID) refuses the whole start."""
        iid = str(instance)
        picked: dict[str, dict] = {}
        for g in ([gpus] if isinstance(gpus, dict) else list(gpus)):
            picked.setdefault(gpu_key(g), g)
        if not picked:
            raise Refused("Pick a GPU to render on first.")
        keys = list(picked)
        cmd = helper_command(iid, list(picked.values()), self.status_file(iid))
        # one lock from the checks to the registration (Popen is quick), so two starts at once cannot both pass them
        with self._lock:
            if self._alive(self._procs.get(iid)):
                raise Refused(f"The helper for instance {iid} is already running.")
            busy = {k: other for other, e in self._procs.items() if other != iid and self._alive(e) for k in e["gpus"]}
            for key in keys:
                if key in busy:
                    g = picked[key]
                    raise Refused(f"GPU {g['index']} ({g.get('name', '')}) is already rendering for instance "
                                  f"{busy[key]}. Pick another GPU, or turn that one off first.")
            self.dir.mkdir(parents=True, exist_ok=True)
            try:
                self.status_file(iid).unlink()  # a status from an earlier helper would pass for this one's
            except OSError:
                pass
            log = open(self.dir / f"{iid}.log", "w", encoding="utf-8")
            try:
                proc = self._popen(cmd, cwd=str(ROOT), stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                   **_quiet(group=True))
            except OSError as e:
                log.close()
                raise Refused(f"The helper did not start: {e}") from e
            old = self._procs.get(iid)
            self._procs[iid] = {"proc": proc, "gpus": keys, "log": log, "stopped": False,
                                "gpu_name": " + ".join(str(g.get("name") or "") for g in picked.values())}
        if old:  # a crashed helper's handles
            _close(old["proc"].stdin, old.get("log"))
        return cmd

    def stop(self, instance, wait: float = 10.0) -> None:
        with self._lock:
            e = self._procs.get(str(instance))
        if e is None:
            return
        proc = e["proc"]
        e["stopped"] = True
        if proc.poll() is None:
            # stdin first: the helper stops cleanly on stdin close (releases its round, writes "stopped"). On Windows
            # terminate() is TerminateProcess, so its own signal handler never runs.
            _close(proc.stdin)
            try:
                proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                except OSError:
                    pass
            except OSError:
                pass
        _close(proc.stdin, e.get("log"))

    def stop_all(self) -> None:
        with self._lock:
            ids = list(self._procs)
        for iid in ids:
            self.stop(iid)

    # ------------------------------------------------------------ status
    def read_status(self, instance) -> dict | None:
        try:
            return json.loads(self.status_file(instance).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def view(self, instance) -> dict:
        """The status line of an instance's helper: {word, icon, level, text, gpu_name, running}."""
        iid = str(instance)
        with self._lock:
            e = self._procs.get(iid)
        running = self._alive(e)
        code = e["proc"].poll() if e else None
        v = status_view(self.read_status(iid) if e else None, running, code, stopped=bool(e and e.get("stopped")))
        v["running"] = running
        v["gpu_name"] = e["gpu_name"] if e else ""
        return v


def _close(*files) -> None:
    for f in files:
        try:
            if f:
                f.close()
        except OSError:
            pass


def _quiet(group: bool = False) -> dict:
    """No console window on Windows; with group, its own process group so Ctrl+C of the WebUI's console is not its."""
    if sys.platform == "win32":
        flags = subprocess.CREATE_NO_WINDOW | (subprocess.CREATE_NEW_PROCESS_GROUP if group else 0)
        return {"creationflags": flags}
    return {"start_new_session": True} if group else {}
