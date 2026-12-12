"""Score sample folders runs started from the new UI's Compare page, and the GPU they hold.

Each run is a folder output/_compare/<id>/ (id: sf<YYYYmmdd>-<HHMMSS>-<4 hex>):

    run.json      what was asked (runs as name and folder, references, baseline, device, face weight), the pid and
                  its create time (written under the start lock right after the launch)
    status.json   kept current by `python -m rulztrainer.score_folders ... --status` (score_folders.StatusFile)
    STOP          asks the run to stop
    run.log       the process's output
    likeness_runs.xlsx, likeness_runs.json   the result (score_folders.export)

The holder: a live run holds its device from the moment its folder exists; so does the classic page's in-process
scoring while it runs (claim / release, with an owner token). A run is live while it is not in a final state and:
its process runs (the pid from run.json, else the one the process wrote itself into status.json, with its create
time when known: a pid another process has now is not the run); or, with no pid yet, for START_GRACE seconds after the
folder was made (the gap between the folder and the process). A run.json or status.json that cannot be read (being
replaced) is read once more, then counts as live, never as failed. When the process cannot be told apart from another
one with its pid (no create time recorded and none readable, or no psutil on Windows), the run counts as failed once
nothing (status.json, run.json, the folder) changed for STALE_AFTER seconds: never live forever. A process confirmed by
its create time is live however quiet it is (a first model download can be long); Stop or ending the process frees
the GPU then. An unreadable run.json leaves the device unknown: such a run holds every GPU. busy_gpus() and holder()
are what training's Start, the queue, the LoRA tester and intruder reduction read (webui.sf_busy_gpus /
sf_holder_text). Nothing here imports torch.
"""
from __future__ import annotations

import json
import re
import secrets
import threading
import time
from pathlib import Path

ID_RE = re.compile(r"^sf\d{8}-\d{6}-[0-9a-f]{4}$")
FINAL_STATES = ("done", "failed", "stopped")
START_GRACE = 120.0
STALE_AFTER = 1800.0  # seconds without a change before a run whose process cannot be verified counts as failed
LOOK_AT = 30  # newest run folders looked at for a live one
REASON = "a Score sample folders run uses it"
UNKNOWN = "unknown"  # the device of a run whose run.json cannot be read: it holds every GPU
READ_RETRY = 0.05  # seconds before an unreadable file is read once more

_claim_lock = threading.Lock()
_claim: dict | None = None


def new_id(now: float | None = None) -> str:
    return time.strftime("sf%Y%m%d-%H%M%S", time.localtime(time.time() if now is None else now)) + \
        f"-{secrets.token_hex(2)}"


def read_json(path: Path) -> dict | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_json(path: Path, data: dict) -> None:
    from .loratest import write_json as atomic_write

    atomic_write(Path(path), data)


def inside(root, folder) -> Path | None:
    """`folder` resolved, when it is a direct child of the resolved `root` (no link or junction out of it), else
    None."""
    try:
        base = Path(root).resolve()
        real = Path(folder).resolve()
    except (OSError, RuntimeError):
        return None
    return real if real.parent == base else None


def run_dirs(root) -> list[Path]:
    """The run folders, newest first (a link or junction that leads out of root is not one)."""
    try:
        base = Path(root).resolve()
        found = [p for p in Path(root).iterdir() if ID_RE.match(p.name) and p.is_dir()]
    except (OSError, RuntimeError):
        return []
    out = []
    for p in found:
        try:
            if p.resolve().parent == base:
                out.append(p)
        except (OSError, RuntimeError):
            continue
    return sorted(out, key=lambda p: p.name, reverse=True)


def _read(path: Path) -> tuple[dict | None, bool]:
    """(the file's object or None, unreadable): a file there that cannot be read (being replaced, half written) is
    read once more after READ_RETRY seconds before it counts as unreadable."""
    data = read_json(path)
    if data is not None:
        return data, False
    if not Path(path).exists():
        return None, False
    time.sleep(READ_RETRY)
    data = read_json(path)
    return data, data is None and Path(path).exists()


def _mtime(path: Path) -> float | None:
    try:
        return Path(path).stat().st_mtime
    except OSError:
        return None


def _is_pid(pid) -> bool:
    return isinstance(pid, int) and not isinstance(pid, bool) and pid > 0


def _is_time(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _created_of(pid: int) -> float | None:
    """The process's create time (psutil), None when psutil is missing or the process cannot be read."""
    try:
        import psutil

        return psutil.Process(pid).create_time()
    except Exception:  # noqa: BLE001
        return None


def _last_change(d: Path, meta: dict, st: dict) -> float:
    """The newest sign of life of a run: status.json's "updated", the files' and the folder's change times, run.json's
    "created"."""
    times = [t for t in (st.get("updated"), meta.get("created"), _mtime(d / "status.json"), _mtime(d / "run.json"),
                         _mtime(d)) if _is_time(t)]
    return max(times) if times else 0.0


def state_of(folder, now: float | None = None) -> str:
    """queued (no process yet, within START_GRACE) | loading | scoring | saving | done | failed | stopped (see the
    module's notes): a run whose process is gone, or whose pid another process now has, before a final state is
    failed; an unreadable file never makes a run failed."""
    from .loratest import pid_alive

    d = Path(folder)
    now = time.time() if now is None else now
    meta, meta_bad = _read(d / "run.json")
    st, st_bad = _read(d / "status.json")
    meta, st = meta or {}, st or {}
    state = st.get("state") if isinstance(st.get("state"), str) else ("loading" if st_bad else "queued")
    if state in FINAL_STATES:
        return state
    if meta.get("failed"):
        return "failed"
    last = _last_change(d, meta, st)
    pid, created = meta.get("pid"), meta.get("pid_created")
    if not _is_pid(pid):
        pid, created = st.get("pid"), st.get("pid_created")
    if not _is_pid(pid):
        if meta_bad or st_bad:  # (being replaced: live, but not for ever)
            return state if now - last <= STALE_AFTER else "failed"
        started = meta.get("created") if _is_time(meta.get("created")) else (_mtime(d) or 0.0)
        return "queued" if now - started <= START_GRACE else "failed"
    if not pid_alive(pid, created if _is_time(created) else None):
        return "failed"
    if _is_time(created):
        return state  # its very process
    # no create time recorded: tell the run's process from a later one with the same pid by when it started
    started = meta.get("created") if _is_time(meta.get("created")) else _mtime(d)
    seen = _created_of(pid)
    if seen is not None and _is_time(started):
        return state if started - 5.0 <= seen <= started + START_GRACE else "failed"
    return state if now - last <= STALE_AFTER else "failed"  # (cannot be told: no psutil)


def live(root, now: float | None = None) -> str | None:
    """The id of a run that is going (not final), else None."""
    for d in run_dirs(root)[:LOOK_AT]:
        if state_of(d, now) not in FINAL_STATES:
            return d.name
    return None


def claim(device: str) -> str | None:
    """The classic page's in-process scoring holds `device` while it runs: the claim's owner token, or None when
    another claim is held. release(token) lets it go."""
    global _claim
    with _claim_lock:
        if _claim is not None:
            return None
        token = secrets.token_hex(8)
        _claim = {"device": device, "since": time.time(), "token": token}
        return token


def release(token: str | None = None) -> bool:
    """Let the claim go: only the one `token` names (a late release never frees a newer claim). token None lets any
    claim go (tests). True when one was let go."""
    global _claim
    with _claim_lock:
        if _claim is None or (token is not None and _claim.get("token") != token):
            return False
        _claim = None
        return True


def claimed() -> dict | None:
    with _claim_lock:
        return dict(_claim) if _claim is not None else None


def holder(root, now: float | None = None) -> dict | None:
    """{"id" (None for the classic page's), "device"} of the scoring that runs now, else None."""
    c = claimed()
    if c is not None:
        return {"id": None, "device": c["device"]}
    rid = live(root, now)
    if rid is None:
        return None
    meta, _ = _read(Path(root) / rid / "run.json")
    # (no readable run.json: just made, or being replaced; its device is not known, so it holds every GPU)
    return {"id": rid, "device": UNKNOWN if meta is None else str(meta.get("device") or "cpu")}


def _on_gpu(device) -> bool:
    return str(device).startswith("cuda") or device == UNKNOWN


def busy_gpus(gpus, root, now: float | None = None) -> dict[str, str]:
    """{device: REASON} for the GPU the scoring that runs now uses (a CPU run holds none; one whose device is unknown
    holds them all), among `gpus` (None: any)."""
    h = holder(root, now)
    if h is None or not _on_gpu(h["device"]):
        return {}
    if h["device"] == UNKNOWN:
        return {g: REASON for g in gpus} if gpus is not None else {"cuda:0": REASON}
    dev = "cuda:0" if h["device"] == "cuda" else h["device"]
    return {dev: REASON} if gpus is None or dev in gpus else {}


def holder_text(root, now: float | None = None) -> str | None:
    """A refusal for a start beside a scoring run that holds a GPU: "Score sample folders run <id> is using cuda:0..."
    (None when there is none, or it runs on the CPU)."""
    h = holder(root, now)
    if h is None or not _on_gpu(h["device"]):
        return None
    who = f"Score sample folders run {h['id']}" if h["id"] else "Score sample folders (the classic page)"
    dev = "a GPU (its run.json cannot be read)" if h["device"] == UNKNOWN else h["device"]
    return f"Not started: {who} is using {dev}. Wait for it or stop it first."
