"""What the new UI's top bar shows (GET /api/v1/state and the live topics "current" and "machine"), built from the job
state (jobs.JOB) and the hooks webui.py hands over. Every function here reads files or processes: call them off the
event loop. A reader that fails makes its object null (the run: idle), never an error for the whole answer; an object
that is there has every field web/src/types.ts declares non-null filled in."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import jobs
from .jobs import JOB, JobState
from .runs import state_of


@dataclass
class Hooks:
    """What lives in webui.py and the API reads, as callables (webui.new_ui_hooks makes the real ones; tests pass
    fakes). A hook left None reads as unknown."""
    version: str = ""
    instance: Callable[[], dict | None] = lambda: None  # webui.VAST_INSTANCE: {"id", ...} on a vast.ai instance
    run_activity: Callable[..., dict] | None = None  # webui.run_activity(job_dir, status, now, cpu)
    job_cpu_percent: Callable[[], float | None] | None = None
    queue_snapshot: Callable[[], dict] | None = None  # webui.QUEUE.snapshot(): {"waiting": [...], "paused": bool}
    autostop: Callable[[], Any] | None = None  # webui.AUTOSTOP (machine.AutoStop: armed, seconds_left())
    disk_rows: Callable[[], list[dict]] | None = None  # machine.disks(...) for the runs and models folders
    vast_account: Callable[[], dict | None] | None = None  # vastui.WATCH.snapshot() on a PC, else None
    history_job_dir: Callable[[dict, list], Any] | None = None  # webui.history_job_dir(record, records)
    fleet: Callable[[], Any] | None = None  # webui.fleet (None on an instance)
    history_root: Callable[[], Any] | None = None  # rulztrainer.history.history_dir (None: api.mount's default)
    # webui.headless_form(notify=None): the classic Train form and its Model rules without a page (the settings draft)
    form_factory: Callable[..., Any] | None = None
    draft_file: Any = None  # webui.DRAFT_FILE (.webui_draft.json): where the draft is kept (None: in memory only)
    job: JobState = field(default_factory=lambda: JOB)


IDLE_RUN = {"id": None, "job": "", "state": "idle", "stage": None, "step": None, "total": None, "frac": None,
            "eta_seconds": None, "setup": False, "setup_frac": None, "activity": None}


def _num(value) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _safe(fn, fallback):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001  (one broken reader must not break the whole answer)
        print(f"[new ui] {getattr(fn, '__name__', 'reader')}: {type(e).__name__}: {e}", flush=True)
        return fallback() if callable(fallback) else fallback


def instance_view(hooks: Hooks) -> dict | None:
    inst = hooks.instance() if hooks.instance else None
    return {"id": inst.get("id")} if isinstance(inst, dict) else None


def run_view(hooks: Hooks, run_id: Callable[[Any], str | None], now: float | None = None) -> dict:
    """The run pill: the job webui looks after (JOB), with the classic run strip's rules (webui.pill_tick)."""
    job_dir, running = jobs.current(hooks.job)  # folder and process read together (a start swaps them one at a time)
    st = jobs.read_status(job_dir)
    st = st if isinstance(st, dict) else {}
    shown = job_dir is not None and (running or bool(st))
    state = state_of(st, running)
    if state == "idle":
        return dict(IDLE_RUN)
    step, total = _num(st.get("step")) or 0, _num(st.get("total")) or 0
    stage = str(st.get("stage") or ("starting" if running else "")) or None
    eta = _num(st.get("eta"))
    act = None
    if running and job_dir is not None and hooks.run_activity is not None:
        cpu = hooks.job_cpu_percent() if hooks.job_cpu_percent is not None else None
        act = hooks.run_activity(job_dir, st, time.time() if now is None else now, cpu)
    setup = act is not None and step == 0 and not str(st.get("stage") or "").startswith("training")
    return {"id": run_id(job_dir) if shown else None, "job": job_dir.name if shown else "", "state": state,
            "stage": stage, "step": int(step), "total": int(total) or None,
            "frac": min(1.0, step / total) if total else None,
            "eta_seconds": int(round(eta)) if running and stage == "training" and eta and eta > 0 else None,
            "setup": bool(setup), "setup_frac": _num(act.get("frac")) if setup else None,
            "activity": {"text": str(act.get("text") or ""), "line": str(act.get("line") or ""),
                         "stale": bool(act.get("stale"))} if act is not None else None}


def queue_view(hooks: Hooks) -> dict | None:
    """{"waiting", "paused"}, or None when the queue cannot be read (the whole object unknown, never half of it)."""
    snap = hooks.queue_snapshot() if hooks.queue_snapshot is not None else None
    if not isinstance(snap, dict):
        return None
    return {"waiting": len(snap.get("waiting") or []), "paused": bool(snap.get("paused"))}


def autostop_view(hooks: Hooks) -> dict:
    stop = hooks.autostop() if hooks.autostop is not None else None
    if stop is None:
        return {"armed": False, "seconds_left": None}
    left = _num(stop.seconds_left())
    return {"armed": bool(getattr(stop, "armed", False)), "seconds_left": round(left, 1) if left is not None else None}


LEVELS = ("ok", "warning", "critical")


def machine_view(hooks: Hooks) -> dict | None:
    """The machine chip: the least free drive of the runs folder and the models folder; None when no drive could be
    read (the whole object unknown: level and the rows' numbers are never null inside it)."""
    rows = hooks.disk_rows() if hooks.disk_rows is not None else []
    out = []
    for r in rows or []:
        free, total = _num(r.get("free")), _num(r.get("total"))
        if free is None or total is None or r.get("level") not in LEVELS:
            continue
        out.append({"label": str(r.get("label") or ""), "free": round(free, 1), "total": round(total, 1),
                    "path": str(r.get("path") or "").replace("\\", "/"), "level": r.get("level")})
    if not out:
        return None
    low = min(out, key=lambda r: r["free"])
    return {"free_gb": low["free"], "level": low["level"],
            "rows": [{k: r[k] for k in ("label", "free", "total", "path")} for r in out]}


def credit_view(hooks: Hooks) -> dict | None:
    """{"dollars", "hours_left"} while something on the vast.ai account bills (its burn per hour is above 0), else
    None; always None on an instance. From the account watch's last look: nothing here calls vast.ai."""
    if instance_view(hooks) is not None or hooks.vast_account is None:
        return None
    snap = hooks.vast_account()
    acct = snap.get("account") if isinstance(snap, dict) else None
    if not isinstance(acct, dict):
        return None
    burn = acct.get("burn") if isinstance(acct.get("burn"), dict) else {}
    cost = _num(burn.get("per_hour"))
    if cost is None or cost <= 0:
        return None
    dollars, hours = _num(acct.get("credit")), _num(acct.get("hours_left"))
    if dollars is None:  # (billed, credit unknown: nothing to show in the chip's number)
        return None
    return {"dollars": round(dollars, 2), "hours_left": round(hours, 1) if hours is not None else None}


def current_topic(hooks: Hooks, run_id: Callable[[Any], str | None]) -> dict:
    return {"run": _safe(lambda: run_view(hooks, run_id), lambda: dict(IDLE_RUN)),
            "queue": _safe(lambda: queue_view(hooks), None),
            "autostop": _safe(lambda: autostop_view(hooks), {"armed": False, "seconds_left": None})}


def machine_topic(hooks: Hooks) -> dict:
    return {"machine": _safe(lambda: machine_view(hooks), None), "credit": _safe(lambda: credit_view(hooks), None)}


def full_state(hooks: Hooks, run_id: Callable[[Any], str | None], local: bool) -> dict:
    """GET /api/v1/state: every field always there (null when unknown)."""
    return {"version": hooks.version, "local": bool(local), "instance": _safe(lambda: instance_view(hooks), None),
            **current_topic(hooks, run_id), **machine_topic(hooks)}
