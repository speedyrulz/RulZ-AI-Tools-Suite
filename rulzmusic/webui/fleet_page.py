"""Fleet: watch every vast.ai instance's run in one place, manage the multi-instance queue (single runs, whole races
and split races), configure automatic download rules, and manage past runs (downloads, run reports, compare, forget
and Recycle Bin removal).
"""
from __future__ import annotations

import asyncio
import atexit
import copy
import ctypes
import importlib
import inspect
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable

from nicegui import app as nicegui_app
from nicegui import background_tasks, run, ui

from . import app as app_mod
from . import frame as frame_mod
from .. import renderhelper_ctl
from . import runconfig, settings, state, vastui
from .frame import StatusBadge, frame, notify_error, notify_ok
from .theme import PALETTE, button, named
from .widgets import card, folder_input, page_title

VAST_DIR = Path(__file__).resolve().parents[2] / "scripts" / "vast"
if str(VAST_DIR) not in sys.path:
    sys.path.insert(0, str(VAST_DIR))
import music_identity  # noqa: E402

APP = music_identity.APP
RT_APP = music_identity.RT_APP

DOWNLOAD_KINDS = {
    "logs": "Logs and settings",
    "samples": "Samples",
    "exports": "Exported LoRA",
    "checkpoints": "Checkpoints",
    "delta": "Fine-tune delta",
}
DOWNLOAD_MODES = {
    "off": "Never",
    "end": "When the run ends",
    "during": "While it runs",
}
FLEET_SOURCES = {
    "form": "The Train page's settings",
    "run": "A past run's settings",
    "file": "A config file on this computer",
}
FLEET_STATES: dict[str, tuple[str, str, str]] = {
    "running": ("Training", "play_circle", "ok"),
    "starting": ("Starting", "hourglass_top", "ok"),
    "idle": ("Idle", "check_circle_outline", "info"),
    "new": ("Connecting", "schedule", "info"),
    "updating": (f"Updating {APP}", "system_update_alt", "warn"),
    "rebooting": ("Rebooting", "restart_alt", "warn"),
    "unreachable": ("Out of reach", "cloud_off", "warn"),
    "off": ("Paused", "pause_circle", "info"),
    "gone": ("Stopped or destroyed", "cancel", "danger"),
}
FLEET_PULL_WORDS: dict[str, tuple[str, str]] = {
    "going": ("Downloading", "downloading"),
    "done": ("Downloaded", "check_circle"),
    "failed": ("Failed", "error_outline"),
}

# Overridable adapters for tests (can also be supplied on `kit` or `services.modules`).
PLAN_QUEUE: Callable[..., dict] | None = None
RACE_PLAN: Any | None = None
RUNREPORT: Any | None = None
PREFILL: dict[str, Any] = {}
_REPORT_BUSY: set[str] = set()
RENDER_HELPERS: Any | None = None  # MT 0.10.0: the "Render on this PC" helpers of this WebUI (tests put a fake here)
_RENDER_PREF: dict[str, list[str]] = {}  # instance id -> the GPU keys (UUIDs) picked for "Render on this PC"


def render_helpers() -> Any:
    """The "Render on this PC" helpers of this WebUI (renderhelper_ctl.py): one for the whole process. They end when
    the WebUI shuts down and when the interpreter exits."""
    global RENDER_HELPERS
    if RENDER_HELPERS is None:
        RENDER_HELPERS = renderhelper_ctl.RenderHelpers()
        nicegui_app.on_shutdown(stop_render_helpers)
        atexit.register(stop_render_helpers)
    return RENDER_HELPERS


def stop_render_helpers() -> None:
    if RENDER_HELPERS is not None:
        RENDER_HELPERS.stop_all()


class _TakenSet(set):
    """A set of taken run/race names that is also callable (`name in taken` and `taken(name)` both work)."""

    def __call__(self, name: str) -> bool:
        return name in self


def prefill_add(config: dict | None = None, job: str = "", race: dict | None = None,
                split: bool = False, source: str = "form") -> None:
    """Prefill the Fleet tab's Add a run form (used when jumping from the Train page)."""
    data = {
        "config": copy.deepcopy(config) if isinstance(config, dict) else None,
        "job": str(job or ""),
        "race": copy.deepcopy(race) if isinstance(race, dict) else None,
        "split": bool(split),
        "source": str(source or "form"),
    }
    PREFILL.clear()
    PREFILL.update(data)
    try:
        st = state.get()
        st.fleet_prefill = dict(data)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass


# ----------------------------------------------------------------------------------------------------------------
# Formatting and helpers
# ----------------------------------------------------------------------------------------------------------------

# MT 0.11: Fleet watches. Plain labels for the numbers a watch can be set on, grouped as rulz_fleet.METRICS is.
WATCH_GROUPS: dict[str, dict[str, str]] = {
    "Run": {
        "loss": "Loss",
        "avg_loss": "Average loss",
        "step": "Step",
        "steps": "Total steps",
        "eta_seconds": "Time left (seconds)",
        "peak_vram_gb": "Peak GPU memory (GB)",
    },
    "Last probe": {
        "drift": "Style drift",
        "held_out": "Held-out similarity",
        "wer_change": "Lyric WER change",
        "pq": "Audio quality (PQ)",
        "flagged": "Memorization flags",
    },
    "Machine": {
        "disk_free_gb": "Free disk (GB)",
        "gpu_temp": "GPU temperature",
        "gpu_util": "GPU use (%)",
        "gpu_mem_mb": "GPU memory used (MB)",
    },
}
WATCH_LABELS: dict[str, str] = {k: v for group in WATCH_GROUPS.values() for k, v in group.items()}
WATCH_EVENT_KINDS_BAD = ("watch", "run_failed", "run_lost", "dispatch_failed", "instance_down", "instance_gone",
                         "download_failed")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def watch_metric_label(metric: Any) -> str:
    return WATCH_LABELS.get(str(metric), str(metric))


def watch_metric_options(metrics: Any = None) -> dict[str, str]:
    """The Number select's options (metric -> "Group: label"), in group order. A metric the fleet module knows and
    this page has no words for is listed under its own name; one the page has words for but the module lacks is left
    out."""
    known = list(metrics) if metrics else [k for g in WATCH_GROUPS.values() for k in g]
    out: dict[str, str] = {}
    for group, items in WATCH_GROUPS.items():
        for key, label in items.items():
            if key in known:
                out[key] = f"{group}: {label}"
    for key in known:
        out.setdefault(key, f"Other: {key}")
    return out


def watch_row(watch: dict, instances: dict[Any, str] | None = None) -> dict[str, str]:
    """One watch as the list shows it (plain text per column)."""
    inst = watch.get("instance")
    names = instances or {}
    fired = int(watch.get("fired") or 0)
    return {
        "number": watch_metric_label(watch.get("metric")),
        "direction": "goes above" if watch.get("op") == "above" else "goes below",
        "value": f"{float(watch.get('value') or 0):g}",
        "job": str(watch.get("job") or "any job"),
        "instance": str(names.get(inst) or f"instance {inst}") if inst else "any instance",
        "note": str(watch.get("note") or ""),
        "repeat": "fires every time" if watch.get("repeat") else "fires once per run",
        "fired": f"fired {fired}x" if fired else "has not fired",
    }


def watch_event_row(event: dict, instances: dict[Any, str] | None = None) -> dict[str, Any]:
    """One Fleet event as the list shows it: time, kind, run, instance, text."""
    kind = str(event.get("kind") or "")
    inst = event.get("instance")
    names = instances or {}
    if kind == "watch":
        actual = event.get("actual")
        went = "went above" if event.get("op") == "above" else "went below"
        text = f"{watch_metric_label(event.get('metric'))} {went} {float(event.get('value') or 0):g}"
        if _is_number(actual):
            text += f" (now {float(actual):g})"
        if event.get("step") is not None:
            text += f" at step {event['step']}"
        if event.get("note"):
            text += f". {event['note']}"
    else:
        text = str(event.get("text") or event.get("error") or event.get("reason") or event.get("note") or "")
    return {
        "time": time.strftime("%b %d %H:%M:%S", time.localtime(event.get("time") or 0)),
        "kind": kind.replace("_", " "),
        "run": str(event.get("job") or event.get("run") or ""),
        "instance": str(names.get(inst) or inst) if inst else "",
        "text": text,
        "bad": kind in WATCH_EVENT_KINDS_BAD,
    }


def watches_looking_note(view: dict) -> str:
    """The sentence under the Watches heading: empty while something looks at the fleet."""
    if view.get("looking"):
        return ""
    return ("Nothing is looking at the fleet right now (no WebUI loop, daemon or wait): watches only fire while "
            "something looks at the fleet.")


def fleet_num(value: Any, digits: int = 1) -> str:
    return f"{value:,.{digits}f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "-"


def eta_text(seconds: Any) -> str:
    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or seconds < 0:
        return ""
    secs = int(round(seconds))
    if secs < 60:
        return f"{secs} s"
    if secs < 3600:
        return f"{secs // 60} min {secs % 60:02d} s"
    return f"{secs // 3600} h {(secs % 3600) // 60:02d} min"


def _fmt_pm(value: Any, spread: Any = None) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "-"
    if isinstance(spread, (int, float)) and not isinstance(spread, bool):
        return f"{float(value):.3f} \u00b1 {float(spread):.3f}"
    return f"{float(value):.3f}"


def fleet_probe_text(probe: Any) -> str:
    """Format the latest music probe summary line (style drift, held-out similarity, WER change, PQ, memorization flags)."""
    if not probe:
        return ""
    if isinstance(probe, str):
        return probe.strip()
    if isinstance(probe, (list, tuple)):
        dicts = [p for p in probe if isinstance(p, dict)]
        if not dicts:
            return ""
        probe = dicts[-1]
    if not isinstance(probe, dict):
        return ""
    if isinstance(probe.get("summary"), str) and probe["summary"].strip():
        return probe["summary"].strip()
    if isinstance(probe.get("text"), str) and probe["text"].strip():
        return probe["text"].strip()
    parts: list[str] = []
    drift = probe.get("drift") if probe.get("drift") is not None else probe.get("style_drift")
    if isinstance(drift, (int, float)) and not isinstance(drift, bool):
        parts.append(f"drift {_fmt_pm(drift, probe.get('drift_spread'))}")
    held = probe.get("held_out") if probe.get("held_out") is not None else probe.get("style_held_out")
    if isinstance(held, (int, float)) and not isinstance(held, bool):
        parts.append(f"held-out {_fmt_pm(held, probe.get('held_out_spread'))}")
    wer = probe.get("wer_change") if probe.get("wer_change") is not None else probe.get("wer")
    if isinstance(wer, (int, float)) and not isinstance(wer, bool):
        parts.append(f"WER {_fmt_pm(wer, probe.get('wer_change_spread'))}")
    pq = probe.get("pq")
    if isinstance(pq, (int, float)) and not isinstance(pq, bool):
        parts.append(f"PQ {_fmt_pm(pq, probe.get('pq_spread'))}")
    flagged = probe.get("flagged") if probe.get("flagged") is not None else probe.get("memorization_flags")
    if isinstance(flagged, (list, tuple)) and flagged:
        parts.append(f"{len(flagged)} flagged")
    elif isinstance(flagged, int) and not isinstance(flagged, bool) and flagged > 0:
        parts.append(f"{flagged} flagged")
    elif flagged is True:
        parts.append("flagged")
    if not parts:
        return ""
    step = probe.get("step")
    prefix = f"step {int(step):,}: " if isinstance(step, (int, float)) and not isinstance(step, bool) else ""
    return prefix + " \u00b7 ".join(parts)


def fleet_job_line(inst: dict) -> str:
    """The run's numbers on an instance's card."""
    job, metrics = inst.get("job") or {}, inst.get("metrics") or {}
    if not job:
        return ""
    total = job.get("total") if job.get("total") is not None else job.get("steps")
    parts = [f"step {job.get('step') or 0:,} / {total or 0:,}"]
    loss_val = job.get("avg_loss") if job.get("avg_loss") is not None else job.get("loss")
    if isinstance(loss_val, (int, float)) and not isinstance(loss_val, bool):
        parts.append(f"loss {loss_val:.4f}")
    if job.get("running"):
        eta = job.get("eta") if job.get("eta") is not None else job.get("eta_seconds")
        if eta:
            parts.append(f"{eta_text(eta)} left")
        if isinstance(metrics.get("cost"), (int, float)):
            parts.append(f"${metrics['cost']:.2f} so far")
    else:
        parts.append("failed" if job.get("error") else "finished" if job.get("done") else "ended early")
    return " \u00b7 ".join(parts)


def fleet_machine_line(inst: dict) -> str:
    parts: list[str] = []
    if inst.get("disk_free_gb") is not None:
        total = inst.get("disk_total_gb")
        if total is not None:
            parts.append(f"disk {inst['disk_free_gb']:.0f} GB free of {total:.0f} GB")
        else:
            parts.append(f"disk {inst['disk_free_gb']:.0f} GB free")
    for gpu in inst.get("gpus") or []:
        parts.append(
            f"GPU {gpu.get('utilization', 0)}% \u00b7 {gpu.get('temperature', 0)}\u00b0C \u00b7 "
            f"{(gpu.get('memory_used_mb') or 0) / 1024:.1f} / {(gpu.get('memory_total_mb') or 0) / 1024:.0f} GB"
        )
    if inst.get("age") is not None:
        age = inst["age"]
        parts.append(f"seen {age} s ago" if age < 120 else f"seen {eta_text(age)} ago")
    return " \u00b7 ".join(parts)


def fleet_version_line(inst: dict) -> str:
    """The instance's RulZ Music Trainer version on its card."""
    trainer, newer, update = inst.get("trainer") or {}, inst.get("newer") or {}, inst.get("update") or {}
    if isinstance(trainer, str):
        return f"{APP} {trainer}"
    if not trainer and not inst.get("version"):
        return ""
    ver = trainer.get("version") or inst.get("version") or "?"
    commit = trainer.get("commit") if isinstance(trainer, dict) else None
    text = f"{APP} {ver}" + (f" ({commit})" if commit else "")
    if update.get("state") == "running":
        return text + " \u00b7 updating now"
    if newer:
        if newer.get("version") and newer["version"] != ver:
            return text + f" \u00b7 {newer['version']} is out"
        behind = newer.get("behind") or 0
        if behind:
            return text + f" \u00b7 {behind} newer commit{'s' if behind != 1 else ''}"
    if update.get("state") in ("failed", "interrupted"):
        return text + " \u00b7 its last update failed"
    return text


def fleet_update_plan_text(plan: dict | None) -> tuple[list[tuple[str, str]], bool]:
    """What the update confirm says about an instance's check, as (kind, text) lines and whether it can update."""
    if not plan or not isinstance(plan, dict):
        return [("", f"Fetch the newest {APP}, install any changed requirements, and restart its WebUI.")], True
    current, latest = plan.get("current") or {}, plan.get("latest") or {}

    def name(v: dict) -> str:
        return (v.get("version") or "?") + (f" ({v['commit']})" if v.get("commit") else "")

    lines: list[tuple[str, str]] = [
        ("", f"Installed: {APP} {name(current)}"),
        ("", f"Newest ({plan.get('branch') or music_identity.BRANCH}): {APP} {name(latest)}"),
    ]
    count = plan.get("changed_count") or 0
    can = True
    if plan.get("unfinished"):
        lines.append(("warning", "Its last update did not finish: this one runs it again, the requirements and the "
                                 "WebUI's restart included."))
    elif plan.get("up_to_date") and not count:
        lines.append(("", f"It already runs the newest {APP}."))
        can = False
    elif plan.get("behind"):
        lines.append(("", f"{plan['behind']} newer commit{'s' if plan['behind'] != 1 else ''} on the branch."))
    if plan.get("checkout") is False:
        lines.append(("", "This install is not a git checkout: the update makes it one and replaces its files with "
                          "the newest release's."))
    if plan.get("ahead"):
        lines.append(("warning", f"It has {plan['ahead']} commit{'s' if plan['ahead'] != 1 else ''} of its own, which "
                                 "the update leaves behind."))
    if count:
        names = ", ".join((plan.get("changed") or [])[:6]) + (", ..." if count > 6 else "")
        lines.append(("warning", f"{count} file{'s were' if count != 1 else ' was'} changed on the instance: {names}. "
                                 f"The update replaces {'them' if count != 1 else 'it'} with the newest release's."))
    if can and plan.get("installs"):
        lines.append(("", "The requirements changed: installing them adds a few minutes."))
    if can:
        lines.append(("", "Its WebUI restarts on the new code when the update is done."))
    if plan.get("job_running"):
        lines.append(("warning", f"{plan.get('job') or 'A run'} is running there: update after it ends, or stop it "
                                 "first. Changing the code under a run can break it."))
        can = False
    return lines, can


def fleet_open_tab_js(iid: Any) -> str:
    key = json.dumps(str(iid))
    title = json.dumps(APP)
    return (f"() => {{ const t = window.open('', '_blank'); if (t) {{ t.document.title = {title}; "
            "t.document.body.innerHTML = '<p style=\"font: 15px sans-serif; padding: 24px\">Opening the "
            f"instance\u2019s WebUI\u2026</p>'; }} (window.rzFleetTabs = window.rzFleetTabs || {{}})[{key}] = t; "
            "emit(); }")


def fleet_tab_js(iid: Any, url: str | None) -> str:
    take = (f"const tabs = window.rzFleetTabs || {{}}; const t = tabs[{json.dumps(str(iid))}]; "
            f"delete tabs[{json.dumps(str(iid))}]; ")
    if url is None:
        return "(() => { " + take + "if (t && !t.closed) t.close(); })()"
    target = json.dumps(url)
    return "(() => { " + take + (f"if (t && !t.closed) {{ t.opener = null; t.location.replace({target}); }} "
                                 f"else window.open({target}, '_blank', 'noopener'); }})()")


def fleet_spark(series: dict | None, palette: dict[str, str] | None = None) -> dict:
    """A compact loss chart for an instance card, using theme.py's palette tokens."""
    pal = palette or PALETTE["dark"]
    series = series or {}
    axis = {
        "type": "value",
        "scale": True,
        "splitLine": {"show": False},
        "axisLine": {"lineStyle": {"color": pal["border"]}},
        "axisLabel": {"color": pal["faint"], "fontSize": 10, "hideOverlap": True},
    }
    return {
        "backgroundColor": "transparent",
        "animation": False,
        "grid": {"left": 44, "right": 12, "top": 12, "bottom": 20},
        "tooltip": {
            "trigger": "axis",
            "confine": True,
            "backgroundColor": pal["surface"],
            "borderColor": pal["border"],
            "textStyle": {"color": pal["text"]},
        },
        "xAxis": {**axis, "min": 0},
        "yAxis": dict(axis),
        "series": [
            {
                "name": "loss",
                "type": "line",
                "showSymbol": False,
                "data": series.get("losses") or [],
                "lineStyle": {"width": 1.5, "color": pal["chart1"]},  # data lines are never red
                "itemStyle": {"color": pal["chart1"]},
            }
        ],
    }


def fleet_download_defaults(order: dict, rules: dict | None, own: dict | None = None) -> list[str]:
    modes = {**(rules or {}), **(own or {})}
    kinds = [k for k in order if modes.get(k, "off") != "off"]
    return kinds or [k for k in ("logs", "samples", "exports") if k in order]


def fleet_card_run(runs: list[dict], iid: Any) -> dict | None:
    mine = [r for r in runs if str(r.get("instance")) == str(iid)]
    return next((r for r in mine if r.get("state") == "running"), mine[0] if mine else None)


def fleet_download_line(entry: dict) -> tuple[str, float, str]:
    mb = lambda b: f"{(b or 0) / 1e6:.1f}"  # noqa: E731
    kind = entry.get("state") if entry.get("state") in FLEET_PULL_WORDS else "going"
    head = " \u00b7 ".join(
        x for x in (
            str(entry.get("job") or "?"),
            f"instance {entry.get('instance')}",
            ", ".join(DOWNLOAD_KINDS.get(k, k) for k in entry.get("kinds") or []),
        ) if x
    )
    done, total = entry.get("bytes_done") or 0, entry.get("bytes_total") or 0
    files_done, files_total = entry.get("files_done") or 0, entry.get("files_total") or 0
    value = done / total if total else (files_done / files_total if files_total else 0.0)
    value = max(0.0, min(1.0, value))
    if kind == "done":
        fetched = entry.get("fetched") or 0
        return (
            f"{head} \u00b7 " + (f"{fetched} file{'s' if fetched != 1 else ''}, {entry.get('mb') or 0:g} MB"
                                 if fetched else "nothing new to fetch"),
            1.0,
            "done",
        )
    if kind == "failed":
        return f"{head} \u00b7 {entry.get('error') or 'did not work'}", value, "failed"
    if not files_total:
        return f"{head} \u00b7 listing the files", 0.0, "going"
    parts = [f"{mb(done)} / {mb(total)} MB", f"{files_done} / {files_total} files"]
    speed = entry.get("speed") or 0
    if speed > 0:
        parts.append(f"{speed / 1e6:.1f} MB/s")
        if total > done:
            parts.append(f"{eta_text((total - done) / speed)} left")
    return f"{head} \u00b7 " + " \u00b7 ".join(parts), value, "going"


def fleet_roots(root: Any) -> list[Path]:
    if root is None:
        return []
    if isinstance(root, (str, os.PathLike)):
        return [Path(root)]
    return [Path(r) for r in root if r is not None]


def resolved_path(path: str | Path) -> Path | None:
    """The path resolved for links and junctions, or None when that fails."""
    try:
        return Path(path).resolve()
    except (OSError, ValueError):
        return None


def is_network_path(path: str | Path | None, target: Path | None = None) -> bool:
    """Amendment 8: True for a UNC path or a Windows mapped network drive (DRIVE_REMOTE = 4). `target`: the path
    resolved, when the caller has it."""
    if not path:
        return False
    raw = str(path).strip()
    if raw.startswith("\\\\") or raw.startswith("//"):
        return True
    resolved = str(target or resolved_path(path) or raw)
    if resolved.startswith("\\\\") or resolved.startswith("//") or resolved.startswith("\\\\?\\UNC\\"):
        return True
    if os.name == "nt":
        drive = os.path.splitdrive(resolved)[0]
        if drive and len(drive) == 2 and drive[1] == ":":
            try:
                DRIVE_REMOTE = 4
                dtype = ctypes.windll.kernel32.GetDriveTypeW(drive + "\\")
                if dtype == DRIVE_REMOTE:
                    return True
            except Exception:  # noqa: BLE001
                pass
    return False


def fleet_folder(rec: dict | None, root: Any) -> Path | None:
    """A run's downloaded folder when it lies strictly inside one of the trusted roots (resolved for links/junctions)."""
    folder = (rec or {}).get("folder")
    path = resolved_path(folder) if folder else None
    if path is None:
        return None
    return path if inside_a_root(path, map(resolved_path, fleet_roots(root))) else None


def inside_a_root(path: Path, bases: Iterable[Path | None]) -> bool:
    return any(base is not None and path != base and path.is_relative_to(base) for base in bases)


def run_places(runs: list[dict], roots: list[Path],
               known: dict[str, tuple[Path, bool]]) -> dict[str, tuple[Path, bool]]:
    """{a folder in the run records: (the folder to show and to open, whether it is on a network path)}. `known`: what
    an earlier look found with the same roots. Those folders are not looked up again: on a network share each look-up
    takes its time."""
    out: dict[str, tuple[Path, bool]] = {}
    bases = None
    for folder in dict.fromkeys(str(r["folder"]) for r in runs if r.get("folder")):
        if folder in known:
            out[folder] = known[folder]
            continue
        if bases is None:
            bases = [resolved_path(r) for r in roots]
        path = resolved_path(folder)
        inside = path is not None and inside_a_root(path, bases)
        out[folder] = (path if inside else Path(folder), is_network_path(folder, path))
    return out


def folder_mb(path: str | Path | None) -> float:
    if not path:
        return 0.0
    total = 0
    try:
        for here, _, names in os.walk(path):
            for name in names:
                try:
                    total += os.path.getsize(os.path.join(here, name))
                except OSError:
                    pass
    except OSError:
        return 0.0
    return round(total / 1e6, 1)


def is_rt_instance(inst: dict, fleet: Any = None, manager_instances: dict[Any, dict] | None = None) -> bool:
    """Amendment 2: True when an instance belongs to RulZ AI Trainer (`rt` true on the instance, Fleet record,
    SendManager.instances(), or RulZ AI Trainer marks)."""
    if not isinstance(inst, dict):
        return False
    if inst.get("rt"):
        return True
    iid = inst.get("id")
    if manager_instances and iid is not None:
        mrow = manager_instances.get(iid) or manager_instances.get(str(iid))
        if isinstance(mrow, dict) and mrow.get("rt"):
            return True
    if fleet is not None and callable(getattr(fleet, "read", None)):
        try:
            st_inst = (fleet.read().get("instances") or {}).get(str(iid)) or {}
            if st_inst.get("rt"):
                return True
            if music_identity.is_rulz_trainer_marks(
                st_inst.get("extra_env"), str(st_inst.get("image") or ""), str(st_inst.get("label") or "")
            ):
                return True
        except Exception:  # noqa: BLE001
            pass
    return music_identity.is_rulz_trainer_marks(
        inst.get("extra_env"), str(inst.get("image") or ""), str(inst.get("label") or "")
    )


def queue_entry_description(entry: dict) -> str:
    """Describe a waiting queue entry (race entries show 'race: setting = values'; split parts show their group)."""
    parts: list[str] = []
    race = entry.get("race")
    if isinstance(race, dict) and race.get("setting"):
        vals = ", ".join(str(v) for v in (race.get("values") or []))
        parts.append(f"race: {race['setting']} = {vals}")
    elif entry.get("kind") == "race" and entry.get("setting"):
        vals = ", ".join(str(v) for v in (entry.get("values") or []))
        parts.append(f"race: {entry['setting']} = {vals}")
    if entry.get("group"):
        if entry.get("race_rows"):
            rows = ", ".join(str(r) for r in entry["race_rows"])
            parts.append(f"group {entry['group']}: {rows}")
        else:
            parts.append(f"group {entry['group']}")
    steps = entry.get("steps")
    if steps is None and isinstance(entry.get("config"), dict):
        steps = (entry["config"].get("train") or {}).get("steps")
    if isinstance(steps, int) and not isinstance(steps, bool):
        parts.append(f"{steps:,} steps")
    if entry.get("instance"):
        parts.append(f"only instance {entry['instance']}")
    if entry.get("set"):
        parts.append(" ".join(str(s) for s in entry["set"]))
    if entry.get("refused_by"):
        parts.append(f"refused by {', '.join(str(x) for x in entry['refused_by'])}")
    return ", ".join(p for p in parts if p)


# ----------------------------------------------------------------------------------------------------------------
# Adapters for music_plan.plan_queue, rulzmusic.race_plan, and rulzmusic.runreport
# ----------------------------------------------------------------------------------------------------------------

def _resolve_race_plan(kit: Any = None, services: Any = None):
    if getattr(kit, "race_plan", None) is not None:
        return kit.race_plan
    if RACE_PLAN is not None:
        return RACE_PLAN
    if services is not None and callable(getattr(services, "module", None)):
        mod = services.module("race_plan") or services.module("rulzmusic.race_plan")
        if mod is not None:
            return mod
    return importlib.import_module("rulzmusic.race_plan")


def _parse_raw_values(raw_values: Any) -> list[Any]:
    if isinstance(raw_values, (list, tuple)):
        return list(raw_values)
    text = str(raw_values or "").replace(";", ",").replace("\n", ",")
    return [p.strip() for p in text.split(",") if p.strip()]


def build_race_spec(job: str, base_config: dict, setting: str, raw_values: Any,
                    output_root: str | Path | None = None, kit: Any = None, services: Any = None,
                    taken: Any = None) -> dict:
    """Build `{"name", "setting", "values", "runs": [{"name", "config"}]}` via `rulzmusic.race_plan`
    (`validate`, `run_names`, `run_configs`)."""
    rp = _resolve_race_plan(kit, services)
    family = str((base_config or {}).get("family") or "acestep15")
    values_in = _parse_raw_values(raw_values)
    validate_fn = getattr(rp, "validate", None)
    if callable(validate_fn):
        try:
            sig = inspect.signature(validate_fn)
            if len(sig.parameters) >= 3 or any(
                p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                for p in sig.parameters.values()
            ):
                parsed = validate_fn(setting, values_in, family)
            else:
                parsed = validate_fn(setting, values_in)
        except TypeError:
            parsed = validate_fn(setting, values_in)
        if parsed is None:
            parsed = values_in
        else:
            parsed = list(parsed)
    else:
        parsed = values_in

    if taken is None:
        existing: set[str] = set()
        if output_root:
            root_path = Path(output_root)
            if root_path.is_dir():
                try:
                    existing = {p.name for p in root_path.iterdir() if p.is_dir() and not p.name.startswith(".")}
                except OSError:
                    existing = set()
        taken_arg: Any = _TakenSet(existing)
    else:
        taken_arg = taken

    names_fn = getattr(rp, "run_names", None)
    if callable(names_fn):
        names = list(names_fn(taken_arg, job, setting, parsed))
    else:
        names = [f"{job}-{setting}-{v}" for v in parsed]

    configs_fn = getattr(rp, "run_configs", None)
    if callable(configs_fn):
        raw_configs = list(configs_fn(base_config, setting, parsed, names))
    else:
        raw_configs = [dict(base_config, name=n, output_dir=n) for n in names]

    runs: list[dict] = []
    for name, item in zip(names, raw_configs):
        if isinstance(item, dict) and "name" in item and isinstance(item.get("config"), dict) and len(item) == 2:
            runs.append({"name": str(item["name"]), "config": item["config"]})
        else:
            runs.append({"name": str(name), "config": item if isinstance(item, dict) else dict(base_config)})
    return {"name": job, "setting": setting, "values": parsed, "runs": runs}


def _fallback_plan_queue(config: dict, root: Path, race: dict | None = None, kit: Any = None,
                         services: Any = None) -> dict:
    """Adapter fallback when `music_plan` only has `plan_send` or `plan_queue` is not loaded yet."""
    mp = None
    if services is not None and callable(getattr(services, "module", None)):
        mp = services.module("music_plan")
    if mp is None:
        try:
            mp = importlib.import_module("music_plan")
        except Exception:  # noqa: BLE001
            mp = None

    cfg = copy.deepcopy(config or {})
    if cfg.get("family") == "stableaudio3":
        sa3_ok = bool((cfg.get("model") or {}).get("license_accepted"))
        if not sa3_ok and kit is not None and callable(getattr(kit, "sa3_license_accepted", None)):
            sa3_ok = bool(kit.sa3_license_accepted())
            if sa3_ok:
                cfg.setdefault("model", {})["license_accepted"] = True
        if not sa3_ok:
            return {
                "config": cfg,
                "push": [],
                "changes": [],
                "licence_line": "",
                "refused": "Accept the Stable Audio 3 licence in the WebUI first.",
            }

    if mp is not None and callable(getattr(mp, "plan_queue", None)):
        return mp.plan_queue(cfg, root, race=race)

    if mp is not None and callable(getattr(mp, "plan_send", None)):
        clean_cfg = {k: v for k, v in cfg.items() if k not in ("race", "races", "race_configs")}
        plan = mp.plan_send(clean_cfg, root)
        if plan.blockers:
            reasons = "; ".join(f"{b.get('reason')}: {b.get('path') or b.get('key')}" for b in plan.blockers)
            return {"config": cfg, "push": [], "changes": list(plan.changes), "licence_line": "", "refused": reasons}
        choices = {e["path"]: {"how": "standard"} for e in plan.files if e.get("standard")}
        try:
            applied = mp.apply(plan, choices)
        except Exception as e:  # noqa: BLE001
            return {"config": cfg, "push": [], "changes": list(plan.changes), "licence_line": "", "refused": str(e)}
        push = [d["path"] for d in plan.datasets if d.get("path")]
        changes = list(plan.changes)
        if race and isinstance(race, dict) and race.get("setting"):
            vals = ", ".join(str(v) for v in (race.get("values") or []))
            changes.append({
                "key": "race",
                "old": "",
                "new": f"{race['setting']} = {vals}",
                "reason": f"Race: {race['setting']} = {vals} ({len(race.get('values') or [])} runs)",
            })
        lic = vastui.SA3_LICENSE_NOTE if cfg.get("family") == "stableaudio3" else ""
        return {"config": applied, "push": push, "changes": changes, "licence_line": lic, "refused": ""}

    # 0.9.0 review: without the send planner nothing is queued (the raw config would skip the instance paths and the
    # rights and held-out pins)
    return {"config": cfg, "push": [], "changes": [], "licence_line": "",
            "refused": "This run cannot be queued: the send planner (scripts/vast/music_plan.py) could not be loaded. "
                       "Repair or reinstall RulZ Music Trainer."}


def plan_for_queue(config: dict, root: str | Path, race: dict | None = None, kit: Any = None,
                   services: Any = None) -> dict:
    """Call `music_plan.plan_queue(config, root, race=...)` through `kit`, `PLAN_QUEUE`, or `services`."""
    root_path = Path(root) if root else settings.app_dir()
    fn = getattr(kit, "plan_queue", None)
    if not callable(fn):
        fn = PLAN_QUEUE
    if not callable(fn) and services is not None and callable(getattr(services, "module", None)):
        mp = services.module("music_plan")
        if mp is not None and callable(getattr(mp, "plan_queue", None)):
            fn = mp.plan_queue
    if callable(fn):
        try:
            sig = inspect.signature(fn)
            if "race" in sig.parameters or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                res = fn(config, root_path, race=race)
            else:
                res = fn(config, root_path)
        except TypeError:
            res = fn(config, root_path)
    else:
        res = _fallback_plan_queue(config, root_path, race=race, kit=kit, services=services)
    if not isinstance(res, dict):
        return {
            "config": getattr(res, "config", config),
            "push": list(getattr(res, "push", []) or []),
            "changes": list(getattr(res, "changes", []) or []),
            "licence_line": str(getattr(res, "licence_line", "") or getattr(res, "license_line", "") or ""),
            "refused": str(getattr(res, "refused", "") or ""),
        }
    return {
        "config": res.get("config") if isinstance(res.get("config"), dict) else config,
        "push": list(res.get("push") or []),
        "changes": list(res.get("changes") or []),
        "licence_line": str(res.get("licence_line") or res.get("license_line") or ""),
        "refused": res.get("refused") or "",
    }


def fleet_report_missing(folder: str | Path | None, rec: dict | None = None) -> list[str]:
    """What a music run's report needs that its downloaded folder does not hold yet: 'logs' and 'samples'."""
    path = Path(folder) if folder else None
    if path is None or not path.is_dir():
        return ["logs", "samples"]
    out: list[str] = []
    has_cfg = (path / "config.yaml").is_file() or (path / "run_config.json").is_file()
    if not has_cfg or not (path / "status.json").is_file():
        out.append("logs")
    samples_dir = path / "samples"
    has_samples = False
    if samples_dir.is_dir():
        try:
            has_samples = any(p.suffix.lower() == ".wav" for p in samples_dir.rglob("*.wav"))
        except OSError:
            has_samples = False
    if not has_samples:
        out.append("samples")
    return out


def fleet_report_kinds(folder: str | Path | None, rec: dict | None = None) -> list[str]:
    return ["logs"] + [k for k in fleet_report_missing(folder, rec) if k != "logs"]


def run_report_generate(folder: str | Path, kit: Any = None, services: Any = None) -> dict:
    """Call `rulzmusic.runreport.make_report(folder)` (or test fake)."""
    fn = getattr(kit, "make_report", None) or getattr(kit, "runreport", None) or RUNREPORT
    if fn is None and services is not None and callable(getattr(services, "module", None)):
        fn = services.module("runreport") or services.module("rulzmusic.runreport")
    if fn is None:
        fn = importlib.import_module("rulzmusic.runreport")
    if hasattr(fn, "make_report"):
        return fn.make_report(Path(folder))
    if hasattr(fn, "generate"):
        return fn.generate(Path(folder))
    if callable(fn):
        return fn(Path(folder))
    raise RuntimeError("Run report generator is not available.")


# ----------------------------------------------------------------------------------------------------------------
# Confirm and Fleet resolution helpers
# ----------------------------------------------------------------------------------------------------------------

async def _confirm(kit: Any, title: str, message: str = "", *, ok_label: str = "OK", primary: bool = True) -> bool:
    """Ask a confirmation through `frame.confirm` (or a test's custom `kit.confirm`)."""
    fn = getattr(kit, "confirm", None)
    if fn is None or (getattr(fn, "__name__", "") == "confirm" and getattr(fn, "__module__", "").endswith(".frame")):
        fn = frame_mod.confirm
    return bool(await fn(title, message, ok_label=ok_label, primary=primary))


def _resolve_fleet(kit: Any = None, services: Any = None) -> Any:
    if services is not None:
        if callable(getattr(services, "get_fleet", None)):
            fl = services.get_fleet()
            if fl is not None:
                return fl
        if getattr(services, "fleet", None) is not None:
            fl = services.fleet
            return fl() if callable(fl) else fl
        if callable(getattr(services, "overview", None)):
            return services
    if kit is not None and getattr(kit, "fleet", None) is not None:
        fl = kit.fleet
        return fl() if callable(fl) else fl
    return vastui.SERVICES.get_fleet()


def _resolve_manager(kit: Any = None, services: Any = None) -> Any:
    for src in (services, vastui.SERVICES):
        if src is not None:
            if callable(getattr(src, "get_manager", None)):
                mgr = src.get_manager()
                if mgr is not None:
                    return mgr
            if getattr(src, "manager", None) is not None:
                return src.manager
    return getattr(kit, "manager", None)


def _load_config_file(path: str, services: Any = None) -> dict:
    rf = services.module("rulz_fleet") if services is not None and callable(getattr(services, "module", None)) else None
    if rf is not None and callable(getattr(rf, "load_config", None)):
        return rf.load_config(path)
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except ValueError:
        pass
    import yaml

    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a config.")
    return data


# ----------------------------------------------------------------------------------------------------------------
# The Fleet Page
# ----------------------------------------------------------------------------------------------------------------

def build() -> None:
    """NiceGUI page route handler for `/fleet`."""
    if vastui.on_vast_instance():
        with frame("fleet"):
            return
    with frame("fleet") as look:
        page_title(
            "Fleet",
            "Watch your vast.ai instances, queue runs and races across them, and manage downloaded runs.",
        )
        vast_ui = getattr(look, "vast_ui", None)
        kit = getattr(vast_ui, "kit", None) or app_mod.build_kit("fleet")
        srv = getattr(vast_ui, "services", None) or vastui.SERVICES
        build_fleet_page(kit, services=srv)


def build_fleet_page(kit: Any = None, services: Any = None) -> None:
    """Build the Fleet tab contents using `kit` and `services` (nothing rendered on a vast.ai instance)."""
    if vastui.on_vast_instance():
        return
    if kit is None:
        kit = app_mod.build_kit("fleet")
    if services is None:
        services = getattr(kit, "services", None) or vastui.SERVICES

    fl = _resolve_fleet(kit, services)
    if fl is None:
        with card("Fleet unavailable", "dns"):
            ui.label("The vast.ai fleet could not be loaded.").classes("rz-banner warning")
        return

    rf_mod = services.module("rulz_fleet") if callable(getattr(services, "module", None)) else None
    download_kinds = getattr(rf_mod, "DOWNLOAD_KINDS", None) or DOWNLOAD_KINDS
    download_modes = getattr(rf_mod, "DOWNLOAD_MODES", None) or DOWNLOAD_MODES

    page_state: dict[str, Any] = {
        "shape": None,
        "cards": {},
        "seen": {},
        "dl": {},
        "accept": {},
        "roots": None,
        "missing": None,
        "disk_busy": False,
        "dl_open": False,
        "runs": [],
        "runs_sig": None,
        "places": {},  # run_places of the runs, found when the folders downloads may be in were "places_for"
        "places_for": None,
        "rt": {},  # {instance id: whether it is RulZ AI Trainer's}
        "mgr_instances": {},
        "clicks": 0,  # refreshes asked for by a click
        "render_wait": set(),
        "rules_open": set(),  # the runs whose Per-run download rules are open: a redraw keeps them open
    }

    # GPU check 0.9.0: the instance cards and Past runs are redrawn every few seconds while a run trains. A click
    # handler whose card was redrawn meanwhile had no parent left for its confirm, notices and refresh ("The parent
    # element this slot belongs to has been deleted"), so the click did nothing. Handlers run inside this container,
    # which is never cleared.
    host = ui.element("div").mark("fleet-host")

    def in_host(fn: Callable) -> Callable:
        async def wrapped(*args, **kwargs):
            with host:
                result = fn(*args, **kwargs)
                if inspect.isawaitable(result):
                    result = await result
                return result

        wrapped.__name__ = getattr(fn, "__name__", "handler")
        return wrapped

    def output_root_path() -> Path:
        out_fn = getattr(kit, "output_root", None)
        if callable(out_fn):
            try:
                return Path(out_fn())
            except Exception:  # noqa: BLE001
                pass
        elif isinstance(out_fn, (str, Path)):
            return Path(out_fn)
        try:
            return state.get().output_root()
        except Exception:  # noqa: BLE001
            return settings.app_dir() / "output"

    def pulls_path() -> Path:
        pulls = getattr(fl, "pulls", None)
        if pulls is not None:
            return Path(pulls)
        return output_root_path()

    def cached_roots() -> list[Path]:
        roots = list(page_state.get("roots") or [])
        if callable(getattr(fl, "pull_roots", None)):
            try:
                roots = [Path(r) for r in (fl.pull_roots() or [])]
            except Exception:  # noqa: BLE001
                pass
        out = output_root_path()
        if out not in roots:
            roots.append(out)
        p = pulls_path()
        if p not in roots:
            roots.append(p)
        return roots

    def manager_instances_map() -> dict[Any, dict]:
        mgr = _resolve_manager(kit, services)
        if mgr is not None and callable(getattr(mgr, "instances", None)):
            try:
                rows = mgr.instances() or []
                page_state["mgr_instances"] = {r.get("id"): r for r in rows if isinstance(r, dict) and "id" in r}
            except Exception:  # noqa: BLE001
                pass
        return page_state["mgr_instances"]

    def pull_entries() -> list[dict]:
        fn = getattr(fl, "downloads", None)
        if not callable(fn):
            return []
        try:
            found = list(fn() or [])
            return sorted(found, key=lambda e: (e.get("started") or 0, str(e.get("run") or "")))
        except Exception:  # noqa: BLE001
            return []

    def open_here(path: str | Path | None) -> None:
        if not path:
            notify_error("No folder to open yet.")
            return
        roots = cached_roots()
        inside = False
        try:
            target = Path(path).resolve()
        except (OSError, ValueError):
            target = None
        for r in roots if target is not None else []:
            try:
                base = r.resolve()
                if target == base or target.is_relative_to(base):
                    inside = True
                    break
            except (OSError, ValueError):
                continue
        if not inside or target is None:
            ui.notify(
                "Only folders inside " + (" or ".join(str(r) for r in roots) or str(pulls_path()))
                + " can be opened from here.",
                type="warning",
                multi_line=True,
            )
            return
        target.mkdir(parents=True, exist_ok=True)
        if not frame_mod.open_folder(target):
            ui.notify(f"Could not open {target}.", type="warning")
            return
        ui.notify(f"Opened {target} on this computer.", type="info")

    async def act(func: Callable, *args, ok: str = "", **kw) -> Any:
        try:
            result = await run.io_bound(func, *args, **kw)
        except Exception as e:  # noqa: BLE001
            ui.notify(vastui.sentence(e), type="warning", multi_line=True)
            page_state["seen"] = {}  # nothing was saved: the next refresh puts every control back to the saved value
            return None
        if ok:
            notify_ok(ok)
        await refresh(force=True)
        return True if result is None else result

    def by_hand(name: str, key: Any, value: Any) -> bool:
        """Whether a control was changed by hand: a redraw puts the saved value into page_state[name] first. The new
        value counts as the saved one from now on, not from the next draw, which waits for a slow downloads folder:
        changing it back before that is a change too. (A save that failed: the next refresh puts the saved one back.)"""
        if value == page_state[name].get(key):
            return False
        page_state[name][key] = value
        return True

    async def remove_entry(entry_id: str, job: str) -> None:
        """0.9.0 review: a waiting run leaves the queue (and its reserved run folders that hold only their marks are
        freed) only after a confirm."""
        if not await _confirm(kit, f"Remove {job or 'this run'} from the queue?",
                              "It has not started. Its reserved run folders are freed if they hold nothing else.",
                              ok_label="Remove", primary=False):
            return
        await act(fl.queue_edit, "remove", entry_id, ok="Removed from the queue.")

    async def find_instances() -> None:
        try:
            note = await run.io_bound(fl.discover)
        except Exception as e:  # noqa: BLE001
            ui.notify(vastui.sentence(e), type="warning", multi_line=True)
            return
        ui.notify(
            note or "Asked vast.ai for the running instances.",
            type="warning" if note else "positive",
            multi_line=True,
        )
        await refresh(force=True)

    def look_once() -> str:
        hold_fn = getattr(fl, "hold", None)
        if callable(hold_fn) and not hold_fn():
            return "Another program (a daemon or a wait) is doing the looking: this page shows what it sees."
        tick_fn = getattr(fl, "tick", None)
        if callable(tick_fn):
            tick_fn()
        return ""

    async def look_now() -> None:
        try:
            note = await run.io_bound(look_once)
        except Exception as e:  # noqa: BLE001
            ui.notify(vastui.sentence(e), type="warning", multi_line=True)
            return
        if note:
            ui.notify(note, type="info", multi_line=True)
        await refresh(force=True)

    # ----------------------------------------------------------------------------------------------------
    # 1. Top Fleet bar & Instances
    # ----------------------------------------------------------------------------------------------------
    with card("vast.ai fleet", "dns") as top_card:
        top_card.mark("fleet-top-card")
        with ui.row().classes("w-full items-center gap-2"):
            look_line = ui.label("").classes("rz-hint")
            ui.space()
            button("Find instances", icon="travel_explore", on_click=find_instances) \
                .mark("fleet-find-instances") \
                .tooltip(f"Ask vast.ai which instances are running: new {APP} instances join, stopped and destroyed ones are marked")
            open_dl_btn = button("Open downloads folder", icon="folder_open",
                                 on_click=lambda: open_here(pulls_path())).mark("fleet-open-downloads")
            with open_dl_btn:
                open_tip = ui.tooltip("")
            button("Look now", icon="refresh", on_click=look_now, kind="ghost").mark("fleet-look-now")
        vast_note = ui.label("").classes("rz-banner warning w-full")
        vast_note.set_visibility(False)
        pulls_missing_note = ui.label("").classes("rz-banner error w-full")
        pulls_missing_note.set_visibility(False)
        ui.label(
            f"Your vast.ai instances from this computer, over ssh. This WebUI looks at them every few seconds while "
            f"it runs. Renting, starting, stopping and destroying an instance happen on the Rent GPUs page and in a "
            f"send's after-run step, never from here; an instance card can reboot it or update its {APP} when you ask."
        ).classes("rz-hint")

    with card("Downloads", "downloading") as pull_strip:
        pull_list = ui.column().classes("w-full gap-2")
    pull_strip.set_visibility(False)

    grid = ui.column().classes("w-full gap-3").mark("fleet-instances-grid")
    no_instances = ui.label(
        f"No instances in the fleet yet. Rent one from your {APP} template on the Rent GPUs page, then click Find instances."
    ).classes("rz-hint").mark("fleet-no-instances")

    async def stop_instance_run(iid: int, job_name: str, entry_id: str = "") -> None:
        label = job_name or "the current run"
        races = fl.races() if entry_id and callable(getattr(fl, "races", None)) else []
        race = next((r for r in races if not r.get("split") and r.get("entry") == entry_id), None)
        if race is not None:  # stop_entry stops a whole race, not only the run that trains now
            label = f"The race {race['name']}"
            title, ok_label = f"Stop the whole race {race['name']} on instance {iid}?", "Stop the race"
            text = ("The current run saves after its current step, then ends; the race's remaining runs are not started. "
                    "The queue's next run for this instance starts after it.")
        else:
            title, ok_label = f"Stop {label} on instance {iid}?", "Stop the run"
            text = ("The trainer saves after the current step, then ends. The queue's next run for this instance starts "
                    "after it.")
        if not await _confirm(kit, title, text, ok_label=ok_label):
            return
        if entry_id and callable(getattr(fl, "stop_entry", None)):  # by entry: the agent's stop always names the job
            await act(fl.stop_entry, entry_id, ok=f"{label} is stopping")
        elif callable(getattr(fl, "stop_run", None)):
            await act(fl.stop_run, str(iid), ok=f"{label} is stopping")

    async def open_webui(iid: int) -> None:
        try:
            link = await run.io_bound(fl.webui_link, iid)
        except Exception as e:  # noqa: BLE001
            try:
                ui.run_javascript(fleet_tab_js(iid, None))
            except Exception:  # noqa: BLE001
                pass
            ui.notify(vastui.sentence(e, "The instance did not say where its WebUI is."), type="warning", multi_line=True)
            return
        url = (link or {}).get("url") if isinstance(link, dict) else None
        try:
            ui.run_javascript(fleet_tab_js(iid, url))
        except Exception:  # noqa: BLE001
            pass
        if isinstance(link, dict):
            if link.get("webui_running") is False:
                ui.notify(f"Instance {iid}'s WebUI is not running at the moment: its page may not answer.", type="warning")
            elif not link.get("signed_in"):
                ui.notify(
                    "The instance did not give its portal token: the page asks for a login (user vastai, password "
                    "the instance's OPEN_BUTTON_TOKEN).",
                    type="info",
                    multi_line=True,
                )

    async def update_trainer(iid: int) -> None:
        plan: dict | None = None
        if callable(getattr(fl, "check_update", None)):
            try:
                plan = await run.io_bound(fl.check_update, iid)
            except Exception as e:  # noqa: BLE001
                ui.notify(vastui.sentence(e, "The update check did not work."), type="warning", multi_line=True)
                return
        lines, can = fleet_update_plan_text(plan)
        msg = "\n".join(text for _kind, text in lines)
        if not can:
            ui.notify(msg, type="warning", multi_line=True)
            return
        if not await _confirm(
            kit,
            f"Update {APP} on instance {iid}?",
            msg,
            ok_label="Update and restart its WebUI",
        ):
            return
        discard = bool((plan or {}).get("changed_count"))
        try:
            if vastui.accepts(fl.update_trainer, "discard"):
                reply = await run.io_bound(fl.update_trainer, iid, discard=discard)
            else:
                reply = await run.io_bound(fl.update_trainer, iid)
        except Exception as e:  # noqa: BLE001
            ui.notify(vastui.sentence(e, "The update did not work."), type="warning", multi_line=True)
            await refresh(force=True)
            return
        await refresh(force=True)
        if isinstance(reply, dict):
            now_on = (reply.get("to") if reply.get("state") == "done" else reply.get("current")) or {}
            if reply.get("state") == "current":
                ui.notify(f"Instance {iid} already runs the newest {APP}.", type="info")
            else:
                ver = now_on.get("version") or now_on.get("commit") or ""
                note = f". {reply['note']}" if reply.get("note") else ""
                ui.notify(
                    f"Instance {iid} now runs {APP} {ver}".strip() + note,
                    type="positive" if reply.get("restarted", True) else "warning",
                    multi_line=True,
                )

    async def reboot_instance(iid: int, job_name: str) -> None:
        msg = (
            "vast.ai stops and starts its container. Its disk (the install, datasets, models and runs) is kept and "
            "the GPU stays its own. Its WebUI is back after a minute or two."
        )
        if job_name:
            msg += (
                f"\n{job_name} is running there: the reboot kills it without a final save. Stop the run first to "
                "keep its last steps."
            )
        ok_label = "Reboot and kill the run" if job_name else "Reboot"
        if not await _confirm(kit, f"Reboot instance {iid}?", msg, ok_label=ok_label):
            return
        if vastui.accepts(fl.reboot, "kill"):
            await act(fl.reboot, iid, kill=bool(job_name), ok=f"Instance {iid} is rebooting")
        else:
            await act(fl.reboot, iid, ok=f"Instance {iid} is rebooting")

    async def ask_download(key: str | None) -> None:
        if not key or not callable(getattr(fl, "load_run", None)):
            return
        rec = fl.load_run(key)
        if rec is None:
            ui.notify("That run is not on record any more.", type="warning")
            return
        if page_state.get("dl_open"):
            return
        page_state["dl_open"] = True
        try:
            st_data = fl.read() if callable(getattr(fl, "read", None)) else {}
            dl_rules = ((st_data.get("settings") or {}).get("download")) or {}
            first = fleet_download_defaults(download_kinds, dl_rules, rec.get("download"))
            if callable(getattr(fl, "pull_folder", None)):
                try:
                    folder = await run.io_bound(fl.pull_folder, rec)
                except Exception:  # noqa: BLE001
                    folder = pulls_path() / str(rec.get("instance")) / str(rec.get("job"))
            else:
                folder = Path(rec.get("folder") or (pulls_path() / str(rec.get("instance")) / str(rec.get("job"))))
            with ui.dialog().props("persistent") as dlg, ui.card().classes("rulz-card w-[34rem] max-w-[95vw] gap-3 p-5"):
                named(dlg, ui.label(f"Download files of {rec.get('job')}").classes("text-lg font-semibold"))
                ui.label(f"Instance {rec.get('instance')} \u00b7 {rec.get('state')}").classes("rz-hint")
                kinds_sel = ui.select(download_kinds, value=first, multiple=True, label="Files to download") \
                    .classes("w-full").props("outlined dense use-chips").mark("fleet-download-kinds")
                ui.label(f"The files go to {folder}. Only files that are not there yet at their size are fetched.") \
                    .classes("rz-hint")
                with ui.row().classes("w-full items-center justify-end gap-2"):
                    cancel_btn = button("Cancel", on_click=lambda: dlg.submit(False))
                    go_btn = button("Download", icon="cloud_download", kind="primary").mark("fleet-download-confirm")

                async def fetch_now() -> None:
                    if not kinds_sel.value:
                        ui.notify("Pick at least one kind of file.", type="warning")
                        return
                    go_btn.disable()
                    cancel_btn.disable()
                    try:
                        result = await act(fl.pull_now, key, list(kinds_sel.value))
                    finally:
                        go_btn.enable()
                        cancel_btn.enable()
                    if isinstance(result, dict):
                        ui.notify(
                            result.get("error") or f"{result.get('fetched', 0)} files, {result.get('mb', 0)} MB",
                            type="warning" if result.get("error") else "positive",
                            multi_line=True,
                        )
                        dlg.submit(True)

                go_btn.on_click(fetch_now)
            await dlg
            dlg.delete()
        finally:
            page_state["dl_open"] = False

    # the card buttons call these through lambdas (looked up at click time): every one runs in the stable container
    stop_instance_run = in_host(stop_instance_run)
    open_webui = in_host(open_webui)
    update_trainer = in_host(update_trainer)
    reboot_instance = in_host(reboot_instance)
    ask_download = in_host(ask_download)
    remove_entry = in_host(remove_entry)

    # ------------------------------------------- "Render on this PC" (the helper: rulzmusic.renderhelper)
    # MT: GPUs are picked and saved by UUID (renderhelper_ctl.gpu_key); the pick is kept for this WebUI process.
    def render_pref(iid) -> list[str]:
        return _RENDER_PREF.setdefault(str(iid), [])

    def render_options(gpus: list[dict]) -> dict[str, str]:
        return {renderhelper_ctl.gpu_key(g): renderhelper_ctl.gpu_label(g) for g in gpus}

    def set_gpu_options(gpus: list[dict]) -> None:
        """Every MT card's GPU select shows the listing; the saved picks that are still on this PC stay picked."""
        options = render_options(gpus)
        for cw in page_state["cards"].values():
            sel = cw.get("render_gpu")
            if sel is None:
                continue
            cw["render_quiet"] = True  # the select's own change is not a new pick
            try:
                sel.set_options(options, value=[k for k in render_pref(cw["iid"]) if k in options])
            finally:
                cw["render_quiet"] = False

    def on_gpu_pick(w: dict, iid: int, value: Any) -> None:
        if not w.get("render_quiet"):
            _RENDER_PREF[str(iid)] = list(value or [])

    def make_render_controls(iid: int, w: dict) -> None:
        helpers = render_helpers()
        options = render_options(helpers.cached_gpus())  # only what an earlier listing found: a card runs nothing
        with ui.column().classes("w-full gap-1"):
            with ui.row().classes("w-full items-center gap-2"):
                w["render"] = ui.switch("Render on this PC", value=bool(helpers.running(iid)),
                                        on_change=lambda e, i=iid: toggle_render(i, bool(e.value))) \
                    .mark(f"fleet-render-{iid}") \
                    .tooltip("Renders this run's sample songs and likeness probes on this PC's GPUs, so the rented GPU "
                             "keeps training. Turning it on lets the helper use the GPUs you picked until you turn it "
                             "off or close this WebUI.")
                w["render_gpu"] = ui.select(options, value=[k for k in render_pref(iid) if k in options],
                                            multiple=True, label="GPUs",
                                            on_change=lambda e, w=w, i=iid: on_gpu_pick(w, i, e.value)) \
                    .props("dense outlined options-dense multiple use-chips").classes("w-72") \
                    .mark(f"fleet-render-gpu-{iid}") \
                    .tooltip("One or several GPUs. With several, the songs of each round are split between them, and "
                             "a GPU that fails is left out while the others go on.")
                w["render_refresh"] = ui.button(icon="refresh", color=None,
                                                on_click=lambda _, i=iid: list_render_gpus(i)) \
                    .props('flat dense round aria-label="List this PC\'s GPUs again"') \
                    .mark(f"fleet-render-refresh-{iid}") \
                    .tooltip("List this PC's GPUs again")
            with ui.row().classes("w-full items-center gap-2 no-wrap text-sm"):
                # the page's own status look (theme.py .rz-status + tone), as on the card's state line
                with ui.row().classes("rz-status info items-center gap-1 no-wrap") as status_row:
                    w["render_icon"] = ui.icon("stop_circle").classes("text-base")
                    w["render_word"] = ui.label("Stopped").mark(f"fleet-render-word-{iid}")
                w["render_status"] = status_row
                w["render_text"] = ui.label("").classes("rz-hint min-w-0").mark(f"fleet-render-text-{iid}")

    async def list_render_gpus(iid: int) -> None:
        gpus, err = await run.io_bound(render_helpers().list_gpus, True)
        set_gpu_options(gpus)
        if err:
            ui.notify(err, type="warning", multi_line=True)

    async def toggle_render(iid: int, on: bool) -> None:
        if iid in page_state["render_wait"]:
            return
        page_state["render_wait"].add(iid)  # refresh must not flip the switch back while this works
        switch = (page_state["cards"].get(iid) or {}).get("render")
        if switch is not None:  # review fix: no second click while this one works (it would be lost)
            switch.disable()
        try:
            await switch_render(iid, on)
        finally:
            page_state["render_wait"].discard(iid)
            switch = (page_state["cards"].get(iid) or {}).get("render")  # (the card may have been redrawn)
            if switch is not None:
                switch.enable()

    async def switch_render(iid: int, on: bool) -> None:
        helpers = render_helpers()
        w = page_state["cards"].get(iid) or {}
        if on == bool(helpers.running(iid)):
            return
        if not on:
            await run.io_bound(helpers.stop, iid)
            ui.notify(f"Instance {iid}: rendering on this PC is off.", type="info")
            return
        saved = list(render_pref(iid))
        gpus, err = await run.io_bound(helpers.list_gpus)
        set_gpu_options(gpus)
        picked = [g for g in gpus if renderhelper_ctl.gpu_key(g) in saved]
        if not picked:
            if err:
                text = err
            elif saved:
                text = "The GPUs you picked are no longer on this PC. Pick the GPUs to render on, then turn this on."
            else:
                text = "Pick the GPUs to render on first, then turn this on."
            ui.notify(text, type="warning", multi_line=True)
            if "render" in w:
                w["render"].value = False
            return
        try:
            await run.io_bound(helpers.start, iid, picked)
        except renderhelper_ctl.Refused as e:
            ui.notify(str(e), type="warning", multi_line=True)
            if "render" in w:
                w["render"].value = False
            return
        where = " and ".join(f"{g['name']} (GPU {g['index']})" for g in picked)
        ui.notify(f"Instance {iid}: rendering on {where} while this WebUI runs.", type="positive", multi_line=True)

    def fill_render(w: dict, iid: int) -> None:
        if "render" not in w:
            return
        v = render_helpers().view(iid)
        running = bool(v.get("running"))
        if w["render"].value != running and iid not in page_state["render_wait"]:
            w["render"].value = running
        w["render_gpu"].set_enabled(not running)
        tone = {"ok": "ok", "warn": "warn", "err": "danger"}.get(v.get("level") or "", "info")
        w["render_icon"].props(f'name={v.get("icon") or "stop_circle"}')
        w["render_status"].classes(replace=f"rz-status {tone} items-center gap-1 no-wrap")
        w["render_word"].text = v.get("word") or "Stopped"
        # the chosen GPU's name shows while the helper runs: turning the switch on was the consent to use it
        parts = [p for p in (v.get("gpu_name") if running else "", v.get("text")) if p]
        w["render_text"].text = " \u00b7 ".join(parts)

    toggle_render = in_host(toggle_render)  # the cards are redrawn while a run trains (see in_host)
    list_render_gpus = in_host(list_render_gpus)

    def make_instance_card(inst: dict, is_rt: bool) -> dict[str, Any]:
        iid = inst["id"]
        w: dict[str, Any] = {"is_rt": is_rt, "iid": iid}
        with ui.card().props("flat").classes("rulz-card w-full gap-2 p-4").mark(f"fleet-card-{iid}"):
            with ui.row().classes("w-full items-center gap-2 no-wrap"):
                ui.label(inst.get("label") or f"Instance {iid}").classes("rz-card-title")
                w["gpu"] = ui.label("").classes("rz-hint")
                if is_rt:
                    ui.label(RT_APP).classes("q-badge rz-badge")
                ui.space()
                with ui.row().classes("rz-status items-center gap-1 no-wrap") as st_row:
                    w["state_row"] = st_row
                    w["state_icon"] = ui.icon("radio_button_unchecked").classes("text-base")
                    w["state_label"] = ui.label("")
            if is_rt:
                ui.label(vastui.RT_NOTE).classes("rz-hint")
            w["error"] = ui.label("").classes("rz-banner warning w-full")
            w["job"] = ui.label("").classes("text-sm font-semibold")
            w["bar"] = ui.linear_progress(value=0, show_value=False, size="6px") \
                .props('rounded aria-label="Progress"').classes("w-full")
            w["line"] = ui.label("").classes("rz-hint rz-num")
            w["probe"] = ui.label("").classes("rz-hint rz-num")
            w["chart"] = ui.echart(fleet_spark(None)).classes("w-full h-36")
            w["machine"] = ui.label("").classes("rz-hint rz-num")
            w["version"] = ui.label("").classes("rz-hint")
            with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                w["stop"] = button("Stop the run", icon="stop").mark(f"fleet-stop-{iid}")
                if not is_rt:
                    w["open"] = button("Open WebUI", icon="open_in_new").mark(f"fleet-open-webui-{iid}") \
                        .tooltip(f"This instance's own {APP} page in a new tab, signed in through vast.ai's Instance Portal")
                w["update"] = button("Update and restart its WebUI", icon="system_update_alt").mark(f"fleet-update-{iid}")
                if not is_rt:
                    w["reboot"] = button("Reboot", icon="restart_alt").mark(f"fleet-reboot-{iid}")
                w["download"] = button("Download files", icon="cloud_download").mark(f"fleet-card-download-{iid}")
                w["report"] = button("Run report", icon="summarize").mark(f"fleet-card-report-{iid}")
                if callable(getattr(fl, "set_instance", None)):
                    w["accept"] = ui.switch(
                        "Takes queued runs",
                        value=inst.get("accept", True),
                        on_change=lambda e, i=iid: act(fl.set_instance, i, accept=bool(e.value))
                        if by_hand("accept", i, e.value) else None,
                    ).mark(f"fleet-accept-{iid}")
                ui.space()
                if callable(getattr(fl, "remove_instance", None)):
                    w["remove_inst"] = button(
                        "Remove from the fleet",
                        icon="remove_circle_outline",
                        kind="ghost",
                        on_click=lambda i=iid: act(
                            fl.remove_instance, i, ok=f"Instance {i} removed; its runs stay on record"
                        ),
                    ).mark(f"fleet-remove-instance-{iid}")
            if not is_rt:  # MT 0.10.0: RulZ AI Trainer's own WebUI has its own helper
                make_render_controls(iid, w)
        return w

    def fill_instance_card(w: dict[str, Any], inst: dict) -> None:
        iid = inst["id"]
        job = inst.get("job") or {}
        st_name = str(inst.get("state") or "idle")
        word, icon, tone = FLEET_STATES.get(st_name, (st_name.capitalize(), "dns", "info"))
        w["state_icon"].props(f'name="{icon}"')
        w["state_label"].set_text(word)
        for t in ("ok", "warn", "danger", "info"):
            w["state_row"].classes(remove=t)
        w["state_row"].classes(add=tone)

        dph = inst.get("dph")
        price_str = f" \u00b7 ${dph:.2f}/h" if isinstance(dph, (int, float)) and not isinstance(dph, bool) else ""
        w["gpu"].set_text(f"{inst.get('gpu') or ''}{price_str}" + (f" \u00b7 #{iid}" if inst.get("label") else ""))
        w["error"].set_text(inst.get("error") or "")
        w["error"].set_visibility(st_name == "unreachable" and bool(inst.get("error")))

        running = bool(job.get("running"))
        job_title = str(job.get("job") or "")
        if running and job.get("stage"):
            job_title += f" \u00b7 {job['stage']}"
        w["job"].set_text(job_title)
        w["job"].set_visibility(bool(job))

        total_steps = job.get("total") if job.get("total") is not None else job.get("steps")
        w["bar"].value = (job.get("step") or 0) / max(1, total_steps or 1)
        w["bar"].set_visibility(running)

        w["line"].set_text(fleet_job_line(inst) or ("Nothing has run here yet." if st_name == "idle" else ""))
        probe_raw = job.get("last_probe") or job.get("probe_summary")
        probe_line = fleet_probe_text(probe_raw)
        w["probe"].set_text(f"Last probe, {probe_line}" if probe_line else "")
        w["probe"].set_visibility(bool(probe_line))

        series = inst.get("series") or {}
        has_chart = bool(job) and len(series.get("losses") or []) > 1
        w["chart"].set_visibility(has_chart)
        if has_chart:
            w["chart"].options.clear()
            w["chart"].options.update(fleet_spark(series))
            w["chart"].update()

        w["machine"].set_text(fleet_machine_line(inst))
        v_line = fleet_version_line(inst)
        w["version"].set_text(v_line)
        w["version"].set_visibility(bool(v_line))

        mine = fleet_card_run(page_state.get("runs") or [], iid)
        entry_id = str(job.get("entry") or (mine or {}).get("entry") or "")
        w["stop"].set_visibility(running)
        w["stop_target"] = (iid, str(job.get("job") or ""), entry_id)

        w["download_key"] = mine["key"] if mine else None
        w["download"].set_visibility(mine is not None)
        w["report"].set_visibility(mine is not None)

        usable = st_name != "gone"
        w["update"].set_enabled(usable)
        if "open" in w:
            w["open"].set_visibility(usable)
        if "reboot" in w:
            w["reboot"].set_visibility(usable)
            w["reboot"].set_text("Reboot and kill the run" if running else "Reboot")
            w["reboot_target"] = (iid, str(job.get("job") or "") if running else "")

        if "accept" in w:
            page_state["accept"][iid] = inst.get("accept", True)
            if w["accept"].value != inst.get("accept", True):
                w["accept"].value = inst.get("accept", True)
            w["accept"].set_visibility(st_name not in ("gone", "off"))

    def read_runs(force: bool) -> tuple[list[dict], Any]:
        """(the run records, their files' signature). Without `force` the records are read only when it changed."""
        sig_fn = getattr(fl, "runs_signature", None)
        runs_fn = getattr(fl, "runs", None)
        if not callable(runs_fn):
            return [], None
        sig = sig_fn() if callable(sig_fn) else None
        if not force and sig is not None and page_state["runs_sig"] == sig and page_state["runs"]:
            return page_state["runs"], sig
        try:
            return list(runs_fn() or []), sig
        except Exception:  # noqa: BLE001
            return [], None if force else page_state["runs_sig"]

    def draw_instances(view: dict) -> None:
        instances = list(view.get("instances") or [])
        shape = [(i["id"], i.get("label"), page_state["rt"].get(i["id"], False)) for i in instances]
        if shape != page_state["shape"]:
            page_state["shape"] = shape
            page_state["cards"] = {}
            grid.clear()
            with grid:
                for inst in instances:
                    iid = inst["id"]
                    w = page_state["cards"][iid] = make_instance_card(inst, page_state["rt"].get(iid, False))
                    w["stop"].on_click(lambda _, w=w: stop_instance_run(*w["stop_target"]))
                    w["update"].on_click(lambda _, i=iid: update_trainer(i))
                    w["download"].on_click(lambda _, w=w: ask_download(w.get("download_key")))
                    w["report"].on_click(
                        lambda _, w=w: report_runs([w["download_key"]] if w.get("download_key") else [])
                    )
                    if "open" in w:
                        w["open"].on_click(lambda _, i=iid: open_webui(i))
                    if "reboot" in w:
                        w["reboot"].on_click(lambda _, w=w: reboot_instance(*w["reboot_target"]))
        for inst in instances:
            fill_instance_card(page_state["cards"][inst["id"]], inst)
            fill_render(page_state["cards"][inst["id"]], inst["id"])
        no_instances.set_visibility(not instances)

    def draw_pulls(entries: list[dict]) -> None:
        pull_strip.set_visibility(bool(entries))
        pull_list.clear()
        with pull_list:
            for e in entries:
                text, value, kind = fleet_download_line(e)
                label, icon_name = FLEET_PULL_WORDS[kind]
                with ui.row().classes("w-full items-center no-wrap gap-3"):
                    ui.icon(icon_name).classes("text-xl")
                    with ui.column().classes("gap-1 min-w-0 flex-1"):
                        bar = ui.linear_progress(value=value, show_value=False, size="6px") \
                            .props('rounded aria-label="Progress"').classes("w-full")
                        if kind == "failed":
                            bar.props("color=warning")
                        ui.label(text).classes("rz-hint rz-warn" if kind == "failed" else "rz-hint")
                    ui.label(label).classes("text-sm font-semibold whitespace-nowrap")

    # ----------------------------------------------------------------------------------------------------
    # 2. Fleet queue & Add a run (Amendment 3, 5, 6)
    # ----------------------------------------------------------------------------------------------------
    st_obj = state.get()
    prefill = dict(getattr(st_obj, "fleet_prefill", None) or PREFILL or {})
    # taken once, for this page view: later the Train page's own form counts again
    st_obj.fleet_prefill = None
    PREFILL.clear()
    form_dict = getattr(st_obj, "form", None) or {}
    race_settings = getattr(_resolve_race_plan(kit, services), "RACE_SETTINGS", None) or {
        "rank": {"label": "LoRA rank"},
        "lr": {"label": "Learning rate"},
        "max_seconds": {"label": "Seconds per song"},
        "timestep_mode": {"label": "Timestep mode"},
        "steps": {"label": "Steps"},
        "adapter": {"label": "Adapter"},
    }
    race_options = {k: (v.get("label") or k) if isinstance(v, dict) else str(v) for k, v in race_settings.items()}
    default_race_setting = next(iter(race_options), "rank")

    init_job = str(prefill.get("job") or form_dict.get("name") or "")
    init_source = str(prefill.get("source") or "form")
    prefill_race = prefill.get("race") if isinstance(prefill.get("race"), dict) else None
    init_race_setting = str(
        (prefill_race or {}).get("setting") or form_dict.get("race_setting") or default_race_setting
    )
    if init_race_setting not in race_options:
        init_race_setting = default_race_setting
    init_race_vals_raw = (prefill_race or {}).get("values")
    if isinstance(init_race_vals_raw, (list, tuple)):
        init_race_values = ", ".join(str(v) for v in init_race_vals_raw)
    else:
        init_race_values = str(init_race_vals_raw or form_dict.get("race_values") or "")
    init_split = bool(prefill.get("split", False))

    with card("Fleet queue", "queue", "Runs waiting for the next idle instance.") as queue_card:
        queue_card.mark("fleet-queue-card")
        with ui.row().classes("w-full items-center gap-2"):
            queue_state = ui.label("").classes("text-sm font-semibold").mark("fleet-queue-state")
            ui.space()

            async def toggle_pause_queue() -> None:
                paused = False
                if callable(getattr(fl, "read", None)):
                    paused = bool(((fl.read().get("queue") or {}).get("paused")))
                await act(fl.queue_edit, "resume" if paused else "pause")

            queue_pause = button("Pause queue", icon="pause", on_click=toggle_pause_queue).mark("fleet-queue-pause")

            async def clear_fleet_queue() -> None:
                if await _confirm(
                    kit,
                    "Remove every waiting run?",
                    "Runs already sent to an instance keep going.",
                    ok_label="Clear queue",
                ):
                    await act(fl.queue_edit, "clear", ok="Cleared the fleet queue")

            button("Clear queue", icon="clear_all", kind="ghost", on_click=clear_fleet_queue).mark("fleet-queue-clear")

        ui.label(
            "The first waiting run goes to the first idle instance; when an instance finishes its run, it takes the "
            "next one."
        ).classes("rz-hint")
        queue_list = ui.column().classes("w-full gap-1").mark("fleet-queue-list")

        ui.separator()
        ui.label("Add a run").classes("rz-card-title")
        with ui.row().classes("w-full items-center gap-3 flex-wrap"):
            q_job = ui.input("Job name", value=init_job).props("outlined dense").classes("w-56").mark("fleet-add-job")
            q_source = ui.select(FLEET_SOURCES, value=init_source, label="Settings from") \
                .props("outlined dense").classes("w-72").mark("fleet-add-source")
            q_instance = ui.select({0: "The first idle instance"}, value=0, label="Send to") \
                .props("outlined dense").classes("w-56").mark("fleet-add-instance")

        with ui.row().classes("w-full items-center gap-3 flex-wrap") as file_row:
            q_file = ui.input("Config file (YAML or JSON)", value="").props("outlined dense") \
                .classes("w-96 rulz-mono").mark("fleet-add-file")
        file_row.bind_visibility_from(q_source, "value", value="file")

        with ui.row().classes("w-full items-center gap-3 flex-wrap") as run_row:
            q_run = ui.select({}, label="Past run", with_input=True).props("outlined dense") \
                .classes("w-96").mark("fleet-add-run")
        run_row.bind_visibility_from(q_source, "value", value="run")

        q_push = folder_input("Dataset folder to send first (optional)", "", title="Choose dataset folder")
        q_push.mark("fleet-add-push")

        with ui.row().classes("w-full items-center gap-3 flex-wrap"):
            q_race_setting = ui.select(race_options, value=init_race_setting, label="Race setting") \
                .props("outlined dense").classes("w-56").mark("fleet-race-setting")
            q_race_values = ui.input(
                "Race values (optional)",
                value=init_race_values,
                placeholder="2 to 4 values, comma separated",
            ).props("outlined dense stack-label").classes("flex-1 min-w-[220px]").mark("fleet-race-values")

        with ui.row().classes("w-full items-center gap-3 flex-wrap"):
            ui.label("Whole race on one instance").classes("text-sm rulz-muted").mark("fleet-whole-race-label")
            q_split = ui.switch("Split over the instances", value=init_split).mark("fleet-race-split")
            ui.space()
            q_add = button("Add to the fleet queue", icon="playlist_add", kind="primary").mark("fleet-add-submit")

        q_plan_box = ui.column().classes("w-full gap-1").mark("fleet-plan-box")

    def render_plan_feedback(planned: dict) -> None:
        q_plan_box.clear()
        with q_plan_box:
            lic = planned.get("licence_line")
            if lic:
                ui.label(str(lic)).classes("rz-banner info w-full").mark("fleet-plan-license")
            changes = planned.get("changes") or []
            if changes:
                ui.label("Settings that change for the instance").classes("text-xs font-semibold rulz-muted")
                for c in changes:
                    if isinstance(c, dict):
                        text = (
                            f"{c.get('key')}: {c.get('old') or '(empty)'} becomes "
                            f"{c.get('new') or '(empty)'} ({c.get('reason')})"
                        )
                    else:
                        text = str(c)
                    ui.label(text).classes("rz-hint").mark("fleet-plan-change")
            refused = planned.get("refused")
            if refused:
                ui.label(runconfig.plain_keys(refused)).classes("rz-banner error w-full").mark("fleet-plan-refused")

    def read_queue_source() -> tuple[dict, str, dict | None]:
        """Return `(config_dict, job_name, optional_race_from_source)` for the chosen source."""
        src = q_source.value
        if src == "form":
            for attr in ("form_config", "get_config"):
                fn = getattr(kit, attr, None)
                if callable(fn):
                    got = fn()
                    if isinstance(got, tuple) and len(got) == 2 and isinstance(got[0], dict):
                        return copy.deepcopy(got[0]), str(got[1] or ""), got[0].get("race")
                    if isinstance(got, dict):
                        return copy.deepcopy(got), str(got.get("name") or ""), got.get("race")
            if isinstance(getattr(kit, "config", None), dict):
                cfg = copy.deepcopy(kit.config)
                return cfg, str(cfg.get("name") or ""), cfg.get("race")
            if isinstance(prefill.get("config"), dict):
                cfg = copy.deepcopy(prefill["config"])
                return cfg, str(prefill.get("job") or cfg.get("name") or ""), prefill.get("race") or cfg.get("race")
            cur_st = state.get()
            cfg = runconfig.to_config(cur_st.form, cur_st.settings.hf_cache_dir)
            f_race = None
            if str(cur_st.form.get("race_values") or "").strip():
                f_race = {
                    "setting": str(cur_st.form.get("race_setting") or default_race_setting),
                    "values": str(cur_st.form.get("race_values") or "").strip(),
                }
            return cfg, str(cur_st.form.get("name") or cfg.get("name") or ""), f_race
        if src == "file":
            path_val = str(q_file.value or "").strip()
            if not path_val:
                raise ValueError("Pick the config file.")
            data = _load_config_file(path_val, services)
            return copy.deepcopy(data), str(data.get("name") or data.get("job_name") or ""), data.get("race")
        rec = fl.load_run(q_run.value or "") if callable(getattr(fl, "load_run", None)) else None
        if not isinstance(rec, dict) or not isinstance(rec.get("config"), dict) or not rec["config"]:
            raise ValueError("Pick a past run whose settings are on record.")
        cfg = copy.deepcopy(rec["config"])
        # the settings on record are the instance's: their dataset is the copy that was sent there (datasets/<name>)
        there = str(cfg.get("dataset") or "")
        if there.startswith("datasets/") and not (Path(kit.root) / there).is_dir():
            here = str(q_push.value or "").strip()
            if not here:
                raise ValueError(f"This run's dataset is on record as the instance's copy ({there}). Choose its folder "
                                 "on this computer under Dataset folder to send first, then add the run again.")
            cfg["dataset"] = here
        return cfg, str(rec.get("job") or cfg.get("name") or ""), cfg.get("race")

    async def queue_add() -> None:
        try:
            raw_config, default_name, source_race = read_queue_source()
        except Exception as e:  # noqa: BLE001
            ui.notify(vastui.sentence(e), type="warning", multi_line=True)
            return
        job = str(q_job.value or default_name or raw_config.get("name") or "").strip()
        if not job:
            ui.notify("Enter a job name.", type="warning")
            return
        raw_config["name"] = job
        raw_config["output_dir"] = str(output_root_path() / job)  # the instance names the run after this folder

        race_vals_text = str(q_race_values.value or "").strip()
        race_setting = str(q_race_setting.value or default_race_setting)
        raw_race_values: Any = race_vals_text
        if not raw_race_values and isinstance(source_race, dict) and source_race.get("values"):
            race_setting = str(source_race.get("setting") or race_setting)
            raw_race_values = source_race.get("values")

        is_race = bool(raw_race_values)
        early_race_info: dict | None = None
        if is_race:
            try:
                early_spec = build_race_spec(
                    job, raw_config, race_setting, raw_race_values, output_root_path(), kit=kit, services=services
                )
            except Exception as e:  # noqa: BLE001
                ui.notify(runconfig.plain_keys(vastui.sentence(e)), type="warning", multi_line=True)
                return
            early_race_info = {
                "name": job,
                "setting": early_spec["setting"],
                "values": early_spec["values"],
            }

        q_add.disable()
        try:
            try:
                planned = await run.io_bound(plan_for_queue, raw_config, kit.root, early_race_info, kit, services)
            except Exception as e:  # noqa: BLE001
                ui.notify(runconfig.plain_keys(vastui.sentence(e)), type="warning", multi_line=True)
                return
            if is_race and bool(q_split.value) and early_race_info:
                # GPU check 0.9.0: the planner words a whole race ("one after another on this instance"); a split
                # race's runs go one per instance at the same time
                vals = ", ".join(str(v) for v in early_race_info["values"])
                split_line = (f"Race: {early_race_info['setting']} = {vals} ({len(early_race_info['values'])} runs, "
                              "split: each on its own instance, at the same time)")
                planned = dict(planned, changes=[
                    dict(c, new=split_line, reason="each run is queued on its own")
                    if isinstance(c, dict) and c.get("key") == "race" else c
                    for c in (planned.get("changes") or [])])
            render_plan_feedback(planned)
            if planned.get("refused"):
                ui.notify(runconfig.plain_keys(planned["refused"]), type="warning", multi_line=True)
                return

            instance_config = copy.deepcopy(planned.get("config") or raw_config)
            instance_config.pop("race", None)  # plan_queue carries the race beside the base settings: the base has none
            push_list = [str(p) for p in (planned.get("push") or []) if p]
            extra_push = str(q_push.value or "").strip()
            if extra_push and Path(extra_push).resolve() not in [Path(p).resolve() for p in push_list]:
                push_list.append(extra_push)

            race_spec_data: dict | None = None
            split_bool = False
            if is_race:
                try:
                    race_spec_data = build_race_spec(
                        job,
                        instance_config,
                        race_setting,
                        raw_race_values,
                        output_root_path(),
                        kit=kit,
                        services=services,
                    )
                except Exception as e:  # noqa: BLE001
                    ui.notify(runconfig.plain_keys(vastui.sentence(e)), type="warning", multi_line=True)
                    return
                split_bool = bool(q_split.value)

            target_inst = int(q_instance.value) if q_instance.value else None

            def do_plan_and_enqueue():
                kw: dict[str, Any] = {
                    "instance": target_inst,
                    "push": push_list,
                    "split": split_bool,
                }
                if vastui.accepts(fl.plan, "race") or race_spec_data is not None:
                    kw["race"] = race_spec_data
                if vastui.accepts(fl.plan, "output_root"):  # the run folders (a race's too) are reserved here
                    kw["output_root"] = output_root_path()
                entries = fl.plan(job, instance_config, **kw)
                notes: list[str] = []
                check_fn = getattr(fl, "check_entries", None) or getattr(rf_mod, "check_entries", None)
                if callable(check_fn):
                    try:
                        checks = check_fn(fl, entries) if check_fn is getattr(rf_mod, "check_entries", None) else check_fn(entries)
                        notes = [str(c.get("note")) for c in (checks or []) if isinstance(c, dict) and c.get("note")]
                    except TypeError:
                        checks = check_fn(fl, entries)
                        notes = [str(c.get("note")) for c in (checks or []) if isinstance(c, dict) and c.get("note")]
                if callable(getattr(fl, "enqueue", None)):
                    fl.enqueue(entries=entries)
                return notes

            notes = await act(do_plan_and_enqueue)
        finally:
            q_add.enable()

        if notes is not None:
            note_suffix = ": " + "; ".join(notes) if isinstance(notes, list) and notes else ""
            ui.notify("Added to the fleet queue" + note_suffix, type="positive", multi_line=True)

    q_add.on_click(queue_add)

    def draw_queue(view: dict) -> None:
        q = view.get("queue") or {"paused": False, "waiting": [], "starting": [], "recent": []}
        waiting = list(q.get("waiting") or [])
        starting = list(q.get("starting") or [])
        recent = list(q.get("recent") or [])
        paused = bool(q.get("paused"))
        n = len(waiting)
        queue_state.set_text(
            (f"{n} run{'s' if n != 1 else ''} waiting" if n else "Nothing queued")
            + (" \u00b7 paused" if paused else "")
        )
        queue_pause.set_text("Resume queue" if paused else "Pause queue")
        queue_pause.props(f"icon={'play_arrow' if paused else 'pause'}")

        instances = list(view.get("instances") or [])
        ids = {
            0: "The first idle instance",
            **{
                i["id"]: f"{i.get('label') or i['id']} \u00b7 {i.get('gpu') or '?'}"
                for i in instances
                if i.get("state") not in ("gone", "off")
            },
        }
        if ids != q_instance.options:
            q_instance.set_options(ids, value=q_instance.value if q_instance.value in ids else 0)

        queue_list.clear()
        with queue_list:
            for e in starting:
                ui.label(f"{e.get('job')}: being sent to instance {e.get('sent_to')}").classes("rz-hint")
            for i, e in enumerate(waiting):
                eid = e.get("id") or str(i)
                what = queue_entry_description(e)
                with ui.row().classes("w-full items-center gap-2 no-wrap").mark(f"fleet-queue-row-{eid}"):
                    ui.label(f"#{i + 1}").classes("rz-hint w-8 rz-num")
                    ui.label(str(e.get("job") or "")).classes("text-sm font-semibold")
                    if what:
                        ui.label(what).classes("rz-hint")
                    ui.space()
                    button(
                        icon="arrow_upward",
                        kind="ghost",
                        on_click=lambda _, k=eid: act(fl.queue_edit, "move", k, -1),
                    ).props('dense round aria-label="Earlier"').tooltip("Earlier").mark(f"fleet-queue-up-{eid}")
                    button(
                        icon="arrow_downward",
                        kind="ghost",
                        on_click=lambda _, k=eid: act(fl.queue_edit, "move", k, 1),
                    ).props('dense round aria-label="Later"').tooltip("Later").mark(f"fleet-queue-down-{eid}")
                    button(
                        icon="close",
                        kind="ghost",
                        on_click=lambda _, k=eid, j=str(e.get("job") or ""): remove_entry(k, j),
                    ).props('dense round aria-label="Remove from the queue"') \
                        .tooltip("Remove from the queue").mark(f"fleet-queue-remove-{eid}")
            for r in recent[:5]:
                when = time.strftime("%b %d %H:%M", time.localtime(r.get("time") or 0)) if r.get("time") else ""
                if r.get("error"):
                    text = f"{r.get('job')}: could not start on instance {r.get('instance')}: {r['error']}"
                else:
                    text = f"{r.get('job')}: sent to instance {r.get('instance')} {when}".strip()
                ui.label(text).classes("rz-hint rz-warn" if r.get("error") else "rz-hint")

    # ----------------------------------------------------------------------------------------------------
    # 3. Past runs (Section 5.3, Amendments 8, 11, 13)
    # ----------------------------------------------------------------------------------------------------
    with card("Past runs", "history", "Every run the fleet has seen, on any instance.") as runs_card:
        runs_card.mark("fleet-runs-card")
        with ui.row().classes("w-full items-center gap-3"):
            run_filter = ui.input("Filter", placeholder="job, instance, state, race") \
                .props("outlined dense clearable stack-label").classes("w-72").mark("fleet-runs-filter")
            run_count = ui.label("").classes("rz-hint").mark("fleet-runs-count")
        runs_box = ui.column().classes("w-full gap-2").mark("fleet-runs-list")

    async def forget_one_run(rec: dict) -> None:
        job_name = rec.get("job") or rec.get("key")
        inst_id = rec.get("instance")
        folder_str = str(rec.get("folder") or (output_root_path() / str(job_name)))
        if not await _confirm(
            kit,
            f"Forget {job_name} (instance {inst_id})?",
            f"Drop {job_name} from this list. Downloaded files in {folder_str} stay on this computer.",
            ok_label="Forget this run",
        ):
            return
        await act(fl.forget_run, rec["key"], ok=f"{job_name} dropped from the list")

    async def delete_one_run(rec: dict) -> None:
        job_name = rec.get("job") or rec.get("key")
        inst_id = rec.get("instance")
        if rec.get("state") == "running":
            ui.notify(f"{job_name}: that run is still going.", type="warning")
            return
        raw_folder = rec.get("folder")
        resolved_folder = fleet_folder(rec, cached_roots())
        folder_target = resolved_folder or (Path(raw_folder) if raw_folder else (output_root_path() / str(job_name)))
        folder_str = str(folder_target)
        if is_network_path(raw_folder or folder_target):
            ui.notify(
                f"{folder_str} is on a network path, where the Recycle Bin deletes files permanently. "
                "Use Forget this run instead.",
                type="warning",
                multi_line=True,
            )
            return
        mb = rec.get("downloaded_mb")
        if not isinstance(mb, (int, float)):
            mb = folder_mb(resolved_folder) if resolved_folder and resolved_folder.is_dir() else 0.0
        msg = (
            f"{job_name} \u00b7 instance {inst_id}: {folder_str} ({fleet_num(mb)} MB).\n"
            f"The folder {folder_str} on this computer goes to the Recycle Bin. Files on the instance are not touched."
        )
        if not await _confirm(
            kit,
            f"Remove {job_name} and delete its files?",
            msg,
            ok_label="Remove and delete files",
        ):
            return
        await act(fl.delete_run, rec["key"], ok=f"{job_name} removed and {folder_str} moved to the Recycle Bin")

    async def report_runs(keys: list[str]) -> None:
        if not keys:
            ui.notify("Pick a run first.", type="warning")
            return
        for key in keys:
            rec = fl.load_run(key) if callable(getattr(fl, "load_run", None)) else None
            if rec is None:
                ui.notify("That run is not on record any more.", type="warning")
                continue
            if key in _REPORT_BUSY:
                ui.notify(f"{rec.get('job')}: its report is already being made.", type="info")
                continue
            _REPORT_BUSY.add(key)
            try:
                folder = fleet_folder(rec, cached_roots()) or (Path(rec["folder"]) if rec.get("folder") else None)
                kinds = fleet_report_kinds(folder, rec)
                why = ""
                if callable(getattr(fl, "pull_now", None)):
                    try:
                        pull_res = await run.io_bound(fl.pull_now, key, kinds)
                        if isinstance(pull_res, dict) and pull_res.get("error"):
                            why = str(pull_res["error"])
                    except Exception as e:  # noqa: BLE001
                        why = vastui.sentence(e)
                if callable(getattr(fl, "load_run", None)):
                    rec = fl.load_run(key) or rec
                folder = fleet_folder(rec, cached_roots()) or (Path(rec["folder"]) if rec.get("folder") else None)
                if folder is None or not folder.is_dir():
                    ui.notify(
                        f"{rec.get('job')}: no downloaded folder ({why or 'no files downloaded yet'}).",
                        type="warning",
                        multi_line=True,
                    )
                    continue
                try:
                    done = await run.io_bound(run_report_generate, folder, kit, services)
                except Exception as e:  # noqa: BLE001
                    ui.notify(f"{rec.get('job')}: no report ({e})", type="negative", multi_line=True)
                    continue
                if isinstance(done, dict) and done:
                    where = Path(next(iter(done.values()))).parent
                    ui.notify(f"{rec.get('job')}: report written to {where}", type="positive")
            finally:
                _REPORT_BUSY.discard(key)
        await refresh(force=True)

    forget_one_run = in_host(forget_one_run)  # Past runs is redrawn while a run trains (see in_host)
    delete_one_run = in_host(delete_one_run)
    report_runs = in_host(report_runs)

    def compare_run(rec: dict) -> None:
        st_cur = state.get()
        st_cur.compare_run = rec.get("job")  # type: ignore[attr-defined]
        st_cur.compare_group = rec.get("group") or None  # the race's name
        goto_fn = getattr(kit, "goto", None)
        if callable(goto_fn):
            goto_fn("Compare")
        else:
            ui.navigate.to("/compare")

    # whether the fleet's group() takes the records the page already has (then no run file is read for a race's line)
    try:
        group_takes_runs = {"runs", "st"} <= set(inspect.signature(fl.group).parameters)
    except (AttributeError, TypeError, ValueError):
        group_takes_runs = False

    def race_line_text(name: str, runs: list[dict]) -> str:
        """The line under each run of a race: every run of it with its state ("" when there is nothing to say).
        runs: every run on record, not the filtered ones."""
        if not callable(getattr(fl, "group", None)):
            return ""
        try:
            grp = fl.group(name, runs=runs, st=fl.read()) if group_takes_runs else fl.group(name)
            parts = []
            for p in grp.get("runs") or grp.get("parts") or []:
                p_name = p.get("job") or p.get("name") or "?"
                p_st = p.get("state") or ""
                p_pr = fleet_probe_text(p.get("last_probe") or p.get("probe_summary"))
                parts.append(" ".join(x for x in (str(p_name), f"({p_st})" if p_st else "", p_pr) if x))
        except Exception:  # noqa: BLE001
            return ""
        return f"Race {name}: " + " | ".join(parts) if parts else ""

    def offer_runs(runs: list[dict]) -> None:
        """The runs whose settings a new queue entry can take over."""
        options = {r["key"]: f"{r.get('job')} \u00b7 {r.get('instance')}" for r in runs if r.get("config")}
        if options != q_run.options:
            q_run.set_options(options, value=q_run.value if q_run.value in options else None)

    def draw_runs() -> None:
        runs = page_state["runs"]
        run_count.set_text(f"{len(runs)} run{'s' if len(runs) != 1 else ''} on record")
        needle = str(run_filter.value or "").strip().lower()
        filtered = [
            r for r in runs
            if not needle or any(
                needle in str(r.get(f) or "").lower()
                for f in ("job", "instance", "state", "group", "gpu")
            )
        ]
        race_lines: dict[Any, str] = {}  # one look per race in this draw, not one per row
        # A look at a training run changes that run's record only: the other rows stay as they are. run_rows:
        # (key, n) -> (what the row shows and its buttons use, its holder); n counts records with one key (a copied file). It lives in "seen", so whatever empties that (a
        # click, a save that failed) draws every row anew.
        rows = page_state["seen"].setdefault("run_rows", {})
        copies: dict[str, int] = {}
        row_ids = []
        for r in filtered:
            copies[str(r["key"])] = n = copies.get(str(r["key"]), -1) + 1
            row_ids.append((str(r["key"]), n))
        whole = not filtered or set(rows) != set(row_ids)  # other runs than before
        moved = not whole and list(rows) != row_ids  # the same runs in another order
        if whole:
            rows.clear()
            runs_box.clear()
        with runs_box:
            if not filtered:
                ui.label("No past runs on record yet.").classes("rz-hint").mark("fleet-no-runs")
                return
            for row_id, rec in zip(row_ids, filtered):
                key = row_id[0]
                job_name = str(rec.get("job") or key)
                st_str = str(rec.get("state") or "ended")
                badge_state = (
                    "training" if st_str == "running" else
                    "done" if st_str == "done" else
                    "failed" if st_str in ("error", "failed") else
                    "stopped"
                )
                total = rec.get("total") if rec.get("total") is not None else rec.get("steps")
                facts = [
                    f"instance {rec.get('instance')} ({rec.get('gpu') or '?'})",
                    f"step {rec.get('step') or 0:,} / {total or 0:,}",
                ]
                if isinstance(rec.get("avg_loss"), (int, float)):
                    facts.append(f"loss {rec['avg_loss']:.4f}")
                if rec.get("elapsed"):
                    facts.append(eta_text(rec["elapsed"]))
                if isinstance(rec.get("cost"), (int, float)):
                    facts.append(f"${rec['cost']:.2f}")
                dl_kinds = ", ".join(rec.get("downloaded") or [])
                dl_mb = rec.get("downloaded_mb")
                if dl_kinds or dl_mb:
                    facts.append(f"downloaded {fleet_num(dl_mb or 0.0)} MB" + (f" ({dl_kinds})" if dl_kinds else ""))
                probe_summary = fleet_probe_text(rec.get("last_probe") or rec.get("probe_summary") or rec.get("probes"))
                folder, net_path = page_state["places"].get(str(rec.get("folder") or ""), (None, False))
                if rec.get("group") and rec["group"] not in race_lines:
                    race_lines[rec["group"]] = race_line_text(rec["group"], runs)

                shown = json.dumps([{k: v for k, v in rec.items() if k not in ("losses", "probes", "config")},
                                    str(folder), net_path, probe_summary, race_lines.get(rec.get("group")),
                                    page_state["dl"]], sort_keys=True, default=str)
                before, holder = rows.get(row_id, (None, None))
                if before == shown:
                    continue
                if holder is None:
                    holder = ui.column().classes("w-full gap-0")
                holder.clear()
                rows[row_id] = (None, holder)  # an error below leaves a row that the next draw makes again
                with holder, ui.column().classes("rz-step-card gap-2").mark(f"fleet-run-{key}"):
                    with ui.row().classes("w-full items-center gap-3 flex-wrap"):
                        ui.label(job_name).classes("text-sm font-semibold rulz-mono")
                        StatusBadge(badge_state)
                        ui.label(" \u00b7 ".join(facts)).classes("rz-hint rz-num")
                        if rec.get("group"):
                            ui.label(f"Race: {rec['group']}").classes("q-badge rz-badge")
                    if probe_summary:
                        ui.label(f"Last probe, {probe_summary}").classes("rz-hint rz-num")
                    if rec.get("group") and race_lines[rec["group"]]:
                        ui.label(race_lines[rec["group"]]).classes("rz-hint")
                    if folder:
                        ui.label(f"Folder: {folder}").classes("rz-hint rulz-mono")
                    with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                        button(
                            "Download files",
                            icon="cloud_download",
                            on_click=lambda _, k=key: ask_download(k),
                        ).props("dense").mark(f"fleet-run-download-{key}")
                        button(
                            "Open folder",
                            icon="folder_open",
                            on_click=lambda _, f=folder: open_here(f),
                        ).props("dense").mark(f"fleet-run-open-{key}")
                        button(
                            "Run report",
                            icon="summarize",
                            on_click=lambda _, k=key: report_runs([k]),
                        ).props("dense").mark(f"fleet-run-report-{key}")
                        button(
                            "Compare",
                            icon="compare",
                            on_click=lambda _, r=rec: compare_run(r),
                        ).props("dense").mark(f"fleet-run-compare-{key}")
                        ui.space()
                        if st_str != "running":
                            button(
                                "Forget this run",
                                icon="delete_outline",
                                kind="ghost",
                                on_click=lambda _, r=rec: forget_one_run(r),
                            ).props("dense").mark(f"fleet-run-forget-{key}")
                            if not net_path:
                                button(
                                    "Remove and delete files",
                                    icon="delete_forever",
                                    kind="secondary",
                                    on_click=lambda _, r=rec: delete_one_run(r),
                                ).props("dense").classes("rz-danger").mark(f"fleet-run-delete-{key}")
                            else:
                                ui.label("Network path: Recycle Bin unavailable (use Forget)").classes("rz-hint rz-warn")

                    if callable(getattr(fl, "set_download", None)):
                        with ui.expansion(
                            "Per-run download rules", icon="tune", value=key in page_state["rules_open"],
                            on_value_change=lambda e, k=key: (page_state["rules_open"].add if e.value
                                                              else page_state["rules_open"].discard)(k),
                        ).props("dense").classes("w-full"):
                            own_dl = rec.get("download") or {}
                            with ui.row().classes("w-full items-center gap-3 flex-wrap p-2"):
                                for d_kind, d_label in download_kinds.items():
                                    ui.select(
                                        download_modes,
                                        label=d_label,
                                        value=own_dl.get(d_kind, page_state["dl"].get(d_kind, "off")),
                                        on_change=lambda e, dk=d_kind, rk=key: act(
                                            fl.set_download, {dk: e.value}, run=rk
                                        ),
                                    ).props("outlined dense").classes("w-48").mark(f"fleet-run-dl-{key}-{d_kind}")
                rows[row_id] = (shown, holder)
        if moved:
            for i, row_id in enumerate(row_ids):
                if runs_box.default_slot.children[i] is not rows[row_id][1]:
                    rows[row_id][1].move(runs_box, i)
            page_state["seen"]["run_rows"] = {k: rows[k] for k in row_ids}

    run_filter.on_value_change(lambda _: draw_runs())

    # ----------------------------------------------------------------------------------------------------
    # 4. Automatic download rules (Section 5.4)
    # ----------------------------------------------------------------------------------------------------
    with card(
        "Automatic downloads",
        "cloud_download",
        "What comes down from the instances, each kind by its own rule.",
    ) as dl_card:
        dl_card.mark("fleet-downloads-card")
        with ui.row().classes("w-full items-center justify-between gap-2"):
            pulls_hint = ui.label("").classes("rz-hint").mark("fleet-pulls-path")
            button("Open downloads folder", icon="folder_open",
                   on_click=lambda: open_here(pulls_path())).props("dense").mark("fleet-downloads-open-folder")
        dl_selects: dict[str, ui.select] = {}
        with ui.row().classes("w-full items-center gap-3 flex-wrap"):
            for kind, label in download_kinds.items():
                dl_selects[kind] = ui.select(
                    download_modes,
                    label=label,
                    value="off",
                    on_change=lambda e, k=kind: (
                        act(fl.set_download, {k: e.value})
                        if by_hand("dl", k, e.value)
                        else None
                    ),
                ).props("outlined dense").classes("w-56").mark(f"fleet-dl-{kind}")
            dl_every = ui.number(
                "Seconds between downloads during a run",
                value=300,
                min=30,
                step=30,
                precision=0,
            ).props("outlined dense").classes("w-72").mark("fleet-dl-every")

            async def save_every() -> None:
                """When the typing is done (Enter, or the field is left): each digit is not a value of its own."""
                if not dl_every.value:
                    dl_every.value = page_state["dl"].get("every")
                elif by_hand("dl", "every", int(dl_every.value)):
                    await act(fl.set_download, {}, every=int(dl_every.value))

            dl_every.on("blur", save_every)
            dl_every.on("keydown.enter", save_every)
        ui.label(
            "A run keeps many checkpoints: downloading checkpoints while it runs fills this computer's disk quickly. "
            "Exported LoRA is the final adapter files. A full fine-tune's delta is the whole weight change "
            "(several GB): it is downloaded only when asked, or at the end when the instance is destroyed."
        ).classes("rz-hint")

    # ----------------------------------------------------------------------------------------------------
    # 5. Watches and events (MT 0.11)
    # ----------------------------------------------------------------------------------------------------
    watch_metrics = watch_metric_options(getattr(rf_mod, "METRICS", None))
    with card(
        "Watches and events",
        "notifications_active",
        "Get told when a number goes above or below a value.",
    ) as watch_card:
        watch_card.mark("fleet-watches-card")
        ui.label(
            "A watch raises an event the moment a number is on the wrong side of a value: once per run, or with "
            "Repeat every time it comes back there. The numbers are the run's (while it trains), the last probe "
            "set's and the machine's."
        ).classes("rz-hint")
        watch_note = ui.label("").classes("rz-banner warning w-full").mark("fleet-watches-looking")
        with ui.row().classes("w-full items-center gap-3 flex-wrap"):
            w_metric = ui.select(
                watch_metrics, value="drift" if "drift" in watch_metrics else next(iter(watch_metrics), None),
                label="Number", with_input=True,
            ).props("outlined dense").classes("w-64").mark("fleet-watch-metric")
            w_op = ui.select(
                {"above": "goes above", "below": "goes below"}, value="above", label="When it",
            ).props("outlined dense").classes("w-40").mark("fleet-watch-op")
            w_value = ui.number("Value", value=None, format="%g").props("outlined dense").classes("w-32") \
                .mark("fleet-watch-value")
            w_job = ui.input("Only jobs named (optional, * allowed)").props("outlined dense").classes("w-64") \
                .mark("fleet-watch-job")
            w_instance = ui.select({0: "Any"}, value=0, label="Instance").props("outlined dense").classes("w-52") \
                .mark("fleet-watch-instance")
            w_note = ui.input("Note (optional)").props("outlined dense").classes("w-64").mark("fleet-watch-note")
            w_repeat = ui.checkbox("Repeat").mark("fleet-watch-repeat")

        async def watch_add() -> None:
            if w_value.value is None:
                ui.notify("Give the value.", type="warning")
                return
            await act(
                fl.add_watch, w_metric.value, w_op.value, float(w_value.value), job=w_job.value or "",
                instance=int(w_instance.value) if w_instance.value else None,
                repeat=bool(w_repeat.value), note=w_note.value or "", by="webui", ok="Watch added",
            )

        async def watch_remove(watch: dict) -> None:
            row = watch_row(watch)
            if not await _confirm(
                kit, f"Remove the watch on {row['number']}?",
                f"{row['number']} {row['direction']} {row['value']} ({row['job']}, {row['instance']}). "
                "It will not fire again.",
                ok_label="Remove", primary=False,
            ):
                return
            await act(fl.remove_watch, watch["id"], ok="Watch removed")

        watch_add = in_host(watch_add)  # the cards are redrawn while a run trains (see in_host)
        watch_remove = in_host(watch_remove)
        button("Add watch", icon="add_alert", on_click=watch_add).props("dense").mark("fleet-watch-add")
        watch_list = ui.column().classes("w-full gap-1").mark("fleet-watch-list")
        ui.label("The last 20 events").classes("text-sm font-medium")
        event_list = ui.column().classes("w-full gap-0").mark("fleet-event-list")

    def draw_watches(view: dict, events: list[dict]) -> None:
        note = watches_looking_note(view)
        watch_note.set_text(note)
        watch_note.set_visibility(bool(note))
        names = {i["id"]: i.get("label") or f"Instance {i['id']}" for i in view.get("instances") or []}
        options = {0: "Any", **{iid: (f"{name} ({iid})" if name != f"Instance {iid}" else name)
                                for iid, name in names.items()}}
        if changed("watch_instances", sorted(options.items())):
            w_instance.set_options(options, value=w_instance.value if w_instance.value in options else 0)
        watches = list(view.get("watches") or [])
        if changed("watch_list", [watches, sorted(names.items())]):
            watch_list.clear()
            with watch_list:
                if not watches:
                    ui.label("No watches set.").classes("rz-hint")
                for watch in watches:
                    row = watch_row(watch, names)
                    with ui.row().classes("w-full items-center gap-2 no-wrap"):
                        ui.label(f"{row['number']} {row['direction']} {row['value']}").classes("text-sm font-medium")
                        ui.label(" \u00b7 ".join(x for x in (row["job"], row["instance"], row["repeat"], row["note"])
                                                 if x)).classes("rz-hint")
                        ui.space()
                        ui.label(row["fired"]).classes("rz-hint")
                        button("Remove", icon="close", kind="ghost",
                               on_click=lambda _, wt=watch: watch_remove(wt)).props("dense") \
                            .mark(f"fleet-watch-remove-{watch.get('id')}")
        if changed("watch_events", [events, sorted(names.items())]):
            event_list.clear()
            with event_list:
                if not events:
                    ui.label("Nothing yet.").classes("rz-hint")
                for event in reversed(events):
                    row = watch_event_row(event, names)
                    ui.label(" \u00b7 ".join(x for x in (row["time"], row["kind"], row["run"], row["instance"],
                                                         row["text"]) if x)).classes(
                        "rz-hint rz-warn" if row["bad"] else "rz-hint")

    def draw_downloads(view: dict) -> None:
        st_settings = (view.get("settings") or {})
        dl_map = st_settings.get("download") or {}
        for kind, sel in dl_selects.items():
            page_state["dl"][kind] = dl_map.get(kind, "off")
            if sel.value != page_state["dl"][kind]:
                sel.value = page_state["dl"][kind]
        every_val = st_settings.get("download_every", 300)
        page_state["dl"]["every"] = every_val
        if dl_every.value != every_val:
            dl_every.value = every_val

    def signature(value: Any) -> str:
        return json.dumps(value, sort_keys=True, default=str)

    def changed(name: str, value: Any) -> bool:
        sig = signature(value)
        if sig == page_state["seen"].get(name):
            return False
        page_state["seen"][name] = sig
        return True

    def paint_pulls_folder(here: Path, missing: Path | None) -> None:
        open_tip.set_text(f"Opens {here} on this computer")
        pulls_hint.set_text(
            f"Downloads folder: {here}. Files are fetched only once at their size. An instance's disk goes with the "
            "instance: what is not downloaded when it is destroyed is gone."
        )
        pulls_missing_note.set_text(
            f"Downloads folder not found: {missing}. Is the drive connected or the share online?" if missing else ""
        )
        pulls_missing_note.set_visibility(missing is not None)

    def instances_key(instances: list[dict]) -> list[dict]:
        return [{k: v for k, v in i.items() if k != "age"} for i in instances]

    def look(force: bool, folders: bool = True) -> dict[str, Any]:
        """Everything one refresh shows, read from disk in one go; it changes nothing on the page. With `folders` it
        also asks the downloads folders ("missing", "places") and must run in a worker thread: a network share that
        does not answer would stop every tab of the WebUI. The rest is the fleet's own files on this computer."""
        def ask(name: str, *args, default: Any = None, **kw) -> Any:
            fn = getattr(fl, name, None)
            return fn(*args, **kw) if callable(fn) else default

        got: dict[str, Any] = {"pulls": pulls_path(), "missing": ask("pulls_missing") if folders else None,
                               "view": ask("overview", default={}), "events": ask("events", last=20, default=[]),
                               "entries": pull_entries()}
        instances = list(got["view"].get("instances") or [])
        got["rt"] = page_state["rt"]
        if force or signature(instances_key(instances)) != page_state["seen"].get("instances"):
            mgr_map = manager_instances_map()
            got["rt"] = {i["id"]: is_rt_instance(i, fl, mgr_map) for i in instances}
        got["runs"], got["runs_sig"] = read_runs(force)
        got["places"] = None
        if folders:
            roots = cached_roots()
            got["places_for"] = [[str(r) for r in roots], got["missing"]]
            known = page_state["places"] if not force and got["places_for"] == page_state["places_for"] else {}
            got["places"] = run_places(got["runs"], roots, known)
        return got

    look_lock = asyncio.Lock()

    async def refresh(force: bool = False) -> None:
        """Look, then draw what changed. `force` (after a click) draws everything anew. One look at a time: the timer's
        is left out while another one works; a click's comes after it, so the page shows what the click did."""
        if force:
            page_state["clicks"] += 1
        elif look_lock.locked():
            return
        clicks = page_state["clicks"]
        async with look_lock:
            if clicks != page_state["clicks"]:  # clicked again while this one waited: that look shows both
                return
            got = await run.io_bound(look, force)
            if host.is_deleted or clicks != page_state["clicks"]:  # the page is gone, or a newer look follows
                return
            if force:
                page_state["seen"] = {}
            draw(got)

    def draw(got: dict[str, Any]) -> None:
        page_state.update(runs=got["runs"], runs_sig=got["runs_sig"], rt=got["rt"])
        view = got["view"]
        paint_pulls_folder(got["pulls"], got["missing"])
        instances = list(view.get("instances") or [])
        q = view.get("queue") or {"waiting": [], "starting": [], "recent": [], "paused": False}
        looked = view.get("looked")
        if not instances and not (q.get("waiting") or []):
            look_text = "Nothing in the fleet to look at."
        elif looked is not None and looked < 600:
            look_text = f"Last look {looked} s ago"
        else:
            look_text = "No look for a while: is this WebUI or a daemon doing the looking?"
        if getattr(fl, "ticker", None) is None and view.get("looking"):
            look_text += " \u00b7 another program is doing the looking"
        look_line.set_text(look_text)

        disc_err = view.get("discover_error")
        vast_note.set_text(f"vast.ai could not be asked: {disc_err}" if disc_err else "")
        vast_note.set_visibility(bool(disc_err))

        if changed("instances", instances_key(instances)):
            draw_instances(view)
        else:
            for inst in instances:
                card_w = page_state["cards"].get(inst["id"])
                if card_w:
                    card_w["machine"].set_text(fleet_machine_line(inst))
                    fill_render(card_w, inst["id"])  # the helper's state changes without the instance changing
        if changed("queue", [q, [(i["id"], i.get("label"), i.get("gpu"), i.get("state")) for i in instances]]):
            draw_queue(view)
        if changed("settings", view.get("settings") or {}):
            draw_downloads(view)
        draw_watches(view, got["events"])  # MT 0.11 (it redraws only what changed)
        if changed("pulls", got["entries"]):
            draw_pulls(got["entries"])
        offer_runs(got["runs"])
        if got["places"] is None:  # the first drawing: Past runs comes with the first look at the folders
            return
        page_state.update(places=got["places"], places_for=got["places_for"])
        # drawn from the run records, the races, the rules for every run and the folders downloads may be in
        # (the records by their files' stamps: their losses and probes are long, and this runs at every beat)
        runs_key = got["runs"] if got["runs_sig"] is None else [len(got["runs"]), got["runs_sig"]]
        if changed("runs", [runs_key, view.get("races"), page_state["dl"], got["places_for"]]):
            draw_runs()

    draw(look(force=True, folders=False))
    while_conn = getattr(kit, "while_connected", None)
    timer_cb = while_conn(refresh) if callable(while_conn) else refresh
    ui.timer(3.0, timer_cb)  # the first time as soon as the page is up


__all__ = [
    "DOWNLOAD_KINDS",
    "DOWNLOAD_MODES",
    "FLEET_SOURCES",
    "FLEET_STATES",
    "PLAN_QUEUE",
    "PREFILL",
    "RACE_PLAN",
    "RUNREPORT",
    "build",
    "build_fleet_page",
    "build_race_spec",
    "WATCH_GROUPS",
    "WATCH_LABELS",
    "eta_text",
    "fleet_card_run",
    "fleet_download_defaults",
    "fleet_download_line",
    "fleet_folder",
    "fleet_job_line",
    "fleet_machine_line",
    "fleet_num",
    "fleet_open_tab_js",
    "fleet_probe_text",
    "fleet_report_kinds",
    "fleet_report_missing",
    "fleet_roots",
    "fleet_spark",
    "fleet_tab_js",
    "fleet_update_plan_text",
    "fleet_version_line",
    "is_network_path",
    "is_rt_instance",
    "plan_for_queue",
    "prefill_add",
    "render_helpers",
    "stop_render_helpers",
    "watch_event_row",
    "watch_metric_label",
    "watch_metric_options",
    "watch_row",
    "watches_looking_note",
    "queue_entry_description",
    "run_report_generate",
]
