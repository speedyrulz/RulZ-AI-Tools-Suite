"""Task scores: run base vs base + exported GGUF adapter on LLM Suite practice task sets, and show both scoreboards.

Reads `<job>/taskscores/*.json` written by `python -m rulzllm.taskscores` (fields in that module's docstring: `status`
starting | running | done | error | stopped, `phase`, `active_batch_id`, `comparable` (None until the file is final),
`refusal_reason`, `pairs`, and one arm each for `base` and `adapter` with `summary {solved, scored, rate (a fraction),
perFamily}`; with several variants also `variants`, shown as one table), adds what `rulzllm.taskstats` can tell from the
pairs and the run's data (trained tasks, the verdict) when the file is shown, and talks to LLM Suite through
`rulzllm.suite.SuiteClient` (models, sets, the active run, stopping a run).
Every state works cleanly: LLM Suite not running, a run with no export or no scores yet, a file still being written, a
run that failed or was stopped, two runs that are not comparable.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nicegui import background_tasks, run, ui

from rulzllm import taskstats
from rulzllm.suite import MAX_SCALE
from rulzllm.taskscores import MAX_ATTEMPTS, MAX_MINUTES, MAX_PER_FAMILY, MAX_VARIANTS, clear_stop, stop_marker
from .export_page import gguf_options
from .frame import notify_error, notify_ok
from .jobs import JobError, read_json
from .theme import button
from .train_queue import waiting_count
from .widgets import card

NEW_SET = "__new__"
LOG_LINES = 20
BUSY_POLL = 5.0  # seconds between looks at a run that was going on in LLM Suite when the page asked
PHASE_TEXT = {"starting": "Starting", "generating_set": "Generating the task set in LLM Suite",
              "base": "Running the base model", "adapter": "Running the base model with the adapter", "done": "Done"}
EXIT_TEXT = {  # python -m rulzllm.taskscores exit codes
    1: "Task scores stopped with an error.",
    2: "LLM Suite is not running or its API server is off.",
    3: "LLM Suite does not know the model, the adapter or the task set.",
    4: "Another run is going on in LLM Suite.",
    5: "A run did not finish.",
}


# ------------------------------------------------------------------------------------------------------------------
# Suite client adapter (lazy import of rulzllm.suite; replaceable in tests)
# ------------------------------------------------------------------------------------------------------------------

class SuiteUnavailable(RuntimeError):
    """LLM Suite is not running or cannot be reached."""


class _FallbackClient:
    """Used when `rulzllm.suite` is not installed/built yet."""

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def list_models(self) -> list[dict]:
        raise SuiteUnavailable(self.reason)

    def list_sets(self) -> list[dict]:
        raise SuiteUnavailable(self.reason)

    def stop_batch(self, batch_id: str, mode: str = "after") -> None:
        raise SuiteUnavailable(self.reason)


def get_suite_client() -> Any:
    """Return an LLM Suite client from `rulzllm.suite`, or a fallback that raises SuiteUnavailable."""
    try:
        from rulzllm import suite as suite_mod
    except ImportError:
        return _FallbackClient("LLM Suite client is not available in this build.")
    for attr in ("SuiteClient", "Client", "connect"):
        factory = getattr(suite_mod, attr, None)
        if callable(factory):
            try:
                return factory()
            except Exception as e:  # noqa: BLE001
                return _FallbackClient(f"LLM Suite is not running ({e}).")
    return _FallbackClient("LLM Suite client is not configured.")


def _call_models(client: Any) -> list[dict]:
    fn = getattr(client, "list_models", None) or getattr(client, "models", None)
    if not callable(fn):
        raise SuiteUnavailable("LLM Suite client has no list_models method.")
    res = fn()
    return [m for m in res if isinstance(m, dict)] if isinstance(res, list) else []


def _call_sets(client: Any) -> list[dict]:
    fn = getattr(client, "list_sets", None) or getattr(client, "sets", None)
    if not callable(fn):
        raise SuiteUnavailable("LLM Suite client has no list_sets method.")
    res = fn()
    return [s for s in res if isinstance(s, dict)] if isinstance(res, list) else []


def probe_suite(client: Any | None = None) -> dict[str, Any]:
    """Query LLM Suite for its models, task sets and the run going on in it (None when none). Never raises: returns
    `{ok, error, models, sets, busy}`; `error` is the client's own sentence (it says what to start or turn on)."""
    cli = client if client is not None else get_suite_client()
    try:
        models = _call_models(cli)
        sets = _call_sets(cli)
    except Exception as e:  # noqa: BLE001
        msg = str(e).strip() or "LLM Suite is not running."
        if "llm suite" not in msg.lower():
            msg = f"LLM Suite is not running: {msg}"
        return {"ok": False, "error": msg, "models": [], "sets": [], "busy": None}
    busy = None
    active = getattr(cli, "active_batch", None)
    if callable(active):
        try:
            busy = active() or None
        except Exception:  # noqa: BLE001  (not knowing is not a reason to refuse)
            busy = None
    return {"ok": True, "error": None, "models": models, "sets": sets, "busy": busy}


# ------------------------------------------------------------------------------------------------------------------
# Reading and summarizing <job>/taskscores/*.json (pure helpers)
# ------------------------------------------------------------------------------------------------------------------

_parsed: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}  # file -> ((mtime_ns, size), parsed content)


def list_taskscores(job_dir: str | Path) -> list[dict[str, Any]]:
    """All `<job>/taskscores/*.json` comparison files, newest first. A file whose modification time and size have not
    changed since the last call is not parsed again (the page lists them every 2 seconds); callers only read the dicts."""
    folder = Path(job_dir) / "taskscores"
    try:
        files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".json"]
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for p in files:
        try:
            info = p.stat()
            key: tuple[int, int] | None = (info.st_mtime_ns, info.st_size)
            mtime = info.st_mtime
        except OSError:
            key, mtime = None, 0.0
        name = str(p)
        hit = _parsed.get(name)
        if key is not None and hit is not None and hit[0] == key:
            data = dict(hit[1])
            seen.add(name)
        else:
            data = read_json(p)
            if not data:
                continue
            if key is not None:
                _parsed[name] = (key, dict(data))
                seen.add(name)
        data["_file"] = name
        data.setdefault("_mtime", mtime)
        out.append(data)
    prefix = str(folder)
    for name in [n for n in _parsed if n.startswith(prefix) and n not in seen]:
        del _parsed[name]
    out.sort(key=_when, reverse=True)
    return out


def _when(d: dict) -> float:
    """When a comparison was last written; a value of another kind (a file edited by hand) is passed over."""
    for key in ("updated", "created", "_mtime"):
        v = d.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v < 1e300:
            return float(v)
    return 0.0


def _parse_per_family(raw: Any) -> dict[str, dict[str, Any]]:
    """Normalize per-family scores into `{family: {solved, scored, rate}}`."""
    out: dict[str, dict[str, Any]] = {}
    if isinstance(raw, dict):
        items = raw.items()
    elif isinstance(raw, list):
        items = [(str(r.get("family") or ""), r) for r in raw if isinstance(r, dict)]
    else:
        return out
    for fam, info in items:
        if not fam or not isinstance(info, dict):
            continue
        solved = int(info.get("solved") or 0)
        scored = int(info.get("scored") if info.get("scored") is not None else (info.get("total") or 0))
        rate = info.get("rate")
        if not isinstance(rate, (int, float)):  # null: nothing scored in this family, or an older file
            rate = (solved / scored * 100.0) if scored > 0 else None
        else:
            rate = float(rate) * 100.0 if float(rate) <= 1.0 else float(rate)
        out[str(fam)] = {"solved": solved, "scored": scored, "rate": round(rate, 1) if rate is not None else None}
    return out


def extract_arm(raw: dict | None, default_label: str = "") -> dict[str, Any]:
    """Extract one arm's scoreboard (`base` or `adapter`) from a taskscores JSON object (rulzllm.suite.arm_of). `rate` is
    a percentage, None when nothing was scored (the file's rate is a fraction or null). `present` says whether the file
    has this arm yet."""
    arm = raw if isinstance(raw, dict) else {}
    summary = arm.get("summary") if isinstance(arm.get("summary"), dict) else {}
    solved = summary.get("solved") if summary.get("solved") is not None else arm.get("solved")
    scored = summary.get("scored") if summary.get("scored") is not None else (
        summary.get("total") if summary.get("total") is not None else (
            arm.get("scored") if arm.get("scored") is not None else arm.get("total")))
    solved_i = int(solved) if isinstance(solved, (int, float)) else 0
    scored_i = int(scored) if isinstance(scored, (int, float)) else 0
    raw_rate = summary.get("rate") if summary.get("rate") is not None else arm.get("rate")
    if isinstance(raw_rate, (int, float)):
        rate_pct = float(raw_rate) * 100.0 if float(raw_rate) <= 1.0 else float(raw_rate)
    else:
        rate_pct = (solved_i / scored_i * 100.0) if scored_i > 0 else None
    per_fam = _parse_per_family(
        summary.get("perFamily") or summary.get("per_family") or summary.get("byFamily")
        or arm.get("perFamily") or arm.get("per_family") or arm.get("byFamily")
    )
    items = arm.get("items") if isinstance(arm.get("items"), dict) else {}
    adapters = [a for a in (arm.get("adapters") if isinstance(arm.get("adapters"), list) else []) if isinstance(a, dict)]
    return {
        "present": bool(arm),
        "run_id": str(arm.get("id") or arm.get("run_id") or arm.get("batch_id") or ""),
        "label": str(arm.get("label") or default_label),
        "model_name": str(arm.get("modelName") or arm.get("model_name") or arm.get("model") or ""),
        "adapters": adapters,
        "status": str(arm.get("status") or ""),
        "stop_reason": str(arm.get("stopReason") or arm.get("stop_reason") or ""),
        "solved": solved_i,
        "scored": scored_i,
        "rate": round(rate_pct, 1) if rate_pct is not None and scored_i > 0 else None,
        "per_family": per_fam,
        "finished": items.get("finished") if isinstance(items.get("finished"), int) else None,
        "total": items.get("total") if isinstance(items.get("total"), int) else None,
        "context_length": arm.get("contextLength") if arm.get("contextLength") is not None else arm.get("context_length"),
        "max_tool_rounds": arm.get("maxToolRounds") if arm.get("maxToolRounds") is not None else arm.get("max_tool_rounds"),
        "set_id": str(arm.get("setId") or arm.get("set_id") or ""),
    }


def _pairs_line(pairs: Any) -> str | None:
    """"Try by try: ..." from the file's `pairs` ({paired, counts {both, neither, adapter_only, base_only, unpaired}})."""
    counts = pairs.get("counts") if isinstance(pairs, dict) and isinstance(pairs.get("counts"), dict) else None
    if not counts or not pairs.get("paired"):
        return None
    c = {k: int(counts.get(k) or 0) for k in ("both", "neither", "adapter_only", "base_only", "unpaired")}
    text = (f"Try by try ({int(pairs['paired'])} paired): {c['both']} solved by both, {c['adapter_only']} only with the "
            f"adapter, {c['base_only']} only without it, {c['neither']} by neither")
    return text + (f"; {c['unpaired']} had no partner." if c["unpaired"] else ".")


NO_VERDICT_NOTE = ("This file does not say whether the two runs are comparable, so the numbers are shown apart and "
                   "nothing is concluded from them.")


def _summarize_variant(data: dict, finished: bool) -> dict[str, Any]:
    """One entry of a file's `variants`. `judged`: it has a verdict, which is only so once the file is final (the bar
    depends on how many variants can be compared, and that is not known before)."""
    comparable = data.get("comparable") if isinstance(data.get("comparable"), bool) else None
    scale = data.get("scale") if isinstance(data.get("scale"), (int, float)) else None
    name = str(data.get("adapter_name") or "")
    pairs = data.get("pairs") if comparable and isinstance(data.get("pairs"), dict) else {}
    return {
        "adapter_name": name,
        "scale": scale,
        "label": str(data.get("label") or name),
        "status": str(data.get("status") or ""),
        "error": str(data.get("error") or "") or None,
        "arm": extract_arm(data.get("adapter"), "Base + adapter"),
        "comparable": comparable,
        "refusal_reason": str(data.get("refusal_reason") or "The two runs are not comparable.")
        if comparable is False else None,
        "judged": bool(finished and comparable),
        "pairs_line": _pairs_line(pairs) if pairs else None,
        "pairs_tasks": pairs.get("tasks"),
    }


def summarize_comparison(data: dict[str, Any]) -> dict[str, Any]:
    """Summarize one `<job>/taskscores/<id>.json` file for rendering. Comparability is never inferred: only a file whose
    `status` is done and whose `comparable` is true or false has a verdict (the CLI writes `comparable` null until the
    work ends); any other file is shown as progress, or as what it got to, and one that lacks the field (an older or a
    foreign file) says so in `note`."""
    arms = data.get("arms") if isinstance(data.get("arms"), dict) else {}
    base_raw = data.get("base") if isinstance(data.get("base"), dict) else arms.get("base")
    adapter_raw = data.get("adapter") if isinstance(data.get("adapter"), dict) else arms.get("adapter")
    base = extract_arm(base_raw, "Base")
    adapter = extract_arm(adapter_raw, "Base + adapter")
    status = str(data.get("status") or "")
    verdict = data.get("comparable") if isinstance(data.get("comparable"), bool) else None
    final = status == "done" and verdict is not None
    refusal = (data.get("refusal_reason") or data.get("not_comparable_reason")
               or data.get("incomparable_reason") or None)
    if final and verdict is False and not refusal:
        refusal = str(data.get("reason") or "The two runs are not comparable.")
    note = NO_VERDICT_NOTE if ("comparable" not in data or (status == "done" and verdict is None)) else None
    set_info = data.get("set") if isinstance(data.get("set"), dict) else {}
    pairs = data.get("pairs") if final and verdict and isinstance(data.get("pairs"), dict) else {}
    # A file with several variants is final once it is no longer being written, also after a stop: the finished
    # variants are whole
    finished = status not in ("", "starting", "running")
    raw_variants = data.get("variants") if isinstance(data.get("variants"), list) else []
    variants = [_summarize_variant(v, finished) for v in raw_variants if isinstance(v, dict)]
    return {
        "variants": variants,
        "compared": taskstats.compared(raw_variants),
        "id": str(data.get("id") or Path(str(data.get("_file") or "comparison")).stem),
        "status": status,
        "phase": str(data.get("phase") or ""),
        "error": str(data.get("error") or "") or None,
        "set_id": str(data.get("set_id") or data.get("setId") or base["set_id"] or adapter["set_id"] or ""),
        "set_label": str(set_info.get("label") or ""),
        "final": final,
        "in_progress": status in ("starting", "running"),
        "comparable": bool(final and verdict),
        "refusal_reason": str(refusal) if refusal and final and not verdict else None,
        "note": note,
        "adapter_name": str(data.get("adapter_name") or ""),
        "active_batch_id": str(data.get("active_batch_id") or "") or None,
        "pairs_line": _pairs_line(data.get("pairs")) if final and verdict else None,
        "pairs_tasks": pairs.get("tasks"),
        "base": base,
        "adapter": adapter,
    }


def score_file_of_job(work_dir: str | Path) -> Path:
    """The comparison file a task-scores job started by this page writes: `<run>/taskscores/scores-<stamp>.json` for the
    job folder `<run>/taskscores/run-<stamp>` (the page passes it to the CLI as --out)."""
    work = Path(work_dir)
    return work.parent / f"scores-{work.name.removeprefix('run-')}.json"


def batch_in_file(path: str | Path) -> str | None:
    """The LLM Suite run a comparison file says is under way (`active_batch_id` while its status is starting or
    running), else None (no file, a file that is not readable, or one that has ended)."""
    data = read_json(path)
    if data and str(data.get("status") or "") in ("starting", "running") and data.get("active_batch_id"):
        return str(data["active_batch_id"])
    return None


def active_batch_id(job_dir: Path | None, items: list[dict[str, Any]] | None = None) -> str | None:
    """The LLM Suite run the newest task-scores file of this run says is under way, else None. `items`: the run's
    `list_taskscores(job_dir)` when the caller has it already (the files are then not read again)."""
    if job_dir is None:
        return None
    for item in (list_taskscores(job_dir) if items is None else items)[:1]:
        if str(item.get("status") or "") in ("starting", "running") and item.get("active_batch_id"):
            return str(item["active_batch_id"])
    return None


# ------------------------------------------------------------------------------------------------------------------
# UI section (embedded on Compare page)
# ------------------------------------------------------------------------------------------------------------------

def _render_arm_card(title: str, arm: dict[str, Any], *, marker: str = "") -> None:
    col = ui.column().classes("rz-step-card gap-2 flex-1 min-w-[260px]")
    if marker:
        col.mark(marker)
    with col:
        ui.label(title).classes("rz-card-title")
        if not arm["present"]:
            ui.label("Not started yet.").classes("rz-hint")
            return
        if arm["run_id"]:
            ui.label(f"LLM Suite run: {arm['run_id']}").classes("rz-hint rulz-mono")
        if arm["model_name"]:
            ui.label(f"Model: {arm['model_name']}").classes("text-xs rulz-muted")
        if arm["adapters"]:
            ui.label("Adapter: " + ", ".join(
                f"{a.get('name')} (strength {a.get('scale')})" if a.get("scale") is not None else str(a.get("name"))
                for a in arm["adapters"])).classes("text-xs rulz-muted")
        with ui.row().classes("w-full gap-3"):
            with ui.column().classes("rz-metric gap-0"):
                ui.label("Solved / scored").classes("k")
                ui.label(f"{arm['solved']} / {arm['scored']}").classes("v")
            with ui.column().classes("rz-metric gap-0"):
                ui.label("Solve rate").classes("k")
                ui.label(f"{arm['rate']:.1f}%" if arm["rate"] is not None else "-").classes("v")
        if arm["status"] and arm["status"] not in ("done", "completed", "finished"):
            progress = (f", {arm['finished']} of {arm['total']} tries finished"
                        if arm["finished"] is not None and arm["total"] is not None else "")
            ui.label(f"Status: {arm['status']}" + (f" ({arm['stop_reason']})" if arm["stop_reason"] else "")
                     + progress).classes("rz-hint")
        if arm["per_family"]:
            ui.label("Per family").classes("rz-hint")
            with ui.element("div").style(
                "display: grid; grid-template-columns: minmax(100px, 1fr) auto auto; gap: 4px 16px;"
            ):
                for hdr in ("Family", "Solved", "Rate"):
                    ui.label(hdr).classes("rz-hint")
                for fam in sorted(arm["per_family"]):
                    row = arm["per_family"][fam]
                    ui.label(fam).classes("text-sm rulz-mono")
                    ui.label(f"{row['solved']} / {row['scored']}").classes("text-sm rz-num")
                    ui.label(f"{row['rate']:.1f}%" if row["rate"] is not None else "-").classes("text-sm rz-num")


def _render_assessment(pairs: Any, training: taskstats.TrainingTasks | None, m: int = 1) -> None:
    """Trained tasks and the verdict, for a comparable comparison. `training` None: still being read. `m`: how many
    variants are judged together."""
    if training is None:
        with ui.row().classes("items-center gap-2 no-wrap").mark("ts-checking"):
            ui.spinner(size="1.2em")
            ui.label("Checking which tasks this run was trained on. Reading the data files again can take a few "
                     "minutes.").classes("rz-hint")
        return
    result = taskstats.assess(pairs, training, m)
    if result is None:
        return
    warning = taskstats.warning_line(result)
    if warning:
        with ui.row().classes("rz-banner info items-start gap-2 no-wrap w-full").mark("ts-trained"):
            ui.icon("warning").classes("rz-warn")
            ui.label(warning).classes("text-sm rz-warn")
    groups = [g for g in result["groups"] or [] if g["tasks"]]
    if groups:
        with ui.element("div").style(
            "display: grid; grid-template-columns: minmax(100px, 1fr) auto auto auto; gap: 4px 16px;"
        ).mark("ts-groups"):
            for hdr in ("Tasks", "Count", "Base solved", "Adapter solved"):
                ui.label(hdr).classes("rz-hint")
            for g in groups:
                ui.label(g["label"]).classes("text-sm")
                ui.label(str(g["tasks"])).classes("text-sm rz-num")
                for arm in ("base", "adapter"):
                    ui.label(f"{g[arm][0]} / {g[arm][1]}").classes("text-sm rz-num")
    ui.label(taskstats.verdict_line(result)).classes("text-sm font-bold rz-num").mark("ts-verdict")
    for line in taskstats.note_lines(result):
        ui.label(line).classes("rz-hint")


def _solved_text(arm: dict[str, Any]) -> str:
    return f"{arm['solved']} / {arm['scored']}" if arm["present"] else "-"


def _rate_text(row: dict[str, Any] | None) -> str:
    return f"{row['rate']:.1f}%" if row and row.get("rate") is not None else "-"


def _variant_verdict(v: dict[str, Any], result: dict | None, checking: bool) -> tuple[str, str, str]:
    """`(verdict in words, its CSS class, p)` for a variant's row in the table."""
    if v["status"] == "failed":
        return "failed", "rz-err", "-"
    if v["status"] == "stopped":
        return "not finished", "rz-warn", "-"
    if v["status"] != "done":
        return v["status"] or "-", "rulz-muted", "-"
    if v["comparable"] is False:
        return "not comparable", "rz-warn", "-"
    if not v["judged"]:
        return "finished", "rulz-muted", "-"
    if result is None:
        return ("checking" if checking else "-"), "rulz-muted", "-"
    verdict = result["verdict"]
    p = "-" if not verdict["tasks"] else "< 0.001" if verdict["p"] < 0.001 else f"{verdict['p']:.3f}"
    css = {taskstats.BETTER: "rz-ok font-bold", taskstats.WORSE: "rz-err font-bold"}.get(verdict["word"], "")
    return verdict["word"], css, p


def _render_table(comp: dict[str, Any], results: list[dict | None], checking: bool) -> None:
    """One row for the base run and one per variant; a variant that failed or cannot be compared says why below it."""
    with ui.element("div").style(
        "display: grid; grid-template-columns: minmax(140px, 1fr) auto auto auto auto auto; gap: 6px 20px; "
        "align-items: baseline"
    ).classes("w-full").mark("ts-table"):
        for hdr in ("Run", "Strength", "Solved / scored", "Rate", "Verdict", "p"):
            ui.label(hdr).classes("rz-hint")
        base = comp["base"]
        ui.label("Base").classes("text-sm font-bold")
        ui.label("-").classes("text-sm rulz-muted")
        ui.label(_solved_text(base)).classes("text-sm rz-num")
        ui.label(_rate_text(base)).classes("text-sm rz-num")
        ui.label("")
        ui.label("")
        for v, result in zip(comp["variants"], results):
            ui.label(v["adapter_name"]).classes("text-sm break-all")
            ui.label(f"{v['scale']:g}" if v["scale"] is not None else "-").classes("text-sm rz-num")
            ui.label(_solved_text(v["arm"])).classes("text-sm rz-num")
            ui.label(_rate_text(v["arm"])).classes("text-sm rz-num")
            word, css, p = _variant_verdict(v, result, checking)
            ui.label(word).classes(f"text-sm {css}").mark("ts-row-verdict")
            ui.label(p).classes("text-sm rz-num")
            reason = v["error"] if v["status"] in ("failed", "stopped") else v["refusal_reason"]
            if reason:
                ui.label(reason).classes("rz-hint").style("grid-column: 1 / -1; margin-top: -4px").mark("ts-reason")


def _render_variant_details(comp: dict[str, Any], v: dict[str, Any], training: taskstats.TrainingTasks | None) -> None:
    """What the table leaves out of one variant: its run, the family rates, the pairs, the groups and the notes."""
    arm, base = v["arm"], comp["base"]
    if arm["run_id"]:
        ui.label(f"LLM Suite run: {arm['run_id']}" + (f" (base: {base['run_id']})" if base["run_id"] else "")) \
            .classes("rz-hint rulz-mono")
    if v["pairs_line"] and v["judged"]:
        ui.label(v["pairs_line"]).classes("text-sm rz-num")
    if v["judged"]:
        _render_assessment(v["pairs_tasks"], training, comp["compared"])
    families = sorted(set(base["per_family"]) | set(arm["per_family"]))
    if not families:
        return
    ui.label("Per family").classes("rz-hint")
    with ui.element("div").style(
        "display: grid; grid-template-columns: minmax(100px, 1fr) auto auto auto auto; gap: 4px 16px"
    ).classes("w-full"):
        for hdr in ("Family", "Base solved", "Base rate", "Adapter solved", "Adapter rate"):
            ui.label(hdr).classes("rz-hint")
        for family in families:
            ui.label(family).classes("text-sm rulz-mono")
            for row in (base["per_family"].get(family), arm["per_family"].get(family)):
                ui.label(f"{row['solved']} / {row['scored']}" if row else "-").classes("text-sm rz-num")
                ui.label(_rate_text(row)).classes("text-sm rz-num")


def _render_variants(comp: dict[str, Any], training: taskstats.TrainingTasks | None, opened: set[tuple]) -> None:
    """A comparison of several variants with one base run. `opened`: the detail sections the user has open, kept over
    the redraws while a run writes its file."""
    checking = training is None
    results = [taskstats.assess(v["pairs_tasks"], training, comp["compared"])
               if v["judged"] and training is not None else None for v in comp["variants"]]
    _render_table(comp, results, checking)
    judged = any(v["judged"] for v in comp["variants"])
    if judged and checking:
        _render_assessment(None, None)  # the spinner
    # Every variant ran on the same tasks, so one warning, one note on what was judged and one sentence about the bar
    # stand for all of them: a verdict in the table must not look firmer than it is
    for result in [r for r in results if r][:1]:
        ui.label(taskstats.note_lines(result)[0]).classes("rz-hint").mark("ts-basis")
    warnings = [w for r in results if r and (w := taskstats.warning_line(r))]
    if warnings:
        with ui.row().classes("rz-banner info items-start gap-2 no-wrap w-full").mark("ts-trained"):
            ui.icon("warning").classes("rz-warn")
            ui.label(warnings[0]).classes("text-sm rz-warn")
    if judged and (stricter := taskstats.stricter_line(comp["compared"])):
        ui.label(stricter).classes("rz-hint").mark("ts-stricter")
    for index, v in enumerate(comp["variants"]):
        if not v["arm"]["present"]:
            continue
        key = (comp["id"], index)
        with ui.expansion(v["label"], value=key in opened).classes("w-full rz-song").mark("ts-details") as section:
            _render_variant_details(comp, v, training)
        section.on_value_change(lambda e, key=key: opened.add(key) if e.value else opened.discard(key))


def render_comparison(box: ui.element, comp: dict[str, Any], training: taskstats.TrainingTasks | None = None,
                      opened: set[tuple] | None = None) -> None:
    """Render one summarized comparison: side by side when comparable (with the trained tasks and the verdict), apart
    with the reason when not, as progress while the work goes on, and as far as it got when it failed or was stopped."""
    with box:
        many = len(comp["variants"])
        sub = " · ".join(p for p in (f"Task set: {comp['set_label'] or comp['set_id']}" if comp["set_id"] else "",
                                     f"{many} variants" if many else
                                     f"Adapter: {comp['adapter_name']}" if comp["adapter_name"] else "") if p)
        with card(f"Comparison: {comp['id']}", "leaderboard", sub):
            if comp["error"]:
                with ui.row().classes("rz-banner items-start gap-2 no-wrap w-full").style(
                    "background: var(--rz-danger-bg); border: 1px solid var(--rz-danger-border)"
                ).mark("ts-error"):
                    ui.icon("error").classes("rz-err")
                    ui.label(comp["error"]).classes("text-sm rz-err")
            if comp["in_progress"]:
                doing = PHASE_TEXT.get(comp['phase'], comp['phase'] or comp['status'])
                for index, v in enumerate(comp["variants"]):
                    if v["status"] == "running":
                        doing = f"Running variant {index + 1} of {many} ({v['label']})"
                ui.label(f"In progress: {doing}."
                         + (f" LLM Suite run {comp['active_batch_id']}." if comp["active_batch_id"] else "")
                         ).classes("text-sm rz-num").mark("ts-progress")
            elif not many and not comp["final"] and comp["status"] != "done":
                ui.label("It stopped before both runs finished, so nothing is compared. Here is what each run got to."
                         ).classes("rz-hint")
            if comp["note"] and not many:
                ui.label(comp["note"]).classes("rz-hint").mark("ts-no-verdict")
            if many:
                _render_variants(comp, training, set() if opened is None else opened)
            elif not comp["final"]:
                with ui.row().classes("w-full gap-4 items-stretch"):
                    _render_arm_card("Base", comp["base"], marker="arm-base")
                    _render_arm_card("Base + adapter", comp["adapter"], marker="arm-adapter")
            elif not comp["comparable"]:
                with ui.row().classes("rz-banner items-start gap-2 no-wrap w-full").style(
                    "background: var(--rz-danger-bg); border: 1px solid var(--rz-danger-border)"
                ).mark("refusal-banner"):
                    ui.icon("warning").classes("rz-warn")
                    ui.label(comp["refusal_reason"] or "Runs are not comparable.") \
                        .classes("text-sm rz-warn")
                ui.label("Shown separately because the two runs cannot be compared directly.").classes("rz-hint")
                with ui.column().classes("w-full gap-3"):
                    _render_arm_card("Base (separate)", comp["base"], marker="arm-base")
                    _render_arm_card("Base + adapter (separate)", comp["adapter"], marker="arm-adapter")
            else:
                with ui.row().classes("w-full gap-4 items-stretch"):
                    _render_arm_card("Base", comp["base"], marker="arm-base")
                    _render_arm_card("Base + adapter", comp["adapter"], marker="arm-adapter")
                if comp["pairs_line"]:
                    ui.label(comp["pairs_line"]).classes("text-sm rz-num").mark("ts-pairs")
                _render_assessment(comp["pairs_tasks"], training)


def build_section(st: Any, get_run_dir: Callable[[], Path | None]) -> Callable[[], None]:
    """Build the Task scores UI inside the current container. Returns a `refresh_run` callback for when the selected
    run changes."""
    ts_state: dict[str, Any] = {"suite_ok": False, "suite_error": "", "models": [], "sets": [], "sig": None,
                                "busy": None}
    trained: dict[str, taskstats.TrainingTasks] = {}  # run folder -> what it was trained on
    loading: set[str] = set()
    variants: list[dict[str, Any]] = []  # the rows of the start card: {row, adapter, scale, remove}
    adapters: dict[str, str] = {}  # the selected run's GGUF files, {path: label}
    opened: set[tuple] = set()  # (comparison id, variant index) of the open detail sections
    shown: dict[str, dict[str, Any]] = {}  # comparison file -> {box, drawn: what the box shows}

    with card("LLM Suite", "hub", "Runs the base model, then base + each adapter, on LLM Suite (one batch at a time)."):
        with ui.row().classes("w-full items-center gap-3"):
            suite_status_row = ui.row().classes("rz-status rz-wrap items-center gap-1 no-wrap flex-1 min-w-0 info")
            with suite_status_row:
                suite_icon = ui.icon("hourglass_top").classes("text-base shrink-0")
                suite_label = ui.label("Checking LLM Suite...").classes("min-w-0").mark("suite-status")
            refresh_suite_btn = button("Refresh LLM Suite", icon="refresh").mark("refresh-suite")

    with card("Start task scores", "play_circle",
              "Pick an exported GGUF adapter, the base model in LLM Suite, and a practice task set."):
        variant_box = ui.column().classes("w-full gap-2")
        adapter_hint = ui.label("").classes("rz-hint")
        with ui.row().classes("w-full items-center gap-3"):
            add_btn = button("Add another", icon="add", kind="ghost").mark("ts-add")
            ui.label(f"Up to {MAX_VARIANTS} adapters or strengths, all compared with one base run.").classes("rz-hint")
        model_sel = ui.select({}, label="LLM Suite base model").props("outlined dense").classes("w-full") \
            .mark("ts-model")
        set_sel = ui.select({NEW_SET: "Create a new task set"}, value=NEW_SET, label="Task set") \
            .props("outlined dense").classes("w-full").mark("ts-set")
        with ui.row().classes("w-full gap-3 items-start") as new_set_row:
            with ui.column().classes("w-48"):
                per_family_in = ui.number("Tasks per family", value=3, min=1, max=MAX_PER_FAMILY, precision=0) \
                    .props("outlined dense").classes("w-full rz-num").mark("ts-per-family")
            with ui.column().classes("w-48"):
                seed_in = ui.number("Seed (optional)", value=None, precision=0) \
                    .props("outlined dense").classes("w-full rz-num").mark("ts-seed")
        new_set_row.bind_visibility_from(set_sel, "value", backward=lambda v: v == NEW_SET)
        with ui.row().classes("w-full gap-3 items-start"):
            with ui.column().classes("w-48"):
                tries_in = ui.number("Tries per task", value=2, min=1, max=MAX_ATTEMPTS, precision=0) \
                    .props("outlined dense").classes("w-full rz-num").mark("ts-tries")
            with ui.column().classes("w-48"):
                minutes_in = ui.number("Minutes per task", value=30, min=0.5, max=MAX_MINUTES) \
                    .props("outlined dense step=any").classes("w-full rz-num").mark("ts-minutes")
        with ui.row().classes("items-center gap-3"):
            start_btn = button("Start task scores", icon="play_arrow", kind="primary").mark("ts-start")
            stop_btn = button("Stop", icon="stop").mark("ts-stop")
            stop_btn.set_visibility(False)
        job_status = ui.label("").classes("text-sm")
        queue_hint = ui.label("The run queue waits until Task scores ends.").classes("rz-hint").mark("ts-queue-hint")
        queue_hint.set_visibility(False)
        log_box = ui.element("div").classes("rz-well w-full").style("max-height: 200px; overflow: auto")
        with log_box:
            log_label = ui.label("").style("white-space: pre-wrap; font-family: monospace; font-size: 12px")
        log_box.set_visibility(False)

    results_box = ui.column().classes("w-full gap-3")

    def next_adapter() -> str | None:
        """The first exported file that no row has yet, else the first one (for another strength of it)."""
        used = {r["adapter"].value for r in variants}
        return next((g for g in adapters if g not in used), next(iter(adapters), None))

    def show_variants() -> None:
        for r in variants:
            r["remove"].set_visibility(len(variants) > 1)
        add_btn.set_enabled(len(variants) < MAX_VARIANTS)

    def add_variant() -> None:
        if len(variants) >= MAX_VARIANTS:
            return
        value = next_adapter()
        with variant_box:
            with ui.row().classes("w-full items-center gap-2 no-wrap") as row:
                adapter_sel = ui.select(dict(adapters), value=value, label="Exported GGUF adapter") \
                    .props("outlined dense").classes("flex-1 min-w-0").mark("ts-adapter")
                scale_in = ui.number("Strength", value=1.0, min=-MAX_SCALE, max=MAX_SCALE) \
                    .props("outlined dense step=any").classes("w-28 rz-num").mark("ts-scale")
                remove_btn = button(icon="close", kind="ghost").props('round dense aria-label="Remove this adapter"') \
                    .mark("ts-remove")
                with remove_btn:
                    ui.tooltip("Remove this adapter")
        entry = {"row": row, "adapter": adapter_sel, "scale": scale_in, "remove": remove_btn}
        variants.append(entry)

        def remove() -> None:
            variants.remove(entry)
            row.delete()
            show_variants()
            tick()

        remove_btn.on_click(remove)
        adapter_sel.on_value_change(lambda _: tick())
        show_variants()

    def all_chosen() -> bool:
        return all(r["adapter"].value for r in variants)

    def _set_suite_status(ok: bool, text: str) -> None:
        suite_icon.props(f'name="{"check_circle" if ok else "error"}"')
        suite_label.set_text(text)
        for t in ("ok", "warn", "danger", "info"):
            suite_status_row.classes(remove=t)
        suite_status_row.classes(add="ok" if ok else "danger")

    def show_connected() -> None:
        _set_suite_status(True, f"LLM Suite connected ({len(ts_state['models'])} models, {len(ts_state['sets'])} sets)"
                          + (f"; run {ts_state['busy']} is going on in it" if ts_state["busy"] else ""))

    async def poll_busy() -> None:
        """While a run was going on in LLM Suite, look whether it still is, so Start comes back when it ends. Only that:
        the model and set lists stay as they are."""
        was = ts_state["busy"]
        if not was:
            return
        try:
            now = await run.io_bound(lambda: get_suite_client().active_batch() or None)
        except Exception:  # noqa: BLE001  (not knowing changes nothing)
            return
        if ts_state["busy"] != was or now == was:  # a refresh answered meanwhile, or the run goes on
            return
        ts_state["busy"] = now
        show_connected()
        tick()

    async def refresh_suite() -> None:
        info = await run.io_bound(probe_suite)
        ts_state["suite_ok"] = info["ok"]
        ts_state["suite_error"] = info["error"] or ""
        ts_state["models"] = info["models"]
        ts_state["sets"] = info["sets"]
        ts_state["busy"] = info.get("busy")
        if info["ok"]:
            show_connected()
            model_opts = {str(m.get("id") or m.get("name")): str(m.get("name") or m.get("id"))
                          for m in info["models"] if m.get("id") or m.get("name")}
            model_sel.set_options(model_opts, value=model_sel.value if model_sel.value in model_opts
                                  else next(iter(model_opts), None))
            set_opts = {NEW_SET: "Create a new task set"}
            for s in info["sets"]:
                sid = str(s.get("id") or "")
                if not sid:
                    continue
                label = str(s.get("label") or sid)
                cnt = s.get("count")
                seed = s.get("seed")
                extra = ", ".join(p for p in (f"{cnt} tasks" if cnt else "", f"seed {seed}" if seed is not None else "") if p)
                set_opts[sid] = f"{label} ({extra})" if extra else label
            set_sel.set_options(set_opts, value=set_sel.value if set_sel.value in set_opts else NEW_SET)
        else:
            _set_suite_status(False, info["error"] or "LLM Suite is not running.")
            model_sel.set_options({}, value=None)
            set_sel.set_options({NEW_SET: "Create a new task set"}, value=NEW_SET)
        tick()

    def refresh_run() -> None:
        job_dir = get_run_dir()
        gg = gguf_options(job_dir) if job_dir else {}
        adapters.clear()
        adapters.update(gg)
        for r in variants:
            sel = r["adapter"]
            sel.set_options(dict(gg), value=sel.value if sel.value in gg else next_adapter())
        if not job_dir:
            adapter_hint.set_text("Pick a run first.")
        elif not gg:
            adapter_hint.set_text("No exported GGUF adapter for this run yet. Export one on the Export page first.")
        else:
            adapter_hint.set_text("")
        ts_state["sig"] = None
        fill_results()
        tick()

    def fill_results(items: list[dict[str, Any]] | None = None) -> None:
        job_dir = get_run_dir()
        if items is None:
            items = list_taskscores(job_dir) if job_dir else []
        key = str(job_dir)
        sig = (key, [(i.get("_file"), i.get("_mtime")) for i in items], trained.get(key))
        if ts_state["sig"] == sig:
            return
        ts_state["sig"] = sig
        if not items or not shown:  # (the card of the empty list goes too)
            results_box.clear()
            shown.clear()
        if not items:
            with results_box:
                with card("Scoreboards", "leaderboard"):
                    ui.label("No task score comparisons for this run yet.").classes("rz-hint")
            return
        summaries = [summarize_comparison(raw) for raw in items]
        files = [str(raw["_file"]) for raw in items]
        for file in [f for f in shown if f not in files]:
            shown.pop(file)["box"].delete()
        # a job saves its file at every look at LLM Suite: what says the same as before stays as it is on the page
        for file, comp in zip(files, summaries):
            if file not in shown:
                with results_box:
                    shown[file] = {"box": ui.column().classes("w-full gap-3"), "drawn": None}
            entry, what = shown[file], (comp, trained.get(key))
            if entry["drawn"] != what:
                entry["box"].clear()
                render_comparison(entry["box"], *what, opened)
                entry["drawn"] = what
        for index, file in enumerate(files):  # newest first
            if results_box.default_slot.children[index] is not shown[file]["box"]:
                shown[file]["box"].move(target_index=index)
        if job_dir and key not in loading and any(
                c["comparable"] or any(v["judged"] for v in c["variants"]) for c in summaries):
            loading.add(key)
            background_tasks.create(load_training(job_dir))

    async def load_training(job_dir: Path) -> None:
        """Reads the run's training task ids off the event loop and shows the results again when they changed."""
        key = str(job_dir)
        try:
            found = await run.io_bound(taskstats.training_tasks, job_dir)
        finally:
            loading.discard(key)
        if found is None or trained.get(key) == found or results_box.is_deleted:
            return
        trained[key] = found
        fill_results()

    def do_start() -> None:
        job_dir = get_run_dir()
        if job_dir is None:
            notify_error("Pick a run first.")
            return
        if not ts_state["suite_ok"]:
            notify_error(ts_state["suite_error"] or "LLM Suite is not running.")
            return
        if ts_state["busy"]:
            notify_error(f"Another run ({ts_state['busy']}) is going on in LLM Suite. Wait for it or stop it there first.")
            return
        model = model_sel.value
        if not all_chosen():
            notify_error("Choose an exported GGUF adapter first.")
            return
        chosen = [str(r["adapter"].value) for r in variants]
        try:
            scales = [float(r["scale"].value) for r in variants]
        except (TypeError, ValueError):
            scales = [0.0]
        if not all(x != 0 and abs(x) <= MAX_SCALE for x in scales):
            notify_error(f"Every strength must be a number other than 0, within +-{MAX_SCALE:g}.")
            return
        if len(set(zip(chosen, scales))) < len(chosen):
            notify_error("The same adapter with the same strength is listed twice. Change a strength or remove one.")
            return
        if not model:
            notify_error("Choose an LLM Suite base model first.")
            return
        try:
            tries = int(tries_in.value or 2)
            minutes = float(minutes_in.value or 30.0)
            per_fam = int(per_family_in.value or 3) if set_sel.value == NEW_SET else None
            seed = int(seed_in.value) if (set_sel.value == NEW_SET and seed_in.value not in (None, "")) else None
        except (TypeError, ValueError):
            notify_error("Tries, minutes per task, tasks per family and seed must be numbers.")
            return
        set_id = None if set_sel.value == NEW_SET else str(set_sel.value)
        work = job_dir / "taskscores" / f"run-{time.strftime('%Y%m%d-%H%M%S')}"
        try:
            st.taskscores.start(work, None, run_dir=str(job_dir),
                                adapter=chosen if len(chosen) > 1 else chosen[0], scale=scales, model=str(model),
                                set_id=set_id, per_family=per_fam, seed=seed, attempts=tries,
                                minutes_per_task=minutes, out=score_file_of_job(work))
        except (JobError, OSError) as e:
            notify_error(e)
            return
        notify_ok("Task scores started.")
        tick()

    def note_stop(file: str | Path) -> None:
        """No run is under way to ask LLM Suite about: the marker alone keeps the next one from starting."""
        try:
            stop_marker(file).touch()
        except OSError as e:
            notify_error(f"Stop could not be noted: {e}")
            return
        notify_ok("Stop noted: no further run will be started.")

    async def do_stop() -> None:
        """Stop the LLM Suite run a comparison is waiting on (the CLI does not watch a STOP file): through the client, the
        tries under way finish first, which ends the CLI with `stopped`. Which run: the one this WebUI's own job writes
        into its own file (whatever run is selected); only when no job of this WebUI is live (the CLI outlived a
        restart) the newest starting or running file of the selected run. LLM Suite is asked what it is running first,
        and nothing is stopped unless that is the file's run: a stale file never stops someone else's batch. The marker
        beside the file tells the CLI too: a run stopped in its last try ends as `done`, and between two runs (or while
        LLM Suite loads the model) it is all there is."""
        own = st.taskscores.is_running()
        if own:
            work = st.taskscores.current_job_dir()
            file = score_file_of_job(work) if work is not None else None
            batch_id = batch_in_file(file) if file is not None else None
            if not batch_id:
                if file is not None and str((read_json(file) or {}).get("status") or "") in ("starting", "running"):
                    note_stop(file)
                else:
                    notify_error("No LLM Suite run is under way. Try again in a moment.")
                return
        else:
            run_dir = get_run_dir()
            items = list_taskscores(run_dir)[:1] if run_dir else []
            file = items[0]["_file"] if items else None
            batch_id = active_batch_id(run_dir, items)
            if not batch_id:
                notify_error("No task scores job is running.")
                return
        try:
            cli = get_suite_client()
            current = await run.io_bound(cli.active_batch)
            if own and not current:  # this WebUI's job: its run has just ended, and the next must not start
                note_stop(file)
                return
            if current != batch_id:
                what = f"it is running {current}" if current else "it is not running any batch"
                notify_error(f"LLM Suite is not running the comparison's batch {batch_id} ({what}); the file is out of "
                             "date. Nothing was stopped.")
                return
            try:
                stop_marker(file).touch()
            except OSError:  # LLM Suite's own answer still tells the CLI, unless the run ends within one poll
                pass
            try:
                await run.io_bound(cli.stop_batch, batch_id, "after")
            except Exception:
                clear_stop(file)
                raise
        except Exception as e:  # noqa: BLE001
            notify_error(f"LLM Suite did not stop run {batch_id}: {e}")
            return
        notify_ok(f"Asked LLM Suite to stop run {batch_id}: the tries under way finish first.")
        tick()

    def tick() -> None:
        job_dir = get_run_dir()
        items = list_taskscores(job_dir) if job_dir else []  # read once for the whole tick
        running = st.taskscores.is_running()
        start_btn.set_enabled(not running and ts_state["suite_ok"] and not ts_state["busy"]
                              and all_chosen() and bool(model_sel.value))
        # Stop shows for this WebUI's own job, and for a run the selected folder's file says is still going (a CLI that
        # outlived a restart)
        stop_btn.set_visibility(running or active_batch_id(job_dir, items) is not None)
        queue = st.queue.peek() if running and st.runner is not None else None
        queue_hint.set_visibility(bool(queue) and queue["paused"] is None and waiting_count(queue) > 0)
        if running:
            job_status.set_text("Running task scores on LLM Suite (the base model first, then with each adapter)...")
            log_box.set_visibility(True)
            log_label.set_text(st.taskscores.tail(LOG_LINES))
        else:
            exit_info = st.taskscores.last_exit()
            if exit_info and exit_info.get("exit_code") not in (0, None):
                code = exit_info["exit_code"]
                job_status.set_text(f"{EXIT_TEXT.get(code, 'Task scores ended')} (exit code {code}). "
                                    "The comparison below says more.")
                last = st.taskscores.tail(LOG_LINES)
                log_box.set_visibility(bool(last))
                log_label.set_text(last)
            elif exit_info and exit_info.get("exit_code") == 0:
                job_status.set_text("Task scores finished.")
                log_box.set_visibility(False)
            else:
                job_status.set_text("")
                log_box.set_visibility(False)
        fill_results(items)

    refresh_suite_btn.on_click(refresh_suite)
    start_btn.on_click(do_start)
    stop_btn.on_click(do_stop)
    add_btn.on_click(lambda: (add_variant(), tick()))
    model_sel.on_value_change(lambda _: tick())

    add_variant()
    refresh_run()
    ui.timer(0.1, refresh_suite, once=True)
    ui.timer(2.0, tick)
    ui.timer(BUSY_POLL, poll_busy)
    return refresh_run
