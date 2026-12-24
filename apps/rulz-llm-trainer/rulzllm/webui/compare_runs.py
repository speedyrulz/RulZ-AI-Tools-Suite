"""Compare page, Runs tab: the held-out loss of 2 to 5 runs on one chart, and the settings that differ between them.

Reads `<run>/status.json`, `<run>/config.yaml` and, for a run whose status does not name its held-out set, its data
cache. Losses share the chart only when they were measured on the same held-out tokens: the first picked run that says
what it holds out sets the group, and every other picked run is either shown to match it or left off with the reason.

The helpers at the top are pure or only read files (no NiceGUI elements), so the tests call them directly; the page
calls the readers outside the event loop.
"""
from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nicegui import run, ui

from rulzllm import config as rcfg
from rulzllm.data import cache

from ..runlock import is_held
from . import runconfig
from .frame import STATUS
from .jobs import ACTIVE_STATES, CONFIG_FILE, STATUS_FILE, display_state, list_runs, read_json
from .theme import PageLook
from .widgets import card

MAX_RUNS = 5
POLL_SECONDS = 2.0
# The second cue beside the colour, in the colours' order: ECharts line type and the same as an SVG dash array.
DASHES: tuple[tuple[Any, str], ...] = (("solid", "none"), ([12, 6], "12 6"), ([5, 4], "5 4"), ([2, 3], "2 3"),
                                       ([10, 4, 2, 4], "10 4 2 4"))

UNREADABLE = "The run folder or its status file cannot be read."
NOTHING_HELD_OUT = "Nothing is held out in this run, so it has no held-out loss."
DATA_UNKNOWN = "Its status file does not say what data it used yet, so what it holds out cannot be checked."
NO_LOSS = "No held-out loss yet."

# The pages' selects are 36 px tall; this one holds a chip per run, which may wrap, so it grows with them.
PICK_CSS = (".rz-runs-pick.q-field--outlined.q-field--dense:not(.q-textarea) .q-field__control "
            "{ height: auto; }")
# Settings in the words of the Data and Train pages. A key that is missing here is shown as it is (dotted).
LABELS = {
    "model.path": "Model", "model.base_format": "Base weights", "model.revision": "Revision",
    "data.sources": "Data files", "data.max_tokens": "Longest sample (tokens)",
    "data.long_sessions": "Longer sessions", "data.held_out.every": "Hold out one in",
    "data.held_out.ids": "Held-out ids", "data.text_window": "Text window (tokens)",
    "data.text_overlap": "Text overlap (tokens)", "data.detect": "Search for task ids",
    "data.duplicates": "Exact copies", "data.held_out.stable": "Keep chats together in the split",
    "lora.rank": "LoRA rank", "lora.alpha": "LoRA alpha", "lora.rslora": "rsLoRA", "lora.targets": "LoRA layers",
    "lora.exclude": "Modules left out",
    "train.epochs": "Epochs", "train.max_steps": "Maximum steps", "train.tokens_per_step": "Tokens per step",
    "train.lr": "Learning rate", "train.warmup_steps": "Warmup steps", "train.schedule": "Schedule",
    "train.weight_decay": "Weight decay", "train.max_grad_norm": "Gradient clip", "train.seed": "Seed",
    "train.eval_every": "Held-out loss every (steps)", "train.save_every": "Save every (steps)",
    "train.keep_checkpoints": "Checkpoints kept", "train.keep_best": "Keep the best checkpoint",
    "train.early_stop": "Stop early after",
    "memory.tile_mlp": "MLP tile (tokens)", "memory.activation_offload": "Activation offload",
    "memory.keep_blocks": "Layers that keep activations", "memory.block_swap": "Block swap (layers)",
    "memory.loss": "Loss kernel", "memory.ce_chunk": "Loss chunk (tokens)",
    "memory.vram_limit_gb": "Memory limit (GiB)",
    "export.gguf": "Write the GGUF adapter", "export.logits_check": "Check the GGUF adapter",
    "export.best": "Also export the best checkpoint",
    "gpus.mode": "GPU mode", "gpus.devices": "Cards", "gpus.balance": "Balance", "gpus.split_plan": "Split plan",
    "eval.probes": "Probes file", "eval.probe_every": "Probe every (checkpoints)",
    "eval.max_new_tokens": "Max answer tokens", "eval.pairs": "Preference pairs files",
    "eval.pairs_every": "Preference pairs every (steps)",
    "start.run": "Starts from", "start.step": "At step", "start.data": "Rows to train",
    "start.unchecked": "Started without the data check",
}
CHOICES = {
    "model.base_format": runconfig.BASE_FORMAT_CHOICES, "data.long_sessions": runconfig.LONG_SESSION_CHOICES,
    "data.detect": {"head": "First rows of each file", "all": "Whole file"},
    "data.duplicates": {"keep": "Kept", "drop": "Left out"},
    "lora.targets": runconfig.TARGET_CHOICES, "train.schedule": runconfig.SCHEDULE_CHOICES,
    "memory.loss": runconfig.LOSS_CHOICES, "memory.keep_blocks": {"auto": "Auto"},
    "gpus.mode": runconfig.GPU_MODE_CHOICES, "gpus.balance": runconfig.BALANCE_CHOICES,
    "start.run": {"": "Base model"}, "start.data": {"all": "All rows", "new": "Only new rows"},
}
# Where things are, not what is done: never a difference. (model.path counts, and so do data files: see _paths_apart.)
NOT_COMPARED = ("name", "output_dir", "model.prepared_dir", "export.llama_cpp_dir")


@dataclass
class Run:
    """What the tab needs of one run folder."""

    path: str
    name: str
    readable: bool = False  # status.json could be read
    state: str = "none"
    step: int = 0
    steps: int = 0
    steps_per_epoch: int = 0
    points: list[tuple[int, float]] = field(default_factory=list)  # [(step, held-out loss)], finite only, by step
    last: float | None = None  # the latest measurement, which may be NaN or infinite
    not_numbers: int = 0  # measurements left off the chart
    key: str | None = None  # held_out_key of its data
    fingerprint: str | None = None
    nothing_held_out: bool = False
    config: dict | None = None

    @property
    def best(self) -> tuple[int, float] | None:
        return min(self.points, key=lambda p: p[1]) if self.points else None


# ------------------------------------------------------------------------------------------------------------------
# Reading a run
# ------------------------------------------------------------------------------------------------------------------

def _int(v: Any) -> int:
    try:
        return int(v)
    except (TypeError, ValueError, OverflowError):
        return 0


def _memo(memo: dict, what: str, path: Path, read: Callable[[], Any], *, keep_none: bool = False) -> Any:
    """`read()`, again only when `path` was replaced or changed (None when it is not there). The page looks every few
    seconds, and a finished run's files never change. A read that gave None is tried again (a file can be locked for a
    moment on Windows), unless `keep_none`."""
    try:
        info = path.stat()
    except OSError:
        return None
    stamp = (info.st_ino, info.st_mtime_ns, info.st_size)
    hit = memo.get((what, str(path)))
    if hit is None or hit[0] != stamp or (hit[1] is None and not keep_none):
        hit = memo[(what, str(path))] = (stamp, read())
    return hit[1]


def held_out_rows(status: dict) -> list[tuple[int, float]]:
    """status.json `held_out` as [(step, loss)] by step, NaN and infinity included."""
    out: dict[int, float] = {}
    rows = status.get("held_out")
    for row in rows if isinstance(rows, list) else []:
        try:
            out[int(row[0])] = float("nan") if row[1] is None else float(row[1])
        except (TypeError, ValueError, IndexError, KeyError, OverflowError):
            continue
    return sorted(out.items())


def read_config(job_dir: str | Path) -> dict | None:
    """The run's config.yaml as this version reads it, missing keys at their defaults. None when it cannot be read."""
    try:
        import yaml

        raw = yaml.safe_load((Path(job_dir) / CONFIG_FILE).read_text(encoding="utf-8"))
        cfg = rcfg.normalised(raw)
    except Exception:  # noqa: BLE001  (missing, half-written, not YAML)
        return None
    if cfg is not None:  # settings that are left out of a config at their default
        cfg["data"].setdefault("detect", rcfg.DataConfig.detect)
        cfg["data"].setdefault("duplicates", rcfg.DataConfig.duplicates)
        cfg["data"]["held_out"].setdefault("stable", rcfg.HeldOutConfig.stable)
        cfg.setdefault("start", dataclasses.asdict(rcfg.StartConfig()))
    return cfg


def load_run(path: str | Path, *, running: bool = False, started: float | None = None,
             memo: dict | None = None) -> Run:
    """One run folder, as far as it can be read; never raises for a run that is damaged or gone. `running` is whether
    this WebUI's training job is on it (a run started elsewhere is told by its folder's lock)."""
    job = Path(path)
    memo = {} if memo is None else memo
    out = Run(path=str(path), name=job.name)
    out.config = _memo(memo, "config", job / CONFIG_FILE, lambda: read_config(job))
    status = _memo(memo, "status", job / STATUS_FILE, lambda: read_json(job / STATUS_FILE))
    if status is None:
        return out
    out.readable = True
    if not running and str(status.get("state")) in ACTIVE_STATES:
        running = is_held(job)
    out.state = display_state(status, running, started)
    out.step, out.steps = _int(status.get("step")), _int(status.get("steps"))
    out.steps_per_epoch = _int(status.get("steps_per_epoch"))
    rows = held_out_rows(status)
    out.points = [(s, v) for s, v in rows if math.isfinite(v)]
    out.not_numbers = len(rows) - len(out.points)
    out.last = rows[-1][1] if rows else None
    data = status.get("data") if isinstance(status.get("data"), dict) else {}
    out.fingerprint = str(data.get("fingerprint") or "") or None
    out.nothing_held_out = status.get("held_out_samples", data.get("held_out")) == 0
    if "held_out_key" in data:
        out.key = data["held_out_key"] or None
        out.nothing_held_out = out.key is None
    elif out.fingerprint and not out.nothing_held_out:  # a run made before status.json named it
        folder = job / "data_cache"
        out.key = _memo(memo, f"key {out.fingerprint}", folder,
                        lambda: cache.held_out_key(folder, out.fingerprint), keep_none=True)
    return out


# ------------------------------------------------------------------------------------------------------------------
# Which runs can be compared
# ------------------------------------------------------------------------------------------------------------------

def assign_slots(slots: dict[str, int], picked: list[str]) -> dict[str, int]:
    """A colour and dash number per picked run. A run keeps its number while it stays picked; a new one takes the
    lowest that is free."""
    out = {p: slots[p] for p in picked if p in slots}
    for p in picked:
        if p not in out:
            out[p] = min(set(range(len(picked) + MAX_RUNS)) - set(out.values()))
    return out


def place_runs(runs: list[Run]) -> tuple[Run | None, dict[str, str], dict[str, str]]:
    """(the run that sets the group, {path: why it is not on the chart}, {path: its held-out data in a few words}).
    `runs` in the order they were picked."""
    known = [r for r in runs if r.readable and not r.nothing_held_out and (r.key or r.fingerprint)]
    ref = known[0] if known else None
    off: dict[str, str] = {}
    words: dict[str, str] = {}
    # Fingerprints whose held-out set is known to be the group's, or another one: they settle a run whose key is lost
    same = {r.fingerprint for r in known if r is ref or (ref.key and r.key == ref.key)} - {None}
    other = {r.fingerprint for r in known if ref.key and r.key and r.key != ref.key} - {None}
    for r in runs:
        if not r.readable:
            off[r.path], words[r.path] = UNREADABLE, "Unknown"
        elif r.nothing_held_out:
            off[r.path], words[r.path] = NOTHING_HELD_OUT, "Nothing held out"
        elif not (r.key or r.fingerprint):
            off[r.path], words[r.path] = DATA_UNKNOWN, "Not checked"
        else:
            both = bool(r.key and ref.key)
            if r is ref or (r.key == ref.key if both else r.fingerprint in same):
                words[r.path] = "Sets the group" if r is ref else "Same"
                if not r.points:
                    off[r.path] = NO_LOSS
            elif both or r.fingerprint in other:
                words[r.path] = "Different"
                off[r.path] = f"Its held-out data is not the same as in {ref.name}, so the losses cannot be compared."
            else:
                words[r.path] = "Not checked"
                off[r.path] = (f"Whether it holds out the same data as {ref.name} cannot be checked (a data cache is "
                               f"gone), so it is kept off the chart.")
    return ref, off, words


# ------------------------------------------------------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------------------------------------------------------

def _flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def setting_text(key: str, value: Any) -> str:
    """One setting as the table shows it."""
    if key == "data.sources":
        return ", ".join(str(s.get("path") or "") + ("" if s.get("kind") in (None, "auto") else f" ({s['kind']})")
                         for s in value or []) or "none"
    if key == "start.run" and not value:
        return CHOICES[key][""]
    if key == "model.path":
        value = str(value or "").replace("\\", "/").rstrip("/")
    if value is None or value == "":
        return "not set"
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value) or "none"
    if isinstance(value, str):
        return CHOICES.get(key, {}).get(value, value)
    return format(value, ".12g") if isinstance(value, float) else str(value)


def _tail(path: Any, parts: int) -> str:
    """The last parts of a path written on any system."""
    return "/".join([p for p in re.split(r"[\\/]+", str(path or "")) if p][-parts:])


def _paths_apart(key: str, values: list[Any], *, apart: bool) -> list[Any]:
    """The files of a setting under their names only, or with as many folders in front as it takes to tell different
    files with the same name `apart` (june/train.jsonl, july/train.jsonl)."""
    def shortened(value: Any, n: int) -> Any:
        if key == "data.sources":
            return [{**s, "path": _tail(s.get("path"), n)} for s in value or []]
        return [_tail(p, n) for p in value or []] if key == "eval.pairs" else _tail(value, n)

    if not apart:
        return [shortened(v, 1) for v in values]
    whole = [shortened(v, 1000) for v in values]
    for n in range(1, 50):
        short = [shortened(v, n) for v in values]
        if all((short[i] == short[j]) == (whole[i] == whole[j]) for i in range(len(values)) for j in range(i)):
            return short
    return whole


def setting_differences(configs: list[dict], data_differs: bool = False) -> list[tuple[str, list[str]]]:
    """(label, one text per config) for every setting that is not the same in all `configs` (each as read_config
    gives it), in the config's own order. Empty when they agree. `data_differs`: the runs trained on other data, so
    data files of the same name are told apart by their folders (else the same file may just have moved)."""
    flat = [_flatten(c) for c in configs]
    keys = list(dict.fromkeys(k for f in flat for k in f))
    out = []
    for key in keys:
        if key in NOT_COMPARED:
            continue
        values = [f.get(key) for f in flat]
        if key in ("data.sources", "eval.probes", "eval.pairs", "start.run"):
            values = _paths_apart(key, values, apart=data_differs or key != "data.sources")
        texts = [setting_text(key, v) for v in values]
        if len(set(texts)) > 1:
            out.append((LABELS.get(key, key), texts))
    return out


def data_difference(runs: list[Run]) -> list[tuple[str, list[str]]]:
    """A row for the data as it was built, when runs differ in it: files of one name and path can have been replaced
    between two runs."""
    if len({r.fingerprint for r in runs} - {None}) < 2:
        return []
    return [("Data fingerprint", [(r.fingerprint or "not known")[:12] for r in runs])]


# ------------------------------------------------------------------------------------------------------------------
# Chart and texts
# ------------------------------------------------------------------------------------------------------------------

def loss_text(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.4f}" if math.isfinite(value) else "not a number"


def has_epochs(runs: list[Run]) -> bool:
    """Whether every run's steps can be counted in epochs (its status says how many steps an epoch has)."""
    return bool(runs) and all(r.steps_per_epoch > 0 for r in runs)


def chart_options(runs: list[Run], slots: dict[str, int], palette: dict[str, str], unit: str = "step") -> dict:
    """The held-out loss of `runs` (only comparable ones) over the step, or over the epoch with `unit` "epoch"."""
    axis = {"axisLine": {"lineStyle": {"color": palette["border"]}}, "axisLabel": {"color": palette["faint"]},
            "splitLine": {"lineStyle": {"color": palette["border"]}}, "nameTextStyle": {"color": palette["muted"]}}
    series = []
    for r in runs:
        slot = slots[r.path]
        colour, dash = palette[f"chart_{slot + 1}"], DASHES[slot][0]
        scale = r.steps_per_epoch if unit == "epoch" else 1
        series.append({
            "type": "line", "name": r.name,
            "data": [[round(s / scale, 3) if unit == "epoch" else s, round(v, 6)] for s, v in r.points],
            # a single point has no line: it needs a dot to be seen
            "symbol": "circle" if len(r.points) < 2 else "none", "symbolSize": 7,
            "lineStyle": {"width": 2, "color": colour, "type": dash}, "itemStyle": {"color": colour},
            "endLabel": {"show": True, "formatter": "{a}", "color": palette["muted"], "fontSize": 12, "width": 130,
                         "overflow": "truncate"},
            "labelLayout": {"moveOverlap": "shiftY"},
        })
    return {
        "animation": False, "backgroundColor": "transparent", "textStyle": {"color": palette["muted"]},
        "grid": {"left": 52, "right": 150, "top": 40, "bottom": 40},
        "legend": {"top": 0, "type": "scroll", "itemWidth": 40,
                   "textStyle": {"color": palette["text"], "fontSize": 12}},
        "tooltip": {"trigger": "axis", "backgroundColor": palette["surface"], "borderColor": palette["border"],
                    "textStyle": {"color": palette["text"]}},
        "xAxis": {"type": "value", "name": "epoch (approximate)" if unit == "epoch" else "step",
                  "nameLocation": "middle", "nameGap": 26, "min": 0, **axis},
        "yAxis": {"type": "value", "scale": True, **axis},
        "series": series,
    }


# ------------------------------------------------------------------------------------------------------------------
# The tab
# ------------------------------------------------------------------------------------------------------------------

def _swatch(colour: str, dash: str) -> None:
    """A piece of the run's line, colour and dash, beside its name."""
    with ui.element("svg").props('width="32" height="8" aria-hidden="true"').classes("shrink-0"):
        ui.element("line").props(f'x1="0" y1="4" x2="32" y2="4" stroke="{colour}" stroke-width="2" '
                                 f'stroke-dasharray="{dash}"')


def _run_name(r: Run, slot: int, palette: dict[str, str]) -> None:
    with ui.row().classes("items-center gap-2 no-wrap"):
        _swatch(palette[f"chart_{slot + 1}"], DASHES[slot][1])
        ui.label(r.name).classes("rulz-mono whitespace-nowrap")  # (a narrow window scrolls the table instead)


def _grid(columns: str):
    """A table as a grid that scrolls sideways when the window is narrow."""
    with ui.element("div").classes("w-full").style("overflow-x: auto"):
        return ui.element("div").style(f"display: grid; grid-template-columns: {columns}; gap: 6px 20px; "
                                       "align-items: center")


def build_section(st, look: PageLook) -> None:
    """The Runs tab's content, inside its tab panel."""
    memo: dict = {}
    view: dict[str, Any] = {"slots": {}, "runs": [], "shown": None, "unit": "step"}

    def run_options() -> dict[str, str]:
        return {r["path"]: r["name"] for r in list_runs(st.output_root())}

    ui.add_css(PICK_CSS)
    options = run_options()
    with card("Runs to compare", "stacked_line_chart",
              "Pick 2 to 5 runs. The first one picked sets which held-out data the chart is about."):
        pick = ui.select(options, label="Runs", value=[], multiple=True) \
            .props(f"outlined dense use-chips max-values={MAX_RUNS}").classes("rz-runs-pick w-full").mark("runs-pick")
        hint = ui.label("").classes("rz-hint").mark("runs-hint")

    with ui.column().classes("w-full gap-4") as body:
        with card("Held-out loss", "fact_check", "Only runs measured on the same held-out data share the chart."):
            unit_sel = ui.toggle({"step": "Steps", "epoch": "Epochs"}, value="step") \
                .props("dense no-caps unelevated").mark("runs-unit")
            chart = ui.echart(chart_options([], {}, look.palette)).classes("w-full").style("height: 320px") \
                .mark("runs-chart")
            chart_note = ui.label("").classes("rz-hint")
            off_box = ui.column().classes("w-full gap-1").mark("runs-off")
        with card("Results", "table_rows"):
            results_box = ui.column().classes("w-full gap-2").mark("runs-results")
        with card("Settings that differ", "tune", "Run names, output folders and other paths are not compared."):
            settings_box = ui.column().classes("w-full gap-2").mark("runs-settings")
    body.set_visibility(False)

    def picked() -> list[str]:
        return list(pick.value or [])[:MAX_RUNS]

    def render() -> None:
        slots = view["slots"]
        runs: list[Run] = [r for r in view["runs"] if r.path in slots]  # (one just taken off may still be read)
        palette = look.palette
        _, off, words = place_runs(runs)
        shown = [r for r in runs if r.path not in off]
        epochs = has_epochs(shown)
        unit = view["unit"] if epochs else "step"
        unit_sel.set_visibility(epochs)
        chart.options.clear()
        chart.options.update(chart_options(shown, slots, palette, unit))
        chart.update()
        chart.set_visibility(bool(shown))
        notes = []
        if unit == "epoch":
            notes.append("Epochs are worked out from the steps in each run's first epoch, so they are approximate.")
        notes += [f"{r.name}: {r.not_numbers} held-out measurement{'' if r.not_numbers == 1 else 's'} not a number, "
                  "not drawn." for r in shown if r.not_numbers]
        chart_note.set_text(" ".join(notes))
        chart_note.set_visibility(bool(notes))

        off_box.clear()
        with off_box:
            if off:
                ui.label("Not on the chart").classes("text-sm font-medium")
                for r in runs:
                    if r.path in off:
                        with ui.row().classes("items-center gap-2 w-full"):
                            _run_name(r, slots[r.path], palette)
                            ui.label(off[r.path]).classes("text-sm rulz-muted")

        results_box.clear()
        with results_box, _grid("repeat(7, auto)"):
            for head in ("Run", "State", "Best held-out loss", "At step", "Last held-out loss", "Steps done",
                         "Held-out data"):
                ui.label(head).classes("rz-hint")
            for r in runs:
                _run_name(r, slots[r.path], palette)
                word, icon, tone = STATUS.get(r.state, STATUS["none"]) if r.readable \
                    else ("Cannot be read", "error", "danger")
                with ui.row().classes(f"rz-status {tone} items-center gap-1 no-wrap"):
                    ui.icon(icon).classes("text-base")
                    ui.label(word)
                best = r.best
                for text in (loss_text(best[1] if best else None), str(best[0]) if best else "-", loss_text(r.last),
                             (f"{r.step} of {r.steps}" if r.steps else str(r.step)) if r.readable else "-",
                             words[r.path]):
                    ui.label(text).classes("text-sm rz-num whitespace-nowrap")

        settings_box.clear()
        with settings_box:
            readable = [r for r in runs if r.config is not None]
            for r in runs:
                if r.config is None:
                    ui.label(f"The settings of {r.name} cannot be read (config.yaml).").classes("text-sm rz-warn")
            if len(readable) < 2:
                ui.label("At least two runs with readable settings are needed.").classes("rz-hint")
                return
            data = data_difference(readable)
            rows = data + setting_differences([r.config for r in readable], bool(data))
            if not rows:
                ui.label("The settings of these runs are the same.").classes("text-sm")
                return
            with _grid(f"minmax(160px, auto) repeat({len(readable)}, minmax(max-content, 1fr))"):
                ui.label("Setting").classes("rz-hint")
                for r in readable:
                    _run_name(r, slots[r.path], palette)
                for label, texts in rows:
                    ui.label(label).classes("text-sm rulz-muted")
                    for text in texts:
                        ui.label(text).classes("text-sm rz-num").style("max-width: 320px; word-break: break-word")

    async def refresh() -> None:
        """Read the picked runs again and redraw when something changed."""
        paths = picked()
        view["slots"] = assign_slots(view["slots"], paths)
        if len(paths) < 2:
            view["runs"], view["shown"] = [], None
            body.set_visibility(False)
            if not pick.options:
                hint.set_text("No runs in the output folder yet. Start a run on the Train page.")
            else:
                hint.set_text("Pick one more run." if paths else "Pick at least two runs.")
            return
        hint.set_text("")
        ours = st.jobs.current_job_dir() if st.jobs.is_running() else None
        started = (st.jobs.record() or {}).get("started") if ours is not None else None
        runs = await run.io_bound(lambda: [load_run(p, running=Path(p) == ours,
                                                    started=started if Path(p) == ours else None, memo=memo)
                                           for p in paths])
        if runs is None or paths != picked():  # shutting down, or the choice changed while the files were read
            return
        shown = repr((runs, view["slots"]))  # repr: a NaN loss is not equal to itself
        view["runs"] = runs
        body.set_visibility(True)
        if shown != view["shown"]:
            view["shown"] = shown
            render()

    async def tick() -> None:
        found = await run.io_bound(run_options)
        if found is None:
            return
        for p in picked():  # a picked run that was deleted stays picked, and is listed as unreadable
            found.setdefault(p, Path(p).name)
        if found != pick.options:
            pick.set_options(found, value=picked())
        await refresh()

    def set_unit(e) -> None:
        view["unit"] = e.value
        if view["runs"]:
            render()

    def repaint(_light: bool) -> None:
        if view["runs"]:
            render()

    hint.set_text("Pick at least two runs." if options
                  else "No runs in the output folder yet. Start a run on the Train page.")
    pick.on_value_change(refresh)
    unit_sel.on_value_change(set_unit)
    look.on_change(repaint)
    ui.timer(POLL_SECONDS, tick)
