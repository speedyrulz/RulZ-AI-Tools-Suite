"""Data page: the model (for its tokenizer), the data sources and how they are cut, and **Check data**.

Check data runs `python -m rulzllm.prepare <cfg> --out report.json` (the tokenizer only: no weights, no GPU, so it can
run while another run trains) and shows what the data layer made of the files: rows read, refused by reason, kept, cut,
dropped, the train / held-out split, repeated rows, how many assistant turns will be trained, and a length histogram
with the max_tokens line. The same run writes every sample as text (--inspect), which the card shows below
(inspect_view).
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from nicegui import ui

from rulzllm.data import history as hist
from rulzllm.prepare import unmatched_ids

from . import runconfig, start_view, state
from .frame import frame, notify_error, notify_ok
from .inspect_view import InspectView, note, reason_text, source_labels
from .jobs import check_dir, tail_lines
from .theme import button, focus_later
from .widgets import bound_fields, card, file_input, folder_input, page_title, show_error

MAX_LOG_LINES = 12
# the form fields a check's samples depend on: the model (its tokenizer) and the data settings
DATA_FIELDS = ("model_path", "model_revision", "sources", "max_tokens", "long_sessions", "held_out_every",
               "held_out_ids", "text_window", "text_overlap", "drop_duplicates", "held_out_stable",
               "start_run", "start_step", "start_data", "start_unchecked")  # an earlier run's history splits its data
PARTS_HINT = ("A session over the limit becomes several samples. The first is the same as with Cut. Each later one has "
              "the start of the session, the question being answered and the next turns, but not what came between. "
              "This means more steps and a longer epoch, so try 1 epoch first. The held-out loss uses first parts "
              "only, so it compares with a Cut run. A chat export from LLM Suite has a row for each rated reply, "
              "so the later samples of a row train only that reply and the tool calls that led to it.")
COPIES_HINT = ("An exact copy has the same messages and tools (or the same text) as an earlier row, and no new task "
               "ID. The title, rating, file and line do not count. Off: copies are trained too, and Check data only "
               "counts them. On: only the first is used. This also covers samples that come out the same, such as long "
               "chats cut to the same start.")
STABLE_HINT = ("All rows of a chat or session go to the same side of the held-out split, and with a few dozen "
               "chats or more nearly all stay there when you export again. Recommended for chat exports. It holds out other rows than before, so "
               "the held-out loss does not compare with runs made with it off, such as your earlier ones.")


def progress_lines(text: str, lines: int = MAX_LOG_LINES) -> str:
    """The progress and error lines of the prepare command's output: everything from the line where it prints the
    report JSON on is dropped (the report cards show it), then the last `lines` lines are kept."""
    kept = []
    for ln in (text or "").splitlines():
        if ln.startswith("{"):
            break
        kept.append(ln)
    return "\n".join(kept[-lines:])


def fmt_int(v: Any) -> str:
    try:
        return f"{int(v):,}"
    except (TypeError, ValueError):
        return "-"


def report_numbers(report: dict | None) -> dict[str, Any]:
    """The Data page's figures from a `rulzllm.prepare` report (`{settings, sources, total, held_out, fingerprint}`):
    the counts, the refusals by reason (readable), the assistant-turn and token totals, the length statistics. Missing
    parts give zeros, so a report from another version still shows."""
    total = (report or {}).get("total") or {}
    turns, tokens = total.get("turns") or {}, total.get("tokens") or {}
    refused = total.get("refused") or {}
    hist = total.get("histogram") or {}
    return {
        "read": int(total.get("read") or 0), "kept": int(total.get("kept") or 0),
        "refused_total": sum(int(v) for v in refused.values()),
        "refused": [(reason_text(k), int(v), k) for k, v in sorted(refused.items(), key=lambda kv: -int(kv[1]))],
        "cut": int(total.get("cut") or 0) + int(total.get("middle_dropped") or 0),
        "dropped": int(total.get("dropped") or 0),
        "train": int(total.get("train") or 0), "held_out": int(total.get("held_out") or 0),
        "turns_total": int(turns.get("total") or 0), "turns_trained": int(turns.get("trained") or 0),
        "turns_unstable": int(turns.get("not_prefix_stable") or 0), "turns_cut_off": int(turns.get("cut_off") or 0),
        "tokens_trained": int(tokens.get("trained") or 0), "tokens_total": int(tokens.get("total") or 0),
        "lengths": total.get("lengths") or {}, "limit": int(hist.get("limit") or 0),
        "over_limit": int(hist.get("over_limit") or 0),
        "fingerprint": str((report or {}).get("fingerprint") or ""),
    }


def step_shape_of(report: dict | None) -> dict | None:
    """The report's `step_shape` ({steps, samples_per_step_mean, one_sample_steps, warning}), wherever the data check
    put it (top level or under `total`); None for a report from 0.1.0 or one made without a step plan."""
    for holder in (report or {}, (report or {}).get("total") or {}):
        shape = holder.get("step_shape") if isinstance(holder, dict) else None
        if isinstance(shape, dict) and shape:
            return shape
    return None


def step_shape_lines(shape: dict | None, *, from_check: bool = False) -> list[str]:
    """The step shape as plain lines: how many steps, how many samples a step holds on average, how many steps hold
    one sample (the second card of Two copies waits then). Fields that are missing are left out."""
    if not shape:
        return []
    bits = []
    try:
        if shape.get("steps") is not None:
            bits.append(f"{int(shape['steps']):,} steps")
        if shape.get("samples_per_step_mean") is not None:
            bits.append(f"{float(shape['samples_per_step_mean']):.1f} samples a step on average")
        if shape.get("one_sample_steps") is not None:
            bits.append(f"{int(shape['one_sample_steps']):,} steps hold a single sample")
    except (TypeError, ValueError):
        return []
    if not bits:
        return []
    return [("From the last data check: " if from_check else "") + ", ".join(bits) + "."]


def _tokens_text(n: int) -> str:
    return f"{n / 1e6:.1f}M" if n >= 100_000 else f"{n:,}"


def _count(n: int, one: str) -> str:
    return f"{n:,} {one}" if n == 1 else f"{n:,} {one}s"


def parts_of(report: dict | None) -> dict | None:
    """The report's `total.parts` (rulzllm.data.report): there only when conversations are split into parts."""
    parts = ((report or {}).get("total") or {}).get("parts")
    return parts if isinstance(parts, dict) else None


def parts_lines(report: dict | None) -> list[str]:
    """What splitting long sessions into parts did: the samples it added, what they do to an epoch, and what of them is
    not used. Empty when nothing is split into parts."""
    parts = parts_of(report)
    if parts is None:
        return []
    n = {k: int(parts.get(k) or 0) for k in ("samples", "sessions", "held_out_sessions", "repeats")}
    if n["samples"]:
        line = f"Later parts: {_count(n['samples'], 'sample')} from {_count(n['sessions'], 'session')}."
        shape = step_shape_of(report) or {}
        if shape.get("steps_without_parts") is not None:
            line += (f" An epoch has {int(shape['steps']):,} steps instead of {int(shape['steps_without_parts']):,} "
                     f"and {_tokens_text(int(shape['tokens']))} tokens instead of "
                     f"{_tokens_text(int(shape['tokens_without_parts']))}.")
    else:
        line = "Later parts: none, so an epoch is the same as with Cut."
    lines = [line]
    if n["held_out_sessions"]:
        lines.append(f"{_count(n['held_out_sessions'], 'held-out session')}: "
                     f"{'its' if n['held_out_sessions'] == 1 else 'their'} later turns are not used.")
    if n["repeats"]:
        lines.append(f"{_count(n['repeats'], 'repeated part')} left out.")
    return lines


def _duplicates_of(report: dict | None) -> dict | None:
    """The report's `duplicates` block (rulzllm.data.report); None in a report from before 0.14.0."""
    found = (report or {}).get("duplicates")
    return found if isinstance(found, dict) else None


def duplicate_lines(report: dict | None) -> list[tuple[str, str]]:
    """What the check found more than once, as (icon, line): how many samples "Leave out exact copies" would leave out
    (or did), rows that share an ID but not their content, and chats with rows on both sides of the split. Empty for a
    report that does not say."""
    found = _duplicates_of(report)
    if found is None:
        return []
    n = {k: int(found.get(k) or 0) for k in ("samples", "copies", "across_sources", "same", "versions", "split_chats")}
    drop = found.get("rule") == "drop"
    split = (report or {}).get("held_out") or {}
    by_chat = bool(split.get("by_chat"))
    out: list[tuple[str, str]] = []
    said = []
    if n["copies"]:
        line = "1 row is an exact copy" if n["copies"] == 1 else f"{n['copies']:,} rows are exact copies"
        line += " of an earlier row"
        if n["across_sources"]:
            line += (", from another data source" if n["copies"] == 1
                     else f", {n['across_sources']:,} of them from another data source")
        said.append(line + ".")
    if n["same"]:
        said.append(("1 sample is the same as an earlier one although its row differs"
                     if n["same"] == 1 else
                     f"{n['same']:,} samples are the same as an earlier one although their rows differ")
                    + ", for example a long chat cut to the same start.")
    if not n["samples"]:
        said.append("\"Leave out exact copies\" is on. No sample repeats an earlier one, so nothing was left out."
                    if drop else
                    "No sample repeats an earlier one, so \"Leave out exact copies\" would remove nothing.")
    elif drop:
        said.append(f"\"Leave out exact copies\" is on: {_count(n['samples'], 'sample')} "
                    f"{'was' if n['samples'] == 1 else 'were'} left out, and the first of each is used.")
        if parts_of(report) is not None:
            said.append("Later turns of a long session that stand nowhere else are still used.")
    else:
        said.append(f"{'It is' if n['samples'] == 1 else 'They are'} trained or held out like any other. \"Leave out "
                    f"exact copies\" would remove {_count(n['samples'], 'sample')}.")
    out.append(("content_copy", " ".join(said)))
    if n["versions"]:
        out.append(("history", ("1 row has the same ID as an earlier row but other content"
                                if n["versions"] == 1 else
                                f"{n['versions']:,} rows have the same ID as an earlier row but other content")
                    + ", for example a session that went on after an earlier export. A row is never left out because "
                      "of its ID."))
    if n["split_chats"]:
        one = n["split_chats"] == 1
        line = (f"{n['split_chats']:,} chat{'' if one else 's'} or session{'' if one else 's'} "
                f"{'has' if one else 'have'} rows both in training and held out")
        if by_chat:
            line = (f"\"Keep chats together\" is on, but {line}: too much of the data shares text to keep "
                    f"{'it' if one else 'them'} apart. The held-out loss looks better than it is.")
        else:
            line += ", so the held-out loss looks better than it is. " + (
                "All rows belong to one chat or share text, so \"Keep chats together\" would hold nothing out: add "
                "other chats to get a held-out loss you can trust." if found.get("all_linked") else
                "\"Keep chats together\" fixes this.")
        out.append(("warning", line))
    total = (report or {}).get("total") or {}
    train, held = (int(total.get(k) or 0) for k in ("train", "held_out"))
    if by_chat and train and not held and int(split.get("every") or 0):
        out.append(("warning", "Nothing is held out: with \"Keep chats together\" on, all rows belong to one chat or "
                               "share text, so none can be kept apart. There is no held-out loss, and with it no best "
                               "checkpoint or early stop. Add other chats to get one."))
    elif by_chat and held > train:
        out.append(("warning", f"More is held out ({held:,}) than trained ({train:,}): with \"Keep chats together\" "
                               "on, one large chat, or chats that share text, are held out whole."))
    return out


def duplicate_examples(report: dict | None) -> list[str]:
    """Where the repeats of `duplicate_lines` are, one line each (the report lists up to 20 of each kind). The names
    are the user's: for text nodes only."""
    examples = (_duplicates_of(report) or {}).get("examples")
    if not isinstance(examples, dict):
        return []
    sources = (report or {}).get("sources") or []
    labels = source_labels({"sources": sources})

    def where(spot: list) -> str:
        source, at = spot
        if isinstance(at, str):  # a text document
            return at
        unit = "row" if labels[source].lower().endswith(".json") else "line"  # (a JSON array counts rows)
        return f"{labels[source]} {unit} {at}"

    lines = []
    for kind, text in (("copies", "{} is a copy of {}"), ("same", "{} gives the same sample as {}"),
                       ("versions", "{} has the same ID as {} but other content")):
        for first, later in examples.get(kind) or []:
            lines.append(text.format(where(later), where(first)))
    return lines


def task_row_lines(report: dict | None) -> list[str]:
    """A line per source read as RE sessions only because a task id turned up after the rows that decide the format."""
    lines = []
    for s in (report or {}).get("sources") or []:
        if s.get("first_task_row") and s.get("kind") == "re":
            name = Path(str(s.get("file") or s.get("path") or "")).name
            lines.append(f"Task IDs first appear at row {s['first_task_row']} of {name}, so it is read as RE sessions.")
    return lines


def _data_part(raw: dict) -> tuple:
    """What a check depends on; not data.detect, which is no form field: a check from before it was written is not one
    whose settings the user changed."""
    model, data = raw.get("model") or {}, dict(raw.get("data") or {})
    data.pop("detect", None)
    return model.get("path"), model.get("revision"), data, raw.get("start")


def data_settings_changed(form: dict, checked: dict) -> bool:
    """Whether the form's model or data settings differ from `checked`, the config a data check ran on."""
    try:
        now = runconfig.to_raw({**runconfig.form_defaults(""), **{k: form[k] for k in DATA_FIELDS if k in form}}, ".")
    except runconfig.FormError:
        return True
    return _data_part(now) != _data_part(checked)


def checked_config(work: Path) -> dict | None:
    try:
        raw = yaml.safe_load((work / "config.yaml").read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        return None
    return raw if isinstance(raw, dict) else None


def histogram_options(report: dict | None, palette: dict[str, str]) -> dict:
    """A bar chart of the whole-row lengths (before any cut) with a dashed line at the max_tokens limit."""
    hist = ((report or {}).get("total") or {}).get("histogram") or {}
    buckets = hist.get("buckets") or []
    limit = hist.get("limit")
    cats, counts, limit_cat = [], [], None
    for b in buckets:
        hi = b.get("to")
        cats.append(f"{int(hi):,}" if hi is not None else f"over {int(b.get('from') or 0):,}")
        counts.append(int(b.get("count") or 0))
        if hi is not None and limit is not None and int(hi) == int(limit):
            limit_cat = cats[-1]
    axis = {"axisLine": {"lineStyle": {"color": palette["border"]}}, "axisLabel": {"color": palette["faint"]},
            "splitLine": {"lineStyle": {"color": palette["border"]}}, "nameTextStyle": {"color": palette["muted"]}}
    series: dict[str, Any] = {"type": "bar", "data": counts, "itemStyle": {"color": palette["muted"]}}
    if limit_cat is not None:
        series["markLine"] = {"silent": True, "symbol": "none",
                              "lineStyle": {"color": palette["accent"], "type": "dashed", "width": 1.5},
                              "label": {"color": palette["accent"], "formatter": f"Longest sample {int(limit):,}"},
                              "data": [{"xAxis": limit_cat}]}
    return {
        "animation": False, "backgroundColor": "transparent", "textStyle": {"color": palette["muted"]},
        "grid": {"left": 44, "right": 16, "top": 24, "bottom": 52},
        "tooltip": {"trigger": "axis", "backgroundColor": palette["surface"], "borderColor": palette["border"],
                    "textStyle": {"color": palette["text"]}},
        "xAxis": {"type": "category", "data": cats, "name": "tokens in the whole row (up to)", "nameLocation": "middle",
                  "nameGap": 36, **axis, "axisLabel": {"color": palette["faint"], "rotate": 25}},
        "yAxis": {"type": "value", "name": "rows", **axis},
        "series": [series],
    }


def fmt_when(path: Path) -> str:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).strftime("%H:%M")
    except OSError:
        return ""


def metric(label: str, value: str, hint: str = "") -> None:
    with ui.column().classes("rz-metric gap-0"):
        ui.label(label).classes("k")
        ui.label(value).classes("v")
        if hint:
            ui.label(hint).classes("rz-hint")


def rows_over(over: Any, limit: Any) -> str:
    return f"{fmt_int(over)} row{'' if over == 1 else 's'} over the limit of {fmt_int(limit)}"


def render_report(box: ui.element, report: dict | None, palette: dict[str, str], chart_holder: dict) -> None:
    """Fill `box` with the report's figures and histogram."""
    box.clear()
    n = report_numbers(report)
    split = parts_of(report) is not None
    with box:
        with ui.row().classes("w-full gap-3"):
            metric("Rows read", fmt_int(n["read"]))
            earlier = any(key in (hist.OUT_TRAINED, hist.OUT_MIXED) for _text, _count, key in n["refused"])
            metric("Refused", fmt_int(n["refused_total"]), "with rows left out for the earlier run" if earlier else "")
            metric("Kept", fmt_int(n["kept"]))
            metric("Cut", fmt_int(n["cut"]), "longer than the limit: split into parts" if split
                   else "ended at the last answer that fits")
            metric("Dropped", fmt_int(n["dropped"]), "too long to use")
            metric("Train", fmt_int(n["train"]))
            metric("Held out", fmt_int(n["held_out"]))
        continued, nothing = start_view.data_lines(report)
        for line in continued:
            note(line, "history").mark("start-data")
        if nothing:
            note(nothing, "warning", "rz-warn").mark("start-nothing-held-out")
        for line in parts_lines(report):
            note(line, "call_split")
        for icon, line in duplicate_lines(report):
            note(line, icon, "rz-warn" if icon == "warning" else "")
        examples = duplicate_examples(report)
        if examples:
            with ui.expansion("Show the repeated rows", icon="list").classes("w-full").mark("duplicate-rows"):
                with ui.element("div").classes("rz-well w-full").style("max-height: 240px; overflow: auto") \
                        .props('tabindex=0 role=region aria-label="Repeated rows"'):
                    ui.label("\n".join(examples))
        if n["refused"]:
            ui.label("Refused rows, by reason").classes("rz-card-title")
            for text, count, _key in n["refused"]:
                ui.label(f"{fmt_int(count)}  {text}").classes("text-sm rz-num")
        unmatched = unmatched_ids(report or {})
        if unmatched:
            ui.label(unmatched + ".").classes("text-sm rz-warn").mark("held-out-unmatched")
        ui.label("Assistant turns").classes("rz-card-title")
        with ui.row().classes("w-full gap-3"):
            metric("Trained", fmt_int(n["turns_trained"]), f"of {fmt_int(n['turns_total'])}")
            metric("Not prefix-stable", fmt_int(n["turns_unstable"]),
                   "the template renders them differently once later turns follow: left untrained")
            metric("Cut off", fmt_int(n["turns_cut_off"]),
                   "too long for any part, in a repeated part, in a held-out session, or an earlier reply in a chat "
                   "export" if split
                   else "after the cut")
            metric("Trained tokens", fmt_int(n["tokens_trained"]), f"of {fmt_int(n['tokens_total'])} in the samples")
        lengths = n["lengths"]
        if lengths:
            ui.label("Sample lengths (tokens): min {}, median {}, 90th percentile {}, max {}; {}".format(
                *(fmt_int(lengths.get(k)) for k in ("min", "median", "p90", "max")),
                rows_over(n["over_limit"], n["limit"]))).classes("text-sm rz-num")
        shape = step_shape_of(report)
        if shape:
            ui.label("Steps").classes("rz-card-title")
            with ui.row().classes("w-full gap-3"):
                metric("Steps", fmt_int(shape.get("steps")))
                mean = shape.get("samples_per_step_mean")
                metric("Samples per step", "-" if mean is None else f"{float(mean):.1f}", "on average")
                metric("One-sample steps", fmt_int(shape.get("one_sample_steps")),
                       "a second card has nothing to do in these")
            if shape.get("warning"):
                with ui.row().classes("items-start gap-2 no-wrap"):
                    ui.icon("warning").classes("text-base rz-warn")
                    ui.label(str(shape["warning"])).classes("text-sm")
        chart_holder["chart"] = ui.echart(histogram_options(report, palette)).classes("w-full").style("height: 260px")
        sources = (report or {}).get("sources") or []
        if len(sources) > 1:
            ui.label("By source").classes("rz-card-title")
            for s in sources:
                ui.label(f"{s.get('file') or s.get('path')} ({s.get('kind')}): read {fmt_int(s.get('read'))}, "
                         f"kept {fmt_int(s.get('kept'))}, train {fmt_int(s.get('train'))}, "
                         f"held out {fmt_int(s.get('held_out'))}").classes("text-sm rulz-mono")
        if n["fingerprint"]:
            ui.label(f"Data fingerprint {n['fingerprint'][:16]}: a resume refuses a run whose data changed.") \
                .classes("rz-hint")
        for line in task_row_lines(report):
            note(line)


def show_problem(problem: runconfig.ConfigProblem | None, registry: dict[str, ui.element]) -> bool:
    """Clear every field's error, then show `problem` next to the field it names (and as a message). True when there
    was a problem."""
    for el in registry.values():
        if hasattr(el, "_props") and "error" in el._props:  # noqa: SLF001
            show_error(el, None)
    if problem is None:
        return False
    el = registry.get(problem.field) if problem.field else None
    if el is not None:
        show_error(el, problem.message)
    notify_error(problem.message)
    return True


def build() -> None:
    st = state.get()
    form = st.form
    form["output_root"] = str(st.output_root())
    registry: dict[str, ui.element] = {}
    holder: dict[str, Any] = {}
    with frame("data") as look:
        page_title("Data", "Choose the model and the files to train on, then check what the trainer will make of them.")
        text, number, select, switch = bound_fields(form, lambda: None, registry)

        with card("Model", "psychology", "Only its tokenizer and chat template are read here; no weights are loaded."):
            model = folder_input("Model", form.get("model_path", ""), title="Choose the model folder",
                                 hint="A Hugging Face repo id (Qwen/Qwen3-8B) or a folder with config.json and "
                                      "the weights.")
            model.on_value_change(lambda e: form.__setitem__("model_path", e.value))
            registry["model_path"] = model
            text("Revision (optional)", "model_revision", "Pin a Hugging Face commit; a resume then refuses another.",
                 mono=True)

        with card("Data sources", "folder_copy", "Files or folders of sessions (RE), chats, writing or plain text. "
                                                   "Kind auto reads each file's shape.") as sources_card:
            fields: list[ui.element] = []  # the path field of each source row

            @ui.refreshable
            def source_rows() -> None:
                sources = form.setdefault("sources", [{"path": "", "kind": "auto"}])
                fields.clear()
                for i, src in enumerate(sources):
                    with ui.row().classes("w-full items-start no-wrap gap-2"):
                        field = file_input("File or folder", src.get("path", ""), title="Choose a data file or folder")
                        field.on_value_change(lambda e, s=src: s.__setitem__("path", e.value))
                        ui.select(runconfig.KIND_CHOICES, label="Kind", value=src.get("kind", "auto"),
                                  on_change=lambda e, s=src: s.__setitem__("kind", e.value)) \
                            .props("outlined dense").classes("w-36")
                        if i == 0:
                            registry["sources"] = field
                        fields.append(field)
                        ui.button(icon="delete", on_click=lambda _e, idx=i: remove(idx), color=None) \
                            .props('flat round dense aria-label="Remove this source"').classes("rz-icon-btn") \
                            .tooltip("Remove this source")

            async def remove(idx: int) -> None:
                if len(form["sources"]) > 1:
                    form["sources"].pop(idx)
                else:
                    form["sources"] = [{"path": "", "kind": "auto"}]
                await source_rows.refresh()
                with sources_card:  # the button pressed went with its row
                    focus_later(fields[min(idx, len(fields) - 1)])  # the row that took its place

            def add() -> None:
                form["sources"].append({"path": "", "kind": "auto"})
                source_rows.refresh()

            source_rows()
            button("Add a source", icon="add", on_click=add)

        with card("Length and held-out split", "content_cut"):
            with ui.row().classes("w-full gap-3 items-start"):
                with ui.column().classes("w-56"):
                    number("Longest sample (tokens)", "max_tokens", minimum=256, integer=True,
                           hint="16384 fits an 8B model on a 16 GB card.")
                with ui.column().classes("w-72"):
                    select("Longer sessions", "long_sessions", runconfig.LONG_SESSION_CHOICES)
                with ui.column().classes("w-56"):
                    number("Hold out one in", "held_out_every", minimum=0, integer=True,
                           hint="0 holds none out. RE sessions are held out by task, so a task is never split.")
            if continued := str(form.get("start_run") or "").strip():
                name = start_view.run_name(continued)
                ui.label(f"This run continues from {name} (Train page): what {name} trained or held out stays on its "
                         "side. These settings only split the new rows.").classes("rz-hint").mark("start-split")
            ui.label(PARTS_HINT).classes("rz-hint").mark("parts-hint") \
                .bind_visibility_from(form, "long_sessions", backward=lambda v: v == "parts")
            text("Held-out ids (optional)", "held_out_ids", "Sample ids to hold out as well, separated by commas.",
                 mono=True)
            with ui.row().classes("w-full gap-3 items-start"):
                for label, key, hint in (("Leave out exact copies", "drop_duplicates", COPIES_HINT),
                                         ("Keep chats together", "held_out_stable", STABLE_HINT)):
                    with ui.column().classes("flex-1 gap-0").style("min-width: 260px"):
                        switch(label, key).mark(key.replace("_", "-"))
                        ui.label(hint).classes("rz-hint")
            with ui.expansion("Plain-text windows", icon="notes").classes("w-full"):
                with ui.row().classes("w-full gap-3"):
                    with ui.column().classes("w-56"):
                        number("Window (tokens)", "text_window", minimum=1, integer=True)
                    with ui.column().classes("w-56"):
                        number("Overlap (tokens)", "text_overlap", minimum=0, integer=True)

        with card("Check data", "fact_check", "Reads the files with the model's tokenizer; takes a minute or two for "
                                              "a large export."):
            with ui.row().classes("items-center gap-3"):
                check_btn = button("Check data", icon="fact_check", kind="primary")
                button("Next: Train", icon="arrow_forward", on_click=lambda: ui.navigate.to("/train"))
            status = ui.label("").classes("text-sm")
            log_box = ui.element("div").classes("rz-well w-full").style("max-height: 200px; overflow: auto")
            with log_box:
                log_label = ui.label("")
            log_box.set_visibility(False)
            stale = note("The data settings changed since this check. The result and the samples below are from the "
                         "earlier settings. Check again to see the new ones.", "warning", "rz-warn").mark("check-stale")
            stale.set_visibility(False)
            report_box = ui.column().classes("w-full gap-3")
            samples_view = InspectView(lambda: st.prep.inspect_dir)

        def start_check() -> None:
            form["output_root"] = str(st.output_root())
            work = check_dir(st.output_root(), "data")
            text_yaml, problem = runconfig.check_config_text(form, work, llama_cpp_dir=st.settings.effective_llama_cpp_dir())
            if show_problem(problem, registry):
                return
            try:
                st.prep.start(work, text_yaml)
            except Exception as e:  # noqa: BLE001
                notify_error(e)
                return
            holder["shown"] = None
            report_box.clear()
            samples_view.clear()
            stale.set_visibility(False)
            notify_ok("Checking the data.")
            refresh()

        check_btn.on_click(start_check)

        def refresh() -> None:
            running = st.prep.is_running()
            check_btn.set_enabled(not running)
            work = st.prep.current_job_dir()
            if running:
                if holder.get("shown") is not None:  # started in another tab: these samples are about to go
                    holder["shown"] = None
                    samples_view.clear()
                stale.set_visibility(False)
                status.set_text("Checking the data...")
                log_box.set_visibility(True)
                log_label.set_text(start_view.plain(progress_lines(st.prep.tail(400))))
                return
            if work is None:
                status.set_text("")
                log_box.set_visibility(False)
                return
            report = st.prep.result()
            if report is not None:
                log_box.set_visibility(False)
                key = (str(work), (work / "report.json").stat().st_mtime if (work / "report.json").exists() else 0)
                if holder.get("shown") != key:
                    holder["shown"] = key
                    holder["checked"] = checked_config(work)
                    render_report(report_box, report, look.palette, holder)
                    samples_view.expect(work, report)
                checked = holder.get("checked")
                stale.set_visibility(checked is not None and data_settings_changed(form, checked))
                status.set_text("Result of the last check (" + fmt_when(work / "report.json") + "): this is what "
                                "the trainer makes of the files. Check again after changing the form.")
            else:
                last = progress_lines(tail_lines(Path(work) / st.prep.log_name, 400))
                status.set_text("The data check did not finish." if last else "")
                log_box.set_visibility(bool(last))
                log_label.set_text(start_view.plain(last))

        def on_look(_light: bool) -> None:
            chart = holder.get("chart")
            if chart is not None and st.prep.result() is not None:
                chart.options.update(histogram_options(st.prep.result(), look.palette))
                chart.update()

        async def tick() -> None:
            refresh()
            await samples_view.load()  # off the event loop; nothing to do unless a new result came in

        look.on_change(on_look)
        refresh()
        ui.timer(0.1, samples_view.load, once=True)  # after a reload the samples come back at once
        ui.timer(1.0, tick)
        ui.timer(2.0, st.save_form)
