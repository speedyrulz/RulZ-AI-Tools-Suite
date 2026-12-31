"""The Data page's look inside the last check: the samples as training sees them, and the refused and cut rows.

Reads what `rulzllm.prepare --inspect` wrote (rulzllm.datainspect). Loading runs off the event loop and only one page
of a list goes to the browser. Every text here is the user's data and untrusted (it can hold HTML, scripts or
markdown): it goes into text nodes and table cells only, never into HTML or markdown.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nicegui import run, ui

from .. import datainspect
from .jobs import read_json, tail_lines
from .theme import button, named

PAGE_ROWS = 25
PART_CHARS = 20_000  # of a sample's text per "Show more": a browser stays quick with this much
CELL_CHARS = 80
WRITE_FAILED = "The samples could not be saved for viewing: "  # what rulzllm.prepare prints

REASON_TEXT = {
    "bad_tool_call_arguments": "Tool-call arguments are not a JSON object",
    "over_limit": "Longer than the limit (dropped)", "too_long": "Longer than the limit (dropped)",
    # the data layer's words name the settings key; they stay as they are in reports and saved checks
    "longer than max_tokens": "Longer than the longest sample allowed",
    "longer than max_tokens (not even the first assistant turn fits)":
        "Longer than the longest sample allowed: not even the first answer fits",
    "longer than max_tokens (even with the middle turns dropped)":
        "Longer than the longest sample allowed, even with the middle turns dropped",
    "not_prefix_stable": "Template is not prefix-stable", "template not prefix-stable": "Template is not prefix-stable",
}
SPLIT_TEXT = {"train": "Train", "held_out": "Held out"}
CUT_TEXT = {None: "Whole", "cut_at_turn": "Cut at a turn", "middle_dropped": "Middle dropped",
            "later_part": "Later part"}
ORDERS = {"file": "File and line", "trained_desc": "Most trained tokens", "trained_asc": "Fewest trained tokens",
          "tokens_desc": "Longest first", "tokens_asc": "Shortest first"}
SAMPLE_COLUMNS = [("file", "File"), ("line", "Line"), ("task", "Task"), ("split", "Split"), ("tokens", "Tokens"),
                  ("trained", "Trained tokens"), ("cut", "Cut"), ("open", "")]
REFUSED_COLUMNS = [("file", "File"), ("line", "Line"), ("reason", "Reason"), ("length", "Length (tokens)")]
OPEN_CELL = r'''
<q-td :props="props" auto-width>
  <q-btn unelevated dense no-caps class="rz-secondary" label="Open"
         :aria-label="'Open sample: ' + props.row.file + ' ' + props.row.line"
         @click="() => $parent.$emit('open', props.row.key)" />
</q-td>
'''


def reason_text(key: str) -> str:
    """A refusal reason for the user: the data layer's are sentences already (their capitals stay)."""
    known = REASON_TEXT.get(key)
    if known:
        return known
    text = str(key) if " " in str(key) else str(key).replace("_", " ")
    return text[:1].upper() + text[1:]


def _short(text: Any, limit: int = CELL_CHARS) -> str:
    text = str(text)
    return text if len(text) <= limit else text[:limit - 3] + "..."


# ------------------------------------------------------------------------------------------------ the index as rows
def source_labels(index: dict) -> list[str]:
    """One short name per source: the file's name, with its folder when two are called the same."""
    paths = [Path(str(s.get("file") or s.get("path") or "")) for s in index["sources"]]
    names = [p.name or str(p) for p in paths]
    names = [f"{p.parent.name}/{n}" if names.count(n) > 1 else n for p, n in zip(paths, names)]
    return [str(paths[i]) if names.count(n) > 1 else n for i, n in enumerate(names)]


def place(index: dict, labels: list[str], item: dict) -> tuple[str, str]:
    """(file, line) of a sample or a refused row. A text source names its document, and a window of it; a JSON array
    counts rows, not lines; a later part of a session says which one it is."""
    if item.get("document") is not None:
        return str(item["document"]), f"window {item['window']}" if item.get("window") else ""
    n = item["source"]
    line = item.get("line")
    if line is None:
        return labels[n], ""
    where = f"row {line}" if index["sources"][n].get("unit") == "row" else str(line)
    return labels[n], f"{where}, part {item['part']}" if item.get("part") else where


def later_parts_unused(index: dict, s: dict) -> bool:
    """Whether a sample is the first part of a held-out session: nothing after its cut is used."""
    mode = (index["report"].get("settings") or {}).get("long_sessions")
    return mode == "parts" and s["split"] == "held_out" and bool(s["cut"])


def first_left_out(samples: list[dict]) -> set[tuple]:
    """(source, line) of the sessions listed with later parts and no first one: with "Leave out exact copies" a first
    part that repeats another row's is left out, and the parts that stand nowhere else stay."""
    return {(s["source"], s["line"]) for s in samples if s.get("part")} \
        - {(s["source"], s["line"]) for s in samples if not s.get("part")}


def filter_samples(samples: list[dict], *, source: int | None = None, split: str = "", cut: str = "",
                   shortened: bool = False, text: str = "", order: str = "file") -> list[int]:
    """The positions in `samples` that pass the filters, in `order` (the index is in source and row order). `cut`:
    cut | whole | part (later parts of a session, which are neither). `text` is looked for in the task and the sample
    id, any case."""
    needle = (text or "").strip().casefold()
    found = [i for i, s in enumerate(samples)
             if (source is None or s["source"] == source)
             and (not split or s["split"] == split)
             and (not cut or cut == ("part" if s.get("part") else "cut" if s["cut"] else "whole"))
             and (not shortened or s.get("shortened"))
             and (not needle or needle in f"{s.get('task') or ''}\n{s['id']}".casefold())]
    if order != "file":
        key, way = order.rsplit("_", 1)
        found.sort(key=lambda i: samples[i][key], reverse=way == "desc")  # stable: ties stay in file order
    return found


def continued(index: dict) -> bool:
    """Whether the checked run continues from an earlier one, whose history leaves samples out."""
    return bool((index.get("report") or {}).get("start"))


def refused_and_cut(index: dict) -> list[dict]:
    """The refused rows and the samples that were cut, in source and row order: {source, line, document, window,
    reason (readable), length (tokens before a cut; None when unknown)}. A session split into parts is one row, also
    one whose first part was left out."""
    rows = [{**r, "window": None, "reason": reason_text(r["reason"])} for r in index["refused"]]
    rows += [{"source": s["source"], "line": s["line"], "document": s["document"], "window": s["window"],
              "reason": CUT_TEXT.get(s["cut"], str(s["cut"])), "length": s["full_length"]}
             for s in index["samples"] if s["cut"] and not s.get("part")]
    lost = {(s["source"], s["line"]): s["full_length"] for s in index["samples"] if s.get("part")}
    why = ("Split into parts, the first left out as trained or held out before, or as a repeat" if continued(index)
           else "Split into parts, the first left out as a repeat")
    rows += [{"source": source, "line": line, "document": None, "window": None, "reason": why,
              "length": lost[source, line]}
             for source, line in first_left_out(index["samples"])]
    return sorted(rows, key=lambda r: (r["source"], r["line"] or 0, r["document"] or "", r["window"] or 0))


def turns_line(count: int) -> str:
    """One sample's trained turns that come after a shortened tool result."""
    return f"{count:,} trained turn{'' if count == 1 else 's'} after a shortened tool result"


def shortened_line(shortened: dict) -> str:
    """How much of what is trained answers a tool result LLM Suite later shortened; "" when nothing does."""
    turns = int(shortened.get("turns") or 0)
    if not turns:
        return ""
    share = float(shortened.get("share") or 0.0)
    part = "under 0.1%" if share < 0.001 else f"{share:.1%}"
    head = "1 trained turn answered" if turns == 1 else f"{turns:,} trained turns answered"
    return (f"{head} a tool result that LLM Suite later shortened: {part} of the trained tokens. The model that wrote "
            "such a turn had usually seen the whole result. This is a lower bound.")


def slice_segments(segments: list, start: int, end: int) -> list[tuple[int, str]]:
    """The pieces of [[trained, text], ...] that fall in characters start to end of the texts put together."""
    out, at = [], 0
    for trained, text in segments:
        if at >= end:
            break
        piece = text[max(start - at, 0):end - at]
        if piece:
            out.append((trained, piece))
        at += len(text)
    return out


# ------------------------------------------------------------------------------------------------ loading
def load_inspection(inspect_dir: Path, work_dir: Path, report: dict) -> tuple[dict | None, str]:
    """(index, "") when the inspection in `inspect_dir` is of the check in `work_dir`, else (None, why, which can be
    ""). An older one can be there (the new one could not be written): it was written before this check's report, or
    holds another report."""
    try:
        written = (work_dir / "report.json").stat().st_mtime
        index = datainspect.load_index(inspect_dir)
        if index is not None and index["report"] == report \
                and (inspect_dir / datainspect.INDEX).stat().st_mtime >= written \
                and read_json(work_dir / "report.json") == report:
            return index, ""
    except datainspect.InspectError as e:
        return None, str(e)
    except OSError:
        return None, ""
    for line in tail_lines(work_dir / "prepare.log", 1_000_000, 4_000_000).splitlines():
        if line.startswith(WRITE_FAILED):
            return None, line[len(WRITE_FAILED):]
    return None, ""


def note(text: str, icon: str = "info", tone: str = "") -> ui.row:
    """A line with an icon, so what it says does not hang on colour."""
    with ui.row().classes("items-start gap-2 no-wrap w-full") as row:
        ui.icon(icon).classes(f"text-base {tone}".strip())
        ui.label(text).classes("text-sm")
    return row


class PagedTable:
    """A table that holds one page of a list; the rest stays here."""

    def __init__(self, columns: list[tuple[str, str]], empty: str, name: str) -> None:
        self.items: list = []
        self.row_of: Callable[[Any], dict] = dict
        numbers = ("tokens", "trained", "length")
        wraps = {"file": "rz-cell-wrap", "task": "rz-cell-wrap", "reason": "rz-cell-wrap"}
        self.table = ui.table(
            columns=[{"name": k, "label": label, "field": k, "align": "right" if k in numbers else "left",
                      "classes": "rz-num" if k in numbers else wraps.get(k, "")} for k, label in columns],
            rows=[], row_key="key", pagination={"rowsPerPage": 0},
        ).props(f'flat bordered hide-pagination no-data-label="{empty}"').classes("w-full").mark(f"{name}-table")
        self.pages = ui.pagination(1, 1, direction_links=True, on_change=lambda _e: self.draw()) \
            .props("max-pages=7 boundary-numbers").mark(f"{name}-pages")

    def show(self, items: list, row_of: Callable[[Any], dict]) -> None:
        """A new list, from its first page."""
        self.items, self.row_of = items, row_of
        count = max(1, -(-len(items) // PAGE_ROWS))
        self.pages.max = count
        self.pages.value = 1
        self.pages.set_visibility(count > 1)
        self.draw()

    def draw(self) -> None:
        start = (int(self.pages.value or 1) - 1) * PAGE_ROWS
        self.table.rows = [self.row_of(item) for item in self.items[start:start + PAGE_ROWS]]


class InspectView:
    """The part of the Check data card below the check's figures. `expect` names the check to show, `load` (from a
    page timer) reads it; `clear` takes it away."""

    def __init__(self, inspect_dir: Callable[[], Path]) -> None:
        self.inspect_dir = inspect_dir
        self.index: dict | None = None
        self.labels: list[str] = []
        self.order: list[int] = []      # the samples that pass the filters, as positions in the index
        self.at = 0                     # the open sample's position in `order`
        self.segments: list = []
        self.shown = 0                  # characters of the open sample on screen
        self._wanted: tuple | None = None
        self._serial = 0                # of checks: a load that was overtaken is dropped
        self._reading = 0               # of samples read, likewise
        self.box = ui.column().classes("w-full gap-3")
        self._build_dialog()

    def clear(self) -> None:
        self._serial += 1
        self._reading += 1
        self._wanted, self.index, self.segments, self.order = None, None, [], []
        self.box.clear()
        self.dialog.close()

    def expect(self, work_dir: str | Path, report: dict) -> None:
        self.clear()
        self._wanted = (self._serial, Path(work_dir), report)

    async def load(self) -> None:
        if self._wanted is None:
            return
        serial, work, report = self._wanted
        self._wanted = None
        with self.box:
            ui.label("Loading the samples...").classes("rz-hint")
        got = await run.io_bound(load_inspection, self.inspect_dir(), work, report)
        if got is None or serial != self._serial:  # (None: the app is closing)
            return
        index, why = got
        self.box.clear()
        with self.box:
            if index is None:
                note("The samples cannot be shown for this check. "
                     + (f"Reason: {why}" if why else "Check the data again to see them."), "warning", "rz-warn")
                return
            self.index, self.labels = index, source_labels(index)
            line = shortened_line(index["shortened"])
            if line:
                note(line, "content_cut")
            self._samples_section()
            self._refused_section()

    # -------------------------------------------------------------------------------------------- the lists
    def _samples_section(self) -> None:
        ui.label("Samples").classes("rz-card-title")
        ui.label("Open a sample to see the text the model sees and which parts of it are trained.").classes("rz-hint")
        changed = lambda _e: self._filter()  # noqa: E731
        with ui.row().classes("w-full gap-3 items-center"):
            def choose(label: str, options: dict, value: Any, mark: str, width: str) -> ui.select:
                return ui.select(options, label=label, value=value, on_change=changed).props("outlined dense") \
                    .classes(width).mark(mark)

            self.f_source = choose("Source", {-1: "All sources", **dict(enumerate(self.labels))}, -1, "sample-source",
                                   "w-56")
            self.f_source.set_visibility(len(self.labels) > 1)
            self.f_split = choose("Split", {"": "Train and held out", **SPLIT_TEXT}, "", "sample-split", "w-48")
            cuts = {"": "Cut and whole", "cut": "Cut", "whole": "Whole"}
            if any(s.get("part") for s in self.index["samples"]):
                cuts = {**cuts, "": "All", "part": "Later parts"}
            self.f_cut = choose("Cut or whole", cuts, "", "sample-cut", "w-40")
            self.f_order = choose("Order", ORDERS, "file", "sample-order", "w-52")
            self.f_text = ui.input("Task or sample id", on_change=changed) \
                .props("outlined dense clearable debounce=300").classes("w-56 rulz-mono").mark("sample-search")
            self.f_shortened = ui.switch("Has shortened results", on_change=changed).mark("sample-shortened")
        self.count = ui.label("").classes("rz-hint rz-num").mark("sample-count")
        self.samples = PagedTable(SAMPLE_COLUMNS, "No sample matches these filters.", "samples")
        self.samples.table.add_slot("body-cell-open", OPEN_CELL)
        self.samples.table.on("open", lambda e: self.open_sample(e.args))
        self._filter()

    def _filter(self) -> None:
        if self.index is None:
            return
        source = self.f_source.value
        self.order = filter_samples(
            self.index["samples"], source=None if source in (None, -1) else source, split=self.f_split.value or "",
            cut=self.f_cut.value or "", shortened=bool(self.f_shortened.value), text=self.f_text.value or "",
            order=self.f_order.value or "file")
        total = len(self.index["samples"])
        self.count.set_text(f"{len(self.order):,} of {total:,} samples")
        self.samples.show(self.order, self._sample_row)

    def _sample_row(self, i: int) -> dict:
        s = self.index["samples"][i]
        file, line = place(self.index, self.labels, s)
        return {"key": i, "file": _short(file), "line": line, "task": _short(s["task"] or ""),
                "split": SPLIT_TEXT.get(s["split"], s["split"]), "tokens": f"{s['tokens']:,}",
                "trained": f"{s['trained']:,}", "cut": CUT_TEXT.get(s["cut"], s["cut"])}

    def _refused_section(self) -> None:
        ui.label("Refused and cut rows").classes("rz-card-title")
        rows = refused_and_cut(self.index)
        if not rows:
            ui.label("No rows were refused or cut.").classes("text-sm")
            return
        reasons = Counter(r["reason"] for r in rows)
        options = {"": f"All reasons ({len(rows):,})",
                   **{reason: f"{reason} ({n:,})" for reason, n in reasons.most_common()}}

        def row_of(numbered: tuple[int, dict]) -> dict:
            key, r = numbered
            file, line = place(self.index, self.labels, r)
            return {"key": key, "file": _short(file), "line": line, "reason": r["reason"],
                    "length": "-" if r["length"] is None else f"{r['length']:,}"}

        def show(reason: str) -> None:
            table.show([(k, r) for k, r in enumerate(rows) if not reason or r["reason"] == reason], row_of)

        ui.select(options, label="Reason", value="", on_change=lambda e: show(e.value)).props("outlined dense") \
            .classes("w-full max-w-xl").mark("refused-reason")
        table = PagedTable(REFUSED_COLUMNS, "No rows.", "refused")
        show("")

    # -------------------------------------------------------------------------------------------- one sample
    def _build_dialog(self) -> None:
        with ui.dialog().mark("sample-dialog") as self.dialog, \
                ui.card().classes("rulz-card w-[1000px] max-w-[96vw] h-[85vh] p-0 gap-0 column no-wrap"):
            with ui.column().classes("w-full px-5 py-3 gap-1"):
                with ui.row().classes("w-full items-center no-wrap gap-2"):
                    self.title = ui.label("").classes("text-lg font-semibold flex-1 min-w-0 break-all")
                    named(self.dialog, self.title)
                    ui.button(icon="close", on_click=self.dialog.close, color=None).props(
                        'flat round dense aria-label="Close"').classes("rz-icon-btn")
                self.meta = ui.label("").classes("rz-hint rz-num break-all")
                with ui.row().classes("w-full items-center gap-x-4 gap-y-1"):
                    ui.label("Marked and underlined: trained, the model learns to write it.") \
                        .classes("rz-trained text-sm")
                    ui.label("Grey: only read, as context.").classes("rz-untrained text-sm")
                    ui.space()
                    self.only = ui.switch("Only trained text", on_change=lambda _e: self._draw_text()) \
                        .mark("sample-only-trained")
            ui.separator()
            with ui.element("div").classes("rz-sample-text w-full flex-1 min-h-0") \
                    .props('tabindex=0 role=region aria-label="Sample text"'):
                self.text = ui.element("div").mark("sample-text")
                self.more = button("Show more", icon="expand_more", on_click=lambda: self._show_more()) \
                    .classes("mt-3").mark("sample-more")
            ui.separator()
            with ui.row().classes("w-full items-center px-5 py-3 gap-2"):
                self.position = ui.label("").classes("rz-hint rz-num flex-1")
                self.prev = button("Previous", icon="chevron_left", on_click=lambda: self._show(self.at - 1)) \
                    .props("dense").mark("sample-prev")
                self.next = button("Next", icon="chevron_right", on_click=lambda: self._show(self.at + 1)) \
                    .props("dense").mark("sample-next")

    async def open_sample(self, key: Any) -> None:
        if self.index is None or key not in self.order:
            return
        self.dialog.open()
        await self._show(self.order.index(key))

    async def _show(self, at: int) -> None:
        if self.index is None or not 0 <= at < len(self.order):
            return
        self.at = at
        self._reading += 1
        reading, index, i = self._reading, self.index, self.order[at]
        s = index["samples"][i]
        file, line = place(index, self.labels, s)
        where = "" if not line else line if line.startswith(("row ", "window ")) else f"line {line}"
        self.title.set_text(f"{file}, {where}" if where else file)
        cut = CUT_TEXT.get(s["cut"], s["cut"])
        if s.get("part"):
            cut = f"Part {s['part']} of a session of {s['full_length']:,} tokens"
        elif s["cut"]:
            cut += f" from {s['full_length']:,} tokens"
        facts = [f"Task {s['task']}" if s["task"] else "No task ID", SPLIT_TEXT.get(s["split"], s["split"]),
                 f"{s['tokens']:,} tokens, {s['trained']:,} trained", cut]
        if later_parts_unused(index, s):
            facts.append("Held out: its later parts are not used")
        if s.get("part") and (s["source"], s["line"]) in first_left_out(index["samples"]):
            facts.append("Its first part is left out: an earlier run trained or held it out, or it repeats another "
                         "row's" if continued(index) else "Its first part repeats another row's, so it is left out")
        if s.get("shortened"):
            facts.append(turns_line(s["shortened"]))
        self.meta.set_text(". ".join(facts) + f". Sample ID {s['id']}")
        self.position.set_text(f"Sample {at + 1:,} of {len(self.order):,} in this list")
        self.prev.set_enabled(at > 0)
        self.next.set_enabled(at + 1 < len(self.order))
        self.segments = []
        self.more.set_visibility(False)
        self.text.clear()
        with self.text:
            ui.label("Loading...").classes("rz-untrained")
        try:
            segments = await run.io_bound(datainspect.read_sample, self.inspect_dir(), index, i)
        except datainspect.InspectError as e:
            if reading == self._reading:
                self.text.clear()
                with self.text:
                    note(str(e), "error", "rz-err")
            return
        if segments is None or reading != self._reading:
            return
        self.segments = segments
        self._draw_text()

    def _visible(self) -> list:
        return [s for s in self.segments if s[0]] if self.only.value else self.segments

    def _draw_text(self) -> None:
        if not self.segments:
            return
        self.text.clear()
        self.shown = 0
        if not self._visible():
            with self.text:
                ui.label("Nothing in this sample is trained.").classes("rz-untrained")
        self._show_more()

    def _show_more(self) -> None:
        segments = self._visible()
        total = sum(len(text) for _, text in segments)
        end = min(self.shown + PART_CHARS, total)
        with self.text:
            for trained, text in slice_segments(segments, self.shown, end):
                kind = "rz-trained" if trained else "rz-untrained"
                # (on its own, each trained part is a block, so one answer does not run into the next)
                ui.label(text).classes(f"{kind} rz-part" if self.only.value else kind)
        self.shown = end
        self.more.set_visibility(end < total)
        self.more.set_text(f"Show more ({end:,} of {total:,} characters shown)")


__all__ = ["InspectView", "PagedTable", "filter_samples", "first_left_out", "later_parts_unused", "load_inspection",
           "note", "place", "reason_text", "refused_and_cut", "shortened_line", "slice_segments", "source_labels"]
