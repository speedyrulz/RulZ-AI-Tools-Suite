"""The run queue on the pages: the Monitor's "Run queue" card and the Train page's line about it. The work is done by
webui/train_queue.py. The pages only read `queue.peek()` and `runner.view` on their event loop, and send every change
through run.io_bound. Names, model paths and texts from the queue file go into labels only.

Nothing of this is shown while there is no runner (`st.runner` None): nothing would start a queued run.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from nicegui import run, ui

from . import state
from .frame import STATUS, confirm, notify_error, notify_ok, open_folder
from .jobs import suggest_free_name
from .runconfig import plain_start
from .theme import button, focus_later
from .train_queue import runs_text, waiting_count
from .widgets import card

# an entry's state -> (word, icon, tone), as frame.STATUS
ENTRY_STATES = {"waiting": ("Waiting", "schedule", "info"), "held": ("Held", "warning", "warn"),
                "starting": STATUS["starting"], "running": ("Running", "play_circle", "ok")}
# how a queued run ended -> the Monitor's word for it: one that vanished shows as interrupted there
RESULTS = {"done": "done", "failed": "failed", "stopped": "stopped", "killed": "interrupted"}
ACTIVE_TEXT = "Active: the next run starts when nothing else uses the cards."
HELD_TEXT = "No run can start: every run here is held. See what each one needs."


def queue_line(data: dict, view: dict) -> str:
    """The Train page's one line, "Queue: 2 runs waiting. Waiting for the training run x to end."; "" if empty."""
    if not data["entries"]:
        return ""
    n, held = waiting_count(data), sum(e["state"] == "held" for e in data["entries"])
    text = f"Queue: {runs_text(n) if n else 'no run waiting'}{f', {held} held' if held else ''}."
    if data["paused"] is not None and (n or held):
        return f"{text} The queue is paused."
    return f"{text} {view['waiting_for']}".rstrip()


def _model(entry: dict) -> str:
    """The run's model, and for a continued run where it starts."""
    model = entry["config"].get("model")
    text = str(model.get("path") or "") if isinstance(model, dict) else ""
    start = entry["config"].get("start")
    if isinstance(start, dict) and start.get("run"):
        text += f", continues from {Path(str(start['run'])).name}, step {start.get('step')}"
    return text


def _status(word: str, icon: str, tone: str, classes: str) -> None:
    with ui.row().classes(f"rz-status items-center gap-1 no-wrap {tone} {classes}"):
        ui.icon(icon).classes("text-base")
        ui.label(word)


def _icon_button(icon: str, says: str, mark: str, on_click: Callable, enabled: bool = True) -> ui.button:
    btn = ui.button(icon=icon, on_click=on_click, color=None).props("flat round dense") \
        .classes("rz-icon-btn shrink-0").mark(mark)
    btn._props["aria-label"] = says  # noqa: SLF001  (.props() would parse the string, and `says` holds a run name)
    btn.set_enabled(enabled)
    with btn:
        ui.tooltip(says)
    return btn


def _free_name(queue, entry: dict) -> str:
    try:
        return suggest_free_name(entry["output_root"], entry["name"], queue.reserved_names(entry["output_root"]))
    except OSError:  # an output drive that cannot be asked: renaming says what is wrong
        return f"{entry['name']}-2"


def queue_card(st: state.AppState, open_run: Callable[[str], None], when: Callable[[Any], str]) -> Callable[[], None]:
    """Build the card where the caller is; returns the function that brings it up to date (cheap: a key compare)."""
    busy: set[str] = set()  # ids of held runs whose data files are being read again
    keys: dict[str, Any] = {"rows": None, "recent": None, "next": None}
    buttons: dict[tuple[str, str], ui.button] = {}  # ("up" | "down" | "remove", run id), in the rows' order
    with card("Run queue", "playlist_play", "New runs wait here for the cards and start one after another.") as box:
        box.mark("queue-card")
        with ui.row().classes("w-full items-center gap-2 no-wrap"):
            state_icon = ui.icon("play_circle").classes("text-base shrink-0")
            head = ui.label("").classes("text-sm flex-1 min-w-0").mark("queue-head")
            pause_btn = button("Pause queue", icon="pause").props("dense no-wrap").classes("shrink-0") \
                .mark("queue-pause")
            go_btn = button("Continue", icon="play_arrow").props("dense no-wrap").classes("shrink-0") \
                .mark("queue-continue")
        with ui.row().classes("w-full items-center gap-2 no-wrap") as wait_row:
            ui.icon("hourglass_empty").classes("text-base rulz-muted shrink-0")
            wait_label = ui.label("").classes("text-sm rz-num flex-1 min-w-0").mark("queue-waiting")
            anyway_btn = button("Start anyway", icon="bolt").props("dense no-wrap").classes("shrink-0") \
                .mark("queue-anyway")
        rows_box = ui.column().classes("w-full gap-2")
        # open while runs are queued: that is when the earlier ones are looked at
        with ui.expansion("Finished from the queue", icon="history", value=bool(st.queue.peek()["entries"])) \
                .classes("w-full") as done_box:
            done_rows = ui.column().classes("w-full gap-2")

    async def act(fn: Callable, *args: Any, said: str = "") -> None:
        """One change of the queue, off the event loop."""
        error = None
        try:
            await run.io_bound(fn, *args)
        except Exception as e:  # noqa: BLE001
            error = e
        if box.is_deleted:  # the page was left meanwhile
            return
        with box:  # not where the click came from: that row may be gone
            if error is not None:
                keys["rows"] = None  # a name offered before may be taken by now
                notify_error(error)
            elif said:
                notify_ok(said)
        refresh()

    async def accept(id: str) -> None:
        if id in busy:
            return
        busy.add(id)
        refresh()
        try:
            await act(st.queue.accept_files, id, st.jobs.cwd)  # hashes: can take minutes
        finally:
            busy.discard(id)
            if not box.is_deleted:
                refresh()

    async def start_anyway() -> None:
        if keys["next"]:
            await act(st.queue.start_anyway, keys["next"], said="It will start without waiting for free memory.")

    def show_folder(path: str) -> None:
        if not open_folder(path):
            notify_error("That folder is not there any more.")

    async def move(id: str, way: str) -> None:
        await act(st.queue.move, id, -1 if way == "up" else 1)
        # the rows were drawn again: back to the arrow that was pressed, or to the other one at the end of the list
        arrows = [buttons.get((w, id)) for w in (way, "down" if way == "up" else "up")]
        arrow = next((b for b in arrows if b is not None and b.enabled), None)
        if arrow is not None and not box.is_deleted:
            with box:
                focus_later(arrow)

    async def remove(id: str, name: str) -> None:
        order = [i for way, i in buttons if way == "remove"]
        at = order.index(id) if id in order else 0
        with box:  # not in the row: that may be drawn again while the question is open
            if not await confirm(f"Remove {name} from the queue?",
                                 "The settings saved for this run are removed with it. Files already in its folder stay.",
                                 ok_label="Remove", primary=False):
                return
        await act(st.queue.remove, id, said=f"Removed {name} from the queue.")
        if box.is_deleted:
            return
        left = [b for (way, _), b in buttons.items() if way == "remove"]
        with box:
            if left:
                focus_later(left[min(at, len(left) - 1)])
            elif pause_btn.visible or go_btn.visible:
                focus_later(pause_btn if pause_btn.visible else go_btn)

    pause_btn.on_click(partial(act, st.queue.pause))
    go_btn.on_click(partial(act, st.queue.resume))
    anyway_btn.on_click(start_anyway)

    def held_actions(entry: dict, why: str) -> None:
        id = entry["id"]
        if why == "files_changed":
            reading = id in busy
            btn = button("Reading the data files..." if reading else "Use the files as they are now",
                         on_click=partial(accept, id)).props("dense no-wrap").mark(f"q-accept-{id}")
            btn.set_enabled(not reading)
        elif why in ("name_taken", "unclear"):
            if why == "unclear":  # its text says: look at the folder
                path = f"{entry['output_root']}/{entry['name']}"
                button("Open folder", icon="folder_open", on_click=partial(show_folder, path)) \
                    .props("dense no-wrap").mark(f"q-folder-{id}")
            free = _free_name(st.queue, entry)
            button(f"Rename to {free}", on_click=partial(act, st.queue.rename, id, free, said=f"Renamed to {free}.")) \
                .props("dense no-wrap").mark(f"q-rename-{id}")
        elif why != "config":  # files_missing: once they are there again
            button("Check again", icon="refresh", on_click=partial(act, st.queue.release, id)).props("dense no-wrap") \
                .mark(f"q-check-{id}")

    def entry_row(place: int, entry: dict, movable: list[str], looks_changed: bool) -> None:
        id, name = entry["id"], entry["name"]
        with ui.column().classes("rz-box w-full gap-1 px-3 py-2").mark(f"q-row-{id}"):
            with ui.row().classes("w-full items-center gap-2 no-wrap"):
                ui.label(str(place)).classes("text-sm rz-num rulz-muted w-5 shrink-0")
                with ui.column().classes("gap-0 flex-1 min-w-0"):
                    ui.label(name).classes("text-sm rulz-mono ellipsis w-full")
                    model = _model(entry)
                    with ui.label(model).classes("rz-hint ellipsis w-full"):
                        ui.tooltip(model)
                _status(*ENTRY_STATES[entry["state"]], "w-24 shrink-0")
                if id in movable:
                    buttons["up", id] = _icon_button("arrow_upward", f"Move {name} up", f"q-up-{id}",
                                                     partial(move, id, "up"), id != movable[0])
                    buttons["down", id] = _icon_button("arrow_downward", f"Move {name} down", f"q-down-{id}",
                                                       partial(move, id, "down"), id != movable[-1])
                    buttons["remove", id] = _icon_button("close", f"Remove {name} from the queue", f"q-remove-{id}",
                                                         partial(remove, id, name))
                else:  # under way: nothing to press (Stop is on the Run card); keeps the state column in line
                    ui.element("div").classes("w-28 shrink-0")
            if entry["state"] == "held":
                held = entry.get("held") or {}
                with ui.row().classes("w-full items-center gap-2"):
                    ui.icon("warning").classes("text-base rz-warn")
                    ui.label(str(held.get("text") or "Held.")).classes("text-sm flex-1 min-w-[16rem]") \
                        .style("overflow-wrap: anywhere")
                    held_actions(entry, str(held.get("why") or ""))
            elif entry["state"] == "waiting" and looks_changed:
                with ui.row().classes("items-center gap-2 no-wrap"):
                    ui.icon("info").classes("text-base rulz-muted")
                    what = "A data file or its starting checkpoint" if entry["config"].get("start") else "A data file"
                    ui.label(f"{what} looks changed. It is read again before the run starts.").classes("rz-hint")
            if entry["state"] == "waiting" and entry.get("anyway"):
                ui.label("Starts without waiting for free memory.").classes("rz-hint")

    def recent_row(row: dict) -> None:
        with ui.column().classes("w-full gap-0"):
            with ui.row().classes("w-full items-center gap-2 no-wrap"):
                _status(*STATUS[RESULTS.get(row.get("result"), "none")], "w-28 shrink-0")
                ui.label(str(row.get("name") or "")).classes("text-sm rulz-mono ellipsis flex-1 min-w-0")
                ui.label(when(row.get("at"))).classes("rz-hint rz-num shrink-0 gt-xs")
                button("Open", icon="open_in_new", on_click=partial(open_run, str(row.get("job_dir") or ""))) \
                    .props("dense no-wrap").classes("shrink-0").mark(f"q-open-{row.get('id')}")
            if row.get("text"):
                ui.label(plain_start(row["text"])).classes("rz-hint w-full").style("overflow-wrap: anywhere")

    def fill_head(data: dict, view: dict) -> None:
        paused, error = data["paused"], data["error"]
        if error:
            icon, tone, text = "error", "rz-err", error
        elif paused is not None:
            icon, tone, text = "pause_circle", "rz-warn", str(paused.get("text") or "Paused.")
        elif data["entries"] and all(e["state"] == "held" for e in data["entries"]):
            icon, tone, text = "warning", "rz-warn", HELD_TEXT
        elif data["entries"]:
            icon, tone, text = "play_circle", "rz-ok", ACTIVE_TEXT
        else:
            icon, tone, text = "check_circle", "rulz-muted", "Nothing is waiting."
        state_icon.props(f"name={icon}")
        state_icon.classes(add=tone, remove=" ".join(t for t in ("rz-err", "rz-warn", "rz-ok", "rulz-muted")
                                                     if t != tone))
        head.set_text(text)
        pause_btn.set_visibility(bool(data["entries"]) and paused is None and not error)
        go_btn.set_visibility(paused is not None and not data["damaged"])  # the runner puts a damaged file aside first
        # a paused queue waits for nothing; the runner's last words may be up to one look old
        waiting = "" if error or (paused is not None and view["owner"]) else view["waiting_for"]
        wait_label.set_text(waiting)
        wait_row.set_visibility(bool(waiting))
        keys["next"] = view["next_id"]
        anyway_btn.set_visibility(bool(waiting and view["room"] and view["next_id"]))

    def refresh() -> None:
        data = st.queue.peek()
        entries, recent = data["entries"], data["recent"]
        shown = bool(entries or recent or data["paused"] is not None or data["error"])
        box.set_visibility(shown)
        if not shown:
            return
        view = st.runner.view if st.runner is not None else {"owner": False, "waiting_for": "", "room": False,
                                                            "next_id": None, "looks_changed": set()}
        fill_head(data, view)
        looks = view["looks_changed"]
        key = repr([(e["id"], e["name"], e["output_root"], e["state"], e.get("held"), e.get("anyway"), _model(e),
                     e["id"] in looks, e["id"] in busy) for e in entries])
        if keys["rows"] != key:  # made again only on a change: a button must not go while it is clicked
            keys["rows"] = key
            rows_box.clear()
            buttons.clear()
            movable = [e["id"] for e in entries if e["state"] in ("waiting", "held")]
            with rows_box:
                for place, entry in enumerate(entries, 1):
                    entry_row(place, entry, movable, entry["id"] in looks)
        done_box.set_visibility(bool(recent))
        key = repr(recent)
        if keys["recent"] != key:
            keys["recent"] = key
            words = [RESULTS.get(r.get("result"), "none") for r in recent]
            counts = ", ".join(f"{words.count(w)} {STATUS[w][0].lower()}" for w in RESULTS.values() if w in words)
            done_box.set_text("Finished from the queue" + (f": {counts}" if counts else ""))
            done_rows.clear()
            with done_rows:
                for row in recent:
                    recent_row(row)

    refresh()
    return refresh
