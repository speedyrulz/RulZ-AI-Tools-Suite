"""The Monitor's Run queue card (runqueue.py has the rules)."""
from __future__ import annotations

from typing import Any

from nicegui import run, ui

from . import state
from .frame import confirm, notify_error
from .runconfig import plain_keys
from .theme import button, focus_later
from .widgets import card

STATES = {  # state -> (word, icon, tone)
    "waiting": ("Waiting", "schedule", "info"), "preparing": ("Preparing", "lyrics", "ok"),
    "ready": ("Prepared", "schedule", "info"), "running": ("Running", "play_circle", "ok"),
    "done": ("Done", "check_circle", "ok"), "stopped": ("Stopped", "stop_circle", "warn"),
    "failed": ("Failed", "error", "danger"),
}
ENDED = ("done", "stopped", "failed")


def queue_line(view: dict[str, Any]) -> str:
    """One sentence: what the queue does now, or why it waits."""
    left = [i for i in view["items"] if i["state"] not in ENDED]
    if view["paused"]:
        return f"{view['note'] or 'The queue is paused.'} Press Resume to go on."
    if not left:
        return "Nothing is waiting. Add runs with Add to the queue on the Train page."
    active = next((i for i in left if i["state"] in ("preparing", "running")), None)
    if active is not None:
        return f"{'Preparing the dataset of' if active['state'] == 'preparing' else 'Training'} {active['name']}."
    return f"Waiting: {view['reason']}." if view["reason"] else "The next run starts in a moment."


def build_queue_card(st: state.AppState) -> None:
    """The queue with its buttons, read again about every 2 seconds. The file is read and changed in a worker thread."""
    shown: dict[str, Any] = {"rows": None, "other_gpu": False, "paused": False, "removers": []}

    async def do(change, *args) -> None:
        try:
            await run.io_bound(change, *args)
        except (OSError, ValueError) as e:
            notify_error(e)
        await refresh()

    async def stop_preparing(item: dict[str, Any]) -> None:
        with holder:  # not in the row: that is drawn again when the preparation ends
            sure = await confirm("Stop preparing?", "The job stops after the song it is on. Everything it has already "
                                 "written stays. The run queue is paused.", ok_label="Stop preparing", primary=False)
        if sure:
            await do(st.queue.stop_preparing, item["id"])

    async def remove(item: dict[str, Any]) -> None:
        at = next((n for n, (key, _) in enumerate(shown["removers"]) if key == item["id"]), 0)
        with holder:  # not in the row: that is drawn again while the question is open
            # an ended row goes at once; a run still to come takes the settings saved with it along
            if item["state"] not in ENDED and not await confirm(
                    f"Remove {item['name']} from the queue?", "The settings saved for this run are removed with it. "
                    "Files already in its folder stay.", ok_label="Remove", primary=False):
                return
            await do(st.queue.remove, item["id"])
            left = [b for _, b in shown["removers"]]
            focus_later(left[min(at, len(left) - 1)] if left else pause_btn)

    async def refresh() -> None:
        try:
            view = await run.io_bound(st.queue.view)
        except OSError as e:
            line.set_text(f"The queue cannot be read now: {e}")
            return
        if view is None or line.is_deleted:  # the app or the page is closing
            return
        line.set_text(queue_line(view))
        shown.update(other_gpu=view["other_gpu"], paused=view["paused"])
        other.set_value(view["other_gpu"])
        pause_btn.set_text("Resume" if view["paused"] else "Pause")
        pause_btn.props(f"icon={'play_arrow' if view['paused'] else 'pause'}")
        clear_btn.set_visibility(any(i["state"] in ENDED for i in view["items"]))
        if view["items"] == shown["rows"]:
            return
        shown["rows"] = view["items"]
        rows.clear()
        shown["removers"] = []
        with rows:
            for item in view["items"]:
                build_row(item)

    def build_row(item: dict[str, Any]) -> None:
        word, icon, tone = STATES[item["state"]]
        with ui.row().classes("w-full items-center gap-3 no-wrap").mark(f"queue-{item['name']}"):
            with ui.row().classes(f"rz-status {tone} items-center gap-1 no-wrap w-28"):
                ui.icon(icon).classes("text-base")
                ui.label(word)
            with ui.column().classes("gap-0 flex-1 min-w-0"):
                ui.label(f"{item['name']} ({item['about']})").classes("text-sm ellipsis")
                if item["note"]:
                    ui.label(plain_keys(item["note"])).classes("rz-hint")
            for up, there, name in ((True, item["up"], "arrow_upward"), (False, item["down"], "arrow_downward")):
                if there:
                    button(icon=name, kind="ghost", on_click=lambda up=up: do(st.queue.move, item["id"], up)) \
                        .props(f'dense aria-label="Move {item["name"]} {"up" if up else "down"}"') \
                        .mark(f"queue-{'up' if up else 'down'}-{item['name']}")
            if item["stoppable"]:
                button("Stop", icon="stop", on_click=lambda: stop_preparing(item)).mark(f"queue-stop-{item['name']}")
            if item["removable"]:
                remover = button(icon="close", kind="ghost", on_click=lambda: remove(item)) \
                    .props(f'dense aria-label="Remove {item["name"]} from the queue"') \
                    .mark(f"queue-remove-{item['name']}")
                shown["removers"].append((item["id"], remover))

    with card("Run queue", "queue_music", "Runs that train one after another on this PC. The app has to stay open; the "
                                          "browser can be closed.") as holder:
        line = ui.label("").classes("text-sm").mark("queue-line")
        rows = ui.column().classes("w-full gap-2")
        with ui.row().classes("w-full items-center gap-3"):
            pause_btn = button("Pause", icon="pause",
                               on_click=lambda: do(st.queue.resume if shown["paused"] else st.queue.pause)) \
                .mark("queue-pause")
            clear_btn = button("Clear ended", icon="clear_all", on_click=lambda: do(st.queue.clear_ended)) \
                .mark("queue-clear")
            clear_btn.set_visibility(False)
            other = ui.checkbox("Also start while Render on this PC works on another GPU").mark("queue-other-gpu")

    async def on_other(e) -> None:
        if bool(e.value) != shown["other_gpu"]:  # the user's click, not refresh()
            await do(st.queue.set_other_gpu, bool(e.value))

    other.on_value_change(on_other)
    ui.timer(0.05, refresh, once=True)
    ui.timer(2.0, refresh)
