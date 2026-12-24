"""The Dataset page's Bulk edit card (bulkedit.py has the rules)."""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from types import SimpleNamespace

from nicegui import run, ui

from . import bulkedit, dataset
from .frame import notify_error, notify_ok
from .theme import button
from .widgets import card

CHANGES_SHOWN = 100
SKIPPED_SHOWN = 20
GRID = "display: grid; grid-template-columns: minmax(120px, 1fr) minmax(0, 2fr) minmax(0, 2fr); gap: 12px"
FIND_LABELS = {"replace": "Find", "start": "Text to add", "end": "Text to add", "remove": "Phrase to remove"}


def songs_text(n: int) -> str:
    return f"{n} song{'s' if n != 1 else ''}"


def build_bulk_card(*, root: Callable[[], str], rows: Callable[[], list[dict]], shown: Callable[[], list[dict]],
                    unsaved: Callable[[], set[str]], busy_reason: Callable[[], str],
                    refresh: Callable[[], Awaitable[None]]) -> SimpleNamespace:
    """`shown`: the rows the filter leaves, `unsaved`: the songs with edits not saved yet, `refresh`: reads the songs again.
    The page calls `reset` when it leaves a folder, `load` once the new one is there, `sync` when rows changed and
    `filter_changed`."""
    now = {"trigger": "", "draw": 0, "working": False}

    with card("Bulk edit", "edit_note", "Changes the captions of many songs at once, or gives all of them a trigger word. "
                                        "Preview shows every change first. Songs that change are encoded again by the next "
                                        "run; the others are not."):
        with ui.row().classes("w-full items-center gap-3"):
            op = ui.select(bulkedit.OPS, label="Change", value="replace").props("outlined dense").classes("w-48") \
                .mark("bulk-op")
            find = ui.input(FIND_LABELS["replace"]).props("outlined dense").classes("flex-1").mark("bulk-find")
            replace = ui.input("Replace with").props("outlined dense").classes("flex-1").mark("bulk-replace")
        with ui.row().classes("w-full items-center gap-4"):
            scope = ui.select({"all": "All songs", "shown": "Songs the filter shows"}, label="Songs", value="all") \
                .props("outlined dense").classes("w-56").mark("bulk-scope")
            match_case = ui.checkbox("Match upper and lower case")
            button("Preview", icon="preview", on_click=lambda: preview_captions()).mark("bulk-preview")
        ui.label("Added text is joined with a comma. Remove a phrase takes out whole words only, with the comma that is "
                 "left over. Lyrics are not changed.").classes("rz-hint")
        with ui.row().classes("w-full items-center gap-3"):
            trigger = ui.input("Trigger word", placeholder="A made-up word, like rzmystyle") \
                .props("outlined dense stack-label").classes("w-72").mark("bulk-trigger")
            button("Preview", icon="preview", on_click=lambda: preview_trigger(trigger.value or "")) \
                .mark("bulk-trigger-preview")
            trigger_state = ui.label("").classes("text-sm rulz-muted").mark("bulk-trigger-state")
            missing_btn = button("Preview adding it", icon="add_task", on_click=lambda: preview_trigger(now["trigger"])) \
                .mark("bulk-trigger-missing")
        ui.label("Saved as custom_tag in every song's JSON file, in place of a tag a song already has; training puts it in "
                 "front of the caption. Leave the field empty and press Preview to take it out. The neutral probe stays "
                 "without it, so you can hear whether the style leaks. In sample prompts of your own, type the word "
                 "yourself.").classes("rz-hint")
        with ui.row().classes("w-full items-center gap-3") as undo_row:
            button("Undo last bulk change", icon="undo", on_click=lambda: undo()).mark("bulk-undo")
            undo_info = ui.label("").classes("text-sm rulz-muted").mark("bulk-undo-info")
        box = ui.column().classes("w-full gap-2").mark("bulk-box")
    undo_row.set_visibility(False)

    def clear() -> None:
        now["draw"] += 1  # a preview still being made is dropped
        box.clear()

    def reset() -> None:
        clear()
        now["trigger"] = ""
        trigger.set_value("")
        undo_row.set_visibility(False)
        sync()

    def sync() -> None:
        word, missing = now["trigger"], bulkedit.without_trigger(rows(), now["trigger"])
        trigger_state.set_text("" if not word else f'"{word}" is set. ' + (
            f"{songs_text(missing)} do{'es' if missing == 1 else ''} not have it." if missing else "Every song has it."))
        missing_btn.set_visibility(missing > 0)

    async def load() -> None:
        path = root()
        word = await run.io_bound(dataset.read_trigger, path)
        try:
            last = await run.io_bound(bulkedit.last_change, path)
            info = f"{last['label']}: {songs_text(last['songs'])}." if last else ""
        except (OSError, ValueError) as e:
            info = f"The last bulk change cannot be undone: {e}"
        if path != root():
            return
        now["trigger"] = word
        trigger.set_value(word)
        undo_info.set_text(info)
        undo_row.set_visibility(bool(info))
        sync()

    def sync_fields() -> None:
        find.props(f'label="{FIND_LABELS[op.value]}"')
        replace.set_visibility(op.value == "replace")
        match_case.set_visibility(op.value in ("replace", "remove"))
        clear()

    async def preview(make: Callable[[str], bulkedit.Plan]) -> None:
        path = root()
        if not path or not rows():
            notify_error("Choose a dataset folder with songs first.")
            return
        clear()
        draw = now["draw"]
        try:
            plan = await run.io_bound(make, path)
        except (OSError, ValueError) as e:
            notify_error(e)
            return
        if draw == now["draw"] and path == root():
            paint(path, plan)

    async def preview_captions() -> None:
        only = None if scope.value == "all" else [r["rel"] for r in shown()]
        args, skip = (op.value, find.value or "", replace.value or "", bool(match_case.value)), unsaved()
        await preview(lambda path: bulkedit.plan_captions(path, *args, songs=only, unsaved=skip))

    async def preview_trigger(word: str) -> None:
        skip = unsaved()
        await preview(lambda path: bulkedit.plan_trigger(path, word, unsaved=skip))

    def paint(path: str, plan: bulkedit.Plan) -> None:
        none = "(no caption)" if plan.trigger is None else "(no trigger word)"
        n = len(plan.changes)
        only_setting = not n and not plan.skipped and plan.trigger is not None and plan.trigger != plan.stored
        no_change = "nothing to change." if not only_setting else \
            "every song has it already." if plan.trigger else "no song has it."
        with box:
            ui.label(f"{plan.label}: " + (f"{songs_text(n)} to change." if n else no_change)) \
                .classes("text-sm font-semibold")
            if n or only_setting:
                with ui.row().classes("items-center gap-3"):
                    button(f"Apply to {songs_text(n)}" if n else
                           "Save the trigger word" if plan.trigger else "Take it out of the dataset", icon="done_all",
                           on_click=lambda: apply(path, plan)).mark("bulk-apply")
                    button("Cancel", on_click=clear)
            paint_skipped(plan.skipped)
            table = ui.column().classes("w-full gap-2")

        def draw_changes(start: int) -> None:
            with table:
                for c in plan.changes[start:start + CHANGES_SHOWN]:
                    with ui.element("div").classes("w-full text-sm").style(GRID).mark("bulk-change"):
                        ui.label(", ".join(c.songs)).classes("rulz-mono break-all")
                        ui.label(c.old or none).classes("rulz-muted whitespace-pre-line break-words")
                        ui.label(c.new or none).classes("whitespace-pre-line break-words")
                left = n - start - CHANGES_SHOWN
                if left > 0:
                    more = button(f"Show more ({left} left)",
                                  on_click=lambda: (table.remove(more), draw_changes(start + CHANGES_SHOWN)))

        draw_changes(0)

    def paint_skipped(skipped: list[tuple[str, str]]) -> None:
        if not skipped:
            return
        with ui.column().classes("w-full gap-0").mark("bulk-skipped"):
            ui.label(f"{songs_text(len(skipped))} left alone:").classes("text-sm rz-warn")
            for names, why in skipped[:SKIPPED_SHOWN]:
                ui.label(f"{names}: {why}").classes("rz-hint")
            if len(skipped) > SKIPPED_SHOWN:
                ui.label(f"and {len(skipped) - SKIPPED_SHOWN} more").classes("rz-hint")

    async def write(change: Callable[..., bulkedit.Result], path: str, *args) -> None:
        """Run apply or undo, then show what it did."""
        reason = busy_reason()
        if reason:
            notify_error(reason)
            return
        if now["working"]:
            return
        now["working"] = True
        try:
            result = await run.io_bound(change, path, *args, unsaved())
        except (OSError, ValueError) as e:
            notify_error(e)
            return
        finally:
            now["working"] = False
        notify_ok(f"{'Undone' if change is bulkedit.undo else 'Changed'}: {songs_text(result.done)}.")
        if path != root():
            return
        clear()
        await load()
        with box:
            paint_skipped(result.skipped)
        await refresh()

    async def apply(path: str, plan: bulkedit.Plan) -> None:
        await write(bulkedit.apply, path, plan)

    async def undo() -> None:
        await write(bulkedit.undo, root())

    op.on_value_change(lambda _: sync_fields())
    for el in (find, replace, match_case, scope, trigger):
        el.on_value_change(lambda _: clear())
    sync()
    return SimpleNamespace(reset=reset, load=load, sync=sync,
                           filter_changed=lambda: clear() if scope.value == "shown" else None)
