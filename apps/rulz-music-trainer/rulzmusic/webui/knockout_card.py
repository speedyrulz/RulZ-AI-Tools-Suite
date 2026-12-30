"""The Compare page's Knockout card (knockout.py has the rules).

While a match is played, nothing on the page says which run or step is heard: the page hides the rest (`changed`), the
audio addresses are the opaque ones of the Compare page, and no message carries a file name."""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from types import SimpleNamespace

from nicegui import run, ui

from . import knockout
from .frame import confirm
from .theme import button, focus_later
from .widgets import card

SKIPPED = "A render is missing or cannot be read, so that song was skipped."


def build_knockout_card(*, root, view: dict, keep_row: Callable[[str, int, ui.button], None],
                        changed: Callable[[], Awaitable[None]], reload: Callable[[], Awaitable[None]]) \
        -> SimpleNamespace:
    """`view`: the page's, with "runs" and "groups"; this card keeps "ko_playing" in it. `keep_row`: wires a Keep this
    one button and its note line. `changed`: the page hides or shows the rest of itself. `reload`: reads the runs again
    and draws this card. The page calls `sync` after it read the runs."""
    from . import compare_page as cp  # here: compare_page imports this module

    view["ko_playing"] = False
    picked: dict = {"source": None, "ticked": {}, "touched": False}  # ticked: {(run, step): True}, in ticking order
    now = {"draw": 0, "leg": None, "slots": []}

    with card("Knockout", "emoji_events", "Tick 2 to 8 checkpoints or race runs, then vote on one blind pair at a time "
                                          "until one is left. Names appear at the end. No GPU is used."):
        body = ui.column().classes("w-full gap-3").mark("knockout")

    def say(message: str) -> None:
        with body:  # the button that was clicked may be gone by now
            ui.notify(message, type="warning", multi_line=True)

    def gone(state: dict) -> list[str]:
        """The entrants whose run or step is not there any more."""
        runs = view["runs"]
        return [knockout.label(e) for e in state["entrants"]
                if e["run"] not in runs or e["step"] not in runs[e["run"]]["steps"] or not runs[e["run"]]["path"].is_dir()]

    async def set_playing(on: bool) -> None:
        view["ko_playing"] = on
        await changed()
        await sync()

    async def sync() -> None:
        now["draw"] += 1
        draw, now["leg"] = now["draw"], None
        notes: list[str] = []
        try:
            state = await run.io_bound(knockout.load, root, notes)
        except OSError as e:
            if view["ko_playing"]:
                view["ko_playing"] = False
                await changed()
            body.clear()
            with body:
                ui.label(f"The saved knockout cannot be read: {e}").classes("rz-err text-sm")
            return
        if draw != now["draw"]:
            return
        for note in notes:
            say(note)
        step = None if state is None else knockout.progress(state)
        if view["ko_playing"]:
            if step is not None and step["leg"] is not None and not gone(state):
                await show_leg(draw, state["id"], step)
            else:  # the end, or nothing to play: show the rest of the page again
                await set_playing(False)
            return
        body.clear()
        with body:
            if state is None:
                show_setup()
            elif step["champion"] is not None:
                show_result(state, step)
            else:
                show_saved(state, step)

    # ---- setting one up ------------------------------------------------------------------------------------------
    def show_setup() -> None:
        runs, groups = view["runs"], view["groups"]
        if not runs:
            ui.label("A knockout needs probe renders: turn on Probes and scores on the Train page.").classes("rz-hint")
            return
        picked["ticked"] = {(name, step): True for name, step in picked["ticked"]
                            if name in runs and step in runs[name]["steps"]}
        sources = {**{f"run:{n}": n for n in runs}, **{f"race:{g}": f"Race: {g}" for g in groups}}
        if picked["source"] not in sources:
            picked["source"] = next(iter(sources))
        with ui.row().classes("w-full items-center gap-4"):
            source = ui.select(sources, value=picked["source"], label="Run or race").props("outlined dense") \
                .classes("min-w-[280px]").mark("ko-source")
            step_select = ui.select([], label="Step of each run").props("outlined dense").classes("w-48") \
                .mark("ko-step")
        boxes = ui.column().classes("gap-0")
        ui.label("A step without a checkpoint on this PC can take part, but cannot be kept until it is here. Once you "
                 "change a tick, no more are made for you and what is ticked stays when you pick another run, so entrants "
                 "can come from different runs.").classes("rz-hint")
        entrants = ui.label("").classes("text-sm rz-num").mark("ko-entrants")
        error = ui.label("").classes("rz-err text-sm").mark("ko-error")
        with ui.row().classes("items-center gap-2"):
            button("Start knockout", icon="play_arrow", on_click=lambda: begin()).mark("ko-start")
            button("Clear ticks", icon="clear", on_click=lambda: clear()).mark("ko-clear")

        def count() -> None:
            names = [f"{name} - step {step}" for name, step in picked["ticked"]]
            entrants.set_text(f"{len(names)} ticked" + (f": {', '.join(names)}" if names else "."))
            error.set_text("")

        def tick(entrant: tuple[str, int], on: bool) -> None:
            picked["touched"] = True
            if on:
                picked["ticked"][entrant] = True
            else:
                picked["ticked"].pop(entrant, None)
            count()

        def fill() -> None:
            """The checkboxes of the chosen run (its steps) or race (its runs at one step)."""
            kind, name = picked["source"].split(":", 1)
            if kind == "run":
                choices = [(name, s) for s in runs[name]["steps"] if s > 0]  # step 0: the untrained model
                here = [s for _, s in choices if cp.checkpoint_dir(runs[name], s) is not None]
                default = [(name, s) for s in knockout.spread(here or [s for _, s in choices])]
            else:
                choices = [(m, step_select.value) for m in groups[name] if step_select.value in runs[m]["steps"]]
                default = choices[:knockout.MAX_ENTRANTS]
            if not picked["touched"]:
                picked["ticked"] = dict.fromkeys(default, True)
            boxes.clear()
            with boxes:
                for run_name, s in choices:
                    text = f"step {s}" if kind == "run" else knockout.label({"run": run_name, "step": s})
                    if cp.checkpoint_dir(runs[run_name], s) is None:
                        text += " (no checkpoint on this PC)"
                    ui.checkbox(text, value=(run_name, s) in picked["ticked"],
                                on_change=lambda e, key=(run_name, s): tick(key, bool(e.value))) \
                        .mark(f"ko-{run_name}-{s}")
            count()

        def source_changed() -> None:
            picked["source"] = source.value
            kind, name = str(source.value).split(":", 1)
            step_select.set_visibility(kind == "race")
            if kind == "race":
                sets = [{s for s in runs[m]["steps"] if s > 0} for m in groups[name]]
                every, common = sorted(set().union(*sets)), set.intersection(*sets)
                latest = max(common or every, default=None)  # the latest step all runs have
                unchanged = step_select.value == latest
                step_select.set_options(every, value=latest)
                if not unchanged:
                    return  # the step's change event fills the boxes
            fill()

        def clear() -> None:
            picked["ticked"], picked["touched"] = {}, True
            fill()

        async def begin() -> None:
            def order(entrant: tuple[str, int]) -> tuple:
                """At the same step the earlier one wins a tie: the runs of one race in the race's order, others by
                name (a race's runs under the race's name)."""
                name, step = entrant
                group = runs[name]["group"]
                members = groups.get(group) or [name]
                return (group or name).casefold(), group or name, members.index(name), step

            def songs(a: dict, b: dict) -> list[tuple[str, int]]:
                sides = [(runs[e["run"]], cp.records_at(runs[e["run"]], e["step"])) for e in (a, b)]
                both = cp.common_pairs(sides[0][0], a["step"], sides[1][0], b["step"])
                return [key for key in both if all(cp.render_path(info, recs[key]) for info, recs in sides)]

            chosen = [{"run": name, "step": step} for name, step in sorted(picked["ticked"], key=order)]
            notes: list[str] = []
            try:
                await run.io_bound(lambda: knockout.start(root, knockout.new(chosen, songs), notes))
            except (ValueError, OSError) as e:
                error.set_text(str(e))
                return
            for note in notes:
                say(note)
            await set_playing(True)

        source.on_value_change(lambda _: source_changed())
        step_select.on_value_change(lambda _: fill())
        source_changed()

    # ---- a saved one ---------------------------------------------------------------------------------------------
    def show_saved(state: dict, step: dict) -> None:
        match, total = len(step["matches"]), step["total"]
        missing = gone(state)
        if missing:
            ui.label(f"Cannot resume: {', '.join(missing)} is not there any more (a run renamed or deleted?). "
                     "Discard this knockout to start another.").classes("rz-err text-sm").mark("ko-refused")
        elif step["stuck"]:
            ui.label(f"No render of match {match} can be played, so this knockout cannot go on. Discard it to start "
                     "another.").classes("rz-err text-sm").mark("ko-refused")
        else:
            ui.label(f"A knockout is saved at match {match} of {total}.").classes("text-sm rz-num").mark("ko-saved")
        with ui.row().classes("items-center gap-2"):
            if not missing and not step["stuck"]:
                button("Resume", icon="play_arrow", on_click=resume).mark("ko-resume")
            button("Discard", icon="delete", on_click=lambda: discard(state["id"])).mark("ko-discard")

    async def resume() -> None:
        await reload()  # a run may have gone since the page was opened
        await set_playing(True)

    async def discard(knockout_id: str) -> None:
        if not await confirm("Discard this knockout?", "Its matches are forgotten. The votes you gave stay in the Votes "
                                                       "tally.", ok_label="Discard"):
            return
        await drop(knockout_id)

    async def drop(knockout_id: str) -> None:
        """Discard the knockout this tab shows, never one that took its place."""
        notes: list[str] = []
        try:
            dropped = await run.io_bound(knockout.discard, root, knockout_id, notes)
        except OSError as e:
            say(f"The knockout could not be discarded: {e}")
            return
        for note in notes:
            say(note)
        if not dropped:
            say("Another knockout was started in the meantime (in another tab?). It was left as it is.")
        await set_playing(False)

    # ---- playing -------------------------------------------------------------------------------------------------
    async def show_leg(draw: int, knockout_id: str, step: dict) -> None:
        leg = step["leg"]
        body.clear()
        wavs = {}
        for side in ("a", "b"):
            info = view["runs"][leg[side]["run"]]
            rec = cp.records_at(info, leg[side]["step"]).get((leg["probe"], leg["seed"]))
            wavs[side] = None if rec is None else cp.render_path(info, rec)
        try:
            if None in wavs.values():
                raise FileNotFoundError
            slots, urls, gains = await cp.listen(wavs, True)
        except Exception:  # noqa: BLE001  (the error text is not shown: it can hold the run's folder)
            if draw == now["draw"]:
                say(SKIPPED)
                await answer(leg, "skip")
            return
        if draw != now["draw"]:
            return
        now["leg"], now["slots"] = leg, slots
        with body:
            ui.label(f"Match {leg['match'] + 1} of {step['total']}, song {leg['song']} of up to {leg['songs']}") \
                .classes("text-sm rz-num").mark("ko-progress")
            with card(f"{leg['probe']} (seed {leg['seed']})", "music_note"):
                player = cp.ComparePlayer(urls, ["X", "Y"], gains, True).mark("ko-player")
                focus_later(player, " button")  # the button that started or voted is gone: Play is next
                ui.label(cp.LEVEL_NOTE).classes("rz-hint")
                ui.label(cp.KEYS_NOTE).classes("rz-hint")
                player.on("vote", lambda e: vote(str(e.args)))
                with ui.row().classes("items-center gap-2"):
                    button("X is better", icon="looks_one", on_click=lambda: vote("first")).mark("ko-x")
                    button("Y is better", icon="looks_two", on_click=lambda: vote("second")).mark("ko-y")
                    button("Same", icon="drag_handle", on_click=lambda: vote("tie")).mark("ko-same")
            with ui.row().classes("items-center gap-2"):
                button("Leave for now", icon="pause", on_click=lambda: set_playing(False)).mark("ko-leave")
                button("Discard", icon="delete", on_click=lambda: discard(knockout_id)).mark("ko-discard")

    async def vote(which: str) -> None:
        leg = now["leg"]
        if leg is None or which not in ("first", "second", "tie"):
            return
        now["leg"] = None  # one answer per song
        await answer(leg, "tie" if which == "tie" else now["slots"][0 if which == "first" else 1])

    async def answer(leg: dict, result: str) -> None:
        notes: list[str] = []
        try:
            await run.io_bound(knockout.vote, root, leg, result, notes)
        except OSError as e:  # nothing was saved: the same song stays
            say(str(e))
            now["leg"] = leg
            if result == "skip":
                await set_playing(False)
            return
        for note in notes:
            say(note)
        await sync()

    # ---- the end -------------------------------------------------------------------------------------------------
    def show_result(state: dict, step: dict) -> None:
        entrants = state["entrants"]
        winner = entrants[step["champion"]]
        ui.label(f"Winner: {knockout.label(winner)}").classes("rulz-mono text-base rz-num").mark("ko-winner")
        for number, match in enumerate(step["matches"], 1):
            a, b, won = (entrants[match[k]] for k in ("a", "b", "winner"))
            text = f"Match {number}: {knockout.label(a)} {match['wins_a']} : {match['wins_b']} {knockout.label(b)}"
            text += f", same {match['ties']}" if match["ties"] else ""
            text += f", skipped {match['skipped']}" if match["skipped"] else ""
            text += f". {knockout.label(won)} went on"
            if match["tie_break"]:
                text += f" (tie-break: level, so the {tie_rule(a, b)} went on)"
            ui.label(text + ".").classes("text-xs rulz-muted rz-num").mark(f"ko-match-{number}")
        if cp.keepable(view["runs"].get(winner["run"]), winner["step"]):
            keep = button("Keep this one", icon="inventory_2").mark("ko-keep")
            keep_row(winner["run"], winner["step"], keep)
        else:
            ui.label("This step has no checkpoint on this PC, so it cannot be kept from here.").classes("rz-hint") \
                .mark("ko-no-keep")
        button("New knockout", icon="restart_alt", on_click=lambda: drop(state["id"])).mark("ko-new")

    def tie_rule(a: dict, b: dict) -> str:
        """Which of two level entrants went on (see `order` in show_setup)."""
        if a["step"] != b["step"]:
            return "earlier step"
        races = {(view["runs"].get(e["run"]) or {}).get("group") for e in (a, b)}
        if len(races) == 1 and all(races):
            return "run listed first in the race"
        return "run that comes first by name"

    return SimpleNamespace(sync=sync)
