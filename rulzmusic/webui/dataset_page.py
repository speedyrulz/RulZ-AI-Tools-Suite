"""Dataset: the songs of a folder, in-place caption and lyrics editing, the dataset's rights, preparing the songs
(captions, lyrics, BPM and key written by models and detectors, shown as suggestions next to the user's own text),
and Encode."""
from __future__ import annotations

import asyncio
import math
import shutil
import tempfile
from pathlib import Path

import yaml
from nicegui import background_tasks, run, ui

from ..prep import health
from ..runsettings import kept_seconds, song_edits
from . import audio, dataset, prep, state
from .bulk_card import build_bulk_card
from .frame import STATUS, StatusBadge, confirm, frame, notify_error, notify_ok
from .jobs import JobError, encode_command, prep_display_state, prep_job_dir, read_status  # noqa: F401  (encode_command: the default EncodeJob command)
from .player import audio_player
from .runconfig import YUE2_LICENSE_NEEDED, to_config
from .theme import button, set_button_kind
from .widgets import card, folder_input, page_title

ROWS_SHOWN = 100
DUPLICATES_SHOWN = 20
# a click on a song's row, but not on its checkboxes or its arrow (they do their own thing) or inside the open song
ROW_CLICK = """(e) => {
  const head = e.currentTarget.querySelector(".q-expansion-item__container > .q-item");
  if (head?.contains(e.target) && !e.target.closest(".q-checkbox, .q-item__section--side")) emit();
}"""
NAME_MAY_BE_CUT = 20  # characters: a longer name may not fit its column
NAME_TAIL = 10  # characters of its end (with the extension) that stay
# the name's tooltip opens on hover only: the keyboard stops at the row's arrow, so the arrow's focus shows it too
ARROW_TIP = """(e) => {
  if (e.target.closest(".q-item__section--side") && e.target.matches(":focus-visible")) runMethod(%d, "show", []);
}"""


def encode_config_text(form: dict, dataset_dir: str, out_dir: str, hf_cache_dir: str = "") -> str:
    """The config of an encode-only run: the Train page's model settings for this dataset. The `samples` block is
    left out (encoding does not use it), so an older RunConfig that does not know it still reads the file.
    ValueError for a YuE2 form without the licence acceptance: the trainer would refuse it."""
    f = {**form, "dataset": dataset_dir, "output_root": out_dir, "name": "encode"}
    cfg = to_config(f, hf_cache_dir)
    if cfg["family"] == "yue2" and not cfg["model"]["license_accepted"]:  # a loaded or remembered form
        raise ValueError(YUE2_LICENSE_NEEDED)
    cfg["output_dir"] = out_dir
    cfg.pop("samples", None)
    cfg.pop("probes", None)
    return yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)


def fmt_bpm(value) -> str:
    """A BPM as text for the field: 120 and 120.0 both read "120"."""
    if value in ("", None):
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):  # Python's json writes NaN for a missing number
        return ""
    return str(int(number)) if number == int(number) else str(round(number, 2))


class HealthCheck:
    """One run of Check songs. It is kept in the app's state, not in the page: leaving the page does not end it, and a
    page opened later shows it with its Stop."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.running = True
        self.stop = False
        self.text = "Checking"
        self.report: dict | None = None
        self.error: Exception | None = None

    def progress(self, i: int, n: int, rel: str) -> None:
        self.text = f"Checking {i + 1 if rel else i} of {n}"

    async def work(self, st: state.AppState) -> None:
        try:
            long_seconds = dataset.health_long_seconds(st.form)
            text = dataset.health_text_check(st.form, st.settings.hf_cache_dir)
            self.report = await run.io_bound(health.check_folder, self.path, long_seconds, self.progress,
                                             lambda: self.stop, text=text)
        except asyncio.CancelledError:  # the app closes: its process would stay until the thread has read every song
            self.stop = True
            raise
        except Exception as e:  # noqa: BLE001
            self.error = e
        finally:
            self.running = False


def build() -> None:
    st = state.get()
    data: dict = {"rows": [], "limit": ROWS_SHOWN, "summary": None, "views": {}, "prep_running": False,
                  "held_out": set(), "held_out_auto": True, "held_boxes": {},
                  "excluded": set(), "trims": {},  # the songs left out, and {song: [start, end or None]} in seconds
                  "exclude_boxes": {"songs": [], "duplicates": [], "health": []},  # [(song, checkbox)] by card
                  "painters": {},  # song -> redraws what its exclude and trim change in its row
                  "health_check": None, "loading": 0,  # the Check songs this page shows; the folder loads under way
                  "trim_drafts": {}, "trim_fns": {},  # trim times typed and not saved, as "drafts" and "current_fns"
                  "gen": 0,  # bumped by every load: an answer for an older folder is dropped
                  "rev": 0,  # bumped whenever a song's data changes (the cached "need preparing" count is then stale)
                  "prep_epoch": 0,  # bumped when a prepare job ends (it writes records, embeddings and the report)
                  "drafts": {}, "current_fns": {}, "more_btn": None}
    held_lock = asyncio.Lock()  # one held-out or exclude change is written at a time
    form = st.prep_form
    for key, value in prep.default_form().items():
        form.setdefault(key, value)
    with frame("dataset"):
        page_title("Dataset", "The songs a run trains on, with their captions and lyrics. Nothing is written until you press Save or Apply.")

        with card("Folder", "folder_open"):
            folder = folder_input("Dataset folder", st.dataset_dir, title="Choose the dataset folder",
                                  on_pick=lambda: load())
            summary = ui.label("Choose a folder to list its songs.").classes("text-sm rulz-muted")

        with card("Rights", "gavel", "Saved in the dataset folder as .rulz_dataset.json and written into each exported LoRA."):
            with ui.row().classes("w-full items-start gap-3 no-wrap"):
                rights_source = ui.select(dataset.RIGHTS_SOURCES, label="Source", value="own") \
                    .props("outlined dense").classes("w-56")
                rights_note = ui.input("Note", placeholder="Who made or licensed the songs, licence name, link") \
                    .props("outlined dense stack-label").classes("flex-1")
                rights_btn = button("Save rights", icon="save", on_click=lambda: save_rights())
            rights_state = ui.label("").classes("rz-hint")

        with card("Prepare", "auto_fix_high",
                  "Writes the captions, lyrics, BPM and key that are missing next to the songs. Text you wrote yourself "
                  "is never replaced: the prepared text waits next to yours as a suggestion until you accept or dismiss it."):
            with ui.row().classes("w-full items-center gap-4"):
                ui.label("Generate").classes("text-sm rulz-muted")
                chk_lyrics = ui.checkbox("Lyrics", value=bool(form["lyrics"]))
                chk_captions = ui.checkbox("Captions", value=bool(form["captions"]))
                chk_analysis = ui.checkbox("BPM and key", value=bool(form["analysis"]))
                source_sel = ui.select(prep.LYRICS_SOURCES, label="Lyrics source", value=form["lyrics_source"]) \
                    .props("outlined dense").classes("w-72")
            with ui.row().classes("w-full items-center gap-4"):
                ui.label("Also").classes("text-sm rulz-muted")
                chk_stems = ui.checkbox(prep.STEMS_LABEL, value=bool(form["stems"]))
                chk_lyrics_vocals = ui.checkbox(prep.LYRICS_VOCALS_LABEL, value=bool(form["lyrics_vocals"]))
                chk_duplicates = ui.checkbox(prep.DUPLICATES_LABEL, value=bool(form["duplicates"]))
                chk_timing = ui.checkbox(prep.TIMING_LABEL, value=bool(form.get("timing"))).mark("prep-timing")
            ui.label("Stems are written into the hidden .rulz_stems folder of the dataset; the songs themselves are "
                     "never changed. Duplicates are only listed below, nothing is deleted. Lyric timings (Whisper) let "
                     "ACE-Step's Section crops pair each training crop with the lines sung in it; the lyrics are "
                     "not changed.").classes("rz-hint")
            lrclib_sw = ui.switch(prep.LRCLIB_LABEL, value=False)
            ui.label("Saved in the dataset folder (.rulz_dataset.json) when you start. Off by default.").classes("rz-hint")
            ui.label(prep.downloads_note()).classes("rz-hint")
            prep_info = ui.label("").classes("text-sm rulz-muted")
            with ui.row().classes("items-center gap-3"):
                prep_all_btn = button("Prepare all", icon="auto_fix_high")
                prep_missing_btn = button("Prepare missing only", icon="add_task")
                prep_stop_btn = button("Stop", icon="stop")
                prep_stop_btn.set_visibility(False)
            with ui.row().classes("items-center gap-3") as prep_status_row:
                prep_badge = StatusBadge("none")
                prep_state = ui.label("").classes("text-sm rz-num rulz-muted")
            prep_status_row.set_visibility(False)
            prep_bar = ui.linear_progress(value=0, show_value=False) \
                    .props('rounded size=8px aria-label="Preparation progress"')
            prep_bar.set_visibility(False)
            prep_note = ui.label("").classes("text-sm rz-warn")

        with card("Possible duplicates", "content_copy",
                  "Songs that sound almost the same, found with Find duplicates. Nothing is deleted: listen to a pair "
                  "and exclude one of the two if you want to."):
            dup_info = ui.label("").classes("text-sm rulz-muted")
            dup_box = ui.column().classes("w-full gap-3")

        with card("Health check", "health_and_safety",
                  "Looks for songs that would train badly: clipping, long silences, very quiet or low-rate files, songs "
                  "that do not decode, and captions or lyrics that are missing, too long for the chosen family, or "
                  "shared by many songs. Runs on the CPU and changes nothing."):
            with ui.row().classes("items-center gap-3"):
                health_btn = button("Check songs", icon="health_and_safety").mark("health-check")
                health_stop_btn = button("Stop", icon="stop", on_click=lambda: stop_health())
                health_stop_btn.set_visibility(False)
                health_info = ui.label("").classes("text-sm rulz-muted rz-num").mark("health-info")
            health_box = ui.column().classes("w-full gap-1")

        with card("Songs", "queue_music"):
            with ui.row().classes("w-full items-center gap-3"):
                search = ui.input(placeholder="Filter by file name or caption") \
                    .props("outlined dense clearable debounce=300").classes("w-72")  # the rows redraw when typing pauses
                count = ui.label("").classes("rz-hint")
                ui.space()
                held_out_info = ui.label("").classes("text-sm rulz-muted rz-num").mark("held-out-summary")
            with ui.row().classes("rz-song-head rz-song-cols"):
                for head in ("File", "Length", "Caption", "Lyrics", "BPM / key", "Prepared", "Held out", "Exclude"):
                    ui.label(head)
            container = ui.column().classes("w-full gap-0")
            ui.label("An excluded song is left out of every run, also as a held-out song, and a trimmed song trains on the "
                     "part you keep. The files are never changed. Both are saved in the dataset folder "
                     "(.rulz_dataset.json).").classes("rz-hint")

        bulk = build_bulk_card(root=lambda: root(), rows=lambda: data["rows"], shown=lambda: matching_rows(),
                               unsaved=lambda: unsaved_songs(), busy_reason=lambda: busy_reason(),
                               refresh=lambda: after_bulk())

        with card("Encode", "memory", "Turns every song that is not excluded into the training cache (VAE latents and text conditioning). "
                                      "Runs on the GPU; a training run does this by itself when needed."):
            estimate = ui.label("").classes("text-sm")
            with ui.row().classes("items-center gap-3"):
                encode_btn = button("Encode", icon="play_arrow", kind="primary")
                cancel_btn = button("Cancel", icon="stop", on_click=lambda: st.encoder.cancel())
                cancel_btn.set_visibility(False)
                encode_state = ui.label("").classes("text-sm rulz-muted")
            log_box = ui.label("").classes("rz-well w-full")
            log_box.set_visibility(False)

        # ------------------------------------------------------------------------------------------------------
        def root() -> str:
            """The folder whose songs are on the page (the last one loaded), not what the field says now: the field can
            hold a path that is still loading or that failed."""
            return data.get("path") or ""

        def busy_reason() -> str:
            """Why no job can start now, or an empty text."""
            if st.prep.is_running():
                return "A dataset preparation job is running. Wait for it to end or stop it."
            if st.jobs.is_running():
                return "A training job is running. Wait for it to end or stop it on the Monitor page."
            if st.race.is_running():
                return "A race is running. Wait for it to end or stop it on the Monitor page."
            if st.encoder.is_running():
                return "An encode is running. Wait for it to end or cancel it."
            return ""

        def sync_held_out_boxes() -> None:
            for rel, box in data.get("held_boxes", {}).items():
                box.set_value(rel in data["held_out"] and rel not in data["excluded"])
                box.set_enabled(rel not in data["excluded"])

        def exclude_box(rel: str, card_name: str, mark: str):
            """An Exclude checkbox of a song; a song's boxes in the three cards follow each other."""
            box = ui.checkbox("Exclude", value=rel in data["excluded"]).props("dense").mark(mark)
            data["exclude_boxes"][card_name].append((rel, box))
            box.on_value_change(lambda e: toggle_excluded(rel, bool(e.value)))
            return box

        def sync_excluded(rel: str) -> None:
            for boxes in data["exclude_boxes"].values():
                for name, box in boxes:
                    if name == rel:
                        box.set_value(rel in data["excluded"])
            if rel in data["painters"]:
                data["painters"][rel]()

        async def toggle_excluded(rel: str, checked: bool) -> None:
            path, gen = root(), data["gen"]
            async with held_lock:
                if not path or gen != data["gen"] or (rel in data["excluded"]) == checked:
                    return
                try:
                    await run.io_bound(dataset.set_excluded, path, rel, checked)
                except (OSError, ValueError) as e:
                    notify_error(e)
                    sync_excluded(rel)
                    return
                held_out, held_out_auto = await run.io_bound(dataset.read_held_out, path)
                if gen != data["gen"]:
                    return
                (data["excluded"].add if checked else data["excluded"].discard)(rel)
                data["held_out"], data["held_out_auto"] = set(held_out), held_out_auto  # the automatic pick can change
                sync_excluded(rel)
                sync_held_out_boxes()
                update_summary()

        async def save_trim(rel: str, start: float | None, end: float | None) -> None:
            path, gen = root(), data["gen"]
            try:
                trim = await run.io_bound(dataset.save_trim, path, rel, start, end)
            except (OSError, ValueError) as e:
                notify_error(e)
                return
            if gen != data["gen"]:
                return
            data["trims"].pop(rel, None)
            if trim:
                data["trims"][rel] = trim
            data["trim_drafts"].pop(rel, None)
            if rel in data["painters"]:
                data["painters"][rel](trim_saved=True)
            update_summary()
            notify_ok(f"Trim saved for {rel}." if trim else f"{rel} is not trimmed.")

        def kept_rows() -> list[dict]:
            """The songs a run uses, with the length their trim leaves."""
            return [{**r, "duration": kept_seconds(float(r["duration"] or 0.0), data["trims"].get(r["rel"]))}
                    for r in data["rows"] if r["rel"] not in data["excluded"]]

        async def toggle_held_out(rel: str, checked: bool) -> None:
            path, gen = root(), data["gen"]
            async with held_lock:  # a second quick toggle waits, then starts from what the first one saved
                if not path or gen != data["gen"] or rel in data["excluded"] or (rel in data["held_out"]) == checked:
                    return
                wanted = set(data["held_out"])
                if checked:
                    wanted.add(rel)
                else:
                    wanted.discard(rel)
                ordered = [r["rel"] for r in data["rows"] if r["rel"] in wanted]
                try:
                    await run.io_bound(dataset.write_held_out, path, ordered)
                except (OSError, ValueError) as e:
                    notify_error(e)
                    sync_held_out_boxes()
                    return
                if gen != data["gen"]:
                    return
                data["held_out"] = set(ordered)
                data["held_out_auto"] = False
                update_summary()

        def matching_rows() -> list[dict]:
            needle = (search.value or "").strip().lower()
            return [r for r in data["rows"] if not needle or needle in r["rel"].lower()
                    or needle in (r["caption"] or "").lower()]

        def unsaved_songs() -> set[str]:
            return set(data["drafts"]) | {rel for rel, current in data["current_fns"].items() if current()}

        def render_rows(first: int | None = None) -> None:
            """Draw the rows. `first` None: all of them again (a new filter or folder); an index: only the matching rows
            from there on are added, the ones on screen stay as they are ("Show more").
            Unsaved edits in an open row are kept: a full redraw stores them in data["drafts"], and the row opens with
            them again as soon as it is drawn again (a row the filter hides keeps them until it shows)."""
            matching = matching_rows()
            if first is None:
                for rel, current in list(data["current_fns"].items()):
                    unsaved = current()
                    if unsaved:
                        data["drafts"][rel] = unsaved
                for rel, typed in list(data["trim_fns"].items()):
                    if typed():
                        data["trim_drafts"][rel] = typed()
                container.clear()
                data["views"] = {}
                data["held_boxes"] = {}
                data["exclude_boxes"]["songs"] = []
                data["painters"] = {}
                data["current_fns"] = {}
                data["trim_fns"] = {}
                data["more_btn"] = None
                first = 0
            elif data["more_btn"] is not None:
                container.remove(data["more_btn"])
                data["more_btn"] = None
            with container:
                for row in matching[first:data["limit"]]:
                    song(row)
                if len(matching) > data["limit"]:
                    def more() -> None:
                        start = data["limit"]
                        data["limit"] += ROWS_SHOWN
                        render_rows(first=start)
                    data["more_btn"] = button(f"Show more ({len(matching) - data['limit']} left)", on_click=more) \
                        .classes("mt-2")
            if first == 0:
                hidden = sum(1 for rel in {*data["drafts"], *data["trim_drafts"]} if rel not in data["views"])
                text = f"{len(matching)} of {len(data['rows'])} shown" if (search.value or "").strip() else ""
                if hidden:
                    text += (" " if text else "") + f"{hidden} hidden song{'s' if hidden != 1 else ''} with unsaved edits."
                count.set_text(text)

        def song_name(exp: ui.expansion, rel: str) -> None:
            """The File cell. A long name is shortened in the middle, and its tooltip has the whole of it."""
            if len(rel) <= NAME_MAY_BE_CUT:
                ui.label(rel).classes("rulz-mono")
                return
            with ui.element("div").classes("rz-song-name rulz-mono"):
                ui.label(rel[:-NAME_TAIL])
                ui.label(rel[-NAME_TAIL:])
                tip = ui.tooltip(rel)
            exp.on("focusin", js_handler=ARROW_TIP % tip.id)
            exp.on("focusout", js_handler=f'() => runMethod({tip.id}, "hide", [])')

        def song(row: dict) -> None:
            heads: dict = {}
            ds_dir = root()  # this row belongs to the folder it was loaded from, whatever the field says later
            view: dict = {"current": lambda: {}, "editor": None, "stems_shown": None, "stems_box": None}
            mine = lambda: view["current"]()  # noqa: E731 (also this row's identity: a redraw puts a new one in place)
            data["current_fns"][row["rel"]] = mine
            # only the arrow is the button: a header that is one would hold the checkboxes inside a button. A click
            # anywhere else on the row still opens the song (the handler below).
            with ui.expansion().props('dense expand-icon-toggle header-class="q-hoverable cursor-pointer relative-position"') \
                    .classes("rz-song w-full") as exp:
                exp._props["toggle-aria-label"] = f"Details of {row['rel']}"  # noqa: SLF001 (a name may hold quotes)
                # (.capture: Quasar keeps plain "click" for its own header, which is not clickable now)
                exp.on("click.capture", lambda: exp.set_value(not exp.value), js_handler=ROW_CLICK)
                with exp.add_slot("header"):
                    ui.element("div").classes("q-focus-helper")  # Quasar's shade under the pointer
                    with ui.element("div").classes("rz-song-head"):
                        song_name(exp, row["rel"])
                        heads["len"] = ui.label(dataset.fmt_clock(row["duration"])).classes("rz-num rulz-muted")
                        heads["caption"] = ui.label("").classes("rulz-muted")
                        with ui.row().classes("items-center gap-1 no-wrap"):
                            heads["lyrics_icon"] = ui.icon("remove").classes("text-base")
                            heads["lyrics"] = ui.label("")
                        heads["meta"] = ui.label("").classes("rulz-muted")
                        heads["flags"] = ui.element("div").classes("rz-song-flags")
                        heads["held_out"] = ui.checkbox("Held out", value=row["rel"] in data["held_out"]
                                                        and row["rel"] not in data["excluded"]) \
                            .props("dense").mark(f"held-out-{row['rel']}")
                        heads["held_out"].set_enabled(row["rel"] not in data["excluded"])
                        heads["held_out"].on("click.stop", lambda: None)
                        heads["held_out"].on_value_change(lambda e, r=row["rel"]: toggle_held_out(r, bool(e.value)))
                        data["held_boxes"][row["rel"]] = heads["held_out"]
                        exclude_box(row["rel"], "songs", f"exclude-{row['rel']}").on("click.stop", lambda: None)
                body = ui.column().classes("w-full gap-2 p-3")
            built = {"done": False}

            def paint_heads() -> None:
                heads["caption"].set_text(row["caption"] or "(no caption)")
                heads["caption"].classes(add="rulz-muted" if row["caption"] else "rz-faint",
                                         remove="rz-faint" if row["caption"] else "rulz-muted")
                heads["lyrics"].set_text("Yes" if row["has_lyrics"] else "None")
                heads["lyrics_icon"].props(f'name="{"check" if row["has_lyrics"] else "remove"}"')
                meta = " / ".join(str(x) for x in (fmt_bpm(row["bpm"]), row["keyscale"]) if x)
                heads["meta"].set_text(meta or "-")
                trim = data["trims"].get(row["rel"])
                heads["len"].set_text(dataset.fmt_clock(kept_seconds(float(row["duration"] or 0.0), trim)))
                exp.classes(add="opacity-60" if row["rel"] in data["excluded"] else "",
                            remove="" if row["rel"] in data["excluded"] else "opacity-60")
                heads["flags"].clear()
                with heads["flags"]:
                    if trim:
                        with ui.row().classes("items-center gap-1 no-wrap rulz-muted").mark("badge-trimmed"):
                            ui.icon("content_cut")
                            ui.label("Trimmed")
                    if row["read"]:
                        with ui.row().classes("items-center gap-1 no-wrap rz-warn").mark("badge-read"):
                            ui.icon("visibility")
                            ui.label("Read through")
                    if row["suggested"]:
                        n = len(row["suggested"])
                        with ui.row().classes("items-center gap-1 no-wrap rz-warn").mark("badge-suggestions"):
                            ui.icon("lightbulb")
                            ui.label(f"{n} suggestion{'s' if n != 1 else ''}")

            def paint_edits(trim_saved: bool = False) -> None:
                paint_heads()
                if trim_saved and view.get("trim_box") is not None:  # else the times being typed would be lost
                    render_trim()

            data["painters"][row["rel"]] = paint_edits
            paint_heads()

            def render_trim(typed: tuple | None = None) -> None:
                """The part of the song a run uses: two times, saved by their own button. `typed`: times that were
                typed before a redraw and are not saved."""
                rel, seconds = row["rel"], float(row["duration"] or 0.0)
                trim = data["trims"].get(rel)
                saved = (dataset.fmt_time(trim[0]), dataset.fmt_time(trim[1])) if trim else ("", "")
                shown = typed or saved
                view["trim_box"].clear()
                with view["trim_box"]:
                    with ui.row().classes("w-full items-center gap-3"):
                        start = ui.input("Trim start", value=shown[0], placeholder="0:00") \
                            .props("outlined dense stack-label").classes("w-32 rz-num").mark("trim-start")
                        end = ui.input("Trim end", value=shown[1],
                                       placeholder=dataset.fmt_time(round(seconds, 1)) or "0:00") \
                            .props("outlined dense stack-label").classes("w-32 rz-num").mark("trim-end")

                        def unsaved_times() -> tuple | None:
                            now = (str(start.value or "").strip(), str(end.value or "").strip())
                            return now if now != saved else None

                        data["trim_fns"][rel] = unsaved_times

                        async def fill_silence() -> None:
                            try:
                                found = await run.io_bound(dataset.find_silence, row["path"])
                            except ValueError as e:
                                notify_error(e)
                                return
                            start.set_value(dataset.fmt_time(found[0]) if found[0] else "")
                            end.set_value(dataset.fmt_time(found[1]))
                            if not found[0] and found[1] is None:
                                ui.notify("No silence at the start or the end.")

                        async def save() -> None:
                            try:
                                times = dataset.parse_time(start.value), dataset.parse_time(end.value)
                            except ValueError as e:
                                notify_error(e)
                                return
                            await save_trim(rel, *times)

                        button("Fill from silence", icon="graphic_eq", on_click=fill_silence).mark("trim-silence")
                        button("Save trim", icon="content_cut", on_click=save).mark("trim-save")
                        if trim:
                            button("Clear trim", on_click=lambda: save_trim(rel, None, None)).mark("trim-clear")
                    if trim:
                        ui.label(f"A run uses {dataset.fmt_clock(kept_seconds(seconds, trim))} of "
                                 f"{dataset.fmt_clock(seconds)}. The players play the whole file.").classes("rz-hint")
                        if row["has_lyrics"]:
                            ui.label("The lyrics are not cut: take out the lines that are sung in the part you cut, or the "
                                     "song trains with words that are not in it.").classes("text-sm rz-warn") \
                                .mark("trim-lyrics")
                    else:
                        ui.label("Leave a field empty to keep that end. Times are seconds (83.5) or minutes and seconds "
                                 "(1:23.5).").classes("rz-hint")

            def apply(new: dict, drafts: dict | None = None, summary: bool = True) -> None:
                """Replace the row's data (the dict is shared with the table) and redraw it; unsaved text typed in the
                open row stays in its fields when `drafts` holds it. `summary`: also count the songs again."""
                row.clear()
                row.update(new)
                data["rev"] += 1
                paint_heads()
                if built["done"]:
                    render_editor(drafts)
                    if view["stems_shown"] != row.get("stems"):  # the prepare job made (or rewrote) the stems
                        background_tasks.create(render_stems())
                if summary:
                    update_summary()

            # refresh_rows changes many rows in a row and counts once itself
            data["views"][row["rel"]] = lambda new: apply(new, view["current"](), summary=False)

            async def reload_row(drafts: dict | None = None) -> None:
                new = await run.io_bound(dataset.song_row, Path(row["path"]), Path(ds_dir))
                apply(new, drafts)

            async def render_stems() -> None:
                """Players for the two current stems (nothing when there are none), under the player of the mix."""
                box = view["stems_box"]
                files = await run.io_bound(prep.stem_files, ds_dir, row["path"])
                view["stems_shown"] = await run.io_bound(prep.stem_stamp, ds_dir, row["path"]) if files else None
                box.clear()
                if not files:
                    return
                with box:
                    for name, label in prep.STEM_LABELS.items():
                        ui.label(f"{label} stem").classes("text-sm rulz-muted").mark(f"stem-{name}")
                        await audio_player(prep.stems_dir(ds_dir), files[name])

            def render_editor(drafts: dict | None = None) -> None:
                drafts = drafts or {}
                editor = view["editor"]
                editor.clear()
                with editor:
                    w: dict = {}

                    def suggestion(field: str) -> None:
                        info = prep.field_info(row["prep"], field)
                        if not info or info.get("status") != "suggested":
                            return
                        label = prep.FIELD_LABELS[field]
                        with ui.column().classes("rz-suggest gap-1").mark(f"suggestion-{field}"):
                            with ui.row().classes("items-center gap-1 no-wrap rz-hint"):
                                ui.icon("lightbulb").classes("text-base")
                                ui.label(f"Suggested {label}, from {prep.source_text(info)}")
                            ui.label(fmt_bpm(info.get("value")) if field == "bpm" else str(info.get("value") or "")) \
                                .classes("rz-suggest-text" + (" rulz-mono" if field in ("lyrics", "caption") else ""))
                            with ui.row().classes("gap-2"):
                                button("Accept", icon="check", on_click=lambda f=field: resolve(f, "accept")) \
                                    .mark(f"accept-{field}")
                                button("Dismiss", icon="close", on_click=lambda f=field: resolve(f, "dismiss")) \
                                    .mark(f"dismiss-{field}")

                    def read_marker(field: str) -> None:
                        info = prep.field_info(row["prep"], field)
                        if field not in row["read"] or not info:
                            return
                        with ui.row().classes("items-center gap-1 no-wrap rz-warn").mark(f"read-{field}"):
                            ui.icon("visibility").classes("text-base")
                            ui.label(f"Written by the prepare step ({prep.source_text(info)}): read it through, then "
                                     f"Save or Looks right.").classes("text-xs")

                    w["caption"] = ui.textarea("Caption", value=drafts.get("caption", row["caption"])) \
                        .props("outlined autogrow").classes("w-full")
                    read_marker("caption")
                    suggestion("caption")
                    w["lyrics"] = ui.textarea("Lyrics", value=drafts.get("lyrics", row["lyrics"])) \
                        .props("outlined autogrow").classes("w-full rulz-mono")
                    read_marker("lyrics")
                    suggestion("lyrics")
                    with ui.row().classes("w-full items-start gap-3"):
                        with ui.column().classes("gap-1"):
                            w["bpm"] = ui.input("BPM", value=drafts.get("bpm", fmt_bpm(row["bpm"]))) \
                                .props("outlined dense").classes("w-32 rz-num")
                            read_marker("bpm")
                            suggestion("bpm")
                        with ui.column().classes("gap-1"):
                            w["keyscale"] = ui.input("Key", value=drafts.get("keyscale", row["keyscale"] or ""),
                                                     placeholder="A minor") \
                                .props("outlined dense stack-label").classes("w-44")
                            read_marker("keyscale")
                            suggestion("keyscale")
                    ui.label("Save writes the caption and lyrics files next to the song (UTF-8, LF) and BPM and key into the "
                             "song's JSON file, keeping its other keys.").classes("rz-hint")
                    with ui.row().classes("gap-2"):
                        save_btn = button("Save", icon="save").mark("save-song")
                        revert_btn = button("Revert")
                        if row["read"]:
                            button("Looks right", icon="done_all", on_click=lambda: looks_right()).mark("looks-right")
                        button("Prepare this song", icon="auto_fix_high",
                               on_click=lambda: start_prep(only=[row["rel"]], redo=True)).mark("prepare-song")

                    # what the editor showed when it was opened: Save and the drafts carried over a redraw hold only
                    # what the user changed from it, never a stale copy of a field the prepare job rewrote meanwhile
                    base = {"caption": row["caption"], "lyrics": row["lyrics"], "bpm": fmt_bpm(row["bpm"]),
                            "keyscale": str(row["keyscale"] or "")}

                    def current() -> dict:
                        """The fields the user changed from `base`, with their text."""
                        out = {}
                        for key in ("caption", "lyrics"):
                            if dataset.normalize_text(w[key].value) != dataset.normalize_text(base[key]):
                                out[key] = w[key].value or ""
                        if str(w["bpm"].value or "").strip() != base["bpm"]:
                            out["bpm"] = w["bpm"].value
                        if (w["keyscale"].value or "").strip() != base["keyscale"]:
                            out["keyscale"] = w["keyscale"].value or ""
                        return out

                    view["current"] = current

                    def differs() -> bool:
                        return bool(current())

                    def changed() -> None:
                        d = differs()
                        save_btn.set_enabled(d)
                        revert_btn.set_enabled(d)

                    async def do_save() -> None:
                        r = ds_dir
                        edited = current()  # only these are written: the rest may have been rewritten since the editor opened
                        text_keys = [k for k in ("caption", "lyrics") if k in edited]
                        meta_keys = [k for k in ("bpm", "keyscale") if k in edited]
                        try:
                            dataset.parse_bpm(w["bpm"].value)  # a bad BPM stops before anything is written
                            written = await run.io_bound(dataset.save_sidecars, row["path"], r,
                                                         w["caption"].value or "", w["lyrics"].value or "",
                                                         text_keys) if text_keys else []
                            meta = await run.io_bound(dataset.save_meta, row["path"], r, w["bpm"].value,
                                                      w["keyscale"].value or "", meta_keys) if meta_keys else []
                        except (OSError, ValueError) as e:
                            notify_error(e)
                            return
                        saved = [("caption" if p.name.endswith(".caption.txt") else "lyrics") for p in written] + meta
                        try:
                            for field in [f for f in saved if f in row["read"]]:
                                await run.io_bound(prep.mark_reviewed, r, row["path"], field)
                        except Exception as e:  # noqa: BLE001
                            notify_error(f"Saved, but could not mark the fields as read through: {e}")
                        await reload_row()
                        names = [p.name for p in written] + ([Path(row["path"]).with_suffix(".json").name] if meta else [])
                        notify_ok("Saved " + ", ".join(names) if names else "Nothing to save.")

                    def do_revert() -> None:
                        render_editor()

                    async def resolve(field: str, action: str) -> None:
                        drafts_now = current()
                        if action == "accept":
                            drafts_now.pop(field, None)  # the accepted text becomes the field's value
                        try:
                            await run.io_bound(prep.resolve, ds_dir, row["path"], field, action)
                        except Exception as e:  # noqa: BLE001
                            notify_error(e)
                            return
                        await reload_row(drafts_now)
                        notify_ok(f"Suggested {prep.FIELD_LABELS[field]} {'accepted' if action == 'accept' else 'dismissed'}.")

                    async def looks_right() -> None:
                        drafts_now = current()
                        try:
                            for field in list(row["read"]):
                                await run.io_bound(prep.mark_reviewed, ds_dir, row["path"], field)
                        except Exception as e:  # noqa: BLE001
                            notify_error(e)
                            return
                        await reload_row(drafts_now)

                    for el in w.values():
                        el.on_value_change(lambda _: changed())
                    save_btn.on_click(do_save)
                    revert_btn.on_click(do_revert)
                    changed()

            async def fill() -> None:
                built["done"] = True
                pending = data["drafts"].pop(row["rel"], None)  # edits kept through a redraw come back
                if pending:  # taken before the waveform loads: a redraw meanwhile stores them again (render_rows)
                    view["current"] = lambda: dict(pending)
                with body:
                    holder = ui.column().classes("w-full")
                    with holder:
                        await audio_player(ds_dir, row["path"])
                    if data["current_fns"].get(row["rel"]) is not mine:
                        return  # redrawn while the waveform loaded: the new row has the edits, this one is gone
                    view["stems_box"] = ui.column().classes("w-full gap-1")
                    view["trim_box"] = ui.column().classes("w-full gap-1")
                    view["editor"] = ui.column().classes("w-full gap-2")
                render_trim(data["trim_drafts"].pop(row["rel"], None))
                render_editor(pending)
                await render_stems()

            exp.on_value_change(lambda e: fill() if e.value and not built["done"] else None)
            if row["rel"] in data["drafts"] or row["rel"] in data["trim_drafts"]:
                exp.set_value(True)  # reopen the row that had unsaved edits

        async def render_duplicates() -> None:
            """The pairs of the duplicate report that are not dismissed, each song with its own player."""
            path, gen = root(), data["gen"]
            data["dup_draw"] = draw = data.get("dup_draw", 0) + 1

            def replaced() -> bool:  # another folder was loaded, or the list was drawn again (a pair dismissed)
                return gen != data["gen"] or draw != data["dup_draw"]

            dup_box.clear()
            data["exclude_boxes"]["duplicates"] = []
            if not path:
                dup_info.set_text("")
                return
            checked, pairs = await run.io_bound(prep.duplicate_pairs, path)
            unchecked = await run.io_bound(prep.duplicates_unchecked, path) if checked else []
            if replaced():
                return
            gap = (f" {len(unchecked)} song{'s' if len(unchecked) != 1 else ''} could not be compared (see the song's "
                   "notes); run Find duplicates again.") if unchecked else ""
            data["pairs"] = pairs
            if not pairs:
                dup_info.set_text(("No possible duplicates." + gap) if checked else
                                  "Not checked yet: tick Find duplicates in Prepare and run it.")
                return
            shown = pairs[:data["dup_limit"]]
            dup_info.set_text(f"{len(pairs)} possible pair{'s' if len(pairs) != 1 else ''}"
                              + (f", {len(shown)} shown" if len(shown) < len(pairs) else "") + "." + gap)
            with dup_box:
                for pair in shown:
                    with ui.column().classes("rz-suggest gap-2 w-full").mark("duplicate-pair"):
                        with ui.row().classes("w-full items-center gap-3"):
                            ui.label(f"Similarity {float(pair.get('score') or 0.0):.3f}").classes("text-sm rz-num rz-warn")
                            button("Not the same song", icon="close",
                                   on_click=lambda p=pair: dismiss_duplicate(p)).mark("dismiss-duplicate")
                        with ui.row().classes("w-full gap-4 no-wrap items-start"):
                            for key in ("a", "b"):
                                with ui.column().classes("flex-1 gap-1 min-w-0"):
                                    with ui.row().classes("w-full items-center gap-3 no-wrap"):
                                        ui.label(pair[key]).classes("rulz-mono text-sm")
                                        exclude_box(pair[key], "duplicates", f"exclude-pair-{pair[key]}")
                                    await audio_player(path, Path(path) / pair[key])
                                    if replaced():
                                        return
                if len(shown) < len(pairs):
                    async def more() -> None:
                        data["dup_limit"] += DUPLICATES_SHOWN
                        await render_duplicates()
                    button(f"Show more ({len(pairs) - len(shown)} left)", on_click=more)

        def paint_health(report: dict) -> None:
            health_box.clear()
            data["exclude_boxes"]["health"] = []
            c = report["counts"]
            if report["stopped"]:
                health_info.set_text("Stopped.")
                return
            if not report["checked"]:
                health_info.set_text("No songs to check.")
                return
            health_info.set_text(
                f"{report['checked']} songs checked: {report['flagged']} need a look "
                f"({c['error']} problem{'s' if c['error'] != 1 else ''}, {c['warn']} to check, {c['info']} "
                f"note{'s' if c['info'] != 1 else ''}).")
            with health_box:
                for issue in report["dataset"]:
                    with ui.row().classes("items-start gap-2 no-wrap").mark("health-dataset"):
                        ui.icon("warning").classes("text-base rz-warn")
                        ui.label(issue["text"]).classes("text-sm")
            # the worst first (a song's own issues are in that order): a long report is drawn in parts
            flagged = sorted(((rel, res) for rel, res in report["songs"].items() if res["issues"]),
                             key=lambda x: health.SEVERITY_ORDER.get(x[1]["issues"][0]["severity"], 9))
            health_rows(flagged)

        def health_rows(flagged: list[tuple[str, dict]], first: int = 0) -> None:
            """Draw the report's rows from `first` on, ROWS_SHOWN at a time, with a Show more for the rest."""
            end = first + ROWS_SHOWN
            with health_box:
                for rel, res in flagged[first:end]:
                    issues = [i for i in res["issues"] if i["severity"] != "info"] or []
                    notes = [i for i in res["issues"] if i["severity"] == "info"]
                    shown = issues + notes
                    with ui.row().classes("items-start gap-2 no-wrap w-full").mark(f"health-{rel}"):
                        icon = "error" if any(i["severity"] == "error" for i in shown) else \
                            ("warning" if issues else "info")
                        ui.icon(icon).classes("text-base " + ("rz-warn" if issues else "rulz-muted"))
                        ui.label(rel).classes("rulz-mono text-sm").style("min-width: 12rem")
                        ui.label(" ".join(i["text"] for i in shown)).classes(
                            "text-sm flex-1" + ("" if issues else " rulz-muted"))
                        silence = res["facts"].get("silence") or {}
                        if max(silence.get("head") or 0.0, silence.get("tail") or 0.0) >= health.SILENCE_EDGE_S:
                            button("Trim silence", icon="content_cut",
                                   on_click=lambda r=rel, facts=res["facts"]: trim_silence(r, facts)) \
                                .mark(f"trim-health-{rel}")
                        exclude_box(rel, "health", f"exclude-health-{rel}")
                if len(flagged) > end:
                    def more() -> None:
                        health_box.remove(more_btn)
                        health_rows(flagged, end)
                    more_btn = button(f"Show more ({len(flagged) - end} left)", on_click=more).mark("health-more")

        async def trim_silence(rel: str, facts: dict) -> None:
            trim = data["trims"].get(rel)
            try:
                times = dataset.silence_trim(facts, trim)  # a trim set by hand is only made tighter
            except ValueError as e:
                notify_error(e)
                return
            if trim and list(times) == trim:
                ui.notify(f"The trim of {rel} already cuts this silence.")
                return
            await save_trim(rel, *times)

        def check_health() -> None:
            path = root()
            if not path:
                return
            if st.health is None or not st.health.running:  # else another tab started one: this page shows that one
                st.health = HealthCheck(path)
                background_tasks.create(st.health.work(st), name="health check")
            follow_health()

        def follow_health() -> None:
            """Show the running check, with its Stop, until it ends."""
            data["health_check"] = st.health
            health_btn.disable()
            health_stop_btn.set_visibility(True)
            health_timer.activate()
            sync_health()

        def stop_health() -> None:
            if data["health_check"] is not None:
                data["health_check"].stop = True

        def sync_health() -> None:
            check = data["health_check"]
            if check is None:
                return
            if check.running:
                health_info.set_text(check.text + ("..." if check.path == root() else f" in {check.path}..."))
                return
            if data["loading"] or ("path" not in data and (folder.value or "").strip()):
                return  # the report's rows need the folder's excluded songs and trims
            data["health_check"] = None
            health_timer.deactivate()
            health_btn.enable()
            health_stop_btn.set_visibility(False)
            health_info.set_text("")
            if check.error is not None:
                notify_error(check.error)
            elif check.report is not None and check.path == root():
                paint_health(check.report)

        health_timer = ui.timer(0.5, sync_health, active=False)
        if st.health is not None and st.health.running:
            follow_health()
        health_btn.on_click(check_health)

        async def dismiss_duplicate(pair: dict) -> None:
            try:
                await run.io_bound(prep.dismiss_duplicate, root(), pair["a"], pair["b"])
            except Exception as e:  # noqa: BLE001
                notify_error(e)
                return
            held_out, held_out_auto = await run.io_bound(dataset.read_held_out, root())
            data["held_out"], data["held_out_auto"] = set(held_out), held_out_auto
            data["rev"] += 1  # the duplicate report changed: the "need preparing" count may too
            sync_held_out_boxes()
            update_summary()
            await render_duplicates()
            notify_ok("Marked as not the same song.")

        def update_summary() -> None:
            kept = kept_rows()
            s = dataset.summarize(kept)
            data["summary"] = s
            summary.set_text(f"{s['songs']} songs, {s['minutes']:.1f} minutes, {s['with_lyrics']} with lyrics, "
                             f"{s['with_captions']} with captions"
                             + (f", {len(data['rows']) - len(kept)} excluded." if len(kept) < len(data["rows"]) else "."))
            size = dataset.estimate_cache_bytes(s["minutes"], s["songs"])
            estimate.set_text(f"Expected cache size: about {dataset.human_bytes(size)} (an estimate: about "
                              f"{dataset.CACHE_MB_PER_MINUTE:g} MB per minute of audio for the latents plus "
                              f"{dataset.CACHE_MB_PER_SONG:g} MB per song for the text conditioning).")
            rows = data["rows"]
            if rows:
                held_n = sum(1 for r in kept if r["rel"] in data["held_out"])
                held_out_info.set_text(f"{held_n} of {len(kept)} songs held out"
                                       + (" (automatic)" if data["held_out_auto"] else ""))
            else:
                held_out_info.set_text("")
            paint_prep_info()
            request_missing()
            bulk.sync()
            # one primary button: Encode, unless the dataset has no captions or lyrics at all, then Prepare all
            nothing = bool(rows) and s["with_captions"] == 0 and s["with_lyrics"] == 0
            set_button_kind(prep_all_btn, "primary" if nothing else "secondary")
            set_button_kind(encode_btn, "secondary" if nothing else "primary")
            sync_prep_buttons()

        # "N songs need preparing" reads every song's records and, with Find duplicates ticked, its cached embedding: far
        # too slow for the event loop. It is counted in a worker thread, once per state: the answer is kept under a key
        # (folder, song data revision, prepare-job epoch, the ticked boxes) and counted again only when the key changes.
        miss: dict = {"key": None, "value": 0, "running": False}

        def missing_key() -> tuple:
            return (data.get("path"), data["rev"], data["prep_epoch"],
                    tuple(bool(form.get(k)) for k in ("lyrics", "captions", "analysis", "stems", "lyrics_vocals", "duplicates",
                                                         "timing")))

        def paint_prep_info() -> None:
            rows = data["rows"]
            if not rows:
                prep_info.set_text("")
                return
            reading = sum(1 for r in rows if r["read"])
            waiting = sum(1 for r in rows if r["suggested"])
            parts = [f"{miss['value']} of {len(rows)} songs need preparing"]
            if reading:
                parts.append(f"{reading} to read through")
            if waiting:
                parts.append(f"{waiting} with suggestions waiting")
            prep_info.set_text(", ".join(parts) + ".")

        async def compute_missing() -> None:
            if miss["running"]:  # the running count starts another round when the key changed meanwhile
                return
            miss["running"] = True
            try:
                for _ in range(20):
                    key = missing_key()
                    if key == miss["key"]:
                        break
                    rows = [dict(r) for r in data["rows"]]  # copies: the page may rewrite a row while the thread reads
                    try:
                        value = await run.io_bound(prep.missing_count, rows, dict(form), data.get("path") or "")
                    except Exception:  # noqa: BLE001  (a vanished folder: the old count stays)
                        break
                    if key == missing_key():
                        miss["key"], miss["value"] = key, value
            finally:
                miss["running"] = False
            paint_prep_info()
            sync_prep_buttons()

        def request_missing() -> None:
            if missing_key() != miss["key"] and not miss["running"]:
                background_tasks.create(compute_missing())

        async def maybe_load() -> None:
            if (folder.value or "").strip() != data.get("path"):
                await load()

        async def load() -> None:
            data["loading"] += 1
            try:
                await load_folder()
            finally:
                data["loading"] -= 1

        async def load_folder() -> None:
            path = (folder.value or "").strip()
            data["gen"] += 1
            gen = data["gen"]  # every await below is followed by a check: a slow older folder must not paint over this one
            data["path"] = path
            data["rows"] = []
            data["rev"] += 1
            data["limit"] = ROWS_SHOWN
            data["dup_limit"] = DUPLICATES_SHOWN
            data["views"] = {}
            data["held_boxes"] = {}
            data["held_out"] = set()
            data["held_out_auto"] = True
            data["excluded"], data["trims"], data["painters"] = set(), {}, {}
            data["exclude_boxes"] = {"songs": [], "duplicates": [], "health": []}
            data["drafts"] = {}
            data["current_fns"] = {}
            data["trim_drafts"], data["trim_fns"] = {}, {}
            data["more_btn"] = None
            container.clear()
            dup_box.clear()
            dup_info.set_text("")
            health_box.clear()
            health_info.set_text("")
            held_out_info.set_text("")
            encode_btn.disable()
            prep_all_btn.disable()
            prep_missing_btn.disable()
            prep_info.set_text("")
            bulk.reset()
            if not path:
                summary.set_text("Choose a folder to list its songs.")
                return
            try:
                rows = await run.io_bound(dataset.load_songs, path)
            except (OSError, ValueError) as e:
                if gen == data["gen"]:
                    summary.set_text(str(e))
                return
            if gen != data["gen"]:
                return
            audio.ROOTS.add(path)
            st.dataset_dir = path
            data["rows"] = rows
            data["rev"] += 1
            held_out, held_out_auto = await run.io_bound(dataset.read_held_out, path, [r["rel"] for r in rows])
            if gen != data["gen"]:
                return
            data["held_out"] = set(held_out)
            data["held_out_auto"] = held_out_auto
            try:
                excluded, data["trims"] = await run.io_bound(song_edits, path)
            except (OSError, ValueError) as e:  # a file the trainer would refuse too
                notify_error(e)
                excluded = []
            if gen != data["gen"]:
                return
            data["excluded"] = {r["rel"] for r in rows} & set(excluded)
            rights = await run.io_bound(dataset.read_rights, path)
            lrclib = await run.io_bound(dataset.read_lrclib, path)
            await bulk.load()
            await compute_missing()  # the "need preparing" count is right the first time the rows show
            if gen != data["gen"]:
                return
            rights_source.set_value(rights["source"] if rights["source"] in dataset.RIGHTS_SOURCES else "own")
            rights_note.set_value(rights["note"])
            rights_state.set_text("Rights saved in this folder." if rights["source"] != "unknown"
                                  else "No rights saved in this folder yet: exports will say unknown.")
            lrclib_sw.set_value(lrclib)
            update_summary()
            render_rows()
            await render_duplicates()
            if gen != data["gen"]:
                return
            if not rows:
                summary.set_text("No audio files found (wav, flac, mp3, ogg, m4a, aac, opus). Hidden files and folders are skipped.")
            sync_encode()

        async def save_rights() -> None:
            path = root()  # the folder whose rights the card shows
            if not path or not await run.io_bound(Path(path).is_dir):
                notify_error("Choose a dataset folder first.")
                return
            try:
                await run.io_bound(dataset.save_rights, path, rights_source.value, rights_note.value or "")
            except (OSError, ValueError) as e:
                notify_error(e)
                return
            rights_state.set_text("Rights saved in this folder.")
            notify_ok("Rights saved.")

        # ---- Prepare ---------------------------------------------------------------------------------------
        for key, el in (("lyrics", chk_lyrics), ("captions", chk_captions), ("analysis", chk_analysis),
                        ("lyrics_source", source_sel), ("stems", chk_stems), ("lyrics_vocals", chk_lyrics_vocals),
                        ("duplicates", chk_duplicates), ("timing", chk_timing)):
            el.on_value_change(lambda e, k=key: (form.__setitem__(k, e.value), update_summary()))
        chk_lyrics.on_value_change(lambda e: (source_sel.set_enabled(bool(e.value)),
                                              chk_lyrics_vocals.set_enabled(bool(e.value))))
        source_sel.set_enabled(bool(form["lyrics"]))
        chk_lyrics_vocals.set_enabled(bool(form["lyrics"]))

        def sync_prep_buttons() -> None:
            idle = not prep_stop_btn.visible and not busy_reason()
            for btn in (prep_all_btn, prep_missing_btn):
                btn.set_enabled(idle and bool(data["rows"]))
            prep_missing_btn.set_enabled(idle and miss["value"] > 0)

        async def refresh_rows() -> None:
            """Read the songs again after a preparation and redraw the rows that changed (unsaved text stays)."""
            path, gen = root(), data["gen"]
            if not path:
                return
            try:
                fresh = await run.io_bound(dataset.load_songs, path)
            except (OSError, ValueError):
                return
            if gen != data["gen"]:
                return
            by_rel = {r["rel"]: r for r in fresh}
            for old in data["rows"]:
                new = by_rel.get(old["rel"])
                if new is None or new == old:
                    continue
                view = data["views"].get(old["rel"])
                if view is not None:
                    view(new)
                else:
                    old.clear()
                    old.update(new)
            try:
                held_out, held_out_auto = await run.io_bound(dataset.read_held_out, path, list(by_rel))
            except (OSError, ValueError):  # the old marks stay; the rows' new texts are still counted below
                held_out, held_out_auto = data["held_out"], data["held_out_auto"]
            if gen != data["gen"]:
                return
            data["held_out"], data["held_out_auto"] = set(held_out), held_out_auto
            data["rev"] += 1
            sync_held_out_boxes()
            update_summary()
            await render_duplicates()

        async def after_bulk() -> None:
            await refresh_rows()
            if (search.value or "").strip():  # the filter reads the captions: some may have come in or gone out of it
                render_rows()

        async def sync_prep() -> None:
            running = st.prep.is_running()
            job_dir = st.prep.current_job_dir()
            status = read_status(job_dir) if job_dir else None
            name = prep_display_state(status, running) if job_dir else "none"
            prep_status_row.set_visibility(name != "none")
            prep_badge.set(name)
            steps = int((status or {}).get("steps") or 0)
            step = int((status or {}).get("step") or 0)
            label = f"{step} of {steps} songs" if steps else ""
            prep_state.set_text(f"{label}   {job_dir.name}".strip() if job_dir else "")
            prep_bar.set_visibility(running)
            prep_bar.set_value(min(1.0, step / steps) if steps else 0.0)
            prep_stop_btn.set_visibility(running)
            reason = busy_reason()
            prep_note.set_text("" if running else reason)
            sync_prep_buttons()
            if running:
                data["prep_running"] = True
            elif data["prep_running"]:
                data["prep_running"] = False
                data["prep_epoch"] += 1  # the job wrote records, embeddings and the duplicate report: count again
                if name == "done":
                    notify_ok("Preparation finished.")
                elif name == "stopped":
                    ui.notify("Preparation stopped. What was written stays.", type="warning")
                else:
                    notify_error("Preparation ended: " + str((status or {}).get("error") or name))
                await refresh_rows()

        async def start_prep(*, only: list[str] | None = None, redo: bool = False) -> None:
            path = root()
            if not Path(path).is_dir() or not data["rows"]:
                notify_error("Choose a dataset folder with songs first.")
                return
            reason = busy_reason()
            if reason:
                notify_error(reason)
                return
            try:
                args = prep.build_args(form, only=only, redo=redo, hf_cache_dir=st.settings.hf_cache_dir)
            except ValueError as e:
                notify_error(e)
                return
            try:
                if await run.io_bound(dataset.read_lrclib, path) != bool(lrclib_sw.value):
                    await run.io_bound(dataset.save_lrclib, path, bool(lrclib_sw.value))
            except (OSError, ValueError) as e:
                notify_error(e)
                return
            job_dir = prep_job_dir(st.output_root(), path, prep.utc_stamp())
            try:
                st.prep.start(job_dir, path, args)
            except JobError as e:
                notify_error(e)
                return
            except OSError as e:
                notify_error(f"Could not start the prepare step: {e}")
                return
            data["prep_running"] = True
            notify_ok("Preparing " + ("this song." if only else "the songs."))
            sync_encode()
            await sync_prep()

        async def stop_prep() -> None:
            if not await confirm("Stop preparing?", "The job stops after the song it is on. Everything it has already "
                                 "written stays.", ok_label="Stop", primary=False):
                return
            if not st.prep.request_stop():
                notify_error("No preparation job is running.")
                return
            notify_ok("Stop requested.")

        prep_all_btn.on_click(lambda: start_prep(redo=True))
        prep_missing_btn.on_click(lambda: start_prep())
        prep_stop_btn.on_click(stop_prep)

        # ---- Encode ----------------------------------------------------------------------------------------
        def sync_encode() -> None:
            enc = st.encoder
            running = enc.is_running()
            cancel_btn.set_visibility(running)
            busy = running or st.jobs.is_running() or st.prep.is_running()
            has_songs = bool(data["rows"])
            encode_btn.set_enabled(has_songs and not busy)
            if running:
                encode_state.set_text("Encoding...")
            elif enc.proc is not None:
                enc.finish()
                code = enc.returncode
                encode_state.set_text("Encode finished." if code == 0 else f"Encode ended with exit code {code}: see the log.")
            elif st.jobs.is_running():
                encode_state.set_text("A training job is running: encoding waits for it.")
            elif st.prep.is_running():
                encode_state.set_text("A dataset preparation job is running: encoding waits for it.")
            else:
                encode_state.set_text("")
            text = (enc.tail(200) if running else "") or enc.last_log
            if text or running:
                log_box.set_visibility(True)
                if text != log_box.text:
                    log_box.set_text(text)

        async def start_encode() -> None:
            path = root()  # the songs on the page, not a path still being typed
            reason = busy_reason()
            if reason:
                notify_error(reason)
                return
            st.encoder.finish()  # an earlier encode's log and temp folder, if no page was open when it ended
            tmp = tempfile.mkdtemp(prefix="rulzmusic-encode-")
            try:
                config = Path(tmp) / "config.yaml"
                config.write_text(encode_config_text(st.form, path, tmp, st.settings.hf_cache_dir), encoding="utf-8")
                st.encoder.start(config, Path(tmp) / "encode.log")
            except Exception as e:  # noqa: BLE001
                shutil.rmtree(tmp, ignore_errors=True)
                notify_error(e)
                return
            st.encoder.tmp_dirs.append(tmp)
            sync_encode()

        encode_btn.on_click(start_encode)
        encode_btn.disable()
        prep_all_btn.disable()
        prep_missing_btn.disable()
        search.on_value_change(lambda _: (render_rows(), bulk.filter_changed()))
        folder.on("keydown.enter", maybe_load)
        folder.on("blur", maybe_load)
        ui.timer(1.0, sync_encode)  # its own timer: sync_prep may wait seconds for refresh_rows
        ui.timer(1.0, sync_prep)
        ui.timer(0.1, sync_encode, once=True)
        ui.timer(0.1, sync_prep, once=True)
        if (folder.value or "").strip():
            ui.timer(0.2, load, once=True)
