"""Dataset: the songs of a folder, in-place caption and lyrics editing, the dataset's rights, preparing the songs
(captions, lyrics, BPM and key written by models and detectors, shown as suggestions next to the user's own text),
and Encode."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import yaml
from nicegui import run, ui

from . import audio, dataset, prep, state
from .frame import STATUS, StatusBadge, confirm, frame, notify_error, notify_ok
from .jobs import JobError, encode_command, prep_display_state, prep_job_dir, read_status  # noqa: F401  (encode_command: the default EncodeJob command)
from .player import audio_player
from .runconfig import to_config
from .theme import button, set_button_kind
from .widgets import card, folder_input, page_title

ROWS_SHOWN = 100


def encode_config_text(form: dict, dataset_dir: str, out_dir: str, hf_cache_dir: str = "") -> str:
    """The config of an encode-only run: the Train page's model settings for this dataset. The `samples` block is
    left out (encoding does not use it), so an older RunConfig that does not know it still reads the file."""
    f = {**form, "dataset": dataset_dir, "output_root": out_dir, "name": "encode"}
    cfg = to_config(f, hf_cache_dir)
    cfg["output_dir"] = out_dir
    cfg.pop("samples", None)
    return yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)


def fmt_bpm(value) -> str:
    """A BPM as text for the field: 120 and 120.0 both read "120"."""
    if value in ("", None):
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return str(int(number)) if number == int(number) else str(round(number, 2))


def build() -> None:
    st = state.get()
    data: dict = {"rows": [], "limit": ROWS_SHOWN, "summary": None, "tmp": None, "views": {}, "prep_running": False}
    form = st.prep_form
    for key, value in prep.default_form().items():
        form.setdefault(key, value)
    with frame("dataset"):
        page_title("Dataset", "The songs a run trains on, with their captions and lyrics. Nothing is written until you press Save.")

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
            lrclib_sw = ui.switch(prep.LRCLIB_LABEL, value=False)
            ui.label("Saved in the dataset folder (.rulz_dataset.json) when you start. Off by default.").classes("rz-hint")
            ui.label(prep.DOWNLOADS_NOTE).classes("rz-hint")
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
            prep_bar = ui.linear_progress(value=0, show_value=False).props("rounded size=8px")
            prep_bar.set_visibility(False)
            prep_note = ui.label("").classes("text-sm rz-warn")

        with card("Songs", "queue_music"):
            with ui.row().classes("w-full items-center gap-3"):
                search = ui.input(placeholder="Filter by file name or caption").props("outlined dense clearable") \
                    .classes("w-72")
                count = ui.label("").classes("rz-hint")
            with ui.row().classes("rz-song-head rz-song-cols"):
                for head in ("File", "Length", "Caption", "Lyrics", "BPM / key", "Prepared"):
                    ui.label(head)
            container = ui.column().classes("w-full gap-0")

        with card("Encode", "memory", "Turns every song into the training cache (VAE latents and text conditioning). "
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
            return (folder.value or "").strip()

        def busy_reason() -> str:
            """Why no job can start now, or an empty text."""
            if st.prep.is_running():
                return "A dataset preparation job is running. Wait for it to end or stop it."
            if st.jobs.is_running():
                return "A training job is running. Wait for it to end or stop it on the Monitor page."
            if st.encoder.is_running():
                return "An encode is running. Wait for it to end or cancel it."
            return ""

        def render_rows() -> None:
            needle = (search.value or "").strip().lower()
            matching = [r for r in data["rows"] if not needle or needle in r["rel"].lower()
                        or needle in (r["caption"] or "").lower()]
            container.clear()
            data["views"] = {}
            count.set_text(f"{len(matching)} of {len(data['rows'])} shown" if needle else "")
            with container:
                for row in matching[:data["limit"]]:
                    song(row)
                if len(matching) > data["limit"]:
                    def more() -> None:
                        data["limit"] += ROWS_SHOWN
                        render_rows()
                    button(f"Show more ({len(matching) - data['limit']} left)", on_click=more).classes("mt-2")

        def song(row: dict) -> None:
            heads: dict = {}
            view: dict = {"current": lambda: {}, "editor": None}
            with ui.expansion().props("dense").classes("rz-song w-full") as exp:
                with exp.add_slot("header"):
                    with ui.element("div").classes("rz-song-head"):
                        heads["rel"] = ui.label(row["rel"]).classes("rulz-mono")
                        heads["len"] = ui.label(dataset.fmt_clock(row["duration"])).classes("rz-num rulz-muted")
                        heads["caption"] = ui.label("").classes("rulz-muted")
                        with ui.row().classes("items-center gap-1 no-wrap"):
                            heads["lyrics_icon"] = ui.icon("remove").classes("text-base")
                            heads["lyrics"] = ui.label("")
                        heads["meta"] = ui.label("").classes("rulz-muted")
                        heads["flags"] = ui.element("div").classes("rz-song-flags")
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
                heads["flags"].clear()
                with heads["flags"]:
                    if row["read"]:
                        with ui.row().classes("items-center gap-1 no-wrap rz-warn").mark("badge-read"):
                            ui.icon("visibility")
                            ui.label("Read through")
                    if row["suggested"]:
                        n = len(row["suggested"])
                        with ui.row().classes("items-center gap-1 no-wrap rz-warn").mark("badge-suggestions"):
                            ui.icon("lightbulb")
                            ui.label(f"{n} suggestion{'s' if n != 1 else ''}")

            paint_heads()

            def apply(new: dict, drafts: dict | None = None) -> None:
                """Replace the row's data (the dict is shared with the table) and redraw it; unsaved text typed in the
                open row stays in its fields when `drafts` holds it."""
                row.clear()
                row.update(new)
                paint_heads()
                if built["done"]:
                    render_editor(drafts)
                update_summary()

            data["views"][row["rel"]] = lambda new: apply(new, view["current"]())

            async def reload_row(drafts: dict | None = None) -> None:
                new = await run.io_bound(dataset.song_row, Path(row["path"]), Path(root()))
                apply(new, drafts)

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
                        r = root()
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
                            await run.io_bound(prep.resolve, root(), row["path"], field, action)
                        except Exception as e:  # noqa: BLE001
                            notify_error(e)
                            return
                        await reload_row(drafts_now)
                        notify_ok(f"Suggested {prep.FIELD_LABELS[field]} {'accepted' if action == 'accept' else 'dismissed'}.")

                    async def looks_right() -> None:
                        drafts_now = current()
                        try:
                            for field in list(row["read"]):
                                await run.io_bound(prep.mark_reviewed, root(), row["path"], field)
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
                with body:
                    holder = ui.column().classes("w-full")
                    with holder:
                        await audio_player(folder.value.strip(), row["path"])
                    view["editor"] = ui.column().classes("w-full gap-2")
                render_editor()

            exp.on_value_change(lambda e: fill() if e.value and not built["done"] else None)

        def update_summary() -> None:
            s = dataset.summarize(data["rows"])
            data["summary"] = s
            summary.set_text(f"{s['songs']} songs, {s['minutes']:.1f} minutes, {s['with_lyrics']} with lyrics, "
                             f"{s['with_captions']} with captions.")
            size = dataset.estimate_cache_bytes(s["minutes"], s["songs"])
            estimate.set_text(f"Expected cache size: about {dataset.human_bytes(size)} (an estimate: about "
                              f"{dataset.CACHE_MB_PER_MINUTE:g} MB per minute of audio for the latents plus "
                              f"{dataset.CACHE_MB_PER_SONG:g} MB per song for the text conditioning).")
            rows = data["rows"]
            if rows:
                missing = prep.missing_count(rows, form)
                reading = sum(1 for r in rows if r["read"])
                waiting = sum(1 for r in rows if r["suggested"])
                parts = [f"{missing} of {len(rows)} songs need preparing"]
                if reading:
                    parts.append(f"{reading} to read through")
                if waiting:
                    parts.append(f"{waiting} with suggestions waiting")
                prep_info.set_text(", ".join(parts) + ".")
            else:
                prep_info.set_text("")
            # one primary button: Encode, unless the dataset has no captions or lyrics at all, then Prepare all
            nothing = bool(rows) and s["with_captions"] == 0 and s["with_lyrics"] == 0
            set_button_kind(prep_all_btn, "primary" if nothing else "secondary")
            set_button_kind(encode_btn, "secondary" if nothing else "primary")
            sync_prep_buttons()

        async def maybe_load() -> None:
            if (folder.value or "").strip() != data.get("path"):
                await load()

        async def load() -> None:
            path = (folder.value or "").strip()
            data["path"] = path
            data["rows"] = []
            data["limit"] = ROWS_SHOWN
            data["views"] = {}
            container.clear()
            encode_btn.disable()
            prep_all_btn.disable()
            prep_missing_btn.disable()
            prep_info.set_text("")
            if not path:
                summary.set_text("Choose a folder to list its songs.")
                return
            try:
                rows = await run.io_bound(dataset.load_songs, path)
            except (OSError, ValueError) as e:
                summary.set_text(str(e))
                return
            audio.ROOTS.add(path)
            st.dataset_dir = path
            data["rows"] = rows
            rights = dataset.read_rights(path)
            rights_source.set_value(rights["source"] if rights["source"] in dataset.RIGHTS_SOURCES else "own")
            rights_note.set_value(rights["note"])
            rights_state.set_text("Rights saved in this folder." if rights["source"] != "unknown"
                                  else "No rights saved in this folder yet: exports will say unknown.")
            lrclib_sw.set_value(await run.io_bound(dataset.read_lrclib, path))
            update_summary()
            render_rows()
            if not rows:
                summary.set_text("No audio files found (wav, flac, mp3, ogg, m4a, aac, opus). Hidden files and folders are skipped.")
            sync_encode()

        async def save_rights() -> None:
            path = (folder.value or "").strip()
            if not Path(path).is_dir():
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
                        ("lyrics_source", source_sel)):
            el.on_value_change(lambda e, k=key: (form.__setitem__(k, e.value), update_summary()))
        chk_lyrics.on_value_change(lambda e: source_sel.set_enabled(bool(e.value)))
        source_sel.set_enabled(bool(form["lyrics"]))

        def sync_prep_buttons() -> None:
            idle = not prep_stop_btn.visible and not busy_reason()
            for btn in (prep_all_btn, prep_missing_btn):
                btn.set_enabled(idle and bool(data["rows"]))
            prep_missing_btn.set_enabled(idle and prep.missing_count(data["rows"], form) > 0)

        async def refresh_rows() -> None:
            """Read the songs again after a preparation and redraw the rows that changed (unsaved text stays)."""
            path = root()
            if not path or path != data.get("path"):
                return
            try:
                fresh = await run.io_bound(dataset.load_songs, path)
            except (OSError, ValueError):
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
            update_summary()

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
                if name == "done":
                    notify_ok("Preparation finished.")
                elif name == "stopped":
                    ui.notify("Preparation stopped. What was written stays.", type="warning")
                else:
                    notify_error("Preparation ended: " + str((status or {}).get("error") or name))
                await refresh_rows()
            sync_encode()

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
                data["last_log"] = enc.tail(200) or data.get("last_log", "")
                code = enc.returncode
                encode_state.set_text("Encode finished." if code == 0 else f"Encode ended with exit code {code}: see the log.")
                if data["tmp"]:
                    shutil.rmtree(data["tmp"], ignore_errors=True)
                    data["tmp"] = None
            elif st.jobs.is_running():
                encode_state.set_text("A training job is running: encoding waits for it.")
            elif st.prep.is_running():
                encode_state.set_text("A dataset preparation job is running: encoding waits for it.")
            else:
                encode_state.set_text("")
            text = enc.tail(200) or data.get("last_log", "")
            if text or running:
                log_box.set_visibility(True)
                if text != log_box.text:
                    log_box.set_text(text)

        async def start_encode() -> None:
            path = (folder.value or "").strip()
            reason = busy_reason()
            if reason:
                notify_error(reason)
                return
            tmp = tempfile.mkdtemp(prefix="rulzmusic-encode-")
            try:
                config = Path(tmp) / "config.yaml"
                config.write_text(encode_config_text(st.form, path, tmp, st.settings.hf_cache_dir), encoding="utf-8")
                st.encoder.start(config, Path(tmp) / "encode.log")
            except Exception as e:  # noqa: BLE001
                shutil.rmtree(tmp, ignore_errors=True)
                notify_error(e)
                return
            data["tmp"] = tmp
            sync_encode()

        encode_btn.on_click(start_encode)
        encode_btn.disable()
        prep_all_btn.disable()
        prep_missing_btn.disable()
        search.on_value_change(lambda _: render_rows())
        folder.on("keydown.enter", maybe_load)
        folder.on("blur", maybe_load)
        ui.timer(1.0, sync_encode)
        ui.timer(1.0, sync_prep)
        ui.timer(0.1, sync_prep, once=True)
        if (folder.value or "").strip():
            ui.timer(0.2, load, once=True)
