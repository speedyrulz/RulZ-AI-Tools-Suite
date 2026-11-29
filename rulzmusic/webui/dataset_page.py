"""Dataset: the songs of a folder, in-place caption and lyrics editing, the dataset's rights, and Encode."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import yaml
from nicegui import run, ui

from . import audio, dataset, state
from .frame import frame, notify_error, notify_ok
from .jobs import encode_command  # noqa: F401  (the default EncodeJob command)
from .player import audio_player
from .runconfig import to_config
from .theme import button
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


def build() -> None:
    st = state.get()
    data: dict = {"rows": [], "limit": ROWS_SHOWN, "summary": None, "tmp": None}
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

        with card("Songs", "queue_music"):
            with ui.row().classes("w-full items-center gap-3"):
                search = ui.input(placeholder="Filter by file name or caption").props("outlined dense clearable") \
                    .classes("w-72")
                count = ui.label("").classes("rz-hint")
            with ui.row().classes("rz-song-head rz-song-cols"):
                for head in ("File", "Length", "Caption", "Lyrics", "BPM / key"):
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
        def render_rows() -> None:
            needle = (search.value or "").strip().lower()
            matching = [r for r in data["rows"] if not needle or needle in r["rel"].lower()
                        or needle in (r["caption"] or "").lower()]
            container.clear()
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
            with ui.expansion().props("dense").classes("rz-song w-full") as exp:
                with exp.add_slot("header"):
                    with ui.element("div").classes("rz-song-head"):
                        heads["rel"] = ui.label(row["rel"]).classes("rulz-mono")
                        heads["len"] = ui.label(dataset.fmt_clock(row["duration"])).classes("rz-num rulz-muted")
                        heads["caption"] = ui.label(row["caption"] or "(no caption)") \
                            .classes("rulz-muted" if row["caption"] else "rz-faint")
                        with ui.row().classes("items-center gap-1 no-wrap"):
                            heads["lyrics_icon"] = ui.icon("check" if row["has_lyrics"] else "remove").classes("text-base")
                            heads["lyrics"] = ui.label("Yes" if row["has_lyrics"] else "None")
                        meta = " / ".join(str(x) for x in (row["bpm"], row["keyscale"]) if x)
                        ui.label(meta or "-").classes("rulz-muted")
                body = ui.column().classes("w-full gap-2 p-3")
            built = {"done": False}

            async def fill() -> None:
                built["done"] = True
                with body:
                    holder = ui.column().classes("w-full")
                    with holder:
                        await audio_player(folder.value.strip(), row["path"])
                    cap = ui.textarea("Caption", value=row["caption"]).props("outlined autogrow").classes("w-full")
                    lyr = ui.textarea("Lyrics", value=row["lyrics"]).props("outlined autogrow").classes("w-full rulz-mono")
                    ui.label("Save writes the caption and lyrics files next to the song (UTF-8, LF); the JSON file is never changed.") \
                        .classes("rz-hint")
                    with ui.row().classes("gap-2"):
                        save_btn = button("Save", icon="save")
                        revert_btn = button("Revert")
                    save_btn.disable()
                    revert_btn.disable()

                    def changed() -> None:
                        differs = (dataset.normalize_text(cap.value) != dataset.normalize_text(row["caption"])
                                   or dataset.normalize_text(lyr.value) != dataset.normalize_text(row["lyrics"]))
                        save_btn.set_enabled(differs)
                        revert_btn.set_enabled(differs)

                    async def do_save() -> None:
                        try:
                            written = await run.io_bound(dataset.save_sidecars, row["path"], folder.value.strip(),
                                                         cap.value or "", lyr.value or "")
                        except (OSError, ValueError) as e:
                            notify_error(e)
                            return
                        row["caption"] = dataset.normalize_text(cap.value)
                        row["lyrics"] = dataset.normalize_text(lyr.value)
                        row["has_caption"] = bool(row["caption"])
                        row["has_lyrics"] = bool(row["lyrics"].strip())
                        heads["caption"].set_text(row["caption"] or "(no caption)")
                        heads["lyrics"].set_text("Yes" if row["has_lyrics"] else "None")
                        heads["lyrics_icon"].props(f'name="{"check" if row["has_lyrics"] else "remove"}"')
                        update_summary()
                        notify_ok("Saved " + ", ".join(p.name for p in written) if written else "Nothing to save.")
                        changed()

                    def do_revert() -> None:
                        cap.set_value(row["caption"])
                        lyr.set_value(row["lyrics"])

                    cap.on_value_change(lambda _: changed())
                    lyr.on_value_change(lambda _: changed())
                    save_btn.on_click(do_save)
                    revert_btn.on_click(do_revert)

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

        async def maybe_load() -> None:
            if (folder.value or "").strip() != data.get("path"):
                await load()

        async def load() -> None:
            path = (folder.value or "").strip()
            data["path"] = path
            data["rows"] = []
            data["limit"] = ROWS_SHOWN
            container.clear()
            encode_btn.disable()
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
            update_summary()
            render_rows()
            if rows:
                encode_btn.enable()
            else:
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

        # ---- Encode ----------------------------------------------------------------------------------------
        def sync_encode() -> None:
            enc = st.encoder
            running = enc.is_running()
            cancel_btn.set_visibility(running)
            busy = running or st.jobs.is_running()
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
            else:
                encode_state.set_text("")
            text = enc.tail(200) or data.get("last_log", "")
            if text or running:
                log_box.set_visibility(True)
                if text != log_box.text:
                    log_box.set_text(text)

        async def start_encode() -> None:
            path = (folder.value or "").strip()
            if st.encoder.is_running() or st.jobs.is_running():
                notify_error("A job is running. Wait for it to end.")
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
        search.on_value_change(lambda _: render_rows())
        folder.on("keydown.enter", maybe_load)
        folder.on("blur", maybe_load)
        ui.timer(1.0, sync_encode)
        if (folder.value or "").strip():
            ui.timer(0.2, load, once=True)
