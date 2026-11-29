"""Wizard: pick a dataset, see the hardware, choose the model and goal, and create a run that fills the Train page."""
from __future__ import annotations

from pathlib import Path

from nicegui import run, ui

from . import dataset, state
from .frame import frame, notify_error
from .jobs import suggest_free_name
from .runconfig import TRAIN_VARIANTS, recommend
from .theme import button
from .widgets import card, folder_input, page_title

VARIANT_TEXT = {
    "base": "base: the one to train on (recommended)",
    "sft": "sft: the supervised fine-tune, an option for a different flavour",
    "xl-base": "XL base: about 4B parameters, about 20 GB download",
    "xl-sft": "XL sft: the XL supervised fine-tune (about 4B parameters, about 20 GB download)",
}
GOALS = (("Style LoRA", "palette", True, "Teach the model the sound of a set of songs."),
         ("Voice LoRA", "record_voice_over", False, "Coming later."),
         ("Instrument LoRA", "piano", False, "Coming later."),
         ("Remix LoRA", "shuffle", False, "Coming later."))


def settings_summary(rec: dict) -> str:
    extra = f", {rec['base_precision']} base weights" if rec.get("base_precision", "bf16") != "bf16" else ""
    return (f"rank {rec['rank']}, alpha {rec['alpha']:g}, lr {rec['lr']:g}, {rec['lr_scheduler']}, "
            f"warm-up {rec['warmup_steps']} steps, {rec['steps']} steps, grad_accum {rec['grad_accum']}, "
            f"crop {rec['max_seconds']:g} s, save and sample every {rec['save_every']} steps{extra}")


def build() -> None:
    st = state.get()
    info: dict = {"songs": 0, "minutes": 0.0}
    with frame("wizard"):
        page_title("Wizard", "Four steps to a first style LoRA. Nothing is written until you press Create run.")

        with card("1  Dataset", "library_music", "A folder of songs. Sidecar files next to a song hold its caption and lyrics."):
            folder = folder_input("Dataset folder", st.dataset_dir, title="Choose the dataset folder",
                                  on_pick=lambda: scan())
            summary = ui.label("Choose a folder to count its songs.").classes("text-sm rulz-muted")

        with card("2  Hardware", "memory"):
            gpu_label = ui.label("Looking for a GPU...").classes("text-sm")

        with card("3  Model", "view_in_ar"):
            with ui.row().classes("items-center gap-3"):
                ui.label("ACE-Step 1.5").classes("rz-title")
                ui.label("MIT licence for the weights, Apache-2.0 for the code").classes("rz-hint")
            ui.label("Music from a caption and lyrics. The weights are about 11 GB and download from Hugging Face "
                     "the first time a run needs them.").classes("text-sm rulz-muted")
            default_variant = st.form.get("variant", "base")
            if default_variant not in TRAIN_VARIANTS:
                default_variant = "base"
            variant = ui.radio({v: VARIANT_TEXT.get(v, v) for v in TRAIN_VARIANTS}, value=default_variant) \
                .props("dense").mark("wizard-variant")
            ui.label("turbo is the fast 8-step variant: it renders samples only and is not trained.") \
                .classes("rz-hint rz-faint")

        with card("4  Goal", "flag"):
            with ui.row().classes("gap-3 w-full"):
                for name, icon, enabled, note in GOALS:
                    box = ui.column().classes("rz-metric gap-0").style("flex: 1 1 200px" + ("" if enabled else "; opacity: .5"))
                    if enabled:
                        box.style("border-color: var(--rz-red)")
                    with box:
                        with ui.row().classes("items-center gap-2"):
                            ui.icon(icon)
                            ui.label(name).classes("font-semibold")
                            if enabled:
                                ui.icon("check_circle").classes("rz-ok")
                        ui.label(note).classes("rz-hint")

        with ui.row().classes("w-full items-center gap-3"):
            create = button("Create run", icon="arrow_forward", kind="primary", large=True)
            create.disable()
            preview = ui.label("").classes("text-sm rulz-muted flex-1")

        def current_rec() -> dict:
            gpu = st.gpu["gb"] if st.gpu else None
            return recommend(gpu, info["songs"], variant.value)

        def update_preview() -> None:
            if info["songs"]:
                preview.set_text("Starting settings: " + settings_summary(current_rec()))
            else:
                preview.set_text("")

        async def scan() -> None:
            path = (folder.value or "").strip()
            info.update(songs=0, minutes=0.0)
            create.disable()
            if not path:
                summary.set_text("Choose a folder to count its songs.")
                update_preview()
                return
            try:
                rows = await run.io_bound(dataset.load_songs, path)
            except (OSError, ValueError) as e:
                summary.set_text(str(e))
                update_preview()
                return
            s = dataset.summarize(rows)
            info.update(songs=s["songs"], minutes=s["minutes"])
            st.dataset_dir = path
            if not rows:
                summary.set_text("No audio files found (wav, flac, mp3, ogg, m4a, aac, opus). Hidden files and folders are skipped.")
            else:
                summary.set_text(f"{s['songs']} songs, {s['minutes']:.1f} minutes, {s['with_lyrics']} with lyrics, "
                                 f"{s['with_captions']} with captions.")
                create.enable()
            update_preview()

        async def load_gpu() -> None:
            if not st.gpu_loaded:
                st.gpu = await run.io_bound(state.detect_gpu)
                st.gpu_loaded = True
            gpu_label.set_text(state.gpu_text(st.gpu))
            gpu_label.classes(add="" if st.gpu else "rz-warn", remove="rz-warn" if st.gpu else "")
            update_preview()

        def make_run() -> None:
            path = (folder.value or "").strip()
            if not info["songs"] or not Path(path).is_dir():
                notify_error("Choose a dataset folder with songs first.")
                return
            out = st.output_root()
            st.form.update(recommend(st.gpu["gb"] if st.gpu else None, info["songs"], variant.value))
            st.form.update(dataset=path, output_root=str(out), prompts=[],
                           name=suggest_free_name(out, dataset.folder_title(path)))
            st.dataset_dir = path
            ui.navigate.to("/train")

        folder.on("keydown.enter", scan)
        folder.on("blur", scan)
        variant.on_value_change(lambda _: update_preview())
        create.on_click(make_run)
        ui.timer(0.2, load_gpu, once=True)
        if (folder.value or "").strip():
            ui.timer(0.3, scan, once=True)
