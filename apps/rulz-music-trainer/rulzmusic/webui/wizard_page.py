"""Wizard: pick a dataset, see the hardware, choose the model and goal, and create a run that fills the Train page."""
from __future__ import annotations

from pathlib import Path

from nicegui import run, ui

from . import dataset, state
from .frame import frame, notify_error
from .jobs import suggest_free_name
from .license_dialog import ensure_sa3_license, license_info
from .runconfig import FAMILY_LABELS, SA3_VARIANT_LABELS, TRAIN_VARIANTS, recommend, sa3_variants
from .theme import button
from .train_page import SA3_HINT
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
            initial_family = str(st.form.get("family") or "acestep15")
            if initial_family == "stableaudio3" and not bool(st.settings.sa3_license_accepted):
                initial_family = "acestep15"
            family_toggle = ui.toggle(dict(FAMILY_LABELS), value=initial_family) \
                .props("no-caps unelevated").mark("wizard-family")
            with ui.row().classes("items-center gap-3") as ace_head:
                ui.label("ACE-Step 1.5").classes("rz-title")
                ui.label("MIT licence for the weights, Apache-2.0 for the code").classes("rz-hint")
            ace_desc = ui.label(
                "Music from a caption and lyrics. The weights are about 11 GB and download from Hugging Face "
                "the first time a run needs them."
            ).classes("text-sm rulz-muted")
            lic_init = license_info()
            with ui.row().classes("items-center gap-3").mark("wizard-sa3-license-line") as sa3_head:
                ui.label("Stable Audio 3").classes("rz-title")
                ui.label("Powered by Stability AI").classes("rz-hint")
                sa3_lic_link = ui.link(lic_init["name"], lic_init["license_url"], new_tab=True) \
                    .classes("rz-link text-xs").mark("wizard-sa3-license-link")
            sa3_vars = sa3_variants()
            if initial_family == "stableaudio3":
                default_variant = st.form.get("variant", sa3_vars[0])
                if default_variant not in sa3_vars:
                    default_variant = sa3_vars[0]
                initial_options = {v: SA3_VARIANT_LABELS.get(v, v) for v in sa3_vars}
            else:
                default_variant = st.form.get("variant", "base")
                if default_variant not in TRAIN_VARIANTS:
                    default_variant = "base"
                initial_options = {v: VARIANT_TEXT.get(v, v) for v in TRAIN_VARIANTS}
            variant = ui.radio(initial_options, value=default_variant) \
                .props("dense").mark("wizard-variant")
            ace_hint = ui.label("turbo is the fast 8-step variant: it renders samples only and is not trained.") \
                .classes("rz-hint rz-faint")
            sa3_hint = ui.label(SA3_HINT).classes("rz-hint rz-faint").mark("wizard-sa3-hint")

            def sync_model_card(fam: str) -> None:
                is_sa3 = fam == "stableaudio3"
                ace_head.set_visibility(not is_sa3)
                ace_desc.set_visibility(not is_sa3)
                ace_hint.set_visibility(not is_sa3)
                sa3_head.set_visibility(is_sa3)
                sa3_hint.set_visibility(is_sa3)
                if is_sa3:
                    lic = license_info()
                    sa3_lic_link.set_text(lic["name"])
                    sa3_lic_link._props["href"] = lic["license_url"]  # noqa: SLF001
                    sa3_lic_link.update()

            sync_model_card(initial_family)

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

        syncing = {"busy": False}

        def current_rec() -> dict:
            gpu = st.gpu["gb"] if st.gpu else None
            return recommend(gpu, info["songs"], variant.value, family=str(family_toggle.value or "acestep15"))

        def update_preview() -> None:
            if info["songs"]:
                preview.set_text("Starting settings: " + settings_summary(current_rec()))
            else:
                preview.set_text("")

        async def on_family_change(e) -> None:
            if syncing["busy"]:
                return
            chosen = str(e.value or "acestep15")
            if chosen == "stableaudio3":
                if not bool(st.settings.sa3_license_accepted):
                    accepted = await ensure_sa3_license(st)
                    if not accepted:
                        syncing["busy"] = True
                        try:
                            family_toggle.set_value("acestep15")
                        finally:
                            syncing["busy"] = False
                        sync_model_card("acestep15")
                        update_preview()
                        return
                vars_sa3 = sa3_variants()
                opts = {v: SA3_VARIANT_LABELS.get(v, v) for v in vars_sa3}
                cur_val = variant.value if variant.value in vars_sa3 else vars_sa3[0]
                variant.set_options(opts, value=cur_val)
                sync_model_card("stableaudio3")
                update_preview()
            else:
                opts = {v: VARIANT_TEXT.get(v, v) for v in TRAIN_VARIANTS}
                cur_val = variant.value if variant.value in TRAIN_VARIANTS else "base"
                variant.set_options(opts, value=cur_val)
                sync_model_card("acestep15")
                update_preview()

        family_toggle.on_value_change(on_family_change)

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
            chosen_family = str(family_toggle.value or "acestep15")
            st.form.update(recommend(st.gpu["gb"] if st.gpu else None, info["songs"], variant.value,
                                     family=chosen_family))
            st.form.update(family=chosen_family, dataset=path, output_root=str(out), prompts=[],
                           name=suggest_free_name(out, dataset.folder_title(path)))
            if chosen_family == "stableaudio3":
                st.form["license_accepted"] = bool(st.settings.sa3_license_accepted)
            st.dataset_dir = path
            ui.navigate.to("/train")

        folder.on("keydown.enter", scan)
        folder.on("blur", scan)
        variant.on_value_change(lambda _: update_preview())
        create.on_click(make_run)
        ui.timer(0.2, load_gpu, once=True)
        if (folder.value or "").strip():
            ui.timer(0.3, scan, once=True)
