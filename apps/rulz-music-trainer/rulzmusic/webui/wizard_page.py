"""Wizard: pick a dataset, see the hardware, choose the model and goal, and create a run that fills the Train page."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from nicegui import run, ui

from ..prep import health
from ..runsettings import kept_seconds, read_sidecars, scan_dataset, song_edits
from . import dataset, settings, state
from .frame import frame, notify_error
from .jobs import suggest_free_name
from .license_dialog import ensure_sa3_license, license_info, open_license_dialog
from .audio import duration_seconds
from .runconfig import FAMILY_LABELS, SA3_VARIANT_LABELS, TRAIN_VARIANTS, form_defaults, recommend, sa3_variants, validate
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
    return (f"rank {rec['rank']}, alpha {rec['alpha']:g}, learning rate {rec['lr']:g}, {rec['lr_scheduler']}, "
            f"warm-up {rec['warmup_steps']} steps, {rec['steps']} steps, gradient accumulation {rec['grad_accum']}, "
            f"crop {rec['max_seconds']:g} s, save and sample every {rec['save_every']} steps{extra}")


# What an earlier choice on the Train page can leave in the form that the wizard's recommendation does not set: the
# wizard starts a plain LoRA run on the mix, with no race, no full fine-tune, plain crops, no weight average, the model's own
# timesteps and the default loudness.
WIZARD_RESET_KEYS = ("ft_enabled", "ft_resume", "race_values", "loudness_lufs", "audio_source", "section_crops",
                     "ema_decay", "timestep_mode")


def count_songs(path: str) -> dict:
    """The numbers the wizard shows for a folder, without the Dataset page's per-song work (no prepare records, no
    stems): the audio files, their lengths (read once and remembered) and whether each has a caption and lyrics.
    Excluded songs are only counted as such, and a trimmed song counts with the length that is left.
    Raises FileNotFoundError or ValueError (an unreadable sidecar JSON) like the Dataset page does. Runs in a worker."""
    songs = {p.relative_to(path).as_posix(): p for p in scan_dataset(path)}
    exclude, trim = song_edits(path)
    kept = {rel: p for rel, p in songs.items() if rel not in exclude}
    seconds, with_lyrics, with_captions = 0.0, 0, 0
    for rel, audio in kept.items():
        side = read_sidecars(audio)
        seconds += kept_seconds(float(duration_seconds(audio) or 0.0), trim.get(rel))
        with_lyrics += 1 if str(side.get("lyrics", "")).strip() else 0
        with_captions += 1 if side.get("caption") else 0
    return {"songs": len(kept), "minutes": seconds / 60.0, "with_lyrics": with_lyrics, "with_captions": with_captions,
            "excluded": len(songs) - len(kept), "health": health_note(path, exclude)}


def health_note(path: str, exclude: Iterable[str] = ()) -> str:
    """One line about the Dataset page's health check: what its last, still current report found, or a reminder."""
    try:
        counts = health.last_report_counts(path, exclude)
    except Exception:  # noqa: BLE001
        counts = None
    if counts is None:
        return "Not health-checked yet: Check songs on the Dataset page finds clipped, silent or broken songs."
    if counts["error"] or counts["warn"]:
        return (f"Health check: {counts['error']} problem{'s' if counts['error'] != 1 else ''} and {counts['warn']} "
                "to check. See the Dataset page.")
    return "Health check: no problems found."


def build() -> None:
    st = state.get()
    info: dict = {"songs": 0, "minutes": 0.0, "path": None, "gen": 0}
    with frame("wizard") as look:
        vast_ui = getattr(look, "vast_ui", None)

        def is_remote() -> bool:
            return vast_ui is not None and vast_ui.run_on == "vast"

        page_title("Wizard", "Four steps to a first style LoRA. Nothing is written until you press Create run.")

        with card("1  Dataset", "library_music", "A folder of songs. Sidecar files next to a song hold its caption and lyrics."):
            folder = folder_input("Dataset folder", st.dataset_dir, title="Choose the dataset folder",
                                  on_pick=lambda: scan(True))
            summary = ui.label("Choose a folder to count its songs.").classes("text-sm rulz-muted")

        with card("2  Hardware", "memory"):
            gpu_label = ui.label("Looking for a GPU...").classes("text-sm")

        with card("3  Model", "view_in_ar"):
            initial_family = str(st.form.get("family") or "acestep15")
            if initial_family == "stableaudio3" and not bool(st.settings.sa3_license_accepted):
                initial_family = "acestep15"
            wizard_families = {k: v for k, v in FAMILY_LABELS.items() if k in ("acestep15", "stableaudio3")}
            if initial_family not in wizard_families:  # YuE2 is set up on the Train page, not by the wizard
                initial_family = "acestep15"
            family_toggle = ui.toggle(wizard_families, value=initial_family) \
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
                    box = ui.column().classes("rz-metric gap-0").style("flex: 1 1 200px")
                    box.style("border-color: var(--rz-red)" if enabled else "border-style: dashed")
                    with box:
                        with ui.row().classes("items-center gap-2"):
                            ui.icon(icon).style("" if enabled else "opacity: .5")  # the words stay readable
                            ui.label(name).classes("font-semibold" + ("" if enabled else " rulz-muted"))
                            if enabled:
                                ui.icon("check_circle").classes("rz-ok")
                        ui.label(note).classes("rz-hint")

        with ui.row().classes("w-full items-center gap-3"):
            if vast_ui is not None:
                vast_ui.build_run_on()
            create = button("Send to vast.ai" if is_remote() else "Create run",
                            icon="cloud_upload" if is_remote() else "arrow_forward", kind="primary", large=True)
            create.disable()
            preview = ui.label("").classes("text-sm rulz-muted flex-1")

        def sync_run_on(_: str = "") -> None:
            remote = is_remote()
            create.set_text("Send to vast.ai" if remote else "Create run")
            create.props(f"icon={'cloud_upload' if remote else 'arrow_forward'}")

        if vast_ui is not None:
            vast_ui.on_run_on(sync_run_on)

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

        async def scan(force: bool = True) -> None:
            """Count the folder's songs. `force` False (the field lost focus): nothing happens when the path is the one
            already counted. A newer scan makes an older one's answer be dropped."""
            path = (folder.value or "").strip()
            if not force and path == info["path"]:
                return
            info["gen"] += 1
            gen = info["gen"]
            info.update(songs=0, minutes=0.0, path=path)
            create.disable()
            if not path:
                summary.set_text("Choose a folder to count its songs.")
                update_preview()
                return
            try:
                s = await run.io_bound(count_songs, path)
            except (OSError, ValueError) as e:
                if gen == info["gen"]:
                    summary.set_text(str(e))
                    update_preview()
                return
            if gen != info["gen"]:
                return
            info.update(songs=s["songs"], minutes=s["minutes"])
            st.dataset_dir = path
            if not s["songs"]:
                summary.set_text("Every song is excluded. Change the Exclude ticks on the Dataset page." if s["excluded"] else
                                 "No audio files found (wav, flac, mp3, ogg, m4a, aac, opus). Hidden files and folders are skipped.")
            else:
                summary.set_text(f"{s['songs']} songs, {s['minutes']:.1f} minutes, {s['with_lyrics']} with lyrics, "
                                 f"{s['with_captions']} with captions"
                                 + (f", {s['excluded']} excluded" if s["excluded"] else "") + f". {s['health']}")
                create.enable()
            update_preview()

        async def load_gpu() -> None:
            if not st.gpu_loaded:
                st.gpu = await run.io_bound(state.detect_gpu)
                st.gpu_loaded = True
            gpu_label.set_text(state.gpu_text(st.gpu))
            gpu_label.classes(add="" if st.gpu else "rz-warn", remove="rz-warn" if st.gpu else "")
            update_preview()

        def _apply_wizard_form(path: str) -> str:
            out = st.output_root()
            chosen_family = str(family_toggle.value or "acestep15")
            defaults = form_defaults()
            st.form.update({k: defaults[k] for k in WIZARD_RESET_KEYS})  # nothing from an earlier choice carries over
            st.form.update(recommend(st.gpu["gb"] if st.gpu else None, info["songs"], variant.value,
                                     family=chosen_family))
            st.form.update(family=chosen_family, dataset=path, output_root=str(out), prompts=[],
                           name=suggest_free_name(out, dataset.folder_title(path)))
            if chosen_family == "stableaudio3":
                st.form["license_accepted"] = bool(st.settings.sa3_license_accepted)
            st.dataset_dir = path
            return chosen_family

        async def _send_wizard_run(chosen_family: str) -> None:
            if vast_ui is None or vast_ui.sending_busy:
                return
            if chosen_family == "stableaudio3" and not bool(st.settings.sa3_license_accepted):
                await open_license_dialog(st)
                return
            errors, cfg = validate(st.form, st.settings.hf_cache_dir)
            if errors or cfg is None:
                notify_error("Fix the settings first.")
                return
            vast_ui.sending_busy = True
            try:
                await vast_ui.open_send(cfg, str(st.form["name"]), root=settings.app_dir(), held=True)
            finally:
                vast_ui.sending_busy = False

        def make_run():
            path = info["path"] or ""  # the folder that was counted, whatever the field says now
            if not info["songs"] or not Path(path).is_dir():
                notify_error("Choose a dataset folder with songs first.")
                return None
            chosen_family = _apply_wizard_form(path)
            if is_remote() and vast_ui is not None:
                return _send_wizard_run(chosen_family)
            ui.navigate.to("/train")
            return None

        folder.on("keydown.enter", lambda: scan(True))
        folder.on("blur", lambda: scan(False))
        variant.on_value_change(lambda _: update_preview())
        create.on_click(make_run)
        ui.timer(0.2, load_gpu, once=True)
        if (folder.value or "").strip():
            ui.timer(0.3, lambda: scan(True), once=True)
