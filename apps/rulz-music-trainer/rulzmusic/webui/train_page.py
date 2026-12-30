"""Train: every setting of the run as a form, validated by the trainer's own config classes, then Start training."""
from __future__ import annotations

import inspect
import time
from pathlib import Path

from nicegui import run, ui

from . import dataset, formstore, prep, settings, state
from .frame import confirm, frame, notify_error, notify_ok
from .jobs import JobError, job_taken, list_runs, suggest_free_name
from .license_dialog import ensure_sa3_license, license_info, open_license_dialog
from .runconfig import (ADAPTER_LABELS, AUDIO_SOURCES, BASE_PRECISIONS, DEFAULT_NEUTRAL_CAPTION, FAMILY_LABELS,
                        FINETUNE_EXPLAIN, FINETUNE_OPTIMIZER_LABELS, PROBE_DEVICES, apply_finetune_switch,
                        form_defaults, list_deltas, race_refusal, ranks_of, PROBE_SCORES, SA3_ADAPTER_LABELS, SA3_VARIANT_LABELS, SCHEDULERS, SCORE_LABELS,
                        TRAIN_VARIANTS, TRAIN_VARIANT_LABELS, job_dir_of, output_root_of, run_config_fields, sa3_adapters,
                        sa3_max_seconds, sa3_variants, to_config, to_yaml, validate, YUE2_DEFAULTS,
                        HEARTMULA_DEFAULTS, SA3_LICENSE_NEEDED, plain_keys)
from ..runfolder import has_settings
from .theme import button, named
from .widgets import bound_fields, card, folder_input, page_title, set_hint

SA3_HINT = ("Stable Audio 3 makes instrumental music and sound effects; lyrics are not used. "
            "In ComfyUI, DoRA files load exactly on the base model they were trained on and closely on the tuned models.")

_FALLBACK_RACE_SETTINGS: dict[str, dict[str, str]] = {
    "rank": {"label": "Rank", "type": "int",
             "note": "Alpha keeps the base config's alpha / rank ratio so the LoRA scale does not change."},
    "lr": {"label": "Learning rate", "type": "float", "note": "Step size for the optimizer."},
    "max_seconds": {"label": "Crop length (seconds)", "type": "float", "note": "Seconds of audio per training step."},
    "timestep_mode": {"label": "Timestep mode", "type": "str", "note": "Timestep sampling distribution."},
    "steps": {"label": "Steps", "type": "int", "note": "Total training steps per run."},
    "adapter": {"label": "Adapter (LoRA or LoKr)", "type": "adapter",
                "note": "LoRA or LoKr; a LoKr usually needs another learning rate: give one with @, e.g. lokr@1e-3."},
}


def _extract(path, ranks):
    """extract_finetune.extract, imported by the worker thread that runs it (it needs torch)."""
    from .. import extract_finetune

    return extract_finetune.extract(path, ranks)


def _load_race():
    import importlib

    return importlib.import_module("rulzmusic.race")


def _race_settings() -> dict[str, dict[str, str]]:
    try:
        settings = getattr(_load_race(), "RACE_SETTINGS", None)
        if isinstance(settings, dict) and settings:
            return settings
    except Exception:  # noqa: BLE001
        pass
    return _FALLBACK_RACE_SETTINGS


def _sources(root: Path) -> dict[str, str]:
    """The "Settings from" choices: the saved presets, then the runs in the output folder that hold their settings."""
    found = {f"preset:{name}": f"Preset: {name}" for name in sorted(formstore.presets(), key=str.lower)}
    found.update({f"run:{r['path']}": f"Run: {r['name']}" for r in list_runs(root) if has_settings(r["path"])})
    return found


def build() -> None:
    st = state.get()
    form = st.form
    race_settings = _race_settings()
    default_race_setting = next(iter(race_settings), "rank")
    for key, value in (("family", "acestep15"), ("adapter", "lora"), ("dora", False), ("lokr_factor", 8),
                       ("base_precision", "bf16"), ("section_crops", False), ("probes_enabled", True), ("probes_seeds", 4),
                       ("probes_neutral", DEFAULT_NEUTRAL_CAPTION), ("probes_scores", list(PROBE_SCORES)),
                       ("probes_device", "auto"), ("race_setting", default_race_setting), ("race_values", "")):
        form.setdefault(key, value)
    for key, value in form_defaults().items():  # the full fine-tune fields, for a form made before they existed
        if key.startswith("ft_"):
            form.setdefault(key, value)
    if form.get("race_setting") not in race_settings:
        form["race_setting"] = default_race_setting
    syncing = {"busy": False}
    # The part of refresh that reads the disk (the dataset's rights file, the run folders' delta list) runs in a worker
    # thread ~300 ms after the dataset or output folder changed, and only the newest result is shown. Validation and
    # the YAML are a few ms of pure code and stay in refresh, so an edit shows at once.
    slow = {"dirty": False, "running": False, "last": 0.0, "first": True, "key": None,
            "rights": {"source": "unknown", "note": ""}}
    delta_cache: dict = {"root": None, "items": {}}
    # the time estimate reads the disk too: worked out in a worker thread, ~300 ms after the last change of `key`
    guess: dict = {"dirty": False, "running": False, "last": 0.0, "key": None, "busy": False}
    with frame("train") as look:
        vast_ui = getattr(look, "vast_ui", None)

        def is_remote() -> bool:
            return vast_ui is not None and vast_ui.run_on == "vast"

        page_title("Train", "Check the settings, then start. The trainer runs as its own process: closing this page does not stop it.")
        banner = ui.column().classes("w-full gap-1")
        if "samples" not in run_config_fields():
            with ui.row().classes("rz-banner info items-center gap-2 no-wrap w-full"):
                ui.icon("info")
                ui.label("This trainer build does not read the samples block of the config yet, so a run would stop at "
                         "once with an unknown-key error. It works as soon as the trainer side adds it.").classes("text-sm")

        def show_banner_errors(messages: list[str]) -> None:
            banner.clear()
            with banner:
                if messages:
                    with ui.column().classes("rz-banner gap-1 w-full").style(
                            "background: var(--rz-danger-bg); border: 1px solid var(--rz-danger-border)"):
                        for message in messages:
                            with ui.row().classes("items-center gap-2 no-wrap rz-err"):
                                ui.icon("error").classes("text-base")
                                ui.label(message).classes("text-sm")

        def is_race_running() -> bool:
            race_job = getattr(st, "race", None)
            return bool(race_job is not None and race_job.is_running())

        def sync_deltas() -> None:
            """The "Continue from a delta" choices, from the last scan of the output folder (see compute_slow)."""
            root = str(form.get("output_root") or "")
            found = delta_cache["items"] if delta_cache["root"] == root else {}
            deltas = {"": "Start fresh (no delta)", **found}
            if form.get("ft_resume") and form["ft_resume"] not in deltas:
                deltas[form["ft_resume"]] = form["ft_resume"]
            was_busy = syncing["busy"]
            syncing["busy"] = True
            try:
                if ft_resume_sel.options != deltas:
                    ft_resume_sel.set_options(deltas, value=form.get("ft_resume") or "")
                elif ft_resume_sel.value != (form.get("ft_resume") or ""):
                    ft_resume_sel.set_value(form.get("ft_resume") or "")
            finally:
                syncing["busy"] = was_busy

        def slow_key() -> tuple:
            return (str(form.get("dataset") or ""), str(form.get("output_root") or ""))

        def compute_slow(key: tuple) -> dict:
            """What reads the disk, for one dataset folder and output folder. Runs in a worker thread."""
            dataset_dir, root = key
            rights = dataset.read_rights(dataset_dir) if dataset_dir and Path(dataset_dir).is_dir() \
                else {"source": "unknown", "note": ""}
            return {"key": key, "rights": rights, "deltas": list_deltas(root)}

        def paint_rights() -> None:
            rights = slow["rights"]
            if rights["source"] == "unknown":
                rights_line.set_text("Rights for this dataset are not set (Dataset page): exports will say unknown.")
            else:
                rights_line.set_text(f"Rights: {dataset.RIGHTS_SOURCES[rights['source']]}. The trainer reads them from the dataset folder.")

        def apply_slow(res: dict) -> None:
            delta_cache["root"], delta_cache["items"] = res["key"][1], res["deltas"]
            slow["key"], slow["rights"] = res["key"], res["rights"]
            sync_deltas()
            if extract_pick.options != res["deltas"]:
                extract_pick.set_options(res["deltas"])
            paint_rights()

        async def slow_tick() -> None:
            if not slow["dirty"] or slow["running"] or time.monotonic() - slow["last"] < 0.3:
                return
            slow["dirty"], slow["running"] = False, True
            key = slow_key()
            try:
                res = await run.io_bound(compute_slow, key)
            except Exception:  # noqa: BLE001  (a worker failure leaves the old result; the next edit tries again)
                return
            finally:
                slow["running"] = False
            if not slow["dirty"] and key == slow_key():  # else the form changed meanwhile: a newer result is on its way
                apply_slow(res)

        def estimate_texts(cfg: dict, race: dict | None, remote: bool) -> tuple[str, str]:
            """The lines by Start training and Start race. Runs in a worker thread."""
            def line(configs: list[dict] | None = None) -> str:
                found = st.run_estimate(cfg, st.gpu, configs)
                return found.text() + (f" Not included: {found.not_included()}." if found.parts else "")

            if remote:
                return "The send dialog shows the time and the cost once you choose a GPU.", ""
            race_text = ""
            if race is not None and cfg.get("probes") and not cfg.get("finetune"):
                from .. import race_plan

                try:
                    values = race_plan.parse_values(race["setting"], race["values"], cfg["family"])
                    race_text = line([race_plan.apply_setting(cfg, race["setting"], v) for v in values])
                except ValueError:  # values still being typed: Start race says what is wrong with them
                    pass
            return line(), race_text

        async def estimate_tick() -> None:
            if not guess["dirty"] or guess["running"] or time.monotonic() - guess["last"] < 0.3:
                return
            guess["dirty"], guess["running"] = False, True
            cfg, race, remote = guess["key"]
            try:
                if cfg is None:
                    texts = ("", "")
                else:
                    if not st.gpu_loaded and not remote:
                        st.gpu = await run.io_bound(state.detect_gpu)
                        st.gpu_loaded = True
                    texts = await run.io_bound(estimate_texts, cfg, race, remote)
            except Exception:  # noqa: BLE001  (only a hint: the page works without it)
                texts = ("", "")
            finally:
                guess["running"] = False
            if not guess["dirty"]:  # else the form changed meanwhile: a newer one is on its way
                time_label.set_text(texts[0])
                race_time_label.set_text(texts[1])

        def refresh() -> None:
            if syncing["busy"]:
                return
            is_sa3 = str(form.get("family") or "acestep15") == "stableaudio3"
            is_yue2 = str(form.get("family") or "acestep15") == "yue2"
            is_heart = str(form.get("family") or "acestep15") == "heartmula"
            is_lm = is_yue2 or is_heart  # one variant, LoRA only
            syncing["busy"] = True
            try:
                if family_toggle.value != (form.get("family") or "acestep15"):
                    family_toggle.set_value(str(form.get("family") or "acestep15"))
                if is_lm:
                    variant_opts = {"3b": "3B"}
                    adapter_opts = {"lora": "LoRA"}
                elif is_sa3:
                    sa3_vars = sa3_variants()
                    variant_opts = {v: SA3_VARIANT_LABELS.get(v, v) for v in sa3_vars}
                    adapter_opts = {a: SA3_ADAPTER_LABELS.get(a, a) for a in sa3_adapters()}
                else:
                    variant_opts = dict(TRAIN_VARIANT_LABELS)
                    adapter_opts = dict(ADAPTER_LABELS)
                if variant_sel.options != variant_opts:
                    variant_sel.set_options(variant_opts, value=form.get("variant"))
                elif variant_sel.value != form.get("variant"):
                    variant_sel.set_value(form.get("variant"))
                if adapter_sel.options != adapter_opts:
                    adapter_sel.set_options(adapter_opts, value=form.get("adapter"))
                elif adapter_sel.value != form.get("adapter"):
                    adapter_sel.set_value(form.get("adapter"))
                if rank_num.value != form.get("rank"):
                    rank_num.set_value(form.get("rank"))
                if alpha_num.value != form.get("alpha"):
                    alpha_num.set_value(form.get("alpha"))
                if crop_num.value != form.get("max_seconds"):
                    crop_num.set_value(form.get("max_seconds"))
                if lr_num.value != form.get("lr"):
                    lr_num.set_value(form.get("lr"))
                if ft_switch.value != bool(form.get("ft_enabled")):
                    ft_switch.set_value(bool(form.get("ft_enabled")))
            finally:
                syncing["busy"] = False
            sync_deltas()
            is_lokr = not is_sa3 and not is_lm and str(form.get("adapter") or "lora") == "lokr"
            ace = not is_sa3 and not is_lm
            lora_row.set_visibility(not is_lokr)
            rank_num.set_visibility(not is_lokr)
            alpha_num.set_visibility(not is_lokr)
            lokr_factor_num.set_visibility(is_lokr)
            lr_lokr_hint.set_visibility(is_lokr)
            dora_chk.set_visibility(ace)
            xl_hint.set_visibility(ace)
            adapter_hint.set_visibility(ace)
            base_prec_sel.set_visibility(ace)
            int8_hint.set_visibility(ace)
            loud_num.set_visibility(not is_lm)  # YuE2 and HeartMuLa train at the songs' own loudness
            grad_ckpt_sw.set_visibility(not is_sa3)
            yue2_hint.set_visibility(is_yue2)
            heart_hint.set_visibility(is_heart)
            variant_sel.set_visibility(not is_lm)
            adapter_sel.set_visibility(not is_lm)
            section_sw.set_visibility(ace)
            section_hint.set_visibility(ace)
            lyrics_hint.set_visibility(ace)
            sa3_license_row.set_visibility(is_sa3)
            sa3_hint.set_visibility(is_sa3)
            if is_sa3:
                lic = license_info()
                sa3_license_link.set_text(lic["name"])
                sa3_license_link._props["href"] = lic["license_url"]  # noqa: SLF001
                sa3_license_link.update()
                max_sec = sa3_max_seconds(str(form.get("variant") or "small-music-base"))
                crop_num.max = max_sec
                set_hint(crop_num, f"Up to {max_sec:g} s for this variant")
                set_hint(variant_sel, f"Up to {max_sec:g} s")
            else:
                crop_num.max = None
                set_hint(crop_num, "30 s crops are twice as fast per step; whole songs need 240")
                set_hint(variant_sel, "base is the one to train")
            ft_on = bool(form.get("ft_enabled"))
            for lora_only in (adapter_sel, dora_chk, rank_num, alpha_num, lokr_factor_num):
                lora_only.set_enabled(not ft_on)  # a full fine-tune trains the weights: no adapter to set up
            ft_box.set_visibility(ft_on)
            race_group.set_visibility(not ft_on)
            errors, cfg = validate(form, st.settings.hf_cache_dir)
            remote = is_remote()
            unaccepted = bool(cfg) and cfg["family"] in ("yue2", "stableaudio3") and not cfg["model"]["license_accepted"]
            license_gate.set_visibility(unaccepted)
            mode = str(form.get("timestep_mode") or "reference")
            timestep_row.set_visibility(mode != "reference")
            timestep_label.set_text(f"Timestep mode {mode}, from a loaded run or preset.")
            if unaccepted and is_sa3 and not remote:  # a send opens the licence dialog itself
                errors = errors + [SA3_LICENSE_NEEDED]
            show_banner_errors(errors)
            more = f" ({len(errors) - 1} more at the top of the page)" if len(errors) > 1 else ""
            blocked.set_text(f"Cannot start yet: {errors[0]}{more}" if errors else "")
            blocked.set_visibility(bool(errors))
            busy = st.jobs.is_running() or st.prep.is_running() or is_race_running()
            probes_on = bool(form.get("probes_enabled", True))
            start.set_text("Send to vast.ai" if remote else "Start training")
            start.props(f"icon={'cloud_upload' if remote else 'play_arrow'}")
            start.set_enabled(not errors if remote else (not errors and not busy))
            queue_box.set_visibility(vast_ui is not None and not remote)
            queue_btn.set_enabled(not errors)
            if fleet_btn is not None:
                fleet_btn.set_visibility(remote)
                fleet_btn.set_enabled(not errors)
            start_race_btn.set_enabled(probes_on and not errors and not busy and not ft_on)
            race_probes_hint.set_visibility(not probes_on)
            cur_setting = str(form.get("race_setting") or default_race_setting)
            setting_info = race_settings.get(cur_setting)
            if is_sa3 and cur_setting == "adapter":
                race_note_label.set_text(
                    "LoRA or DoRA (rows) (lora, dora-rows); give another learning rate with @, e.g. dora-rows@5e-5."
                )
            else:
                race_note_label.set_text(setting_info.get("note", "") if isinstance(setting_info, dict) else "")
            yaml_view.set_content(to_yaml(cfg) if cfg else "# fix the fields above to see the config")
            st.remember_form()
            wanted = (None if errors else cfg, race_in_form(), remote)
            if wanted != guess["key"]:
                guess.update(key=wanted, dirty=True, last=time.monotonic())
            if slow["first"]:  # the first paint is complete: the rights line and the choices are right from the start
                slow["first"] = False
                apply_slow(compute_slow(slow_key()))
            elif slow_key() != slow["key"]:  # only a new dataset or output folder needs the disk again
                slow["dirty"], slow["last"] = True, time.monotonic()

        async def on_family_change(e) -> None:
            chosen_family = str(e.value or "acestep15")
            # Equal to the form's: the toggle was only set to show it (back after a declined licence; this handler runs
            # later, so `syncing` cannot say so), and switching "to" it would accept YuE2's licence without asking.
            if syncing["busy"] or chosen_family == str(form.get("family") or "acestep15"):
                return
            if chosen_family == "yue2":
                if not await confirm_yue2_license():
                    syncing["busy"] = True
                    try:
                        family_toggle.set_value(str(form.get("family") or "acestep15"))
                    finally:
                        syncing["busy"] = False
                    return
                form["family"] = "yue2"
                form["license_accepted"] = True
                form["timestep_mode"] = "reference"  # a loaded run can leave another; there is no field for it
                form["variant"], form["adapter"], form["dora"] = "3b", "lora", False
                form.update(YUE2_DEFAULTS)  # its timestep mode is set in to_config: the form keeps the others'
                prompt_list.refresh()
                refresh()
                return
            if chosen_family == "heartmula":
                form["family"] = "heartmula"
                form["license_accepted"] = False
                form["timestep_mode"] = "reference"
                form["variant"], form["adapter"], form["dora"] = "3b", "lora", False
                form.update(HEARTMULA_DEFAULTS)
                prompt_list.refresh()
                refresh()
                return
            if chosen_family == "stableaudio3":
                if not bool(st.settings.sa3_license_accepted):
                    before = str(form.get("family") or "acestep15")
                    accepted = await ensure_sa3_license(st)
                    if not accepted and before in ("yue2", "heartmula"):  # stay on it, with its settings
                        syncing["busy"] = True
                        try:
                            family_toggle.set_value(before)
                        finally:
                            syncing["busy"] = False
                        return
                    if not accepted:
                        syncing["busy"] = True
                        try:
                            family_toggle.set_value("acestep15")
                        finally:
                            syncing["busy"] = False
                        form["family"] = "acestep15"
                        form["license_accepted"] = False
                        if form.get("variant") not in TRAIN_VARIANTS:
                            form["variant"] = "base"
                        if form.get("adapter") not in ADAPTER_LABELS:
                            form["adapter"] = "lora"
                        refresh()
                        return
                form["family"] = "stableaudio3"
                form["license_accepted"] = True
                form["timestep_mode"] = "reference"
                sa3_vars = sa3_variants()
                if form.get("variant") not in sa3_vars:
                    form["variant"] = sa3_vars[0]
                if form.get("adapter") not in sa3_adapters():
                    form["adapter"] = "lora"
                if form.get("rank") == 8 and form.get("alpha") == 16.0:
                    form["rank"], form["alpha"] = 16, 16.0
                max_sec = sa3_max_seconds(str(form["variant"]))
                try:
                    if float(form.get("max_seconds") or 30.0) > max_sec:
                        form["max_seconds"] = max_sec
                except (TypeError, ValueError):
                    pass
                prompt_list.refresh()
                refresh()
            else:
                form["family"] = "acestep15"
                form["license_accepted"] = False
                form["timestep_mode"] = "reference"
                if form.get("variant") not in TRAIN_VARIANTS:
                    form["variant"] = "base"
                if form.get("adapter") not in ADAPTER_LABELS:
                    form["adapter"] = "lora"
                prompt_list.refresh()
                refresh()

        async def confirm_yue2_license() -> bool:
            with ui.dialog() as dialog, ui.card().classes("max-w-xl"):
                named(dialog, ui.label("YuE2 is non-commercial").classes("text-lg"))
                ui.label("YuE2-3B's weights are under CC BY-NC 4.0: a LoRA trained on them, and the songs made with "
                         "it, may not be used commercially. The first run downloads about 8 GB (the ComfyUI bf16 "
                         "checkpoint, MERT-v2-FullSong and the community tokenizer head).").classes("rz-hint")
                ui.link("YuE2-3B model page", "https://huggingface.co/m-a-p/YuE2-3B", new_tab=True).classes("rz-link")
                with ui.row().classes("w-full justify-end gap-2"):
                    button("Cancel", on_click=lambda: dialog.submit(False)).mark("yue2-cancel")
                    button("I understand", kind="primary", on_click=lambda: dialog.submit(True)).mark("yue2-accept")
            try:
                return bool(await dialog)
            finally:
                dialog.delete()

        async def accept_license() -> None:
            if form.get("family") == "yue2":
                if await confirm_yue2_license():
                    form["license_accepted"] = True
            else:
                await ensure_sa3_license(st)
            refresh()

        def default_timesteps() -> None:
            form["timestep_mode"] = "reference"
            refresh()

        text, number, select, switch = bound_fields(form, lambda: refresh())

        note, st.loaded_note = st.loaded_note, None  # said once, on the page that shows what was loaded
        if note:
            with ui.row().classes("rz-banner info items-start gap-2 no-wrap w-full").mark("loaded-note") as note_box:
                ui.icon("info")
                with ui.column().classes("gap-0 flex-1 min-w-0"):
                    ui.label(note["title"]).classes("text-sm")
                    for line in note["lines"]:
                        ui.label(line).classes("text-sm")
                ui.button(icon="close", on_click=lambda: note_box.set_visibility(False), color=None) \
                    .props('flat round dense aria-label="Close"').classes("rz-icon-btn").tooltip("Close")

        with card("Settings from", "history", "Load a past run's settings or a saved preset. Loading replaces the "
                  "settings on this page."):
            with ui.row().classes("w-full items-center gap-3"):
                source_sel = ui.select({}, label="Past run or preset", on_change=lambda: sync_source()) \
                    .props("outlined dense").classes("flex-1 min-w-0").mark("settings-from")
                load_btn = button("Load", icon="download").mark("load-settings")
                save_preset_btn = button("Save as preset", icon="bookmark_add").mark("save-preset")
                delete_preset_btn = button("Delete preset", icon="delete").mark("delete-preset")

        def sync_source() -> None:
            chosen = str(source_sel.value or "")
            load_btn.set_enabled(bool(chosen))
            delete_preset_btn.set_visibility(chosen.startswith("preset:"))

        async def fill_sources() -> None:
            try:
                found = await run.io_bound(_sources, output_root_of(form))
            except OSError as e:
                notify_error(f"Could not read the presets: {e}")
                return
            if found != source_sel.options:
                source_sel.set_options(found, value=source_sel.value if source_sel.value in found else None)
            sync_source()

        async def load_settings() -> None:
            kind, _, what = str(source_sel.value or "").partition(":")
            if not what:
                return
            try:
                if kind == "preset":
                    st.loaded_note = formstore.load_preset(form, what)
                else:
                    loaded = await run.io_bound(formstore.read_run, what, dict(form), st.settings.hf_cache_dir)
                    st.loaded_note = formstore.use_run(form, loaded)
            except (OSError, ValueError) as e:
                notify_error(e)
                return
            ui.navigate.to("/train")  # the page is built from the form

        async def save_preset() -> None:
            with ui.dialog() as dialog, ui.card().classes("max-w-xl"):
                named(dialog, ui.label("Save as preset").classes("text-lg"))
                ui.label("A preset keeps the settings, not the run name, dataset, output folder or Race group, so it "
                         "works on any dataset.").classes("rz-hint")
                preset_name = ui.input("Preset name", validation={"Enter a name.": lambda v: bool(str(v or "").strip())}) \
                    .props("outlined dense maxlength=64 autofocus").classes("w-full").mark("preset-name")

                def submit() -> None:
                    if preset_name.validate():
                        dialog.submit(str(preset_name.value).strip())

                preset_name.on("keydown.enter", submit)
                with ui.row().classes("w-full justify-end gap-2"):
                    button("Cancel", on_click=lambda: dialog.submit(None))
                    button("Save", kind="primary", on_click=submit).mark("preset-save")
            try:
                chosen = await dialog
            finally:
                dialog.delete()
            if not chosen:
                return
            try:
                if chosen in formstore.presets() and not await confirm(
                        "Replace the preset?", f"There is already a preset called {chosen}.", ok_label="Replace"):
                    return
                formstore.save_preset(chosen, form)
            except (OSError, ValueError) as e:
                notify_error(f"Could not save the preset: {e}")
                return
            notify_ok(f"Saved the preset {chosen}.")
            await fill_sources()
            source_sel.set_value(f"preset:{chosen}")

        async def delete_preset() -> None:
            kind, _, chosen = str(source_sel.value or "").partition(":")
            if kind != "preset" or not await confirm("Delete the preset?", f"{chosen} is removed.", ok_label="Delete"):
                return
            try:
                formstore.delete_preset(chosen)
            except OSError as e:
                notify_error(f"Could not delete the preset: {e}")
                return
            await fill_sources()

        load_btn.on_click(load_settings)
        save_preset_btn.on_click(save_preset)
        delete_preset_btn.on_click(delete_preset)
        sync_source()
        ui.timer(0.05, fill_sources, once=True)

        with card("Run", "folder_special"):
            name_input = text("Name", "name", "Run folder and file name of the exported LoRA")
            ds = folder_input("Dataset folder", str(form.get("dataset") or ""), title="Choose the dataset folder")
            ds.on_value_change(lambda e: (form.__setitem__("dataset", e.value), refresh()))
            out = folder_input("Output folder", str(form.get("output_root") or ""), title="Choose the output folder",
                               hint="The run goes into a folder with its name inside this one")
            out.on_value_change(lambda e: (form.__setitem__("output_root", e.value), refresh()))
            rights_line = ui.label("").classes("rz-hint")

        with ui.element("div").classes("grid grid-cols-1 md:grid-cols-2 gap-4 w-full"):
            with card("Model", "view_in_ar"):
                family_toggle = ui.toggle(dict(FAMILY_LABELS), value=str(form.get("family") or "acestep15")) \
                    .props("no-caps unelevated").mark("family")
                family_toggle.on_value_change(on_family_change)
                lic_init = license_info()
                with ui.row().classes("items-center gap-2").mark("sa3-license-line") as sa3_license_row:
                    ui.label("Powered by Stability AI").classes("rz-hint")
                    sa3_license_link = ui.link(lic_init["name"], lic_init["license_url"], new_tab=True) \
                        .classes("rz-link text-xs").mark("sa3-model-license-link")
                sa3_license_row.set_visibility(False)
                with ui.row().classes("items-center gap-2").mark("license-gate") as license_gate:
                    ui.label("Not accepted yet for this model.").classes("text-sm rz-warn")
                    button("Read and accept", on_click=lambda: accept_license()).mark("license-gate-accept")
                license_gate.set_visibility(False)
                with ui.row().classes("items-center gap-2").mark("timestep-line") as timestep_row:
                    timestep_label = ui.label("").classes("text-sm rulz-muted")
                    button("Use the default", on_click=lambda: default_timesteps()).mark("timestep-default")
                timestep_row.set_visibility(False)
                family_init = str(form.get("family") or "acestep15")  # the choices must hold the form's values
                if family_init in ("yue2", "heartmula"):
                    init_variants, init_adapters = {"3b": "3B"}, {"lora": "LoRA"}
                elif family_init == "stableaudio3":
                    init_variants = {v: SA3_VARIANT_LABELS.get(v, v) for v in sa3_variants()}
                    init_adapters = {a: SA3_ADAPTER_LABELS.get(a, a) for a in sa3_adapters()}
                else:
                    init_variants, init_adapters = dict(TRAIN_VARIANT_LABELS), dict(ADAPTER_LABELS)
                variant_sel = select("Variant", "variant", init_variants, "base is the one to train")
                variant_sel.mark("variant")
                xl_hint = ui.label("XL: about 4B parameters, about 20 GB download") \
                    .classes("rz-hint rz-faint").mark("xl-hint")
                with ui.row().classes("w-full no-wrap gap-3 items-center"):
                    adapter_sel = select("Adapter", "adapter", init_adapters)
                    adapter_sel.mark("adapter")
                    dora_chk = ui.checkbox("DoRA", value=bool(form.get("dora", False)),
                                           on_change=lambda e: (form.__setitem__("dora", bool(e.value)), refresh()))
                    dora_chk.mark("dora")
                adapter_hint = ui.label("LoKr and DoRA files load in ComfyUI; the PEFT folder is written for plain LoRA only") \
                    .classes("rz-hint rz-faint").mark("adapter-hint")
                sa3_hint = ui.label(SA3_HINT).classes("rz-hint rz-faint").mark("sa3-hint")
                sa3_hint.set_visibility(False)
                with ui.row().classes("w-full no-wrap gap-3") as lora_row:
                    rank_num = number("Rank", "rank", minimum=1, integer=True)
                    rank_num.mark("rank")
                    alpha_num = number("Alpha", "alpha", minimum=0.01)
                    alpha_num.mark("alpha")
                lokr_factor_num = number("LoKr factor", "lokr_factor", minimum=1, integer=True)
                lokr_factor_num.mark("lokr-factor")
                base_prec_sel = select("Base weights", "base_precision", list(BASE_PRECISIONS))
                base_prec_sel.mark("base-precision")
                int8_hint = ui.label("int8 stores the base model in about half the memory: for XL on 16 GB cards") \
                    .classes("rz-hint rz-faint").mark("int8-hint")
                crop_num = number("Crop length (seconds)", "max_seconds", minimum=1,
                                  hint="30 s crops are twice as fast per step; whole songs need 240")
                crop_num.mark("max-seconds")
                with ui.row().classes("w-full no-wrap gap-3"):
                    select("Train on", "audio_source", dict(AUDIO_SOURCES),
                           "Instrumental stems need Prepare with Stems run first").mark("audio-source")
                    loud_num = number("Loudness target (LUFS)", "loudness_lufs",
                                      hint="Empty leaves loudness as it is; -14 is typical") \
                        .props("placeholder=-14 stack-label").mark("loudness-lufs")
                grad_ckpt_sw = switch("Gradient checkpointing", "gradient_checkpointing")
                yue2_hint = ui.label("YuE2: one LoRA on both experts (the one that writes the song's codec tokens and "
                                     "the one that renders them), as ai-toolkit trains it. 60 s crops; memory use "
                                     "is not measured yet. Non-commercial weights. Not yet run on real weights.") \
                    .classes("rz-hint rz-faint").mark("yue2-hint")
                heart_hint = ui.label("HeartMuLa: one LoRA on the backbone and the codebook decoder, trained on "
                                      "HeartCodec tokens from the start of each song (120 s by default). Apache-2.0 "
                                      "weights, about 24.5 GB to download. HeartMuLa published no training code, "
                                      "and this has not yet been run on real weights.") \
                    .classes("rz-hint rz-faint").mark("heartmula-hint")
                section_sw = switch("Section crops (each crop with the lyrics sung in it)", "section_crops")
                section_sw.mark("section-crops")
                section_hint = ui.label("Needs lyric timings: run Prepare with Time lyric lines. Songs without them "
                                        "train as before. Not yet measured against plain crops.") \
                    .classes("rz-hint rz-faint").mark("section-crops-hint")

            with card("Optimisation", "tune"):
                with ui.row().classes("w-full no-wrap gap-3"):
                    number("Steps", "steps", minimum=1, integer=True)
                    lr_num = number("Learning rate", "lr", minimum=0, fmt="%g")
                lr_lokr_hint = ui.label("LoKr: start around 1e-3. Measured on ACE-Step 2B: 1e-4 barely changed the output, 1e-2 drifted away from the training songs") \
                    .classes("rz-hint rz-faint").mark("lr-lokr-hint")
                lr_lokr_hint.set_visibility(str(form.get("adapter") or "lora") == "lokr")
                with ui.row().classes("w-full no-wrap gap-3"):
                    select("Scheduler", "lr_scheduler", list(SCHEDULERS))
                    number("Warm-up steps", "warmup_steps", minimum=0, integer=True)
                with ui.row().classes("w-full no-wrap gap-3"):
                    number("Gradient accumulation", "grad_accum", minimum=1, integer=True)
                    number("Caption dropout", "caption_dropout", minimum=0, maximum=1)
                with ui.row().classes("w-full no-wrap gap-3"):
                    number("Seed", "seed", minimum=0, integer=True)
                    number("Save every (steps)", "save_every", minimum=0, integer=True, hint="0 saves only at the end")
                with ui.row().classes("w-full no-wrap gap-3"):
                    number("Weight average (EMA decay)", "ema_decay", minimum=0, maximum=0.999, fmt="%g",
                           hint="0 is off. 0.98: samples, probes and exports use a running average of the LoRA") \
                        .mark("ema-decay")

        with card("Full fine-tune", "tune", FINETUNE_EXPLAIN):
            ft_switch = ui.switch("Full fine-tune (train the model's weights, not a LoRA)",
                                  value=bool(form.get("ft_enabled"))).mark("ft-switch")
            ft_switch.on_value_change(lambda e: None if syncing["busy"] else (
                apply_finetune_switch(form, bool(e.value)), refresh()))
            with ui.column().classes("w-full gap-3") as ft_box:
                ft_box.mark("ft-box")
                ui.label("Turning it on sets the learning rate to 1e-5 and the optimizer to Adafactor; both can be "
                         "changed. LoRA rank, alpha, adapter kind, DoRA and races do not apply and are switched off.") \
                    .classes("rz-hint")
                with ui.row().classes("w-full no-wrap gap-3 items-start"):
                    number("Window size (GB, 0 = Auto)", "ft_window_gb", minimum=0,
                           hint="Auto: the GPU memory free after the model loads, less the reserve").mark("ft-window-gb")
                    number("Reserve (GB, 0 = measured)", "ft_reserve_gb", minimum=0,
                           hint="Memory kept for activations and sample renders").mark("ft-reserve-gb")
                    number("Steps per window", "ft_window_steps", minimum=25, integer=True,
                           hint="Only with two or more windows; each switch starts a fresh optimizer").mark("ft-window-steps")
                with ui.row().classes("w-full no-wrap gap-3 items-start"):
                    text("Extract LoRA ranks", "ft_extract_ranks", "One or more, like 64 or 32, 64").mark("ft-ranks")
                    number("Anchor", "ft_anchor", minimum=0, fmt="%g",
                           hint="Pull toward the original weights each step; 0 turns it off").mark("ft-anchor")
                    select("Optimizer", "ft_optimizer", dict(FINETUNE_OPTIMIZER_LABELS)).mark("ft-optimizer")
                switch("Keep the delta file (finetune-delta.safetensors)", "ft_save_delta").mark("ft-save-delta")
                resume_init = str(form.get("ft_resume") or "")  # a choice from before; sync_deltas gives it its label
                ft_resume_sel = select("Continue from a delta", "ft_resume",
                                       {"": "Start fresh (no delta)", **({resume_init: resume_init} if resume_init else {})},
                                       "A delta of the same model and variant; it starts a new schedule and a fresh "
                                       "optimizer, not an exact resume")
                ft_resume_sel.mark("ft-resume")

        with card("Extract a LoRA from a delta", "unarchive",
                  "Turns a saved fine-tune delta into LoRA files at the ranks you give, without loading the model. "
                  "The LoRA is an approximation of the fine-tune."):
            with ui.row().classes("w-full no-wrap gap-3 items-start"):
                extract_path = ui.input("Delta file").props("outlined dense").classes("flex-1 rulz-mono min-w-0") \
                    .mark("extract-delta")
                extract_pick = ui.select({}, label="Deltas in the output folder").props("outlined dense clearable") \
                    .classes("w-72").mark("extract-pick")
                extract_pick.on_value_change(lambda e: extract_path.set_value(e.value) if e.value else None)
                extract_ranks = ui.input("Ranks", value="32, 64").props("outlined dense").classes("w-40") \
                    .mark("extract-ranks")
            with ui.row().classes("w-full items-center gap-3"):
                extract_btn = button("Extract LoRA", icon="unarchive", kind="secondary").mark("extract-run")
            extract_results = ui.column().classes("w-full gap-1")

            async def refresh_extract_choices() -> None:
                """Every 10 s: look for new delta files (in a worker thread); an edit then updates the choices."""
                root = str(form.get("output_root") or "")
                options = await run.io_bound(list_deltas, root)
                if options != delta_cache["items"] or root != delta_cache["root"]:
                    delta_cache["root"], delta_cache["items"] = root, options
                    sync_deltas()
                    extract_pick.set_options(options)

            async def run_extract() -> None:
                path = str(extract_path.value or "").strip()
                if not path:
                    notify_error("Choose a delta file first.")
                    return
                try:
                    ranks = ranks_of({"ft_extract_ranks": extract_ranks.value})
                    extract_btn.disable()
                    paths = await run.io_bound(_extract, path, ranks)
                except Exception as e:  # FineTuneError is a ValueError; a model that cannot be found or a licence not accepted too
                    extract_btn.enable()
                    notify_error(str(e) or type(e).__name__)
                    return
                extract_btn.enable()
                extract_results.clear()
                with extract_results:
                    ui.label(f"Wrote {len(paths)} file{'' if len(paths) == 1 else 's'}:").classes("text-sm")
                    for p in paths:
                        ui.label(str(p)).classes("rulz-mono text-sm")

            extract_btn.on_click(run_extract)
            ui.timer(10.0, refresh_extract_choices)
            ui.timer(10.0, fill_sources)

        with card("Samples", "music_note", "Short renders during training, to hear what the LoRA learns."):
            with ui.row().classes("w-full gap-3 items-start"):
                with ui.column().classes("w-40"):
                    number("Every (steps)", "samples_every", minimum=0, integer=True, hint="0: only at the end")
                with ui.column().classes("w-32"):
                    number("Seconds", "samples_seconds", minimum=1)
                with ui.column().classes("w-32"):
                    number("Sampler steps", "samples_steps", minimum=1, integer=True)
                with ui.column().classes("w-32"):
                    number("Guidance", "samples_guidance", minimum=0)
                with ui.column().classes("w-32"):
                    number("Seed", "samples_seed", integer=True)
            switch("Render a set at the start (the untrained base model)", "samples_at_start")
            lyrics_hint = ui.label(
                "Prompts: with none, the trainer renders in_style (the first song's caption and lyrics) and "
                "instrumental (the same caption, lyrics [Instrumental])."
            ).classes("rz-hint").mark("lyrics-hint")

            @ui.refreshable
            def prompt_list() -> None:
                is_sa3 = str(form.get("family") or "acestep15") == "stableaudio3"
                cols = (("name", "Name", "w-36"), ("caption", "Caption", "flex-1")) if is_sa3 else (
                    ("name", "Name", "w-36"), ("caption", "Caption", "flex-1"), ("lyrics", "Lyrics", "flex-1")
                )
                for index, p in enumerate(form["prompts"]):
                    with ui.row().classes("w-full items-start no-wrap gap-2"):
                        for key, label, width in cols:
                            el = ui.textarea(label, value=p.get(key, "")) if key == "lyrics" else ui.input(label, value=p.get(key, ""))
                            el.props("outlined dense" + (" autogrow" if key == "lyrics" else "")).classes(width)
                            el.on_value_change(lambda e, p=p, k=key: (p.__setitem__(k, e.value), refresh()))
                        ui.button(icon="delete", on_click=lambda i=index: remove_prompt(i), color=None) \
                            .props('flat round dense aria-label="Remove this prompt"').classes("rz-icon-btn") \
                            .tooltip("Remove this prompt")

            def add_prompt() -> None:
                form["prompts"].append({"name": f"prompt-{len(form['prompts']) + 1}", "caption": "", "lyrics": ""})
                prompt_list.refresh()
                refresh()

            def remove_prompt(index: int) -> None:
                form["prompts"].pop(index)
                prompt_list.refresh()
                refresh()

            prompt_list()
            button("Add prompt", icon="add", on_click=add_prompt)

        with card("Probes and scores", "analytics",
                  "Renders fixed probes at each sample step and scores style drift, held-out similarity, lyric WER, "
                  "aesthetics and memorization."):
            probes_sw = switch("Enable probes and scores", "probes_enabled")
            with ui.column().classes("w-full gap-3"):
                with ui.row().classes("w-full gap-3 items-start no-wrap"):
                    with ui.column().classes("w-40"):
                        seeds_num = number("Seeds", "probes_seeds", minimum=1, integer=True,
                                           hint="Each probe is rendered at this many seeds")
                    with ui.column().classes("flex-1"):
                        neutral_text = text("Neutral caption", "probes_neutral",
                                            "A fixed caption with no dataset words, to measure style drift")
                    with ui.column().classes("w-44"):
                        device_sel = select("Score device", "probes_device", list(PROBE_DEVICES),
                                            "auto uses the training device, then offloads to CPU")
                with ui.row().classes("w-full items-center gap-4"):
                    ui.label("Scores").classes("text-sm rulz-muted")
                    score_boxes = {}
                    for score_key, score_label in SCORE_LABELS.items():
                        chk = ui.checkbox(score_label, value=score_key in (form.get("probes_scores") or []))
                        score_boxes[score_key] = chk
                        chk.on_value_change(lambda _: update_scores())

            def update_scores() -> None:
                form["probes_scores"] = [k for k, box in score_boxes.items() if box.value]
                refresh()

            def sync_probes_enabled(enabled: bool) -> None:
                for ctrl in (seeds_num, neutral_text, device_sel, *score_boxes.values()):
                    ctrl.set_enabled(enabled)

            sync_probes_enabled(bool(form.get("probes_enabled", True)))
            probes_sw.on_value_change(lambda e: (form.__setitem__("probes_enabled", bool(e.value)),
                                                 sync_probes_enabled(bool(e.value)), refresh()))

        with ui.expansion("Race", icon="flag").props("dense").classes("rulz-card w-full rz-box") as race_group:
            race_group.mark("race-group")
            with ui.column().classes("w-full gap-3 p-3"):
                ui.label("Compare 2 to 4 values of one setting on the same probes, seeds and held-out songs. "
                         "Each run trains for the full steps, so a race of 3 takes about 3 times as long.") \
                    .classes("rz-hint")
                race_options = {k: (v.get("label") or k) if isinstance(v, dict) else str(v)
                                for k, v in race_settings.items()}
                with ui.row().classes("w-full gap-3 items-start no-wrap"):
                    with ui.column().classes("w-64 gap-1"):
                        race_setting_sel = select("Setting", "race_setting", race_options)
                        race_setting_sel.mark("race-setting")
                    with ui.column().classes("flex-1 gap-1"):
                        race_values_in = text("Values", "race_values", "2 to 4 values, comma separated")
                        race_values_in.props('stack-label placeholder="2 to 4 values, comma separated"')
                        race_values_in.mark("race-values")
                race_note_label = ui.label("").classes("rz-hint rz-faint").mark("race-setting-note")
                ui.label("2 to 4 values, comma separated").classes("rz-hint rz-faint")
                with ui.row().classes("w-full items-center gap-3"):
                    start_race_btn = button("Start race", icon="flag", kind="secondary").mark("start-race")
                    race_probes_hint = ui.label(
                        "A race compares runs by their probe scores: turn Probes and scores on."
                    ).classes("text-sm rz-warn").mark("race-probes-hint")
                race_time_label = ui.label("").classes("rz-hint").mark("race-time-estimate")

        with ui.expansion("Config (read-only)", icon="code").props("dense").classes("rulz-card w-full rz-box"):
            yaml_view = ui.code("", language="yaml").classes("w-full")
            yaml_view.copy_button.props('aria-label="Copy"').tooltip("Copy")

        with ui.row().classes("w-full items-center gap-3"):
            if vast_ui is not None:
                vast_ui.build_run_on()
            start = button("Start training", icon="play_arrow", kind="primary", large=True)
            fleet_btn = None
            if vast_ui is not None:  # MT 0.9.0: the second, secondary button (only while Run on is vast.ai)
                fleet_btn = button("Add to the fleet queue", icon="dns", kind="secondary").mark("add-to-fleet")
                fleet_btn.set_visibility(False)
            running_note = ui.label("").classes("text-sm rz-warn")
        blocked = ui.label("").classes("text-sm rz-err").mark("start-blocked")  # the banner is a long way up
        time_label = ui.label("").classes("rz-hint").mark("time-estimate")
        queue_box = ui.column().classes("w-full gap-1")  # not on a vast.ai instance: the queue is this PC's
        with queue_box:
            with ui.row().classes("w-full items-center gap-3"):
                queue_btn = button("Add to the queue", icon="playlist_add").mark("add-to-queue")
                queue_prepare = ui.checkbox("Prepare the dataset first. The text it writes is trained on before you "
                                            "read it.").mark("queue-prepare")
                queue_anyway = ui.checkbox("Train anyway when songs could not be prepared").mark("queue-anyway")
                queue_anyway.bind_visibility_from(queue_prepare, "value")
            ui.label("Prepare fills in what is missing, with the choices on the Dataset page's Prepare card, and never "
                     "replaces your own text.").classes("rz-hint").bind_visibility_from(queue_prepare, "value")

        async def add_to_queue() -> None:
            errors, cfg = validate(form, st.settings.hf_cache_dir)
            if errors or cfg is None:
                notify_error("Fix the settings first.")
                return
            choices = prep.run_form(st.prep_form, cfg) if queue_prepare.value else None
            try:
                name, paused = await run.io_bound(st.queue.add, cfg, choices, bool(queue_anyway.value))
            except (OSError, ValueError) as e:
                notify_error(plain_keys(e))
                return
            notify_ok(f"Added {name} to the queue."
                      + (" The queue is paused: press Resume on the Monitor." if paused else ""))

        queue_btn.on_click(add_to_queue)

        async def start_training() -> None:
            errors, cfg = validate(form, st.settings.hf_cache_dir)
            if errors or cfg is None:
                notify_error("Fix the settings first.")
                return
            if st.jobs.is_running():
                notify_error("A training job is already running. Stop it or wait for it to end.")
                return
            if st.prep.is_running():
                notify_error("A dataset preparation job is running. Wait for it to end or stop it on the Dataset page.")
                return
            if is_race_running():
                notify_error("A race is already running. Stop it or wait for it to end.")
                return
            if job_taken(output_root_of(form), form["name"]):
                new = suggest_free_name(output_root_of(form), form["name"])
                if not await confirm("Name already used", f"{form['name']} already holds a run. Use {new} instead?",
                                     ok_label=f"Use {new}"):
                    return
                form["name"] = new
                name_input.set_value(new)
                errors, cfg = validate(form, st.settings.hf_cache_dir)
                if errors or cfg is None:
                    notify_error("Fix the settings first.")
                    return
            job_dir = job_dir_of(form)
            try:
                st.jobs.start(job_dir, to_yaml(cfg))
            except JobError as e:
                notify_error(e)
                return
            except OSError as e:
                notify_error(f"Could not start the trainer: {e}")
                return
            st.monitor_job = str(job_dir)
            ui.navigate.to("/monitor")

        def start_race() -> None:
            if bool(form.get("ft_enabled")):
                msg = race_refusal({"finetune": {"enabled": True}})
                show_banner_errors([msg])
                notify_error(msg)
                return
            if not bool(form.get("probes_enabled", True)):
                msg = "A race compares runs by their probe scores: turn Probes and scores on."
                show_banner_errors([msg])
                notify_error(msg)
                return
            errors, _ = validate(form, st.settings.hf_cache_dir)
            if errors:
                show_banner_errors(errors)
                notify_error("Fix the settings first.")
                return
            try:
                base = to_config(form, st.settings.hf_cache_dir)
            except ValueError as e:
                show_banner_errors([str(e)])
                notify_error(e)
                return
            if st.jobs.is_running():
                notify_error("A training job is already running. Stop it or wait for it to end.")
                return
            if st.prep.is_running():
                notify_error("A dataset preparation job is running. Wait for it to end or stop it on the Dataset page.")
                return
            if is_race_running():
                notify_error("A race is already running. Stop it or wait for it to end.")
                return
            if st.encoder.is_running():
                notify_error("An encode is running. Wait for it to end or cancel it on the Dataset page.")
                return
            setting = str(form.get("race_setting") or default_race_setting)
            raw_values = str(form.get("race_values") or "")
            try:
                race_mod = _load_race()
                if hasattr(race_mod, "parse_values"):
                    pv = race_mod.parse_values
                    if "family" in inspect.signature(pv).parameters:
                        values = pv(setting, raw_values, family=str(form.get("family") or "acestep15"))
                    else:
                        values = pv(setting, raw_values)
                else:
                    values = [v.strip() for v in raw_values.split(",") if v.strip()]
                race_dir = race_mod.make_race(
                    output_root_of(form), str(form["name"]), setting, values, base
                )
                race_job = getattr(st, "race", None)
                if race_job is None:
                    raise JobError("Race runner is not configured.")
                race_job.start(race_dir)
            except (ValueError, JobError) as e:
                show_banner_errors([plain_keys(e)])
                notify_error(plain_keys(e))
                return
            except OSError as e:
                msg = f"Could not start the race: {e}"
                show_banner_errors([msg])
                notify_error(msg)
                return
            st.monitor_job = ""
            ui.navigate.to("/monitor")

        def race_in_form() -> dict | None:
            """The Race group when it is filled: `{"setting", "values"}` (the values as typed), else None."""
            raw = str(form.get("race_values") or "").strip()
            if not raw:
                return None
            return {"setting": str(form.get("race_setting") or default_race_setting), "values": raw}

        def build_race_spec(base: dict, race: dict) -> dict:
            """The whole race as plain data (race_plan.race_spec): the race's name is the run's name on the form, the
            run names are checked against the output folder. A ValueError carries the sentence."""
            from .. import race_plan

            root = output_root_of(form)
            family = str(base.get("family") or "acestep15")
            values = race_plan.parse_values(race["setting"], race["values"], family)
            return race_plan.race_spec(base, str(form["name"]), race["setting"], values,
                                       lambda name: (root / name).exists())

        async def send_training() -> None:
            if vast_ui is None or vast_ui.sending_busy:
                return
            errors, cfg = validate(form, st.settings.hf_cache_dir)
            if errors or cfg is None:
                notify_error("Fix the settings first.")
                return
            race_spec = None
            race = race_in_form()
            if race is not None and bool(form.get("ft_enabled")):
                notify_error(race_refusal({"finetune": {"enabled": True}}))
                return
            if race is not None:  # MT 0.9.0: the Race group is filled: the whole race goes to the one instance
                try:
                    race_spec = build_race_spec(cfg, race)
                except ValueError as e:
                    show_banner_errors([plain_keys(e)])
                    notify_error(plain_keys(e))
                    return
            if str(form.get("family") or "acestep15") == "stableaudio3" and not bool(st.settings.sa3_license_accepted):
                await open_license_dialog(st)
                refresh()
                return
            vast_ui.sending_busy = True
            try:
                if race_spec is not None:
                    await vast_ui.open_send(cfg, str(form["name"]), root=settings.app_dir(), held=True, race=race_spec)
                else:
                    await vast_ui.open_send(cfg, str(form["name"]), root=settings.app_dir(), held=True)
            finally:
                vast_ui.sending_busy = False

        def add_to_fleet() -> None:
            """MT 0.9.0: open the Fleet tab's Add a run form with this form's config (and its Race group)."""
            errors, cfg = validate(form, st.settings.hf_cache_dir)
            if errors or cfg is None:
                notify_error("Fix the settings first.")
                return
            from . import fleet_page

            fleet_page.prefill_add(cfg, str(form["name"]), race_in_form(), False, "form")
            ui.navigate.to("/fleet")

        async def start_or_send() -> None:
            if is_remote():
                await send_training()
            else:
                await start_training()

        def watch_running() -> None:
            running = st.jobs.is_running()
            preparing = st.prep.is_running()
            racing = is_race_running()
            running_note.set_text(
                "A race is running: stop it on the Monitor page before starting another." if racing else
                "A training job is running: stop it on the Monitor page before starting another." if running else
                "A dataset preparation job is running: wait for it to end or stop it on the Dataset page." if preparing else ""
            )
            if guess["busy"] and not (running or racing):  # a run that just ended has measured its times
                guess["dirty"] = True
            guess["busy"] = running or racing
            if running or preparing or racing:
                if not is_remote():
                    start.disable()
                start_race_btn.disable()

        if vast_ui is not None:
            vast_ui.on_run_on(lambda _: (refresh(), watch_running()))
        start.on_click(start_or_send)
        if fleet_btn is not None:
            fleet_btn.on_click(add_to_fleet)
        start_race_btn.on_click(start_race)
        refresh()
        watch_running()
        ui.timer(2.0, watch_running)
        ui.timer(0.1, slow_tick)  # the debounced slow part of refresh
        ui.timer(0.1, estimate_tick)
