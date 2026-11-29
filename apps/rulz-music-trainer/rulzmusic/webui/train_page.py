"""Train: every setting of the run as a form, validated by the trainer's own config classes, then Start training."""
from __future__ import annotations

from pathlib import Path

from nicegui import ui

from . import dataset, state
from .frame import confirm, frame, notify_error
from .jobs import JobError, job_taken, suggest_free_name
from .runconfig import (ADAPTER_LABELS, AUDIO_SOURCES, BASE_PRECISIONS, DEFAULT_NEUTRAL_CAPTION, PROBE_DEVICES,
                        PROBE_SCORES, SCHEDULERS, SCORE_LABELS, TRAIN_VARIANTS, TRAIN_VARIANT_LABELS, job_dir_of,
                        run_config_fields, to_config, to_yaml, validate)
from .theme import button
from .widgets import bound_fields, card, folder_input, page_title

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


def build() -> None:
    st = state.get()
    form = st.form
    race_settings = _race_settings()
    default_race_setting = next(iter(race_settings), "rank")
    for key, value in (("adapter", "lora"), ("dora", False), ("lokr_factor", 8), ("base_precision", "bf16"),
                       ("probes_enabled", True), ("probes_seeds", 4), ("probes_neutral", DEFAULT_NEUTRAL_CAPTION),
                       ("probes_scores", list(PROBE_SCORES)), ("probes_device", "auto"),
                       ("race_setting", default_race_setting), ("race_values", "")):
        form.setdefault(key, value)
    if form.get("race_setting") not in race_settings:
        form["race_setting"] = default_race_setting
    with frame("train"):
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

        def refresh() -> None:
            is_lokr = str(form.get("adapter") or "lora") == "lokr"
            lora_row.set_visibility(not is_lokr)
            rank_num.set_visibility(not is_lokr)
            alpha_num.set_visibility(not is_lokr)
            lokr_factor_num.set_visibility(is_lokr)
            lr_lokr_hint.set_visibility(is_lokr)
            errors, cfg = validate(form, st.settings.hf_cache_dir)
            show_banner_errors(errors)
            busy = st.jobs.is_running() or st.prep.is_running() or is_race_running()
            probes_on = bool(form.get("probes_enabled", True))
            start.set_enabled(not errors and not busy)
            start_race_btn.set_enabled(probes_on and not errors and not busy)
            race_probes_hint.set_visibility(not probes_on)
            cur_setting = str(form.get("race_setting") or default_race_setting)
            setting_info = race_settings.get(cur_setting)
            race_note_label.set_text(setting_info.get("note", "") if isinstance(setting_info, dict) else "")
            yaml_view.set_content(to_yaml(cfg) if cfg else "# fix the fields above to see the config")
            rights = dataset.read_rights(form["dataset"]) if form.get("dataset") and Path(str(form["dataset"])).is_dir() \
                else {"source": "unknown", "note": ""}
            if rights["source"] == "unknown":
                rights_line.set_text("Rights for this dataset are not set (Dataset page): exports will say unknown.")
            else:
                rights_line.set_text(f"Rights: {dataset.RIGHTS_SOURCES[rights['source']]}. The trainer reads them from the dataset folder.")

        text, number, select, switch = bound_fields(form, lambda: refresh())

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
                variant_sel = select("Variant", "variant", dict(TRAIN_VARIANT_LABELS), "base is the one to train")
                variant_sel.mark("variant")
                ui.label("XL: about 4B parameters, about 20 GB download") \
                    .classes("rz-hint rz-faint").mark("xl-hint")
                with ui.row().classes("w-full no-wrap gap-3 items-center"):
                    adapter_sel = select("Adapter", "adapter", dict(ADAPTER_LABELS))
                    adapter_sel.mark("adapter")
                    dora_chk = ui.checkbox("DoRA", value=bool(form.get("dora", False)),
                                           on_change=lambda e: (form.__setitem__("dora", bool(e.value)), refresh()))
                    dora_chk.mark("dora")
                ui.label("LoKr and DoRA files load in ComfyUI; the PEFT folder is written for plain LoRA only") \
                    .classes("rz-hint rz-faint").mark("adapter-hint")
                with ui.row().classes("w-full no-wrap gap-3") as lora_row:
                    rank_num = number("Rank", "rank", minimum=1, integer=True)
                    rank_num.mark("rank")
                    alpha_num = number("Alpha", "alpha", minimum=0.01)
                    alpha_num.mark("alpha")
                lokr_factor_num = number("LoKr factor", "lokr_factor", minimum=1, integer=True)
                lokr_factor_num.mark("lokr-factor")
                base_prec_sel = select("Base weights", "base_precision", list(BASE_PRECISIONS))
                base_prec_sel.mark("base-precision")
                ui.label("int8 stores the base model in about half the memory: for XL on 16 GB cards") \
                    .classes("rz-hint rz-faint").mark("int8-hint")
                number("Crop length (seconds)", "max_seconds", minimum=1, hint="30 s crops are twice as fast per step; whole songs need 240")
                with ui.row().classes("w-full no-wrap gap-3"):
                    select("Train on", "audio_source", dict(AUDIO_SOURCES),
                           "Instrumental stems need Prepare with Stems run first")
                    number("Loudness target (LUFS)", "loudness_lufs",
                           hint="Empty leaves loudness as it is; -14 is typical").props("placeholder=-14 stack-label")
                switch("Gradient checkpointing", "gradient_checkpointing")

            with card("Optimisation", "tune"):
                with ui.row().classes("w-full no-wrap gap-3"):
                    number("Steps", "steps", minimum=1, integer=True)
                    number("Learning rate", "lr", minimum=0, fmt="%g")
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
                    number("Seed", "seed", integer=True)
                    number("Save every (steps)", "save_every", minimum=0, integer=True, hint="0 saves only at the end")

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
            ui.label("Prompts: with none, the trainer renders in_style (the first song's caption and lyrics) and "
                     "instrumental (the same caption, lyrics [Instrumental]).").classes("rz-hint")

            @ui.refreshable
            def prompt_list() -> None:
                for index, p in enumerate(form["prompts"]):
                    with ui.row().classes("w-full items-start no-wrap gap-2"):
                        for key, label, width in (("name", "Name", "w-36"), ("caption", "Caption", "flex-1"),
                                                  ("lyrics", "Lyrics", "flex-1")):
                            el = ui.textarea(label, value=p.get(key, "")) if key == "lyrics" else ui.input(label, value=p.get(key, ""))
                            el.props("outlined dense" + (" autogrow" if key == "lyrics" else "")).classes(width)
                            el.on_value_change(lambda e, p=p, k=key: (p.__setitem__(k, e.value), refresh()))
                        ui.button(icon="delete", on_click=lambda i=index: remove_prompt(i), color=None) \
                            .props("flat round dense").classes("rz-icon-btn").tooltip("Remove this prompt")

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
                        race_values_in.props('placeholder="2 to 4 values, comma separated"')
                        race_values_in.mark("race-values")
                race_note_label = ui.label("").classes("rz-hint rz-faint").mark("race-setting-note")
                ui.label("2 to 4 values, comma separated").classes("rz-hint rz-faint")
                with ui.row().classes("w-full items-center gap-3"):
                    start_race_btn = button("Start race", icon="flag", kind="secondary").mark("start-race")
                    race_probes_hint = ui.label(
                        "A race compares runs by their probe scores: turn Probes and scores on."
                    ).classes("text-sm rz-warn").mark("race-probes-hint")

        with ui.expansion("Config (read-only)", icon="code").props("dense").classes("rulz-card w-full rz-box"):
            yaml_view = ui.code("", language="yaml").classes("w-full")

        with ui.row().classes("w-full items-center gap-3"):
            start = button("Start training", icon="play_arrow", kind="primary", large=True)
            running_note = ui.label("").classes("text-sm rz-warn")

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
            if job_taken(form["output_root"], form["name"]):
                new = suggest_free_name(form["output_root"], form["name"])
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
                    values = race_mod.parse_values(setting, raw_values)
                else:
                    values = [v.strip() for v in raw_values.split(",") if v.strip()]
                race_dir = race_mod.make_race(
                    Path(str(form["output_root"])), str(form["name"]), setting, values, base
                )
                race_job = getattr(st, "race", None)
                if race_job is None:
                    raise JobError("Race runner is not configured.")
                race_job.start(race_dir)
            except (ValueError, JobError) as e:
                show_banner_errors([str(e)])
                notify_error(e)
                return
            except OSError as e:
                msg = f"Could not start the race: {e}"
                show_banner_errors([msg])
                notify_error(msg)
                return
            st.monitor_job = ""
            ui.navigate.to("/monitor")

        def watch_running() -> None:
            running = st.jobs.is_running()
            preparing = st.prep.is_running()
            racing = is_race_running()
            running_note.set_text(
                "A race is running: stop it on the Monitor page before starting another." if racing else
                "A training job is running: stop it on the Monitor page before starting another." if running else
                "A dataset preparation job is running: wait for it to end or stop it on the Dataset page." if preparing else ""
            )
            if running or preparing or racing:
                start.disable()
                start_race_btn.disable()

        start.on_click(start_training)
        start_race_btn.on_click(start_race)
        refresh()
        watch_running()
        ui.timer(2.0, watch_running)
