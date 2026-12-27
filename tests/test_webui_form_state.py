"""The page keeps its settings: raw snapshots survive what to_config() would refuse or drop, what this version can no
longer take is skipped, the saved file is written whole, and a config comes in from text as it does from a file."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


class Box:
    """A form widget: .value, and .options on a choice."""

    def __init__(self, value=None, options=None):
        self.value = value
        if options is not None:
            self.options = options


class Unreadable(Box):
    """Like the race rows while one is half typed."""

    @property
    def value(self):
        raise ValueError("cannot read this")

    @value.setter
    def value(self, _):
        pass


def _form(**widgets) -> webui.Form:
    f = webui.Form()
    f.w.update({"model_preset": Box("MOSS-Image-Base"), "model_path": Box(""), **widgets})
    return f


def test_snapshot_keeps_values_to_config_would_refuse():
    f = _form(steps=Box(None), soup_files=Box("a.safetensors"), soup_run=Box(False))
    f.extras["cfg_path"] = Box("configs/mine.yaml")
    snap = f.snapshot()
    assert snap["steps"] is None
    assert snap["soup_files"] == "a.safetensors"  # to_config() drops the files while the soup is off
    assert snap["cfg_path"] == "configs/mine.yaml"


def test_snapshot_keeps_the_last_readable_value():
    f = _form(race_configs=Unreadable())
    assert f.snapshot({"race_configs": [{"name": "a"}]})["race_configs"] == [{"name": "a"}]
    assert "race_configs" not in f.snapshot()


def test_restore_round_trip_through_json():
    f = _form(steps=Box(100), resolutions=Box([1.0], [0.5, 1.0, 1.5]))
    f.w["steps"].value, f.w["resolutions"].value = 2500, [0.5, 1.5]
    saved = json.loads(json.dumps(f.snapshot()))
    f.w["steps"].value, f.w["resolutions"].value = 100, [1.0]
    f.restore(saved)
    assert f.w["steps"].value == 2500
    assert f.w["resolutions"].value == [0.5, 1.5]


def test_restore_skips_what_this_version_cannot_take():
    f = _form(device=Box("cuda:0", ["cuda:0"]), steps=Box(100))
    f.w["model_preset"].options = list(webui.MODEL_PRESETS)
    f.restore({"device": "cuda:3", "gone_option": 1, "steps": 200, "model_preset": "Removed model"})
    assert f.w["device"].value == "cuda:0"
    assert f.w["steps"].value == 200
    assert f.w["model_preset"].value == "MOSS-Image-Base"
    assert "gone_option" not in f.w


def test_restore_leaves_side_effects_off_and_follows_the_family():
    seen = []

    class Watched(Box):
        def __setattr__(self, name, value):
            if name == "value" and hasattr(self, "value"):
                seen.append((f.loading, f.preset_sync))
            super().__setattr__(name, value)

    f = _form(preset_toggle=Watched(False))
    f.restore({"preset_toggle": True, "model_preset": "Krea-2-Raw"})
    assert seen == [(True, True)]
    assert not f.loading and not f.preset_sync
    assert f.target_family == "krea2"


def test_the_wizards_format_lists_change_before_the_value():
    """The wizard's select is bound to the form's: with the old family's list, fp8_scaled came back blank."""
    calls = []

    class Choice(Box):
        def set_options(self, options, value=None):
            calls.append((self.name, list(options)))
            self.options = options
            if value is not None:
                self.value = value

    form_sel, copy = Choice("int8_convrot", ["int8_convrot"]), Choice("int8_convrot", ["int8_convrot"])
    form_sel.name, copy.name = "form", "wizard"
    f = _form(model_file_quant=form_sel)
    f.quant_copies["model_file_quant"] = copy
    f.set_quant_options("krea2")
    assert [c[0] for c in calls] == ["wizard", "form"]
    assert "fp8_scaled" in copy.options


@pytest.mark.parametrize(("value", "fits"), [("a", True), ("z", False), (["a", "b"], True), (["a", "z"], False),
                                             (None, True), ({"x": 1}, False)])
def test_fits_options_with_a_dict_of_choices(value, fits):
    assert webui.fits_options(Box("a", {"a": "A", "b": "B"}), value) is fits


def test_fits_options_without_choices():
    assert webui.fits_options(Box("a"), {"anything": 1})


def test_form_file_round_trip_leaves_no_temporary(tmp_path, monkeypatch):
    monkeypatch.setattr(webui, "FORM_FILE", tmp_path / ".webui_form.json")
    assert webui.load_form_state() is None
    assert webui.save_form_state(json.dumps({"advanced": True}))
    assert webui.load_form_state() == {"advanced": True}
    assert [p.name for p in tmp_path.iterdir()] == [".webui_form.json"]


@pytest.mark.parametrize("text", ["{torn", "[1, 2]"])
def test_a_bad_form_file_counts_as_none(tmp_path, monkeypatch, text):
    monkeypatch.setattr(webui, "FORM_FILE", tmp_path / ".webui_form.json")
    webui.FORM_FILE.write_text(text, encoding="utf-8")
    assert webui.load_form_state() is None


def test_a_failed_write_reports_false(tmp_path, monkeypatch):
    monkeypatch.setattr(webui, "FORM_FILE", tmp_path / "missing_folder" / ".webui_form.json")
    assert webui.save_form_state("{}") is False


def test_config_yaml_text_round_trip():
    cfg = TrainConfig(job_name="round_trip", steps=1234)
    back, missing, unknown = TrainConfig.parse_report(cfg.to_yaml(), "a.yaml")
    assert back.to_dict() == cfg.to_dict()
    assert missing == [] and unknown == []


def test_parse_report_reports_like_load_report(tmp_path):
    text = "job_name: old\nretired_option: 1\n"
    path = tmp_path / "old.yaml"
    path.write_text(text, encoding="utf-8")
    cfg, missing, unknown = TrainConfig.parse_report(text)
    assert cfg.job_name == "old" and unknown == ["retired_option"] and "steps" in missing
    assert TrainConfig.load_report(path)[1:] == (missing, unknown)


def test_parse_report_refuses_what_is_not_a_config():
    with pytest.raises(ValueError, match="notes.yaml is not a RulZ AI Trainer config"):
        TrainConfig.parse_report("- a\n- b\n", "notes.yaml")


@pytest.mark.parametrize(("job", "name"), [("my_lora", "my_lora.yaml"), ('a/b:c*"d', "a_b_c__d.yaml"),
                                           ("  ..", "config.yaml"), ("", "config.yaml")])
def test_config_file_name(job, name):
    assert webui.config_file_name(job) == name


class _DatasetBox(Box):
    selected: list = []


def _filled_form(cfg: TrainConfig) -> webui.Form:
    """A form with a widget for every value from_config fills, filled from `cfg`."""
    keys = set(cfg.to_dict()) | {"model_preset", "soup_run", "noise_run", "race_paired", "sample_aspect", "sample_mp",
                                 "turbo_mode", "sample_lora_mode", "guidance_lora_mode", "adapter_mode"}
    keys |= {f"target_{t}" for t in webui.TARGETS + list(webui.EXTRA_TARGETS)}
    f = webui.Form()
    f.w = {k: Box() for k in keys}
    f.w["datasets"] = _DatasetBox()
    f.set_quant_options = lambda *a: None
    f.from_config(cfg)
    return f


def test_loaded_settings_without_a_field_survive_to_config():
    """weight_decay, lora_dropout, the hull_* tuning, cache_dir...: no field on the Train page, so a loaded config's
    values are kept (Load then Start or Save), not replaced by the defaults; model_arch is the loaded type while it is
    in force (stage 2b B2: the default MOSS path does not say krea2, so it is written), never the base's. Each dataset
    keeps its own trigger, class and kind."""
    loaded = TrainConfig(weight_decay=0.0, lora_dropout=0.1, hull_clip=3.0, cache_dir="mycache", model_arch="krea2",
                         datasets=[{"path": "a", "trigger": "ohwx", "class": "man", "kind": "person"}])
    f = _filled_form(loaded)
    assert f.w["datasets"].value[0] == {"path": "a", "resolutions": [], "repeats": 1, "trigger": "ohwx",
                                        "class": "man", "kind": "person"}
    f.w["datasets"].value = loaded.datasets  # (the picker's own getter rebuilds these from its rows)
    out = f.to_config()
    assert (out.weight_decay, out.lora_dropout, out.hull_clip, out.cache_dir) == (0.0, 0.1, 3.0, "mycache")
    assert out.model_arch == "krea2" and out.datasets[0]["trigger"] == "ohwx"
    f.explicit_arch = None  # (no type in force: auto, never the loaded config's own model_arch through the base)
    assert f.to_config().model_arch == "auto"
    assert webui.Form().w == {}  # (a fresh page without a loaded config: the defaults, as before)


def _reloaded(f: webui.Form, drop: tuple = ()) -> webui.Form:
    """What a reload makes of `f`: persist() writes the form, the loaded config and the engine's page state as JSON;
    restore_page puts the loaded config back first, then the form, then the engine's page state. `drop`: keys an
    older version did not save."""
    saved = json.loads(json.dumps({"form": f.snapshot(), "base": f.base_state(), **f.rules.page_state()}, indent=1,
                                  default=str))
    for key in drop:
        del saved[key]
    g = webui.headless_form()
    g.restore_base(saved["base"])
    g.restore(saved["form"])
    g.rules.restore_page_state(saved)
    g.rules.settle()
    return g


def test_the_loaded_config_survives_a_reload():
    """Before 4.74.1 a reload (or a restarted Trainer) forgot the loaded config, so the settings without a field on the
    Train page (LoRA dropout, the minimum bucket side, the caption extension, ...) fell back to their defaults at the
    next Start or Save. A field's own value still wins over the loaded one."""
    f = webui.headless_form()
    f.from_config(TrainConfig(lora_dropout=0.1, min_bucket_side=384, caption_ext=".caption", learning_rate=0.0003))
    f.rules.settle()
    f.w["learning_rate"].value = 0.0002
    out = _reloaded(_reloaded(f)).to_config()
    assert (out.lora_dropout, out.min_bucket_side, out.caption_ext) == (0.1, 384, ".caption")
    assert out.learning_rate == 0.0002


def test_reset_and_a_page_without_a_load_have_no_loaded_config():
    """A fresh page has nothing loaded; Reset puts the fresh page's state back (base None), so the settings without a
    field go back to their defaults too, as "Settings reset to their defaults" says."""
    f = webui.headless_form()
    assert f.base_state() is None
    f.from_config(TrainConfig(lora_dropout=0.1))
    f.restore_base(None)
    assert f.base_state() is None and f.to_config().lora_dropout == TrainConfig().lora_dropout


def test_a_saved_config_from_another_version_is_read_as_load_reads_it():
    """A setting this version no longer has is dropped and a new one takes its default, as Load does."""
    data = TrainConfig(lora_dropout=0.1).to_dict()
    data["a_removed_setting"] = 1
    del data["race_drop_margin"]
    f = webui.headless_form()
    f.restore_base(json.loads(json.dumps(data)))
    base = f.base_state()
    assert base["lora_dropout"] == 0.1 and "a_removed_setting" not in base
    assert base["race_drop_margin"] == TrainConfig().race_drop_margin


@pytest.mark.parametrize("data", ["text", 5, ["a"], True])
def test_a_saved_config_that_is_not_one_leaves_nothing_loaded(data):
    f = webui.headless_form()
    f.from_config(TrainConfig(lora_dropout=0.1))
    f.restore_base(data)
    assert f.base_state() is None and f.to_config().lora_dropout == TrainConfig().lora_dropout


def _renamed(f: webui.Form, job: str) -> str:
    """The job renamed on the page; the wizard's review (it runs after every change) moves its Save as path along."""
    f.w["job_name"].value = job
    f.rules.review_save_path()
    f.rules.settle()
    return f.extras["wizard_cfg_path"].value


def test_the_save_as_path_follows_a_renamed_job_after_a_reload():
    """Before 4.74.2 a reload took the restored Save as path for one the user typed, so after a rename the wizard's
    Save config wrote the renamed job's settings over the old job's config file, without asking."""
    f = webui.headless_form()
    assert _renamed(f, "jobA") == "configs/jobA.yaml"
    g = _reloaded(f)
    assert g.extras["wizard_cfg_path"].value == "configs/jobA.yaml" and not g.rules.save_path_typed
    assert _renamed(g, "jobB") == "configs/jobB.yaml"
    assert _renamed(_reloaded(g), "jobC") == "configs/jobC.yaml"


def test_a_typed_save_as_path_stays_over_a_reload_and_a_rename():
    f = webui.headless_form()
    _renamed(f, "jobA")
    f.extras["wizard_cfg_path"].value = "configs/mine.yaml"
    f.rules.settle()
    g = _reloaded(f)
    assert g.rules.save_path_typed and _renamed(g, "jobB") == "configs/mine.yaml"


def test_an_emptied_save_as_path_follows_the_job_after_a_reload():
    f = webui.headless_form()
    _renamed(f, "jobA")
    f.extras["wizard_cfg_path"].value = ""
    f.rules.settle()
    assert _renamed(_reloaded(f), "jobB") == "configs/jobB.yaml"


def test_a_default_path_the_review_had_not_moved_yet_follows_after_a_reload():
    """The job renamed while the review could not run (a half-typed number), then a reload: the path is still the
    wizard's own default, so once the review runs it follows the new name (the saved state says so; the path's text
    alone would look typed)."""
    f = webui.headless_form()
    _renamed(f, "jobA")
    f.w["job_name"].value = "jobB"  # (no review: it could not read the form)
    g = _reloaded(f)
    assert not g.rules.save_path_typed and g.extras["wizard_cfg_path"].value == "configs/jobA.yaml"
    g.rules.review_save_path()
    g.rules.settle()
    assert g.extras["wizard_cfg_path"].value == "configs/jobB.yaml"


def test_a_state_saved_before_4_74_2_is_judged_from_its_values():
    """A .webui_form.json from before 4.74.2 does not say whether the path was typed: the job's own default is the
    wizard's, any other path the user's."""
    old = ("save_path_typed", "last_save_path")
    f = webui.headless_form()
    _renamed(f, "jobA")
    assert _renamed(_reloaded(f, drop=old), "jobB") == "configs/jobB.yaml"
    f.extras["wizard_cfg_path"].value = "configs/mine.yaml"
    f.rules.settle()
    assert _renamed(_reloaded(f, drop=old), "jobC") == "configs/mine.yaml"


def test_an_old_state_is_judged_by_the_job_name_while_a_setting_cannot_be_read(monkeypatch):
    """A state from before 4.74.2 with a half-typed number on the page (the headless boxes refuse one, so to_config
    fails here instead): the job name box still decides."""
    f = webui.headless_form()
    _renamed(f, "jobA")

    def unreadable(self):
        raise ValueError("could not convert string to float: 'x'")

    monkeypatch.setattr(webui.Form, "to_config", unreadable)
    g = _reloaded(f, drop=("save_path_typed", "last_save_path"))
    assert not g.rules.save_path_typed and g.rules.last_save_path == "configs/jobA.yaml"


def test_the_prompt_check_settings_round_trip_through_the_page():
    """The probe presets' subject, each probe's expected frame, the extra prompts and the two settings that act on
    the check go to the page and back; a prompt of one's own (a mapping in the config file) has no field and is
    kept beside the presets picked on the page."""
    own = {"name": "beach", "prompt": "tok on a beach, full body", "expect": "full"}
    loaded = TrainConfig(probe_subject="a tall woman", probe_face_expect="headshot", probe_body_expect="none",
                         probe_checks=["full_walking", own, "upper_cafe"], probe_check_seeds=2,
                         likeness_best_min_kept=0.5, race_drop_drift=0.4, race_drop_drift_probes=3,
                         datasets=[{"path": "a"}])
    f = _filled_form(loaded)
    assert f.w["probe_checks"].value == ["full_walking", "upper_cafe"]  # the page lists the presets
    assert (f.w["probe_subject"].value, f.w["probe_face_expect"].value, f.w["race_drop_drift"].value) == \
        ("a tall woman", "headshot", 0.4)
    f.w["datasets"].value = loaded.datasets
    f.w["probe_checks"].value = ["full_sitting"]  # the user changes the presets on the page
    out = f.to_config()
    assert out.probe_checks == ["full_sitting", own]
    assert (out.probe_subject, out.probe_face_expect, out.probe_body_expect) == ("a tall woman", "headshot", "none")
    assert (out.probe_check_seeds, out.likeness_best_min_kept, out.race_drop_drift, out.race_drop_drift_probes) == \
        (2, 0.5, 0.4, 3)
    # the defaults: nothing checked beyond the guess, nothing acts
    plain = _filled_form(TrainConfig(datasets=[{"path": "a"}]))
    plain.w["datasets"].value = [{"path": "a"}]
    d = plain.to_config()
    assert (d.probe_checks, d.probe_face_expect, d.likeness_best_min_kept, d.race_drop_drift) == ([], "", 0.0, 0.0)


def test_the_race_drop_margin_round_trips_and_an_emptied_box_is_the_default():
    """race_drop_margin goes to the page and back; 0 (any gap) stays 0, an emptied box is the default 7.5."""
    for margin in (3.0, 0.0):
        f = _filled_form(TrainConfig(race_drop_margin=margin, datasets=[{"path": "a"}]))
        assert f.w["race_drop_margin"].value == margin
        f.w["datasets"].value = [{"path": "a"}]
        assert f.to_config().race_drop_margin == margin
    f = _filled_form(TrainConfig(datasets=[{"path": "a"}]))
    f.w["datasets"].value = [{"path": "a"}]
    f.w["race_drop_margin"].value = None
    assert f.to_config().race_drop_margin == 7.5


def test_the_monitor_names_check_images_and_shows_the_kept_share():
    assert webui.probe_image_title("probes/step000600_face_1.png") == "Face probe 2"
    assert webui.probe_image_title("probes/s43_step000600_check-full_walking_0.png") == "Prompt check full_walking 1"
    rec = {"face_norm": 47.0, "body_norm": 17.0, "combined": 32.0, "scale": {"face": [0, 1]}}
    assert "on-prompt" not in webui.probe_score_line(rec)
    assert webui.probe_score_line({**rec, "prompt_check": {"kept_share": 0.375}}).endswith("| on-prompt 38%")
    assert "on-prompt" not in webui.probe_score_line({**rec, "prompt_check": {"kept_share": None}})  # the step-0 probe


def test_likeness_framing_is_on_by_default_and_goes_to_the_page_and_back():
    plain = _filled_form(TrainConfig(datasets=[{"path": "a"}]))
    plain.w["datasets"].value = [{"path": "a"}]
    assert plain.w["likeness_framing"].value is True and plain.to_config().likeness_framing is True
    off = _filled_form(TrainConfig(likeness_framing=False, datasets=[{"path": "a"}]))
    off.w["datasets"].value = [{"path": "a"}]
    assert off.w["likeness_framing"].value is False and off.to_config().likeness_framing is False


def test_the_run_report_switch_goes_to_the_page_and_back():
    plain = _filled_form(TrainConfig(datasets=[{"path": "a"}]))
    plain.w["datasets"].value = [{"path": "a"}]
    assert plain.w["run_report"].value is False and plain.to_config().run_report is False
    on = _filled_form(TrainConfig(run_report=True, datasets=[{"path": "a"}]))
    on.w["datasets"].value = [{"path": "a"}]
    assert on.to_config().run_report is True


def test_an_emptied_number_box_is_the_trainers_default_and_a_typed_zero_stays():
    """lora_ema 0 switches the weight average off; an emptied box (None) used to do the same."""
    f = _filled_form(TrainConfig(datasets=[{"path": "a"}]))
    f.w["datasets"].value = [{"path": "a"}]
    for key in ("lora_ema", "video_resolution", "isolation_pairs", "soup_rank", "race_pick_minutes", "dop_every"):
        f.w[key].value = None
    out = f.to_config()
    d = TrainConfig()
    assert (out.lora_ema, out.video_resolution, out.isolation_pairs, out.soup_rank, out.race_pick_minutes,
            out.dop_every) == (d.lora_ema, d.video_resolution, d.isolation_pairs, d.soup_rank, d.race_pick_minutes,
                               d.dop_every)
    f.w["lora_ema"].value = 0
    f.w["soup_rank"].value = 0
    out = f.to_config()
    assert out.lora_ema == 0 and out.soup_rank == 0


def test_weight_noise_goes_to_the_page_and_back():
    loaded = TrainConfig(weight_noise=0.0125, weight_noise_mode="absolute", weight_noise_bound_norm=True,
                         datasets=[{"path": "a"}])
    f = _filled_form(loaded)
    assert (f.w["weight_noise"].value, f.w["weight_noise_mode"].value, f.w["weight_noise_bound_norm"].value) == \
        (0.0125, "absolute", True)
    f.w["datasets"].value = loaded.datasets
    out = f.to_config()
    assert (out.weight_noise, out.weight_noise_mode, out.weight_noise_bound_norm) == (0.0125, "absolute", True)
    f.w["weight_noise"].value = None  # an emptied box is the default (off), not 0.0125
    assert f.to_config().weight_noise == 0.0


def test_module_dropout_goes_to_the_page_and_back():
    loaded = TrainConfig(module_dropout=0.3, datasets=[{"path": "a"}])
    f = _filled_form(loaded)
    assert f.w["module_dropout"].value == 0.3
    f.w["datasets"].value = loaded.datasets
    assert f.to_config().module_dropout == 0.3
    f.w["module_dropout"].value = None  # an emptied box is the default (off), not 0.3
    assert f.to_config().module_dropout == 0.0


def test_the_late_taper_goes_to_the_page_and_back():
    loaded = TrainConfig(optimizer="keel5", automagic_taper=0.25, automagic_taper_to=1e-5, datasets=[{"path": "a"}])
    f = _filled_form(loaded)
    assert (f.w["automagic_taper"].value, f.w["automagic_taper_to"].value) == (0.25, 1e-5)
    f.w["datasets"].value = loaded.datasets
    out = f.to_config()
    assert (out.automagic_taper, out.automagic_taper_to) == (0.25, 1e-5)
    f.w["automagic_taper"].value = f.w["automagic_taper_to"].value = None  # an emptied box is the default
    out = f.to_config()
    assert (out.automagic_taper, out.automagic_taper_to) == (0.0, 0.0)


def test_automagic_lr_reset_goes_to_the_page_and_back():
    loaded = TrainConfig(optimizer="keel5", automagic_lr_reset=True, automagic_lr_reset_to=5e-5,
                         datasets=[{"path": "a"}])
    f = _filled_form(loaded)
    assert (f.w["automagic_lr_reset"].value, f.w["automagic_lr_reset_to"].value) == (True, 5e-5)
    assert "automagic_start_lr" not in f.w and "start_lr" not in f.w
    assert "automagic_start_lr" not in f.snapshot() and "start_lr" not in f.snapshot()
    f.w["datasets"].value = loaded.datasets
    out = f.to_config()
    assert (out.automagic_lr_reset, out.automagic_lr_reset_to) == (True, 5e-5)
    f.w["automagic_lr_reset_to"].value = None  # an emptied box is the default (0 = start lr)
    assert f.to_config().automagic_lr_reset_to == 0.0


def test_keel_lookahead_lr_to_goes_to_the_page_and_back():
    loaded = TrainConfig(optimizer="keel5", keel_lookahead=True, keel_lookahead_lr_to=5e-5,
                         keel_lookahead_lock=True, datasets=[{"path": "a"}])
    f = _filled_form(loaded)
    assert (f.w["keel_lookahead"].value, f.w["keel_lookahead_lr_to"].value,
            f.w["keel_lookahead_lock"].value) == (True, 5e-5, True)
    f.w["datasets"].value = loaded.datasets
    out = f.to_config()
    assert (out.keel_lookahead, out.keel_lookahead_lr_to, out.keel_lookahead_lock) == (True, 5e-5, True)
    f.w["keel_lookahead_lr_to"].value = None  # an emptied box is the default (0 = multiply by keel_lookahead_lr)
    f.w["keel_lookahead_lock"].value = False
    out2 = f.to_config()
    assert (out2.keel_lookahead_lr_to, out2.keel_lookahead_lock) == (0.0, False)


def test_an_emptied_number_box_takes_its_default_and_is_named():
    # an emptied number box (None) used to fail the start with "float() argument must be ... not 'NoneType'"
    f = _form(isolation_pair_weight=Box(None), dop_weight=Box(None), lora_rank=Box(16))
    assert f.value("isolation_pair_weight") == webui.TrainConfig().isolation_pair_weight
    assert f.value("dop_weight") == webui.TrainConfig().dop_weight
    assert f.value("lora_rank") == 16
    assert f.emptied == ["isolation_pair_weight", "dop_weight"]


def test_ema_on_cpu_goes_to_the_page_and_back():
    """Where the weight average is kept: a select on the Train tab next to the weight average, saved with the run."""
    assert webui.RACE_LABELS["ema_on_cpu"] == "Weight average in system memory"
    if not hasattr(TrainConfig(), "ema_on_cpu"):
        pytest.skip("TrainConfig has no ema_on_cpu yet")
    assert TrainConfig().ema_on_cpu == "auto"
    loaded = TrainConfig(ema_on_cpu="on", datasets=[{"path": "a"}])
    f = _filled_form(loaded)
    assert f.w["ema_on_cpu"].value == "on"
    f.w["datasets"].value = loaded.datasets
    assert f.to_config().ema_on_cpu == "on"
    f.w["ema_on_cpu"].value = "off"
    assert f.to_config().ema_on_cpu == "off"
    f.w["ema_on_cpu"].value = None  # an emptied box is the default
    assert f.to_config().ema_on_cpu == "auto"


# ---- the Wizard's bookkeeping in the page's saved state ("wizard_model_auto", stage 2b B3)

@pytest.mark.parametrize("family", sorted(webui.MODEL_WIZARD_AUTO))
@pytest.mark.parametrize("goal", sorted(webui.WIZARD_GOALS))
def test_the_wizards_family_values_survive_the_saved_files_json(family, goal):
    """Every value the Wizard can record as applied (its recommendation per family and goal) or as displaced (the
    plain value or the form's default) reads back _same after persist's json.dumps(default=str) and a load."""
    recs = webui.wizard_recommendations(TrainConfig(model_arch=family), goal, [], None)
    applied = {k: recs[k][0] for k in webui.MODEL_WIZARD_AUTO[family] if k in recs}
    form = webui.headless_form()
    prev = {k: (webui.MODEL_AUTO_OFF[k], form.w[k].value) for k in applied}
    back = json.loads(json.dumps({"applied": applied, "prev": prev}, indent=1, default=str))
    assert applied and set(back["applied"]) == set(applied)
    for k, v in applied.items():
        assert webui._same(back["applied"][k], v) and webui._same(v, back["applied"][k]), (k, v, back["applied"][k])
        for i, p in enumerate(prev[k]):
            assert webui._same(back["prev"][k][i], p), (k, p, back["prev"][k][i])


def _bare_wizard(set_up=True) -> "webui.Wizard":
    """The Wizard's bookkeeping alone (no page): its own methods on a headless form (MOSS-Image, nothing loaded)."""
    w = object.__new__(webui.Wizard)
    w.f, w.set_up = webui.headless_form(), set_up
    w.model_auto_family, w.model_auto_applied, w.model_auto_prev, w.model_auto_loads = "", {}, {}, 0
    return w


MOSS_MEMBER = {"family": "moss_image", "applied": {"timestep_sampling": "reference", "weight_decay": 1e-4},
               "prev": {"weight_decay": 0.01}}


def test_a_valid_saved_member_is_put_back_and_is_current():
    w = _bare_wizard()
    w.restore_model_auto(json.loads(json.dumps(MOSS_MEMBER)))
    assert (w.model_auto_family, w.model_auto_applied, w.model_auto_prev) == \
        ("moss_image", MOSS_MEMBER["applied"], MOSS_MEMBER["prev"])
    assert not w.model_auto_stale() and w.model_auto_state() == MOSS_MEMBER


@pytest.mark.parametrize("member", [
    None,  # a file of 4.75.1 or older, or one saved while the Wizard was not set up or stale
    {**MOSS_MEMBER, "family": "ideogram4", "applied": {"network_type": "lokr"}, "prev": {}},  # another family
    {**MOSS_MEMBER, "family": "no_such_family"},
    {**MOSS_MEMBER, "applied": {"optimizer": "adamw"}, "prev": {}},  # a key the family does not apply
    {**MOSS_MEMBER, "prev": {"timestep_shift": 1.0}},  # displaced but never applied
    {**MOSS_MEMBER, "applied": ["weight_decay"]},
    {**MOSS_MEMBER, "applied": {"weight_decay": [1e-4]}},
    {"family": "moss_image"}, "moss_image", [1, 2]])
def test_a_saved_member_that_does_not_fit_notes_the_forms_family_with_nothing_applied(member):
    """Set up: the family noted at restore time, nothing applied, current (not the stale mark: the page's saved state
    must not change at the first refresh)."""
    w = _bare_wizard()
    w.model_auto_family, w.model_auto_applied = "ideogram4", {"network_type": "lokr"}  # (what was there is no evidence)
    w.model_auto_prev = {"network_type": "lora"}
    w.restore_model_auto(member)
    assert (w.model_auto_family, w.model_auto_applied, w.model_auto_prev) == ("moss_image", {}, {})
    assert not w.model_auto_stale()
    assert w.model_auto_state() == {"family": "moss_image", "applied": {}, "prev": {}}


@pytest.mark.parametrize("member", [None, MOSS_MEMBER])
def test_a_wizard_not_set_up_gets_a_fresh_wizards_bookkeeping(member):
    """Not set up (a page that never used it, the Train tab's Reset): empty and current, whatever was there or saved;
    so experiment_off answers as on a fresh page (a style goal's timestep setting: logsnr)."""
    w = _bare_wizard(set_up=False)
    w.model_auto_family, w.model_auto_applied = "moss_image", {"timestep_sampling": "reference"}
    w.model_auto_prev, w.model_auto_loads = {"timestep_sampling": "logit_normal"}, -1
    w.restore_model_auto(member)
    assert (w.model_auto_family, w.model_auto_applied, w.model_auto_prev) == ("", {}, {})
    assert not w.model_auto_stale() and w.model_auto_state() is None
    w.goal = "style"
    ts = next(ex for ex in webui.EXPERIMENTS if ex["key"] == "timestep_sampling")
    assert w.experiment_off(ts) == "logsnr"


def test_a_form_that_gives_no_config_gets_the_stale_mark():
    w = _bare_wizard()

    def broken():
        raise ValueError("a field mid-edit")

    w.f.to_config = broken
    w.restore_model_auto(MOSS_MEMBER)
    assert w.model_auto_loads == -1 and w.model_auto_stale() and w.model_auto_state() is None


def test_refresh_and_the_restore_read_the_family_from_one_method():
    """A1: Wizard.family_of is the one expression; refresh and restore_model_auto call it (no second copy)."""
    import inspect

    assert webui.Wizard.family_of(TrainConfig(model_arch="ideogram4")) == "ideogram4"
    for name in ("refresh", "restore_model_auto"):
        src = inspect.getsource(getattr(webui.Wizard, name))
        assert "self.family_of(" in src and "arch_name()" not in src, name


def test_the_member_is_null_while_the_wizard_is_stale():
    w = _bare_wizard()
    w.restore_model_auto(MOSS_MEMBER)
    w.model_auto_loads = -1
    assert w.model_auto_state() is None
