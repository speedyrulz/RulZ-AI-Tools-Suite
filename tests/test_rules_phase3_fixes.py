"""The five classic-page bugs phase 3 fixed in the shared Model rules (rulztrainer/app/rules.py), on the headless form
and the settings draft. The real page's proof is the golden (tests/golden/model_rules.json: the fresh page, and the
scenarios reload_flags, explicit_arch_reload, finetune_load; a control that lists a choice twice is a recorder
failure); these tests add what it cannot show (another widget order, a saved state from before the fix)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import webui  # noqa: E402
from rulztrainer.app import draft, rules  # noqa: E402
from rulztrainer.config import ARCH_FULL_SAMPLE, ARCH_SAMPLE_DEFAULTS, TrainConfig  # noqa: E402

# the settings the default model (MOSS-Image) restricts
DEFAULT_LIMITED = {"guidance_lora_mode", "probe_frames", "sample_frames", "sdxl_prediction", "sdxl_zero_terminal_snr",
                   "still_lora_blocks", "still_lora_targets", "train_frames", "train_video_mode", "zimage_variant",
                   "mgit_first_step_chance", "mgit_feature_weight", "mgit_feature_cutoff", "mgit_temperature",
                   "mgit_temperature_end", "ffn_chunk_rows", "audio_preservation_weight", "audio_preservation_every"}
FLAGS = ("hf_source_by_family", "turbo_none_by_family", "explicit_arch")


def controls(f) -> dict:
    """Every control's value, greyed-out state and choices."""
    out = {}
    for key, c in {**f.w, **f.extras}.items():
        options = getattr(c, "options", None)
        out[key] = (json.dumps(c.value, sort_keys=True, default=str), getattr(c, "enabled", True),
                    json.dumps(list(options.items()) if isinstance(options, dict) else options, default=str))
    return out


def saved_state(f, drop=()) -> dict:
    """What the page's persist() writes (through JSON), less the keys in `drop` (a state saved before they were)."""
    state = json.loads(json.dumps({"form": f.snapshot(), "base": f.base_state(), **f.rules.page_state()}, indent=1,
                                  default=str))
    return {k: v for k, v in state.items() if k not in drop}


def reloaded(state: dict):
    """A new headless form given a saved state, as the page's restore_page does."""
    g = webui.headless_form()
    g.restore_base(state.get("base"))
    g.restore(state.get("form") or {}, explicit_arch=state.get("explicit_arch"))
    g.rules.restore_page_state(state)
    return g


# ---------------------------------------------------------------- bug 1: the default model's own limits
def test_a_fresh_form_is_a_restored_one(monkeypatch):
    f = webui.headless_form()
    assert f.family_limited == DEFAULT_LIMITED
    assert not any(f.w[k].enabled for k in DEFAULT_LIMITED)
    g = reloaded(saved_state(f))
    assert controls(g) == controls(f) and g.family_limited == f.family_limited
    # on the default model applying its limits changes no value and nothing in to_config()
    monkeypatch.setattr(webui.Form, "apply_family_support", lambda self, *a, **k: [])
    bare = webui.headless_form()
    monkeypatch.undo()
    assert f.snapshot() == bare.snapshot()
    assert f.to_config().to_dict() == bare.to_config().to_dict()
    assert f.apply_family_support(f.target_family) == []


def test_a_fresh_draft_shows_the_default_models_notes(tmp_path):
    d = draft.Draft(webui.headless_form, tmp_path / ".webui_draft.json")
    fields = d.get()["fields"]
    for key in DEFAULT_LIMITED:
        assert fields[key]["enabled"] is False and fields[key]["note"].startswith("Not available for MOSS-Image"), key
    status, body = d.patch({"id": d.id, "rev": 0, "set": {"seed": 7}})
    assert status == 200
    again = draft.Draft(webui.headless_form, tmp_path / ".webui_draft.json").get()["fields"]
    assert {k: v for k, v in again.items() if k != "seed"} == {k: v for k, v in body["fields"].items() if k != "seed"}


# ---------------------------------------------------------------- bug 2: a reload keeps what the model set
def test_a_reload_keeps_the_source_an_hf_only_family_moved():
    f = webui.headless_form()
    assert f.w["model_source"].value == rules.FILE_SOURCE
    f.w["model_preset"].value = "LTX-2.5"
    assert f.w["model_source"].value == rules.HF_SOURCE and f.hf_source_by_family
    for state, back in ((saved_state(f), rules.FILE_SOURCE), (saved_state(f, drop=FLAGS), rules.HF_SOURCE)):
        g = reloaded(state)  # (a state saved before the fix: as before, the source stays on Hugging Face)
        g.w["model_preset"].value = "MOSS-Image-Base"
        assert g.w["model_source"].value == back


def test_a_reload_keeps_the_turbo_mode_a_family_moved():
    f = webui.headless_form()
    f.w["model_preset"].value = "Ideogram-4"
    assert f.w["turbo_mode"].value == "none" and f.turbo_none_by_family
    for state, back in ((saved_state(f), "auto"), (saved_state(f, drop=FLAGS), "none")):
        g = reloaded(state)
        assert g.rules.turbo_last == g.w["turbo_mode"].value == "none"
        g.w["model_preset"].value = "Krea-2-Raw"
        assert g.w["turbo_mode"].value == back


def test_a_reload_keeps_a_loaded_model_arch():
    f = webui.headless_form()
    f.from_config(TrainConfig(model_path="me/my-finetune", model_arch="krea2"))
    f.w["model_file_quant"].value = "fp8_scaled"  # (Krea 2 has it; the default model does not)
    assert f.effective_family() == "krea2"
    g = reloaded(saved_state(f))
    assert g.rules.explicit_arch == ("krea2", rules.CUSTOM, "me/my-finetune")
    assert g.target_family == "krea2" and g.family_limited == f.family_limited
    assert controls(g) == controls(f)
    old = reloaded(saved_state(f, drop=FLAGS))  # (before the fix: the family the path names, the default one)
    assert old.target_family == "moss_image" and old.w["model_file_quant"].value != "fp8_scaled"


VIDEO_LOAD = dict(model_path="me/my-finetune", model_arch="wan22_5b", train_frames=17, sample_frames=17,
                  probe_frames=9)
FRAMES = ("train_frames", "sample_frames", "probe_frames")


def test_a_reload_keeps_the_values_a_loaded_model_arch_takes():
    """The family the path names (the default one) refuses the frame settings; restore() works under the loaded
    model_arch's family, so a reload (and a second one) keeps them, with its limits and download formats."""
    f = webui.headless_form()
    f.from_config(TrainConfig(**VIDEO_LOAD))
    assert [f.w[k].value for k in FRAMES] == [17, 17, 9]
    g = reloaded(saved_state(f))
    h = reloaded(saved_state(g))
    for form in (g, h):
        assert controls(form) == controls(f) and form.family_limited == f.family_limited
        assert form.target_family == "wan22_5b" and form.to_config().to_dict() == f.to_config().to_dict()
    old = reloaded(saved_state(f, drop=FLAGS))  # a state saved before the key: restored as before
    assert [old.w[k].value for k in FRAMES] == [1, 1, 1] and old.target_family == "moss_image"


@pytest.mark.parametrize("with_key", [True, False])
def test_a_draft_restart_keeps_the_values_a_loaded_model_arch_takes(tmp_path, with_key):
    """(The draft has no Load yet: its file is written as it would hold such a config.)"""
    f = webui.headless_form()
    f.from_config(TrainConfig(**VIDEO_LOAD))
    state = draft.json_safe({"form": f.snapshot(), "preset_snapshot": None, "prodigyplus_held": {},
                             **{k: f.rules.page_state()[k] for k in draft.FAMILY_FLAGS}})
    if not with_key:
        del state["explicit_arch"]
    path = tmp_path / ".webui_draft.json"
    path.write_text(json.dumps({"version": 1, "rev": 4, **state}), encoding="utf-8")
    body = draft.Draft(webui.headless_form, path).get()
    assert body["rev"] == 4
    assert [body["values"][k] for k in FRAMES] == ([17, 17, 9] if with_key else [1, 1, 1])
    assert all(body["fields"][k]["enabled"] for k in FRAMES) == with_key


@pytest.mark.parametrize("bad", ["krea2", ["krea2", "x"], ["no_such_family", rules.CUSTOM, "me/my-finetune"],
                                 [1, 2, 3]])
def test_a_saved_model_arch_that_is_not_well_formed_is_dropped(bad):
    f = webui.headless_form()
    f.from_config(TrainConfig(model_path="me/my-finetune", model_arch="krea2"))
    g = reloaded({**saved_state(f), "explicit_arch": bad})
    assert g.rules.explicit_arch is None and g.target_family == "moss_image"


def test_a_saved_model_arch_for_other_model_fields_is_kept_not_in_force():
    f = webui.headless_form()
    f.from_config(TrainConfig(model_path="me/my-finetune", model_arch="krea2"))
    g = reloaded({**saved_state(f), "explicit_arch": ["krea2", rules.CUSTOM, "someone/else"]})
    assert g.rules.explicit_arch == ("krea2", rules.CUSTOM, "someone/else")
    assert g.target_family == "moss_image" and g.effective_family() == "moss_image"
    g.w["model_path"].value = "someone/else"  # its model fields: in force
    assert g.effective_family() == "krea2"


def test_a_loaded_model_arch_is_the_same_after_away_reload_back():
    """Load, pick another model, (reload,) pick the loaded one back: the same form with the reload as without."""
    def away():
        f = webui.headless_form()
        f.from_config(TrainConfig(model_path="me/my-finetune", model_arch="krea2"))
        f.w["model_preset"].value = "MOSS-Image-Base"
        return f
    f, g = away(), reloaded(saved_state(away()))
    assert g.rules.explicit_arch == f.rules.explicit_arch == ("krea2", rules.CUSTOM, "me/my-finetune")
    for form in (f, g):
        form.w["model_preset"].value = rules.CUSTOM
        assert form.effective_family() == "krea2" and form.target_family == "krea2"
    assert controls(g) == controls(f) and g.family_limited == f.family_limited


def test_restore_onto_a_form_that_holds_a_model_arch():
    f = webui.headless_form()
    f.from_config(TrainConfig(**VIDEO_LOAD))
    before = f.snapshot()
    f.w["seed"].value = 7
    f.restore(before)  # not given (a roll-back): the form keeps its own, and restores under its family
    assert f.rules.explicit_arch == ("wan22_5b", rules.CUSTOM, "me/my-finetune")
    assert f.target_family == "wan22_5b" and [f.w[k].value for k in FRAMES] == [17, 17, 9]
    assert all(f.w[k].enabled for k in FRAMES)
    f.restore(before, explicit_arch=None)  # given None (a saved state without one): cleared
    assert f.rules.explicit_arch is None and f.target_family == "moss_image"
    assert not any(f.w[k].enabled for k in FRAMES)


@pytest.mark.parametrize("preset", ["Ideogram-4", "LTX-2.5"])
def test_reset_clears_the_flags(preset):
    """The page's Reset restores its pristine state, which carries the flags as a fresh page has them: from flags that
    are set (a load's model_arch, and the turbo mode or the source the picked model moved)."""
    pristine = saved_state(webui.headless_form())
    f = webui.headless_form()
    f.from_config(TrainConfig(model_path="me/my-finetune", model_arch="krea2"))
    f.w["model_preset"].value = preset
    assert f.explicit_arch is not None
    assert (f.turbo_none_by_family if preset == "Ideogram-4" else f.hf_source_by_family)
    f.restore_base(pristine["base"])
    f.restore(pristine["form"], explicit_arch=pristine["explicit_arch"])
    f.rules.restore_page_state(pristine)
    assert (f.hf_source_by_family, f.turbo_none_by_family, f.explicit_arch) == (False, False, None)
    assert f.rules.turbo_last == f.w["turbo_mode"].value == "auto"


def test_the_draft_file_keeps_the_flags(tmp_path):
    path = tmp_path / ".webui_draft.json"
    d = draft.Draft(webui.headless_form, path)
    status, body = d.patch({"id": d.id, "rev": 0, "set": {"model_preset": "LTX-2.5"}})
    assert status == 200
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["version"] == 2 and saved["engine"]["hf_source_by_family"] is True
    assert "advanced" not in saved["engine"]
    again = draft.Draft(webui.headless_form, path)
    status, body = again.patch({"id": again.id, "rev": body["rev"], "set": {"model_preset": "MOSS-Image-Base"}})
    assert body["values"]["model_source"] == rules.FILE_SOURCE
    # a version 1 draft file from before the fix (4.74.0 to 4.75.0) has none of them: it loads as before
    old = {"version": 1, "rev": saved["rev"], "form": saved["form"],
           **{k: v for k, v in saved["engine"].items() if k in ("preset_snapshot", "prodigyplus_held")}}
    path.write_text(json.dumps(old), encoding="utf-8")
    before = draft.Draft(webui.headless_form, path)
    assert before.rev == saved["rev"]
    status, body = before.patch({"id": before.id, "rev": saved["rev"], "set": {"model_preset": "MOSS-Image-Base"}})
    assert body["values"]["model_source"] == rules.HF_SOURCE


# ---------------------------------------------------------------- bug 3: a load never runs the fine-tune rule
def reordered_spec() -> dict:
    """The control spec with finetune after learning_rate and optimizer (the page sets it before them)."""
    spec = rules.load_spec()
    keys = [c["key"] for c in spec["controls"]]
    assert keys.index("finetune") < keys.index("learning_rate") < keys.index("optimizer")
    entry = next(c for c in spec["controls"] if c["key"] == "finetune")
    controls_ = [c for c in spec["controls"] if c is not entry]
    controls_.insert(keys.index("optimizer"), entry)
    return {**spec, "controls": controls_}


@pytest.mark.parametrize("spec", [None, "reordered"])
def test_a_load_keeps_its_own_learning_rate_and_optimizer(spec):
    f = webui.headless_form(spec=reordered_spec() if spec else None)
    f.from_config(TrainConfig(finetune=True, learning_rate=3e-4, optimizer="adamw"))
    assert (f.w["learning_rate"].value, f.w["optimizer"].value) == (3e-4, "adamw")
    assert not any(text == rules.FINETUNE_NOTICE for text, _ in f.notices)
    g = webui.headless_form(spec=reordered_spec() if spec else None)  # a reload (restore) likewise
    g.restore(f.snapshot())
    assert (g.w["finetune"].value, g.w["learning_rate"].value, g.w["optimizer"].value) == (True, 3e-4, "adamw")
    assert g.notices == []
    g.w["finetune"].value = False  # a person's change still runs it
    g.w["finetune"].value = True
    assert (g.w["learning_rate"].value, g.w["optimizer"].value) == (1e-5, "adafactor")
    assert [text for text, _ in g.notices] == [rules.FINETUNE_NOTICE]


# ---------------------------------------------------------------- bug 4: names in the notices
def test_reset_notices_name_the_settings_labels_in_the_pages_order():
    assert rules.setting_label("train_frames") == "Frames per training clip"
    # (stage 2c: every setting has a label, model_source and race_configs among the 28 that had none)
    assert rules.setting_label("model_source") == "Model source"
    assert rules.setting_label("race_configs") == "Race configurations"
    assert rules.setting_label("not_a_setting") == "not_a_setting"  # (a name the list does not hold: kept)
    f = webui.headless_form()
    f.from_config(TrainConfig(model_path="stabilityai/stable-diffusion-xl-base-1.0", optimizer="keel5",
                              keel_face_gain=0.5, finetune=True))
    assert [text for text, _ in f.notices] == [
        "Fine-tune the whole model, then extract a LoRA; Face gain reset: not available for SDXL"]


@pytest.mark.parametrize("mode", ["auto", "none", "file"])
@pytest.mark.parametrize("preset", ["Krea-2-Raw", "FLUX-3-Klein", "Ideogram-4", "MOSS-Image-Base"])
def test_turbo_last_is_the_restored_turbo_mode(preset, mode):
    """Not saved: restore() leaves it equal to the restored turbo mode, for each mode and from any start (no model's
    rules cut a turbo mode from the list: Ideogram-4 moves it to none, as a value); a file that still holds another
    one cannot change that."""
    f = webui.headless_form()
    f.w["model_preset"].value = preset
    state = saved_state(f)
    state["form"]["turbo_mode"] = mode
    assert "turbo_last" not in state
    for start in ("auto", "none", "file"):
        g = webui.headless_form()
        g.w["turbo_mode"].value = start
        g.restore(state["form"])
        g.rules.restore_page_state({**state, "turbo_last": "file" if mode != "file" else "none"})
        assert g.rules.turbo_last == g.w["turbo_mode"].value


# ---------------------------------------------------------------- a model_arch this version does not know
UNKNOWN_LOAD = dict(model_arch="bogus", model_path="me/my-finetune", lora_targets=["q"])


def test_an_unknown_loaded_model_arch_is_never_in_force(monkeypatch):
    """A config may name a model_arch this version lacks: from_config keeps the tuple, but it is never in force, so
    the rules work under the family the path names (as before phase 3) and no handler raises."""
    errors = []
    monkeypatch.setattr(rules, "ERROR_SINKS", [errors.append])
    path_family = rules.preset_arch(rules.CUSTOM, "me/my-finetune")
    f = webui.headless_form()
    f.from_config(TrainConfig(**UNKNOWN_LOAD))
    assert f.explicit_arch == ("bogus", rules.CUSTOM, "me/my-finetune")
    assert f.effective_family() == path_family
    assert rules.explicit_arch_in_force(f.explicit_arch, rules.CUSTOM, "me/my-finetune") is None
    f.w["turbo_mode"].value = "none"
    f.w["optimizer"].value = "adafactor"
    assert errors == []
    assert f.effective_family() == path_family


def test_turbo_none_after_an_unknown_model_arch_follows_the_paths_family(monkeypatch):
    errors = []
    monkeypatch.setattr(rules, "ERROR_SINKS", [errors.append])
    path_family = rules.preset_arch(rules.CUSTOM, "me/my-finetune")
    turbo, full = ARCH_SAMPLE_DEFAULTS[path_family], ARCH_FULL_SAMPLE[path_family]
    f = webui.headless_form()
    f.from_config(TrainConfig(**UNKNOWN_LOAD, sample_steps=turbo[0], sample_cfg=turbo[1]))
    f.w["turbo_mode"].value = "none"
    assert errors == []
    assert (f.w["sample_steps"].value, f.w["sample_cfg"].value) == full


# ---------------------------------------------------------------- the rules that change values follow a model_arch
def test_an_optimizer_change_keeps_a_loaded_video_familys_frames():
    f = webui.headless_form()
    f.from_config(TrainConfig(**VIDEO_LOAD))
    f.notices.clear()
    f.w["optimizer"].value = "adamw8bit"
    assert [f.w[k].value for k in FRAMES] == [17, 17, 9] and all(f.w[k].enabled for k in FRAMES)
    assert f.notices == []


def test_turbo_none_follows_a_loaded_model_archs_sample_defaults():
    """Krea 2's turbo defaults (8 steps, CFG 1) go to its full-quality ones (28, 5.5); the default model's (12, 1)
    to its own (25, 3.5). A loaded krea2 on a custom path follows Krea 2's: from the loaded 12 / 1 nothing moves."""
    for path, arch in (("me/my-finetune", "krea2"), ("", "")):
        f = webui.headless_form()
        if arch:
            f.from_config(TrainConfig(model_path=path, model_arch=arch, sample_steps=8, sample_cfg=1.0))
        else:
            f.w["preview_recipe"].value = ""  # (the classic recipe's turbo values, as the loads here)
            f.w["model_preset"].value = "Krea-2-Raw"
        assert (f.w["sample_steps"].value, f.w["sample_cfg"].value) == (8, 1.0)
        f.w["turbo_mode"].value = "none"
        assert (f.w["sample_steps"].value, f.w["sample_cfg"].value) == (28, 5.5)
    f = webui.headless_form()
    f.from_config(TrainConfig(model_path="me/my-finetune", model_arch="krea2"))
    f.w["turbo_mode"].value = "none"
    assert (f.w["sample_steps"].value, f.w["sample_cfg"].value) == (12, 1.0)


def test_the_training_data_menu_follows_a_loaded_video_model_arch():
    f = webui.headless_form()
    f.from_config(TrainConfig(model_path="me/my-finetune", model_arch="wan22_5b", train_frames=17))
    f.notices.clear()
    f.extras["video_data_preset"].value = "photos"
    assert f.w["train_frames"].value == 1 and [t for t, _ in f.notices][0].startswith("Photos only")


def test_the_hf_only_notice_names_the_model():
    f = webui.headless_form()
    f.from_config(TrainConfig(model_path="Lightricks/LTX-2.5-Diffusers", model_source="files"))
    assert ("LTX-2.5 reads Hugging Face only: the model source was moved from single files to Hugging Face",
            {"type": "warning"}) in f.notices


# ---------------------------------------------------------------- the hook on the loaded model type
def test_every_assignment_of_the_loaded_model_type_runs_the_hook():
    """The classic page's model show/hide source follows explicit_arch through this hook (build_page's
    follow_model_state): it runs on every assignment, with the new value in place; a headless form registers none."""
    f = webui.headless_form()
    assert f.rules.explicit_arch_hook is None
    seen = []
    f.rules.explicit_arch_hook = lambda: seen.append((f.explicit_arch, f.effective_family()))
    f.from_config(TrainConfig(**VIDEO_LOAD))
    assert seen == [(("wan22_5b", rules.CUSTOM, "me/my-finetune"), "wan22_5b")]
    f.restore(f.snapshot())  # a roll-back to a snapshot keeps the form's own type: no assignment
    assert len(seen) == 1
    f.restore(f.snapshot(), explicit_arch=None)  # a restore that names the saved type (here: none)
    assert len(seen) == 2 and seen[-1][0] is None
    f.rules.explicit_arch = ("wan22_5b", rules.CUSTOM, "me/my-finetune")  # an equal value runs it too: the page's
    f.rules.explicit_arch = ("wan22_5b", rules.CUSTOM, "me/my-finetune")  # source decides what is a change
    assert len(seen) == 4 and seen[-1][1] == "wan22_5b"


def test_a_failing_hook_does_not_stop_a_load(monkeypatch):
    """The hook runs the page's show and hide functions. One that raises is reported like a change handler's error
    (rules._report) and the assignment's caller carries on: from_config's last steps (the family's limits applied
    again, the Identity switch) are not skipped, so the form ends as it does without a hook."""
    errors = []
    monkeypatch.setattr(rules, "ERROR_SINKS", [errors.append])

    def broken():
        raise RuntimeError("a show or hide function failed")

    f = webui.headless_form()
    f.rules.explicit_arch_hook = broken
    f.from_config(TrainConfig(**VIDEO_LOAD))
    assert [str(e) for e in errors] == ["a show or hide function failed"]
    assert f.explicit_arch == ("wan22_5b", rules.CUSTOM, "me/my-finetune")
    assert not f.rules.family_released
    g = webui.headless_form()
    g.from_config(TrainConfig(**VIDEO_LOAD))
    assert controls(f) == controls(g) and f.family_limited == g.family_limited
    assert f.rules.target_family == g.rules.target_family
    f.restore(f.snapshot(), explicit_arch=None)  # the same for a restore: the type is set and the values are put back
    assert f.explicit_arch is None and len(errors) == 2
