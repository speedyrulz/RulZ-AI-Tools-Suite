"""The setup Wizard and a load on the real classic page (stage 2b B2, decision D1): a load, the Identity preset's own
load and a roll-back never let the Wizard put its family values (MODEL_WIZARD_AUTO) over the values coming in; the
Wizard's own set-up, Reset and a goal change still apply them. tests/golden/wizard_loads.py runs the page (NiceGUI's
user simulation) in a process of its own; its docstring lists the scenarios."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
IDEOGRAM_PATH = "ideogram-ai/ideogram-4-fp8"
SCRIPT = ROOT / "tests" / "golden" / "wizard_loads.py"
# what the loads bring: each differs from Ideogram 4's Wizard values
LOADED = {"network_type": "lora", "optimizer": "adamw", "learning_rate": 2e-4, "timestep_sampling": "reference",
          "turbo_mode": "auto", "lokr_factor": 8}
# Ideogram 4's MODEL_WIZARD_AUTO values (the Wizard's own, for a character)
IDEOGRAM_AUTO = {"network_type": "lokr", "lokr_factor": 4, "optimizer": "automagic3", "learning_rate": 1e-5,
                 "timestep_sampling": "logit_normal", "turbo_mode": "none"}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("wizard_loads") / "out.json"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"}
    done = subprocess.run([sys.executable, str(SCRIPT), str(out)], cwd=str(ROOT), env=env, timeout=600,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["failures"] == [] and data["background"] == [], (data["failures"], data["background"])
    return data


def steps(run, name) -> dict:
    return {s["step"]: s for s in run["scenarios"][name]}


def loaded(step) -> dict:
    return {k: step["values"][k] for k in LOADED}


def test_the_recommendation_rows_are_current_after_every_step(run):
    """refresh's rows follow the form after a load's end too (its stale path once returned before them); every form
    gives a config (until B4 the failed Load left lora_rank "abc" behind), but where a scenario takes it away on purpose
    (undo_open_no_config, until the field is put right)."""
    on_purpose = {("undo_open_no_config", "no config"), ("undo_open_no_config", "Undo"),
                  ("keeper_no_config_same", "no config"), ("keeper_no_config_same", "Undo"),
                  ("keeper_no_config_other", "no config"), ("keeper_no_config_other", "Undo")}
    present = {(name, s["step"]) for name, scenario in run["scenarios"].items() for s in scenario}
    assert on_purpose <= present, on_purpose - present
    checked = 0
    for name, scenario in run["scenarios"].items():
        for s in scenario:
            if "values" in s and (name, s["step"]) not in on_purpose:
                assert "cfg_error" not in s, (name, s["step"], s["cfg_error"])
                assert s["rows_checked"] > 0 and s["stale_rows"] == [], (name, s["step"], s["stale_rows"])
                assert not s["in_load"], (name, s["step"])
                checked += 1
    assert checked >= STEPS_WITH_ROWS, checked


STEPS_WITH_ROWS = 139  # (the steps the rows test checks, as measured on stage 2b B4's scenarios)


@pytest.mark.parametrize("name", ["custom_identity", "custom_plain"])
def test_a_custom_path_loaded_with_ideogram4_keeps_its_values(run, name):
    """A Custom path that names no family, loaded with model type ideogram4 (with the Identity preset on and off), the
    Wizard set up on MOSS-Image: the loaded values stay, nothing is applied, the Wizard's family is the type's."""
    s = steps(run, name)["load"]
    assert loaded(s) == LOADED, s["values"]
    assert (s["family"], s["model_auto_family"], s["model_auto_applied"], s["stale"]) == \
        ("ideogram4", "ideogram4", {}, False), s
    assert s["model_arch"] == "ideogram4"


def test_the_identity_preset_on_and_off_keeps_the_type_and_applies_nothing(run):
    s = steps(run, "custom_plain")
    on, off = s["preset_toggle=True"], s["preset_toggle=False"]
    assert on["model_arch"] == off["model_arch"] == "ideogram4"
    assert on["model_auto_applied"] == off["model_auto_applied"] == {}
    assert loaded(off) == LOADED, off["values"]  # (on: the identity recipe's own values; off: the loaded ones back)


def test_a_reload_after_the_load_keeps_the_loaded_values(run):
    """D5 (B3): the page's saved state carries the Wizard's bookkeeping ("wizard_model_auto", null after a load made it
    stale), so a reload after a load applies nothing: the loaded values and the type stay (until B3 the first refresh
    after the reload put Ideogram 4's six values over them)."""
    s = steps(run, "custom_identity")["reload"]
    assert loaded(s) == LOADED, s["values"]
    assert (s["model_auto_family"], s["model_auto_applied"], s["applies"]) == ("ideogram4", {}, 0), s
    assert s["model_arch"] == "ideogram4"


def test_an_ideogram4_preset_config_loaded_onto_a_moss_page_keeps_its_values(run):
    s = steps(run, "preset_on_moss")["load"]
    assert loaded(s) == LOADED, s["values"]
    assert (s["family"], s["model_auto_applied"], s["model_arch"]) == ("ideogram4", {}, "auto"), s


def test_the_wizards_own_set_up_reset_and_goal_change_still_apply_the_family_values(run):
    s = steps(run, "own_setup")
    for step in ("the Wizard set up", "Reset (the Wizard's)"):
        assert s[step]["model_auto_applied"] == IDEOGRAM_AUTO, s[step]
        # (the learning rate box too since B4: until then it held 1e-4)
        assert {k: s[step]["values"][k] for k in IDEOGRAM_AUTO} == IDEOGRAM_AUTO, s[step]["values"]
    goal = s["the goal changed to a style"]
    assert goal["model_auto_applied"] and all(goal["values"][k] == v for k, v in goal["model_auto_applied"].items())
    assert goal["model_auto_applied"]["optimizer"] != LOADED["optimizer"]


def test_undo_after_open_in_train_across_families_applies_nothing(run):
    """Open in Train's load (Form.load_with_undo) of an Ideogram 4 config, then its Undo: the values from before,
    nothing applied, and the Wizard's record from before (repair 4). The page's saved state: see the pinned items the
    roll-back has never covered."""
    s = steps(run, "undo_open")
    assert s["opened"]["model_auto_applied"] == {} and loaded(s["opened"]) == LOADED
    undo = s["Undo"]
    assert undo["restored_values"] and undo["model_auto_applied"] == APPLIED_AFTER_A_ROLLED_BACK_UPLOAD
    assert undo["applies"] == s["the Wizard set up"]["applies"]
    assert (undo["family"], undo["model_arch"]) == ("moss_image", "auto")
    assert sorted(undo["page_state_diff"]) == sorted(UNDO_PAGE_DIFF), undo["page_state_diff"]


def test_undo_on_a_form_that_gives_no_config_puts_back_the_wizards_record(run):
    """Repair 4 with option (a): the set-up, a text field the form cannot give a config with, Open in Train's load and
    its Undo. restore_model_auto cannot check the record against the form's family (to_config raises), but the model
    choice, path, single file and type are the ones from before, so the record from before is current again (until
    repair 4: the stale mark, the record dropped). With the field put right, a refresh applies nothing and the page's
    saved state is the set-up's again (but UNDO_PAGE_DIFF's pinned items)."""
    s = steps(run, "undo_open_no_config")
    assert s["no config"]["to_config_raises"] is True
    undo, right = s["Undo"], s["the field put right"]
    assert undo["restored_values"] and undo["member_before"] == {"family": "moss_image", "applied": MOSS_AUTO,
                                                                 "prev": s["the Wizard set up"]["model_auto_prev"]}
    assert undo["member_now"] == undo["member_before"] and not undo["stale"] and "cfg_error" in undo
    assert right["model_auto_applied"] == MOSS_AUTO and not right["stale"] and right["extras_on"] == []
    assert right["applies"] == s["the Wizard set up"]["applies"] and right["values"] == s["the Wizard set up"]["values"]
    # (the pinned items, and here also last_save_path, as measured: one of the page items an Undo has never put back,
    # 4.75.1 included, accepted with them)
    assert sorted(right["page_state_diff"]) == sorted(UNDO_PAGE_DIFF + ["last_save_path"]), right["page_state_diff"]


@pytest.mark.parametrize(("name", "between", "record"), [
    ("delayed_undo_setup", "the Wizard set up", {"family": "moss_image", "applied": {}, "prev": {}}),
    ("delayed_undo_train_reset", "Reset (the Train tab's, confirmed)", {"family": "", "applied": {}, "prev": {}}),
    ("delayed_undo_wizard_reset", "Reset (the Wizard's)", None)])
def test_a_delayed_undo_ends_as_restore_model_auto_decides_now(run, name, between, record):
    """B4 fix 2, the matrix's delayed Undo on the real page (Open in Train's load_with_undo, something in between, then
    its Undo): the form equals the snapshot; the record is what restore_model_auto decides for the Wizard as it is now
    (a Wizard set up in between: the family noted, nothing applied, the open had no record to keep; the Train tab's
    Reset: not set up, a fresh record; the Wizard's Reset: the record from before, MOSS-Image's four); no filled record
    on a Wizard not set up, no empty family on one set up, not stale; a refresh after the Undo changes nothing and
    persist writes nothing more."""
    s = steps(run, name)
    assert between in s
    undo, after = s["Undo"], s["one refresh"]
    assert undo["form_diff"] == [], undo["form_diff"]
    assert undo["record"] == undo["decided_now"] and not undo["stale"], (undo["record"], undo["decided_now"])
    if record is None:  # (the Wizard's Reset keeps it set up on MOSS-Image: the record from before fits it)
        assert undo["record"] == undo["member_before"] and undo["record"]["applied"] == MOSS_AUTO
    else:
        assert undo["record"] == record
    if not undo["set_up"]:
        assert undo["record"]["applied"] == {}
    else:
        assert undo["record"]["family"]
    assert after["values"] == undo["values"] and after["applies"] == undo["applies"]
    assert (after["model_auto_applied"], after["model_auto_prev"]) == \
        (undo["model_auto_applied"], undo["model_auto_prev"])
    assert after["writes_after_undo"] == 0


@pytest.mark.parametrize(("name", "taken"), [("keeper_no_config_same", True), ("keeper_no_config_other", False)])
def test_the_wizards_keeper_takes_its_record_only_for_the_model_it_was_taken_with(run, name, taken):
    """B4 fix 3: put_back_model_auto on a form that gives no config: the kept record (MOSS-Image's four) is current
    again when the model choice, path, single file and type are the kept ones; with Ideogram 4 picked since it was
    taken it is not taken, the stale mark stays (and the next refresh that has a config notes the family, applying
    nothing)."""
    s = steps(run, name)
    undo, right = s["Undo"], s["the field put right"]
    assert "cfg_error" in undo and undo["kept"]["applied"] == MOSS_AUTO
    if taken:
        assert not undo["stale"] and undo["member_now"] == undo["kept"]
        assert right["model_auto_applied"] == MOSS_AUTO and right["applies"] == undo["applies"]
    else:
        assert "model picked" in s and undo["stale"] and undo["member_now"] is None
        assert undo["model_auto_applied"] != MOSS_AUTO
        assert (right["model_auto_family"], right["model_auto_applied"]) == ("ideogram4", {})
        assert right["applies"] == undo["applies"]


def test_a_failed_upload_rolled_back_applies_nothing(run):
    s = steps(run, "failed_upload")
    assert s["restored"]["restored_values"]
    after = s["a failed upload, rolled back"]
    assert after["model_auto_applied"] == {} and (after["family"], after["model_arch"]) == ("moss_image", "auto")


# MOSS-Image's MODEL_WIZARD_AUTO values (for a character)
MOSS_AUTO = {"timestep_sampling": "reference", "timestep_shift": 1.0, "weight_decay": 1e-4, "sample_skip_layer": -1}


def test_a_model_picked_after_the_set_up_gets_the_wizard_values_after_the_model_rules(run):
    """The model source's listener never applies a value: it runs before the Train tab's model rules
    (follow_family_targets), so Ideogram 4 picked after the set-up still gets its preview steps and CFG for no turbo
    LoRA (20 / 7.0), and the Wizard's own model handler applies the family values after them (as before B2)."""
    s = steps(run, "setup_then_pick")
    ideo, moss = s["model_preset=Ideogram-4"], s["model_preset=MOSS-Image-Base"]
    assert ideo["preview"] == {"turbo_mode": "none", "sample_steps": 20, "sample_cfg": 7.0}, ideo
    assert ideo["turbo_none_by_family"] is True and ideo["model_auto_applied"] == IDEOGRAM_AUTO
    assert moss["preview"] == {"turbo_mode": "auto", "sample_steps": 12, "sample_cfg": 1.0}, moss
    assert moss["model_auto_applied"] == MOSS_AUTO


def test_known_older_fault_a_typed_model_path_after_the_set_up_keeps_the_previous_preview_values(run):
    """KNOWN OLDER FAULT, waiting for the owner (the same before B2; not fixed here): with the Wizard set up, the
    Ideogram 4 path typed on Custom leaves the preview at MOSS-Image's turbo values (12 steps, CFG 1.0) and the engine's
    turbo_none_by_family False, because the Wizard's bound path input refreshes (and applies the family values) before
    the form widget's own handlers run. This pins what happens now."""
    s = steps(run, "setup_then_typed_path")["model_path=ideogram-ai/ideogram-4-fp8"]
    assert s["preview"] == {"turbo_mode": "none", "sample_steps": 12, "sample_cfg": 1.0}, s
    assert s["turbo_none_by_family"] is False and s["model_auto_applied"] == IDEOGRAM_AUTO


def test_a_load_before_the_set_up_with_the_identity_preset_keeps_its_values(run):
    s = steps(run, "load_then_setup_identity")["the Wizard set up"]
    assert loaded(s) == LOADED, s["values"]
    assert s["model_auto_applied"] == {} and s["applies"] == 0 and s["family"] == "ideogram4"


def test_a_load_before_the_set_up_without_the_identity_preset_gets_the_family_values_once(run):
    """The set-up switches the Identity preset on (its own load), then applies the family's values exactly once."""
    s = steps(run, "load_then_setup_plain")
    assert s["load"]["applies"] == 0
    up = s["the Wizard set up"]
    assert up["applies"] == 1 and up["model_auto_applied"] == IDEOGRAM_AUTO
    assert {k: up["values"][k] for k in IDEOGRAM_AUTO} == IDEOGRAM_AUTO  # (the lr box too since B4)


def test_a_typed_load_before_the_set_up_gets_the_types_family_values(run):
    """A Custom path that names no family loaded with model type ideogram4 (Identity preset off), then the set-up: the
    preset's own load keeps the type (B2), so the values applied are Ideogram 4's six (before B2: MOSS-Image's four)."""
    s = steps(run, "typed_load_then_setup")["the Wizard set up"]
    assert (s["family"], s["model_arch"], s["applies"]) == ("ideogram4", "ideogram4", 1), s
    assert s["model_auto_applied"] == IDEOGRAM_AUTO


# ---- stage 2b B3: a reload keeps the Wizard's bookkeeping (D5); the failed upload puts _base back

def end(step) -> dict:
    """What must be equal with and without a reload in the middle: the values, the preview, the bookkeeping."""
    return {k: step[k] for k in ("values", "preview", "family", "model_auto_family", "model_auto_applied",
                                 "model_auto_prev", "stale", "extras_on", "model_arch")}


@pytest.mark.parametrize("name", ["pick", "extra", "typed"])
def test_a_reload_in_the_middle_changes_nothing(run, name):
    """Each sequence run without and with a reload in the middle ends with the same values and bookkeeping, and the
    reload itself applies nothing and keeps what was there before it."""
    plain, reloaded = run["scenarios"][f"{name}_plain"], run["scenarios"][f"{name}_reload"]
    assert end(plain[-1]) == end(reloaded[-1])
    at = [s["step"] for s in reloaded].index("reload")
    before, after = reloaded[at - 1], reloaded[at]
    assert after["applies"] == 0, after
    assert end(after) == end(before)


def test_a_model_picked_after_a_reload_gets_the_family_values_and_gives_back_the_displaced_ones(run):
    s = steps(run, "pick_reload")
    ideo = s["model_preset=Ideogram-4"]
    assert ideo["preview"] == {"turbo_mode": "none", "sample_steps": 20, "sample_cfg": 7.0}, ideo
    assert ideo["model_auto_applied"] == IDEOGRAM_AUTO
    assert (ideo["values"]["weight_decay"], ideo["values"]["sample_skip_layer"]) == (0.01, 22)  # MOSS-Image's given back
    moss = s["model_preset=MOSS-Image-Base"]
    assert moss["model_auto_applied"] == MOSS_AUTO and {k: moss["values"][k] for k in MOSS_AUTO} == MOSS_AUTO


def test_an_extra_switched_off_after_a_reload_gets_the_familys_value(run):
    s = steps(run, "extra_reload")
    assert s["reload"]["extras_on"] == ["timestep_sampling"] and s["reload"]["values"]["timestep_sampling"] == \
        "logit_normal"
    off = s["extras off"]
    assert off["extras_on"] == [] and off["values"]["timestep_sampling"] == MOSS_AUTO["timestep_sampling"]


def test_a_value_typed_after_the_set_up_stays_through_a_reload_and_a_model_pick(run):
    s = steps(run, "typed_reload")
    assert s["reload"]["values"]["weight_decay"] == 0.05
    assert s["reload"]["model_auto_applied"] == MOSS_AUTO and s["reload"]["model_auto_prev"]["weight_decay"] == 0.01
    assert s["model_preset=Ideogram-4"]["values"]["weight_decay"] == 0.05  # (typed: not given back)


def test_a_saved_state_from_4751_applies_nothing_and_notes_the_family(run):
    """A saved file without "wizard_model_auto" (4.75.1 and older) with the Wizard set up: restore_page notes the
    form's family with nothing applied (fix round), so the page's saved state is the same at its build and after the
    first refresh, nothing is applied and the page's values stay. Accepted one-time cost (on the owner's list): with
    nothing recorded as applied, MOSS-Image's timestep setting ("reference", the Wizard's own value) reads as an extra
    switched on, until the next set-up or model pick."""
    assert [s["step"] for s in run["scenarios"]["old_file"]] == ["the Wizard set up", "reload"]
    before, after = run["scenarios"]["old_file"]
    assert after["values"] == before["values"] and after["applies"] == 0
    assert (after["model_auto_family"], after["model_auto_applied"], after["stale"]) == ("moss_image", {}, False)
    assert after["build_member"] == after["member_now"] == NOTED_MOSS and after["family_noted_is_wizards"]
    assert after["extras_on"] == ["timestep_sampling"]


NOTED_MOSS = {"family": "moss_image", "applied": {}, "prev": {}}


@pytest.mark.parametrize(("name", "reloads"), [("other_family", 1), ("not_well_formed", 2)])
def test_a_saved_member_that_does_not_fit_applies_nothing_and_notes_the_family(run, name, reloads):
    """Noted at restore time (fix round): the member is already {moss_image, {}, {}} at the page's build, so an
    always-stale restore (null at the build) fails this."""
    scenario = run["scenarios"][name]
    assert [s["step"] for s in scenario] == ["the Wizard set up"] + ["reload"] * reloads
    first = scenario[0]
    for s in scenario[1:]:
        assert s["values"] == first["values"] and s["applies"] == 0, s["member"]
        assert (s["model_auto_family"], s["model_auto_applied"]) == ("moss_image", {}), s["member"]
        assert s["build_member"] == s["member_now"] == NOTED_MOSS and s["family_noted_is_wizards"], s["member"]


def test_the_train_tabs_reset_then_the_set_up_applies_the_family_values(run):
    """Reset restores a state whose Wizard is not set up: a fresh Wizard's bookkeeping, empty and current (fix
    round; before it the old dictionaries stayed, made stale)."""
    assert [s["step"] for s in run["scenarios"]["reset_then_setup"]] == \
        ["the Wizard set up", "Reset (the Train tab's, confirmed)", "the Wizard set up"]
    reset = run["scenarios"]["reset_then_setup"][1]
    assert reset["set_up"] is False and reset["base_none"] is True and reset["applies"] == 1
    assert (reset["model_auto_family"], reset["model_auto_applied"], reset["model_auto_prev"], reset["stale"]) == \
        ("", {}, {}, False)
    assert reset["extras_on"] == []
    up = run["scenarios"]["reset_then_setup"][-1]
    assert up["model_auto_applied"] == MOSS_AUTO and {k: up["values"][k] for k in MOSS_AUTO} == MOSS_AUTO


# The older fault fixed in B4 (the owner's "Yes fix both"; 4.75.1 had it): set_up_identity's basics loop wrote the
# learning rate (1e-4) after a bound control's refresh had applied Ideogram 4's (1e-5), so the box and
# model_auto_applied disagreed. The Wizard now holds its family values back while the basics go in (holding_family).
LR_BOX_AFTER_THE_SET_UP_ON_IDEOGRAM4 = 1e-5


def test_the_learning_rate_after_a_set_up_on_ideogram4_is_the_familys(run):
    """The box after the set-up, and after a reload (which keeps the page's values and the member)."""
    s = steps(run, "lr_setup_reload")
    for step in ("the Wizard set up", "reload"):
        assert s[step]["values"]["learning_rate"] == LR_BOX_AFTER_THE_SET_UP_ON_IDEOGRAM4, s[step]
        assert s[step]["model_auto_applied"]["learning_rate"] == 1e-5
    assert s["reload"]["build_member"] == s["reload"]["member_now"] and s["reload"]["applies"] == 0


def test_a_failed_upload_puts_back_the_earlier_loads_settings_without_a_field(run):
    """The upload's roll-back gets base=<a copy of _base from before>: the earlier load's hull_clip (3.0) is back, not
    the failed file's (7.0); with nothing loaded before, nothing stays (until B3 the failed file's _base stayed)."""
    after = steps(run, "upload_after_load")["a failed upload"]
    assert after["hull_clip"] == 3.0 and after["base_none"] is False
    assert after["status"].startswith("Could not load bad.yaml")
    fresh = steps(run, "upload_fresh")["a failed upload"]
    assert fresh["hull_clip"] == 5.0 and fresh["base_none"] is True  # (5.0: TrainConfig's default)


def test_the_wizards_live_bookkeeping_survives_the_saved_files_json(run):
    """Per step, the page script checks the Wizard's real model_auto_applied / model_auto_prev values: each reads back
    _same after persist's json.dumps(default=str) and a load (json_unsafe lists those that do not). Families and goals
    with values on both sides are among the steps, so the check cannot pass on empty dictionaries alone."""
    checked = [(name, s) for name, scenario in run["scenarios"].items() for s in scenario if "json_unsafe" in s]
    assert all(s["json_unsafe"] == [] for _, s in checked), [(n, s["step"], s["json_unsafe"]) for n, s in checked
                                                              if s["json_unsafe"]]
    full = {s["model_auto_family"] for _, s in checked if s["model_auto_applied"] and s["model_auto_prev"]}
    assert full >= {"moss_image", "ideogram4"}, full
    goals = {(s["model_auto_family"], s["goal"]) for _, s in checked if s["model_auto_applied"]}
    assert ("ideogram4", "style") in goals, goals  # (own_setup's goal change)


def test_a_file_that_is_not_a_config_changes_nothing(run):
    """Fix round, fix 3: reading or parsing fails before anything is changed, so no roll-back: the form, the loaded
    config (the same object), Form.loads, the Wizard's bookkeeping, the extras and the applies counter stay, with the
    classic message (until the fix, the roll-back's load scope made the Wizard forget its four values)."""
    for name, file in (("upload_yaml_list", "list.yaml"), ("upload_not_yaml", "torn.yaml")):
        set_up, after = run["scenarios"][name]
        assert (set_up["step"], after["step"]) == ("the Wizard set up", "a file that is not a config")
        assert after["form_unchanged"] and after["base_same_object"] and after["loads_added"] == 0, name
        assert after["model_auto_applied"] == set_up["model_auto_applied"] == MOSS_AUTO, name
        assert after["model_auto_prev"] == set_up["model_auto_prev"] and after["extras_on"] == set_up["extras_on"] == []
        assert after["applies"] == set_up["applies"] and not after["stale"], name
        assert after["status"].startswith(f"Could not load {file}: "), after["status"]


# B4 repair 4 (B2 had made a roll-back a load to the Wizard, so it forgot its own values; 4.75.1's Undo ended with the
# Wizard knowing them): a roll-back (Form.load_with_undo: a failed Load or upload, Open in Train's and Continue's Undo)
# puts back the Wizard's record from before (its keeper in Form.undo_keepers): MOSS-Image's four, nothing reads as an
# extra switched on.
APPLIED_AFTER_A_ROLLED_BACK_UPLOAD = MOSS_AUTO


# what the page's saved state may differ in after a load that failed and was rolled back: nothing (before repair 4:
# the Wizard's member)
ROLLED_BACK_PAGE_DIFF = []

# KNOWN LIMIT (older: the same after 4.75.1's Undo, measured in B4's matrix; on the owner's list, not waived here): an
# Undo after a successful load puts back the form, the type and the loaded config, not the page's saved state outside
# them (Form.snapshot does not hold it): the Identity preset's note and whether a save path was typed stay the opened
# config's. Pinned as measured on the undo_open / continue_undo scenarios (MOSS-Image, the Wizard set up).
UNDO_PAGE_DIFF = ["preset_note", "save_path_typed"] + ROLLED_BACK_PAGE_DIFF


def rolled_back_whole(after, model_path=IDEOGRAM_PATH, page_diff=None):
    """A failed load rolled back once, after it had changed the model (the watch on Form.roll_back kept the model the
    form held then), and everything back: the page's whole saved state but the Wizard's member (page_diff: [] where
    the record was already a noted family with nothing applied, so forgetting changes nothing), to_config()."""
    assert [r["model_path"] for r in after["roll_backs"]] == [model_path], after["roll_backs"]
    want = ROLLED_BACK_PAGE_DIFF if page_diff is None else page_diff
    assert after["page_state_diff"] == want, after["page_state_diff"]
    assert after["cfg_same"] is True, after["cfg_same"]


def test_a_rolled_back_upload_puts_back_the_wizards_record(run):
    """Repair 4 (until it: a known limit, the Wizard forgot its values): the record, the extras, the whole saved
    state."""
    set_up, after = run["scenarios"]["upload_set_up"]
    assert (set_up["step"], after["step"]) == ("the Wizard set up", "a failed upload")
    assert set_up["model_auto_applied"] == MOSS_AUTO
    assert after["model_auto_applied"] == APPLIED_AFTER_A_ROLLED_BACK_UPLOAD
    assert after["extras_on"] == []
    assert after["form_unchanged"] and after["status"].startswith("Could not load bad.yaml")
    rolled_back_whole(after)


def test_a_failed_upload_after_an_undo_puts_back_the_settings_from_before_open_in_train(run):
    """A load (hull_clip 3.0), Open in Train of a config with hull_clip 9.0 and its Undo, then the failing upload: 3.0.
    undo_via says whether the page's real Undo ran or the roll-back it makes: since B4 the page's own Open in Train is
    reached (its button's handler, one closure deeper) and its card's Undo clicked."""
    scenario = run["scenarios"]["upload_after_undo"]
    names = [s["step"] for s in scenario]
    assert names[0] == "load" and names[-2:] == ["Undo", "a failed upload"], names
    undo, after = scenario[-2], scenario[-1]
    assert undo["undo_via"] == "real" and undo["hull_clip"] == 3.0  # (B4: the page's own Open in Train and Undo)
    assert after["hull_clip"] == 3.0 and after["base_none"] is False and after["form_unchanged"]


def test_a_page_that_never_used_the_wizard_answers_as_a_fresh_one_before_and_after_a_reload(run):
    """The style goal chosen without a set-up: experiment_off is a fresh Wizard's (the style goal's timesteps:
    logsnr), the same after the reload; nothing is saved for it and nothing is written."""
    before, after = run["scenarios"]["never_used"]
    assert (before["step"], after["step"]) == ("the goal changed to a style", "reload")
    assert before["experiment_off"] == after["experiment_off"] and after["experiment_off"]["timestep_sampling"] == "logsnr"
    assert (after["set_up"], after["model_auto_family"], after["model_auto_applied"], after["stale"]) == \
        (False, "", {}, False)
    assert after["build_member"] is None and after["member_now"] is None and after["writes_since_build"] == 0


@pytest.mark.parametrize("name", ["dropped_loaded_type", "dropped_corner"])
def test_a_fallback_reload_after_a_load_notes_the_wizards_own_family(run, name):
    """A2: the member removed, the Wizard set up, after a load whose reload gives rules.restore_page_state real work
    (a loaded type in force; B2's pinned corner, where arch_name() and the effective family differ): the family noted
    at restore time is the Wizard's after the first refresh, nothing is applied, the member is the same at the build and
    after the refresh, and the loaded values stay."""
    scenario = run["scenarios"][name]
    assert [s["step"] for s in scenario] == ["the Wizard set up", "load", "reload"]
    load, after = scenario[1], scenario[2]
    assert after["family_noted_is_wizards"] and after["applies"] == 0 and after["model_auto_applied"] == {}
    assert after["build_member"] == after["member_now"] == \
        {"family": after["family"], "applied": {}, "prev": {}}, after
    assert after["values"] == load["values"] and after["model_arch"] == load["model_arch"]


def test_a_reload_after_a_typed_model_path_ends_as_one_refresh_does(run):
    """A3: the set-up on MOSS-Image, Custom and Ideogram 4's path typed. The typed path's own refresh (the Wizard's
    bound path input, the older typed-path fault above) already applied Ideogram 4's values, so the saved member names
    ideogram4 and is valid on the reload: the reload and one ordinary refresh end the same, nothing applied by either."""
    refresh, reload = run["scenarios"]["setup_then_typed_path_refresh"], run["scenarios"]["setup_then_typed_path_reload"]
    typed = refresh[-2]
    assert typed["step"] == "model_path=ideogram-ai/ideogram-4-fp8" and typed["member_now"]["family"] == "ideogram4"
    assert (refresh[-1]["step"], reload[-1]["step"]) == ("one refresh", "reload")
    assert end(refresh[-1]) == end(reload[-1]) and refresh[-1]["model_auto_applied"] == IDEOGRAM_AUTO
    assert refresh[-1]["applies"] == typed["applies"] and reload[-1]["applies"] == 0


@pytest.mark.parametrize("name", ["custom_identity", "pick_reload", "extra_reload", "typed_reload", "old_file",
                                  "other_family", "not_well_formed", "lr_setup_reload", "never_used",
                                  "dropped_loaded_type", "setup_then_typed_path_reload"])
def test_a_reload_writes_nothing_until_something_changes(run, name):
    """Between the page's build and its settled first refresh persist writes nothing: the Wizard's member and the
    values are already what the refresh leaves (save_form_state counted; on e1435565 the same scenarios wrote 0 or 1,
    on the first B3 build the fallbacks wrote the member once)."""
    reloads = [s for s in run["scenarios"][name] if s["step"] == "reload"]
    assert reloads
    for s in reloads:
        assert s["writes_since_build"] == 0, s.get("write_diff")
        assert s["build_member"] == s["member_now"]


def test_the_corners_reload_writes_only_what_it_wrote_before_b3(run):
    """B2's pinned corner: the reload once wrote the body references (e1435565 wrote the same key, and the Wizard's
    values besides). That write came from the focus staying on face only after the load (release 3a's fault 4):
    with the focus back on its default after the load, the references are filled before the reload, which writes
    nothing."""
    s = run["scenarios"]["dropped_corner"][-1]
    assert s["writes_since_build"] == 0, s.get("write_diff")
    assert s["build_member"] == s["member_now"]


@pytest.mark.parametrize(("name", "model_path", "hull_clip"),
                         [("failed_load", IDEOGRAM_PATH, 5.0), ("failed_load_typed", "me/my-finetune", 3.0)])
def test_a_failed_load_button_rolls_back_everything(run, name, model_path, hull_clip):
    """B4 (the older fault the owner approved fixing; until B4 the widgets before lora_rank, lora_rank's text, the
    file's settings without a field and its model stayed): the Load button with a file that names another family
    (Ideogram 4's path; a Custom path with model type ideogram4 after an earlier load), lora_rank abc and hull_clip
    7.0. from_config fails after the model changed; the roll-back puts back the values, to_config(), the loaded
    settings without a field (none loaded: hull_clip TrainConfig's 5.0, since 4.87.0 the Wizard's Identity preset is no
    Load either; the earlier load's 3.0) and the model type; the classic message; the file is not written (append_missing runs only after a
    load that worked)."""
    s = steps(run, name)["a failed Load"]
    assert s["status"].startswith("Could not load config:"), s["status"]
    assert s["changed"] == [] and s["file_same"] is True
    rolled_back_whole(s, model_path)  # (the Wizard's member included: repair 4)
    # (the type itself is set after the widget loop, so a lora_rank that fails inside it has not changed the type yet:
    # the earlier type put back is the headless roll-back tests' in test_loaded_model_type.py)
    assert s["roll_backs"][0]["explicit_arch"] is None
    assert s["hull_clip"] == hull_clip
    if name == "failed_load":  # nothing loaded before the Load: nothing loaded after its roll-back
        assert s["base_none"] is True and s["base_hull_clip"] is None
    else:
        assert s["base_hull_clip"] == hull_clip and s["base_none"] is False
    assert s["model_arch"] == "auto" and s["family"] == "moss_image"
    # the record from before (failed_load_typed: the earlier load had already made it a noted family, nothing applied)
    before = steps(run, name)["load" if name == "failed_load_typed" else "the Wizard set up"]
    assert s["model_auto_applied"] == (APPLIED_AFTER_A_ROLLED_BACK_UPLOAD if name == "failed_load" else {})
    assert s["member_now"] == before["member_now"] and not s["stale"]
    assert s["extras_on"] == before["extras_on"]  # ([], or the earlier load's own optimizer)


@pytest.mark.parametrize("name", ["load_missing", "load_not_yaml"])
def test_a_load_button_file_that_is_not_a_config_changes_nothing(run, name):
    """Reading or parsing fails before the form is touched: no roll-back, the page's whole saved state, Form.loads,
    the loaded config object and the Wizard's record stay, with the classic message; the file is not written."""
    set_up, after = run["scenarios"][name]
    assert after["status"].startswith("Could not load config:"), after["status"]
    assert after["roll_backs"] == [] and after["page_state_diff"] == [] and after["loads_added"] == 0
    assert after["base_same_object"] and after["cfg_same"] is True and after["file_same"] is True
    assert after["model_auto_applied"] == set_up["model_auto_applied"] == MOSS_AUTO and not after["stale"]
    assert after["extras_on"] == [] and after["applies"] == set_up["applies"]


@pytest.mark.parametrize(("name", "roll_backs"), [("continue_prep", 0), ("continue_load", 1), ("open_job_name", 0),
                                                  ("open_network", 0), ("open_load", 1)])
def test_continue_and_open_in_train_roll_back_only_a_load_that_failed(run, name, roll_backs):
    """B4 repair 3: a failure of their own preparation (config_from_dict, checked_job_name, a network path) changed
    nothing, so nothing is rolled back and the Wizard keeps its record; a from_config that fails is rolled back once
    (Form.load_with_undo). The message is the same either way."""
    set_up, after = run["scenarios"][name]
    assert after["roll_backs"] == roll_backs and len(after["notices"]) == 1, after
    assert after["page_state_diff"] == ([] if not roll_backs else ROLLED_BACK_PAGE_DIFF), after["page_state_diff"]
    if not roll_backs:
        assert after["loads_added"] == 0 and after["model_auto_applied"] == set_up["model_auto_applied"] == MOSS_AUTO
    if name.startswith("open_"):
        assert after["via"] in ("page", "built")


def test_continues_undo_puts_back_the_values_and_the_wizards_record(run):
    """Continue with an Ideogram 4 config that loads, then the Undo of its card (one roll-back, Form.load_with_undo's):
    the form, the Wizard's record from before (repair 4), the page's saved state as UNDO_PAGE_DIFF pins."""
    set_up, loaded_step, undo = run["scenarios"]["continue_undo"]
    assert loaded_step["family"] == "ideogram4" and loaded_step["model_auto_applied"] == {}
    assert undo["roll_backs"] == 1 and undo["notices"] == []
    assert set_up["model_auto_applied"] == MOSS_AUTO
    assert undo["model_auto_applied"] == APPLIED_AFTER_A_ROLLED_BACK_UPLOAD
    assert undo["extras_on"] == []
    assert undo["values"] == set_up["values"] and undo["applies"] == set_up["applies"]
    assert sorted(undo["page_state_diff"]) == sorted(UNDO_PAGE_DIFF), undo["page_state_diff"]
