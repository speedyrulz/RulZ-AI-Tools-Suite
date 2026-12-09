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
    """refresh's rows follow the form after a load's end too (its stale path once returned before them)."""
    for name, scenario in run["scenarios"].items():
        for s in scenario:
            if "values" in s:
                assert s["rows_checked"] > 0 and s["stale_rows"] == [], (name, s["step"], s["stale_rows"])
                assert not s["in_load"], (name, s["step"])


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


def test_a_reload_after_the_load_known_fault_d5(run):
    """KNOWN FAULT D5, waiting for the owner (not fixed here): the Wizard's model_auto_* state is not in the page's
    saved state, so the first refresh after a reload applies MODEL_WIZARD_AUTO[family] over the page's values. With
    the type kept (B2) that family is the type's: Ideogram 4's six values, where before B2 it was MOSS-Image's four
    (reference timesteps, weight decay 1e-4, no preview skip layer). This pins what happens now."""
    s = steps(run, "custom_identity")["reload"]
    assert {k: s["values"][k] for k in IDEOGRAM_AUTO} == IDEOGRAM_AUTO, s["values"]
    assert s["model_auto_applied"] == IDEOGRAM_AUTO and s["model_arch"] == "ideogram4"


def test_an_ideogram4_preset_config_loaded_onto_a_moss_page_keeps_its_values(run):
    s = steps(run, "preset_on_moss")["load"]
    assert loaded(s) == LOADED, s["values"]
    assert (s["family"], s["model_auto_applied"], s["model_arch"]) == ("ideogram4", {}, "auto"), s


def test_the_wizards_own_set_up_reset_and_goal_change_still_apply_the_family_values(run):
    s = steps(run, "own_setup")
    for step in ("the Wizard set up", "Reset (the Wizard's)"):
        assert s[step]["model_auto_applied"] == IDEOGRAM_AUTO, s[step]
        # (the learning rate box holds 1e-4 after the set-up, the same before B2: not this test's)
        assert {k: s[step]["values"][k] for k in IDEOGRAM_AUTO if k != "learning_rate"} == \
            {k: v for k, v in IDEOGRAM_AUTO.items() if k != "learning_rate"}, s[step]["values"]
    goal = s["the goal changed to a style"]
    assert goal["model_auto_applied"] and all(goal["values"][k] == v for k, v in goal["model_auto_applied"].items())
    assert goal["model_auto_applied"]["optimizer"] != LOADED["optimizer"]


def test_undo_after_open_in_train_across_families_applies_nothing(run):
    s = steps(run, "undo_open")
    assert s["opened"]["model_auto_applied"] == {} and loaded(s["opened"]) == LOADED
    undo = s["Undo"]
    assert undo["restored_values"] and undo["model_auto_applied"] == {}
    assert (undo["family"], undo["model_arch"]) == ("moss_image", "auto")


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
    assert {k: up["values"][k] for k in IDEOGRAM_AUTO if k != "learning_rate"} == \
        {k: v for k, v in IDEOGRAM_AUTO.items() if k != "learning_rate"}  # (the lr box: as own_setup's, 1e-4)


def test_a_typed_load_before_the_set_up_gets_the_types_family_values(run):
    """A Custom path that names no family loaded with model type ideogram4 (Identity preset off), then the set-up: the
    preset's own load keeps the type (B2), so the values applied are Ideogram 4's six (before B2: MOSS-Image's four)."""
    s = steps(run, "typed_load_then_setup")["the Wizard set up"]
    assert (s["family"], s["model_arch"], s["applies"]) == ("ideogram4", "ideogram4", 1), s
    assert s["model_auto_applied"] == IDEOGRAM_AUTO
