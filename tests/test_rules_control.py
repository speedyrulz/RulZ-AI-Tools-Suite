"""rulztrainer.app.rules: its Control stand-in behaves as the NiceGUI elements it stands for, the engine imports
without NiceGUI, and webui.headless_form() runs the Model rules without a page (the full proof, every scenario against
the golden, is tests/test_model_rules_golden.py)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rulztrainer.app import rules

ROOT = Path(__file__).resolve().parents[1]
FIDELITY = ROOT / "tests" / "golden" / "control_fidelity.py"


def run(args: list[str]):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"}
    return subprocess.run([sys.executable, *args], cwd=str(ROOT), env=env, timeout=300, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")


def test_control_behaves_as_the_nicegui_elements():
    """The same cases on real elements (NiceGUI's user simulation, in its own process) and on Controls."""
    done = run([str(FIDELITY)])
    assert done.returncode == 0, (f"rules.Control differs from this NiceGUI's elements (exit {done.returncode}):\n"
                                  f"{done.stdout}\n--- stderr (end)\n"
                                  + "\n".join((done.stderr or "").splitlines()[-30:]))


def test_the_rules_engine_imports_without_nicegui():
    done = run(["-c", "import sys; import rulztrainer.app.rules; print(sorted(m for m in sys.modules "
                      "if m == 'nicegui' or m.startswith('nicegui.')))"])
    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.strip().splitlines()[-1] == "[]", done.stdout


def events(control):
    seen = []
    control.on_value_change(lambda e: seen.append(e.value))
    return seen


def test_same_value_fires_nothing():
    n = rules.Control("number", 1)
    seen = events(n)
    n.value = 1.0
    assert seen == [] and n.value == 1
    n.value = 2.5
    assert seen == [2.5]


def test_a_choice_its_options_lack_becomes_none():
    s = rules.Control("select", "a", ["a", "b"])
    seen = events(s)
    s.set_options(["b", "c"])
    assert s.value is None and seen == [None]
    with pytest.raises(ValueError):
        rules.Control("select", "z", ["a", "b"])


def test_a_raising_handler_is_reported_and_the_next_runs():
    c = rules.Control("checkbox", False)
    reported, seen = [], []
    c.on_value_change(lambda e: 1 / 0)
    c.on_value_change(lambda e: seen.append(e.value))
    rules.ERROR_SINKS.append(reported.append)
    try:
        c.value = True
    finally:
        rules.ERROR_SINKS.remove(reported.append)
    assert seen == [True] and [type(e) for e in reported] == [ZeroDivisionError]


def test_an_error_is_reported_once_when_the_sinks_change_meanwhile(capsys):
    """_report looks at ERROR_SINKS once: a sink that leaves the list while it takes the error (a draft request
    ending in another thread) does not have the error printed as well (and, the other way round, a sink that comes in
    after the look cannot leave an error that no sink took unprinted)."""
    c = rules.Control("checkbox", False)
    c.on_value_change(lambda e: 1 / 0)
    taken = []

    def leaving(error):
        taken.append(error)
        rules.ERROR_SINKS.remove(leaving)

    rules.ERROR_SINKS.append(leaving)
    try:
        c.value = True
    finally:
        if leaving in rules.ERROR_SINKS:
            rules.ERROR_SINKS.remove(leaving)
    assert [type(e) for e in taken] == [ZeroDivisionError]
    assert "a change handler raised" not in capsys.readouterr().err
    c.value = False  # no sink: the stderr line
    assert "a change handler raised ZeroDivisionError" in capsys.readouterr().err


def test_a_number_given_text_raises_after_storing_it():
    n = rules.Control("number", 1)
    seen = events(n)
    with pytest.raises(ValueError):
        n.value = "abc"
    assert n.value == "abc" and seen == []


def test_the_spec_describes_the_page_in_order():
    spec = rules.load_spec()
    keys = [(c["in"], c["key"]) for c in spec["controls"]]
    assert len(keys) == len(set(keys)) and ("w", "model_preset") in keys and ("extras", "wizard_cfg_path") in keys
    assert all(role in rules.ROLES for role, _ in spec["wiring"])
    # the page's composite widgets, each held by its stand-in
    assert {c["key"]: c.get("class") for c in spec["controls"] if c.get("class")} == {
        "datasets": "DatasetPicker", "merge_loras": "MergeLoraRows", "race_configs": "RaceRows"}
    assert {c["key"]: type(rules.spec_control(c)).__name__ for c in spec["controls"] if c.get("class")} == {
        "datasets": "DatasetsControl", "merge_loras": "MergeRowsControl", "race_configs": "RaceRowsControl"}


@pytest.fixture(scope="module")
def webui_module():
    import webui

    return webui


def test_a_dropped_headless_form_is_collected(webui_module):
    """No module-level cache keeps a form's handlers (bound methods and closures that hold the engine and the form):
    a headless form that ran its rules is garbage once dropped."""
    import gc
    import weakref

    f = webui_module.headless_form()
    f.w["optimizer"].value = "prodigyplus"
    f.w["model_preset"].value = "SDXL-Base-1.0"
    f.rules.settle()
    ref = weakref.ref(f)
    del f
    gc.collect()
    assert ref() is None, [type(r).__name__ for r in gc.get_referrers(ref())][:10]
    assert not hasattr(rules, "_ARGS_CACHE")


def test_forms_from_one_spec_share_no_list(webui_module):
    """spec_control copies an entry's value and options: a list changed in place on one form shows on no other form,
    nor in the loaded spec."""
    spec = rules.load_spec()
    before = json.dumps(spec, sort_keys=True)
    f, g = webui_module.headless_form(spec=spec), webui_module.headless_form(spec=spec)
    lists = [c["key"] for c in spec["controls"] if c["in"] == "w" and c.get("kind") != "other"
             and isinstance(c.get("value"), list)]
    with_options = [c["key"] for c in spec["controls"] if c["in"] == "w" and isinstance(c.get("options"), list)]
    assert lists and with_options
    for key in lists:
        f.w[key].value.append("changed in place")
        assert "changed in place" not in g.w[key].value, key
    for key in with_options:
        f.w[key].options.append("changed in place")
        assert "changed in place" not in g.w[key].options, key
    assert json.dumps(spec, sort_keys=True) == before


def test_headless_form_runs_the_rules(webui_module):
    f = webui_module.new_ui_hooks().form_factory()
    assert f.notices == [] and isinstance(f.w["optimizer"], rules.Control)
    f.to_config()  # the spec's values make a config
    lr, optimizer = f.w["learning_rate"].value, f.w["optimizer"].value
    assert optimizer != "prodigyplus" and lr != 1.0
    f.w["optimizer"].value = "prodigyplus"  # the engine's prodigyplus role: locked to 1.0 and greyed out
    assert f.w["learning_rate"].value == 1.0 and not f.w["learning_rate"].enabled
    f.w["optimizer"].value = optimizer  # and back
    assert f.w["learning_rate"].value == lr and f.w["learning_rate"].enabled


def test_headless_form_survives_a_reload(webui_module):
    """What persist() writes (the snapshot through JSON) restores into a new headless form unchanged."""
    f = webui_module.headless_form()
    f.w["lora_rank"].value = 48
    f.w["optimizer"].value = "prodigyplus"
    saved = json.loads(json.dumps(f.snapshot(), indent=1, default=str))
    g = webui_module.headless_form()
    g.restore(saved)
    assert json.loads(json.dumps(g.snapshot(), default=str)) == json.loads(json.dumps(f.snapshot(), default=str))


def test_headless_form_owner_state(webui_module):
    """The rules moved from the wizard and build_page in 4.74.0 on a headless form: Alpha follows Rank while the
    owner's Advanced state is off (default), Split the region sweeps follows Region sweeps on the second GPU, and the
    Identity preset switch brings back the settings from before it, after a reload too (rules.page_state)."""
    f = webui_module.headless_form()
    assert f.rules.advanced is False and not f.w["sweep_split"].enabled
    f.w["lora_rank"].value = 32
    assert f.w["lora_alpha"].value == 32.0
    f.rules.set_advanced(True)
    f.w["lora_rank"].value = 64
    assert f.w["lora_alpha"].value == 32.0
    f.w["sweep_async"].value = True
    assert f.w["sweep_split"].enabled
    f.w["learning_rate"].value = 2e-4
    f.w["preset_toggle"].value = True  # the recipe: learning rate 1e-4, rank and alpha 16
    assert (f.w["learning_rate"].value, f.w["lora_rank"].value, f.w["lora_alpha"].value) == (1e-4, 16, 16.0)
    assert f.to_config().preset == "identity"
    assert f.rules.label("identity_preset").text.startswith("Identity preset applied")
    saved = json.loads(json.dumps({"form": f.snapshot(), **f.rules.page_state()}, indent=1, default=str))
    g = webui_module.headless_form()
    g.restore(saved["form"])
    g.rules.restore_page_state(saved)
    assert g.rules.advanced is True and g.w["sweep_split"].enabled and g.w["lora_alpha"].value == 16.0
    g.w["preset_toggle"].value = False  # the settings from before it (Advanced on: Alpha stays as it was)
    assert (g.w["learning_rate"].value, g.w["lora_rank"].value, g.w["lora_alpha"].value) == (2e-4, 64, 32.0)
    assert g.to_config().preset == "" and g.rules.label("identity_preset").text == "Previous settings restored."


@pytest.mark.parametrize("bad", [True, "0.0003", float("inf"), float("nan"), 10**400, [0.0003]])
def test_a_reload_gives_back_held_numbers_zero_and_empty_too(webui_module, bad):
    """The values prodigyplus holds come back after a reload when they are numbers (0 included) or empty; anything
    else in a saved state (a hand-edited file, json's NaN) is dropped, and that box keeps what restore itself held."""
    f = webui_module.headless_form()
    f.w["optimizer"].value = "prodigyplus"
    saved = {"form": f.snapshot(), **f.rules.page_state(),
             "prodigyplus_held": {"learning_rate": 0, "lora_ema": None, "max_grad_norm": bad}}
    g = webui_module.headless_form()
    g.restore(saved["form"])
    own = dict(g.rules.prodigyplus_held)  # (the boxes' values when restore reached the optimizer)
    g.rules.restore_page_state(saved)
    assert g.rules.prodigyplus_held == {**own, "learning_rate": 0, "lora_ema": None}
    g.w["optimizer"].value = "adamw"  # (an empty held value puts nothing back: the box keeps its locked 0)
    assert (g.w["learning_rate"].value, g.w["lora_ema"].value, g.w["max_grad_norm"].value) == (
        0, 0.0, own["max_grad_norm"])

@pytest.mark.parametrize("tool", ["noise", "soup"])
def test_the_identity_preset_keeps_steps_with_a_noise_or_soup_run_on(webui_module, tool):
    """to_config() gives Start 0 steps while a noise or soup run is on; the preset's snapshot must keep the Steps box's
    own value: before the fix the preset loaded 0 into Steps and switching it off did not bring 1500 back."""
    f = webui_module.headless_form()
    f.rules.settle()
    f.w["steps"].value = 1500
    f.w[f"{tool}_files"].value = "a.safetensors\nb.safetensors"
    f.w[f"{tool}_run"].value = True
    f.rules.settle()
    f.w["preset_toggle"].value = True
    f.rules.settle()
    assert f.w["steps"].value == 1500
    assert f.w[f"{tool}_run"].value is True
    f.w["preset_toggle"].value = False
    f.rules.settle()
    assert f.w["steps"].value == 1500
    assert f.to_config().steps == 0  # Start still gets 0 steps for the noise or soup run
