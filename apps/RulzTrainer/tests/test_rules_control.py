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
    """The rules moved from the wizard and build_page in 4.73.0 on a headless form: Alpha follows Rank while the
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
