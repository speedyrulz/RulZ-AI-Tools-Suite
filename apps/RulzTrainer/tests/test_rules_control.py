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


# ---- the Identity preset changes only what its recipe sets (4.83.0): values the page hides survive both ways
def _hidden_case(webui_module, f, case):
    """Put a value the page hides into the form; returns {key: value} to check and a check that to_config() indeed
    drops or rewrites it (so the case is a hidden one)."""
    w = f.w
    if case in ("soup", "noise"):
        w[f"{case}_files"].value = "a.safetensors\nb.safetensors"
        w[f"{case}_run"].value = False
        return {f"{case}_files": "a.safetensors\nb.safetensors"}, lambda cfg: getattr(cfg, f"{case}_files") == []
    if case == "sample_pictures":
        vals = {"sample_start_images": "start.png", "sample_end_images": "end.png",
                "sample_reference_images": "ref.png"}
        for k, v in vals.items():
            w[k].value = v
        return vals, lambda cfg: not (cfg.sample_start_images or cfg.sample_end_images or cfg.sample_reference_images)
    if case == "model_link":
        w["transformer_link"].value = "https://civitai.com/models/12345?modelVersionId=678"
        w["model_source"].value = webui_module.HF_SOURCE  # (the link is typed with Single files picked)
        return ({"transformer_link": w["transformer_link"].value},
                lambda cfg: cfg.transformer_link == "")
    if case == "fp4_cache":
        w["nvfp4_backward_cache"].value = True
        assert w["nvfp4_backward"].value != "fp4"
        return {"nvfp4_backward_cache": True}, lambda cfg: cfg.nvfp4_backward_cache is False
    raise AssertionError(case)


@pytest.mark.parametrize("case", ["soup", "noise", "sample_pictures", "model_link", "fp4_cache"])
def test_the_identity_preset_keeps_values_the_page_hides(webui_module, case):
    """Before 4.83.0 the switch went through to_config(), which builds what Start uses: a soup or noise file list typed
    while that run is off, sample pictures of another family, the model link while Hugging Face is picked and the FP4
    backward cache without FP4 were gone from the form after switching it on, and switching it off did not bring them
    back. Now every control the recipe does not set keeps its value, and off gives back every control's value."""
    f = webui_module.headless_form()
    f.rules.settle()
    f.w["optimizer"].value = "adamw"
    kept, hidden = _hidden_case(webui_module, f, case)
    f.rules.settle()
    assert hidden(f.to_config()), "the case is not one the page hides"
    before = f.snapshot()
    f.w["preset_toggle"].value = True
    f.rules.settle()
    on = f.snapshot()
    assert {k: on[k] for k in kept} == kept
    recipe = rules.identity_recipe(before)
    assert f.w["optimizer"].value == "adamw8bit" and f.w["lora_plus_ratio"].value == 4.0
    assert f.to_config().preset == "identity"
    changed = {k for k in before if on.get(k) != before[k]}
    assert changed <= set(recipe) | {"preset_toggle"}, sorted(changed - set(recipe))
    f.w["preset_toggle"].value = False
    f.rules.settle()
    assert f.snapshot() == before


def test_the_identity_preset_recipe_fills_only_empty_probe_prompts():
    filled = rules.identity_recipe({"trigger_word": " ohwx ", "probe_face_prompt": "", "probe_body_prompt": "mine"})
    assert "ohwx" in filled["probe_face_prompt"] and "probe_body_prompt" not in filled
    assert set(filled) - {"probe_face_prompt"} == set(rules.PRESETS["identity"])


def test_the_identity_preset_off_keeps_a_typed_civitai_token(webui_module):
    """The snapshot keeps no Civitai token (form.snapshot strips it): switching off leaves a link whose only
    difference is the token as it is."""
    f = webui_module.headless_form()
    f.rules.settle()
    link = "https://civitai.com/models/12345?modelVersionId=678&token=secret"
    f.w["transformer_link"].value = link
    f.w["preset_toggle"].value = True
    f.rules.settle()
    assert "secret" not in json.dumps(f.rules.page_state()["preset_snapshot"])
    f.w["preset_toggle"].value = False
    f.rules.settle()
    assert f.w["transformer_link"].value == link


def test_the_identity_preset_snapshot_survives_a_reload(webui_module):
    """page_state keeps the raw snapshot (JSON) and restore_page_state takes it back: off after a reload still gives
    back the hidden values."""
    f = webui_module.headless_form()
    f.rules.settle()
    f.w["soup_files"].value = "a.safetensors"
    f.w["learning_rate"].value = 0.0002
    before = f.snapshot()
    f.w["preset_toggle"].value = True
    f.rules.settle()
    state = json.loads(json.dumps(f.rules.page_state()))
    form = json.loads(json.dumps(f.snapshot()))
    g = webui_module.headless_form()
    g.restore(form)
    g.rules.restore_page_state(state)
    g.rules.settle()
    g.w["preset_toggle"].value = False
    g.rules.settle()
    assert g.w["soup_files"].value == "a.safetensors" and g.w["learning_rate"].value == 0.0002
    assert json.loads(json.dumps(g.snapshot())) == json.loads(json.dumps(before))


def test_the_identity_preset_snapshot_saved_before_4_83_still_switches_off(webui_module):
    """A state saved before 4.83.0 holds a TrainConfig's dict: switching off loads it as those versions did."""
    f = webui_module.headless_form()
    f.rules.settle()
    old = f.to_config()
    old.learning_rate = 0.0003
    f.w["preset_toggle"].value = True
    f.rules.settle()
    state = {**f.rules.page_state(), "preset_snapshot": old.to_dict()}
    f.rules.restore_page_state(state)
    assert isinstance(f.rules.preset_snapshot, rules.TrainConfig)
    f.w["preset_toggle"].value = False
    f.rules.settle()
    assert f.w["learning_rate"].value == 0.0003 and f.w["optimizer"].value == old.optimizer


def test_the_identity_preset_off_keeps_what_prodigyplus_holds(webui_module):
    """prodigyplus locks Learning rate, Weight average and Max grad norm and holds the user's values; switching the
    preset on and off must not make the locked values the held ones (leaving prodigyplus then gave Learning rate
    1.0)."""
    f = webui_module.headless_form()
    f.rules.settle()
    f.w["learning_rate"].value = 0.0003
    f.w["max_grad_norm"].value = 2.0
    f.w["optimizer"].value = "prodigyplus"
    f.rules.settle()
    held = dict(f.rules.prodigyplus_held)
    f.w["preset_toggle"].value = True
    f.rules.settle()
    assert f.w["optimizer"].value == "adamw8bit" and f.w["learning_rate"].value == 0.0001
    f.w["preset_toggle"].value = False
    f.rules.settle()
    assert f.w["optimizer"].value == "prodigyplus" and f.rules.prodigyplus_held == held
    f.w["optimizer"].value = "adamw"
    f.rules.settle()
    assert (f.w["learning_rate"].value, f.w["max_grad_norm"].value) == (0.0003, 2.0)


def test_the_identity_preset_off_gives_back_the_loaded_config_from_before_it(webui_module):
    """A Load while the preset is on (a config with the preset) replaces the loaded config (the settings without a
    control) and its model_arch; switching off gives back the ones from before the preset with the controls."""
    f = webui_module.headless_form()
    f.rules.settle()
    a = f.to_config()
    a.model_arch, a.lora_dropout = "krea2", 0.1  # (lora_dropout: no control)
    f.from_config(a)
    f.rules.settle()
    base, arch = f.base_state(), f.rules.explicit_arch
    assert arch is not None
    f.w["preset_toggle"].value = True
    f.rules.settle()
    b = f.to_config()
    b.model_arch, b.lora_dropout = "auto", 0.2
    f.from_config(b)
    f.rules.settle()
    assert f.w["preset_toggle"].value is True and f.rules.explicit_arch is None
    f.w["preset_toggle"].value = False
    f.rules.settle()
    assert f.base_state() == base and f.rules.explicit_arch == arch and f.to_config().lora_dropout == 0.1


def test_the_identity_preset_snapshot_is_a_copy_of_the_rows(webui_module):
    """The snapshot holds copies: a dataset row edited while the preset is on is not in what switching off gives
    back."""
    f = webui_module.headless_form()
    f.rules.settle()
    f.w["datasets"].value = [{"path": "datasets/a", "resolutions": [], "repeats": 2}]
    before = f.snapshot()
    f.w["preset_toggle"].value = True
    f.rules.settle()
    rows = f.w["datasets"].value
    rows[0]["repeats"] = 7
    f.w["datasets"].value = rows
    assert f.w["datasets"].value[0]["repeats"] == 7
    f.w["preset_toggle"].value = False
    f.rules.settle()
    assert f.w["datasets"].value == before["datasets"]


def test_the_identity_preset_runs_in_the_form_load_scope(webui_module):
    """As Undo's roll_back: the restores run in the form's load scope, so nothing that follows the form (the setup
    Wizard's family values) puts its own values over them; its end listeners run once per switch."""
    f = webui_module.headless_form()
    f.rules.settle()
    seen = []
    f.load_end_listeners = [lambda: seen.append(f.in_load())]
    f.w["preset_toggle"].value = True
    f.rules.settle()
    f.w["preset_toggle"].value = False
    f.rules.settle()
    assert seen == [False, False]


def test_the_identity_preset_sets_no_control_its_recipe_leaves_alone(webui_module, monkeypatch):
    """Switching on sets only the recipe's controls (and the download formats, as they are): setting any other one
    can change it even with its own value (the race rows re-read their text, the datasets picker starts a new run of
    picks). Switching off sets only the controls that differ from the snapshot."""
    f = webui_module.headless_form()
    f.rules.settle()
    f.w["optimizer"].value = "adamw"
    set_keys = []
    real = f.restore
    monkeypatch.setattr(f, "restore", lambda values, **kw: (set_keys.append(set(values)), real(values, **kw))[1])
    f.w["preset_toggle"].value = True
    f.rules.settle()
    allowed = set(rules.PRESETS["identity"]) | {"probe_face_prompt", "probe_body_prompt", "preset_toggle"}
    assert set_keys[0] <= allowed | set(rules.QUANT_KEYS)
    f.w["preset_toggle"].value = False
    f.rules.settle()
    assert "datasets" not in set_keys[1] and "race_configs" not in set_keys[1]
    assert "optimizer" in set_keys[1] and f.w["optimizer"].value == "adamw"
