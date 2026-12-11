"""Release 3a, stage 1: the setup Wizard's value logic lives in rulztrainer/app/guide.py (no NiceGUI), webui.py
imports it back, and the Guide runs over plain controls (the headless form the new UI's draft uses). The classic
page's behaviour is held by tests/test_wizard_guide.py (the stage 0 golden)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_guide_imports_without_nicegui_or_webui():
    code = ("import sys; import rulztrainer.app.guide as g; "
            "print('nicegui' in sys.modules, 'webui' in sys.modules, hasattr(g, 'Guide'))")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["False", "False", "True"]


def test_webui_reads_the_moved_names():
    import webui
    from rulztrainer.app import guide

    for name in ("WIZARD_BASICS", "WIZARD_AUTO", "NO_LIKENESS_OFF", "MODEL_WIZARD_AUTO", "MODEL_AUTO_OFF", "EXPERIMENTS",
                 "WIZARD_GOALS", "GOAL_KIND", "CHARACTER_FOCUS", "focus_settings", "character_focus",
                 "suggested_prompts", "_same", "MODEL_GB", "measured_swap", "config_blocks"):
        assert getattr(webui, name) is getattr(guide, name), name
    assert issubclass(webui.Wizard, guide.Guide)


def test_webui_recommendations_read_its_own_measured_swap(monkeypatch):
    """webui.wizard_recommendations passes webui.measured_swap down (also into the H3 plan), so replacing it there
    still reaches the lookup."""
    import webui
    from rulztrainer.config import TrainConfig

    def boom(*a, **k):
        raise RuntimeError("reached")

    monkeypatch.setattr(webui, "measured_swap", boom)
    for arch in ("krea2", "minimax_h3_image"):
        with pytest.raises(RuntimeError, match="reached"):
            webui.wizard_recommendations(TrainConfig(model_arch=arch), "style", [{"total": 16000}], None)


def _guide(**kw):
    import webui
    from rulztrainer.app.guide import Guide

    form = webui.headless_form()
    return form, Guide(form.w, form, **kw)


def test_set_up_for_a_character_over_plain_controls_puts_the_basics_in():
    from rulztrainer.app.guide import WIZARD_BASICS

    notes, written = [], []
    form, g = _guide(notify=lambda text, type="info": notes.append((text, type)), wrote=written.append)
    g.set_up_identity()
    assert g.set_up and form.w["preset_toggle"].value is True
    for key, value in WIZARD_BASICS.items():
        assert form.w[key].value == value, key
    assert notes[-1] == ("Set up for a character / person LoRA with the recommended settings", "info")
    assert set(WIZARD_BASICS) <= set(written)
    assert g.recs and g.family == form.to_config().arch_name() == g.model_auto_family


def test_a_style_set_up_drops_the_likeness_settings():
    from rulztrainer.app.guide import NO_LIKENESS_OFF

    form, g = _guide()
    g.set_goal("style")  # (before the set-up: the choice only)
    assert g.goal == "style" and not g.set_up
    g.set_up_identity()
    assert form.w["preset_toggle"].value is False
    assert form.w["probe_every"].value == NO_LIKENESS_OFF["probe_every"]
    assert form.w["race"].value is False


def test_the_write_policy_is_asked_and_can_refuse():
    from rulztrainer.app.guide import WIZARD_BASICS

    asked = []

    def policy(key):
        asked.append(key)
        return key != "learning_rate"

    written = []
    form, g = _guide(may_write=policy, wrote=written.append)
    form.w["learning_rate"].value = 3e-4  # (the owner's)
    g.set_up_identity()
    assert "learning_rate" in asked and "lora_rank" in asked
    assert "learning_rate" not in written and "lora_rank" in written
    assert form.w["lora_rank"].value == WIZARD_BASICS["lora_rank"]
