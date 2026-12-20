"""The wizard's and the web UI's Ideogram 4.6 setup (Ideogram's recipe and Fizgig's values, not run in RulZ AI Trainer):
LoRA rank 16 / alpha 16, AdamW8bit at 1e-4, Ideogram's reference timesteps, batch 1, previews of 12 steps at CFG 1
without a turbo LoRA; Ideogram 4's community values and warnings do not apply. A character (since 4.147.0, the community's
4.6 character runs): rank 128 / alpha 128, plain AdamW at 1e-5 (adamw8bit under 22 GB), 1024 px, 4000-7000 steps."""
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

webui = pytest.importorskip("webui")
from rulztrainer.config import (ARCH_FULL_SAMPLE, ARCH_SAMPLE_DEFAULTS, ARCH_TURBO, ARCH_TURBO_DEFAULT_OFF,  # noqa: E402
                                MODEL_PRESETS, TrainConfig)

IDEO46 = "ideogram-ai/Ideogram-4.6-dev"
IDEO4 = "ideogram-ai/ideogram-4-fp8"
GPU24 = [{"total": 24000}]
HANDLES = ("knochey", "plaguekind", "fitzycodesthings", "tophat889", "pashahlis", "mamad851", "brendacaro", "gordo9500",
           "dg1860", "thebollo", "fatalis", "mtmcreations", "ashtar1984", "jigen", "discord")


def _rec(model=IDEO46, goal="character", gpus=GPU24, data=None, **kw):
    return webui.wizard_recommendations(TrainConfig(model_path=model, **kw), goal, gpus, data)


def test_the_family_is_found_from_the_preset_and_the_repo():
    assert MODEL_PRESETS["Ideogram-4.6"] == IDEO46
    assert TrainConfig(model_path=IDEO46).arch_name() == "ideogram46"
    assert TrainConfig(model_path=IDEO4).arch_name() == "ideogram4"
    assert webui.preset_arch("Ideogram-4.6", IDEO46) == "ideogram46"
    assert "Ideogram-4.6" in webui.MODEL_NOTES and "Ideogram-4" in webui.MODEL_NOTES


def test_character_defaults_are_a_rank_128_lora_at_1e5_with_ideograms_timesteps():
    r = _rec(data={"images": 30})
    assert r["network_type"][0] == "lora" and "lokr_factor" not in r
    assert (r["lora_rank"][0], r["lora_alpha"][0]) == (128, 128.0)
    assert (r["optimizer"][0], r["learning_rate"][0]) == ("adamw", 1e-5)
    assert 4000 <= r["steps"][0] <= 7000 and "6500" in r["steps"][1]
    assert r["timestep_sampling"][0] == "reference" and r["timestep_shift"][0] == 1.0
    assert "resolution_shift" not in r  # the reference timesteps shift by size themselves
    assert r["resolutions"][0] == [1.0]
    assert r["batch_size"][0] == 1
    assert "turbo_mode" not in r  # no turbo LoRA to switch off
    for key in ("lora_rank", "lora_alpha", "optimizer", "learning_rate", "timestep_sampling", "resolutions",
                "batch_size", "transformer_quant", "sample_steps", "sample_cfg"):
        assert r[key][1], key  # a why for each


def test_ideogram4_values_do_not_leak_into_46():
    r = _rec(data={"images": 30})
    assert not any("community reports" in str(v[1]) for v in r.values())
    assert r["keep_checkpoints"][0] in (0, 8)  # not Ideogram 4's dozen of 1 GB LoKr files


def test_reasons_say_whose_value_it_is_and_that_it_is_untested_here():
    style = _rec(goal="style")
    assert "Fizgig" in style["lora_rank"][1] and "Fizgig" in style["learning_rate"][1]
    r = _rec()
    assert "community" in r["lora_rank"][1] and "community" in r["learning_rate"][1]
    assert "Ideogram's own recipe" in r["lora_rank"][1] and "Ideogram's own recipe" in r["learning_rate"][1]
    assert "Ideogram" in r["timestep_sampling"][1] and "Ideogram" in r["sample_steps"][1]
    for key in ("lora_rank", "learning_rate", "optimizer"):
        assert "not tested in rulz ai trainer" in r[key][1].lower(), key


def test_previews_are_12_steps_at_cfg_1_on_either_turbo_setting():
    assert ARCH_FULL_SAMPLE["ideogram46"] == ARCH_SAMPLE_DEFAULTS["ideogram46"] == (12, 1.0)
    assert "ideogram46" not in ARCH_TURBO and "ideogram46" not in ARCH_TURBO_DEFAULT_OFF
    assert webui.get_arch(TrainConfig(model_path=IDEO46)).default_sample_steps == 12
    for kw in ({}, {"turbo_lora": ""}):  # "auto" attaches nothing on a family without a turbo LoRA
        r = _rec(**kw)
        assert (r["sample_steps"][0], r["sample_cfg"][0]) == (12, 1.0)
        assert (r["probe_steps"][0], r["probe_cfg"][0]) == (12, 1.0)
        assert "negative prompt is not used" in r["sample_cfg"][1]
    assert webui.turbo_lora_applies(TrainConfig(model_path=IDEO46)) is False


def test_style_and_object_keep_the_46_recipe_but_not_the_character_buckets():
    for goal in ("style", "object"):
        r = _rec(goal=goal)
        assert (r["lora_rank"][0], r["timestep_sampling"][0]) == (16, "reference")
        assert r["resolutions"][0] == [1.0]
        assert (r["sample_steps"][0], r["sample_cfg"][0]) == (12, 1.0)


def test_resolutions_are_1024_and_follow_the_photos_and_the_card():
    assert _rec(data={"median_mp": 0.3})["resolutions"][0] == [0.25]
    assert _rec(gpus=[{"total": 12288}])["resolutions"][0] == [1.0]
    assert _rec(gpus=[{"total": 8000}])["resolutions"][0] == [0.5]  # a small card keeps the generic smaller pick
    assert "1024 px" in _rec()["resolutions"][1]


def test_the_start_check_does_not_call_the_character_rate_slow():
    ok = TrainConfig(model_path=IDEO46, optimizer="adamw", learning_rate=1e-5, lora_rank=128, lora_alpha=128.0)
    assert not [w for w in webui.start_warnings(ok) if "Learning rate" in w]
    other = TrainConfig(model_path=IDEO4, optimizer="adamw", learning_rate=1e-5)
    assert [w for w in webui.start_warnings(other) if "Learning rate" in w]  # only 4.6's own rate is let through


def test_a_smaller_card_keeps_adamw8bit_for_a_character():
    r = _rec(gpus=[{"total": 16384}])
    assert (r["optimizer"][0], r["learning_rate"][0]) == ("adamw8bit", 1e-5)
    assert _rec(goal="style")["optimizer"][0] == "adamw8bit"


def test_quantization_by_card_is_ideogram_4s_rule():
    assert webui.MODEL_GB["ideogram46"] == {"bf16": 18.6, "int8": 9.6, "nvfp4": 5.5}
    assert "ideogram46" in webui.AUTO_QUANT_BY_CARD
    for vram, quant in ((32, "bf16"), (30, "bf16"), (24, "int8"), (16, "int8"), (15, "int8"), (12, "nvfp4")):
        assert webui.plan_quant_of("ideogram46", "hf", "auto", vram, "auto") == quant, vram
    assert "Ideogram 4.6" in _rec(model_source="hf")["transformer_quant"][1]


def test_json_captions_win_for_46_and_the_dataset_tab_reads_them():
    assert "ideogram46" in webui.JSON_CAPTION_ARCHS and "ideogram4" in webui.JSON_CAPTION_ARCHS


def test_recommended_setup_is_a_valid_config():
    r = _rec(data={"images": 30})
    cfg = TrainConfig(model_path=IDEO46, optimizer=r["optimizer"][0], learning_rate=r["learning_rate"][0],
                      network_type=r["network_type"][0], lora_rank=r["lora_rank"][0], lora_alpha=r["lora_alpha"][0],
                      timestep_sampling=r["timestep_sampling"][0], resolutions=r["resolutions"][0],
                      steps=r["steps"][0], save_every=r["save_every"][0], datasets=[{"path": "x"}])
    cfg.validate()


@pytest.mark.parametrize("goal", ["character", "style", "object"])
def test_the_wizard_setup_keeps_fizgigs_training_adapter(goal):
    """The wizard leaves the training adapter on auto, so its setup trains with Fizgig's (4.83.0): no recommendation
    turns it off, and a config with every recommended value applied still downloads it."""
    from dataclasses import fields

    from rulztrainer.comfy_files import planned_downloads

    r = _rec(goal=goal, data={"images": 30})
    assert "training_adapter" not in r and "adapter_mode" not in r
    names = {f.name for f in fields(TrainConfig)}
    cfg = TrainConfig(model_path=IDEO46, **{k: v[0] for k, v in r.items() if k in names})
    assert cfg.training_adapter == "auto" and not cfg.finetune
    plan = {f: (repo, file) for f, repo, file in planned_downloads(cfg)}
    assert plan["training_adapter"] == ("ShootTheSound/Fizgig-Ideogram-4.6-Training-Adapter",
                                        "fizgig_ideogram_4.6_training_adapter_v2.safetensors")


def test_ideogram4_recommendations_are_unchanged():
    r = _rec(model=IDEO4, data={"images": 30}, steps=6000)
    assert r["network_type"][0] == "lokr" and r["lokr_factor"][0] == 4
    assert (r["optimizer"][0], r["learning_rate"][0]) == ("automagic3", 1e-5)
    assert r["timestep_sampling"][0] == "logit_normal" and r["resolutions"][0] == [0.25, 0.5, 1.0]
    assert r["turbo_mode"][0] == "none" and (r["sample_steps"][0], r["sample_cfg"][0]) == (20, 7.0) or \
        r["sample_steps"][0] == 8


def test_46_values_are_given_back_on_leaving_the_family():
    keys = webui.MODEL_WIZARD_AUTO["ideogram46"]
    r = _rec()
    assert all(k in r for k in keys) and all(k in webui.MODEL_AUTO_OFF for k in keys)
    assert webui.MODEL_AUTO_OFF["lora_rank"] == 32 and webui.MODEL_AUTO_OFF["lora_alpha"] == 32.0
    assert webui.MODEL_AUTO_OFF["timestep_sampling"] == "logit_normal"
    assert set(keys).isdisjoint(webui.WIZARD_AUTO)


class _W:
    def __init__(self, value):
        self.value = value


def test_follow_model_auto_applies_the_46_setup_and_gives_back_what_it_displaced():
    keys = webui.MODEL_WIZARD_AUTO["ideogram46"]
    recs = {"ideogram46": {k: v for k, v in _rec().items() if k in keys}}
    # a form a style recipe on another model left behind: CAME at 5e-5, not the wizard's AdamW8bit basics
    form = {"lora_rank": 32, "lora_alpha": 32.0, "optimizer": "came", "learning_rate": 5e-5,
            "timestep_sampling": "logit_normal", "timestep_shift": 1.0}
    wz = webui.Wizard.__new__(webui.Wizard)
    wz.w = {k: _W(v) for k, v in form.items()}
    wz.f = SimpleNamespace(loads=0, in_load=lambda: False)  # (no load under way: Form.load_scope)
    wz.set_up, wz.family, wz.recs = True, "", {}
    wz.model_auto_family, wz.model_auto_applied, wz.model_auto_prev, wz.model_auto_loads = "", {}, {}, 0
    state = {"family": "ideogram46"}

    def refresh():
        wz.family = state["family"]
        wz.recs = recs.get(wz.family, {})
        if wz.set_up and (wz.family != wz.model_auto_family or wz.model_auto_stale()):
            wz.follow_model_auto()

    wz.refresh = refresh
    wz.refresh()
    assert {k: w.value for k, w in wz.w.items()} == {"lora_rank": 128, "lora_alpha": 128.0, "optimizer": "adamw",
                                                    "learning_rate": 1e-5, "timestep_sampling": "reference",
                                                    "timestep_shift": 1.0}
    state["family"] = "krea2"
    wz.refresh()
    assert {k: w.value for k, w in wz.w.items()} == form


def test_form_turbo_mode_is_left_alone_for_46():
    form = webui.Form.__new__(webui.Form)
    form.w = {"turbo_mode": _W("auto")}
    form.follow_family_turbo("moss_image", "ideogram46")
    assert form.w["turbo_mode"].value == "auto"  # 4.6 has no turbo LoRA: nothing to switch off


def _src():
    return Path(webui.__file__).read_text(encoding="utf-8")


def test_help_and_readme_sections_exist_and_are_public_safe():
    root = Path(webui.__file__).parent
    readme = (root / "README.md").read_text(encoding="utf-8")
    section = readme.split("\n## Ideogram 4.6\n", 1)[1].split("\n## Ideogram 4\n", 1)[0]
    help_text = _src().split("\n## Ideogram 4.6\n", 1)[1].split("\n## Ideogram 4\n", 1)[0]
    texts = [section, help_text] + [str(v[1]) for v in _rec(data={"images": 30}).values()]
    texts += re.findall(r'"(Ideogram 4\.6[^"]*)"', _src())
    for text in texts:
        low = text.lower()
        for handle in HANDLES:
            assert handle not in low, (handle, text[:80])
        assert "C:\\" not in text and "elena" not in low
    for needle in ("LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL", "ideogram46_training_adapter_v1.safetensors",
                   "ostris/ideogram_4_training_adapter", "12 steps", "gated"):
        assert needle in section and needle in help_text, needle
    for needle in ("int8_convrot", "bf16", "Comfy-Org/Ideogram-4", "Qwen3-VL-8B"):
        assert needle in section, needle
    # none of Ideogram 4's warnings or community notes are repeated as facts about 4.6
    for text in (section, help_text):
        assert "will not work" not in text and "refusal" not in text.lower()
        assert "made-up token" not in text


def test_catalog_entry_is_complete():
    badge, text = webui.MODEL_NOTES["Ideogram-4.6"]
    for needle in ("9.3B", "12 steps", "Gated", "Non-Commercial", "LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL", "editing"):
        assert needle in text, needle
