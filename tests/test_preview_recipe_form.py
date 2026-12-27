"""The preview recipe on the form, the draft and the wizard (preview_recipe): a new setup renders its samples and probes
as Fizgig's previews, and everything saved before it keeps "" and its own values."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

webui = pytest.importorskip("webui")
from rulztrainer.app import configfiles, draft, recipes, rules  # noqa: E402
from rulztrainer.config import MODEL_PRESETS, TrainConfig  # noqa: E402

TURBO_MODEL = "circlestone-labs/Anima-Turbo"
ZIT = "Tongyi-MAI/Z-Image-Turbo"
KLEIN3 = "black-forest-labs/flux-3-image-klein"
KLEIN2 = "black-forest-labs/FLUX.2-klein-9b-fp8"
MOSS = "MOSS-Image-Base"
# (turbo_mode, turbo strength, sampling LoRA strength, steps, CFG, probe steps, probe CFG, probe size, sampling model)
KEYS = ("turbo_mode", "turbo_lora_strength", "sample_lora_strength", "sample_steps", "sample_cfg", "probe_steps",
        "probe_cfg", "probe_size", "sample_model_path")
NEW = {
    MOSS: ("auto", 0.6, 1.0, 8, 2.0, 8, 2.0, 1024, ""),
    "Krea-2-Raw": ("auto", 0.7, 1.0, 10, 1.0, 10, 1.0, 1024, ""),
    "Anima": ("auto", 1.0, 1.0, 10, 1.0, 10, 1.0, 1024, TURBO_MODEL),
    "Anima-2.9B": ("auto", 1.0, 1.0, 20, 4.5, 20, 4.5, 1024, ""),
    "Z-Image": ("auto", 1.0, 1.0, 8, 1.0, 8, 1.0, 1024, ZIT),
    "Z-Image-Turbo": ("auto", 1.0, 1.0, 8, 1.0, 8, 1.0, 1024, ""),
    "FLUX-3-Klein-Base": ("auto", 1.0, 1.0, 16, 1.0, 16, 1.0, 1024, KLEIN3),
    "FLUX-2-Klein-9B-Base": ("auto", 1.0, 1.0, 4, 1.0, 4, 1.0, 768, KLEIN2),
    "MiniMax-H3-FL2VA": ("auto", 0.75, 1.0, 6, 1.0, 6, 1.0, 768, ""),
    "SDXL-Base-1.0": ("none", 1.0, 1.0, 30, 3.0, 30, 3.0, 1024, ""),
    "Wan 2.2 TI2V-5B": ("auto", 1.0, 1.0, 40, 5.0, 8, 1.0, 512, ""),  # not in the table: as before
}


def values(form, keys=KEYS):
    return tuple(form.w[k].value for k in keys)


def pick(form, preset):
    assert preset in MODEL_PRESETS, preset
    form.w["model_preset"].value = preset


def fresh(preset=None):
    form = webui.headless_form()
    if preset:
        pick(form, preset)
    return form


# ---------------------------------------------------------------- a new setup


def test_a_fresh_page_is_a_new_setup():
    form = fresh()
    assert form.w["preview_recipe"].value == "fizgig"
    assert values(form) == NEW[MOSS]
    cfg = form.to_config()
    assert cfg.preview_recipe == "fizgig" and (cfg.sample_steps, cfg.sample_cfg, cfg.probe_cfg) == (8, 2.0, 2.0)
    made = rules.new_setup_config()
    for key in ("preview_recipe", "turbo_lora_strength", "sample_steps", "sample_cfg", "probe_steps", "probe_cfg",
                "probe_size"):
        assert getattr(made, key) == getattr(cfg, key), key
    assert TrainConfig().preview_recipe == ""


@pytest.mark.parametrize("preset", list(NEW))
def test_picking_a_model_gives_its_values(preset):
    form = fresh(preset)
    assert values(form) == NEW[preset]
    pick(form, MOSS)
    assert values(form) == NEW[MOSS]  # leaving a family takes its sampling model and values with it
    assert not any("cleared" in text for text, _ in form.notices)


def test_families_switch_into_each_other():
    form = fresh()
    for preset in ("Anima", "Z-Image", "FLUX-3-Klein-Base", "FLUX-2-Klein-9B-Base", "SDXL-Base-1.0", "Krea-2-Raw",
                   "Anima", "Anima-2.9B", "Anima", "Z-Image-Turbo", "Z-Image", MOSS):
        pick(form, preset)
        assert values(form) == NEW[preset], preset


def test_turbo_and_the_sampling_model_move_the_values_and_the_probes_with_them():
    form = fresh()
    form.w["turbo_mode"].value = "none"
    assert values(form, ("sample_steps", "sample_cfg", "probe_steps", "probe_cfg")) == (30, 4.0, 30, 4.0)
    form.w["turbo_mode"].value = "auto"
    assert values(form) == NEW[MOSS]
    pick(form, "Z-Image")
    form.w["sample_model_path"].value = ""
    assert values(form, ("sample_steps", "sample_cfg", "probe_steps", "probe_cfg")) == (25, 4.0, 25, 4.0)
    form.w["sample_model_path"].value = ZIT
    assert values(form) == NEW["Z-Image"]
    form.w["finetune"].value = True  # ignores the sampling model
    assert values(form, ("sample_steps", "sample_cfg")) == (25, 4.0)


def test_the_zimage_variant_counts():
    form = fresh("Z-Image")
    form.w["zimage_variant"].value = "turbo"
    assert values(form) == NEW["Z-Image-Turbo"]
    form.w["zimage_variant"].value = "base"
    assert values(form) == NEW["Z-Image"]


def test_a_value_set_by_hand_stays():
    form = fresh()
    form.w["sample_steps"].value = 17
    form.w["probe_size"].value = 640
    form.w["turbo_lora_strength"].value = 0.9
    pick(form, "Krea-2-Raw")
    assert values(form, ("sample_steps", "probe_size", "turbo_lora_strength")) == (17, 640, 0.9)


# ---------------------------------------------------------------- the select


def test_changing_the_recipe_by_hand_moves_what_is_still_the_other_ones():
    for preset, old in ((MOSS, ("auto", 1.0, 1.0, 12, 1.0, 8, 1.0, 512, "")),
                        ("Anima", ("auto", 1.0, 1.0, 20, 4.5, 8, 1.0, 512, "")),
                        ("SDXL-Base-1.0", ("auto", 1.0, 1.0, 4, 1.0, 8, 1.0, 512, "")),
                        ("Z-Image-Turbo", ("auto", 1.0, 1.0, 30, 4.0, 8, 1.0, 512, ""))):
        form = fresh(preset)
        form.w["preview_recipe"].value = ""
        got = values(form)
        if preset == "SDXL-Base-1.0":  # its turbo LoRA comes back with the classic recipe
            assert got[0] == "auto" and got[5:8] == (8, 1.0, 512)
        else:
            assert got == old, preset
        form.w["preview_recipe"].value = "fizgig"
        assert values(form) == NEW[preset], preset


def test_changing_the_recipe_keeps_hand_values():
    form = fresh()
    form.w["sample_steps"].value = 21
    form.w["probe_size"].value = 640
    form.w["preview_recipe"].value = ""
    assert values(form, ("sample_steps", "sample_cfg", "probe_size", "turbo_lora_strength")) == (21, 2.0, 640, 1.0)


# ---------------------------------------------------------------- saved before the recipe

OLD = {"model_path": "OpenMOSS-Team/MOSS-Image-Base"}
OLD_VALUES = ("auto", 1.0, 1.0, 12, 1.0, 8, 1.0, 512, "")


def old_snapshot():
    """The page's saved values as 5.31 kept them: the old recipe's, without the key."""
    form = webui.headless_form()
    form.from_config(TrainConfig())
    snap = form.snapshot()
    snap.pop("preview_recipe")
    return snap


def test_a_loaded_config_keeps_the_old_way_and_its_values():
    cfg = webui.config_from_dict(dict(OLD))[0]
    assert cfg.preview_recipe == ""
    form = fresh()
    form.from_config(cfg)
    assert form.w["preview_recipe"].value == "" and values(form) == OLD_VALUES
    out = form.to_config()
    assert out.preview_recipe == "" and out.sample_steps == 12 and out.probe_size == 512
    pick(form, "Anima")  # picking another model keeps the recipe, and the old rules act
    assert values(form, ("preview_recipe", "sample_steps", "sample_cfg", "sample_model_path")) == ("", 20, 4.5, "")
    pick(form, MOSS)
    assert values(form) == OLD_VALUES


def test_a_saved_page_keeps_the_old_way():
    snap = old_snapshot()
    form = fresh()
    form.restore(rules.classic_recipe(snap))  # webui restore_page does this
    assert form.w["preview_recipe"].value == "" and values(form) == OLD_VALUES
    assert rules.classic_recipe({}) == {}
    form = fresh()
    form.rules.restore_page_state({"preset_snapshot": dict(snap)})
    assert form.rules.preset_snapshot["preview_recipe"] == ""
    assert configfiles.classic_to_draft({"form": snap})["form"]["preview_recipe"] == ""


def make_draft(path=None):
    return draft.Draft(lambda **kw: webui.headless_form(**kw), path, log=lambda _l: None, gpus=lambda: ["cuda:0"])


def patch(d, **set_):
    status, out = d.patch({"id": d.id, "rev": d.rev, "set": set_})
    assert status == 200 and not out.get("skipped"), out
    return out


def test_a_fresh_draft_is_new_and_an_old_draft_file_stays_old(tmp_path):
    d = make_draft(tmp_path / "d.json")
    assert d.get()["values"]["preview_recipe"] == "fizgig"
    patch(d, job_name="a")
    data = json.loads((tmp_path / "d.json").read_text(encoding="utf-8"))
    data["form"] = {**old_snapshot(), "job_name": "a"}
    data["origins"] = []
    (tmp_path / "d.json").write_text(json.dumps(data), encoding="utf-8")
    again = make_draft(tmp_path / "d.json")
    got = again.get()["values"]
    assert got["preview_recipe"] == "" and tuple(got[k] for k in KEYS) == OLD_VALUES
    patch(again, model_preset="Krea-2-Raw")
    assert again.get()["values"]["preview_recipe"] == ""
    assert again.reset_checked(again.id, again.rev, "Reset")[0] == 200
    assert again.get()["values"]["preview_recipe"] == "fizgig"


def test_an_old_recipe_applies_with_the_old_way_and_a_new_one_keeps_its_own():
    d = make_draft()
    status, _ = d.apply_recipe_checked(d.id, d.rev, {"model_preset": "Anima"}, set(), "old", "Recipe")
    assert status == 200
    got = d.get()["values"]
    assert got["preview_recipe"] == "" and (got["sample_steps"], got["sample_cfg"]) == (20, 4.5)
    assert got["probe_size"] == 512 and got["sample_model_path"] == ""
    d = make_draft()
    patch(d, model_preset="Anima")
    current, new = d.recipe_values()[1]
    settings = recipes.settings_of(current, new, recipes.run_bound())
    assert settings["preview_recipe"] == "fizgig"
    d = make_draft()
    assert d.apply_recipe_checked(d.id, d.rev, settings, set(), "new", "Recipe")[0] == 200
    got = d.get()["values"]
    assert tuple(got[k] for k in KEYS) == NEW["Anima"]
    # a recipe saved on a setup with nothing changed still says it is a new one
    d = make_draft()
    current, new = d.recipe_values()[1]
    assert recipes.settings_of(current, new, recipes.run_bound())["preview_recipe"] == "fizgig"


def test_an_old_run_carried_on_keeps_the_old_way():
    cfg = webui.config_from_dict({"job_name": "x", "resume_state": "output/x/state_000010"})[0]
    form = fresh()
    form.from_config(cfg)
    assert form.to_config().preview_recipe == ""


# ---------------------------------------------------------------- the Identity preset and the wizard


def test_the_identity_preset_renders_probes_as_the_recipe_does():
    form = fresh()
    form.w["preset_toggle"].value = True
    assert values(form, ("probe_steps", "probe_cfg")) == (8, 2.0)
    form.w["preset_toggle"].value = False
    assert values(form) == NEW[MOSS]
    for preset in ("SDXL-Base-1.0", "FLUX-2-Klein-9B-Base"):
        form = fresh(preset)
        form.w["preset_toggle"].value = True
        assert values(form, ("probe_steps", "probe_cfg")) == NEW[preset][5:7], preset
    form = fresh()
    form.from_config(TrainConfig())
    form.w["preset_toggle"].value = True
    assert values(form, ("probe_steps", "probe_cfg")) == (8, 1.0)


@pytest.mark.parametrize("preset", [MOSS, "Krea-2-Raw", "Anima", "Z-Image", "FLUX-3-Klein-Base",
                                    "FLUX-2-Klein-9B-Base", "MiniMax-H3-FL2VA", "SDXL-Base-1.0"])
def test_the_wizard_sets_the_recipes_values_and_does_not_move_them_back(preset):
    for goal in ("character", "style"):
        d = make_draft()
        patch(d, model_preset=preset)
        status, out = d.guide_setup_checked(d.id, d.rev, goal, None)
        assert status == 200, out
        got = d.get()["values"]
        want = dict(zip(KEYS, NEW[preset]))
        if goal == "style":  # no probes
            want = {k: v for k, v in want.items() if not k.startswith("probe_")}
        assert {k: got[k] for k in want} == want, (preset, goal)
        recs = d.guide.recommend(d.form.to_config())
        for key in ("sample_steps", "sample_cfg", "sample_model_path", "turbo_lora_strength", "turbo_mode"):
            if key in recs:
                assert recs[key][0] == got[key], (preset, goal, key)


def test_moss_recommendations_under_the_recipe():
    cfg = rules.new_setup_config()
    r = webui.wizard_recommendations(cfg, "character", [{"total": 24000}], None)
    assert (r["probe_steps"][0], r["probe_cfg"][0], r["sample_skip_layer"][0]) == (8, 2.0, 22)
    old = webui.wizard_recommendations(TrainConfig(), "character", [{"total": 24000}], None)
    assert (old["probe_cfg"][0], old["sample_skip_layer"][0]) == (1.0, -1) and "turbo_lora_strength" not in old


def test_the_gated_distilled_klein_is_said():
    form = fresh("FLUX-3-Klein-Base")
    warnings = webui.review_issues(form.to_config(), "character", None, 1)
    assert any("flux-3-image-klein as well" in text for _, text in warnings)
    r = webui.wizard_recommendations(TrainConfig(preview_recipe="fizgig",
                                                 model_path=MODEL_PRESETS["FLUX-3-Klein-Base"]),
                                     "character", [], None)
    assert "gated" in r["sample_model_path"][1]


@pytest.mark.parametrize("preset", [p for p in NEW if p != "Wan 2.2 TI2V-5B"])
def test_a_new_setup_is_not_warned_about_its_own_values(preset):
    """The start review's checks: MOSS-Image's turbo LoRA renders at CFG 2, the distilled sampling models and H3's
    turbo LoRA in few steps."""
    cfg = fresh(preset).to_config()
    cfg.probe_every, cfg.sample_prompts, cfg.face_refs = 100, ["a photo"], ["refs"]
    said = [text for _, text in webui.review_issues(cfg, "character", None, 1)]
    assert not [t for t in said if "unfinished" in t or "overcooked" in t or "without guidance" in t], said


def test_load_report_and_the_queue_keep_the_old_way(tmp_path):
    for data in (dict(OLD), {**OLD, "resume_state": "output/x/state_000010"}):
        (tmp_path / "c.json").write_text(json.dumps(data), encoding="utf-8")
        cfg = TrainConfig.load_report(tmp_path / "c.json")[0]
        assert cfg.preview_recipe == ""
        assert TrainConfig.from_dict(cfg.to_dict()).preview_recipe == ""  # a race or queue copy
    new = fresh().to_config()
    assert TrainConfig.from_dict(new.to_dict()).preview_recipe == "fizgig"
    (tmp_path / "n.json").write_text(json.dumps(new.to_dict()), encoding="utf-8")
    assert TrainConfig.load_report(tmp_path / "n.json")[0].preview_recipe == "fizgig"
