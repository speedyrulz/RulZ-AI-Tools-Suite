"""The wizard's Style and Object goals after the training community's Discord logs (banodoco, AI Toolkit, OneTrainer,
to 2026-12-12): per-model step ranges for a style (STYLE_STEPS), notes for an object (OBJECT_NOTES), Ideogram 4's
5e-5 start for a style and an object, rank 64 for a Z-Image Base and an LTX-2.3 style, and Train on Base for MOSS."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

webui = pytest.importorskip("webui")
from rulztrainer.app import guide as G  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

GPU = [{"total": 24000}]
MODELS = {"krea2": "krea/Krea-2-Raw", "moss_image": "OpenMOSS-Team/MOSS-Image-Base", "fibo2": "briaai/Fibo-2.0-dev",
          "ideogram4": "ideogram-ai/ideogram-4-fp8", "zimage_turbo": "Tongyi-MAI/Z-Image-Turbo",
          "zimage_base": "Tongyi-MAI/Z-Image", "ltx2": "Lightricks/LTX-2.3", "ltx25": "Lightricks/LTX-2.5-Diffusers"}


def _rec(model, goal="style", images=0, **kw):
    data = {"images": images} if images else None
    return webui.wizard_recommendations(TrainConfig(model_path=model, **kw), goal, GPU, data)


def test_every_style_range_has_a_model():
    STYLE = G.STYLE_STEPS
    assert set(STYLE) == set(MODELS)
    for lo, hi, why in STYLE.values():
        assert 0 < lo < hi and "community" in why.lower()


@pytest.mark.parametrize("key", sorted(MODELS))
def test_a_style_keeps_its_steps_inside_the_models_range(key):
    lo, hi, why = G.STYLE_STEPS[key]
    for images in (3, 20, 60, 400):
        steps, reason = _rec(MODELS[key], images=images)["steps"]
        assert lo <= steps <= hi, (key, images, steps)
        assert why in reason and "Not measured in RulZ AI Trainer" in reason
    steps, reason = _rec(MODELS[key])["steps"]  # no scan yet: the middle of the range
    assert lo <= steps <= hi and why in reason


def test_krea_style_stops_at_1500_where_the_community_kept_it():
    assert _rec(MODELS["krea2"], images=60)["steps"][0] == 1500
    assert "3500" in _rec(MODELS["krea2"], images=60)["steps"][1]


def test_a_character_and_an_object_keep_the_usual_steps():
    for goal in ("character", "object"):
        assert _rec(MODELS["krea2"], goal=goal, images=60)["steps"][0] == 4000  # 100 epochs, capped at 4000
    assert _rec(MODELS["fibo2"], goal="object", images=20)["steps"][0] == 2000


def test_a_fine_tune_keeps_the_usual_steps():
    assert _rec(MODELS["krea2"], images=60, finetune=True)["steps"][0] == 4000


def test_models_without_a_range_keep_the_usual_steps():
    assert _rec("Qwen/Qwen-Image-2.1", images=60)["steps"][0] == 4000


def test_ideogram4_style_and_object_start_at_5e5():
    style = _rec(MODELS["ideogram4"])
    assert (style["optimizer"][0], style["learning_rate"][0]) == ("adamw8bit", 5e-5)
    obj = _rec(MODELS["ideogram4"], goal="object")
    assert (obj["optimizer"][0], obj["learning_rate"][0]) == ("adamw8bit", 5e-5)
    assert "2e-4 destroyed" in obj["learning_rate"][1]
    # an Automagic form keeps its own start rate
    assert "learning_rate" not in _rec(MODELS["ideogram4"], goal="object", optimizer="automagic3")


def test_z_image_base_style_is_rank_64_and_turbo_and_other_goals_keep_16():
    base = _rec(MODELS["zimage_base"])
    assert (base["lora_rank"][0], base["lora_alpha"][0]) == (64, 64.0)
    assert "70-75%" in base["lora_rank"][1] and "95%" in base["lora_rank"][1]
    assert (base["optimizer"][0], base["learning_rate"][0]) == ("muon", 1.5e-4)  # Fizgig's Base style pick stays
    assert _rec(MODELS["zimage_turbo"])["lora_rank"][0] == 16
    for goal in ("character", "object"):
        assert _rec(MODELS["zimage_base"], goal=goal)["lora_rank"][0] == 16


def test_ltx23_style_is_rank_64_and_ltx25_keeps_32():
    r = _rec(MODELS["ltx2"])
    assert (r["lora_rank"][0], r["lora_alpha"][0]) == (64, 64.0) and "washed-out" in r["lora_rank"][1]
    assert _rec(MODELS["ltx25"])["lora_rank"][0] == 32
    assert _rec(MODELS["ltx2"], goal="object")["lora_rank"][0] == 16


def test_style_ranks_that_stay_name_their_evidence():
    assert "40 pictures" in _rec(MODELS["moss_image"])["lora_rank"][1]
    sdxl = _rec("stabilityai/stable-diffusion-xl-base-1.0")
    assert sdxl["lora_rank"][0] == 32 and "4-8 for a face" in sdxl["lora_rank"][1]


def test_moss_on_sft_says_train_on_base():
    for goal in ("style", "object"):
        assert "not SFT" in _rec("OpenMOSS-Team/MOSS-Image-SFT", goal=goal)["steps"][1]
        assert "not SFT" not in _rec(MODELS["moss_image"], goal=goal)["steps"][1]


def test_moss_and_klein2_style_noise_reasons_name_the_community_evidence():
    assert "high-noise bias" in _rec(MODELS["moss_image"])["timestep_sampling"][1]
    k = _rec("black-forest-labs/FLUX.2-klein-base-9B")
    assert k["timestep_sampling"][0] == "logsnr" and "shift 3 fixed it" in k["timestep_sampling"][1]


def test_h3_style_says_to_add_video_clips():
    assert "kills the motion" in _rec("MiniMaxAI/MiniMax-H3")["steps"][1]
    assert "kills the motion" not in _rec("MiniMaxAI/MiniMax-H3", goal="object")["steps"][1]


@pytest.mark.parametrize("arch,model", [("krea2", MODELS["krea2"]),
                                        ("flux3_klein", "black-forest-labs/flux-3-image-klein-base"),
                                        ("flux2_klein", "black-forest-labs/FLUX.2-klein-base-9B"),
                                        ("flux2_klein4b", "black-forest-labs/FLUX.2-klein-base-4B"),
                                        ("zimage", MODELS["zimage_base"]), ("ideogram4", MODELS["ideogram4"]),
                                        ("ltx2", MODELS["ltx2"]), ("ltx25", MODELS["ltx25"])])
def test_object_notes_reach_the_steps_reason(arch, model):
    assert set(G.OBJECT_NOTES) >= {arch}
    assert TrainConfig(model_path=model).arch_name() == arch
    assert G.OBJECT_NOTES[arch] in _rec(model, goal="object", images=20)["steps"][1]
    assert G.OBJECT_NOTES[arch] not in _rec(model, goal="style", images=20)["steps"][1]
