"""The wizard's Style goal after Fizgig's Style presets: CAME at a fixed 5e-5 on MOSS-Image, Anima, Qwen-Image 2.1,
FLUX 3 Klein, Krea 2, Z-Image Turbo, SDXL and MiniMax H3 (image and video); Z-Image Base keeps Muon at 1.5e-4; the
other families, the other goals and a fine-tune keep their picks."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

webui = pytest.importorskip("webui")
from rulztrainer.config import OPTIMIZERS, TrainConfig  # noqa: E402

GPU = [{"total": 24000}]
CAME_MODELS = {
    "moss": "OpenMOSS-Team/MOSS-Image-Base",
    "anima": "circlestone-labs/Anima",
    "anima_2_9b": "Gazingstars123/Anima-2.9B",
    "qwen": "Qwen/Qwen-Image-2.1",
    "klein": "black-forest-labs/flux-3-image-klein-base",
    "krea": "krea/Krea-2-Raw",
    "zimage_turbo": "Tongyi-MAI/Z-Image-Turbo",
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
    "h3_image": "MiniMaxAI/MiniMax-H3-Image",
    "h3": "MiniMaxAI/MiniMax-H3",
}


def _rec(model, goal="style", gpus=GPU, **kw):
    return webui.wizard_recommendations(TrainConfig(model_path=model, **kw), goal, gpus, None)


@pytest.mark.parametrize("name", sorted(CAME_MODELS))
def test_style_trains_on_came_at_5e5(name):
    r = _rec(CAME_MODELS[name])
    assert (r["optimizer"][0], r["learning_rate"][0]) == ("came", 5e-5), name
    assert "came" in OPTIMIZERS
    why = r["optimizer"][1]
    assert "Fizgig" in why and "Muon" in why and "Automagic" in why  # what he compared it with
    assert "not with AdamW8bit" in why and "has not run on a real model in RulZ AI Trainer" in why
    assert "Fizgig" in r["learning_rate"][1] and "5e-5" in r["learning_rate"][1]
    assert "not offer" not in why and "1.5e-4" not in r["learning_rate"][1]  # the stale texts are gone


def test_evidence_is_named_per_family():
    assert "no style in 50 epochs" in _rec(CAME_MODELS["moss"])["optimizer"][1]
    assert "epoch 10" in _rec(CAME_MODELS["anima"])["optimizer"][1]
    assert "epoch 20" in _rec(CAME_MODELS["sdxl"])["optimizer"][1]
    for key in ("h3_image", "h3"):
        why = _rec(CAME_MODELS[key])["optimizer"][1]
        assert "nearly photographic" in why and "Automagic v3" in why


def test_the_anima_style_is_not_said_to_be_missing_came():
    r = _rec(CAME_MODELS["anima"])
    assert "not offer" not in r["optimizer"][1] and "stands in" not in r["optimizer"][1]
    assert "2e-5" in r["learning_rate"][1]  # the model card's light-touch rate is still mentioned
    assert r["lora_rank"][0] == 16 and r["timestep_sampling"][0] == "reference"  # the rest of the preset is as it was


def test_z_image_base_keeps_muon_at_1_5e4_and_turbo_takes_came():
    base = _rec("Tongyi-MAI/Z-Image")
    assert (base["optimizer"][0], base["learning_rate"][0]) == ("muon", 1.5e-4)
    assert "CAME at 5e-5 learned no style on Base" in base["optimizer"][1] and "Fizgig" in base["learning_rate"][1]
    turbo = _rec("Tongyi-MAI/Z-Image-Turbo")
    assert (turbo["optimizer"][0], turbo["learning_rate"][0]) == ("came", 5e-5)


def test_qwen_style_rate_is_no_longer_the_old_1_5e4_and_its_other_goals_are_unchanged():
    assert _rec(CAME_MODELS["qwen"])["learning_rate"][0] == 5e-5
    assert _rec(CAME_MODELS["qwen"], goal="object")["learning_rate"][0] == 2e-4
    assert _rec(CAME_MODELS["qwen"], goal="character")["learning_rate"][0] == 2e-4
    assert _rec(CAME_MODELS["qwen"], goal="object")["optimizer"][0] == "adamw8bit"


@pytest.mark.parametrize("name", sorted(CAME_MODELS))
def test_other_goals_and_a_fine_tune_do_not_pick_came(name):
    for goal in ("character", "object"):
        assert _rec(CAME_MODELS[name], goal=goal)["optimizer"][0] != "came", (name, goal)
    ft = _rec(CAME_MODELS[name], finetune=True)
    assert ft["optimizer"][0] == "adafactor" and ft["optimizer"][0] != "came"  # a fine-tune cannot train on CAME
    assert _rec(CAME_MODELS[name], goal=None)["optimizer"][0] != "came"


def test_families_outside_fizgigs_list_keep_adamw8bit_and_their_rates():
    ideo = _rec("ideogram-ai/Ideogram-4")
    assert (ideo["optimizer"][0], ideo["learning_rate"][0]) == ("adamw8bit", 8e-5)  # its own community style recipe
    klein9 = _rec("black-forest-labs/FLUX.2-klein-base-9B")
    assert (klein9["optimizer"][0], klein9["learning_rate"][0]) == ("adamw8bit", 1e-4)
    wan = _rec("Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    assert wan["optimizer"][0] == "adamw8bit"


@pytest.mark.parametrize("network", ["lora", "lokr", "oft"])
@pytest.mark.parametrize("name", ["moss", "qwen", "krea", "sdxl", "anima"])
def test_came_pick_validates_with_every_network_type_the_wizard_can_pick(name, network, tmp_path):
    if name in ("sdxl", "anima") and network != "lora":
        pytest.skip("SDXL and Anima take only a plain LoRA")
    cfg = TrainConfig(model_path=CAME_MODELS[name], network_type=network)
    r = webui.wizard_recommendations(cfg, "style", GPU, None)
    assert r["optimizer"][0] == "came"
    values = {k: v[0] for k, v in r.items() if k in TrainConfig.__dataclass_fields__
              and k not in ("resolutions", "multi_gpu")}
    values["network_type"] = network  # (the wizard's own pick is the plain LoRA; a form may hold another)
    values.pop("lora_rank", None) if network != "lora" else None
    values.pop("lora_alpha", None) if network != "lora" else None
    values.pop("lokr_factor", None) if network != "lokr" else None
    out = TrainConfig(model_path=CAME_MODELS[name], datasets=[{"path": str(tmp_path)}], **values)
    out.validate()
    assert out.optimizer == "came" and out.learning_rate == 5e-5


def test_isolation_does_not_swap_the_came_pick():
    """Isolation (DOP) swaps an Automagic or Keel pick for AdamW; CAME is not one of them, so it trains as picked."""
    from rulztrainer.config import effective_optimizer

    name, lr, why = effective_optimizer(TrainConfig(optimizer="came", learning_rate=5e-5, isolation=True))
    assert (name, lr, why) == ("came", 5e-5, None)


def test_the_picked_rate_is_not_called_unusual_by_the_start_checks(tmp_path):
    cfg = TrainConfig(model_path=CAME_MODELS["moss"], optimizer="came", learning_rate=5e-5,
                      datasets=[{"path": str(tmp_path)}])
    assert not [w for w in webui.start_warnings(cfg) if "Learning rate" in w]


def test_the_moss_style_keeps_its_weight_decay_and_noise_recipe():
    r = _rec(CAME_MODELS["moss"])
    assert r["weight_decay"][0] == 1e-4 and r["timestep_sampling"][0] == "logsnr"
