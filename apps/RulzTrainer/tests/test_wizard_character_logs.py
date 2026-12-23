"""The wizard's character set-up after the training community's Discord logs (banodoco, AI Toolkit, OneTrainer, to
2026-12-12), 4.147.0: Z-Image Base at 2e-4 (the top of Fizgig's range), notes for Z-Image Base, MiniMax H3, FLUX 3
Klein, Krea 2's OFT and Qwen-Image 2.1's buckets. Ideogram 4.6's character values are in test_ideogram46_wizard.py.
The reasons name no Discord handle (the README and the app are public)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

webui = pytest.importorskip("webui")
from rulztrainer.config import TrainConfig  # noqa: E402

GPU = [{"total": 24000}]
ZIB, ZIT = "Tongyi-MAI/Z-Image", "Tongyi-MAI/Z-Image-Turbo"
HANDLES = ("knochey", "plaguekind", "fitzycodesthings", "tophat889", "pashahlis", "fantastorium", "jordoh",
           "alexone7777", "gary01535", "mov7162", "bitcrushedheart", "obsidiandreams", "b_rad")


def _rec(model, goal="character", **kw):
    return webui.wizard_recommendations(TrainConfig(model_path=model, **kw), goal, GPU, {"images": 30})


def test_z_image_base_character_trains_at_2e4_and_turbo_keeps_1e4():
    base = _rec(ZIB)
    assert base["learning_rate"][0] == 2e-4 and "Fizgig" in base["learning_rate"][1]
    assert "eight community trainers" in base["learning_rate"][1]
    assert "learns a face slowly" in base["steps"][1]
    turbo = _rec(ZIT)
    assert turbo["learning_rate"][0] == 1e-4 and "learns a face slowly" not in turbo["steps"][1]
    assert _rec(ZIB, goal="object")["learning_rate"][0] == 1e-4
    assert _rec(ZIB)["lora_rank"][0] == 16  # Fizgig's rank stays


def test_h3_character_names_ref2va_and_voice_from_clips():
    why = _rec("MiniMaxAI/MiniMax-H3")["steps"][1]
    assert "Ref2VA" in why and "voice" in why
    assert "Ref2VA learned" not in _rec("MiniMaxAI/MiniMax-H3", goal="style")["steps"][1]


def test_flux3_klein_character_says_identity_is_weaker_than_flux2():
    assert "less well than FLUX.2 Klein" in _rec("black-forest-labs/flux-3-image-klein-base")["steps"][1]
    assert "less well than FLUX.2" not in _rec("black-forest-labs/FLUX.2-klein-base-9B")["steps"][1]


def test_krea_oft_reason_warns_about_turbo():
    r = _rec("krea/Krea-2-Raw")
    assert r["network_type"][0] == "oft" and "breaks Krea 2 Turbo" in r["network_type"][1]


def test_qwen_character_keeps_fizgigs_half_megapixel_and_names_the_community_buckets():
    r = _rec("Qwen/Qwen-Image-2.1")
    assert r["resolutions"][0] == [0.5] and "512 + 768 + 1024" in r["resolutions"][1]
    assert "512 + 768 + 1024" not in _rec("Qwen/Qwen-Image-2.1", goal="object")["resolutions"][1]


@pytest.mark.parametrize("model", [ZIB, "MiniMaxAI/MiniMax-H3", "black-forest-labs/flux-3-image-klein-base",
                                   "krea/Krea-2-Raw", "Qwen/Qwen-Image-2.1", "ideogram-ai/Ideogram-4.6-dev"])
def test_no_discord_handle_reaches_a_reason(model):
    text = " ".join(str(v[1]) for v in _rec(model).values()).lower()
    assert not [h for h in HANDLES if h in text]
