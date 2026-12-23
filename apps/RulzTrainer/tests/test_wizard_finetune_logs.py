"""The wizard's full fine-tune set-up after the training community's Discord logs (4.148.0): FLUX.2 Klein 9B and 4B
fine-tune at 2e-6 (the community's Klein fine-tunes learned at 1e-6 and failed at 1e-5), and MiniMax H3's reason no
longer calls 1e-5 a tenth of a LoRA's rate. Every other model keeps Fizgig's values. The start check takes 2e-6 on Klein
as the wizard's own rate. No Discord handle reaches a reason."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

webui = pytest.importorskip("webui")
from rulztrainer.config import TrainConfig  # noqa: E402

GPU = [{"total": 24000}]
KLEIN9, KLEIN4 = "black-forest-labs/FLUX.2-klein-base-9B", "black-forest-labs/FLUX.2-klein-base-4B"


def _rec(model, goal="character"):
    return webui.wizard_recommendations(TrainConfig(model_path=model, finetune=True), goal, GPU, {"images": 30})


@pytest.mark.parametrize("model", [KLEIN9, KLEIN4])
def test_flux2_klein_fine_tunes_at_2e6(model):
    r = _rec(model)
    assert r["learning_rate"][0] == 2e-6 and r["optimizer"][0] == "adafactor"
    assert "1e-6" in r["learning_rate"][1] and "fails at 1e-5" in r["learning_rate"][1]
    assert "dxqbyd" not in r["learning_rate"][1].lower() and "fantastorium" not in r["learning_rate"][1].lower()


def test_a_klein_lora_and_flux3_klein_are_unchanged():
    lora = webui.wizard_recommendations(TrainConfig(model_path=KLEIN9), "character", GPU, {"images": 30})
    assert lora["learning_rate"][0] != 2e-6
    assert _rec("black-forest-labs/flux-3-image-klein-base")["learning_rate"][0] == 1e-5


def test_other_fine_tunes_keep_fizgigs_rates():
    assert _rec("krea/Krea-2-Raw")["learning_rate"][0] == 1e-5
    assert _rec("Tongyi-MAI/Z-Image")["learning_rate"][0] == 5e-5
    assert _rec("MiniMaxAI/MiniMax-H3-Image")["learning_rate"][0] == 5e-5


def test_h3_reason_does_not_call_1e5_a_tenth_of_a_lora():
    why = _rec("MiniMaxAI/MiniMax-H3")["learning_rate"]
    assert why[0] == 1e-5 and "a tenth" not in why[1] and "1e-5 to 5e-5" in why[1]


def test_the_start_check_takes_kleins_rate_as_the_wizards_own():
    ok = TrainConfig(model_path=KLEIN9, finetune=True, optimizer="adafactor", learning_rate=2e-6)
    assert not [w for w in webui.start_warnings(ok) if "Learning rate" in w]
    krea = TrainConfig(model_path="krea/Krea-2-Raw", finetune=True, optimizer="adafactor", learning_rate=2e-6)
    assert [w for w in webui.start_warnings(krea) if "Learning rate" in w]
