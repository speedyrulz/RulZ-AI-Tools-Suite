"""finetune_resume with a file that holds no delta of this model."""
import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from rulztrainer import finetune as FT


def _tuner():
    model = nn.Module()
    model.blocks = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])
    return FT.FineTuner(model, ["blocks.0", "blocks.1"], "cpu")


@pytest.mark.parametrize("state", [
    {"other.0.delta": torch.ones(8, 8)},  # another model's layers
    {"blocks.0.delta": torch.ones(12, 12)},  # the same names, another width
    {"diffusion_model.blocks.0.lora_down.weight": torch.ones(4, 8)},  # a LoRA file
])
def test_a_file_without_this_models_deltas_is_refused(tmp_path, state):
    path = tmp_path / "x_finetune.safetensors"
    save_file(state, str(path))
    with pytest.raises(ValueError, match="finetune_resume"):
        _tuner().load_delta(path)


def test_the_models_own_deltas_still_load(tmp_path):
    path = tmp_path / "x_finetune.safetensors"
    save_file({"blocks.1.delta": torch.ones(8, 8)}, str(path))
    ft = _tuner()
    assert ft.load_delta(path) == 1
    assert torch.equal(ft.slots["blocks.1"].delta.float(), torch.ones(8, 8))
