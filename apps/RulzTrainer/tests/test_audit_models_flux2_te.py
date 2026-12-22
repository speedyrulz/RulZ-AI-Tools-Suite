"""Klein 4B's single text encoder file is sized for 4B, as its text_encoder/ folder is."""

import pytest
import torch
from safetensors.torch import save_file

from rulztrainer.fibo import loading as fibo_loading
from rulztrainer.flux2 import loading as FL, single_file as FSF


@pytest.mark.parametrize("size,want", [("4b", "none"), ("9b", "int8_convrot")])
def test_auto_text_quant_of_a_file_uses_its_models_size(tmp_path, monkeypatch, size, want):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(FL, "_gpu_gb", lambda device: 16.0)
    hidden = int(FSF.text_config(size)["hidden_size"])
    path = tmp_path / "qwen.safetensors"
    save_file({"model.layers.0.self_attn.q_proj.weight": torch.zeros(1, 1),
               "model.embed_tokens.weight": torch.zeros(1, hidden)}, str(path))
    got = []

    def build(state, fmt, *args, **kwargs):
        got.append(fmt)
        return torch.nn.Linear(1, 1)

    monkeypatch.setattr(FSF, "build_text_model", build)
    monkeypatch.setattr(fibo_loading, "place_text_encoder", lambda model, device: model)
    FSF.load_text_encoder_file(path, "cpu", "auto", size)
    assert got == [want] == [FL.resolve_text_quant("auto", size)]
