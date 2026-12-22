"""LoRA files read back and averaged: the layout a soup is saved in, files without .alpha, decomposed LoKr factors, and
sampling-only LoRAs of a model with other widths."""
import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from rulztrainer import lora as L
from rulztrainer import soup


class Net(nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(dim, dim), nn.Linear(dim, dim)])

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


class Unet(nn.Module):
    """SDXL's facade in small: the trained layers sit under unet."""

    def __init__(self):
        super().__init__()
        self.unet = Net()


UNET_NAMES = ["unet.blocks.0", "unet.blocks.1"]
NAMES = ["blocks.0", "blocks.1"]


def _kohya_file(path, seed):
    torch.manual_seed(seed)
    inj = L.inject_lora(Unet(), 4, 4, [], names=UNET_NAMES)
    for m in inj.values():
        nn.init.normal_(m.lora_up.weight)
    L.save_lora(inj, path, dtype=torch.float32, fmt="kohya")
    return {n: m.delta_weight().detach() for n, m in inj.items()}


def test_a_soup_of_kohya_files_is_a_kohya_file_the_model_reads(tmp_path):
    files = [tmp_path / "a.safetensors", tmp_path / "b.safetensors"]
    deltas = [_kohya_file(p, i) for i, p in enumerate(files)]
    out = tmp_path / "soup.safetensors"
    soup.make_soup(files, out, rank=0)
    assert L.file_format(out) == "kohya"
    inj = L.inject_lora(Unet(), 8, 8, [], names=UNET_NAMES)
    assert L.load_lora_weights(inj, out) == 2
    for n, m in inj.items():
        want = (deltas[0][n] + deltas[1][n]) / 2
        assert torch.allclose(m.delta_weight(), want, atol=0.03 * float(want.abs().max()))
    assert L.attach_extra_lora(Unet(), out) == 2
