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


@pytest.mark.parametrize("keys", ["diffusion_model.{}.lora_down/up", "transformer.{}.lora_A/B", "lora_unet_{}.lora_down/up"])
def test_a_lora_file_without_alpha_loads_at_scale_1(tmp_path, keys):
    stem, pair = keys.rsplit(".", 1)
    first, second = ("lora_down", "lora_up") if "down" in pair else ("lora_A", "lora_B")
    torch.manual_seed(0)
    state, want = {}, {}
    for n in NAMES:
        down, up = torch.randn(4, 16), torch.randn(16, 4)
        key = stem.format(n.replace(".", "_") if stem.startswith("lora_unet_") else n)
        state[f"{key}.{first}.weight"], state[f"{key}.{second}.weight"] = down, up
        want[n] = up @ down
    path = tmp_path / "x.safetensors"
    save_file(state, str(path))
    inj = L.inject_lora(Net(), 4, 2, [], names=NAMES)  # alpha 2 at rank 4: scale 0.5
    assert L.load_lora_weights(inj, path) == 2
    for n, m in inj.items():
        assert m.alpha == 2 and m.scale == 0.5
        assert torch.allclose(m.delta_weight(), want[n], atol=1e-5)


@pytest.mark.parametrize("kind", ["loha", "glora"])
def test_a_lycoris_file_without_alpha_loads_at_scale_1(tmp_path, kind):
    torch.manual_seed(0)
    base = Net().state_dict()
    change = []
    for alpha in (4, 2):  # the file is made at scale 1 (alpha 4 at rank 4), read into layers at scale 0.5
        net = Net()
        net.load_state_dict(base)
        inj = L.inject_lora(net, 4, alpha, [], names=NAMES, kind=kind)
        path = tmp_path / "x.safetensors"
        if alpha == 4:
            for m in inj.values():
                for p in m.adapter_params().values():
                    nn.init.normal_(p)
            L.save_lora(inj, path, dtype=torch.float32)
            save_file({k: v for k, v in load_file(str(path)).items() if not k.endswith(".alpha")}, str(path))
        else:
            assert L.load_lora_weights(inj, path) == 2
        x = torch.eye(16)
        change.append([inj[n](x).detach() for n in NAMES])
    for want, got in zip(*change):
        assert torch.allclose(got, want, atol=1e-4)


def test_a_lokr_file_with_a_decomposed_factor_is_refused_by_name(tmp_path):
    inj = L.inject_lora(Net(), 4, 4, [], names=NAMES, kind="lokr", factor=4)
    path = tmp_path / "k.safetensors"
    L.save_lora(inj, path, dtype=torch.float32)
    state = load_file(str(path))
    for n in NAMES:
        w2 = state.pop(f"diffusion_model.{n}.lokr_w2")
        state[f"diffusion_model.{n}.lokr_w2_a"] = torch.randn(w2.shape[0], 2)
        state[f"diffusion_model.{n}.lokr_w2_b"] = torch.randn(2, w2.shape[1])
    save_file(state, str(path))
    with pytest.raises(ValueError, match="low-rank"):
        L.load_lora_weights(inj, path)


def test_a_sampling_lora_of_another_width_matches_nothing(tmp_path, caplog):
    path = tmp_path / "big.safetensors"
    down, up = torch.randn(4, 24), torch.randn(24, 4)  # the bigger sibling: the same layer names, 24 wide
    save_file({"diffusion_model.blocks.0.lora_down.weight": down, "diffusion_model.blocks.0.lora_up.weight": up,
               "diffusion_model.blocks.1.diff_b": torch.randn(24)}, str(path))
    model = Net()
    assert L.attach_extra_lora(model, path) == 0
    assert "match no layer" in caplog.text
    L.set_extras_enabled(model, True)
    model(torch.randn(2, 16))
