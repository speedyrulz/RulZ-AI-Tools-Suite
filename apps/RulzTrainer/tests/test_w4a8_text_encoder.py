"""ComfyUI's grouped-scale text encoder files (asym_w4a8_int8 / w6a8_int8) through the text encoder reader: the MiniMax
H3 Qwen3-VL and MOSS-Image Qwen3.5 w4a8 files, read by moss.single_file.read_state."""
import json

import pytest
import torch
from safetensors.torch import save_file

from rulztrainer import quant as Q
from rulztrainer.h3 import single_file as HSF
from rulztrainer.moss import single_file as MSF

ROWS, K, ROT = 48, 128, 64
BASE = "model.layers.0.mlp.down_proj"


def _spec(fmt: str) -> torch.Tensor:
    spec = json.dumps({"format": fmt, "group_size": 16, "convrot_groupsize": ROT})
    return torch.tensor(list(spec.encode()), dtype=torch.uint8)


def _pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
    low = ((codes[:, 0::2] & 0xF) | ((codes[:, 1::2] & 0xF) << 4)).to(torch.uint8)
    if bits == 4:
        return low.view(torch.int8).contiguous()
    high = torch.zeros(codes.shape[0], codes.shape[1] // 4, dtype=torch.long)
    for j in range(4):
        high |= ((codes[:, j::4] >> 4) & 0x3) << (2 * j)
    return torch.cat([low, high.to(torch.uint8)], dim=1).view(torch.int8).contiguous()


def _layer(base: str, rows: int, k: int, fmt: str, raw: bool, seed: int = 0):
    """(the file's tensors of one layer, the int8 grid they stand for, its row scales). raw: s_rel stored as uint8."""
    bits = Q.GROUPED_INT_FORMATS[fmt]
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 2 ** bits, (rows, k), generator=g)
    s_rel = (torch.rand(rows, k // 16, generator=g) * 40 + 2).to(torch.float8_e4m3fn)
    s_channel = torch.rand(rows, generator=g) * 0.001 + 0.0005
    sd = {f"{base}.weight": _pack(codes, bits), f"{base}.weight_s_rel": s_rel.view(torch.uint8) if raw else s_rel,
          f"{base}.weight_s_channel": s_channel, f"{base}.comfy_quant": _spec(fmt)}
    if bits == 4:
        book = torch.linspace(-1, 1, 16)
        sd[f"{base}.weight_codebook"], levels = book, book[codes]
    else:
        levels = (codes - 32).float()
    grid = (levels.view(rows, k // 16, 16) * s_rel.float()[:, :, None]).view(rows, k).round().clamp(-127, 127)
    return sd, grid, s_channel


def _save(path, sd):
    save_file({k: v.contiguous() for k, v in sd.items()}, str(path))
    return path


@pytest.mark.parametrize("fmt", ["asym_w4a8_int8", "w6a8_int8"])
@pytest.mark.parametrize("raw", [False, True], ids=["fp8_scales", "uint8_scales"])
@pytest.mark.parametrize("read", [MSF.read_state, HSF.read_state], ids=["moss", "h3"])
def test_both_readers_decode_grouped_weights(tmp_path, fmt, raw, read):
    sd, grid, s_channel = _layer(BASE, ROWS, K, fmt, raw)
    state = read(_save(tmp_path / "te.safetensors", sd))
    assert set(state) == {f"{BASE}.weight"}  # the side tensors are no parameters
    qw = state[f"{BASE}.weight"]
    assert isinstance(qw, Q.QuantWeight) and qw.fmt == "int8_convrot" and qw.group == ROT
    assert qw.orig_shape == (ROWS, K) and torch.equal(qw.qdata.float(), grid)
    assert torch.equal(qw.scale, s_channel[:, None])


@pytest.mark.parametrize("read", [MSF.read_state, HSF.read_state], ids=["moss", "h3"])
def test_a_correction_term_is_refused(tmp_path, read):
    sd, _, _ = _layer(BASE, ROWS, K, "asym_w4a8_int8", False)
    sd[f"{BASE}.weight_correction"] = torch.zeros(ROWS, K // 2, dtype=torch.int8)
    with pytest.raises(ValueError, match="correction term"):
        read(_save(tmp_path / "te.safetensors", sd))


def test_h3_text_encoder_file_with_w4a8_layers_loads(tmp_path, monkeypatch):
    """The whole path of a Comfy-Org w4a8 text encoder file: keys renamed, grouped layers as QuantLinear."""
    from transformers import Qwen3VLTextConfig, Qwen3VLTextModel

    cfg = dict(HSF.TEXT_CONFIG, hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
               head_dim=16, num_hidden_layers=2, vocab_size=64,
               rope_parameters={"mrope_interleaved": True, "mrope_section": [4, 2, 2], "rope_theta": 5000000,
                                "rope_type": "default"})
    torch.manual_seed(3)
    tiny = Qwen3VLTextModel(Qwen3VLTextConfig(**cfg))
    sd = {f"model.{k}": v.clone() for k, v in tiny.state_dict().items() if k != "norm.weight" and "inv_freq" not in k}
    base = "model.layers.0.mlp.down_proj"  # [64, 128]
    part, grid, s_channel = _layer(base, 64, 128, "asym_w4a8_int8", True)
    sd.update(part)
    emb = "model.embed_tokens"  # int8 per row without ConvRot, as the released file has it: dequantized on install
    codes = torch.randint(-127, 128, (64, 64), generator=torch.Generator().manual_seed(1)).to(torch.int8)
    scale = torch.full((64, 1), 0.001)
    sd[f"{emb}.weight"], sd[f"{emb}.weight_scale"] = codes, scale
    sd[f"{emb}.comfy_quant"] = torch.tensor(list(json.dumps({"format": "int8_tensorwise"}).encode()),
                                            dtype=torch.uint8)
    monkeypatch.setattr(HSF, "TE_LAYERS", 2)
    monkeypatch.setattr(HSF, "TEXT_CONFIG", cfg)
    model = HSF.load_text_encoder_file(_save(tmp_path / "te.safetensors", sd), "cpu")
    lin = model.layers[0].mlp.down_proj
    assert isinstance(lin, Q.QuantLinear) and lin.qw.fmt == "int8_convrot"
    assert torch.allclose(lin.dequantized(torch.float32), Q.rotate_weight(grid * s_channel[:, None], ROT), atol=1e-6)
    assert torch.allclose(model.embed_tokens.weight.float(), codes.float() * scale, rtol=0.01)  # (bf16)
