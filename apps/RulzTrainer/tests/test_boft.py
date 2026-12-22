"""BOFT (network_type boft): the training forward against ComfyUI's boft.py merge of the saved keys (reproduced in
rulztrainer.boft.boft_merged_weight and again, line by line, below), shapes and stage lowering, identity at the start
with gradients to the blocks, export keys (the always-present .alpha), load / save round trips and the OFT / BOFT
refusals, kind switches, mirroring, the optimizers' view of the 4-D blocks, config and resume checks, the memory plan,
the loratest layout and soup / post-hoc EMA refusing the file."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import boft as B  # noqa: E402
from rulztrainer import lora as L  # noqa: E402
from rulztrainer import quant as Q  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


def comfy_boft_weight(state: dict, key: str, weight: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    """ComfyUI's comfy/weight_adapter/boft.py calculate_weight for one layer, written out here from that file (not
    through rulztrainer.boft): the keys' blocks and .alpha, the rotations applied stage by stage to the weight's rows."""
    blocks = state[f"{key}.oft_blocks"].float()
    alpha = float(state[f"{key}.alpha"])  # boft.py evaluates `alpha > 0`: a missing alpha is an error there
    boft_m, block_num, boft_b, *_ = blocks.shape
    eye = torch.eye(boft_b)
    q = blocks - blocks.transpose(-1, -2)
    normed_q = q
    if alpha > 0:
        q_norm = torch.norm(q) + 1e-8
        if q_norm > alpha:
            normed_q = q * alpha / q_norm
    r = (eye + normed_q).float() @ (eye - normed_q).float().inverse()
    r = r.to(weight)
    inp = org = weight.float().clone()
    r_b = boft_b // 2
    for i in range(boft_m):
        bi = r[i]
        g = 2
        k = 2 ** i * r_b
        if strength != 1:
            bi = bi * strength + (1 - strength) * eye
        inp = inp.unflatten(0, (-1, g, k)).transpose(1, 2).flatten(0, 2).unflatten(0, (-1, boft_b))
        inp = torch.einsum("b i j, b j ...-> b i ...", bi, inp)
        inp = inp.flatten(0, 1).unflatten(0, (-1, k, g)).transpose(1, 2).flatten(0, 2)
    return org + (inp - org)


def _trained(m: L.LoRALinear, scale: float = 0.05, seed: int = 0) -> L.LoRALinear:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.adapter_params().values():
            p.add_(torch.randn(p.shape, generator=g) * scale)
    return m


def _base(quant, dtype):
    lin = nn.Linear(128, 192)
    if quant is None:
        return lin.to(dtype), lin
    qw = Q.quantize_weight(lin.weight.data, quant, group=64)
    return Q.QuantLinear(qw, lin.bias.data, dtype, int8_matmul=False), lin


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("quant", [None, "int8_convrot"])
@pytest.mark.parametrize("constraint", [0.0, 0.5])
@pytest.mark.parametrize("multiplier", [1.0, 0.5])
@pytest.mark.parametrize("stages", [1, 3])
def test_the_forward_is_what_comfyui_merges_from_the_file(stages, multiplier, constraint, quant, dtype):
    torch.manual_seed(0)
    base, _lin = _base(quant, dtype)
    m = _trained(L.LoRALinear(base, 8, 4.0, kind="boft", block=16, constraint=constraint, stages=stages), 0.1)
    m.multiplier = multiplier
    assert m.oft_blocks.shape == (stages, 12, 16, 16)
    if constraint:  # the cap really bites: the generator's norm is above it
        q = m.oft_blocks - m.oft_blocks.transpose(-1, -2)
        assert q.norm() > constraint * 2
    x = torch.randn(5, 128).to(dtype)
    with torch.no_grad():
        ours = m(x).float()
    state = {k: v.float() for k, v in L.export_state_dict({"lin": m}, torch.float32, "comfy").items()}
    w = L.dense_weight(base)
    bias = base.bias.float()
    ref = x.float() @ comfy_boft_weight(state, "diffusion_model.lin", w, multiplier).t() + bias
    # and the module's own reference, the one the docstring promises, agrees with the test's copy of boft.py
    assert torch.allclose(B.boft_merged_weight(w, state["diffusion_model.lin.oft_blocks"], constraint, multiplier),
                          comfy_boft_weight(state, "diffusion_model.lin", w, multiplier), atol=1e-5)
    if dtype == torch.float32:
        assert torch.allclose(ours, ref, atol=1e-5, rtol=1e-4)
    else:  # bf16 arithmetic: the same to its precision (about 3 digits), relative to the output's size
        assert (ours - ref).abs().max() / ref.abs().max() < 3e-2


def test_the_change_is_real_and_the_bias_is_not_rotated():
    torch.manual_seed(0)
    lin = nn.Linear(32, 64)
    with torch.no_grad():
        lin.bias.add_(5.0)
    m = _trained(L.LoRALinear(lin, 4, 4.0, kind="boft", block=16, stages=2), 0.2)
    x = torch.zeros(3, 32)
    with torch.no_grad():
        out = m(x)
    assert torch.allclose(out, lin.bias.expand(3, 64), atol=1e-5)  # y - bias = 0: nothing rotates, the bias stays
    x = torch.randn(3, 32)
    with torch.no_grad():
        assert not torch.allclose(m(x), lin(x), atol=1e-3)


def test_identity_at_the_start_and_gradients_to_the_blocks():
    torch.manual_seed(0)
    base = nn.Linear(48, 64)
    x = torch.randn(3, 48)
    m = L.LoRALinear(base, 4, 4.0, kind="boft", block=16, stages=2)
    assert torch.allclose(m(x), base(x), atol=1e-6)  # R = I at zero blocks
    assert m.oft_blocks.shape == (2, 4, 16, 16) and list(m.adapter_params()) == ["oft_blocks"]
    assert m.lora_down.weight.numel() == 0 and m.dora_scale.numel() == 0 and not m.dora
    _trained(m)
    m(x).pow(2).sum().backward()
    assert m.oft_blocks.grad is not None and m.oft_blocks.grad.abs().sum() > 0
    assert all(m.oft_blocks.grad[i].abs().sum() > 0 for i in range(2))  # both stages learn


def test_the_stages_are_a_butterfly_not_two_copies_of_oft():
    torch.manual_seed(0)
    blocks = torch.randn(2, 4, 8, 8) * 0.2
    y = torch.randn(3, 32)
    one = B.boft_delta(y, blocks[:1], 0.0, 1.0)
    two = B.boft_delta(y, blocks, 0.0, 1.0)
    assert not torch.allclose(one, two)
    # stage 0 alone is a block-diagonal rotation of channel pairs k = 4 apart; the rotation keeps every row's norm
    assert torch.allclose((y + two).norm(dim=-1), y.norm(dim=-1), atol=1e-4)


@pytest.mark.parametrize("out,block,stages,want", [
    (3072, 32, 1, (1, 96, 32)), (3072, 32, 2, (2, 96, 32)), (3072, 32, 5, (5, 96, 32)),
    (3072, 32, 6, (6, 96, 32)),  # 96 = 32 * 3: 2**5 divides 96
    (3072, 32, 7, (7, 128, 24)),  # 7 stages need n divisible by 64: 3072 / 64 = 48, whose largest even divisor <= 32 is 24
    (3072, 32, 8, (8, 128, 24)),
    (64, 32, 2, (2, 2, 32)), (64, 32, 3, (3, 4, 16)), (64, 16, 3, (3, 4, 16)),
    (360, 32, 1, (1, 12, 30)), (360, 32, 2, (2, 12, 30)), (360, 32, 4, (3, 12, 30)),  # 4 stages: 45 has no even divisor
    (6, 32, 2, (1, 1, 6)),  # 6 = 2 * 3: no even b leaves an even n, so one stage of the whole layer
    (12, 4, 3, (2, 6, 2)),
])
def test_boft_shape(out, block, stages, want):
    m, n, b = B.boft_shape(out, block, stages)
    assert (m, n, b) == want
    assert n * b == out and b % 2 == 0 and n % 2 ** (m - 1) == 0 and b <= block


def test_boft_shape_keeps_the_stages_and_shrinks_the_block_first():
    # 96 channels, block 32: 32 leaves n = 3, odd, so a second stage takes the next block size that leaves n even
    assert B.boft_shape(96, 32, 1) == (1, 3, 32)
    assert B.boft_shape(96, 32, 2) == (2, 4, 24)
    assert B.boft_shape(96, 32, 3) == (3, 4, 24)


def test_an_odd_output_size_names_the_layer():
    with pytest.raises(ValueError, match="even"):
        B.boft_shape(75, 32, 2)
    model = nn.Sequential(nn.Linear(16, 64), nn.Linear(64, 75))
    with pytest.raises(ValueError, match=r"1: .*75.*lora_targets"):
        L.inject_lora(model, 4, 4.0, [], names=["0", "1"], kind="boft", block=16, stages=2)


def test_layers_with_fewer_stages_are_logged_once(caplog):
    model = nn.Sequential(nn.Linear(16, 64), nn.Linear(64, 6), nn.Linear(6, 12))
    with caplog.at_level("INFO", logger="rulztrainer"):
        inj = L.inject_lora(model, 4, 4.0, [], names=["0", "1", "2"], kind="boft", block=32, stages=3)
    assert [m.oft_blocks.shape[0] for m in inj.values()] == [3, 1, 2]
    lines = [r.message for r in caplog.records if "fewer than 3 stages" in r.message]
    assert len(lines) == 1 and "2 of 3 layers" in lines[0] and "6 (1 stages)" in lines[0] and "12 (2 stages)" in lines[0]


def test_export_keys_and_metadata(tmp_path):
    torch.manual_seed(0)
    base = nn.Linear(32, 64)
    plain = L.LoRALinear(base, 4, 4.0, kind="boft", block=16, stages=2)
    capped = L.LoRALinear(base, 4, 4.0, kind="boft", block=16, constraint=0.02, stages=3)
    for fmt, prefix in (("comfy", "diffusion_model."), ("peft", "transformer.")):
        state = L.export_state_dict({"a": plain, "b": capped}, torch.bfloat16, fmt)
        assert state[f"{prefix}a.oft_blocks"].shape == (2, 4, 16, 16) and state[f"{prefix}b.oft_blocks"].shape == (3, 4, 16, 16)
        assert state[f"{prefix}a.alpha"].dtype == torch.float32 and float(state[f"{prefix}a.alpha"]) == 0.0
        assert abs(float(state[f"{prefix}b.alpha"]) - 0.02) < 1e-6
        assert {k.rsplit(".", 1)[-1] for k in state} == {"oft_blocks", "alpha"}
    with pytest.raises(ValueError, match="Kohya"):
        L.export_state_dict({"a": plain}, torch.bfloat16, "kohya")
    for fmt in ("folded", "comfy_ab"):  # the LoRA-only layouts do not take a rotation
        assert set(L.export_state_dict({"a": plain}, torch.float32, fmt)) == {"diffusion_model.a.oft_blocks",
                                                                               "diffusion_model.a.alpha"}
    L.save_lora({"a": capped}, tmp_path / "b.safetensors")
    from safetensors import safe_open

    with safe_open(str(tmp_path / "b.safetensors"), "pt") as f:
        meta = f.metadata()
    import json

    assert meta["rulztrainer_network"] == "boft" and meta["ss_network_module"] == "lycoris.kohya"
    assert json.loads(meta["ss_network_args"]) == {"algo": "boft", "block_size": 16, "constraint": 0.02,
                                                   "boft_stages": 3}
    assert L.adapter_label("boft", block=32, stages=2) == "BOFT block 32, 2 stages"
    assert L.adapter_label("boft", block=16, stages=3, constraint=0.5) == "BOFT block 16, 3 stages, constraint 0.5"
    with pytest.raises(ValueError, match="network_type"):
        L.adapter_label("no_such_kind")


def test_save_load_round_trip_and_the_oft_boft_refusals(tmp_path):
    torch.manual_seed(0)
    x = torch.randn(4, 32)
    a = _trained(L.LoRALinear(nn.Linear(32, 64), 4, 4.0, kind="boft", block=16, constraint=0.5, stages=2))
    path = tmp_path / "boft.safetensors"
    L.save_lora({"lin": a}, path, dtype="fp32")
    b = L.LoRALinear(a.base, 4, 4.0, kind="boft", block=16, stages=2)
    assert L.load_lora_weights({"lin": b}, path) == 1
    assert b.constraint == 0.5 and torch.allclose(a(x), b(x), atol=1e-5)
    # the wrong stages: the shape does not fit; the message names the module, the file's shape and the settings
    with pytest.raises(ValueError, match=r"lin.*\(2, 4, 16, 16\).*\(3, 4, 16, 16\).*boft_stages 3"):
        L.load_lora_weights({"lin": L.LoRALinear(a.base, 4, 4.0, kind="boft", block=16, stages=3)}, path)
    # an OFT wrapper never reads a BOFT file, and a BOFT wrapper never reads an OFT file
    with pytest.raises(ValueError, match=r"OFT shape mismatch for lin.*\(2, 4, 16, 16\).*BOFT.*\(4, 16, 16\).*oft_block_size 16"):
        L.load_lora_weights({"lin": L.LoRALinear(a.base, 4, 4.0, kind="oft", block=16)}, path)
    o = _trained(L.LoRALinear(nn.Linear(32, 64), 4, 4.0, kind="oft", block=16))
    L.save_lora({"lin": o}, tmp_path / "oft.safetensors", dtype="fp32")
    with pytest.raises(ValueError, match=r"BOFT shape mismatch for lin.*\(4, 16, 16\).*OFT.*\(2, 4, 16, 16\).*boft_stages 2"):
        L.load_lora_weights({"lin": L.LoRALinear(a.base, 4, 4.0, kind="boft", block=16, stages=2)},
                            tmp_path / "oft.safetensors")
    # a file saved without a constraint loads as none
    plain = _trained(L.LoRALinear(a.base, 4, 4.0, kind="boft", block=16, stages=2))
    L.save_lora({"lin": plain}, tmp_path / "plain.safetensors", dtype="fp32")
    c = L.LoRALinear(a.base, 4, 4.0, kind="boft", block=16, constraint=0.3, stages=2)
    L.load_lora_weights({"lin": c}, tmp_path / "plain.safetensors")
    assert c.constraint == 0.0


def test_switching_between_oft_and_boft_starts_fresh_weights():
    base = nn.Linear(32, 64)
    m = _trained(L.LoRALinear(base, 4, 4.0, kind="oft", block=16))
    assert m.oft_blocks.dim() == 3 and m.oft_blocks.abs().sum() > 0
    m.set_kind("boft", stages=2)
    assert m.oft_blocks.shape == (2, 4, 16, 16) and m.oft_blocks.abs().sum() == 0 and m.oft_blocks.requires_grad
    _trained(m)
    m.set_kind("boft", stages=2)  # the same shape keeps its weights
    assert m.oft_blocks.abs().sum() > 0
    m.set_kind("boft", stages=3)  # a different stage count does not fit
    assert m.oft_blocks.shape == (3, 4, 16, 16) and m.oft_blocks.abs().sum() == 0
    _trained(m)
    m.set_kind("oft")
    assert m.oft_blocks.shape == (4, 16, 16) and m.oft_blocks.abs().sum() == 0
    m.set_kind("lora")
    assert m.oft_blocks.numel() == 0 and list(m.adapter_params()) == ["lora_down", "lora_up"]
    m.set_kind("boft", stages=1)
    assert m.oft_blocks.shape == (1, 4, 16, 16)
    with pytest.raises(ValueError, match="network_type"):
        m.set_kind("no_such_kind")


def test_mirror_and_lora_state_carry_the_stages():
    torch.manual_seed(0)

    def net():
        return nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 8))

    src_net, dst_net = net(), net()
    src = L.inject_lora(src_net, 4, 4.0, [], names=["0"], kind="boft", block=16, stages=3)
    dst = L.inject_lora(dst_net, 4, 4.0, [], names=["0"], kind="boft", block=16, stages=2)
    _trained(src["0"])
    assert dst["0"].oft_blocks.shape[0] == 2
    L.mirror_lora(src, dst)
    assert dst["0"].stages == 3 and torch.equal(dst["0"].oft_blocks, src["0"].oft_blocks)
    state = L.lora_state(src)
    assert state["0"]["stages"] == 3 and state["0"]["params"]["oft_blocks"].shape == (3, 4, 16, 16)
    other = L.inject_lora(net(), 4, 4.0, [], names=["0"], kind="lora")
    L.mirror_lora(L.lora_snapshots(state), other)
    assert other["0"].kind == "boft" and other["0"].stages == 3 and torch.equal(other["0"].oft_blocks, src["0"].oft_blocks)
    dst["0"].base.load_state_dict(src["0"].base.state_dict())  # the same frozen layer: the same output
    x = torch.randn(2, 16)
    with torch.no_grad():
        assert torch.allclose(src["0"](x), dst["0"](x), atol=1e-6)
    # a state saved before BOFT has no stages: it loads with the default
    old = {n: {k: v for k, v in e.items() if k != "stages"} for n, e in L.lora_state(
        L.inject_lora(net(), 4, 4.0, [], names=["0"], kind="oft", block=16)).items()}
    snap = L.lora_snapshots(old)["0"]
    assert snap.stages == 2 and snap.kind == "oft"
    # oft -> oft with a different stages value does not re-kind (stages are BOFT's only)
    L.mirror_lora(L.lora_snapshots(old), other)
    assert other["0"].kind == "oft" and other["0"].oft_blocks.dim() == 3


def test_param_groups_group_boft_blocks_by_block_size():
    model = nn.Sequential(nn.Linear(16, 64), nn.Linear(64, 96))
    inj = L.inject_lora(model, 4, 4.0, [], names=["0", "1"], kind="boft", block=32, stages=2)
    assert [tuple(m.oft_blocks.shape) for m in inj.values()] == [(2, 2, 32, 32), (2, 4, 24, 24)]
    plain = L.lora_param_groups(inj, 1e-4, plus_ratio=4.0)
    assert [g["name"] for g in plain] == ["lora"] and len(plain[0]["params"]) == 2  # LoRA+ does not apply
    groups = L.lora_param_groups(inj, 1e-4, oft_scaled=True)
    assert sorted(g["name"] for g in groups) == ["oft_b24", "oft_b32"]
    by = {g["name"]: g for g in groups}
    assert abs(by["oft_b24"]["lr"] - 1e-4 * L.oft_lr_scale(24)) < 1e-12 and by["oft_b32"]["lr"] == 1e-4
    assert all(getattr(p, "rz_block_stack", False) for p in L.lora_parameters(inj))


def test_forward_with_the_adapter_off_and_extras_switch():
    base = nn.Linear(32, 64)
    m = _trained(L.LoRALinear(base, 4, 4.0, kind="boft", block=16, stages=2))
    x = torch.randn(2, 32)
    with L.switched_off([{"a": m}], ["a"]), torch.no_grad():
        assert torch.allclose(m(x), base(x))


# ---------------------------------------------------------------- optimizers


def test_muon_orthogonalizes_boft_blocks_as_a_stack_not_a_convolution_weight():
    from rulztrainer.optimizers.muon import Muon, matrix_view

    torch.manual_seed(0)
    marked = nn.Parameter(torch.randn(2, 4, 8, 8) * 0.1)
    L.mark_block_stack(marked)
    unmarked = nn.Parameter(marked.detach().clone())
    assert matrix_view(marked) == (8, 8, 8) and matrix_view(unmarked) == (1, 2, 256)  # the convolution rule
    stack = nn.Parameter(marked.detach().clone().reshape(8, 8, 8))  # OFT's layout of the same matrices
    grad = torch.randn(2, 4, 8, 8)
    for p, g in ((marked, grad), (unmarked, grad), (stack, grad.reshape(8, 8, 8))):
        p.grad = g.clone()
    opts = [Muon([p], lr=1e-2, weight_decay=0.0) for p in (marked, unmarked, stack)]
    for o in opts:
        o.step()
    assert torch.allclose(marked.detach().reshape(8, 8, 8), stack.detach(), atol=1e-6)
    assert not torch.allclose(marked, unmarked)
    # and NorMuon keeps its per-matrix state shaped by the stack
    p = nn.Parameter(torch.randn(2, 4, 8, 8) * 0.1)
    L.mark_block_stack(p)
    p.grad = torch.randn(2, 4, 8, 8)
    o = Muon([p], lr=1e-2, normuon=True)
    o.step()
    assert o.state[p]["normuon_v"].shape[0] == 8 and torch.isfinite(p).all()


def test_the_trainers_parameter_lists_mark_the_blocks_for_muon():
    model = nn.Sequential(nn.Linear(16, 64))
    inj = L.inject_lora(model, 4, 4.0, [], names=["0"], kind="boft", block=16, stages=2)
    inj["0"].oft_blocks.rz_block_stack = False  # (a deep copy would have dropped it)
    (p,) = list(L.lora_parameters(inj))
    assert p.rz_block_stack is True
    inj["0"].oft_blocks.rz_block_stack = False
    groups = L.lora_param_groups_by(inj, 1e-4, lambda name: "all")
    assert groups[0]["params"][0].rz_block_stack is True


@pytest.mark.parametrize("name", ["came", "automagic3", "automagic5", "keel5", "keel3", "adafactor"])
def test_other_optimizers_step_boft_blocks_like_oft_blocks(name):
    """Their factored second moments run over the last two axes with any leading ones, so [m, n, b, b] is OFT's
    [n, b, b] with one more batch axis; the state shapes show it and a step moves finite weights."""
    torch.manual_seed(0)
    if name == "adafactor":
        transformers_optimization = pytest.importorskip("transformers.optimization")
        make = lambda ps: transformers_optimization.Adafactor(ps, lr=1e-3, scale_parameter=False,  # noqa: E731
                                                              relative_step=False)
    else:
        from rulztrainer.optimizers.automagic3 import Automagic3
        from rulztrainer.optimizers.automagic5 import Automagic5
        from rulztrainer.optimizers.came import CAME
        from rulztrainer.optimizers.keel import Keel5, Keel3

        cls = {"came": CAME, "automagic3": Automagic3, "automagic5": Automagic5, "keel5": Keel5, "keel3": Keel3}[name]
        kw = ({} if name == "came" else dict(fused=False) if name in ("automagic5", "keel5")
              else dict(polarity_history=4, fused=False))
        make = lambda ps: cls(ps, lr=1e-3, **kw)  # noqa: E731
    p4 = nn.Parameter(torch.randn(2, 4, 8, 8) * 0.1)
    L.mark_block_stack(p4)
    before = p4.detach().clone()
    opt = make([p4])
    for _ in range(3):
        p4.grad = torch.randn_like(p4)
        opt.step()
    assert torch.isfinite(p4).all() and not torch.equal(p4, before)
    st = opt.state[p4]
    row = st.get("exp_avg_sq_row")
    if name in ("automagic5", "keel5"):  # ai-toolkit's Automagic 5 factors any tensor as shape[0] rows x the rest
        assert tuple(row.shape) == (2,) and tuple(st["exp_avg_sq_col"].shape) == (4 * 8 * 8,)
    elif row is not None:
        assert tuple(row.shape) == (2, 4, 8)


# ---------------------------------------------------------------- config, resume, plan


def test_config_checks():
    TrainConfig(network_type="boft", oft_block_size=32, boft_stages=2).validate()
    assert TrainConfig().boft_stages == 2 and TrainConfig().network_type == "lora"
    for bad, match in ((dict(network_type="boft", dora=True), "dora"), (dict(boft_stages=0), "boft_stages"),
                       (dict(network_type="boft", optimizer="hull"), "hull")):
        with pytest.raises(ValueError, match=match):
            TrainConfig(**bad).validate()
    from rulztrainer.config import alpha_scale_reason, weight_noise_reason

    cfg = TrainConfig(network_type="boft")
    assert "BOFT" in weight_noise_reason(cfg) and "BOFT" in alpha_scale_reason(cfg)
    assert "BOFT" in weight_noise_reason(TrainConfig(network_type="boft"))


def test_resume_identity_refuses_a_different_stage_count_for_boft_runs():
    from rulztrainer.runplan import resume_identity

    base = dict(network_type="boft", oft_block_size=16, boft_stages=2, model_arch="krea2", lora_rank=16)
    refusals, _ = resume_identity(base, {**base, "boft_stages": 3})
    assert any("BOFT stages" in r and "2" in r and "3" in r for r in refusals)
    assert not any("BOFT" in r for r in resume_identity(base, dict(base))[0])
    refusals, _ = resume_identity(base, {**base, "network_type": "oft"})
    assert any("network type" in r for r in refusals)
    # a plain LoRA run does not care about the field
    lora = dict(network_type="lora", model_arch="krea2", lora_rank=16)
    assert not any("BOFT" in r for r in resume_identity(lora, {**lora, "boft_stages": 4})[0])


def test_the_memory_plan_counts_every_layers_own_stages():
    from rulztrainer.runplan import adapter_params

    shapes = [(192, 128), (6, 64), (3072, 3072), (75, 16)]
    want = 0
    for out, _in in shapes[:3]:
        m, _n, b = B.boft_shape(out, 32, 3)
        want += m * out * b
    assert adapter_params(shapes[:3], "boft", block=32, stages=3) == want
    assert adapter_params(shapes[:3], "boft", block=32, stages=1) == sum(
        out * B.boft_shape(out, 32, 1)[2] for out, _ in shapes[:3])
    # the count is the real parameter count of the wrappers
    model = nn.Sequential(nn.Linear(128, 192), nn.Linear(64, 6), nn.Linear(16, 96))
    inj = L.inject_lora(model, 4, 4.0, [], names=["0", "1", "2"], kind="boft", block=32, stages=3)
    assert adapter_params([(192, 128), (6, 64), (96, 16)], "boft", block=32, stages=3) == sum(
        p.numel() for p in L.lora_parameters(inj))
    assert adapter_params(shapes[:2], "oft", block=32) == sum(o * L.oft_shape(o, 32)[1] for o, _ in shapes[:2])
    with pytest.raises(ValueError, match="network_type"):
        adapter_params(shapes, "no_such_kind")


# ---------------------------------------------------------------- files: soup, post-hoc EMA, loratest, race


def test_soup_and_post_hoc_ema_refuse_boft_files(tmp_path):
    from rulztrainer import posthoc_ema, soup

    torch.manual_seed(0)
    paths = []
    for i in range(2):
        m = _trained(L.LoRALinear(nn.Linear(32, 64), 4, 4.0, kind="boft", block=16, stages=2), seed=i)
        path = tmp_path / f"run_{(i + 1) * 100:06d}.safetensors"
        L.save_lora({"lin": m}, path, metadata={"ss_steps": (i + 1) * 100}, dtype="fp32")
        paths.append(path)
    with pytest.raises(ValueError, match="OFT, BOFT and DoRA"):
        soup.read_ingredient(paths[0])
    with pytest.raises(ValueError, match="BOFT"):
        posthoc_ema.make_ema(paths, tmp_path / "ema.safetensors", beta=0.9)


def test_loratest_reads_the_kind_block_and_stages_from_the_file(tmp_path):
    from rulztrainer import loratest

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 64), nn.Linear(64, 96))
    b = L.inject_lora(model, 4, 4.0, [], names=["0", "1"], kind="boft", block=32, stages=2)
    L.save_lora(b, tmp_path / "b.safetensors", dtype="fp32")
    o = L.inject_lora(nn.Sequential(nn.Linear(16, 64)), 4, 4.0, [], names=["0"], kind="oft", block=16)
    L.save_lora(o, tmp_path / "o.safetensors", dtype="fp32")
    k = L.inject_lora(nn.Sequential(nn.Linear(16, 64)), 4, 4.0, [], names=["0"], kind="lokr")
    L.save_lora(k, tmp_path / "k.safetensors", dtype="fp32")
    assert loratest.rotation_layout(tmp_path / "b.safetensors") == ("boft", 32, 2)
    assert loratest.rotation_layout(tmp_path / "o.safetensors") == ("oft", 16, 0)
    assert loratest.rotation_layout(tmp_path / "k.safetensors") is None
    # slots of another kind take the file's layout and read it back exactly
    fresh = nn.Sequential(nn.Linear(16, 64), nn.Linear(64, 96))
    slots = L.inject_lora(fresh, 4, 4.0, [], names=["0", "1"], kind="lora")
    kind, block, stages = loratest.rotation_layout(tmp_path / "b.safetensors")
    for m in slots.values():
        m.set_kind(kind, block=block, stages=stages)
    assert L.load_lora_weights(slots, tmp_path / "b.safetensors") == 2
    assert [tuple(m.oft_blocks.shape) for m in slots.values()] == [tuple(m.oft_blocks.shape) for m in b.values()]


def test_race_variants_build_boft_weights_and_swap_in():
    from rulztrainer import race

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 8))
    wrappers = L.inject_lora(model, 4, 4.0, [], names=["0", "2"], kind="lokr", factor=4)
    cfg = SimpleNamespace(lora_rank=4, lora_alpha=4.0, lora_dropout=0.0, network_type="boft", lokr_factor=4,
                          oft_block_size=16, oft_constraint=0.0, boft_stages=2, dora=True)
    v = race.Variant(0, "boft", cfg, {}, ["0", "2"])
    v.init_lora(wrappers, 3)
    assert not v.dora and v.label == "BOFT block 16, 2 stages"
    assert set(v.weights["0"]) == {"oft_blocks"} and v.weights["0"]["oft_blocks"].shape == (2, 4, 16, 16)
    race.swap_in(v, wrappers)
    assert wrappers["0"].kind == "boft" and wrappers["0"].stages == 2 and wrappers["0"].oft_blocks.shape == (2, 4, 16, 16)
    state = L.export_state_dict(v.view(), torch.float32)
    assert state["diffusion_model.0.oft_blocks"].shape == (2, 4, 16, 16) and float(state["diffusion_model.0.alpha"]) == 0.0
    x = torch.randn(2, 16)
    assert torch.allclose(model(x), model[2].base(torch.relu(model[0].base(x))), atol=1e-6)  # zero blocks: identity
    v.build_master()
    assert v.master["0"].adapter_params()["oft_blocks"].rz_block_stack is True
    assert "boft_stages" in race.ALLOWED


def test_records_from_before_boft_still_match_and_hashes_keep_for_other_adapters():
    from rulztrainer import measured, remoterender

    row = {"network_type": "lora", "lora_rank": 16, "lokr_factor": 8, "oft_block_size": 32, "dora": False,
           "optimizer": "adamw", "weight_average": False, "race": False, "step_gb": 10.0, "peak_gb": 10.0, "block_swap": 0}
    want = {**row, "boft_stages": 2}  # a row written before BOFT has no boft_stages
    kw = dict(vram=24.0, per_block_gb=0.4, max_swap=10, blocks=28, adapter_gb=0.0)
    assert measured.fit(row, want, **kw) is not None
    assert measured.fit(row, {**want, "network_type": "boft"}, **kw) is None  # another adapter: still no match
    assert measured.fit({**row, "network_type": "boft"}, {**want, "network_type": "boft", "boft_stages": 3}, **kw) is None
    # the recipe hash of a config that is not BOFT does not depend on the field at all
    files = {}
    cfg = {"network_type": "lora", "lora_rank": 16, "oft_block_size": 32}
    assert remoterender.recipe_hash(cfg, files) == remoterender.recipe_hash({**cfg, "boft_stages": 4}, files)
    bo = {**cfg, "network_type": "boft"}
    assert remoterender.recipe_hash({**bo, "boft_stages": 2}, files) != remoterender.recipe_hash({**bo, "boft_stages": 3}, files)
    assert "boft.py" in remoterender.RENDER_SOURCES and (remoterender.PACKAGE / "boft.py").is_file()


def test_boft_stages_counts_only_for_boft_in_the_tester_layout_and_the_records():
    from rulztrainer import loratest, measured

    # two plain LoRA files whose configs differ only in the unused boft_stages: the same layout
    lora_a = {"network_type": "lora", "lora_rank": 16, "boft_stages": 2}
    loratest._same([("a", lora_a), ("b", {**lora_a, "boft_stages": 3})], loratest.LAYOUT_KEYS, "layouts")
    # two BOFT files with different stages: refused, naming the setting
    bo = {"network_type": "boft", "oft_block_size": 32, "boft_stages": 2}
    with pytest.raises(loratest.SpecError, match="boft_stages"):
        loratest._same([("a", bo), ("b", {**bo, "boft_stages": 3})], loratest.LAYOUT_KEYS, "layouts")
    # the measured records: a LoRA run records the default whatever boft_stages says, a BOFT run its own stages
    assert measured.settings(TrainConfig(model_arch="krea2", boft_stages=3))["boft_stages"] == 2
    assert measured.settings(TrainConfig(model_arch="krea2", network_type="boft", boft_stages=3))["boft_stages"] == 3


def test_saved_metadata_names_boft_stages_only_for_a_boft_run():
    from rulztrainer.savemeta import public_config

    assert "boft_stages" not in public_config(TrainConfig(model_arch="krea2"))  # a LoRA file: the settings as before
    assert "boft_stages" not in public_config(TrainConfig(model_arch="krea2", network_type="oft"))
    assert public_config(TrainConfig(model_arch="krea2", network_type="boft", boft_stages=3))["boft_stages"] == 3


def test_race_rows_keep_dora_on_every_kind_but_the_rotations():
    from rulztrainer import race

    def variant(kind):
        cfg = SimpleNamespace(lora_rank=4, lora_alpha=4.0, lora_dropout=0.0, network_type=kind, lokr_factor=4,
                              oft_block_size=16, oft_constraint=0.0, boft_stages=2, dora=True)
        return race.Variant(0, kind, cfg, {}, ["0"])

    raced = [k for k in L.KINDS if k not in L.CONVERTED_KINDS]  # (a race refuses DeLoRA before any row is built)
    assert {k: variant(k).dora for k in raced} == {k: k not in ("oft", "boft", "oftlora", "oftlokr", "loralokr", "oftloralokr") for k in raced}
