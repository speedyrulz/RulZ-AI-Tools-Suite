"""LoHa and GLoRA (network_type loha / glora): the training forward against ComfyUI's merge of the saved keys (comfy/
weight_adapter loha.py, glora.py and base.py weight_decompose, reproduced below), identity at the start with gradients
to every factor, the factored and the built LoHa path, GLoRA on a quantized base, export keys and metadata, the
resume round trip, the square-layer shape rule, multipliers, DoRA, every refusal (soup, post-hoc EMA, extras, formats,
hull, rank) and a race variant that switches a wrapper lora -> loha -> glora -> lora."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import lora as L  # noqa: E402
from rulztrainer import lycoris_kinds as LY  # noqa: E402
from rulztrainer import quant as Q  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

EPS = torch.finfo(torch.float32).eps


def comfy_loha_diff(state: dict, key: str) -> torch.Tensor:
    """comfy/weight_adapter/loha.py calculate_weight: (w1a @ w1b) * (w2a @ w2b) x alpha / rank (no alpha: 1.0)."""
    w1a, w1b = state[f"{key}.hada_w1_a"].float(), state[f"{key}.hada_w1_b"].float()
    w2a, w2b = state[f"{key}.hada_w2_a"].float(), state[f"{key}.hada_w2_b"].float()
    alpha = state.get(f"{key}.alpha")
    scale = float(alpha) / w1b.shape[0] if alpha is not None else 1.0
    return ((w1a @ w1b) * (w2a @ w2b)) * scale


def comfy_glora_diff(state: dict, key: str, weight: torch.Tensor) -> torch.Tensor:
    """comfy/weight_adapter/glora.py calculate_weight, v = (a1, a2, b1, b2): the old / new layout decision from the
    shapes, then W a1 a2 + b1 b2 (new) or b2 b1 + W a2 a1 (old), times alpha / rank."""
    a1, a2 = state[f"{key}.a1.weight"].float(), state[f"{key}.a2.weight"].float()
    b1, b2 = state[f"{key}.b1.weight"].float(), state[f"{key}.b2.weight"].float()
    v = (a1, a2, b1, b2)
    old_glora = False
    rank = None
    if v[3].shape[1] == v[2].shape[0] == v[0].shape[0] == v[1].shape[1]:
        rank = v[0].shape[0]
        old_glora = True
    if v[3].shape[0] == v[2].shape[1] == v[0].shape[1] == v[1].shape[0]:
        if old_glora and v[1].shape[0] == weight.shape[0] and weight.shape[0] == weight.shape[1]:
            pass
        else:
            old_glora = False
            rank = v[1].shape[0]
    alpha = state.get(f"{key}.alpha")
    scale = float(alpha) / rank if alpha is not None else 1.0
    w = weight.float()
    if old_glora:
        diff = b2 @ b1 + (w @ a2) @ a1
    else:
        diff = (w @ a1) @ a2 + b1 @ b2
    return diff * scale


def comfy_merged_weight(state: dict, key: str, weight: torch.Tensor) -> torch.Tensor:
    """ComfyUI's merge of a LoHa / GLoRA layer at strength 1 (fp32), with weight_decompose when a dora_scale is saved:
    lora_diff times alpha / rank, W' = (W + diff) x dora_scale / ||W + diff|| per column (the input axis)."""
    w = weight.float().clone()
    diff = comfy_loha_diff(state, key) if f"{key}.hada_w1_a" in state else comfy_glora_diff(state, key, w)
    dora = state.get(f"{key}.dora_scale")
    if dora is None:
        return w + diff
    assert dora.shape[0] != w.shape[0]
    merged = w + diff
    return merged * (dora.float() / (merged.norm(dim=0, keepdim=True) + EPS))


def _trained(m, seed: int = 0, std: float = 0.1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for part, p in m.adapter_params().items():
            if part != "dora_scale":
                p.copy_(torch.randn(p.shape, generator=g) * std)
            else:
                p.add_(torch.randn(p.shape, generator=g) * 0.05)
    return m


def _quant_base(lin: nn.Linear):
    return Q.QuantLinear(Q.quantize_weight(lin.weight.data, "int8_convrot", group=64), lin.bias.data, torch.float32,
                         int8_matmul=False)


# ---------------------------------------------------------------- the math


def test_loha_update_matches_comfy_on_the_factored_and_the_built_path():
    torch.manual_seed(0)
    out_f, in_f, r = 40, 24, 3
    w1a, w1b, w2a, w2b = (torch.randn(out_f, r), torch.randn(r, in_f), torch.randn(out_f, r), torch.randn(r, in_f))
    x = torch.randn(2, 5, in_f)
    ref = x @ ((w1a @ w1b) * (w2a @ w2b)).t()  # ComfyUI's delta, unscaled
    assert LY.loha_factored(out_f, in_f, r) and not LY.loha_factored(out_f, in_f, 8)
    assert torch.allclose(LY.loha_update(x, w1a, w1b, w2a, w2b, factored=True), ref, atol=1e-3, rtol=1e-4)
    assert torch.allclose(LY.loha_update(x, w1a, w1b, w2a, w2b, factored=False), ref, atol=1e-3, rtol=1e-4)
    assert torch.allclose(LY.loha_update(x, w1a, w1b, w2a, w2b), ref, atol=1e-3, rtol=1e-4)  # picks by size


@pytest.mark.parametrize("rank", [3, 8])  # 9 * (64 + 48) < 64 * 48 (factored); 64 * 112 > 3072 (built)
@pytest.mark.parametrize("quant", [None, "int8_convrot"])
def test_loha_forward_is_comfys_merge(rank, quant):
    torch.manual_seed(0)
    lin = nn.Linear(48, 64)
    base = lin if quant is None else _quant_base(lin)
    m = _trained(L.LoRALinear(base, rank, 2.0, kind="loha"))
    assert m.kind == "loha" and m.scale == 2.0 / rank  # alpha / rank, as ComfyUI reads the .alpha key
    assert LY.loha_factored(64, 48, rank) == (rank == 3)
    x = torch.randn(5, 48)
    with torch.no_grad():
        ours = m(x)
    state = L.export_state_dict({"lin": m}, torch.float32, "comfy")
    ref = x @ comfy_merged_weight(state, "diffusion_model.lin", L.dense_weight(base)).t() + lin.bias
    assert torch.allclose(ours, ref, atol=1e-4, rtol=1e-4)


def test_loha_starts_at_zero_and_every_factor_gets_a_gradient():
    torch.manual_seed(0)
    base = nn.Linear(48, 64)
    x = torch.randn(3, 48)
    m = L.LoRALinear(base, 4, 4.0, kind="loha")
    assert list(m.adapter_params()) == ["loha_w1_a", "loha_w1_b", "loha_w2_a", "loha_w2_b"]
    assert m.lora_down.weight.numel() == 0 and m.lokr_w1.numel() == 0 and m.glora_a1.numel() == 0
    assert torch.equal(m(x), base(x))  # w2_a starts at zero: no delta
    assert m.loha_w2_a.abs().sum() == 0 and m.loha_w1_b.std() > 0.5 and 0.02 < m.loha_w1_a.std() < 0.3
    m(x).pow(2).sum().backward()
    assert m.loha_w2_a.grad.abs().sum() > 0  # the only factor with a gradient at step 0
    assert m.loha_w1_a.grad.abs().sum() == 0 and m.loha_w2_b.grad.abs().sum() == 0
    for rank in (3, 8):  # after a step all four, on the factored and on the built path
        n = _trained(L.LoRALinear(base, rank, float(rank), kind="loha"))
        n(x).pow(2).sum().backward()
        for part, p in n.adapter_params().items():
            assert p.grad is not None and p.grad.abs().sum() > 0, (rank, part)


@pytest.mark.parametrize("quant", [None, "int8_convrot"])
def test_glora_forward_is_the_merged_weight_and_works_on_a_quantized_base(quant):
    torch.manual_seed(0)
    lin = nn.Linear(128, 192)
    base = lin if quant is None else _quant_base(lin)
    m = _trained(L.LoRALinear(base, 8, 4.0, kind="glora"), std=0.05)
    assert m.kind == "glora" and m.scale == 0.5
    x = torch.randn(5, 128)
    with torch.no_grad():
        ours = m(x)
    w = L.dense_weight(base)
    s = 4.0 / 8
    merged = w + s * (w @ m.glora_a1 @ m.glora_a2 + m.glora_b1 @ m.glora_b2)
    assert torch.allclose(ours, x @ merged.t() + lin.bias, atol=1e-4, rtol=1e-4)
    assert torch.allclose(ours - base(x), x @ m.delta_weight().t(), atol=1e-4, rtol=1e-4)
    state = L.export_state_dict({"lin": m}, torch.float32, "comfy")
    ref = x @ comfy_merged_weight(state, "diffusion_model.lin", w).t() + lin.bias
    assert torch.allclose(ours, ref, atol=1e-4, rtol=1e-4)


def test_glora_starts_at_zero_and_every_factor_gets_a_gradient():
    torch.manual_seed(0)
    base = nn.Linear(48, 64)
    x = torch.randn(3, 48)
    m = L.LoRALinear(base, 4, 4.0, kind="glora")
    assert list(m.adapter_params()) == ["glora_a1", "glora_a2", "glora_b1", "glora_b2"]
    assert m.glora_a1.shape == (48, 4) and m.glora_a2.shape == (4, 48)
    assert m.glora_b1.shape == (64, 4) and m.glora_b2.shape == (4, 48)
    assert torch.equal(m(x), base(x)) and m.glora_a2.abs().sum() == 0 and m.glora_a1.abs().sum() > 0
    m(x).pow(2).sum().backward()
    assert m.glora_a2.grad.abs().sum() > 0 and m.glora_b2.grad.abs().sum() > 0  # a1 and b1 wait for a2 / b2
    n = _trained(L.LoRALinear(base, 4, 4.0, kind="glora"))
    n(x).pow(2).sum().backward()
    for part, p in n.adapter_params().items():
        assert p.grad is not None and p.grad.abs().sum() > 0, part


@pytest.mark.parametrize("kind", ["loha", "glora"])
def test_multiplier_zero_is_the_base_layer_and_half_halves_the_change(kind):
    torch.manual_seed(0)
    lin = nn.Linear(48, 64)
    base = _quant_base(lin)
    m = _trained(L.LoRALinear(base, 4, 4.0, kind=kind), std=0.05)
    x = torch.randn(3, 48)
    with torch.no_grad():
        full = m(x) - base(x)
        m.multiplier = 0.0
        assert torch.equal(m(x), base(x))
        m.multiplier = 0.5
        assert torch.allclose(m(x) - base(x), 0.5 * full, atol=1e-5, rtol=1e-4)
        m.multiplier = 1.0
    if kind == "glora":  # halving s halves the change exactly: W @ a1 @ a2 and b1 @ b2 are both linear in s
        s_half = L.LoRALinear(base, 4, 2.0, kind="glora")
        with torch.no_grad():
            for part, p in m.adapter_params().items():
                s_half.adapter_params()[part].copy_(p)
            assert torch.allclose(s_half(x) - base(x), 0.5 * full, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("kind", ["loha", "glora"])
@pytest.mark.parametrize("multiplier", [1.0, 0.5])
def test_dora_matches_comfys_weight_decompose(kind, multiplier):
    """DoRA on LoHa / GLoRA: the training forward is W + m (W' - W) for ComfyUI's weight_decompose of the saved keys."""
    torch.manual_seed(0)
    lin = nn.Linear(48, 64)
    base = lin
    m = L.LoRALinear(base, 4, 2.0, kind=kind, dora=True)
    assert list(m.adapter_params())[-1] == "dora_scale" and m.dora
    x = torch.randn(3, 48)
    assert torch.allclose(m(x), base(x), atol=1e-5)  # g = 1 with a zero change
    _trained(m, std=0.05)
    m.multiplier = multiplier
    with torch.no_grad():
        ours = m(x)
    state = L.export_state_dict({"lin": m}, torch.float32, "comfy")
    assert state["diffusion_model.lin.dora_scale"].shape == (1, 48)
    w = base.weight
    merged = comfy_merged_weight(state, "diffusion_model.lin", w)
    ref = x @ (w + multiplier * (merged - w)).t() + lin.bias
    assert torch.allclose(ours, ref, atol=1e-4, rtol=1e-4)
    m(x).pow(2).sum().backward()
    for part, p in m.adapter_params().items():
        assert p.grad is not None and p.grad.abs().sum() > 0, part


# ---------------------------------------------------------------- files


def _tiny_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(16, 24), nn.ReLU(), nn.Linear(24, 8))


@pytest.mark.parametrize("kind", ["loha", "glora"])
@pytest.mark.parametrize("dora", [False, True])
def test_export_keys_metadata_and_comfy_formula_on_the_saved_file(kind, dora, tmp_path):
    model = _tiny_model()
    inj = L.inject_lora(model, 3, 6.0, [], names=["0", "2"], kind=kind, dora=dora)
    _trained(inj["0"], 1)
    _trained(inj["2"], 2)
    path = tmp_path / "k.safetensors"
    L.save_lora(inj, path, fmt="comfy", dtype=torch.float32)
    state = load_file(str(path))
    suffix = ["hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b"] if kind == "loha" else \
        ["a1.weight", "a2.weight", "b1.weight", "b2.weight"]
    want = {f"diffusion_model.{n}.{p}" for n in ("0", "2") for p in suffix + ["alpha"] + (["dora_scale"] if dora else [])}
    assert set(state) == want and float(state["diffusion_model.0.alpha"]) == 6.0
    if kind == "loha":
        assert state["diffusion_model.0.hada_w1_a"].shape == (24, 3) and state["diffusion_model.0.hada_w1_b"].shape == (3, 16)
        assert state["diffusion_model.2.hada_w2_a"].shape == (8, 3) and state["diffusion_model.2.hada_w2_b"].shape == (3, 24)
    else:
        assert state["diffusion_model.0.a1.weight"].shape == (16, 3) and state["diffusion_model.0.a2.weight"].shape == (3, 16)
        assert state["diffusion_model.0.b1.weight"].shape == (24, 3) and state["diffusion_model.2.b1.weight"].shape == (8, 3)
        assert state["diffusion_model.2.b2.weight"].shape == (3, 24)
    with safe_open(str(path), "pt") as f:
        meta = f.metadata()
    args = __import__("json").loads(meta["ss_network_args"])
    assert meta["rulztrainer_network"] == kind and meta["ss_network_module"] == "lycoris.kohya"
    assert args["algo"] == kind and (args.get("dora_wd") is True) == dora
    # ComfyUI's merge of the saved file gives the trainer's merged weight, with and without alpha
    for name in ("0", "2"):
        w = L.dense_weight(inj[name].base)
        ours = w + inj[name].delta_weight()
        if dora:
            merged = ours
            ours = merged * (inj[name].dora_scale / (merged.norm(dim=0, keepdim=True) + EPS))
        assert torch.allclose(comfy_merged_weight(state, f"diffusion_model.{name}", w), ours.detach(), atol=1e-5)
        bare = {k: v for k, v in state.items() if not k.endswith(".alpha")}  # no alpha key: scale 1
        no_alpha = comfy_loha_diff(bare, f"diffusion_model.{name}") if kind == "loha" else \
            comfy_glora_diff(bare, f"diffusion_model.{name}", w)
        with_alpha = comfy_loha_diff(state, f"diffusion_model.{name}") if kind == "loha" else \
            comfy_glora_diff(state, f"diffusion_model.{name}", w)
        assert torch.allclose(with_alpha, no_alpha * (6.0 / 3), atol=1e-5)
    # the peft stems ComfyUI maps for Krea 2; the folded / comfy_ab layouts write the same keys as LoKr does
    for fmt, prefix in (("peft", "transformer."), ("folded", "diffusion_model."), ("comfy_ab", "diffusion_model.")):
        L.save_lora(inj, tmp_path / f"{fmt}.safetensors", fmt=fmt, dtype=torch.float32)
        keys = set(load_file(str(tmp_path / f"{fmt}.safetensors")))
        assert f"{prefix}0.alpha" in keys and f"{prefix}0.{suffix[0]}" in keys
        assert not any(k.endswith(("lora_A.weight", "lora_B.weight")) for k in keys)
    with safe_open(str(tmp_path / "peft.safetensors"), "pt") as f:
        assert "lora_adapter_metadata" not in (f.metadata() or {})
    assert L.file_module_names(path) == {"0", "2"}


@pytest.mark.parametrize("kind", ["loha", "glora"])
@pytest.mark.parametrize("dora", [False, True])
def test_resume_loads_the_state_file_back_exactly(kind, dora, tmp_path):
    model = _tiny_model()
    inj = L.inject_lora(model, 3, 6.0, [], names=["0", "2"], kind=kind, dora=dora)
    _trained(inj["0"], 1)
    _trained(inj["2"], 2)
    path = tmp_path / "lora.safetensors"  # the state folder's file: fp32
    L.save_lora(inj, path, fmt="comfy", dtype="fp32")
    model2 = _tiny_model()
    inj2 = L.inject_lora(model2, 3, 3.0, [], names=["0", "2"], kind=kind, dora=dora)  # another alpha: the file's wins
    assert L.load_lora_weights(inj2, path) == 2
    for name in inj:
        for part, p in inj[name].adapter_params().items():
            assert torch.equal(inj2[name].adapter_params()[part], p), (name, part)
        assert inj2[name].alpha == 6.0 and inj2[name].scale == 2.0
    x = torch.randn(4, 16)
    assert torch.equal(model(x), model2(x))
    inj3 = L.inject_lora(_tiny_model(), 4, 6.0, [], names=["0", "2"], kind=kind, dora=dora)
    with pytest.raises(ValueError, match="shape mismatch"):
        L.load_lora_weights(inj3, path)  # another rank
    # a LoRA file read into a LoHa / GLoRA slot loads nothing (the runplan refuses the resume before that)
    L.save_lora(L.inject_lora(_tiny_model(), 3, 6.0, [], names=["0", "2"], kind="lora"), tmp_path / "l.safetensors",
                dtype="fp32")
    assert L.load_lora_weights(inj3, tmp_path / "l.safetensors") == 0


def test_mirror_between_kinds_ema_noise_and_param_groups():
    from rulztrainer import weightnoise
    from rulztrainer.ema import LoraEMA

    a, b = _tiny_model(), _tiny_model()
    ia = L.inject_lora(a, 3, 6.0, [], names=["0", "2"], kind="loha")
    ib = L.inject_lora(b, 3, 3.0, [], names=["0", "2"], kind="lora")
    _trained(ia["0"])
    L.mirror_lora(ia, ib)
    assert ib["0"].kind == "loha" and ib["0"].scale == 2.0 and ib["0"].lora_up.weight.numel() == 0
    x = torch.randn(2, 16)
    assert torch.allclose(a(x), b(x), atol=1e-6)
    ema = LoraEMA(ia, 0.9)
    assert ema.keys == [f"{n}.{p}" for n in ("0", "2") for p in LY.PARTS["loha"]]
    assert weightnoise.adapter_tensors(ia) and len(weightnoise.adapter_tensors(ia)) == 8
    groups = L.lora_param_groups(ia, 1e-3, plus_ratio=16.0)  # LoRA+ is LoRA's: one plain group
    assert [g["name"] for g in groups] == ["lora"] and len(groups[0]["params"]) == 8 and groups[0]["lr"] == 1e-3
    assert L.lora_pairs(ia) == []
    with L.switched_off([ia], ["0"]):
        assert torch.equal(a(x), a(x)) and ia["0"].multiplier == 0.0
    assert ia["0"].multiplier == 1.0
    state = L.lora_state(ia)
    snap = L.lora_snapshots(state)
    fresh = L.inject_lora(_tiny_model(), 3, 6.0, [], names=["0", "2"], kind="glora")
    L.mirror_lora(snap, fresh)  # lora_state / snapshot round trip into another kind
    assert fresh["0"].kind == "loha" and torch.equal(fresh["0"].loha_w1_a, ia["0"].loha_w1_a)


# ---------------------------------------------------------------- ComfyUI's shape rule, the rank limit


def test_a_square_layer_is_read_as_the_new_layout_unless_rank_equals_its_size():
    torch.manual_seed(0)
    base = nn.Linear(32, 32)
    m = _trained(L.LoRALinear(base, 4, 4.0, kind="glora"))  # in == out, rank 4
    state = L.export_state_dict({"sq": m}, torch.float32, "comfy")
    parts = [state[f"diffusion_model.sq.{k}"] for k in ("a1.weight", "a2.weight", "b1.weight", "b2.weight")]
    assert LY.comfy_glora_is_new_layout(*parts, base.weight.shape)
    # ComfyUI's own decision (copied above) lands on the new layout: its result is the trainer's delta
    assert torch.allclose(comfy_glora_diff(state, "diffusion_model.sq", base.weight), m.delta_weight(), atol=1e-5)
    # the rule does discriminate: rank == size on a square layer is the old layout (a different change), so refused
    old = [torch.randn(32, 32) for _ in range(4)]
    assert not LY.comfy_glora_is_new_layout(*old, (32, 32))
    old_state = {f"sq.{k}": v for k, v in zip(("a1.weight", "a2.weight", "b1.weight", "b2.weight"), old)}
    assert not torch.allclose(comfy_glora_diff(old_state, "sq", base.weight),
                              (base.weight @ old[0] @ old[1] + old[2] @ old[3]), atol=1e-3)
    assert LY.comfy_glora_is_new_layout(*old, (64, 32))  # not square: new
    for bad in (32, 33):
        with pytest.raises(ValueError, match="GLoRA rank"):
            L.LoRALinear(base, bad, 4.0, kind="glora")
    with pytest.raises(ValueError, match=r"GLoRA rank 8 .*64 x 8 \(0\)"):  # the module's name is in the message
        L.inject_lora(nn.Sequential(nn.Linear(8, 64)), 8, 8.0, [], names=["0"], kind="glora")
    L.LoRALinear(base, 31, 31.0, kind="glora")  # one below the size is fine
    L.LoRALinear(base, 32, 32.0, kind="loha")  # LoHa has no such limit


# ---------------------------------------------------------------- refusals and the other readers


def _loha_file(path, alpha=4.0, rank=3):
    torch.manual_seed(1)
    save_file({"diffusion_model.0.hada_w1_a": torch.randn(24, rank) * 0.2, "diffusion_model.0.hada_w1_b": torch.randn(rank, 16),
               "diffusion_model.0.hada_w2_a": torch.randn(24, rank) * 0.2, "diffusion_model.0.hada_w2_b": torch.randn(rank, 16),
               "diffusion_model.0.alpha": torch.tensor(alpha)}, str(path))
    return load_file(str(path))


def test_a_loha_file_is_a_sampling_extra_equal_to_the_merged_weight(tmp_path):
    state = _loha_file(tmp_path / "extra.safetensors")
    merged = _tiny_model()
    with torch.no_grad():
        merged[0].weight += 0.5 * comfy_loha_diff(state, "diffusion_model.0")
    model = _tiny_model()
    assert L.attach_extra_lora(model, str(tmp_path / "extra.safetensors"), 0.5) == 1
    L.set_extras_enabled(model, True)
    x = torch.randn(3, 16)
    assert torch.allclose(model(x), merged(x), atol=1e-4)
    # the built path (a rank high enough that r^2 (out + in) >= out * in) is the same change
    big = _loha_file(tmp_path / "big.safetensors", alpha=12.0, rank=12)
    assert not LY.loha_factored(24, 16, 12)
    kind, first, second, scale = L.parse_comfy_lora(big)["0"]
    assert kind == "lokr" and torch.allclose(torch.kron(first, second) * scale, comfy_loha_diff(big, "diffusion_model.0"), atol=1e-4)


def test_glora_and_tucker_files_are_refused_or_named(tmp_path, caplog):
    import logging

    model = _tiny_model()
    glora = {f"diffusion_model.0.{k}": v for k, v in zip(
        ("a1.weight", "a2.weight", "b1.weight", "b2.weight"),
        (torch.randn(16, 2), torch.randn(2, 16), torch.randn(24, 2), torch.randn(2, 16)))}
    glora["diffusion_model.0.alpha"] = torch.tensor(2.0)
    save_file(glora, str(tmp_path / "g.safetensors"))
    with pytest.raises(ValueError, match="GLoRA.*base weights"):
        L.attach_extra_lora(model, str(tmp_path / "g.safetensors"), 1.0)
    with pytest.raises(ValueError, match="GLoRA"):
        L.attach_training_adapter(model, str(tmp_path / "g.safetensors"), 1.0)
    from rulztrainer import posthoc_ema, soup

    with pytest.raises(ValueError, match="g.safetensors: a GLoRA change"):
        soup.read_ingredient(tmp_path / "g.safetensors")
    with pytest.raises(ValueError, match="GLoRA"):
        soup.make_soup([tmp_path / "g.safetensors", tmp_path / "g.safetensors"], tmp_path / "o.safetensors")
    for name in ("g_000010", "g_000020"):  # post-hoc EMA reads through soup.read_ingredient
        save_file(glora, str(tmp_path / f"{name}.safetensors"))
    with pytest.raises(ValueError, match="GLoRA"):
        posthoc_ema.make_ema([tmp_path / "g_000010.safetensors", tmp_path / "g_000020.safetensors"], tmp_path / "e.safetensors")
    # Tucker LoHa and a partial one: named in the warning, never applied
    path = tmp_path / "t.safetensors"
    save_file({"diffusion_model.0.hada_w1_a": torch.zeros(24, 2), "diffusion_model.0.hada_w1_b": torch.zeros(2, 16),
               "diffusion_model.0.hada_w2_a": torch.zeros(24, 2), "diffusion_model.0.hada_w2_b": torch.zeros(2, 16),
               "diffusion_model.0.hada_t1": torch.zeros(2, 2, 1, 1), "diffusion_model.0.hada_t2": torch.zeros(2, 2, 1, 1),
               "diffusion_model.0.alpha": torch.tensor(2.0)}, str(path))
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        assert L.attach_extra_lora(model, str(path), 1.0) == 0
    assert "Tucker" in caplog.text and "hada_t1" in caplog.text


def test_loha_files_can_be_souped_and_post_hoc_averaged(tmp_path):
    from rulztrainer import posthoc_ema, soup

    a = _loha_file(tmp_path / "a_000010.safetensors")
    torch.manual_seed(5)
    save_file({k: (v * 0.5 if "w1_a" in k else v) for k, v in a.items()}, str(tmp_path / "a_000020.safetensors"))
    report = soup.make_soup([tmp_path / "a_000010.safetensors", tmp_path / "a_000020.safetensors"],
                            tmp_path / "soup.safetensors", rank=0)
    assert report["layers"] == 1
    got = load_file(str(tmp_path / "soup.safetensors"))
    entry = soup.read_ingredient(tmp_path / "soup.safetensors")["0"]
    want = 0.5 * (comfy_loha_diff(a, "diffusion_model.0")
                  + comfy_loha_diff(load_file(str(tmp_path / "a_000020.safetensors")), "diffusion_model.0"))
    assert any(k.endswith("lora_down.weight") for k in got)
    assert torch.allclose(soup.delta_of(entry), want, atol=1e-2, rtol=1e-2)  # bf16 on the way out
    out = posthoc_ema.make_ema([tmp_path / "a_000010.safetensors", tmp_path / "a_000020.safetensors"],
                               tmp_path / "ema.safetensors", beta=0.5)
    assert out["layers"] == 1


def test_refusals_in_formats_config_and_the_lora_tester():
    base = nn.Linear(32, 64)
    for kind in ("loha", "glora"):
        m = L.LoRALinear(base, 4, 4.0, kind=kind)
        with pytest.raises(ValueError, match="Kohya export supports only plain LoRA"):
            L.export_state_dict({"unet.x": m}, torch.float32, "kohya")
        TrainConfig(network_type=kind, lora_rank=8).validate()
        TrainConfig(network_type=kind, dora=True).validate()  # DoRA is supported on both
        with pytest.raises(ValueError, match="hull"):
            TrainConfig(network_type=kind, optimizer="hull").validate()
        with pytest.raises(ValueError, match="dora"):
            TrainConfig(network_type="oft", dora=True).validate()
    from rulztrainer import config as C
    from rulztrainer import runplan

    assert C.alpha_scaled_lora(TrainConfig(network_type="loha")) and C.alpha_scaled_lora(TrainConfig(network_type="glora"))
    assert not C.alpha_scaled_lora(TrainConfig(network_type="lokr"))
    assert C.alpha_scale_reason(TrainConfig(network_type="loha", lora_alpha=8.0)) == ""
    assert "LoHa" in C.alpha_scale_reason(TrainConfig(network_type="lokr"))
    shapes = [(64, 32), (32, 64)]
    assert runplan.adapter_params(shapes, "loha", rank=4) == 2 * 4 * 96 * 2
    assert runplan.adapter_params(shapes, "glora", rank=4) == 4 * 2 * 32 + 4 * 96 + 4 * 2 * 64 + 4 * 96
    assert runplan.adapter_params(shapes, "loha", rank=4, dora=True) == 2 * 4 * 96 * 2 + 32 + 64
    assert L.adapter_label("loha", 8, 8.0) == "LoHa rank 8, alpha 8" and L.adapter_label("glora", 8, 4.0, dora=True) \
        == "GLoRA rank 8, alpha 4 + DoRA"
    assert runplan.resume_identity(TrainConfig(network_type="loha"), TrainConfig(network_type="lora"))[0]


# ---------------------------------------------------------------- a race switching the wrapper's kind


def test_race_variant_switches_a_wrapper_lora_loha_glora_lora():
    from rulztrainer import race

    model = _tiny_model()
    wrappers = L.inject_lora(model, 4, 4.0, [], names=["0", "2"], kind="lora")

    def cfg(kind, rank=4, alpha=4.0):
        return SimpleNamespace(lora_rank=rank, lora_alpha=alpha, lora_dropout=0.0, network_type=kind, lokr_factor=8)

    v_lora = race.Variant(0, "lora", cfg("lora"), {}, ["0", "2"])
    v_loha = race.Variant(1, "loha", cfg("loha", 3, 6.0), {}, ["0"])
    v_glora = race.Variant(2, "glora", cfg("glora", 2, 1.0), {}, ["0", "2"])
    for v in (v_lora, v_loha, v_glora):
        v.init_lora(wrappers, 1)
    assert set(v_loha.weights["0"]) == set(LY.PARTS["loha"]) and v_loha.weights["0"]["loha_w1_a"].shape == (24, 3)
    assert v_loha.scale == 2.0 and v_glora.scale == 0.5 and v_lora.scale == 1.0
    assert v_loha.label == "LoHa rank 3, alpha 6" and v_loha.n_weights == 2 * 3 * (16 + 24)
    race.swap_in(v_loha, wrappers)
    w0 = wrappers["0"]
    assert w0.kind == "loha" and w0.trainable and w0.scale == 2.0 and w0.lora_down.weight.numel() == 0
    assert not wrappers["2"].trainable and all(p.numel() == 0 for p in wrappers["2"].adapter_params().values())
    with torch.no_grad():
        w0.loha_w2_a.fill_(0.25)
    race.swap_out(v_loha, wrappers)
    assert torch.all(v_loha.weights["0"]["loha_w2_a"] == 0.25)
    race.swap_in(v_glora, wrappers)
    assert w0.kind == "glora" and w0.scale == 0.5 and w0.loha_w1_a.numel() == 0 and w0.glora_a1.shape == (16, 2)
    assert wrappers["2"].trainable and wrappers["2"].kind == "glora"
    x = torch.randn(2, 16)
    with torch.no_grad():
        assert torch.equal(model(x), _tiny_model()(x))  # a zero GLoRA change
    race.swap_in(v_lora, wrappers)
    assert w0.kind == "lora" and w0.lora_down.weight.shape == (4, 16) and w0.glora_a1.numel() == 0 and w0.scale == 1.0
    view = v_glora.view()
    state = L.export_state_dict(view, torch.float32, "comfy")
    assert set(state) == {f"diffusion_model.{n}.{k}" for n in ("0", "2")
                          for k in ("a1.weight", "a2.weight", "b1.weight", "b2.weight", "alpha")}
    assert float(state["diffusion_model.0.alpha"]) == 1.0


def test_a_loha_training_adapter_is_read_whole_and_a_peft_loha_file_stays_peft(tmp_path):
    # a training adapter applies every LoHa layer, also one where the built change is cheaper (rank 12 on 24 x 16)
    big = _loha_file(tmp_path / "big.safetensors", alpha=12.0, rank=12)
    assert not LY.loha_factored(24, 16, 12)
    merged = _tiny_model()
    with torch.no_grad():
        merged[0].weight += comfy_loha_diff(big, "diffusion_model.0")
    model = _tiny_model()
    assert L.attach_training_adapter(model, str(tmp_path / "big.safetensors"), 1.0) == 1
    x = torch.randn(3, 16)
    with torch.no_grad():
        assert torch.allclose(model(x), merged(x), atol=1e-4)
    # a LoHa / GLoRA saved in the PEFT layout is found as peft (soup and post-hoc EMA write their result that way)
    for kind in ("loha", "glora"):
        inj = L.inject_lora(_tiny_model(), 3, 6.0, [], names=["0", "2"], kind=kind)
        _trained(inj["0"], 1)
        _trained(inj["2"], 2)
        for fmt in ("peft", "comfy"):
            path = tmp_path / f"{kind}_{fmt}.safetensors"
            L.save_lora(inj, path, fmt=fmt, dtype=torch.float32)
            assert L.file_format(path) == fmt, (kind, fmt)


def test_the_lora_tester_renders_a_loha_file_and_a_loha_soup(tmp_path):
    """LocalRunner.use reads a LoHa file, and a soup of LoHa files (saved as a plain LoRA), as LoRA / LoKr entries into
    slots built from the LoHa config, so both render their exact change (layer 0 as a rank-9 LoRA, layer 2 built)."""
    import io

    from rulztrainer import loratest as T

    names = ["0", "2"]
    inj = L.inject_lora(_tiny_model(), 3, 6.0, [], names=names, kind="loha")
    _trained(inj["0"], 1)
    _trained(inj["2"], 2)
    L.save_lora(inj, tmp_path / "a.safetensors", fmt="comfy", dtype=torch.float32)
    want = {n: inj[n].delta_weight() for n in names}
    cfg = {"network_type": "loha", "lora_rank": 3, "lora_alpha": 6.0}
    slots = L.inject_lora(_tiny_model(), 3, 6.0, [], names=names, kind="loha")  # the Renderer's slots
    got = []

    class MirrorRenderer:
        injected = slots

        def render(self, jobs, payload):
            L.mirror_lora(L.lora_snapshots(torch.load(io.BytesIO(payload), weights_only=True)), slots)
            got.append({n: slots[n].delta_weight() for n in names})
            return [], 0.0

    r = T.LocalRunner.__new__(T.LocalRunner)
    r.renderer, r.gpus, r.payload = MirrorRenderer(), ["x"], b""
    r.use(tmp_path / "a.safetensors", cfg)
    r.render([], 1.0)
    soup = tmp_path / "soup.safetensors"
    T.cook_soup([tmp_path / "a.safetensors", tmp_path / "a.safetensors"], soup, [1.0, 1.0], cfg)  # rank 3^2
    r.use(soup, cfg)
    r.render([], 1.0)
    for i, label in enumerate(("file", "soup")):
        for n in names:
            assert torch.allclose(got[i][n], want[n], atol=2e-2, rtol=2e-2), (label, n)  # (the soup is saved in bf16)


def test_the_wizard_shows_rank_and_alpha_for_loha_and_glora():
    """The Wizard's Rank and Alpha settings show for every adapter that uses them (before 4.62.1 only plain LoRA did).
    DeLoRA, PSOFT and HRA have a rank but no alpha (DeLoRA has lambda instead). The DoRA switch shows for exactly the
    kinds the trainer lets take DoRA (lora.DORA_KINDS), checked over every kind so a new one cannot drift."""
    webui = pytest.importorskip("webui")
    wz = webui.Wizard.__new__(webui.Wizard)
    for kind, finetune, rank, alpha in (("lora", False, True, True), ("loha", False, True, True),
                                        ("glora", False, True, True), ("delora", False, True, False),
                                        ("psoft", False, True, False), ("hra", False, True, False),
                                        ("lokr", False, False, False), ("oft", False, False, False),
                                        ("boft", False, False, False), ("loha", True, False, False)):
        wz.w = {"finetune": SimpleNamespace(value=finetune), "network_type": SimpleNamespace(value=kind)}
        assert (wz.uses_rank(), wz.uses_alpha()) == (rank, alpha), (kind, finetune)
    dora = next(ex for ex in webui.EXPERIMENTS if ex["key"] == "dora")  # the Wizard's DoRA switch
    for kind in L.KINDS:
        wz.w = {"network_type": SimpleNamespace(value=kind)}
        assert bool(dora["when"](wz)) is (kind in L.DORA_KINDS), kind
