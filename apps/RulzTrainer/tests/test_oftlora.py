"""OFT + LoRA (network_type oftlora): the forward against an independent reference, the one-file export under rz_oft. /
rz_lora. prefixes in every format, the exact round trip (alpha != rank, a non-zero bias), key sniffing, the optimizer
groups and the rotation lr ratio, every refusal, weight noise, a race swapping lora / oftlora / oft on one layer, and
the config. CPU only."""
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import lora as L  # noqa: E402
from rulztrainer import loratest, soup, weightnoise  # noqa: E402
from rulztrainer.config import TrainConfig, alpha_lr_factor  # noqa: E402

RANK, ALPHA, BLOCK = 4, 8.0, 8


def _layer(constraint=0.0, seed=0, in_f=24, out_f=16, rank=RANK, alpha=ALPHA, block=BLOCK):
    torch.manual_seed(seed)
    base = nn.Linear(in_f, out_f, bias=True)
    with torch.no_grad():
        base.bias.normal_(0, 1.0)  # a non-zero bias: the rotation must act on the output without it
    for p in base.parameters():
        p.requires_grad_(False)
    m = L.LoRALinear(base, rank, alpha, kind="oftlora", block=block, constraint=constraint)
    with torch.no_grad():
        m.oft_blocks.normal_(0, 0.3)
        m.lora_down.weight.normal_()
        m.lora_up.weight.normal_()
    return m


def _reference(m, x, mult):
    base = m.base
    y = x @ base.weight.T + base.bias
    yb = y - base.bias
    R = L.oft_rotation(m.oft_blocks, m.constraint)
    n, b = R.shape[:2]
    rot = (R - torch.eye(b)) * mult
    d = torch.einsum("knm,...kn->...km", rot, yb.reshape(*yb.shape[:-1], n, b)).reshape(y.shape)
    return y + d + mult * (m.alpha / m.rank) * (x @ m.lora_down.weight.T @ m.lora_up.weight.T)


def _fresh_like(m, seed=99):
    """A new oftlora layer on the same frozen base with other adapter values (what a resume loads into)."""
    new = L.LoRALinear(m.base, m.rank, m.alpha, kind="oftlora", block=m.block, constraint=m.constraint)
    torch.manual_seed(seed)
    with torch.no_grad():
        new.oft_blocks.normal_(0, 0.5)
        new.lora_down.weight.normal_()
        new.lora_up.weight.normal_()
    return new


# ------------------------------------------------------------------ forward

@pytest.mark.parametrize("constraint", [0.0, 0.05])
@pytest.mark.parametrize("mult", [1.0, 0.5])
def test_forward_matches_the_reference(constraint, mult):
    m = _layer(constraint)
    m.multiplier = mult
    x = torch.randn(3, 5, 24)
    assert m.scale == ALPHA / RANK
    assert (m(x) - _reference(m, x, mult)).abs().max().item() < 1e-5


def test_forward_in_bf16_stays_close():
    m = _layer().to(torch.bfloat16)
    x = torch.randn(2, 4, 24)
    out = m(x.to(torch.bfloat16)).float()
    ref = _reference(_layer(), x, 1.0)
    assert (out - ref).abs().max().item() < 0.5  # bf16 rounding only, not a different formula


def test_identity_at_init_and_parts():
    base = nn.Linear(24, 16)
    m = L.LoRALinear(base, RANK, ALPHA, kind="oftlora", block=BLOCK)
    x = torch.randn(2, 24)
    assert torch.allclose(m(x), base(x), atol=1e-6)  # rotation identity, lora_up zero
    assert set(m.adapter_params()) == {"oft_blocks", "lora_down", "lora_up"}
    assert L.PARTS["oftlora"] == ("oft_blocks", "lora_down", "lora_up")
    assert "oftlora" in L.SCALED_KINDS and "oftlora" not in L.ROTATION_KINDS
    assert "oftlora" not in L.DORA_KINDS and "oftlora" not in L.CONVERTED_KINDS


def test_delta_weight_raises():
    with pytest.raises(ValueError, match="no delta_weight"):
        _layer().delta_weight()


# ------------------------------------------------------------------ export and round trip

@pytest.mark.parametrize("fmt", ["comfy", "peft", "folded", "comfy_ab"])
def test_export_is_prefixed_only(fmt):
    sd = L.export_state_dict({"blk": _layer()}, torch.float32, fmt)
    assert sd and all(k.startswith(("rz_oft.", "rz_lora.")) for k in sd)
    oft = {k[len("rz_oft."):] for k in sd if k.startswith("rz_oft.")}
    plain_oft = L.export_state_dict({"blk": _plain("oft")}, torch.float32, fmt)
    assert oft == set(plain_oft)
    lora = {k[len("rz_lora."):] for k in sd if k.startswith("rz_lora.")}
    assert lora == set(L.export_state_dict({"blk": _plain("lora")}, torch.float32, fmt))


def _plain(kind):
    base = nn.Linear(24, 16)
    return L.LoRALinear(base, RANK, ALPHA, kind=kind, block=BLOCK)


def test_kohya_is_refused():
    with pytest.raises(ValueError, match="kohya"):
        L.export_state_dict({"blk": _layer()}, torch.float32, "kohya")


def test_export_values_are_the_two_plain_exports():
    m = _layer(0.05)
    sd = L.export_state_dict({"blk": m}, torch.float32, "comfy")
    key = "rz_oft.diffusion_model.blk.oft_blocks"
    assert torch.equal(sd[key], m.oft_blocks.detach())
    assert torch.equal(sd["rz_lora.diffusion_model.blk.lora_down.weight"], m.lora_down.weight.detach())
    assert torch.equal(sd["rz_lora.diffusion_model.blk.lora_up.weight"], m.lora_up.weight.detach())
    assert sd["rz_lora.diffusion_model.blk.alpha"].item() == ALPHA  # LoRA's alpha, not the COFT cap
    assert abs(sd["rz_oft.diffusion_model.blk.alpha"].item() - 0.05) < 1e-7  # the COFT cap rides on the OFT half


@pytest.mark.parametrize("fmt", ["comfy", "peft", "folded", "comfy_ab"])
@pytest.mark.parametrize("constraint", [0.0, 0.05])
def test_save_load_round_trip_is_exact_in_fp32(tmp_path, fmt, constraint):
    m = _layer(constraint)
    path = tmp_path / "x.safetensors"
    L.save_lora({"blk": m}, path, dtype=torch.float32, fmt=fmt)
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata()
        keys = list(f.keys())
    assert meta["rulztrainer_network"] == "oftlora" and meta["rulztrainer_oftlora_layout"] == "1"
    assert "lora_adapter_metadata" not in meta
    assert all(k.startswith(("rz_oft.", "rz_lora.")) for k in keys)
    new = _fresh_like(m)
    assert L.load_lora_weights({"blk": new}, path) == 1
    x = torch.randn(3, 5, 24)
    assert (new(x) - m(x)).abs().max().item() < 1e-5
    assert torch.allclose(new.oft_blocks, m.oft_blocks, atol=1e-7)
    assert torch.allclose(new.lora_down.weight, m.lora_down.weight, atol=1e-6)
    assert torch.allclose(new.lora_up.weight, m.lora_up.weight, atol=1e-5)


def test_round_trip_in_bf16_is_close(tmp_path):
    m = _layer()
    path = tmp_path / "x.safetensors"
    L.save_lora({"blk": m}, path, dtype=torch.bfloat16, fmt="comfy")
    new = _fresh_like(m)
    L.load_lora_weights({"blk": new}, path)
    x = torch.randn(2, 4, 24)
    assert (new(x) - m(x)).abs().max().item() < 0.5


def test_key_sniffing(tmp_path):
    m = _layer()
    for fmt in ("comfy", "peft", "folded", "comfy_ab"):
        path = tmp_path / f"{fmt}.safetensors"
        L.save_lora({"blk": m}, path, dtype=torch.float32, fmt=fmt)
        assert L.file_format(path) == fmt
        assert L.file_module_names(path) == L.file_module_names(path)
        assert not any(n.startswith(("rz_oft.", "rz_lora.")) for n in L.file_module_names(path))
        kind, block, stages = loratest.rotation_layout(path)
        assert (kind, block, stages) == ("oftlora", BLOCK, 0)
    state = load_file(str(tmp_path / "comfy.safetensors"))
    kind, halves = L.split_combined(state, "p")
    oft, lora = halves["oft"], halves["lora"]
    assert kind == "oftlora" and set(halves) == {"oft", "lora"}
    assert set(oft) == {"diffusion_model.blk.oft_blocks"} or all("oft_blocks" in k or k.endswith("alpha") for k in oft)
    assert any("lora_down" in k for k in lora)
    assert L.split_combined(lora) is None  # a plain file is no OFT + LoRA file


# ------------------------------------------------------------------ loading refusals

def test_plain_file_into_oftlora_and_back(tmp_path):
    plain = {"blk": _plain("lora")}
    p = tmp_path / "plain.safetensors"
    L.save_lora(plain, p, dtype=torch.float32)
    with pytest.raises(ValueError):
        L.load_lora_weights({"blk": _layer()}, p)
    both = tmp_path / "both.safetensors"
    L.save_lora({"blk": _layer()}, both, dtype=torch.float32)
    with pytest.raises(ValueError, match="OFT \\+ LoRA"):
        L.load_lora_weights({"blk": _plain("lora")}, both)


def test_a_missing_half_is_refused(tmp_path):
    both = tmp_path / "both.safetensors"
    L.save_lora({"blk": _layer()}, both, dtype=torch.float32)
    state = load_file(str(both))
    only_lora = {k: v for k, v in state.items() if k.startswith("rz_lora.")}
    p = tmp_path / "half.safetensors"
    save_file(only_lora, str(p), metadata={"rulztrainer_network": "oftlora", "rulztrainer_oftlora_layout": "1"})
    with pytest.raises(ValueError, match="both halves"):
        L.load_lora_weights({"blk": _layer()}, p)
    mixed = dict(state)
    mixed["stray.weight"] = torch.zeros(1)
    p2 = tmp_path / "mixed.safetensors"
    save_file(mixed, str(p2))
    with pytest.raises(ValueError, match="without"):
        L.load_lora_weights({"blk": _layer()}, p2)


def test_extra_lora_and_training_adapter_refuse_the_file(tmp_path):
    both = tmp_path / "both.safetensors"
    L.save_lora({"blk": _layer()}, both, dtype=torch.float32)
    model = nn.Sequential()
    model.add_module("blk", nn.Linear(24, 16))
    with pytest.raises(ValueError, match="OFT \\+ LoRA file"):
        L.attach_extra_lora(model, str(both))
    with pytest.raises(ValueError, match="OFT \\+ LoRA file"):
        L.attach_training_adapter(model, str(both))


def test_soup_and_post_hoc_ema_refuse(tmp_path):
    both = tmp_path / "both.safetensors"
    L.save_lora({"blk": _layer()}, both, dtype=torch.float32)
    with pytest.raises(ValueError, match="OFT \\+ LoRA"):
        soup.read_ingredient(both)
    from rulztrainer import intruders, posthoc_ema
    with pytest.raises(Exception, match="OFT \\+ LoRA"):
        intruders.check_file(both)
    with pytest.raises(ValueError, match="OFT \\+ LoRA"):
        posthoc_ema.make_ema([both, both], tmp_path / "out.safetensors")


# ------------------------------------------------------------------ optimizer groups

def _groups(injected, lr=1e-3, **kw):
    return {g["name"]: g for g in L.lora_param_groups(injected, lr, **kw)}


def test_groups_follow_the_ratio_and_lora_plus():
    inj = {"blk": _layer()}
    g = L.lora_param_groups(inj, 1e-3)
    assert {round(x["lr"], 9) for x in g} == {1e-3}  # ratio 1: one rate for everything
    g = L.lora_param_groups(inj, 1e-3, oft_ratio=0.25)
    by = {x["name"]: x for x in g}
    assert abs(by["oft"]["lr"] - 2.5e-4) < 1e-12
    n_oft = sum(p.numel() for p in by["oft"]["params"])
    assert n_oft == inj["blk"].oft_blocks.numel()
    assert all(abs(x["lr"] - 1e-3) < 1e-12 for x in g if x["name"] != "oft")
    g = L.lora_param_groups(inj, 1e-3, plus_ratio=4.0, oft_ratio=0.25)  # LoRA+ lifts lora_up only
    lrs = sorted(round(x["lr"], 9) for x in g)
    assert lrs == [2.5e-4, 1e-3, 4e-3]
    all_ids = {id(p) for x in g for p in x["params"]}
    assert all_ids == {id(p) for p in L.lora_parameters(inj)}  # every parameter in exactly one group
    assert sum(len(x["params"]) for x in g) == len(all_ids)


def test_scaled_oft_lr_multiplies_the_ratio():
    inj = {"blk": _layer()}
    g = L.lora_param_groups(inj, 1e-3, oft_scaled=True, oft_ratio=0.5)
    by = {x["name"]: x for x in g}
    name = f"oft_b{BLOCK}"
    assert name in by
    assert abs(by[name]["lr"] - 1e-3 * 0.5 * L.oft_lr_scale(BLOCK)) < 1e-12


def test_alpha_lr_scale_is_a_no_op_for_oftlora():
    cfg = TrainConfig(network_type="oftlora", lora_rank=16, lora_alpha=8, lr_alpha_scale=True, dora=False)
    assert alpha_lr_factor(cfg) == 1.0
    from rulztrainer.config import alpha_scale_reason
    assert "OFT + LoRA" in alpha_scale_reason(cfg)


# ------------------------------------------------------------------ weight noise

def test_weight_noise_touches_the_lora_half_only():
    m = _layer()
    tensors = weightnoise.adapter_tensors({"blk": m})
    ids = {id(t) for t in tensors}
    assert id(m.lora_down.weight) in ids and id(m.lora_up.weight) in ids
    assert id(m.oft_blocks) not in ids


# ------------------------------------------------------------------ race

def test_race_swaps_lora_oftlora_oft_on_one_wrapper():
    from rulztrainer import race
    base = nn.Linear(24, 16)
    with torch.no_grad():
        base.bias.normal_(0, 1.0)
    w = L.LoRALinear(base, RANK, ALPHA, kind="lora")
    x = torch.randn(2, 24)

    def variant(kind, rank, alpha, seed):
        cfg = TrainConfig(network_type=kind, lora_rank=rank, lora_alpha=alpha, oft_block_size=BLOCK, dora=False)
        v = race.Variant(0, kind, cfg, {}, ["blk"])
        ref = L.LoRALinear(base, rank, alpha, kind=kind, block=BLOCK)
        torch.manual_seed(seed)
        with torch.no_grad():
            for p in ref.adapter_params().values():
                p.normal_(0, 0.3)
        v.weights["blk"] = {k: p.detach().clone() for k, p in ref.adapter_params().items()}
        return v, ref

    for kind, rank, alpha in (("lora", 4, 8.0), ("oftlora", 4, 8.0), ("oft", 4, 8.0), ("oftlora", 2, 6.0)):
        v, ref = variant(kind, rank, alpha, 3)
        race.swap_in(v, {"blk": w})
        assert w.kind == kind
        assert (w(x) - ref(x)).abs().max().item() < 1e-5, kind


def test_race_keys_carry_the_ratio():
    from rulztrainer import race
    keys = {k for group in race.RACE_KEYS.values() for k in group}
    assert "oftlora_oft_lr_ratio" in keys and "oftlora_oft_lr_ratio" not in race.SHAPE_KEYS


# ------------------------------------------------------------------ config and metadata

def test_config_validation():
    TrainConfig(network_type="oftlora", dora=False).validate()
    for kw, text in (({"dora": True}, "dora"), ({"oftlora_oft_lr_ratio": 0.0}, "oftlora_oft_lr_ratio"),
                     ({"oftlora_oft_lr_ratio": -1.0}, "oftlora_oft_lr_ratio"),
                     ({"finetune": True}, "adapter"), ({"optimizer": "hull"}, "hull")):
        base = {"network_type": "oftlora", "dora": False}
        base.update(kw)
        with pytest.raises(ValueError, match=text):
            TrainConfig(**base).validate()


def test_savemeta_drops_the_ratio_for_other_kinds():
    from rulztrainer import savemeta
    assert "oftlora_oft_lr_ratio" in savemeta.public_config(TrainConfig(network_type="oftlora", dora=False))
    assert "oftlora_oft_lr_ratio" not in savemeta.public_config(TrainConfig())


def test_history_and_plan_know_the_setting():
    from rulztrainer import history
    assert "oftlora_oft_lr_ratio" in history.CONFIG_KEYS
    from rulztrainer import runplan
    m = _layer()
    n = runplan.adapter_params([(16, 24)], "oftlora", rank=RANK, block=BLOCK)
    assert n == sum(p.numel() for p in m.adapter_params().values())
    assert n == (runplan.adapter_params([(16, 24)], "oft", block=BLOCK)
                 + runplan.adapter_params([(16, 24)], "lora", rank=RANK))
