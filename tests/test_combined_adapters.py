"""The combined adapters oftlokr, loralokr and oftloralokr (and oftlora, which stays as 4.65.0 made it): the forward
against an independent reference, the one-file export under layout 2 (rz2_oft. / rz2_lora. / rz2_lokr.) in every format,
the exact round trip (alpha != rank, a non-zero bias), key sniffing, every refusal, the optimizer groups with both lr
ratios, real optimizer steps, weight noise, a race swapping all of them on one layer, the resume signature, the config
and the metadata. CPU only."""
import logging
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import combined as CB  # noqa: E402
from rulztrainer import lora as L  # noqa: E402
from rulztrainer import loratest, soup, weightnoise  # noqa: E402
from rulztrainer.config import TrainConfig, alpha_lr_factor  # noqa: E402

RANK, ALPHA, BLOCK, FACTOR = 4, 8.0, 8, 4
NEW = ("oftlokr", "loralokr", "oftloralokr")
ALL = ("oftlora",) + NEW
FORMATS = ("comfy", "peft", "folded", "comfy_ab")
LAYOUT2 = ("rz2_oft.", "rz2_lora.", "rz2_lokr.")
IN_F, OUT_F = 24, 16


def _layer(kind, constraint=0.0, seed=0, rank=RANK, alpha=ALPHA, block=BLOCK, factor=FACTOR):
    torch.manual_seed(seed)
    base = nn.Linear(IN_F, OUT_F, bias=True)
    with torch.no_grad():
        base.bias.normal_(0, 1.0)  # a non-zero bias: the rotation must act on the output without it
    for p in base.parameters():
        p.requires_grad_(False)
    m = L.LoRALinear(base, rank, alpha, kind=kind, block=block, constraint=constraint, factor=factor)
    with torch.no_grad():
        for name, p in m.adapter_params().items():
            p.normal_(0, 0.3 if name != "lokr_w1" else 0.5)
    return m


def _reference(m, x, mult):
    """The forward from its formula, one part at a time: y + m(R-I)^T(y-b) + m*s*up(down(x)) + m*kron(w1,w2)x."""
    base = m.base
    y = x @ base.weight.T + base.bias
    out = y
    parts = CB.parts_of(m.kind)
    if "oft" in parts:
        yb = y - base.bias
        R = L.oft_rotation(m.oft_blocks, m.constraint)
        n, b = R.shape[:2]
        rot = (R - torch.eye(b)) * mult
        out = out + torch.einsum("knm,...kn->...km", rot, yb.reshape(*yb.shape[:-1], n, b)).reshape(y.shape)
    if "lora" in parts:
        out = out + mult * (m.alpha / m.rank) * (x @ m.lora_down.weight.T @ m.lora_up.weight.T)
    if "lokr" in parts:
        out = out + mult * (x @ torch.kron(m.lokr_w1, m.lokr_w2).T)  # LoKr's scale is 1 always
    return out


def _fresh_like(m, seed=99):
    """A new layer of the same kind on the same frozen base with other adapter values (what a resume loads into)."""
    new = L.LoRALinear(m.base, m.rank, m.alpha, kind=m.kind, block=m.block, constraint=m.constraint, factor=m.factor)
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in new.adapter_params().values():
            p.normal_(0, 0.4)
    return new


def _plain(kind, factor=FACTOR):
    return L.LoRALinear(nn.Linear(IN_F, OUT_F), RANK, ALPHA, kind=kind, block=BLOCK, factor=factor)


def _save(tmp_path, m, fmt="comfy", dtype=torch.float32, name="x.safetensors"):
    path = tmp_path / name
    L.save_lora({"blk": m}, path, dtype=dtype, fmt=fmt)
    return path


# ------------------------------------------------------------------ tables

def test_the_tables():
    assert CB.COMBINED_PARTS == {"oftlora": ("oft", "lora"), "oftlokr": ("oft", "lokr"), "loralokr": ("lora", "lokr"),
                                 "oftloralokr": ("oft", "lora", "lokr")}
    assert {k: CB.display_name(k) for k in ALL} == {"oftlora": "OFT + LoRA", "oftlokr": "OFT + LoKr",
                                                   "loralokr": "LoRA + LoKr", "oftloralokr": "OFT + LoRA + LoKr"}
    assert CB.layout_of("oftlora") == "1" and all(CB.layout_of(k) == "2" for k in NEW)
    assert CB.prefix_of("oftlora", "oft") == "rz_oft." and CB.prefix_of("oftloralokr", "lokr") == "rz2_lokr."
    assert CB.NODE == "RulZ OFT + LoRA + LoKr Loader"
    assert CB.NODE_VERSION["oftlora"] == "1.17.0" and all(CB.NODE_VERSION[k] == "1.18.0" for k in NEW)
    assert CB.has_part("oftlokr", "lokr") and not CB.has_part("lokr", "lokr") and L.has_part("lokr", "lokr")
    assert CB.combined_with("lokr") == NEW and CB.combined_with("oft") == ("oftlora", "oftlokr", "oftloralokr")
    for kind in ALL:
        assert kind in L.KINDS and kind not in L.ROTATION_KINDS and kind not in L.DORA_KINDS
        assert (kind in L.SCALED_KINDS) == ("lora" in CB.parts_of(kind))


# ------------------------------------------------------------------ forward

@pytest.mark.parametrize("kind", ALL)
@pytest.mark.parametrize("constraint", [0.0, 0.05])
@pytest.mark.parametrize("mult", [1.0, 0.5])
def test_forward_matches_the_reference(kind, constraint, mult):
    m = _layer(kind, constraint)
    m.multiplier = mult
    x = torch.randn(3, 5, IN_F)
    assert (m(x) - _reference(m, x, mult)).abs().max().item() < 1e-5


@pytest.mark.parametrize("kind", ALL)
def test_forward_in_bf16_stays_close(kind):
    m = _layer(kind).to(torch.bfloat16)
    x = torch.randn(2, 4, IN_F)
    out = m(x.to(torch.bfloat16)).float()
    assert (out - _reference(_layer(kind), x, 1.0)).abs().max().item() < 0.75  # bf16 rounding, not another formula


@pytest.mark.parametrize("kind", ALL)
def test_identity_at_init_and_parts(kind):
    base = nn.Linear(IN_F, OUT_F)
    m = L.LoRALinear(base, RANK, ALPHA, kind=kind, block=BLOCK, factor=FACTOR)
    x = torch.randn(2, IN_F)
    assert torch.allclose(m(x), base(x), atol=1e-6)  # rotation identity, lora_up zero, lokr_w2 zero
    want = set()
    for p in CB.parts_of(kind):
        want |= {"oft": {"oft_blocks"}, "lora": {"lora_down", "lora_up"}, "lokr": {"lokr_w1", "lokr_w2"}}[p]
    assert set(m.adapter_params()) == want
    assert L.PARTS[kind] == tuple(n for n in ("oft_blocks", "lora_down", "lora_up", "lokr_w1", "lokr_w2") if n in want)
    if "oft" in CB.parts_of(kind):  # a rotation of the frozen output is not one added weight
        with pytest.raises(ValueError, match="no delta_weight"):
            _layer(kind).delta_weight()
    else:  # LoRA + LoKr is a pure added weight: s up @ down + kron(w1, w2)
        m = _layer(kind)
        x = torch.randn(3, IN_F)
        assert (x @ m.delta_weight().T - (m(x) - m.base(x))).abs().max().item() < 1e-5


def test_lokr_part_has_no_alpha_scale():
    m = _layer("oftlokr", alpha=3.0)
    assert m.scale == 1.0  # no LoRA part: nothing is scaled by alpha / rank
    m = _layer("loralokr", alpha=3.0)
    assert m.scale == 3.0 / RANK
    x = torch.randn(2, IN_F)
    lora_only = m.lora_up.weight.detach() @ m.lora_down.weight.detach()
    expect = x @ m.base.weight.T + m.base.bias + (3.0 / RANK) * (x @ lora_only.T) + x @ torch.kron(m.lokr_w1, m.lokr_w2).T
    assert (m(x) - expect).abs().max().item() < 1e-5


@pytest.mark.parametrize("kind", ALL)
def test_the_rotation_acts_on_the_frozen_output_only(kind):
    """Added parts are not rotated: with the rotation at identity the output is the base plus the added parts."""
    m = _layer(kind)
    if "oft" not in CB.parts_of(kind):
        pytest.skip("no rotation")
    with torch.no_grad():
        m.oft_blocks.zero_()
    x = torch.randn(2, 3, IN_F)
    ref = _reference(m, x, 1.0)
    added = ref - (x @ m.base.weight.T + m.base.bias)
    assert (m(x) - (x @ m.base.weight.T + m.base.bias + added)).abs().max().item() < 1e-5


# ------------------------------------------------------------------ export and round trip

@pytest.mark.parametrize("kind", NEW)
@pytest.mark.parametrize("fmt", FORMATS)
def test_export_is_prefixed_only(kind, fmt):
    sd = L.export_state_dict({"blk": _layer(kind)}, torch.float32, fmt)
    assert sd and all(k.startswith(LAYOUT2) for k in sd)
    for part in CB.parts_of(kind):
        pre = CB.prefix_of(kind, part)
        got = {k[len(pre):] for k in sd if k.startswith(pre)}
        assert got == set(L.export_state_dict({"blk": _plain(part)}, torch.float32, fmt)), (kind, fmt, part)
    for part in {"oft", "lora", "lokr"} - set(CB.parts_of(kind)):
        assert not any(k.startswith(CB.prefix_of("oftloralokr", part)) for k in sd)  # no prefix of an absent part


@pytest.mark.parametrize("fmt", FORMATS)
def test_oftlora_export_is_unchanged(fmt):
    sd = L.export_state_dict({"blk": _layer("oftlora", 0.05)}, torch.float32, fmt)
    assert sd and all(k.startswith(("rz_oft.", "rz_lora.")) for k in sd)
    assert not any(k.startswith("rz2_") for k in sd)


@pytest.mark.parametrize("constraint,keys", [
    (0.0, {"comfy": {"rz_lora.diffusion_model.blk.alpha", "rz_lora.diffusion_model.blk.lora_down.weight",
                     "rz_lora.diffusion_model.blk.lora_up.weight", "rz_oft.diffusion_model.blk.oft_blocks"},
           "folded": {"rz_lora.diffusion_model.blk.lora_A.weight", "rz_lora.diffusion_model.blk.lora_B.weight",
                      "rz_oft.diffusion_model.blk.oft_blocks"}}),
    (0.05, {"comfy": {"rz_lora.diffusion_model.blk.alpha", "rz_lora.diffusion_model.blk.lora_down.weight",
                      "rz_lora.diffusion_model.blk.lora_up.weight", "rz_oft.diffusion_model.blk.oft_blocks",
                      "rz_oft.diffusion_model.blk.alpha"},
            "folded": {"rz_lora.diffusion_model.blk.lora_A.weight", "rz_lora.diffusion_model.blk.lora_B.weight",
                       "rz_oft.diffusion_model.blk.oft_blocks", "rz_oft.diffusion_model.blk.alpha"}})])
def test_oftlora_export_keys_are_the_4_65_0_ones(tmp_path, constraint, keys):
    """The literal key sets 4.65.0 wrote (taken from the code before this change), and layout "1" in the metadata."""
    m = _layer("oftlora", constraint)
    for fmt, want in keys.items():
        assert set(L.export_state_dict({"blk": m}, torch.float32, fmt)) == want, (fmt, constraint)
    path = _save(tmp_path, m)
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata()
    assert meta["rulztrainer_network"] == "oftlora" and meta["rulztrainer_oftlora_layout"] == "1"


def test_kohya_is_refused():
    for kind in ALL:
        with pytest.raises(ValueError, match="kohya"):
            L.export_state_dict({"blk": _layer(kind)}, torch.float32, "kohya")


@pytest.mark.parametrize("kind", NEW)
def test_export_values_are_the_plain_exports(kind):
    m = _layer(kind, 0.05)
    sd = L.export_state_dict({"blk": m}, torch.float32, "comfy")
    pre = {p: CB.prefix_of(kind, p) + "diffusion_model.blk." for p in CB.parts_of(kind)}
    if "oft" in pre:
        assert torch.equal(sd[pre["oft"] + "oft_blocks"], m.oft_blocks.detach())
        assert abs(sd[pre["oft"] + "alpha"].item() - 0.05) < 1e-7  # the COFT cap rides on the OFT part
    if "lora" in pre:
        assert torch.equal(sd[pre["lora"] + "lora_down.weight"], m.lora_down.weight.detach())
        assert torch.equal(sd[pre["lora"] + "lora_up.weight"], m.lora_up.weight.detach())
        assert sd[pre["lora"] + "alpha"].item() == ALPHA
    if "lokr" in pre:
        assert torch.equal(sd[pre["lokr"] + "lokr_w1"], m.lokr_w1.detach())
        assert torch.equal(sd[pre["lokr"] + "lokr_w2"], m.lokr_w2.detach())
        assert sd[pre["lokr"] + "alpha"].item() == 1.0  # the LoKr part is never scaled; lora_alpha (8) must not leak in


@pytest.mark.parametrize("kind", NEW)
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("constraint", [0.0, 0.05])
def test_save_load_round_trip_is_exact_in_fp32(tmp_path, kind, fmt, constraint):
    if constraint and "oft" not in CB.parts_of(kind):
        pytest.skip("no rotation to cap")
    m = _layer(kind, constraint)
    path = _save(tmp_path, m, fmt)
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata()
        keys = list(f.keys())
    assert meta["rulztrainer_network"] == kind and meta["rulztrainer_oftlora_layout"] == "2"
    assert "lora_adapter_metadata" not in meta
    assert all(k.startswith(LAYOUT2) for k in keys)
    new = _fresh_like(m)
    assert L.load_lora_weights({"blk": new}, path) == 1
    x = torch.randn(3, 5, IN_F)
    assert (new(x) - m(x)).abs().max().item() < 1e-5
    for name, p in m.adapter_params().items():
        assert torch.allclose(new.adapter_params()[name], p, atol=1e-5), name


@pytest.mark.parametrize("kind", NEW)
def test_round_trip_in_bf16_is_close(tmp_path, kind):
    m = _layer(kind)
    path = _save(tmp_path, m, dtype=torch.bfloat16)
    new = _fresh_like(m)
    L.load_lora_weights({"blk": new}, path)
    x = torch.randn(2, 4, IN_F)
    assert (new(x) - m(x)).abs().max().item() < 0.75


@pytest.mark.parametrize("kind", NEW)
def test_key_sniffing(tmp_path, kind):
    m = _layer(kind)
    for fmt in FORMATS:
        path = _save(tmp_path, m, fmt, name=f"{fmt}.safetensors")
        want = "peft" if fmt == "peft" else fmt
        got = L.file_format(path)
        if kind == "oftlokr":  # OFT + LoKr has no LoRA pair to tell folded / comfy_ab from comfy
            assert got in ("comfy", "peft") and (got == "peft") == (fmt == "peft")
        else:
            assert got == want
        assert not any(n.startswith(("rz_", "rz2_")) for n in L.file_module_names(path))
        layout = loratest.combined_layout(path)
        assert layout[0] == kind
        info = layout[1]
        assert (info["block"] == BLOCK) == ("oft" in CB.parts_of(kind))
        assert (info["rank"] == RANK) == ("lora" in CB.parts_of(kind))
        assert (info["factor"] is not None) == ("lokr" in CB.parts_of(kind))
    state = load_file(str(tmp_path / "comfy.safetensors"))
    got_kind, parts = L.split_combined(state, "p")
    assert got_kind == kind and set(parts) == set(CB.parts_of(kind))
    for part, tensors in parts.items():
        assert tensors and not any(k.startswith(("rz_", "rz2_")) for k in tensors)
        assert L.split_combined(tensors) is None  # a plain part is no combined file


def test_rotation_layout_of_the_tester(tmp_path):
    for kind in ALL:
        path = _save(tmp_path, _layer(kind), name=f"{kind}.safetensors")
        got = loratest.rotation_layout(path)
        if "oft" in CB.parts_of(kind):
            assert got == (kind, BLOCK, 0), kind
        else:
            assert got is None, kind


# ------------------------------------------------------------------ loading refusals

@pytest.mark.parametrize("kind", NEW)
def test_wrong_kind_files_are_refused(tmp_path, kind):
    mine = _layer(kind)
    plain = tmp_path / "plain.safetensors"
    L.save_lora({"blk": _plain("lora")}, plain, dtype=torch.float32)
    with pytest.raises(ValueError):
        L.load_lora_weights({"blk": mine}, plain)  # a plain LoRA into a combined run
    both = _save(tmp_path, mine, name="both.safetensors")
    with pytest.raises(ValueError, match=CB.display_name(kind).replace("+", "\\+")):
        L.load_lora_weights({"blk": _plain("lora")}, both)  # a combined file into a plain run
    for other in set(ALL) - {kind}:
        with pytest.raises(ValueError):
            L.load_lora_weights({"blk": _layer(other)}, both)  # another combined kind


def test_layout_1_and_2_files_do_not_mix(tmp_path):
    old = _save(tmp_path, _layer("oftlora"), name="old.safetensors")
    new = _save(tmp_path, _layer("oftloralokr"), name="new.safetensors")
    with pytest.raises(ValueError):
        L.load_lora_weights({"blk": _layer("oftloralokr")}, old)
    with pytest.raises(ValueError):
        L.load_lora_weights({"blk": _layer("oftlora")}, new)
    mixed = {**load_file(str(old)), **load_file(str(new))}
    p = tmp_path / "mixed.safetensors"
    save_file(mixed, str(p))
    with pytest.raises(ValueError, match="two combined-file layouts"):
        L.load_lora_weights({"blk": _layer("oftloralokr")}, p)


@pytest.mark.parametrize("kind", NEW)
def test_malformed_files_are_refused(tmp_path, kind):
    path = _save(tmp_path, _layer(kind), name="ok.safetensors")
    state = load_file(str(path))
    meta = {"rulztrainer_network": kind, "rulztrainer_oftlora_layout": "2"}
    parts = CB.parts_of(kind)
    # an unknown prefix (a newer Trainer)
    unknown = dict(state)
    unknown["rz9_foo.diffusion_model.blk.weight"] = torch.zeros(1)
    p = tmp_path / "unknown.safetensors"
    save_file(unknown, str(p), metadata=meta)
    with pytest.raises(ValueError, match="not one this RulZ AI Trainer knows"):
        L.load_lora_weights({"blk": _layer(kind)}, p)
    # a key with no prefix
    stray = dict(state)
    stray["stray.weight"] = torch.zeros(1)
    p = tmp_path / "stray.safetensors"
    save_file(stray, str(p), metadata=meta)
    with pytest.raises(ValueError, match="without"):
        L.load_lora_weights({"blk": _layer(kind)}, p)
    # a part missing (drop the keys of the first part: the set of parts is no kind's)
    first = CB.prefix_of(kind, parts[0])
    p = tmp_path / "missing.safetensors"
    save_file({k: v for k, v in state.items() if not k.startswith(first)}, str(p), metadata=meta)
    with pytest.raises(ValueError):
        L.load_lora_weights({"blk": _layer(kind)}, p)
    # a metadata layout this version does not know
    p = tmp_path / "layout.safetensors"
    save_file(state, str(p), metadata={**meta, "rulztrainer_oftlora_layout": "3"})
    with pytest.raises(ValueError, match="layout"):
        L.load_lora_weights({"blk": _layer(kind)}, p)


def test_the_kind_comes_from_the_keys_not_the_metadata(tmp_path):
    path = _save(tmp_path, _layer("loralokr"), name="a.safetensors")
    state = load_file(str(path))
    p = tmp_path / "lying.safetensors"
    save_file(state, str(p), metadata={"rulztrainer_network": "oftlokr", "rulztrainer_oftlora_layout": "2"})
    new = _fresh_like(_layer("loralokr"))
    assert L.load_lora_weights({"blk": new}, p) == 1  # the keys say LoRA + LoKr


@pytest.mark.parametrize("kind", NEW)
def test_extra_lora_and_training_adapter_refuse_the_file(tmp_path, kind):
    both = _save(tmp_path, _layer(kind), name="both.safetensors")
    model = nn.Sequential()
    model.add_module("blk", nn.Linear(IN_F, OUT_F))
    name = CB.display_name(kind).replace("+", "\\+")
    with pytest.raises(ValueError, match=name):
        L.attach_extra_lora(model, str(both))
    with pytest.raises(ValueError, match=name):
        L.attach_training_adapter(model, str(both))


@pytest.mark.parametrize("kind", NEW)
def test_soup_intruders_and_post_hoc_ema_refuse(tmp_path, kind):
    both = _save(tmp_path, _layer(kind), name="both.safetensors")
    name = CB.display_name(kind).replace("+", "\\+")
    with pytest.raises(ValueError, match=name):
        soup.read_ingredient(both)
    from rulztrainer import intruders, posthoc_ema
    with pytest.raises(Exception, match="combined adapter file|" + name):  # (the intruder tool's text is generic)
        intruders.check_file(both)
    with pytest.raises(ValueError, match=name):
        posthoc_ema.make_ema([both, both], tmp_path / "out.safetensors")


# ------------------------------------------------------------------ optimizer groups

def _by_name(groups):
    return {g["name"]: g for g in groups}


@pytest.mark.parametrize("kind", ALL)
def test_groups_follow_both_ratios_and_lora_plus(kind):
    inj = {"blk": _layer(kind)}
    parts = CB.parts_of(kind)
    g = L.lora_param_groups(inj, 1e-3)
    assert {round(x["lr"], 9) for x in g} == {1e-3}  # ratios 1: one rate for everything
    g = L.lora_param_groups(inj, 1e-3, oft_ratio=0.25, lokr_ratio=3.0)
    by = _by_name(g)
    if "oft" in parts:
        assert abs(by["oft"]["lr"] - 2.5e-4) < 1e-12
        assert sum(p.numel() for p in by["oft"]["params"]) == inj["blk"].oft_blocks.numel()
    else:
        assert "oft" not in by
    if "lokr" in parts:
        assert abs(by["lokr"]["lr"] - 3e-3) < 1e-12
        assert {id(p) for p in by["lokr"]["params"]} == {id(inj["blk"].lokr_w1), id(inj["blk"].lokr_w2)}
    else:
        assert "lokr" not in by
    g = L.lora_param_groups(inj, 1e-3, plus_ratio=4.0, oft_ratio=0.25, lokr_ratio=3.0)
    ids = [id(p) for x in g for p in x["params"]]
    assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in L.lora_parameters(inj)}  # one group each
    lrs = {round(x["lr"], 9) for x in g}
    if "lora" in parts:
        assert 4e-3 in lrs  # LoRA+ lifts lora_up only
    else:
        assert 4e-3 not in lrs


@pytest.mark.parametrize("kind", NEW)
def test_scaled_oft_lr_multiplies_the_ratio(kind):
    if "oft" not in CB.parts_of(kind):
        pytest.skip("no rotation")
    g = L.lora_param_groups({"blk": _layer(kind)}, 1e-3, oft_scaled=True, oft_ratio=0.5)
    by = _by_name(g)
    assert abs(by[f"oft_b{BLOCK}"]["lr"] - 1e-3 * 0.5 * L.oft_lr_scale(BLOCK)) < 1e-12


@pytest.mark.parametrize("kind", NEW)
def test_alpha_lr_scale_follows_the_lora_part(kind):
    from rulztrainer.config import alpha_scale_reason
    cfg = TrainConfig(network_type=kind, lora_rank=16, lora_alpha=8, lr_alpha_scale=True, dora=False)
    if "lora" in CB.parts_of(kind):
        assert alpha_lr_factor(cfg) == 1.0 and CB.display_name(kind) in alpha_scale_reason(cfg)
    else:
        assert alpha_lr_factor(cfg) == 1.0 and alpha_scale_reason(cfg)


# ------------------------------------------------------------------ real optimizer steps

def _stub_trainer():
    from rulztrainer import trainer

    class Stub(trainer.Trainer):
        def __init__(self):
            self.race = None

    return Stub()


def _train_cfg(kind, optimizer, **kw):
    return TrainConfig(network_type=kind, optimizer=optimizer, learning_rate=1e-3, dora=False, lora_rank=RANK,
                       lora_alpha=ALPHA, lokr_factor=FACTOR, oft_block_size=BLOCK, lora_dropout=0.0, **kw)


@pytest.mark.parametrize("kind", ALL)
@pytest.mark.parametrize("optimizer", ["adamw", "keel5", "automagic5"])
def test_optimizers_move_every_tensor(kind, optimizer, caplog):
    inj = {"blk": _layer(kind)}
    ratios = {"oftlora_oft_lr_ratio": 0.5, "combined_lokr_lr_ratio": 2.0}
    cfg = _train_cfg(kind, optimizer, **ratios)
    with caplog.at_level(logging.WARNING):
        opt, _ = _stub_trainer()._make_optimizer(cfg, inj)
    warned = [r.getMessage() for r in caplog.records if "ratio" in r.getMessage()]
    parts = CB.parts_of(kind)
    if optimizer == "adamw":
        assert not warned
    else:  # the self-tuning optimizers force both ratios to 1 and say so, once per ratio that applies
        assert (len([w for w in warned if "rotation" in w or "oftlora_oft_lr_ratio" in w]) == 1) == ("oft" in parts), warned
        assert (len([w for w in warned if "LoKr" in w or "combined_lokr_lr_ratio" in w]) == 1) == ("lokr" in parts), warned
    params = {n: p for n, p in inj["blk"].adapter_params().items()}
    before = {n: p.detach().clone() for n, p in params.items()}
    x = torch.randn(4, IN_F)
    for _ in range(3):
        opt.zero_grad()
        (inj["blk"](x) ** 2).mean().backward()
        opt.step()
    for n, p in params.items():
        assert torch.isfinite(p).all(), (kind, optimizer, n)
        assert not torch.equal(p, before[n]), (kind, optimizer, n, "did not move")


@pytest.mark.parametrize("family", ["sdxl", "anima"])
def test_the_kohya_only_families_refuse_every_combined_kind(family):
    for kind in ALL:  # exactly as oftlora (and plain OFT) always have been
        with pytest.raises(ValueError, match="not available for"):
            TrainConfig(model_arch=family, network_type=kind, dora=False).validate()
    TrainConfig(model_arch=family, network_type="lora", dora=False).validate()


@pytest.mark.parametrize("kind", ALL)
@pytest.mark.parametrize("optimizer", ["adamw", "keel5", "automagic5"])
def test_a_fresh_layer_trains_every_tensor(kind, optimizer):
    """A real run starts with lora_up at zero, the rotation at identity and lokr_w2 at zero: every tensor must still
    get gradients and move within a few steps, and stay finite."""
    torch.manual_seed(5)
    base = nn.Linear(IN_F, OUT_F)
    for p in base.parameters():
        p.requires_grad_(False)
    m = L.LoRALinear(base, RANK, ALPHA, kind=kind, block=BLOCK, factor=FACTOR)
    inj = {"blk": m}
    opt, _ = _stub_trainer()._make_optimizer(_train_cfg(kind, optimizer), inj)
    before = {n: p.detach().clone() for n, p in m.adapter_params().items()}
    target = torch.randn(8, OUT_F)
    x = torch.randn(8, IN_F)
    for _ in range(6):
        opt.zero_grad()
        ((m(x) - target) ** 2).mean().backward()
        opt.step()
    for n, p in m.adapter_params().items():
        assert torch.isfinite(p).all(), (kind, optimizer, n)
        assert not torch.equal(p, before[n]), (kind, optimizer, n, "did not move")


def test_prodigy_plus_refuses_ratios():
    for kind, key in (("oftlokr", "combined_lokr_lr_ratio"), ("oftlokr", "oftlora_oft_lr_ratio"),
                      ("loralokr", "combined_lokr_lr_ratio")):
        cfg = TrainConfig(network_type=kind, dora=False, optimizer="prodigyplus", learning_rate=1.0, lora_ema=0.0,
                          max_grad_norm=0.0, **{key: 0.5})
        if key == "oftlora_oft_lr_ratio" and "oft" not in CB.parts_of(kind):
            continue
        with pytest.raises(ValueError, match=key + "'s"):
            cfg.validate()
        ok = TrainConfig(network_type=kind, dora=False, optimizer="prodigyplus", learning_rate=1.0, lora_ema=0.0,
                         max_grad_norm=0.0)
        ok.validate()  # ratios at 1: accepted


# ------------------------------------------------------------------ weight noise

@pytest.mark.parametrize("kind", ALL)
def test_weight_noise_skips_the_rotation(kind):
    m = _layer(kind)
    ids = {id(t) for t in weightnoise.adapter_tensors({"blk": m})}
    assert id(m.oft_blocks) not in ids if "oft" in CB.parts_of(kind) else True
    for name in ("lora_down", "lora_up"):
        if "lora" in CB.parts_of(kind):
            assert id(getattr(m, name).weight) in ids
    for name in ("lokr_w1", "lokr_w2"):
        if "lokr" in CB.parts_of(kind):
            assert id(getattr(m, name)) in ids


# ------------------------------------------------------------------ race

def test_race_swaps_every_kind_on_one_wrapper():
    from rulztrainer import race
    base = nn.Linear(IN_F, OUT_F)
    with torch.no_grad():
        base.bias.normal_(0, 1.0)
    w = L.LoRALinear(base, RANK, ALPHA, kind="lora", factor=FACTOR)
    x = torch.randn(2, IN_F)

    def variant(kind, rank, alpha, seed):
        cfg = TrainConfig(network_type=kind, lora_rank=rank, lora_alpha=alpha, oft_block_size=BLOCK,
                          lokr_factor=FACTOR, dora=False)
        v = race.Variant(0, kind, cfg, {}, ["blk"])
        ref = L.LoRALinear(base, rank, alpha, kind=kind, block=BLOCK, factor=FACTOR)
        torch.manual_seed(seed)
        with torch.no_grad():
            for p in ref.adapter_params().values():
                p.normal_(0, 0.3)
        v.weights["blk"] = {k: p.detach().clone() for k, p in ref.adapter_params().items()}
        return v, ref

    for kind, rank, alpha in (("lora", 4, 8.0), ("lokr", 4, 8.0), ("oft", 4, 8.0), ("oftlora", 4, 8.0),
                              ("oftlokr", 4, 8.0), ("loralokr", 4, 8.0), ("oftloralokr", 4, 8.0),
                              ("oftloralokr", 2, 6.0), ("loralokr", 2, 6.0)):
        v, ref = variant(kind, rank, alpha, 3)
        race.swap_in(v, {"blk": w})
        assert w.kind == kind
        assert (w(x) - ref(x)).abs().max().item() < 1e-5, kind


def test_race_keys_carry_both_ratios():
    from rulztrainer import race
    keys = {k for group in race.RACE_KEYS.values() for k in group}
    assert {"oftlora_oft_lr_ratio", "combined_lokr_lr_ratio"} <= keys
    assert not ({"oftlora_oft_lr_ratio", "combined_lokr_lr_ratio"} & set(race.SHAPE_KEYS))


# ------------------------------------------------------------------ config, metadata, plan, resume

@pytest.mark.parametrize("kind", NEW)
def test_config_validation(kind):
    TrainConfig(network_type=kind, dora=False).validate()
    cases = [({"dora": True}, "dora"), ({"combined_lokr_lr_ratio": 0.0}, "combined_lokr_lr_ratio"),
             ({"combined_lokr_lr_ratio": -1.0}, "combined_lokr_lr_ratio"), ({"finetune": True}, "adapter"),
             ({"optimizer": "hull"}, "hull")]
    if "oft" in CB.parts_of(kind):
        cases.append(({"oftlora_oft_lr_ratio": 0.0}, "oftlora_oft_lr_ratio"))
    for kw, text in cases:
        base = {"network_type": kind, "dora": False}
        base.update(kw)
        with pytest.raises(ValueError, match=text):
            TrainConfig(**base).validate()


def test_the_setting_defaults_to_one():
    assert TrainConfig().combined_lokr_lr_ratio == 1.0


def test_savemeta_keeps_each_ratio_for_the_kinds_that_use_it():
    from rulztrainer import savemeta
    for kind in ALL:
        out = savemeta.public_config(TrainConfig(network_type=kind, dora=False))
        assert ("oftlora_oft_lr_ratio" in out) == ("oft" in CB.parts_of(kind)), kind
        assert ("combined_lokr_lr_ratio" in out) == ("lokr" in CB.parts_of(kind)), kind
    plain = savemeta.public_config(TrainConfig())
    assert "oftlora_oft_lr_ratio" not in plain and "combined_lokr_lr_ratio" not in plain


def test_history_knows_the_setting():
    from rulztrainer import history
    assert "combined_lokr_lr_ratio" in history.CONFIG_KEYS


@pytest.mark.parametrize("kind", ALL)
def test_plan_counts_the_parts(kind):
    from rulztrainer import runplan
    m = _layer(kind)
    n = runplan.adapter_params([(OUT_F, IN_F)], kind, rank=RANK, block=BLOCK, factor=FACTOR)
    assert n == sum(p.numel() for p in m.adapter_params().values())
    assert n == sum(runplan.adapter_params([(OUT_F, IN_F)], part, rank=RANK, block=BLOCK, factor=FACTOR)
                    for part in CB.parts_of(kind))


def test_resume_identity_compares_the_parts_of_the_new_kinds():
    from rulztrainer import runplan

    def run(saved, current):
        return runplan.resume_identity(saved, current)

    base = dict(network_type="oftloralokr", lora_rank=16, lokr_factor=8, oft_block_size=32, dora=False)
    refusals, _ = run(TrainConfig(**base), TrainConfig(**base))
    assert not refusals
    for change in ({"lora_rank": 8}, {"lokr_factor": 4}, {"oft_block_size": 16}, {"network_type": "loralokr"}):
        refusals, _ = run(TrainConfig(**base), TrainConfig(**{**base, **change}))
        assert refusals, change
    # the constraint caps a rotation; it decides no tensor shape, so (as for OFT and OFT + LoRA) it is not compared
    refusals, _ = run(TrainConfig(**base, oft_constraint=0.0), TrainConfig(**base, oft_constraint=0.05))
    assert not refusals
    # a part the kind lacks does not matter: OFT + LoKr ignores the rank
    ol = dict(network_type="oftlokr", lokr_factor=8, oft_block_size=32, dora=False)
    refusals, _ = run(TrainConfig(**ol, lora_rank=16), TrainConfig(**ol, lora_rank=8))
    assert not refusals


def test_oftlora_resume_identity_is_what_it_was():
    from rulztrainer import runplan
    base = dict(network_type="oftlora", lora_rank=16, oft_block_size=32, dora=False)
    refusals, _ = runplan.resume_identity(TrainConfig(**base), TrainConfig(**{**base, "lora_rank": 8}))
    assert refusals


# ------------------------------------------------------------------ ratios on every optimizer path

def _paths_trainer(pair):
    from types import SimpleNamespace
    t = _stub_trainer()
    t.arch = SimpleNamespace(param_group_of=lambda name: "attn" if name.endswith("a") else "mlp")
    t.pair = object() if pair else None
    return t


def _injected(kind, pair):
    names = ("high.a", "high.b", "low.a", "low.b") if pair else ("a", "b")
    return {n: _layer(kind, seed=i) for i, n in enumerate(names)}


def _rates(groups):
    return {round(g["lr"], 12) for g in groups}


@pytest.mark.parametrize("pair", [False, True])
@pytest.mark.parametrize("kind", ALL)
@pytest.mark.parametrize("optimizer", ["automagic5", "keel5"])
def test_self_tuning_never_applies_the_ratios_on_any_path(kind, optimizer, pair, caplog):
    """by_type (single model) and the Wan 2.2 expert pair: one warning per ratio that is not 1 on a kind with that part,
    and no group carries a ratio."""
    parts = CB.parts_of(kind)
    cfg = _train_cfg(kind, optimizer, oftlora_oft_lr_ratio=0.5, combined_lokr_lr_ratio=2.0, automagic_groups="by_type")
    inj = _injected(kind, pair)
    t = _paths_trainer(pair)
    with caplog.at_level(logging.WARNING):
        opt, _ = t._make_optimizer(cfg, inj)
    msgs = [r.getMessage() for r in caplog.records]
    assert len([m for m in msgs if "oftlora_oft_lr_ratio is ignored" in m]) == int("oft" in parts), msgs
    assert len([m for m in msgs if "combined_lokr_lr_ratio is ignored" in m]) == int("lokr" in parts), msgs
    assert len({round(g["lr"], 12) for g in opt.param_groups}) == 1


@pytest.mark.parametrize("kind", ALL)
def test_adamw_on_an_expert_pair_applies_both_ratios(kind):
    cfg = _train_cfg(kind, "adamw", oftlora_oft_lr_ratio=0.5, combined_lokr_lr_ratio=2.0)
    from rulztrainer import trainer
    groups = trainer.pair_param_groups(_injected(kind, True), cfg, "adamw", 1e-3, None, 0.5, 2.0)
    by = {g["name"]: g for g in groups}
    opt, _ = _paths_trainer(True)._make_optimizer(cfg, _injected(kind, True))  # (the same through _make_optimizer)
    assert len(opt.param_groups) == len(groups) and sorted(g["lr"] for g in groups) == sorted(
        g["lr"] for g in trainer.pair_param_groups(_injected(kind, True), cfg, "adamw", 1e-3))
    parts = CB.parts_of(kind)
    for expert in ("high", "low"):
        if "oft" in parts:
            assert abs(by[f"{expert}.oft"]["lr"] - 5e-4) < 1e-12
        if "lokr" in parts:
            assert abs(by[f"{expert}.lokr"]["lr"] - 2e-3) < 1e-12


def test_hull_on_an_expert_pair_does_not_apply_the_ratios(caplog):
    kind = "oftloralokr"
    cfg = _train_cfg(kind, "adamw", oftlora_oft_lr_ratio=0.5, combined_lokr_lr_ratio=2.0)
    cfg.optimizer = "hull"
    from rulztrainer import trainer
    t = _paths_trainer(True)
    t._hull_inputs = lambda injected: {}
    with caplog.at_level(logging.WARNING):
        try:
            t._make_optimizer(cfg, _injected(kind, True))
        except Exception:
            pass  # (hull's own inputs are not built here; the warnings and groups come first)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("oftlora_oft_lr_ratio is ignored" in m for m in msgs) and any("combined_lokr_lr_ratio is ignored" in m for m in msgs)
    groups = trainer.pair_param_groups(_injected(kind, True), cfg, "hull", 1e-3, None, 1.0, 1.0)
    assert _rates(groups) == {1e-3}


def test_prodigyplus_ignores_lora_plus_without_a_lora_part():
    kw = dict(optimizer="prodigyplus", learning_rate=1.0, lora_ema=0.0, max_grad_norm=0.0, dora=False,
              lora_plus_ratio=16.0)
    for kind in ("oftlokr",):
        TrainConfig(network_type=kind, **kw).validate()  # no LoRA part: nothing gets a different rate
    for kind in ("oftlora", "loralokr", "oftloralokr", "lora"):
        with pytest.raises(ValueError, match="lora_plus_ratio's"):
            TrainConfig(network_type=kind, **kw).validate()


def test_model_card_says_where_the_node_goes():
    import json

    from rulztrainer import lora_merge, modelcard

    opts = modelcard.CardOptions(source_lora="x.safetensors", title="X", repo_file="x.safetensors")
    merged = {lora_merge.META_KEY: json.dumps([{"name": "a.safetensors", "strength": 0.6}])}
    for kind, parts in CB.COMBINED_PARTS.items():
        cfg = {"network_type": kind, "lora_rank": 8}
        plain = modelcard.build_body({}, cfg, opts, {}, None, 0)
        after = modelcard.build_body(merged, cfg, opts, {}, None, 0)
        assert CB.NODE in plain and f"ComfyUI-RulZnodes {CB.NODE_VERSION[kind]} or later" in plain
        assert ("straight after the model loader" in plain) == ("oft" in parts)
        # trained on merged LoRAs: an OFT part comes after them, never straight after the model loader
        assert "straight after the model loader" not in after
        assert ("after the LoRAs listed under" in after) == ("oft" in parts)
        assert "a.safetensors` at strength 0.6" in after
        assert ("rescales or rotates the weights" in after) == ("oft" in parts)
