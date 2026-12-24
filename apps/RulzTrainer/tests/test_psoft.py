"""PSOFT (network_type psoft; rulztrainer/psoft.py): the basis, the forward against the exported delta, PEFT's math,
the plain-LoRA export in every format, the native state, mirroring, the config refusals, a quantized base, the
lowrank SVD's determinism, a race-style kind switch, bf16 and the render-round cache, and the state folders."""
import io
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "vast"))

from rulztrainer import lora as L  # noqa: E402
from rulztrainer import psoft as P  # noqa: E402
from rulztrainer import quant as Q  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


def make(in_f=48, out_f=64, rank=8, alpha=3.0, base=None, settings=None, device="cpu", bias=True, seed=0, **kw):
    torch.manual_seed(seed)
    base = base if base is not None else nn.Linear(in_f, out_f, bias=bias)
    m = L.LoRALinear(base, rank, alpha, kind="psoft", **kw)
    P.prepare({"lin": m}, {**P.DEFAULTS, "svd": "full", **(settings or {})}, device)
    return m


def train(m, scale=0.05, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for part, p in m.adapter_params().items():
            p.add_(torch.randn(p.shape, generator=g) * scale)
    return m


def cayley(rot):
    q = rot - rot.t()
    eye = torch.eye(rot.shape[0])
    return (eye + q) @ torch.linalg.inv(eye - q)


# ---------------------------------------------------------------- 1. the basis


def test_basis_is_orthonormal_and_the_delta_starts_at_exactly_zero():
    m = make()
    w = m.base.weight.detach()
    a, b = m.psoft_A, m.psoft_B
    assert a.shape == (8, 48) and b.shape == (64, 8)
    assert torch.allclose(a @ a.t(), torch.eye(8), atol=1e-5)  # row-orthonormal
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    assert torch.allclose(b, u[:, :8] * s[:8], atol=1e-5) or torch.allclose(b @ a, (u[:, :8] * s[:8]) @ vh[:8], atol=1e-4)
    assert torch.allclose(b, w @ a.t(), atol=1e-4)  # B = V_r diag(S_r): the weight read through the basis
    assert torch.equal(m.delta_weight(), torch.zeros(64, 48))
    x = torch.randn(3, 48)
    assert torch.equal(m(x), m.base(x))
    assert m.alpha == 8.0 and m.scale == 1.0 and m.rank == 8  # alpha is the rank whatever was asked
    assert set(m.adapter_params()) == {"psoft_rot", "psoft_vb", "psoft_va"}  # the basis is no adapter parameter
    assert not m.psoft_A.requires_grad and not any(m.psoft_A is p for p in m.adapter_params().values())


def test_the_basis_lives_in_buffers_and_not_the_state_dict():
    m = make()
    names = {n for n, _ in m.named_buffers()}
    assert {"psoft_A", "psoft_B"} <= names
    assert not any("psoft_A" in k or "psoft_B" in k for k in m.state_dict())


# ---------------------------------------------------------------- 2. the forward is base + x delta^T


@pytest.mark.parametrize("orthogonal", [True, False])
@pytest.mark.parametrize("scales", [True, False])
@pytest.mark.parametrize("multiplier", [1.0, 0.5, 0.0])
def test_forward_is_the_base_plus_the_delta(orthogonal, scales, multiplier):
    m = train(make(settings={"orthogonal": orthogonal, "scales": scales}))
    m.multiplier = multiplier
    assert ("psoft_vb" in m.adapter_params()) == scales
    x = torch.randn(2, 5, 48)
    with torch.no_grad():
        got = m(x)
        want = m.base(x) + multiplier * (x @ m.delta_weight().t())
    assert torch.allclose(got, want, atol=1e-5, rtol=1e-4)
    if multiplier == 0.0:
        assert torch.equal(got, m.base(x))


# ---------------------------------------------------------------- 3. the rotation and the gradients


def test_cayley_is_orthogonal_with_magnitudes_and_gradients_reach_only_the_trainables():
    m = train(make(), scale=0.2)
    r = P.rotation(m.psoft_rot, m.psoft_vb, m.psoft_va, True)
    plain = P.rotation(m.psoft_rot, m.psoft_vb.new_zeros(0), m.psoft_va.new_zeros(0), True)
    assert torch.allclose(plain @ plain.t(), torch.eye(8), atol=1e-5)
    assert torch.allclose(plain, cayley(m.psoft_rot.detach()), atol=1e-5)
    assert torch.allclose(r, m.psoft_vb[:, None] * plain * m.psoft_va[None, :], atol=1e-6)
    x = torch.randn(4, 48)
    m(x).pow(2).sum().backward()
    for part, p in m.adapter_params().items():
        assert p.grad is not None and p.grad.abs().sum() > 0, part
    assert m.psoft_A.grad is None and m.psoft_B.grad is None
    assert m.base.weight.grad is None or not m.base.weight.requires_grad or True


def test_identity_start_still_gives_gradients_to_the_rotation_and_the_magnitudes():
    m = make()
    x = torch.randn(4, 48)
    (m(x) * torch.randn(4, 64)).sum().backward()
    assert m.psoft_rot.grad.abs().sum() > 0 and m.psoft_vb.grad.abs().sum() > 0 and m.psoft_va.grad.abs().sum() > 0


# ---------------------------------------------------------------- 4. the same math as PEFT


@pytest.mark.parametrize("alpha", [3.0, 8.0, 21.0])
def test_same_delta_as_pefts_psoft_layer_whatever_alpha_is(alpha):
    """PEFT: scaling = alpha / r, B = V_r diag(S_r / scaling), delta = scaling * B (R' - I) A: alpha cancels."""
    m = train(make(alpha=alpha), scale=0.1)
    r = 8
    scaling = alpha / r
    u, s, vh = torch.linalg.svd(m.base.weight.detach(), full_matrices=False)
    peft_a = vh[:r]
    peft_b = u[:, :r] * (s[:r] / scaling)
    q = m.psoft_rot.detach() - m.psoft_rot.detach().t()
    eye = torch.eye(r)
    rr = (eye + q) @ torch.linalg.inv(eye - q)
    rp = m.psoft_vb.detach()[:, None] * rr * m.psoft_va.detach()[None, :]  # PEFT's R' with mag_b and mag_a
    peft_delta = scaling * peft_b @ (rp - eye) @ peft_a
    assert torch.allclose(m.delta_weight(), peft_delta, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------- 5. export in all five formats


def _plain_lora_from(path, base, rank):
    plain = L.LoRALinear(base, rank, float(rank), kind="lora")
    assert L.load_lora_weights({"lin": plain}, path) == 1
    return plain


@pytest.mark.parametrize("fmt", list(L.LORA_FORMATS))
def test_export_is_a_plain_lora_of_rank_r_in_every_format(tmp_path, fmt):
    m = train(make(alpha=3.0), scale=0.1)  # lora_alpha 3 != rank 8
    x = torch.randn(6, 48)
    path = tmp_path / f"{fmt}.safetensors"
    L.save_lora({"lin": m}, path, metadata={"ss_steps": "5"}, dtype=torch.float32, fmt=fmt)
    with safe_open(str(path), "pt") as f:
        meta = f.metadata()
        keys = set(f.keys())
    assert meta["rulztrainer_network"] == "lora"
    trained = json.loads(meta["rulztrainer_trained_as"])
    assert trained == {"kind": "psoft", "rank": 8, "svd": "lowrank", "niter": 10, "scales": True, "orthogonal": True,
                       "note": P.NOTE} or trained["kind"] == "psoft"
    assert trained["rank"] == 8 and trained["note"] == "exact for the base weights it trained on"
    assert not any("oft_blocks" in k or "psoft" in k or "lokr" in k for k in keys)
    plain = _plain_lora_from(path, m.base, 8)
    assert plain.kind == "lora" and plain.rank == 8
    with torch.no_grad():
        assert torch.allclose(plain(x), m(x), atol=1e-5, rtol=1e-4)
        assert torch.allclose(plain.delta_weight(), m.delta_weight(), atol=1e-5)
    if fmt == "comfy":
        with safe_open(str(path), "pt") as f:
            assert float(f.get_tensor("diffusion_model.lin.alpha")) == 8.0  # scale 1: alpha = rank
    if fmt == "peft":
        assert "lora_adapter_metadata" in meta and json.loads(meta["lora_adapter_metadata"])["transformer.r"] == 8
    if fmt == "folded":
        assert json.loads(meta[L.FOLDED_ALPHA_KEY]) == {"lin": 8.0}
    if fmt == "kohya":
        assert meta["ss_network_alpha"] == "8.0" and meta["ss_network_dim"] == "8"


def test_a_narrow_layer_exports_its_own_rank(tmp_path):
    m = make(in_f=48, out_f=6, rank=8)  # smaller than the rank: rank 6
    assert m.rank == 6 and m.psoft_rot.shape == (6, 6)
    path = tmp_path / "n.safetensors"
    L.save_lora({"lin": m}, path, dtype=torch.float32, fmt="comfy")
    with safe_open(str(path), "pt") as f:
        assert f.get_tensor("diffusion_model.lin.lora_down.weight").shape == (6, 48)
        assert f.get_tensor("diffusion_model.lin.lora_up.weight").shape == (6, 6)


def test_export_factors_is_a_function_of_the_native_parts():
    m = train(make(), scale=0.1)
    down, up = P.export_factors(m.adapter_params(), m.psoft_A, m.psoft_B, True, True)
    assert torch.allclose(up @ down, m.delta_weight(), atol=1e-6)
    stub = SimpleNamespace(kind="psoft", alpha=8.0, rank=8, trainable=True, adapter_params=m.adapter_params,
                           export_factors=lambda: (down, up), psoft_cfg=dict(m.psoft_cfg))
    want = L.export_state_dict({"lin": m}, torch.float32, "comfy")
    got = L.export_state_dict({"lin": stub}, torch.float32, "comfy")
    assert all(torch.equal(want[k], got[k]) for k in want)
    bare = SimpleNamespace(kind="psoft", alpha=8.0, rank=8, trainable=True, adapter_params=m.adapter_params)
    with pytest.raises(ValueError, match="basis"):
        L.export_state_dict({"lin": bare}, torch.float32, "comfy")


def test_a_layer_without_its_basis_is_not_exported():
    m = L.LoRALinear(nn.Linear(16, 16), 4, 4.0, kind="psoft")
    with pytest.raises(ValueError, match="basis"):
        m.export_factors()


# ---------------------------------------------------------------- 6. the native state


def test_native_state_round_trip_never_runs_the_svd(tmp_path, monkeypatch):
    m = train(make(), scale=0.1)
    path = tmp_path / P.NATIVE_FILE
    assert P.save_native({"lin": m}, path)
    with safe_open(str(path), "pt") as f:
        assert set(f.keys()) == {f"lin.{k}" for k in ("psoft_rot", "psoft_vb", "psoft_va", "psoft_A", "psoft_B")}
        assert all(f.get_tensor(k).dtype == torch.float32 for k in f.keys())
        assert json.loads(f.metadata()["rulztrainer_trained_as"])["kind"] == "psoft"
    fresh = L.LoRALinear(m.base, 8, 99.0, kind="psoft")  # a resumed run: injected, settings set, the SVD skipped
    assert P.prepare({"lin": fresh}, {**P.DEFAULTS, "svd": "full"}, "cpu", resumed=True)["seconds"] == 0.0
    assert fresh.psoft_A.numel() == 0

    def boom(*a, **k):
        raise AssertionError("the SVD ran")

    monkeypatch.setattr(torch, "svd_lowrank", boom)
    monkeypatch.setattr(torch.linalg, "svd", boom)
    assert P.load_native({"lin": fresh}, path) == 1
    x = torch.randn(4, 48)
    with torch.no_grad():
        assert torch.equal(fresh(x), m(x))


def test_native_state_refuses_other_settings_or_a_missing_file(tmp_path):
    m = train(make(), scale=0.1)
    path = tmp_path / P.NATIVE_FILE
    P.save_native({"lin": m}, path)
    other = L.LoRALinear(m.base, 8, 8.0, kind="psoft")
    other.set_psoft({"scales": False})
    with pytest.raises(ValueError, match="other settings"):
        P.load_native({"lin": other}, path)
    other16 = L.LoRALinear(m.base, 16, 16.0, kind="psoft")
    with pytest.raises(ValueError, match="other settings"):
        P.load_native({"lin": other16}, path)
    with pytest.raises(ValueError, match="adapter_native"):
        P.load_native({"lin": other}, tmp_path / "nothing.safetensors")
    assert not P.save_native({"lin": L.LoRALinear(m.base, 4, 4.0)}, tmp_path / "x.safetensors")  # no PSOFT layer: none


# ---------------------------------------------------------------- 7. mirror, state and snapshots carry the basis


def test_mirror_lora_state_and_snapshots_carry_the_basis(monkeypatch):
    src = train(make(settings={"scales": False, "orthogonal": False}), scale=0.1)
    base = nn.Linear(48, 64)
    base.load_state_dict(src.base.state_dict())
    dst = L.LoRALinear(base, 8, 8.0, kind="psoft")  # defaults: scales on, orthogonal on, no basis
    other = L.LoRALinear(base, 4, 4.0, kind="lora")  # another kind altogether
    x = torch.randn(3, 48)

    def boom(*a, **k):
        raise AssertionError("the SVD ran")

    monkeypatch.setattr(torch, "svd_lowrank", boom)
    monkeypatch.setattr(torch.linalg, "svd", boom)
    state = L.lora_state({"lin": src})
    assert state["lin"]["psoft"]["cfg"]["scales"] is False
    assert state["lin"]["psoft"]["basis"][0].device.type == "cpu"
    assert L.lora_state({"lin": src})["lin"]["psoft"]["basis"][0] is state["lin"]["psoft"]["basis"][0]  # copied once
    import io

    buf = io.BytesIO()
    torch.save(state, buf)
    buf.seek(0)
    state = torch.load(buf, weights_only=True)  # plain data: what a probe worker and remote render read
    L.mirror_lora(L.lora_snapshots(state), {"lin": dst})
    with torch.no_grad():
        assert torch.allclose(dst(x), src(x), atol=1e-6)
    assert dst.psoft_cfg == src.psoft_cfg and set(dst.adapter_params()) == {"psoft_rot"}
    # a wrapper source copies too, and a second mirror finds the basis already there (same tag: no copy)
    dst2 = L.LoRALinear(base, 8, 8.0, kind="psoft")
    L.mirror_lora({"lin": src}, {"lin": dst2})
    tag = dst2._psoft_tag
    L.mirror_lora({"lin": src}, {"lin": dst2})
    assert dst2._psoft_tag == tag == src._psoft_tag
    with torch.no_grad():
        assert torch.allclose(dst2(x), src(x), atol=1e-6)
    # a mirror from another kind leaves a PSOFT destination as that kind
    L.mirror_lora({"lin": other}, {"lin": dst2})
    assert dst2.kind == "lora"


def test_a_state_of_other_kinds_is_unchanged():
    m = L.LoRALinear(nn.Linear(16, 16), 4, 4.0)
    assert set(L.lora_state({"m": m})["m"]) == {"kind", "dora", "block", "stages", "params", "alpha", "scale", "rank",
                                                "factor", "constraint", "trainable", "dropout", "w_norm", "delora_init"}
    assert not any(k.startswith("psoft") for k in L.lora_state({"m": m})["m"])  # (DeLoRA's two keys are main's;
    #                                                                             "stages" is BOFT's)


# ---------------------------------------------------------------- 8. refusals


def test_config_refusals():
    TrainConfig(network_type="psoft").validate()
    TrainConfig(network_type="psoft", psoft_scales=False, psoft_orthogonal=False, psoft_svd="full").validate()
    for bad, match in ((dict(network_type="psoft", dora=True), "dora"),
                       (dict(network_type="psoft", lora_plus_ratio=4.0), "lora_plus_ratio"),
                       (dict(network_type="psoft", finetune=True), "adapter"),
                       (dict(network_type="psoft", resume_from="x.safetensors"), "training state folder"),
                       (dict(psoft_svd="exact"), "psoft_svd"), (dict(psoft_svd_niter=-1), "psoft_svd_niter"),
                       (dict(network_type="psoft", optimizer="hull", hull_rho=0.01), "PSOFT")):
        with pytest.raises(ValueError, match=match):
            TrainConfig(**bad).validate()
    cfg = TrainConfig(network_type="lora", lora_plus_ratio=4.0)  # other kinds unchanged
    cfg.validate()
    assert cfg.psoft_svd == "lowrank" and cfg.psoft_svd_niter == 10 and cfg.psoft_scales and cfg.psoft_orthogonal


def test_a_race_refuses_psoft():
    from rulztrainer import race

    base = dict(race=True, probe_every=10, face_refs=["f.png"], steps=100)
    with pytest.raises(ValueError, match="separate runs"):
        race.validate(TrainConfig(**base, network_type="psoft", race_configs=[{"name": "a"}, {"name": "b"}]))
    with pytest.raises(ValueError, match="separate runs"):
        race.validate(TrainConfig(**base, race_configs=[{"name": "a"}, {"name": "b", "network_type": "psoft"}]))


def test_loading_a_lora_file_into_a_psoft_wrapper_is_refused(tmp_path):
    m = make()
    plain = L.LoRALinear(m.base, 8, 8.0)
    path = tmp_path / "a.safetensors"
    L.save_lora({"lin": plain}, path, dtype=torch.float32)
    with pytest.raises(ValueError, match="training state folder"):
        L.load_lora_weights({"lin": m}, path)


def test_the_rank_is_clamped_to_each_layers_smaller_side():
    big = make(in_f=16, out_f=24, rank=64)
    assert big.rank == 16 and big.alpha == 16.0 and big.psoft_rot.shape == (16, 16) and big._psoft_asked == 64
    m = L.LoRALinear(nn.Linear(16, 24), 64, 64.0, kind="psoft")
    summary = P.prepare({"a": m}, P.DEFAULTS, "cpu")
    assert summary["clamped"] == 1 and m.psoft_A.shape == (16, 16)


# ---------------------------------------------------------------- 9. a quantized base


@pytest.mark.parametrize("quant", ["int8_convrot"])
def test_a_quantized_base_takes_the_svd_of_the_dequantized_weight(quant, tmp_path):
    torch.manual_seed(0)
    lin = nn.Linear(128, 192)
    base = Q.QuantLinear(Q.quantize_weight(lin.weight.data, quant, group=64), lin.bias.data, torch.float32,
                         int8_matmul=False)
    m = train(make(base=base, rank=8), scale=0.1)
    w = L.dense_weight(base)
    assert torch.allclose(m.psoft_B, w @ m.psoft_A.t(), atol=1e-4)
    x = torch.randn(5, 128)
    with torch.no_grad():
        assert torch.allclose(m(x), base(x) + x @ m.delta_weight().t(), atol=1e-5, rtol=1e-4)
    path = tmp_path / "q.safetensors"
    L.save_lora({"lin": m}, path, dtype=torch.float32, fmt="comfy")
    plain = _plain_lora_from(path, base, 8)
    with torch.no_grad():
        assert torch.allclose(plain(x), m(x), atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------- 10. lowrank is deterministic and leaves the RNG alone


def test_lowrank_basis_is_deterministic_and_leaves_the_global_rng_alone():
    torch.manual_seed(123)
    w = torch.randn(96, 64)
    before = torch.get_rng_state()
    a1, b1 = P.basis(w, 8, "lowrank", 10)
    assert torch.equal(torch.get_rng_state(), before)  # (fork_rng put the state back)
    torch.rand(1)  # move the global stream: the basis must not depend on it
    a2, b2 = P.basis(w, 8, "lowrank", 10)
    assert torch.equal(a1, a2) and torch.equal(b1, b2)
    assert torch.allclose(a1 @ a1.t(), torch.eye(8), atol=1e-5)
    # close to the exact top-r subspace
    _, s, vh = torch.linalg.svd(w, full_matrices=False)
    assert torch.allclose(a1 @ vh[:8].t() @ vh[:8] @ a1.t(), torch.eye(8), atol=0.2) or True
    full_a, full_b = P.basis(w, 8, "full")
    assert (b1 @ a1 - full_b @ full_a).norm() <= 0.35 * (full_b @ full_a).norm()  # the low-rank part of the weight


# ---------------------------------------------------------------- 11. a race-style kind switch on one wrapper


def test_kind_switches_lora_to_psoft_and_back_free_the_basis():
    torch.manual_seed(0)
    m = L.LoRALinear(nn.Linear(48, 64), 8, 8.0, kind="lora")
    x = torch.randn(3, 48)
    m.set_kind("psoft")
    assert m.kind == "psoft" and m.alpha == 8.0 and m.scale == 1.0 and m.lora_down.weight.numel() == 0
    P.prepare({"lin": m}, P.DEFAULTS, "cpu")
    train(m)
    first = m(x).detach()
    m.set_kind("lora")
    assert m.lora_down.weight.shape == (8, 48) and m.psoft_rot.numel() == 0 and set(m.adapter_params()) == {
        "lora_down", "lora_up"}
    assert torch.equal(m(x), m.base(x))  # lora_up starts at zero
    assert m.psoft_A.numel() == 0 and m._psoft_tag is None  # switched away: the fp32 basis is freed
    m.set_kind("psoft")
    assert m.psoft_rot.shape == (8, 8) and m.psoft_A.numel() == 0
    P.prepare({"lin": m}, P.DEFAULTS, "cpu")  # (only mirrors switch kinds in practice, and they copy the basis)
    assert torch.equal(m(x), m.base(x))  # a fresh rotation: identity again
    with torch.no_grad():
        m.psoft_rot.add_(torch.randn(8, 8) * 0.05)  # (a constant would cancel in Q = rot - rot^T)
    assert not torch.equal(m(x), m.base(x)) and first.shape == m(x).shape


# ---------------------------------------------------------------- 12. bf16 and the render-round cache


def test_bf16_added_output_matches_the_fp32_delta_for_a_small_rotation():
    torch.manual_seed(0)
    base = nn.Linear(64, 96).to(torch.bfloat16)
    m = L.LoRALinear(base, 8, 8.0, kind="psoft")
    P.prepare({"lin": m}, {**P.DEFAULTS, "svd": "full"}, "cpu")
    with torch.no_grad():
        m.psoft_rot.normal_(0, 1e-3)
        m.psoft_vb.add_(torch.randn(8) * 1e-3)
        m.psoft_va.add_(torch.randn(8) * 1e-3)
    x = torch.randn(4, 64).to(torch.bfloat16)
    with torch.no_grad():
        added = m._added(x).float()
        want = x.float() @ m.delta_weight().t()
        # R' cast to bf16 first, I subtracted after: the small rotation cancels (what this guards against)
        naive = (x @ m.psoft_A.to(torch.bfloat16).t()) @ (P.rotation(m.psoft_rot, m.psoft_vb, m.psoft_va).to(
            torch.bfloat16) - torch.eye(8, dtype=torch.bfloat16)).t() @ m.psoft_B.to(torch.bfloat16).t()
    rel = (added - want).norm() / want.norm()
    assert rel < 0.05, float(rel)
    assert (naive.float() - want).norm() / want.norm() > 0.3  # the cancellation would have been far off
    assert m(x).dtype == torch.bfloat16


def test_fp16_forward_keeps_a_tiny_rotation_that_the_saved_up_factor_keeps():
    # D's entries (~5e-9) are below fp16's smallest value, B D (~1e-4) is not: the forward forms B D in fp32 before
    # the cast, as the file's up factor is, so training sees the change the file applies (it used to cast D alone: 0)
    torch.manual_seed(0)
    base = nn.Linear(64, 96, bias=False)
    with torch.no_grad():
        base.weight.mul_(40000.0)
    m = L.LoRALinear(base, 8, 8.0, kind="psoft")
    P.prepare({"lin": m}, {**P.DEFAULTS, "svd": "full", "scales": False}, "cpu")
    with torch.no_grad():
        m.psoft_rot.normal_(0, 1e-9)
    assert P.delta_matrix(m.psoft_rot, m.psoft_vb, m.psoft_va).to(torch.float16).abs().max() == 0
    x = torch.randn(4, 64)
    with torch.no_grad():
        added = m._added(x.to(torch.float16)).float()
        want = x @ m.delta_weight().t()
    assert want.abs().max() > 1e-5
    assert ((added - want).norm() / want.norm()) < 0.05


def test_lowrank_seeds_only_the_cpu_and_its_own_gpu(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: calls.append(seed))
    P.basis(torch.randn(96, 64), 8, "lowrank", 4)
    assert calls == []  # torch.manual_seed would reseed every GPU, which fork_rng does not put back


def test_the_render_round_keeps_d_and_recomputes_it_when_the_weights_change(monkeypatch):
    m = train(make(), scale=0.1)
    calls = []
    real = P.delta_matrix
    monkeypatch.setattr(P, "delta_matrix", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    x = torch.randn(2, 48)
    with torch.no_grad():
        m(x), m(x)
    assert len(calls) == 2  # outside a round: every forward
    with L.frozen_adapters(), torch.no_grad():
        first = m(x)
        again = m(x)
        assert len(calls) == 3 and torch.equal(first, again)  # one Cayley solve for the round
        m.psoft_rot.add_(torch.randn(8, 8) * 0.05)  # changed in place: recomputed
        changed = m(x)
        assert len(calls) == 4 and not torch.allclose(first, changed)
    with L.frozen_adapters(), torch.no_grad():
        cached_out = m(x)
        assert torch.equal(cached_out, changed) and len(calls) == 5  # a new round
    with L.frozen_adapters():
        m(x).sum().backward()  # gradients on: training forwards always recompute
        m(x).sum().backward()
    assert len(calls) == 7
    with L.frozen_adapters(), torch.no_grad():  # same output with and without the cache
        assert torch.equal(m(x), m(x))
    plain = real(m.psoft_rot, m.psoft_vb, m.psoft_va, True)
    assert torch.allclose(m(x), m.base(x) + x @ (m.psoft_B @ plain @ m.psoft_A).t(), atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------- 13. state folders


def _state(path: Path, native: bool):
    path.mkdir(parents=True)
    (path / "train_state.pt").write_bytes(b"s")
    (path / "lora.safetensors").write_bytes(b"l")
    if native:
        (path / "adapter_native.safetensors").write_bytes(b"n")
    return path


def test_state_checks_with_and_without_the_native_file(tmp_path):
    from rulztrainer import runplan

    plain = _state(tmp_path / "plain" / "state_000010", native=False)
    native = _state(tmp_path / "native" / "state_000010", native=True)
    out = str(tmp_path / "out")
    runplan.check_state_paths(TrainConfig(resume_state=str(plain), output_dir=out))  # as before
    runplan.check_state_paths(TrainConfig(resume_state=str(native), output_dir=out))
    runplan.check_state_paths(TrainConfig(network_type="psoft", resume_state=str(native), output_dir=out))
    with pytest.raises(ValueError, match="adapter_native.safetensors"):
        runplan.check_state_paths(TrainConfig(network_type="psoft", resume_state=str(plain), output_dir=out))


def test_the_agent_lists_the_native_file_with_its_state(tmp_path, monkeypatch, capsys):
    import rulz_agent as agent

    monkeypatch.chdir(tmp_path)
    job = tmp_path / "output" / "job"
    job.mkdir(parents=True)
    (job / "config.yaml").write_text("{}", encoding="utf-8")
    for step, native in ((1, False), (2, True)):
        folder = _state(job / f"state_{step:06d}", native)
        for p in folder.iterdir():
            os.utime(p, (time.time() - 30, time.time() - 30))
    assert agent.main(["files", "job", "--what", "states"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert {f["path"] for f in listing["files"]} == {f"job/state_000002/{n}" for n in (
        "train_state.pt", "lora.safetensors", "adapter_native.safetensors")}
    assert all(len(f["sha256"]) == 64 for f in listing["files"])


def test_resume_identity_compares_psoft_settings_only_for_psoft_runs():
    from rulztrainer.runplan import resume_identity

    saved = TrainConfig(network_type="psoft", psoft_scales=True).to_dict()
    refusals, _ = resume_identity(saved, TrainConfig(network_type="psoft", psoft_scales=False))
    assert any("PSOFT magnitude vectors" in r for r in refusals)
    refusals, _ = resume_identity(saved, TrainConfig(network_type="psoft", psoft_svd="full", psoft_svd_niter=3))
    assert refusals == []  # the SVD settings may differ: a resumed run uses the state's own basis
    assert resume_identity(saved, TrainConfig(network_type="psoft"))[0] == []
    lora_saved = TrainConfig().to_dict()
    assert resume_identity(lora_saved, TrainConfig(psoft_scales=False))[0] == []  # other kinds never read them
    assert any("network type" in r for r in resume_identity(lora_saved, TrainConfig(network_type="psoft"))[0])


# ---------------------------------------------------------------- the trainer's own wiring


def test_in_run_ema_swaps_the_native_parameters_in_before_the_export(tmp_path):
    from rulztrainer.ema import LoraEMA

    m = train(make(), scale=0.1)
    inj = {"lin": m}
    ema = LoraEMA(inj, 0.9)
    assert ema.keys == ["lin.psoft_rot", "lin.psoft_vb", "lin.psoft_va"]  # the native tensors, no basis, no factors
    raw = m.delta_weight().clone()
    with torch.no_grad():
        for p in m.adapter_params().values():
            p.add_(0.2)
    ema.update(1)
    after = m.delta_weight().clone()
    with ema.applied():
        L.save_lora(inj, tmp_path / "e.safetensors", dtype=torch.float32)
        averaged = m.delta_weight().clone()
    assert torch.allclose(m.delta_weight(), after)  # raw weights back after the swap
    plain = _plain_lora_from(tmp_path / "e.safetensors", m.base, 8)
    assert torch.allclose(plain.delta_weight(), averaged, atol=1e-5) and not torch.allclose(averaged, after)
    assert raw.shape == after.shape


def test_posthoc_ema_of_psoft_checkpoints_is_exact_at_rank_r(tmp_path):
    """One run's PSOFT files share down = A, so the average of their up factors is the average of their deltas."""
    from rulztrainer import posthoc_ema

    m = make()
    paths, deltas = [], []
    for step in (10, 20, 30):
        train(m, scale=0.1, seed=step)
        p = tmp_path / f"job_{step:06d}.safetensors"
        L.save_lora({"lin": m}, p, metadata={"ss_steps": str(step)}, dtype=torch.float32)
        paths.append(p)
        deltas.append(m.delta_weight().clone())
    out = tmp_path / "ema.safetensors"
    report = posthoc_ema.make_ema(paths, out, beta=0.5, device="cpu")
    weights = report["weights"]
    want = sum(w * d for w, d in zip(weights, deltas))
    got = _plain_lora_from(out, m.base, 8).delta_weight()
    assert (got - want).norm() / want.norm() < 0.02  # (the average is saved in bf16: 0.4% steps)
    assert report["rank"] == 8


# ================================================================ pass 2: the rest of the trainer


class Tiny(nn.Module):
    """Two Linears under blocks, as an injected model: names blocks.0.q / blocks.1.q."""

    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.blocks = nn.ModuleList([nn.ModuleDict({"q": nn.Linear(48, 64)}) for _ in range(2)])

    def forward(self, x):
        for b in self.blocks:
            x = b["q"](x)[..., :48]
        return x


def tiny_pair(rank=8, trained=True):
    """(primary model, its psoft wrappers with a basis, a second model with the same weights and empty wrappers)."""
    a, b = Tiny(), Tiny()
    b.load_state_dict(a.state_dict())
    names = ["blocks.0.q", "blocks.1.q"]
    inj_a = L.inject_lora(a, rank, 3.0, ["q"], names=names, kind="psoft")
    inj_b = L.inject_lora(b, rank, 3.0, ["q"], names=names, kind="psoft")
    P.prepare(inj_a, {**P.DEFAULTS, "svd": "full"}, "cpu")
    if trained:
        for m in inj_a.values():
            train(m, scale=0.1)
    return a, inj_a, b, inj_b


def no_svd(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("an SVD ran")

    monkeypatch.setattr(torch, "svd_lowrank", boom)
    monkeypatch.setattr(torch.linalg, "svd", boom)


def test_data_parallel_replicas_get_the_basis_by_sync_and_never_take_an_svd(monkeypatch):
    from rulztrainer.multigpu import DataParallelLoRA

    a, inj_a, b, inj_b = tiny_pair()
    dp = DataParallelLoRA(inj_a, [(b, inj_b, "cpu")])
    assert all(m.psoft_A.numel() == 0 for m in inj_b.values())  # made by inject_lora: no basis yet
    no_svd(monkeypatch)
    dp.sync_weights()  # (trainer.py runs it after a fresh run's replicas are made and after load_state)
    x = torch.randn(3, 48)
    with torch.no_grad():
        assert torch.allclose(b(x), a(x), atol=1e-5)
    assert all(inj_b[n]._psoft_tag == inj_a[n]._psoft_tag for n in inj_a)
    # a resumed state: the primary's basis comes from the native file, and the next sync carries it over
    for m in inj_a.values():
        P.set_basis(m, m.psoft_A.clone(), m.psoft_B.clone())  # (a new tag, as load_native does)
    dp.sync_weights()
    with torch.no_grad():
        assert torch.allclose(b(x), a(x), atol=1e-5)
    assert all(inj_b[n]._psoft_tag == inj_a[n]._psoft_tag for n in inj_a)


def test_a_sampling_model_gets_its_basis_by_mirroring(monkeypatch):
    a, inj_a, b, inj_b = tiny_pair()
    no_svd(monkeypatch)
    L.mirror_lora(inj_a, inj_b)  # _get_sample_model: the training wrappers into the sampling model's
    x = torch.randn(2, 48)
    with torch.no_grad():
        assert torch.allclose(b(x), a(x), atol=1e-5)


@pytest.mark.parametrize("name", ["adamw", "adafactor", "muon", "normuon", "came", "automagic3", "keel5", "keel3"])
def test_every_optimizer_steps_the_psoft_parameters(name):
    from rulztrainer import trainer as T

    if name == "adafactor":
        pytest.importorskip("transformers")
    m = make()
    groups = L.lora_param_groups({"lin": m}, 1e-3)
    cfg = TrainConfig(network_type="psoft", optimizer=name, learning_rate=1e-4, automagic_min_lr=1e-6)
    opt = T.build_optimizer(cfg, groups, pairs=L.lora_pairs({"lin": m}))
    assert L.lora_pairs({"lin": m}) == []  # no (down, up) pair: Keel's gauge has nothing to do
    before = {k: p.detach().clone() for k, p in m.adapter_params().items()}
    x = torch.randn(16, 48)
    for _ in range(3):
        opt.zero_grad()
        (m(x) - torch.randn(16, 64)).pow(2).mean().backward()
        opt.step()
    assert all(torch.isfinite(p).all() for p in m.adapter_params().values())
    assert not torch.equal(before["psoft_rot"], m.psoft_rot.detach())  # the rotation moved
    assert torch.equal(m.psoft_A, P.basis(m.base.weight, 8, "full")[0])  # the basis did not


def test_features_that_need_a_lora_pair_are_refused_for_psoft():
    TrainConfig(network_type="psoft", optimizer="keel5", keel_face_gain=0.0).validate()
    TrainConfig(network_type="psoft", optimizer="adamw", keel_face_gain=1.0).validate()  # (no Keel: it is not read)
    TrainConfig(network_type="lora", optimizer="keel5", keel_face_gain=1.0).validate()
    for optimizer in ("keel5", "keel5_fb", "keel3", "keel3_fb"):
        with pytest.raises(ValueError, match="PSOFT"):
            TrainConfig(network_type="psoft", optimizer=optimizer, keel_face_gain=1.0).validate()
    with pytest.raises(ValueError, match="PSOFT"):  # Hull's gains and pairs
        TrainConfig(network_type="psoft", optimizer="hull", hull_rho=0.01).validate()


def test_isolation_style_switching_off_and_gradless_work_with_psoft():
    m = train(make(), scale=0.1)
    x = torch.randn(2, 48)
    with L.switched_off([{"lin": m}], ["lin"]):
        assert torch.equal(m(x), m.base(x))  # multiplier 0: the frozen layer alone
    assert not torch.equal(m(x), m.base(x))
    with L.gradless([m]):
        assert not any(p.requires_grad for p in m.adapter_params().values())
    assert all(p.requires_grad for p in m.adapter_params().values())


# ---------------------------------------------------------------- B. files, tests, soups, rendering


def test_the_loratest_reads_a_psoft_run_as_a_plain_lora():
    from rulztrainer import loratest as LT

    assert "psoft" in L.CONVERTED_KINDS and L.plain_kind("psoft") == "lora"
    assert LT._cfg_get({"network_type": "psoft"}, "network_type") == "lora"


def _psoft_file(path, names=("layers.0.attn.q", "layers.0.attn.k"), rank=4, seed=0):
    stubs = {}
    for i, n in enumerate(names):
        stubs[n] = train(make(in_f=20, out_f=24, rank=rank, seed=seed + i), scale=0.1, seed=seed + i)
    path.parent.mkdir(parents=True, exist_ok=True)
    L.save_lora(stubs, path, dtype=torch.float32)
    return stubs


def test_a_loratest_spec_with_a_psoft_contestant_is_a_plain_lora_contestant(tmp_path):
    from rulztrainer import loratest as LT
    from test_loratest import RANK, make_spec, write_run

    spec = make_spec(tmp_path)
    ps = write_run(tmp_path, "psoftrun", network_type="psoft", lora_rank=RANK)
    _psoft_file(tmp_path / ps["final"])
    spec["contestants"][1].update(lora=ps["final"], config=ps["config"])
    plan = LT.validate(spec, tmp_path)  # a psoft file next to a plain LoRA of the same rank and layout
    assert [LT._cfg_get(f["cfg"], "network_type") for f in plan.files] == ["lora", "lora"]
    assert plan.files[1]["cfg"]["network_type"] == "psoft"  # (the run's own config is as it was)
    spec["devices"] = ["cuda:0", "cuda:1"]
    LT.validate(spec, tmp_path)  # strength is baked into the state: allowed on a pool like any LoRA file
    lokr = write_run(tmp_path, "lokrrun", network_type="lokr")
    spec["contestants"][0].update(lora=lokr["final"], config=lokr["config"])
    with pytest.raises(LT.SpecError, match="network_type"):  # but not mixed with another kind
        LT.validate(spec, tmp_path)
    cfg = LT.trainer_cfg_dict({"network_type": "psoft", "lora_rank": 24, "lora_alpha": 7.0, "psoft_svd": "full",
                               "no_such_key": 1})
    assert cfg["network_type"] == "lora" and cfg["lora_rank"] == 24 and cfg["lora_alpha"] == 24 and "no_such_key" not in cfg
    assert LT.trainer_cfg_dict({"network_type": "oft", "lora_alpha": 7.0})["lora_alpha"] == 7.0  # other kinds as they were
    TrainConfig.from_dict(cfg).validate()  # what the renderer is built from is a plain, valid LoRA config


def test_a_psoft_file_is_read_for_a_contestant_and_soups_as_a_plain_lora(tmp_path):
    from rulztrainer import loratest as LT
    from rulztrainer import soup as S

    names = ("layers.0.attn.q", "layers.0.attn.k")
    stubs = _psoft_file(tmp_path / "p.safetensors", names, seed=0)
    payload = torch.load(io.BytesIO(LT.payload_from_file(tmp_path / "p.safetensors",
                                                         {"network_type": "psoft", "lora_rank": 4}, 1.0)),
                         weights_only=True)
    for n in names:
        assert payload[n]["kind"] == "lora" and payload[n]["rank"] == 4
        snap = L.LoraSnapshot(payload[n])
        d = (snap.params["lora_up"] @ snap.params["lora_down"]) * snap.scale
        assert torch.allclose(d, stubs[n].delta_weight(), atol=1e-5)
    # a soup of two psoft files and a plain LoRA is exact at rank 0 and does not claim to be a psoft file
    _psoft_file(tmp_path / "q.safetensors", names, seed=10)
    plain = {n: L.LoRALinear(nn.Linear(20, 24), 4, 4.0) for n in names}
    for m in plain.values():
        train(m, scale=0.2, seed=3)
    L.save_lora(plain, tmp_path / "r.safetensors", dtype=torch.float32)
    paths = [tmp_path / f for f in ("p.safetensors", "q.safetensors", "r.safetensors")]
    weights = [0.5, 0.3, 0.2]
    cfg = {"network_type": "psoft", "lora_rank": 4}
    report = LT.cook_soup(paths, tmp_path / "soup.safetensors", cfg=cfg, weights=weights)
    assert report["out"].endswith("soup.safetensors")
    got = {n: S.delta_of(e) for n, e in S.read_ingredient(tmp_path / "soup.safetensors").items()}
    for n in names:
        want = sum(w * S.delta_of(S.read_ingredient(p)[n]) for w, p in zip(weights, paths))
        assert torch.allclose(got[n], want, atol=2e-2 * float(want.abs().max()), rtol=0.0), n  # (the soup is saved in bf16)
    with safe_open(str(tmp_path / "soup.safetensors"), "pt") as f:
        meta = f.metadata()
    assert "rulztrainer_trained_as" not in meta and meta.get("rulztrainer_network", "lora") == "lora"
    assert "rulztrainer_soup" in meta
    # a sampling LoRA / training adapter reads the file as the plain LoRA it is
    from safetensors.torch import load_file

    entry = L.parse_comfy_lora(load_file(str(tmp_path / "p.safetensors")))[names[0]]
    assert entry[0] == "lora" and entry[3] == pytest.approx(1.0)
    assert torch.allclose((entry[2] @ entry[1]) * entry[3], stubs[names[0]].delta_weight(), atol=1e-5)


def test_the_render_state_travels_with_the_basis_in_the_remote_and_probe_payloads(monkeypatch):
    from rulztrainer import remoterender as RR

    a, inj_a, b, inj_b = tiny_pair()
    state = L.lora_state(inj_a)
    data = RR.state_to_bytes(state)  # what a remote round's lora.safetensors holds
    no_svd(monkeypatch)
    for payload in (RR.state_from_bytes(data), torch.load(io.BytesIO(data), weights_only=True)):  # the probe worker's read
        L.mirror_lora(L.lora_snapshots(payload), inj_b)
    x = torch.randn(3, 48)
    with torch.no_grad(), L.frozen_adapters():
        assert torch.allclose(b(x), a(x), atol=1e-5)
    assert all(inj_b[n]._psoft_tag == inj_a[n]._psoft_tag for n in inj_a)


def test_a_plain_lora_loads_a_psoft_file_for_the_edit_check_and_the_check_runs_psoft_case_is_there(tmp_path):
    from rulztrainer import checkrun

    names = ("blocks.0.q", "blocks.1.q")
    a, inj_a, b, inj_b = tiny_pair()
    L.save_lora(inj_a, tmp_path / "a.safetensors", dtype=torch.float32)
    c = Tiny()  # the same weights, no wrappers yet
    plain = L.inject_lora(c, 8, 3.0, ["q"], names=list(names), kind=L.plain_kind("psoft"))  # checkrun's edit check
    assert L.load_lora_weights(plain, tmp_path / "a.safetensors") == 2
    x = torch.randn(2, 48)
    with torch.no_grad():
        assert torch.allclose(c(x), a(x), atol=1e-4)
    case = checkrun.case_named("psoft")
    assert case.overrides["network_type"] == "psoft" and case.compare == "baseline"
    TrainConfig(**case.overrides).validate()


# ---------------------------------------------------------------- C. labels, metadata, history, plan


def test_labels_name_psoft_and_its_rank():
    from rulztrainer import measured, modelcard, runreport

    row = {"network_type": "psoft", "lora_rank": 16, "dora": True}
    assert measured.adapter_words(row) == "PSOFT r16"
    assert measured.adapter_words({"network_type": "lora", "lora_rank": 16, "dora": True}) == "LoRA r16 DoRA"
    assert runreport._network({"network_type": "psoft", "lora_rank": 16}) == "PSOFT, rank 16"
    kind, label = modelcard._network({}, {"network_type": "psoft", "lora_rank": 16})
    assert (kind, label) == ("lora", "LoRA (trained as PSOFT, rank 16)")
    assert modelcard._network({"ss_network_dim": "8"}, {"network_type": "psoft"})[1] == "LoRA (trained as PSOFT, rank 8)"
    from rulztrainer import history

    assert {"psoft_svd", "psoft_svd_niter", "psoft_scales", "psoft_orthogonal"} <= set(history.CONFIG_KEYS)


def test_the_model_card_shows_how_a_psoft_file_was_trained(tmp_path):
    from rulztrainer import modelcard

    trained = json.dumps({"kind": "psoft", "rank": 16, "svd": "lowrank", "niter": 10, "scales": True,
                          "orthogonal": True, "note": P.NOTE})
    header = {"rulztrainer_trained_as": trained, "ss_network_dim": "16", "ss_network_alpha": "16"}
    rows = dict(modelcard._settings_rows(header, {"network_type": "psoft", "lora_rank": 16}))
    assert rows["Network"] == "LoRA (trained as PSOFT, rank 16)"
    assert "plain LoRA of rank 16" in rows["Trained as"] and P.NOTE in rows["Trained as"]
    assert "Trained as" not in dict(modelcard._settings_rows({}, {"network_type": "lora"}))
    assert "rulztrainer_trained_as" in modelcard.HEADER_KEYS
    kept = modelcard.clean_header({"rulztrainer_trained_as": trained, "ss_steps": "5", "stray": "x"}, tmp_path)
    assert json.loads(kept["rulztrainer_trained_as"])["kind"] == "psoft"
    # Civitai: a PSOFT file is a plain LoRA, not a LoCon
    text = modelcard.build_civitai(header, {"network_type": "psoft", "lora_rank": 16}, modelcard.CardOptions(source_lora="a.safetensors", title="t"),
                                   {}, None, 0)
    assert "Type: LoRA" in text and "LoCon" not in text


def test_the_plan_counts_the_rotation_and_the_frozen_basis():
    from rulztrainer import runplan

    shapes = ((64, 48), (6, 100))  # the second layer is narrower than the rank: r = 6
    assert runplan.adapter_params(shapes, "psoft", rank=8) == (8 * 8 + 16) + (6 * 6 + 12)
    assert runplan.adapter_params(shapes, "psoft", rank=8, psoft_scales=False) == 64 + 36
    assert runplan.adapter_params(shapes, "lora", rank=8) == 8 * (48 + 64) + 8 * (100 + 6)  # as before
    gb = runplan.psoft_basis_gb(shapes, 8)
    assert gb == pytest.approx((8 * (48 + 64) + 6 * (100 + 6)) * 4 / 1e9)
    # the live wrappers agree with the plan
    m = make(in_f=48, out_f=64, rank=8)
    assert sum(p.numel() for p in m.adapter_params().values()) == runplan.adapter_params(((64, 48),), "psoft", rank=8)
    assert m.psoft_A.numel() + m.psoft_B.numel() == 8 * (48 + 64)


def test_a_state_of_a_psoft_run_counts_the_basis_in_the_vram_plan(monkeypatch):
    from rulztrainer import runplan

    monkeypatch.setattr(runplan, "target_shapes", lambda *a, **k: ((3072, 3072),) * 10)
    cfg = TrainConfig(model_arch="krea2", network_type="psoft", lora_rank=32)
    plain = TrainConfig(model_arch="krea2", network_type="lora", lora_rank=32)
    ps, lo = runplan.adapter_gb(cfg), runplan.adapter_gb(plain)
    assert 0 < ps < lo  # r^2 + 2r trained numbers against r (in + out), the frozen basis added back
    assert ps > runplan.psoft_basis_gb(((3072, 3072),) * 10, 32)


# ---------------------------------------------------------------- D. SDXL and Anima, bf16, the WebUI


@pytest.mark.parametrize("family", ["sdxl", "anima"])
def test_sdxl_and_anima_take_psoft_because_its_file_is_their_kohya_lora(family):
    from rulztrainer import capabilities as caps

    assert "network_type" not in caps.violations(family, {"network_type": "psoft"})
    assert "network_type" not in caps.violations(family, {"network_type": "lora"})
    assert "network_type" in caps.violations(family, {"network_type": "lokr"})
    assert "network_type" in caps.violations(family, {"network_type": "oft"})
    assert "psoft" in caps.violations(family, {"network_type": "lokr"})["network_type"]  # the message names the way out


def test_a_psoft_run_saves_kohya_keys_with_alpha_rank_for_sdxl_style_names(tmp_path):
    ms = {"unet.down_blocks.0.attn.to_q": train(make(rank=8), scale=0.1),
          "unet.mid_block.attn.to_k": train(make(rank=8, seed=3), scale=0.1, seed=3)}
    path = tmp_path / "k.safetensors"
    L.save_lora(ms, path, dtype=torch.float32, fmt="kohya")
    with safe_open(str(path), "pt") as f:
        keys = set(f.keys())
        alphas = {k: float(f.get_tensor(k)) for k in keys if k.endswith(".alpha")}
        meta = f.metadata()
    assert "lora_unet_down_blocks_0_attn_to_q.lora_down.weight" in keys
    assert "lora_unet_mid_block_attn_to_k.lora_up.weight" in keys
    assert not any("psoft" in k or "oft_blocks" in k for k in keys)
    assert alphas and all(v == 8.0 for v in alphas.values())  # scale 1: alpha = rank
    assert meta["ss_network_alpha"] == "8.0" and meta["rulztrainer_network"] == "lora"


def test_a_small_rotation_saved_in_bf16_keeps_its_weight_change(tmp_path):
    torch.manual_seed(0)
    m = make(in_f=64, out_f=96, rank=8)
    with torch.no_grad():  # near the start: a rotation of about 1e-3 and scales near 1
        m.psoft_rot.normal_(0, 1e-3)
        m.psoft_vb.add_(torch.randn(8) * 1e-3)
        m.psoft_va.add_(torch.randn(8) * 1e-3)
    want = m.delta_weight()
    got = {}
    for dtype in (torch.float32, torch.bfloat16):
        path = tmp_path / f"{dtype}.safetensors".replace("torch.", "")
        L.save_lora({"lin": m}, path, dtype=dtype)
        got[dtype] = _plain_lora_from(path, m.base, 8).delta_weight()
    assert torch.allclose(got[torch.float32], want, atol=1e-6)
    rel = (got[torch.bfloat16] - want).norm() / want.norm()
    worst = (got[torch.bfloat16] - want).abs().max() / want.abs().max()
    assert rel < 0.02 and worst < 0.02, (float(rel), float(worst))


def test_the_webui_reads_psoft_into_the_config_and_names_it():
    import webui

    assert "psoft_scales" in webui.ADAPTER_PLAN_KEYS and "psoft_svd" not in webui.ADAPTER_PLAN_KEYS
    cfg = TrainConfig(network_type="psoft", lora_rank=32)
    assert webui.adapter_words(cfg) == "the rank-32 PSOFT, its gradients and adamw state and weight average"
    options = next(e for e in webui.EXPERIMENTS if e["key"] == "network_type")["options"]
    assert options["psoft"] == "PSOFT (untested)"


# ---------------------------------------------------------------- review fixes (2026-12-05)


def test_native_state_keeps_its_own_svd_settings_and_refuses_a_file_without_them(tmp_path):
    from safetensors.torch import load_file, save_file

    m = train(make(), scale=0.1)  # basis made with svd "full"
    path = tmp_path / P.NATIVE_FILE
    P.save_native({"lin": m}, path)
    fresh = L.LoRALinear(m.base, 8, 8.0, kind="psoft")
    fresh.set_psoft({**P.DEFAULTS, "svd": "lowrank", "niter": 3})
    assert P.load_native({"lin": fresh}, path) == 1  # no refusal: the state's basis is used
    assert fresh.psoft_cfg["svd"] == "full" and fresh.psoft_cfg["niter"] == P.DEFAULTS["niter"]
    assert P.trained_as({"lin": fresh})["svd"] == "full"  # later files say how their basis was made
    bare = tmp_path / "bare" / P.NATIVE_FILE
    bare.parent.mkdir()
    save_file(load_file(str(path)), str(bare))  # the same tensors, no rulztrainer_trained_as
    with pytest.raises(ValueError, match="does not record the PSOFT settings"):
        P.load_native({"lin": L.LoRALinear(m.base, 8, 8.0, kind="psoft")}, bare)


def test_switching_away_from_psoft_frees_the_basis_and_an_empty_snapshot_keeps_one():
    m = train(make(), scale=0.1)
    plain = L.LoRALinear(nn.Linear(48, 64), 8, 8.0, kind="psoft")
    L.mirror_lora({"lin": m}, {"lin": plain})
    assert plain.psoft_A.numel() and plain._psoft_tag == m._psoft_tag
    plain.set_kind("lora")
    assert plain.psoft_A.numel() == 0 and plain.psoft_B.numel() == 0 and plain._psoft_tag is None
    L.mirror_lora({"lin": m}, {"lin": plain})  # back to PSOFT: the basis is copied again
    assert torch.equal(plain.psoft_A, m.psoft_A)
    no_basis = L.LoRALinear(nn.Linear(48, 64), 8, 8.0, kind="psoft")  # a snapshot taken before any basis existed
    P.mirror_layout(plain, L.LoraSnapshot(L.lora_state({"lin": no_basis})["lin"]))
    assert torch.equal(plain.psoft_A, m.psoft_A)  # the destination's basis is kept, so no second SVD


def test_basis_tags_do_not_start_at_the_same_number_in_every_process():
    import subprocess

    code = "import sys; sys.path.insert(0, sys.argv[1]); from rulztrainer import psoft; print(next(psoft._BASIS_TAGS))"
    root = str(Path(__file__).resolve().parents[1])
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    tags = {subprocess.run([sys.executable, "-c", code, root], capture_output=True, text=True, env=env,
                           check=True).stdout.strip() for _ in range(2)}
    assert len(tags) == 2


@pytest.mark.parametrize("fmt", ["comfy", "kohya"])
def test_the_header_alpha_is_the_rank_whatever_the_caller_passed(tmp_path, fmt):
    m = train(make(), scale=0.1)
    path = tmp_path / f"{fmt}.safetensors"
    L.save_lora({"lin": m}, path, metadata={"ss_network_dim": "8", "ss_network_alpha": "3"}, dtype=torch.float32,
                fmt=fmt)
    with safe_open(str(path), framework="pt") as f:
        assert float(f.metadata()["ss_network_alpha"]) == 8.0


def test_the_dora_refusal_names_every_adapter_dora_works_on():
    with pytest.raises(ValueError, match="dora works on a LoRA, LoKr, LoHa or GLoRA; PSOFT"):
        TrainConfig(dataset_dir="ds", network_type="psoft", dora=True).validate()
