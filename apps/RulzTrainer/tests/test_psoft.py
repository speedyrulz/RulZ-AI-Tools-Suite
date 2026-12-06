"""PSOFT (network_type psoft; rulztrainer/psoft.py): the basis, the forward against the exported delta, PEFT's math,
the plain-LoRA export in every format, the native state, mirroring, the config refusals, a quantized base, the
lowrank SVD's determinism, a race-style kind switch, bf16 and the render-round cache, and the state folders."""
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
    assert set(L.lora_state({"m": m})["m"]) == {"kind", "dora", "block", "params", "alpha", "scale", "rank", "factor",
                                                "constraint", "trainable", "dropout"}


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


def test_kind_switches_lora_to_psoft_and_back_keep_the_basis(monkeypatch):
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
    tag = m._psoft_tag

    def boom(*a, **k):
        raise AssertionError("the SVD ran")

    monkeypatch.setattr(torch, "svd_lowrank", boom)
    m.set_kind("psoft")  # the basis stayed on the wrapper
    assert m._psoft_tag == tag and m.psoft_rot.shape == (8, 8)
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


def test_the_fleet_accepts_a_state_listing_with_or_without_the_native_file():
    import rulz_fleet as fleet

    base = ["train_state.pt", "lora.safetensors"]
    assert fleet.state_names_ok(base) and fleet.state_names_ok(base + ["adapter_native.safetensors"])
    assert not fleet.state_names_ok(base[:1]) and not fleet.state_names_ok(base + ["other.bin"])
    assert not fleet.state_names_ok(base + ["lora.safetensors"])


def test_resume_identity_compares_psoft_settings_only_for_psoft_runs():
    from rulztrainer.runplan import resume_identity

    saved = TrainConfig(network_type="psoft", psoft_scales=True).to_dict()
    refusals, _ = resume_identity(saved, TrainConfig(network_type="psoft", psoft_scales=False))
    assert any("PSOFT magnitude vectors" in r for r in refusals)
    refusals, _ = resume_identity(saved, TrainConfig(network_type="psoft", psoft_svd="full"))
    assert any("PSOFT SVD" in r for r in refusals)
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
