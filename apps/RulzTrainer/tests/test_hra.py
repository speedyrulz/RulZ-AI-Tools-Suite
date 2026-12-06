"""HRA (network_type hra): the Householder math, the forward against W H on plain and quantized bases, the export as an
exact plain LoRA in every format, the unchanged exports of the other kinds, the native state for resume, a race
configuration, mirroring, the config refusals, and soup / post-hoc EMA of HRA files. CPU only."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import hra  # noqa: E402
from rulztrainer import lora as L  # noqa: E402
from rulztrainer import quant as Q  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


def explicit_h(u: torch.Tensor) -> torch.Tensor:
    """H = H_1 H_2 ... H_r with H_i = I - 2 v_i v_i^T, in float64."""
    u = u.double()
    h = torch.eye(u.shape[0], dtype=torch.float64)
    for i in range(u.shape[1]):
        v = u[:, i] / u[:, i].norm()
        h = h @ (torch.eye(u.shape[0], dtype=torch.float64) - 2.0 * torch.outer(v, v))
    return h


def _layer(in_f=32, out_f=48, rank=8, base=None, seed=0, moved=0.2):
    torch.manual_seed(seed)
    m = L.LoRALinear(base if base is not None else nn.Linear(in_f, out_f), rank, 99.0, kind="hra")
    if moved:
        with torch.no_grad():
            m.hra_u.add_(torch.randn(m.hra_u.shape, generator=torch.Generator().manual_seed(seed + 1)) * moved)
    return m


# ------------------------------------------------------------------ the math

def test_v_and_t_are_the_product_of_reflections():
    torch.manual_seed(0)
    u = torch.randn(24, 6)
    v, t = hra.householder_vt(u)
    h = torch.eye(24, dtype=torch.float64) - (v.double() @ t.double()) @ v.double().T
    assert torch.allclose(h, explicit_h(u), atol=1e-5)
    assert torch.allclose(h @ h.T, torch.eye(24, dtype=torch.float64), atol=1e-5)  # orthogonal
    assert torch.allclose(t, torch.triu(t))  # upper triangular


def test_init_is_the_identity_with_a_live_gradient():
    m = _layer(moved=0.0)
    assert m.hra_u.shape == (32, 8) and list(m.adapter_params()) == ["hra_u"] and m.scale == 1.0
    assert m.lora_down.weight.numel() == 0 and m.oft_blocks.numel() == 0
    assert torch.equal(m.hra_u[:, 0::2], m.hra_u[:, 1::2])  # identical pairs
    assert m.delta_weight().abs().max() < 1e-6
    x = torch.randn(4, 32)
    assert torch.allclose(m(x), m.base(x), atol=1e-5)
    m(x).pow(2).sum().backward()
    g = m.hra_u.grad
    assert torch.isfinite(g).all() and g.abs().sum() > 0


def test_odd_or_oversized_rank_is_refused():
    with pytest.raises(ValueError, match="even"):
        L.LoRALinear(nn.Linear(32, 16), 7, 7.0, kind="hra")
    model = nn.Sequential(nn.Linear(6, 8))
    with pytest.raises(ValueError, match=r"larger than the 6 input features of 0"):
        L.inject_lora(model, 8, 8.0, [], names=["0"], kind="hra")
    with pytest.raises(ValueError, match="even"):
        L.inject_lora(nn.Sequential(nn.Linear(16, 8)), 5, 5.0, [], names=["0"], kind="hra")


# ------------------------------------------------------------------ the forward

@pytest.mark.parametrize("s", [1.0, 0.5])
def test_forward_is_w_h(s):
    m = _layer()
    x = torch.randn(3, 5, 32)
    m.multiplier = s
    h = explicit_h(m.hra_u.detach()).float()
    w = m.base.weight.detach()
    ref = nn.functional.linear(x, w + s * (w @ h - w), m.base.bias)
    with torch.no_grad():
        assert torch.allclose(m(x), ref, atol=2e-5, rtol=1e-4)
    m.multiplier = 0.0
    with torch.no_grad():
        assert torch.equal(m(x), m.base(x))


def test_forward_in_bf16_stays_close_to_the_fp32_projection():
    torch.manual_seed(0)
    lin = nn.Linear(64, 48).to(torch.bfloat16)
    m = _layer(base=lin, in_f=64, moved=0.3)
    x = torch.randn(4, 7, 64)
    with torch.no_grad():
        ours = m(x.to(torch.bfloat16)).float()
        ref = nn.functional.linear(x.to(torch.bfloat16).float(), lin.weight.float() @ explicit_h(m.hra_u).float(),
                                   lin.bias.float())
    assert (ours - ref).norm() / ref.norm() < 0.03
    # near the init the change is tiny: fp32 projections keep it, bf16 ones lose it (measured 190 to 820 percent)
    u = hra.init_u(64, 8, generator=torch.Generator().manual_seed(3))
    u = u + 1e-3 * torch.randn(u.shape, generator=torch.Generator().manual_seed(4))
    xb = x.to(torch.bfloat16)
    ref_dx = hra.input_delta(xb.float(), u)
    dx = hra.input_delta(xb, u)
    assert dx.dtype == torch.bfloat16 and (dx.float() - ref_dx).norm() / ref_dx.norm() < 0.02
    v, t = hra.householder_vt(u)
    naive = ((xb @ v.bfloat16()) @ t.T.bfloat16()) @ v.T.bfloat16()
    assert (naive.float() - ref_dx).norm() / ref_dx.norm() > 0.1


@pytest.mark.parametrize("s", [1.0, 0.5])
def test_forward_on_an_int8_base(s):
    torch.manual_seed(0)
    lin = nn.Linear(128, 64)
    base = Q.QuantLinear(Q.quantize_weight(lin.weight.data, "int8_convrot", group=64), lin.bias.data, torch.float32,
                         int8_matmul=False)
    m = _layer(in_f=128, out_f=64, rank=8, base=base)
    m.multiplier = s
    x = torch.randn(5, 128)
    w = L.dense_weight(base)
    h = explicit_h(m.hra_u.detach()).float()
    ref = nn.functional.linear(x, w + s * (w @ h - w), lin.bias)
    with torch.no_grad():
        assert torch.allclose(m(x), ref, atol=1e-4, rtol=1e-4)


def test_projection_gradients_check_in_float64():
    torch.manual_seed(0)
    x = torch.randn(3, 4, 6, dtype=torch.float64, requires_grad=True)
    v = torch.randn(6, 4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(hra._Project.apply, (x, v))
    u = torch.randn(6, 4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: hra.input_delta(a, b), (x, u))


def test_the_input_dtype_and_gradients_follow_the_input():
    m = _layer(in_f=32, out_f=16, rank=4, base=nn.Linear(32, 16).to(torch.bfloat16))
    x = torch.randn(2, 32, dtype=torch.bfloat16, requires_grad=True)
    m(x).float().pow(2).sum().backward()
    assert x.grad.dtype == torch.bfloat16 and m.hra_u.grad.dtype == torch.float32


def test_checkpointing_gives_the_same_gradients():
    from torch.utils.checkpoint import checkpoint

    m = _layer()
    x = torch.randn(3, 32)
    m(x).pow(2).sum().backward()
    plain = m.hra_u.grad.clone()
    m.hra_u.grad = None
    checkpoint(m, x, use_reentrant=False).pow(2).sum().backward()
    assert torch.allclose(m.hra_u.grad, plain, atol=1e-6)


# ------------------------------------------------------------------ the export

FORMATS = L.LORA_FORMATS


def _change_of(path, fmt) -> torch.Tensor:
    state = load_file(str(path))
    peft = L.read_peft_metadata(path)
    entries = L.parse_comfy_lora(state, default_alpha=peft.get("lora_alpha"), alpha_pattern=peft.get("alpha_pattern"))
    assert len(entries) == 1
    kind, down, up, scale = next(iter(entries.values()))
    assert kind == "lora"
    return (up @ down) * scale


@pytest.mark.parametrize("dtype,tol", [("fp32", 1e-4), ("bf16", 0.01)])
@pytest.mark.parametrize("fmt", FORMATS)
def test_every_format_holds_the_exact_weight_change(tmp_path, fmt, dtype, tol):
    m = _layer(rank=8, moved=0.05)
    path = tmp_path / "x.safetensors"
    L.save_lora({"blocks.0.lin": m}, path, metadata={"ss_steps": 3, "rulztrainer_trained_as": "stale"}, dtype=dtype,
                fmt=fmt)
    want = m.base.weight.detach() @ (explicit_h(m.hra_u.detach()).float() - torch.eye(32))
    got = _change_of(path, fmt)
    assert (got - want).norm() / want.norm() < tol
    meta = L.read_metadata(path)
    assert meta["rulztrainer_network"] == "lora"
    assert json.loads(meta["rulztrainer_trained_as"]) == {"kind": "hra", "rank": 8}
    assert "rulztrainer_trained_as_args" not in meta
    if fmt == "kohya":
        assert meta["ss_network_module"] == "networks.lora" and meta["ss_network_dim"] == "8"
        assert float(meta["ss_network_alpha"]) == 8.0
    if fmt == "peft":
        assert json.loads(meta["lora_adapter_metadata"])["transformer.r"] == 8
    assert not any(k.endswith(("hra_u", ".oft_blocks")) for k in load_file(str(path)))


def test_the_file_loads_into_a_plain_lora_and_gives_the_same_layer(tmp_path):
    m = _layer(rank=8, moved=0.1)
    path = tmp_path / "x.safetensors"
    L.save_lora({"lin": m}, path, dtype="fp32")
    plain = L.LoRALinear(m.base, 8, 8.0, kind="lora")
    assert L.load_lora_weights({"lin": plain}, path) == 1
    x = torch.randn(4, 32)
    with torch.no_grad():
        assert torch.allclose(plain(x), m(x), atol=1e-4)
    assert L.plain_kind("hra") == "lora" and L.plain_kind("oft") == "oft"


def test_export_on_an_int8_base_uses_the_dequantized_weight(tmp_path):
    torch.manual_seed(0)
    lin = nn.Linear(128, 64)
    base = Q.QuantLinear(Q.quantize_weight(lin.weight.data, "int8_convrot", group=64), lin.bias.data, torch.float32,
                         int8_matmul=False)
    m = _layer(in_f=128, out_f=64, base=base)
    path = tmp_path / "q.safetensors"
    L.save_lora({"lin": m}, path, dtype="fp32")
    want = m.delta_weight()
    assert (_change_of(path, "comfy") - want).norm() / want.norm() < 1e-4


def test_a_stub_without_its_frozen_layer_is_an_error():
    stub = SimpleNamespace(kind="hra", rank=4, alpha=4.0, trainable=True, dora=False, multiplier=1.0,
                           adapter_params=lambda: {"hra_u": torch.randn(16, 4)})
    with pytest.raises(ValueError, match="frozen layer"):
        L.export_state_dict({"a": stub}, torch.float32)
    stub.base = nn.Linear(16, 8)  # (a race view carries its frozen layer the same way)
    sd = L.export_state_dict({"a": stub}, torch.float32)
    assert sd["diffusion_model.a.lora_down.weight"].shape == (4, 16)


# ------------------------------------------------------------------ the other kinds are unchanged

GOLDEN = {  # sha256 prefixes of the exports (tensors and the file's metadata) made by the code before HRA existed
    "lora/comfy": "8ea01914f30103d8", "lora/peft": "8633205b979eeef8", "lora/folded": "1e3c0acc54f52c2d",
    "lora/comfy_ab": "05e94749ae04fd78", "lora/kohya": "30d8d68ae8ef4540",
    "lora+dora/comfy": "1bfac383152001fb", "lora+dora/peft": "d8526723e6e367b0",
    "lora+dora/folded": "d4220c93e94eb29b", "lora+dora/comfy_ab": "e0fb28d047d83fe1", "lora+dora/kohya": "ValueError",
    "lokr/comfy": "9c85d0aa07f751b2", "lokr/peft": "6b2eb49289f68937", "lokr/folded": "9c85d0aa07f751b2",
    "lokr/comfy_ab": "9c85d0aa07f751b2", "lokr/kohya": "ValueError",
    "lokr+dora/comfy": "f2dad6c255764c9f", "lokr+dora/peft": "d0ffe4fc2b9f7f59", "lokr+dora/folded": "f2dad6c255764c9f",
    "lokr+dora/comfy_ab": "f2dad6c255764c9f", "lokr+dora/kohya": "ValueError",
    "oft/comfy": "2513e5cbc4ccccd8", "oft/peft": "5194e8fd6a22cd3a", "oft/folded": "2513e5cbc4ccccd8",
    "oft/comfy_ab": "2513e5cbc4ccccd8", "oft/kohya": "ValueError",
}


def test_existing_kinds_export_byte_for_byte_as_before(tmp_path):
    got = {}
    for kind, dora in (("lora", False), ("lora", True), ("lokr", False), ("lokr", True), ("oft", False)):
        torch.manual_seed(7)
        mods = {}
        for i, (o, n) in enumerate(((24, 16), (16, 24))):
            m = L.LoRALinear(nn.Linear(n, o), 4, 8.0, kind=kind, factor=4, block=8,
                             constraint=0.05 if kind == "oft" else 0.0, dora=dora)
            g = torch.Generator().manual_seed(i)
            with torch.no_grad():
                for p in m.adapter_params().values():
                    p.add_(torch.randn(p.shape, generator=g) * 0.1)
            mods[f"blocks.{i}.lin"] = m
        view = L.plain_view(mods)  # no converted module: the very same modules
        assert view.keys() == mods.keys() and all(view[k] is mods[k] for k in mods)
        for fmt in L.LORA_FORMATS:
            key = f"{kind}{'+dora' if dora else ''}/{fmt}"
            try:
                sd = L.export_state_dict(mods, torch.bfloat16, fmt)
            except ValueError:
                got[key] = "ValueError"
                continue
            h = hashlib.sha256()
            for k in sorted(sd):
                h.update(k.encode())
                h.update(sd[k].to(torch.float32).numpy().tobytes())
            p = tmp_path / "x.safetensors"
            L.save_lora(mods, p, metadata={"ss_steps": 5}, dtype=torch.bfloat16, fmt=fmt)
            with safe_open(str(p), "pt") as f:
                meta = f.metadata()
            assert "rulztrainer_trained_as" not in meta
            h.update(json.dumps(meta, sort_keys=True).encode())
            got[key] = h.hexdigest()[:16]
        # (DoRA's magnitudes are fp32 column norms: left out of the pinned hashes, which must hold on any CPU)
    assert {k: v for k, v in got.items() if "dora" not in k} == {k: v for k, v in GOLDEN.items() if "dora" not in k}
    assert {k: v == "ValueError" for k, v in got.items() if "dora" in k and "kohya" in k} ==         {k: True for k in GOLDEN if "dora" in k and "kohya" in k}


# ------------------------------------------------------------------ native state and resume

def test_the_native_state_round_trips_exactly(tmp_path):
    a = {"x": _layer(seed=1), "y": _layer(seed=2)}
    path = tmp_path / hra.NATIVE_FILE
    assert hra.save_native(a, path) == 2
    with safe_open(str(path), "pt") as f:
        assert set(f.keys()) == {"x.hra_u", "y.hra_u"}
        assert json.loads(f.metadata()["rulztrainer_trained_as"]) == {"kind": "hra", "rank": 8}
    b = {"x": _layer(seed=5), "y": _layer(seed=6)}
    assert hra.load_native(b, path) == 2
    assert all(torch.equal(a[k].hra_u, b[k].hra_u) for k in a)
    none = tmp_path / "none.safetensors"
    assert hra.save_native({"p": L.LoRALinear(nn.Linear(8, 8), 2, 2.0)}, none) == 0 and not none.exists()
    wrong = {"x": _layer(rank=4), "y": _layer(rank=4)}
    with pytest.raises(ValueError, match="lora_rank differs"):
        hra.load_native(wrong, path)
    with pytest.raises(ValueError, match="has no z.hra_u"):
        hra.load_native({"z": _layer()}, path)
    with pytest.raises(ValueError, match="not an HRA layer"):
        hra.load_native({"x": L.LoRALinear(nn.Linear(16, 32), 8, 8.0)}, path)


def test_delora_and_hra_native_writers_leave_each_other_alone(tmp_path):
    """All write adapter_native.safetensors into a state folder (the trainer calls each): each must write nothing for
    the other kind, or one would overwrite the other's file."""
    from rulztrainer import delora as delora_mod

    h = {"x": _layer(seed=1)}
    d = {"x": L.LoRALinear(nn.Linear(16, 32), 8, 8.0, kind="delora")}
    other = tmp_path / "other.safetensors"
    assert delora_mod.save_native(h, other) == 0 and not other.exists()
    assert hra.save_native(d, other) == 0 and not other.exists()
    from rulztrainer import psoft as psoft_mod  # (PSOFT's native file has the same name too)

    p = {"x": L.LoRALinear(nn.Linear(16, 32), 8, 8.0, kind="psoft")}
    assert not psoft_mod.save_native(h, other) and not other.exists()
    assert hra.save_native(p, other) == 0 and not other.exists()
    path = tmp_path / hra.NATIVE_FILE
    assert hra.save_native(h, path) == 1
    delora_mod.save_native(h, path)  # (what save_state does next for a DeLoRA run: nothing here)
    assert set(load_file(str(path))) == {"x.hra_u"}


def test_a_lora_file_cannot_resume_an_hra_run(tmp_path):
    m = _layer()
    L.save_lora({"lin": m}, tmp_path / "f.safetensors", dtype="fp32")
    with pytest.raises(ValueError, match="plain LoRA of their change"):
        L.load_lora_weights({"lin": m}, tmp_path / "f.safetensors")


def test_load_state_wants_the_native_file(tmp_path):
    from rulztrainer.trainer import Trainer

    m = _layer()
    state = tmp_path / "state_000010"
    state.mkdir()
    L.save_lora({"lin": m}, state / "lora.safetensors", dtype="fp32")
    fake = SimpleNamespace(arch=None, cfg=None)
    with pytest.raises(ValueError, match="has no adapter_native.safetensors: an HRA run resumes from the state folder"):
        Trainer.load_state(fake, state, {"lin": m}, None, None, None, None)


def test_check_state_paths_requires_the_native_file(tmp_path):
    from rulztrainer.runplan import check_state_paths

    state = tmp_path / "state_000010"
    state.mkdir()
    (state / "train_state.pt").write_bytes(b"x")
    (state / "lora.safetensors").write_bytes(b"x")
    job = tmp_path / "job"
    cfg = SimpleNamespace(job_dir=lambda: job, resume_state=str(state), network_type="hra")
    with pytest.raises(ValueError, match="adapter_native.safetensors"):
        check_state_paths(cfg)
    (state / hra.NATIVE_FILE).write_bytes(b"x")
    check_state_paths(cfg)
    check_state_paths(SimpleNamespace(job_dir=lambda: job, resume_state=str(state), network_type="lora"))


def test_the_expert_pair_keeps_the_hra_vectors_on_the_adapter_device():
    """A Wan 2.2 A14B pair moves the idle expert's frozen weights to the CPU: the Householder vectors are adapter
    tensors (the optimizer holds their state on the training device), so they stay. Every kind's parts are listed."""
    from rulztrainer.wan22 import pair

    assert {p for parts in L.PARTS.values() for p in parts} <= set(pair.ADAPTER_PARTS)
    m = _layer()
    assert id(m.hra_u) in pair.adapter_tensors(nn.ModuleList([m]))


# ------------------------------------------------------------------ race, mirror, optimizer groups

def test_a_race_configuration_of_kind_hra(tmp_path):
    from rulztrainer import race

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 8))
    wrappers = L.inject_lora(model, 4, 4.0, [], names=["0", "2"], kind="lora")
    cfg = SimpleNamespace(lora_rank=4, lora_alpha=4.0, lora_dropout=0.0, network_type="hra", dora=True)
    v = race.Variant(0, "hra", cfg, {}, ["0", "2"])
    v.init_lora(wrappers, 3)
    assert set(v.weights["0"]) == {"hra_u"} and v.label == "HRA rank 4" and v.scale == 1.0 and not v.dora
    assert v.weights["0"]["hra_u"].shape == (16, 4)
    race.swap_in(v, wrappers)
    m = wrappers["0"]
    assert m.kind == "hra" and m.hra_u.shape == (16, 4) and m.lora_down.weight.numel() == 0
    x = torch.randn(2, 16)
    assert torch.allclose(model(x), model[2].base(torch.relu(model[0].base(x))), atol=1e-5)  # identity at the start
    with torch.no_grad():
        m.hra_u.add_(torch.randn(m.hra_u.shape) * 0.3)
    race.swap_out(v, wrappers)
    parked = v.view()
    path = tmp_path / "r.safetensors"
    L.save_lora(parked, path, dtype="fp32", fmt="comfy")  # stubs with no layer of their own: bases from the view
    want = wrappers["0"].base.weight.detach() @ (explicit_h(parked["0"].adapter_params()["hra_u"]).float() - torch.eye(16))
    state = load_file(str(path))
    got = state["diffusion_model.0.lora_up.weight"] @ state["diffusion_model.0.lora_down.weight"]
    assert torch.allclose(got, want, atol=1e-4)
    assert json.loads(L.read_metadata(path)["rulztrainer_trained_as"]) == {"kind": "hra", "rank": 4}
    master_v = race.Variant(1, "hra2", cfg, {}, ["0", "2"])
    master_v.init_lora(wrappers, 4)
    master_v.build_master()
    L.save_lora(master_v.master, tmp_path / "m.safetensors", dtype="fp32")
    assert set(load_file(str(tmp_path / "m.safetensors"))) >= {"diffusion_model.0.lora_up.weight"}
    # a stub whose frozen layer is not reachable is an error, not a wrong file
    bare = race.Variant(2, "bare", cfg, {}, ["0"])
    bare.weights["0"] = {"hra_u": torch.randn(16, 4)}
    with pytest.raises(ValueError, match="frozen layer"):
        L.save_lora(bare.view(), tmp_path / "b.safetensors")


def test_mirror_and_lora_state_carry_hra():
    a = nn.Sequential(nn.Linear(16, 8))
    b = nn.Sequential(nn.Linear(16, 8))
    src = L.inject_lora(a, 4, 4.0, [], names=["0"], kind="hra")
    dst = L.inject_lora(b, 4, 4.0, [], names=["0"], kind="lora")
    with torch.no_grad():
        src["0"].hra_u.add_(torch.randn(16, 4))
    L.mirror_lora(src, dst)
    assert dst["0"].kind == "hra" and torch.equal(dst["0"].hra_u, src["0"].hra_u) and dst["0"].scale == 1.0
    state = L.lora_state(src)
    assert set(state["0"]["params"]) == {"hra_u"} and state["0"]["kind"] == "hra"
    snap = L.lora_snapshots(torch.load(__import__("io").BytesIO(_dump(state)), weights_only=True))
    other = L.inject_lora(nn.Sequential(nn.Linear(16, 8)), 4, 4.0, [], names=["0"], kind="lora")
    L.mirror_lora(snap, other)
    assert torch.equal(other["0"].hra_u, src["0"].hra_u)
    x = torch.randn(3, 16)
    dst["0"].base.load_state_dict(src["0"].base.state_dict())
    with torch.no_grad():
        assert torch.allclose(src["0"](x), dst["0"](x), atol=1e-6)


def _dump(obj) -> bytes:
    import io

    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def test_param_groups_put_hra_in_the_plain_group():
    inj = L.inject_lora(nn.Sequential(nn.Linear(16, 8)), 4, 4.0, [], names=["0"], kind="hra")
    groups = L.lora_param_groups(inj, 1e-4, plus_ratio=16.0, oft_scaled=True)
    assert len(groups) == 1 and groups[0]["name"] == "lora" and groups[0]["lr"] == 1e-4
    assert groups[0]["params"][0] is inj["0"].hra_u
    assert L.lora_pairs(inj) == []
    assert L.adapter_label("hra", 16) == "HRA rank 16"


def test_in_run_ema_averages_hra_u():
    from rulztrainer.ema import LoraEMA

    inj = {"a": _layer(seed=1)}
    ema = LoraEMA(inj, 0.5)
    assert ema.keys == ["a.hra_u"] and ema.params[0] is inj["a"].hra_u


# ------------------------------------------------------------------ the config

def test_config_refusals():
    TrainConfig(network_type="hra", lora_rank=16).validate()
    for bad, match in ((dict(dora=True), "dora"), (dict(lora_dropout=0.1), "no dropout"),
                       (dict(lora_rank=15), "even"), (dict(finetune=True), "adapter")):
        with pytest.raises(ValueError, match=match):
            TrainConfig(network_type="hra", **bad).validate()
    with pytest.raises(ValueError, match="hull"):
        TrainConfig(network_type="hra", optimizer="hull").validate()
    from rulztrainer.config import alpha_scaled_lora, alpha_scale_reason, weight_noise_reason

    cfg = TrainConfig(network_type="hra")
    assert "HRA" in weight_noise_reason(cfg) and "HRA" in alpha_scale_reason(cfg) and not alpha_scaled_lora(cfg)


def test_sdxl_and_anima_accept_hra():
    from rulztrainer import capabilities

    for arch in ("sdxl", "anima"):
        rules = capabilities._TABLES[arch]
        rule = next(r for r in rules if r.key == "network_type")
        assert "hra" in rule.only and "lora" in rule.only


def test_the_size_estimate_counts_in_times_rank():
    from rulztrainer.runplan import adapter_params

    assert adapter_params([(48, 32), (16, 64)], "hra", rank=8) == (32 + 64) * 8


# ------------------------------------------------------------------ soup and post-hoc EMA of HRA files

def test_soup_and_posthoc_ema_of_hra_files_are_plain_lora_averages(tmp_path):
    from rulztrainer import posthoc_ema, soup

    base = nn.Linear(32, 48)
    paths, changes = [], []
    for i in range(2):
        m = _layer(base=base, seed=10 + i, moved=0.1)
        path = tmp_path / f"run_{(i + 1) * 100:06d}.safetensors"
        L.save_lora({"blocks.0.lin": m}, path, metadata={"ss_steps": (i + 1) * 100}, dtype="fp32")
        paths.append(path)
        changes.append(m.delta_weight())
    avg = (changes[0] + changes[1]) / 2
    ing = [soup.read_ingredient(p) for p in paths]
    stubs, report = soup.cook(ing, [0.5, 0.5], rank=0)
    out = soup.save(stubs, tmp_path / "soup.safetensors", [str(p) for p in paths], report)
    got = _change_of(out, "comfy")
    assert (got - avg).norm() / avg.norm() < 1e-2  # (soup saves bf16)
    meta = L.read_metadata(out)
    assert "rulztrainer_trained_as" not in meta and "rulztrainer_soup" in meta
    ema_out = tmp_path / "ema.safetensors"
    posthoc_ema.make_ema(paths, ema_out, beta=0.5, rank=0)
    meta = L.read_metadata(ema_out)  # (copied from the newest HRA file: its trained_as must not carry over)
    assert "rulztrainer_trained_as" not in meta and "rulztrainer_posthoc_ema" in meta
    w = posthoc_ema.ema_weights([100, 200], 0.5, None, None)
    want = w[0] * changes[0] + w[1] * changes[1]
    assert (_change_of(ema_out, "comfy") - want).norm() / want.norm() < 1e-2


def test_a_kind_switch_onto_a_wrapper_of_another_rank_uses_the_new_rank():
    from rulztrainer import race

    model = nn.Sequential(nn.Linear(16, 8))
    wrappers = L.inject_lora(model, 5, 5.0, [], names=["0"], kind="lora")  # an odd rank on the wrapper
    v = race.Variant(0, "hra", SimpleNamespace(lora_rank=4, lora_alpha=4.0, lora_dropout=0.0, network_type="hra"), {}, ["0"])
    v.init_lora(wrappers, 1)
    race.swap_in(v, wrappers)
    assert wrappers["0"].kind == "hra" and wrappers["0"].hra_u.shape == (16, 4) and wrappers["0"].rank == 4
    src = L.inject_lora(nn.Sequential(nn.Linear(16, 8)), 6, 6.0, [], names=["0"], kind="hra")
    dst = L.inject_lora(nn.Sequential(nn.Linear(16, 8)), 5, 5.0, [], names=["0"], kind="lora")
    L.mirror_lora(src, dst)
    assert dst["0"].hra_u.shape == (16, 6) and dst["0"].rank == 6


# ------------------------------------------------------------------ resume through the trainer's own save_state / load_state

def _hra_trainer(tmp_path, inj):
    from rulztrainer import archs
    from rulztrainer.ema import LoraEMA
    from rulztrainer.trainer import Status, Trainer

    tr = Trainer.__new__(Trainer)
    tr.cfg = TrainConfig(job_name="t", output_dir=str(tmp_path), lora_ema=0.9, lora_save_dtype="fp32",
                         network_type="hra", lora_rank=8, lora_dropout=0.0, optimizer="adamw")
    tr.job_dir = tmp_path
    tr.arch = archs.arch_by_name("moss_image")
    tr.status = Status(tmp_path / "status.json")
    tr.dp = tr.balancer = tr.race = None
    tr.res_stage = 0
    tr.replicas = [(nn.Module(), inj, "cpu")]
    tr.ema = LoraEMA(inj, 0.9)
    tr.resumed_ema = None
    return tr


def _hra_step(inj, opt, x):
    opt.zero_grad()
    inj["lin"](x).square().mean().backward()
    opt.step()


def test_a_resumed_hra_run_continues_exactly_like_an_uninterrupted_one(tmp_path):
    import copy
    import random

    from rulztrainer.ema import LoraEMA
    from rulztrainer.runplan import resume_identity
    from rulztrainer.trainer import build_optimizer, build_scheduler, load_train_state

    torch.manual_seed(3)
    frozen = nn.Linear(32, 48)
    xs = [torch.randn(4, 32) for _ in range(3)]
    inj = {"lin": _layer(base=copy.deepcopy(frozen), moved=0.0)}
    tr = _hra_trainer(tmp_path, inj)
    opt = build_optimizer(tr.cfg, list(L.lora_parameters(inj)))
    sched = build_scheduler(tr.cfg, opt)
    for x in xs[:2]:
        _hra_step(inj, opt, x)
        tr.ema.update(images=4)
    gen, rng = torch.Generator().manual_seed(0), random.Random(0)
    state = tr.save_state(2, inj, opt, sched, gen, rng)
    assert (state / hra.NATIVE_FILE).is_file()
    _hra_step(inj, opt, xs[2])  # the uninterrupted run's third step

    # a fresh run on the same frozen layer, other starting vectors: load_state brings back the vectors exactly
    inj2 = {"lin": _layer(base=copy.deepcopy(frozen), seed=7, moved=0.3)}
    tr2 = _hra_trainer(tmp_path, inj2)
    opt2 = build_optimizer(tr2.cfg, list(L.lora_parameters(inj2)))
    tr2.load_state(state, inj2, opt2, build_scheduler(tr2.cfg, opt2), gen, rng)
    saved_u = load_file(str(state / hra.NATIVE_FILE))["lin.hra_u"]
    assert torch.equal(inj2["lin"].hra_u.detach(), saved_u)
    _hra_step(inj2, opt2, xs[2])
    assert torch.equal(inj2["lin"].hra_u.detach(), inj["lin"].hra_u.detach())  # same next step, bit for bit
    ema2 = LoraEMA(inj2, 0.9)
    ema2.load_state_dict(tr2.resumed_ema)
    assert ema2.images == 8 and ema2.keys == tr.ema.keys and "lin.hra_u" in ema2.keys

    # the state's plain-LoRA file says lora, but its saved config says hra: a plain LoRA run is refused
    saved = load_train_state(state)["config"]
    refusals, _ = resume_identity(saved, TrainConfig(network_type="lora", lora_rank=8))
    assert any("network type hra" in r for r in refusals)
    assert not resume_identity(saved, tr.cfg)[0]


def test_the_model_card_calls_an_hra_file_a_lora_trained_as_hra():
    """Like DeLoRA's and PSOFT's: the file is a plain LoRA, so the card's network is LoRA, with what it was trained as."""
    from rulztrainer import modelcard

    assert modelcard._network({}, {"network_type": "hra", "lora_rank": 16}) == ("lora", "LoRA (trained as HRA, rank 16)")
    header = {"rulztrainer_trained_as": json.dumps(hra.trained_as(8)), "ss_network_dim": "8"}
    assert modelcard._network(header, {}) == ("lora", "LoRA (trained as HRA, rank 8)")
