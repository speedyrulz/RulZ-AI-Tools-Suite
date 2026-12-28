"""NoRA (lora_init: nora_init and nora, rulztrainer/nora.py): the formula and its gradients, the start, the files every
export path writes, the fused paths, resume, races and the refusals. CPU, tiny models."""
from __future__ import annotations

import copy
import dataclasses
import io
import json
import logging
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rulztrainer import lora as L  # noqa: E402
from rulztrainer import nora  # noqa: E402
from rulztrainer import quant as Q  # noqa: E402
from rulztrainer import race as R  # noqa: E402
from rulztrainer import remoterender  # noqa: E402
from rulztrainer import trainer as T  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.ema import LoraEMA  # noqa: E402
from rulztrainer.multigpu import DataParallelLoRA  # noqa: E402
from test_run_safety import _job, _prepare, _status, rig  # noqa: E402,F401  (rig: the tiny-model run fixture)


def _norm(a):  # the reference, written from the paper's formula
    return a / (torch.sqrt((a * a).sum(dim=0, keepdim=True)) + 1e-6)


def _layer(dora=False, seed=0, flag=True, rank=3, n=6, k=8):
    torch.manual_seed(seed)
    m = L.LoRALinear(nn.Linear(k, n), rank, float(rank) / 2, dora=dora)
    with torch.no_grad():
        m.lora_down.weight.copy_(torch.randn(rank, k) * 0.3)
        m.lora_up.weight.copy_(torch.randn(n, rank) * 0.2)
        if dora:
            m.dora_scale.copy_(m.base.weight.norm(dim=0) * 1.1)
    m.nora = flag
    return m


# ---------------------------------------------------------------- 1. forward and gradients


@pytest.mark.parametrize("dora", [False, True])
@pytest.mark.parametrize("zero_column", [False, True])
def test_forward_and_gradients_equal_the_formula(dora, zero_column):
    m = _layer(dora)
    if zero_column:
        with torch.no_grad():
            m.lora_down.weight[:, 2] = 0.0
    x, g = torch.randn(5, 8), torch.randn(5, 6)
    y = m(x)
    y.backward(g)
    w, bias = m.base.weight.detach(), m.base.bias.detach()
    a = m.lora_down.weight.detach().clone().requires_grad_(True)
    b = m.lora_up.weight.detach().clone().requires_grad_(True)
    if zero_column:  # (the reference's sqrt has no gradient at 0: torch's norm gives the zero column none)
        an = a / (a.norm(dim=0, keepdim=True) + 1e-6)
    else:
        an = _norm(a)
    delta = b @ an * m.scale
    mag = None
    if dora:
        mag = m.dora_scale.detach().clone().requires_grad_(True)
        col = mag / ((w + delta.detach()).norm(dim=0) + L.DORA_EPS)
        ref = (x * col) @ (w + delta).T + bias
    else:
        ref = x @ (w + delta).T + bias
    ref.backward(g)
    torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-5)
    assert torch.isfinite(m.lora_down.weight.grad).all() and torch.isfinite(y).all()
    torch.testing.assert_close(m.lora_down.weight.grad, a.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(m.lora_up.weight.grad, b.grad, rtol=1e-4, atol=1e-5)
    if dora:
        torch.testing.assert_close(m.dora_scale.grad, mag.grad, rtol=1e-4, atol=1e-5)


def test_the_helper_is_safe_on_empty_tensors_and_set_kind_clears_the_flag():
    for shape in ((0, 8), (0, 0), (3, 0)):
        assert nora.normalize(torch.empty(shape)).shape == shape
    m = _layer()
    m.set_kind("lora")
    assert m.nora
    m.set_kind("lokr")
    assert not m.nora


# ---------------------------------------------------------------- 2, 3. the start; off is as before


class _Two(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(3)
        self.a, self.b = nn.Linear(8, 8), nn.Linear(8, 8)

    def forward(self, x):
        return self.b(self.a(x))


def _injected():
    torch.manual_seed(11)
    model = _Two().requires_grad_(False)
    return model, L.inject_lora(model, 3, 3.0, [], names=["a", "b"])


def _start(cfg, inj, race_rows=None):
    fake = SimpleNamespace(ft=None, race_rows=race_rows, replicas=[(None, inj, "cpu")])
    T.Trainer._nora_init_start(fake, cfg, inj)
    T.Trainer._nora_start(fake, cfg, inj)


@pytest.mark.parametrize("init", ["default", "eva", "nora_init", "nora"])
def test_the_start_draws_nothing_and_only_nora_init_moves_lora_down(init, caplog):
    caplog.set_level(logging.WARNING, logger="rulztrainer")
    _, plain = _injected()
    model, inj = _injected()
    state = torch.get_rng_state()
    _start(TrainConfig(lora_init=init), inj)
    assert torch.equal(torch.get_rng_state(), state)
    for name, m in inj.items():
        assert m.nora is (init == "nora")
        assert torch.equal(m.lora_up.weight, plain[name].lora_up.weight)
        down = plain[name].lora_down.weight
        if init == "nora_init":
            torch.testing.assert_close(m.lora_down.weight.norm(dim=0), torch.ones(8), rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(m.lora_down.weight, _norm(down))
            assert torch.count_nonzero(m.delta_weight()) == 0
        else:
            assert torch.equal(m.lora_down.weight, down)
        if init != "nora":  # off: the very parameter, so the ops are the ones of before
            assert m.effective_down() is m.lora_down.weight
    assert ("nora" in L.lora_state(inj)["a"]) is (init == "nora")
    assert ("learning rate" in caplog.text) is init.startswith("nora")


def test_nora_init_on_resume_from_starts_only_the_layers_the_file_leaves_out(rig, tmp_path):
    cfg, _, _ = rig
    cfg = dataclasses.replace(cfg, job_name="first", lora_init="nora_init", steps=1)
    _prepare(cfg)
    seen = {}

    def run(c):
        real = T.Trainer._nora_start

        def spy(self, cfg_, inj):
            real(self, cfg_, inj)
            seen.update({n: m.lora_down.weight.detach().clone() for n, m in inj.items()})
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(T.Trainer, "_nora_start", spy)
            _go(c)
        return dict(seen)

    start = run(cfg)
    names = sorted(start)
    assert len(names) > 1
    kept = names[0]
    state = {f"{L.COMFY_PREFIX}{kept}.lora_down.weight": torch.full_like(start[kept], 0.25).cpu()}
    out = next(f for f in sorted(_job(cfg).glob("*.safetensors")))
    file = load_file(str(out))
    up = f"{L.COMFY_PREFIX}{kept}.lora_up.weight"
    assert up in file
    state[up] = file[up]
    state[f"{L.COMFY_PREFIX}{kept}.alpha"] = file[f"{L.COMFY_PREFIX}{kept}.alpha"]
    save_file(state, str(tmp_path / "part.safetensors"))
    got = run(dataclasses.replace(cfg, job_name="second", resume_from=str(tmp_path / "part.safetensors")))
    assert torch.all(got[kept] == 0.25)
    for n in names[1:]:
        torch.testing.assert_close(got[n].norm(dim=0), torch.ones_like(got[n][0]), rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("extra", [{"resume_state": "state_000003"}])
def test_nora_init_is_not_applied_again_on_a_resume(extra):
    _, plain = _injected()
    _, inj = _injected()
    _start(TrainConfig(lora_init="nora_init", **extra), inj)
    assert all(torch.equal(m.lora_down.weight, plain[n].lora_down.weight) and not m.nora for n, m in inj.items())


@pytest.mark.parametrize("extra", [{"soup_files": ["a.safetensors"]}, {"noise_files": ["a.safetensors"]}])
def test_a_soup_or_noise_job_takes_neither(extra):
    for init in ("nora", "nora_init"):
        _, plain = _injected()
        _, inj = _injected()
        _start(TrainConfig(lora_init=init, **extra), inj)
        assert all(torch.equal(m.lora_down.weight, plain[n].lora_down.weight) and not m.nora for n, m in inj.items())


# ---------------------------------------------------------------- 4. every file and copy holds Norm(A)


def _trained(dora):
    model, inj = _injected()
    if dora:
        for m in inj.values():
            m.set_kind("lora", dora=True)
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for m in inj.values():
            m.nora = True
            m.lora_down.weight.copy_(torch.randn(3, 8, generator=g) * 0.1)
            m.lora_up.weight.copy_(torch.randn(8, 3, generator=g) * 0.2)
            if dora:
                m.dora_scale.copy_(m.base.weight.norm(dim=0) * 1.2)
    return model, inj


def _variant(inj, **cfg):
    v = R.Variant(0, "n", TrainConfig(lora_rank=3, lora_alpha=3.0, lora_init="nora", **cfg), {}, list(inj))
    v.weights = {n: {k: p.detach().clone() for k, p in m.adapter_params().items()} for n, m in inj.items()}
    return v


def _check_file(path, deltas):
    state = load_file(str(path))
    for name, delta in deltas.items():
        down, up = state[f"diffusion_model.{name}.lora_down.weight"], state[f"diffusion_model.{name}.lora_up.weight"]
        scale = float(state[f"diffusion_model.{name}.alpha"]) / down.shape[0]
        torch.testing.assert_close(up @ down * scale, delta, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dora", [False, True])
def test_every_export_path_writes_the_weights_the_layer_computes_with(tmp_path, dora):
    model, inj = _trained(dora)
    x = torch.randn(4, 8)
    out = model(x).detach()
    deltas = {n: m.delta_weight().clone() for n, m in inj.items()}
    for n, m in inj.items():  # (Norm(A) is far from A: an export that drops the flag cannot pass)
        assert not torch.allclose(deltas[n], (m.lora_up.weight @ m.lora_down.weight) * m.scale, rtol=0.1)

    sources = {"wrapper": inj, "snapshot": L.lora_snapshots(L.lora_state(inj))}
    mirrored_model, mirrored = _injected()
    L.mirror_lora(inj, mirrored)
    assert all(m.nora for m in mirrored.values())
    sources["mirrored"] = mirrored
    v = _variant(inj, dora=dora)
    sources["race view"] = v.view()
    v.state["ema"] = LoraEMA(inj, 0.9)  # the average is of the raw A: the file holds its Norm
    sources["average view"] = v.view(use_average=True)
    for what, src in sources.items():
        path = tmp_path / f"{what.replace(' ', '_')}.safetensors"
        L.save_lora(src, path, dtype=torch.float32)
        _check_file(path, deltas)
        back_model, back = _injected()  # loaded back as a normal LoRA (no flag): the same output
        if dora:
            for m in back.values():
                m.set_kind("lora", dora=True)
        assert L.load_lora_weights(back, path) == 2 and not any(m.nora for m in back.values())
        torch.testing.assert_close(back_model(x), out, rtol=1e-5, atol=1e-5)
    for fmt in ("peft", "folded", "kohya"):
        if dora and fmt == "kohya":
            continue
        path = tmp_path / f"{fmt}.safetensors"
        L.save_lora(inj, path, dtype=torch.float32, fmt=fmt)
        back_model, back = _injected()
        if dora:
            for m in back.values():
                m.set_kind("lora", dora=True)
        L.load_lora_weights(back, path)
        torch.testing.assert_close(back_model(x), out, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dora", [False, True])
def test_a_remote_payload_is_a_plain_lora_and_the_state_keeps_the_raw_a(dora):
    model, inj = _trained(dora)
    x = torch.randn(4, 8)
    out = model(x).detach()
    state = L.lora_state(inj)
    got = remoterender.state_from_bytes(remoterender.state_to_bytes(state))
    assert not any("nora" in e for e in got.values())
    assert all(e["nora"] for e in state.values()) and torch.equal(state["a"]["params"]["lora_down"],
                                                                 inj["a"].lora_down.weight)
    back_model, back = _injected()
    L.mirror_lora(L.lora_snapshots(got), back)
    assert not any(m.nora for m in back.values())
    torch.testing.assert_close(back_model(x), out, rtol=1e-5, atol=1e-5)
    plain = L.lora_state(_injected()[1])
    assert nora.bake_state(plain) is plain


def test_a_mirror_from_a_plain_source_clears_the_flag_on_reused_wrappers():
    _, inj = _trained(False)
    _, plain = _injected()
    L.mirror_lora(plain, inj)
    assert not any(m.nora for m in inj.values())


def test_replicas_take_the_flag():
    _, inj = _trained(False)
    _, rep = _injected()
    DataParallelLoRA(inj, [(None, rep, "cpu")]).sync_weights()
    assert all(m.nora for m in rep.values())


def test_the_parallel_races_render_copy_takes_the_rows_flag():
    from rulztrainer.race_parallel import RaceParallelMixin

    model, inj = _trained(False)
    v = _variant(inj)
    deltas = {n: m.delta_weight().clone() for n, m in inj.items()}
    back_model, back = _injected()
    fake = SimpleNamespace(replicas=[(back_model, back, "cpu")], _rp_view=lambda v: v.view(use_average=True))
    RaceParallelMixin._rp_load_render(fake, v)
    for n, m in back.items():
        assert m.nora
        torch.testing.assert_close(m.delta_weight(), deltas[n])
    other = _variant(inj)
    other.nora = False
    RaceParallelMixin._rp_load_render(fake, other)
    assert not any(m.nora for m in back.values())


def test_swap_in_sets_each_rows_flag_and_clears_it_for_layers_it_does_not_train():
    _, inj = _injected()
    v = _variant(inj)
    R.swap_in(v, inj)
    assert all(m.nora for m in inj.values())
    partial = R.Variant(1, "p", TrainConfig(lora_rank=3, lora_alpha=3.0, lora_init="nora"), {}, ["a"])
    partial.init_lora(inj, 0)
    R.swap_in(partial, inj)
    assert inj["a"].nora and not inj["b"].nora
    plain = R.Variant(2, "d", TrainConfig(lora_rank=3, lora_alpha=3.0), {}, ["a", "b"])
    plain.init_lora(inj, 0)
    R.swap_in(plain, inj)
    assert not any(m.nora for m in inj.values())


# ---------------------------------------------------------------- 5. fused paths


def _w8a8_on_cpu(x, qw):  # as tests/test_fused_lora.py: w8a8_supported without its CUDA check
    n, k = qw.qdata.shape
    return qw.fmt in ("int8", "int8_convrot") and k % 8 == 0 and n % 8 == 0 and x.shape[-1] == k


def _quant_layer():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(104, 512, generator=g) * 0.02
    ql = Q.QuantLinear(Q.quantize_weight(w, "int8"), None, int8_matmul=True, int8_backward="bf16")
    lin = L.LoRALinear(ql, 8, alpha=8.0)
    with torch.no_grad():
        lin.lora_down.weight.copy_(torch.randn(8, 512, generator=g) * 0.05)
        lin.lora_up.weight.copy_(torch.randn(104, 8, generator=g) * 0.05)
    lin.nora = True
    return lin


def test_the_fused_int8_path_takes_norm_a_and_its_gradient_reaches_the_raw_a(monkeypatch):
    monkeypatch.setattr(Q, "w8a8_supported", _w8a8_on_cpu)
    calls = []
    real = Q.QuantLinear.forward_lora
    monkeypatch.setattr(Q.QuantLinear, "forward_lora",
                        lambda self, x, h, down, up, s: calls.append(down.detach()) or real(self, x, h, down, up, s))
    lin = _quant_layer()
    x = torch.randn(3, 512, generator=torch.Generator().manual_seed(1)).bfloat16()
    got = []
    for fused in (True, False):
        lin.fused_lora = fused
        lin.zero_grad(set_to_none=True)
        y = lin(x)
        y.float().sum().backward()
        got.append((y.detach().float(), lin.lora_down.weight.grad.clone()))
    assert len(calls) == 1
    torch.testing.assert_close(calls[0], _norm(lin.lora_down.weight.detach()))
    for a, b in zip(*got):
        assert torch.isfinite(a).all() and a.abs().max() > 0
        assert (a - b).abs().max() <= b.abs().max() * 2.0 ** -5


def test_the_fused_nvfp4_path_is_given_norm_a():
    """Native FP4 needs a Blackwell GPU: a stand-in layer checks what the wrapper hands it."""
    class Base(nn.Module):
        fmt, nvfp4_matmul, in_features, out_features = "nvfp4", True, 8, 6

        def __init__(self):
            super().__init__()
            self.weight, self.bias = nn.Parameter(torch.zeros(6, 8), requires_grad=False), None

        def uses_native_fp4(self, x):
            return True

        def forward(self, x):
            return x @ self.weight.to(x.dtype).T

        def forward_lora_nvfp4(self, x, down, up, scale):
            self.down = down
            return x @ down.to(x.dtype).T @ up.to(x.dtype).T * scale

    m = L.LoRALinear(Base(), 3, 3.0)
    with torch.no_grad():
        m.lora_up.weight.fill_(0.5)
    m.nora, m.nvfp4_fused_lora = True, True
    m(torch.randn(4, 8).bfloat16()).float().sum().backward()
    torch.testing.assert_close(m.base.down, _norm(m.lora_down.weight))
    assert m.lora_down.weight.grad.abs().sum() > 0


# ---------------------------------------------------------------- 6. resume


def _go(cfg):
    tr = T.Trainer(cfg)
    tr.run()
    return tr


def _file(cfg, suffix=""):
    return load_file(str(_job(cfg) / f"{cfg.job_name}{suffix}.safetensors"))


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _one_picture(cfg):  # (a resumed run walks the set in a new order, so only one picture can compare bit for bit)
    for name in ("1.png", "1.txt", "2.png", "2.txt"):
        (Path(cfg.dataset_dir) / name).unlink()


@pytest.mark.parametrize("init, extra", [("default", {}), ("nora", {}), ("nora", {"dora": True, "lora_ema": 0.9}),
                                         ("nora_init", {})])
def test_a_resumed_run_continues_bit_for_bit(rig, init, extra):
    cfg, _, _ = rig
    cfg = dataclasses.replace(cfg, job_name="whole", lora_init=init, save_state=True, save_state_every=3,
                              keep_states=0, lora_targets=["q", "k"], **extra)
    _one_picture(cfg)
    _prepare(cfg)
    _go(cfg)
    state = _job(cfg) / "state_000003"
    assert (state / nora.NATIVE_FILE).is_file() == (init == "nora")
    if init == "nora":  # lora.safetensors holds Norm(A), the native file the raw A
        raw = load_file(str(state / nora.NATIVE_FILE))
        held = load_file(str(state / "lora.safetensors"))
        for key, a in raw.items():
            name = key.removesuffix(".lora_down")
            torch.testing.assert_close(held[f"diffusion_model.{name}.lora_down.weight"], _norm(a))
            assert not torch.allclose(a.norm(dim=0), torch.ones(a.shape[1]), atol=1e-2)
    resumed = dataclasses.replace(cfg, job_name="again", resume_state=str(state))
    _go(resumed)
    assert _status(resumed)["step"] == 6
    assert _same(_file(cfg), _file(resumed))
    header = L.read_metadata(_job(cfg) / "whole.safetensors")
    if init == "default":
        assert "rulztrainer_lora_init" not in header
    else:
        assert json.loads(header["rulztrainer_lora_init"]) == {"lora_init": init}


def test_a_nora_state_without_the_native_file_or_of_another_start_is_refused(rig, tmp_path):
    cfg, _, _ = rig
    cfg = dataclasses.replace(cfg, job_name="x", lora_init="nora", save_state=True, steps=3)
    _prepare(cfg)
    _go(cfg)
    state = _job(cfg) / "state_000003"
    for init in ("default", "nora_init"):
        with pytest.raises(ValueError, match="lora_init"):
            _go(dataclasses.replace(cfg, job_name=f"as_{init}", lora_init=init, resume_state=str(state), steps=6))
    bare = tmp_path / "state_000003"
    shutil.copytree(state, bare)
    (bare / nora.NATIVE_FILE).unlink()
    with pytest.raises(ValueError, match="adapter_native"):
        _go(dataclasses.replace(cfg, job_name="y", resume_state=str(bare), steps=6))
    with pytest.raises(ValueError, match="adapter_native"):
        nora.load_native(_trained(False)[1], bare / nora.NATIVE_FILE)


def test_the_state_of_a_default_run_is_refused_for_a_nora_run():
    from rulztrainer.runplan import resume_identity

    base = TrainConfig(lora_init="default")
    for saved, now in ((base, dataclasses.replace(base, lora_init="nora")),
                       (dataclasses.replace(base, lora_init="nora"), base)):
        refusals, _ = resume_identity(saved.to_dict(), now)
        assert any("lora_init" in r for r in refusals)
        assert any("lora_init" in r for r in resume_identity(saved.to_dict(), now, force=True)[0])  # not forceable
    assert not resume_identity(base.to_dict(), dataclasses.replace(base, lora_init="nora_init"))[0]


def test_the_web_pages_state_check_wants_the_native_file(tmp_path):
    import webui

    state = tmp_path / "state_000003"
    state.mkdir()
    for name in ("train_state.pt", "lora.safetensors"):
        (state / name).write_bytes(b"x")
    assert webui.local_state_complete(state, "lora") and not webui.local_state_complete(state, "lora", "nora")
    (state / nora.NATIVE_FILE).write_bytes(b"x")
    assert webui.local_state_complete(state, "lora", "nora")


# ---------------------------------------------------------------- 7. races

ROWS = [{"name": "d", "lora_init": "default"}, {"name": "ni", "lora_init": "nora_init"},
        {"name": "n", "lora_init": "nora"}]


def _race_cfg(cfg, scores, monkeypatch, **extra):
    monkeypatch.setattr(T.Trainer, "_check_face_scoring", lambda self: None)  # (no face libraries here)
    scores.update({2: (50.0, None), 4: (60.0, None)})
    return dataclasses.replace(cfg, steps=4, probe_every=2, probe_face_prompt="a face", probe_at_start=False,
                               face_refs=["x.png"], lora_targets=["q", "k"], copy_check="off", likeness_patience=0,
                               **extra)


# each row's own file at the end of these three-row races (all train every step; the last row wins a tie)
ENDS = {"d": "_d_final", "ni": "_ni_final", "n": ""}


def test_a_mixed_race_leaks_no_flag_between_its_rows(rig, monkeypatch):
    """A row's start does not depend on the other rows: in a shared race each row ends as it does in a race whose rows
    all take its own lora_init. (A race's rows seed their weights per layer, so a single run is no reference.)"""
    cfg, _, scores = rig
    cfg = _race_cfg(cfg, scores, monkeypatch, race=True, race_drop_lowest=False)
    _prepare(cfg)
    mixed = dataclasses.replace(cfg, job_name="mixed", race_configs=[dict(r) for r in ROWS])
    _go(mixed)
    files = {name: _file(mixed, end) for name, end in ENDS.items()}
    assert not _same(files["d"], files["ni"]) and not _same(files["ni"], files["n"])
    norms = {name: float(f["diffusion_model.layers.0.proj.q.lora_down.weight"].float().norm(dim=0).mean())
             for name, f in files.items()}
    assert norms["ni"] > 2 * norms["d"] and abs(norms["n"] - 1) < 0.1  # (nora's file holds Norm(A))
    for row in ROWS:
        alike = dataclasses.replace(cfg, job_name=f"all_{row['name']}",
                                    race_configs=[{"name": r["name"], "lora_init": row["lora_init"]} for r in ROWS])
        _go(alike)
        assert _same(files[row["name"]], _file(alike, ENDS[row["name"]])), row["name"]


def test_each_row_of_a_parallel_race_is_the_shared_races(rig, monkeypatch):
    cfg, _, scores = rig
    cfg = _race_cfg(cfg, scores, monkeypatch, sample_every=2, sample_prompts=["a cat"], sample_before_training=False,
                    race_drop_lowest=False, race=True, race_configs=[dict(r) for r in ROWS])
    _prepare(cfg)
    shared = dataclasses.replace(cfg, job_name="shared")
    _go(shared)
    parallel = dataclasses.replace(cfg, job_name="parallel", race_parallel=True, multi_gpu="data_parallel",
                                   devices="cpu,cpu,cpu")
    _go(parallel)
    for name, end in ENDS.items():
        assert _same(_file(shared, end), _file(parallel, end)), name


# ---------------------------------------------------------------- 8. refusals


def _bad(msg, **kw):
    with pytest.raises(ValueError, match=msg):
        TrainConfig(**kw).validate()


@pytest.mark.parametrize("init", ["nora", "nora_init"])
def test_refusals_of_both(init):
    TrainConfig(lora_init=init).validate()
    TrainConfig(lora_init=init, dora=True).validate()
    for kind in ("lokr", "loha", "oft", "glora", "delora"):
        _bad("lora_init", lora_init=init, network_type=kind)
    _bad("fine-tune", lora_init=init, finetune=True)


@pytest.mark.parametrize("optimizer", ["keel5", "keel5_fb", "keel3", "keel3_fb", "hull"])
def test_nora_refuses_keel_and_hull(optimizer):
    extra = {"hull_rho": 1e-3} if optimizer == "hull" else {}
    TrainConfig(optimizer=optimizer, **extra).validate()
    TrainConfig(optimizer=optimizer, lora_init="nora_init", **extra).validate()
    _bad("Keel and Hull", optimizer=optimizer, lora_init="nora", **extra)


def test_the_other_refusals_of_nora_only():
    _bad("Wan 2.2 A14B", lora_init="nora", model_arch="wan22_14b")
    TrainConfig(lora_init="nora_init", model_arch="wan22_14b").validate()
    _bad("resume_state", lora_init="nora", resume_from="x.safetensors")
    TrainConfig(lora_init="nora_init", resume_from="x.safetensors").validate()
    _bad("weight_noise_mode", lora_init="nora", weight_noise=0.01, weight_noise_mode="absolute")
    TrainConfig(lora_init="nora", weight_noise=0.01, weight_noise_mode="relative").validate()
    TrainConfig(lora_init="nora", weight_noise=0.0, weight_noise_mode="absolute").validate()
    TrainConfig(lora_init="nora_init", weight_noise=0.01, weight_noise_mode="absolute").validate()


def test_an_expert_pair_found_only_at_the_start_is_refused_in_a_race_row_too():
    _, inj = _injected()
    rows = [("a", TrainConfig(), {}), ("b", TrainConfig(lora_init="nora"), {})]
    for cfg, race_rows in ((TrainConfig(lora_init="nora"), None), (TrainConfig(), rows)):
        fake = SimpleNamespace(ft=None, race_rows=race_rows, replicas=[(None, inj, "cpu")], pair=object())
        with pytest.raises(ValueError, match="expert pair"):
            T.Trainer._nora_start(fake, cfg, inj)


def test_race_rows_are_checked_with_their_own_settings():
    base = dict(race=True, probe_every=10, face_refs=["x.png"], steps=100)

    def rows(a, b, **kw):
        return dict(base, race_configs=[{"name": "a", **a}, {"name": "b", **b}], **kw)

    TrainConfig(**rows({}, {"lora_init": "nora"})).validate()
    TrainConfig(**rows({"lora_init": "nora_init"}, {"lora_init": "nora"})).validate()
    _bad("configuration 'b'.*Keel", **rows({}, {"lora_init": "nora", "optimizer": "keel5"}))
    _bad("configuration 'b'.*network_type", **rows({}, {"lora_init": "nora", "network_type": "lokr"}))
    _bad("configuration 'a'.*network_type", **rows({"network_type": "lokr"}, {}, lora_init="nora_init"))
    _bad("configuration 'b'.*absolute", **rows({}, {"weight_noise": 0.01, "weight_noise_mode": "absolute"},
                                               lora_init="nora"))
    # a base setting every row overrides is not judged, and rows kept while the race is off take no part
    TrainConfig(**rows({"optimizer": "adamw"}, {"optimizer": "adamw"}, lora_init="nora", optimizer="keel5")).validate()
    TrainConfig(race=False, race_configs=[{"name": "a", "lora_init": "nora", "optimizer": "keel5"}]).validate()


def test_a_relay_race_does_not_mix_nora_with_the_others():
    base = dict(race=True, race_follow=True, probe_every=10, face_refs=["x.png"], steps=100)

    def cfg(a, b):
        return dict(base, race_configs=[{"name": "a", "lora_init": a}, {"name": "b", "lora_init": b}])

    TrainConfig(**cfg("default", "nora_init")).validate()
    TrainConfig(**cfg("nora", "nora")).validate()
    _bad("relay", **cfg("default", "nora"))
    _bad("relay", **cfg("nora", "nora_init"))


def test_the_saved_settings_carry_the_start_and_no_eva_keys():
    from rulztrainer.savemeta import public_config

    for init in ("nora", "nora_init"):
        pub = public_config(TrainConfig(lora_init=init))
        assert pub["lora_init"] == init and not [k for k in pub if k.startswith("eva_")]
        assert nora.metadata(TrainConfig(lora_init=init)) == {"lora_init": init}
    assert nora.metadata(TrainConfig()) is None and nora.metadata(TrainConfig(lora_init="eva")) is None
