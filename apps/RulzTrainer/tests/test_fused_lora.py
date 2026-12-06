"""fused_lora: a plain LoRA folded into an int8 W8A8 layer's kernels (quant._W8A8LoRAFn, LoRALinear._fused).

Fused and unfused must agree up to rounding on the forward, grad_x and both LoRA gradients, for int8 and
int8_convrot, the bf16 and int8 backward, with and without dropout, at several ranks and multipliers; everything
fused_lora does not cover must run the plain path. The CPU tests reach the torch fallback of each fused step (the
same sums as the kernels, as torch matmuls); test_triton_kernels_in_the_interpreter runs the triton kernels
themselves on the CPU through TRITON_INTERPRET=1 in a child process (in fp16: the interpreter's bf16 tl.dot is
wrong, it multiplies the raw bits). Nothing here needs a GPU.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rulztrainer import lora as L  # noqa: E402
from rulztrainer import quant as Q  # noqa: E402

FMTS = ("int8", "int8_convrot")
BACKWARDS = ("bf16", "int8")
# relative to the unfused result's largest value: 4 rounding steps of bf16 / fp16 at it. The two paths round a
# different number of times (one rounding fused, up to four unfused; seen: 1.5 steps); a missing multiplier, scale or
# term, or a LoRA gradient added in the wrong basis, is off by tens of percent
REL_TOL = {torch.bfloat16: 2.0 ** -5, torch.float16: 2.0 ** -8}


def _w8a8_on_cpu(x, qw):  # w8a8_supported without its CUDA check (torch._int_mm runs on the CPU too)
    n, k = qw.qdata.shape
    return qw.fmt in FMTS and k % 8 == 0 and n % 8 == 0 and x.shape[-1] == k


def _layer(fmt, mode, rank, dropout=0.0, mult=1.0, n=104, k=512, bias=True, seed=0):
    """A LoRALinear over a W8A8 QuantLinear whose LoRA term is about as large as the frozen layer's output."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(n, k, generator=g) * 0.02
    b = torch.randn(n, generator=g) * 0.1 if bias else None
    ql = Q.QuantLinear(Q.quantize_weight(w, fmt), b, int8_matmul=True, int8_backward=mode)
    lin = L.LoRALinear(ql, rank, alpha=rank / 2, dropout=dropout)
    with torch.no_grad():
        lin.lora_down.weight.copy_(torch.randn(rank, k, generator=g) / math.sqrt(k))
        lin.lora_up.weight.copy_(torch.randn(n, rank, generator=g) * (1.2 / math.sqrt(rank)))
    lin.multiplier = mult
    return lin


def _run(lin, x, fused, seed=123, grad_seed=7):
    """forward + backward of one layer; returns (y, grad_x, grad_down, grad_up) in fp32."""
    lin.fused_lora = fused
    lin.zero_grad(set_to_none=True)
    x = x.detach().clone().requires_grad_(True)
    torch.manual_seed(seed)  # the dropout mask
    y = lin(x)
    g = torch.randn(y.shape, generator=torch.Generator().manual_seed(grad_seed)).to(y.device, y.dtype)
    y.backward(g)
    return y.detach().float(), x.grad.float(), lin.lora_down.weight.grad.clone(), lin.lora_up.weight.grad.clone()


def _rel_err(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


@pytest.fixture
def cpu_w8a8(monkeypatch):
    monkeypatch.setattr(Q, "w8a8_supported", _w8a8_on_cpu)
    monkeypatch.setattr(Q, "_W8A8_WARNED", False)
    calls = []
    real = Q.QuantLinear.forward_lora

    def spy(self, *a, **k):
        calls.append(1)
        return real(self, *a, **k)

    monkeypatch.setattr(Q.QuantLinear, "forward_lora", spy)
    return calls


# ---------------------------------------------------------------- fused == unfused (torch fallback of each step)

@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("mode", BACKWARDS)
@pytest.mark.parametrize("rank", [4, 16, 64, 128])
@pytest.mark.parametrize("dropout", [0.0, 0.25])
@pytest.mark.parametrize("mult", [1.0, 0.7])
def test_fused_matches_unfused(cpu_w8a8, fmt, mode, rank, dropout, mult):
    lin = _layer(fmt, mode, rank, dropout, mult)
    x = torch.randn(2, 37, 512, generator=torch.Generator().manual_seed(1)).bfloat16()
    fused = _run(lin, x, True)
    assert len(cpu_w8a8) == 1  # the fused path ran (once)
    plain = _run(lin, x, False)
    assert len(cpu_w8a8) == 1
    for name, a, b in zip(("y", "grad_x", "grad_down", "grad_up"), fused, plain):
        assert _rel_err(a, b) <= REL_TOL[torch.bfloat16], (name, _rel_err(a, b))
    assert not Q._W8A8_WARNED


@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("m,n,k", [(1, 8, 256), (17, 72, 768), (333, 136, 512)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_matches_unfused_odd_shapes(cpu_w8a8, fmt, m, n, k, dtype):
    for mode in BACKWARDS:
        lin = _layer(fmt, mode, 16, mult=1.3, n=n, k=k, bias=False)
        x = torch.randn(m, k, generator=torch.Generator().manual_seed(2)).to(dtype)
        fused, plain = _run(lin, x, True), _run(lin, x, False)
        for name, a, b in zip(("y", "grad_x", "grad_down", "grad_up"), fused, plain):
            assert a.shape == b.shape
            assert _rel_err(a, b) <= REL_TOL[dtype], (mode, name, _rel_err(a, b))


def test_lora_term_and_input_gradient_are_exact_in_fp64(cpu_w8a8, monkeypatch):
    """The fused function's LoRA part against the plain formulas in fp64 (the frozen layer's part is the W8A8 path's,
    tested elsewhere): y - base = s (x A^T) B^T, grad_x - base grad = s (g B) A, and both LoRA gradients."""
    torch.manual_seed(0)
    k, n, r, s = 512, 96, 8, 0.35
    qw = Q.quantize_weight(torch.randn(n, k) * 0.02, "int8_convrot")
    x = torch.randn(5, k, dtype=torch.float16, requires_grad=True)
    down = (torch.randn(r, k) / math.sqrt(k)).requires_grad_(True)
    up = (torch.randn(n, r) / math.sqrt(r)).requires_grad_(True)
    g = torch.randn(5, n, dtype=torch.float16)
    for mode in BACKWARDS:
        x.grad = down.grad = up.grad = None
        y = Q._W8A8LoRAFn.apply(x, None, down, up, None, qw, mode, s)
        y.backward(g)
        base_y = Q.w8a8_forward(x.detach(), qw, None)
        base_gx = Q.w8a8_backward_x(g, qw, mode)
        xd, dd, ud, gd = x.detach().double(), down.detach().half().double(), up.detach().half().double(), g.double()
        # a few fp16 rounding steps of the largest value apart (the LoRA and the frozen layer are of one size here)
        for got, want in ((y.double() - base_y.double(), s * (xd @ dd.t()) @ ud.t()),
                          (x.grad.double() - base_gx.double(), s * (gd @ ud) @ dd),
                          (up.grad.double(), s * gd.t() @ (xd @ dd.t())),
                          (down.grad.double(), s * (gd @ ud).t() @ xd)):
            assert _rel_err(got, want) <= 2.0 ** -8, (mode, _rel_err(got, want))


def test_dropout_is_reproducible_under_checkpoint_recompute(cpu_w8a8):
    """The dropout mask is drawn outside the fused function: a non-reentrant checkpoint's recomputation draws the
    same one, so the checkpointed gradients equal the plain ones, and fused equals unfused there too."""
    from rulztrainer import checkpointing as ckpt

    lin = _layer("int8_convrot", "int8", 16, dropout=0.3, mult=0.8)
    x0 = torch.randn(3, 29, 512, generator=torch.Generator().manual_seed(5)).bfloat16()
    out = {}
    for fused in (True, False):
        for route in ("plain", "checkpointed"):
            lin.fused_lora = fused
            lin.zero_grad(set_to_none=True)
            x = x0.clone().requires_grad_(True)
            torch.manual_seed(11)
            y = lin(x) if route == "plain" else ckpt.checkpointed(torch.nn.Module(), lin, x)
            y.float().square().sum().backward()
            out[fused, route] = (y.detach().float(), x.grad.float(), lin.lora_down.weight.grad.clone(),
                                 lin.lora_up.weight.grad.clone())
    for fused in (True, False):
        for a, b in zip(out[fused, "plain"], out[fused, "checkpointed"]):
            assert torch.equal(a, b)
    for a, b in zip(out[True, "plain"], out[False, "plain"]):
        assert _rel_err(a, b) <= REL_TOL[torch.bfloat16]
    assert len(cpu_w8a8) == 3  # plain once; checkpointed: forward + recomputation


def test_under_torch_compile(cpu_w8a8):
    """A compiled layer takes the fused function as well and gives the eager result."""
    lin = _layer("int8", "int8", 16, mult=0.9)
    x = torch.randn(40, 512, generator=torch.Generator().manual_seed(3)).bfloat16()
    lin.fused_lora = True
    eager = lin(x)
    compiled = torch.compile(lin, backend="aot_eager", dynamic=False)
    xr = x.clone().requires_grad_(True)
    y = compiled(xr)
    y.float().sum().backward()
    assert torch.equal(y, eager) and xr.grad is not None and torch.isfinite(xr.grad).all()
    assert len(cpu_w8a8) >= 2
    torch._dynamo.reset()


# ---------------------------------------------------------------- what fused_lora leaves on the plain path

def _plain_only_cases():
    def dora(lin):
        lin.set_kind("lora", dora=True)
        lin.dora_scale.data = torch.ones(lin.in_features)

    def lokr(lin):
        lin.set_kind("lokr")

    def oft(lin):
        lin.set_kind("oft")

    def extras(lin):
        lin.extras_enabled = True

    def hull(lin):
        lin.hull_arm = object()  # (any armed Hull: its gains need the LoRA's own tensors)

    def face(lin):
        lin.face_sink = object()

    def matmul_off(lin):
        lin.base.int8_matmul = False

    def off(lin):
        lin.multiplier = 0.0

    def frozen(lin):
        lin.trainable = False

    def setting_off(lin):
        lin.fused_lora = False

    return {"dora": dora, "lokr": lokr, "oft": oft, "extras": extras, "hull": hull, "face": face,
            "int8_matmul_off": matmul_off, "multiplier_0": off, "not_trainable": frozen, "setting_off": setting_off}


@pytest.mark.parametrize("case", sorted(_plain_only_cases()))
def test_out_of_scope_runs_the_plain_path(cpu_w8a8, monkeypatch, case):
    lin = _layer("int8", "int8", 8)
    x = torch.randn(9, 512, generator=torch.Generator().manual_seed(4)).bfloat16()
    lin.fused_lora = True
    _plain_only_cases()[case](lin)
    if case in ("hull", "face"):  # (their real paths need a model's token layout: only the dispatch is checked)
        monkeypatch.setattr(lin, "_added", lambda h: torch.zeros(h.shape[:-1] + (lin.out_features,), dtype=h.dtype))
    y = lin(x)
    assert cpu_w8a8 == [] and y.shape == (9, lin.out_features)


@pytest.mark.parametrize("why", ["nvfp4", "bf16_weights", "fp32_input", "cpu"])
def test_other_layers_and_inputs_run_the_plain_path(cpu_w8a8, monkeypatch, why):
    torch.manual_seed(0)
    x = torch.randn(6, 512).bfloat16()
    if why == "nvfp4":
        base = Q.QuantLinear(Q.quantize_weight(torch.randn(96, 512) * 0.02, "nvfp4"), None)
    elif why == "bf16_weights":
        base = torch.nn.Linear(512, 96).bfloat16()
    else:
        base = Q.QuantLinear(Q.quantize_weight(torch.randn(96, 512) * 0.02, "int8"), None)
    if why == "fp32_input":
        x = x.float()
    if why == "cpu":  # an int8 layer that does not run W8A8 on this input (a CPU tensor, a shape it refuses)
        monkeypatch.setattr(Q, "w8a8_supported", lambda x, qw: False)
    lin = L.LoRALinear(base, 8, 8)
    lin.fused_lora = True
    with torch.no_grad():
        lin.lora_up.weight.normal_()
    y = lin(x)
    assert cpu_w8a8 == [] and y.shape == (6, 96)
    assert L.configure_fused_lora(torch.nn.Sequential(lin), True) == (1 if why in ("fp32_input", "cpu") else 0)


def test_real_cpu_layer_never_fuses():
    """Without the test's CPU switch, a CPU tensor never takes W8A8, so never the fused function either."""
    lin = _layer("int8", "int8", 8)
    lin.fused_lora = True
    x = torch.randn(4, 512).bfloat16()
    assert not lin.base.uses_w8a8(x) and lin._fused(x) is None


# ---------------------------------------------------------------- kernel failures and memory errors

def test_forward_kernel_failure_flips_only_its_own_flag(cpu_w8a8, monkeypatch):
    lin = _layer("int8", "int8", 16, mult=0.6)
    x = torch.randn(7, 512, generator=torch.Generator().manual_seed(6)).bfloat16()
    ref = _run(lin, x, True)
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise RuntimeError("simulated triton failure")

    monkeypatch.setattr(Q, "_rescale_lora_triton", boom, raising=False)
    monkeypatch.setattr(Q, "_lora_kernel_device", lambda t: True)
    monkeypatch.setattr(Q, "USE_TRITON_LORA", True)
    monkeypatch.setattr(Q, "USE_TRITON", Q.USE_TRITON)
    monkeypatch.setattr(Q, "USE_TRITON_INT8_GRAD", Q.USE_TRITON_INT8_GRAD)
    before = (Q.USE_TRITON, Q.USE_TRITON_INT8_GRAD)
    out = _run(lin, x, True)
    assert calls == [1] and Q.USE_TRITON_LORA is False and (Q.USE_TRITON, Q.USE_TRITON_INT8_GRAD) == before
    for a, b in zip(out, ref):
        assert torch.equal(a, b)
    _run(lin, x, True)
    assert calls == [1]  # switched off once, no retry


def test_backward_kernel_failure_flips_only_its_own_flag(cpu_w8a8, monkeypatch):
    lin = _layer("int8_convrot", "int8", 16)
    x = torch.randn(7, 512, generator=torch.Generator().manual_seed(6)).bfloat16()
    ref = _run(lin, x, True)
    calls = []

    def fake(g_i8, g_scale, qdata, dtype, lora=None):
        calls.append(lora is not None)
        raise RuntimeError("simulated triton failure")

    monkeypatch.setattr(Q, "_int8_grad_mm_triton", fake, raising=False)
    # the backward's grad (bf16) reaches for the kernel; the forward's int32 product does not (no forward kernel)
    monkeypatch.setattr(Q, "_lora_kernel_device", lambda t: t.dtype == torch.bfloat16)
    monkeypatch.setattr(Q, "USE_TRITON_LORA", True)
    monkeypatch.setattr(Q, "USE_TRITON_INT8_GRAD", True)
    out = _run(lin, x, True)
    assert calls == [True] and Q.USE_TRITON_LORA is False and Q.USE_TRITON_INT8_GRAD is True
    for a, b in zip(out, ref):
        assert torch.equal(a, b)


def test_out_of_memory_passes_through(cpu_w8a8, monkeypatch):
    def oom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory (test)")

    lin = _layer("int8", "int8", 8)
    lin.fused_lora = True
    x = torch.randn(5, 512).bfloat16().requires_grad_(True)
    monkeypatch.setattr(Q, "USE_TRITON_LORA", True)
    monkeypatch.setattr(Q, "_lora_kernel_device", lambda t: True)
    monkeypatch.setattr(Q, "_rescale_lora_triton", oom, raising=False)
    with pytest.raises(torch.OutOfMemoryError):
        lin(x)
    assert Q.USE_TRITON_LORA  # an OOM is not a kernel problem
    monkeypatch.setattr(Q, "w8a8_lora_forward", oom)
    with pytest.raises(torch.OutOfMemoryError):
        lin(x)


def test_a_rejected_call_falls_back_to_the_dequantized_weight(cpu_w8a8, monkeypatch):
    """A W8A8 kernel that refuses a call: the fused function falls back like _W8A8LinearFn (dequantized matmul for
    that call, one warning), LoRA term and gradients included."""
    lin = _layer("int8_convrot", "bf16", 16, mult=0.5)
    x = torch.randn(11, 512, generator=torch.Generator().manual_seed(8)).bfloat16()
    plain = _run(lin, x, False)

    def boom(*a, **k):
        raise RuntimeError("shape refused (test)")

    monkeypatch.setattr(Q, "w8a8_lora_forward", boom)
    monkeypatch.setattr(Q, "w8a8_backward_x", boom)
    fused = _run(lin, x, True)
    assert Q._W8A8_WARNED
    for name, a, b in zip(("y", "grad_x", "grad_down", "grad_up"), fused, plain):
        # the plain path keeps W8A8 (activation quantization error); the fallback multiplies the dequantized weight
        assert _rel_err(a, b) <= 0.05, (name, _rel_err(a, b))


# ---------------------------------------------------------------- the setting

def test_setting_validation_race_key_and_configuration():
    import types

    from rulztrainer import race as R
    from rulztrainer.config import TrainConfig

    assert TrainConfig().fused_lora is False
    with pytest.raises(ValueError, match="fused_lora must be true or false"):
        TrainConfig(fused_lora="yes").validate()
    assert "fused_lora" in R.RACE_KEYS["Quantized backward"]
    model = torch.nn.Sequential(_layer("int8", "int8", 8), _layer("int8_convrot", "bf16", 8), _layer("int8", "int8", 8))
    model[2].set_kind("lokr")
    for on in (True, False):
        R.configure_backward(types.SimpleNamespace(int8_matmul=True, int8_backward="int8", nvfp4_matmul=True,
                                                   nvfp4_backward="bf16", fused_lora=on), [model])
        assert [m.fused_lora for m in model] == [on] * 3
    assert L.configure_fused_lora(model, True) == 2  # the LoKr layer cannot fuse
    R.configure_backward(types.SimpleNamespace(int8_matmul=False, int8_backward="int8", nvfp4_matmul=True,
                                               nvfp4_backward="bf16"), [model])  # (an older configuration: off)
    assert [m.fused_lora for m in model] == [False] * 3 and L.configure_fused_lora(model, True) == 0


def test_bench_script_has_the_fused_lora_comparison(monkeypatch, capsys):
    """scripts/bench_int8.py carries the fused vs unfused LoRA A/B and runs nothing when imported or without CUDA."""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "bench_int8.py"
    spec = importlib.util.spec_from_file_location("bench_int8_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert capsys.readouterr().out == ""
    assert mod.LORA_RANKS == (16, 32, 64) and sum(mod.KREA2_LAYERS.values()) == 8 and callable(mod.bench_fused_lora)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert mod.main(["--fused-lora"]) == 1
    assert "CUDA is required" in capsys.readouterr().out


# ---------------------------------------------------------------- on a GPU (skipped without one)

fused_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and Q.HAS_TRITON), reason="needs CUDA and triton")


@fused_cuda
@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("mode", BACKWARDS)
@pytest.mark.parametrize("dropout", [0.0, 0.25])
def test_cuda_kernels_match_unfused(monkeypatch, fmt, mode, dropout):
    calls = []
    real = Q._rescale_lora_triton
    monkeypatch.setattr(Q, "_rescale_lora_triton", lambda *a: calls.append(1) or real(*a))
    monkeypatch.setattr(Q, "_W8A8_WARNED", False)
    lin = _layer(fmt, mode, 32, dropout, mult=0.8, n=1024, k=1024).cuda()
    x = torch.randn(3, 333, 1024, generator=torch.Generator().manual_seed(1)).to("cuda", torch.bfloat16)
    fused, plain = _run(lin, x, True), _run(lin, x, False)
    assert calls == [1] and Q.USE_TRITON_LORA and not Q._W8A8_WARNED
    for name, a, b in zip(("y", "grad_x", "grad_down", "grad_up"), fused, plain):
        assert _rel_err(a, b) <= REL_TOL[torch.bfloat16], (name, _rel_err(a, b))


@fused_cuda
def test_cuda_fused_lora_under_torch_compile():
    """As test_w8a8_under_torch_compile_keeps_fused_kernels: the launch wrappers run eagerly behind a graph break."""
    lin = _layer("int8_convrot", "int8", 16, n=2048, k=1024).cuda()
    lin.fused_lora = True
    compiled = torch.compile(lin, dynamic=True)
    for m in (64, 80):
        x = torch.randn(m, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y = compiled(x)
        y.float().sum().backward()
        assert Q.USE_TRITON_LORA and Q.USE_TRITON and not Q._W8A8_WARNED
        assert torch.equal(y, lin(x))
        assert x.grad is not None and torch.isfinite(x.grad).all()
    torch._dynamo.reset()


# ---------------------------------------------------------------- the triton kernels themselves (CPU interpreter)

def _interp_checks() -> dict:
    """Run in a child process with TRITON_INTERPRET=1: the fused kernels against fp64 references and fused against
    unfused through LoRALinear, in fp16. Returns the largest errors seen."""
    import triton

    # one config: the autotuner then picks it without benchmarking (which needs a GPU)
    Q._i8_grad_mm_kernel.configs = [triton.Config({"BM": 32, "BK": 32, "BN": 32, "GROUP_M": 8}, num_warps=4)]
    assert Q._TRITON_INTERPRET and Q.USE_TRITON_LORA
    errs = {"rescale_lora": 0.0, "grad_lora": 0.0, "grad_plain": 0.0, "rescale_lora_rel": 0.0, "grad_lora_rel": 0.0,
            "layer_rel": 0.0}
    seen = {"forward": 0, "backward": 0}
    real_fwd, real_bwd = Q._rescale_lora_triton, Q._int8_grad_mm_triton

    def count_fwd(*a, **k):
        seen["forward"] += 1
        return real_fwd(*a, **k)

    def count_bwd(*a, **k):
        seen["backward"] += k.get("lora") is not None
        return real_bwd(*a, **k)

    Q._rescale_lora_triton, Q._int8_grad_mm_triton = count_fwd, count_bwd
    gen = torch.Generator().manual_seed(0)

    def bound(out, ref, mag, terms):
        """|out - ref| over what one rounding of an fp32 sum allows: half of fp16's step at ref, plus the fp32
        rounding of a sum of `terms` products (at most about terms * 2^-24 * mag, mag the sum of their magnitudes; a
        result that cancels keeps that error). At most 1 when the kernel sums in fp32 and rounds once to fp16; a
        second rounding, a lost term or a wrong scale is far above."""
        step = 2.0 ** (torch.floor(torch.log2(ref.abs().clamp_min(2.0 ** -14))) - 10)
        return ((out.double() - ref).abs() / (0.5 * step + (4 + terms) * 2.0 ** -24 * mag)).max().item()

    for m, n, r in [(1, 64, 4), (37, 104, 16), (130, 200, 64), (70, 96, 128)]:
        y = torch.randint(-20000, 20000, (m, n), dtype=torch.int32, generator=gen)
        rs = torch.rand(m, 1, generator=gen) * 1e-2  # (the rescaled product and the LoRA term of one size)
        cs = torch.rand(1, n, generator=gen) * 1e-2
        hd = torch.randn(m, r, generator=gen).half()
        up = torch.randn(n, r, generator=gen).half()
        for bias in (None, torch.randn(n, generator=gen).half()):
            out = Q._rescale_lora_triton(y, rs, cs, bias, hd, up, 0.37, torch.float16)
            base = (y.double() * rs.double()) * cs.double()
            lora = 0.37 * (hd.double() @ up.double().t())
            ref = base + lora + (bias.double() if bias is not None else 0.0)
            mag = base.abs() + 0.37 * (hd.double().abs() @ up.double().abs().t())
            mag = mag + (bias.double().abs() if bias is not None else 0.0)
            errs["rescale_lora"] = max(errs["rescale_lora"], bound(out, ref, mag, r))
            errs["rescale_lora_rel"] = max(errs["rescale_lora_rel"], _rel_err(out.double(), ref))
        g8 = torch.randint(-127, 128, (m, n), dtype=torch.int8, generator=gen)
        gs = torch.rand(m, 1, generator=gen) * 1e-3
        q = torch.randint(-127, 128, (n, 3 * n // 2 + 5), dtype=torch.int8, generator=gen)
        dn = torch.randn(r, q.shape[1], generator=gen).half()
        base = (g8.double() @ q.double()) * gs.double()  # exact int32 product (every sum < 2^53)
        ref = base + hd.double() @ dn.double()
        mag = base.abs() + hd.double().abs() @ dn.double().abs()
        for k_major in (False, True):  # the weight as stored, and its k-major copy (RULZ_INT8_GRAD_KMAJOR)
            out = Q._int8_grad_mm_triton(g8, gs, q, torch.float16, k_major=k_major, lora=(hd, dn))
            errs["grad_lora"] = max(errs["grad_lora"], bound(out, ref, mag, r))
            errs["grad_lora_rel"] = max(errs["grad_lora_rel"], _rel_err(out.double(), ref))
        out = Q._int8_grad_mm_triton(g8, gs, q, torch.float16)
        errs["grad_plain"] = max(errs["grad_plain"], bound(out, base, base.abs(), 0))  # (the int32 sum is exact)
    Q.w8a8_supported = _w8a8_on_cpu
    for fmt in FMTS:
        for mode in BACKWARDS:
            for dropout in (0.0, 0.25):
                lin = _layer(fmt, mode, 16, dropout, mult=0.7, n=72)
                x = torch.randn(2, 19, 512, generator=torch.Generator().manual_seed(1)).half()
                for a, b in zip(_run(lin, x, True), _run(lin, x, False)):
                    errs["layer_rel"] = max(errs["layer_rel"], _rel_err(a, b))
    errs.update(seen, use_triton_lora=Q.USE_TRITON_LORA, use_int8_grad_kmajor=Q.USE_INT8_GRAD_KMAJOR)
    return errs


@pytest.mark.skipif(not Q.HAS_TRITON, reason="needs triton (its interpreter runs the kernels on the CPU)")
def test_triton_kernels_in_the_interpreter():
    env = dict(os.environ, TRITON_INTERPRET="1")
    proc = subprocess.run([sys.executable, __file__], capture_output=True, text=True, env=env, timeout=1200,
                          cwd=str(Path(__file__).resolve().parents[1]))
    assert proc.returncode == 0, proc.stderr[-4000:]
    errs = json.loads(proc.stdout.strip().splitlines()[-1])
    print("interpreter errors:", errs)
    assert errs["use_triton_lora"] is True
    assert errs["use_int8_grad_kmajor"] is True  # the k-major launches with the epilogue did not fail
    # every call took the kernels: 8 direct + 8 layers forward; 4 direct in each weight order + the 2 layers with the
    # int8 backward and no dropout (with dropout the LoRA's input gradient goes back through the dropout instead)
    assert errs["forward"] == 8 + 8 and errs["backward"] == 4 * 2 + 2
    # one rounding of an fp32 sum (see bound in _interp_checks)
    assert errs["rescale_lora"] <= 1.0 and errs["grad_lora"] <= 1.0 and errs["grad_plain"] <= 1.0
    assert errs["layer_rel"] <= REL_TOL[torch.float16]


if __name__ == "__main__":  # the interpreter test's child process
    print(json.dumps(_interp_checks()))
