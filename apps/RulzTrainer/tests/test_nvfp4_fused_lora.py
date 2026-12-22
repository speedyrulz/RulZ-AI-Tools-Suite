"""nvfp4_fused_lora: a plain LoRA (and the nvfp4 stabilizer) folded into a native-FP4 nvfp4 layer
(quant._NVFP4LoRAFn, LoRALinear._fused, after FourTune).

Fused and unfused must agree up to rounding on the forward, grad_x and both LoRA gradients, with and without the
stabilizer, at several ranks, multipliers and shapes; the LoRA's part and its gradients must be the plain formulas
(fp64, gradcheck); everything the fused path does not cover must run the plain path; a failing kernel must turn
itself off with one warning and fall back. The CPU tests run the function's own maths with the FP4 tensor cores'
product stood in for by its exact eager form (quant._nvfp4_mm_eager) and the triton steps' torch fallbacks;
test_triton_kernels_in_the_interpreter runs the triton kernels themselves (the activations' NVFP4 with the down
projection, the tl.dot_scaled FP4 GEMM with the up projection in its epilogue, forward and fp4 backward) on the CPU
through TRITON_INTERPRET=1 in a child process, in fp16 (the interpreter's bf16 tl.dot is wrong). Two interpreter gaps
are patched there, in the child only: libdevice (div_rn, rint, exp2, log2) has no interpreter version, so the kernels'
calls go to tl.math / an exact fp32 round-to-nearest-even; and the interpreter decodes every dot_scaled scale as e8m0,
so e4m3 (NVFP4) scales are decoded as e4m3. Nothing here needs a GPU; what only a Blackwell GPU can show (the
compiled kernels, their speed, torch._scaled_mm itself) is in the CUDA tests at the end, skipped here.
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

# relative to the unfused result's largest value (as test_fused_lora): the two paths round a different number of times
REL_TOL = {torch.bfloat16: 2.0 ** -5, torch.float16: 2.0 ** -8}


def _supported_on_cpu(x, qw):  # nvfp4_native_supported without its CUDA / Blackwell check
    k = x.shape[-1]
    return qw.fmt == "nvfp4" and k % 32 == 0 and qw.qdata.shape[1] * 2 == k


def _layer(rank, stab=0, mult=1.0, n=104, k=512, bias=True, seed=0, dropout=0.0, backward="bf16"):
    """A LoRALinear over a native nvfp4 QuantLinear whose LoRA term is about as large as the frozen layer's output."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(n, k, generator=g) * 0.02
    w[:, :3] *= 30  # outlier columns: the stabilizer's part is not negligible
    b = torch.randn(n, generator=g) * 0.1 if bias else None
    ql = Q.QuantLinear(Q.quantize_weight(w, "nvfp4", stabilizer_rank=stab), b)
    ql.nvfp4_backward = backward
    lin = L.LoRALinear(ql, rank, alpha=rank / 2, dropout=dropout)
    with torch.no_grad():
        lin.lora_down.weight.copy_(torch.randn(rank, k, generator=g) / math.sqrt(k))
        lin.lora_up.weight.copy_(torch.randn(n, rank, generator=g) * (1.2 / math.sqrt(rank)))
    lin.multiplier = mult
    return lin


def _run(lin, x, fused, grad_seed=7):
    """forward + backward of one layer; returns (y, grad_x, grad_down, grad_up) in fp32."""
    lin.nvfp4_fused_lora = fused
    lin.zero_grad(set_to_none=True)
    x = x.detach().clone().requires_grad_(True)
    y = lin(x)
    g = torch.randn(y.shape, generator=torch.Generator().manual_seed(grad_seed)).to(y.device, y.dtype)
    y.backward(g)
    return y.detach().float(), x.grad.float(), lin.lora_down.weight.grad.clone(), lin.lora_up.weight.grad.clone()


def _rel_err(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


@pytest.fixture
def cpu_fp4(monkeypatch):
    """The native FP4 path on the CPU (see the module docstring); returns the list the fused entry point appends to."""
    monkeypatch.setattr(Q, "nvfp4_native_supported", _supported_on_cpu)
    monkeypatch.setattr(Q, "_nvfp4_scaled_mm", Q._nvfp4_mm_eager)
    monkeypatch.setattr(Q, "_NVFP4_WARNED", False)
    monkeypatch.setattr(Q, "_NVFP4_LORA_WARNED", False)
    calls = []
    real = Q.QuantLinear.forward_lora_nvfp4

    def spy(self, *a, **k):
        calls.append(1)
        return real(self, *a, **k)

    monkeypatch.setattr(Q.QuantLinear, "forward_lora_nvfp4", spy)
    return calls


# ---------------------------------------------------------------- fused == unfused (torch fallback of each step)

@pytest.mark.parametrize("stab", [0, 16])
@pytest.mark.parametrize("rank", [4, 16, 64])
@pytest.mark.parametrize("mult", [1.0, 0.7])
@pytest.mark.parametrize("backward", ["bf16", "fp4"])  # (no fp4 backward on the CPU: "fp4" takes the exact one)
def test_fused_matches_unfused(cpu_fp4, stab, rank, mult, backward):
    lin = _layer(rank, stab, mult, backward=backward)
    x = torch.randn(2, 37, 512, generator=torch.Generator().manual_seed(1)).bfloat16()
    fused = _run(lin, x, True)
    assert len(cpu_fp4) == 1  # the fused path ran (once)
    plain = _run(lin, x, False)
    assert len(cpu_fp4) == 1
    for name, a, b in zip(("y", "grad_x", "grad_down", "grad_up"), fused, plain):
        assert _rel_err(a, b) <= REL_TOL[torch.bfloat16], (name, _rel_err(a, b))
    assert not Q._NVFP4_LORA_WARNED and not Q._NVFP4_WARNED


@pytest.mark.parametrize("m,n,k", [(1, 32, 256), (17, 72, 768), (333, 136, 512)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_matches_unfused_odd_shapes(cpu_fp4, m, n, k, dtype):
    for stab in (0, 8):
        lin = _layer(16, stab, mult=1.3, n=n, k=k, bias=False)
        x = torch.randn(m, k, generator=torch.Generator().manual_seed(2)).to(dtype)
        fused, plain = _run(lin, x, True), _run(lin, x, False)
        for name, a, b in zip(("y", "grad_x", "grad_down", "grad_up"), fused, plain):
            assert a.shape == b.shape
            assert _rel_err(a, b) <= REL_TOL[dtype], (stab, name, _rel_err(a, b))


def test_lora_term_and_gradients_are_exact_in_fp64(cpu_fp4):
    """The function's low-rank part against the plain formulas in fp64 (the 4-bit part is nvfp4_forward's, tested
    elsewhere): y - base = s (x A^T) B^T, grad_x = g W + s (g B) A with W the whole weight (stabilizer included), and
    both LoRA gradients; then torch.autograd.gradcheck on down and up (the forward is smooth in them; in x it is a
    4-bit quantizer, whose straight-through gradient is the grad_x checked above)."""
    torch.manual_seed(0)
    k, n, r, s = 256, 96, 8, 0.35
    w = torch.randn(n, k) * 0.02
    w[:, 0] *= 30
    for stab in (0, 8):
        qw = Q.quantize_weight(w, "nvfp4", stabilizer_rank=stab)
        x = torch.randn(5, k, dtype=torch.float64, requires_grad=True)
        down = (torch.randn(r, k, dtype=torch.float64) / math.sqrt(k)).requires_grad_(True)
        up = (torch.randn(n, r, dtype=torch.float64) / math.sqrt(r)).requires_grad_(True)
        g = torch.randn(5, n, dtype=torch.float64)
        y = Q._NVFP4LoRAFn.apply(x, down, up, None, qw, "bf16", s)
        y.backward(g)
        base = Q.nvfp4_forward(x.detach(), qw, None)
        xd, dd, ud = x.detach(), down.detach(), up.detach()
        assert torch.allclose(y.detach() - base, s * (xd @ dd.t()) @ ud.t(), rtol=1e-10, atol=1e-12)
        wd = qw.dequantize(torch.float64, low_rank=False)  # (the residual's values are exact in any float dtype)
        if stab:
            wd = wd + qw.lr_up.double() @ qw.lr_down.double()
        assert torch.allclose(x.grad, g @ wd + s * (g @ ud) @ dd, rtol=1e-9, atol=1e-12)
        assert torch.allclose(down.grad, s * (g @ ud).t() @ xd, rtol=1e-10, atol=1e-12)
        assert torch.allclose(up.grad, s * g.t() @ (xd @ dd.t()), rtol=1e-10, atol=1e-12)
        xc = xd.clone()
        assert torch.autograd.gradcheck(lambda d, u: Q._NVFP4LoRAFn.apply(xc, d, u, None, qw, "bf16", s),
                                        (down.detach().clone().requires_grad_(True),
                                         up.detach().clone().requires_grad_(True)))


def test_under_checkpoint_recompute(cpu_fp4):
    from torch.utils.checkpoint import checkpoint

    lin = _layer(16, 8)
    lin.nvfp4_fused_lora = True
    x = torch.randn(23, 512, generator=torch.Generator().manual_seed(3)).bfloat16()
    plain = _run(lin, x, True)
    lin.zero_grad(set_to_none=True)
    xc = x.clone().requires_grad_(True)
    y = checkpoint(lin, xc, use_reentrant=False)
    g = torch.randn(y.shape, generator=torch.Generator().manual_seed(7)).to(y.dtype)
    y.backward(g)
    assert torch.equal(y.detach().float(), plain[0]) and torch.equal(xc.grad.float(), plain[1])
    assert torch.equal(lin.lora_down.weight.grad, plain[2]) and torch.equal(lin.lora_up.weight.grad, plain[3])


# ---------------------------------------------------------------- what the fused path does not cover

def _plain_only_cases():
    def lokr(lin):
        lin.set_kind("lokr")

    def extras(lin):
        lin.extras_enabled = True

    def matmul_off(lin):
        lin.base.nvfp4_matmul = False

    def off(lin):
        lin.multiplier = 0.0

    def frozen(lin):
        lin.trainable = False

    def setting_off(lin):
        lin.nvfp4_fused_lora = False

    def dropout(lin):
        lin.dropout = torch.nn.Dropout(0.25)
        lin.train()

    return {"lokr": lokr, "extras": extras, "nvfp4_matmul_off": matmul_off, "multiplier_0": off,
            "not_trainable": frozen, "setting_off": setting_off, "dropout": dropout}


@pytest.mark.parametrize("case", sorted(_plain_only_cases()))
def test_out_of_scope_runs_the_plain_path(cpu_fp4, case):
    lin = _layer(8)
    x = torch.randn(9, 512, generator=torch.Generator().manual_seed(4)).bfloat16()
    lin.nvfp4_fused_lora = True
    _plain_only_cases()[case](lin)
    y = lin(x)
    assert cpu_fp4 == [] and y.shape == (9, lin.out_features)


def test_dora_runs_the_plain_path(cpu_fp4):
    lin = _layer(8)
    assert lin.fusable_nvfp4()
    lin.set_kind("lora", dora=True)
    lin.dora_scale.data = torch.ones(lin.in_features)
    lin.nvfp4_fused_lora = True
    assert not lin.fusable_nvfp4()
    assert lin(torch.randn(5, 512).bfloat16()).shape == (5, lin.out_features) and cpu_fp4 == []


def test_under_torch_compile(cpu_fp4):
    """A compiled layer takes the fused function as well and gives the eager result."""
    lin = _layer(16, 8, mult=0.9)
    x = torch.randn(40, 512, generator=torch.Generator().manual_seed(3)).bfloat16()
    lin.nvfp4_fused_lora = True
    eager = lin(x)
    compiled = torch.compile(lin, backend="aot_eager", dynamic=False)
    xr = x.clone().requires_grad_(True)
    y = compiled(xr)
    y.float().sum().backward()
    assert torch.equal(y, eager) and xr.grad is not None and torch.isfinite(xr.grad).all()
    assert len(cpu_fp4) >= 2
    torch._dynamo.reset()


def test_dropout_in_eval_still_fuses(cpu_fp4):
    lin = _layer(8, dropout=0.25)
    lin.eval()
    lin.nvfp4_fused_lora = True
    lin(torch.randn(4, 512).bfloat16())
    assert cpu_fp4 == [1]


@pytest.mark.parametrize("why", ["int8", "bf16_weights", "fp32_input", "cpu", "k_not_32"])
def test_other_layers_and_inputs_run_the_plain_path(cpu_fp4, monkeypatch, why):
    torch.manual_seed(0)
    k = 528 if why == "k_not_32" else 512
    x = torch.randn(6, k).bfloat16()
    if why == "int8":
        base = Q.QuantLinear(Q.quantize_weight(torch.randn(96, k) * 0.02, "int8"), None)
    elif why == "bf16_weights":
        base = torch.nn.Linear(k, 96).bfloat16()
    else:
        base = Q.QuantLinear(Q.quantize_weight(torch.randn(96, k) * 0.02, "nvfp4"), None)
    if why == "fp32_input":
        base.compute_dtype = torch.float32
        base.bias = None
        x = x.float()
    if why == "cpu":  # a real CPU tensor: no native FP4 without the test's switch
        monkeypatch.setattr(Q, "nvfp4_native_supported", lambda x, qw: False)
    lin = L.LoRALinear(base, 8, 8)
    lin.nvfp4_fused_lora = True
    with torch.no_grad():
        lin.lora_up.weight.normal_()
    y = lin(x)
    assert cpu_fp4 == [] and y.shape == (6, 96)
    want = 1 if why in ("fp32_input", "cpu", "k_not_32") else 0
    assert L.configure_nvfp4_fused_lora(torch.nn.Sequential(lin), True) == want


def test_real_cpu_layer_never_fuses():
    lin = _layer(8)
    lin.nvfp4_fused_lora = True
    x = torch.randn(4, 512).bfloat16()
    assert not lin.base.uses_native_fp4(x) and lin._fused(x) is None


def test_configure_counts_and_leaves_int8_fused_lora_alone():
    model = torch.nn.Sequential(_layer(8), _layer(8, 4), _layer(8))
    model[2].set_kind("lokr")
    assert L.configure_nvfp4_fused_lora(model, True) == 2
    assert [m.nvfp4_fused_lora for m in model] == [True] * 3 and [m.fused_lora for m in model] == [False] * 3
    assert L.configure_fused_lora(model, True) == 0  # (int8 only)
    assert L.configure_nvfp4_fused_lora(model, False) == 2 and not any(m.nvfp4_fused_lora for m in model)


# ---------------------------------------------------------------- failures

def test_forward_failure_falls_back_with_one_warning(cpu_fp4, monkeypatch, caplog):
    def broken(*a, **k):
        raise RuntimeError("no kernel image")

    monkeypatch.setattr(Q, "nvfp4_lora_forward", broken)
    lin = _layer(16, 8)
    x = torch.randn(2, 19, 512, generator=torch.Generator().manual_seed(5)).bfloat16()
    with caplog.at_level("WARNING", logger="rulztrainer"):
        fused = _run(lin, x, True)
        _run(lin, x, True)
    plain = _run(lin, x, False)
    assert sum("nvfp4 fused LoRA forward failed" in r.message for r in caplog.records) == 1
    for name, a, b in zip(("y", "grad_x", "grad_down", "grad_up"), fused, plain):
        # the fallback multiplies the dequantized weight (no activation quantization): within the 4-bit error
        assert _rel_err(a, b) <= 0.08, (name, _rel_err(a, b))


def test_out_of_memory_passes_through(cpu_fp4, monkeypatch):
    def oom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(Q, "nvfp4_lora_forward", oom)
    lin = _layer(8)
    lin.nvfp4_fused_lora = True
    with pytest.raises(torch.OutOfMemoryError):
        lin(torch.randn(3, 512).bfloat16())
    assert not Q._NVFP4_LORA_WARNED


def test_kernel_failures_flip_only_their_own_flags(monkeypatch, caplog):
    """A failing triton projection / GEMM turns off its own switch with one warning; the result comes from the torch
    route. The GEMM's first call per direction is compared with torch._scaled_mm: a wrong result turns it off too."""
    monkeypatch.setattr(Q, "_lora_kernel_device", lambda t: True)
    monkeypatch.setattr(Q, "USE_TRITON", True)
    monkeypatch.setattr(Q, "USE_TRITON_NVFP4_PROJ", True)
    monkeypatch.setattr(Q, "USE_TRITON_NVFP4_GEMM", True)
    monkeypatch.setattr(Q, "_NVFP4_GEMM_CHECKED", set())
    monkeypatch.setattr(Q, "_nvfp4_scaled_mm", Q._nvfp4_mm_eager)

    def broken(*a, **k):
        raise RuntimeError("PTX assembly failed")

    monkeypatch.setattr(Q, "_quantize_act_nvfp4_proj_triton", broken, raising=False)
    x = torch.randn(20, 256).bfloat16()
    d = torch.randn(12, 256).bfloat16()
    with caplog.at_level("WARNING", logger="rulztrainer"):
        q, s, g, h = Q.quantize_act_nvfp4_proj(x, d)
    assert not Q.USE_TRITON_NVFP4_PROJ and Q.USE_TRITON_NVFP4_GEMM and Q.USE_TRITON
    assert torch.equal(h, x @ d.t()) and torch.equal(q, Q.quantize_act_nvfp4(x)[0])
    qw = Q.quantize_weight(torch.randn(64, 256) * 0.02, "nvfp4")
    ref = Q._nvfp4_gemm_unfused(q, s, g, qw.qdata, qw.scale, qw.scale2, 64, torch.bfloat16)
    # a GEMM that runs but is wrong (here: twice the product) is caught on its first call and turned off
    monkeypatch.setattr(Q, "_nvfp4_gemm_triton", lambda *a, **k: 2 * ref, raising=False)
    out = Q.nvfp4_gemm(q, s, g, qw.qdata, qw.scale, qw.scale2, 64, torch.bfloat16, check="forward")
    assert torch.equal(out, ref) and not Q.USE_TRITON_NVFP4_GEMM and Q._NVFP4_GEMM_CHECKED == set()
    assert any("disagrees with torch._scaled_mm" in r.message for r in caplog.records)
    # a GEMM that matches is checked once per direction, then trusted
    monkeypatch.setattr(Q, "USE_TRITON_NVFP4_GEMM", True)
    calls = []
    monkeypatch.setattr(Q, "_nvfp4_gemm_triton", lambda *a, **k: calls.append(1) or ref.clone(), raising=False)
    for _ in range(3):
        assert torch.equal(Q.nvfp4_gemm(q, s, g, qw.qdata, qw.scale, qw.scale2, 64, torch.bfloat16, check="forward"),
                           ref)
    assert Q._NVFP4_GEMM_CHECKED == {"forward"} and len(calls) == 3 and Q.USE_TRITON_NVFP4_GEMM
    monkeypatch.setattr(Q, "_nvfp4_gemm_triton", broken, raising=False)
    with caplog.at_level("WARNING", logger="rulztrainer"):
        assert torch.equal(Q.nvfp4_gemm(q, s, g, qw.qdata, qw.scale, qw.scale2, 64, torch.bfloat16), ref)
    assert not Q.USE_TRITON_NVFP4_GEMM and Q.USE_TRITON
    assert sum("triton FP4 GEMM failed" in r.message for r in caplog.records) == 1


def test_env_switches_are_documented():
    doc = Q.__doc__
    for env in ("RULZ_NVFP4_PROJ_TRITON", "RULZ_NVFP4_GEMM_TRITON"):
        assert env in doc
    for setting in ("nvfp4_stabilizer_rank", "nvfp4_fused_lora"):
        assert setting in doc


# ---------------------------------------------------------------- on a Blackwell GPU (skipped without one)

blackwell = pytest.mark.skipif(not (torch.cuda.is_available() and Q.HAS_TRITON and Q.fp4_tensor_cores("cuda")),
                               reason="needs a GPU with FP4 tensor cores (RTX 50 / B200) and triton")


@blackwell
@pytest.mark.parametrize("stab", [0, 32])
@pytest.mark.parametrize("backward", ["bf16", "fp4"])
def test_cuda_fused_matches_unfused(monkeypatch, stab, backward):
    monkeypatch.setattr(Q, "_NVFP4_LORA_WARNED", False)
    lin = _layer(32, stab, mult=0.8, n=3072, k=3072, backward=backward).cuda()
    x = torch.randn(2, 1024, 3072, generator=torch.Generator().manual_seed(1)).to("cuda", torch.bfloat16)
    if backward == "fp4":  # one seed for both paths' stochastic rounding of grad_out
        monkeypatch.setattr(Q, "_sr_seed", lambda: 12345)
    fused, plain = _run(lin, x, True), _run(lin, x, False)
    assert Q.USE_TRITON_NVFP4_PROJ and Q.USE_TRITON_NVFP4_GEMM and not Q._NVFP4_LORA_WARNED
    assert {"forward"} <= Q._NVFP4_GEMM_CHECKED
    for name, a, b in zip(("y", "grad_x", "grad_down", "grad_up"), fused, plain):
        assert _rel_err(a, b) <= REL_TOL[torch.bfloat16], (name, _rel_err(a, b))


@blackwell
def test_cuda_triton_gemm_matches_scaled_mm():
    g = torch.Generator(device="cuda").manual_seed(0)
    for m, n, k in [(1, 3072, 3072), (333, 1024, 4096), (4096, 3072, 12288)]:
        x = torch.randn(m, k, device="cuda", generator=g).bfloat16()
        qw = Q.quantize_weight(torch.randn(n, k, device="cuda", generator=g) * 0.02, "nvfp4", stabilizer_rank=0)
        a, s, ga = Q.quantize_act_nvfp4(x)
        ref = Q._nvfp4_scaled_mm(a, s, ga, qw.qdata, qw.scale, qw.scale2, n, torch.float32)
        out = Q._nvfp4_gemm_triton(a, s, ga, qw.qdata, qw.scale, qw.scale2, n, torch.float32)
        assert _rel_err(out, ref) < 1e-5, (m, n, k, _rel_err(out, ref))


# ---------------------------------------------------------------- the triton kernels themselves (CPU interpreter)

if Q.HAS_TRITON:  # the child process's stand-ins for libdevice (jit functions see `tl` among their module's globals)
    import triton
    import triton.language as tl

    @triton.jit
    def _interp_div_rn(a, b):  # (the interpreter divides in numpy: IEEE round to nearest)
        return tl.math.div_rn(a, b)

    @triton.jit
    def _interp_rint(x):  # exact round-half-even for |x| < 2^22 in fp32 arithmetic (the kernels round values below 2^4)
        return (x + 12582912.0) - 12582912.0

    @triton.jit
    def _interp_exp2(x):
        return tl.math.exp2(x)

    @triton.jit
    def _interp_log2(x):
        return tl.math.log2(x)


def _patch_interpreter():
    """The child process's two interpreter gaps (see the module docstring)."""
    import types

    from triton.runtime import interpreter as interp

    orig = interp._dot_scaled_scale_to_f32

    def scale_to_f32(handle, compute_type):  # e4m3 (NVFP4) block scales decoded as e4m3, not as e8m0 exponents
        if handle.dtype == tl.float8e4nv:
            return interp._mxfp_value_handle_to_float32(handle)
        return orig(handle, compute_type)

    interp._dot_scaled_scale_to_f32 = scale_to_f32
    Q._libdevice = types.SimpleNamespace(div_rn=_interp_div_rn, rint=_interp_rint, exp2=_interp_exp2,
                                         log2=_interp_log2)


def _interp_checks() -> dict:
    """Run in a child process with TRITON_INTERPRET=1. Returns what was seen."""

    _patch_interpreter()
    Q._NVFP4_GEMM_TILE = (32, 32, 64)  # (small tiles: the interpreter's cost is per element)
    Q._nvfp4_scaled_mm = Q._nvfp4_mm_eager  # torch._scaled_mm's stand-in (the GEMM's first-call check uses it)
    out = {"proj_codes_equal": True, "proj_sr_equal": True, "act_kernel_equal_eager": True}
    errs = {"proj_h": 0.0, "gemm_fp32": 0.0, "gemm_lr": 0.0, "bwd_fp4": 0.0, "layer_rel_bf16bwd": 0.0,
            "layer_rel_fp4bwd": 0.0}
    gen = torch.Generator().manual_seed(0)

    def bound(o, ref, mag, terms):
        """|o - ref| over what one rounding of an fp32 sum to fp16 allows (as test_fused_lora's): at most 1."""
        step = 2.0 ** (torch.floor(torch.log2(ref.abs().clamp_min(2.0 ** -14))) - 10)
        return ((o.double() - ref).abs() / (0.5 * step + (4 + terms) * 2.0 ** -24 * mag)).max().item()

    def u8(t):
        return t.view(torch.uint8)

    for m, k, r in [(1, 256, 4), (37, 512, 24), (70, 1024, 72), (19, 512, 200)]:
        x = (torch.randn(m, k, generator=gen) * 3).half()
        d = (torch.randn(r, k, generator=gen) / math.sqrt(k)).half()
        q0, s0, g0 = Q._quantize_act_nvfp4_triton(x)
        pe, se, _ = Q.quantize_nvfp4(x, g0)  # the eager quantizer: what the activation kernel must equal bit for bit
        out["act_kernel_equal_eager"] &= bool(torch.equal(q0, pe[:m]) and torch.equal(
            u8(s0)[: se.shape[0], : se.shape[1]], u8(se)))
        for p_rk in (d, d.t().contiguous().t()):  # row-major [R, K] and a transposed view
            q1, s1, g1, h = Q._quantize_act_nvfp4_proj_triton(x, p_rk)
            out["proj_codes_equal"] &= bool(torch.equal(q1, q0) and torch.equal(u8(s1), u8(s0)) and torch.equal(g1, g0))
            ref = x.double() @ d.double().t()
            errs["proj_h"] = max(errs["proj_h"], bound(h, ref, x.double().abs() @ d.double().abs().t(), k))
        qa, sa, _ = Q._quantize_act_nvfp4_triton(x, stochastic=True, seed=99)
        qb, sb, _, _ = Q._quantize_act_nvfp4_proj_triton(x, d, stochastic=True, seed=99)
        out["proj_sr_equal"] &= bool(torch.equal(qa, qb) and torch.equal(u8(sa), u8(sb)))
    for m, n, k in [(1, 32, 256), (37, 104, 512), (70, 72, 1024)]:
        x = torch.randn(m, k, generator=gen).half()
        qw = Q.quantize_weight(torch.randn(n, k, generator=gen) * 0.02, "nvfp4", stabilizer_rank=0)
        a, s, ga = Q.quantize_act_nvfp4(x)
        ref = Q._nvfp4_mm_eager(a, s, ga, qw.qdata, qw.scale, qw.scale2, n, torch.float64)
        o = Q._nvfp4_gemm_triton(a, s, ga, qw.qdata, qw.scale, qw.scale2, n, torch.float32)
        errs["gemm_fp32"] = max(errs["gemm_fp32"], _rel_err(o.double(), ref))
        bias = torch.randn(n, generator=gen).half()
        hd = torch.randn(m, 40, generator=gen).half()
        lw = torch.randn(n, 40, generator=gen).half()
        for lmat in (lw, lw.t().contiguous().t()):
            o = Q._nvfp4_gemm_triton(a, s, ga, qw.qdata, qw.scale, qw.scale2, n, torch.float16, bias, (hd, lmat))
            full = ref + bias.double() + hd.double() @ lw.double().t()
            mag = (Q._nvfp4_unpack(a, s, m).abs().double() @ Q._nvfp4_unpack(qw.qdata, qw.scale, n).abs().double().t()
                   * (ga * qw.scale2).double() + bias.double().abs() + hd.double().abs() @ lw.double().abs().t())
            errs["gemm_lr"] = max(errs["gemm_lr"], bound(o, full, mag, k + 40))
    # the fp4 backward with the low-rank terms fused, against its composition (same seed: the same rounding of g)
    torch.manual_seed(0)
    qw = Q.quantize_weight(torch.randn(96, 512, generator=gen) * 0.02, "nvfp4", stabilizer_rank=8)
    g2d = torch.randn(45, 96, generator=gen).half()
    down = (torch.randn(16, 512, generator=gen) / math.sqrt(512))
    up = torch.randn(96, 16, generator=gen) / 4
    down_c, up_c = Q._lr_cat(qw, down, up, 0.6, torch.float16)
    Q._sr_seed = lambda: 4242
    gx, gu = Q.nvfp4_lora_backward_fp4(g2d, qw, down_c, up_c)
    wt = Q.nvfp4_weight_t(qw, torch.float16)
    gq, gs, gg = Q._quantize_act_nvfp4_triton(g2d, stochastic=True, seed=4242)
    ref = Q._nvfp4_mm_eager(gq, gs, gg, wt[0], wt[1], wt[2], 512, torch.float64) \
        + (g2d.double() @ up_c.double()) @ down_c.double()
    errs["bwd_fp4"] = _rel_err(gx.double(), ref)
    errs["bwd_gu"] = _rel_err(gu.double(), g2d.double() @ up_c.double())
    # the whole layer, fused (every kernel) against unfused, both backward modes, with and without a stabilizer
    Q.nvfp4_native_supported = _supported_on_cpu
    real_fp4 = Q.fp4_tensor_cores
    Q.fp4_tensor_cores = lambda device: True  # (the fp4 backward's own check)
    seen = {"fused_fp4_bwd": 0, "plain_fp4_bwd": 0}
    real_fused, real_plain = Q.nvfp4_lora_backward_fp4, Q.nvfp4_backward_fp4

    def count(key, fn):
        def wrapped(*a, **k):
            seen[key] += 1
            return fn(*a, **k)
        return wrapped

    Q.nvfp4_lora_backward_fp4 = count("fused_fp4_bwd", real_fused)
    Q.nvfp4_backward_fp4 = count("plain_fp4_bwd", real_plain)
    for stab in (0, 8):
        for backward in ("bf16", "fp4"):
            lin = _layer(16, stab, mult=0.7, n=96, backward=backward)  # (N % 32: the fp4 backward takes it)
            x = torch.randn(2, 19, 512, generator=torch.Generator().manual_seed(1)).half()
            for name, a, b in zip(("y", "grad_x", "grad_down", "grad_up"), _run(lin, x, True), _run(lin, x, False)):
                key = "layer_rel_fp4bwd" if backward == "fp4" else "layer_rel_bf16bwd"
                errs[key] = max(errs[key], _rel_err(a, b))
                errs[f"{key}_{name}"] = max(errs.get(f"{key}_{name}", 0.0), _rel_err(a, b))
    Q.fp4_tensor_cores = real_fp4
    out.update(seen)
    out.update(errs, proj_on=Q.USE_TRITON_NVFP4_PROJ, gemm_on=Q.USE_TRITON_NVFP4_GEMM,
               checked=sorted(Q._NVFP4_GEMM_CHECKED), warned=Q._NVFP4_LORA_WARNED)
    return out


@pytest.mark.skipif(not Q.HAS_TRITON, reason="needs triton (its interpreter runs the kernels on the CPU)")
def test_triton_kernels_in_the_interpreter():
    env = dict(os.environ, TRITON_INTERPRET="1")
    proc = subprocess.run([sys.executable, __file__], capture_output=True, text=True, env=env, timeout=1800,
                          cwd=str(Path(__file__).resolve().parents[1]))
    assert proc.returncode == 0, proc.stderr[-4000:]
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    print("interpreter results:", res)
    assert res["proj_on"] is True and res["gemm_on"] is True and res["warned"] is False
    assert res["checked"] == ["backward", "forward"]  # both directions' first GEMM matched the reference
    # the quantization is bit-identical: the new kernel's codes and scales == the activation kernel's == eager's
    assert res["act_kernel_equal_eager"] and res["proj_codes_equal"] and res["proj_sr_equal"]
    # one rounding of an fp32 sum (the down projection; the GEMM's epilogue with bias and the up projection)
    assert res["proj_h"] <= 1.0 and res["gemm_lr"] <= 1.0
    assert res["gemm_fp32"] <= 1e-6  # the same exact products, summed in fp32
    assert res["bwd_fp4"] <= 2.0 ** -9 and res["bwd_gu"] <= 2.0 ** -9  # (fp16 outputs)
    assert res["fused_fp4_bwd"] == 2 and res["plain_fp4_bwd"] == 2  # the fp4 backward ran on both paths
    assert res["layer_rel_bf16bwd"] <= REL_TOL[torch.float16] and res["layer_rel_fp4bwd"] <= REL_TOL[torch.float16]


if __name__ == "__main__":  # the interpreter test's child process
    print(json.dumps(_interp_checks()))


def test_gemm_check_looks_at_the_fp4_product_alone_and_survives_a_failing_reference(monkeypatch, caplog):
    """A small error in the FP4 product that a large bias would hide is still caught (the check also compares the
    product without bias and low-rank term), and a reference that cannot run turns the triton GEMM off instead of
    rerunning it on every call."""
    monkeypatch.setattr(Q, "_lora_kernel_device", lambda t: True)
    monkeypatch.setattr(Q, "USE_TRITON", True)
    monkeypatch.setattr(Q, "USE_TRITON_NVFP4_GEMM", True)
    monkeypatch.setattr(Q, "_NVFP4_GEMM_CHECKED", set())
    monkeypatch.setattr(Q, "_nvfp4_scaled_mm", Q._nvfp4_mm_eager)
    x = torch.randn(16, 256).bfloat16()
    q, s, g = Q.quantize_act_nvfp4(x)
    qw = Q.quantize_weight(torch.randn(64, 256) * 0.02, "nvfp4")
    bias = torch.full((64,), 1e4).bfloat16()

    def off_by_a_bit(a, a_s, a_g, b, b_s, b_g, n, dtype, bias=None, lr=None):
        y = Q._nvfp4_gemm_unfused(a, a_s, a_g, b, b_s, b_g, n, dtype)
        y = y + 0.05 * y.float().abs().max().to(dtype)  # 5% of the product: far under 2^-6 of a 1e4 bias
        return y if bias is None else y + bias

    monkeypatch.setattr(Q, "_nvfp4_gemm_triton", off_by_a_bit, raising=False)
    ref = Q._nvfp4_gemm_unfused(q, s, g, qw.qdata, qw.scale, qw.scale2, 64, torch.bfloat16, bias)
    with caplog.at_level("WARNING", logger="rulztrainer"):
        out = Q.nvfp4_gemm(q, s, g, qw.qdata, qw.scale, qw.scale2, 64, torch.bfloat16, bias, check="forward")
    assert torch.equal(out, ref) and not Q.USE_TRITON_NVFP4_GEMM and Q._NVFP4_GEMM_CHECKED == set()

    monkeypatch.setattr(Q, "USE_TRITON_NVFP4_GEMM", True)
    monkeypatch.setattr(Q, "_nvfp4_gemm_triton", lambda *a, **k: ref.clone(), raising=False)
    real = Q._nvfp4_gemm_unfused
    state = {"n": 0}

    def flaky(*a, **k):  # the reference fails once (the check), then works (the fallback)
        state["n"] += 1
        if state["n"] == 1:
            raise RuntimeError("scaled_mm not supported")
        return real(*a, **k)

    monkeypatch.setattr(Q, "_nvfp4_gemm_unfused", flaky)
    with caplog.at_level("WARNING", logger="rulztrainer"):
        out = Q.nvfp4_gemm(q, s, g, qw.qdata, qw.scale, qw.scale2, 64, torch.bfloat16, bias, check="forward")
    assert torch.equal(out, ref) and not Q.USE_TRITON_NVFP4_GEMM
    assert any("could not be checked" in r.message for r in caplog.records)
