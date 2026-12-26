import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import quant as Q  # noqa: E402
from rulztrainer import lora as lora_mod  # noqa: E402
from rulztrainer.moss.model import MOSSImageTransformer  # noqa: E402


def test_blocked_roundtrip():
    for rows, cols in [(3072, 192), (100, 7), (128, 4)]:
        m = torch.randn(rows, cols).to(torch.float8_e4m3fn)
        assert torch.equal(Q.from_blocked(Q.to_blocked(m), rows, cols).float(), m.float())


def test_int8_convrot_roundtrip():
    torch.manual_seed(0)
    w = torch.randn(512, 1024) * 0.02
    for fmt in ("int8", "int8_convrot"):
        qw = Q.quantize_weight(w, fmt)
        assert qw.fmt == fmt
        err = (qw.dequantize(torch.float32) - w).abs().mean() / w.abs().mean()
        assert err < 0.02, (fmt, err)


def test_nvfp4_roundtrip():
    torch.manual_seed(0)
    w = torch.randn(300, 1000) * 0.02  # non-multiples of 16 exercise padding
    qw = Q.quantize_weight(w, "nvfp4")
    assert qw.qdata.shape == (304, 504) and qw.qdata.dtype == torch.uint8
    d = qw.dequantize(torch.float32)
    assert d.shape == w.shape
    err = (d - w).abs().mean() / w.abs().mean()
    assert err < 0.15, err
    # exact codes must be representable: requantizing a dequantized tensor is a fixed point
    qw2 = Q.quantize_weight(d, "nvfp4")
    assert (qw2.dequantize(torch.float32) - d).abs().max() < 1e-6
    # an all-zero weight (a zero-initialised layer) stays zero, not 0 / 0 = NaN in every block
    assert torch.equal(Q.quantize_weight(torch.zeros(64, 64), "nvfp4").dequantize(torch.float32), torch.zeros(64, 64))


def test_quant_linear_forward_backward_matches_dense():
    torch.manual_seed(0)
    lin = torch.nn.Linear(1024, 512, bias=True).to(torch.bfloat16)
    x = torch.randn(4, 1024, dtype=torch.bfloat16, requires_grad=True)
    ref = lin(x)
    for fmt in ("int8_convrot", "nvfp4"):
        ql = Q.QuantLinear(Q.quantize_weight(lin.weight.data, fmt), lin.bias.data, torch.bfloat16)
        out = ql(x)
        rel = (out.float() - ref.float()).abs().mean() / ref.float().abs().mean()
        assert rel < (0.03 if fmt.startswith("int8") else 0.15), (fmt, rel)
        out.float().sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        x.grad = None


def test_quantized_model_trains_lora():
    torch.manual_seed(0)
    tiny = dict(dim=1024, ffn_dim=1024, num_heads=8, num_layers=2, text_dim=32, freq_dim=16, latent_channels=128)
    model = MOSSImageTransformer(**tiny).to(torch.bfloat16)
    n = Q.quantize_module_linears(model, "int8_convrot", min_dim=1024)
    assert n > 0
    injected = lora_mod.inject_lora(model, 4, 4, ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"])
    assert all(isinstance(m.base, Q.QuantLinear) for m in injected.values())
    model.train()
    out = model(torch.randn(1, 128, 4, 4).to(torch.bfloat16), torch.tensor([300.0]),
                torch.randn(1, 5, 32).to(torch.bfloat16))
    out.float().pow(2).mean().backward()
    assert all(p.grad is not None for p in lora_mod.lora_parameters(injected))
    # extras (turbo LoRA) only act when enabled
    m = next(iter(injected.values()))
    m.extras.append((torch.randn(2, m.in_features), torch.randn(m.out_features, 2), 1.0))
    x = torch.randn(1, m.in_features).to(torch.bfloat16)
    a = m(x)
    lora_mod.set_extras_enabled(model, True)
    b = m(x)
    assert not torch.allclose(a, b)


# ---------------------------------------------------------------- W8A8 (int8 activations x int8 weight)

import pytest  # noqa: E402

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="W8A8 needs torch._int_mm on CUDA")


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def test_quantize_act_int8_matches_round():
    torch.manual_seed(0)
    x = torch.randn(64, 512) * 3
    x[0] = 0  # all-zero token must not divide by zero
    x[1, 7] = 1e4  # outlier token
    q, s = Q.quantize_act_int8(x)
    amax = x.abs().amax(1, keepdim=True).clamp(min=1e-12)
    ref = torch.round(x / (amax / 127)).to(torch.int8)
    assert q.dtype == torch.int8 and s.shape == (64, 1) and s.dtype == torch.float32
    assert torch.allclose(s, amax / 127)
    assert (q.int() - ref.int()).abs().max() <= 1  # only round-half-even vs half-away ties may differ
    assert q.abs().max() <= 127 and q[0].abs().max() == 0


@cuda_only
@pytest.mark.parametrize("fmt", ["int8", "int8_convrot"])
def test_w8a8_forward_matches_dequant(fmt):
    torch.manual_seed(0)
    w = (torch.randn(8192, 3072) * 0.02).to("cuda", torch.bfloat16)
    x = torch.randn(64, 3072, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(8192, device="cuda", dtype=torch.bfloat16)
    ql = Q.QuantLinear(Q.quantize_weight(w, fmt), bias, torch.bfloat16, int8_matmul=True)
    assert ql.uses_w8a8(x)
    y = ql(x)
    ql.int8_matmul = False
    ref = ql(x)
    assert y.shape == ref.shape == (64, 8192) and y.dtype == torch.bfloat16
    assert _rel(y, ref) < 0.01, _rel(y, ref)
    # 3-D input keeps its leading dims
    assert ql(x.view(2, 32, 3072)).shape == (2, 32, 8192)


@cuda_only
@pytest.mark.parametrize("fmt", ["int8", "int8_convrot"])
def test_w8a8_backward_bf16_matches_dequant(fmt):
    torch.manual_seed(0)
    w = (torch.randn(8192, 3072) * 0.02).to("cuda", torch.bfloat16)
    x = torch.randn(64, 3072, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(64, 8192, device="cuda", dtype=torch.bfloat16)
    ql = Q.QuantLinear(Q.quantize_weight(w, fmt), None, torch.bfloat16, int8_matmul=False)
    ql(x).backward(g)
    ref = x.grad.clone()
    x.grad = None
    ql.int8_matmul, ql.int8_backward = True, "bf16"
    ql(x).backward(g)
    assert _rel(x.grad, ref) < 0.01, _rel(x.grad, ref)  # exact up to bf16 rounding (inverse rotation correct)
    x.grad = None
    ql.int8_backward = "int8"
    ql(x).backward(g)
    assert _rel(x.grad, ref) < 0.03, _rel(x.grad, ref)  # quantized grad_out: ~1% error


@cuda_only
def test_w8a8_small_m_padding():
    torch.manual_seed(0)
    w = (torch.randn(2048, 1024) * 0.02).to("cuda", torch.bfloat16)
    ql = Q.QuantLinear(Q.quantize_weight(w, "int8_convrot"), None, torch.bfloat16, int8_matmul=True)
    for m in (1, 5, 16, 17):
        x = torch.randn(m, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y = ql(x)
        assert y.shape == (m, 2048)
        ql.int8_matmul = False
        ref = ql(x)
        ql.int8_matmul = True
        assert _rel(y, ref) < 0.01, (m, _rel(y, ref))
        for bw in ("bf16", "int8"):
            ql.int8_backward = bw
            ql(x).float().sum().backward()
            assert x.grad.shape == (m, 1024) and torch.isfinite(x.grad).all()
            x.grad = None


def test_w8a8_defaults_and_configure():
    w = torch.randn(1024, 1024) * 0.02
    qw = Q.quantize_weight(w, "int8")
    old = (Q.DEFAULT_INT8_MATMUL, Q.DEFAULT_INT8_BACKWARD)
    try:
        Q.set_int8_defaults(False, "int8")
        ql = Q.QuantLinear(qw, None)
        assert ql.int8_matmul is False and ql.int8_backward == "int8"
        ql2 = Q.QuantLinear(qw, None, int8_matmul=True, int8_backward="bf16")
        assert ql2.int8_matmul is True and ql2.int8_backward == "bf16"
        model = torch.nn.Sequential(ql, ql2, torch.nn.Linear(4, 4))
        assert Q.configure_int8(model, True, "bf16") == 2
        assert ql.int8_matmul and ql.int8_backward == "bf16"
        with pytest.raises(ValueError):
            Q.set_int8_defaults(True, "fp8")
        # nvfp4 and CPU tensors never take the int8 path
        assert not Q.QuantLinear(Q.quantize_weight(w, "nvfp4"), None).uses_w8a8(torch.randn(4, 1024))
        assert not ql2.uses_w8a8(torch.randn(4, 1024))
    finally:
        Q.set_int8_defaults(*old)


@cuda_only
def test_quantized_model_trains_lora_w8a8():
    torch.manual_seed(0)
    tiny = dict(dim=1024, ffn_dim=1024, num_heads=8, num_layers=2, text_dim=32, freq_dim=16, latent_channels=128)
    model = MOSSImageTransformer(**tiny).to("cuda", torch.bfloat16)
    assert Q.quantize_module_linears(model, "int8_convrot", min_dim=1024) > 0
    assert Q.configure_int8(model, True, "bf16") > 0
    model.gradient_checkpointing = True
    injected = lora_mod.inject_lora(model, 4, 4, ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"])
    model.train()
    out = model(torch.randn(1, 128, 4, 4, device="cuda").to(torch.bfloat16), torch.tensor([300.0], device="cuda"),
                torch.randn(1, 5, 32, device="cuda").to(torch.bfloat16))
    out.float().pow(2).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in lora_mod.lora_parameters(injected))
    assert not Q._W8A8_WARNED


# ---------------------------------------------------------------- fused triton kernels vs eager helpers

fused_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and Q.HAS_TRITON),
                                reason="fused W8A8 kernels need triton + CUDA")
_devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cuda"]


@fused_cuda
@pytest.mark.parametrize("device", _devices)
def test_fused_kernels_match_eager(device):
    torch.manual_seed(0)
    shapes = [(64, 3072), (17, 8192), (5, 1000), (3, 12000)]  # single-tile, max tile, odd K, two-pass loop
    for (m, k) in shapes:
        for dt in (torch.bfloat16, torch.float32):
            x = (torch.randn(m, k, device=device) * 3).to(dt)
            x[0] = 0
            x[1, 7] = 1e4
            q_t, s_t = Q._quantize_act_int8_triton(x)
            q_e, s_e = Q._quantize_act_int8_eager(x)
            assert q_t.dtype == torch.int8 and s_t.shape == (m, 1) and s_t.dtype == torch.float32
            assert torch.equal(s_t, s_e), (m, k, dt)
            # both round to nearest even; bf16 inputs repeat values within a row, so an exact .5 tie flips every
            # copy at once and the eager fp32 product may sit on the other side of it: never more than 1 LSB
            assert (q_t.int() - q_e.int()).abs().max() <= 1, (m, k, dt)
            assert q_t[0].abs().max() == 0 and q_t.abs().max() <= 127
        y = torch.randint(-2**20, 2**20, (m, k), dtype=torch.int32, device=device)
        rs = torch.rand(m, 1, device=device) + 0.1
        cs = torch.rand(k, 1, device=device) + 0.1  # weight scale layout [N, 1]; passed transposed like w8a8_forward
        for col in (cs.t(), None):
            # fp32 output: identical operation order, bit-exact
            assert torch.equal(Q._rescale_triton(y, rs, col, torch.float32), Q._rescale_eager(y, rs, col, torch.float32))
            out_t = Q._rescale_triton(y, rs, col, torch.bfloat16)
            out_e = Q._rescale_eager(y, rs, col, torch.bfloat16)
            ref = (y.double() * rs.double() * (col.double() if col is not None else 1.0)).to(torch.bfloat16)
            assert out_t.dtype == torch.bfloat16
            # fused: one rounding to bf16; eager: two when col_scale is given -> within one bf16 ulp of each other
            assert torch.allclose(out_t.float(), ref.float(), rtol=2 ** -7, atol=0), (m, k, col is None)
            assert torch.allclose(out_t.float(), out_e.float(), rtol=2 ** -7, atol=0), (m, k, col is None)
    # the public helpers dispatch to the fused kernels when triton is on
    assert Q.USE_TRITON
    x = torch.randn(8, 1024, device=device, dtype=torch.bfloat16)
    assert torch.equal(Q.quantize_act_int8(x)[0], Q._quantize_act_int8_triton(x)[0])


@fused_cuda
@pytest.mark.parametrize("device", _devices)
def test_fused_rotate_quant_matches_rotate_then_eager(device):
    torch.manual_seed(0)
    shapes = [(64, 3072), (17, 8192), (1, 256), (33, 1024), (300, 3072)]  # several / one / many row tiles, K = 1..32 groups
    for m, k in shapes:
        for dt in (torch.bfloat16, torch.float16):
            x = (torch.randn(m, k, device=device) * 3).to(dt)
            x[0] = 0  # all-zero token must not divide by zero
            if m > 1:
                x[1, 7] = 1e4  # one outlier: the rotation spreads it over its group
            if m > 2:
                x[2, ::97] = 300
            q_t, s_t = Q._rotate_quantize_act_int8_triton(x, 256)
            xr = Q.rotate_act(x, 256)  # two-step path: the matmul rounds the rotated values to the input dtype
            q_e, s_e = Q._quantize_act_int8_eager(xr)
            assert q_t.dtype == torch.int8 and s_t.shape == (m, 1) and s_t.dtype == torch.float32
            # the fused kernel keeps the rotated values in fp32 (hi/lo split through the second dot), the two-step
            # path rounds them to bf16 (rel 2^-8): the row amax, hence the scale, differs by up to one bf16 ulp and
            # the int8 values by at most 1 LSB (|a - b| <= 0.5 LSB before rounding)
            # (the all-zero row apart: its scale is each one's floor, 1e-12 here and 1e-30 there, times an int8 of 0)
            assert torch.allclose(s_t[1:], s_e[1:], rtol=2 ** -7, atol=0), (m, k, dt)
            assert (q_t.int() - q_e.int()).abs().max() <= 1, (m, k, dt)
            assert q_t[0].abs().max() == 0 and q_t.abs().max() <= 127
            # against an fp64 rotation the fused result is the closer one (~0% mismatches vs ~5% for bf16 two-step)
            xr64 = Q.rotate_act(x.double(), 256)
            q64 = torch.round(xr64 / (xr64.abs().amax(1, keepdim=True).clamp(min=1e-12) / 127))
            assert (q_t.double() - q64).abs().max() <= 1, (m, k, dt)
            fused_mism = (q_t.double() != q64).float().mean().item()
            eager_mism = (q_e.double() != q64).float().mean().item()
            assert fused_mism <= eager_mism, (m, k, dt, fused_mism, eager_mism)
    # dispatch: bf16 CUDA input takes the fused kernel; fp32 input and a K that is not a multiple of the group
    # take the two-step path (rotate_act, then the fused quantizer)
    assert Q.USE_TRITON
    x = torch.randn(8, 1024, device=device, dtype=torch.bfloat16)
    assert torch.equal(Q.rotate_quantize_act_int8(x, 256)[0], Q._rotate_quantize_act_int8_triton(x, 256)[0])
    x32 = x.float()
    q, s = Q.rotate_quantize_act_int8(x32, 256)
    q_ref, s_ref = Q.quantize_act_int8(Q.rotate_act(x32, 256))
    assert torch.equal(q, q_ref) and torch.equal(s, s_ref)
    with pytest.raises(ValueError):
        Q._rotate_quantize_act_int8_triton(torch.randn(8, 1000, device=device, dtype=torch.bfloat16), 256)
    assert Q._hadamard_sub(256) == 16 and Q._hadamard_sub(4096) == 64
    assert Q._hadamard_sub(64) is None and Q._hadamard_sub(1024) is None and Q._hadamard_sub(16) is None


@fused_cuda
def test_w8a8_under_torch_compile_keeps_fused_kernels():
    """A torch.compile'd (dynamic) W8A8 layer must not trip the triton launch wrappers: they run eagerly behind a
    graph break, USE_TRITON stays on and the result is bit-identical to the uncompiled fused forward."""
    torch.manual_seed(0)
    w = (torch.randn(2048, 1024) * 0.02).to("cuda", torch.bfloat16)
    ql = Q.QuantLinear(Q.quantize_weight(w, "int8_convrot"), None, torch.bfloat16, int8_matmul=True)
    compiled = torch.compile(ql, dynamic=True)
    assert Q.USE_TRITON
    for m in (64, 80):  # second shape: dynamic recompile / guard path
        x = torch.randn(m, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y = compiled(x)
        y.float().sum().backward()
        assert Q.USE_TRITON and not Q._W8A8_WARNED
        assert torch.equal(y, ql(x))
        assert x.grad is not None and torch.isfinite(x.grad).all()
    torch._dynamo.reset()


@fused_cuda
def test_fused_kernel_failure_falls_back_to_eager(monkeypatch):
    def boom(x):
        raise RuntimeError("simulated triton failure")
    x = torch.randn(8, 1024, device="cuda", dtype=torch.bfloat16)
    q_e, s_e = Q._quantize_act_int8_eager(x)
    monkeypatch.setattr(Q, "_quantize_act_int8_triton", boom)
    monkeypatch.setattr(Q, "USE_TRITON", True)
    q, s = Q.quantize_act_int8(x)
    assert torch.equal(q, q_e) and torch.equal(s, s_e)
    assert Q.USE_TRITON is False  # switched off once, no retry
    assert torch.equal(Q.quantize_act_int8(x)[0], q_e)
    # the fused rotate+quantize follows the same switch: two-step path (rotate_act, eager quantizer)
    q_r, s_r = Q.rotate_quantize_act_int8(x, 256)
    q_r_e, s_r_e = Q._quantize_act_int8_eager(Q.rotate_act(x, 256))
    assert torch.equal(q_r, q_r_e) and torch.equal(s_r, s_r_e)


# ---------------------------------------------------------------- native NVFP4 (FP4 tensor cores)

_fp4_devices = [f"cuda:{i}" for i in range(torch.cuda.device_count()) if Q.fp4_tensor_cores(f"cuda:{i}")]
fp4_cuda = pytest.mark.skipif(not (_fp4_devices and Q.HAS_TRITON), reason="needs a Blackwell GPU (FP4 tensor cores)")


def test_nvfp4_native_off_cpu_and_settings():
    """CPU tensors, the setting off, or a GPU without FP4 tensor cores: the dequantize path, as before."""
    torch.manual_seed(0)
    w = torch.randn(256, 512) * 0.02
    qw = Q.quantize_weight(w, "nvfp4")
    assert not Q.nvfp4_native_supported(torch.randn(4, 512), qw) and not Q.fp4_tensor_cores("cpu")
    old = Q.DEFAULT_NVFP4_MATMUL
    try:
        Q.set_nvfp4_default(False)
        ql = Q.QuantLinear(qw, None, torch.float32)
        assert ql.nvfp4_matmul is False
        Q.set_nvfp4_default(True)
        ql2 = Q.QuantLinear(qw, None, torch.float32)
        model = torch.nn.Sequential(ql, ql2, Q.QuantLinear(Q.quantize_weight(w, "int8"), None, torch.float32))
        assert Q.configure_nvfp4(model, True) == 2 and ql.nvfp4_matmul and ql2.nvfp4_matmul
    finally:
        Q.set_nvfp4_default(old)
    x = torch.randn(4, 512, requires_grad=True)
    y = ql(x)
    ref = x.detach() @ qw.dequantize(torch.float32).t()
    assert torch.allclose(y, ref, atol=1e-5)
    # the eager activation quantizer (fallback) lays scales out for cuBLAS: rows padded to 128
    q, s, g = Q.quantize_act_nvfp4(torch.randn(20, 512))
    assert q.shape == (20, 256) and s.shape == (128, 32) and g.shape == (1,)


@fused_cuda
@pytest.mark.parametrize("device", _devices)
def test_nvfp4_dequant_kernel_matches_eager(device):
    torch.manual_seed(0)
    for rows, cols in ((1000, 3000), (128, 64), (6144, 1536)):
        qw = Q.quantize_weight((torch.randn(rows, cols) * 0.02).to(device), "nvfp4")
        for dtype in (torch.bfloat16, torch.float32):
            fast = Q._dequantize_nvfp4_triton(qw.qdata, qw.scale, qw.scale2, qw.orig_shape, dtype)
            slow = Q._dequantize_nvfp4_eager(qw.qdata, qw.scale, qw.scale2, qw.orig_shape, dtype)
            assert torch.equal(fast, slow), (rows, cols, dtype)


@fused_cuda
@pytest.mark.parametrize("device", _devices)
def test_nvfp4_act_quant_kernel_matches_reference(device):
    torch.manual_seed(1)
    for m, k in ((4113, 3072), (5, 64), (300, 6144)):
        x = (torch.randn(m, k) * 3).to(device, torch.bfloat16)
        x[0, :16] = 0  # an all-zero block
        x[1, 16:32] = 0.25 * torch.tensor([1.0, -1.0] * 8)  # exact e2m1 ties after scaling
        _check_act_quant_nvfp4(x)
    # block scales on, and a hair (below an fp16 ulp) either side of, every e4m3 midpoint, subnormals included: a
    # cast that rounds through fp16 first (triton 3.6 on sm_89) lands on the wrong neighbour. Global amax 2688 makes
    # the per-tensor scale exactly 1, so a block's scale is its amax / 6.
    e4m3 = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()  # 0 .. 448 (127 is NaN)
    mids = (e4m3[:-1] + e4m3[1:]) / 2
    amax = torch.cat([6 * 448.0 * torch.ones(1)] + [6 * mids * (1 + d) for d in (-2.0 ** -14, 0.0, 2.0 ** -14)])
    blocks = torch.zeros(Q._roundup(amax.numel(), 64), 16)
    blocks[: amax.numel(), 0] = amax
    blocks[: amax.numel(), 1] = -amax / 3
    _check_act_quant_nvfp4(blocks.reshape(-1, 1024).to(device))


def _check_act_quant_nvfp4(x):
    m, k = x.shape
    q, s, g = Q._quantize_act_nvfp4_triton(x)
    q_r, s_r, _ = Q.quantize_nvfp4(x, g)
    assert torch.equal(q, q_r[:m])
    got = Q.from_blocked(s, Q._roundup(m, 128), Q._ceil_div(k // 16, 4) * 4)[:m, : k // 16]
    want = Q.from_blocked(s_r, Q._roundup(m, 16), k // 16)[:m]
    assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))


@fp4_cuda
def test_nvfp4_native_forward_backward():
    """W4A4 forward = the product of the two NVFP4 operands (to bf16 rounding); backward exact against the stored
    weight; the bias and padded weight rows are handled; a QuantLinear takes the native path."""
    dev = _fp4_devices[0]
    torch.manual_seed(2)
    w = (torch.randn(1000, 3072) * 0.02).to(dev)  # 1000 rows: padded to 1008 in storage
    bias = torch.randn(1000, device=dev, dtype=torch.bfloat16)
    qw = Q.quantize_weight(w, "nvfp4")
    ql = Q.QuantLinear(qw, bias, torch.bfloat16)
    ql.nvfp4_matmul = True
    x = torch.randn(2, 77, 3072, device=dev, dtype=torch.bfloat16, requires_grad=True)
    assert ql.uses_native_fp4(x)
    y = ql(x)
    a, a_s, a_g = Q.quantize_act_nvfp4(x.detach().reshape(-1, 3072))
    x_q = Q.dequantize_nvfp4(a, a_s, a_g, (154, 3072), torch.float32)  # what the FP4 kernel sees
    ref = x_q @ qw.dequantize(torch.float32).t() + bias.float()
    assert y.shape == (2, 77, 1000)
    assert ((y.float().reshape(-1, 1000) - ref).norm() / ref.norm()) < 5e-3
    g = torch.randn_like(y)
    y.backward(g)
    want = (g.reshape(-1, 1000) @ qw.dequantize(torch.bfloat16)).reshape(x.shape)
    assert torch.equal(x.grad, want)
    ql.nvfp4_matmul = False
    assert not ql.uses_native_fp4(x)


@fp4_cuda
def test_nvfp4_stochastic_rounding_is_unbiased():
    """Stochastic rounding: block scales round up (no value clips), every value lands on one of its two e2m1
    neighbours, and the mean over seeds is the value (round to nearest is biased toward the grid points)."""
    dev = _fp4_devices[0]
    torch.manual_seed(3)
    x = (torch.randn(64, 256) * 2).to(dev, torch.bfloat16)
    x[5] *= 1e-5  # blocks whose scale is an e4m3 subnormal, or rounds to 0 to nearest
    q, s, g = Q._quantize_act_nvfp4_triton(x)
    nearest = Q.dequantize_nvfp4(q, s, g, (64, 256), torch.float32)
    step = x.float().abs().amax(dim=1, keepdim=True) * 0.4  # wider than any e2m1 gap at this scale
    exact = (x.float().reshape(64, 16, 16).abs().amax(-1) / 6 / g).clamp(max=448)
    e4m3 = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float().to(dev)  # all finite, ascending
    acc = torch.zeros(64, 256, device=dev)
    n = 400
    for seed in range(n):
        qs, ss, gs = Q._quantize_act_nvfp4_triton(x, stochastic=True, seed=seed)
        got = Q.from_blocked(ss, 128, 16)[:64].float()
        assert torch.equal(got, e4m3[torch.searchsorted(e4m3, exact)]) and torch.equal(gs, g)  # smallest >= exact
        v = Q.dequantize_nvfp4(qs, ss, gs, (64, 256), torch.float32)
        assert ((v - x.float()).abs() <= step + 1e-6).all()
        acc += v
    mean_err = ((acc / n) - x.float()).norm() / x.float().norm()
    rtn_err = (nearest - x.float()).norm() / x.float().norm()
    assert mean_err < rtn_err / 3, (mean_err.item(), rtn_err.item())


@fp4_cuda
def test_nvfp4_fp4_backward_close_to_exact():
    """nvfp4_backward="fp4": grad_x on the FP4 tensor cores stays close to the exact bf16 backward (same forward)."""
    dev = _fp4_devices[0]
    torch.manual_seed(4)
    w = (torch.randn(1000, 3072) * 0.02).to(dev)
    qw = Q.quantize_weight(w, "nvfp4")
    ql = Q.QuantLinear(qw, None, torch.bfloat16)
    Q.configure_nvfp4(torch.nn.Sequential(ql), True, "fp4")
    assert ql.nvfp4_backward == "fp4"
    x = torch.randn(2, 77, 3072, device=dev, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(2, 77, 1000, device=dev, dtype=torch.bfloat16)
    ql(x).backward(g)
    exact = (g.reshape(-1, 1000) @ qw.dequantize(torch.bfloat16)).float().reshape(x.shape)
    rel = ((x.grad.float() - exact).norm() / exact.norm()).item()
    cos = torch.nn.functional.cosine_similarity(x.grad.float().flatten(), exact.flatten(), dim=0).item()
    assert rel < 0.3 and cos > 0.95, (rel, cos)
    with pytest.raises(ValueError):
        Q.configure_nvfp4(torch.nn.Sequential(ql), True, "int4")


def test_out_of_memory_passes_through_the_quantized_matmuls(monkeypatch):
    """An OOM is never a kernel problem: it must reach the trainer (which keeps fewer activations and redoes the
    step) instead of being retried with a dequantized weight, which needs more memory still."""
    import pytest

    def oom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory (test)")

    qw = Q.quantize_weight(torch.randn(32, 64), "int8")
    x = torch.randn(3, 64, requires_grad=True)
    monkeypatch.setattr(Q, "w8a8_forward", oom)
    with pytest.raises(torch.OutOfMemoryError):
        Q._W8A8LinearFn.apply(x, None, qw, "int8")
    monkeypatch.setattr(Q, "w8a8_forward", lambda x2d, w, b: x2d @ w.dequantize(x2d.dtype).t())
    monkeypatch.setattr(Q, "w8a8_backward_x", oom)
    with pytest.raises(torch.OutOfMemoryError):
        Q._W8A8LinearFn.apply(x, None, qw, "int8").sum().backward()
    q4 = Q.quantize_weight(torch.randn(32, 64), "nvfp4")
    monkeypatch.setattr(Q, "nvfp4_forward", oom)
    with pytest.raises(torch.OutOfMemoryError):
        Q._NVFP4LinearFn.apply(x, None, q4, "bf16")


def test_out_of_memory_in_a_triton_kernel_keeps_triton_on(monkeypatch):
    import pytest

    if not (torch.cuda.is_available() and Q.HAS_TRITON):
        pytest.skip("needs CUDA and triton")

    def oom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory (test)")

    monkeypatch.setattr(Q, "USE_TRITON", True)
    monkeypatch.setattr(Q, "_quantize_act_int8_triton", oom)
    with pytest.raises(torch.OutOfMemoryError):
        Q.quantize_act_int8(torch.randn(4, 32, device="cuda"))
    assert Q.USE_TRITON  # a launch failure switches triton off for the process; an OOM must not


# ---------------------------------------------------------------- fused int8 backward GEMM

class _FakeCudaTensor(torch.Tensor):
    """CPU tensor that reports is_cuda, so the dispatch in w8a8_backward_x can be tested without a GPU."""

    @property
    def is_cuda(self):
        return True


def _int8_grad_reference(g_i8, g_scale, qdata, dtype):
    # the exact int32 product without cuBLAS (its int8 kernel refuses some shapes, e.g. 17 x 72 x 40): every sum here
    # is below 127 * 127 * 8192 < 2**53, so float64 is exact; then the same rescale as the unfused path
    y_i32 = (g_i8.double() @ qdata.double()).to(torch.int32)
    if g_i8.shape[1] % 8 == 0 and qdata.shape[1] % 16 == 0:  # where cuBLAS takes it, it must agree as well
        assert torch.equal(y_i32, Q._int_mm_padded(g_i8, qdata.t().contiguous().t()))
    return Q._rescale(y_i32, g_scale, None, dtype)


@fused_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m,n,k", [(1, 64, 128), (16, 256, 512), (17, 72, 40), (1001, 1000, 776), (300, 3072, 8192)])
def test_int8_grad_mm_triton_matches_int_mm(m, n, k, dtype):
    torch.manual_seed(0)
    g = torch.randn(m, n, device="cuda").to(dtype)
    q = torch.randint(-127, 128, (n, k), dtype=torch.int8, device="cuda")
    g_i8, g_scale = Q.quantize_act_int8(g)
    out = Q._int8_grad_mm_triton(g_i8, g_scale, q, dtype)
    assert out.dtype == dtype and out.shape == (m, k)
    assert torch.equal(out, _int8_grad_reference(g_i8, g_scale, q, dtype)), (m, n, k, dtype)
    assert Q._int8_grad_mm_triton(g_i8[:0], g_scale[:0], q, dtype).shape == (0, k)


@fused_cuda
@pytest.mark.parametrize("fmt", ["int8", "int8_convrot"])
@pytest.mark.parametrize("m", [7, 333])
def test_w8a8_backward_x_fused_int8_matches_unfused(monkeypatch, fmt, m):
    torch.manual_seed(0)
    qw = Q.quantize_weight((torch.randn(512, 1024) * 0.02).to("cuda"), fmt)
    g = torch.randn(m, 512, device="cuda", dtype=torch.bfloat16)
    monkeypatch.setattr(Q, "USE_TRITON_INT8_GRAD", True)
    fused = Q.w8a8_backward_x(g, qw, "int8")
    assert Q.USE_TRITON_INT8_GRAD
    monkeypatch.setattr(Q, "USE_TRITON_INT8_GRAD", False)
    assert torch.equal(fused, Q.w8a8_backward_x(g, qw, "int8"))


@pytest.mark.parametrize("fmt", ["int8", "int8_convrot"])
def test_int8_grad_kernel_failure_flips_only_its_own_flag(monkeypatch, fmt):
    torch.manual_seed(0)
    qw = Q.quantize_weight(torch.randn(64, 256) * 0.02, fmt)
    g = torch.randn(5, 64, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    ref = Q.w8a8_backward_x(g.as_subclass(torch.Tensor), qw, "int8")  # real CPU tensor: always the unfused path
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise RuntimeError("simulated triton failure")

    monkeypatch.setattr(Q, "_int8_grad_mm_triton", boom, raising=False)
    monkeypatch.setattr(Q, "USE_TRITON_INT8_GRAD", True)
    monkeypatch.setattr(Q, "USE_TRITON", True)
    monkeypatch.setattr(Q, "quantize_act_int8", Q._quantize_act_int8_eager)  # no GPU kernels for the fake tensor
    monkeypatch.setattr(Q, "_rescale_triton", lambda *a: Q._rescale_eager(*a), raising=False)
    out = Q.w8a8_backward_x(g, qw, "int8")
    assert calls == [1]
    assert Q.USE_TRITON_INT8_GRAD is False and Q.USE_TRITON is True
    assert torch.equal(out.as_subclass(torch.Tensor), ref)
    Q.w8a8_backward_x(g, qw, "int8")
    assert calls == [1]  # switched off once, no retry


def test_int8_grad_kernel_out_of_memory_passes_through(monkeypatch):
    qw = Q.quantize_weight(torch.randn(64, 256) * 0.02, "int8")
    g = torch.randn(5, 64, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)

    def oom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory (test)")

    monkeypatch.setattr(Q, "_int8_grad_mm_triton", oom, raising=False)
    monkeypatch.setattr(Q, "USE_TRITON_INT8_GRAD", True)
    monkeypatch.setattr(Q, "quantize_act_int8", Q._quantize_act_int8_eager)
    with pytest.raises(torch.OutOfMemoryError):
        Q.w8a8_backward_x(g, qw, "int8")
    assert Q.USE_TRITON_INT8_GRAD  # an OOM is not a kernel problem


# ---------------------------------------------------------------- fp4 backward: W^T requantized from the stored codes

def _handmade_nvfp4(n, k, rows=None, seed=0, scale2=0.37):
    """An NVFP4 weight built from its parts: every e2m1 code (-0 included), block scales over the whole finite e4m3
    range (subnormals, 0 and 448 included), a per-tensor scale whose products need rounding to bf16 / fp16, and
    optionally storage rows beyond N (padding)."""
    gen = torch.Generator().manual_seed(seed)
    rows = rows or n
    packed = torch.randint(0, 256, (rows, k // 2), generator=gen, dtype=torch.int32).to(torch.uint8)
    e4m3 = torch.randint(0, 127, (rows, k // 16), generator=gen, dtype=torch.int32).to(torch.uint8)
    e4m3[0, 0] = 0  # a zero block scale: the whole block dequantizes to 0
    e4m3[1, :] = 126  # 448 everywhere in one row: the largest values
    scales = Q.to_blocked(e4m3.view(torch.float8_e4m3fn))
    return Q.QuantWeight("nvfp4", packed, scales, torch.tensor(scale2), (n, k))


def _same_wt(a, b) -> bool:
    return (torch.equal(a[0], b[0]) and torch.equal(a[1].view(torch.uint8), b[1].view(torch.uint8))
            and torch.equal(a[2], b[2]))


_WT_SHAPES = [(32, 16), (96, 48), (160, 208), (1024, 3072), (1536, 6144), (6144, 1536)]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_nvfp4_weight_t_eager_maths_equals_the_definition(dtype):
    """The fused route's maths (W^T built from the stored codes and scales, its per-tensor scale from the amax of the
    dequantized values) gives exactly what the fp4 backward has used: dequantize to the grad dtype, transpose, quantize
    to nearest. N % 16 != 0 per 64 (scale columns padded to 4), K not a multiple of 128, padded storage rows, zero
    blocks, every code and e4m3 scale, quantized random weights and an all-zero weight."""
    torch.manual_seed(5)
    for i, (n, k) in enumerate(_WT_SHAPES):
        weights = [Q.quantize_weight(torch.randn(n, k) * 0.02, "nvfp4"),
                   _handmade_nvfp4(n, k, seed=i), _handmade_nvfp4(n, k, rows=n + 32, seed=i + 50, scale2=3.1e-4)]
        if n * k <= 160 * 208:
            weights.append(Q.quantize_weight(torch.zeros(n, k), "nvfp4"))
        for qw in weights:
            got = Q._nvfp4_weight_t_eager(qw, dtype)
            want = Q._nvfp4_weight_t_unfused(qw, dtype)
            assert got[0].shape == (k, n // 2) and got[1].shape == want[1].shape
            assert _same_wt(got, want), (n, k, dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_nvfp4_weight_t_eager_maths_on_a_tiny_weight(dtype):
    """amax below 2.688e-9: the eager definition quantizes the blocks against the per-tensor scale clamped to 1e-12
    (quantize_nvfp4) but returns the unclamped one; the eager maths do the same."""
    torch.manual_seed(10)
    for scale in (1e-11, 1e-13):
        qw = Q.quantize_weight(torch.randn(96, 64) * scale, "nvfp4")
        got, want = Q._nvfp4_weight_t_eager(qw, dtype), Q._nvfp4_weight_t_unfused(qw, dtype)
        assert want[2].item() < 1e-12 and _same_wt(got, want), scale


def test_build_nvfp4_backward_caches_only_where_a_backward_runs(monkeypatch):
    """Layers in blocks before the first trained one never run a backward: no copy, and the option is turned off on
    them (no copy later either); the others are built; layers off native matmul are skipped."""
    blocks = torch.nn.ModuleList()
    for i in range(4):
        blk = torch.nn.Module()
        blk.lin = Q.QuantLinear(_handmade_nvfp4(64, 64, seed=i), None, torch.bfloat16)
        blocks.append(blk)
    model = torch.nn.Module()
    model.layers = blocks
    Q.configure_nvfp4(model, True, "fp4", cache=True)
    blocks[3].lin.nvfp4_matmul = False
    monkeypatch.setattr(Q, "nvfp4_weight_t_fusable", lambda qw: True)
    monkeypatch.setattr(Q, "_WT_CACHE", None)
    n, b = Q.build_nvfp4_backward_caches(model, [1, 2, 3])
    assert (n, b) == (2, 2 * Q.nvfp4_backward_cache_bytes(blocks[1].lin.qw))
    assert [blk.lin.nvfp4_backward_cache for blk in blocks] == [False, True, True, True]
    for i, want in enumerate((False, True, True, False)):
        qw = blocks[i].lin.qw
        kept, _ = Q._wt_lookup(qw, Q._wt_fingerprint(qw), torch.bfloat16)
        assert (kept is not None) == want, i
    assert Q.drop_nvfp4_backward_caches(model) == 2
    assert not any(blk.lin.nvfp4_backward_cache for blk in blocks)


def test_trainer_drops_the_kept_wt_on_out_of_memory(monkeypatch):
    """Trainer._drop_nvfp4_backward_caches (first answer to an out-of-memory step): copies go, the option goes off,
    status.json keeps saying they were held (the run's measured memory had them); False once nothing is left."""
    from types import SimpleNamespace

    from rulztrainer.trainer import Trainer

    ql = Q.QuantLinear(_handmade_nvfp4(64, 64), None, torch.bfloat16)
    model = torch.nn.Sequential(ql)
    Q.configure_nvfp4(model, True, "fp4", cache=True)
    monkeypatch.setattr(Q, "_WT_CACHE", None)
    Q.nvfp4_weight_t(ql.qw, torch.bfloat16, keep=True)
    status = {"nvfp4_backward_cache": True}
    fake = SimpleNamespace(replicas=[(model, None, "cpu")], status=SimpleNamespace(update=status.update))
    drop = Trainer._drop_nvfp4_backward_caches.__get__(fake)
    assert drop("at step 3") is True
    assert not ql.nvfp4_backward_cache and Q._wt_lookup(ql.qw, Q._wt_fingerprint(ql.qw), torch.bfloat16)[0] is None
    assert status == {"nvfp4_backward_cache": True}
    assert drop("at step 4") is False


def test_nvfp4_weight_t_scale_kept_per_weight_and_dropped_when_it_changes(monkeypatch):
    """W^T's per-tensor scale is reduced once per weight and grad dtype and handed to the fused kernel afterwards;
    an in-place change of the codes, block scales or per-tensor scale, or another tensor, starts over. keep (the
    nvfp4_backward_cache option) also keeps the whole W^T: the next call returns it without a kernel."""
    qw = _handmade_nvfp4(96, 48, seed=3)
    qw = Q.QuantWeight("nvfp4", qw.qdata.as_subclass(_FakeCudaTensor), qw.scale, qw.scale2, qw.orig_shape)
    calls = []

    def fake_kernel(q, dtype, g=None, **kw):
        calls.append(None if g is None else g.clone())
        plain = Q.QuantWeight("nvfp4", q.qdata.as_subclass(torch.Tensor), q.scale, q.scale2, q.orig_shape)
        out = Q._nvfp4_weight_t_eager(plain, dtype)
        if g is not None:
            assert torch.equal(g, out[2])  # the kept scale is the one the kernel would reduce
        return out

    monkeypatch.setattr(Q, "_nvfp4_weight_t_triton", fake_kernel, raising=False)
    monkeypatch.setattr(Q, "USE_TRITON", True)
    monkeypatch.setattr(Q, "USE_TRITON_NVFP4_WT", True)
    monkeypatch.setattr(Q, "_WT_CACHE", None)
    want = Q._nvfp4_weight_t_eager(Q.QuantWeight("nvfp4", qw.qdata.as_subclass(torch.Tensor), qw.scale, qw.scale2,
                                                 qw.orig_shape), torch.bfloat16)
    assert _same_wt(Q.nvfp4_weight_t(qw, torch.bfloat16), want) and calls == [None]
    assert _same_wt(Q.nvfp4_weight_t(qw, torch.bfloat16), want) and calls[1] is not None  # scale reused
    Q.nvfp4_weight_t(qw, torch.float16)
    assert calls[2] is None  # another dtype: its own scale
    for t in (qw.qdata, qw.scale, qw.scale2):  # any in-place change: reduced again
        t.copy_(t.clone())
        n = len(calls)
        Q.nvfp4_weight_t(qw, torch.bfloat16)
        assert calls[n] is None
    qw2 = Q.QuantWeight("nvfp4", qw.qdata.clone(), qw.scale, qw.scale2, qw.orig_shape)  # another tensor
    assert Q._wt_entry(qw2, Q._wt_fingerprint(qw2)) is None
    # the same codes with another block-scale or per-tensor-scale object (equal values, or memory reused): a miss
    assert Q._wt_entry(qw, Q._wt_fingerprint(qw)) is not None
    for other in (Q.QuantWeight("nvfp4", qw.qdata, qw.scale.clone(), qw.scale2, qw.orig_shape),
                  Q.QuantWeight("nvfp4", qw.qdata, qw.scale, qw.scale2.clone(), qw.orig_shape)):
        assert Q._wt_entry(other, Q._wt_fingerprint(other)) is None
    # keep: the whole W^T stays for the next calls (same objects), until the weight changes
    kept = Q.nvfp4_weight_t(qw, torch.bfloat16, keep=True)
    n = len(calls)
    assert Q.nvfp4_weight_t(qw, torch.bfloat16) is kept and len(calls) == n
    assert Q.nvfp4_weight_t(qw, torch.float16) is not kept and len(calls) == n + 1  # one kept copy: bf16's
    assert Q.nvfp4_weight_t(qw, torch.bfloat16) is kept
    kept16 = Q.nvfp4_weight_t(qw, torch.float16, keep=True)  # the backward's dtype differs: its copy replaces
    assert Q.nvfp4_weight_t(qw, torch.float16) is kept16 and Q.nvfp4_weight_t(qw, torch.bfloat16) is not kept
    kept = Q.nvfp4_weight_t(qw, torch.bfloat16, keep=True)
    qw.qdata.copy_(qw.qdata.clone())
    assert Q.nvfp4_weight_t(qw, torch.bfloat16) is not kept
    # an entry goes with its weight's codes tensor
    n_entries = len(Q._WT_CACHE)
    del qw, qw2, kept, other
    import gc
    gc.collect()
    assert len(Q._WT_CACHE) < n_entries


def test_nvfp4_weight_t_kernel_failure_falls_back_to_the_definition(monkeypatch):
    qw = _handmade_nvfp4(64, 32, seed=4)
    fake = Q.QuantWeight("nvfp4", qw.qdata.as_subclass(_FakeCudaTensor), qw.scale, qw.scale2, qw.orig_shape)
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise RuntimeError("simulated triton failure")

    monkeypatch.setattr(Q, "_nvfp4_weight_t_triton", boom, raising=False)
    monkeypatch.setattr(Q, "_nvfp4_weight_t_unfused", lambda q, dt: Q._nvfp4_weight_t_eager(qw, dt))
    monkeypatch.setattr(Q, "USE_TRITON", True)
    monkeypatch.setattr(Q, "USE_TRITON_NVFP4_WT", True)
    monkeypatch.setattr(Q, "_WT_CACHE", None)
    out = Q.nvfp4_weight_t(fake, torch.bfloat16)
    assert calls == [1] and Q.USE_TRITON_NVFP4_WT is False and Q.USE_TRITON is True
    assert _same_wt(out, Q._nvfp4_weight_t_eager(qw, torch.bfloat16))
    Q.nvfp4_weight_t(fake, torch.bfloat16)
    assert calls == [1]  # switched off once, no retry
    monkeypatch.setattr(Q, "USE_TRITON_NVFP4_WT", True)
    monkeypatch.setattr(Q, "_nvfp4_weight_t_triton",
                        lambda *a, **k: (_ for _ in ()).throw(torch.OutOfMemoryError("CUDA out of memory (test)")))
    monkeypatch.setattr(Q, "_WT_CACHE", None)
    with pytest.raises(torch.OutOfMemoryError):
        Q.nvfp4_weight_t(fake, torch.bfloat16)
    assert Q.USE_TRITON_NVFP4_WT  # an OOM is not a kernel problem


def test_nvfp4_cache_setting_and_autograd_arity():
    """configure_nvfp4 sets nvfp4_backward_cache only when given (a race turn leaves it); the autograd function takes
    the old four arguments and the new fifth, forward and backward (exact path off the GPU)."""
    torch.manual_seed(6)
    qw = Q.quantize_weight(torch.randn(64, 128) * 0.02, "nvfp4")
    ql = Q.QuantLinear(qw, None, torch.float32)
    model = torch.nn.Sequential(ql)
    assert ql.nvfp4_backward_cache is False
    Q.configure_nvfp4(model, True, "fp4", cache=True)
    assert ql.nvfp4_backward_cache and ql.nvfp4_backward == "fp4"
    Q.configure_nvfp4(model, True, "bf16")
    assert ql.nvfp4_backward_cache and ql.nvfp4_backward == "bf16"
    Q.configure_nvfp4(model, True, "fp4", cache=False)
    assert not ql.nvfp4_backward_cache
    assert Q.build_nvfp4_backward_caches(model) == (0, 0)  # off, and a CPU weight is never kept
    ql.nvfp4_backward_cache = True
    assert Q.build_nvfp4_backward_caches(model) == (0, 0)
    want = qw.dequantize(torch.float32)
    for args in (("fp4",), ("fp4", True)):
        x = torch.randn(3, 128, requires_grad=True)
        y = Q._NVFP4LinearFn.apply(x, None, qw, *args)
        g = torch.randn_like(y)
        y.backward(g)
        assert torch.allclose(x.grad, g @ want, atol=1e-6)
    assert Q.nvfp4_backward_cache_bytes(Q.QuantWeight("nvfp4", qw.qdata, qw.scale, qw.scale2, (16384, 6144))) == \
        6144 * 16384 // 2 + 6144 * 1024
    # dropping (the trainer, after running out of memory building them): the flag off and the kept copy gone
    kept = Q.nvfp4_weight_t(ql.qw, torch.float32, keep=True)
    assert Q.nvfp4_weight_t(ql.qw, torch.float32) is kept
    Q.drop_nvfp4_backward_caches(model)
    assert not ql.nvfp4_backward_cache and Q.nvfp4_weight_t(ql.qw, torch.float32) is not kept


@pytest.mark.parametrize("route", ["plain", "checkpointed", "checkpointed_offload_hooks"])
def test_nvfp4_kept_wt_is_found_in_the_backward(monkeypatch, route):
    """The kept W^T (and the kept scale) are found again from the tensors autograd hands the backward: directly, through
    the trainer's non-reentrant checkpoint (recomputed forward), and with activation_offload's saved-tensor hooks."""
    from rulztrainer import checkpointing as ckpt
    from rulztrainer.actoffload import ActivationOffload

    torch.manual_seed(9)
    qw = Q.quantize_weight(torch.randn(64, 128) * 0.02, "nvfp4")
    ql = Q.QuantLinear(qw, None, torch.float32)
    Q.configure_nvfp4(torch.nn.Sequential(ql), True, "fp4", cache=True)
    monkeypatch.setattr(Q, "_WT_CACHE", None)
    kept = Q.nvfp4_weight_t(ql.qw, torch.float32, keep=True)
    seen = []
    monkeypatch.setattr(Q, "nvfp4_native_supported", lambda x, w: True)
    monkeypatch.setattr(Q, "nvfp4_forward", lambda x2d, w, b: x2d @ w.dequantize(x2d.dtype).t())
    monkeypatch.setattr(Q, "nvfp4_backward_fp4_supported", lambda g, w: True)

    def fake_backward(g2d, w, keep_wt=False):
        seen.append((keep_wt, Q.nvfp4_weight_t(w, g2d.dtype, keep=keep_wt) is kept))
        return g2d @ w.dequantize(g2d.dtype)

    monkeypatch.setattr(Q, "nvfp4_backward_fp4", fake_backward)
    x = torch.randn(3, 128, requires_grad=True)
    owner = torch.nn.Module()
    if route == "checkpointed_offload_hooks":
        owner.activation_offload = ActivationOffload()
        owner.activation_offload.enabled = True  # (CPU tensors pass its hooks unchanged, as frozen GPU weights do)
    y = ql(x) if route == "plain" else ckpt.checkpointed(owner, ql, x)
    y.sum().backward()
    assert seen == [(True, True)]
    assert torch.allclose(x.grad, torch.ones(3, 64) @ qw.dequantize(torch.float32), atol=1e-6)


def test_bench_i8_grad_script_is_inert_without_cuda(monkeypatch, capsys):
    """scripts/bench_i8_grad.py runs nothing when imported, and refuses to run without a CUDA GPU."""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "bench_i8_grad.py"
    spec = importlib.util.spec_from_file_location("bench_i8_grad_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert capsys.readouterr().out == ""
    assert sum(mod.KREA2_LAYERS.values()) == 8 and len(list(mod._wide_configs(False))) == 192
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert mod.main([]) == 2
    assert "needs a CUDA GPU" in capsys.readouterr().err


def test_nvfp4_backward_cache_validation():
    from rulztrainer.config import TrainConfig

    assert TrainConfig().nvfp4_backward_cache is False
    TrainConfig(nvfp4_backward="fp4", nvfp4_backward_cache=True).validate()
    TrainConfig(nvfp4_backward_cache=True).validate()  # bf16 backward: it does nothing (a race's bf16 row, its winner)
    # a race with an fp4 row and a bf16 row: every row validates (the cache applies to the fp4 row only)
    TrainConfig(race=True, probe_every=10, face_refs=["ref.png"], steps=40, nvfp4_backward_cache=True,
                race_configs=[{"name": "a"}, {"name": "b", "nvfp4_backward": "fp4"}]).validate()
    for bad, msg in ((dict(nvfp4_backward="fp4", nvfp4_backward_cache=True, finetune=True, learning_rate=1e-5),
                      "fine-tune"),
                     (dict(nvfp4_backward="fp4", nvfp4_backward_cache=True, block_swap=4), "block_swap")):
        with pytest.raises(ValueError, match=msg):
            TrainConfig(**bad).validate()


@fused_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_nvfp4_weight_t_kernel_matches_unfused(dtype):
    """The fused triton W^T requantization equals dequantize -> transpose -> quantize bit for bit, with its own scale
    pass or a kept scale, on handmade and quantized weights, Krea 2 shapes included."""
    torch.manual_seed(7)
    for i, (n, k) in enumerate(_WT_SHAPES + [(16384, 6144), (6144, 16384)]):
        for qw in (Q.quantize_weight((torch.randn(n, k) * 0.02).cuda(), "nvfp4"),
                   _handmade_nvfp4(n, k, seed=i), _handmade_nvfp4(n, k, rows=n + 32, seed=i + 50, scale2=3.1e-4)):
            qw = Q.QuantWeight("nvfp4", qw.qdata.cuda(), qw.scale.cuda(), qw.scale2.cuda(), qw.orig_shape)
            want = Q._nvfp4_weight_t_unfused(qw, dtype)
            got = Q._nvfp4_weight_t_triton(qw, dtype)
            assert _same_wt(got, want), (n, k, dtype)
            assert _same_wt(Q._nvfp4_weight_t_triton(qw, dtype, got[2].clone()), want)
            if n * k < 2 ** 22:
                cpu = Q.QuantWeight("nvfp4", qw.qdata.cpu(), qw.scale.cpu(), qw.scale2.cpu(), qw.orig_shape)
                # the eager reference is checked against the unfused path on the same device: CUDA and the CPU can
                # round the per-tensor scale (amax / 2688) a float bit apart, which flips a few codes on both paths
                # alike (seen on an RTX 5090: fused == unfused everywhere, CPU eager one bit off in the scale)
                assert _same_wt(Q._nvfp4_weight_t_eager(cpu, dtype), Q._nvfp4_weight_t_unfused(cpu, dtype))


@fp4_cuda
def test_nvfp4_fp4_backward_unchanged_by_the_fused_wt(monkeypatch):
    """The fp4 backward's grad_x with the fused W^T (and with it kept) is the one the unfused path gives, bit for bit
    (same stochastic-rounding seeds)."""
    import itertools

    dev = _fp4_devices[0]
    torch.manual_seed(8)
    qw = Q.quantize_weight((torch.randn(1536, 6144) * 0.02).to(dev), "nvfp4")
    g = torch.randn(300, 1536, device=dev, dtype=torch.bfloat16)
    outs = []
    for route in ("unfused", "fused", "kept", "kept"):
        monkeypatch.setattr(Q, "_SR_CALLS", itertools.count(1))
        if route == "unfused":
            monkeypatch.setattr(Q, "USE_TRITON_NVFP4_WT", False)
        else:
            monkeypatch.setattr(Q, "USE_TRITON_NVFP4_WT", True)
        outs.append(Q.nvfp4_backward_fp4(g, qw, keep_wt=route == "kept"))
    assert all(torch.equal(o, outs[0]) for o in outs[1:])
