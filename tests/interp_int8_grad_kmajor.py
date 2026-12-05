"""The fused int8 backward GEMM (quant._i8_grad_mm_kernel) in both weight layouts, and the one-byte transpose that makes
the k-major copy, run on the CPU by triton's interpreter. Not a test file itself: tests/test_int8_grad_kmajor.py runs it
in a subprocess with TRITON_INTERPRET=1 (read when the kernels are decorated, so before quant is imported).

Exit 0: every result bit-identical to the exact int32 product (int64 on the CPU) and the trainer's eager rescale.
Exit 3: the interpreter cannot run here (no triton, or a build without it): the test skips. Anything else fails it."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402


def skip(why: str) -> None:
    print(f"SKIP: {why}")
    sys.exit(3)


if os.environ.get("TRITON_INTERPRET") != "1":
    skip("TRITON_INTERPRET is not 1")
try:
    from rulztrainer import quant as Q
except Exception as e:  # noqa: BLE001
    skip(f"quant did not import ({type(e).__name__}: {e})")
if not Q.HAS_TRITON:
    skip("triton did not import")
try:  # the interpreter itself: a tiny transpose
    probe = torch.arange(6, dtype=torch.int8).reshape(2, 3)
    assert torch.equal(Q._transpose_i8_triton(probe), probe.t().contiguous())
except Exception as e:  # noqa: BLE001
    skip(f"the triton interpreter does not run here ({type(e).__name__}: {e})")

# The autotuner times each config through the GPU driver; on the CPU every config is run once and the first is kept.
Q._i8_grad_mm_kernel.do_bench = lambda call, quantiles: (call(), [1.0, 1.0, 1.0])[1]

DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def operands(m, n, k, seed):
    gen = torch.Generator().manual_seed(seed)
    g_i8, g_scale = Q._quantize_act_int8_eager(torch.randn(m, n, generator=gen))
    q = torch.randint(-128, 128, (n, k), dtype=torch.int8, generator=gen)  # -128 included: the full int8 range
    return g_i8, g_scale, q


def reference(g_i8, g_scale, q, dtype):
    y = (g_i8.long() @ q.long()).to(torch.int32)  # exact: |sum| <= 127 * 128 * N
    out = Q._rescale_eager(y, g_scale, None, torch.float32)  # the kernel's fp32 product, before its cast
    if dtype == torch.bfloat16:  # the interpreter casts fp32 to bf16 by truncation (a GPU rounds to nearest even,
        return (out.view(torch.int32) & ~0xFFFF).view(torch.float32).to(torch.bfloat16)  # as tests/test_quant checks)
    return out.to(dtype)


checked = 0

# 1. every autotune config, launched directly, in both layouts (the copy is made by the triton transpose)
raw = Q._i8_grad_mm_kernel.fn
m, n, k = 37, 200, 150  # none a multiple of any tile
g_i8, g_scale, q = operands(m, n, k, 1)
gs = g_scale.reshape(-1).contiguous()
q_t = Q._transpose_i8_triton(q)
assert torch.equal(q_t, q.t().contiguous())
for cfg in Q._i8_grad_mm_kernel.configs:
    meta = dict(cfg.kwargs)
    grid = (-(-m // meta["BM"]) * -(-k // meta["BK"]),)
    for qq, sqn, sqk in ((q, q.stride(0), 1), (q_t, 1, q_t.stride(0))):
        out = torch.full((m, k), float("nan"), dtype=torch.bfloat16)
        raw[grid](g_i8, qq, gs, out, m, n, k, 64, g_i8.stride(0), sqn, sqk, out.stride(0),
                  NO_PREFETCH=Q.INT8_GRAD_NO_PREFETCH, **meta,
                  num_warps=cfg.num_warps, num_stages=cfg.num_stages)
        assert torch.equal(out, reference(g_i8, g_scale, q, torch.bfloat16)), (meta, sqn, sqk)
        checked += 1

# 2. the wrapper, both layouts and auto, odd shapes: M <= 16, M just under / at / over the threshold, N and K off-tile.
# Every config was checked above; from here the autotuner gets one small one, which keeps the interpreter quick.
Q._i8_grad_mm_kernel.configs = [c for c in Q._i8_grad_mm_kernel.configs
                                if (c.kwargs["BM"], c.kwargs["BK"], c.kwargs["BN"]) == (64, 128, 64)][:1]
assert Q._i8_grad_mm_kernel.configs
SHAPES = [(1, 64, 128), (16, 72, 40), (17, 72, 40), (1001, 100, 776),
          (Q.INT8_GRAD_KMAJOR_MIN_M - 1, 48, 40), (Q.INT8_GRAD_KMAJOR_MIN_M, 48, 40),
          (Q.INT8_GRAD_KMAJOR_MIN_M + 1, 48, 40)]
for i, (m, n, k) in enumerate(SHAPES):
    g_i8, g_scale, q = operands(m, n, k, 10 + i)
    for dtype in DTYPES:
        ref = reference(g_i8, g_scale, q, dtype)
        for k_major in (False, True, None):
            out = Q._int8_grad_mm_triton(g_i8, g_scale, q, dtype, k_major=k_major)
            assert out.dtype == dtype and out.shape == (m, k), (m, n, k, dtype, k_major)
            assert torch.equal(out, ref), (m, n, k, dtype, k_major)
            checked += 1
assert Q.USE_INT8_GRAD_KMAJOR, "a k-major launch failed and switched itself off"

# 3. the extremes: every product at its largest magnitude, the sums far from zero
m, n, k = 19, 130, 33
g_i8 = torch.full((m, n), 127, dtype=torch.int8)
g_i8[1::2] = -127
q = torch.full((n, k), -128, dtype=torch.int8)
g_scale = torch.full((m, 1), 1e-3)
for k_major in (False, True):
    assert torch.equal(Q._int8_grad_mm_triton(g_i8, g_scale, q, torch.float32, k_major=k_major),
                       reference(g_i8, g_scale, q, torch.float32)), k_major
    checked += 1

# 4. a weight view that is not contiguous along K (made contiguous first), and no rows at all
base = torch.randint(-128, 128, (80, 90), dtype=torch.int8)
q_view = base.t()[:, :70]  # [90, 70], strides (1, 90)
assert q_view.shape == (90, 70) and q_view.stride(1) != 1
g_i8, g_scale, _ = operands(21, 90, 70, 3)
for k_major in (False, True):
    assert torch.equal(Q._int8_grad_mm_triton(g_i8, g_scale, q_view, torch.bfloat16, k_major=k_major),
                       reference(g_i8, g_scale, q_view.contiguous(), torch.bfloat16)), k_major
    assert Q._int8_grad_mm_triton(g_i8[:0], g_scale[:0], q_view, torch.bfloat16, k_major=k_major).shape == (0, 70)
    checked += 1

# 5. the transpose on its own: odd shapes, a strided source, other tiles
src = torch.randint(-128, 128, (300, 500), dtype=torch.int8)
for r, c in ((1, 1), (63, 129), (200, 300), (1000, 37)):
    s = src[:r, :c]  # row stride 500, not the width
    for rows, cols, warps in ((Q._T8_ROWS, Q._T8_COLS, 4), (32, 64, 4), (128, 128, 8)):
        assert torch.equal(Q._transpose_i8_triton(s, rows, cols, warps), s.t().contiguous()), (r, c, rows, cols)
        checked += 1
u8 = src.view(torch.uint8)[:77, :91]
assert torch.equal(Q._transpose_i8_triton(u8), u8.t().contiguous())
assert Q._transpose_i8_triton(src[:0]).shape == (500, 0)

print(f"OK: {checked} results bit-identical")
