"""The floor under a row's largest value in the int8 quantizer (quant.quantize_act_int8). The int8 backward sends the
gradients through it, and those are far smaller than activations: with the floor at 1e-12 a token whose largest folded
gradient was under it lost int8 levels, and under 4e-15 all of it. Eager on the CPU, and the triton kernel itself through
triton's interpreter in a child process (this file run as a script with TRITON_INTERPRET=1)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import quant as Q  # noqa: E402

DECADES = [10.0 ** -e for e in (0, 3, 6, 9, 11, 12, 13, 14, 15, 16, 18, 20, 24, 28)]


def _rows(k, amaxes, seed=0):
    """One random row per entry of `amaxes`, its largest value about that; a last row of zeros."""
    x = torch.randn(len(amaxes) + 1, k, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    x = x / x.abs().amax(1, keepdim=True) * torch.tensor([*amaxes, 0.0], dtype=torch.float64)[:, None]
    return x.float()


def _reference(x):
    """(int8, fp32 scale) as the quantizer computes them, for rows of any size."""
    amax = x.float().abs().amax(1, keepdim=True)
    v = x.double() * (127.0 / amax.clamp_min(1e-30)).double()
    return torch.round(v).to(torch.int8), amax / 127.0


def _backward_errors(fmt, dtype=torch.float32):
    """{largest folded gradient of a token: the relative error of its input gradient against the exact backward},
    and the token whose gradient is zero."""
    gen = torch.Generator().manual_seed(3)
    qw = Q.quantize_weight(torch.randn(256, 512, generator=gen) * 0.02, fmt)
    scale = qw.scale.reshape(-1).float()
    g = (_rows(256, DECADES, seed=4) / scale).to(dtype)  # (w8a8_backward_x folds the weight's scale back in)
    got = Q.w8a8_backward_x(g, qw, "int8").double()
    w = qw.qdata.double() * scale.double()[:, None]
    want = g.double() @ w
    if fmt == "int8_convrot":
        want = Q.rotate_act(want, qw.group)
    errors = (got - want).norm(dim=1)[:-1] / want.norm(dim=1)[:-1]
    return dict(zip(DECADES, errors.tolist())), float(got[-1].abs().max())


@pytest.mark.parametrize("fmt", ["int8", "int8_convrot"])
def test_the_int8_backward_keeps_its_precision_for_very_small_gradients(fmt):
    errors, zero_row = _backward_errors(fmt)
    assert all(e < 0.02 for e in errors.values()), errors
    assert max(errors.values()) < 1.6 * min(errors.values())  # a token's size does not change its precision
    assert zero_row == 0.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_activations_of_an_ordinary_size_quantize_bit_for_bit_as_before(dtype):
    x = _rows(512, [30.0, 1.0, 0.1, 1e-3, 1e-6, 1e-9, 1e-11, 1.1e-12]).to(dtype)
    amax = torch.linalg.vector_norm(x, ord=float("inf"), dim=1, keepdim=True, dtype=torch.float32).clamp_(min=1e-12)
    before = torch.addcmul(torch.tensor(1.5 * 2 ** 23), x, 127.0 / amax).view(torch.int32).to(torch.int8)
    q, scale = Q._quantize_act_int8_eager(x)
    assert torch.equal(q, before) and torch.equal(scale[:-1], (amax / 127.0)[:-1])
    assert int(q[-1].abs().max()) == 0 and bool(torch.isfinite(scale).all()) and float(scale[-1]) > 0  # the row of zeros


def test_the_smallest_rows_quantize_to_finite_numbers():
    x = _rows(64, [1e-29, 1.1e-30, 1e-31, 1e-36, 1e-40, 1.4e-45])  # down to fp32's smallest number
    q, scale = Q._quantize_act_int8_eager(x)
    assert bool(torch.isfinite(scale).all()) and int(q.abs().max()) == 127
    assert (q[:2].abs().amax(1) == 127).all() and int(q[-2:].abs().max()) == 0


# ---------------------------------------------------------------- the triton kernel itself (CPU interpreter)

if Q.HAS_TRITON:  # the child process's stand-ins for libdevice, which the interpreter does not have
    import triton
    import triton.language as tl

    @triton.jit
    def _interp_div_rn(a, b):
        return tl.math.div_rn(a, b)

    @triton.jit
    def _interp_float2int_rn(x):  # exact round-half-even for |x| < 2^22 in fp32 arithmetic
        return ((x + 12582912.0) - 12582912.0).to(tl.int32)


def _interp_checks() -> dict:
    import types

    assert Q._TRITON_INTERPRET
    Q._libdevice = types.SimpleNamespace(div_rn=_interp_div_rn, float2int_rn=_interp_float2int_rn)
    out = {"lsb": 0, "scale": True, "zero": 0, "passes": []}
    for k, tile in ((300, 8192), (300, 64)):  # the row in one tile, and the two-pass loop of the long rows
        Q._QUANT_MAX_TILE = tile
        for dtype in (torch.float32, torch.bfloat16):
            x = _rows(k, DECADES).to(dtype)
            q, scale = Q._quantize_act_int8_triton(x)
            want_q, want_scale = _reference(x)
            eager_q, eager_scale = Q._quantize_act_int8_eager(x)
            out["lsb"] = max(out["lsb"], int((q.int() - want_q.int()).abs().max()),
                             int((q.int() - eager_q.int()).abs().max()))
            # (the kernel multiplies by 1 / 127, which is what torch does on a GPU; on the CPU it divides)
            out["scale"] &= (torch.allclose(scale, eager_scale, rtol=2e-7, atol=0)
                             and torch.allclose(scale[:-1], want_scale[:-1], rtol=2e-7, atol=0))
            out["zero"] = max(out["zero"], int(q[-1].abs().max()))
        out["passes"].append(k <= tile)
    Q.quantize_act_int8 = Q._quantize_act_int8_triton
    out["backward"] = {fmt: list(_backward_errors(fmt)[0].values()) for fmt in ("int8", "int8_convrot")}
    return out


@pytest.mark.skipif(not Q.HAS_TRITON, reason="needs triton (its interpreter runs the kernels on the CPU)")
def test_the_triton_kernel_in_the_interpreter():
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    proc = subprocess.run([sys.executable, __file__], capture_output=True, text=True, env=env, timeout=900,
                          cwd=str(Path(__file__).resolve().parents[1]))
    assert proc.returncode == 0, proc.stderr[-4000:]
    seen = json.loads(proc.stdout.strip().splitlines()[-1])
    assert seen["passes"] == [True, False]
    assert seen["lsb"] <= 1 and seen["scale"] is True and seen["zero"] == 0, seen  # (1: an exact .5 tie, as on a GPU)
    assert all(e < 0.02 for errors in seen["backward"].values() for e in errors), seen["backward"]


if __name__ == "__main__":  # the interpreter test's child process
    print(json.dumps(_interp_checks()))
