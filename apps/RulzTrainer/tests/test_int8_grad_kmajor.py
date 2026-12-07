"""The int8 backward GEMM's k-major weight copy (RULZ_INT8_GRAD_KMAJOR): when it is made, that both layouts give the
same bytes (on the CPU, through triton's interpreter), and that a failure falls back without stopping the run."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import quant as Q  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
needs_triton = pytest.mark.skipif(not Q.HAS_TRITON, reason="the fused int8 backward kernel needs triton")


@pytest.fixture
def kmajor(monkeypatch):
    monkeypatch.setattr(Q, "USE_INT8_GRAD_KMAJOR", True)
    monkeypatch.setattr(Q, "INT8_GRAD_KMAJOR", "auto")
    return monkeypatch


@pytest.mark.parametrize("cap,expected", [((8, 6), True), ((8, 9), True), ((8, 0), True), ((9, 0), False),
                                          ((10, 0), False), ((12, 0), False), ((7, 5), False), (None, False)])
def test_auto_copies_on_compute_capability_8_only(kmajor, cap, expected):
    kmajor.setattr(Q, "_cuda_capability", lambda device: cap)
    assert Q.int8_grad_k_major(4096, "cuda:0") is expected


def test_auto_needs_enough_rows(kmajor):
    kmajor.setattr(Q, "_cuda_capability", lambda device: (8, 9))
    assert not Q.int8_grad_k_major(Q.INT8_GRAD_KMAJOR_MIN_M - 1, "cuda:0")
    assert Q.int8_grad_k_major(Q.INT8_GRAD_KMAJOR_MIN_M, "cuda:0")
    assert Q.INT8_GRAD_KMAJOR_MIN_M == 1536


def test_env_value_forces_either_way_and_a_failure_wins(kmajor):
    kmajor.setattr(Q, "_cuda_capability", lambda device: (12, 0))
    kmajor.setattr(Q, "INT8_GRAD_KMAJOR", "1")
    assert Q.int8_grad_k_major(17, "cuda:0")
    kmajor.setattr(Q, "_cuda_capability", lambda device: (8, 9))
    kmajor.setattr(Q, "INT8_GRAD_KMAJOR", "0")
    assert not Q.int8_grad_k_major(1 << 20, "cuda:0")
    kmajor.setattr(Q, "INT8_GRAD_KMAJOR", "1")
    kmajor.setattr(Q, "USE_INT8_GRAD_KMAJOR", False)  # switched off by a failure: even 1 no longer copies
    assert not Q.int8_grad_k_major(1 << 20, "cuda:0")


def test_capability_is_none_off_cuda():
    assert Q._cuda_capability("cpu") is None
    assert Q._cuda_capability(torch.device("cpu")) is None


def _operands(m=5, n=64, k=96):
    g_i8, g_scale = Q._quantize_act_int8_eager(torch.randn(m, n))
    return g_i8, g_scale, torch.randint(-128, 128, (n, k), dtype=torch.int8)


@needs_triton
def test_a_failed_copy_falls_back_to_the_stored_layout(kmajor):
    g_i8, g_scale, q = _operands()
    launches = []

    def boom(src, *a, **k):
        raise RuntimeError("simulated transpose failure")

    kmajor.setattr(Q, "_transpose_i8_triton", boom)
    kmajor.setattr(Q, "_int8_grad_mm_launch", lambda g, gs, qq, out, m, n, k, sqn, sqk: launches.append(
        (qq is q, sqn, sqk)) or out)
    Q._int8_grad_mm_triton(g_i8, g_scale, q, torch.bfloat16, k_major=True)
    assert launches == [(True, q.stride(0), 1)]
    assert Q.USE_INT8_GRAD_KMAJOR is False  # only the copy is off: the fused kernel itself stays on


@needs_triton
def test_a_failed_k_major_launch_falls_back_in_the_same_call(kmajor):
    g_i8, g_scale, q = _operands()
    launches = []

    def launch(g, gs, qq, out, m, n, k, sqn, sqk):
        launches.append((tuple(qq.shape), sqn, sqk))
        if sqn == 1:
            raise RuntimeError("simulated compile failure of the k-major kernel")
        return out

    kmajor.setattr(Q, "_transpose_i8_triton", lambda src, *a, **k: src.t().contiguous())
    kmajor.setattr(Q, "_int8_grad_mm_launch", launch)
    Q._int8_grad_mm_triton(g_i8, g_scale, q, torch.bfloat16, k_major=True)
    assert launches == [((96, 64), 1, 64), ((64, 96), 96, 1)]
    assert Q.USE_INT8_GRAD_KMAJOR is False


@needs_triton
def test_a_lora_epilogue_goes_to_both_launches(kmajor):
    """fused_lora's epilogue arguments reach the k-major launch and, after it fails, the stored-order one."""
    g_i8, g_scale, q = _operands()
    xd, dn = torch.randn(5, 4), torch.randn(4, 96)
    launches = []

    def launch(g, gs, qq, out, m, n, k, sqn, sqk, **lora_kw):
        launches.append((sqn, sqk, lora_kw.get("xd_ptr") is xd, lora_kw.get("dn_ptr") is dn, lora_kw.get("R")))
        if sqn == 1:
            raise RuntimeError("simulated compile failure of the k-major kernel")
        return out

    kmajor.setattr(Q, "_transpose_i8_triton", lambda src, *a, **k: src.t().contiguous())
    kmajor.setattr(Q, "_int8_grad_mm_launch", launch)
    Q._int8_grad_mm_triton(g_i8, g_scale, q, torch.bfloat16, k_major=True, lora=(xd, dn))
    assert launches == [(1, 64, True, True, 4), (96, 1, True, True, 4)]
    assert Q.USE_INT8_GRAD_KMAJOR is False  # the stored order ran: the failure was the copy's


@needs_triton
def test_a_failure_in_both_orders_is_not_blamed_on_the_copy(kmajor):
    """When the stored-order launch fails too (a fused_lora epilogue that does not compile, say), the error goes to
    the caller's own fallback and the k-major copy stays on for the calls that work."""
    g_i8, g_scale, q = _operands()
    launches = []

    def launch(g, gs, qq, out, m, n, k, sqn, sqk, **lora_kw):
        launches.append(sqn)
        raise RuntimeError(f"simulated epilogue failure ({sqn})")

    kmajor.setattr(Q, "_transpose_i8_triton", lambda src, *a, **k: src.t().contiguous())
    kmajor.setattr(Q, "_int8_grad_mm_launch", launch)
    with pytest.raises(RuntimeError, match=r"epilogue failure \(96\)"):
        Q._int8_grad_mm_triton(g_i8, g_scale, q, torch.bfloat16, k_major=True,
                               lora=(torch.randn(5, 4), torch.randn(4, 96)))
    assert launches == [1, 96]
    assert Q.USE_INT8_GRAD_KMAJOR is True


@needs_triton
def test_out_of_memory_in_the_copy_passes_through(kmajor):
    g_i8, g_scale, q = _operands()

    def oom(src, *a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory (test)")

    kmajor.setattr(Q, "_transpose_i8_triton", oom)
    kmajor.setattr(Q, "_int8_grad_mm_launch", lambda *a: pytest.fail("no launch after an out-of-memory error"))
    with pytest.raises(torch.OutOfMemoryError):
        Q._int8_grad_mm_triton(g_i8, g_scale, q, torch.bfloat16, k_major=True)
    assert Q.USE_INT8_GRAD_KMAJOR  # an OOM is not a kernel problem: the trainer frees memory and retries the step


@needs_triton
def test_auto_reads_the_stored_weight_on_the_cpu(kmajor):
    g_i8, g_scale, q = _operands(m=4000)
    launches = []
    kmajor.setattr(Q, "_transpose_i8_triton", lambda *a, **k: pytest.fail("no copy off CUDA"))
    kmajor.setattr(Q, "_int8_grad_mm_launch", lambda g, gs, qq, out, m, n, k, sqn, sqk: launches.append(
        (sqn, sqk)) or out)
    Q._int8_grad_mm_triton(g_i8, g_scale, q, torch.bfloat16)
    assert launches == [(q.stride(0), 1)]


@pytest.mark.skipif(not Q.HAS_TRITON, reason="needs triton for its interpreter")
def test_both_layouts_bit_identical_in_the_triton_interpreter():
    """tests/interp_int8_grad_kmajor.py: every autotune config in both layouts, the wrapper on odd shapes (M <= 16,
    either side of the threshold, N and K off-tile) in bf16 / fp16 / fp32, the int8 extremes, a strided weight and the
    transpose itself, all against the exact int32 product. Exit 3 = the interpreter cannot run on this machine."""
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    res = subprocess.run([sys.executable, str(ROOT / "tests" / "interp_int8_grad_kmajor.py")], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=900)
    if res.returncode == 3:
        pytest.skip(res.stdout.strip() or "the triton interpreter is not available")
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert res.stdout.strip().startswith("OK:")
