"""The int8 backward kernel compiled without triton's prefetch pass (quant.install_prefetch_skip): the hook's install,
no-op and environment logic on fakes, and, where triton imports, on triton itself: the pass is really left out of
that kernel's sm_86 compile (no GPU needed: triton compiles for a named architecture), the NO_PREFETCH constexpr
changes the cache key, and the kernel still computes the same numbers (triton's CPU interpreter)."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import rulztrainer.quant as Q

ROOT = Path(__file__).resolve().parents[1]


def _run(code: str, **env) -> str:
    """Python `code` in a fresh process (the hook installs at import), stdout back."""
    full = {k: v for k, v in os.environ.items() if k not in ("RULZ_TRITON_PREFETCH", "TRITON_INTERPRET")}
    full.update(env)
    res = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=full, capture_output=True, text=True,
                         timeout=600)
    assert res.returncode == 0, res.stderr[-3000:]
    return res.stdout


def _real_triton_patchable() -> bool:
    if not Q.HAS_TRITON:
        return False
    try:
        Q._prefetch_patch()
    except Exception:  # noqa: BLE001  (triton-windows or another triton laid out otherwise)
        return False
    return True


needs_triton_internals = pytest.mark.skipif(not _real_triton_patchable(),
                                            reason="triton, or its prefetch pass internals, not available")


def test_triton_version_parsing():
    assert Q._triton_version("3.9.0") == (3, 9)
    assert Q._triton_version("3.9.0.post30") == (3, 9)  # triton-windows
    assert Q._triton_version("3.10.1+git1234") == (3, 10)
    assert Q._triton_version("3") == (3, 0)
    assert Q._triton_version("3.7.1") < Q.PREFETCH_SKIP_MIN_TRITON <= Q._triton_version("3.8.0")


# ---- the hook itself, on fake triton internals

class _FakeMod:
    def __init__(self, name):
        self.name = name

    def get_entry_func_name(self):
        return self.name


def _fake_triton():
    """(passes, backend class, list the fake make_ttgir appends (kernel, pass added) to)."""
    added = []
    passes = SimpleNamespace(ttgpuir=SimpleNamespace())
    passes.ttgpuir.add_prefetch = lambda pm: pm.append("prefetch")

    class Backend:
        @staticmethod
        def make_ttgir(mod, metadata, opt, capability, gate=None, fail=False):
            pm = []
            if fail:
                raise ZeroDivisionError("the compile failed")
            if gate is not None:  # a compile that stops half way, to overlap with another thread's
                gate[0].set()
                gate[1].wait(5)
            if capability // 10 == 8:
                passes.ttgpuir.add_prefetch(pm)
            added.append((mod.name, "prefetch" in pm))
            return mod

    return passes, Backend, added


def test_hook_leaves_the_pass_out_of_the_named_kernel_only():
    passes, Backend, added = _fake_triton()
    names = Q._patch_prefetch(passes, Backend)
    names.add("_i8_grad_mm_kernel")
    Backend.make_ttgir(_FakeMod("_i8_grad_mm_kernel"), {}, None, 86)
    Backend.make_ttgir(_FakeMod("_rescale_kernel"), {}, None, 86)
    Backend.make_ttgir(_FakeMod("_i8_grad_mm_kernel"), {}, None, 120)  # triton adds the pass on sm_8x only
    names.discard("_i8_grad_mm_kernel")  # remove_prefetch_skip: the pass is back from the next compile on
    Backend.make_ttgir(_FakeMod("_i8_grad_mm_kernel"), {}, None, 89)
    assert added == [("_i8_grad_mm_kernel", False), ("_rescale_kernel", True), ("_i8_grad_mm_kernel", False),
                     ("_i8_grad_mm_kernel", True)]


def test_hook_is_per_thread():
    """A kernel compiling in one thread while the int8 backward kernel compiles in another keeps its pass."""
    passes, Backend, added = _fake_triton()
    Q._patch_prefetch(passes, Backend).add("_i8_grad_mm_kernel")
    gate = (threading.Event(), threading.Event())
    t = threading.Thread(target=Backend.make_ttgir, args=(_FakeMod("_i8_grad_mm_kernel"), {}, None, 86, gate))
    t.start()
    assert gate[0].wait(5)  # the int8 kernel's compile is under way in the other thread
    Backend.make_ttgir(_FakeMod("_rescale_kernel"), {}, None, 86)
    gate[1].set()
    t.join(5)
    assert sorted(added) == [("_i8_grad_mm_kernel", False), ("_rescale_kernel", True)]


def test_hook_survives_a_failing_name_lookup_and_a_failing_compile():
    passes, Backend, added = _fake_triton()
    Q._patch_prefetch(passes, Backend).add("_i8_grad_mm_kernel")

    class NoName:
        name = "?"

        def get_entry_func_name(self):
            raise RuntimeError("no entry function")

    Backend.make_ttgir(NoName(), {}, None, 86)
    assert added == [("?", True)]  # no name: the pass stays
    with pytest.raises(ZeroDivisionError):
        Backend.make_ttgir(_FakeMod("_i8_grad_mm_kernel"), {}, None, 86, fail=True)
    Backend.make_ttgir(_FakeMod("_rescale_kernel"), {}, None, 86)
    assert added[-1] == ("_rescale_kernel", True)  # the failed compile left nothing behind for the next one


def _keep_module_state(monkeypatch):
    """install_prefetch_skip sets these two: put them back after the test."""
    monkeypatch.setattr(Q, "INT8_GRAD_NO_PREFETCH", Q.INT8_GRAD_NO_PREFETCH)
    monkeypatch.setattr(Q, "PREFETCH_SKIP_STATE", Q.PREFETCH_SKIP_STATE)


def test_install_never_raises_and_says_why(monkeypatch):
    _keep_module_state(monkeypatch)
    def broken():
        raise AttributeError("module 'ttgpuir' has no attribute 'add_prefetch'")

    monkeypatch.setattr(Q, "_prefetch_patch", broken)
    monkeypatch.setattr(Q, "HAS_TRITON", True)
    Q.INT8_GRAD_NO_PREFETCH = True
    state = Q.install_prefetch_skip()
    assert state.startswith("kept: triton's prefetch pass could not be patched") and "add_prefetch" in state
    assert Q.INT8_GRAD_NO_PREFETCH is False  # the constexpr follows what really happens
    monkeypatch.setattr(Q, "HAS_TRITON", False)
    assert Q.install_prefetch_skip() == "kept: triton unavailable" and Q.INT8_GRAD_NO_PREFETCH is False
    Q.remove_prefetch_skip()  # no triton: nothing to do, nothing raised


def test_install_patches_once_and_follows_the_env_and_the_version(monkeypatch):
    _keep_module_state(monkeypatch)
    passes, Backend, added = _fake_triton()
    calls = []
    real_patch = Q._patch_prefetch

    def patch(p, b):
        calls.append(1)
        return real_patch(p, b)

    def lookup():
        current = Backend.__dict__["make_ttgir"]
        return getattr(current.__func__, "_rulz_skip_prefetch", None), passes, Backend

    monkeypatch.setattr(Q, "HAS_TRITON", True)
    monkeypatch.setattr(Q, "triton", SimpleNamespace(__version__="3.9.0"), raising=False)
    monkeypatch.setattr(Q, "_prefetch_patch", lookup)
    monkeypatch.setattr(Q, "_patch_prefetch", patch)
    monkeypatch.setattr(Q, "KEEP_TRITON_PREFETCH", False)
    assert Q.install_prefetch_skip() == "installed" and Q.INT8_GRAD_NO_PREFETCH is True
    assert Q.install_prefetch_skip() == "installed" and len(calls) == 1  # once: a second install reuses the patch
    Backend.make_ttgir(_FakeMod("_i8_grad_mm_kernel"), {}, None, 86)
    monkeypatch.setattr(Q, "KEEP_TRITON_PREFETCH", True)  # RULZ_TRITON_PREFETCH=1 at a later import
    assert Q.install_prefetch_skip() == "kept: RULZ_TRITON_PREFETCH=1" and Q.INT8_GRAD_NO_PREFETCH is False
    Backend.make_ttgir(_FakeMod("_i8_grad_mm_kernel"), {}, None, 86)
    monkeypatch.setattr(Q, "KEEP_TRITON_PREFETCH", False)
    monkeypatch.setattr(Q, "triton", SimpleNamespace(__version__="3.7.1"), raising=False)
    assert Q.install_prefetch_skip() == "kept: triton 3.7.1 is older than 3.8"
    assert Q.install_prefetch_skip(force=True) == "installed"  # the check script compiles both ways on any triton
    Backend.make_ttgir(_FakeMod("_i8_grad_mm_kernel"), {}, None, 86)
    Q.remove_prefetch_skip()
    assert Q.INT8_GRAD_NO_PREFETCH is False
    Backend.make_ttgir(_FakeMod("_i8_grad_mm_kernel"), {}, None, 86)
    assert [a for _, a in added] == [False, True, False, True] and len(calls) == 1


# ---- on triton itself (CPU: nothing runs on a GPU)

@needs_triton_internals
def test_import_installs_unless_the_env_keeps_the_pass():
    code = ("import rulztrainer.quant as Q, importlib\n"
            "from triton.backends.nvidia.compiler import CUDABackend\n"
            "def patched(): return getattr(CUDABackend.__dict__['make_ttgir'].__func__, '_rulz_skip_prefetch', None)\n"
            "print(Q.PREFETCH_SKIP_STATE, Q.INT8_GRAD_NO_PREFETCH, sorted(patched() or []))\n"
            "first = CUDABackend.__dict__['make_ttgir'].__func__\n"
            "importlib.reload(Q)\n"
            "print(CUDABackend.__dict__['make_ttgir'].__func__ is first, Q.INT8_GRAD_NO_PREFETCH)\n")
    out = _run(code).split("\n")
    if Q._triton_version(Q.triton.__version__) < Q.PREFETCH_SKIP_MIN_TRITON:
        assert out[0].startswith("kept: triton")
        return
    assert out[0] == "installed True ['_i8_grad_mm_kernel']"
    assert out[1] == "True True"  # a reload of the module does not wrap triton twice
    kept = _run(code, RULZ_TRITON_PREFETCH="1").split("\n")
    assert kept[0] == "kept: RULZ_TRITON_PREFETCH=1 False []"  # triton left untouched


@needs_triton_internals
def test_sm86_compile_leaves_the_prefetch_out_and_keys_differ(monkeypatch, tmp_path):
    """Ahead-of-time compile for an RTX 30 (sm_86) of one of the kernel's own configs: without the pass the TTGIR holds
    no loop-carried dot operands (the prefetch pass's register-held next sub-tiles), with it it does; the two compiles
    have different cache keys. scripts/check_triton_prefetch.py does all configs and reads ptxas' spill report."""
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import check_triton_prefetch as C
    finally:
        sys.path.pop(0)
    from triton.compiler import ASTSource

    _keep_module_state(monkeypatch)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))  # compiled here, not read from the user's triton cache
    cfg = next(c for c in Q._int8_grad_configs() if c.kwargs["BM"] == 128 and c.kwargs["BN"] == 32)
    try:
        with_pass, _ = C.compile_one(Q, 86, cfg, "*bf16", skip=False)
        without, _ = C.compile_one(Q, 86, cfg, "*bf16", skip=True)
    except Exception as e:  # noqa: BLE001  (no ptxas / no backend for sm_86 in this triton build)
        pytest.skip(f"triton cannot compile for sm_86 here: {type(e).__name__}: {str(e)[:200]}")
    finally:
        Q.install_prefetch_skip()
    if Q._triton_version(Q.triton.__version__) >= Q.PREFETCH_SKIP_MIN_TRITON:
        assert with_pass["carried_dot_operands"] > 0
    assert without["carried_dot_operands"] == 0
    assert without["spill_st"] <= with_pass["spill_st"] and without["regs"] <= with_pass["regs"]
    fn = Q._i8_grad_mm_kernel.fn
    sig = {name: "constexpr" if name in ("BM", "BK", "BN", "GROUP_M", "NO_PREFETCH") else "i32"
           for name in fn.arg_names}
    keys = {ASTSource(fn, sig, constexprs=dict(cfg.kwargs, NO_PREFETCH=v)).hash() for v in (False, True)}
    assert len(keys) == 2  # what triton's cache (on disk too) is keyed on: a kernel built one way is never reused


@needs_triton_internals
def test_kernel_results_unchanged_in_the_interpreter():
    """The kernel with NO_PREFETCH either way computes exactly the reference (triton's CPU interpreter; fp32 output,
    since the interpreter's own bf16 cast does not round as a GPU does)."""
    code = ("import torch, triton\n"
            "import rulztrainer.quant as Q\n"
            "torch.manual_seed(0)\n"
            "m, n, k = 40, 64, 48\n"
            "g = torch.randint(-127, 128, (m, n), dtype=torch.int8)\n"
            "q = torch.randint(-127, 128, (n, k), dtype=torch.int8)\n"
            "gs = torch.rand(m, dtype=torch.float32)\n"
            "ref = (g.int() @ q.int()).float() * gs[:, None]\n"
            "for nop in (True, False):\n"
            "    out = torch.empty(m, k, dtype=torch.float32)\n"
            "    grid = (triton.cdiv(m, 32) * triton.cdiv(k, 32),)\n"
            "    Q._i8_grad_mm_kernel.fn[grid](g, q, gs, out, m, n, k, triton.next_power_of_2(m), g.stride(0),\n"
            "        q.stride(0), 1, out.stride(0), NO_PREFETCH=nop, BM=32, BK=32, BN=32, GROUP_M=8)\n"
            "    print(torch.equal(out, ref))\n")
    assert _run(code, TRITON_INTERPRET="1").split() == ["True", "True"]
