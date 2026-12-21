"""mqo_run: runs the bundled Quantize engine on Windows, exactly like ``python -m mqo <args>``.

    python mqo_run.py <exactly the args of python -m mqo>

The engine (engine/mqo, hash-pinned, never edited) was written for Linux. This wrapper adapts it from the outside:

1. Memory guard. mqo.ramguard polls /proc and does nothing where /proc is missing. The wrapper replaces its three
   readers (proc_available, read_total, sample) with Windows ones, so the engine's own guard starts, prints its
   "RAM guard: stop at ..." line and ends the run with exit 86. If one of those names is gone (a future engine sync
   changed the guard) the wrapper refuses to run: "mqo_run: engine ramguard changed, refusing to run", exit 88.
   * Total RAM: psutil's total physical memory.
   * Process usage: psutil memory_info().private (the process's commit charge, PrivateUsage). Measured on this PC
     (psutil 7.2.2, process holding 2 GB of touched private memory plus a 2 GB file mapped with mmap and read):
         memory_info().private     8.6 us per call (1000 calls: 8.6 ms)   reports 2.02 GB   -> mapped file left out
         memory_full_info().uss    193 ms per call (1000 calls: 193 s)    reports 2.03 GB   -> also leaves it out
         memory_info().rss         5.6 us per call                        reports 4.02 GB   -> counts the mapped file
     uss is correct too but about 22,000 times slower (it walks the working set), which would stall the polling
     thread on a multi-GB process. private is cheap and excludes mapped files (memory-mapped safetensors pages can be
     dropped by Windows), the same promise as the Linux guard's RssAnon, so private it is.
   * Available: min(physical memory available, commit limit - commit charge). Windows refuses allocations when the
     commit limit is reached even while RAM is free, so both are watched. The commit numbers come from
     GetPerformanceInfo (ctypes); if that call fails the sample raises, and the guard's own fail-closed counting
     (8 failed polls in a row, or at once for the first check) applies.
2. GPU check. With RULZ_EXPECT_GPU set and a GPU device, right after comfy_env.setup returns (before any model is
   loaded) torch's name for cuda:0 must equal RULZ_EXPECT_GPU; otherwise "mqo_run: wrong GPU: expected <x>, got <y>"
   and exit 87. A CPU run is not checked.
3. ComfyUI user folder. With RULZ_MQO_USER_DIR set, comfy_env.setup gets ``--user-directory <dir>`` as an extra
   argument (the folder is created), so ComfyUI and custom nodes never write into the install's own user folder.
4. Ctrl+C: the console handler that winhost.py leaves "ignore Ctrl+C" is switched back on, so ctrlc.py's Ctrl+C
   reaches Python as KeyboardInterrupt (the engine exits 130). stdout and stderr are unbuffered UTF-8.

Exit codes of its own: 86 (from the engine's guard), 87 wrong GPU, 88 engine changed / psutil missing.
Limit: the guard is a polled soft cap (a thread, every 0.25 s). A native call that holds the GIL, or a machine that
is already thrashing, can delay it. Standard library plus psutil.
"""
from __future__ import annotations

import ctypes
import os
import runpy
import sys
from pathlib import Path

EXIT_WRONG_GPU = 87
EXIT_ENGINE_CHANGED = 88
ENGINE_DIR = Path(__file__).resolve().parent.parent  # <app>/engine
RAMGUARD_NAMES = ("proc_available", "read_total", "sample")


# --- Windows memory numbers ----------------------------------------------------------------------------------
class _PerformanceInformation(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("CommitTotal", ctypes.c_size_t),
        ("CommitLimit", ctypes.c_size_t),
        ("CommitPeak", ctypes.c_size_t),
        ("PhysicalTotal", ctypes.c_size_t),
        ("PhysicalAvailable", ctypes.c_size_t),
        ("SystemCache", ctypes.c_size_t),
        ("KernelTotal", ctypes.c_size_t),
        ("KernelPaged", ctypes.c_size_t),
        ("KernelNonpaged", ctypes.c_size_t),
        ("PageSize", ctypes.c_size_t),
        ("HandleCount", ctypes.c_uint32),
        ("ProcessCount", ctypes.c_uint32),
        ("ThreadCount", ctypes.c_uint32),
    ]


def commit_headroom() -> int:
    """Bytes that can still be committed system-wide: commit limit minus commit charge (GetPerformanceInfo).

    Raises OSError when Windows does not answer (the guard counts that as a failed poll).
    """
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    fn = psapi.GetPerformanceInfo
    fn.argtypes = [ctypes.POINTER(_PerformanceInformation), ctypes.c_uint32]
    fn.restype = ctypes.c_int
    info = _PerformanceInformation()
    info.cb = ctypes.sizeof(info)
    if not fn(ctypes.byref(info), info.cb):
        raise OSError(f"GetPerformanceInfo failed (error {ctypes.get_last_error()})")
    if info.PageSize <= 0 or info.CommitLimit <= 0:
        raise OSError("GetPerformanceInfo returned no commit limit")
    return max(0, (info.CommitLimit - info.CommitTotal) * info.PageSize)


def process_usage() -> int:
    """Private (committed) bytes of this process; memory-mapped files are not counted (see the top of the file)."""
    import psutil

    return int(psutil.Process().memory_info().private)


def sample() -> tuple[int, int]:
    """``(process usage, available)`` in bytes now; raises when either cannot be read."""
    import psutil

    used = process_usage()
    available = min(int(psutil.virtual_memory().available), commit_headroom())
    return used, available


def read_total() -> tuple[int, bool]:
    """``(total physical memory, False)``: there is no cgroup cap on Windows."""
    import psutil

    return int(psutil.virtual_memory().total), False


def proc_available() -> bool:
    return True


# --- patches -------------------------------------------------------------------------------------------------
def _refuse(message: str) -> None:
    print(f"mqo_run: {message}", file=sys.stderr, flush=True)
    sys.exit(EXIT_ENGINE_CHANGED)


def install_ramguard() -> None:
    """Point mqo.ramguard at the Windows readers; refuse to run when the engine's guard looks different."""
    try:
        import psutil  # noqa: F401
    except ImportError:
        _refuse("psutil is missing, refusing to run")
    try:
        from mqo import ramguard
    except ImportError:
        _refuse("engine ramguard changed, refusing to run")
    if not all(callable(getattr(ramguard, name, None)) for name in RAMGUARD_NAMES):
        _refuse("engine ramguard changed, refusing to run")
    ramguard.proc_available = proc_available
    ramguard.read_total = read_total
    ramguard.sample = sample


def is_cpu(device) -> bool:
    return device is None or str(device).strip().lower() in ("cpu", "")


def check_gpu(expected: str) -> None:
    """Exit 87 unless torch's name for cuda:0 equals ``expected`` (after CUDA_VISIBLE_DEVICES was applied)."""
    expected = expected.strip()
    got = "no CUDA device"
    try:
        import torch

        if torch.cuda.is_available():
            got = str(torch.cuda.get_device_name(0)).strip()
    except Exception as exc:  # torch missing or broken: nothing to compare, so the run must not go on
        got = f"no CUDA device ({type(exc).__name__}: {exc})"
    if got != expected:
        print(f"mqo_run: wrong GPU: expected {expected}, got {got}", file=sys.stderr, flush=True)
        try:
            sys.stdout.flush()
        finally:
            os._exit(EXIT_WRONG_GPU)


def install_comfy_env(expect_gpu: str | None, user_dir: str | None) -> None:
    """Wrap mqo.comfy_env.setup: add ``--user-directory`` and check the GPU right after the original setup."""
    if not expect_gpu and not user_dir:
        return
    try:
        from mqo import comfy_env
    except ImportError:
        _refuse("engine comfy_env changed, refusing to run")
    original = getattr(comfy_env, "setup", None)
    if not callable(original):
        _refuse("engine comfy_env changed, refusing to run")
    if user_dir:
        user_dir = os.path.abspath(user_dir)

    def setup(*args, **kwargs):
        if user_dir:
            os.makedirs(user_dir, exist_ok=True)
            extra = list(kwargs.get("extra_args") or ())
            if "--user-directory" not in extra:
                extra += ["--user-directory", user_dir]
            kwargs["extra_args"] = extra
        result = original(*args, **kwargs)
        device = kwargs["device"] if "device" in kwargs else (args[1] if len(args) > 1 else "cpu")
        if expect_gpu and not is_cpu(device):
            check_gpu(expect_gpu)
        return result

    setup.__wrapped__ = original
    comfy_env.setup = setup


# --- process setup -------------------------------------------------------------------------------------------
def enable_ctrl_c() -> None:
    """winhost.py ignores Ctrl+C in itself; undo that here so ctrlc.py's Ctrl+C reaches this process."""
    if sys.platform != "win32":
        return
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.SetConsoleCtrlHandler.argtypes = [ctypes.c_void_p, ctypes.c_int]
        k32.SetConsoleCtrlHandler.restype = ctypes.c_int
        k32.SetConsoleCtrlHandler(None, False)
    except (OSError, AttributeError):
        pass


def unbuffered_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", write_through=True)
        except (AttributeError, ValueError, OSError):
            pass


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    enable_ctrl_c()
    unbuffered_utf8()
    engine = str(ENGINE_DIR)
    if engine not in sys.path:
        sys.path.insert(0, engine)
    install_ramguard()
    install_comfy_env(os.environ.get("RULZ_EXPECT_GPU"), os.environ.get("RULZ_MQO_USER_DIR"))
    sys.argv = ["mqo", *args]
    runpy.run_module("mqo", run_name="__main__", alter_sys=True)  # mqo/__main__.py ends with sys.exit(code)
    return 0


if __name__ == "__main__":
    sys.exit(main())
