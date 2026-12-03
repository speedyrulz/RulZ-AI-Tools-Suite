"""Shared helpers of the M0 GPU measurement scripts (layer_memory.py, quality.py, windows_check.py).

Nothing here touches a GPU at import time. `preselect_gpu(argv)` MUST run before `import torch` in a script's entry
module: it fixes the card order (PCI bus order, so "GPU 0" is the card nvidia-smi calls GPU 0) and, for `--gpu N`,
hides every other card, so the rest of the script always works on `cuda:0`. In `--dry-run` it hides all cards.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[2]  # apps/rulz-llm-trainer
HERE = Path(__file__).resolve().parent
CONFIG_DIR = HERE / "configs"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

GIB = 1 << 30


def preselect_gpu(argv: list[str] | None = None) -> None:
    """Set CUDA_DEVICE_ORDER / CUDA_VISIBLE_DEVICES from `--gpu N` and `--dry-run` in argv (default sys.argv).

    Must run before torch is imported. `--dry-run` always hides all GPUs ("-1"; an empty value would NOT hide them
    on Windows). Without `--gpu` the environment is left as it is, except that the card order is made PCI bus order.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    if "torch" in sys.modules and "--dry-run" not in argv:
        # torch is already imported (a test importing the script): the CUDA runtime may already have read these
        return
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if "--dry-run" in argv:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        return
    for i, a in enumerate(argv):
        if a == "--gpu" and i + 1 < len(argv):
            os.environ["CUDA_VISIBLE_DEVICES"] = argv[i + 1]
        elif a.startswith("--gpu="):
            os.environ["CUDA_VISIBLE_DEVICES"] = a.split("=", 1)[1]


def say(msg: str = "", **kw) -> None:
    """Progress line, flushed (the orchestrator tails these over ssh)."""
    print(time.strftime("%H:%M:%S"), msg, flush=True, **kw)


def versions() -> dict:
    import torch

    out = {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
           "torch_cuda": torch.version.cuda}
    for mod in ("transformers", "peft", "safetensors", "triton", "fla", "liger_kernel", "gguf", "numpy"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception as e:  # noqa: BLE001
            out[mod] = f"not importable ({type(e).__name__})"
    return out


def gpu_info(device) -> dict:
    """Name, UUID, capability, memory of the card behind `device` ({'cuda': False} on CPU)."""
    import torch

    if torch.device(device).type != "cuda":
        return {"cuda": False}
    p = torch.cuda.get_device_properties(device)
    free, total = torch.cuda.mem_get_info(device)
    return {"cuda": True, "name": p.name, "uuid": str(getattr(p, "uuid", "?")), "capability": f"sm_{p.major}{p.minor}",
            "total_gib": round(total / GIB, 3), "free_gib_at_start": round(free / GIB, 3),
            "arch_list": torch.cuda.get_arch_list(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "device_order": os.environ.get("CUDA_DEVICE_ORDER")}


def pick_device(dry_run: bool):
    """cuda:0 (the only visible card) or cpu in dry mode. Exits with a clear message when a real run has no GPU."""
    import torch

    if dry_run:
        if torch.cuda.is_available():
            raise SystemExit("--dry-run must run with CUDA_VISIBLE_DEVICES=-1 (a GPU is visible); refusing to start")
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device is visible; use --dry-run for a CPU-only trial of the code path")
    return torch.device("cuda:0")


def require_free_memory(device, need_gib: float) -> float:
    """Refuse to start when the card has less free memory than the script needs. Returns the free GiB."""
    import torch

    if torch.device(device).type != "cuda":
        return float("inf")
    free, total = torch.cuda.mem_get_info(device)
    free_gib = free / GIB
    if free_gib < need_gib:
        raise SystemExit(
            f"refusing to start: {torch.cuda.get_device_name(device)} has {free_gib:.2f} GiB free of "
            f"{total / GIB:.2f} GiB, the script needs {need_gib:.2f} GiB. Close what is using the card "
            f"(see nvidia-smi) or lower --cap-gib / pass --min-free-gib if you know better.")
    return free_gib


def set_memory_cap(device, cap_gib: float) -> float:
    """Cap this process's allocator at `cap_gib` GiB (a fraction of the card's total); returns the cap in bytes."""
    import torch

    if torch.device(device).type != "cuda":
        return 0.0
    total = torch.cuda.get_device_properties(device).total_memory
    frac = min(1.0, cap_gib * GIB / total)
    torch.cuda.set_per_process_memory_fraction(frac, device)
    return frac * total


def sync(device) -> None:
    import torch

    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def cleanup(device) -> None:
    import gc

    import torch

    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()


def write_json(path: str | os.PathLike, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, p)


def md_table(headers: list[str], rows: list[list]) -> str:
    def cell(v):
        if v is None:
            return "-"
        if isinstance(v, float):
            return f"{v:.3f}"
        return str(v)

    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def gib(n: float | int | None) -> float | None:
    return None if n is None else round(n / GIB, 4)
