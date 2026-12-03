"""M0.2 (CPU part): versions and clean imports of the training toolchain on this Windows venv. Uses no GPU.

Rerun: CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python spikes/seam/toolchain.py   (from apps/rulz-llm-trainer)
Prints JSON; spikes/seam/toolchain.json keeps the last run.
"""
from __future__ import annotations

import importlib
import importlib.metadata as md
import json
import os
import pathlib
import platform
import sys
import traceback

HERE = pathlib.Path(__file__).resolve().parent

DISTS = ["torch", "transformers", "peft", "accelerate", "safetensors", "triton-windows", "triton",
         "flash-linear-attention", "fla-core", "liger_kernel", "kernels", "huggingface_hub", "tokenizers", "gguf",
         "einops", "numpy"]
IMPORTS = ["torch", "transformers", "peft", "accelerate", "safetensors", "triton", "fla", "fla.ops.gated_delta_rule",
           "liger_kernel", "liger_kernel.transformers", "kernels", "gguf"]


def _version(dist: str):
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


def _try_import(name: str) -> dict:
    try:
        mod = importlib.import_module(name)
        return {"ok": True, "version": getattr(mod, "__version__", None)}
    except Exception as e:  # report every failure, never stop
        return {"ok": False, "error": f"{type(e).__name__}: {e}",
                "where": traceback.format_exc().strip().splitlines()[-3:]}


def main() -> dict:
    out: dict = {"python": sys.version.split()[0], "platform": platform.platform(),
                 "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                 "USE_HUB_KERNELS": os.environ.get("USE_HUB_KERNELS")}
    out["dists"] = {d: _version(d) for d in DISTS}
    out["imports"] = {n: _try_import(n) for n in IMPORTS}
    import torch

    out["torch_cuda_build"] = torch.version.cuda
    out["cuda_is_available"] = torch.cuda.is_available()  # False here: the GPUs are hidden on purpose
    # get_arch_list() returns [] when no device is visible; the compiled arch flags are read without a device.
    out["get_arch_list"] = torch.cuda.get_arch_list()
    flags = torch._C._cuda_getArchFlags() if hasattr(torch._C, "_cuda_getArchFlags") else None
    out["compiled_arch_flags"] = flags.split() if flags else flags
    archs = set(out["compiled_arch_flags"] or [])
    out["has_sm_89"] = "sm_89" in archs
    out["has_sm_120"] = "sm_120" in archs or "sm_120a" in archs
    # liger-kernel declares `triton` as a requirement; triton-windows installs the same `triton` import package under
    # another distribution name, so pip check reports it missing although `import triton` works.
    try:
        reqs = md.requires("liger_kernel") or []
    except md.PackageNotFoundError:
        reqs = []
    out["liger_kernel_requires"] = reqs
    try:
        import triton

        out["triton_import_path"] = str(pathlib.Path(triton.__file__).parent)
        out["triton_dist_files_owner"] = [d.metadata["Name"] for d in md.distributions()
                                          if any(str(f).startswith("triton/") for f in (d.files or []))]
    except Exception as e:
        out["triton_import_path"] = f"failed: {e}"
    try:
        import transformers.utils.import_utils as iu

        out["transformers_sees"] = {"kernels_available": iu.is_kernels_available(),
                                    "flash_linear_attention_available": getattr(iu, "is_flash_linear_attention_available",
                                                                                lambda: None)()}
    except Exception as e:
        out["transformers_sees"] = f"failed: {e}"
    return out


if __name__ == "__main__":
    res = main()
    text = json.dumps(res, indent=2)
    print(text)
    (HERE / "toolchain.json").write_text(text + "\n", encoding="utf-8")
