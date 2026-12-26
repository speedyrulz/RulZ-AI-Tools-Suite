"""FastH3 (FastVideo's few-step MiniMax H3) told from MiniMax H3 by a file's header, and why it is not trained.

The FastH3 models with video sparse attention (8-Step V2, Trim, Omni, the VSA 4-step preview) are H3's own layout,
ComfyUI's and diffusers' alike, plus one Linear in every main block, attn.to_gate_compress [inner, hidden]: that
attention's gate (read from the headers of FastVideo/FastVideo-FastH3-Comfy and the shard indexes of
FastVideo-FastH3-8-Step-V2, -Omni-8-Step-V1 and -4-step-Preview-v1-VSA-DataFree, 26 December 2026). The dense 4-step
preview (-4-step-Preview-v1-Dense-DataFree) has exactly H3's tensor names: it is not told from H3 and not refused. No
model code is imported here: the settings page asks on every change."""
from __future__ import annotations

import functools
import json
from pathlib import Path

SPARSE_GATE = ".attn.to_gate_compress.weight"
REF_SUFFIX = "#ref2va"  # (h3.loading.REF_SUFFIX: a model_path's transformer_ref/ instead of transformer/)


def refusal(name: str) -> str:
    """Why a FastH3 model is not loaded, and what to do instead."""
    return (f"{name} is a FastH3 model (FastVideo's few-step MiniMax H3, such as FastH3 8-Step V2). Its blocks carry "
            "an extra layer (attn.to_gate_compress) for video sparse attention, which this trainer does not run. Train "
            "on MiniMax H3 itself (the FL2VA or Ref2VA files) and load the LoRA on FastH3 in ComfyUI: FastH3 8-Step V2 "
            "keeps H3's layer names and sizes. How well a LoRA carries over has not been measured")


@functools.lru_cache(maxsize=32)
def _has_gate(path: str, size: int, mtime_ns: int) -> bool:
    if path.endswith(".json"):  # a sharded folder's index
        return any(k.endswith(SPARSE_GATE) for k in json.loads(Path(path).read_text(encoding="utf-8"))["weight_map"])
    from safetensors import safe_open

    with safe_open(path, "pt") as f:
        return any(k.endswith(SPARSE_GATE) for k in f.keys())


def is_fasth3_file(path: str | Path) -> bool:
    """A cheap look at a safetensors header (or a shard index), kept per path, size and modification time."""
    try:
        st = Path(path).stat()
        return _has_gate(str(path), st.st_size, st.st_mtime_ns)
    except Exception:  # noqa: BLE001 (missing or unreadable: the loader's own errors say so)
        return False


def problem(path: str | Path, ref: bool = False) -> str | None:
    """Why a model file or a downloaded folder cannot be used when it is a FastH3 model (None: it is not one, or it is
    a repo id, a missing path or something unreadable). ref: the folder's transformer_ref/, as "#ref2va" asks for; it
    is also read when it is all there is (FastH3 Omni has no transformer/)."""
    path = str(path or "").strip()
    if path.lower().endswith(REF_SUFFIX):
        path, ref = path[: -len(REF_SUFFIX)], True
    if not path:
        return None
    p = Path(path).expanduser()
    if not p.is_dir():
        return refusal(p.name) if is_fasth3_file(p) else None
    tdir, ref_dir = p / "transformer", p / "transformer_ref"
    if (ref or not tdir.is_dir()) and ref_dir.is_dir():
        tdir = ref_dir
    for stem in ("diffusion_pytorch_model", "model"):  # diffusers' and MiniMaxAI's own shard names (h3.loading)
        if any(is_fasth3_file(tdir / f"{stem}.{ext}") for ext in ("safetensors.index.json", "safetensors")):
            return refusal(p.name)
    return None
