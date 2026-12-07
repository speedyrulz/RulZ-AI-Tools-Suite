"""Anima transformer single files (circlestone-labs/Anima split_files/diffusion_models/*.safetensors, ComfyUI's layout):
the prefix handling, header-only inspection, the LLM adapter's fingerprint, and the state readers.

The files hold every DiT weight under one prefix: `net.` in Anima Base (anima-base-v1.0), `model.diffusion_model.` in
Turbo (anima-turbo-v1.2) and the 2.9B preview (the same names with 12 more blocks, 40 in all). The names after the
prefix are the facade's own (anima/model.py), so no renaming happens. The tensors are bf16.

The text cache holds the LLM adapter's *output*, and Turbo's adapter weights differ from Base's, so a cache made with
one is not the other's: `adapter_fingerprint` hashes the adapter's stored bytes (the same for a file and its copy under
another prefix) for the cache path to carry.
"""
from __future__ import annotations

import hashlib
import json
import logging
import struct
from pathlib import Path

import torch

log = logging.getLogger("rulztrainer")

DIT_PREFIXES = ("net.", "model.diffusion_model.", "diffusion_model.")
ADAPTER = "llm_adapter."
IGNORED = ("pos_embedder.",)  # buffers some files carry (seq, dim_spatial_range, dim_temporal_range): constants
FINGERPRINT_CHARS = 12
_MAX_HEADER = 100 * 1024 * 1024  # safetensors' own limit


def strip_prefix(key: str) -> str:
    for p in DIT_PREFIXES:
        if key.startswith(p):
            return key[len(p):]
    return key


def _check_safetensors(path: Path) -> None:
    """A clear refusal for anything that is not a .safetensors file (a GGUF, a checkpoint pickle)."""
    with open(path, "rb") as f:
        head = f.read(8)
    if head[:4] == b"GGUF" or path.suffix.lower() == ".gguf":
        raise ValueError(f"{path.name} is a GGUF file; Anima training reads the bf16 .safetensors file "
                         "(anima-base-v1.0.safetensors)")
    n = struct.unpack("<Q", head)[0] if len(head) == 8 else -1
    if path.suffix.lower() != ".safetensors" or not 0 < n < _MAX_HEADER:
        raise ValueError(f"{path.name} is not a .safetensors file; Anima training reads the bf16 "
                         "anima-base-v1.0.safetensors")


def read_header(path: str | Path) -> dict[str, dict]:
    """The safetensors header of a file without reading the weights: {name: {"dtype", "shape", "data_offsets"}} (the
    offsets are relative to the end of the header; `__metadata__` is left out)."""
    header, _ = _read_header(Path(path))
    return header


def _read_header(path: Path) -> tuple[dict[str, dict], int]:
    _check_safetensors(path)
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n).decode("utf-8"))
    header.pop("__metadata__", None)
    return header, 8 + n


def header_keys(path: str | Path) -> list[str]:
    """The tensor names of a file, prefix stripped."""
    return [strip_prefix(k) for k in read_header(path)]


def block_count_of_file(path: str | Path) -> int:
    """The DiT's block count from a file's header: 28 for Anima Base and Turbo, 40 for the 2.9B preview."""
    from .model import block_count

    return block_count(read_header(path))


def looks_like_anima(keys) -> bool:
    """Do these tensor names (with or without the file prefix) look like an Anima DiT: the LLM adapter, the patch
    embedder and the AdaLN-modulated cross-attention blocks, which no other family has together."""
    names = [strip_prefix(k) for k in keys]
    return (any(k.startswith(ADAPTER) for k in names) and any(k.startswith("x_embedder.proj") for k in names)
            and any(k.startswith("blocks.0.adaln_modulation_cross_attn") for k in names))


def is_anima_file(path: str | Path) -> bool:
    try:
        return looks_like_anima(read_header(path))
    except (OSError, ValueError, struct.error):
        return False


def refuse_fp8(header: dict, name: str = "") -> None:
    """fp8 Anima files train badly (the model card's community reports): refuse them with the way out."""
    bad = sorted({v.get("dtype", "") for v in header.values() if str(v.get("dtype", "")).upper().startswith("F8")})
    if bad:
        raise ValueError(f"{name or 'this file'} stores fp8 weights ({', '.join(bad)}): fp8 Anima files train badly; "
                         "use the bf16 file (anima-base-v1.0.safetensors)")


# ---------------------------------------------------------------- the adapter's fingerprint

_FP_CACHE: dict[tuple, str] = {}


def adapter_fingerprint(path: str | Path) -> str:
    """SHA-256 over the stored bytes of every `llm_adapter.*` tensor, in sorted stripped-name order, each preceded by its
    name, dtype and shape (read from the file through the header's offsets, never loaded into torch); the first 12 hex
    characters. The same for a file and a copy under another prefix with the same adapter bytes. Cached in memory by
    (resolved path, size, mtime_ns). The file is checked and read under the name it was given: a Hugging Face cache
    entry is a link to blobs/<sha256>, a name without the .safetensors ending the check asks for."""
    p = Path(path)
    st = p.stat()
    key = (str(p.resolve()), st.st_size, st.st_mtime_ns)
    if key in _FP_CACHE:
        return _FP_CACHE[key]
    header, base = _read_header(p)
    entries = sorted((strip_prefix(k), v) for k, v in header.items() if strip_prefix(k).startswith(ADAPTER))
    if not entries:
        raise ValueError(f"{p.name} has no {ADAPTER}* tensors: not an Anima DiT file")
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for name, info in entries:
            h.update(f"{name}|{info['dtype']}|{tuple(info['shape'])}\n".encode("utf-8"))
            start, end = info["data_offsets"]
            f.seek(base + start)
            left = end - start
            while left > 0:
                chunk = f.read(min(left, 1 << 24))
                if not chunk:
                    raise ValueError(f"{p.name} is truncated: {name} is cut short")
                h.update(chunk)
                left -= len(chunk)
    _FP_CACHE[key] = out = h.hexdigest()[:FINGERPRINT_CHARS]
    return out


# ---------------------------------------------------------------- state readers


def load_state(path: str | Path, dtype=torch.bfloat16, expected_keys=None, strict: bool = True) -> dict:
    """The DiT file as a facade-named state dict (the prefix stripped): floats as `dtype` on the CPU, ComfyUI-quantized
    layers as QuantWeight. fp8 files and anything that is not a .safetensors file are refused. `expected_keys` (e.g.
    model.state_dict().keys()) turns on the missing / unexpected check."""
    from ..moss import single_file as sf

    p = Path(path)
    header, _ = _read_header(p)
    refuse_fp8(header, p.name)
    if not looks_like_anima(header):
        raise ValueError(f"{p.name} is not an Anima diffusion model (it needs the llm_adapter.*, x_embedder.proj and "
                         "blocks.N.adaln_modulation_cross_attn tensors)")
    state = sf.strip_prefix(sf.read_state(p, dtype), DIT_PREFIXES)
    for k in [k for k in state if k.startswith(IGNORED)]:  # the 2.9B preview stores the RoPE's constants (made per forward)
        del state[k]
    if expected_keys is not None:
        check_keys(state, expected_keys, strict)
    return state


def load_adapter_state(path: str | Path, dtype=torch.bfloat16) -> dict[str, torch.Tensor]:
    """Only the file's `llm_adapter.*` tensors, named relative to the adapter (embed.weight, blocks.0.self_attn.q_proj.
    weight, ...), so they load straight into model.LLMAdapter. Nothing else is read from the file."""
    from safetensors import safe_open

    p = Path(path)
    header, _ = _read_header(p)
    refuse_fp8(header, p.name)
    out = {}
    with safe_open(str(p), "pt") as f:
        for k in f.keys():
            s = strip_prefix(k)
            if s.startswith(ADAPTER):
                t = f.get_tensor(k)
                out[s[len(ADAPTER):]] = t.to(dtype) if t.is_floating_point() else t
    if not out:
        raise ValueError(f"{p.name} has no {ADAPTER}* tensors: not an Anima DiT file")
    return out


def check_keys(state: dict, expected, strict: bool = True) -> tuple[list[str], list[str]]:
    """(missing, unexpected) facade keys of `state` against `expected` (an iterable of names). With strict, any
    difference raises a ValueError that lists them."""
    have, want = set(state), set(expected)
    missing, unexpected = sorted(want - have), sorted(have - want)
    if strict and (missing or unexpected):
        def show(names):
            return ", ".join(names[:12]) + (f" ... ({len(names)} in all)" if len(names) > 12 else "")
        raise ValueError("Anima transformer keys do not match: "
                         f"missing {len(missing)}" + (f" [{show(missing)}]" if missing else "") +
                         f", unexpected {len(unexpected)}" + (f" [{show(unexpected)}]" if unexpected else ""))
    return missing, unexpected
