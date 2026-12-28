"""List the Linear layers of a ``.safetensors`` diffusion model that mqo can quantize.

Only the safetensors JSON header is read (shapes, dtypes, byte offsets): no tensor is loaded.
A layer is any ``<prefix>.weight`` that is 2D and floating point, has no ``<prefix>.comfy_quant``
sibling (already quantized) and is not an embedding lookup table. Layers ComfyUI's own
quantizer never touches (see :func:`mqo.formats.protection_reason`) are returned with
``allowed == ["bf16"]`` and a ``protected`` reason; the report keeps only layers with more than
one allowed format.

Also holds small shared helpers (JSON io, natural sort, timestamp, streaming sha256).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import time
from collections import Counter
from pathlib import Path

from . import formats

DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1,
    "U16": 2, "U32": 4, "U64": 8, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
}
FLOAT_DTYPES = ("BF16", "F16", "F32")
DTYPE_NAMES = {"BF16": "bf16", "F16": "fp16", "F32": "fp32"}

#: Embedding *lookup tables* (2D weights that are not matrix multiplies).
EMBEDDING_TABLE = re.compile(
    r"(?:^|\.)(?:embed_tokens|token_embedding|tok_embeddings|word_embeddings|wte|wpe|shared|"
    r"position_embedding|position_embeddings|class_embedding)(?:\.weight)?$"
)


# --- shared helpers -----------------------------------------------------------------------------
def read_json(path):
    """The JSON in a file, with or without a byte order mark. ``ValueError``, naming the file, when it is not JSON."""
    with open(path, "r", encoding="utf-8-sig") as f:
        try:
            return json.load(f)
        except ValueError as e:  # not JSON, or not UTF-8
            raise ValueError(f"{path} is not valid JSON: {e}") from None


def write_json(path, obj, *, indent: int = 2) -> None:
    """Write JSON (UTF-8, LF) atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def natural_key(name: str):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", name)]


def download_note(path) -> Path:
    """Where the checksum of a downloaded model is kept: in .cache beside it, like huggingface_hub's own notes, so lists
    of models do not show it."""
    path = Path(path)
    return path.parent / ".cache" / "mqo" / (path.name + ".sha256.json")


def keep_sha256(path, st, digest: str, cache_file) -> None:
    """Note in ``cache_file`` that ``path``, with the size and mtime of ``st``, has this checksum."""
    try:
        write_json(cache_file, {"path": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                                "sha256": digest})
    except OSError:
        pass  # without the note the file is only read again


def _kept_sha256(path, st, cache_file) -> str | None:
    try:
        c = read_json(cache_file)
        if c.get("size") == st.st_size and c.get("mtime_ns") == st.st_mtime_ns and c.get("path") == str(path):
            return c["sha256"]
    except Exception:
        pass
    return None


def file_sha256(path, cache_file=None) -> str:
    """sha256 of a file, streamed. ``cache_file`` (JSON), or else the note of its download, is used while path, size and
    mtime match."""
    path = Path(path)
    st = path.stat()
    digest = None
    if cache_file is not None:
        kept = _kept_sha256(path, st, cache_file)
        if kept:
            return kept
        digest = _kept_sha256(path, st, download_note(path))
    if digest is None:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()
    if cache_file is not None:
        keep_sha256(path, st, digest, cache_file)
    return digest


# --- safetensors header -------------------------------------------------------------------------
def read_header(path) -> tuple[dict, int]:
    """``(header_dict, data_start_offset)`` of a safetensors file. ``__metadata__`` stays in it. ValueError when the
    header is damaged or the file is shorter than its header says (a download that stopped early)."""
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path}: too short to be a safetensors file")
        (n,) = struct.unpack("<Q", raw)
        if n > 100 << 20:
            raise ValueError(f"{path}: implausible safetensors header size {n}")
        if 8 + n > size:
            raise ValueError(f"{path}: the file ends inside its safetensors header, so it is incomplete or not a "
                             f"safetensors file. Download it again.")
        try:
            header = json.loads(f.read(n))
        except (ValueError, RecursionError):
            header = None
    end = _data_end(header)
    if end is None:
        raise ValueError(f"{path}: the safetensors header is damaged. Download the file again.")
    # A file with no data at all is a header on its own (inspect takes one); some data but not all is a cut-off download.
    if 8 + n < size < 8 + n + end:
        raise ValueError(f"{path}: the file is incomplete: it has {size} bytes and its header asks for {8 + n + end}. "
                         f"Download it again.")
    return header, 8 + n


def _data_end(header):
    """Where the data of the last tensor ends, or None when this is not a well-formed safetensors header."""
    if not isinstance(header, dict):
        return None
    end = 0
    for key, v in header.items():
        if key == "__metadata__":
            continue
        if not (isinstance(v, dict) and isinstance(v.get("dtype"), str) and isinstance(v.get("shape"), list)):
            return None
        o = v.get("data_offsets")
        if not (isinstance(o, list) and len(o) == 2 and all(type(x) is int for x in o) and 0 <= o[0] <= o[1]):
            return None
        end = max(end, o[1])
    return end


def tensor_infos(header: dict) -> dict:
    """``{key: {"dtype", "shape", "offsets", "nbytes"}}`` without ``__metadata__``."""
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        o = v["data_offsets"]
        out[k] = {"dtype": v["dtype"], "shape": tuple(v["shape"]), "offsets": (o[0], o[1]), "nbytes": o[1] - o[0]}
    return out


# --- naming heuristics --------------------------------------------------------------------------
def block_of(name: str) -> str:
    """Key prefix up to and including the first numeric index, else the first segment."""
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p.isdigit():
            return ".".join(parts[: i + 1])
    return parts[0] if len(parts) > 1 else "other"


_KIND_RULES = [
    # order matters: first match wins
    ("mod", re.compile(r"adaln|ada_ln|modulation|(?:^|[._])mod(?:[._]|$)|scale_shift|norm\d*\.linear|norm_out|(?:^|[._])adaln")),
    ("embed", re.compile(r"embed|patch|(?:^|[._])(?:img|txt|x|t|y|time|pos|cond|text|context|vec|vector|guidance|ctx|label)_in(?:[._]|$)|time_|timestep|(?:^|[._])proj_in(?:[._]|$)")),
    ("mlp_in", re.compile(r"(?:^|[._])(?:ff|ffn|mlp|feed_forward)[._]net[._]0|(?:^|[._])(?:ff|ffn|mlp|feed_forward)[._](?:fc1|w1|w3|up_proj|gate_proj|gate_up|gate_up_proj|in_proj|proj_in|linear_?1|0|1)(?:[._]|$)|(?:^|[._])(?:fc1|w1|w3|up_proj|gate_proj|gate_up|gate_up_proj|linear1)$|\.net\.0\.proj$")),
    ("mlp_out", re.compile(r"(?:^|[._])(?:ff|ffn|mlp|feed_forward)[._]net[._]2|(?:^|[._])(?:ff|ffn|mlp|feed_forward)[._](?:fc2|w2|down_proj|out_proj|out|linear_?2|2)(?:[._]|$)|(?:^|[._])(?:fc2|w2|down_proj|linear2)$")),
    ("attn_qkv", re.compile(r"(?:^|[._])(?:qkv|to_qkv|qkv_proj|to_q|to_k|to_v|q_proj|k_proj|v_proj|q|k|v|wq|wk|wv|query|key|value|add_q_proj|add_k_proj|add_v_proj|in_proj|q_linear|kv_linear)(?:[._]|$)")),
    ("attn_out", re.compile(r"(?:^|[._])(?:to_out|to_add_out|out_proj|o_proj|wo|attn_out|proj_out_attn|to_out_proj)(?:[._]|$)|(?:attn|attention|self_attn|cross_attn)[._](?:proj|out|o)(?:[._]|$)")),
]


def classify_kind(name: str) -> str:
    """Heuristic layer role from its name: attn_qkv, attn_out, mlp_in, mlp_out, mod, embed, other."""
    n = name.lower()
    for kind, rx in _KIND_RULES:
        if rx.search(n):
            return kind
    return "other"


def detect_arch(keys) -> str:
    """Best-effort architecture family from key structure."""
    ks = list(keys)
    has = lambda s: any(s in k for k in ks)  # noqa: E731
    if has("double_blocks.") and has("single_blocks."):
        return "flux"
    if has("joint_blocks."):
        return "sd3"
    if has("transformer_blocks.") and (has("img_mlp") or has("txt_mlp") or has("img_in")):
        return "mmdit-transformer"
    if has("input_blocks.") and has("output_blocks."):
        return "unet"
    if has("blocks.") and has("cross_attn"):
        return "dit-video"
    if has("transformer_blocks."):
        return "transformer"
    if has("layers.") or has("blocks."):
        return "dit"
    return "unknown"


# --- main entry ---------------------------------------------------------------------------------
def list_layers(path, *, strict: bool = True) -> dict:
    """Inspect a safetensors file; returns a dict with ``layers`` and file-level totals."""
    header, _ = read_header(path)
    infos = tensor_infos(header)
    keys = set(infos)
    total_bytes = sum(i["nbytes"] for i in infos.values())
    total_params = 0
    for i in infos.values():
        n = 1
        for d in i["shape"]:
            n *= d
        total_params += n
    notes: list[str] = []

    quant_tags = sum(1 for k in keys if k.endswith(".comfy_quant"))
    if quant_tags:
        notes.append(f"{quant_tags} layers in this file are already quantized (comfy_quant); they are left alone")

    dtypes = Counter()
    cands = []
    for k, i in infos.items():
        if not k.endswith(".weight") or len(i["shape"]) != 2:
            continue
        name = k[: -len(".weight")]
        if i["dtype"] not in FLOAT_DTYPES:
            continue
        if f"{name}.comfy_quant" in keys:
            continue
        if EMBEDDING_TABLE.search(name):
            continue
        cands.append((name, i))
        dtypes[i["dtype"]] += 1
    orig = dtypes.most_common(1)[0][0] if dtypes else "BF16"
    layers = []
    for name, i in sorted(cands, key=lambda c: natural_key(c[0])):
        rows, cols = i["shape"]
        itemsize = DTYPE_BYTES[i["dtype"]]
        allowed = formats.allowed_formats(name, (rows, cols), strict=strict)
        by = {}
        for f in allowed:
            by[f] = i["nbytes"] if f == formats.BF16 else formats.bytes_for((rows, cols), f, itemsize)
        layers.append({
            "name": name,
            "block": block_of(name),
            "kind": classify_kind(name),
            "shape": [rows, cols],
            "params": rows * cols,
            "allowed": allowed,
            "bytes": by,
            "dtype": DTYPE_NAMES[i["dtype"]],
            "protected": formats.protection_reason(name, (rows, cols)) if strict else None,
        })
    quantizable_bf16 = sum(l["bytes"][formats.BF16] for l in layers if len(l["allowed"]) > 1)
    meta = header.get("__metadata__") or {}
    return {
        "layers": layers,
        "total_params": total_params,
        "total_bytes": total_bytes,
        "tensor_count": len(infos),
        "orig_dtype": DTYPE_NAMES.get(orig, "bf16"),
        "arch": detect_arch(keys),
        "non_quantizable_bytes": total_bytes - quantizable_bf16,
        "already_quantized": quant_tags > 0,
        "metadata": dict(meta),
        "notes": notes,
    }


def quantizable(result: dict) -> list[dict]:
    """The layers of an inspect result that have at least one quantized format allowed."""
    return [l for l in result["layers"] if len(l["allowed"]) > 1]
