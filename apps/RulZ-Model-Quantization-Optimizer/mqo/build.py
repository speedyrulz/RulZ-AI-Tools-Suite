"""Apply a ``recipe.json`` to a model and write a mixed-precision ``.safetensors``.

Memory: the output is written with our own safetensors writer so the quantized model is never
held in RAM. The header (names, dtypes, shapes, offsets) is computed first from the recipe,
because the shapes of ``comfy_kitchen``'s outputs are deterministic (:func:`mqo.formats.output_spec`).
Then each quantized layer is read, quantized and written on its own (peak memory is one layer
plus a few MB of cached scales), and every other tensor is copied byte for byte from the
source file. Tensors keep the alignment official safetensors writers give them: the large
one-byte tensors (int8 / w6a8 / nvfp4 weights, fp8 block and group scales, whose sizes are
multiples of 8; w6a8's because its layers are a multiple of 256 wide) come first, then 4-byte, then 2-byte tensors, then the small odd-sized one-byte tensors
(``comfy_quant`` tags).

The file layout is the one ComfyUI (and the WAS Quantize Model node) writes: per quantized layer
``<p>.weight``, ``<p>.weight_scale`` [, ``<p>.weight_scale_2``] and a ``<p>.comfy_quant`` uint8
JSON tag (w6a8 has ``<p>.weight_s_rel`` and ``<p>.weight_s_channel`` instead of a ``weight_scale``); biases and everything else are untouched. ComfyUI's loader finds the ``comfy_quant``
keys and builds ``MixedPrecisionOps`` layers per layer. The source file's ``__metadata__`` is
kept and ``mqo_*`` keys are added.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from collections import Counter
from pathlib import Path

import torch

from . import __version__, comfy_env, formats
from .inspect_model import (DTYPE_BYTES, file_sha256, list_layers, natural_key, read_header, read_json,
                            tensor_infos)
from .width_layers import NARROWED, reads_width

_DTYPE_STR = {
    torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32", torch.int8: "I8",
    torch.uint8: "U8", torch.float8_e4m3fn: "F8_E4M3",
}
_STR_DTYPE = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def load_recipe(path_or_dict) -> dict:
    r = path_or_dict if isinstance(path_or_dict, dict) else read_json(path_or_dict)
    if not isinstance(r, dict) or r.get("kind") != "recipe":
        raise ValueError("not a recipe.json (kind != 'recipe')")
    _refuse_unrecognisable(r.get("layers") or {})
    return r


def _refuse_unrecognisable(assign: dict) -> None:
    """``ValueError``, naming every layer, when nvfp4 or w6a8 would stop ComfyUI from recognising the model.

    Recipes made before 0.4.1 can hold such layers in nvfp4 (see :mod:`mqo.width_layers`).
    """
    for fmt in NARROWED:
        bad = sorted((n for n, f in assign.items() if f == fmt and reads_width(n)), key=natural_key)
        if bad:
            raise ValueError(
                f"{fmt} is not allowed for {', '.join(bad)}: ComfyUI reads the width of "
                f"{'this layer' if len(bad) == 1 else 'these layers'} to recognise the model and {fmt} stores it "
                f"{'halved' if fmt == formats.NVFP4 else 'narrower'}, "
                "so the file would not load properly. Make the recipe again from its report.json, or set "
                f"{'the layer' if len(bad) == 1 else 'the layers'} to int8_convrot or bf16 in the recipe")


def refuse_source(model_path, out_path) -> None:
    """``ValueError`` when the output would replace the model it is made from."""
    if Path(out_path).resolve() == Path(model_path).resolve():
        raise ValueError(f"{out_path} is the source model itself and would be overwritten; choose another output name")


def check_model(recipe: dict, model_sha: str, model_name: str, *, allow_unverified: bool = False) -> None:
    """``ValueError`` unless the recipe was made for the model with this sha256."""
    want_sha = (recipe.get("model") or {}).get("sha256")
    if not want_sha and not allow_unverified:
        raise ValueError("the recipe has no model.sha256, so it cannot be checked against this model "
                         "(pass allow_unverified / --allow-unverified to build anyway)")
    if want_sha and want_sha != model_sha:
        raise ValueError(f"recipe was made for model sha256 {want_sha}, but {model_name} is {model_sha}")


def recipe_sha256(recipe: dict) -> str:
    """Stable hash of a recipe (canonical JSON), stored in the output's metadata."""
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def resolve_assignments(recipe: dict, insp: dict) -> dict:
    """``{layer: format}`` for every quantizable layer, checked against ``allowed``.

    Raises ``ValueError``, naming the layer, for an unknown layer, or a layer format or
    ``default_format`` that the layer does not allow. Nothing falls back silently.
    """
    layers = {l["name"]: l for l in insp["layers"]}
    explicit = recipe.get("layers") or {}
    default = recipe.get("default_format", formats.BF16)
    if default not in formats.ALL_FORMATS:
        raise ValueError(f"unknown default_format {default!r}")
    _refuse_unrecognisable({n: explicit.get(n, default) for n, l in layers.items()
                            if n in explicit or len(l["allowed"]) > 1})
    out = {}
    for name, fmt in explicit.items():
        if name not in layers:
            raise ValueError(f"recipe names layer {name!r}, which is not a layer of this model")
        if fmt not in formats.ALL_FORMATS:
            raise ValueError(f"layer {name}: unknown format {fmt!r}")
        if fmt not in layers[name]["allowed"]:
            raise ValueError(f"layer {name}: format {fmt!r} is not allowed (allowed: {layers[name]['allowed']})")
        out[name] = fmt
    for name, l in layers.items():
        if name in out or len(l["allowed"]) < 2:
            continue
        if default not in l["allowed"]:
            raise ValueError(f"layer {name}: default_format {default!r} is not allowed "
                             f"(allowed: {l['allowed']}); list this layer explicitly in the recipe")
        out[name] = default
    return out


def _entry(key, dtype_str, shape):
    return {"key": key, "dtype": dtype_str, "shape": [int(s) for s in shape]}


def _nbytes(dtype_str, shape):
    n = DTYPE_BYTES[dtype_str]
    for s in shape:
        n *= int(s)
    return n


def _plan_layout(infos: dict, assign: dict, insp_layers: dict):
    """Output entries in file order, grouped; returns (entries, quant_layers_in_order)."""
    quantized = {n: f for n, f in assign.items() if f != formats.BF16}
    g1, g_cache, g_copy4, g_copy2, g3 = [], [], [], [], []
    qlayers = []
    for name in sorted(quantized, key=natural_key):
        fmt = quantized[name]
        l = insp_layers[name]
        shape = tuple(l["shape"])
        spec = formats.output_spec(shape, fmt, _STR_DTYPE[infos[name + ".weight"]["dtype"]])
        qlayers.append(name)
        for suffix, dtype, shp in spec:
            e = _entry(f"{name}.{suffix}", _DTYPE_STR[dtype], shp)
            if suffix in ("weight", "weight_scale", "weight_s_rel") and dtype in (torch.int8, torch.uint8, torch.float8_e4m3fn):
                e["group"] = "stream"
                g1.append(e)
            elif suffix == "comfy_quant":
                e["group"] = "cache"
                g3.append(e)
            else:
                e["group"] = "cache"
                g_cache.append(e)
    qweights = {n + ".weight" for n in quantized}
    for key in sorted(infos, key=natural_key):
        if key in qweights:
            continue
        i = infos[key]
        e = _entry(key, i["dtype"], i["shape"])
        e["copy"] = i["offsets"]
        e["group"] = "copy"
        size = DTYPE_BYTES[i["dtype"]]
        (g_copy4 if size >= 4 else g_copy2 if size == 2 else g3).append(e)
    four = sorted([e for e in g_cache if DTYPE_BYTES[e["dtype"]] >= 4] + g_copy4, key=lambda e: natural_key(e["key"]))
    two = sorted(g_copy2, key=lambda e: natural_key(e["key"]))
    g3 = sorted(g3, key=lambda e: natural_key(e["key"]))
    assert all(e["dtype"] in ("F32",) or DTYPE_BYTES[e["dtype"]] >= 4 for e in four)
    return g1 + four + two + g3, qlayers


def _finished_files(reuse, model_sha: str) -> list[tuple]:
    """``(path, header, data start, formats)`` of the files in ``reuse`` that this version made from the same model."""
    files = []
    for path, fmts in (reuse or {}).items():
        try:
            header, start = read_header(path)
        except (OSError, ValueError):
            continue
        meta = header.get("__metadata__") or {}
        if meta.get("mqo_version") == __version__ and meta.get("mqo_model_sha256") == model_sha:
            files.append((path, header, start, fmts))
    return files


def _finished_layer(files, name: str, fmt: str, shape, by_key: dict) -> dict | None:
    """``{key: bytes}`` of a quantized layer, read from the first of ``files`` that has it as planned, or ``None``.
    Read, not mapped: Windows counts a mapped model against the memory it can give."""
    planned = [by_key[f"{name}.{suffix}"] for suffix, _, _ in formats.output_spec(shape, fmt)]
    tag = formats.comfy_quant_json(fmt, shape[1]).encode("utf-8")
    for path, header, start, fmts in files:
        found = [header.get(e["key"]) or {} for e in planned]
        if fmt not in fmts or any(i.get("dtype") != e["dtype"] or i.get("shape") != e["shape"]
                                  for e, i in zip(planned, found)):
            continue
        layer = {}
        try:
            with open(path, "rb") as f:
                for e, i in zip(planned, found):
                    f.seek(start + i["data_offsets"][0])
                    layer[e["key"]] = f.read(e["end"] - e["start"])
        except OSError:
            continue
        if layer[f"{name}.comfy_quant"] == tag and all(len(layer[e["key"]]) == e["end"] - e["start"] for e in planned):
            return layer
    return None


def build_model(recipe, model_path, out_path, *, device=None, progress=print, sha_cache=None,
                allow_unverified: bool = False, report_path=None, reuse=None) -> dict:
    """Write the mixed model; returns a summary dict. See the module docstring.

    The recipe must carry ``model.sha256`` and it must equal the model file's, unless
    ``allow_unverified``. ``report_sha256`` is checked only when ``report_path`` is given.
    ``reuse`` (``{finished file: formats}``) saves work: a layer that one of these files, made by this version from the
    same model, already has in the wanted format is copied from it and not quantized again.
    """
    from safetensors import safe_open

    recipe = load_recipe(recipe)
    model_path, out_path = Path(model_path), Path(out_path)
    refuse_source(model_path, out_path)
    model_sha = file_sha256(model_path, sha_cache)
    check_model(recipe, model_sha, model_path.name, allow_unverified=allow_unverified)
    if report_path is not None and recipe.get("report_sha256"):
        got = file_sha256(report_path)
        if got != recipe["report_sha256"]:
            raise ValueError(f"recipe report_sha256 {recipe['report_sha256']} does not match {report_path} ({got})")

    header, data_start = read_header(model_path)
    infos = tensor_infos(header)
    insp = list_layers(model_path)
    insp_layers = {l["name"]: l for l in insp["layers"]}
    assign = resolve_assignments(recipe, insp)
    entries, qlayers = _plan_layout(infos, assign, insp_layers)

    # offsets
    offset = 0
    hdr = {}
    for e in entries:
        n = _nbytes(e["dtype"], e["shape"])
        e["start"], e["end"] = offset, offset + n
        offset += n
        hdr[e["key"]] = {"dtype": e["dtype"], "shape": e["shape"], "data_offsets": [e["start"], e["end"]]}
    counts = Counter(assign[n] for n in assign)
    meta = {str(k): str(v) for k, v in (header.get("__metadata__") or {}).items()}
    meta.setdefault("format", "pt")
    meta["mqo_version"] = __version__
    meta["mqo_recipe"] = str(recipe.get("output_name") or out_path.name)
    meta["mqo_model_sha256"] = model_sha
    meta["mqo_recipe_sha256"] = recipe_sha256(recipe)
    # w6a8 only when used: a file without it is byte for byte what it was before the format existed
    meta["mqo_layers"] = json.dumps({f: counts.get(f, 0) for f in formats.ALL_FORMATS
                                     if f != formats.W6A8 or counts.get(f)})
    head = {"__metadata__": meta}
    head.update(hdr)
    raw = json.dumps(head, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((8 - len(raw) % 8) % 8)

    device = device if device is not None else comfy_env.torch_device()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".partial")
    by_key = {e["key"]: e for e in entries}
    cache: dict[str, torch.Tensor | bytes] = {}
    finished = _finished_files(reuse, model_sha)
    done = 0
    try:
        with open(tmp, "wb") as out, open(model_path, "rb") as src, \
                safe_open(str(model_path), framework="pt", device="cpu") as sf:
            out.write(struct.pack("<Q", len(raw)))
            out.write(raw)
            base = out.tell()

            def put(e, tensor):
                expect = e["end"] - e["start"]
                data = tensor if isinstance(tensor, bytes) else \
                    tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                if len(data) != expect:
                    raise RuntimeError(f"{e['key']}: wrote {len(data)} bytes, header says {expect}")
                if out.tell() != base + e["start"]:
                    raise RuntimeError(f"{e['key']}: file position {out.tell() - base} != planned {e['start']}")
                out.write(data)

            # group 1: large 1-byte quantized tensors, streamed layer by layer
            for name in qlayers:
                fmt = assign[name]
                layer = _finished_layer(finished, name, fmt, insp_layers[name]["shape"], by_key)
                if layer is None:
                    w = sf.get_tensor(name + ".weight")
                    qw = formats.quantize_weight(w, fmt, device if fmt in formats.DEVICE_FORMATS else None)
                    layer = {f"{name}.{suffix}": t for suffix, t in qw.tensors.items()}
                    del w, qw
                for key, t in layer.items():
                    e = by_key[key]
                    if e["group"] == "stream":
                        put(e, t)
                    else:
                        cache[key] = t if isinstance(t, bytes) else t.clone()
                done += 1
                if progress and (done % 20 == 0 or done == len(qlayers)):
                    progress(f"[mqo] quantized {done}/{len(qlayers)} layers", flush=True)
            # remaining groups in header order
            for e in entries:
                if e["group"] == "stream":
                    continue
                if e["group"] == "copy":
                    a, b = e["copy"]
                    src.seek(data_start + a)
                    left = b - a
                    if out.tell() != base + e["start"]:
                        raise RuntimeError(f"{e['key']}: position mismatch")
                    while left:
                        chunk = src.read(min(left, 16 << 20))
                        if not chunk:
                            raise RuntimeError(f"{model_path}: unexpected end of file")
                        out.write(chunk)
                        left -= len(chunk)
                else:
                    put(e, cache.pop(e["key"]))
            total = out.tell() - base
        if total != offset:
            raise RuntimeError(f"wrote {total} data bytes, planned {offset}")
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return {
        "out": str(out_path), "bytes": out_path.stat().st_size, "layers": dict(counts),
        "quantized_layers": len(qlayers), "model_sha256": model_sha,
    }

