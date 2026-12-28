"""Remove transformer blocks from a diffusion model ``.safetensors``, and fit LoRAs to the result.

ComfyUI finds a model's depth by counting ``blocks.N.`` keys, so a copy with blocks deleted and
the rest renumbered ``0..n-1`` loads with the stock loader. A LoRA then has to be renumbered the
same way, or it lands on the wrong blocks. The model records what was kept in its
``mqo_block_map`` metadata: ``{"<stack>": {"original": <count of the never-pruned model>,
"kept": [<original index of each block>]}}``.

No torch and no ComfyUI: only the JSON header is parsed and tensors are copied byte for byte
(the header is read here because :mod:`mqo.inspect_model` imports torch).

Verification is always on: every tensor is hashed while it is copied, then both the source and
the written file are read again and compared before the ``.partial`` file gets its final name.
No existing file is ever replaced.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import re
import secrets
import shutil
import struct
import sys
from pathlib import Path

from . import __version__

#: Names of a top-level (main) block stack, in the order stacks are reported.
STACK_NAMES = ("blocks", "layers", "transformer_blocks", "double_blocks", "single_blocks", "joint_blocks",
               "visual_transformer_blocks", "single_transformer_blocks")
CONTAINERS = ("model.diffusion_model.", "diffusion_model.", "")
_FIXED = "ComfyUI expects a fixed number of blocks for it, so a file with fewer would not load"
_NUMBERED = "ComfyUI ties other parts of it to block numbers, so a renumbered file would load but work wrongly"
#: Models that cannot lose blocks: (name, a tensor name that identifies it, why). From ComfyUI's
#: ``model_detection.py`` (a depth that is not counted) and the block loops in ``comfy/ldm`` (2026-12-28).
UNPRUNABLE = tuple((name, re.compile(rx), why) for name, rx, why in (
    ("Stable Diffusion 3", r"joint_blocks\.\d+\.", "ComfyUI takes its depth from its width, so a file with fewer "
                                                   "blocks would not load"),
    ("Mochi", r"t5_yproj\.", _FIXED),
    ("ACE-Step", r"genre_embedder\.", _FIXED),
    ("ACE Music Flash", r"embeddings\.hk_music_token_pair_proj\.", _FIXED),
    ("SeedVR2", r"blocks\.\d+\.mlp\.(?:all|vid)\.", _FIXED),
    ("HiDream", r"caption_projection\.0\.linear\.", _FIXED),
    ("OmniGen2", r"time_caption_embed\.timestep_embedder\.", _FIXED),
    ("SenseNova U1.5", r"patch_embed\.patch_embedding\.", _FIXED),
    ("TripoSplat", r"repo_layers\.\d+\.", _FIXED),
    ("Chroma", r"distilled_guidance_layer\.", _NUMBERED),
    ("Fibo 2", r"perceiver\.latent_queries$", _NUMBERED),
    ("a model with skip connections between blocks (Hunyuan-DiT, Hunyuan3D 2.1)", r"blocks\.\d+\.skip_linear\.",
     _NUMBERED),
    ("a Wan model with extra layers (VACE, S2V, Animate, WanDancer)",
     r"(?:vace_blocks|audio_injector|music_injector|face_adapter)\.", _NUMBERED),
))
DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1,
    "U16": 2, "U32": 4, "U64": 8, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
}
CHUNK = 16 << 20
_NO_SHA = "0" * 64  # placeholder for the source hash, patched in once the source has been read

_NAMES = "|".join(sorted(STACK_NAMES, key=len, reverse=True))
# --- LoRA key classification (only the head of a key is parsed) ---
_TEXT_ENCODER = re.compile(r"^(?:text_encoder\w*\.|text_encoders\.|lora_te\d*_|lora_prior_te_|te\d?\.|"
                           r"clip_[lgh]\.|t5xxl\.|hydit_clip\.)")
_DOTTED = re.compile(rf"^(?:(?:base_model\.model|model\.diffusion_model|diffusion_model|transformer|unet)\.)*"
                     rf"({_NAMES})\.(\d+)(?=\.|$)")
_KOHYA = re.compile(rf"^(?:lora_unet_|lora_prior_unet_|lora_transformer_|lycoris_)({_NAMES})_(\d+)(?=[_.]|$)")
# A stack name and a number. In a dotted key the name must start a segment ("text_transformer_blocks.0" is another
# stack); in a key whose dots became underscores it may follow any underscore.
_FLAT = re.compile(r"^(?:lora_|lycoris_|diffusion_model_|model_diffusion_model_)")
_BLOCK_DOTTED = re.compile(rf"(?:^|\.)(?:{_NAMES})[._]\d+(?=[._]|$)")
_BLOCK_FLAT = re.compile(rf"(?:^|[._])(?:{_NAMES})[._]\d+(?=[._]|$)")
#: Modules that hold their own, inner block stacks. Those are never pruned.
_NESTED = re.compile(r"^(?:(?:(?:base_model\.model|model\.diffusion_model|diffusion_model|transformer|unet)\.)*|"
                     r"(?:lora_unet_|lora_prior_unet_|lora_transformer_|lycoris_))"
                     r"(?:token_refiner|txtfusion|text_fusion|text_embedder|txt_in|llm_adapter|vace_blocks)[._]")


# --- header -------------------------------------------------------------------------------------
def _read(path) -> tuple[dict, dict, int]:
    """``(infos, metadata, data_start)`` of a safetensors file, with sizes checked."""
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path}: too short to be a safetensors file")
        (n,) = struct.unpack("<Q", raw)
        if n > 100 << 20 or 8 + n > size:
            raise ValueError(f"{path}: implausible safetensors header size {n}")
        raw = f.read(n)
    infos = {}
    try:
        header = json.loads(raw)
        meta = header.pop("__metadata__", None) or {}
        meta = {str(k): str(v) for k, v in meta.items()}
        for k, v in header.items():
            (a, b), dtype, shape = v["data_offsets"], v["dtype"], list(v["shape"])
            want = DTYPE_BYTES[dtype]  # an unknown dtype cannot be aligned, so it is refused here too
            for d in shape:
                want *= d
            if not 0 <= a <= b <= size - 8 - n or b - a != want:
                raise ValueError(f"{k} does not fit its shape or the file")
            infos[k] = {"dtype": dtype, "shape": shape, "offsets": (a, b), "nbytes": b - a}
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as e:
        raise ValueError(f"{path}: the safetensors header is damaged or the file is incomplete ({e})") from None
    return infos, meta, 8 + n


# --- stacks -------------------------------------------------------------------------------------
def find_stacks(infos: dict) -> list[dict]:
    """The main block stacks of a model: ``{"name", "prefix", "count", "bytes", "block_bytes"}``."""
    container, found = "", {}
    for container in CONTAINERS:
        rx = re.compile(rf"^{re.escape(container)}({_NAMES})\.(\d+)\.")
        found = {}  # stack -> {block number: bytes}
        for key, info in infos.items():
            m = rx.match(key)
            if m:
                sizes = found.setdefault(m[1], {})
                sizes[m[2]] = sizes.get(m[2], 0) + info["nbytes"]
        if found:
            break
    out = []
    for name in STACK_NAMES:
        if name not in found:
            continue
        sizes = found[name]
        if set(sizes) != {str(i) for i in range(len(sizes))}:
            raise ValueError(f"{container}{name}: block numbers are not contiguous from 0: "
                             f"{sorted(sizes, key=int)}")
        block_bytes = [sizes[str(i)] for i in range(len(sizes))]
        out.append({"name": name, "prefix": f"{container}{name}.", "count": len(sizes),
                    "bytes": sum(block_bytes), "block_bytes": block_bytes})
    return out


def cannot_prune(keys, meta: dict) -> str | None:
    """Why no block can be removed from the model with these tensor names and metadata, or ``None``."""
    rx = re.compile(rf"^(?:{'|'.join(re.escape(c) for c in CONTAINERS if c)})")
    names = [rx.sub("", k, count=1) for k in keys]
    for model, pattern, why in UNPRUNABLE:
        if any(pattern.match(n) for n in names):
            return f"blocks of this model cannot be removed. It looks like {model}: {why}"
    if any("num_visual_blocks" in str(v) for v in meta.values()):
        return ("blocks of this model cannot be removed. Its metadata fixes num_visual_blocks (the Kandinsky image "
                "upscaler), so a file with fewer blocks would not load")
    return None


def _check_drop(drop: dict, stacks: list) -> dict[str, list[int]]:
    counts = {s["name"]: s["count"] for s in stacks}
    out = {}
    for name, idx in drop.items():
        if name not in counts:
            raise ValueError(f"unknown block stack {name!r} (this model has: {', '.join(counts) or 'none'})")
        idx = sorted(set(idx))
        bad = [i for i in idx if not isinstance(i, int) or not 0 <= i < counts[name]]
        if bad:
            raise ValueError(f"{name}: block {bad[0]} is out of range 0..{counts[name] - 1}")
        if len(idx) == counts[name]:
            raise ValueError(f"{name}: cannot remove every block of a stack")
        if idx:
            out[name] = idx
    if not out:
        raise ValueError("no blocks to remove")
    return out


def parse_drop(specs: list[str], stacks: list) -> dict[str, list[int]]:
    """``["blocks:6-11,13"]`` (or ``["6-11,13"]`` with one stack) to ``{"blocks": [6, ..., 13]}``."""
    counts = {s["name"]: s["count"] for s in stacks}
    drop: dict[str, set] = {}
    for spec in specs:
        name, colon, ranges = spec.rpartition(":")
        name = name.strip()
        if not colon:
            if len(counts) != 1:
                raise ValueError(f"{spec!r}: name the stack, as in '<stack>:{spec}' "
                                 f"(this model has: {', '.join(counts) or 'none'})")
            name = next(iter(counts))
        if name not in counts:
            raise ValueError(f"unknown block stack {name!r} (this model has: {', '.join(counts) or 'none'})")
        for part in ranges.split(","):
            m = re.fullmatch(r"\s*([0-9]+)(?:\s*-\s*([0-9]+))?\s*", part)
            if not m or (m[2] is not None and int(m[2]) < int(m[1])):
                raise ValueError(f"bad block list {spec!r}: expected numbers and ranges, such as '6-11,13'")
            a, b = int(m[1]), int(m[2] if m[2] is not None else m[1])
            if b >= counts[name]:
                raise ValueError(f"{name}: block {b} is out of range 0..{counts[name] - 1}")
            drop.setdefault(name, set()).update(range(a, b + 1))
    return _check_drop(drop, stacks)


# --- block map ----------------------------------------------------------------------------------
def _check_map(block_map) -> dict:
    ok = isinstance(block_map, dict) and bool(block_map)
    for name, v in (block_map.items() if ok else ()):
        kept = v.get("kept") if isinstance(v, dict) else None
        orig = v.get("original") if isinstance(v, dict) else None
        ok = ok and (name in STACK_NAMES and type(orig) is int and isinstance(kept, list) and bool(kept)
                     and all(type(i) is int and 0 <= i < orig for i in kept) and kept == sorted(set(kept)))
    if not ok:
        raise ValueError(f"invalid mqo_block_map: {str(block_map)[:200]}")
    return block_map


def read_block_map(path) -> dict | None:
    """The ``mqo_block_map`` of a file, or ``None``."""
    raw = _read(path)[1].get("mqo_block_map")
    if raw is None:
        return None
    try:
        return _check_map(json.loads(raw))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: invalid mqo_block_map: {e}") from None


# --- verified writer ----------------------------------------------------------------------------
def _check_out(src: Path, out: Path) -> None:
    """Refuse the source or an existing file as the output."""
    if out.resolve() == src.resolve() or (out.exists() and os.path.samefile(out, src)):
        raise ValueError(f"{out} would overwrite the source file; choose another output name")
    if out.exists():
        raise ValueError(f"{out} already exists; choose another output name")


def _publish(tmp: Path, out: Path) -> None:
    """Give the finished ``tmp`` its final name, never replacing a file that appeared there meanwhile."""
    try:
        if os.name == "nt":
            os.rename(tmp, out)  # on Windows this fails when the name exists
            return
        try:
            os.link(tmp, out)  # so does this; the caller removes the .partial name
        except FileExistsError:
            raise
        except OSError:  # no hard links on this drive: claim the name first, then replace our own empty file
            with open(out, "xb"):
                pass
            os.replace(tmp, out)
    except FileExistsError:
        raise ValueError(f"{out} appeared while the file was being written, and was not replaced; choose another "
                         "output name") from None


def _hash_span(f, n: int, *hashes, out=None) -> None:
    """Read ``n`` bytes in chunks into every hash (and ``out``)."""
    while n:
        chunk = f.read(min(n, CHUNK))
        if not chunk:
            raise RuntimeError(f"{f.name}: unexpected end of file")
        for h in hashes:
            h.update(chunk)
        if out is not None:
            out.write(chunk)
        n -= len(chunk)


def _scan(path: Path, spans: list) -> tuple[list, str]:
    """One sequential read: sha256 of each ``(start, end)`` span (file positions) and of the file."""
    size = path.stat().st_size
    whole = hashlib.sha256()
    digests = [None] * len(spans)
    with open(path, "rb") as f:
        pos = 0
        for i in sorted(range(len(spans)), key=spans.__getitem__):
            a, b = spans[i]
            if a < pos:
                raise ValueError(f"{path}: tensors overlap")
            _hash_span(f, a - pos, whole)
            h = hashlib.sha256()
            _hash_span(f, b - a, whole, h)
            digests[i] = h.hexdigest()
            pos = b
        _hash_span(f, size - pos, whole)
    return digests, whole.hexdigest()


def _write(src: Path, out: Path, items: list, meta: dict, data_start: int, *, sha_meta=None,
           progress=None) -> tuple[str, str]:
    """Write ``items`` (``[(new_key, info)]``) copied from ``src``; returns (source sha256, out sha256)."""
    _check_out(src, out)
    tmp = out.with_name(f"{out.name}.{secrets.token_hex(4)}.partial")  # a name of our own: no file is touched
    # Element size descending keeps every tensor aligned to its dtype without gaps.
    items = sorted(items, key=lambda e: (-DTYPE_BYTES[e[1]["dtype"]], e[1]["offsets"]))
    hdr, offset = {}, 0
    for key, i in items:
        hdr[key] = {"dtype": i["dtype"], "shape": i["shape"], "data_offsets": [offset, offset + i["nbytes"]]}
        offset += i["nbytes"]

    def head(source_sha):
        m = dict(meta, **({sha_meta: source_sha} if sha_meta else {}))
        raw = json.dumps({"__metadata__": m, **hdr}, separators=(",", ":")).encode("utf-8")
        raw += b" " * ((8 - len(raw) % 8) % 8)
        return struct.pack("<Q", len(raw)) + raw

    first = head(_NO_SHA)
    out.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out.parent).free
    if free < len(first) + offset:
        raise RuntimeError(f"not enough disk space for {out}: need {(len(first) + offset) / 1e9:.2f} GB, "
                           f"{free / 1e9:.2f} GB free")
    say = functools.partial(progress, flush=True) if progress else lambda *_: None
    made = False
    try:
        say(f"[mqo] copying {len(items)} tensors ({offset / 1e9:.2f} GB) to {out.name}")
        copied = []
        with open(src, "rb") as f, open(tmp, "xb") as dst:
            made = True
            dst.write(first)
            for _, i in items:
                f.seek(data_start + i["offsets"][0])
                h = hashlib.sha256()
                _hash_span(f, i["nbytes"], h, out=dst)
                copied.append(h.hexdigest())
        say("[mqo] verifying: reading the source again")
        again, source_sha = _scan(src, [(data_start + i["offsets"][0], data_start + i["offsets"][1])
                                        for _, i in items])
        for (key, _), a, b in zip(items, copied, again):
            if a != b:
                raise RuntimeError(f"verification failed: {key} of {src} read differently the second time")
        final = head(source_sha)
        with open(tmp, "r+b") as dst:
            dst.write(final)
            dst.flush()
            os.fsync(dst.fileno())
        say("[mqo] verifying: reading the output back")
        with open(tmp, "rb") as f:
            if f.read(len(final)) != final or tmp.stat().st_size != len(final) + offset:
                raise RuntimeError(f"verification failed: header or size of {tmp} is wrong")
        written, out_sha = _scan(tmp, [(len(final) + hdr[k]["data_offsets"][0],
                                        len(final) + hdr[k]["data_offsets"][1]) for k, _ in items])
        for (key, _), a, b in zip(items, copied, written):
            if a != b:
                raise RuntimeError(f"verification failed: {key} in {tmp} differs from the source")
        _publish(tmp, out)
    finally:
        if made:  # not when the name was taken: then it is someone else's file
            tmp.unlink(missing_ok=True)
    return source_sha, out_sha


# --- prune --------------------------------------------------------------------------------------
def _renumberer(new_index: dict, containers: tuple):
    """``name -> new name`` (``None`` = removed). ``new_index``: ``{stack: {old: new}}``."""
    rx = re.compile(rf"^((?:{'|'.join(re.escape(c) for c in containers)})({_NAMES})\.)(\d+)(?=\.|$)")

    def rename(name):
        m = rx.match(name)
        if not m or m[2] not in new_index:
            return name
        new = new_index[m[2]].get(int(m[3]))
        return None if new is None else f"{m[1]}{new}{name[m.end():]}"

    return rename


def _quant_metadata(raw: str, rename) -> str:
    try:
        q = json.loads(raw)
        layers = {}
        for name, v in q["layers"].items():
            new = rename(name)
            if new is not None:
                layers[new] = v
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"cannot read _quantization_metadata: {e!r}") from None
    q["layers"] = layers
    return json.dumps(q, separators=(",", ":"))


def _config_metadata(raw: str, stacks: list, new_counts: dict) -> str:
    """Keep ``config`` from overriding the depth ComfyUI counts (it applies ``config["transformer"]``)."""
    try:
        cfg = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"cannot read the config metadata: {e}") from None
    if not isinstance(cfg, dict):
        return raw
    changed = False
    transformer = cfg.get("transformer")
    if len(stacks) == 1 and isinstance(transformer, dict):
        s = stacks[0]
        if transformer.get("num_layers") == s["count"] != new_counts[s["name"]]:
            transformer["num_layers"] = new_counts[s["name"]]
            changed = True
    first = new_counts[stacks[0]["name"]]
    single = new_counts.get("single_blocks", new_counts.get("single_transformer_blocks"))
    want = {"num_layers": first, "depth": first, "n_layers": first, "layers": first, "depth_single_blocks": single}
    for where, d in (("config", cfg), ("config.transformer", transformer)):
        for key, n in want.items():
            v = d.get(key) if isinstance(d, dict) else None
            if type(v) is int and n is not None and v != n:
                raise ValueError(f"the config metadata pins {where}.{key} = {v}, but the result has {n} blocks")
    return json.dumps(cfg) if changed else raw


def prune_model(model_path, out_path, drop: dict, *, progress=print) -> dict:
    """Write ``model_path`` without the blocks in ``drop``; see the module docstring."""
    model_path, out_path = Path(model_path), Path(out_path)
    _check_out(model_path, out_path)
    infos, meta, data_start = _read(model_path)
    stacks = find_stacks(infos)
    if not stacks:
        raise ValueError(f"{model_path} has no block stack")
    drop = _check_drop(drop, stacks)
    reason = cannot_prune(infos, meta)
    if reason:
        raise ValueError(f"{model_path.name}: {reason}")
    old_map = read_block_map(model_path)
    if old_map is None:
        old_map = {s["name"]: {"original": s["count"], "kept": list(range(s["count"]))} for s in stacks}
    elif {n: len(v["kept"]) for n, v in old_map.items()} != {s["name"]: s["count"] for s in stacks}:
        raise ValueError(f"invalid mqo_block_map in {model_path}: it does not match the blocks in the file")

    new_index, block_map = {}, {}
    for s in stacks:
        kept = [i for i in range(s["count"]) if i not in drop.get(s["name"], ())]
        new_index[s["name"]] = {old: new for new, old in enumerate(kept)}
        was = old_map[s["name"]]
        block_map[s["name"]] = {"original": was["original"], "kept": [was["kept"][i] for i in kept]}
    new_counts = {n: len(v) for n, v in new_index.items()}

    # tensors: only the container the stacks were found in
    container = stacks[0]["prefix"][: -len(stacks[0]["name"]) - 1]
    rename = _renumberer(new_index, (container,))
    items, removed, removed_bytes = {}, 0, 0
    for key, info in infos.items():
        new = rename(key)
        if new is None:
            removed += 1
            removed_bytes += info["nbytes"]
            continue
        if new in items:
            raise ValueError(f"two tensors would be named {new}")
        items[new] = info

    meta = dict(meta)
    if "_quantization_metadata" in meta:  # layer names may or may not carry the container prefix
        meta["_quantization_metadata"] = _quant_metadata(meta["_quantization_metadata"],
                                                         _renumberer(new_index, CONTAINERS))
    if "config" in meta:
        meta["config"] = _config_metadata(meta["config"], stacks, new_counts)
    meta["mqo_version"] = __version__
    meta["mqo_block_map"] = json.dumps(block_map, separators=(",", ":"))

    source_sha, out_sha = _write(model_path, out_path, list(items.items()), meta, data_start,
                                 sha_meta="mqo_pruned_from_sha256", progress=progress)
    return {
        "out": str(out_path), "bytes": out_path.stat().st_size, "source_bytes": model_path.stat().st_size,
        "source_sha256": source_sha, "sha256": out_sha, "tensors": len(items), "removed_tensors": removed,
        "removed_bytes": removed_bytes,
        "stacks": {n: {"count": new_counts[n], **block_map[n]} for n in block_map},
    }


# --- LoRA ---------------------------------------------------------------------------------------
def _lora_stack(name: str, block_map: dict) -> str | None:
    """The model stack a LoRA's stack name means (diffusers aliases included)."""
    if name in block_map:
        return name
    if name == "transformer_blocks":
        if "double_blocks" in block_map:
            return "double_blocks"
        if len(block_map) == 1:
            return next(iter(block_map))
    if name == "single_transformer_blocks" and "single_blocks" in block_map:
        return "single_blocks"
    return None


def _plan_lora(keys, block_map: dict) -> dict:
    """``{"keys": {old: new}, "renumbered", "removed", "unchanged", "nested", "main"}``; no IO."""
    plan = {"keys": {}, "renumbered": 0, "removed": 0, "unchanged": 0, "nested": 0, "main": 0}
    taken, unknown = set(), []
    for key in keys:
        new = key
        m = None
        if not _TEXT_ENCODER.match(key):
            m = _DOTTED.match(key) or _KOHYA.match(key)
            if m is None and (_BLOCK_FLAT if _FLAT.match(key) else _BLOCK_DOTTED).search(key):
                if _NESTED.match(key):
                    plan["nested"] += 1
                else:
                    unknown.append(key)
        if m:
            stack = _lora_stack(m[1], block_map)
            if stack is None:
                unknown.append(key)
                continue
            i, info = int(m[2]), block_map[stack]
            if i >= info["original"]:
                raise ValueError(f"{key}: block {i}, but the original model has {info['original']} {stack} "
                                 "(is this LoRA for another model?)")
            plan["main"] += 1
            if i not in info["kept"]:
                plan["removed"] += 1
                continue
            n = info["kept"].index(i)
            if n != i:
                new = f"{key[:m.start(2)]}{n}{key[m.end(2):]}"
        if new in taken:
            raise ValueError(f"two LoRA tensors would be named {new}")
        taken.add(new)
        plan["keys"][key] = new
        plan["renumbered" if new != key else "unchanged"] += 1
    if unknown:
        raise ValueError(f"{len(unknown)} LoRA keys carry a block number that cannot be placed on this model's "
                         f"stacks ({', '.join(block_map)}), for example: {', '.join(unknown[:3])}")
    return plan


def remap_lora(lora_path, out_path, block_map: dict, *, progress=print) -> dict:
    """Write a copy of a LoRA renumbered to a pruned model's ``block_map``."""
    lora_path, out_path = Path(lora_path), Path(out_path)
    block_map = _check_map(block_map)
    infos, meta, data_start = _read(lora_path)
    if "mqo_block_map" in meta:
        raise ValueError(f"{lora_path} was already renumbered (it has mqo_block_map); use the original LoRA")
    plan = _plan_lora(infos, block_map)
    res = {"out": None, "renumbered": plan["renumbered"], "removed": plan["removed"],
           "unchanged": plan["unchanged"], "notes": []}
    if plan["nested"]:
        res["notes"].append(f"{plan['nested']} tensors belong to inner block stacks, which are never removed")
    if not plan["main"]:
        res["notes"].append("this LoRA touches no main block: nothing written, use it as it is")
        return res
    if not plan["keys"]:
        res["notes"].append("every tensor of this LoRA belongs to removed blocks: it does nothing on this model")
    meta = dict(meta, mqo_version=__version__, mqo_block_map=json.dumps(block_map, separators=(",", ":")))
    _write(lora_path, out_path, [(new, infos[old]) for old, new in plan["keys"].items()], meta, data_start,
           progress=progress)
    res["out"] = str(out_path)
    return res


# --- command line -------------------------------------------------------------------------------
_progress = functools.partial(print, file=sys.stderr)


def _cmd_list(args) -> int:
    stacks = find_stacks(_read(args.model)[0])
    if args.json:
        print(json.dumps(stacks, indent=2))
        return 0
    if not stacks:
        print("no block stacks found")
    for s in stacks:
        print(f"{s['name']:28s} {s['count']:4d} blocks  {s['bytes'] / s['count'] / 1e6:9.1f} MB per block  "
              f"{s['bytes'] / 1e6:10.1f} MB total")
    return 0


def _cmd_prune(args) -> int:
    drop = parse_drop(args.drop, find_stacks(_read(args.model)[0]))
    res = prune_model(args.model, args.out, drop, progress=_progress)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_lora(args) -> int:
    block_map = read_block_map(args.model)
    if block_map is None:
        raise ValueError(f"{args.model} has no mqo_block_map: it is not a model written by 'blocks prune'")
    if args.out and len(args.lora) > 1:
        raise ValueError("--out takes one LoRA; use --out-dir for several")
    results = []
    for path in map(Path, args.lora):
        out = Path(args.out) if args.out else Path(args.out_dir) / f"{path.stem}_pruned{path.suffix}"
        results.append(remap_lora(path, out, block_map, progress=_progress))
        _progress(f"[mqo] {path.name}: {results[-1]['out'] or 'nothing written'}")
    print(json.dumps(results[0] if len(results) == 1 else results, indent=2))
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    """Add the ``blocks`` command (``list``, ``prune``, ``lora``)."""
    p = sub.add_parser("blocks", help="remove transformer blocks from a model, and fit LoRAs to the result")
    cmds = p.add_subparsers(dest="blocks_cmd", required=True)

    s = cmds.add_parser("list", help="list the block stacks of a model")
    s.add_argument("model")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=_cmd_list)

    s = cmds.add_parser("prune", help="write a copy of a model without some blocks")
    s.add_argument("model")
    s.add_argument("--drop", action="append", required=True, metavar="SPEC",
                   help="blocks to remove, such as 'blocks:6-11,13' ('6-11,13' with a single stack)")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=_cmd_prune)

    s = cmds.add_parser("lora", help="renumber LoRAs to fit a pruned model")
    s.add_argument("lora", nargs="+")
    s.add_argument("--model", required=True, help="the pruned model")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", help="output file (one LoRA)")
    g.add_argument("--out-dir", help="output folder; files are named <stem>_pruned<ext>")
    s.set_defaults(fn=_cmd_lora)
