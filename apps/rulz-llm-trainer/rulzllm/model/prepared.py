"""The prepared base: a quantized model saved once, loaded directly next time (plan 5.4).

Quantizing an 8B model on the CPU takes a while and needs the bf16 weights in RAM; after the first time, the quantized
model (int8 / nvfp4 decoder Linears plus the embeddings, norms and head in the load dtype) is saved here and loaded
as it is.

Layout of a prepared folder (default `<model folder or its HF cache folder>/.rulz_prepared/<base_format>`):

    model-00001-of-0000N.safetensors   every parameter and buffer of the model (non-persistent buffers too, such as
                                       the rotary tables, so the model needs no re-initialisation), shards up to 2 GB
    config.json                        the loaded model's own config (the text config for Gemma 4)
    manifest.json                      written last: format, quant module version and hash, base format, dtype,
                                       min_dim, source (folder + sha256 of each source shard, or hub repo + revision),
                                       the quantized modules, tied aliases, and the sha256 of each written shard

Every load checks every shard's sha256 against the manifest and refuses with the shard's name on a mismatch: this PC
once had RAM that silently corrupted large files (fixed 2026-12-01). A folder is written under a temporary name and
renamed into place whole, so a crash never leaves a half-written prepared base under the real name; the temporary
folder a crash leaves is removed by a later load (remove_leftovers). Only a folder that is empty or holds nothing but
a prepared base is ever replaced (not_replaceable): model.prepared_dir may name any folder of the user's.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from rulzllm import keep
from rulzllm.common import quant
from rulzllm.source import Source

FORMAT = "rulz-llm-prepared-base/1"
FORMAT_PREFIX = FORMAT.partition("/")[0] + "/"  # of every version
MANIFEST = "manifest.json"
_OWN_FILE = re.compile(r"config\.json|manifest\.json|model-\d{5}-of-\d{5}\.safetensors")  # all that save writes
SHARD_BYTES = 2 * 1000 ** 3  # "up to 2 GB" per shard
HASH_WORKERS = 4  # files hashed at a time (sha256_files)
_COMMON = Path(quant.__file__).resolve().parent


class PreparedBaseError(RuntimeError):
    """A prepared base that cannot be used (a shard that fails its sha256, a tensor the model does not have, ...)."""


# --------------------------------------------------------------------------------------------------- hashing helpers
def sha256_file(path: Path) -> str:
    with open(path, "rb", buffering=0) as f:  # (file_digest reads into one buffer)
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha256_files(paths) -> Iterator[str]:
    """sha256_file of every path, in order as they come (an unreadable file raises at its turn), up to HASH_WORKERS files at a time (hashing releases the GIL): one core
    hashes slower than an SSD reads, and a base is several shards of gigabytes each."""
    paths = list(paths)
    workers = min(HASH_WORKERS, len(paths), os.cpu_count() or 1)
    if workers < 2:
        yield from map(sha256_file, paths)
        return
    pool = ThreadPoolExecutor(workers)
    try:
        yield from pool.map(sha256_file, paths)
    finally:
        pool.shutdown(cancel_futures=True)


def _sha256_text_file(path: Path) -> str:
    """sha256 with line endings normalised to LF (a checkout's autocrlf must not count as a change)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def quant_identity() -> dict:
    """Which quantization code made the tensors: rulzllm/common/quant.py's hash and its RulZ AI Trainer version."""
    version = None
    try:
        copied = json.loads((_COMMON / "COPIED.json").read_text(encoding="utf-8"))
        version = next((e.get("source_version") for e in copied if e.get("file", "").endswith("quant.py")), None)
    except (OSError, ValueError):
        pass
    return {"module": "rulzllm.common.quant", "source_version": version,
            "sha256": _sha256_text_file(_COMMON / "quant.py")}


def source_shards(src: Source) -> list[Path]:
    """The weight files: the safetensors shards, or the pytorch_model*.bin ones from_pretrained reads without any."""
    return sorted(src.path.glob("*.safetensors")) or sorted(src.path.glob("pytorch_model*.bin"))


def source_identity(src: Source, *, with_sha256: bool) -> dict:
    """The source of the weights. Local folder: every shard's size and mtime (cheap, compared on each load) and,
    with `with_sha256` (once, when preparing), its sha256. Hub repo: repo id and revision (the snapshot commit)."""
    cfg = src.path / "config.json"
    out: dict = {"path": str(src.path), "config_sha256": sha256_file(cfg) if cfg.is_file() else None}
    if src.is_hub:
        out.update(kind="hub", repo=src.repo_id, revision=src.revision)
        return out
    shards = {}
    files = source_shards(src)
    for p in files:
        st = p.stat()
        shards[p.name] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    if with_sha256:
        for p, sha in zip(files, sha256_files(files)):
            shards[p.name]["sha256"] = sha
    out.update(kind="local", shards=shards)
    return out


def default_dir(src: Source, base_format: str) -> Path:
    root = src.cache_root if src.is_hub and src.cache_root is not None else src.path
    return root / ".rulz_prepared" / base_format


def wanted(src: Source, *, base_format: str, dtype: torch.dtype, min_dim: int) -> dict:
    """What a usable prepared base must say about itself for this load."""
    return {"format": FORMAT, "base_format": base_format, "dtype": _dtype_name(dtype), "min_dim": int(min_dim),
            "quant": quant_identity(), "source": source_identity(src, with_sha256=False)}


def mismatch(manifest: dict, want: dict) -> str | None:
    """Why `manifest` does not fit `want` (None when it does). The source path itself is not compared: a moved
    folder with the same shards (names, sizes, mtimes) or the same hub revision is the same source."""
    for key in ("format", "base_format", "dtype", "min_dim"):
        if manifest.get(key) != want[key]:
            return f"{key} is {manifest.get(key)!r}, this run needs {want[key]!r}"
    if (manifest.get("quant") or {}).get("sha256") != want["quant"]["sha256"]:
        return "made by another version of rulzllm/common/quant.py"
    have, need = manifest.get("source") or {}, want["source"]
    if have.get("kind") != need["kind"] or have.get("config_sha256") != need["config_sha256"]:
        return "the source model's config.json differs"
    if need["kind"] == "hub":
        if (have.get("repo"), have.get("revision")) != (need["repo"], need["revision"]):
            return f"made from {have.get('repo')}@{have.get('revision')}, the model is now at {need['revision']}"
        return None
    old = {k: (v.get("size"), v.get("mtime_ns")) for k, v in (have.get("shards") or {}).items()}
    new = {k: (v["size"], v["mtime_ns"]) for k, v in need["shards"].items()}
    if old != new:
        return "the source model's weight files changed (names, sizes or modification times)"
    return None


def read_manifest(folder: Path) -> dict | None:
    p = Path(folder) / MANIFEST
    if not p.is_file():
        return None
    try:
        manifest = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return manifest if isinstance(manifest, dict) else None


def not_replaceable(folder: Path, source: Path | None = None) -> str | None:
    """Why `folder` must not be replaced by a prepared base (None when it may be): only a folder that does not exist,
    is empty, or holds a prepared base's files and nothing else is ours to delete. A manifest that cannot be read
    (a damaged prepared base) counts as ours when only a prepared base's file names are there. `source`: the folder
    of the original weights, which is never replaced, nor a folder it is in."""
    folder = Path(folder)
    if source is not None and Path(source).resolve().is_relative_to(folder.resolve()):
        return "it is the source model's folder, or contains it"
    if not folder.exists():
        return None
    if not folder.is_dir():
        return "it is a file"
    try:
        entries = sorted(folder.iterdir())
        other = [p.name for p in entries if not (_OWN_FILE.fullmatch(p.name) and p.is_file())]
    except OSError as e:
        return f"it cannot be listed ({e})"
    if not entries:
        return None
    if other:
        return f"it holds other files ({', '.join(other[:5])}{' ...' if len(other) > 5 else ''})"
    if folder / MANIFEST not in entries:
        return f"it has no {MANIFEST} of a prepared base"
    try:
        manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict) or not str(manifest.get("format")).startswith(FORMAT_PREFIX):
        return f"its {MANIFEST} is not a prepared base's"
    return None


def check_replaceable(folder: Path, source: Path | None = None) -> None:
    """PreparedBaseError (not an OSError, which load() takes for a failed write) when `folder` is not ours to
    replace."""
    why = not_replaceable(folder, source)
    if why is not None:
        raise PreparedBaseError(f"the prepared base cannot be written to {folder}: {why}. Writing it would delete "
                                f"what is there. Set model.prepared_dir to a new or empty folder, or move the other "
                                f"files out of this one.")


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


# ------------------------------------------------------------------------------------------------------- saving
def _collect(model: nn.Module) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """({name: tensor} of every parameter and buffer, each object once; {alias name: canonical name}) for tensors
    reachable under several names (a tied lm_head is the embedding's Parameter)."""
    tensors: dict[str, torch.Tensor] = {}
    aliases: dict[str, str] = {}
    first: dict[int, str] = {}
    named = list(model.named_parameters(remove_duplicate=False)) + list(model.named_buffers(remove_duplicate=False))
    for name, t in named:
        if t is None:
            continue
        if id(t) in first:
            aliases[name] = first[id(t)]
            continue
        first[id(t)] = name
        tensors[name] = t
    return tensors, aliases


def _cpu_tensors(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Detached, contiguous CPU tensors; a tensor whose storage another one already uses is cloned (safetensors
    refuses shared storage within a file)."""
    out, seen = {}, set()
    for name, t in tensors.items():
        c = t.detach().to("cpu").contiguous()
        key = (c.untyped_storage().data_ptr(), c.untyped_storage().nbytes()) if c.numel() else None
        if key is not None and key in seen:
            c = c.clone()
        elif key is not None:
            seen.add(key)
        out[name] = c
    return out


def _plan_shards(tensors: dict[str, torch.Tensor], limit: int) -> list[list[str]]:
    shards: list[list[str]] = [[]]
    size = 0
    for name, t in tensors.items():
        n = t.numel() * t.element_size()
        if shards[-1] and size + n > limit:
            shards.append([])
            size = 0
        shards[-1].append(name)
        size += n
    return shards


def save(model: nn.Module, folder: Path, header: dict, *, log=None, shard_bytes: int = SHARD_BYTES) -> dict:
    """Write `model` as a prepared base into `folder` (replacing what is there). `header` holds the identity keys
    (format, base_format, dtype, min_dim, quant, source with sha256s). Returns the manifest."""
    folder = Path(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    tag = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
    tmp = folder.parent / f".{folder.name}.tmp-{tag}"
    tmp.mkdir()
    try:
        tensors, aliases = _collect(model)
        cpu = _cpu_tensors(tensors)
        plan = _plan_shards(cpu, shard_bytes)
        where = {}
        files = [f"model-{i:05d}-of-{len(plan):05d}.safetensors" for i in range(1, len(plan) + 1)]
        for fname, names in zip(files, plan):
            save_file({n: cpu[n] for n in names}, str(tmp / fname), metadata={"format": "pt"})
            where.update({n: fname for n in names})
        shards = {fname: {"sha256": sha, "size": (tmp / fname).stat().st_size}
                  for fname, sha in zip(files, sha256_files(tmp / f for f in files))}
        model.config.save_pretrained(tmp)
        quantized = {n: {"fmt": m.fmt, "orig_shape": list(m.orig_shape), "group": int(m.group),
                         "bias": m.bias is not None}
                     for n, m in model.named_modules() if isinstance(m, quant.QuantLinear)}
        manifest = dict(header)
        manifest.update(created=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                        model_class=type(model).__name__, quantized=quantized, aliases=aliases, tensors=where,
                        shards=shards)
        with open(tmp / MANIFEST, "w", encoding="utf-8") as f:  # last: a folder without it is never used
            json.dump(manifest, f, indent=1, sort_keys=True)
            f.write("\n")
        _swap_into_place(tmp, folder)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if log is not None:
        total = sum(s["size"] for s in shards.values())
        log.info("Prepared base saved: %s (%d shards, %.2f GB)", folder, len(shards), total / 1e9)
    return manifest


def _swap_into_place(tmp: Path, folder: Path) -> None:
    """Rename the finished temporary folder to `folder`; an older prepared base there is moved aside first and
    deleted after (Windows cannot rename a folder onto an existing one). Both renames wait for a program that still
    has a file open (a virus scanner reading the new shards): giving up means quantizing the whole model again."""
    check_replaceable(folder)  # again: quantizing took minutes, and nothing else may be deleted
    old = None
    if folder.exists():
        old = folder.parent / f".{folder.name}.old-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        keep.replace(folder, old, tries=keep.LARGE_TRIES)
    try:
        keep.replace(tmp, folder, tries=keep.LARGE_TRIES)
    except BaseException:  # also Ctrl+C during the wait
        if old is not None:
            with contextlib.suppress(OSError):
                os.replace(old, folder)
        raise
    if old is not None:
        _delete_base(old)


def _delete_base(folder: Path) -> None:
    """Delete a folder not_replaceable() let through: its files (it has no subfolders), the manifest last, so that
    what an interruption or a locked file leaves is still recognised as ours by remove_leftovers."""
    try:
        for p in sorted(folder.iterdir(), key=lambda p: p.name == MANIFEST):
            p.unlink()
        folder.rmdir()
    except OSError:
        pass


def remove_leftovers(folder: Path, *, log=None) -> None:
    """Delete the .<name>.tmp-<pid>-<hex> and .<name>.old-<pid>-<hex> folders that a killed save of `folder` left
    beside it (several GB each). One whose process still runs is in use. An .old- folder goes only when it holds a
    prepared base alone: earlier versions moved whatever was at model.prepared_dir there."""
    try:
        import psutil
    except ImportError:
        return
    folder = Path(folder)
    name = re.compile(re.escape(f".{folder.name}.") + r"(tmp|old)-(\d{1,9})-[0-9a-f]{8}", re.ASCII)
    try:
        found = [(p, m) for p in folder.parent.iterdir() if (m := name.fullmatch(p.name))]
    except OSError:
        return
    for p, m in found:
        if p.is_symlink() or not p.is_dir() or psutil.pid_exists(int(m[2])):
            continue
        if m[1] == "tmp":
            shutil.rmtree(p, ignore_errors=True)
        elif not_replaceable(p) is None:
            _delete_base(p)
        if log is not None and not p.exists():
            log.info("Removed %s, left by an interrupted save of the prepared base", p)


# ------------------------------------------------------------------------------------------------------- loading
def verify_shards(folder: Path, manifest: dict) -> None:
    """sha256 of every shard against the manifest; PreparedBaseError naming the first shard that differs."""
    folder = Path(folder)
    shards = sorted((manifest.get("shards") or {}).items())
    missing = next((i for i, (fname, _) in enumerate(shards) if not (folder / fname).is_file()), None)
    there = shards[:missing]  # (a damaged shard before the missing one is named first)
    for (fname, meta), got in zip(there, sha256_files(folder / fname for fname, _ in there)):
        if got != meta.get("sha256"):
            raise PreparedBaseError(
                f"prepared base {folder}: shard {fname} fails its sha256 check (manifest {meta.get('sha256')}, file "
                f"{got}). The file is damaged; delete {folder} so the base is prepared again from the original.")
    if missing is not None:
        raise PreparedBaseError(f"prepared base {folder}: shard {shards[missing][0]} is missing; "
                                f"delete {folder} so the base is prepared again from the original.")


def build_skeleton(folder: Path, manifest: dict, dtype: torch.dtype) -> nn.Module:
    """The model class of the manifest built on the meta device from the saved config (no memory, no init)."""
    import transformers
    from transformers import AutoConfig

    try:
        config = AutoConfig.from_pretrained(folder)
    except (OSError, ValueError) as e:
        raise PreparedBaseError(f"prepared base {folder}: its config.json cannot be read ({e}); delete {folder} so the "
                                f"base is prepared again from the original.") from e
    cls = getattr(transformers, manifest["model_class"])
    with torch.device("meta"):
        return cls._from_config(config, dtype=dtype)


def _assign(model: nn.Module, name: str, t: torch.Tensor) -> None:
    mod_name, _, attr = name.rpartition(".")
    try:
        mod = model.get_submodule(mod_name) if mod_name else model
    except AttributeError:
        raise PreparedBaseError(f"prepared base tensor {name}: the model has no module {mod_name!r}") from None
    if attr in mod._parameters:
        mod._parameters[attr] = nn.Parameter(t, requires_grad=False)
    elif attr in mod._buffers:
        mod._buffers[attr] = t
    else:
        raise PreparedBaseError(f"prepared base tensor {name}: {type(mod).__name__} has no parameter or buffer {attr}")


def meta_tensors(model: nn.Module) -> list[str]:
    """Parameters, buffers and plain tensor attributes still on the meta device (nothing may be left there)."""
    out = [n for n, t in list(model.named_parameters(remove_duplicate=False))
           + list(model.named_buffers(remove_duplicate=False)) if t is not None and t.device.type == "meta"]
    for mn, m in model.named_modules():
        for k, v in vars(m).items():
            if isinstance(v, torch.Tensor) and v.device.type == "meta" and k not in m._parameters \
                    and k not in m._buffers:
                out.append(f"{mn}.{k}" if mn else k)
    return out


def load(folder: Path, manifest: dict, dtype: torch.dtype, *, log=None) -> nn.Module:
    """Verify every shard, then build the model on the meta device and give every parameter and buffer its saved
    tensor (on the CPU). Quantized Linears are rebuilt as QuantLinear from their saved codes and scales."""
    folder = Path(folder)
    verify_shards(folder, manifest)
    state: dict[str, torch.Tensor] = {}
    for fname in sorted(manifest["shards"]):
        with safe_open(str(folder / fname), "pt") as f:
            for k in f.keys():
                state[k] = f.get_tensor(k)
    model = build_skeleton(folder, manifest, dtype)
    for name, q in sorted(manifest.get("quantized", {}).items()):
        try:
            qdata, scale = state.pop(f"{name}.qdata"), state.pop(f"{name}.scale")
            scale2 = state.pop(f"{name}.scale2")
        except KeyError as e:
            raise PreparedBaseError(f"prepared base {folder}: quantized module {name} lacks tensor {e}") from None
        bias = state.pop(f"{name}.bias", None)
        qw = quant.QuantWeight(q["fmt"], qdata, scale, scale2 if scale2.numel() else None, tuple(q["orig_shape"]),
                               int(q["group"]))
        ql = quant.QuantLinear(qw, bias, dtype)
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, ql)
    for name, t in state.items():
        _assign(model, name, t)
    for alias, canonical in sorted((manifest.get("aliases") or {}).items()):
        cmod, _, cattr = canonical.rpartition(".")
        src_mod = model.get_submodule(cmod) if cmod else model
        tensor = src_mod._parameters.get(cattr) if cattr in src_mod._parameters else src_mod._buffers.get(cattr)
        amod, _, aattr = alias.rpartition(".")
        dst = model.get_submodule(amod) if amod else model
        if aattr in dst._parameters:
            dst._parameters[aattr] = tensor
        else:
            dst._buffers[aattr] = tensor
    left = meta_tensors(model)
    if left:
        raise PreparedBaseError(f"prepared base {folder} does not cover {len(left)} tensors of "
                                f"{manifest['model_class']}: {', '.join(left[:10])}")
    if log is not None:
        log.info("Loaded prepared base %s (%d quantized Linears, %d shards checked)", folder,
                 len(manifest.get("quantized", {})), len(manifest["shards"]))
    return model
