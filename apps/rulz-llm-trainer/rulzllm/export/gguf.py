"""GGUF export: find llama.cpp, convert a PEFT adapter to a GGUF adapter, convert the base once for the logits check.

llama.cpp's converters are run as subprocesses (never imported). The adapter conversion is f32 and exact: the checks
in the M0 matrix (`_research/llm-trainer-m0-contract.md` section 2) say which adapters convert faithfully and which
break silently or loudly. `check_adapter` refuses the breaking ones with a plain message BEFORE the converter runs,
because rsLoRA left as rsLoRA converts without an error and is 8.6 nats wrong.

Rules shared by every file written here: written as `<name>.part` then renamed, and an existing file is never
overwritten (the new file gets `-2`, `-3`, ...).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from rulzllm import keep

FALLBACK_LLAMA_CPP = Path(r"C:\coding\llama.cpp")
# install.bat / install.sh clone llama.cpp's converter scripts (pinned commit) here; module-level so tests can repoint it
APP_LLAMA_CPP: Path | None = Path(__file__).resolve().parents[2] / "llama.cpp"
SUITE_SETTINGS_DIRNAME = "RulZ LLM Suite"
CONVERT_HF = "convert_hf_to_gguf.py"
CONVERT_LORA = "convert_lora_to_gguf.py"
# Under a llama.cpp checkout or an engine folder: where binaries usually are (checked in this order).
BIN_SUBDIRS = ("", "bin", "build/bin/Release", "build/bin", "build-cpu/bin/Release", "build-cpu/bin")
# Base models smaller than this are converted as f32 (tiny test models), real ones as f16.
F32_BASE_LIMIT_BYTES = 1024 * 1024 * 1024


class ExportError(RuntimeError):
    """The export or the check could not run or failed (llama.cpp missing, converter error, not enough RAM)."""


class ExportRefused(ExportError):
    """The adapter is of a kind that cannot be exported to GGUF faithfully; the message says what to change."""


# ---------------------------------------------------------------------------------------------------------------
# llama.cpp discovery
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class LlamaCpp:
    """What was found of llama.cpp. `candidates` is the search order with where each came from."""

    candidates: list[tuple[str, Path]] = field(default_factory=list)  # (source, folder), in search order
    convert_hf: Path | None = None
    convert_lora: Path | None = None
    scripts_dir: Path | None = None

    def find_binary(self, name: str = "llama-perplexity") -> Path | None:
        """`name` in the first candidate that has it. The env value RULZ_LLAMA_PERPLEXITY wins for llama-perplexity.
        The check always runs with CUDA_VISIBLE_DEVICES=-1, so a CUDA build in an engine folder is used on the CPU."""
        if name == "llama-perplexity":
            env = os.environ.get("RULZ_LLAMA_PERPLEXITY")
            if env:
                return Path(env) if Path(env).is_file() else None
        for _src, folder in self.candidates:
            for sub in BIN_SUBDIRS:
                for ext in (".exe", ""):
                    p = folder / sub / f"{name}{ext}" if sub else folder / f"{name}{ext}"
                    if p.is_file():
                        return p
        found = shutil.which(name)
        return Path(found) if found else None

    def report(self) -> str:
        """One readable block: what was searched, what was found, what is missing."""
        lines = ["llama.cpp search (in order):"]
        for src, folder in self.candidates:
            lines.append(f"  {src}: {folder}" + ("" if folder.is_dir() else "  (not a folder)"))
        lines.append(f"  {CONVERT_LORA}: {self.convert_lora or 'MISSING'}")
        lines.append(f"  {CONVERT_HF}: {self.convert_hf or 'MISSING'}")
        perp = self.find_binary("llama-perplexity")
        lines.append(f"  llama-perplexity: {perp or 'MISSING'}")
        return "\n".join(lines)


def suite_settings_path(appdata: str | os.PathLike | None = None) -> Path:
    """LLM Suite keeps `settings.json` in its Electron userData folder, %APPDATA%/RulZ LLM Suite (productName)."""
    base = appdata if appdata is not None else os.environ.get("APPDATA")
    if not base:
        base = str(Path.home() / "AppData" / "Roaming")
    return Path(base) / SUITE_SETTINGS_DIRNAME / "settings.json"


def suite_engine_path(appdata: str | os.PathLike | None = None) -> Path | None:
    """The folder of `enginePath` from LLM Suite's settings file, or None when the file or key is missing or unreadable.
    LLM Suite takes the folder with llama-server.exe or the exe itself there."""
    p = suite_settings_path(appdata)
    try:
        value = json.loads(p.read_text(encoding="utf-8-sig")).get("enginePath")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(value, str) or not value.strip():
        return None
    engine = Path(value)
    return engine.parent if engine.suffix.lower() == ".exe" or engine.is_file() else engine


_DEFAULT = object()


def find_llama_cpp(configured: str | os.PathLike | None = None, *,
                   appdata: str | os.PathLike | None = None,
                   fallback: str | os.PathLike | None | object = _DEFAULT) -> LlamaCpp:
    """Search order: `export.llama_cpp_dir` from the config, the converter checkout the installer puts in the app
    folder (`<app>/llama.cpp`), LLM Suite's `enginePath`, then `C:\\coding\\llama.cpp`. The converter scripts come
    from the first folder that has them (a llama.cpp checkout; an engine folder of release binaries has none). Never
    raises: `LlamaCpp.report()` says what is missing."""
    found = LlamaCpp()
    if fallback is _DEFAULT:
        fallback = FALLBACK_LLAMA_CPP  # looked up now, so a test can point it elsewhere
    if configured:
        found.candidates.append(("config export.llama_cpp_dir", Path(configured)))
    app_clone = APP_LLAMA_CPP
    if app_clone is not None and app_clone.is_dir():
        found.candidates.append(("app llama.cpp (installer)", app_clone))
    engine = suite_engine_path(appdata)
    if engine is not None:
        found.candidates.append(("LLM Suite enginePath", engine))
    if fallback:
        found.candidates.append(("fallback", Path(fallback)))
    for _src, folder in found.candidates:
        lora, hf = folder / CONVERT_LORA, folder / CONVERT_HF
        if lora.is_file() and hf.is_file():
            found.convert_lora, found.convert_hf, found.scripts_dir = lora, hf, folder
            break
    if found.scripts_dir is None:  # a folder with only one of them still serves that one
        for _src, folder in found.candidates:
            if found.convert_lora is None and (folder / CONVERT_LORA).is_file():
                found.convert_lora = folder / CONVERT_LORA
            if found.convert_hf is None and (folder / CONVERT_HF).is_file():
                found.convert_hf = folder / CONVERT_HF
    return found


# ---------------------------------------------------------------------------------------------------------------
# file helpers
# ---------------------------------------------------------------------------------------------------------------

def unique_path(path: str | os.PathLike) -> Path:
    """`path` itself when free, else `stem-2.suffix`, `stem-3.suffix`, ... (never overwrite)."""
    path = Path(path)
    if not path.exists():
        return path
    n = 2
    while True:
        cand = path.with_name(f"{path.stem}-{n}{path.suffix}")
        if not cand.exists():
            return cand
        n += 1


def _env() -> dict:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"  # the converters never need a GPU
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def own_process_group() -> dict:
    """subprocess.run kwargs that start the child in its own process group, so a console Ctrl+C aimed at the trainer
    does not kill an export that must finish first (Windows: CREATE_NEW_PROCESS_GROUP, POSIX: a new session)."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _run_converter(cmd: list[str], part: Path, final: Path, what: str, timeout: int, *,
                   shared: bool = False) -> Path:
    """Run `cmd` writing `part`; on success rename it to `final`, else delete it and raise with the log tail. `shared`: a
    `final` that another process made meanwhile is the same file, and is used (it may be open there)."""
    if part.exists():
        part.unlink()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=_env(),
                           timeout=timeout, **own_process_group())
    except BaseException as e:  # also Ctrl+C: no later conversion uses this name again
        part.unlink(missing_ok=True)
        if isinstance(e, subprocess.TimeoutExpired):
            raise ExportError(f"{what}: the converter did not finish within {timeout} s") from e
        raise
    if p.returncode != 0 or not part.is_file():
        tail = "\n".join(((p.stdout or "") + (p.stderr or "")).splitlines()[-25:])
        part.unlink(missing_ok=True)
        raise ExportError(f"{what}: the converter failed (exit {p.returncode}):\n{tail}")
    if shared and final.is_file():
        part.unlink(missing_ok=True)
        return final
    try:  # (a virus scanner can still be reading the new file, on Windows)
        keep.replace(part, final, tries=keep.LARGE_TRIES)
    except BaseException:  # also Ctrl+C during the wait
        with contextlib.suppress(OSError):
            part.unlink()
        raise
    return final


# ---------------------------------------------------------------------------------------------------------------
# adapter checks (before the converter runs)
# ---------------------------------------------------------------------------------------------------------------

def _tied_embeddings(base_path: Path) -> bool:
    """tie_word_embeddings of the base (top level or text_config), by reading config.json; the transformers
    default is used when the key is absent."""
    cfg_path = Path(base_path) / "config.json"
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    for d in (raw, raw.get("text_config") or {}):
        if "tie_word_embeddings" in d:
            return bool(d["tie_word_embeddings"])
    try:
        from transformers import AutoConfig

        c = AutoConfig.from_pretrained(str(base_path))
        c = c.get_text_config() if hasattr(c, "get_text_config") else c
        return bool(getattr(c, "tie_word_embeddings", False))
    except Exception:  # noqa: BLE001  unknown architecture: do not guess "tied"
        return False


def safetensors_header(path: str | os.PathLike) -> dict:
    """The header of a .safetensors file without its metadata: {tensor name: {dtype, shape, ...}} (no tensor is read).
    ExportError for a file that is cut short or is not one (a git-lfs pointer): its first bytes give any length."""
    path = Path(path)
    try:
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            if n > path.stat().st_size:
                raise ValueError
            header = json.loads(f.read(n).decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError
    except (struct.error, ValueError):
        raise ExportError(f"{path} is damaged or incomplete (not a whole .safetensors file)") from None
    return {k: v for k, v in header.items() if k != "__metadata__"}


def _safetensors_keys(path: Path) -> list[str]:
    return list(safetensors_header(path))


def check_adapter(peft_dir: str | os.PathLike, base_path: str | os.PathLike) -> dict:
    """Refuse (ExportRefused, plain message) an adapter the converter cannot carry; return its adapter_config.

    Refused: DoRA, LoKr/LoHa/other non-LoRA kinds (they must be merged or folded by save_peft first), rsLoRA that is
    not folded (`use_rslora: true`), `alpha_pattern` (the converter ignores it), tensors that are not LoRA factors,
    and lm_head / embedding LoRA on a tied base (llama.cpp refuses or crashes)."""
    peft_dir = Path(peft_dir)
    cfg_file = peft_dir / "adapter_config.json"
    weights = peft_dir / "adapter_model.safetensors"
    if not cfg_file.is_file() or not weights.is_file():
        raise ExportError(f"{peft_dir} is not a PEFT adapter folder (needs adapter_config.json and "
                          f"adapter_model.safetensors)")
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    kind = str(cfg.get("peft_type", "LORA")).upper()
    if kind != "LORA":
        raise ExportRefused(f"This adapter is {kind}, which llama.cpp cannot load as a GGUF adapter. Merge it into "
                            f"the base weights, or export a plain LoRA.")
    if cfg.get("use_dora"):
        raise ExportRefused("This adapter uses DoRA, which the llama.cpp converter does not support. Merge it into "
                            "the base weights instead.")
    if cfg.get("use_rslora"):
        raise ExportRefused("This adapter is rsLoRA (use_rslora: true). The converter ignores that flag and writes "
                            "an adapter that is wrong by several nats. Fold the rsLoRA scale into lora_B and save "
                            "it as plain LoRA first (save_peft does this).")
    if cfg.get("lora_bias"):
        raise ExportRefused("This adapter has LoRA bias terms (lora_bias: true); the llama.cpp converter cannot "
                            "write them. Train without lora_bias.")
    if cfg.get("alpha_pattern"):
        raise ExportRefused("This adapter has an alpha_pattern; the llama.cpp converter ignores it and would scale "
                            "some layers wrongly. Fold the per-layer scale into lora_B first.")
    keys = _safetensors_keys(weights)
    if not keys:
        raise ExportRefused("The adapter has no tensors.")
    head_keys = [k for k in keys if "lm_head" in k or "embed_tokens" in k]
    if head_keys and _tied_embeddings(Path(base_path)):
        raise ExportRefused("The adapter targets lm_head or the embedding, but this base ties them together "
                            "(tie_word_embeddings). llama.cpp refuses or crashes on such an adapter. Train without "
                            "those targets.")
    bias = [k for k in keys if k.endswith(".bias")]
    if bias:
        raise ExportRefused(f"The adapter holds bias tensors (for example {bias[0]!r}); the llama.cpp converter "
                            f"cannot write them. Train without lora_bias.")
    strange = [k for k in keys if ".lora_A." not in k and ".lora_B." not in k]
    if strange:
        raise ExportRefused("The adapter holds tensors that are not LoRA factors (for example "
                            f"{strange[0]!r}); the converter cannot write those. Export the LoRA factors only.")
    return cfg


# ---------------------------------------------------------------------------------------------------------------
# to_gguf
# ---------------------------------------------------------------------------------------------------------------

def to_gguf(peft_dir, base_path, out_path, *, llama_cpp_dir=None, appdata=None, timeout: int = 900) -> Path:
    """Convert the PEFT folder `peft_dir` to an f32 GGUF adapter and return its path.

    `base_path` is the HF folder of the base the adapter was trained on (config + tokenizer; the converter reads the
    architecture and tensor names from it). `llama_cpp_dir` is `export.llama_cpp_dir` (None: LLM Suite's engine path,
    then C:\\coding\\llama.cpp). The result is written as `.part` and renamed; an existing `out_path` is never
    overwritten (the file becomes `<stem>-2.gguf`). Raises ExportRefused for adapters that cannot be exported and
    ExportError when llama.cpp or the converter is missing or fails."""
    peft_dir, base_path = Path(peft_dir), Path(base_path)
    check_adapter(peft_dir, base_path)
    lc = find_llama_cpp(llama_cpp_dir, appdata=appdata)
    if lc.convert_lora is None:
        raise ExportError(f"{CONVERT_LORA} not found.\n{lc.report()}")
    final = unique_path(out_path)
    final.parent.mkdir(parents=True, exist_ok=True)
    part = final.with_name(final.name + ".part")
    cmd = [sys.executable, str(lc.convert_lora), str(peft_dir), "--base", str(base_path), "--outfile", str(part),
           "--outtype", "f32"]
    return _run_converter(cmd, part, final, "GGUF adapter", timeout)


# ---------------------------------------------------------------------------------------------------------------
# base GGUF for the check (converted once, cached)
# ---------------------------------------------------------------------------------------------------------------

def default_cache_dir() -> Path:
    """Where converted base GGUFs are kept: env RULZ_LLM_TRAINER_CACHE, else %LOCALAPPDATA%/RulZ LLM Trainer."""
    env = os.environ.get("RULZ_LLM_TRAINER_CACHE")
    if env:
        return Path(env) / "gguf-base"
    root = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".cache")
    return Path(root) / "RulZ LLM Trainer" / "gguf-base"


def weight_files(base_path: Path) -> list[Path]:
    """The base's weight files; a consolidated*.safetensors beside others is a second copy of the whole model
    (Mistral repos) and left out."""
    files = sorted(Path(base_path).glob("*.safetensors"))
    return [p for p in files if not p.name.startswith("consolidated")] or files


def base_weights_bytes(base_path: Path) -> int:
    return sum(p.stat().st_size for p in weight_files(base_path))


# Files the converter reads besides config and weights: the vocab and metadata it embeds in the GGUF.
TOKENIZER_FILE_NAMES = ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json", "merges.txt",
                        "vocab.txt", "added_tokens.json", "special_tokens_map.json", "generation_config.json",
                        "chat_template.jinja", "chat_template.json")


FINGERPRINT_SIDECAR = "fingerprints.json"
FINGERPRINT_SIDECAR_MAX = 200


def _sidecar_read(path: Path) -> dict[str, str]:
    try:
        entries = json.loads(path.read_text(encoding="utf-8")).get("entries")
    except (OSError, ValueError, AttributeError):
        return {}
    if not isinstance(entries, dict):
        return {}
    return {k: v for k, v in entries.items() if isinstance(k, str) and isinstance(v, str)}


def _sidecar_write(path: Path, entries: dict[str, str]) -> None:
    """Best effort: a cache that cannot be written only costs the next call a full read."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{os.getpid()}.part")
        part.write_text(json.dumps({"version": 1, "entries": dict(list(entries.items())[-FINGERPRINT_SIDECAR_MAX:])}),
                        encoding="utf-8")
        os.replace(part, path)
    except OSError:
        pass


def base_fingerprint(base_path: str | os.PathLike, cache_dir: str | os.PathLike | None = None) -> str:
    """sha256 over config.json, every tokenizer / metadata file the converter reads (name and content) and every
    safetensors file (name and full content), 16 hex chars: the cache key. The conversion embeds the vocab and
    metadata, so a changed tokenizer or chat template must not reuse a cached GGUF. Reads the weights once (about
    a minute for 16 GB).

    With `cache_dir`, the result is remembered in `<cache_dir>/fingerprints.json` under the hash of everything read
    before the weights plus each weight file's name, size and modification time (ns); the same files then give the
    same string without reading the weights again. Never stored in the model folder (it may be read-only)."""
    base_path = Path(base_path)
    h = hashlib.sha256()
    cfg = base_path / "config.json"
    h.update(cfg.read_bytes() if cfg.is_file() else b"")
    for name in TOKENIZER_FILE_NAMES:
        f = base_path / name
        if f.is_file():
            h.update(b"|" + name.encode("utf-8") + b"|")
            h.update(f.read_bytes())
    weights = weight_files(base_path)
    key = None
    sidecar = Path(cache_dir) / FINGERPRINT_SIDECAR if cache_dir else None
    if sidecar is not None:
        try:
            stats = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in weights]
        except OSError:
            stats = None
        if stats is not None:
            key = hashlib.sha256(json.dumps([h.hexdigest(), stats]).encode("utf-8")).hexdigest()
            known = _sidecar_read(sidecar).get(key)
            if known:
                return known
    for p in weights:
        h.update(p.name.encode("utf-8"))
        with open(p, "rb") as f:
            while chunk := f.read(16 * 1024 * 1024):
                h.update(chunk)
    fingerprint = h.hexdigest()[:16]
    if sidecar is not None and key is not None:
        try:  # remember it only when the files did not change while they were read
            unchanged = stats == [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in weights]
        except OSError:
            unchanged = False
        if unchanged:
            entries = _sidecar_read(sidecar)
            entries.pop(key, None)
            entries[key] = fingerprint
            _sidecar_write(sidecar, entries)
    return fingerprint


BASE_CACHE_KEEP = 2  # base GGUFs kept in the cache (the most recently used); an 8B model's file is about 16 GB
STALE_PART_SECONDS = 6 * 3600  # a `.part` file younger than this may belong to a conversion running in another process
_log = logging.getLogger(__name__)
_CACHE_NAME = re.compile(r"^.+-[0-9a-f]{16}-[a-z0-9_]+\.gguf$")  # `<folder name>-<hash>-<outtype>.gguf`
_CACHE_PART = re.compile(r"^(.+\.gguf)(?:\.\d+-[0-9a-f]{8})?\.part$")  # (without the process: an earlier version's)


def _cache_files(cache: Path) -> tuple[list[Path], list[Path]]:
    """(the cached base GGUFs, the stale `.part` files) directly in `cache`; nothing else in the folder is ours."""
    gguf, stale = [], []
    try:
        entries = list(cache.iterdir())
    except OSError:
        return gguf, stale
    for p in entries:
        try:
            if not p.is_file():
                continue
            if _CACHE_NAME.match(p.name):
                gguf.append(p)
            elif (m := _CACHE_PART.match(p.name)) and _CACHE_NAME.match(m[1]) \
                    and time.time() - p.stat().st_mtime > STALE_PART_SECONDS:
                stale.append(p)
        except OSError:
            continue
    return gguf, stale


def _delete(files: list[Path]) -> tuple[int, int]:
    """Delete `files`; one that cannot be deleted (locked, no permission) is logged and skipped. (count, bytes) deleted."""
    n = freed = 0
    for p in files:
        try:
            size = p.stat().st_size
            p.unlink()
        except OSError as e:
            _log.warning("base GGUF cache: cannot delete %s: %s", p, e)
            continue
        n += 1
        freed += size
    return n, freed


def prune_base_cache(cache_dir: str | os.PathLike | None = None, keep_file: str | os.PathLike | None = None,
                     keep: int = BASE_CACHE_KEEP) -> None:
    """Keep the `keep` most recently used base GGUFs (by modification time, which base_gguf refreshes on every use);
    `keep_file` counts as one of them and is never deleted, and a file used in the last STALE_PART_SECONDS is not
    deleted either. Only files named like the cache's own, directly in the folder, are touched: not fingerprints.json,
    not subfolders, not a `.part` file a conversion may still be writing."""
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    files, stale = _cache_files(cache)
    keep_name = Path(keep_file).name if keep_file else None

    def used(p: Path) -> int:
        try:
            return p.stat().st_mtime_ns
        except OSError:
            return 0

    files.sort(key=lambda p: (p.name == keep_name, used(p)), reverse=True)  # keep_file is always among the kept
    # a file used in the last few hours may still be read by a logits check in another process (it opens the base GGUF
    # once for the base run and again for the adapter run): it waits for a later prune
    recent = time.time() - STALE_PART_SECONDS
    doomed = [p for p in files[max(keep, 0):] if p.name != keep_name and used(p) / 1e9 < recent]
    _delete(doomed + stale)


def cache_usage(cache_dir: str | os.PathLike | None = None) -> tuple[int, int]:
    """(number of cached base GGUFs and stale `.part` files a crashed conversion left, their total bytes)."""
    files, stale = _cache_files(Path(cache_dir) if cache_dir else default_cache_dir())
    files = files + stale
    total = 0
    for p in files:
        try:
            total += p.stat().st_size
        except OSError:
            pass
    return len(files), total


def clear_cache(cache_dir: str | os.PathLike | None = None) -> tuple[int, int]:
    """Delete every cached base GGUF and stale `.part` file; fingerprints.json stays. (files deleted, bytes freed); a
    file that could not be deleted (in use, locked) is still there: cache_usage() afterwards counts it."""
    files, stale = _cache_files(Path(cache_dir) if cache_dir else default_cache_dir())
    return _delete(files + stale)


def _used(final: Path, cache: Path) -> Path:
    """Mark `final` as just used and drop the least recently used files beyond BASE_CACHE_KEEP; never raises."""
    try:
        os.utime(final, None)
    except OSError:
        pass
    try:
        prune_base_cache(cache, final)
    except Exception as e:  # noqa: BLE001 - cleaning up must never fail an export
        _log.warning("base GGUF cache: cleanup failed: %s", e)
    return final


def base_gguf(base_path, *, llama_cpp_dir=None, cache_dir=None, appdata=None, outtype: str | None = None,
              timeout: int = 3600) -> Path:
    """The GGUF of the ORIGINAL unquantized base, converted once and reused. f16 for real models, f32 for tiny ones
    (`outtype` overrides). Cached as `<cache>/<folder name>-<hash>-<outtype>.gguf`. Only the BASE_CACHE_KEEP most
    recently used files stay: each call marks the file it returns as used and deletes the older ones."""
    base_path = Path(base_path)
    if not weight_files(base_path):
        raise ExportError(f"{base_path} holds no .safetensors weights: the logits check needs the original, "
                          f"unquantized base folder")
    outtype = outtype or ("f32" if base_weights_bytes(base_path) < F32_BASE_LIMIT_BYTES else "f16")
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    final = cache / f"{base_path.name}-{base_fingerprint(base_path, cache)}-{outtype}.gguf"
    if final.is_file():
        return _used(final, cache)
    lc = find_llama_cpp(llama_cpp_dir, appdata=appdata)
    if lc.convert_hf is None:
        raise ExportError(f"{CONVERT_HF} not found.\n{lc.report()}")
    cache.mkdir(parents=True, exist_ok=True)
    # a name of its own: another process may be converting the same base right now
    part = final.with_name(f"{final.name}.{os.getpid()}-{uuid.uuid4().hex[:8]}.part")
    cmd = [sys.executable, str(lc.convert_hf), str(base_path), "--outtype", outtype, "--outfile", str(part)]
    return _used(_run_converter(cmd, part, final, "base GGUF", timeout, shared=True), cache)


def gguf_tensors(path: str | os.PathLike) -> dict[str, tuple[int, ...]]:
    """{tensor name: shape in PyTorch order} of a GGUF file (gguf-py)."""
    from gguf import GGUFReader

    r = GGUFReader(str(path))
    return {t.name: tuple(int(x) for x in reversed(t.shape.tolist())) for t in r.tensors}
