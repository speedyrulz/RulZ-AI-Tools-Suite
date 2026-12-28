"""A cache of built datasets (M2 contract 3.4): a resume or a repeated run in the same job dir loads the samples
instead of rendering and tokenizing every row again (about 2.5 minutes for the RE data with the Qwen3-8B tokenizer).

    build = build_dataset(cfg.data, tokenizer, max_tokens=16384, cache_dir=job / "data_cache",
                          shared_dir=shared_folder())
    build.report["cache"]        # "hit" | "shared" | "miss" | "off" (no safe key for this tokenizer: built, not cached)
    build.report["cache_key"]    # the key (hit, shared and miss)

There are two folders. `cache_dir` (`<job>/data_cache/` for the trainer) belongs to one run and stays with it.
`shared_dir` (`prepared-data` beside the converted base models, system.cache_dir) is for the next check or run on the
same data in another job folder: it is looked into second ("shared"), and every build that was not found goes there,
also one that must not write into its job folder. It stays small by itself (prune_shared) and can be deleted at any
time. Two processes can use it at once: a file is written under a name of its own and then renamed, and the same data
gives the same arrays file, so either's JSON fits.

Files, per key in a cache folder:

    <key>.safetensors   the token arrays: input_ids and labels of every sample concatenated (int32), offsets (int64)
    <key>.json          everything else, written last: per sample its id, source, kind, task id, n_trained, cut and
                        split; the data report; the rows (rows.py); the fingerprint; the arrays file's sha256 and
                        size; and the sha256 of all of that (a flipped bit in the JSON is caught too)

Nothing in a cache file runs code when it is read: JSON and safetensors only (no pickle). A load checks the key, the
JSON's own sha256, the arrays' sha256, size and shapes, every sample's n_trained against its labels, and recomputes the
fingerprint from the loaded samples (rulzllm.data.fingerprint) against the stored one: any mismatch or read error
means the files are deleted and the dataset is built again and written anew, never trusted.

The key is a sha256 over
* the cache format, the data layer's code (sha256 of every rulzllm/data/*.py, line endings normalised, plus its
  FINGERPRINT_VERSION) and the transformers / tokenizers / jinja2 versions (the chat template renders through them);
* per configured source, in order: its configured kind, the path the build reads (resolved), and every file the build
  reads for it, by name and sha256: the JSONL / JSON file and the `pairs.jsonl` / `manifest.json` beside it (they
  decide `auto` detection and the Writing extras), or a text folder's .txt / .md files by their path inside it. The
  resolved path is part of the key, so the samples' `source` and the report's paths are always this machine's;
* the tokenizer: its class, special tokens and size, and every tokenizer file of its folder (tokenizer.json,
  tokenizer_config.json, special_tokens_map.json, added_tokens.json, vocab.*, merges.txt, *.model, *.tiktoken,
  chat_template.*, config.json) by name and sha256, and its own serialisation (backend_tokenizer.to_str()) when it
  has one (a vocab file the list does not name changes it too); one with neither is not cached ("off");
* the chat template text, the data config without the source paths and max_tokens;
* only for a run that continues from an earlier one: what the earlier runs trained and held out (history.py) and
  whether it takes only new samples.

Of a run's own folder the newest KEEP entries are kept; older ones are deleted when a new one is written. A cache that
cannot be written (a full disk, a locked file) is logged and skipped: the build is still returned.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import os
import re
import time
import uuid
from pathlib import Path

from .. import system
from ..keep import replace

CACHE_FORMAT = "rulzllm-data-cache-1"
CACHE_DIR = "data_cache"
KEEP = 3  # entries kept per cache folder of a run
SHARED_DIR = "prepared-data"
SHARED_KEEP, SHARED_BYTES, SHARED_DAYS = 8, 2 * 1024 ** 3, 14  # the limits of the shared folder (prune_shared)
SHARED_FILE = re.compile(r"[0-9a-f]{64}\.(json|safetensors)(\..+\.tmp)?")  # the only names touched in it
IGNORE = -100
REPLACE_TRIES = 6  # on Windows a reader (the WebUI's poll, a virus scan) can briefly lock a file
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                   "vocab.json", "vocab.txt", "merges.txt", "config.json")
TOKENIZER_GLOBS = ("*.model", "*.tiktoken", "chat_template.*")
SIDECARS = ("pairs.jsonl", "manifest.json")  # beside a JSONL source: `auto` detection and the Writing extras read them

log = logging.getLogger("rulzllm")


class CacheInvalid(ValueError):
    """A cache entry that fails a check (the message says which); it is rebuilt."""


# ------------------------------------------------------------------------------------------------ hashing
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(16 * 1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                                     default=str).encode("utf-8")).hexdigest()


def code_identity() -> dict:
    """The data layer's code and the template stack's versions: a change in any of them changes every key."""
    from . import FINGERPRINT_VERSION

    here = Path(__file__).resolve().parent
    code = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(here.glob("*.py"))}
    versions = {}
    for pkg in ("transformers", "tokenizers", "jinja2"):
        try:
            import importlib.metadata

            versions[pkg] = importlib.metadata.version(pkg)
        except Exception:  # noqa: BLE001  (not installed: the key just says so)
            versions[pkg] = None
    return {"format": CACHE_FORMAT, "fingerprint_version": FINGERPRINT_VERSION, "code": code, "versions": versions}


def source_files(path, kind: str, detect: str = "head") -> dict:
    """What the build reads for one configured source: {"kind", "read" (the resolved path), "files": [[name,
    sha256], ...]}. Raises rulzllm.data.DataError for a source the build would refuse."""
    from . import formats

    resolved, target = formats.resolve(path, kind, detect)
    target = Path(target)
    files: list[list[str]] = []
    if resolved == "text" and target.is_dir():
        for f in formats.text_files(target):
            files.append([f"{target.name}/{f.relative_to(target).as_posix()}", _sha256_file(f)])
    else:
        files.append([target.name, _sha256_file(target)])
        if resolved != "text":
            for name in SIDECARS:
                side = target.parent / name
                if side.is_file():
                    files.append([name, _sha256_file(side)])
    return {"configured_kind": kind, "kind": resolved, "read": str(target.resolve()), "files": files}


def tokenizer_identity(tokenizer) -> dict | None:
    """The tokenizer's files (by name and sha256) and its own serialisation; None when it has neither (no safe key)."""
    out: dict = {"class": type(tokenizer).__name__}
    folder = getattr(tokenizer, "name_or_path", None)
    files = {}
    if folder:
        p = Path(str(folder))
        if p.is_dir():
            names = [p / n for n in TOKENIZER_FILES if (p / n).is_file()]
            for pattern in TOKENIZER_GLOBS:
                names += sorted(x for x in p.glob(pattern) if x.is_file())
            files = {x.name: _sha256_file(x) for x in names}
    backend = None
    be = getattr(tokenizer, "backend_tokenizer", None)
    if be is not None and hasattr(be, "to_str"):  # next to the files: a vocab file the list does not name changes it
        try:
            backend = hashlib.sha256(be.to_str().encode("utf-8")).hexdigest()
        except Exception:  # noqa: BLE001  (a backend that cannot serialise: the files must do)
            backend = None
    if not files and backend is None:
        return None
    out["files"] = files
    out["backend"] = backend
    try:
        out["special"] = sorted(str(t) for t in tokenizer.all_special_tokens)
        out["len"] = len(tokenizer)
    except Exception:  # noqa: BLE001
        pass
    return out


def cache_key(cfg_data, tokenizer, *, max_tokens: int, history=None, only_new: bool = False) -> str | None:
    """The cache key of a build (module docstring), or None when the tokenizer cannot be identified. Raises
    DataError / OSError for a source that cannot be read (the build then raises the same)."""
    from . import _config_without_paths, _data_config

    cfg = _data_config(cfg_data)
    tok = tokenizer_identity(tokenizer)
    if tok is None:
        return None
    material = {
        "code": code_identity(),
        "sources": [source_files(s.path, s.kind, cfg.detect) for s in cfg.sources],
        "tokenizer": tok,
        "chat_template": getattr(tokenizer, "chat_template", None),
        "data": _config_without_paths(cfg),
        "max_tokens": int(max_tokens),
    }
    if history is not None:
        material["start"] = [history.digest, bool(only_new)]
    return _sha256_json(material)


# ------------------------------------------------------------------------------------------------ files
def _paths(cache_dir, key: str) -> tuple[Path, Path]:
    d = Path(cache_dir)
    return d / f"{key}.json", d / f"{key}.safetensors"


def _replace(tmp: Path, path: Path) -> None:
    replace(tmp, path, tries=REPLACE_TRIES)


def _tmp(path: Path) -> Path:
    return path.with_name(f"{path.name}.{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp")


def shared_folder() -> Path:
    """The folder of the prepared data that every check and run may use."""
    return system.cache_dir(SHARED_DIR)


def remove(cache_dir, key: str) -> None:
    """Delete an entry, its JSON first: when that is in use (Windows), the entry stays whole."""
    for p in _paths(cache_dir, key):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            return


def save(cache_dir, key: str, build, *, shared: bool = False) -> Path | None:
    """Write `build` (a DatasetBuild) under `key`: the arrays first, the JSON last (a folder never holds a JSON whose
    arrays are missing, unless they were deleted afterwards: then the load fails its check and rebuilds). Keeps the
    newest KEEP entries, in the `shared` folder what prune_shared keeps. Returns the JSON path, or None when nothing
    could be written (logged)."""
    import numpy as np
    from safetensors.numpy import save_file

    samples = [("train", s) for s in build.train] + [("held_out", s) for s in build.held_out]
    if not samples:
        return None
    meta_path, arr_path = _paths(cache_dir, key)
    tmp_arr = tmp_meta = None
    try:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        lengths = [len(s.input_ids) for _, s in samples]
        offsets = np.zeros(len(samples) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(np.asarray(lengths, dtype=np.int64))
        ids = np.fromiter((t for _, s in samples for t in s.input_ids), dtype=np.int32, count=int(offsets[-1]))
        labels = np.fromiter((t for _, s in samples for t in s.labels), dtype=np.int32, count=int(offsets[-1]))
        tmp_arr = _tmp(arr_path)
        save_file({"input_ids": ids, "labels": labels, "offsets": offsets}, str(tmp_arr),
                  metadata={"format": CACHE_FORMAT})  # (one entry: several are written in any order)
        arrays = {"file": arr_path.name, "sha256": _sha256_file(tmp_arr), "size": tmp_arr.stat().st_size,
                  "tokens": int(offsets[-1])}
        _replace(tmp_arr, arr_path)
        report = {k: v for k, v in build.report.items() if k not in ("cache", "cache_key")}
        payload = {"key": key, "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                   "arrays": arrays, "fingerprint": build.fingerprint,
                   "samples": [[s.sample_id, s.source, s.kind, s.task_id, int(s.n_trained), s.cut, split]
                               for split, s in samples],
                   "report": report, "rows": build.rows}
        tmp_meta = _tmp(meta_path)
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump({"format": CACHE_FORMAT, "sha256": _sha256_json(payload), "payload": payload}, f,
                      ensure_ascii=False)
        _replace(tmp_meta, meta_path)
    except Exception as e:  # noqa: BLE001  (a cache: training goes on without it)
        log.warning("Could not write the data cache in %s (%s: %s); the next run builds the data again", cache_dir,
                    type(e).__name__, e)
        for t in (tmp_arr, tmp_meta):
            if t is not None:
                try:
                    t.unlink(missing_ok=True)
                except OSError:
                    pass
        return None
    try:
        if shared:
            prune_shared(cache_dir)
        else:
            prune(cache_dir, keep=KEEP, protect=key)
    except Exception as e:  # noqa: BLE001  (the entry is written; an old one left over costs disk only)
        log.warning("Could not prune the data cache in %s (%s: %s)", cache_dir, type(e).__name__, e)
    return meta_path


def prune(cache_dir, *, keep: int = KEEP, protect: str | None = None) -> list[str]:
    """Delete all but the newest `keep` entries (by the JSON's modification time; `protect` always stays), and arrays
    files without a JSON. Returns the keys removed."""
    d = Path(cache_dir)
    if not d.is_dir():
        return []
    stamped = []
    for p in d.glob("*.json"):
        try:
            stamped.append((p.stat().st_mtime, p))
        except OSError:  # deleted since the listing (another run's prune)
            continue
    metas = [p for _, p in sorted(stamped, key=lambda x: x[0], reverse=True)]
    kept = {p.stem for p in metas[:max(1, int(keep))]}
    if protect:
        kept.add(protect)
    removed = []
    for p in metas:
        if p.stem not in kept:
            remove(d, p.stem)
            removed.append(p.stem)
    for a in d.glob("*.safetensors"):
        if a.stem not in kept and not (d / f"{a.stem}.json").exists():
            try:
                a.unlink()
            except OSError:
                pass
    return removed


def prune_shared(cache_dir) -> list[str]:
    """Keep the shared folder small: delete the entries not used for SHARED_DAYS and, beyond SHARED_KEEP entries or
    SHARED_BYTES together, those used longest ago (a JSON's modification time is when its entry was last used), and what
    writes that never finished left. The folder can lie where the user keeps other things (RULZ_LLM_TRAINER_CACHE): only
    files this module wrote are touched. Returns the keys removed."""
    now = time.time()
    by_key: dict[str, dict] = {}  # key -> {"json": its stat, "safetensors": its stat}
    left = []  # files of no entry
    try:
        files = [e for e in os.scandir(cache_dir) if SHARED_FILE.fullmatch(e.name)]
    except OSError:  # no folder yet
        return []
    for e in files:
        key, _, kind = e.name.partition(".")
        try:
            info = os.stat(e.path)  # (not e.stat(): on Windows that is what the folder's listing says)
        except OSError:  # deleted since the listing
            continue
        if kind in ("json", "safetensors"):
            by_key.setdefault(key, {})[kind] = info
        else:
            left.append((info.st_mtime, e.path))
    for key in [k for k, found in by_key.items() if "json" not in found]:
        left.append((by_key.pop(key)["safetensors"].st_mtime, _paths(cache_dir, key)[1]))
    removed, total = [], 0
    newest = sorted(by_key.items(), key=lambda x: x[1]["json"].st_mtime, reverse=True)
    for n, (key, found) in enumerate(newest, 1):
        size = sum(x.st_size for x in found.values())
        if n > SHARED_KEEP or total + size > SHARED_BYTES or now - found["json"].st_mtime > SHARED_DAYS * 86400:
            remove(cache_dir, key)
            removed.append(key)
        else:
            total += size
    for mtime, path in left:
        if now - mtime > 86400:  # (a newer one can be another process's, still being written)
            try:
                os.unlink(path)
            except OSError:
                pass
    return removed


def load(cache_dir, key: str, cfg_data, tokenizer, *, max_tokens: int):
    """The DatasetBuild stored under `key`, every check passed (module docstring); None when there is no entry.
    Raises CacheInvalid for an entry that fails a check (or cannot be read)."""
    from . import DatasetBuild, Sample, SharedInts, _data_config, fingerprint

    meta_path, arr_path = _paths(cache_dir, key)
    if not meta_path.is_file():
        return None
    try:
        import numpy as np
        from safetensors.numpy import load_file

        with open(meta_path, encoding="utf-8") as f:
            doc = json.load(f)
        if not isinstance(doc, dict) or doc.get("format") != CACHE_FORMAT:
            raise CacheInvalid(f"format {doc.get('format') if isinstance(doc, dict) else None!r}")
        payload = doc.get("payload")
        if not isinstance(payload, dict) or doc.get("sha256") != _sha256_json(payload):
            raise CacheInvalid("the JSON does not match its sha256")
        if payload.get("key") != key:
            raise CacheInvalid("another key")
        arrays = payload["arrays"]
        if not arr_path.is_file() or arr_path.stat().st_size != int(arrays["size"]):
            raise CacheInvalid(f"{arr_path.name} is missing or has another size")
        if _sha256_file(arr_path) != arrays["sha256"]:
            raise CacheInvalid(f"{arr_path.name} fails its sha256")
        t = load_file(str(arr_path))
        ids, labels, offsets = t["input_ids"], t["labels"], t["offsets"]
        rows = payload["samples"]
        n = len(rows)
        if (ids.dtype != np.int32 or labels.dtype != np.int32 or offsets.dtype != np.int64 or ids.ndim != 1
                or ids.shape != labels.shape or offsets.shape != (n + 1,) or int(offsets[0]) != 0
                or int(offsets[-1]) != ids.shape[0] or bool((np.diff(offsets) <= 0).any())):
            raise CacheInvalid("the token arrays do not match the sample list")
        train, held_out = [], []
        ints = SharedInts()
        for i, row in enumerate(rows):
            sid, source, kind, task_id, n_trained, cut, split = row
            a, b = int(offsets[i]), int(offsets[i + 1])
            lab = labels[a:b]
            if int((lab[1:] != IGNORE).sum()) != int(n_trained):
                raise CacheInvalid(f"sample {sid}: n_trained does not match its labels")
            s = Sample(sample_id=str(sid), source=str(source), kind=str(kind),
                       task_id=None if task_id is None else str(task_id),
                       input_ids=ints(ids[a:b].tolist()), labels=ints(lab.tolist()), n_trained=int(n_trained),
                       cut=None if cut is None else str(cut))
            if split == "train":
                train.append(s)
            elif split == "held_out":
                held_out.append(s)
            else:
                raise CacheInvalid(f"sample {sid}: unknown split {split!r}")
        fp = fingerprint(train, held_out, _data_config(cfg_data), getattr(tokenizer, "chat_template", None),
                         max_tokens=int(max_tokens))
        if fp != payload["fingerprint"]:
            raise CacheInvalid("the samples' fingerprint differs from the stored one")
        report = payload["report"]
        if not isinstance(report, dict):
            raise CacheInvalid("no report")
        if not isinstance(payload.get("rows"), dict):
            raise CacheInvalid("no list of rows")
    except CacheInvalid:
        raise
    except Exception as e:  # noqa: BLE001  (unreadable, truncated, wrong types: rebuilt, never trusted)
        raise CacheInvalid(f"{type(e).__name__}: {e}") from None
    return DatasetBuild(train=train, held_out=held_out, report=report, fingerprint=fp, rows=payload["rows"])


def entries(cache_dir, fingerprint: str):
    """(path of the JSON, its payload) of the entries in `cache_dir` with this data fingerprint: the JSON is whole and
    the arrays file is there. Never raises; a damaged entry, or one being replaced, is passed over."""
    try:
        paths = sorted(Path(cache_dir).glob("*.json"))
    except OSError:
        return
    for meta_path in paths:
        try:
            doc = json.loads(meta_path.read_text(encoding="utf-8"))
            payload = doc["payload"]
            if (doc["format"] != CACHE_FORMAT or payload["fingerprint"] != fingerprint
                    or doc["sha256"] != _sha256_json(payload)
                    or meta_path.with_suffix(".safetensors").stat().st_size != int(payload["arrays"]["size"])):
                continue
        except Exception as e:  # noqa: BLE001
            log.debug("Data cache %s is not readable: %s", meta_path, e)
            continue
        yield meta_path, payload


def map_tokens(meta_path: Path, payload: dict, fn) -> list | None:
    """fn(input_ids as an int32 array) of every sample of an entry (entries), in the order of its `samples`; None when
    the arrays are damaged."""
    try:
        from safetensors import safe_open

        arr_path = meta_path.with_suffix(".safetensors")
        if _sha256_file(arr_path) != payload["arrays"]["sha256"]:
            raise CacheInvalid(f"{arr_path.name} fails its sha256")
        with safe_open(str(arr_path), framework="np") as f:
            offsets, ids = f.get_tensor("offsets").tolist(), f.get_slice("input_ids")
            return [fn(ids[a:b]) for a, b in zip(offsets, offsets[1:])]
    except Exception as e:  # noqa: BLE001
        log.warning("The tokens of the data cache %s cannot be read: %s", meta_path, e)
        return None


def held_out_key(cache_dir, fingerprint: str) -> str | None:
    """rulzllm.data.held_out_key of the build with this data fingerprint, from its entry in `cache_dir`; None when no
    entry has it (or it cannot be read) and when the build held nothing out. Never raises, and imports neither torch
    nor the tokenizer. Only the held-out samples' tokens are read, so a large cache takes no longer."""
    from . import _held_out_hash

    for meta_path, payload in entries(cache_dir, fingerprint):
        try:
            from safetensors import safe_open

            rows = payload["samples"]
            held = [i for i, row in enumerate(rows) if row[6] == "held_out"]
            if not held:
                return None
            with safe_open(str(meta_path.with_suffix(".safetensors")), framework="np") as f:
                offsets = f.get_tensor("offsets")
                ids, labels = f.get_slice("input_ids"), f.get_slice("labels")
                return _held_out_hash((str(rows[i][0]),
                                       ids[int(offsets[i]):int(offsets[i + 1])].astype("<i4").tobytes(),
                                       labels[int(offsets[i]):int(offsets[i + 1])].astype("<i4").tobytes())
                                      for i in held)
        except Exception as e:  # noqa: BLE001  (a damaged entry, or one being replaced: another may do)
            log.debug("Data cache %s is not readable: %s", meta_path, e)
    return None


# ------------------------------------------------------------------------------------------------ the hook
def _share(folder, key: str, build, cfg, tokenizer, *, max_tokens: int, **start) -> None:
    """Store a build in the shared folder, unless it is too large to stay there or its files changed while it was made
    (the key is of what they were)."""
    from . import DataError

    if _paths(folder, key)[0].is_file():  # another process was faster
        return
    if 8 * sum(len(s.input_ids) for s in [*build.train, *build.held_out]) > SHARED_BYTES:  # (prune_shared deletes it)
        return
    try:
        same = cache_key(cfg, tokenizer, max_tokens=max_tokens, **start) == key
    except (DataError, OSError, UnicodeEncodeError):
        same = False
    if same:
        save(folder, key, build, shared=True)


def cached_build(build_fn, cfg_data, tokenizer, *, max_tokens: int, cache_dir, write: bool = True, shared_dir=None,
                 read: bool = True, **start):
    """build_fn(cfg_data, tokenizer, max_tokens=..., **start) through the cache in `cache_dir` and the one in
    `shared_dir` (either can be None): a valid entry is loaded ("hit", "shared"), else the data is built ("miss") and,
    with `write`, stored. Without `write` nothing is created in `cache_dir` (the trainer's --check, --fit-check and a
    resume before its checks pass); a build goes into `shared_dir` either way. Without `read` the data is always built
    (Check data, whose build_fn collects more than an entry holds). The report gets `cache` and `cache_key`. `start`:
    `history` and `only_new` of a continued run (also part of the key)."""
    from . import DataError, _data_config

    cfg = _data_config(cfg_data)
    try:
        key = cache_key(cfg, tokenizer, max_tokens=max_tokens, **start)
    except (DataError, OSError, UnicodeEncodeError):  # (a file name that is not UTF-8)
        key = None  # a source the build refuses: the build says why
        state = None
    else:
        state = "off" if key is None else None
    if shared_dir is not None:
        if key is not None:  # its use is noted before it is read, so that no other process prunes it meanwhile
            try:
                os.utime(_paths(shared_dir, key)[0])
            except OSError:
                pass
        prune_shared(shared_dir)
    for how, folder in (("hit", cache_dir), ("shared", shared_dir)):
        if key is None or folder is None or not read:
            continue
        t0 = time.perf_counter()
        try:
            hit = load(folder, key, cfg, tokenizer, max_tokens=max_tokens)
        except CacheInvalid as e:
            log.warning("Data cache %s is not valid (%s): building the data again", key[:12], e)
            if write or how == "shared":
                remove(folder, key)
            hit = None
        if hit is not None:
            if how == "shared" and write and cache_dir is not None:
                save(cache_dir, key, hit)
            hit.report.update(cache=how, cache_key=key)
            log.info("Data cache %s %s (%d train / %d held out samples, %.1f s)", how, key[:12], len(hit.train),
                     len(hit.held_out), time.perf_counter() - t0)
            return hit
    build = build_fn(cfg, tokenizer, max_tokens=max_tokens, **start)
    if key is None:
        if state == "off":
            build.report["cache"] = "off"
            log.info("Data cache off: the tokenizer has no files or serialisation to key it by")
        return build
    build.report = json.loads(json.dumps(build.report, default=str))  # as a hit returns it (lists, string keys)
    if write and cache_dir is not None:
        save(cache_dir, key, build)
    if shared_dir is not None:
        _share(shared_dir, key, build, cfg, tokenizer, max_tokens=max_tokens, **start)
    build.report.update(cache="miss", cache_key=key)
    log.info("Data cache miss %s%s", key[:12], "" if write else " (not written)")
    return build
