"""Model candidate search: local files + Hugging Face sources for every model reference."""
from __future__ import annotations

import hashlib
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote, urlparse

from .config import fetch_json
from .parser import ModelRef, safe_rel

MANAGER_MODELS_URL = "https://raw.githubusercontent.com/ltdrdata/ComfyUI-Manager/main/model-list.json"
KNOWN_ORGS = ["Comfy-Org"]   # all their files are looked through: the search only knows names of repositories
LOOKUPS = 8   # requests to Hugging Face at the same time, for all models together
_NOISE = re.compile(r"fp\d+|bf16|e\dm\d\w*|scaled|comfyui|comfy|pruned|ema|q\d\w*|nvfp4|int8|int4", re.I)


# ---------- local models ----------

# File names that many repositories use for quite different models: only the folder tells which one a file is.
_GENERIC = re.compile(r"(diffusion_pytorch_model|(open_clip_)?pytorch_model|model|pytorch_lora_weights|adapter_model)"
                      r"([.-](fp16|fp32|bf16|ema|non_ema|\d+-of-\d+))*\.\w+", re.I)
# ComfyUI reads both folders of a pair as one.
_SAME_FOLDER = {"unet": "diffusion_models", "clip": "text_encoders"}


def _top(rel: str) -> str:
    """The models folder a relative path is in, one name for the pairs above."""
    first = rel.split("/", 1)[0]
    return _SAME_FOLDER.get(first, first)


class LocalModels:
    """Index of the local ComfyUI models folder (basename -> paths), built once."""

    def __init__(self, comfy: str):
        self.root = Path(comfy) / "models"
        self.by_name: dict[str, list[Path]] = {}
        if self.root.is_dir():
            for dp, _dn, fns in os.walk(self.root, followlinks=True):
                for fn in fns:
                    self.by_name.setdefault(fn, []).append(Path(dp) / fn)

    def find(self, name: str, folder: str | None = None) -> Path | None:
        """The local file for a model name of the workflow. When it is not in its exact place, a file with the same name
        elsewhere (another subfolder on this PC), unless that is only a guess: a name like model.safetensors, or files
        of different sizes that fit equally well."""
        base = safe_rel(name)   # refuse anything that could leave models/ (.., absolute, drive letters)
        if base is None:
            return None
        if folder:
            folder = safe_rel(folder)
            if folder is None:
                return None
            p = self.root / folder / base
            if p.is_file():
                return p
        wanted = "/".join([*(folder or "").split("/")[1:], base])   # below the models folder (a folder can be two deep)
        name = base.rsplit("/", 1)[-1]
        cands: list[tuple[Path, str, int]] = []   # (path, path below models/, size)
        for c in self.by_name.get(name, []):
            try:
                cands.append((c, c.relative_to(self.root).as_posix(), c.stat().st_size))
            except OSError:   # a link whose file is gone
                continue
        right = [c for c in cands if not folder or _top(c[1]) == _top(folder)]
        full = [c for c in right if c[1].endswith("/" + wanted)]
        if not _GENERIC.fullmatch(name):   # prefer the full relative name (keeps subfolders), then the right folder
            tiers = [full, right, cands]
        elif "/" in wanted:
            tiers = [full]
        else:   # no subfolder to go by: only a file directly in the models folder
            tiers = [[c for c in full if c[1].count("/") == 1]]
        best = next((t for t in tiers if t), [])
        return best[0][0] if len({size for _, _, size in best}) == 1 else None

    def folder_of(self, name: str) -> str | None:
        p = self.find(name)
        if p is None:
            return None
        parts = p.relative_to(self.root).parts
        return parts[0] if len(parts) > 1 else None


def _gated(v):
    """True/False when the Hub said, None (unknown) when it did not; unknown is treated like gated later."""
    return None if v is None else bool(v)


def sha256_file(path: str, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


# ---------- Hugging Face ----------

def parse_hf_url(url: str):
    """huggingface.co file URL -> (repo_type, repo_id, revision, path) or None."""
    try:
        u = urlparse(url)
    except ValueError:
        return None
    if u.hostname not in ("huggingface.co", "www.huggingface.co", "hf.co"):
        return None
    parts = [unquote(p) for p in u.path.split("/") if p]
    rtype = "model"
    if parts and parts[0] in ("datasets", "spaces"):
        rtype = parts[0][:-1]
        parts = parts[1:]
    if len(parts) < 5 or parts[2] not in ("resolve", "blob"):
        return None
    return rtype, f"{parts[0]}/{parts[1]}", parts[3], "/".join(parts[4:])


def search_terms(name: str) -> list[str]:
    stem = re.sub(r"\.(safetensors|sft|ckpt|pt|pth|bin|gguf|onnx|pkl)$", "", name.rsplit("/", 1)[-1], flags=re.I)
    toks = [t for t in re.split(r"[-_.\s]+", stem) if t]
    keep = [t for t in toks if not _NOISE.fullmatch(t)] or toks   # drop precision / quant tokens
    out = [stem, "-".join(keep)]
    if len(keep) > 3:
        out.append("-".join(keep[:3]))
    seen, res = set(), []
    for t in out:
        if len(t) >= 3 and t.lower() not in seen:
            seen.add(t.lower())
            res.append(t)
    return res[:4]


class CandidateFinder:
    def __init__(self, api, fetch=fetch_json, max_search_hits=12):
        self.api = api
        self.fetch = fetch
        self.max_hits = max_search_hits
        self.map = map   # runs the look-ups of one model; find_all puts a thread pool's map here
        self._cache: dict = {}
        self._manager = None
        self._manager_lock = threading.Lock()
        self._meta: dict = {}
        self._orgs: dict[str, list] = {}
        self._orgs_lock = threading.Lock()

    # -- helpers
    def _repo_meta(self, rtype: str, repo: str) -> dict:
        k = (rtype, repo)
        if k not in self._meta:
            try:
                info = self.api.repo_info(repo, repo_type=rtype, expand=["downloads", "gated"])
                self._meta[k] = {"downloads": getattr(info, "downloads", None) or 0,
                                 "gated": _gated(getattr(info, "gated", None))}
            except Exception:
                self._meta[k] = {"downloads": 0, "gated": None}
        return self._meta[k]

    def _candidate(self, rtype, repo, rev, path, source, meta=None) -> dict:
        meta = meta or self._repo_meta(rtype, repo)
        size = sha = xet = None
        try:
            for f in self.api.get_paths_info(repo, [path], repo_type=rtype, revision=rev, expand=True):
                if hasattr(f, "size"):
                    size = f.size
                    sha = f.lfs.sha256 if getattr(f, "lfs", None) else None
                    xet = bool(getattr(f, "xet_hash", None))
        except Exception as e:  # gated without access, missing file ...
            return {"repo": repo, "repo_type": rtype, "revision": rev, "path": path, "size": None, "sha256": None,
                    "xet": None, "downloads": meta["downloads"], "gated": meta["gated"], "source": source,
                    "error": str(e)[:200]}
        if size is None:
            return None
        return {"repo": repo, "repo_type": rtype, "revision": rev, "path": path, "size": size, "sha256": sha,
                "xet": xet, "downloads": meta["downloads"], "gated": meta["gated"], "source": source}

    def _manager_urls(self, base: str) -> list[str]:
        with self._manager_lock:   # one thread reads the list, the others wait until all of it is there
            if self._manager is None:
                data = self.fetch(MANAGER_MODELS_URL, 86400, 60) or {}
                models = data.get("models") if isinstance(data, dict) else None
                urls: dict[str, list[str]] = {}
                for m in models if isinstance(models, list) else []:
                    name, url = (m.get("filename"), m.get("url")) if isinstance(m, dict) else (None, None)
                    if name and url and isinstance(name, str) and isinstance(url, str):   # (else not an entry we know)
                        urls.setdefault(name, []).append(url)
                self._manager = urls
        return self._manager.get(base, [])

    def _org_models(self, org: str) -> list:
        """Every repository of an organisation with its files, asked once (again after a failure)."""
        with self._orgs_lock:
            if org not in self._orgs:
                self._orgs[org] = list(self.api.list_models(author=org, expand=["siblings", "downloads", "gated"]))
            return self._orgs[org]

    def _search(self, name: str, base: str) -> list[dict]:
        def ask(query: dict) -> list:
            try:
                if "author" in query:
                    return self._org_models(query["author"])
                return list(self.api.list_models(sort="downloads", limit=20,
                                                 expand=["siblings", "downloads", "gated"], **query))
            except Exception:
                return []

        hits: dict = {}
        queries = [dict(search=t) for t in search_terms(name)]
        queries += [dict(author=o) for o in KNOWN_ORGS]
        for models in self.map(ask, queries):   # the answers come in the order of the queries
            for m in models:
                for s in m.siblings or []:
                    if s.rfilename.rsplit("/", 1)[-1] == base:
                        hits.setdefault((m.id, s.rfilename), {"downloads": m.downloads or 0, "gated": _gated(m.gated)})
        ranked = sorted(hits.items(), key=lambda kv: (kv[0][0].split("/")[0] not in KNOWN_ORGS,
                                                      -kv[1]["downloads"]))[: self.max_hits]
        found = self.map(lambda hit: self._candidate("model", hit[0][0], None, hit[0][1], "search", hit[1]), ranked)
        return [c for c in found if c]

    # -- public
    def find(self, ref: ModelRef, local_size: int | None) -> list[dict]:
        base = ref.name.rsplit("/", 1)[-1]
        key = (ref.name, ref.folder, ref.url, local_size)
        if key in self._cache:
            return self._cache[key]
        cands: list[dict] = []
        seen: set = set()

        def add(c):
            if c and (c["repo"], c["path"]) not in seen:
                seen.add((c["repo"], c["path"]))
                cands.append(c)

        if ref.url and (p := parse_hf_url(ref.url)):
            add(self._candidate(p[0], p[1], p[2], p[3], "workflow-url"))
        for url in self._manager_urls(base):
            if p := parse_hf_url(url):
                add(self._candidate(p[0], p[1], p[2], p[3], "manager"))
        add_search = not any(c["path"].rsplit("/", 1)[-1] == base and c["source"] == "workflow-url" for c in cands)
        if add_search:
            for c in self._search(ref.name, base):
                add(c)
        for c in cands:
            c["exact"] = c["path"].rsplit("/", 1)[-1] == base
            c["size_match"] = bool(local_size is not None and c["size"] == local_size)
        cands.sort(key=lambda c: (not (c["exact"] and (c["size_match"] or c["source"] == "workflow-url")),
                                  not c["exact"], -(c["downloads"] or 0)))
        self._cache[key] = cands
        return cands


def auto_pick(cands: list[dict]) -> int | None:
    """Index of the candidate to pre-select: exact filename AND (size == local size OR url from the workflow)."""
    for i, c in enumerate(cands):
        if c.get("exact") and (c.get("size_match") or c["source"] == "workflow-url") and c.get("size") is not None:
            return i
    return None


def find_all(finder: CandidateFinder, refs: list[ModelRef], local: LocalModels, workers: int = 4) -> list[dict]:
    """One result dict per ref (candidates searched concurrently)."""
    def one(ref):
        if ref.invalid:
            return {"local_path": None, "local_size": None, "candidates": [], "error": ref.invalid}
        p = local.find(ref.name, ref.folder)
        lsize = p.stat().st_size if p else None
        try:
            cands = finder.find(ref, lsize)
        except Exception as e:  # never let one model break the analysis
            cands = []
            err = str(e)[:200]
        else:
            err = None
        return {"local_path": str(p) if p else None, "local_size": lsize, "candidates": cands, "error": err}

    # Two pools: a model that waits for its look-ups must not take the threads that do them.
    with ThreadPoolExecutor(max_workers=workers) as ex, ThreadPoolExecutor(max_workers=LOOKUPS) as lookups:
        finder.map = lookups.map
        try:
            return list(ex.map(one, refs))
        finally:
            finder.map = map
