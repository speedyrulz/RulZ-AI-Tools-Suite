"""Shared config: ComfyUI path, cache dir, cached JSON fetching."""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

DEFAULT_COMFYUI = str(Path.home() / "ComfyUI")
CACHE_DIR = Path(os.environ.get("WF2BUCKET_CACHE", Path.home() / ".cache" / "wf2bucket"))


def comfy_dir(override: str | None = None) -> str:
    return override or os.environ.get("COMFYUI_DIR") or DEFAULT_COMFYUI


def _cache_path(key: str) -> Path:
    return CACHE_DIR / (hashlib.sha1(key.encode()).hexdigest()[:16] + ".json")


def cache_get(key: str, max_age: float = 86400):
    p = _cache_path(key)
    try:
        if time.time() - p.stat().st_mtime < max_age:
            return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return None


def cache_put(key: str, value) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache_path(key).write_text(json.dumps(value), encoding="utf-8")
    except OSError:
        pass


def fetch_json(url: str, max_age: float = 86400, timeout: float = 30):
    """GET json with a disk cache. Returns None on any failure (callers degrade gracefully)."""
    hit = cache_get(url, max_age)
    if hit is not None:
        return hit
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "wf2bucket"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            val = json.loads(r.read().decode("utf-8"))
    except Exception:
        return None
    cache_put(url, val)
    return val
