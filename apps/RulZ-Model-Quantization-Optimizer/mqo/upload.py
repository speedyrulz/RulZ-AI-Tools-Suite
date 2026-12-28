"""Validate ``job["build"]`` and upload built models into a Hugging Face bucket.

Safety rules: nothing already in the bucket is ever overwritten or deleted. The one delete is
the tiny write-check file this run created itself. The token is never written anywhere and
never put in an error message.
"""

from __future__ import annotations

import math
import re
import time
import uuid
from pathlib import Path

from .config import load_secrets

BUILD_FORMATS = ("int8_convrot", "w6a8", "nvfp4")
METRICS = ("auto", "layer", "model")  # a vram_target's error score (docs/CONTRACTS.md, optimizer rules)
_TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
GB = 10 ** 9  # target_gb is decimal gigabytes, like the GPU sizes the vast.ai search uses


def parse_target(spec) -> tuple[str, str]:
    """``(bucket_id, prefix)`` of ``hf-bucket:<owner>/<bucket>[/prefix]``; the prefix may be empty."""
    if not isinstance(spec, str) or not spec.startswith("hf-bucket:"):
        raise ValueError("build.upload must look like hf-bucket:<owner>/<bucket>[/prefix]")
    parts = spec[len("hf-bucket:"):].split("/")
    if (len(parts) < 2 or any(p in ("", ".", "..") for p in parts)
            or any(c in spec for c in "\\\0?#") or any(ord(c) < 32 for c in spec)):
        raise ValueError("Invalid build.upload bucket target")
    return parts[0] + "/" + parts[1], "/".join(parts[2:])


def default_tag(target_gb: float) -> str:
    """18.5 -> ``18p5gb``."""
    text = f"{target_gb:.6f}".rstrip("0").rstrip(".")
    return text.replace(".", "p") + "gb"


def _number(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{what} must be a number")
    return float(value)


def validate_build(job: dict):
    """The normalized ``job["build"]`` or ``None``. Raises ``ValueError`` before any model loads."""
    raw = job.get("build")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("build must be an object")
    targets_raw = raw.get("targets")
    if not isinstance(targets_raw, list) or not targets_raw:
        raise ValueError("build.targets must be a non-empty list")
    targets, seen = [], set()
    for item in targets_raw:
        if not isinstance(item, dict):
            raise ValueError("each build target must be an object")
        kind = item.get("kind")
        if kind == "all":
            fmt = item.get("format")
            if fmt not in BUILD_FORMATS:
                raise ValueError(f"unknown build format {fmt!r} (use one of {list(BUILD_FORMATS)})")
            target = {"kind": "all", "format": fmt, "suffix": f"all_{fmt}"}
        elif kind == "vram_target":
            gb = _number(item.get("target_gb"), "target_gb")
            if gb <= 0:
                raise ValueError("target_gb must be positive")
            weight = _number(item.get("speed_weight", 0.25), "speed_weight")
            if not 0 <= weight <= 1:
                raise ValueError("speed_weight must be between 0 and 1")
            tag = item.get("tag") or default_tag(gb)
            if not isinstance(tag, str) or not _TAG.fullmatch(tag):
                raise ValueError("build target tag may only use letters, digits, '.', '_' and '-'")
            metric = item.get("metric", "auto")
            if metric not in METRICS:
                raise ValueError(f"build target metric must be one of {list(METRICS)}, not {metric!r}")
            allow_syn = item.get("allow_synthetic_nvfp4", False)
            if not isinstance(allow_syn, bool):
                raise ValueError("build target allow_synthetic_nvfp4 must be true or false")
            target = {"kind": "vram_target", "target_gb": gb, "speed_weight": weight, "tag": tag,
                      "metric": metric, "allow_synthetic_nvfp4": allow_syn, "suffix": f"{tag}_mix"}
        else:
            raise ValueError(f"unknown build target kind {kind!r} (use 'all' or 'vram_target')")
        if target["suffix"].casefold() in seen:
            raise ValueError(f"two build targets would write the same file ({target['suffix']})")
        seen.add(target["suffix"].casefold())
        targets.append(target)
    bucket = None
    if raw.get("upload") is not None:
        bucket_id, prefix = parse_target(raw["upload"])
        bucket = {"bucket": bucket_id, "prefix": prefix}
    return {"targets": targets, "upload": bucket}


def output_name(stem: str, target: dict) -> str:
    return f"{stem}_mqo_{target['suffix']}.safetensors"


def make_api(token):
    """A ``HfApi`` for buckets. Tests replace this function."""
    try:
        from huggingface_hub import HfApi
    except ImportError:
        raise RuntimeError("huggingface_hub is too old for buckets (not installed)") from None
    if not hasattr(HfApi, "batch_bucket_files") or not hasattr(HfApi, "get_bucket_paths_info"):
        raise RuntimeError("huggingface_hub is too old for buckets (need 1.5 or newer)")
    return HfApi(token=token or None)


class BucketUploader:
    def __init__(self, bucket_id: str, prefix: str = "", *, token: str = "", api=None):
        self.bucket_id, self.prefix = bucket_id, prefix
        self.api = api if api is not None else make_api(token)

    def remote_path(self, name: str) -> str:
        return f"{self.prefix}/{name}" if self.prefix else name

    def size_of(self, remote_path: str):
        """Size in bytes of the file in the bucket, or ``None`` when it is not there."""
        for info in list(self.api.get_bucket_paths_info(self.bucket_id, [remote_path])):
            if getattr(info, "path", remote_path) == remote_path:
                return int(getattr(info, "size", 0) or 0)
        return None

    def probe(self) -> None:
        """Write and delete a tiny file of our own, so a token without write access fails early."""
        path = self.remote_path(f".mqo-write-check-{uuid.uuid4().hex}")
        try:
            self.api.batch_bucket_files(self.bucket_id, add=[(b"mqo write check", path)])
        except Exception as exc:
            raise RuntimeError("Cannot write to the bucket (check HF_TOKEN and the bucket name): "
                               + type(exc).__name__) from None
        try:
            self.api.batch_bucket_files(self.bucket_id, delete=[path])  # only the file created just above
        except Exception as exc:
            print(f"[mqo] warning: could not delete the write-check file {path}: {type(exc).__name__}", flush=True)

    def refuse_existing(self, name: str) -> None:
        remote = self.remote_path(name)
        if self.size_of(remote) is not None:
            raise FileExistsError(f"{remote} already exists in bucket {self.bucket_id}; "
                                  "refusing to overwrite it (rename the target or tag)")

    def upload(self, local, name: str, *, attempts: int = 3, sleep=time.sleep) -> str:
        """Upload ``local`` as ``name``; returns the remote path once the remote size matches.

        Never overwrites: an existing name raises before the first try, and a later try
        stops when something of another size is already there.
        """
        local = Path(local)
        remote = self.remote_path(name)
        self.refuse_existing(name)
        size = local.stat().st_size
        problem = "unknown"
        for attempt in range(attempts):
            problem = None
            try:
                self.api.batch_bucket_files(self.bucket_id, add=[(str(local), remote)])
            except Exception as exc:
                problem = type(exc).__name__
            try:
                got = self.size_of(remote)
            except Exception as exc:
                got, problem = None, problem or "size check failed: " + type(exc).__name__
            if got == size:
                return remote
            if got is not None:
                raise RuntimeError(f"{remote} is {got} bytes in the bucket but {size} bytes here; "
                                   "not overwriting it (the local file is kept)")
            problem = problem or "the file is not in the bucket after the upload"
            if attempt + 1 < attempts:
                sleep(5 * (attempt + 1))
        raise RuntimeError(f"Upload of {name} failed after {attempts} tries ({problem})")


def open_uploader(upload: dict) -> BucketUploader:
    """An uploader for ``validate_build(...)["upload"]`` using ``HF_TOKEN`` (never stored)."""
    token = load_secrets()["HF_TOKEN"]
    if not token:
        raise ValueError("HF_TOKEN is required to upload to a bucket")
    return BucketUploader(upload["bucket"], upload["prefix"], token=token)
