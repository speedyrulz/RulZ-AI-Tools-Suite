"""Downloads the model the app uses (about 9.7 GB) from Hugging Face into image_detection/LLM/.

Files that are already complete are skipped and a broken download picks up where it stopped, so it's safe to run
again. Standard library only, so it works before anything else is installed.

    python image_detection/scripts/download_model.py
"""
from __future__ import annotations

import errno
import hashlib
import http.client
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = "mradermacher/Qwen3-VL-8B-Instruct-abliterated-GGUF"
NAME = "Qwen3-VL-8B-Instruct-abliterated"
FILES = [f"{NAME}.mmproj-f16.gguf", f"{NAME}.Q8_0.gguf"]
DEST = Path(__file__).resolve().parents[1] / "LLM" / f"{NAME}.Q8_0"
CHUNK = 1024 * 1024


HASH_CHUNK = 8 * 1024 * 1024
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def expected_sha256(headers, keys: tuple[str, ...] = ("X-Linked-Etag", "ETag")) -> str | None:
    """The sha256 Hugging Face gives for an LFS file: the X-Linked-Etag header (a quoted 64-hex value),
    else ETag if that is 64 hex. None when the server offers none."""
    for key in keys:
        value = headers.get(key)
        if value:
            value = value.strip()
            if value.startswith("W/"):
                value = value[2:]
            value = value.strip('"').lower()
            if _SHA256_RE.fullmatch(value):
                return value
    return None


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(HASH_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def verify_hash(target: Path, expected: str | None, name: str) -> None:
    """Compares the finished file with the expected sha256. A mismatch moves the file aside and stops."""
    if expected is None:
        print(f"{name}: no sha256 offered by the server; only the size was checked")
        return
    print(f"{name}: checking sha256 ...", flush=True)
    actual = file_sha256(target)
    if actual != expected:
        bad = target.with_name(target.name + ".bad")
        bad.unlink(missing_ok=True)
        target.replace(bad)
        raise SystemExit(
            f"{name}: the file is damaged (sha256 {actual[:12]}... but expected {expected[:12]}...). "
            f"It was renamed to {bad.name}. Run this again to download it fresh."
        )
    print(f"{name}: sha256 ok")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def remote_info(url: str) -> tuple[int, str | None]:
    """(size in bytes, expected sha256 or None)."""
    sha = None
    try:  # Hugging Face puts X-Linked-Etag on its own redirect answer, not on the CDN's final one
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "rulz-image-crawler"})
        with urllib.request.build_opener(_NoRedirect).open(req, timeout=60) as r:  # answered without a redirect
            sha = expected_sha256(r.headers)
    except urllib.error.HTTPError as e:  # the redirect (the handler refuses to follow it)
        sha = expected_sha256(e.headers)
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "rulz-image-crawler"})
    with urllib.request.urlopen(req, timeout=60) as r:
        # Not the final response's ETag: after the redirect that is the CDN's, which on Xet-backed files
        # can be a 64-hex hash that is not the file's sha256 and would fail a good download.
        return int(r.headers["Content-Length"]), sha or expected_sha256(r.headers, ("X-Linked-Etag",))


def download(name: str) -> None:
    url = f"https://huggingface.co/{REPO}/resolve/main/{name}"
    target = DEST / name
    total, sha = remote_info(url)
    if target.exists() and target.stat().st_size == total:
        print(f"{name}: already downloaded")
        verify_hash(target, sha, name)
        return
    part = target.with_suffix(target.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > total:
        part.unlink()
        have = 0
    if have == total and part.exists():
        # Complete, but the last run stopped before the rename. Asking for bytes=<total>- would get HTTP 416.
        part.replace(target)
        verify_hash(target, sha, name)
        print(f"{name}: done")
        return
    headers = {"User-Agent": "rulz-image-crawler"}
    if have:
        headers["Range"] = f"bytes={have}-"
        print(f"{name}: resuming at {have / 1e9:.2f} of {total / 1e9:.2f} GB")
    else:
        print(f"{name}: downloading {total / 1e9:.2f} GB")
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        if have and r.status != 206:  # the server ignored the range: start over
            have = 0
        with open(part, "ab" if have else "wb") as f:
            last = time.monotonic()
            while chunk := r.read(CHUNK):
                f.write(chunk)
                have += len(chunk)
                if time.monotonic() - last >= 5:
                    last = time.monotonic()
                    print(f"  {have / 1e9:.2f} / {total / 1e9:.2f} GB ({100 * have / total:.0f}%)", flush=True)
    if have != total:
        raise SystemExit(f"{name}: the download stopped early ({have} of {total} bytes). Run this again to resume.")
    part.replace(target)
    verify_hash(target, sha, name)
    print(f"{name}: done")


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    print(f"Model folder: {DEST}", flush=True)
    for name in FILES:
        download(name)


if __name__ == "__main__":
    try:
        main()
    except (OSError, http.client.HTTPException) as e:
        if getattr(e, "errno", None) == errno.ENOSPC or getattr(e, "winerror", None) in (39, 112):
            sys.exit(f"Download failed: the drive is full ({e}). Free some space and run it again; it resumes.")
        sys.exit(f"Download failed: {e}. Check your internet connection and run it again; it resumes.")
