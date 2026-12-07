"""The Python twin of web/scripts/stamp.mjs: the hash of the front end's source files.

Files (regular files only; symlinks and anything else are skipped), paths relative to ``web/`` with forward slashes,
in sorted path order: ``index.html``, ``package.json``, ``package-lock.json``, ``vite.config.ts`` (always; a missing one
is an error); ``tsconfig*.json``, ``.env`` and ``.env.*`` that exist (matched case-sensitively); ``src/**``; and
``public/**`` when it exists. Per file the bytes hashed are ``path (UTF-8) 0x00 content 0x00``, where every CRLF in the
content has become LF, so the stamp is the same whatever line endings the checkout has. ``web/dist/BUILD_STAMP`` holds
``sha256:<hex>``. ``.env`` files are included because Vite inlines ``VITE_*`` values into the build.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[2] / "web"
_TSCONFIG = re.compile(r"^tsconfig.*\.json$")


def _walk(web: Path, top: str) -> list[str]:
    root = web / top
    if not root.is_dir():
        return []
    out: list[str] = []
    for base, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(base, d))]
        for name in names:
            p = Path(base) / name
            if p.is_file() and not p.is_symlink():
                out.append(p.relative_to(web).as_posix())
    return out


def stamp_files(web: Path = WEB) -> list[str]:
    files = ["index.html", "package.json", "package-lock.json", "vite.config.ts"]
    for entry in os.scandir(web):
        n = entry.name
        if entry.is_file(follow_symlinks=False) and (_TSCONFIG.match(n) or n == ".env" or n.startswith(".env.")):
            files.append(n)
    files += _walk(web, "src") + _walk(web, "public")
    return sorted(files)


def compute_stamp(web: Path = WEB) -> str:
    h = hashlib.sha256()
    for rel in stamp_files(web):
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update((web / rel).read_bytes().replace(b"\r\n", b"\n"))
        h.update(b"\0")
    return "sha256:" + h.hexdigest()


def read_stamp(web: Path = WEB) -> str | None:
    p = web / "dist" / "BUILD_STAMP"
    return p.read_text(encoding="ascii").strip() if p.is_file() else None
