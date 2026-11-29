"""Cache manifests: which model, variant and producer weights a cache folder was built with."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

FORMAT_VERSION = 1
MANIFEST_NAME = "manifest.json"


@dataclass
class CacheManifest:
    """What a cache folder holds. `fields` maps field name to its producer fingerprint."""

    family: str
    variant: str
    stage: str
    fields: dict[str, str] = field(default_factory=dict)
    format_version: int = FORMAT_VERSION

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "CacheManifest":
        return cls(family=data["family"], variant=data["variant"], stage=data["stage"],
                   fields=dict(data.get("fields", {})), format_version=int(data.get("format_version", 0)))


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write via a temp file in the same folder and os.replace, so readers never see half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_manifest(folder: Path, manifest: CacheManifest) -> Path:
    path = Path(folder) / MANIFEST_NAME
    atomic_write_bytes(path, json.dumps(manifest.to_dict(), indent=2, sort_keys=True).encode("utf-8"))
    return path


def read_manifest(folder: Path) -> CacheManifest | None:
    path = Path(folder) / MANIFEST_NAME
    if not path.is_file():
        return None
    try:
        return CacheManifest.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, KeyError, TypeError):
        return None


def is_valid(manifest: CacheManifest | None, expected: CacheManifest) -> tuple[bool, list[str]]:
    """Whether a cache built with `manifest` can be used for `expected`; the reasons when it cannot."""
    if manifest is None:
        return False, ["no readable manifest"]
    reasons: list[str] = []
    if manifest.format_version != expected.format_version:
        reasons.append(f"format version {manifest.format_version}, expected {expected.format_version}")
    for name in ("family", "variant", "stage"):
        have, want = getattr(manifest, name), getattr(expected, name)
        if have != want:
            reasons.append(f"{name} is {have!r}, expected {want!r}")
    for name, want in expected.fields.items():
        if name not in manifest.fields:
            reasons.append(f"field {name!r} missing")
        elif manifest.fields[name] != want:
            reasons.append(f"producer of field {name!r} changed ({manifest.fields[name]} -> {want})")
    return not reasons, reasons
