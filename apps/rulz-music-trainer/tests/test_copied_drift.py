"""The modules in rulzmusic/common are copies of RulZ AI Trainer files; COPIED.json records what each came from."""
import hashlib
import json
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
COMMON = APP / "rulzmusic" / "common"
HEADER_PREFIX = b"# Copied from rulztrainer "


def _manifest():
    return json.loads((COMMON / "COPIED.json").read_text(encoding="utf-8"))


def _sha(data: bytes) -> str:
    """sha256 with line endings normalised: git may check files out with CRLF on Windows."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _drop_header(data: bytes) -> bytes:
    """The file without its inserted '# Copied from' line (after a shebang or encoding line, if any)."""
    lines = data.splitlines(keepends=True)
    for i, line in enumerate(lines[:3]):
        if line.startswith(HEADER_PREFIX):
            return b"".join(lines[:i] + lines[i + 1:])
    raise AssertionError("no '# Copied from' header")


def test_manifest_not_empty():
    assert _manifest()


def test_same_copies_are_untouched():
    bad = []
    for e in _manifest():
        if e["status"] != "same":
            continue
        data = (APP / e["file"]).read_bytes()
        if _sha(_drop_header(data)) != e["source_sha256"]:
            bad.append(e["file"])
    assert not bad, "copy edited but marked 'same' (mark it 'adapted' or re-copy): " + ", ".join(bad)


def test_source_has_not_drifted():
    entries = _manifest()
    if not (ROOT / "apps" / "RulzTrainer").is_dir():
        pytest.skip("rulztrainer source tree is not present (installed app)")
    drifted = []
    for e in entries:
        src = ROOT / e["source"]
        if src.is_file() and _sha(src.read_bytes()) != e["source_sha256"]:
            drifted.append(e["source"])
    assert not drifted, ("rulztrainer changed " + ", ".join(drifted)
                         + " since it was copied; re-copy or mark adapted")


def test_every_common_module_is_listed_with_header():
    listed = {e["file"] for e in _manifest()}
    found = {p.relative_to(APP).as_posix() for p in COMMON.rglob("*.py")} - {"rulzmusic/common/__init__.py"}
    assert found == listed, f"unlisted: {sorted(found - listed)}; missing: {sorted(listed - found)}"
    for rel in sorted(found):
        lines = (APP / rel).read_bytes().splitlines()[:3]
        assert any(l.startswith(HEADER_PREFIX) for l in lines), f"{rel} has no '# Copied from' header"
