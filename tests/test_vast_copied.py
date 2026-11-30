"""The vast.ai scripts in scripts/vast (and webui/vastui.py) are copies of RulZ AI Trainer files; scripts/vast/COPIED.json
records what each came from. Unlike rulzmusic/common, a moved RulZ AI Trainer source is reported, not a failure: those
files change often and a re-sync is a deliberate step (owner's choice, 2026-11-30)."""
import hashlib
import json
import sys
import warnings
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
VAST = APP / "scripts" / "vast"
HEADER_PREFIX = b"# Copied from rulztrainer "
NOT_COPIES = {"scripts/vast/music_identity.py", "scripts/vast/music_plan.py", "scripts/vast/COPIED.json"}


def _manifest():
    return json.loads((VAST / "COPIED.json").read_text(encoding="utf-8"))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _drop_header(data: bytes) -> bytes:
    lines = data.splitlines(keepends=True)
    for i, line in enumerate(lines[:3]):
        if line.startswith(HEADER_PREFIX):
            return b"".join(lines[:i] + lines[i + 1:])
    raise AssertionError("no '# Copied from' header")


def test_every_listed_copy_exists_with_its_header():
    for e in _manifest():
        path = APP / e["file"]
        assert path.is_file(), e["file"]
        lines = path.read_bytes().splitlines()[:3]
        assert any(l.startswith(HEADER_PREFIX) for l in lines), f"{e['file']} has no '# Copied from' header"
        assert e["status"] in ("same", "adapted"), e


def test_same_copies_are_untouched():
    bad = [e["file"] for e in _manifest()
           if e["status"] == "same" and _sha(_drop_header((APP / e["file"]).read_bytes())) != e["source_sha256"]]
    assert not bad, "copy edited but marked 'same' (mark it 'adapted' or re-copy): " + ", ".join(bad)


def test_every_script_is_listed_or_our_own():
    listed = {e["file"] for e in _manifest()}
    found = {p.relative_to(APP).as_posix() for p in VAST.iterdir()
             if p.is_file() and p.suffix in (".py", ".sh", ".conf") and p.name != "__init__.py"}
    unlisted = sorted(found - listed - NOT_COPIES)
    missing = sorted(listed - {p.relative_to(APP).as_posix() for p in APP.rglob("*") if p.is_file()})
    for rel in unlisted:  # our own new files carry no header; a copy without an entry would
        data = (APP / rel).read_bytes().splitlines()[:3]
        assert not any(l.startswith(HEADER_PREFIX) for l in data), f"{rel} is a copy but not in COPIED.json"
    assert not missing, f"listed but missing: {missing}"


def test_moved_sources_are_reported_not_failed(capsys):
    if not (ROOT / "apps" / "RulzTrainer").is_dir():
        pytest.skip("RulZ AI Trainer's source tree is not present (the app on its own)")
    moved = [e["source"] for e in _manifest()
             if (ROOT / e["source"]).is_file() and _sha((ROOT / e["source"]).read_bytes()) != e["source_sha256"]]
    if moved:
        message = "RulZ AI Trainer changed since these were copied (re-sync when convenient): " + ", ".join(moved)
        warnings.warn(message)
        print(message, file=sys.stderr)


def test_identity_never_matches_rulz_trainer_rules():
    sys.path.insert(0, str(VAST))
    import music_identity as mi

    assert not mi.STATE_DEFAULT.endswith("/.rulz_vast")
    assert not mi.ENV_PREFIX.startswith("RULZ_")
    assert "provision.sh" not in mi.PROVISION_SCRIPT
    for text in (mi.PORTAL_NAME, mi.SERVICE, mi.REMOTE_DIR, mi.USER_AGENT, mi.LABEL_PREFIX, mi.TEMPLATE_IMAGE):
        assert "rulztrainer" not in text.lower()
    assert mi.is_music_marks({"RULZMUSIC_BRANCH": "x"})
    assert mi.is_music_marks(None, label="rulz-music-1a2b3c4d")
    assert mi.is_music_marks({"PROVISIONING_SCRIPT": mi.PROVISION_URL})
    assert not mi.is_music_marks({"RULZ_BRANCH": "app/rulz-trainer"}, image="vastai/pytorch", label="rulz-trainer-1a2b")
    assert not mi.is_music_marks({}, image="vastai/pytorch")


def test_install_source_defaults_and_branch_override(monkeypatch):
    sys.path.insert(0, str(VAST))
    import music_identity as mi

    monkeypatch.delenv(mi.INSTALL_BRANCH_ENV, raising=False)
    monkeypatch.delenv(mi.INSTALL_SUBDIR_ENV, raising=False)
    assert mi.install_source() == {"repo": mi.REPO, "branch": mi.BRANCH, "subdir": ""}
    monkeypatch.setenv(mi.INSTALL_BRANCH_ENV, "claude/music-trainer-0.8")
    assert mi.install_source()["subdir"] == "apps/rulz-music-trainer"
