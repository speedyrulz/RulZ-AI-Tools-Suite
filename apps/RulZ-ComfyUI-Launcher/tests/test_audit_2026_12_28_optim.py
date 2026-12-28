"""The optimization audit of 2026-12-28: the drive check before a start reads the shipped list of options once,
not once per kind of folder."""
from __future__ import annotations

from pathlib import Path

import pytest

from rulz_comfy_launcher import folders, startcheck
from rulz_comfy_launcher.model import Profile
from rulz_comfy_launcher.options import Catalog


@pytest.fixture
def reads(monkeypatch):
    """The names of the files read as text from now on."""
    seen, real = [], Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: seen.append(self.name) or real(self, *a, **k))
    return seen


@pytest.mark.parametrize("backend", ["wsl", "windows"])
def test_the_drive_check_reads_the_option_list_at_most_once(catalog, reads, backend):
    profiles = [Profile(name=f"server {i}", backend=backend, comfy_dir="C:\\ComfyUI") for i in range(3)]
    requests = [startcheck.request_for(p, catalog) for p in profiles]
    assert [len(r.targets) for r in requests] == [7, 7, 7]
    assert reads.count("builtin_catalog.json") <= 1


def test_a_shortened_option_is_still_checked_against_the_shipped_list():
    """--use could be --user-directory or one of the --use-...-attention options, which only the shipped list knows
    here; --user can only be --user-directory."""
    catalog = Catalog.from_data({"options": []}, source="empty")
    for word, folder in (("--use", ("", folders.USER)), ("--user", ("/x", ""))):
        profile = Profile(name="p", comfy_dir="/c", extra_args=f"{word} /x")
        assert folders.folder_rule(profile, catalog, folders.USER) == folder
