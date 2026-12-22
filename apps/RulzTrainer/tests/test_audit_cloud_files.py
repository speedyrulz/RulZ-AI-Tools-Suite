"""Files to and on the instance (scripts/vast/rulz_files.py, rulz_agent.py): bugs found by the audit of 2026-12-22.
The fakes are those of test_vast_files.py: no ssh and no network."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_files as files  # noqa: E402
from test_vast_files import FakeRemote, fake_sender, inst, local, make_folder  # noqa: E402, F401


class Answers:
    """Plays Remote.agent from a list of (exit status, answer)."""

    def __init__(self, items):
        self.items = list(items)

    def agent(self, *args, config=None, **kw):
        import json
        from types import SimpleNamespace
        code, data = self.items.pop(0)
        return SimpleNamespace(returncode=code, stdout=b"" if data is None else json.dumps(data).encode(), stderr=b"")


def dropping_now_and_then(done):
    """An hours long job on the instance: polls that get through, a dropped one between them now and then."""
    running = (0, {"state": "running", "done": 1, "size": 3})
    items = [running]
    for _ in range(files.MAX_FAILURES + 3):  # more drops in all than one budget, never two in a row
        items += [(255, None), running]
    return Answers(items + [(0, done)])


def test_a_long_download_on_the_instance_outlives_drops_that_are_not_in_a_row():
    out = files.fetch_signed(dropping_now_and_then({"state": "done"}), lambda: "https://x.hf.co/a",
                             "models/sent/0123456789ab/a.bin", 3, "a" * 64, sleep=lambda s: None)
    assert out["size"] == 3


def test_a_long_unzip_on_the_instance_outlives_drops_that_are_not_in_a_row():
    out = files.unzip_on_instance(dropping_now_and_then({"state": "done", "size": 3}),
                                  "models/sent/0123456789ab/a.zip", "anna", "hfzip:" + "a" * 64, None,
                                  sleep=lambda s: None)
    assert out["state"] == "done"


def test_a_folders_file_that_arrived_changed_is_sent_again_by_the_next_try(inst, local):  # noqa: F811
    folder = make_folder(local)
    remote, log = FakeRemote(inst), []
    whole = fake_sender(inst, log)

    def damaged(rem, sources, to, **kw):
        whole(rem, sources, to, **kw)
        p = inst / to / "index.json"
        if p.is_file():
            p.write_bytes(b"?" + p.read_bytes()[1:])  # one byte of it, its size is right

    with pytest.raises(files.FilesError) as e:
        files.upload_tree(remote, folder, sender=damaged, sleep=lambda s: None, large=4000, piece=2000)
    assert e.value.kind == "checksum"
    sent = files.upload_tree(remote, folder, sender=whole, sleep=lambda s: None, large=4000, piece=2000)
    for p in folder.rglob("*"):
        if p.is_file() and not any(x.startswith(".") for x in p.relative_to(folder).parts):
            assert (inst / sent["dest"] / p.relative_to(folder)).read_bytes() == p.read_bytes()
