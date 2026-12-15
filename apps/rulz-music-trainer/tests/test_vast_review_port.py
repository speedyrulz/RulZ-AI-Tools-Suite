"""Fixes from RulZ AI Trainer 4.113.1's two Codex reviews of the same design (B1 state file, B2 staged downloads),
ported to this app's copies of rulz_fleet.py and rulz_remote.py. No ssh and no GPU."""
from __future__ import annotations

import io
import os
import sys
import tempfile
from pathlib import Path

import pytest

# never the user's real ~/.rulz_music_vast (the state folder is read when the modules are imported)
os.environ.setdefault("RULZMUSIC_VAST_HOME", tempfile.mkdtemp(prefix="rulz_music_vast_tests_"))

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))
sys.path.insert(0, str(Path(__file__).parent))

import rulz_fleet  # noqa: E402
import rulz_remote as remote  # noqa: E402
from test_audit_vast import new_fleet, tar_of  # noqa: E402


@pytest.mark.parametrize("bad", [b'{"queue": null}', b'{"queue": {"waiting": 3}}', b'{"settings": []}',
                                 b"[" * 100000 + b"]" * 100000], ids=["null", "list", "settings", "deep"])
def test_a_wrongly_shaped_or_too_deep_state_counts_as_damaged(tmp_path, bad):
    fleet = new_fleet(tmp_path)
    with fleet.edit() as st:
        st["queue"]["waiting"].append({"id": "e1", "job": "keep-me"})
    fleet.state_file.write_bytes(bad)
    assert [e["job"] for e in fleet.read()["queue"]["waiting"]] == ["keep-me"]  # from the backup, no crash
    fleet.bak_file.unlink()
    with pytest.raises(rulz_fleet.StateDamaged):
        with fleet.edit():
            pass
    assert fleet.state_file.read_bytes() == bad


def test_the_damaged_file_is_copied_before_the_edit_acts(tmp_path, monkeypatch):
    fleet = new_fleet(tmp_path)
    with fleet.edit() as st:
        st["queue"]["paused"] = True
    fleet.state_file.write_bytes(b"{")
    ran = []
    monkeypatch.setattr(rulz_fleet.shutil, "copy2", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(rulz_fleet.StateDamaged, match="could not be copied"):
        with fleet.edit():
            ran.append(1)  # (a dispatch started from here would run with nothing saved)
    assert ran == [] and fleet.state_file.read_bytes() == b"{"


def test_a_refused_edit_does_not_copy_the_damaged_file_again(tmp_path):
    fleet = new_fleet(tmp_path)
    with fleet.edit() as st:
        st["queue"]["paused"] = True
    fleet.state_file.write_bytes(b"{")
    for _ in range(3):
        with pytest.raises(rulz_fleet.Refused):
            with fleet.edit():
                raise rulz_fleet.Refused("no such entry")
    assert len(list(fleet.home.glob("state.json.corrupt-*"))) == 1


def test_download_settings_come_from_the_backup_when_the_state_is_damaged(tmp_path):
    fleet = new_fleet(tmp_path)
    chosen = tmp_path / "my downloads"
    chosen.mkdir()
    with fleet.edit() as st:
        st["settings"]["pulls_dir"] = str(chosen)
    fleet.state_file.write_bytes(b"{")
    assert new_fleet(tmp_path).pulls == chosen  # (a new object: no cached settings)


def test_hold_lets_go_when_recovery_fails(tmp_path, monkeypatch):
    fleet = new_fleet(tmp_path)

    def boom():
        raise RuntimeError("broke")

    monkeypatch.setattr(fleet, "recover", boom)
    with pytest.raises(RuntimeError):
        fleet.hold()
    assert fleet.ticker is None


def test_a_loop_that_already_looks_says_the_state_is_damaged(tmp_path):
    fleet = new_fleet(tmp_path)
    with fleet.edit() as st:
        st["queue"]["waiting"].append({"id": "e1", "job": "keep-me"})
    assert fleet.hold()
    try:
        fleet.state_file.write_bytes(b"")
        fleet.bak_file.unlink()
        with pytest.raises(rulz_fleet.StateDamaged):
            fleet.step()  # not "nothing to look at" from the empty defaults
    finally:
        fleet.release()
    assert fleet.state_file.read_bytes() == b""


def test_cleanup_leaves_a_folder_extract_did_not_name(tmp_path):
    dest = tmp_path / "d"
    mine = dest / ".rulz_partial-archive"
    (mine / "job").mkdir(parents=True)
    (mine / "job" / "x").write_bytes(b"x")
    remote.extract(io.BytesIO(tar_of([("job/a.log", b"a")])), dest)
    assert (mine / "job" / "x").read_bytes() == b"x"


def test_any_failure_to_put_a_file_in_place_keeps_the_staged_copy(tmp_path):
    dest = tmp_path / "d"
    dest.mkdir()
    (dest / "job").write_bytes(b"a file where the folder would go")
    with pytest.raises(OSError, match="rulz_partial"):
        remote.extract(io.BytesIO(tar_of([("job/a.log", b"new")])), dest)
    staged = list(dest.glob(".rulz_partial-*/job/a.log"))
    assert len(staged) == 1 and staged[0].read_bytes() == b"new"


def test_the_webui_fleet_loop_slows_down_on_a_damaged_state():
    from types import SimpleNamespace

    from rulzmusic.webui import vastui

    def step():
        raise rulz_fleet.StateDamaged("The Fleet's state file is damaged")

    waits = []
    services = SimpleNamespace(get_fleet=lambda: SimpleNamespace(step=step))
    vastui.fleet_loop(services, every=2.0, sleep=waits.append, rounds=1)
    assert waits == [30.0]


def test_a_backup_with_damaged_races_is_not_used(tmp_path):
    fleet = new_fleet(tmp_path)
    with fleet.edit() as st:
        st["queue"]["paused"] = True
    fleet.state_file.write_bytes(b'{"queue": null}')
    fleet.bak_file.write_bytes(b'{"races": null}')
    with pytest.raises(rulz_fleet.StateDamaged):
        with fleet.edit():
            pass
    assert fleet.bak_file.read_bytes() == b'{"races": null}'


def test_settings_from_the_backup_are_not_cached(tmp_path):
    import json
    import time as _time

    fleet = new_fleet(tmp_path)
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    with fleet.edit() as st:
        st["settings"]["pulls_dir"] = str(first)
    fleet.state_file.write_bytes(b"{")
    old = _time.time() - 60
    os.utime(fleet.state_file, (old, old))  # an old damaged file: its settings would be cached
    assert fleet.pulls == first
    data = json.loads(fleet.bak_file.read_text(encoding="utf-8"))
    data["settings"]["pulls_dir"] = str(second)  # the backup mended by hand
    fleet.bak_file.write_text(json.dumps(data), encoding="utf-8")
    assert fleet.pulls == second
