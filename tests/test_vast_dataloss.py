"""Two data-loss bugs in scripts/vast, found by the RulZ Music Trainer audit (2026-12-13) in its adapted copies of
these modules and checked here against the Trainer's own code.

B1: a state.json that exists but cannot be read or parsed was read as an empty state, and the next edit wrote
    the defaults over it: the queue, instances, races and watches were gone.
B2: a download was unpacked straight over the local files, so an ssh connection dropped in the middle of a file left
    a truncated file in place of a good export or checkpoint.
B3: fetch did not say which asked-for files never arrived, so a pull counted them as fetched.
No ssh and no GPU."""
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))
sys.path.insert(0, str(Path(__file__).parent))

import rulz_fleet  # noqa: E402
import rulz_remote as remote  # noqa: E402
from rulz_fleet import Fleet  # noqa: E402
from rulztrainer import storage  # noqa: E402
from test_vast_fleet import World  # noqa: E402


# ---------------------------------------------------------------- B1: a damaged state file


def new_fleet(tmp_path):
    return Fleet(home=tmp_path / "fleet", list_instances=lambda: [])


def test_b1_a_truncated_state_file_is_not_overwritten_by_defaults(tmp_path):
    fleet = new_fleet(tmp_path)
    looker = new_fleet(tmp_path)
    with fleet.edit() as st:
        st["queue"]["waiting"].append({"id": "e1", "job": "keep-me"})
    assert looker.hold()  # a loop that was already looking when the file broke
    state = fleet.state_file
    state.write_bytes(b"")  # truncated, as after a crash or a full disk
    (fleet.home / "state.json.bak").unlink(missing_ok=True)  # nothing good to fall back to
    assert fleet.read()["queue"]["waiting"] == []  # the display still gets defaults
    with pytest.raises(rulz_fleet.StateDamaged, match="state.json"):
        with fleet.edit() as st:
            st["queue"]["paused"] = True
    assert state.read_bytes() == b""  # untouched: not rewritten with defaults
    with pytest.raises(rulz_fleet.StateDamaged):
        fleet.tick()  # the looker refuses too: nothing is dispatched from an empty picture
    with pytest.raises(rulz_fleet.StateDamaged):
        fleet.check_state()
    with pytest.raises(rulz_fleet.StateDamaged):
        looker.step()  # a loop's look says so instead of idling as if nothing were queued
    looker.ticker.close()
    looker.ticker = None
    with pytest.raises(rulz_fleet.StateDamaged):
        fleet.step()  # becoming the looker (its recovery edits the state) refuses too ...
    assert fleet.ticker is None  # ... and lets go, so the next look recovers once the file is fixed
    assert state.read_bytes() == b""
    assert issubclass(rulz_fleet.StateDamaged, rulz_fleet.Refused)  # shown as a refusal by the pages and the CLI


def test_b1_a_damaged_file_is_restored_from_the_last_good_copy_and_kept(tmp_path):
    fleet = new_fleet(tmp_path)
    with fleet.edit() as st:
        st["queue"]["waiting"].append({"id": "e1", "job": "keep-me"})
    fleet.state_file.write_bytes(b'{"queue": {"waiting": [')  # cut mid-write
    assert [e["job"] for e in fleet.read()["queue"]["waiting"]] == ["keep-me"]  # from state.json.bak
    with fleet.edit() as st:
        st["queue"]["paused"] = True
    kept = list(fleet.home.glob("state.json.corrupt-*"))
    assert len(kept) == 1 and kept[0].read_bytes() == b'{"queue": {"waiting": ['
    now = json.loads(fleet.state_file.read_text(encoding="utf-8"))
    assert now["queue"]["paused"] is True and [e["job"] for e in now["queue"]["waiting"]] == ["keep-me"]
    assert json.loads(fleet.bak_file.read_text(encoding="utf-8"))["queue"]["paused"] is True


def test_b1_a_state_that_is_not_an_object_counts_as_damaged(tmp_path):
    fleet = new_fleet(tmp_path)
    with fleet.edit() as st:
        st["queue"]["paused"] = True
    fleet.bak_file.unlink()
    fleet.state_file.write_text("[]", encoding="utf-8")
    with pytest.raises(rulz_fleet.StateDamaged):
        with fleet.edit():
            pass
    assert fleet.state_file.read_text(encoding="utf-8") == "[]"


def test_b1_only_a_missing_file_is_a_new_state_and_an_unreadable_one_is_retried(tmp_path, monkeypatch):
    fleet = new_fleet(tmp_path)
    with fleet.edit() as st:  # no file yet: a new, empty state is written
        st["queue"]["paused"] = True
    assert fleet.state_file.is_file() and fleet.bak_file.is_file()
    real = Path.read_bytes
    calls = []

    def flaky(self):
        if self == fleet.state_file and len(calls) < 3:
            calls.append(1)
            raise PermissionError("sharing violation")  # another process is replacing the file
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", flaky)
    monkeypatch.setattr(rulz_fleet.time, "sleep", lambda s: None)
    assert fleet.read()["queue"]["paused"] is True and len(calls) == 3  # retried, then read


def test_b1_an_unreadable_file_that_stays_unreadable_refuses_the_edit(tmp_path, monkeypatch):
    fleet = new_fleet(tmp_path)
    with fleet.edit() as st:
        st["queue"]["paused"] = True
    fleet.bak_file.unlink()
    real = Path.read_bytes

    def broken(self):
        if self == fleet.state_file:
            raise PermissionError("locked")
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", broken)
    monkeypatch.setattr(rulz_fleet.time, "sleep", lambda s: None)
    with pytest.raises(rulz_fleet.StateDamaged):
        with fleet.edit() as st:
            st["queue"]["paused"] = False
    monkeypatch.undo()
    assert json.loads(fleet.state_file.read_text(encoding="utf-8"))["queue"]["paused"] is True


def test_b1_the_cli_says_so_instead_of_crashing(tmp_path, monkeypatch, capsys):
    home = tmp_path / "vast"
    (home / "fleet").mkdir(parents=True)
    (home / "fleet" / "state.json").write_bytes(b"")
    monkeypatch.setattr(remote, "STATE", home)
    monkeypatch.setattr(rulz_fleet, "Fleet", lambda **kw: Fleet(home=home / "fleet", list_instances=lambda: []))
    assert rulz_fleet.main(["queue", "pause"]) == 1
    assert "[refused]" in capsys.readouterr().err
    assert (home / "fleet" / "state.json").read_bytes() == b""


# ---------------------------------------------------------------- B2 / B3: downloads


def tar_of(members) -> bytes:
    """A tar of (name, bytes) files, or (name, None, linkname) hard links."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=tarfile.GNU_FORMAT) as tar:
        for member in members:
            info = tarfile.TarInfo(member[0])
            if len(member) == 3:
                info.type, info.linkname = tarfile.LNKTYPE, member[2]
                tar.addfile(info)
            else:
                info.size = len(member[1])
                tar.addfile(info, io.BytesIO(member[1]))
    return out.getvalue()


def partials(dest: Path) -> list[Path]:
    return [p for p in dest.iterdir() if p.name.startswith(remote.PARTIAL_PREFIX)]


@pytest.mark.parametrize("listed", [False, True])
def test_b2_a_stream_cut_mid_member_never_truncates_a_good_local_file(tmp_path, listed):
    dest = tmp_path / "d"
    (dest / "job").mkdir(parents=True)
    (dest / "job" / "a.log").write_bytes(b"old-a")
    (dest / "job" / "big.bin").write_bytes(b"G" * 4000)  # a good local file
    data = tar_of([("job/a.log", b"new-a"), ("job/big.bin", b"N" * 4000)])
    cut = data[:512 + 512 + 512 + 1500]  # a.log whole, big.bin cut after 1,500 of its bytes
    allowed = ["job/a.log", "job/big.bin"] if listed else None
    with pytest.raises((tarfile.TarError, OSError)):
        remote.extract(io.BytesIO(cut), dest, allowed=allowed)
    assert (dest / "job" / "big.bin").read_bytes() == b"G" * 4000  # untouched: not 0 bytes, not half new
    assert (dest / "job" / "a.log").read_bytes() == b"new-a"  # what finished is kept
    assert not partials(dest)  # no staging left


def test_b2_a_whole_stream_lands_and_reports_what_it_wrote(tmp_path):
    dest = tmp_path / "d"
    seen = []
    written = remote.extract(io.BytesIO(tar_of([("job/a.log", b"a"), ("job/sub/b.bin", b"bb")])), dest,
                             progress=lambda b, f: seen.append(f), allowed=["job/a.log", "job/sub/b.bin"])
    assert sorted(written) == ["job/a.log", "job/sub/b.bin"]
    assert (dest / "job" / "a.log").read_bytes() == b"a" and (dest / "job" / "sub" / "b.bin").read_bytes() == b"bb"
    assert sum(seen) == 2 and not partials(dest)


def test_b2_a_hard_link_to_a_listed_file_still_lands_as_a_whole_copy(tmp_path):
    """The Trainer allows a hard link to a listed file the stream already wrote (GNU tar sends a picture remote render
    linked as one); with each file moved into place as it finishes, the link is made from the file in dest."""
    dest = tmp_path / "d"
    data = tar_of([("job/a.png", b"picture"), ("job/b.png", None, "job/a.png")])
    written = remote.extract(io.BytesIO(data), dest, allowed=["job/a.png", "job/b.png"])
    assert sorted(written) == ["job/a.png", "job/b.png"]
    assert (dest / "job" / "a.png").read_bytes() == b"picture" == (dest / "job" / "b.png").read_bytes()
    assert not partials(dest)


def test_b2_an_unlisted_member_is_still_refused_before_it_is_written(tmp_path):
    dest = tmp_path / "d"
    with pytest.raises(tarfile.TarError):
        remote.extract(io.BytesIO(tar_of([("job/a.log", b"a"), ("other/x.bin", b"x")])), dest,
                       allowed=["job/a.log"])
    assert not (dest / "other").exists() and not partials(dest)


def _folder_link(link, target):
    """A directory symlink, or on Windows without the symlink right a junction; None when neither can be made."""
    try:
        os.symlink(target, link, target_is_directory=True)
        return link
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        try:
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
            return link
        except OSError:
            pass
    return None


def test_b2_a_folder_link_inside_dest_cannot_carry_a_file_outside(tmp_path):
    dest, outside = tmp_path / "d", tmp_path / "outside"
    dest.mkdir()
    outside.mkdir()
    (outside / "model.safetensors").write_bytes(b"precious")
    if _folder_link(dest / "checkpoints", outside) is None:
        pytest.skip("cannot make a folder link here")
    with pytest.raises(tarfile.TarError, match="outside"):
        remote.extract(io.BytesIO(tar_of([("checkpoints/model.safetensors", b"evil")])), dest)
    assert (outside / "model.safetensors").read_bytes() == b"precious"


@pytest.mark.skipif(os.name != "nt", reason="drive letters")
def test_b2_a_link_to_another_drive_counts_as_outside():
    assert remote.lands_inside(r"C:\runs\d", r"C:\runs\d\job\a.log")
    assert not remote.lands_inside(r"C:\runs\d", r"C:\runs\other\a.log")
    assert not remote.lands_inside(r"C:\runs\d", r"D:\elsewhere\a.log")  # commonpath raises: no crash, outside


def test_b2_a_file_that_cannot_be_replaced_stays_staged_and_the_error_says_where(tmp_path, monkeypatch):
    dest = tmp_path / "d"
    (dest / "job").mkdir(parents=True)
    (dest / "job" / "a.log").write_bytes(b"old")

    def denied(src, dst):
        raise PermissionError("open in another program")

    monkeypatch.setattr(remote.os, "replace", denied)
    monkeypatch.setattr(remote.time, "sleep", lambda s: None)
    with pytest.raises(OSError, match="rulz_partial"):
        remote.extract(io.BytesIO(tar_of([("job/a.log", b"new")])), dest)
    monkeypatch.undo()
    assert (dest / "job" / "a.log").read_bytes() == b"old"
    staged = list(dest.glob(".rulz_partial-*/job/a.log"))
    assert len(staged) == 1 and staged[0].read_bytes() == b"new"


def test_b2_stale_staging_folders_of_a_crashed_pull_are_removed(tmp_path):
    dest = tmp_path / "d"
    dest.mkdir()
    dead = 2 ** 22 + 12345
    while storage.pid_alive(dead):
        dead += 1
    old_pid = dest / f"{remote.PARTIAL_PREFIX}{dead}-aaaaaaaa"
    old_day = dest / f"{remote.PARTIAL_PREFIX}{os.getpid()}-bbbbbbbb"
    fresh = dest / f"{remote.PARTIAL_PREFIX}{os.getpid()}-cccccccc"
    mine = dest / ".rulz_partial-archive"  # (review) a folder extract did not name is never removed
    for p in (old_pid, old_day, fresh, mine):
        (p / "job").mkdir(parents=True)
        (p / "job" / "x").write_bytes(b"x")
    long_ago = time.time() - 2 * 24 * 3600
    os.utime(old_day, (long_ago, long_ago))
    remote.extract(io.BytesIO(tar_of([("job/a.log", b"a")])), dest)
    assert not old_pid.exists() and not old_day.exists()  # dead pid; a live pid but over a day old
    assert fresh.exists()  # a live pull's folder (fresh, live pid) is left alone
    assert (mine / "job" / "x").read_bytes() == b"x"
    assert (dest / "job" / "a.log").read_bytes() == b"a"


def test_b3_fetch_reports_the_files_that_were_not_in_the_tar(tmp_path, monkeypatch):
    stream = tar_of([("job/a.log", b"a")])  # job/ckpt-old.bin rotated away on the instance after the listing

    class Proc:
        returncode = 0

        def __init__(self, *a, **kw):
            self.stdin, self.stdout = io.BytesIO(), io.BytesIO(stream)
            self.stdin.close = lambda: None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(remote.subprocess, "Popen", Proc)
    target = type("T", (), {"command": lambda self, *a, **kw: ["ssh"]})()
    missing = remote.fetch(target, "/base", ["job/a.log", "job/ckpt-old.bin"], tmp_path)
    assert missing == ["job/ckpt-old.bin"] and (tmp_path / "job" / "a.log").read_bytes() == b"a"


def test_b3_a_pull_does_not_count_a_missing_file_as_fetched(tmp_path):
    world = World(tmp_path, 1)
    world.machines["1"].run("a")
    world.tick()

    def fetch(target, base, files, dest, progress=None):
        got = [n for n in files if n.endswith("best.bin")]
        for name in got:
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            (dest / name).write_bytes(b"12345")
        return [n for n in files if n not in got]

    world.fleet.fetch = fetch
    key = world.fleet.find_run("a")["key"]
    before = world.fleet.load_run(key).get("downloaded_files", 0)
    result = world.fleet.pull_now(key, ["best", "loras"])
    assert "error" not in result and result["fetched"] == 1 and result["mb"] == round(5 / 1e6, 1)
    assert world.fleet.load_run(key)["downloaded_files"] == before + 1


def test_b3_a_fetch_that_returns_nothing_still_counts_everything(tmp_path):
    """Fakes and older fetches return None: every asked-for file counts, as before."""
    world = World(tmp_path, 1)
    world.machines["1"].run("a")
    world.tick()
    result = world.fleet.pull_now(world.fleet.find_run("a")["key"], ["best", "loras"])
    assert result["fetched"] == 2


# ---------------------------------------------------------------- review fixes (Codex, 2026-12-14)


@pytest.mark.parametrize("bad", [b'{"queue": null}', b'{"queue": {"waiting": 3}}', b'{"settings": []}',
                                 b"[" * 100000 + b"]" * 100000], ids=["null", "list", "settings", "deep"])
def test_review_a_wrongly_shaped_or_too_deep_state_counts_as_damaged(tmp_path, bad):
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


def test_review_the_damaged_file_is_copied_before_the_edit_acts(tmp_path, monkeypatch):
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


def test_review_download_settings_come_from_the_backup_when_the_state_is_damaged(tmp_path):
    fleet = new_fleet(tmp_path)
    chosen = tmp_path / "my downloads"
    chosen.mkdir()
    with fleet.edit() as st:
        st["settings"]["pulls_dir"] = str(chosen)
    fleet.state_file.write_bytes(b"{")
    other = new_fleet(tmp_path)  # no cache
    assert other.pulls == chosen


def test_review_hold_lets_go_when_recovery_fails(tmp_path, monkeypatch):
    fleet = new_fleet(tmp_path)

    def boom():
        raise RuntimeError("broke")

    monkeypatch.setattr(fleet, "recover", boom)
    with pytest.raises(RuntimeError):
        fleet.hold()
    assert fleet.ticker is None


def test_review_any_failure_to_put_a_file_in_place_keeps_the_staged_copy(tmp_path):
    dest = tmp_path / "d"
    dest.mkdir()
    (dest / "job").write_bytes(b"a file where the folder would go")
    with pytest.raises(OSError, match="rulz_partial"):
        remote.extract(io.BytesIO(tar_of([("job/a.log", b"new")])), dest)
    staged = list(dest.glob(".rulz_partial-*/job/a.log"))
    assert len(staged) == 1 and staged[0].read_bytes() == b"new"


def test_review_a_hard_link_copy_keeps_the_time_and_counts_as_a_file(tmp_path):
    dest = tmp_path / "d"
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=tarfile.GNU_FORMAT) as tar:
        info = tarfile.TarInfo("job/a.png")
        info.size, info.mtime = 3, 1_600_000_000
        tar.addfile(info, io.BytesIO(b"png"))
        link = tarfile.TarInfo("job/b.png")
        link.type, link.linkname, link.mtime = tarfile.LNKTYPE, "job/a.png", 1_600_000_000
        tar.addfile(link)
    files = []
    remote.extract(io.BytesIO(out.getvalue()), dest, progress=lambda b, f: files.append(f),
                   allowed=["job/a.png", "job/b.png"])
    assert int((dest / "job" / "b.png").stat().st_mtime) == 1_600_000_000
    assert sum(files) == 2


def test_review_a_symlink_through_a_folder_link_cannot_lead_outside(tmp_path):
    dest, outside = tmp_path / "d", tmp_path / "outside"
    dest.mkdir()
    outside.mkdir()
    if _folder_link(dest / "jump", outside) is None:
        pytest.skip("cannot make a folder link here")
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tar:
        info = tarfile.TarInfo("job/evil")
        info.type, info.linkname = tarfile.SYMTYPE, "../jump/x"
        tar.addfile(info)
    with pytest.raises((tarfile.TarError, OSError)):
        remote.extract(io.BytesIO(out.getvalue()), dest)
    assert not (dest / "job" / "evil").exists() and not os.path.islink(dest / "job" / "evil")


def test_review_a_lora_test_pull_with_a_missing_file_is_not_marked_pulled(tmp_path):
    import webui

    class RR:
        def fleet_move_in_progress(self):
            return None

        def pull_plan(self, files, dest):
            return files

        def fetch(self, remote_, base, files, dest, progress=None):
            return files[1:]

    pulls = tmp_path / "pulls"
    dest = pulls / "7" / "_tests" / "t20261214-000000-abcd"
    dest.mkdir(parents=True)
    listing = {"base": "/out", "files": [{"path": "a.png", "size": 1}, {"path": "b.png", "size": 1}]}
    target = type("R", (), {"agent_json": lambda self, *a: listing})()
    with pytest.raises(OSError, match="did not arrive"):
        webui.lt_pull_once(target, dest, 7, "t20261214-000000-abcd", rr=RR(), pulls=pulls)
    assert not (webui.lt_read_json(dest / webui.LT_REMOTE_MARK) or {}).get("pulled")


def test_review2_a_refused_edit_does_not_copy_the_damaged_file_again(tmp_path):
    fleet = new_fleet(tmp_path)
    with fleet.edit() as st:
        st["queue"]["paused"] = True
    fleet.state_file.write_bytes(b"{")
    for _ in range(3):
        with pytest.raises(rulz_fleet.Refused):
            with fleet.edit():
                raise rulz_fleet.Refused("no such entry")
    assert len(list(fleet.home.glob("state.json.corrupt-*"))) == 1


@pytest.mark.skipif(os.name == "nt", reason="a backslash separates parts on Windows")
@pytest.mark.parametrize("members", [[("job\\a.png", b"x")],
                                     [("job/a.png", b"x"), ("job/b.png", None, "job\\a.png")]])
def test_review2_a_backslash_name_is_refused_where_it_is_not_a_separator(tmp_path, members):
    dest = tmp_path / "d"
    with pytest.raises(tarfile.TarError):
        remote.extract(io.BytesIO(tar_of(members)), dest, allowed=["job/a.png", "job/b.png"])
    assert not (dest / "job" / "b.png").exists() and not (dest / "job\\a.png").exists()
