"""The vast.ai audit fixes (2026-12): one test per finding, each fails on the code before the fix. No ssh, no vast.ai,
no GPU: fakes only.

B1 a damaged Fleet state file is never overwritten with defaults; B2 an interrupted download never truncates a good
local file; B3 files missing from the tar are not counted as fetched; B4 a stuck render bridge is cut after an
inactivity deadline; B5 provision_music.sh never deletes a non-git .src folder; B6 a trainer whose record cannot be
written is stopped; B7 a bad port in a notification URL; F1 a run that started is not sent to another instance;
F2 filehash.json is read and written once per folder."""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

# MT: never the user's real ~/.rulz_music_vast (the state folder is read when the modules are imported)
os.environ.setdefault("RULZMUSIC_VAST_HOME", tempfile.mkdtemp(prefix="rulz_music_vast_tests_"))

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_files  # noqa: E402
import rulz_fleet  # noqa: E402
import rulz_remote as remote  # noqa: E402
from rulz_fleet import Fleet, StateDamaged  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from test_vast_fleet import World  # noqa: E402


# ---------------------------------------------------------------- B1: a damaged state file


def new_fleet(tmp_path):
    return Fleet(home=tmp_path / "fleet", list_instances=lambda: [])


def test_b1_a_truncated_state_file_is_not_overwritten_by_defaults(tmp_path):
    fleet = new_fleet(tmp_path)
    with fleet.edit() as st:
        st["queue"]["waiting"].append({"id": "e1", "job": "keep-me"})
    state = fleet.state_file
    state.write_bytes(b"")  # truncated, as after a crash or a full disk
    bak = fleet.bak_file
    bak.unlink()  # nothing good to fall back to
    assert fleet.read()["queue"]["waiting"] == []  # the display still gets defaults
    with pytest.raises(StateDamaged, match="state.json"):
        with fleet.edit() as st:
            st["queue"]["paused"] = True
    assert state.read_bytes() == b""  # untouched: not rewritten with defaults
    with pytest.raises(StateDamaged):
        fleet.tick()  # the daemon's look refuses too: nothing is dispatched from an empty picture
    with pytest.raises(StateDamaged):
        fleet.check_state()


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
    with pytest.raises(StateDamaged):
        with fleet.edit() as st:
            st["queue"]["paused"] = False
    monkeypatch.undo()
    assert json.loads(fleet.state_file.read_text(encoding="utf-8"))["queue"]["paused"] is True


def test_b1_the_after_queue_check_counts_an_unreadable_fleet_as_a_blocker(tmp_path, monkeypatch):
    """rulzmusic/webui/watchers.py reads state.json itself: damaged (or unreadable) is "Could not read", never an
    empty queue (checked, no change needed)."""
    from rulzmusic.webui import watchers

    home = tmp_path / "fleet"
    home.mkdir()
    (home / "state.json").write_bytes(b"")
    monkeypatch.setattr(watchers, "_identity", lambda: SimpleNamespace(state_home=lambda: tmp_path))
    with pytest.raises(ValueError):
        watchers._fleet()


# ---------------------------------------------------------------- B2 / B3: downloads


def tar_of(members: list[tuple[str, bytes]]) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return out.getvalue()


def test_b2_a_stream_cut_mid_member_never_truncates_a_good_local_file(tmp_path):
    dest = tmp_path / "d"
    (dest / "job").mkdir(parents=True)
    (dest / "job" / "a.log").write_bytes(b"old-a")
    (dest / "job" / "big.bin").write_bytes(b"G" * 4000)  # a good local file
    data = tar_of([("job/a.log", b"new-a"), ("job/big.bin", b"N" * 4000)])
    cut = data[:512 + 512 + 512 + 1500]  # a.log whole, big.bin cut after 1,500 of its bytes
    with pytest.raises((tarfile.TarError, OSError)):
        remote.extract(io.BytesIO(cut), dest)
    assert (dest / "job" / "big.bin").read_bytes() == b"G" * 4000  # untouched: not 0 bytes, not half new
    assert (dest / "job" / "a.log").read_bytes() == b"new-a"  # what finished is kept
    assert not [p for p in dest.iterdir() if p.name.startswith(".rulz_partial-")]  # no staging left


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


def test_b2_review_a_folder_link_inside_dest_cannot_carry_a_file_outside(tmp_path):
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
def test_b2_review_a_link_to_another_drive_counts_as_outside():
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
    assert (dest / "job" / "a.log").read_bytes() == b"old"
    staged = list(dest.glob(".rulz_partial-*/job/a.log"))
    assert len(staged) == 1 and staged[0].read_bytes() == b"new"


def test_b2_stale_staging_folders_of_a_crashed_pull_are_removed(tmp_path):
    dest = tmp_path / "d"
    dest.mkdir()
    import _storage

    dead = 2 ** 22 + 12345
    while _storage.pid_alive(dead):
        dead += 1
    old_pid = dest / f".rulz_partial-{dead}-aaaaaaaa"
    old_day = dest / f".rulz_partial-{os.getpid()}-bbbbbbbb"
    fresh = dest / f".rulz_partial-{os.getpid()}-cccccccc"
    for p in (old_pid, old_day, fresh):
        (p / "job").mkdir(parents=True)
        (p / "job" / "x").write_bytes(b"x")
    long_ago = time.time() - 2 * 24 * 3600
    os.utime(old_day, (long_ago, long_ago))
    remote.extract(io.BytesIO(tar_of([("job/a.log", b"a")])), dest)
    assert not old_pid.exists() and not old_day.exists()  # dead pid; a live pid but over a day old
    assert fresh.exists()  # a live pull's folder (fresh, live pid) is left alone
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
    world.machines["1"].listing = {"base": "/out", "files": [{"path": "job1/a.log", "size": 5},
                                                              {"path": "job1/ckpt-old.bin", "size": 7}]}
    machine = world.machines["1"]
    machine.run("job1", entry="x")
    world.tick()
    machine.finish()
    world.tick()

    def fetch(target, base, files, dest, progress=None):
        for name in files:
            if name == "job1/a.log":
                (dest / name).parent.mkdir(parents=True, exist_ok=True)
                (dest / name).write_bytes(b"12345")
        return [f for f in files if f != "job1/a.log"]

    world.fleet.fetch = fetch
    key = world.fleet.runs(instance=1)[0]["key"]
    result = world.fleet.pull_now(key, ["logs"])
    assert result.get("error") is None and result["fetched"] == 1 and result["mb"] == round(5 / 1e6, 1)
    assert world.fleet.load_run(key)["downloaded_files"] == 1


# ---------------------------------------------------------------- B4: a stuck render bridge


def test_b4_a_bridge_that_stops_answering_is_cut_after_the_inactivity_deadline():
    from rulzmusic import renderhelper as rh

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE)
    bridge = rh.Bridge(proc)
    bridge.idle_timeout = 0.5
    try:
        started = time.monotonic()
        with pytest.raises(rh.Disconnected, match="nothing for"):
            bridge.call("hello", protocol=1)
        assert time.monotonic() - started < 10
        proc.wait(timeout=10)  # ssh was killed (it would sleep for two minutes)
    finally:
        bridge.close()
    assert not [t for t in bridge._threads if t.is_alive()]  # no watchdog or reader left behind


def test_b4_progress_resets_the_inactivity_timer_and_a_quiet_bridge_between_calls_is_left_alone():
    from rulzmusic import renderhelper as rh

    reply = json.dumps({"ok": True}).encode()
    frame = rh.MAGIC + len(reply).to_bytes(4, "big") + reply + (0).to_bytes(8, "big")
    # sends the reply one byte every 0.15 s: slower in total than the 0.5 s deadline, never silent for 0.5 s
    script = ("import sys,time\nsys.stdin.buffer.read(4)\nf=%r\nfor i in range(len(f)):\n"
              " sys.stdout.buffer.write(f[i:i+1]); sys.stdout.buffer.flush(); time.sleep(0.15)\n"
              "time.sleep(30)\n") % frame
    proc = subprocess.Popen([sys.executable, "-c", script], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    bridge = rh.Bridge(proc)
    bridge.idle_timeout = 0.8
    try:
        time.sleep(1.2)  # idle between calls: not armed, so not killed
        assert proc.poll() is None
        got, body = bridge.call("hello", protocol=1)
        assert got == {"ok": True} and body == b""
    finally:
        bridge.close()
    assert proc.poll() is not None


# ---------------------------------------------------------------- F1: a start whose answer was not understood


def _wrap_start(machine, code, out, err):
    real = machine.answer

    def answer(args, config):
        got = real(args, config)
        if args[0] == "start" and "--dry-run" not in args:
            return code, out, err  # the run started there, but this is what came back
        return got

    machine.answer = answer


@pytest.mark.parametrize("code,out,err", [(0, b"garbage, no json", b""), (0, b"", b""),
                                          (0, b'{"message": "started"}', b""),  # review: an answer of unknown shape
                                          (0, b'{"race": "another-race"}', b""),  # review 2: not this entry's race
                                          (1, b"", b"Traceback (most recent call last): boom")])
def test_f1_a_run_that_started_is_not_sent_to_another_instance(tmp_path, code, out, err):
    world = World(tmp_path, 1, 2)
    world.machines["2"].run("busy")  # only instance 1 is free; instance 2 would take it after a "refusal"
    _wrap_start(world.machines["1"], code, out, err)
    world.fleet.enqueue("q1", {"steps": 100})
    world.tick()
    world.machines["2"].finish()
    world.tick()
    world.tick()
    assert world.starts(1) == ["q1"] and world.starts(2) == []  # trained once
    assert world.fleet.read()["queue"]["waiting"] == []
    assert [e["job"] for e in world.kinds("dispatched")] == ["q1"]


def test_f1_a_real_refusal_is_still_a_refusal_and_the_last_json_line_counts(tmp_path):
    world = World(tmp_path, 1, 2)
    world.machines["1"].refuse = "no room"
    world.fleet.enqueue("q1", {"steps": 100})
    world.tick()
    world.tick()
    assert world.starts(1) == [] and world.starts(2) == ["q1"]  # a refusal goes on to the next instance
    assert Fleet.last_json(b'warning: x\n{"job": "q", "state": "running"}\n') == {"job": "q", "state": "running"}
    assert Fleet.last_json(b"nothing here") is None


# ---------------------------------------------------------------- F2: the file hash cache


def test_f2_a_folder_reads_and_writes_the_cache_once_and_drops_entries_of_gone_files(tmp_path, monkeypatch):
    tree = tmp_path / "tree"
    tree.mkdir()
    for i in range(40):
        (tree / f"f{i:03d}.bin").write_bytes(os.urandom(300) + bytes([i]))
    home = tmp_path / "home"
    reads, writes = [], []
    real_read, real_write = rulz_files._read_cache, rulz_files._write_cache
    monkeypatch.setattr(rulz_files, "_read_cache", lambda p: (reads.append(1), real_read(p))[1])
    monkeypatch.setattr(rulz_files, "_write_cache", lambda p, d: (writes.append(1), real_write(p, d))[1])
    first, files = rulz_files.tree_digest(tree, home=home)
    assert len(reads) <= 2 and len(writes) == 1  # not one read and one write per file
    reads.clear(), writes.clear()
    again, _ = rulz_files.tree_digest(tree, home=home)
    assert again == first and len(reads) <= 2 and len(writes) == 0  # cached: nothing to write
    lines = [f"{f['rel']}\t{f['size']}\t{hashlib.sha256((tree / f['rel']).read_bytes()).hexdigest()}" for f in files]
    assert first == hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    gone = tree / "f000.bin"
    key = str(gone.resolve())
    assert key in json.loads((home / "filehash.json").read_text(encoding="utf-8"))
    gone.unlink()
    rulz_files.tree_digest(tree, home=home)
    assert key not in json.loads((home / "filehash.json").read_text(encoding="utf-8"))


def test_f2_a_cancelled_folder_keeps_what_it_had_hashed(tmp_path):
    tree = tmp_path / "tree"
    tree.mkdir()
    for i in range(5):
        (tree / f"f{i}.bin").write_bytes(bytes([i]) * 100)
    seen = []

    def cancel():
        seen.append(1)
        return len(seen) > 5  # two checks per small file: the third file is cancelled

    with pytest.raises(rulz_files.Cancelled):
        rulz_files.tree_digest(tree, home=tmp_path / "home", cancel=cancel)
    assert len(json.loads((tmp_path / "home" / "filehash.json").read_text(encoding="utf-8"))) == 2  # the two finished files


def test_f2_a_single_file_digest_still_works_and_is_cached(tmp_path):
    f = tmp_path / "one.bin"
    f.write_bytes(b"abc")
    assert rulz_files.digest(f, home=tmp_path / "h") == hashlib.sha256(b"abc").hexdigest()
    assert str(f.resolve()) in json.loads((tmp_path / "h" / "filehash.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- B5: provision_music.sh


def _bash():
    for candidate in (shutil.which("bash"),):
        if not candidate:
            continue
        try:
            done = subprocess.run([candidate, "-c", "echo ok; command -v cygpath >/dev/null && echo cyg"],
                                  capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if done.returncode == 0 and "ok" in done.stdout:
            return candidate, "cyg" in done.stdout
    return None, False


def test_b5_provisioning_never_deletes_a_non_git_src_folder(tmp_path):
    bash, cyg = _bash()
    if bash is None or (os.name == "nt" and not cyg):  # Windows: Git Bash only (a WSL bash.exe cannot see C:\ paths)
        pytest.skip("no usable bash")
    work = tmp_path / "ws"
    src = work / "RulzMusicTrainer.src"
    src.mkdir(parents=True)
    (src / "precious.txt").write_text("keep", encoding="utf-8")

    def posix(p: Path) -> str:
        if cyg:
            return subprocess.run([bash, "-c", 'cygpath -u "$1"', "_", str(p)], capture_output=True,
                                  text=True).stdout.strip()
        return p.as_posix()

    env = dict(os.environ, WORKSPACE=posix(work), RULZMUSIC_SUBDIR="apps/rulz-music-trainer",
               RULZMUSIC_REPO=posix(tmp_path / "no-such-repo"))
    script = REPO / "scripts" / "vast" / "provision_music.sh"
    done = subprocess.run([bash, posix(script)], env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 1 and "not a git checkout" in (done.stdout + done.stderr)
    assert (src / "precious.txt").read_text(encoding="utf-8") == "keep"


# ---------------------------------------------------------------- B6: a trainer without its record


def test_b6_a_trainer_whose_record_cannot_be_written_is_stopped(tmp_path, monkeypatch):
    from rulzmusic.webui import jobs

    fake = str(Path(__file__).with_name("fake_trainer.py"))
    m = jobs.JobManager(folder=tmp_path, command=lambda cfg, job_dir: [sys.executable, fake, str(job_dir), "wait"],
                        cwd=tmp_path)
    started = []
    real_popen = jobs._popen

    def spy(*a, **kw):
        proc = real_popen(*a, **kw)
        started.append(proc)
        return proc

    def no_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(jobs, "_popen", spy)
    monkeypatch.setattr(jobs.os, "replace", no_replace)
    with pytest.raises(jobs.JobError, match="could not be recorded"):
        m.start(tmp_path / "out" / "run1", "family: acestep15\n")
    assert len(started) == 1 and started[0].poll() is not None  # ended and reaped, not running untracked
    assert m._proc is None


# ---------------------------------------------------------------- B7: a bad port in a notification URL


def test_b7_a_bad_port_does_not_crash_mask_and_is_refused_by_url_problem():
    from rulzmusic import notify

    shown = notify.mask("https://example.com:bad/token")
    assert "token" not in shown and shown.startswith("https://example.com")
    assert notify.url_problem("https://example.com:bad/token") == notify.URL_PORT_NOTE
    assert notify.url_problem("https://example.com:99999/token") == notify.URL_PORT_NOTE
    assert notify.url_problem("https://example.com:8443/token") == ""
    assert notify.mask("https://example.com:8443/token") == "https://example.com:8443/…"
