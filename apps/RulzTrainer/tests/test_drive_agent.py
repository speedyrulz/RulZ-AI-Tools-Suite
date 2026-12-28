"""rulz_agent.py's drive-hash, drive-put and drive-state, the program that sends (DRIVE_PROGRAM), and rulz_drive's
hash_files and send_file, which drive them from this PC; against the Google of test_drive_google.py. The agent runs in
this process on a fake install folder; one test starts the real detached program. An instance that answers what it likes
is a scripted remote."""
import base64
import contextlib
import io
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_agent as agent  # noqa: E402
import rulz_drive as rd  # noqa: E402
from test_drive_google import drive, google, leaks, only_this_pc, sha  # noqa: E402,F401

STEP = 256 * 1024
PROGRAM = agent.DRIVE_PROGRAM.replace("ALLOW_LOOPBACK = False", "ALLOW_LOOPBACK = True").replace(
    "CHUNK = 64 * 1024 * 1024", f"CHUNK = {STEP}")
BODY = bytes((i * 31 + 7) % 256 for i in range(4 * STEP + 123))
OLD = 1_700_000_000


@pytest.fixture
def inst(tmp_path, monkeypatch):
    root = tmp_path / "inst"
    job = root / "output" / "job1"
    (job / "samples").mkdir(parents=True)
    (job / "status.json").write_text("{}")
    monkeypatch.chdir(root)
    monkeypatch.setattr(agent, "DRIVE_PROGRAM", PROGRAM)
    return root


def write(inst, rel="job1/lora.safetensors", data=BODY, mtime=OLD):
    path = inst / "output" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.utime(path, (mtime, mtime))
    return path


class Remote:
    """Plays rulz_remote.Remote: the agent runs here. drops: call numbers (1 based) whose answer is lost on the way."""

    def __init__(self):
        self.calls, self.drops = [], set()

    def agent(self, *args, config=None, retry=True, timeout="auto"):
        self.calls.append((args, json.loads(config), timeout))
        agent.SENT_CONFIG = base64.b64encode(config).decode("ascii")
        out, err = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = agent.main(list(args))
        finally:
            agent.SENT_CONFIG = ""
        self.said = out.getvalue() + err.getvalue()
        assert not leaks(self.said)  # no answer and no refusal holds the address
        if len(self.calls) in self.drops:
            return SimpleNamespace(returncode=255, stdout=b"", stderr=b"dropped")
        return SimpleNamespace(returncode=code, stdout=out.getvalue().encode(), stderr=err.getvalue().encode())

    def ask(self, command, **config):
        done = self.agent(command, "job1", config=json.dumps(config).encode())
        return json.loads(done.stdout) if done.returncode == 0 else done.stderr.decode()

    def commands(self):
        return [c[0][0] for c in self.calls]


@pytest.fixture
def at_once(monkeypatch):
    """The detached program runs in this process and has ended when drive-put looks at it. started: its jobs."""
    started = []

    class Proc:
        def __init__(self, cmd, stdin=None, **kw):
            assert cmd[:2] == [sys.executable, "-c"] and not leaks(" ".join(cmd))
            self.cmd, self.sent = cmd, b""
            self.stdin = SimpleNamespace(write=self.write, close=self.go)

        def write(self, data):
            self.sent += data

        def go(self):
            job = json.loads(self.sent)
            started.extend(job if isinstance(job, list) else [job])
            module = agent.embedded(self.cmd[2], "rulz_drive_put_test")
            module.SLEEP = lambda s: None
            (module.run_all if isinstance(job, list) else module.run)(job)

    monkeypatch.setattr(agent.subprocess, "Popen", Proc)
    monkeypatch.setattr(agent.time, "sleep", lambda s: None)
    return started


def row(data=BODY, rel="job1/lora.safetensors", mtime=OLD):
    return {"path": rel, "size": len(data), "mtime": mtime, "sha256": sha(data)}


# ---------------------------------------------------------------- the program that sends


@pytest.fixture
def program():
    module = agent.embedded(PROGRAM, "rulz_drive_put_test")
    module.SLEEP = lambda s: None
    return module


def job_for(inst, up, data=BODY, rel="job1/lora.safetensors", mtime=OLD):
    state = agent.drive_state_path(rel)
    state.parent.mkdir(parents=True, exist_ok=True)
    return {"path": rel, "file": str(inst / "output" / rel), "size": len(data), "mtime": mtime, "id": up.id,
            "address": up.address, "state": str(state)}


def state_of(job):
    text = Path(job["state"]).read_text()
    assert not leaks(text)
    return json.loads(text)


def begun(drive, data=BODY):
    return drive.begin("inst/job1/lora.safetensors", len(data), sha(data))


def ranges(google):
    return [r[3].get("Content-Range") for r in google.requests if r[0] == "PUT"]


def test_the_chunk_is_a_multiple_of_256_kib():
    module = agent.embedded(agent.DRIVE_PROGRAM, "rulz_drive_put_plain")
    assert module.CHUNK % STEP == 0 and module.ALLOW_LOOPBACK is False and module.STALL == 1800


@pytest.mark.parametrize("data", [BODY, BODY[:STEP], BODY[:2 * STEP], b"x", b""], ids=lambda d: str(len(d)))
def test_a_file_goes_up_in_pieces_without_a_login(inst, google, drive, program, data):
    write(inst, data=data)
    up = begun(drive, data)
    google.requests.clear()
    job = job_for(inst, up, data)
    assert program.run(job) == "done"
    assert google.files[up.id]["data"] == data and rd.problem(up.entry(), drive.confirm([up.id])[up.id]) == ""
    assert not any("Authorization" in r[3] for r in google.requests if r[0] == "PUT")
    state = state_of(job)
    assert (state["state"], state["done"], state["id"], state["error"]) == ("done", len(data), up.id, None)
    if data == BODY:
        size = len(BODY)
        assert ranges(google) == [f"bytes */{size}"] + [f"bytes {i * STEP}-{min(size, (i + 1) * STEP) - 1}/{size}"
                                                       for i in range(5)]


def test_google_s_range_decides_where_it_goes_on(inst, google, drive, program):
    write(inst)
    up = begun(drive)
    google.put_faults = [("keep", STEP // 2), None, ("keep", 0), ("drop", 70_000), (503, "backendError"),
                         (429, "rateLimitExceeded"), (403, "userRateLimitExceeded")]
    # (Google keeps multiples of 256 KiB, but nothing here counts on it)
    assert program.run(job_for(inst, up)) == "done"
    assert google.files[up.id]["data"] == BODY and not google.put_faults


def test_the_same_address_again_goes_on_where_google_is(inst, google, drive, program):
    write(inst)
    up = begun(drive)
    google.sessions["SESSIONVALUE1"]["data"] = BODY[:3 * STEP]  # a program before this one got that far
    google.requests.clear()
    assert program.run(job_for(inst, up)) == "done"
    assert ranges(google)[1] == f"bytes {3 * STEP}-{4 * STEP - 1}/{len(BODY)}" and google.files[up.id]["data"] == BODY


@pytest.mark.parametrize("fault, state, reason", [
    ((404, "notFound"), "expired", ""), ((410, "x"), "expired", ""), ((401, "authError"), "refused", "authError"),
    ((403, "storageQuotaExceeded"), "refused", "storageQuotaExceeded"), ((400, "badRequest"), "failed", "badRequest"),
    ((403, "a sentence, not a word"), "refused", "")])
def test_how_an_upload_ends_when_google_says_no(inst, google, drive, program, fault, state, reason):
    write(inst)
    google.put_faults = [None, fault]
    job = job_for(inst, begun(drive))
    assert program.run(job) == state
    said = state_of(job)
    assert (said["state"], said["reason"], said["done"]) == (state, reason, STEP)


def test_a_redirect_is_not_followed(inst, google, drive, program):
    write(inst)
    google.put_faults = [(307, "x")]
    job = job_for(inst, begun(drive))
    assert program.run(job) == "failed" and "307" in state_of(job)["error"]


def test_no_progress_for_half_an_hour_ends_it(inst, google, drive, program):
    write(inst)
    clock = [0.0]
    program.CLOCK = lambda: clock[0]
    program.SLEEP = lambda s: clock.__setitem__(0, clock[0] + s)
    google.put_faults = [None] + [(503, "backendError")] * 10_000
    job = job_for(inst, begun(drive))
    assert program.run(job) == "stalled" and 1800 < clock[0] < 1900
    assert state_of(job)["done"] == STEP


def test_a_file_that_is_not_the_hashed_one_is_changed(inst, google, drive, program):
    path = write(inst)
    up = begun(drive)
    for change in (lambda: write(inst, mtime=OLD + 1), lambda: write(inst, data=BODY + b"x"), path.unlink):
        change()
        job = job_for(inst, up)
        assert program.run(job) == "changed" and up.id not in google.files
    assert ranges(google) == []  # nothing was sent


def test_a_file_that_changes_while_it_is_sent_is_not_finished(inst, google, drive, program, monkeypatch):
    path = write(inst)
    up = begun(drive)
    real = program.Sender.there

    def there(self, header):
        if header:
            os.utime(path, (OLD, OLD + 60))
        return real(self, header)

    monkeypatch.setattr(program.Sender, "there", there)
    assert program.run(job_for(inst, up)) == "changed" and up.id not in google.files


def test_the_program_takes_google_s_upload_address_only():
    module = agent.embedded(agent.DRIVE_PROGRAM, "rulz_drive_put_plain")
    ok = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&upload_id=x"
    assert module.address_allowed(ok) and module.address_allowed(ok.replace(".com/", ".com:443/"))
    for bad in (ok.replace("https", "http"), ok.replace("www.", ""), ok.replace(".com/", ".com.evil.com/"),
                ok.replace(".com/", ".com:8443/"), ok.replace("files?", "filesx?"), ok.replace("/upload", ""),
                ok.replace("files?", "files/../../x?"), ok.replace("files?", "files/%2e%2e/x?"),
                ok.replace("www", "www.googleapis.com@evil"), ok + "\r\nX: y", ok + "#f", "", None, 5,
                "http://127.0.0.1/upload/drive/v3/files?upload_id=x", "https://localhost/upload/drive/v3/files"):
        assert not module.address_allowed(bad), bad


def test_no_text_of_the_program_holds_the_address(inst, google, drive, program, monkeypatch):
    write(inst)

    def broken(self, *a):
        raise ValueError(f"URL can't contain control characters. {self.target!r}")  # as http.client says it

    monkeypatch.setattr(program.Sender, "put", broken)
    job = job_for(inst, begun(drive))
    assert program.run(job) == "failed" and state_of(job)["error"] == "The upload program failed (ValueError)."


# ---------------------------------------------------------------- the commands


def test_drive_hash_sorts_the_files_and_reads_each_once(inst, monkeypatch):
    write(inst)
    write(inst, "job1/samples/\u00fc 1.png", b"png")
    remote = Remote()
    answer = remote.ask("drive-hash", paths=["job1/lora.safetensors", "job1/samples/\u00fc 1.png", "job1/gone.png",
                                             "job1/lora.safetensors"])
    assert answer == {"files": [row(), row(b"png", "job1/samples/\u00fc 1.png")], "missing": ["job1/gone.png"],
                      "changed": []}
    real = os.fstat
    count = [0]

    def moving(fd):
        count[0] += 1
        st = real(fd)
        return SimpleNamespace(st_size=st.st_size, st_mtime=st.st_mtime, st_mtime_ns=st.st_mtime_ns + count[0])

    monkeypatch.setattr(agent.os, "fstat", moving)
    assert remote.ask("drive-hash", paths=["job1/lora.safetensors"])["changed"] == ["job1/lora.safetensors"]


@pytest.mark.parametrize("path", ["job1", "job1/", "job2/x", "job1/../job2/x", "/etc/passwd", "job1/./x", "job1//x",
                                  "job1\\x", "job1/a\nb", "", None, 5, "../job1/x"])
def test_paths_outside_the_job_are_refused_by_every_command(inst, google, path):
    (inst / "output" / "job2").mkdir()
    (inst / "output" / "job2" / "x").write_bytes(b"x")
    remote = Remote()
    address = f"{google.google.upload}?upload_id=SESSIONVALUE"
    for command, config in (("drive-hash", {"paths": [path]}), ("drive-state", {"path": path}),
                            ("drive-put", {**row(), "path": path, "id": "file_id_1", "address": address})):
        assert "[refused]" in remote.ask(command, **config), command


def test_links_below_the_job_are_refused(inst, tmp_path):
    outside = tmp_path / "secret"
    outside.mkdir()
    (outside / "key").write_bytes(b"k")
    try:
        os.symlink(outside / "key", inst / "output" / "job1" / "link.bin")
        os.symlink(outside, inst / "output" / "job1" / "dir", target_is_directory=True)
    except OSError:
        pytest.skip("no symbolic links here")
    for path in ("job1/link.bin", "job1/dir/key"):
        assert "[refused]" in Remote().ask("drive-hash", paths=[path])


@pytest.mark.skipif(os.name != "nt", reason="Windows junctions")
def test_a_junction_that_leads_out_of_the_job_is_refused(inst, tmp_path):
    import _winapi

    (tmp_path / "secret").mkdir()
    (tmp_path / "secret" / "key").write_bytes(b"k")
    _winapi.CreateJunction(str(tmp_path / "secret"), str(inst / "output" / "job1" / "dir"))
    assert "[refused]" in Remote().ask("drive-hash", paths=["job1/dir/key"])


def test_drive_put_refuses_a_job_that_is_not_one_and_repeats_nothing_of_it(inst, google, at_once):
    write(inst)
    remote = Remote()
    good = {**row(), "id": "file_id_1", "address": f"{google.google.upload}?upload_id=SESSIONVALUE"}
    for change in ({"address": "https://evil.example.com/SESSIONVALUE"}, {"address": None}, {"size": "5"}, {"size": -1},
                   {"size": True}, {"mtime": 1.5}, {"sha256": "x"}, {"id": "../x"}, {"id": None}):
        assert "[refused]" in remote.ask("drive-put", **{**good, **change}), change
    done = agent.main  # a config that is no object, and none
    for config in ("[]", "5", "SESSIONVALUE", ""):
        agent.SENT_CONFIG = base64.b64encode(config.encode()).decode()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            assert done(["drive-put", "job1"]) == 1
        assert not leaks(err.getvalue())
    agent.SENT_CONFIG = ""
    assert not at_once


def test_the_address_is_on_no_disk_and_in_no_answer(inst, google, drive, at_once):
    write(inst)
    up = begun(drive)
    remote = Remote()  # (it looks at every answer)
    assert remote.ask("drive-put", **row(), id=up.id, address=up.address)["state"] == "done"
    assert at_once[0]["address"] == up.address
    for f in inst.rglob("*"):
        assert not f.is_file() or b"SESSIONVALUE" not in f.read_bytes()
    assert remote.ask("drive-state", path=row()["path"]) == {
        "path": row()["path"], "id": up.id, "state": "done", "done": len(BODY), "size": len(BODY),
        "speed": pytest.approx(len(BODY), rel=1e9)}
    assert remote.ask("drive-state", path="job1/other") == {"path": "job1/other", "id": None, "state": "none", "done": 0,
                                                           "size": None}
    remote.ask("drive-put", **row(), id=up.id, address=up.address)  # asked twice (a lost answer): not sent again
    assert len(at_once) == 1


def test_one_upload_per_file_and_the_snapshot_counts_them(inst, google, drive, at_once, monkeypatch, capsys):
    write(inst)
    rel = row()["path"]
    monkeypatch.setattr(agent, "pid_running", lambda pid, created=None: pid == 4242)
    running = {"path": rel, "id": "file_id_other", "state": "running", "done": 5, "size": 10, "pid": 4242,
               "updated": time.time()}
    agent.write_json(agent.drive_state_path(rel), running)
    agent.write_json(agent.drive_state_path("job1/b"), {**running, "path": "job1/b", "pid": 1})
    agent.write_json(agent.drive_state_path("job1/c"), {**running, "path": "job1/c", "state": "done"})
    up = begun(drive)
    answer = Remote().ask("drive-put", **row(), id=up.id, address=up.address)
    assert (answer["state"], answer["id"]) == ("running", "file_id_other") and not at_once
    assert Remote().ask("drive-state", path="job1/b")["state"] == "interrupted"
    assert agent.drive_running_count() == 1
    monkeypatch.setattr(agent, "machine_status", lambda: {"now": time.time()})
    monkeypatch.setattr(agent, "watchdog_block", lambda now: {})
    agent.main(["snapshot"])
    assert json.loads(capsys.readouterr().out)["drive_running"] == 1
    # the watchdog counts it as arriving, by the same file
    watch = agent.embedded(agent.WATCH_PROGRAM, "watch_test")
    monkeypatch.setattr(watch, "pid_alive", lambda pid, created=None: pid == 4242)
    assert watch.fetching(inst / "output" / "_fetch", time.time()) is True


def test_states_of_uploads_long_over_are_tidied_away(inst, google, drive, at_once):
    write(inst)
    old = agent.drive_state_path("job1/old")
    agent.write_json(old, {"path": "job1/old", "state": "done"})
    recent = agent.drive_state_path("job1/recent")
    agent.write_json(recent, {"path": "job1/recent", "state": "done"})
    other = agent.FETCH_DIR / "0123456789abcdef.json"  # file-fetch's
    agent.write_json(other, {"dest": "x", "state": "done"})
    for f in (old, other):
        os.utime(f, (OLD, OLD))
    up = begun(drive)
    Remote().ask("drive-put", **row(), id=up.id, address=up.address)
    assert not old.exists() and recent.exists() and other.exists()


def test_a_file_that_is_gone_is_changed_at_once(inst, google, drive, at_once):
    up = begun(drive)
    assert Remote().ask("drive-put", **row(), id=up.id, address=up.address)["state"] == "changed" and not at_once


# ---------------------------------------------------------------- a dataset's cache pack

PACK = "output/_cachepack/anna set.rulzcache.zip"
PACKED = ("--cachepack", "anna set")


def packed(inst, data=BODY, state="done", name="anna set"):
    """What cache-pack leaves behind: the pack and its state file."""
    path = write(inst, f"_cachepack/{name}.rulzcache.zip", data)
    agent.write_json(agent.cachepack_paths(name)[0], {"name": name, "state": state, "path": PACK, "bytes": len(data),
                                                      "sha256": sha(data), "pid": None, "updated": time.time()})
    return path


def ask(command, *who, **config):
    done = Remote().agent(command, *who, config=json.dumps(config).encode())
    return json.loads(done.stdout) if done.returncode == 0 else done.stderr.decode()


def test_a_cache_pack_goes_up_as_a_run_s_file_does(inst, google, drive, at_once):
    packed(inst)
    assert ask("drive-hash", *PACKED, paths=[PACK]) == {"files": [row(rel=PACK)], "missing": [], "changed": []}
    up = drive.begin("Datasets/anna set/cache.zip", len(BODY), sha(BODY))
    assert ask("drive-put", *PACKED, **row(rel=PACK), id=up.id, address=up.address)["state"] == "done"
    assert google.files[up.id]["data"] == BODY and at_once[0]["file"] == str((inst / PACK).resolve())
    there = ask("drive-state", *PACKED, path=PACK)
    assert (there["state"], there["id"], there["path"]) == ("done", up.id, PACK)
    for f in inst.rglob("*"):
        assert not f.is_file() or b"SESSIONVALUE" not in f.read_bytes()


def test_a_pack_s_upload_counts_as_one_that_is_going(inst, monkeypatch):
    packed(inst)
    monkeypatch.setattr(agent, "pid_running", lambda pid, created=None: pid == 4242)
    agent.write_json(agent.drive_state_path(PACK), {"path": PACK, "id": "file_id_1", "state": "running", "done": 5,
                                                    "size": 10, "pid": 4242, "updated": time.time()})
    assert agent.drive_running_count() == 1 and ask("drive-state", *PACKED, path=PACK)["state"] == "running"


@pytest.mark.parametrize("path", [
    "output/_cachepack/other.rulzcache.zip", PACK + ".part", "output/_cachepack/anna set",
    "output/_cachepack/../job1/status.json", "output/_cachepack/./anna set.rulzcache.zip", "/" + PACK,
    "output//_cachepack/anna set.rulzcache.zip", "_cachepack/anna set.rulzcache.zip", "job1/status.json",
    PACK.replace("/", "\\"), PACK + "\n", PACK.upper(), "", None, 5, [PACK]])
def test_cachepack_takes_the_one_pack_and_nothing_else(inst, google, path):
    packed(inst)
    packed(inst, name="other")
    address = f"{google.google.upload}?upload_id=SESSIONVALUE"
    for command, config in (("drive-hash", {"paths": [path]}), ("drive-state", {"path": path}),
                            ("drive-put", {**row(), "path": path, "id": "file_id_1", "address": address})):
        assert "[refused]" in ask(command, *PACKED, **config), command


def test_a_drive_command_is_about_a_job_or_a_pack(inst):
    packed(inst)
    (inst / "output" / "output").mkdir()
    (inst / "output" / "output" / "status.json").write_text("{}")  # a job called "output": the pack is not a file of it
    for who in ((), ("",), ("job1", *PACKED), ("--cachepack", ""), ("--cachepack", "../job1"), ("--cachepack", ".x"),
                ("--cachepack", "a/b"), ("job1",), ("output",), ("_cachepack",)):
        assert "[refused]" in ask("drive-hash", *who, paths=[PACK]), who
        assert "[refused]" in ask("drive-state", *who, path=PACK), who


@pytest.mark.parametrize("state", ["running", "starting", "failed", None])
def test_a_pack_that_is_not_finished_is_not_there(inst, google, drive, at_once, monkeypatch, state):
    monkeypatch.setattr(agent, "pid_running", lambda pid, created=None: True)
    packed(inst, state=state or "done")
    if state is None:
        (inst / PACK).unlink()
    assert ask("drive-hash", *PACKED, paths=[PACK])["missing"] == [PACK]
    up = begun(drive)
    assert ask("drive-put", *PACKED, **row(rel=PACK), id=up.id, address=up.address)["state"] == "changed"
    assert not at_once


def test_a_pack_made_again_after_the_hash_is_changed(inst, google, drive, at_once):
    packed(inst)
    file = ask("drive-hash", *PACKED, paths=[PACK])["files"][0]
    path = packed(inst, BODY[::-1])
    os.utime(path, (OLD + 60, OLD + 60))
    up = begun(drive)
    assert ask("drive-put", *PACKED, **file, id=up.id, address=up.address)["state"] == "changed"
    assert up.id not in google.files


@pytest.mark.skipif(os.name != "nt", reason="Windows junctions")
def test_a_pack_behind_a_junction_is_refused(inst, tmp_path):
    import _winapi

    packed(inst)
    os.replace(inst / "output" / "_cachepack", tmp_path / "elsewhere")
    _winapi.CreateJunction(str(tmp_path / "elsewhere"), str(inst / "output" / "_cachepack"))
    assert "[refused]" in ask("drive-hash", *PACKED, paths=[PACK])


def test_a_pack_that_is_a_link_is_refused(inst, tmp_path):
    path = packed(inst)
    os.replace(path, tmp_path / "secret")
    try:
        os.symlink(tmp_path / "secret", path)
    except OSError:
        pytest.skip("no symbolic links here")
    assert "[refused]" in ask("drive-hash", *PACKED, paths=[PACK])


# ---------------------------------------------------------------- from this PC


def send(drive, remote, file=None, **kw):
    kw.setdefault("pending", lambda entry: None)
    return rd.send_file(drive, remote, "job1", file or row(), "inst/job1/lora.safetensors", sleep=lambda s: None, **kw)


def test_hash_files_asks_and_checks(inst):
    write(inst)
    remote = Remote()
    out = rd.hash_files(remote, "job1", ["job1/lora.safetensors", "job1/none"])
    assert out == {"files": {"job1/lora.safetensors": row()}, "missing": ["job1/none"], "changed": []}
    assert remote.calls[0][2] == rd.HASH_TIMEOUT and rd.hash_files(remote, "job1", []) == {
        "files": {}, "missing": [], "changed": []}


def test_send_file_writes_the_record_before_the_address_goes_and_google_confirms(inst, google, drive, at_once):
    write(inst)
    remote, records, seen = Remote(), [], []

    def pending(entry):
        assert "drive-put" not in remote.commands()
        records.append(entry)

    entry = send(drive, remote, pending=pending, progress=lambda done, size: seen.append((done, size)))
    assert google.path_of(entry["id"]) == "RulZ AI Trainer/inst/job1/lora.safetensors"
    assert google.files[entry["id"]]["data"] == BODY and seen[-1] == (len(BODY), len(BODY))
    at = entry.pop("at")
    assert records == [entry] and abs(at - time.time()) < 60 and not leaks(json.dumps(entry))
    assert set(entry) == {"id", "name", "parent", "size", "mtime", "sha256", "began"}
    assert {c[2] for c in remote.calls} == {rd.CALL_TIMEOUT}  # rulz_remote knows no limit for these commands yet


def test_nothing_is_sent_when_the_record_cannot_be_written(inst, google, drive, at_once):
    write(inst)
    remote = Remote()

    def pending(entry):
        raise OSError("disk full")

    with pytest.raises(OSError):
        send(drive, remote, pending=pending)
    assert not remote.calls


def test_lost_answers_are_asked_again_without_a_second_upload(inst, google, drive, at_once):
    write(inst)
    remote = Remote()
    remote.drops = {1, 2}
    send(drive, remote)
    assert remote.commands() == ["drive-put"] * 3 and len(at_once) == 1
    remote.drops = set(range(1, 99))
    with pytest.raises(rd.DriveError) as e:
        send(drive, remote)
    assert e.value.kind == "ssh"


def test_an_ended_session_gets_a_new_id_and_a_new_record(inst, google, drive, at_once):
    write(inst)
    google.put_faults = [None, (404, "notFound"), None, (410, "x")]
    records = []
    entry = send(drive, Remote(), pending=records.append)
    assert len(records) == 3 and len({r["id"] for r in records}) == 3 and records[-1]["id"] == entry["id"]
    assert [p for p in google.paths() if p.endswith(".safetensors")] == ["RulZ AI Trainer/inst/job1/lora.safetensors"]
    google.put_faults = [(404, "x")] * 99
    with pytest.raises(rd.DriveError) as e:
        send(drive, Remote())
    assert e.value.kind == "instance"


def test_after_a_restart_google_is_asked_about_the_last_record_first(inst, google, drive, at_once):
    write(inst)
    first = send(drive, Remote())
    remote = Remote()
    again = send(drive, remote, began=first)
    assert again["id"] == first["id"] and not remote.calls  # it was there: the instance was not even asked
    google.files[first["id"]]["trashed"] = True
    assert send(drive, Remote(), began=first)["id"] != first["id"]
    other = {**first, "sha256": "0" * 64}  # a record of other bytes is not this file's
    assert send(drive, Remote(), began=other)["id"] not in (first["id"], None)


def test_after_a_restart_an_upload_that_goes_on_is_followed(inst, google, drive):
    write(inst)
    up = begun(drive)
    entry = {**up.entry(), "mtime": OLD, "began": 1}

    def answer(args, config, n):
        if n == 3:  # it finishes while this PC looks
            google.add(up.id, up.name, up.parent, "application/octet-stream", BODY)
        return {"path": row()["path"], "id": up.id, "state": "running" if n < 4 else "done", "done": n, "size": len(BODY)}

    remote = Scripted(answer)
    assert send(drive, remote, began=entry)["id"] == up.id
    assert {c[0][0] for c in remote.calls} == {"drive-state"}


def test_an_upload_no_record_names_is_waited_for_then_this_one_goes(inst, google, drive):
    ids = []

    def answer(args, config, n):
        if args[0] == "drive-put":
            ids.append(config["id"])
            if len(ids) == 2:
                google.add(ids[-1], "lora.safetensors", drive.folder("inst/job1"), "application/octet-stream", BODY)
                return {"path": row()["path"], "id": ids[-1], "state": "done", "done": 1, "size": 1}
        return {"path": row()["path"], "id": "file_id_unknown", "state": "running" if n < 3 else "done", "done": n,
                "size": len(BODY)}

    records = []
    entry = send(drive, Scripted(answer), pending=records.append)
    assert ids == [entry["id"]] * 2 and len(records) == 1  # the same address twice


def test_what_arrived_is_not_what_was_hashed(inst, google, drive, at_once):
    write(inst)
    with pytest.raises(rd.DriveError) as e:
        send(drive, Remote(), file={**row(), "sha256": "0" * 64})
    assert e.value.kind == "changed" and not [p for p in google.paths() if "safetensors" in p]  # and it is removed


def test_a_late_checksum_is_waited_for_and_never_guessed(inst, google, drive, at_once):
    write(inst)
    google.checksum_after = 3
    assert send(drive, Remote())["sha256"] == sha(BODY)
    google.checksum_after = 10 ** 6
    with pytest.raises(rd.DriveError) as e:
        send(drive, Remote())
    assert e.value.kind == "offline"


def test_a_full_drive_is_only_believed_from_google(inst, google, drive, at_once):
    write(inst)
    google.put_faults = [(403, "storageQuotaExceeded")]
    with pytest.raises(rd.DriveError) as e:
        send(drive, Remote())
    assert e.value.kind == "instance"  # there is room: the instance's word does not make the Fleet wait
    google.quota = {"limit": "100", "usage": "90"}
    google.put_faults = [(403, "storageQuotaExceeded")]
    with pytest.raises(rd.DriveError) as e:
        send(drive, Remote())
    assert e.value.kind == "quota"


def test_cancelling_stops_the_waiting(inst, google, drive):
    write(inst)
    calls = []

    def answer(args, config, n):
        calls.append(1)
        return {"path": row()["path"], "id": config.get("id"), "state": "running", "done": 0, "size": 1}

    with pytest.raises(rd.DriveError) as e:
        send(drive, Scripted(answer), cancel=lambda: len(calls) > 0)
    assert e.value.kind == "cancelled" and len(calls) == 1


# ---------------------------------------------------------------- an instance that answers what it likes


class Scripted:
    """answer(args, config, call number) -> the JSON value, or (exit status, bytes)."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def agent(self, *args, config=None, retry=True, timeout="auto"):
        self.calls.append((args, json.loads(config)))
        out = self.answer(args, json.loads(config), len(self.calls))
        code, raw = out if isinstance(out, tuple) else (0, json.dumps(out).encode())
        return SimpleNamespace(returncode=code, stdout=raw, stderr=b"[refused] " + json.dumps(json.loads(config)).encode())


@pytest.mark.parametrize("change", [
    {"files": None}, {"files": "x"}, {"files": []}, {"files": [row(), row()]}, {"files": [row(rel="job1/other")]},
    {"missing": ["job1/lora.safetensors"]}, {"missing": [5]}, {"changed": {}}, {"files": [{**row(), "size": "5"}]},
    {"files": [{**row(), "size": -1}]}, {"files": [{**row(), "size": True}]}, {"files": [{**row(), "size": 10 ** 20}]},
    {"files": [{**row(), "mtime": 1.5}]}, {"files": [{**row(), "sha256": "A" * 64}]}, {"files": [{**row(), "sha256": None}]},
    {"files": [5]}], ids=lambda c: json.dumps(c)[:60])
def test_a_hash_answer_that_is_not_one_is_the_instance_s_fault(change):
    answer = {"files": [row()], "missing": [], "changed": [], **change}
    with pytest.raises(rd.DriveError) as e:
        rd.hash_files(Scripted(lambda *a: answer), "job1", ["job1/lora.safetensors"], sleep=lambda s: None)
    assert e.value.kind == "instance"


@pytest.mark.parametrize("answer", [
    [], 5, None, {}, {"state": "running"}, {"state": "gone"}, {"state": ["done"]}, {"done": -1}, {"done": "5"},
    {"path": "job1/other"}, {"id": 5}, (0, b"\xff\xfe"), (0, b"[" * 100_000), (1, b""), (1, b"SESSIONVALUE")],
    ids=lambda a: repr(a)[:40])
def test_a_put_answer_that_is_not_one_is_the_instance_s_fault(google, drive, answer):
    base = {"path": row()["path"], "id": None, "state": "running", "done": 0, "size": 1}
    if isinstance(answer, dict) and answer and answer != {"state": "running"}:
        answer = {**base, **answer}
    with pytest.raises(rd.DriveError) as e:
        send(drive, Scripted(lambda *a: answer))
    text = "".join(traceback.format_exception(e.value))
    assert e.value.kind == "instance" and not leaks(text)  # (its refusal repeated the address)


def test_a_done_that_is_a_lie_is_not_believed(google, drive):
    def lie(args, config, n):
        return {"path": row()["path"], "id": config["id"], "state": "done", "done": len(BODY), "size": len(BODY)}

    with pytest.raises(rd.DriveError, match="not there") as e:
        send(drive, Scripted(lie))
    assert e.value.kind == "instance"


@pytest.mark.parametrize("state", ["running", "interrupted", "none", "expired", "refused", "stalled", "failed"])
def test_an_instance_that_never_gets_there_is_given_up(google, drive, state):
    def answer(args, config, n):
        fid = config.get("id") or answer.fid
        answer.fid = fid
        return {"path": row()["path"], "id": fid, "state": state, "done": 7, "size": 1, "error": "SESSIONVALUE",
                "reason": "SESSIONVALUE"}

    remote = Scripted(answer)
    with pytest.raises(rd.DriveError) as e:
        send(drive, remote)
    assert e.value.kind == "instance" and not leaks(str(e.value)) and len(remote.calls) < 1000


def test_an_upload_that_gets_on_by_a_byte_at_a_time_is_given_up(google, drive):
    said = [0]

    def answer(args, config, n):
        answer.fid = config.get("id") or answer.fid
        said[0] += 1
        return {"path": row()["path"], "id": answer.fid, "state": "running", "done": said[0], "size": 1}
    file = {**row(), "size": 10 ** 9}
    waited = []
    with pytest.raises(rd.DriveError, match="far too long") as e:
        rd.send_file(drive, Scripted(answer), "job1", file, "inst/" + file["path"], pending=lambda e: None,
                     sleep=waited.append)
    assert e.value.kind == "instance" and rd.QUIET < sum(waited) < rd.QUIET + 10 ** 9 / rd.SLOWEST + 60


def test_slow_answers_count_as_time_too(google, drive):
    now = [0.0]

    def answer(args, config, n):
        now[0] += 100  # each answer takes this long
        answer.fid = config.get("id") or answer.fid
        return {"path": row()["path"], "id": answer.fid, "state": "running", "done": 0, "size": 1}
    remote = Scripted(answer)
    with pytest.raises(rd.DriveError, match="stands still"):
        rd.send_file(drive, remote, "job1", row(), "inst/" + row()["path"], pending=lambda e: None,
                     sleep=lambda s: None, clock=lambda: now[0])
    assert len(remote.calls) < 30


# ---------------------------------------------------------------- end to end


def test_end_to_end_with_the_real_detached_program(inst, google, drive):
    write(inst)
    remote = Remote()
    file = rd.hash_files(remote, "job1", ["job1/lora.safetensors"])["files"]["job1/lora.safetensors"]
    entry = rd.send_file(drive, remote, "job1", file, "inst/job1/lora.safetensors", pending=lambda e: None, poll=0.3)
    assert google.files[entry["id"]]["data"] == BODY
    puts = [r for r in google.requests if r[0] == "PUT"]
    assert puts and not any("Authorization" in r[3] for r in puts)
    assert agent.drive_running_count() == 0
    for f in inst.rglob("*"):
        assert not f.is_file() or b"SESSIONVALUE" not in f.read_bytes()


def test_the_new_code_stays_ascii():
    for name in ("rulz_agent.py", "rulz_drive.py", "drive_probe.py"):
        text = (REPO / "scripts" / "vast" / name).read_bytes()
        assert text.isascii() and b"\r" not in text, name
    assert re.search(r"^ALLOW_LOOPBACK = False", agent.DRIVE_PROGRAM, re.M)
