"""What goes to a rental and from it to Google Drive in fewer trips: the packed agent of every call, a model upload in one
connection, small files saved in Google Drive together. The real agent program runs here through a stand-in for ssh (a
script that runs the command with sh), Google is the one of test_drive_google.py. Counts only, no timing."""
import ast
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
for folder in (REPO, REPO / "scripts" / "vast", REPO / "tests"):
    sys.path.insert(0, str(folder))

import rulz_agent as agent  # noqa: E402
import rulz_drive as rd  # noqa: E402
import rulz_files as files  # noqa: E402
import rulz_fleet as rf  # noqa: E402
import rulz_remote as rr  # noqa: E402
import test_vast_send as ts  # noqa: E402
from rulztrainer.app import remoterun  # noqa: E402
from test_drive_agent import OLD, Remote, at_once, inst, row, write  # noqa: E402,F401
from test_drive_fleet import sign_in_of_the_test, to, world  # noqa: E402,F401
from test_drive_google import drive, google, only_this_pc  # noqa: E402,F401

needs_sh = pytest.mark.skipif(sys.platform == "win32" or not shutil.which("sh"), reason="the stand-in for ssh is a sh script")


# ---------------------------------------------------------------- a rental behind a stand-in for ssh


@pytest.fixture
def rental(tmp_path, monkeypatch):
    """A Remote whose `ssh` is a script on PATH that runs its last argument with sh, as sshd does. calls(): the commands
    it ran. drop(n): the next connection that is sent data ends after n bytes of it. hang(n): it stops reading there."""
    root = tmp_path / "Rulz Trainer"
    (root / "output" / "job1").mkdir(parents=True)
    (root / "output" / "job1" / "status.json").write_text("{}")
    bin_, log, fault = tmp_path / "bin", tmp_path / "calls", tmp_path / "fault"
    bin_.mkdir()
    (bin_ / "ssh").write_text(f"""#!/bin/sh
for last; do :; done
printf '%s\\n' "$last" >> {shlex.quote(str(log))}
case "$last" in *'{{ P='*) if [ -f {shlex.quote(str(fault))} ]; then
  read -r kind count < {shlex.quote(str(fault))}; rm {shlex.quote(str(fault))}
  head -c "$count" | sh -c "$last"
  [ "$kind" = hang ] && echo $$ > {shlex.quote(str(fault))}.pid && exec sleep 600
  exit 255
fi;; esac
exec sh -c "$last"
""")
    (bin_ / "python3").write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    for f in bin_.iterdir():
        f.chmod(f.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(rr, "STATE", tmp_path / "state")
    monkeypatch.setattr(files, "BLOCK", 4096, raising=False)
    remote = rr.Remote(1, None, str(root), conn={"id": 1, "host": "203.0.113.1", "port": 22}, remember=False)
    remote.root = root
    remote.calls = lambda: log.read_text().splitlines() if log.exists() else []
    remote.drop = lambda n: fault.write_text(f"drop {n}\n")
    remote.hang = lambda n: fault.write_text(f"hang {n}\n")
    remote.hung = Path(f"{fault}.pid")
    return remote


# ---------------------------------------------------------------- the packed agent


def test_a_call_carries_the_agent_packed():
    size = (REPO / "scripts" / "vast" / "rulz_agent.py").stat().st_size
    config = b"steps: 9\n" * 100
    plain, with_config = rr.agent_program(), rr.agent_program(config)
    assert len(plain) < 0.45 * size and len(with_config) < len(plain) + 2 * len(config)
    for program in (plain, with_config):  # a text for `python3 -` of any age, whatever the instance's locale
        ast.parse(program.decode("ascii"), feature_version=(3, 8))
    for source in ((REPO / "scripts" / "vast" / "rulz_agent.py").read_text(encoding="utf-8"), agent.DRIVE_PROGRAM):
        ast.parse(source, feature_version=(3, 8))


def test_the_agent_is_packed_once_and_again_when_its_file_changes(tmp_path, monkeypatch):
    path = tmp_path / "rulz_agent.py"
    path.write_text('SENT_CONFIG = ""\nprint("one", SENT_CONFIG, __name__)\n')
    monkeypatch.setattr(rr, "AGENT", path)
    packed, real = [], rr.zlib.compress
    monkeypatch.setattr(rr.zlib, "compress", lambda *a: packed.append(1) or real(*a))

    def run(config=None):
        return subprocess.run([sys.executable, "-"], input=rr.agent_program(config), capture_output=True,
                              check=True).stdout.decode().split()
    assert run() == ["one", "__main__"] and run(b"abc") == ["one", "YWJj", "__main__"] and len(packed) == 1
    path.write_text('SENT_CONFIG = ""\nprint("another", SENT_CONFIG)\n')
    assert run() == ["another"] and len(packed) == 2
    path.write_text("print(1)\n")
    with pytest.raises(RuntimeError, match="no place for a config"):
        rr.agent_program()


@needs_sh
def test_the_packed_agent_answers_through_ssh(rental):
    assert [j["job"] for j in rental.agent_json("jobs")] == ["job1"]
    path = "job1/samples/\u00fc 1.png"
    said = rental.agent("drive-state", "job1", config=json.dumps({"path": path}).encode())
    assert said.returncode == 0 and json.loads(said.stdout)["path"] == path
    refused = rental.agent("log", "nope")
    assert refused.returncode == 1 and b"No job named" in refused.stderr
    assert json.loads(remoterun.Relay._agent(rental, "jobs", cap=2 ** 20))[0]["job"] == "job1"
    start = f"cd {shlex.quote(str(rental.root))} && {rr.PYTHON} - "
    assert [c[len(start):] for c in rental.calls() if c.startswith(start)] == ["jobs", "drive-state job1", "log nope",
                                                                              "jobs"]  # the command line is what it was


# ---------------------------------------------------------------- a model in one connection


def model(tmp_path, size=300_000):
    path = tmp_path / "my model.safetensors"
    path.write_bytes(bytes((i * 7 + 1) % 251 for i in range(size)))
    return path


def puts(rental):
    return [int(re.search(r'\)" = (\d+) \]', c).group(1)) for c in rental.calls() if "{ P=" in c]


@needs_sh
def test_a_model_goes_up_in_one_connection(rental, tmp_path):
    path, seen = model(tmp_path), []
    out = files.upload_file(rental, path, piece=50_000, home=tmp_path / "home", progress=lambda d, t: seen.append(d))
    assert (rental.root / out["dest"]).read_bytes() == path.read_bytes() and seen[-1] == 300_000
    assert puts(rental) == [0] and len(rental.calls()) == 3  # file-state, all of the file, file-done


@needs_sh
def test_a_dropped_connection_goes_on_where_the_instance_is(rental, tmp_path):
    path = model(tmp_path)
    rental.drop(123_456)
    out = files.upload_file(rental, path, home=tmp_path / "home", sleep=lambda s: None)
    assert (rental.root / out["dest"]).read_bytes() == path.read_bytes() and puts(rental) == [0, 123_456]


@needs_sh
def test_cancel_ends_ssh_in_the_middle_and_the_next_upload_goes_on(rental, tmp_path):
    path = model(tmp_path, 3_000_000)  # (more than a pipe holds)
    rental.hang(100_000)
    with pytest.raises(files.Cancelled):
        files.upload_file(rental, path, home=tmp_path / "home",
                          cancel=lambda: rental.hung.exists() and rental.hung.read_text())  # (its pid is written)
    pid = int(rental.hung.read_text())
    with pytest.raises(ProcessLookupError):  # killed and waited for
        os.kill(pid, 0)
    assert not any(t.name == "ssh-feed" for t in threading.enumerate())
    out = files.upload_file(rental, path, home=tmp_path / "home")
    assert (rental.root / out["dest"]).read_bytes() == path.read_bytes() and puts(rental) == [0, 100_000]


@needs_sh
def test_an_ssh_that_takes_nothing_more_is_given_up(rental, tmp_path):
    rental.hang(1000)
    command = files.put_command("models/sent/0123456789ab/a.bin", 0)
    assert rental.feed(command, (b"x" * 65536 for _ in range(100)), lambda: None, stall=0.0) == rr.TIMED_OUT


@needs_sh
def test_a_file_that_cannot_be_read_to_its_end_is_not_taken_for_whole(rental, tmp_path):
    path = model(tmp_path)
    command = files.put_command("models/sent/0123456789ab/a.bin", 0)
    with pytest.raises(files.FilesError, match="got shorter") as e:
        rental.feed(command, files._rest(path, 0, 300_001, [0]), lambda: None)
    assert e.value.kind == "local"
    with pytest.raises(files.FilesError, match="Cannot read") as e:
        rental.feed(command, files._rest(tmp_path / "gone", 0, 5, [0]), lambda: None)
    assert e.value.kind == "local"


def test_a_file_is_read_a_block_at_a_time(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "BLOCK", 1000)
    taken = [0]
    blocks = [len(b) for b in files._rest(model(tmp_path, 5500), 1200, 5500, taken)]
    assert blocks == [1000] * 4 + [300] and taken == [4300]


# ---------------------------------------------------------------- small files to Google Drive together


def pictures(world, count, folder="samples"):
    out = {f"job1/{folder}/s{i:04d}.png": b"picture %d" % i for i in range(count)}
    for rel, data in out.items():
        world.m.put(rel, data)
    return out


def ended(world, **rules):
    """A run that is over, with the rules set; its last upload has not begun."""
    to(world, **(rules or {"samples": "drive"}))
    world.fleet.set_download({"loras": "end", "samples": "end", "states": "off"})
    return world.start()


def saved(world, key):
    """{path: data} of the files the run's record names as saved, as Google has them under the record's ids."""
    rec = world.rec(key)
    return {p: world.google.files[e["id"]]["data"] for p, e in (rec.get("drive_files") or {}).items()}


def asked(world, method, end):
    return [r for r in world.google.requests if r[0] == method and r[1].endswith(end)]


def test_sixty_samples_take_two_calls_to_the_instance_and_to_google(world):
    key = ended(world)
    made = pictures(world, 60)
    world.google.requests.clear()
    world.finish()
    rec = world.rec(key)
    assert saved(world, key) == made and rec["drive_done"] and not rec["drive_pending"]
    assert world.there() == {f"1/{p}": [d] for p, d in made.items()}  # each once
    assert len(world.m.asked("drive-put")) == 2 and not world.m.asked("drive-state")  # it was 60
    counts = sorted(int(r[2]["count"]) for r in asked(world, "GET", "/files/generateIds"))
    assert counts == [1, 1, 1, 1, 10, 50]  # one for each new folder, two for the files (it was one for each file)
    single = [r for r in world.google.requests if r[0] == "GET" and r[1].rsplit("/", 1)[1] in {
        e["id"] for e in rec["drive_files"].values()}]
    assert not single  # confirmed by a listing of the folder (it was a question for each file)


def test_every_record_is_written_before_any_address_leaves(world):
    key, real, met = ended(world), world.m.answer, []
    pictures(world, 5)

    def answer(args, config):
        if args[0] == "drive-put":
            pending = json.loads(world.fleet.run_path(key).read_text())["drive_pending"]
            for sent in json.loads(config)["files"]:
                met.append(sent["path"])
                assert {k: pending[sent["path"]][k] for k in ("id", "size", "sha256")} == {
                    k: sent[k] for k in ("id", "size", "sha256")}
            assert "address" not in json.dumps(pending) and "upload_id" not in json.dumps(pending)
        return real(args, config)
    world.m.answer = answer
    world.finish()
    assert len(met) == 5 and world.rec(key)["drive_done"]


@pytest.mark.parametrize("how", ["refused there", "said to be done", "other bytes"])
def test_only_what_google_has_whole_counts_when_a_batch_fails_half_way(world, how):
    key = ended(world)
    made = pictures(world, 7)
    bad = {"job1/samples/s0002.png", "job1/samples/s0005.png"}
    names = {p.rsplit("/", 1)[1] for p in bad}
    real_put, real_add = world.google.put, world.google.add
    if how == "other bytes":
        world.google.add = lambda fid, name, parent, kind, data=b"", props=None: real_add(
            fid, name, parent, kind, data[::-1] if name in names else data, props)
    else:
        def put(h, parts, query):
            fails = world.google.sessions[query["upload_id"]]["name"] in names
            return world.google.error(h, 400, "badRequest") if fails else real_put(h, parts, query)
        world.google.put = put
    if how == "said to be done":
        world.m.lie["drive-put"] = lambda sent, answer: {**answer, "state": "done", "id": sent["id"]}
    world.finish(1)
    rec = world.rec(key)
    assert saved(world, key) == {p: d for p, d in made.items() if p not in bad}
    assert rec["drive_final"] and "drive_done" not in rec and rec["drive_error"]
    assert rec["drive_missing"] == {"count": 2, "names": sorted(bad)}
    proof = {p: rf.drive_verdict(rec["drive_files"].get(p), row(d, p), None) for p, d in made.items() if p in bad}
    assert set(proof.values()) == {"it was never saved there"}
    before = len(world.google.sessions)
    world.google.put, world.google.add = real_put, real_add
    world.m.lie.clear()
    world.look(100)
    rec = world.rec(key)
    assert saved(world, key) == made and rec["drive_done"] and "drive_missing" not in rec
    assert len(world.google.sessions) == before + 2  # only the two went again
    world.look()
    assert world.there() == {f"1/{p}": [d] for p, d in made.items()}


def test_a_program_that_ends_with_the_batch_on_its_way_finds_it_after_a_restart(world):
    key = ended(world)
    made = pictures(world, 6)

    def killed(sent, answer):
        raise ts.Died
    world.m.lie["drive-put"] = killed
    world.m.finish()
    world.clock.t += 30
    with pytest.raises(ts.Died):
        world.fleet.drive_push(world.fleet.instance(1), key, ["samples"], final=True)
    rec = world.rec(key)
    assert set(rec["drive_pending"]) == set(made) and not rec.get("drive_files")
    world.m.lie.clear()
    world.restart()
    calls = len(world.m.asked("drive-put"))
    world.look()
    assert saved(world, key) == made and world.rec(key)["drive_done"] and not world.rec(key)["drive_pending"]
    assert len(world.m.asked("drive-put")) == calls and world.there() == {f"1/{p}": [d] for p, d in made.items()}


def test_a_batch_that_was_noted_but_never_left_is_sent_after_a_restart(world):
    key, real = ended(world), world.m.answer
    made = pictures(world, 4)

    def answer(args, config):
        if args[0] == "drive-put":
            raise ts.Died
        return real(args, config)
    world.m.answer = answer
    world.m.finish()
    world.clock.t += 30
    with pytest.raises(ts.Died):
        world.fleet.drive_push(world.fleet.instance(1), key, ["samples"], final=True)
    noted = {e["id"] for e in world.rec(key)["drive_pending"].values()}
    assert len(noted) == 4 and not world.there()
    world.m.answer = real
    world.restart()
    world.look()
    rec = world.rec(key)
    assert saved(world, key) == made and rec["drive_done"] and not rec["drive_pending"]
    assert world.there() == {f"1/{p}": [d] for p, d in made.items()}
    assert not noted & {e["id"] for e in rec["drive_files"].values()}


def test_google_that_cannot_be_asked_after_a_batch_leaves_nothing_counted_and_nothing_sent_twice(world):
    key = ended(world)
    made = pictures(world, 6)
    real = world.m.answer

    def answer(args, config):
        out = real(args, config)
        if args[0] == "drive-put":  # all six are there; then Google answers nothing more
            world.google.fault("GET", "/drive/v3/files", 10 ** 6, 503)
        return out
    world.m.answer = answer
    world.finish(1)
    rec = world.rec(key)
    assert not rec.get("drive_files") and set(rec["drive_pending"]) == set(made)
    assert rec["drive_wait"]["kind"] == "offline" and "drive_done" not in rec
    world.m.answer = real
    world.google.faults.clear()
    calls = len(world.m.asked("drive-put"))
    world.look(100)
    assert saved(world, key) == made and world.rec(key)["drive_done"] and len(world.m.asked("drive-put")) == calls
    assert world.there() == {f"1/{p}": [d] for p, d in made.items()}


def test_files_that_got_a_session_are_sent_when_google_takes_no_more(world):
    key = ended(world)
    made = pictures(world, 6)
    real, opened = world.google.session, []

    def session(h, query, body):
        opened.append(body["name"])
        return real(h, query, body) if len(opened) <= 4 else world.google.error(h, 403, "storageQuotaExceeded")
    world.google.session = session
    world.finish(1)
    rec = world.rec(key)
    assert set(saved(world, key)) == set(sorted(made)[:4]) and rec["drive_wait"]["kind"] == "quota"
    world.google.session = real
    world.look(100)
    assert saved(world, key) == made and world.rec(key)["drive_done"]


def test_a_file_google_refuses_a_session_for_does_not_hold_up_the_others(world):
    key = ended(world)
    made = pictures(world, 6)
    real = world.google.session
    world.google.session = lambda h, query, body: world.google.error(h, 400, "badRequest") if (
        body["name"] == "s0001.png") else real(h, query, body)
    world.finish(1)
    rec = world.rec(key)
    assert set(saved(world, key)) == set(made) - {"job1/samples/s0001.png"} and rec["drive_final"]
    assert len(world.m.asked("drive-put")) == 1 and rec["drive_missing"]["count"] == 1


def test_files_deleted_in_drive_are_sent_again_together_and_the_record_names_the_new_ones(world):
    key = ended(world)
    world.fleet.set_download({"samples": "during"})
    made = pictures(world, 4)
    world.look(4000)
    first = {p: e["id"] for p, e in world.rec(key)["drive_files"].items()}
    assert set(first) == set(made)
    for fid in first.values():
        world.google.delete(fid)
    world.finish()
    rec = world.rec(key)
    assert saved(world, key) == made and rec["drive_done"] and "drive_missing" not in rec
    assert not {e["id"] for e in rec["drive_files"].values()} & set(first.values())


def test_large_files_go_one_by_one_and_a_batch_is_never_larger_than_its_limits(world, monkeypatch):
    monkeypatch.setattr(rd, "SMALL_FILES", 3)
    monkeypatch.setattr(rd, "SMALL_BYTES", 100)
    key = ended(world, samples="drive", loras="drive")
    sizes = {"a": 101, "b": 60, "c": 40, "d": 1, "e": 1, "f": 1, "g": 1}
    for name, size in sizes.items():
        world.m.put(f"job1/{name}.safetensors", name.encode() * size)
    sent, real = [], world.m.answer

    def answer(args, config):
        if args[0] == "drive-put":
            job = json.loads(config)
            sent.append([Path(j["path"]).stem for j in job.get("files", [job])])
        return real(args, config)
    world.m.answer = answer
    world.finish()
    assert world.rec(key)["drive_done"] and sorted(sum(sent, [])) == sorted(sizes)
    assert all(len(s) <= 3 and (len(s) == 1 or sum(sizes[n] for n in s) <= 100) for s in sent) and ["a"] in sent
    assert {world.google.files[e["id"]]["props"]["rulz"] for e in world.rec(key)["drive_files"].values()} == {"lora"}


# ---------------------------------------------------------------- send_small and the agent's lists


def small(inst, count=4):
    rows = []
    for i in range(count):
        rel, data = f"job1/samples/{i}.png", b"%d" % i * 20
        write(inst, rel, data)
        rows.append({**row(data, rel), "to": f"1/{rel}", "marks": None})
    return rows


def send(drive, remote, rows, **kw):
    kw.setdefault("pending", lambda records: None)
    return rd.send_small(drive, remote, "job1", rows, sleep=lambda s: None, **kw)


def test_a_lost_answer_does_not_send_a_batch_twice(inst, google, drive, at_once):
    rows, remote, noted = small(inst), Remote(), []
    remote.drops = {1}
    out = send(drive, remote, rows, pending=noted.append)
    assert remote.commands() == ["drive-put", "drive-put"] and len(at_once) == 4  # (asked again: nothing began again)
    assert {p: e["id"] for p, e in out.items()} == {p: e["id"] for p, e in noted[0].items()} and len(noted) == 1
    assert all(google.files[e["id"]]["data"] and e["at"] for e in out.values())


def test_nothing_is_sent_when_the_records_cannot_be_written(inst, google, drive, at_once):
    def pending(records):
        raise OSError("disk full")
    remote = Remote()
    with pytest.raises(OSError):
        send(drive, remote, small(inst), pending=pending)
    assert not remote.calls and not at_once


class Scripted:
    """An instance that answers a batch as answer(command, its config, the call's number) says."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def agent(self, *args, config=None, retry=True, timeout="auto"):
        self.calls.append(args[0])
        return SimpleNamespace(returncode=0, stderr=b"", stdout=json.dumps(
            self.answer(args[0], json.loads(config), len(self.calls))).encode())


def test_a_batch_that_stands_still_is_given_up_and_no_file_of_it_counts(inst, google, drive):
    ids = {}

    def answer(command, sent, n):
        ids.update({j["path"]: j["id"] for j in sent.get("files", [])})
        return {"files": [{"path": p, "id": fid, "state": "running", "done": 1, "size": 20} for p, fid in ids.items()]}
    out = send(drive, Scripted(answer), small(inst))
    assert len(out) == 4 and all(isinstance(e, rd.DriveError) and "stands still" in e.message for e in out.values())


@pytest.mark.parametrize("change", [lambda f: f[:-1], lambda f: f[::-1], lambda f: "x", lambda f: [5] * len(f),
                                    lambda f: [{**f[0], "state": "?"}, *f[1:]]])
def test_an_answer_that_is_not_one_says_nothing_of_any_file(inst, google, drive, change):
    noted = []
    remote = Scripted(lambda command, sent, n: {"files": change([
        {"path": j["path"], "id": j["id"], "state": "done", "done": 20, "size": 20} for j in sent["files"]])})
    assert send(drive, remote, small(inst), pending=noted.append) == {} and len(noted[0]) == 4


def test_an_upload_no_record_names_is_left_to_the_single_way(inst, google, drive):
    remote = Scripted(lambda command, sent, n: {"files": [
        {"path": j["path"], "id": "file_id_other", "state": "running", "done": 1, "size": 20} for j in sent["files"]]})
    assert send(drive, remote, small(inst)) == {} and remote.calls == ["drive-put"]


def test_ids_that_are_too_few_or_the_same_are_not_used(google, drive, monkeypatch):
    monkeypatch.setattr(drive, "call", lambda *a, **k: ({"ids": ["file_id_1"] * 3}, {}))
    with pytest.raises(rd.DriveError) as e:
        drive.new_ids(3)
    assert e.value.kind == "offline" and drive.new_ids(1) == ["file_id_1"]


def test_a_list_with_one_bad_file_starts_nothing(inst, google, drive, at_once):
    address = f"{google.google.upload}?upload_id=SESSIONVALUE"
    good = [{**{k: r[k] for k in ("path", "size", "mtime", "sha256")}, "id": f"file_id_{i}", "address": address}
            for i, r in enumerate(small(inst))]
    remote = Remote()
    for change in ({"address": "https://evil.example.com/x"}, {"path": "job1/../job2/x"}, {"size": "5"}, {"id": None},
                   {"path": good[0]["path"]}):
        assert "[refused]" in remote.ask("drive-put", files=[*good[:3], {**good[3], **change}]), change
    for bad in ([], "x", None, good * 30, [*good, 5]):
        assert "[refused]" in remote.ask("drive-put", files=bad)
    for bad in ([], "x", ["job1/a", "job1/../x"], ["job1/a", None]):
        assert "[refused]" in remote.ask("drive-state", paths=bad)
    assert not at_once and not list(agent.FETCH_DIR.glob("drive-*.json"))


def test_a_list_goes_up_with_the_real_detached_program(inst, google, drive):
    rows, remote = small(inst, 9), Remote()
    out = rd.send_small(drive, remote, "job1", rows, pending=lambda records: None, poll=0.3)
    assert {p: google.files[e["id"]]["data"] for p, e in out.items()} == {
        r["path"]: (inst / "output" / r["path"]).read_bytes() for r in rows}
    states = [json.loads(f.read_text()) for f in agent.FETCH_DIR.glob("drive-*.json")]
    assert len(states) == 9 and len({s["pid"] for s in states}) == 1 and agent.drive_running_count() == 0
    assert not any(b"SESSIONVALUE" in f.read_bytes() for f in inst.rglob("*") if f.is_file())


def test_a_file_that_waits_for_its_turn_counts_as_going(inst, google, drive, monkeypatch):
    """The state of a file without a program's pid counts as given up after 30 seconds: every file of a list has it
    before the first upload begins, however long that one takes."""
    module = agent.embedded(agent.DRIVE_PROGRAM, "rulz_drive_put_list")
    met = []

    def run(job):
        met.append([agent.drive_alive({**json.loads(Path(j["state"]).read_text()), "updated": 0}) for j in jobs])
        return "done"
    module.run = run
    agent.FETCH_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [{"path": r["path"], "file": "x", "size": 1, "mtime": OLD, "id": f"file_id_{i}",
             "address": "https://www.googleapis.com/upload/drive/v3/files?upload_id=x",
             "state": str(agent.drive_state_path(r["path"]))} for i, r in enumerate(small(inst, 6))]
    assert module.run_all(jobs) == ["done"] * 6 and met == [[True] * 6] * 6
