"""The Fleet's downloads to Google Drive (scripts/vast/rulz_fleet.py, docs/fleet-drive-contract.md sections 1, 4 and 9):
the rules, the uploads and their records, waiting for Google, training states, several programs at once. The instance
answers with the real agent on a fake install folder, Google is the one of test_drive_google.py on this PC, and the
sign-in is a file of the test's own."""
import base64
import contextlib
import io
import json
import os
import shutil
import sys
import threading
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))
sys.path.insert(0, str(REPO / "tests"))

import rulz_agent as agent  # noqa: E402
import rulz_drive as rd  # noqa: E402
import rulz_fleet as rf  # noqa: E402
import rulz_remote as rr  # noqa: E402
import test_vast_send as ts  # noqa: E402
from rulz_fleet import Refused  # noqa: E402
from test_drive_agent import OLD, PROGRAM, at_once, write  # noqa: E402,F401
from test_drive_google import SECRETS, connected, google, only_this_pc, sha  # noqa: E402,F401

REAL_SIGN_IN = Path.home() / ".rulztrainer" / "google_drive.json"
REAL = ("files", "drive-hash", "drive-put", "drive-state")
ONE_AT_A_TIME = threading.RLock()


@pytest.fixture(autouse=True)
def sign_in_of_the_test(tmp_path, monkeypatch):
    """No test here can reach the real sign-in."""
    monkeypatch.setattr(rd, "CONFIG", tmp_path / "home" / "google_drive.json")


class Machine(ts.Machine):
    """An instance whose output/ is a real folder that the real agent reads and sends from. lie: command -> a function
    of (the config sent, the real answer) that gives another answer."""

    def __init__(self, iid, root):
        super().__init__(iid)
        self.root, self.uploads, self.old, self.lie = root, 0, False, {}
        (root / "output").mkdir(parents=True, exist_ok=True)

    def put(self, rel, data, mtime=OLD):
        return write(self.root, rel, data, mtime)

    def snapshot(self):
        return {**super().snapshot(), **({} if self.old else {"drive_running": self.uploads})}

    def answer(self, args, config):
        if args[0] not in REAL or self.down:
            return super().answer(args, config)
        self.calls.append(tuple(args))
        name = args[1]
        (self.root / "output" / name).mkdir(exist_ok=True)
        (self.root / "output" / name / "status.json").touch()
        sent = json.loads(config) if config else {}
        out, err = io.StringIO(), io.StringIO()
        with ONE_AT_A_TIME:  # (its output and its config are the process's)
            agent.SENT_CONFIG = base64.b64encode(config or b"").decode("ascii")
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    code = agent.main(list(args))
            finally:
                agent.SENT_CONFIG = ""
        answer = json.loads(out.getvalue()) if code == 0 else None
        if args[0] in self.lie and "files" in sent and answer:  # several files in one call: it is asked about each
            answer = {"files": [self.lie[args[0]](*row) for row in zip(sent["files"], answer["files"])]}
        elif args[0] in self.lie:
            answer = self.lie[args[0]](sent or args, answer)
        return code, answer, err.getvalue().encode()

    def asked(self, command):
        return [c for c in self.calls if c[0] == command]


class World(ts.World):
    """ts.World with Machine, Google and a sign-in. moved: the paths each fetch to this PC asked for."""

    def __init__(self, tmp_path, monkeypatch, google, ids=(1,), sign_in=True):  # noqa: F811
        self.box = tmp_path / "inst"
        self.google = google
        self.drive = connected(google, rd.CONFIG) if sign_in else rd.Drive(google=google.google, sleep=lambda s: None)
        self.moved: list[list[str]] = []
        super().__init__(tmp_path, ids=ids)
        for i in ids:
            self.machines[str(i)] = Machine(i, self.box)
            self.fleet.add_instance(i)
        monkeypatch.chdir(self.box if ids else tmp_path)
        monkeypatch.setattr(agent, "DRIVE_PROGRAM", PROGRAM)

    def new_fleet(self):
        fleet = super().new_fleet()
        fleet._drive, fleet.drive_sleep = self.drive, lambda s: None

        def fetch(target, base, files, dest):
            self.moved.append(sorted(files))
            for name in files:
                (dest / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self.box / "output" / name, dest / name)
        fleet.fetch = fetch
        return fleet

    @property
    def m(self):
        return self.machines["1"]

    def look(self, seconds=30.0):
        self.clock.t += seconds
        self.fleet.tick()
        self.drain()

    def drain(self):
        self.fleet.drain()
        self.fleet.drain("drive")

    def tick(self, seconds=30.0):
        self.clock.t += seconds
        self.fleet.tick()
        self.drain()
        self.market.locked = True
        try:
            self.mgr.tick()
        finally:
            self.market.locked = False
        assert not self.mgr.errors, self.mgr.errors
        return self.mgr

    def start(self, job="job1"):
        self.m.run(job)
        self.look()
        return self.fleet.find_run(job)["key"]

    def finish(self, looks=3):
        self.m.finish()
        for _ in range(looks):
            self.look()

    def rec(self, key=None):
        return self.fleet.load_run(key) if key else self.fleet.runs()[0]

    def there(self):
        """{path below the app's folder: [contents]} of what is in Drive, folders left out."""
        out: dict = {}
        for fid, row in self.google.files.items():
            if row["type"] != rd.FOLDER:
                out.setdefault(self.google.path_of(fid).partition("/")[2], []).append(row["data"])
        return out

    def said(self, *kinds):
        return ts.events(self, *kinds)


@pytest.fixture
def world(tmp_path, monkeypatch, google, at_once):  # noqa: F811
    return World(tmp_path, monkeypatch, google)


def to(world, **rules):
    world.fleet.set_download({}, to=rules)


# ---------------------------------------------------------------- without Google Drive


def test_a_fleet_that_never_names_drive_reads_no_sign_in_and_keeps_nothing_new(tmp_path, monkeypatch):
    def reached(*a, **k):
        raise AssertionError("the Fleet reached for Google Drive")

    monkeypatch.setattr(rd, "Drive", reached)
    w = ts.World(tmp_path)
    w.fleet.add_instance(1)
    w.fleet.set_download({"loras": "end", "states": "end"})
    w.machines["1"].run("job1")
    w.tick()
    w.finish_runs()
    for _ in range(4):
        w.tick()
    rec = w.fleet.runs()[0]
    assert rec["pulled_final"] and rec["states_final"] and not [k for k in rec if "drive" in k or k == "download_to"]
    assert "download_to" not in w.fleet.read()["settings"]
    assert "drive" not in (tmp_path / "fleet" / "downloads.json").read_text() and w.fleet.drive_uses() == []
    w.fleet.drive_reset()
    assert "download_to" not in w.fleet.read()["settings"] and "download_to" not in w.fleet.runs()[0]


def test_a_default_fleet_of_a_test_cannot_reach_the_real_sign_in(tmp_path):
    fleet = rf.Fleet(home=tmp_path / "fleet")
    assert fleet.drive is fleet.drive and fleet.drive.path == tmp_path / "home" / "google_drive.json"
    assert fleet.drive.path != REAL_SIGN_IN and not fleet.drive.path.exists()
    assert fleet.drive.status()["state"] == "off"
    with pytest.raises(Refused, match="not connected"):
        fleet.set_download({}, to={"loras": "drive"})


# ---------------------------------------------------------------- the rules (sections 1 and 9)


def test_where_a_kind_goes(world):
    fleet = world.fleet
    said = fleet.set_download({"loras": "end"}, to={"loras": "drive", "best": "both"})
    assert said["download"]["loras"] == "end"
    assert said["download_to"] == {"samples": "pc", "maps": "pc", "best": "both", "loras": "drive", "states": "pc"}
    assert fleet.read()["settings"]["download_to"] == {"loras": "drive", "best": "both"}
    for bad, words in (({"logs": "drive"}, "logs"), ({"tree": "pc"}, "tree"), ({"loras": "cloud"}, "cloud"),
                       ({"loras": None}, "None")):
        with pytest.raises(Refused, match=words):
            fleet.set_download({}, to=bad)
    key = world.start()
    assert fleet.set_download({}, run=key, to={"loras": "pc"})["download_to"] == {"loras": "pc"}
    assert rf.destinations(world.rec(key), fleet.read()["settings"]) == {
        "samples": "pc", "maps": "pc", "best": "both", "loras": "pc", "states": "pc"}
    assert rf.destinations({"download_to": {"loras": "?", "logs": "drive"}}, {"download_to": "x"}) == dict.fromkeys(
        rf.DRIVE_KINDS, "pc")


def test_drive_is_chosen_only_while_it_is_connected(world):
    to(world, loras="drive")
    world.google.token_error = (400, "invalid_grant")
    with contextlib.suppress(rd.DriveError):
        world.drive.token()
    with pytest.raises(Refused, match="connect Google Drive again"):
        to(world, best="drive")
    to(world, loras="both", best="pc")  # (it goes there already)
    world.drive.disconnect()
    with pytest.raises(Refused, match="not connected"):
        to(world, samples="drive")


def test_the_uses_and_the_reset(world):
    fleet = world.fleet
    to(world, loras="drive", best="both", maps="pc")
    key = world.start()
    fleet.set_download({}, run=key, to={"samples": "drive"})
    assert fleet.drive_uses() == [{"run": None, "job": None, "kinds": ["best", "loras"]},
                                  {"run": key, "job": "job1", "kinds": ["samples"]}]
    fleet.drive_reset()
    assert fleet.drive_uses() == [] and set(rf.destinations(world.rec(key), fleet.read()["settings"]).values()) == {"pc"}


def test_a_continued_run_keeps_its_places(world):
    fleet, key = world.fleet, world.start()
    fleet.set_download({}, run=key, to={"loras": "drive"})
    entry = {"id": "e1", "job": "job2", "download_to": {"loras": "drive"}, "continued_from": key}
    with fleet.edit() as st:
        st["queue"]["waiting"].append(entry)
        st["queue"]["paused"] = True
    assert {"run": key, "job": "job2", "kinds": ["loras"]} in fleet.drive_uses()
    fleet.drive_reset()
    assert fleet.read()["queue"]["waiting"][0]["download_to"] == {"loras": "pc"}
    with fleet.edit() as st:  # sent: the run's record gets the entry's rules
        st["queue"]["waiting"] = []
        st["instances"]["1"]["pending"] = {"job3": {"download_to": {"loras": "pc"}}}
    world.m.running = None
    world.m.run("job3")
    world.look()
    assert fleet.find_run("job3")["download_to"] == {"loras": "pc"}


# ---------------------------------------------------------------- the end of a run


def test_the_last_files_go_to_drive_and_to_this_pc_by_their_rules(world):
    to(world, loras="drive", samples="both")
    world.fleet.set_download({"loras": "end", "best": "end", "samples": "end", "states": "off"})
    key = world.start()
    world.m.put("job1/job1_000100.safetensors", b"lora 100")
    world.m.put("job1/job1_best.safetensors", b"the best")
    world.m.put("job1/samples/s1.png", b"sample")
    world.m.put("job1/log.txt", b"log")
    world.finish()
    rec = world.rec(key)
    assert world.there() == {"1/job1/job1_000100.safetensors": [b"lora 100"], "1/job1/samples/s1.png": [b"sample"],
                             "1/job1/job1_best.safetensors": [b"the best"]}
    here = world.fleet.pull_folder(rec)
    assert (here / "samples/s1.png").exists() and (here / "log.txt").exists()
    assert not (here / "job1_000100.safetensors").exists()
    assert (here / "job1_best.safetensors").exists()  # in two kinds: it goes to both places
    entry = rec["drive_files"]["job1/job1_000100.safetensors"]
    assert set(entry) == {*rf.DRIVE_FILE, "kinds", "at"} and entry["kinds"] == ["loras"]
    assert (entry["size"], entry["sha256"], entry["mtime"]) == (8, sha(b"lora 100"), OLD)
    assert rec["drive_files"]["job1/job1_best.safetensors"]["kinds"] == ["loras"]
    assert (rec["final_pull"], rec["drive_final"], bool(rec["pulled_final"]), bool(rec["drive_done"])) == (
        False, False, True, True)
    assert not rec.get("drive_pending") and "drive_missing" not in rec and "loras" not in rec["downloaded"]
    entries = {e["run"]: e for e in world.fleet.downloads(keep=1e9)}
    assert entries[f"{key}#drive"]["to"] == "drive" and entries[f"{key}#drive"]["of"] == key
    assert entries[key]["to"] == "pc"
    assert "to" not in json.loads(world.fleet.downloads_file.read_text())[key]  # as it always was in the file


def test_no_secret_and_no_address_is_written_down(world, capfd, caplog):
    to(world, loras="drive", states="drive")
    world.fleet.set_download({"loras": "end", "states": "end"})
    world.start()
    world.m.put("job1/a.safetensors", b"a")
    held = {}

    def lie(sent, answer):  # it repeats what it was given wherever it can
        held.update(sent)
        return {**answer, "state": "refused", "reason": sent.get("address"), "error": sent.get("address")}
    world.m.lie["drive-put"] = lie
    world.google.put = lambda h, parts, query: world.google.error(h, 400, "badRequest")
    world.finish(12)
    assert "SESSIONVALUE" in held["address"] and world.said("drive_failed")
    texts = [p.read_text(errors="replace") for p in (world.tmp / "fleet").rglob("*") if p.is_file()
             and p.suffix != ".lock"]
    out = capfd.readouterr()
    for text in (*texts, out.out, out.err, caplog.text):
        assert not any(s in text for s in SECRETS) and "upload_id" not in text


def test_during_a_run_size_and_time_decide_and_at_its_end_every_file_is_hashed(world):
    to(world, loras="drive")
    world.fleet.set_download({"loras": "during", "states": "off"})
    key = world.start()
    world.m.put("job1/a.safetensors", b"first")
    world.look(400)
    hashed = len(world.m.asked("drive-hash"))
    assert world.there() == {"1/job1/a.safetensors": [b"first"]} and hashed == 1
    world.look(400)
    assert len(world.m.asked("drive-hash")) == hashed  # nothing new: nothing hashed
    first = world.rec(key)["drive_files"]["job1/a.safetensors"]["id"]
    world.m.put("job1/a.safetensors", b"FIRST")  # other bytes, the same size and time
    world.look(400)
    assert world.there() == {"1/job1/a.safetensors": [b"first"]}
    world.finish()
    rec = world.rec(key)
    assert world.there() == {"1/job1/a.safetensors": [b"FIRST"]}  # the old one went after the new one was confirmed
    assert rec["drive_files"]["job1/a.safetensors"]["id"] != first and first not in world.google.files
    assert "drive_old" not in rec and rec["drive_done"]


def test_a_file_deleted_in_drive_is_sent_again_at_the_end(world):
    to(world, loras="drive")
    world.fleet.set_download({"loras": "during", "states": "off"})
    key = world.start()
    world.m.put("job1/a.safetensors", b"a")
    world.look(400)
    world.google.files[world.rec(key)["drive_files"]["job1/a.safetensors"]["id"]]["trashed"] = True
    world.finish()
    entry = world.rec(key)["drive_files"]["job1/a.safetensors"]
    assert rd.problem(entry, world.drive.confirm([entry["id"]])[entry["id"]]) == ""


def test_a_moved_old_file_is_left_alone(world):
    to(world, loras="drive")
    world.fleet.set_download({"loras": "during", "states": "off"})
    key = world.start()
    world.m.put("job1/a.safetensors", b"a")
    world.look(400)
    old = world.rec(key)["drive_files"]["job1/a.safetensors"]["id"]
    world.google.files[old]["name"] = "mine now"
    world.m.put("job1/a.safetensors", b"newer", OLD + 5)
    world.look(400)
    assert old in world.google.files and "drive_old" not in world.rec(key)


# ---------------------------------------------------------------- Google that waits, instances that fail


@pytest.mark.parametrize("trouble", ["signed_out", "rate", "quota"])
def test_google_that_cannot_take_it_uses_up_no_tries(world, trouble):
    to(world, loras="drive")
    world.fleet.set_download({"loras": "end", "states": "off"})
    key = world.start()
    world.m.put("job1/a.safetensors", b"a" * 50)
    if trouble == "signed_out":
        world.google.token_error = (400, "invalid_grant")
    elif trouble == "rate":
        world.google.fault("GET", "/drive/v3/files/generateIds", 10 ** 6, 429, "rateLimitExceeded")
    else:
        world.google.quota = {"limit": "10", "usage": "5"}
        world.google.put_faults = [(403, "storageQuotaExceeded")] * 100
    world.m.finish()
    gaps, last = [], None
    for _ in range(200):
        world.look(30)
        wait = world.rec(key).get("drive_wait")
        if wait and wait["next"] != last:
            gaps.append(wait["next"] - world.clock.t)
            last = wait["next"]
    rec = world.rec(key)
    assert rec["drive_wait"]["kind"] == trouble and rec.get("drive_fails", 0) == 0 and rec["drive_final"]
    assert len(gaps) <= 8 and gaps[0] <= 60 < gaps[2] and max(gaps) <= 1800  # 1 minute, growing up to 30
    assert len(world.said("drive_waiting")) == 1 and not world.said("drive_failed")
    assert world.fleet.drive_stuck(rec)
    assert not any("job1/a.safetensors" in files for files in world.moved)  # nothing came here in silence
    world.google.token_error, world.google.faults, world.google.put_faults = None, [], []
    world.google.quota = {"limit": None}
    if trouble == "signed_out":
        connected(world.google, rd.CONFIG)
    world.look(1900)
    rec = world.rec(key)
    assert rec["drive_done"] and "drive_wait" not in rec and "drive_error" not in rec
    assert world.there() == {"1/job1/a.safetensors": [b"a" * 50]}


def test_a_full_drive_does_not_start_its_hour_again_with_every_try(world):
    to(world, loras="drive")
    world.fleet.set_download({"loras": "end", "states": "off"})
    key = world.start()
    world.m.put("job1/a.safetensors", b"small")
    world.m.put("job1/b.safetensors", b"b" * 50)
    world.google.quota = {"limit": "60", "usage": "40"}
    world.m.lie["drive-put"] = lambda sent, answer: answer if sent["size"] == 5 else {
        **answer, "state": "refused", "reason": "storageQuotaExceeded", "done": 0}
    real = world.google.add
    world.google.add = lambda fid, name, *a, **k: None if name == "b.safetensors" else real(fid, name, *a, **k)
    world.finish(1)
    since = world.rec(key)["drive_wait"]["since"]
    for _ in range(10):
        world.look(1000)
    rec = world.rec(key)
    assert rec["drive_wait"]["since"] == since and len(world.said("drive_waiting")) == 1
    assert rec["drive_missing"] == {"count": 1, "names": ["job1/b.safetensors"]}


def test_a_lying_machine_ends_after_its_tries(world):
    to(world, loras="drive")
    world.fleet.set_download({"loras": "end", "states": "off"})
    key = world.start()
    world.m.put("job1/a.safetensors", b"a")
    world.m.put("job1/b.safetensors", b"b")
    world.m.lie["drive-put"] = lambda sent, answer: {**answer, "state": "done"} if "a.saf" in sent["path"] else answer
    drop = world.google.put

    def put(h, parts, query):  # what it "sent" of a never arrives
        s = world.google.sessions[query["upload_id"]]
        return world.google.error(h, 404, "notFound") if s["name"] == "a.safetensors" else drop(h, parts, query)
    world.google.put = put
    world.finish(12)
    rec = world.rec(key)
    assert rec["drive_fails"] == rf.PULL_RETRIES and rec["drive_final"] is False and "drive_done" not in rec
    assert [e["run"] for e in world.said("drive_failed")] == [key]
    assert set(rec["drive_files"]) == {"job1/b.safetensors"}  # the others got their turn
    assert not world.moved or not any("a.safetensors" in f for files in world.moved for f in files)


def test_a_file_that_always_changes_counts_in_the_end(world):
    to(world, loras="drive")
    world.fleet.set_download({"loras": "end", "states": "off"})
    key = world.start()
    world.m.put("job1/a.safetensors", b"a")
    world.m.lie["drive-hash"] = lambda sent, answer: {"files": [], "missing": [], "changed": sent["paths"]}
    world.m.finish()
    fails = []
    for _ in range(12):
        world.look()
        fails.append(world.rec(key).get("drive_fails", 0))
    assert fails[:3] == [0, 0, 0] and fails[-1] == rf.PULL_RETRIES and len(world.said("drive_failed")) == 1
    assert world.rec(key)["drive_final"] is False


def test_an_instance_of_an_older_version_says_so(world):
    to(world, loras="drive")
    world.m.old = True
    world.fleet.set_download({"loras": "end", "states": "off"})
    key = world.start()
    world.finish(1)
    assert "too old" in world.rec(key)["drive_error"] and not world.m.asked("drive-hash")


# ---------------------------------------------------------------- restarts, several programs


def test_the_record_is_written_before_the_address_leaves_and_settled_first_after_a_restart(world):
    to(world, loras="drive")
    world.fleet.set_download({"loras": "end", "states": "off"})
    key = world.start()
    world.m.put("job1/a.safetensors", b"a")
    seen = []

    def killed(sent, answer):  # the instance has sent it; the program here ends before it hears
        seen.append(world.rec(key)["drive_pending"]["job1/a.safetensors"])
        raise ts.Died
    world.m.lie["drive-put"] = killed
    world.m.finish()
    world.clock.t += 30
    inst = world.fleet.instance(1)
    with pytest.raises(ts.Died):
        world.fleet.drive_push(inst, key, ["loras"], final=True)
    world.m.lie.clear()
    assert set(seen[0]) == {*rf.DRIVE_FILE, "kinds"} and "address" not in json.dumps(seen[0])
    assert world.google.files[seen[0]["id"]]["data"] == b"a" and not world.rec(key).get("drive_files")
    world.restart()
    puts = len(world.m.asked("drive-put"))
    world.look()
    rec = world.rec(key)
    assert rec["drive_files"]["job1/a.safetensors"]["id"] == seen[0]["id"] and not rec["drive_pending"]
    assert len(world.m.asked("drive-put")) == puts and rec["drive_done"]  # nothing was sent twice


def test_a_run_whose_record_is_gone_sends_nothing(world):
    to(world, loras="drive")
    key = world.start()
    world.m.put("job1/a.safetensors", b"a")
    world.m.lie["drive-hash"] = lambda sent, answer: world.fleet.run_path(key).unlink() or answer
    world.fleet.drive_push(world.fleet.instance(1), key, ["loras"])
    assert not world.m.asked("drive-put") and world.there() == {}


def test_two_programs_do_not_send_the_same_run(world):
    to(world, loras="drive")
    world.fleet.set_download({"loras": "off", "states": "off"})
    key = world.start()
    world.m.put("job1/a.safetensors", b"a")
    other, inst, met = world.new_fleet(), world.fleet.instance(1), []

    def meanwhile(sent, answer):
        met.append(other.drive_push(inst, key, ["loras"]))
        met.append((other.downloading(key), other.downloading(key, "pc"), other.downloading(key, "drive")))
        met.append(other.drive_going(1))
        met.append(other.move_blockers())
        for call in (lambda: other.reboot(1, kill=True), lambda: other.pull_now(key, ["loras"], to="drive"),
                     lambda: other.pull_now(key, ["loras"], to="both"), lambda: other.delete_run(key)):
            with pytest.raises(Refused, match="Google Drive|still going"):
                call()
        met.append(other.pull_now(key, ["loras"])["fetched"])  # a pull of the same run does not wait
        return answer
    world.m.lie["drive-put"] = meanwhile
    done = world.fleet.pull_now(key, ["loras"], to="drive")
    assert done == {"to": "drive", "sent": 1, "mb": 0.0}
    assert met[0]["error"] == rf.DRIVE_BUSY and met[0]["sent"] == 0
    assert met[1:] == [(True, False, True), True, "", 1]
    assert len(world.m.asked("drive-put")) == 1 and not world.fleet.downloading(key)


def test_a_reboot_waits_for_an_upload_the_instance_shows(world):
    world.start()
    world.finish()
    world.m.uploads = 1
    world.look()
    with pytest.raises(Refused, match="Google Drive"):
        world.fleet.reboot(1)
    world.fleet.vast = lambda *a: "rebooting instance"
    assert world.fleet.reboot(1, force=True)["state"] == "rebooting"


def test_an_upload_that_takes_long_stays_going_and_a_pull_of_the_run_goes_on(world, monkeypatch):
    monkeypatch.setattr(rf, "DRIVE_BEAT", 0.01)
    to(world, loras="drive")
    world.fleet.set_download({"loras": "end", "states": "off"})
    key = world.start()
    world.m.put("job1/a.safetensors", b"a")
    began, on = threading.Event(), threading.Event()

    def slow(sent, answer):
        began.set()
        assert on.wait(20)
        return answer
    world.m.lie["drive-put"] = slow
    world.m.finish()
    world.clock.t += 30
    world.fleet.tick()
    assert began.wait(20)
    try:
        world.fleet.drain("io")  # the pulls' lane is through
        assert world.rec(key)["pulled_final"] and not world.rec(key).get("drive_done")
        world.clock.t += 500  # an entry nobody touches would be stale by now
        for _ in range(500):
            entry = next((e for e in world.fleet.downloads() if e["to"] == "drive"), {})
            if entry.get("state") == "going":
                break
            threading.Event().wait(0.01)
        assert entry.get("state") == "going", world.fleet.downloads_file.read_text()
        assert world.fleet.downloading(key)
    finally:
        on.set()
    world.drain()
    assert world.rec(key)["drive_done"]


def test_a_run_closed_by_an_older_program_gets_its_drive_part(world):
    to(world, loras="drive")
    world.fleet.set_download({"loras": "end", "states": "off"})
    key = world.start()
    world.m.put("job1/a.safetensors", b"a")
    world.m.finish()
    world.m.jobs["job1"]["final"] = "done"
    world.fleet.update_run(key, lambda r: r.update(state="done", ended=world.clock.t, final_pull=True, pull_fails=0))
    world.look()
    rec = world.rec(key)
    assert rec["drive_done"] and world.there() == {"1/job1/a.safetensors": [b"a"]}


def test_a_rule_that_changes_while_files_wait_for_google_leaves_none_out(world):
    to(world, loras="drive")
    world.fleet.set_download({"loras": "end", "states": "off"})
    key = world.start()
    world.m.put("job1/a.safetensors", b"a")
    world.google.token_error = (400, "invalid_grant")
    world.finish()
    assert world.rec(key)["drive_final"] and world.rec(key)["pulled_final"]
    world.fleet.drive_reset()
    world.look()
    rec = world.rec(key)
    assert (world.fleet.pull_folder(rec) / "a.safetensors").read_bytes() == b"a"
    assert rec["drive_final"] is False and rec["final_pull"] is False


# ---------------------------------------------------------------- download now


def test_download_now_to_drive_and_to_both(world):
    world.fleet.set_download({"loras": "off", "states": "off"})
    key = world.start()
    world.m.put("job1/a.safetensors", b"a" * 200_000)
    assert world.fleet.pull_now(key, ["loras"], to="drive") == {"to": "drive", "sent": 1, "mb": 0.2}
    assert world.moved == [] or not any("a.safetensors" in f for x in world.moved for f in x)
    both = world.fleet.pull_now(key, ["loras"], to="both")
    assert both["fetched"] == 1 and both["drive"] == {"to": "drive", "sent": 0, "mb": 0.0}
    for kinds, where, words in ((["logs"], "drive", "Only these"), ([], "drive", "Only these"),
                                (["loras", "states"], "drive", "separately"), (["loras"], "moon", "moon")):
        with pytest.raises(Refused, match=words):
            world.fleet.pull_now(key, kinds, to=where)
    world.google.fault("GET", "/drive/v3/files/generateIds", 10 ** 6, 429, "rateLimitExceeded")
    world.m.put("job1/b.safetensors", b"b")
    assert "error" in world.fleet.pull_now(key, ["loras"], to="drive")
    rec = world.rec(key)
    assert "drive_wait" not in rec and not world.said("drive_waiting")  # asked by hand: nothing is tried again
    world.drive.disconnect()
    with pytest.raises(Refused, match="not connected"):
        world.fleet.pull_now(key, ["loras"], to="drive")


def test_the_command_line_names_the_place(world, monkeypatch, capsys):
    monkeypatch.setattr(rf, "Fleet", lambda **k: world.fleet)
    world.start()
    world.m.put("job1/a.safetensors", b"a")

    def call(*args):
        code = rf.main(list(args))
        out = capsys.readouterr()
        return code, json.loads(out.out) if out.out else out.err
    code, said = call("download", "loras=off", "--to", "loras=drive", "--to", "best=both")
    assert code == 0 and said["download_to"]["loras"] == "drive" and said["download"]["loras"] == "off"
    assert call("download", "--to", "loras")[0] == 1 and call("download", "--to", "logs=drive")[0] == 1
    assert call("download")[1]["download_to"]["best"] == "both" and "places" in call("download")[1]
    assert call("download", "--run", "job1", "--to", "loras=pc")[1]["download_to"] == {"loras": "pc"}
    assert call("pull", "job1", "--what", "loras", "--to", "drive") == (0, {"to": "drive", "sent": 1, "mb": 0.0})
    assert call("pull", "job1", "--to", "drive")[0] == 1  # (logs, the default kind, stay here)
    assert {"drive-hash", "drive-put", "drive-state"} <= rr.AGENT_COMMANDS and "drive-hash" not in rr.SHORT_COMMANDS


# ---------------------------------------------------------------- training states


def state(world, step, data=b"state", job="job1"):
    for name in ("train_state.pt", "lora.safetensors"):
        world.m.put(f"{job}/state_{step:06d}/{name}", data + name.encode())


def test_a_newer_state_replaces_the_older_one_only_when_it_is_whole(world):
    to(world, states="drive")
    world.fleet.set_download({"states": "during", "loras": "off"})
    key = world.start()
    state(world, 10)
    world.look(2000)
    first = world.rec(key)["drive_states"]
    assert [s["step"] for s in first] == [10] and set(first[0]["files"]) == {
        "job1/state_000010/train_state.pt", "job1/state_000010/lora.safetensors"}
    state(world, 20)
    world.m.lie["drive-put"] = lambda sent, answer: answer if "train_state" in sent["path"] else {
        **answer, "state": "failed"}
    real = world.google.put
    world.google.put = lambda h, parts, query: world.google.error(h, 400, "badRequest") if world.google.sessions[
        query["upload_id"]]["name"] == "lora.safetensors" else real(h, parts, query)
    world.look(2000)
    assert world.rec(key)["drive_states"] == first and len(world.there()) == 3  # half of the new one, all of the old one
    world.m.lie.clear()
    world.google.put = real
    puts = len(world.m.asked("drive-put"))
    world.finish()
    rec = world.rec(key)
    assert [s["step"] for s in rec["drive_states"]] == [20] and rec["drive_states_final"]
    assert len(world.m.asked("drive-put")) == puts + 1  # the half that was there is not sent again
    assert set(world.there()) == {"1/job1/state_000020/train_state.pt", "1/job1/state_000020/lora.safetensors"}
    assert not rec.get("drive_files") and "drive_old" not in rec
    assert not any("state_" in f for files in world.moved for f in files) and not rec.get("states_final")
    world.look(5000)
    assert set(world.there()) == {"1/job1/state_000020/train_state.pt", "1/job1/state_000020/lora.safetensors"}


def test_an_older_or_a_missing_state_removes_nothing(world):
    to(world, states="drive")
    world.fleet.set_download({"states": "during", "loras": "off"})
    key = world.start()
    state(world, 30)
    world.look(2000)
    kept = world.there()
    shutil.rmtree(world.box / "output" / "job1" / "state_000030")
    state(world, 5, b"x")
    world.finish(10)
    rec = world.rec(key)
    assert world.there() == kept and [s["step"] for s in rec["drive_states"]] == [30]
    assert not rec.get("drive_states_final") and rec["drive_state_fails"] == rf.PULL_RETRIES
    assert len(world.said("drive_failed")) == 1


def test_a_run_without_a_state_is_done_and_a_state_in_both_places_is_in_both(world):
    to(world, states="drive")
    world.fleet.set_download({"states": "end", "loras": "off"})
    key = world.start()
    world.finish()
    assert world.rec(key)["drive_states_final"] and not world.rec(key).get("states_final")
    to(world, states="both")
    key = world.start("job2")
    state(world, 7, job="job2")
    world.finish()
    rec = world.rec(key)
    assert rec["states_final"] and rec["drive_states_final"] and rec["states_pulled"][0]["step"] == 7
    assert (world.fleet.pull_folder(rec) / "state_000007" / "train_state.pt").exists()


def test_a_state_confirmed_but_gone_at_the_second_look_keeps_the_older_one(world):
    to(world, states="drive")
    world.fleet.set_download({"states": "during", "loras": "off"})
    key = world.start()
    state(world, 10)
    world.look(2000)
    state(world, 20)
    real, asked = world.fleet._drive_seen, []

    def seen(entries):
        entries = list(entries)
        asked.append(len(entries))
        out = real(entries)
        return {k: None for k in out} if len(entries) == 2 and len(asked) > 1 else out
    world.fleet._drive_seen = seen
    world.look(2000)
    assert [s["step"] for s in world.rec(key)["drive_states"]] == [10]
    assert "1/job1/state_000010/train_state.pt" in world.there()


# ---------------------------------------------------------------- what proves a file (section 5)

ENTRY = {"id": "file_id_1", "name": "a", "parent": "folder_id_1", "size": 3, "sha256": "a" * 64}
ROW = {"size": 3, "sha256": "a" * 64}
SEEN = {**ENTRY, "trashed": False, "folder": False}


@pytest.mark.parametrize("entry, row, seen, words", [
    (ENTRY, ROW, SEEN, ""),
    (None, ROW, SEEN, "never saved"), ({**ENTRY, "sha256": None}, ROW, SEEN, "never saved"),
    ({**ENTRY, "size": True}, ROW, SEEN, "never saved"), ({**ENTRY, "id": "../x"}, ROW, SEEN, "never saved"),
    (ENTRY, None, SEEN, "could not read"), (ENTRY, {**ROW, "size": 4}, SEEN, "changed"),
    (ENTRY, {**ROW, "sha256": "b" * 64}, SEEN, "changed"), (ENTRY, {}, SEEN, "could not read"),
    (ENTRY, ROW, None, "no longer"), (ENTRY, ROW, {**SEEN, "id": "file_id_2"}, "no longer"),
    (ENTRY, ROW, {**SEEN, "trashed": True}, "trash"), (ENTRY, ROW, {**SEEN, "name": "b"}, "renamed"),
    (ENTRY, ROW, {**SEEN, "parent": "folder_id_2"}, "moved"), (ENTRY, ROW, {**SEEN, "size": 4}, "other bytes"),
    (ENTRY, ROW, {**SEEN, "sha256": "b" * 64}, "other bytes"), (ENTRY, ROW, {**SEEN, "sha256": None}, "checksum"),
    (ENTRY, ROW, {**SEEN, "size": None}, "checksum"), (ENTRY, ROW, {**SEEN, "folder": True}, "moved")])
def test_what_proves_a_file(entry, row, seen, words):
    why = rf.drive_verdict(entry, row, seen)
    assert (why == "") if not words else words in why


def test_the_events_are_known_and_two_of_them_want_a_look():
    assert {"drive_waiting", "drive_failed"} <= set(rf.WAIT_KINDS)
    assert "drive_fell_back" in rf.EVENT_KINDS and "drive_fell_back" not in rf.WAIT_KINDS
    assert isinstance(rf.Fleet.drive, property) and isinstance(rf.Fleet.pull_files, types.FunctionType)
    assert os.environ["RULZ_VAST_HOME"]


def destroy_codes(w):
    from rulztrainer.app import vastmodel
    return {f["code"] for f in vastmodel.destroy_findings(1, {"ours": True}, w.fleet, None, None)[1]} & {
        "not_on_drive", "not_downloaded", "drive_unchecked"}


def test_a_destroy_by_hand_is_warned_until_the_files_are_in_drive(world):
    w = world
    w.fleet.set_download({**dict.fromkeys(rf.DOWNLOAD_KINDS, "off"), "loras": "end"}, to={"loras": "drive"})
    key = w.start()
    assert "not_on_drive" in destroy_codes(w)
    w.fleet.update_run(key, lambda r: r.update(state="done", ended=1.0, final_pull=False, drive_final=True))
    assert "not_on_drive" in destroy_codes(w)
    w.fleet.update_run(key, lambda r: r.update(drive_final=False, drive_fails=rf.PULL_RETRIES))  # given up
    assert "not_on_drive" in destroy_codes(w)
    w.fleet.update_run(key, lambda r: r.update(drive_done=2.0))
    assert destroy_codes(w) == set()  # nothing of it was to come to this PC
    w.fleet.set_download({"logs": "end"})
    assert destroy_codes(w) == {"not_downloaded"}
    w.fleet.update_run(key, lambda r: (r.pop("drive_done"), r.update(pulled_final=2.0)))
    w.fleet.set_download({}, to={"loras": "pc"}, run=key)
    assert destroy_codes(w) == {"not_downloaded"}  # it never got to Drive, and is still to come here
    w.fleet.drive_open = lambda *a: 1 / 0
    assert "drive_unchecked" in destroy_codes(w)


# ---------------------------------------------------------------- found by the reviews


def given_up(w, name="a.safetensors"):
    """A run whose upload was given up: its LoRA is in neither place. Drive takes files again afterwards."""
    to(w, loras="drive")
    w.fleet.set_download({"loras": "end", "states": "off"})
    key = w.start()
    w.m.put(f"job1/{name}", b"a")
    real = w.google.put
    w.google.put = lambda h, parts, query: w.google.error(h, 404, "notFound")
    w.m.lie["drive-put"] = lambda sent, answer: {**answer, "state": "failed"}
    w.finish(12)
    w.google.put = real
    w.m.lie.clear()
    rec = w.rec(key)
    assert rec["drive_fails"] == rf.PULL_RETRIES and rec["pulled_final"] and "not_on_drive" in destroy_codes(w)
    return key


@pytest.mark.parametrize("how", ["general", "own", "reset"])
def test_a_given_up_file_comes_here_when_the_rule_goes_back_to_this_pc(world, how):
    key = given_up(world)
    if how == "reset":
        world.fleet.drive_reset()
    else:
        world.fleet.set_download({}, to={"loras": "pc"}, run=key if how == "own" else None)
    assert destroy_codes(world) == {"not_downloaded"}
    world.look()
    rec = world.rec(key)
    assert (world.fleet.pull_folder(rec) / "a.safetensors").read_bytes() == b"a"
    assert destroy_codes(world) == set() and world.fleet.not_on_drive(rec, world.fleet.read()["settings"]) == ""


def test_an_upload_by_hand_after_it_was_given_up_ends_the_warning(world):
    key = given_up(world)
    assert world.fleet.pull_now(key, ["loras"], to="drive")["sent"] == 1
    world.look()
    rec = world.rec(key)
    assert rec["drive_done"] and "drive_missing" not in rec and destroy_codes(world) == set()
    assert world.there() == {"1/job1/a.safetensors": [b"a"]}


@pytest.mark.parametrize("raised", ["rule", "record"])
def test_a_kind_added_while_the_last_upload_goes_is_sent_too(world, raised):
    to(world, loras="drive", samples="drive")
    world.fleet.set_download({**dict.fromkeys(rf.DOWNLOAD_KINDS, "off"), "loras": "end"})
    key = world.start()
    world.m.put("job1/a.safetensors", b"a")
    world.m.put("job1/samples/one.png", b"p")

    def add(sent, answer):
        world.m.lie.clear()
        if raised == "rule":
            world.fleet.set_download({"samples": "end"}, to={"samples": "drive"})
        else:  # (as a send does that needs every file)
            world.fleet.update_run(key, lambda r: r.update(download={"samples": "end"}))
        return answer
    world.m.lie["drive-put"] = add
    world.finish(5)
    assert set(world.there()) == {"1/job1/a.safetensors", "1/job1/samples/one.png"} and world.rec(key)["drive_done"]


def test_a_kind_that_moves_here_while_the_last_download_goes_comes_too(world):
    to(world, loras="drive")
    world.fleet.set_download({**dict.fromkeys(rf.DOWNLOAD_KINDS, "off"), "loras": "end", "samples": "end"})
    key = world.start()
    world.m.put("job1/a.safetensors", b"a")
    world.m.put("job1/samples/one.png", b"p")
    world.google.token_error = (400, "invalid_grant")
    fetch, once = world.fleet.fetch, []

    def moving(*args):
        if not once:
            once.append(1)
            world.fleet.drive_reset()
        return fetch(*args)
    world.fleet.fetch = moving
    world.finish(5)
    rec, folder = world.rec(key), world.fleet.pull_folder(world.rec(key))
    assert once and (folder / "a.safetensors").exists() and (folder / "samples" / "one.png").exists()
    assert rec["pulled_final"] and rec["final_pull"] is False


def test_a_state_still_to_go_to_drive_is_among_the_uses(world):
    world.fleet.set_download({"states": "end", "loras": "off"})
    key = world.start()
    world.fleet.set_download({}, to={"states": "drive"}, run=key)
    state(world, 10)
    world.google.token_error = (400, "invalid_grant")
    world.finish()
    assert world.fleet.drive_uses() == [{"run": key, "job": "job1", "kinds": ["states"]}]
    world.fleet.drive_reset()
    world.look()
    assert world.rec(key)["states_final"] and world.fleet.drive_uses() == []
    with world.fleet.edit() as st:
        st["instances"]["1"]["gone"] = True
    world.fleet.update_run(key, lambda r: r.update(download_to={"states": "both"}))
    assert world.fleet.drive_uses() == []  # nothing can be asked of it any more


def test_a_state_listed_again_with_a_file_less_removes_nothing(world):
    to(world, states="drive")
    world.fleet.set_download({"states": "during", "loras": "off"})
    key = world.start()
    state(world, 10)
    world.m.put("job1/state_000010/adapter_native.safetensors", b"native")
    world.look(2000)
    kept = world.there()
    assert len(kept) == 3
    (world.box / "output" / "job1" / "state_000010" / "adapter_native.safetensors").unlink()
    world.finish(10)
    rec = world.rec(key)
    assert world.there() == kept and len(rec["drive_states"][0]["files"]) == 3 and not rec.get("drive_states_final")
