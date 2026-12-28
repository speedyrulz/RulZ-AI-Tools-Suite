"""Files between Google Drive, this PC and a rental (docs/drive-to-rentals-contract.md, sections 2 and 4, in
scripts/vast/rulz_drive.py): the copy that is lent and always deleted again, the sweep that never touches a kept file,
the end of a sign-in, uploads from this PC and downloads to it. Google is the one of test_drive_google.py on this PC;
other programs are python processes started here."""
# ruff: noqa: F811 - the fixtures are test_drive_google.py's
import contextlib
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))
sys.path.insert(0, str(REPO / "tests"))

import rulz_drive as rd  # noqa: E402
from test_drive_google import (  # noqa: E402,F401
    CLIENT, SECRET, FakeGoogle, browse, connected, drive, google, leaks, only_this_pc, put_file, sha)

DATA = bytes(range(256)) * 40
MARKS = {"rulz": "lora", "uid": "0123456789abcdef"}
FID = "abcDEF_-123"
OK = f"https://drive.usercontent.google.com/download?id={FID}&export=download&confirm=t"


@pytest.fixture(autouse=True)
def no_lend_left():
    yield
    with rd._LOANS_LOCK:
        left = [loan for loan in rd._LOANS if not loan.left.is_set()]
        rd._LOANS.clear()
    assert not left, "a lend is still open"


@pytest.fixture
def kept(google, drive):
    """The record of a file of the library in Drive."""
    up = drive.begin("LoRAs/face.safetensors", len(DATA), sha(DATA), MARKS)
    send(google, up)
    return up.entry()


def send(google, up, data=DATA):
    request = urllib.request.Request(up.address, data=data, method="PUT", headers={
        "Content-Range": f"bytes 0-{len(data) - 1}/{len(data)}"})
    urllib.request.urlopen(request).close()


def fetch(google, address):
    """What a rental gets from an address: (status, type, bytes)."""
    with urllib.request.urlopen(google.here(address)) as answer:
        return answer.status, answer.headers["Content-Type"], answer.read()


def lent_ids(google):
    return [f for f, row in google.files.items() if row["props"].get("rulz") == "lent"]


def calls(google, method, end):
    return [r for r in google.requests if r[0] == method and r[1].endswith(end)]


def another(drive, google):
    """The Drive of another program on this PC (as far as the file goes)."""
    return rd.Drive(drive.path, google=google.google, sleep=lambda s: None)


def leave_copy(google, name="left.zip", **marks):
    """A shared copy in Drive with these marks, as some program left it."""
    google.next += 1
    fid = f"file_id_{google.next:06d}"
    google.add(fid, name, "my_drive", "application/octet-stream", DATA, {
        "rulz": "lent", "until": str(int(time.time()) + 600), "pc": "f" * 16, "pid": "1", "began": "1", **marks})
    google.files[fid]["shared"] = True
    return fid


@pytest.fixture
def ended():
    """The pid of a program that has ended."""
    done = subprocess.Popen([sys.executable, "-I", "-c", ""])
    done.wait(30)
    return str(done.pid)


@pytest.fixture
def running():
    """(pid, start) of another program that runs."""
    with subprocess.Popen([sys.executable, "-I", "-c", "input()"], stdin=subprocess.PIPE) as other:
        yield str(other.pid), rd._process(other.pid)[1]
        other.stdin.close()


# ---------------------------------------------------------------- the address and the time


def test_the_address_has_one_form():
    assert rd.lent_address(FID) == OK and rd.lent_address_ok(OK)
    assert rd.lent_address_ok(OK.replace(".com/", ".com:443/"))
    for bad in ("", "a/b/c/d/e", "x" * 201, "short", None, FID + "&x=1", FID + "\n"):
        with pytest.raises(rd.DriveError):
            rd.lent_address(bad)


@pytest.mark.parametrize("bad", [
    OK.replace("https", "http"), OK.replace("drive.user", "evil.user"), OK.replace(".com/", ".com.evil.com/"),
    OK.replace(".com/", ".com:444/"), OK.replace("//", "//me@"), OK.replace("//", "//me:pw@"), OK + "#x", OK + "\n",
    OK + "&x=1", OK.replace("&confirm=t", ""), OK.replace("confirm=t", "confirm=s"),
    OK.replace("/download?", "/other?"), OK.replace("/download?", "/download/../x?"),
    OK.replace(FID, "%41" * 5), OK.replace(FID, "abc"), " " + OK,
    OK.replace("https", "HTTPS"), OK.replace("&export=download", ""), OK + f"&id={FID}", None, 5, "", OK.encode()])
def test_nothing_but_that_form_is_an_address(bad):
    assert rd.lent_address_ok(bad) is False


def test_the_time_of_a_lend_is_by_size_and_12_hours_at_most():
    assert [rd.lend_seconds(n) for n in (0, 1, 2_000_000, 2_000_001, 10 ** 10, 10 ** 13)] == [
        900, 901, 901, 902, 5900, 43200]


# ---------------------------------------------------------------- the block


def test_a_lend_shares_a_copy_and_never_the_file(google, drive, kept):
    google.requests.clear()
    with drive.lend(kept) as address:
        assert not google.requests and drive.lending()  # nothing before it is asked for
        before = time.time()
        url = address()
        assert rd.lent_address_ok(url) and fetch(google, url) == (200, "application/octet-stream", DATA)
        (copy,) = lent_ids(google)
        assert url == rd.lent_address(copy) and google.shared() == [copy] and copy != kept["id"]
        assert google.path_of(copy) == "RulZ AI Trainer/Lent/face.safetensors"
        marks = google.files[copy]["props"]
        assert set(marks) == {"rulz", "until", "pc", "pid", "began", "uid"}  # (uid: the copy takes the file's along)
        assert marks["pid"] == str(os.getpid()) and abs(int(marks["until"]) - before - rd.lend_seconds(len(DATA))) < 5
        (row,) = drive.lent()
        assert row.pop("since") == pytest.approx(before, abs=3) and row == {
            "name": "face.safetensors", "until": int(marks["until"]), "here": True}
    assert lent_ids(google) == [] and google.shared() == [] and drive.lent() == [] and not drive.lending()
    assert drive.confirm([kept["id"]])[kept["id"]]["size"] == len(DATA)
    assert fetch(google, url)[1].startswith("text/html")


def test_the_copy_is_checked_before_it_is_shared_and_looked_at_after(google, drive, kept):
    drive.folder("Lent")
    google.requests.clear()
    with drive.lend(kept) as address:
        url = address()
    copy = url.split("id=")[1].split("&")[0]
    api = "/drive/v3/files"
    asked = [(m, p) for m, p, *_ in google.requests]
    # (about: the account, which a lend must know once, then the room)
    assert asked == [("GET", "/drive/v3/about"), ("GET", "/drive/v3/about"), ("GET", f"{api}/generateIds"), ("POST", f"{api}/{kept['id']}/copy"),
                     ("GET", f"{api}/{copy}"), ("POST", f"{api}/{copy}/permissions"), ("GET", "/download"),
                     ("GET", f"{api}/{copy}"), ("DELETE", f"{api}/{copy}")]
    look = calls(google, "GET", "/download")[0]
    assert look[3]["Range"] == "bytes=0-0" and "Authorization" not in look[3]


@pytest.mark.parametrize("error", [rd.DriveError("cancelled", "x"), KeyboardInterrupt(), ValueError(), SystemExit()])
def test_the_copy_is_deleted_on_every_way_out(google, drive, kept, error):
    with pytest.raises(type(error)):
        with drive.lend(kept) as address:
            address()
            assert len(google.shared()) == 1
            raise error
    assert lent_ids(google) == []


def test_the_address_stays_while_the_copy_is_there(google, drive, kept):
    with drive.lend(kept) as address:
        first = address()
        until = google.files[lent_ids(google)[0]]["props"]["until"]
        assert address() == first and len(calls(google, "POST", "/copy")) == 1
        google.files[lent_ids(google)[0]]["shared"] = False  # someone ended the sharing by hand
        assert address() == first and len(google.shared()) == 1
        google.delete(lent_ids(google)[0])
        second = address()
        assert second != first and fetch(google, second)[2] == DATA
        google.files[lent_ids(google)[0]]["trashed"] = True
        third = address()
        assert third not in (first, second) and len(lent_ids(google)) == 1  # the one in the trash is deleted for good
        assert google.files[lent_ids(google)[0]]["props"]["until"] == until  # the end is set once
    assert lent_ids(google) == []
    with pytest.raises(rd.DriveError):  # after the block nothing is made any more
        address()
    assert lent_ids(google) == []


def test_a_copy_with_other_bytes_is_never_shared(google, drive, kept):
    google.spoil_copies = True
    with drive.lend(kept) as address:
        with pytest.raises(rd.DriveError) as e:
            address()
        assert e.value.kind == "changed" and not e.value.waits and lent_ids(google) == []
    assert not calls(google, "POST", "/permissions")


def test_a_copy_without_its_marks_is_never_shared(google, drive, kept, monkeypatch):
    real = FakeGoogle.copy
    monkeypatch.setattr(FakeGoogle, "copy", lambda self, h, fid, body: real(self, h, fid, {
        k: v for k, v in body.items() if k != "appProperties"}))
    with drive.lend(kept) as address:
        with pytest.raises(rd.DriveError):
            address()
    assert not calls(google, "POST", "/permissions") and google.path_of(kept["id"]) in google.paths()
    assert [p for p in google.paths() if p.startswith("RulZ AI Trainer/Lent/")] == []


def test_a_copy_whose_checksum_is_late_is_waited_for(google, drive, kept):
    google.checksum_after = 3
    with drive.lend(kept) as address:
        assert fetch(google, address())[2] == DATA
    google.checksum_after = 10 ** 9
    with drive.lend(kept) as address:
        with pytest.raises(rd.DriveError) as e:
            address()
        assert e.value.waits and lent_ids(google) == []


def test_a_lost_answer_to_the_copy_makes_one_copy(google, drive, kept):
    google.lost.append(["POST", "/copy", 1])
    with drive.lend(kept) as address:
        assert fetch(google, address())[2] == DATA
        assert len(calls(google, "POST", "/copy")) == 2 and len(lent_ids(google)) == 1
    assert lent_ids(google) == []


def test_a_copy_whose_answer_never_came_is_deleted(google, drive, kept):
    google.lost.append(["POST", "/copy", 99])
    with drive.lend(kept) as address:
        with pytest.raises(rd.DriveError) as e:
            address()
        assert e.value.kind == "offline" and lent_ids(google) == [] and google.shared() == []


def test_a_copy_that_appears_after_all_is_found_by_its_mark(google, drive, kept, monkeypatch):
    """Google took longer than this PC waited: the id was asked for and was not there yet."""
    late = []

    def copy(self, h, fid, body):
        late.append((fid, body))
        self.drop(h)

    monkeypatch.setattr(FakeGoogle, "copy", copy)
    with drive.lend(kept) as address:
        with pytest.raises(rd.DriveError):
            address()
    fid, body = late[0]
    google.add(body["id"], body["name"], body["parents"][0], "application/octet-stream", DATA, body["appProperties"])
    assert not drive.lending() and drive.sweep_lent() == 1 and lent_ids(google) == []


def test_an_id_google_did_not_use_is_no_trouble(google, drive, kept, monkeypatch):
    """Google may give the copy an id of its own: that one is shared and deleted."""
    real = FakeGoogle.copy
    monkeypatch.setattr(FakeGoogle, "copy", lambda self, h, fid, body: real(
        self, h, fid, {**body, "id": "its_own_id_1"}))
    with drive.lend(kept) as address:
        assert "id=its_own_id_1&" in address() and google.shared() == ["its_own_id_1"]
    assert lent_ids(google) == []


def test_a_link_that_opens_late_is_waited_for_and_one_that_does_not_can_be_asked_again(google, drive, kept):
    google.withhold = 3
    with drive.lend(kept) as address:
        first = address()
        assert google.withhold == 0
        google.withhold = 10 ** 6
        with pytest.raises(rd.DriveError) as e:
            address()
        assert (e.value.kind, e.value.waits) == ("rate", True) and "id=" not in str(e.value)
        google.withhold = 0
        assert address() == first


def test_too_little_room_is_said_before_anything_is_made(google, drive, kept):
    google.quota = {"limit": "1000", "usage": "999"}
    with drive.lend(kept) as address:
        with pytest.raises(rd.DriveError, match="too little room") as e:
            address()
    assert e.value.kind == "quota" and not calls(google, "POST", "/copy")


def test_a_file_that_is_gone_ends_it_and_a_deleted_folder_does_not(google, drive, kept):
    google.delete(drive.folder("Lent"))
    with drive.lend(kept) as address:
        assert fetch(google, address())[2] == DATA
    google.delete(kept["id"])
    with drive.lend(kept) as address:
        with pytest.raises(rd.DriveError) as e:
            address()
    assert e.value.kind == "gone" and not e.value.waits and lent_ids(google) == []


@pytest.mark.parametrize("change", [{"id": "../about"}, {"sha256": "x"}, {"size": "5"}, {"size": 0}, {"name": None}])
def test_a_record_that_cannot_be_used_is_refused(google, drive, kept, change):
    google.requests.clear()
    with pytest.raises(rd.DriveError) as e:
        with drive.lend({**kept, **change}):
            pass
    assert e.value.kind == "refused" and not google.requests and not drive.lending()


def test_the_hard_end_deletes_the_copy_though_nobody_asks(google, drive, kept):
    with drive.lend(kept, seconds=5) as address:
        address()
        end = time.monotonic() + 30
        while lent_ids(google) and time.monotonic() < end:
            time.sleep(0.05)
        assert lent_ids(google) == []
        with pytest.raises(rd.DriveError) as e:
            address()
        assert e.value.kind == "expired" and not e.value.waits and lent_ids(google) == []


def test_no_lend_is_longer_than_12_hours(google, drive, kept):
    with drive.lend(kept, seconds=10 ** 9) as address:
        address()
        assert int(google.files[lent_ids(google)[0]]["props"]["until"]) <= time.time() + 12 * 3600 + 1


def test_a_copy_that_cannot_be_deleted_is_no_error_and_stays_on_the_list(google, drive, kept):
    with drive.lend(kept) as address:
        address()
        google.fault("DELETE", "/drive/v3/files/", 3, 503)
    assert len(google.shared()) == 1 and drive.lending()  # so the Fleet sweeps every minute
    assert drive.sweep_lent() == 1 and google.shared() == [] and not drive.lending()


def test_two_lends_at_once_do_not_touch_each_other(google, drive, kept):
    other = another(drive, google)
    with drive.lend(kept) as one, other.lend(kept) as two:
        a, b = one(), two()
        assert a != b and drive.sweep_lent() == 0 == other.sweep_lent() and len(google.shared()) == 2
        assert [r["here"] for r in drive.lent()] == [True, True]
    assert lent_ids(google) == []


def test_many_threads_get_one_copy(google, drive, kept):
    got = []
    with drive.lend(kept) as address:
        threads = [threading.Thread(target=lambda: got.append(address())) for _ in range(6)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert len(got) == 6 and len(set(got)) == 1 and len(lent_ids(google)) == 1


def test_no_id_of_a_copy_and_no_address_is_kept_or_said(google, drive, kept, capfd):
    texts = []
    with drive.lend(kept) as address:
        copy = address().split("id=")[1].split("&")[0]
        google.withhold = 10 ** 6
        for fault in (("GET", f"/drive/v3/files/{copy}", 3, 403, "forbidden"),
                      ("POST", "/drive/v3/files/", 3, 500, "x")):
            google.fault(*fault)
            with pytest.raises(rd.DriveError) as e:
                address()
            texts.append("".join(traceback.format_exception(e.value)))
        texts += [json.dumps(drive.lent()), repr(address), repr(list(rd._LOANS)), json.dumps(drive.status())]
    texts += [f.read_text(errors="replace") for f in drive.path.parent.iterdir()] + list(capfd.readouterr())
    assert not any(copy in t or "usercontent" in t or leaks(t) for t in texts if "refresh_token" not in t)
    saved = json.loads(drive.path.read_text())
    assert copy not in json.dumps(saved)
    assert set(saved) == {"client_id", "client_secret", "refresh_token", "folders", "pc", "account"}


# ---------------------------------------------------------------- the sweep


def test_the_sweep_goes_by_the_time_the_pc_and_the_program(google, drive, kept, ended, running):
    pc, now = drive._this_pc(), int(time.time())
    pid, began = running
    gone = [leave_copy(google, until=str(now - 1)), leave_copy(google, until="soon"), leave_copy(google, until=""),
            leave_copy(google, until=str(now + 10 ** 7)),  # (written by a clock that was wrong)
            leave_copy(google, pc=pc, pid=ended, began=""), leave_copy(google, pc=pc, pid=pid, began=began + "1"),
            leave_copy(google, pc=pc, pid=str(os.getpid()), began=rd._process(os.getpid())[1])]
    google.files[gone[0]]["trashed"] = True
    stay = [leave_copy(google), leave_copy(google, pid=ended),  # another PC's
            leave_copy(google, pc=pc, pid=pid, began=began), leave_copy(google, pc=pc, pid="?")]
    assert drive.sweep_lent() == len(gone)
    assert sorted(lent_ids(google)) == sorted(stay) and kept["id"] in google.files
    assert [r["here"] for r in drive.lent()].count(True) == 2


def test_the_sweep_never_deletes_a_kept_file(google, drive, kept, monkeypatch):
    """Not even when the listing says it is a lent one: the file itself is asked, and its word counts."""
    old = {"until": "1", "pc": drive._this_pc()}
    google.files[kept["id"]]["props"].update(old)
    plain = put_file(google, drive, "inst/job/a.bin", b"abc")
    folder = leave_copy(google, until="1")
    google.files[folder]["type"] = rd.FOLDER
    others = []
    for mark in ("Lent", "lent ", "dataset", "cache", "trainer-root"):
        others.append(leave_copy(google, rulz=mark, until="1"))
    assert drive.sweep_lent() == 0 and not calls(google, "DELETE", "")
    real = FakeGoogle.view

    def view(self, fid, look=False, fields=""):
        out = real(self, fid, look, fields)
        if "nextPageToken" in fields:
            out["appProperties"] = {**out.get("appProperties", {}), "rulz": "lent", **old}
        return out

    monkeypatch.setattr(FakeGoogle, "view", view)
    monkeypatch.setattr(drive, "_rows", lambda q, more="": rd.Drive._rows(drive, "trashed = false", more))  # every file
    google.requests.clear()
    assert len(list(drive._lent_rows())) > 5
    assert drive.sweep_lent() == 0 and calls(google, "GET", f"/{kept['id']}") and not calls(google, "DELETE", "")
    assert {kept["id"], plain.id, folder, *others} <= set(google.files)


def test_a_mark_that_changed_since_the_listing_counts(google, drive, kept):
    pc, fid = drive._this_pc(), leave_copy(google, until="1")
    real = drive._row

    def row(asked, more=""):
        google.files[asked]["props"]["until"] = str(int(time.time()) + 600)
        return real(asked, more)

    drive._row = row
    assert pc and drive.sweep_lent() == 0 and fid in google.files


def test_one_copy_that_cannot_be_deleted_does_not_keep_the_others(google, drive):
    drive.room()  # (the first use, which sweeps)
    fids = [leave_copy(google, until="1") for _ in range(3)]
    google.fault("DELETE", f"/drive/v3/files/{fids[0]}", 99, 403, "forbidden")
    with pytest.raises(rd.DriveError) as e:
        drive.sweep_lent()
    assert lent_ids(google) == [fids[0]] and fids[0] not in str(e.value)


def test_the_first_use_sweeps_once_and_its_trouble_is_nobody_s(google, drive):
    leave_copy(google, until="1")
    drive.status()
    assert not google.requests and len(google.shared()) == 1
    drive.new_id()
    assert google.shared() == []
    leave_copy(google, until="1")
    drive.new_id()
    assert len(google.shared()) == 1  # the Fleet's loop does the rest
    other = another(drive, google)
    google.lost.append(["GET", "/drive/v3/files", 99])
    assert other.new_id().startswith("file_id_")


def test_a_sign_in_sweeps(google, tmp_path):
    d = rd.Drive(tmp_path / "home" / "google_drive.json", google=google.google, sleep=lambda s: None)
    d.set_client(CLIENT, SECRET)
    leave_copy(google, until="1")
    sign = d.sign_in()
    assert browse(google, sign)[0] == 200 and sign.wait(10) and lent_ids(google) == []


def test_not_connected_is_said(tmp_path, google):
    d = rd.Drive(tmp_path / "google_drive.json", google=google.google)
    for call in (d.sweep_lent, d.lent, d.marked):
        with pytest.raises(rd.DriveError) as e:
            call()
        assert e.value.kind == "signed_out"
    with d.lend({"id": FID, "name": "a", "parent": "p", "size": 1, "sha256": "a" * 64}) as address:
        with pytest.raises(rd.DriveError, match="not connected"):
            address()
    assert not d.path.exists()


# ---------------------------------------------------------------- the programs of this PC


def test_a_program_is_known_by_its_pid_and_start(ended, running):
    pid, began = running
    assert began and rd._runs(pid, began) and not rd._runs(pid, began + "1") and rd._runs(pid, "")
    assert not rd._runs(ended, "") and not rd._runs("0", "") and not rd._runs("9999999999", "")
    assert rd._runs("", "") and rd._runs("x", "")  # (unknown: its time ends it)
    assert rd._process(os.getpid())[1] == rd._process(os.getpid())[1] != ""


def test_a_program_without_psutil_says_the_same(running):
    pid, began = running
    code = ("import sys; sys.path.insert(0, sys.argv[1]); sys.modules['psutil'] = None; import rulz_drive as rd; "
            "print(rd._process(int(sys.argv[2])))")
    done = subprocess.run([sys.executable, "-I", "-c", code, str(REPO / "scripts" / "vast"), pid], capture_output=True,
                          text=True)
    assert done.stdout.strip() == repr((True, began)), done.stderr


PROGRAM = """
import json, os, sys, threading, time
sys.path.insert(0, sys.argv[1])
import rulz_drive as rd
google, entry, how = rd.Google(**json.loads(sys.argv[3])), json.loads(sys.argv[4]), sys.argv[5]
drive = rd.Drive(sys.argv[2], google=google, sleep=lambda s: None)
real, out = rd.Drive.call, threading.Event()

def call(self, method, url, *a, **k):
    if how == "before " + url.rsplit("/", 1)[1]:
        os._exit(7)
    answer = real(self, method, url, *a, **k)
    if how == "after " + url.rsplit("/", 1)[1]:
        os._exit(7)
    return answer

rd.Drive.call = call

def work():
    with drive.lend(entry) as address:
        address()
        out.set()
        if how == "crash":
            os._exit(7)
        time.sleep(600)

threading.Thread(target=work, daemon=True).start()
sys.exit(0 if out.wait(60) else 3)
"""


def program(google, drive, kept, how):
    return subprocess.run([sys.executable, "-I", "-c", PROGRAM, str(REPO / "scripts" / "vast"), str(drive.path),
                           json.dumps(google.google._asdict()), json.dumps(kept), how], timeout=120,
                          capture_output=True, text=True)


def test_a_program_that_ends_with_a_download_in_a_thread_deletes_the_copy(google, drive, kept):
    done = program(google, drive, kept, "end")
    assert done.returncode == 0, done.stderr
    assert calls(google, "POST", "/permissions") and lent_ids(google) == [] and not leaks(done.stderr + done.stdout)


@pytest.mark.parametrize("how, copies, shared", [
    ("before copy", 0, 0), ("after copy", 1, 0), ("before permissions", 1, 0), ("after permissions", 1, 1),
    ("crash", 1, 1)])
def test_a_program_that_dies_leaves_nothing_the_next_one_does_not_find(google, drive, kept, how, copies, shared):
    assert program(google, drive, kept, how).returncode == 7
    assert (len(lent_ids(google)), len(google.shared())) == (copies, shared)
    another(drive, google).room()  # any first use
    assert lent_ids(google) == [] and google.shared() == [] and kept["id"] in google.files


def test_a_running_program_s_copy_is_left_alone(google, drive, kept):
    env = [sys.executable, "-I", "-c", PROGRAM.replace("sys.exit(0 if out.wait(60) else 3)",
                                                       "out.wait(60); print('lent', flush=True); input()")]
    with subprocess.Popen([*env, str(REPO / "scripts" / "vast"), str(drive.path), json.dumps(google.google._asdict()),
                           json.dumps(kept), "end"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as other:
        assert other.stdout.readline().strip() == "lent"
        assert drive.sweep_lent() == 0 and len(google.shared()) == 1 and [r["here"] for r in drive.lent()] == [True]
        other.kill()
        other.wait(30)
        assert drive.sweep_lent() == 1 and google.shared() == []


# ---------------------------------------------------------------- the end of the sign-in


OTHER = "999-other.apps.googleusercontent.com"
ENDS = {"disconnect": lambda d, **k: d.disconnect(**k), "client": lambda d, **k: d.set_client(OTHER, SECRET, **k)}


@pytest.mark.parametrize("how", list(ENDS))
def test_the_end_of_the_sign_in_deletes_every_copy_first(google, drive, kept, how):
    leave_copy(google)  # another PC's: nobody could delete it once Google has withdrawn the sign-in
    with drive.lend(kept) as address:
        address()
        ENDS[how](drive)
        assert google.shared() == [] and drive.status()["state"] == "off" and kept["id"] in google.files
        with pytest.raises(rd.DriveError) as e:  # and the lend that is still open makes no other
            address()
        assert e.value.kind == "signed_out" and lent_ids(google) == []


def test_a_copy_the_listing_does_not_show_yet_is_deleted_too(google, drive, kept, monkeypatch):
    with drive.lend(kept) as address:
        address()
        monkeypatch.setattr(drive, "_rows", lambda query, more="": iter(()))
        drive.disconnect()
        assert google.shared() == [] and drive.status()["state"] == "off"


@pytest.mark.parametrize("how", list(ENDS))
@pytest.mark.parametrize("trouble", ["delete", "list", "ended"])
def test_a_copy_that_cannot_be_deleted_keeps_the_sign_in_until_the_user_says_so(google, drive, kept, how, trouble):
    drive._this_pc()  # (this PC has lent something before)
    drive.room()
    fid = leave_copy(google, name="secret set.zip")
    before = json.loads(drive.path.read_text())
    if trouble == "delete":
        google.fault("DELETE", "/drive/v3/files/", 99, 403, "forbidden")
    elif trouble == "list":
        google.lost.append(["GET", "/drive/v3/files", 99])
    else:
        drive._access, google.refresh = None, "1//another"
    with pytest.raises(rd.DriveError) as e:
        ENDS[how](drive)
    assert e.value.kind == "lent" and e.value.names == (["secret set.zip"] if trouble == "delete" else [])
    assert ("secret set.zip" in str(e.value)) == (trouble == "delete") and fid not in str(e.value)
    assert not leaks("".join(traceback.format_exception(e.value))) and not calls(google, "POST", "/revoke")
    now = json.loads(drive.path.read_text())
    assert {k: now[k] for k in before} == before
    ENDS[how](drive, leave=True)
    assert "refresh_token" not in json.loads(drive.path.read_text()) and drive.status()["state"] == "off"
    assert google.shared() == [fid]


def test_leave_still_deletes_what_can_be_deleted(google, drive):
    one, two = leave_copy(google), leave_copy(google)
    google.fault("DELETE", f"/drive/v3/files/{one}", 99, 403, "forbidden")
    drive.disconnect(leave=True)
    assert google.shared() == [one] and two not in google.files


def test_a_pc_that_never_lent_disconnects_with_google_away(google, drive):
    google.token_error = (503, "x")
    google.fault("POST", "/revoke", 99, 503)
    assert drive.disconnect() is False and drive.status()["state"] == "off"


def test_the_same_client_again_ends_nothing(google, drive, kept):
    with drive.lend(kept) as address:
        address()
        drive.set_client(CLIENT, SECRET + "2")
        assert len(google.shared()) == 1 and drive.status()["state"] == "ready"
        drive.set_client(CLIENT, SECRET)


def test_no_copy_is_made_while_the_sign_in_ends(google, drive, kept, monkeypatch):
    """Another program is between its copy and its mark on this PC's lock: the end waits for it, then deletes it."""
    made, go, real = threading.Event(), threading.Event(), rd._Loan.settle

    def settle(self, *a):
        made.set()
        assert go.wait(30)
        return real(self, *a)

    monkeypatch.setattr(rd._Loan, "settle", settle)
    other, got = another(drive, google), []

    def lend():
        with contextlib.suppress(rd.DriveError), other.lend(kept) as address:
            got.append(address())

    worker = threading.Thread(target=lend)
    worker.start()
    assert made.wait(30)
    ending = threading.Thread(target=drive.disconnect)
    ending.start()
    ending.join(0.5)
    assert ending.is_alive() and drive.status()["state"] == "ready"
    go.set()
    ending.join(30)
    worker.join(30)
    assert drive.status()["state"] == "off" and google.shared() == [] and lent_ids(google) == []


# ---------------------------------------------------------------- uploads from this PC


KIB = 256 * 1024
BIG = os.urandom(3 * KIB + 100)


@pytest.fixture
def small_pieces(monkeypatch):
    monkeypatch.setattr(rd, "PIECE", KIB)
    monkeypatch.setattr(rd, "BLOCK", 64 * 1024)


@pytest.fixture
def local(tmp_path):
    f = tmp_path / "set.zip"
    f.write_bytes(BIG)
    return f


def put(drive, path, data=BIG, **more):
    notes = more.pop("notes", [])
    kw = {"size": len(data), "sha256": sha(data), "marks": MARKS, "pending": notes.append, **more}
    return drive.put(path, "LoRAs/set.zip", **kw)


def puts(google):
    return [r[3].get("Content-Range") for r in google.requests if r[0] == "PUT"]


def nothing_there(google):
    """Not even for a moment: no upload session got its last byte."""
    return "RulZ AI Trainer/LoRAs/set.zip" not in google.paths() and not any(
        s["state"] == "done" for s in google.sessions.values())


def test_put_uploads_in_pieces_and_notes_it_before_the_first_byte(google, drive, local, small_pieces):
    notes, told = [], []

    def pending(record):
        assert not puts(google)
        notes.append(record)

    entry = put(drive, local, pending=pending, progress=lambda done, total: told.append((done, total)))
    assert google.files[entry["id"]]["data"] == BIG and google.files[entry["id"]]["props"] == MARKS
    assert google.path_of(entry["id"]) == "RulZ AI Trainer/LoRAs/set.zip" and google.shared() == []
    assert entry.pop("at") == pytest.approx(time.time(), abs=10)
    assert set(entry) == {"id", "name", "parent", "size", "sha256"}
    (note,) = notes
    assert note.pop("began") and note == entry
    total = len(BIG)
    assert puts(google) == [f"bytes {a}-{min(a + KIB, total) - 1}/{total}" for a in range(0, total, KIB)]
    assert told == sorted(set(told)) and told[-1] == (total, total) and len(told) > 8
    assert not any("Authorization" in r[3] for r in google.requests if r[0] == "PUT") and "SESSION" not in str(notes)


def test_put_asks_where_it_got_to_after_an_error(google, drive, local, small_pieces):
    google.put_faults = [None, ("drop", 1000), (503, "backendError"), ("keep", 0), (429, "rateLimitExceeded")]
    told = []
    entry = put(drive, local, progress=lambda done, total: told.append(done))
    assert google.files[entry["id"]]["data"] == BIG and f"bytes */{len(BIG)}" in puts(google) and told == sorted(told)
    assert len(google.sessions) == 1


def test_put_takes_a_new_session_when_one_ended(google, drive, local, small_pieces):
    google.put_faults = [None, (404, "notFound")]
    notes = []
    entry = put(drive, local, notes=notes)
    assert len(notes) == 2 and notes[1]["id"] == entry["id"] != notes[0]["id"] and notes[0]["id"] not in google.files
    google.put_faults = [(410, "x")] * 99
    with pytest.raises(rd.DriveError) as e:
        put(drive, local)
    assert e.value.waits


@pytest.mark.parametrize("fault, kind", [((503, "x"), "offline"), ((403, "storageQuotaExceeded"), "quota"),
                                         ((403, "forbidden"), "refused"), ((401, "authError"), "refused"),
                                         ((429, "x"), "rate")])
def test_put_errors_have_a_kind(google, drive, local, small_pieces, monkeypatch, fault, kind):
    monkeypatch.setattr(rd, "MOVE_FAILS", 3)
    google.put_faults = [fault] * 99
    with pytest.raises(rd.DriveError) as e:
        put(drive, local)
    assert e.value.kind == kind and nothing_there(google) and not leaks("".join(traceback.format_exception(e.value)))


def test_an_upload_whose_last_answer_was_lost_is_taken(google, drive, local, small_pieces, monkeypatch):
    """The program ended after the last byte: the next one finds the file by the record."""
    notes = []
    monkeypatch.setattr(rd, "_settle", lambda *a, **k: (_ for _ in ()).throw(rd.DriveError("offline", "x")))
    with pytest.raises(rd.DriveError):
        put(drive, local, notes=notes)
    monkeypatch.undo()
    google.requests.clear()
    entry = put(another(drive, google), local, began=notes[0], notes=notes)
    assert entry["id"] == notes[0]["id"] and len(notes) == 1 and not puts(google) and "began" not in entry


def test_an_unfinished_upload_starts_again(google, drive, local, small_pieces, monkeypatch):
    notes = []
    monkeypatch.setattr(rd, "MOVE_FAILS", 1)
    google.put_faults = [None, (503, "x"), (503, "x"), (503, "x")]
    with pytest.raises(rd.DriveError):
        put(drive, local, notes=notes)
    google.put_faults = []
    entry = put(another(drive, google), local, began=notes[0], notes=notes)
    assert len(notes) == 2 and entry["id"] == notes[1]["id"] and google.files[entry["id"]]["data"] == BIG
    other = {**notes[1], "sha256": "0" * 64}  # a record of other bytes is not this file's
    assert put(drive, local, began=other)["id"] != entry["id"]


def test_put_refuses_a_file_that_is_not_the_hashed_one(google, drive, local, small_pieces):
    for data in (BIG[:-1] + bytes([BIG[-1] ^ 1]), BIG[:-1], BIG + b"x", bytes([BIG[0] ^ 1]) + BIG[1:]):
        local.write_bytes(data)
        with pytest.raises(rd.DriveError) as e:
            put(drive, local)
        assert e.value.kind == "changed" and nothing_there(google)
    with pytest.raises(rd.DriveError) as e:
        put(drive, local.with_name("none.zip"))
    assert e.value.kind == "local" and str(local.parent) not in str(e.value)


def test_put_notices_a_file_that_changes_while_it_is_read(google, drive, local, small_pieces):
    def progress(done, total):
        if done >= KIB:
            with open(local, "r+b") as f:
                f.seek(2 * KIB + 5)
                f.write(b"changed")

    with pytest.raises(rd.DriveError) as e:
        put(drive, local, progress=progress)
    assert e.value.kind == "changed" and nothing_there(google)


def test_put_can_be_cancelled_in_the_middle_of_a_piece(google, drive, local, monkeypatch):
    monkeypatch.setattr(rd, "BLOCK", 64 * 1024)  # (one piece for the whole file)
    stop, told = threading.Event(), []

    def progress(done, total):
        told.append(done)
        if done:
            stop.set()

    with pytest.raises(rd.DriveError) as e:
        put(drive, local, progress=progress, cancel=stop)
    assert e.value.kind == "cancelled" and max(told) <= 128 * 1024 and nothing_there(google)
    with pytest.raises(rd.DriveError):
        put(drive, local, cancel=stop)
    assert len(google.sessions) == 1  # (nothing was begun)


def test_put_refuses_first(google, drive, local):
    google.quota = {"limit": "100", "usage": "0"}
    with pytest.raises(rd.DriveError, match="too little room") as e:
        put(drive, local)
    assert e.value.kind == "quota" and not google.sessions
    google.quota = {}
    for marks in ({"rulz": "lent", "uid": "a"}, {"rulz": "lora"}, {}, None, {**MARKS, "until": "1"},
                  {"rulz": [], "uid": "a"}):
        with pytest.raises(rd.DriveError):
            put(drive, local, marks=marks)
        with pytest.raises(rd.DriveError):
            drive.begin("a.bin", 1, sha(b"a"), marks if marks is not None else 5)

    def pending(record):
        raise OSError("disk full")

    with pytest.raises(OSError):
        put(drive, local, pending=pending)
    assert not puts(google)


def test_put_an_empty_file(google, drive, tmp_path):
    (tmp_path / "e").write_bytes(b"")
    entry = put(drive, tmp_path / "e", b"")
    assert google.files[entry["id"]]["data"] == b""


# ---------------------------------------------------------------- the kept files


def test_marked_lists_the_kept_files_by_kind(google, drive, kept):
    google.page = 1
    put_file(google, drive, "inst/job/a.bin", b"abc")
    zipped = {"rulz": "dataset", "uid": "b" * 16}
    ups = [drive.begin(f"Datasets/x/{n}.zip", len(DATA), sha(DATA), zipped) for n in range(3)]
    [send(google, u) for u in ups]
    google.files[ups[2].id]["trashed"] = True
    with drive.lend(kept) as address:
        address()
        assert drive.marked("lora") == [{**kept, "marks": MARKS}]
        assert drive.marked("dataset") == [{**u.entry(), "marks": zipped} for u in ups[:2]]
        assert drive.marked("cache") == []
        assert [m["id"] for m in drive.marked()] == [kept["id"], ups[0].id, ups[1].id]
    for kind in ("lent", "x' or '", 5):
        with pytest.raises(rd.DriveError):
            drive.marked(kind)


# ---------------------------------------------------------------- downloads to this PC


@pytest.fixture
def big(google, drive):
    up = drive.begin("LoRAs/big.bin", len(BIG), sha(BIG), MARKS)
    send(google, up, BIG)
    return up.entry()


def test_get_downloads_with_the_sign_in_and_shares_nothing(google, drive, big, tmp_path):
    to, told = tmp_path / "new" / "a.bin", []
    assert drive.get(big, to, progress=lambda done, total: told.append((done, total))) is None
    assert to.read_bytes() == BIG and [f.name for f in to.parent.iterdir()] == ["a.bin"]
    assert told[-1] == (len(BIG), len(BIG)) and told == sorted(set(told)) and google.shared() == []
    assert not calls(google, "POST", "/copy") and not calls(google, "POST", "/permissions")


def test_get_goes_on_after_a_drop_and_with_a_new_token(google, drive, big, tmp_path):
    google.media_faults = [1000, 0, 300_000]
    google.access.clear()
    drive.get(big, tmp_path / "a.bin")
    asked = [r[3].get("Range") for r in google.requests if r[2].get("alt") == "media"]
    assert (tmp_path / "a.bin").read_bytes() == BIG and asked[:2] == [None, "bytes=1000-"] and len(asked) == 4


def test_get_starts_again_when_the_range_is_ignored_and_renews_a_token(google, drive, big, tmp_path, monkeypatch):
    real, seen = FakeGoogle.media, []

    def media(self, h, fid):
        seen.append(h.headers.get("Range"))
        if len(seen) == 2:
            self.access.clear()
            return self.error(h, 401, "authError")
        if "Range" in h.headers:
            del h.headers["Range"]
        real(self, h, fid)

    monkeypatch.setattr(FakeGoogle, "media", media)
    google.media_faults = [KIB + 5]
    drive.get(big, tmp_path / "a.bin")
    assert (tmp_path / "a.bin").read_bytes() == BIG and seen == [None, f"bytes={KIB + 5}-", f"bytes={KIB + 5}-"]


def test_get_replaces_nothing_unless_the_file_is_right(google, drive, big, tmp_path):
    to = tmp_path / "a.bin"
    to.write_bytes(b"mine")
    stop = threading.Event()

    def cancel(done, total):
        stop.set()

    google.media_faults = []
    with pytest.raises(rd.DriveError) as e:
        drive.get(big, to, progress=cancel, cancel=stop)
    assert e.value.kind == "cancelled"
    for change, kind in (({"sha256": "0" * 64}, "changed"), ({"size": 5}, "changed"), ({"id": "file_id_none"}, "gone")):
        with pytest.raises(rd.DriveError) as e:
            drive.get({**big, **change}, to)
        assert e.value.kind == kind
    google.media_faults = [0] * 99
    with pytest.raises(rd.DriveError) as e:
        drive.get(big, to)
    assert e.value.kind == "offline" and big["id"] not in str(e.value)
    google.media_faults = []
    real = google.files[big["id"]]["data"]
    google.checksum_after = 10 ** 9  # (Google does not say it yet: the bytes themselves are hashed)
    google.files[big["id"]]["data"] = real[::-1]
    with pytest.raises(rd.DriveError) as e:
        drive.get(big, to)
    assert e.value.kind == "changed" and to.read_bytes() == b"mine"
    assert [f.name for f in tmp_path.glob("a.bin*")] == ["a.bin"]


def test_get_leaves_a_file_that_comes_there_meanwhile_when_asked_to(google, drive, big, tmp_path):
    to = tmp_path / "b.bin"
    with pytest.raises(rd.DriveError) as e:
        drive.get(big, to, progress=lambda done, total: to.write_bytes(b"mine"), over=False)
    assert e.value.kind == "local" and "b.bin came there" in e.value.message
    assert to.read_bytes() == b"mine" and [f.name for f in tmp_path.glob("b.bin*")] == ["b.bin"]
    to.unlink()
    drive.get(big, to, over=False)
    assert sha(to.read_bytes()) == big["sha256"] and [f.name for f in tmp_path.glob("b.bin*")] == ["b.bin"]


def test_get_clears_what_an_ended_program_left_and_asks_for_space(google, drive, big, tmp_path, ended, monkeypatch):
    old, live = tmp_path / f"a.bin.{ended}-0123abcd.part", tmp_path / f"a.bin.{os.getpid()}-0123abcd.part"
    mine = tmp_path / "a.bin.old.part"
    for f in (old, live, mine):
        f.write_bytes(b"x")
    drive.get(big, tmp_path / "a.bin")
    assert not old.exists() and live.exists() and mine.exists()
    monkeypatch.setattr(rd.shutil, "disk_usage", lambda p: type("U", (), {"free": 5}))
    with pytest.raises(rd.DriveError, match="free space") as e:
        drive.get(big, tmp_path / "b.bin")
    assert e.value.kind == "local" and not list(tmp_path.glob("b.bin*"))


# ---------------------------------------------------------------- a new sign-in while a copy is shared


def sign_in(google, drive, user):
    """The user signs in again, as this account, without a press on Disconnect."""
    google.user = user
    with drive.sign_in() as sign:
        browse(google, sign)
        sign.wait(10)
    return sign


def test_the_same_account_again_leaves_a_download_alone(google, drive, kept, monkeypatch):
    with drive.lend(kept) as address:
        first = address()
        monkeypatch.setattr("test_drive_google.REFRESH", "1//NEWREFRESH")  # Google gives another refresh token
        assert sign_in(google, drive, "1001").note == ""
        assert fetch(google, first)[2] == DATA and address() == first
    assert not google.shared() and not lent_ids(google)


def test_another_account_deletes_every_copy_of_the_one_before_first(google, drive, kept):
    leave_copy(google, "crashed.zip", until=str(int(time.time()) + 900), pc="f" * 16)
    with drive.lend(kept) as address:
        address()
        assert len(google.shared()) == 2
        assert sign_in(google, drive, "2002").note == ""
        assert not google.shared() and not lent_ids(google)
        with pytest.raises(rd.DriveError) as e:
            address()
        assert e.value.kind == "signed_out" and "another account" in e.value.message
    assert drive._account() == "2002" and not drive.lending() and kept["id"] in google.files


def test_an_earlier_account_that_cannot_be_cleaned_is_not_given_up(google, drive, kept):
    with drive.lend(kept) as address:
        first = address()
        before = drive.path.read_bytes()
        google.fault("DELETE", "/drive/v3/files/", 99, 500)
        google.user = "2002"
        with drive.sign_in() as sign:
            browse(google, sign)
            with pytest.raises(rd.DriveError) as e:
                sign.wait(20)
        assert "Still connected as before" in e.value.message and "face.safetensors" in e.value.message
        assert drive.path.read_bytes() == before and address() == first
        google.faults.clear()
    assert not google.shared()


def test_an_earlier_account_google_ended_is_said_and_never_taken_for_clean(google, drive, kept):
    with drive.lend(kept) as address:
        address()
        copy = google.shared()
        google.over.add(json.loads(drive.path.read_text())["refresh_token"])
        google.access.clear()
        assert "may still be open" in sign_in(google, drive, "2002").note
        assert drive.status()["state"] == "ready"
    assert google.shared() == copy and [loan.copies for loan in rd._LOANS] == [set(copy)]
    assert not drive.lending()  # (it is not looked for every minute in the wrong account)
    drive.sweep_lent()
    assert [loan.copies for loan in rd._LOANS] == [set(copy)]
    google.over.clear()
    assert sign_in(google, drive, "1001").note == "" and not google.shared()  # back in its account: swept at once
    assert not rd._LOANS


def test_the_same_account_after_google_ended_it_cleans_up_without_a_note(google, drive, kept, monkeypatch):
    with drive.lend(kept) as address:
        address()
        google.over.add(json.loads(drive.path.read_text())["refresh_token"])
        google.access.clear()
    assert google.shared() and drive.status()["state"] == "again"
    monkeypatch.setattr("test_drive_google.REFRESH", "1//NEWREFRESH")
    assert sign_in(google, drive, "1001").note == "" and not google.shared() and not rd._LOANS


def test_no_lend_without_the_account_known(google, drive, kept):
    google.fault("GET", "/drive/v3/about", 99, 400)
    with drive.lend(kept) as address, pytest.raises(rd.DriveError):
        address()
    assert not google.shared() and not lent_ids(google)
