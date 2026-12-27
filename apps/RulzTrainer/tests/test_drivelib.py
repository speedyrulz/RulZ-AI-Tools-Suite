"""The library of files in Google Drive (rulztrainer/drivelib.py, docs/drive-to-rentals-contract.md, section 5): its
file, what it never writes over, programs that write at once, the LoRAs of the library and of Fleet runs. Drive is a
fake object here; nothing reaches Google."""
import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_drive as rd  # noqa: E402

from rulztrainer import drivelib as dl  # noqa: E402

FID = "drive-file-id-000"  # every id of these tests starts with "drive-file-id"


@pytest.fixture(autouse=True)
def library_of_the_test(tmp_path, monkeypatch):
    """No test here can reach the real library."""
    monkeypatch.setenv(dl.ENV, str(tmp_path / "home" / "drive_library.json"))


@pytest.fixture
def lib():
    return dl.Library()


def sha(n) -> str:
    return f"{n:016x}" + "c" * 48


def entry(n, name=None, fid=None, **more) -> dict:
    return {"id": fid or f"drive-file-id-{n}", "name": name or f"l{n}.safetensors", "parent": "folder-id-1",
            "size": 10 + n, "sha256": sha(n), **more}


def run(job, *entries, config=None, **more) -> dict:
    files = {f"{job}/{e['name']}": {"kinds": ["loras"], "at": 100, **e} for e in entries}
    return {"key": f"1-{job}", "job": job, "drive_files": files, **({"config": config} if config else {}), **more}


class Marked:
    def __init__(self, rows=(), error=None):
        self.rows, self.error = list(rows), error

    def marked(self, kind=None):
        if self.error:
            raise self.error
        return self.rows


def mark(n, kind="lora", **more) -> dict:
    return {**entry(n), "marks": {"rulz": kind, "uid": dl.uid_of(sha(n))}, **more}


# ---------------------------------------------------------------- values


def test_uid_and_the_setting_value():
    assert dl.uid_of(sha(5)) == "0000000000000005" and dl.uid_of(sha(5).upper()) == "0000000000000005"
    for bad in ("", "abc", None, "g" * 64):
        with pytest.raises(dl.LibraryError):
            dl.uid_of(bad)
    value = dl.lora_value("0000000000000005", "my lora.safetensors")
    assert value == "drive-lora:0000000000000005/my lora.safetensors"
    assert dl.parse_lora(f"  {value} ") == ("0000000000000005", "my lora.safetensors")
    for other in (None, 3, "", "models/a.safetensors", "drive-lora:", "drive-lora:5/a", "drive-lora:0000000000000005/",
                  "drive-lora:0000000000000005/a/b", "drive-lora:0000000000000005/..",
                  "drive-lora:0000000000000005/a\\b", "drive-lora:0000000000000005/a\nb"):
        assert dl.parse_lora(other) is None, other
    for uid, name in (("5", "a"), ("0000000000000005", "a/b"), ("0000000000000005", "")):
        with pytest.raises(dl.LibraryError):
            dl.lora_value(uid, name)


# ---------------------------------------------------------------- the file


def test_items_are_added_changed_and_dropped(lib):
    assert lib.items() == {} and lib.problem() == "" and not lib.path.parent.exists()  # reading makes nothing
    uid = lib.add("lora", entry(1), "uploading", note="x")
    assert uid == dl.uid_of(sha(1)) and lib.entry(uid) is None  # not whole in Drive yet
    assert lib.get(uid)["state"] == "uploading" and lib.get(uid)["note"] == "x" and lib.get(uid)["at"] > 0
    lib.update(uid, state="ready", at=50)
    assert lib.entry(uid) == entry(1)
    other = lib.add("dataset", entry(2, "set.zip"), "ready", at=90)
    assert list(lib.items()) == [other, uid] and list(lib.items("lora")) == [uid]  # newest first
    data = json.loads(lib.path.read_text(encoding="utf-8"))
    assert data["version"] == 1 and data["items"][uid]["id"] == "drive-file-id-1" and "uid" not in data["items"][uid]
    lib.drop(uid)
    lib.drop(uid)
    assert lib.get(uid) is None and dl.Library().get(other)["kind"] == "dataset"
    assert [p.name for p in lib.path.parent.iterdir() if p.suffix == ".tmp"] == []


def test_what_cannot_be_recorded_is_refused_and_says_no_id(lib):
    uid = lib.add("lora", entry(1), "ready")
    bad = [lambda: lib.add("song", entry(2), "ready"), lambda: lib.add("lora", entry(2), "done"),
           lambda: lib.add("lora", {**entry(2), "id": "x"}, "ready"),
           lambda: lib.add("lora", {**entry(2), "size": "3"}, "ready"),
           lambda: lib.add("lora", entry(2), "ready", password="p"),
           lambda: lib.update(uid, zip_password="p"),
           lambda: lib.update(uid, sha256=sha(9)),  # its uid would no longer be its file's
           lambda: lib.update("ffffffffffffffff", state="ready"),
           lambda: lib.add("lora", entry(2), "ready", thing=object()),
           lambda: lib.add("dataset", entry(1), "ready"),  # the same file as another kind
           lambda: lib.add("lora", {**entry(1), "sha256": sha(1)[:-1] + "d"}, "ready"),  # the same short id
           lambda: lib.add("lora", entry(1, fid="drive-file-id-new"), "uploading")]  # it is there already
    before = lib.path.read_bytes()
    for call in bad:
        with pytest.raises(dl.LibraryError) as e:
            call()
        assert "drive-file-id" not in str(e.value) and "folder-id" not in str(e.value)
    assert lib.path.read_bytes() == before


def test_another_copy_replaces_an_upload_and_a_checked_one(lib):
    uid = lib.add("lora", entry(1), "uploading", job="j")
    lib.add("lora", entry(1, fid="drive-file-id-second"), "uploading")  # begun again after a restart
    lib.add("lora", entry(1, fid="drive-file-id-third"), "ready")
    assert lib.entry(uid)["id"] == "drive-file-id-third" and lib.get(uid)["job"] == "j"


@pytest.mark.parametrize("text", ["", "{", "[]", "{}", '{"version": 1, "items": []}', '{"version": 0, "items": {}}',
                                  b"\xff\xfe\x00".decode("latin-1")])
def test_a_damaged_library_is_never_written_over(lib, text):
    lib.path.parent.mkdir(parents=True)
    lib.path.write_text(text, encoding="latin-1")
    before = lib.path.read_bytes()
    assert "damaged" in lib.problem() and lib.items() == {} and lib.loras([]) == []
    for call in (lambda: lib.add("lora", entry(1), "ready"), lambda: lib.drop("0" * 16),
                 lambda: lib.update("0" * 16, at=1), lambda: lib.keep_run(run("j", entry(1)))):
        with pytest.raises(dl.LibraryError, match="damaged"):
            call()
    assert lib.path.read_bytes() == before


def test_a_newer_or_a_held_library_is_left_alone_also_by_rebuild(lib, monkeypatch):
    lib.path.parent.mkdir(parents=True)
    lib.path.write_text('{"version": 2, "items": {}}', encoding="utf-8")
    assert "newer" in lib.problem()
    with pytest.raises(dl.LibraryError, match="newer"):
        lib.rebuild(Marked([mark(1)]))
    assert lib.path.read_text(encoding="utf-8") == '{"version": 2, "items": {}}'

    def held(path):
        raise PermissionError("held")
    monkeypatch.setattr(dl, "read_object", held)
    assert "cannot be opened" in lib.problem()
    for call in (lambda: lib.add("lora", entry(1), "ready"), lambda: lib.rebuild(Marked([mark(1)]))):
        with pytest.raises(dl.LibraryError, match="cannot be opened"):
            call()
    assert [p.name for p in lib.path.parent.iterdir() if "damaged" in p.name] == []


def test_items_of_another_shape_are_hidden_and_kept(lib):
    uid = lib.add("lora", entry(1), "ready")
    data = json.loads(lib.path.read_text(encoding="utf-8"))
    data["items"]["strange"] = {"kind": "tape", "reel": 2}
    data["items"][dl.uid_of(sha(2))] = {**data["items"][uid]}  # under a uid that is not its file's
    lib.path.write_text(json.dumps(data), encoding="utf-8")
    assert list(lib.items()) == [uid] and lib.problem() == ""
    lib.add("lora", entry(3), "ready")
    assert json.loads(lib.path.read_text(encoding="utf-8"))["items"]["strange"] == {"kind": "tape", "reel": 2}


def test_a_save_that_fails_leaves_the_old_file_whole(lib, monkeypatch):
    lib.add("lora", entry(1), "ready")
    before = lib.path.read_bytes()

    def fail(src, dst):
        raise OSError("disk full")
    monkeypatch.setattr(dl, "replace_file", fail)
    with pytest.raises(dl.LibraryError, match="cannot be written"):
        lib.add("lora", entry(2), "ready")
    assert lib.path.read_bytes() == before and not list(lib.path.parent.glob("*.tmp"))


def test_a_lock_that_cannot_be_taken_writes_nothing(tmp_path):
    (tmp_path / "file").write_text("x")
    with pytest.raises(dl.LibraryError, match="cannot be written"):
        dl.Library(tmp_path / "file" / "drive_library.json").add("lora", entry(1), "ready")


def test_programs_and_threads_that_write_at_once_lose_nothing(lib):
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from rulztrainer import drivelib as d\n"
            "lib = d.Library(sys.argv[2])\n"
            "for n in range(int(sys.argv[3]), int(sys.argv[3]) + 15):\n"
            "    lib.add('lora', {'id': f'drive-file-id-{n}', 'name': 'a.safetensors', 'parent': 'p', 'size': 1,\n"
            "                     'sha256': f'{n:016x}' + 'c' * 48}, 'ready')\n")
    others = [subprocess.Popen([sys.executable, "-c", code, str(REPO), str(lib.path), str(start)])
              for start in (100, 200)]

    def add(start):
        own = dl.Library()  # (a lock of its own, as another part of a program has)
        for n in range(start, start + 15):
            own.add("lora", entry(n), "ready")
    threads = [threading.Thread(target=add, args=(start,)) for start in (300, 400)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert [p.wait(120) for p in others] == [0, 0]
    assert len(lib.items()) == 60


# ---------------------------------------------------------------- rebuild


def test_rebuild_keeps_the_damaged_file_and_takes_the_marked_files(lib):
    lib.path.parent.mkdir(parents=True)
    lib.path.write_text("{ broken", encoding="utf-8")
    rows = [mark(1), mark(2, "dataset"), mark(3, "cache"),
            {**entry(4), "marks": {"rulz": "lent", "uid": dl.uid_of(sha(4))}},  # a throwaway copy
            {**entry(5), "marks": {"rulz": "lora", "uid": dl.uid_of(sha(6))}},  # other bytes than were marked
            {**entry(7)}, {**mark(8), "sha256": None}]
    assert lib.rebuild(Marked(rows)) == 3 and lib.problem() == ""
    assert sorted(i["kind"] for i in lib.items().values()) == ["cache", "dataset", "lora"]
    kept = list(lib.path.parent.glob("drive_library.damaged-*.json"))
    assert len(kept) == 1 and kept[0].read_text(encoding="utf-8") == "{ broken"
    lib.path.write_text("broken again", encoding="utf-8")
    assert lib.rebuild(Marked()) == 0 and lib.items() == {} and lib.problem() == ""
    assert len(list(lib.path.parent.glob("drive_library.damaged-*.json"))) == 2  # the first copy was not written over


def test_rebuild_adds_to_a_library_that_is_whole_and_settles_an_upload(lib):
    one = lib.add("lora", entry(1), "ready", job="j")
    two = lib.add("lora", entry(2), "uploading", job="k")
    three = lib.add("lora", entry(3), "uploading")
    assert lib.rebuild(Marked([mark(1, id="drive-file-id-else"), mark(2), mark(3, id="drive-file-id-else")])) == 1
    assert lib.entry(one)["id"] == "drive-file-id-1" and lib.get(one)["job"] == "j"
    assert lib.entry(two) == entry(2) and lib.get(two)["job"] == "k" and lib.get(three)["state"] == "uploading"
    assert not list(lib.path.parent.glob("*.damaged-*"))


def test_rebuild_that_cannot_ask_google_or_cannot_write_changes_nothing(lib, monkeypatch):
    lib.path.parent.mkdir(parents=True)
    lib.path.write_text("{ broken", encoding="utf-8")
    with pytest.raises(rd.DriveError):
        lib.rebuild(Marked(error=rd.DriveError("offline", "Google could not be reached.")))
    assert lib.path.read_text(encoding="utf-8") == "{ broken" and not list(lib.path.parent.glob("*.damaged-*"))

    def fail(src, dst):
        raise OSError("disk full")
    monkeypatch.setattr(dl, "replace_file", fail)
    with pytest.raises(dl.LibraryError):
        lib.rebuild(Marked([mark(1)]))
    assert lib.path.read_text(encoding="utf-8") == "{ broken" and "damaged" in lib.problem()


# ---------------------------------------------------------------- LoRAs


def test_loras_of_the_library_and_of_runs_in_one_list(lib):
    lib.add("lora", entry(1, "mine_low_noise.safetensors"), "ready", at=500)
    lib.add("lora", entry(2), "uploading", at=900)
    lib.add("dataset", entry(3, "set.zip"), "ready", at=900)
    runs = [run("old", entry(1, "mine_low_noise.safetensors", fid="drive-file-id-run"), entry(4, at=100)),
            run("new", entry(4, at=300), entry(5, "best_high_noise.safetensors", kinds=["best"], at=700)),
            run("up", entry(2, at=200))]
    rows = lib.loras(runs)
    assert [(r["uid"], r["from"], r["at"], r["pair"]) for r in rows] == [
        (dl.uid_of(sha(5)), "new", 700, True), (dl.uid_of(sha(1)), "library", 500, True),
        (dl.uid_of(sha(4)), "new", 300, False), (dl.uid_of(sha(2)), "up", 200, False)]
    assert set(rows[0]) == {"uid", "name", "size", "at", "from", "pair"}
    assert "drive-file-id" not in json.dumps(rows) and "folder-id" not in json.dumps(rows)
    assert lib.lora_entry(dl.uid_of(sha(1)), runs)["id"] == "drive-file-id-1"  # the library's own
    assert lib.lora_entry(dl.uid_of(sha(4)), runs) == entry(4)  # a run's: the newest
    assert lib.lora_entry(dl.uid_of(sha(2)), runs)["id"] == "drive-file-id-2"  # the run's, not the unfinished upload
    assert lib.lora_entry(dl.uid_of(sha(3)), runs) is None and lib.lora_entry("f" * 16, runs) is None
    assert lib.entry(dl.uid_of(sha(4))) is None


def test_records_of_any_shape_do_not_stop_the_list(lib):
    good = entry(1)
    bad = [None, 3, {}, {"drive_files": None}, {"drive_files": []},
           {"drive_files": {"a": None, "b": 3, "c": {**good, "kinds": "loras"}, "d": {**good, "kinds": ["samples"]},
                            "e": {**good, "kinds": ["loras"], "id": 7}, "f": {**good, "kinds": ["loras"], "size": -1},
                            "g": {**good, "kinds": [["loras"]]},
                            "h": {**entry(2, "evil.sh"), "kinds": ["loras"]}}}]
    assert lib.loras(bad) == [] and lib.loras(None) == []
    odd = run("j", entry(1, at=None), entry(3, at="yesterday"))
    odd["job"] = None
    assert [(r["at"], r["from"]) for r in lib.loras([odd])] == [(0, ""), (0, "")]


def test_keep_run_keeps_the_loras_and_the_settings_once(lib):
    record = run("j", entry(1), entry(2, "best.safetensors", kinds=["best"]), {**entry(1), "name": "copy.safetensors"},
                 config={"rank": 16, "api_password": "x", "clip": float("inf")})
    record["drive_files"]["j/sample.png"] = {**entry(9, "s.png"), "kinds": ["samples"]}
    assert lib.keep_run(record) == 3 and lib.keep_run(record) == 3
    items = lib.items()
    assert set(items) == {dl.uid_of(sha(1)), dl.uid_of(sha(2))}
    one = items[dl.uid_of(sha(1))]
    assert (one["kind"], one["state"], one["job"], one["at"]) == ("lora", "ready", "j", 100)
    assert one["config"] == {"rank": 16, "clip": float("inf")}
    assert lib.entry(dl.uid_of(sha(2)))["id"] == "drive-file-id-2"
    assert [r["from"] for r in lib.loras([])] == ["library", "library"]


def test_keep_run_leaves_the_librarys_own_file_and_tells_it_of_the_run(lib):
    uid = lib.add("lora", entry(1, fid="drive-file-id-mine"), "ready", at=9)
    two = lib.add("lora", entry(2, fid="drive-file-id-half"), "uploading")
    other = lib.add("lora", {**entry(3), "sha256": sha(3)[:-1] + "d"}, "ready")
    lib.keep_run(run("j", entry(1), entry(2), entry(3), config={"rank": 8}))
    assert lib.entry(uid)["id"] == "drive-file-id-mine" and lib.get(uid)["config"] == {"rank": 8}
    assert lib.entry(two)["id"] == "drive-file-id-2"  # the run's file is whole, the upload was not
    assert lib.entry(other)["sha256"] == sha(3)[:-1] + "d"  # another file of the same short id stays


def test_keep_run_leaves_out_settings_that_are_too_big_and_touches_nothing_without_loras(lib):
    for record in (None, {}, {"job": "j"}, {"drive_files": {"j/s.png": {**entry(1), "kinds": ["samples"]}}}):
        assert lib.keep_run(record) == 0
    assert not lib.path.parent.exists()
    lib.keep_run(run("j", entry(1), config={"x": "y" * (dl.CONFIG_MAX + 1)}))
    assert "config" not in lib.get(dl.uid_of(sha(1)))


# ---------------------------------------------------------------- before a file is offered


class Confirm:
    def __init__(self, seen):
        self.seen, self.asked = seen, []

    def confirm(self, ids, folder=None):
        self.asked.append((sorted(ids), folder))
        return {i: self.seen.get(i) for i in ids}


def seen(e, **more) -> dict:
    return {**e, "trashed": False, "folder": False, **more}


def test_check_asks_google_and_says_why_a_file_cannot_be_picked(lib):
    for n in (1, 2, 3):
        lib.add("lora", entry(n), "ready")
    lib.add("lora", entry(4), "uploading")
    drive = Confirm({"drive-file-id-1": seen(entry(1)), "drive-file-id-2": seen(entry(2), trashed=True)})
    said = lib.check(lib.items(), drive)
    assert said == {dl.uid_of(sha(1)): "", dl.uid_of(sha(2)): "it is in the trash of Google Drive",
                    dl.uid_of(sha(3)): "Google Drive no longer has it",
                    dl.uid_of(sha(4)): "it is still being uploaded"}
    assert drive.asked == [(["drive-file-id-1", "drive-file-id-2", "drive-file-id-3"], "folder-id-1")]
