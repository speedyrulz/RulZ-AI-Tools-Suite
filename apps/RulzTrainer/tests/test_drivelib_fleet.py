"""The Fleet and the Drive library (scripts/vast/rulz_fleet.py, docs/drive-to-rentals-contract.md, sections 2 and 5):
a run's LoRAs in Google Drive are in the library before its record goes, and the loop sweeps lent copies without
waiting for Google. The records are made here and Drive is a fake; nothing reaches Google or an instance."""
import json
import sys
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_drive as rd  # noqa: E402
import rulz_fleet as rf  # noqa: E402
from rulz_fleet import Refused  # noqa: E402

from rulztrainer import drivelib as dl  # noqa: E402

LORA = "job1/job1.safetensors"


@pytest.fixture(autouse=True)
def files_of_the_test(tmp_path, monkeypatch):
    """No test here can reach the real library or sign-in."""
    monkeypatch.setenv(dl.ENV, str(tmp_path / "home" / "drive_library.json"))
    monkeypatch.setattr(rd, "CONFIG", tmp_path / "home" / "google_drive.json")


def sha(n) -> str:
    return f"{n:016x}" + "c" * 48


def entry(n, name="job1.safetensors", kinds=("loras",)) -> dict:
    return {"id": f"drive-file-id-{n}", "name": name, "parent": "folder-id-1", "size": 10, "sha256": sha(n),
            "kinds": list(kinds), "at": 100}


def record(fleet, drive_files=None, **more) -> dict:
    rec = {"key": "1-job1", "job": "job1", "instance": 1, "state": "done", "config": {"rank": 16},
           **({"drive_files": drive_files} if drive_files else {}), **more}
    fleet.save_run(rec)
    return rec


def downloaded(fleet, rec) -> Path:
    folder = fleet.pulls / "1" / "job1"
    folder.mkdir(parents=True)
    (folder / "status.json").write_text("{}")
    fleet.update_run(rec["key"], lambda r: r.update(folder=str(folder)))
    return folder


@pytest.fixture
def fleet(tmp_path):
    return rf.Fleet(home=tmp_path / "fleet")


@pytest.fixture
def binned(monkeypatch):
    moved = []

    def move(path):
        moved.append(Path(path))
        for f in Path(path).iterdir():
            f.unlink()
        Path(path).rmdir()
        return True
    monkeypatch.setattr(rf, "move_to_recycle_bin", move)
    return moved


def damaged(fleet) -> Path:
    path = fleet.library.path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{ broken", encoding="utf-8")
    return path


def kept(fleet) -> list:
    return [(r["from"], r["uid"]) for r in fleet.library.loras(fleet.runs())]


@pytest.mark.parametrize("remove", ["forget_run", "delete_run"])
def test_a_removed_run_leaves_its_loras_in_the_list(fleet, binned, remove):
    rec = record(fleet, {LORA: entry(1), "job1/s.png": entry(2, "s.png", ["samples"])})
    downloaded(fleet, rec)
    assert kept(fleet) == [("job1", dl.uid_of(sha(1)))]
    getattr(fleet, remove)(rec["key"])
    assert fleet.load_run(rec["key"]) is None and kept(fleet) == [("library", dl.uid_of(sha(1)))]
    item = fleet.library.get(dl.uid_of(sha(1)))
    assert item["id"] == "drive-file-id-1" and item["config"] == {"rank": 16} and item["job"] == "job1"
    assert len(binned) == (remove == "delete_run")


@pytest.mark.parametrize("remove", ["forget_run", "delete_run"])
@pytest.mark.parametrize("how", ["damaged", "unwritable"])
def test_a_library_that_cannot_be_written_refuses_the_removal(fleet, binned, monkeypatch, remove, how):
    rec = record(fleet, {LORA: entry(1)})
    folder = downloaded(fleet, rec)
    if how == "damaged":
        path = damaged(fleet)
    else:
        def fail(src, dst):
            raise OSError("disk full")
        monkeypatch.setattr(dl, "replace_file", fail)
    with pytest.raises(Refused, match="damaged" if how == "damaged" else "cannot be written") as e:
        getattr(fleet, remove)(rec["key"])
    assert str(e.value).startswith("job1: ") and "stays listed" in str(e.value) and "drive-file" not in str(e.value)
    assert fleet.load_run(rec["key"])["drive_files"][LORA]["id"] == "drive-file-id-1"
    assert folder.is_dir() and binned == []
    if how == "damaged":
        assert path.read_text(encoding="utf-8") == "{ broken"


@pytest.mark.parametrize("remove", ["forget_run", "delete_run"])
def test_a_run_without_loras_in_drive_needs_no_library(fleet, binned, remove):
    rec = record(fleet, {"job1/s.png": entry(2, "s.png", ["samples"])})
    path = damaged(fleet)
    getattr(fleet, remove)(rec["key"])
    assert fleet.load_run(rec["key"]) is None and path.read_text(encoding="utf-8") == "{ broken"


@pytest.mark.parametrize("remove", ["forget_run", "delete_run"])
def test_an_upload_of_another_program_holds_the_record(fleet, binned, remove):
    rec = record(fleet, {LORA: entry(1)})
    folder = downloaded(fleet, rec)
    lock = rf.try_lock(fleet._drive_lock(rec["key"]))  # as drive_push holds it
    try:
        with pytest.raises(Refused, match="Google Drive"):
            getattr(fleet, remove)(rec["key"])
    finally:
        lock.close()
    assert fleet.load_run(rec["key"]) and folder.is_dir() and fleet.library.items() == {}
    getattr(fleet, remove)(rec["key"])  # the lock is let go again, also after a refusal
    assert len(fleet.library.items()) == 1


def test_a_file_confirmed_while_the_run_was_looked_at_is_kept_too(fleet, monkeypatch):
    rec = record(fleet, {LORA: entry(1)})

    def downloading(key, to=None):
        fleet.update_run(key, lambda r: r["drive_files"].update({"job1/b.safetensors": entry(3, "b.safetensors")}))
        return False
    monkeypatch.setattr(fleet, "downloading", downloading)
    fleet.forget_run(rec["key"])
    assert set(fleet.library.items()) == {dl.uid_of(sha(1)), dl.uid_of(sha(3))}


def test_a_removal_that_broke_off_can_be_made_again(fleet, binned, monkeypatch):
    rec = record(fleet, {LORA: entry(1)})
    real = Path.unlink

    def crash(self, *args, **kwargs):
        if self == fleet.run_path(rec["key"]):
            raise KeyboardInterrupt
        real(self, *args, **kwargs)
    monkeypatch.setattr(Path, "unlink", crash)
    with pytest.raises(KeyboardInterrupt):
        fleet.forget_run(rec["key"])
    monkeypatch.setattr(Path, "unlink", real)
    assert fleet.load_run(rec["key"]) and kept(fleet) == [("library", dl.uid_of(sha(1)))]  # one row, not two
    fleet.forget_run(rec["key"])
    assert fleet.load_run(rec["key"]) is None and len(fleet.library.items()) == 1


def test_a_fleet_with_a_home_of_its_own_keeps_its_library_there(tmp_path, monkeypatch):
    monkeypatch.delenv(dl.ENV)
    assert rf.Fleet(home=tmp_path / "f").library.path == tmp_path / "f" / "drive_library.json"
    assert rf.Fleet().library.path == Path.home() / ".rulztrainer" / "drive_library.json"  # (made, not opened)


# ---------------------------------------------------------------- the sweep of lent copies


class Lending:
    """Drive as far as the sweep uses it."""

    def __init__(self):
        self.state, self.open, self.error, self.sweeps = "ready", False, None, 0
        self.started, self.release = threading.Event(), threading.Event()
        self.release.set()

    def status(self):
        return {"state": self.state}

    def lending(self):
        return self.open

    def sweep_lent(self):
        self.sweeps += 1
        self.started.set()
        assert self.release.wait(30)
        if self.error:
            raise self.error
        return 0


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


def lending(tmp_path):
    drive, clock = Lending(), Clock()
    return rf.Fleet(home=tmp_path / "fleet", drive=drive, now=clock), drive, clock


def look(fleet, clock, seconds=0.0):
    clock.t += seconds
    fleet.sweep_lent_when_due()
    fleet.drain("lent")


def test_the_loop_does_not_wait_for_the_sweep(tmp_path):
    fleet, drive, clock = lending(tmp_path)
    drive.release.clear()
    done = threading.Event()
    loop = threading.Thread(target=lambda: (fleet.step(), done.set()), daemon=True)
    loop.start()
    try:
        assert drive.started.wait(10) and done.wait(10)  # step() is back while the sweep still asks Google
        clock.t += 3600
        fleet.sweep_lent_when_due()  # and hands it no second one meanwhile
    finally:
        drive.release.set()
        fleet.drain("lent")
        fleet.release()
    assert drive.sweeps == 1


def test_a_loop_that_is_not_the_looker_sweeps_too(tmp_path):
    fleet, drive, _ = lending(tmp_path)
    other = rf.try_lock(fleet.home / "tick.lock")
    try:
        assert fleet.step() is False
        fleet.drain("lent")
    finally:
        other.close()
    assert drive.sweeps == 1


def test_every_minute_while_this_program_lends_and_every_ten_else(tmp_path):
    fleet, drive, clock = lending(tmp_path)
    look(fleet, clock)
    look(fleet, clock, 599)
    assert drive.sweeps == 1
    look(fleet, clock, 1)
    assert drive.sweeps == 2
    drive.open = True  # a lend that began since: no wait for the ten minutes
    look(fleet, clock, 59)
    assert drive.sweeps == 2
    look(fleet, clock, 1)
    look(fleet, clock, 60)
    assert drive.sweeps == 4
    drive.open = False
    look(fleet, clock, 60)
    assert drive.sweeps == 4


def test_nothing_is_swept_while_drive_is_not_connected(tmp_path):
    fleet, drive, clock = lending(tmp_path)
    for state in ("off", "again", "waiting"):
        drive.state = state
        look(fleet, clock, 600)
    assert drive.sweeps == 0
    drive.state = "ready"
    look(fleet, clock, 600)
    assert drive.sweeps == 1


def test_a_sweep_that_fails_is_tried_again_and_logs_no_text(tmp_path, caplog):
    fleet, drive, clock = lending(tmp_path)
    drive.error = rd.DriveError("offline", "secret drive-file-id-1")
    look(fleet, clock)
    drive.error = None
    look(fleet, clock, 600)
    assert drive.sweeps == 2
    assert "DriveError" in caplog.text and "drive-file-id" not in caplog.text


@pytest.mark.parametrize("broken", ["missing", "raises"])
def test_a_drive_that_cannot_say_whether_it_lends_stops_no_look(tmp_path, monkeypatch, broken):
    fleet, drive, clock = lending(tmp_path)
    looked = []
    monkeypatch.setattr(fleet, "tick", lambda: looked.append(1))
    monkeypatch.setattr(fleet, "active", lambda st=None: True)
    if broken == "missing":
        monkeypatch.delattr(Lending, "lending")
    else:
        monkeypatch.setattr(Lending, "lending", lambda self: 1 / 0)
    try:
        assert fleet.step() is True and looked == [1]
        fleet.drain("lent")
        look(fleet, clock, 599)
        look(fleet, clock, 1)  # every ten minutes then
    finally:
        fleet.release()
    assert drive.sweeps == 2


def test_a_sweep_that_cannot_be_handed_over_stops_no_look(tmp_path, monkeypatch):
    fleet, _, _ = lending(tmp_path)

    def no_thread(*a):
        raise RuntimeError("can't start new thread")
    monkeypatch.setattr(fleet, "submit", no_thread)
    fleet.sweep_lent_when_due()


def test_only_the_users_own_fleet_opens_the_sign_in_by_itself(tmp_path, monkeypatch):
    made, handed = [], []
    monkeypatch.setattr(rd, "Drive", lambda *a, **k: made.append(1) or Lending())

    def fleet_at(**kw):
        fleet = rf.Fleet(**kw)
        monkeypatch.setattr(fleet, "submit", lambda *a: handed.append(a[1:3]))
        return fleet

    own = fleet_at()
    own.home = Path.home() / ".rulz_vast" / "fleet"  # (nothing is read or written there: submit is a fake)
    own.sweep_lent_when_due()
    assert not made and not handed  # Drive was never set up here
    rd.CONFIG.parent.mkdir(parents=True)
    rd.CONFIG.write_text(json.dumps({"client_id": "x"}))
    # a home of its own, and the Fleet of a command whose RULZ_VAST_HOME is elsewhere (as conftest sets it)
    for other in (fleet_at(home=tmp_path / "fleet"), fleet_at()):
        other.sweep_lent_when_due()
    assert not made and not handed
    own.sweep_lent_when_due()
    assert handed == [("lent", ("sweep_lent",))]
