"""Caption on vast.ai audit 2026-12: regression tests (fakes only: no network, no ssh, no key from this PC)."""
import builtins
import json
import shutil
import subprocess
import sys
import threading
import time

import pytest
from PySide6.QtGui import QColor, QImage

from captioner import vast, vast_reaper
from captioner.config import DEFAULT_SETTINGS
from captioner.vast_engine import VastEngine

M9 = vast.model_by_key("9b-q8")
REAPERS = []


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Nothing here may reach vast.ai, Hugging Face or ssh, or read a real key."""
    def refuse(*a, **k):
        raise AssertionError("network use in a test")
    monkeypatch.setattr(vast.requests, "request", refuse)
    monkeypatch.setattr(vast, "_key_files", lambda: [])
    monkeypatch.delenv("VAST_API_KEY", raising=False)
    shutil.rmtree(vast.run_dir("x").parent, ignore_errors=True)
    vast.runs_file().unlink(missing_ok=True)
    yield
    for reaper in REAPERS:
        reaper.end()
    REAPERS.clear()
    shutil.rmtree(vast.run_dir("x").parent, ignore_errors=True)
    vast.runs_file().unlink(missing_ok=True)


# --------------------------------------------------------------------------- fakes
class FakeApi:
    def __init__(self):
        self.created, self.destroyed, self.stopped, self.started = [], [], [], []
        self.status = "running"
        self.gone = False
        self.found = []
        self.on_find = None

    def create(self, offer_id, payload, label):
        self.created.append((offer_id, payload, label))
        return 4242

    def instance(self, ident):
        if self.gone:
            return None
        return {"actual_status": self.status, "ssh_host": "ssh1.vast.ai", "ssh_port": 2222}

    def destroy(self, ident):
        self.destroyed.append(ident)
        return True

    def stop(self, ident):
        self.stopped.append(ident)
        return True

    def start(self, ident):
        self.started.append(ident)
        self.status = "running"
        return True

    def find_by_label(self, label):
        if self.on_find:
            self.on_find()
        return list(self.found)


class FakeRemote:
    """The instance: the watchdog runs; the poll command gets results.jsonl from the asked offset."""

    def __init__(self, results=b"", status="done", on_put=None):
        self.results, self.status, self.on_put = results, status, on_put
        self.commands, self.cancels = [], []

    def ssh(self, command, timeout=60, cancel=None):
        self.commands.append(command)
        self.cancels.append(cancel)
        if "@R" in command:
            import re
            m = re.search(r"tail -c \+(\d+)", command)
            body = self.results[int(m.group(1)) - 1:] if m else b""
            head = (f"@S {self.status if m else 'waiting'}\n@W 1\n@M \n@P {{}}\n@L {len(self.results)}\n@R\n"
                    ).encode()
            return 0, head + body, b""
        return 0, b"", b""

    def put(self, local, remote_path, timeout=0, cancel=None):
        self.cancels.append(cancel)
        if self.on_put:
            return self.on_put(remote_path, cancel)
        return 0, b"", b""


class ThreadReaper:
    """The real vast_reaper.watch in a thread, with a far deadline and a stop for the test's end."""

    class _Stopped(Exception):
        pass

    def __init__(self, iid, key, marker, deadline, log_path):
        self.marker, self.stop = marker, threading.Event()
        REAPERS.append(self)
        self.thread = threading.Thread(target=self._run, args=(iid,), daemon=True)
        self.thread.start()

    def _sleep(self, s):
        if self.stop.wait(s):
            raise self._Stopped()

    def _run(self, iid):
        try:
            vast_reaper.watch(iid, FakeApi(), 0, self.marker, time.time() + 3600, poll=0.02, sleep=self._sleep,
                              alive=lambda p: True, log=lambda m: None)
        except self._Stopped:
            pass

    def poll(self):
        return None if self.thread.is_alive() else 0

    def end(self):
        self.stop.set()
        self.thread.join(5)
        assert not self.thread.is_alive()


def _image(path):
    img = QImage(16, 16, QImage.Format_RGB32)
    img.fill(QColor("green"))
    assert img.save(str(path))
    return str(path)


def make_engine(api, remote, clock=None):
    clock = clock if clock is not None else [1000.0]

    def sleep(s):
        clock[0] += s
    e = VastEngine(api_factory=lambda key: api, remote_factory=lambda h, p, k: remote, sleep=sleep,
                   clock=lambda: clock[0], reaper_starter=ThreadReaper)
    e.ACK_TIMEOUT_S = 0.2
    return e


def job_for(paths, after="destroy", run_id="v1"):
    return {"run_id": run_id, "key": "k", "offer": {"id": 9, "gpu": "RTX 4090", "n": 1, "dph": 0.4}, "model": M9,
            "slots": 4, "ctx": 4096, "after": after, "cap_hours": 6, "paths": paths, "system": "sys", "user": "u",
            "s": dict(DEFAULT_SETTINGS), "hf_token": ""}


def line(ident):
    return json.dumps({"id": ident, "content": f"cap {ident}", "finish_reason": "stop", "error": None}).encode() + b"\n"


def a_run(paths, run_id="v1", started=True):
    return {"run_id": run_id, "label": "rulz-cap-" + run_id, "instance_id": 77, "state": "stopped",
            "after": "destroy", "created": 1, "deadline": 2,
            "ids": {f"{n:06d}": {"path": p, "hash": None} for n, p in enumerate(paths)},
            "manifest": [f"{n:06d}" for n in range(len(paths))],
            "settings": {"prefix": "", "suffix": "", "single_line": True}, "started": started, "uploaded": started}


def run_of(run_id):
    return next(r for r in vast.load_runs() if r["run_id"] == run_id)


def locked_results(monkeypatch, when=lambda: True):
    """Reading results.jsonl fails (a virus scanner or a backup tool holds it) while `when()` is true."""
    real = builtins.open

    def flaky(path, mode="r", *a, **k):
        if str(path).endswith("results.jsonl") and "r" in mode and "+" not in mode and when():
            raise PermissionError(13, "the file is in use")
        return real(path, mode, *a, **k)
    monkeypatch.setattr(builtins, "open", flaky)


# --------------------------------------------------------------------------- B6
READER = """
import sys, time
marker = sys.argv[1]
end = time.time() + 60
print("ready", flush=True)
while time.time() < end:
    try:
        with open(marker, encoding="utf-8") as f:
            f.read()
    except OSError:
        pass
    time.sleep(0.001)
"""


def test_b6_marker_writes_survive_another_process_reading_it(tmp_path):
    marker = tmp_path / "reaper.marker"
    assert vast_reaper.write(marker, "active")
    p = subprocess.Popen([sys.executable, "-c", READER, str(marker)], stdout=subprocess.PIPE)
    try:
        assert p.stdout.readline().strip() == b"ready"
        time.sleep(0.2)
        t0 = time.monotonic()
        fails = sum(not vast_reaper.write(marker, "watching" if n % 2 else "armed") for n in range(300))
        took = time.monotonic() - t0
    finally:
        p.kill()
        p.wait()
    assert fails == 0
    assert took < 15
    assert not list(tmp_path.glob("*.tmp"))  # no temp file left behind


def test_b6_a_lasting_lock_still_fails_and_cleans_up(tmp_path, monkeypatch):
    marker = tmp_path / "reaper.marker"
    calls = []

    def locked(src, dst):
        calls.append(1)
        raise PermissionError(13, "in use")
    monkeypatch.setattr(vast_reaper.os, "replace", locked)
    monkeypatch.setattr(vast_reaper, "REPLACE_RETRY_S", 0.3, raising=False)
    t0 = time.monotonic()
    assert vast_reaper.write(marker, "armed") is False
    assert len(calls) > 1 and time.monotonic() - t0 < 2
    assert not list(tmp_path.glob("*.tmp"))


# --------------------------------------------------------------------------- B1
def test_b1_a_search_that_ends_after_a_change_fills_nothing(boxes):
    from PySide6.QtWidgets import QApplication
    from captioner.vast_dialog import VastDialog
    release = threading.Event()
    offer = {"id": 3, "gpu_name": "RTX 4090", "num_gpus": 1, "gpu_ram": 24564, "dph_total": 0.3,
             "inet_down_cost": 0.005, "inet_up_cost": 0.005, "inet_down": 900, "disk_space": 200,
             "cuda_max_good": 12.8, "reliability2": 0.99, "verified": True, "rentable": True, "rented": False,
             "geolocation": "Oslo, NO"}

    class Api:
        def offers(self, q):
            release.wait(10)
            return [offer]
    dlg = VastDialog(dict(DEFAULT_SETTINGS, vast_api_key="k"), 2, 10, api_factory=lambda key: Api())
    dlg.search()
    assert not dlg.search_btn.isEnabled()
    dlg.slots.setValue(2)  # the fit depends on it: the search under way is for the old value
    release.set()
    end = time.time() + 1.5
    while time.time() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    assert dlg.rows == [] and dlg.table.rowCount() == 0 and not dlg.rent_btn.isEnabled()
    assert dlg.search_btn.isEnabled()
    dlg.search()  # a new search with the new value fills the table
    end = time.time() + 10
    while not dlg.rows and time.time() < end:
        QApplication.processEvents()
    assert dlg.rows and dlg.search_btn.isEnabled()


def test_b1_an_old_search_ending_during_a_new_one_changes_nothing(boxes):
    from PySide6.QtWidgets import QApplication
    from captioner.vast_dialog import VastDialog
    gates = [threading.Event(), threading.Event()]
    asked = []
    offer = {"id": 3, "gpu_name": "RTX 4090", "num_gpus": 1, "gpu_ram": 24564, "dph_total": 0.3,
             "inet_down_cost": 0.005, "inet_up_cost": 0.005, "inet_down": 900, "disk_space": 200,
             "cuda_max_good": 12.8, "reliability2": 0.99, "verified": True, "rentable": True, "rented": False,
             "geolocation": "Oslo, NO"}

    class Api:
        def offers(self, q):
            n = len(asked)
            asked.append(q)
            gates[n].wait(10)
            return [dict(offer, id=10 + n)]
    dlg = VastDialog(dict(DEFAULT_SETTINGS, vast_api_key="k"), 2, 10, api_factory=lambda key: Api())
    dlg.search()  # A
    dlg.slots.setValue(2)
    assert dlg.search_btn.isEnabled()  # a new search may start at once
    dlg.search()  # B
    end = time.time() + 5
    while len(asked) < 2 and time.time() < end:
        time.sleep(0.01)
    gates[0].set()  # A ends while B is under way
    end = time.time() + 1.5
    while time.time() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    assert dlg.rows == [] and dlg.table.rowCount() == 0 and not dlg.search_btn.isEnabled()
    gates[1].set()
    end = time.time() + 10
    while not dlg.rows and time.time() < end:
        QApplication.processEvents()
    assert [r["id"] for r in dlg.rows] == [11] and dlg.search_btn.isEnabled()


# --------------------------------------------------------------------------- B2
def test_b2_cancel_ends_a_running_ssh_or_scp(tmp_path):
    r = vast.Remote("203.0.113.5", 22, tmp_path / "kh")
    asked = threading.Event()
    threading.Timer(0.5, asked.set).start()
    t0 = time.monotonic()
    code, out, err = r._run([sys.executable, "-c", "import time; time.sleep(60)"], 3600, cancel=asked.is_set)
    assert time.monotonic() - t0 < 3
    assert code == vast.CANCELLED_RC and code not in (0, 124, 125, 127)


def test_b2_engine_cancels_the_upload_and_does_what_the_user_chose(tmp_path):
    api = FakeApi()
    e = None

    def on_put(remote_path, cancel):
        if remote_path.endswith("upload.tar"):
            assert cancel is not None and not cancel()
            e.cancel("destroy")  # the user pressed Stop and chose destroy while the scp ran
            assert cancel()
            return vast.CANCELLED_RC, b"", b"cancelled"
        return 0, b"", b""
    remote = FakeRemote(line("000000"), on_put=on_put)
    e = make_engine(api, remote)
    e.item.connect(lambda item: e.ack(item["run"], item["id"]))
    e._begin("v1", False)
    e.run_new(job_for([_image(tmp_path / "a.png")]))
    assert api.destroyed == [4242] and api.stopped == []
    assert run_of("v1")["state"] == "closed" and not run_of("v1")["started"]
    assert "Caption on vast.ai stopped" not in e.stop_reason  # the user's action, not the error path


def test_b2_cancel_during_setup_copy_is_the_users_choice_not_an_error(tmp_path):
    api = FakeApi()
    e = None

    def on_put(remote_path, cancel):
        if remote_path.endswith("setup.sh"):
            e.cancel("stop")
            return vast.CANCELLED_RC, b"", b"cancelled"
        return 0, b"", b""
    e = make_engine(api, FakeRemote(line("000000"), on_put=on_put))
    e._begin("v1", False)
    e.run_new(job_for([_image(tmp_path / "a.png")]))
    assert api.stopped == [4242] and api.destroyed == []  # the error path would have destroyed it
    assert "copying setup.sh" not in e.stop_reason


# --------------------------------------------------------------------------- B4
class _R:
    content = b"{}"

    def __init__(self, status, data=None):
        self.status_code, self._data = status, data or {}

    def json(self):
        return self._data


@pytest.mark.parametrize("status", [401, 403])
def test_b4_a_bad_key_is_not_retried(status):
    calls, waits = [], []

    def http(method, url, **kw):
        calls.append(method)
        return _R(status)
    api = vast.VastApi("k", http=http, sleep=waits.append)
    assert api.destroy(5) is False
    assert calls == ["DELETE"] and waits == []
    calls.clear()
    assert api.stop(5) is False
    assert calls == ["PUT"] and waits == []


def test_b4_server_errors_and_404_keep_their_behaviour():
    calls = []

    def busy(method, url, **kw):
        calls.append(method)
        return _R(503)
    api = vast.VastApi("k", http=busy, sleep=lambda s: None)
    assert api.destroy(5) is False and calls.count("DELETE") == 6
    calls.clear()
    assert api.stop(5) is False and calls.count("PUT") == 4
    assert vast.VastApi("k", http=lambda m, u, **kw: _R(404), sleep=lambda s: None).destroy(5) is True


# --------------------------------------------------------------------------- A1
def test_a1_a_locked_local_journal_is_not_read_as_empty(tmp_path, monkeypatch):
    paths = [_image(tmp_path / f"{n}.png") for n in "ab"]
    run = a_run(paths)
    remote = FakeRemote(line("000000"), status="running")
    e = make_engine(FakeApi(), remote)
    got = []
    e.item.connect(lambda item: got.append(item["id"]))
    e._begin("v1", False)
    vast.run_dir("v1").mkdir(parents=True, exist_ok=True)
    assert e._pull(remote, run)["size"] == len(remote.results)
    remote.results += line("000001")
    lock = [True]
    locked_results(monkeypatch, when=lambda: lock[0])
    assert e._pull(remote, run) is None  # no contact this round, not "start again from byte 0"
    lock[0] = False
    e._pull(remote, run)
    assert (vast.run_dir("v1") / "results.jsonl").read_bytes() == remote.results
    assert got == ["000000", "000001"]


def test_a1_a_locked_journal_on_recovery_keeps_the_run_open(tmp_path, monkeypatch):
    p = _image(tmp_path / "a.png")
    run = a_run([p])
    vast.save_run(run)
    folder = vast.run_dir("v1")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.jsonl").write_bytes(line("000000"))
    api = FakeApi()
    api.gone = True
    e = make_engine(api, FakeRemote())
    e.item.connect(lambda item: e.ack(item["run"], item["id"]))
    locked_results(monkeypatch)
    e._begin("v1", True)
    e.run_recover(run, "k", "download")
    assert run_of("v1")["state"] != "closed" and e.stop_reason


def test_a1_a_locked_journal_is_not_an_empty_failed_run(tmp_path, monkeypatch):
    paths = [_image(tmp_path / "a.png")]
    run = a_run(paths)
    folder = vast.run_dir("v1")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.jsonl").write_bytes(line("000000"))
    api = FakeApi()
    remote = FakeRemote(line("000000"), status="failed")
    e = make_engine(api, remote)
    e._begin("v1", True)
    e._load_applied(run)
    real_pull = e._pull

    def pull(remote, run):  # the instance reports a failed run with nothing; the local journal is locked
        fields = real_pull(remote, run)
        if isinstance(fields, dict):
            fields.update(size=0, more=False)
            locked_results(monkeypatch)
        return fields
    e._pull = pull
    e._poll(api, run, remote, 10**12)
    assert api.destroyed == [] and api.stopped == [77]


# --------------------------------------------------------------------------- A4
@pytest.mark.parametrize("written", [False, True])
def test_a4_recovery_of_a_gone_instance_waits_for_the_writes(tmp_path, written):
    p = _image(tmp_path / "a.png")
    run = a_run([p])
    vast.save_run(run)
    folder = vast.run_dir("v1")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.jsonl").write_bytes(line("000000"))
    api = FakeApi()
    api.gone = True
    e = make_engine(api, FakeRemote())
    e.item.connect(lambda item: (e.ack if written else e.nack)(item["run"], item["id"]))
    e._begin("v1", True)
    e.run_recover(run, "k", "download")
    if written:
        assert run_of("v1")["state"] == "closed"
    else:  # a caption that could not be written: the run stays open so a later recovery replays it
        assert run_of("v1")["state"] != "closed" and vast.open_runs()
        assert "could not be written" in e.stop_reason


# --------------------------------------------------------------------------- A9
def test_a9_cancel_while_fingerprinting_rents_nothing(tmp_path, monkeypatch):
    paths = [_image(tmp_path / f"{n}.png") for n in "abc"]
    api = FakeApi()
    e = make_engine(api, FakeRemote())
    real = vast.caption_fingerprint
    seen = []

    def slow(path):
        seen.append(path)
        e.cancel("destroy")  # the user pressed Stop on a slow drive
        return real(path)
    monkeypatch.setattr(vast, "caption_fingerprint", slow)
    e._begin("v1", False)
    e.run_new(job_for(paths))
    assert api.created == [] and len(seen) < 3
    assert not vast.open_runs() and "nothing was rented" in e.stop_reason.lower()


def test_a9_cancel_just_before_create_rents_nothing(tmp_path, monkeypatch):
    api = FakeApi()
    e = make_engine(api, FakeRemote())
    real = e._save

    def save(run):
        real(run)
        if run["state"] == "creating":
            e.abandon()  # the app closes while the run is recorded
    e._save = save
    e._begin("v1", False)
    e.run_new(job_for([_image(tmp_path / "a.png")]))
    assert api.created == [] and not vast.open_runs()


def test_a9_cancel_while_looking_up_an_unresolved_create(tmp_path):
    run = dict(a_run([_image(tmp_path / "a.png")]), instance_id=None, state="creating")
    vast.save_run(run)
    api = FakeApi()
    e = make_engine(api, FakeRemote())
    looks = []

    def on_find():
        looks.append(1)
        e.cancel("destroy")
    api.on_find = on_find
    e._begin("v1", True)
    e.run_recover(run, "k", "download")
    assert len(looks) == 1 and run_of("v1")["state"] == "creating" and e.stop_reason


# --------------------------------------------------------------------------- A10
def test_a10_the_ssh_wait_keeps_to_the_start_deadline(tmp_path):
    from captioner import vast_engine
    clock = [1000.0]
    api = FakeApi()
    api.status = "loading"
    orig = api.instance

    def instance(ident):  # it reaches "running" only 20 minutes in
        if clock[0] >= 1000 + 20 * 60:
            api.status = "running"
        return orig(ident)
    api.instance = instance

    class NoSsh(FakeRemote):
        def ssh(self, command, timeout=60, cancel=None):
            clock[0] += timeout  # each try waits out its timeout
            return 255, b"", b"Permission denied (publickey)."
    e = make_engine(api, NoSsh(), clock=clock)
    e._begin("v1", False)
    with pytest.raises(RuntimeError, match="ssh"):
        e._wait_ready(api, 4242, tmp_path / "kh", 10**12)
    assert clock[0] <= 1000 + vast_engine.READY_TIMEOUT_S + 60


def test_b1_editing_the_custom_model_fields_drops_a_search_under_way(boxes):
    """The custom repo and file names decide the model's size and so the fit, like slots and context."""
    from captioner.vast_dialog import VastDialog
    dlg = VastDialog(dict(DEFAULT_SETTINGS, vast_api_key="k"), 2, 10)
    for box in (dlg.c_repo, dlg.c_file, dlg.c_mmproj):
        before = dlg._search_gen
        box.setText(box.text() + "x")
        assert dlg._search_gen == before + 1, box.placeholderText()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows job objects")
def test_b2_cancel_also_ends_what_the_command_started(tmp_path):
    """scp starts an ssh of its own that holds the output pipes. Killing only scp left it running, and the
    readers then waited 5 s each for the pipes to close."""
    r = vast.Remote("203.0.113.5", 22, tmp_path / "kh")
    marker = tmp_path / "grandchild.pid"
    child = ("import subprocess, sys, time; "
             "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
             f"open(r'{marker}', 'w').write(str(p.pid)); time.sleep(60)")
    asked = threading.Event()
    threading.Timer(1.5, asked.set).start()
    t0 = time.monotonic()
    code, _, _ = r._run([sys.executable, "-c", child], 3600, cancel=asked.is_set)
    took = time.monotonic() - t0
    assert code == vast.CANCELLED_RC and took < 4, took
    pid = int(marker.read_text())
    assert not vast_reaper.pid_alive(pid)  # the grandchild went with it
