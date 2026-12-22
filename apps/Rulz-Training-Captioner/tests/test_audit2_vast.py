"""Caption on vast.ai, second audit: regression tests (fakes only: no network, no ssh, no key from this PC)."""
import errno
import json
import shutil
import subprocess
import sys
import threading
import time

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from captioner import vast
from captioner.config import DEFAULT_SETTINGS
from captioner.vast_engine import VastEngine

M9 = vast.model_by_key("9b-q8")


def _clean():
    shutil.rmtree(vast.run_dir("x").parent, ignore_errors=True)
    vast.runs_file().unlink(missing_ok=True)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Nothing here may reach vast.ai, Hugging Face or ssh, or read a real key."""
    def refuse(*a, **k):
        raise AssertionError("network use in a test")
    monkeypatch.setattr(vast.requests, "request", refuse)
    monkeypatch.setattr(vast, "_key_files", lambda: [])
    monkeypatch.delenv("VAST_API_KEY", raising=False)
    _clean()
    yield
    _clean()


# --------------------------------------------------------------------------- fakes
class FakeApi:
    def __init__(self, status="running"):
        self.status, self.calls = status, []
        self.start_ok = self.stop_ok = True
        self.on_stop = None

    def instance(self, ident):
        return {"actual_status": self.status, "ssh_host": "ssh1.vast.ai", "ssh_port": 2222}

    def destroy(self, ident):
        self.calls.append(("destroy", ident))
        return True

    def stop(self, ident):
        self.calls.append(("stop", ident))
        if self.on_stop:
            self.on_stop()
        return self.stop_ok

    def start(self, ident):
        self.calls.append(("start", ident))
        return self.start_ok


class FakeRemote:
    """The poll command gets results.jsonl from the asked offset; the first `fail_polls` get no contact."""

    def __init__(self, results=b"", fail_polls=0, on_poll=None):
        self.results, self.fail_polls, self.on_poll = results, fail_polls, on_poll

    def ssh(self, command, timeout=60, cancel=None):
        if "@R" not in command:
            return 0, b"", b""
        if self.on_poll:
            self.on_poll()
        if self.fail_polls:
            self.fail_polls -= 1
            return 255, b"", b"no contact"
        return 0, f"@S done\n@W 1\n@M \n@P {{}}\n@L {len(self.results)}\n@R\n".encode() + self.results, b""


def make_engine(api, remote=None):
    clock = [100_000.0]

    def sleep(s):
        clock[0] += s
    e = VastEngine(api_factory=lambda key: api, remote_factory=lambda h, p, k: remote, sleep=sleep,
                   clock=lambda: clock[0])
    e.ACK_TIMEOUT_S = 0.2
    e.item.connect(lambda item: e.ack(item["run"], item["id"]))
    return e


def recover(e, run, action="download"):
    e._begin(run["run_id"], True)
    e.run_recover(run, "k", action)


def line(ident):
    return json.dumps({"id": ident, "content": f"cap {ident}", "finish_reason": "stop", "error": None}).encode() + b"\n"


def a_run(tmp_path, run_id="v1", iid=77, after="destroy", started=True, machine=1, state="stopped"):
    return {"run_id": run_id, "label": "rulz-cap-" + run_id, "instance_id": iid, "state": state, "after": after,
            "created": 1, "deadline": 2, "offer": {"gpu": "RTX 4090", "n": 1, "dph": 0.4, "machine_id": machine},
            "ids": {"000000": {"path": str(tmp_path / f"{run_id}.png"), "hash": None}}, "manifest": ["000000"],
            "settings": {"prefix": "", "suffix": "", "single_line": True}, "started": started, "uploaded": started}


def journal(run, data):
    folder = vast.run_dir(run["run_id"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.jsonl").write_bytes(data)


def run_of(run_id):
    return next(r for r in vast.load_runs() if r["run_id"] == run_id)


def pump(until, seconds=5):
    end = time.monotonic() + seconds
    while not until() and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.005)
    assert until()


class Clicks:
    """Answers every QMessageBox.exec() with the button of the next text (or what a callable returns)."""

    def __init__(self, monkeypatch, *answers):
        self.answers, self.texts, self.buttons, self.escapes = list(answers), [], [], []
        self.clicked = None
        monkeypatch.setattr(QMessageBox, "exec", lambda box: self.on_exec(box))
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: self.clicked)
        self.infos = []
        monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda p, title, text, *a: self.infos.append(text)))

    def on_exec(self, box):
        self.texts.append(box.text())
        names = {b.text().replace("&", ""): b for b in box.buttons()}
        self.buttons.append(list(names))
        self.escapes.append(box.escapeButton())
        assert self.answers, "a box too many: " + box.text()
        answer = self.answers.pop(0)
        self.clicked = names[answer() if callable(answer) else answer]


@pytest.fixture
def vwin(win):
    win.s["vast_api_key"] = "k"
    yield win
    pump(lambda: not win.vast.active)


# --------------------------------------------------------------------------- 29: the reasoning budget
@pytest.mark.parametrize("budget", [0, 512, 1024, -1])
def test_29_the_budget_is_not_read_as_a_redirect(budget):
    s = dict(DEFAULT_SETTINGS, disable_thinking=False, thinking_budget=budget)
    one = vast.setup_script(M9, 1, 4, 4096, s)
    assert f"--reasoning-budget {budget} >server.log 2>&1" in one


# --------------------------------------------------------------------------- 30: Destroy near the end
@pytest.mark.parametrize("stop_ok", [True, False])
def test_30_destroy_picked_while_the_instance_is_being_stopped(tmp_path, stop_ok):
    api = FakeApi()
    api.stop_ok = stop_ok
    e = make_engine(api, FakeRemote(line("000000")))
    accepted = []
    api.on_stop = lambda: accepted.append(e.cancel("destroy"))
    recover(e, a_run(tmp_path, after="stop"))
    assert accepted == [True]
    assert api.calls == [("stop", 77), ("destroy", 77)] and run_of("v1")["state"] == "closed"


def test_30_a_cancel_after_the_end_is_refused(tmp_path):
    api = FakeApi()
    e = make_engine(api, FakeRemote(line("000000")))
    recover(e, a_run(tmp_path, after="stop"))
    assert api.calls == [("stop", 77)] and run_of("v1")["state"] == "kept"
    assert e.cancel("destroy") is False
    e._begin("v2", True)
    assert e.cancel("destroy") is True


def _ending_window(vwin, tmp_path, after):
    """The window with a run (77) that goes on until the returned event is set."""
    api, go = FakeApi(), threading.Event()
    vwin.vast.api_factory = lambda key: api
    vwin.vast.remote_factory = lambda h, p, k: FakeRemote(line("000000"), on_poll=lambda: go.wait(10))
    vwin.vast.ACK_TIMEOUT_S = 5
    run = dict(a_run(tmp_path, after=after), deadline=time.time() + 3600)
    vast.save_run(run)
    assert vwin.vast.recover(run, "k")
    vwin.vast_job_run, vwin.job_engine = "v1", vwin.vast
    return api, go


@pytest.mark.parametrize("after,calls", [("stop", [("stop", 77), ("destroy", 77)]), ("destroy", [("destroy", 77)])])
def test_30_destroy_chosen_after_the_run_ended_behind_the_box(vwin, tmp_path, monkeypatch, after, calls):
    api, go = _ending_window(vwin, tmp_path, after)

    def answer():  # the run ends while the box is open
        go.set()
        pump(lambda: not vwin.vast.active)
        return "Destroy"
    Clicks(monkeypatch, answer)
    vwin._stop_vast()
    pump(lambda: not vwin.vast.active)
    assert api.calls == calls and run_of("v1")["state"] == "closed"


def test_30_destroy_that_cannot_be_done_is_said_and_the_run_offered_again(vwin, tmp_path, monkeypatch, boxes):
    api, go = _ending_window(vwin, tmp_path, "stop")

    def answer():
        go.set()
        pump(lambda: not vwin.vast.active)
        vwin.s["vast_api_key"] = ""
        return "Destroy"
    Clicks(monkeypatch, answer)
    vwin._stop_vast()
    assert api.calls == [("stop", 77)] and boxes == ["Caption on vast.ai"]
    assert [r["run_id"] for r in vast.open_runs()] == ["v1"]


def test_30_another_run_started_meanwhile_is_not_cancelled(vwin, monkeypatch):
    cancelled = []
    monkeypatch.setattr(vwin.vast, "cancel", lambda action: cancelled.append(action) or True)
    vwin.vast_job_run = "one"

    def answer():
        vwin.vast_job_run = "two"
        return "Destroy"
    Clicks(monkeypatch, answer)
    vwin._stop_vast()
    assert cancelled == []


# --------------------------------------------------------------------------- 31: several open runs
def _two_runs(tmp_path):
    vast.save_run(a_run(tmp_path, "old", 11, machine=1000))
    vast.save_run(a_run(tmp_path, "new", 22, machine=2000))


def test_31_leave_it_goes_on_to_the_next_run(vwin, tmp_path, monkeypatch):
    _two_runs(tmp_path)
    asked = []
    monkeypatch.setattr(vwin.vast, "recover", lambda run, key, action: asked.append((run["run_id"], action)) or True)
    c = Clicks(monkeypatch, "Leave it", "Download remaining captions now")
    vwin.open_vast_runs()
    assert "instance 11" in c.texts[0] and "instance 22" in c.texts[1]
    assert asked == [("new", "download")]


def test_31_leaving_an_unresolved_run_goes_on_too(vwin, tmp_path, monkeypatch):
    vast.save_run(a_run(tmp_path, "old", None, state="creating"))
    vast.save_run(a_run(tmp_path, "new", 22))
    c = Clicks(monkeypatch, "Leave it", "Leave it")
    vwin.open_vast_runs()
    assert "rulz-cap-old" in c.texts[0] and "instance 22" in c.texts[1]


def test_31_leave_all_or_esc_stops_asking(vwin, tmp_path, monkeypatch):
    _two_runs(tmp_path)
    c = Clicks(monkeypatch, "Leave all")
    vwin.open_vast_runs(at_start=True)
    assert len(c.texts) == 1 and c.escapes[0] is c.clicked  # Esc and the X are "Leave all"


def test_31_ignore_keeps_the_place(vwin, tmp_path, monkeypatch):
    _two_runs(tmp_path)
    monkeypatch.setattr(vwin, "ignore_run_machine", lambda run, key, favorite=False: True)
    c = Clicks(monkeypatch, "Leave it", "Ignore this machine", "Leave it")
    vwin.open_vast_runs()
    assert ["instance 22" in t for t in c.texts] == [False, True, True]
    assert "Leave all" not in c.buttons[-1]  # the last one


# --------------------------------------------------------------------------- 32: the machine in use
def test_32_ignore_marks_the_machine_of_the_running_job(vwin, tmp_path, monkeypatch):
    _two_runs(tmp_path)
    vast.save_run(a_run(tmp_path, "newest", 33))
    marked = []
    monkeypatch.setattr(vwin, "ignore_run_machine", lambda run, key, favorite=False: marked.append(run["run_id"]))
    c = Clicks(monkeypatch)
    vwin.ignore_open_run_machine()
    vwin.vast.active, vwin.vast_job_run = True, "new"
    try:
        vwin.ignore_open_run_machine()
        assert marked == ["newest", "new"] and c.infos == []
        vwin.vast_job_run = "not recorded yet"  # nothing rented: no other run's machine instead
        vwin.ignore_open_run_machine()
    finally:
        vwin.vast.active = False
    assert marked == ["newest", "new"] and len(c.infos) == 1


# --------------------------------------------------------------------------- 33: two windows
def test_33_a_run_another_window_works_on_is_not_offered(vwin, tmp_path, monkeypatch):
    go = threading.Event()
    api = FakeApi()
    other = make_engine(api, FakeRemote(line("000000"), on_poll=lambda: go.wait(10)))
    run = a_run(tmp_path, after="stop")
    vast.save_run(run)
    assert other.recover(run, "k")
    try:
        c = Clicks(monkeypatch)  # any offer would be a box too many
        vwin.open_vast_runs(at_start=True)
        assert c.infos == [] and "rulz-cap-v1" in vwin.log_view.toPlainText()  # skipped, but said
        vwin.open_vast_runs()
        assert len(c.infos) == 1 and "another open window" in c.infos[0] and "rulz-cap-v1" in c.infos[0]
        vast.save_run(a_run(tmp_path, "free", 22))  # another open run is still offered
        c.answers.append("Leave it")
        vwin.open_vast_runs()
        assert "instance 22" in c.texts[0]
        assert vwin.vast.recover(run, "k") is False and not vwin.vast.active
        assert [r["run_id"] for r in vast.open_runs()] == ["v1", "free"]  # the owner's own lists still have it
    finally:
        go.set()
        pump(lambda: not other.active)
    assert not vast.run_in_use("v1")  # let go of at the end


def test_33_a_refused_recovery_leaves_the_window_as_it_was(vwin, tmp_path, monkeypatch, boxes):
    vast.save_run(a_run(tmp_path))
    held = []

    def answer():  # the other window takes the run while this box is open
        held.append(vast.lock_run("v1"))
        return "Download remaining captions now"
    Clicks(monkeypatch, answer)
    try:
        vwin.open_vast_runs()
        assert boxes == ["vast.ai runs"] and not vwin._busy() and not vwin.a_stop.isEnabled()
    finally:
        vast.unlock_run(held[0])


def test_33_a_crash_frees_the_run():
    code = ("import sys, time; sys.path.insert(0, sys.argv[1]); from captioner import vast; "
            "fd = vast.lock_run('v1'); print(fd is not None, flush=True); time.sleep(60)")
    root = str(vast.Path(vast.__file__).parents[1])
    p = subprocess.Popen([sys.executable, "-c", code, root], stdout=subprocess.PIPE)
    try:
        assert p.stdout.readline().strip() == b"True"
        assert vast.run_in_use("v1")
    finally:
        p.kill()
        p.wait()
        p.stdout.close()
    pump(lambda: not vast.run_in_use("v1"))


@pytest.mark.parametrize("where", ["open", "lock"])
def test_33_a_lock_that_cannot_be_made_blocks_nothing(tmp_path, monkeypatch, where):
    if where == "open":
        def denied(*a, **k):
            raise PermissionError(errno.EACCES, "denied")
        monkeypatch.setattr(vast.os, "open", denied)
    else:  # a drive that has no locks
        def nolock(*a):
            raise OSError(errno.ENOLCK, "no locks")
        if sys.platform == "win32":
            import msvcrt
            monkeypatch.setattr(msvcrt, "locking", nolock)
        else:
            import fcntl
            monkeypatch.setattr(fcntl, "flock", nolock)
    assert vast.lock_run("v1") is None and not vast.run_in_use("v1")
    api = FakeApi()
    e = make_engine(api, FakeRemote())
    assert e.recover(a_run(tmp_path), "k", "destroy")
    pump(lambda: not e.active)
    assert api.calls == [("destroy", 77)]


# --------------------------------------------------------------------------- 34: a start that fails
@pytest.mark.parametrize("stopped", [True, False, None])
def test_34_a_failed_start_is_taken_back(tmp_path, stopped):
    api = FakeApi("exited")
    api.start_ok, api.stop_ok = False, stopped
    if stopped is None:
        def boom():
            raise RuntimeError("no network")
        api.on_stop = boom
    e = make_engine(api)
    vast.save_run(a_run(tmp_path))
    recover(e, a_run(tmp_path))
    assert api.calls == [("start", 77), ("stop", 77)] and "could not be started" in e.stop_reason
    assert ("may still start" in e.stop_reason) is (not stopped)
    assert vast.open_runs()  # offered again


# --------------------------------------------------------------------------- 35: nothing left to download
@pytest.mark.parametrize("after,call,state", [("destroy", "destroy", "closed"), ("stop", "stop", "kept")])
def test_35_a_complete_journal_needs_no_start(tmp_path, after, call, state):
    api = FakeApi("exited")
    api.start_ok = False
    e = make_engine(api)
    run = a_run(tmp_path, after=after)
    journal(run, line("000000"))
    recover(e, run)
    assert api.calls == [(call, 77)] and run_of("v1")["state"] == state and e.stop_reason == ""


def test_35_a_caption_still_not_writable_starts_and_destroys_nothing(tmp_path):
    api = FakeApi("exited")
    e = make_engine(api)
    e.item.disconnect()
    e.item.connect(lambda item: e.nack(item["run"], item["id"]))
    run = a_run(tmp_path)
    journal(run, line("000000"))
    recover(e, run)
    assert api.calls == [("stop", 77)] and vast.open_runs() and "could not be written" in e.stop_reason


# --------------------------------------------------------------------------- 36: the recovery's own deadline
def test_36_a_second_recovery_keeps_the_new_window(tmp_path):
    api = FakeApi("exited")
    e = make_engine(api)
    e.remote_factory = lambda h, p, k: FakeRemote(on_poll=e.abandon)  # the app closes during the download
    run = a_run(tmp_path)
    vast.save_run(run)
    real_start = api.start

    def start(ident):
        api.status = "running"
        return real_start(ident)
    api.start = start
    recover(e, run)
    saved = run_of("v1")
    assert saved["state"] == "active" and saved["deadline"] > e.clock() + 3600
    api.calls.clear()
    e2 = make_engine(api, FakeRemote(line("000000"), fail_polls=1))
    recover(e2, saved)
    assert api.calls == [("destroy", 77)] and e2.stop_reason == ""


# --------------------------------------------------------------------------- 37: the closed dialog
@pytest.mark.parametrize("close", ["reject", "close"])
def test_37_a_search_that_fails_after_cancel_shows_nothing(boxes, close):
    from captioner.vast_dialog import VastDialog
    release = threading.Event()

    class Api:
        def offers(self, q):
            release.wait(10)
            raise vast.VastError("vast.ai answered HTTP 500")
    dlg = VastDialog(dict(DEFAULT_SETTINGS, vast_api_key="k"), 2, 10, api_factory=lambda key: Api())
    dlg.show()
    ended = []
    dlg.bridge.done.connect(lambda *a: ended.append(1))
    dlg.search()
    getattr(dlg, close)()
    assert not dlg.isVisible()
    release.set()
    pump(lambda: ended)
    QApplication.processEvents()
    assert boxes == []
