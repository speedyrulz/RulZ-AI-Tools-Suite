"""Job notes for the launcher (rulztrainer/jobnotes.py, docs/job-notes-contract.md): a run of this PC that ends, and the
vast.ai runs of the Fleet, each leave one note; the channels (ntfy, Discord) keep getting what they got."""
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_events  # noqa: E402
from rulztrainer import jobnotes as J  # noqa: E402
from rulztrainer import notify as N  # noqa: E402


@pytest.fixture
def events(tmp_path, monkeypatch):
    folder = tmp_path / "launcher-events"
    folder.mkdir()
    monkeypatch.setenv("RULZ_EVENTS_DIR", str(folder))
    return folder


def notes(folder):
    return sorted((json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")), key=lambda n: n["at"])


def add_events(home, *rows):
    home.mkdir(parents=True, exist_ok=True)
    with open(home / "events.jsonl", "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def save_run(home, key, **fields):
    (home / "runs").mkdir(parents=True, exist_ok=True)
    (home / "runs" / f"{key}.json").write_text(json.dumps({"key": key, **fields}), encoding="utf-8")


# ---- a run of this PC

def test_a_finished_run_leaves_a_done_note(events, tmp_path):
    job = tmp_path / "out" / "my-character-v3"
    job.mkdir(parents=True)
    ev = N.run_end_event("my-character-v3", {"done": True, "step": 9, "total": 9})
    assert J.post_local_end(ev, job, created=time.time() - 5400, pid=7, now=time.time()) is True
    [note] = notes(events)
    assert (note["app"], note["result"], note["title"], note["where"]) == ("rulz-trainer", "done", "my-character-v3", "pc")
    assert 5390 < note["seconds"] < 5410 and "done" not in note and "failed" not in note
    assert str(tmp_path) not in json.dumps(note)  # a name, never a path


def test_a_failed_run_leaves_a_failed_note_without_the_error(events, tmp_path):
    job = tmp_path / "failjob"
    ev = N.run_end_event("failjob", {"done": True, "error": "CUDA out of memory at C:\\secret\\path", "step": 1, "total": 9})
    assert J.post_local_end(ev, job, created=time.time() - 600, pid=7)
    [note] = notes(events)
    assert note["result"] == "failed" and "CUDA" not in json.dumps(note) and "secret" not in json.dumps(note)


def test_a_stopped_run_leaves_nothing(events, tmp_path):
    ev = N.run_end_event("j", {"done": True, "step": 3, "total": 9})
    assert ev["kind"] == "run_stopped"
    assert J.post_local_end(ev, tmp_path / "j", created=time.time() - 600, pid=7) is False
    assert notes(events) == []


def test_a_short_run_leaves_nothing(events, tmp_path):
    ev = N.run_end_event("j", {"done": True, "step": 9, "total": 9})
    assert J.post_local_end(ev, tmp_path / "j", created=time.time() - 20, pid=7) is False
    assert notes(events) == []


def test_without_the_launcher_folder_nothing_is_written(tmp_path, monkeypatch):
    ev = N.run_end_event("j", {"done": True, "step": 9, "total": 9})
    gone = tmp_path / "no-such-folder"
    monkeypatch.setenv("RULZ_EVENTS_DIR", str(gone))
    assert J.post_local_end(ev, tmp_path / "j", created=time.time() - 600, pid=7) is False
    assert not gone.exists()
    monkeypatch.setenv("RULZ_EVENTS_DIR", "")
    assert J.post_local_end(ev, tmp_path / "j", created=time.time() - 600, pid=7) is False


def test_the_same_end_from_two_webuis_has_one_key_and_a_resume_another(tmp_path):
    job = tmp_path / "j"
    assert J.local_key(job, 1000.2, 5) == J.local_key(job, 1000.4, 99)  # the start time, to the second
    assert J.local_key(job, 1000.2, 5) != J.local_key(job, 2000.0, 5)
    assert J.local_key(job, None, 5) != J.local_key(job, None, 6)
    assert J.local_key(tmp_path / "a", 1000, 5) != J.local_key(tmp_path / "b", 1000, 5)


def test_a_writer_that_breaks_never_raises(events, tmp_path, monkeypatch):
    monkeypatch.setattr(rulz_events, "post_job_note", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    ev = N.run_end_event("j", {"done": True, "step": 9, "total": 9})
    assert J.post_local_end(ev, tmp_path / "j", created=time.time() - 600, pid=7) is False


# ---- the queue tick (webui.py)

class SentRuns(list):
    """What the channels were sent about runs (the queue-empty message is not the point here)."""

    def __init__(self, sent):
        super().__init__()
        self.all = sent

    def __iter__(self):
        return iter([e for e in self.all if e["kind"] != "queue_empty"])

    def __len__(self):
        return len(list(iter(self)))


@pytest.fixture
def ui(tmp_path, monkeypatch, events):
    pytest.importorskip("nicegui")
    pytest.importorskip("psutil")
    import webui
    from rulztrainer.train_queue import TrainQueue

    monkeypatch.setattr(webui, "JOB_FILE", tmp_path / "job.json")
    monkeypatch.setattr(webui, "QUEUE", TrainQueue(tmp_path / "queue.json"))
    monkeypatch.setattr(webui, "_watched", {})
    monkeypatch.setattr(webui, "_killed_pids", set())
    monkeypatch.setattr(webui, "_adopted", None)
    monkeypatch.setattr(webui, "SETTINGS_FILE", tmp_path / ".rulz_settings.json")
    monkeypatch.setattr(webui, "_process_created", lambda pid: time.time() - 900)
    sent = []
    monkeypatch.setattr(webui, "notify_post", sent.append)
    procs = []
    yield webui, SentRuns(sent), procs
    for p in procs:
        p.kill()
        p.wait()


def run_and_end(webui, procs, tmp_path, status, killed=False):
    job = tmp_path / "out" / "tickjob"
    job.mkdir(parents=True)
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    procs.append(p)
    webui._proc, webui._job_dir = p, job
    webui.queue_tick()  # sees it run
    (job / "status.json").write_text(json.dumps(status), encoding="utf-8")
    if killed:
        webui._killed_pids.add(p.pid)
    p.kill()
    p.wait()
    webui.queue_tick()  # sees it end
    return job


def test_the_tick_leaves_a_done_note_once(ui, events, tmp_path):
    webui, sent, procs = ui
    run_and_end(webui, procs, tmp_path, {"done": True, "step": 9, "total": 9})
    [note] = notes(events)
    assert (note["result"], note["title"], note["where"]) == ("done", "tickjob", "pc") and 890 < note["seconds"] < 910
    assert [e["kind"] for e in sent] == ["run_finished"]  # the channels got it as before
    webui.queue_tick()
    webui.queue_tick()
    assert len(notes(events)) == 1  # no double


def test_the_tick_leaves_a_failed_note(ui, events, tmp_path):
    webui, sent, procs = ui
    run_and_end(webui, procs, tmp_path, {"done": True, "error": "boom", "step": 2, "total": 9})
    [note] = notes(events)
    assert note["result"] == "failed" and "boom" not in json.dumps(note)
    assert [e["kind"] for e in sent] == ["run_failed"]


def test_the_tick_leaves_nothing_for_a_stopped_or_killed_run(ui, events, tmp_path):
    webui, sent, procs = ui
    run_and_end(webui, procs, tmp_path, {"done": True, "step": 3, "total": 9})
    assert notes(events) == [] and [e["kind"] for e in sent] == ["run_stopped"]


def test_the_tick_leaves_nothing_for_a_short_run(ui, events, tmp_path, monkeypatch):
    webui, sent, procs = ui
    monkeypatch.setattr(webui, "_process_created", lambda pid: time.time() - 5)
    run_and_end(webui, procs, tmp_path, {"done": True, "step": 9, "total": 9})
    assert notes(events) == [] and [e["kind"] for e in sent] == ["run_finished"]


def test_the_tick_without_the_launcher_folder_writes_nothing_and_still_notifies(ui, events, tmp_path, monkeypatch):
    webui, sent, procs = ui
    monkeypatch.setenv("RULZ_EVENTS_DIR", str(tmp_path / "missing"))
    run_and_end(webui, procs, tmp_path, {"done": True, "step": 9, "total": 9})
    assert not (tmp_path / "missing").exists() and [e["kind"] for e in sent] == ["run_finished"]


def test_a_broken_note_writer_does_not_touch_the_tick(ui, events, tmp_path, monkeypatch):
    webui, sent, procs = ui
    monkeypatch.setattr(rulz_events, "post_job_note", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    run_and_end(webui, procs, tmp_path, {"done": True, "step": 9, "total": 9})
    assert [e["kind"] for e in sent] == ["run_finished"]


# ---- vast.ai runs (the Fleet's events)

def end_event(seq, kind, run="r1", job="remote-job", instance=7, at=None, **more):
    return {"seq": seq, "time": at or time.time(), "kind": kind, "instance": instance, "job": job, "run": run, **more}


def test_the_first_poll_replays_nothing_and_later_ends_leave_notes(events, tmp_path):
    home = tmp_path / "fleet"
    add_events(home, end_event(1, "run_done", run="old"))
    fn = J.FleetNotes(home)
    assert fn.poll() == 0 and notes(events) == []
    save_run(home, "r1", elapsed=3600)
    add_events(home, end_event(2, "run_done", run="r1", at=time.time() - 30))
    assert fn.poll() == 1
    [note] = notes(events)
    assert (note["result"], note["title"], note["where"], note["seconds"]) == ("done", "remote-job", "vast", 3600)
    assert abs(note["at"] / 1000 - (time.time() - 30)) < 5  # the event's own time
    assert fn.poll() == 0 and len(notes(events)) == 1  # no double


def test_failed_and_lost_runs_leave_failed_notes_without_the_error(events, tmp_path):
    home = tmp_path / "fleet"
    add_events(home, end_event(1, "run_started"))
    fn = J.FleetNotes(home)
    fn.poll()
    save_run(home, "a", elapsed=500)
    save_run(home, "b", elapsed=700, lost_intended="stopped")
    add_events(home, end_event(2, "run_failed", run="a", error="CUDA out of memory in C:\\x"),
               end_event(3, "run_lost", run="b", instance=8), end_event(4, "run_ended", run="c"),
               end_event(5, "watch", run="d"))
    assert fn.poll() == 2
    got = notes(events)
    assert sorted(n["result"] for n in got) == ["failed", "failed"] and all(n["where"] == "vast" for n in got)
    assert "CUDA" not in json.dumps(got)


def test_a_short_vast_run_leaves_nothing(events, tmp_path):
    home = tmp_path / "fleet"
    add_events(home, end_event(1, "run_started"))
    fn = J.FleetNotes(home)
    fn.poll()
    save_run(home, "r1", elapsed=20)
    add_events(home, end_event(2, "run_done"))
    assert fn.poll() == 0 and notes(events) == []


def test_a_lost_run_is_always_told_and_its_later_end_too(events, tmp_path):
    """Also one the Fleet means to carry on: it may never manage to, and then nothing else would tell you."""
    home = tmp_path / "fleet"
    add_events(home, end_event(1, "run_started"))
    fn = J.FleetNotes(home)
    fn.poll()
    save_run(home, "bid", elapsed=900, lost_intended="running", config={"x": 1}, auto_continue=True)
    add_events(home, end_event(2, "run_lost", run="bid"))
    assert fn.poll() == 1 and notes(events)[0]["result"] == "failed"
    # the instance came back and the run had finished: another key, so the launcher shows it as well
    add_events(home, end_event(3, "run_done", run="bid", step=900, total=900))
    assert fn.poll() == 1
    got = notes(events)
    assert sorted(n["result"] for n in got) == ["done", "failed"] and len({n["key"] for n in got}) == 2


def test_a_vast_run_you_stopped_leaves_nothing(events, tmp_path):
    home = tmp_path / "fleet"
    add_events(home, end_event(1, "run_started"))
    fn = J.FleetNotes(home)
    fn.poll()
    for run in ("stop", "kill", "gone"):
        save_run(home, run, elapsed=900, stopped_by_user=run != "stop")
    add_events(home, end_event(2, "run_done", run="stop", step=300, total=900),  # stopped in the instance's own WebUI
               end_event(3, "run_failed", run="kill"), end_event(4, "run_lost", run="gone"))
    assert fn.poll() == 0 and notes(events) == []
    # Stop pressed, but the run reached its last step first: it finished
    save_run(home, "last", elapsed=900, stopped_by_user=True)
    add_events(home, end_event(5, "run_done", run="last", step=900, total=900))
    assert fn.poll() == 1 and notes(events)[0]["result"] == "done"


def test_no_launcher_folder_or_no_fleet_touches_no_file(tmp_path, monkeypatch):
    home = tmp_path / "fleet"
    fn = J.FleetNotes(home)
    monkeypatch.setenv("RULZ_EVENTS_DIR", str(tmp_path / "missing"))
    add_events(home, end_event(1, "run_started"))
    assert fn.poll() == 0 and sorted(p.name for p in home.iterdir()) == ["events.jsonl"]  # no cursor, no lock
    folder = tmp_path / "ev"
    folder.mkdir()
    monkeypatch.setenv("RULZ_EVENTS_DIR", str(folder))
    never = J.FleetNotes(tmp_path / "never-used")
    assert never.poll() == 0 and not (tmp_path / "never-used").exists()


# ---- the WebUI's loop, and the channels

def test_the_channels_reader_is_untouched_by_the_notes_reader(events, tmp_path, monkeypatch):
    pytest.importorskip("nicegui")
    pytest.importorskip("psutil")
    import webui

    home = tmp_path / "fleet"
    add_events(home, end_event(1, "run_started"))
    monkeypatch.setattr(webui, "fleet", lambda: SimpleNamespace(home=home))
    monkeypatch.setattr(webui, "SETTINGS_FILE", tmp_path / ".rulz_settings.json")
    monkeypatch.setattr(webui, "_FLEET_READER", None)
    monkeypatch.setattr(webui, "_FLEET_NOTES", None)
    monkeypatch.setattr(webui, "VAST_INSTANCE", None)
    monkeypatch.setitem(webui._notify_cache, "data", None)
    monkeypatch.setitem(webui._notify_cache, "stamp", None)
    sent = []
    monkeypatch.setattr(webui, "notify_post", sent.append)
    webui.fleet_job_notes()  # no channel at all: the notes' reader still starts
    assert (home / "jobnote_cursor.json").exists() and not (home / "notify_cursor.json").exists()
    save_run(home, "r1", elapsed=900)
    add_events(home, end_event(2, "run_done", run="r1"))
    webui.fleet_job_notes()
    assert len(notes(events)) == 1 and sent == []
    # a channel set up now: its reader starts at the last event, as before, and sees the later ones
    N.save(webui.SETTINGS_FILE, {"channels": [{"id": "a", "kind": "ntfy", "url": "https://ntfy.sh/t"}]})
    webui.fleet_notify()
    assert sent == []
    add_events(home, end_event(3, "run_failed", run="r2"))
    save_run(home, "r2", elapsed=900)
    webui.fleet_notify()
    webui.fleet_job_notes()
    assert [(e["kind"], e["source"]) for e in sent] == [("run_failed", "fleet")]
    assert len(notes(events)) == 2
    assert json.loads((home / "notify_cursor.json").read_text(encoding="utf-8")) == {"seq": 3}
    assert json.loads((home / "jobnote_cursor.json").read_text(encoding="utf-8")) == {"seq": 3}


def test_a_rental_never_writes_fleet_notes(events, tmp_path, monkeypatch):
    pytest.importorskip("nicegui")
    pytest.importorskip("psutil")
    import webui

    home = tmp_path / "fleet"
    add_events(home, end_event(1, "run_started"))
    monkeypatch.setattr(webui, "fleet", lambda: SimpleNamespace(home=home))
    monkeypatch.setattr(webui, "_FLEET_NOTES", None)
    monkeypatch.setattr(webui, "VAST_INSTANCE", 5)
    webui.fleet_job_notes()
    assert webui._FLEET_NOTES is None and not (home / "jobnote_cursor.json").exists()


def test_the_reader_names_default_to_the_channels_files(tmp_path):
    r = N.FleetEventReader(tmp_path)
    assert (r.cursor_file.name, r.lock.path.name) == ("notify_cursor.json", "notify.lock")
    r = N.FleetEventReader(tmp_path, "x.json", "x.lock")
    assert (r.cursor_file.name, r.lock.path.name) == ("x.json", "x.lock")


def test_the_daemon_polls_the_notes(events, tmp_path, monkeypatch):
    import rulz_fleet

    home = tmp_path / "fleet"
    add_events(home, end_event(1, "run_started"))
    polled = []

    class Fleet:
        def __init__(self):
            self.home = home
            self.n = 0

        def hold(self):
            return True

        def read(self):
            return {"seq": 1, "settings": {"poll_every": 1}}

        def step(self, every=None):
            return False

        def events(self, after=0):
            return []

        def release(self):
            pass

    monkeypatch.setattr(J.FleetNotes, "poll", lambda self: polled.append(self.home) or (_ for _ in ()).throw(
        KeyboardInterrupt()))
    assert rulz_fleet.cmd_daemon(Fleet(), SimpleNamespace(every=None)) == 0
    assert polled == [home]


def test_the_tick_attaches_the_picture_of_the_run_that_ended(ui, events, tmp_path, monkeypatch):
    webui, sent, procs = ui
    posted = []
    monkeypatch.setattr(webui, "notify_post", lambda event, **media: posted.append((event["kind"], media)))
    monkeypatch.setitem(webui._notify_cache, "data", None)
    webui.rulz_notify.save(webui.SETTINGS_FILE, {"channels": [{"id": "a", "url": "https://ntfy.sh/t",
                                                               "send_pictures": True}]})
    Image = pytest.importorskip("PIL.Image")
    samples = tmp_path / "out" / "tickjob" / "samples"
    webui_folder = samples.parent
    real = webui.queue_tick

    def tick():
        if webui_folder.is_dir():
            samples.mkdir(exist_ok=True)
            Image.new("RGB", (8, 8)).save(samples / "step000009_0.png")
        real()

    monkeypatch.setattr(webui, "queue_tick", tick)
    run_and_end(webui, procs, tmp_path, {"done": True, "step": 9, "total": 9})
    [(kind, media)] = [p for p in posted if p[0] != "queue_empty"]
    assert kind == "run_finished" and sorted(media) == ["picture"] and media["picture"]()[2] == "image/jpeg"
