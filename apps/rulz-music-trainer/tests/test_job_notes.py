"""Job notes for the launcher (rulzmusic/jobnotes.py, docs/job-notes-contract.md): a training or a race that ends, and the
Fleet's vast.ai runs and races, each leave one note; the channels (ntfy, Discord) keep getting what they got."""
import json
import sys
import time
import types

import pytest

import rulz_events
from rulzmusic import jobnotes as J
from rulzmusic import notify as N
from test_watchers import ALIVE, DEAD, race_dir, record, run_dir, watcher  # noqa: F401  (the watcher fixture and helpers)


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


def save_races(home, **races):
    (home / "state.json").write_text(json.dumps({"races": races}), encoding="utf-8")


def end_event(seq, kind, run="r1", job="remote-song", instance=7, at=None, **more):
    return {"seq": seq, "time": at or time.time(), "kind": kind, "instance": instance, "job": job, "run": run, **more}


# ---- a job of this PC (webui/watchers.py)

def test_a_finished_training_leaves_a_done_note_once(watcher, events):
    t = watcher
    BEGIN = time.time() - 3000
    folder = run_dir(t, "training")
    record(t, ".webui_job.json", folder, ALIVE, started=BEGIN)
    t.local_events()  # baseline
    (folder / "status.json").write_text('{"state": "done"}', encoding="utf-8")
    record(t, ".webui_job.json", folder, DEAD, started=BEGIN)
    t.local_events()
    t.local_events()
    [note] = notes(events)
    assert (note["app"], note["result"], note["title"], note["where"]) == ("music-trainer", "done", "run1", "pc")
    assert 2990 < note["seconds"] < 3010 and "done" not in note and "failed" not in note
    assert str(t.path) not in json.dumps(note)  # a name, never a path
    assert [e["kind"] for e in t.events] == ["run_finished"]  # the channels' event is as before


def test_a_failed_training_leaves_a_failed_note(watcher, events):
    t = watcher
    BEGIN = time.time() - 600
    folder = run_dir(t, "training")
    record(t, ".webui_job.json", folder, ALIVE, started=BEGIN)
    t.local_events()
    (folder / "status.json").write_text(json.dumps({"state": "failed", "error": "CUDA out of memory C:\\x"}),
                                        encoding="utf-8")
    record(t, ".webui_job.json", folder, DEAD, started=BEGIN)
    t.local_events()
    [note] = notes(events)
    assert note["result"] == "failed" and "CUDA" not in json.dumps(note)


def test_a_stopped_or_short_training_leaves_nothing(watcher, events):
    t = watcher
    BEGIN, BEGIN_SHORT = time.time() - 600, time.time() - 10
    folder = run_dir(t, "training")
    record(t, ".webui_job.json", folder, ALIVE, started=BEGIN)
    t.local_events()
    (folder / "status.json").write_text('{"state": "stopped"}', encoding="utf-8")
    record(t, ".webui_job.json", folder, DEAD, started=BEGIN)
    t.local_events()
    assert notes(events) == [] and [e["kind"] for e in t.events] == ["run_stopped"]
    folder2 = run_dir(t, "training")
    record(t, ".webui_job.json", folder2, ALIVE, started=BEGIN_SHORT)
    t.local_events()
    (folder2 / "status.json").write_text('{"state": "done"}', encoding="utf-8")
    record(t, ".webui_job.json", folder2, DEAD, started=BEGIN_SHORT)
    t.local_events()
    assert notes(events) == []


def test_a_race_is_one_note_with_counts(watcher, events):
    t = watcher
    BEGIN = time.time() - 1200
    runs = [{"name": "a", "state": "done"}, {"name": "b", "state": "running", "pid": 1, "create_time": ALIVE}]
    folder = race_dir(t, runs)
    record(t, ".webui_race_job.json", folder, ALIVE, started=BEGIN)
    t.local_events()
    race_dir(t, [{"name": "a", "state": "done"}, {"name": "b", "state": "done"}, {"name": "c", "state": "failed"},
                 {"name": "d", "state": "stopped"}], state="done")
    record(t, ".webui_race_job.json", folder, DEAD, started=BEGIN)
    t.local_events()
    t.local_events()
    [note] = notes(events)
    assert (note["result"], note["title"], note["done"], note["failed"]) == ("done", "myrace", 2, 1)


def test_without_the_launcher_folder_nothing_is_written_and_the_channels_still_hear(watcher, tmp_path, monkeypatch):
    t = watcher
    BEGIN = time.time() - 600
    gone = tmp_path / "no-such-folder"
    monkeypatch.setenv("RULZ_EVENTS_DIR", str(gone))
    folder = run_dir(t, "training")
    record(t, ".webui_job.json", folder, ALIVE, started=BEGIN)
    t.local_events()
    (folder / "status.json").write_text('{"state": "done"}', encoding="utf-8")
    record(t, ".webui_job.json", folder, DEAD, started=BEGIN)
    t.local_events()
    assert not gone.exists() and [e["kind"] for e in t.events] == ["run_finished"]


def test_a_broken_note_writer_does_not_touch_the_watcher(watcher, events, monkeypatch):
    t = watcher
    BEGIN = time.time() - 600
    monkeypatch.setattr(rulz_events, "post_job_note", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    folder = run_dir(t, "training")
    record(t, ".webui_job.json", folder, ALIVE, started=BEGIN)
    t.local_events()
    (folder / "status.json").write_text('{"state": "done"}', encoding="utf-8")
    record(t, ".webui_job.json", folder, DEAD, started=BEGIN)
    t.local_events()
    assert [e["kind"] for e in t.events] == ["run_finished"]


def test_the_same_end_has_the_same_key_and_a_restart_of_the_folder_another(tmp_path):
    k = J.make_key("jobs", str(tmp_path / "j"), 1000.5)
    assert k == J.make_key("jobs", str(tmp_path / "j"), 1000.5)
    assert k != J.make_key("jobs", str(tmp_path / "j"), 2000.5)
    assert k != J.make_key("race", str(tmp_path / "j"), 1000.5)


# ---- the Fleet's runs and races

def test_the_first_poll_replays_nothing_and_later_ends_leave_notes(events, tmp_path):
    home = tmp_path / "fleet"
    add_events(home, end_event(1, "run_done", run="old"))
    fn = J.FleetNotes(home)
    assert fn.poll() == 0 and notes(events) == []
    save_run(home, "r1", elapsed=3600)
    add_events(home, end_event(2, "run_done", run="r1", at=time.time() - 30))
    assert fn.poll() == 1
    [note] = notes(events)
    assert (note["app"], note["result"], note["title"], note["where"], note["seconds"]) == (
        "music-trainer", "done", "remote-song", "vast", 3600)
    assert abs(note["at"] / 1000 - (time.time() - 30)) < 5
    assert fn.poll() == 0 and len(notes(events)) == 1  # no double


def test_failed_lost_and_short_vast_runs(events, tmp_path):
    home = tmp_path / "fleet"
    add_events(home, end_event(1, "run_started"))
    fn = J.FleetNotes(home)
    fn.poll()
    save_run(home, "a", elapsed=500)
    save_run(home, "b", elapsed=700)
    save_run(home, "short", elapsed=20)
    add_events(home, end_event(2, "run_failed", run="a", error="CUDA out of memory in C:\\x"),
               end_event(3, "run_lost", run="b", instance=8), end_event(4, "run_done", run="short"),
               end_event(5, "run_ended", run="c"), end_event(6, "watch", run="d"))
    assert fn.poll() == 2
    got = notes(events)
    assert sorted(n["result"] for n in got) == ["failed", "failed"] and "CUDA" not in json.dumps(got)
    # the lost run's instance came back and the run had finished: another key, so the launcher shows it as well
    add_events(home, end_event(7, "run_done", run="b", instance=8))
    assert fn.poll() == 1
    got = notes(events)
    assert len({n["key"] for n in got}) == 3 and sorted(n["result"] for n in got) == ["done", "failed", "failed"]


def test_a_whole_race_is_one_note_and_its_runs_say_nothing_alone(events, tmp_path):
    home = tmp_path / "fleet"
    add_events(home, end_event(1, "run_started"))
    fn = J.FleetNotes(home)
    fn.poll()
    save_races(home, myrace={"name": "myrace", "entry": "e1", "dispatched": 1000.0, "ended": 1900.0, "state": "done",
                             "runs": [{"name": "a", "state": "done"}, {"name": "b", "state": "done"},
                                      {"name": "c", "state": "error"}]},
               splitrace={"name": "splitrace", "split": True, "state": "done", "runs": [{"name": "x", "state": "done"}]})
    save_run(home, "ra", elapsed=900, race="myrace", group="myrace")
    save_run(home, "rx", elapsed=900, group="splitrace")
    add_events(home, end_event(2, "run_done", run="ra", job="a"), end_event(3, "run_done", run="rx", job="x"),
               {"seq": 4, "time": time.time(), "kind": "race_ended", "instance": 7, "race": "myrace", "state": "done"},
               {"seq": 5, "time": time.time(), "kind": "race_ended", "race": "splitrace", "state": "done"})
    assert fn.poll() == 2
    by = {n["title"]: n for n in notes(events)}
    assert set(by) == {"myrace", "splitrace"}
    assert (by["myrace"]["result"], by["myrace"]["done"], by["myrace"]["failed"], by["myrace"]["seconds"],
            by["myrace"]["where"]) == ("done", 2, 1, 900, "vast")
    assert by["splitrace"]["done"] == 1 and by["splitrace"]["failed"] == 0


def test_race_end_states(events, tmp_path):
    home = tmp_path / "fleet"
    add_events(home, end_event(1, "run_started"))
    fn = J.FleetNotes(home)
    fn.poll()
    mk = lambda *states: {"runs": [{"name": str(i), "state": s} for i, s in enumerate(states)], "dispatched": 1.0,
                          "ended": 999.0, "entry": "e"}
    save_races(home, lost=mk("lost"), error=mk("error"), stopped=mk("done", "ended"), cut=mk("done", "error"),
               removed=mk("removed"))
    t = time.time()
    add_events(home, *({"seq": 2 + i, "time": t, "kind": "race_ended", "race": name, "state": state}
                       for i, (name, state) in enumerate([("lost", "lost"), ("error", "error"), ("stopped", "ended"),
                                                          ("cut", "ended"), ("removed", "removed")])))
    assert fn.poll() == 3
    got = {n["title"]: n["result"] for n in notes(events)}
    assert got == {"lost": "failed", "error": "failed", "cut": "failed"}  # stopped (ended, nothing failed) and removed: none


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


def test_the_watcher_polls_the_notes_beside_the_channels(watcher, events, monkeypatch):
    t = watcher
    monkeypatch.setattr(t.w, "_job_notes", None)
    add_events(t.home / "fleet", end_event(1, "run_started"))
    t.w._fleet_job_notes()
    assert (t.home / "fleet" / "jobnote_cursor.json").exists() and not (t.home / "fleet" / "notify_cursor.json").exists()
    save_run(t.home / "fleet", "r1", elapsed=900)
    add_events(t.home / "fleet", end_event(2, "run_done"))
    t.w._fleet_job_notes()
    assert len(notes(events)) == 1
    # the channels' reader, made now, starts at the last event as before and moves its own cursor only
    reader = N.FleetEventReader(t.home / "fleet")
    assert reader.poll() == []
    add_events(t.home / "fleet", end_event(3, "run_failed", run="r2"))
    assert [e["kind"] for e in reader.poll()] == ["run_failed"]
    save_run(t.home / "fleet", "r2", elapsed=900)
    t.w._fleet_job_notes()
    assert len(notes(events)) == 2
    assert json.loads((t.home / "fleet" / "notify_cursor.json").read_text(encoding="utf-8")) == {"seq": 3}
    assert json.loads((t.home / "fleet" / "jobnote_cursor.json").read_text(encoding="utf-8")) == {"seq": 3}


def test_the_reader_names_default_to_the_channels_files(tmp_path):
    r = N.FleetEventReader(tmp_path)
    assert (r.cursor_file.name, r.lock.path.name) == ("notify_cursor.json", "notify.lock")
    r = N.FleetEventReader(tmp_path, "x.json", "x.lock")
    assert (r.cursor_file.name, r.lock.path.name) == ("x.json", "x.lock")
