"""The run queue of this PC (webui/runqueue.py), its step in the watcher thread, and its places on the Train and Monitor
pages. The trainer and the preparation are fakes that only write a status file; no power action runs."""
import asyncio
import json
import logging
import subprocess
import sys
import threading
import time
import types
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from rulzmusic import power
from rulzmusic.prep import store
from rulzmusic.webui import jobs, prep, queue_card, runqueue, state, watchers
from rulzmusic.webui.runconfig import form_defaults, validate

FAKE = str(Path(__file__).with_name("fake_trainer.py"))


class Env:
    def __init__(self, tmp_path):
        self.tmp, self.app, self.out = tmp_path, tmp_path / "app", tmp_path / "out"
        self.app.mkdir()
        self.ds = tmp_path / "songs"
        self.ds.mkdir()
        (self.ds / "a.mp3").write_bytes(b"a")
        self.modes = {}  # run name -> fake_trainer mode
        self.prep_mode, self.prep_args = "quick", []
        self.open()

    def open(self):
        """A new WebUI process over the same app folder: nothing is remembered but the files."""
        self.st = state.reset()

        def prepare(_dataset, job_dir, options):
            self.prep_args = options
            return [sys.executable, FAKE, str(job_dir), self.prep_mode]

        self.st.jobs = jobs.JobManager(folder=self.app, cwd=self.tmp, command=lambda cfg, job_dir: [
            sys.executable, FAKE, str(job_dir), self.modes.get(Path(job_dir).name, "quick")])
        self.st.prep = jobs.PrepJob(folder=self.app, cwd=self.tmp, command=prepare)
        self.st.link_jobs()
        self.q = self.st.queue
        return self.q

    def cfg(self, name="one", **form):
        errors, cfg = validate({**form_defaults(str(self.out), str(self.ds)), "name": name, **form})
        assert not errors
        return cfg

    def add(self, name="one", mode="quick", **kw):
        self.modes[name] = mode
        return self.q.add(self.cfg(name), **kw)

    def tick(self):
        return self.q.tick(self.st, watchers._running)

    def states(self):
        return {i["name"]: i["state"] for i in self.q.view()["items"]}

    def note(self, name):
        return next(i["note"] for i in self.q.view()["items"] if i["name"] == name)

    def until(self, fn, seconds=20.0):
        end = time.time() + seconds
        while time.time() < end:
            self.tick()
            if fn():
                return
            time.sleep(0.03)
        raise AssertionError(self.q.view())

    def settle(self):
        """Tick until no item is left to start or to watch."""
        self.until(lambda: set(self.states().values()) <= {"done", "failed", "stopped"})


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("RULZMUSIC_POWER_DRY_RUN", "1")
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(tmp_path / "app"))
    e = Env(tmp_path)
    yield e
    for job in (e.st.jobs, e.st.prep):
        job.request_stop()
        if job._proc is not None:
            job._proc.wait(timeout=20)


# ---------------------------------------------------------------- one after another


def test_items_run_in_order_and_never_two_in_one_step(env):
    env.add("one", "wait"), env.add("two")
    step = env.tick()
    assert step["working"] and step["started"]["job_dir"] == str(env.out / "one")
    env.until(lambda: jobs.read_status(env.out / "one") is not None)
    assert env.states() == {"one": "running", "two": "waiting"} and not (env.out / "two").exists()
    (env.out / "one" / "status.json").unlink()
    env.st.jobs._proc.kill()
    env.st.jobs._proc.wait()
    (env.out / "one" / "status.json").write_text('{"state": "done"}', encoding="utf-8")
    step = env.tick()  # sees the end, starts nothing yet, but keeps the PC awake for the next one
    assert env.states() == {"one": "done", "two": "waiting"} and step["working"] and step["started"] is None
    assert env.tick()["started"]["job_dir"] == str(env.out / "two")
    env.settle()
    assert env.states() == {"one": "done", "two": "done"} and not env.q.view()["paused"]
    assert env.tick() == {"working": False, "started": None, "failed": []}


@pytest.mark.parametrize("mode, note", [("fail", "out of memory"), ("crash", "It was cut off before it finished.")])
def test_a_failed_run_is_marked_and_the_next_one_starts(env, mode, note):
    env.add("one", mode), env.add("two")
    env.settle()
    assert env.states() == {"one": "failed", "two": "done"} and env.note("one") == note
    assert not env.q.view()["paused"]


def test_a_look_that_cannot_find_the_process_for_a_moment_does_not_end_the_run(env, monkeypatch):
    env.add("one", "wait")
    env.until(lambda: jobs.read_status(env.out / "one") is not None)
    with monkeypatch.context() as m:
        m.setattr(env.st.jobs, "is_running", lambda: False)  # as when its record is locked by another program
        assert env.tick()["working"]
    assert env.tick()["working"] and env.states() == {"one": "running"}


def test_stop_pauses_the_queue(env):
    env.add("one", "wait"), env.add("two")
    env.until(lambda: jobs.read_status(env.out / "one") is not None)
    assert env.q.is_running(env.out / "one") and not env.q.is_running(env.out / "two")
    assert env.st.jobs.request_stop()
    env.until(lambda: env.states()["one"] == "stopped")
    for _ in range(3):
        env.tick()
    view = env.q.view()
    assert view["paused"] and "You stopped one" in view["note"] and env.states()["two"] == "waiting"
    env.q.resume()
    env.settle()
    assert env.states() == {"one": "stopped", "two": "done"}


def test_stop_pressed_as_the_run_ends_pauses_too(env):
    env.add("one"), env.add("two")
    env.tick()
    env.st.jobs._proc.wait()
    jobs.request_stop(env.out / "one")
    env.tick()
    assert env.states() == {"one": "done", "two": "waiting"} and env.q.view()["paused"]


def test_settings_are_fixed_when_added(env):
    cfg = env.cfg("one", steps=123)
    env.q.add(cfg)
    cfg["train"]["steps"] = 5
    env.settle()
    assert "steps: 123" in (env.out / "one" / "config.yaml").read_text(encoding="utf-8")


def test_wrong_settings_are_refused(env):
    cfg = env.cfg()
    cfg["train"]["steps"] = 0
    with pytest.raises(ValueError, match="steps must be at least 1"):
        env.q.add(cfg)
    with pytest.raises(ValueError, match="Choose what to generate"):
        env.q.add(env.cfg(), prepare=dict.fromkeys(prep.default_form(), False))
    assert env.states() == {}


def test_a_missing_dataset_fails_its_item_and_says_so(env):
    env.add("one"), env.add("two")
    env.ds.rename(env.tmp / "away")
    step = env.tick()
    assert [e["kind"] for e in step["failed"]] == ["run_failed"] and "does not exist" in step["failed"][0]["detail"]
    (env.tmp / "away").rename(env.ds)
    env.settle()
    assert env.states() == {"one": "failed", "two": "done"} and not (env.out / "one").exists()


# ---------------------------------------------------------------- names


def test_no_shared_and_no_overwritten_run_folder(env):
    (env.out / "one").mkdir(parents=True)
    (env.out / "one" / "keep.txt").write_text("mine", encoding="utf-8")
    assert [env.add("one")[0] for _ in range(3)] == ["one-2", "one-3", "one-4"]
    (env.out / "one-3").mkdir()  # taken by a run started by hand in the meantime
    (env.out / "one-3" / "keep.txt").write_text("mine", encoding="utf-8")
    env.settle()
    assert env.states() == {"one-2": "done", "one-5": "done", "one-4": "done"}
    assert "name: one-5" in (env.out / "one-5" / "config.yaml").read_text(encoding="utf-8")
    assert [p.name for p in (env.out / "one-3").iterdir()] == ["keep.txt"]
    assert [p.name for p in (env.out / "one").iterdir()] == ["keep.txt"]


# ---------------------------------------------------------------- waiting


def test_it_waits_for_other_work_and_is_not_marked_failed(env, monkeypatch):
    env.add("one")
    for name in ("jobs", "race", "encoder", "prep", "tryit"):
        with monkeypatch.context() as m:
            m.setattr(getattr(env.st, name), "is_running", lambda: True)
            assert env.tick()["started"] is None
        assert env.states() == {"one": "waiting"} and "running on this PC" in env.q.reason
    env.settle()
    assert env.states() == {"one": "done"}


def test_a_start_by_hand_at_the_same_moment_wins_and_the_item_waits(env, monkeypatch):
    env.add("one")
    env.modes["hand"] = "wait"
    env.st.jobs.start(env.out / "hand", "a: 1\n")
    step = env.q.tick(env.st, lambda: [])  # looked before the start by hand
    assert step == {"working": False, "started": None, "failed": []}
    assert env.states() == {"one": "waiting"} and "already running" in env.q.reason
    env.st.jobs.request_stop()
    env.until(lambda: env.states()["one"] == "done")
    assert not env.q.view()["paused"]  # stopping a run that is not the queue's does not pause it


def test_a_start_that_is_under_way_elsewhere_is_waited_for(env):
    env.add("one", prepare=prep.default_form())
    with env.st.jobs._start_lock():
        env.q.tick(env.st, lambda: [])
    assert env.states() == {"one": "waiting"} and "Another WebUI is starting" in env.q.reason


def test_an_encode_cannot_start_while_another_job_is_being_started(env, tmp_path):
    with env.st.jobs._start_lock(), pytest.raises(jobs.JobBusy):
        env.st.encoder.start(tmp_path / "c.yaml", tmp_path / "e.log")


def test_two_threads_start_an_item_once(env, monkeypatch):
    env.add("one", "wait"), env.add("two", "wait")
    second = runqueue.RunQueue()
    second._seen = True  # another tab's or WebUI's queue over the same file
    started, tried, start = [], [], env.st.jobs.start
    monkeypatch.setattr(env.st.jobs, "start", lambda folder, text: tried.append(folder) or start(folder, text))
    barrier = threading.Barrier(6)

    def running():  # all of them have read the queue, with nothing started, before the first one goes on
        barrier.wait(20)
        return []

    threads = [threading.Thread(target=lambda q=q: started.append(q.tick(env.st, running)["started"]))
               for q in (env.q, second) for _ in range(3)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(started) == 6 and len([s for s in started if s]) == 1
    assert tried == [str(env.out / "one")]  # the queue itself starts one, not only the job's own check
    assert env.states() == {"one": "running", "two": "waiting"}


def test_a_second_webui_that_looked_earlier_starts_nothing(env, monkeypatch):
    env.add("one", "wait"), env.add("two", "wait")
    two = env.q.view()["items"][1]["id"]
    second = runqueue.RunQueue()
    second._seen = True
    tried, start = [], env.st.jobs.start
    monkeypatch.setattr(env.st.jobs, "start", lambda folder, text: tried.append(folder) or start(folder, text))

    def running():  # between the second one's look and its start: "two" is moved up and started by the first
        env.q.move(two, True)
        env.tick()
        return []

    assert second.tick(env.st, running)["started"] is None
    assert tried == [str(env.out / "two")] and env.states() == {"two": "running", "one": "waiting"}


def test_a_change_made_while_an_item_starts_is_not_lost(env, monkeypatch):
    env.add("one")
    second = runqueue.RunQueue()
    second._seen = True
    change = threading.Thread(target=second.pause)

    def start(*a):
        change.start()
        change.join(0.5)  # without the lock it would be saved now, and overwritten below
        raise jobs.JobBusy("busy")

    monkeypatch.setattr(env.st.jobs, "start", start)
    env.tick()
    change.join()
    assert env.q.view()["paused"] and env.states() == {"one": "waiting"}


def render(monkeypatch, status, gpu="abc"):
    """Render on this PC runs on this GPU with this status file."""
    helpers = types.SimpleNamespace(_procs={"7": {}}, gpu_of=lambda i: [gpu], read_status=lambda i: status)
    monkeypatch.setitem(sys.modules, "rulzmusic.webui.fleet_page", types.SimpleNamespace(RENDER_HELPERS=helpers))


@pytest.mark.parametrize("status, waits", [
    (None, True), ({"state": "ready"}, True), ({"state": "rendering"}, True), ({"state": "preparing"}, True),
    ({"state": "connecting", "job": "x"}, True), ({"state": "connecting", "job": ""}, False), ({"state": "idle"}, False)])
def test_it_waits_while_render_on_this_pc_holds_a_gpu(env, monkeypatch, status, waits):
    render(monkeypatch, status)
    env.add("one")
    env.tick()
    assert env.states() == {"one": "waiting" if waits else "running"}
    assert not waits or env.q.reason == "Render on this PC is using a GPU"


@pytest.mark.parametrize("training, rendering, state_", [
    ("abc", "abc", "waiting"), ("def", "abc", "running"), ("", "abc", "waiting"), ("def", "index:0", "waiting")])
def test_the_tick_lets_a_render_on_another_gpu_go_on(env, monkeypatch, training, rendering, state_):
    render(monkeypatch, {"state": "rendering"}, rendering)
    monkeypatch.setattr(env.q, "_training_gpu", lambda: training)  # "": torch could not say
    env.q.set_other_gpu(True)
    env.add("one")
    env.tick()
    assert env.states() == {"one": state_}


def test_the_training_gpu_is_asked_until_it_is_known(env, monkeypatch):
    calls, now = [], 1000.0

    def broken(*a, **k):
        calls.append(a)
        raise subprocess.TimeoutExpired("python", 120)

    monkeypatch.setattr(runqueue.time, "monotonic", lambda: now)
    monkeypatch.setattr(runqueue.subprocess, "run", broken)
    assert env.q._training_gpu() == "" == env.q._training_gpu() and len(calls) == 1  # not at every step
    monkeypatch.setattr(runqueue.subprocess, "run",
                        lambda *a, **k: calls.append(a) or types.SimpleNamespace(stdout="warning\nGPU-ABC-1\n"))
    now += runqueue.ASK_GPU_AGAIN
    assert env.q._training_gpu() == "abc-1" == env.q._training_gpu() and len(calls) == 2


# ---------------------------------------------------------------- prepare first


def record(env, song, **status):
    """What Prepare leaves for a song: every field written, but for those named."""
    audio = env.ds / song
    info = audio.stat()
    fields = {f: {"value": "x", "status": status.get(f, "written")}
              for f in (*store.ANALYSIS_FIELDS, *store.LYRICS_FIELDS, *store.CAPTION_FIELDS)}
    from rulzmusic.prepare import STORE_VERSION, prep_path

    path = prep_path(env.ds, audio)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"version": STORE_VERSION, "audio_size": info.st_size, "audio_mtime_ns": info.st_mtime_ns,
                                "fields": fields}), encoding="utf-8")


def test_prepare_then_train(env):
    record(env, "a.mp3")
    env.add("one", prepare=prep.default_form())
    assert env.tick()["working"] and env.states() == {"one": "preparing"} and not (env.out / "one").exists()
    assert env.prep_args[:2] == ["--lyrics", "auto"] and "--redo" not in env.prep_args
    env.until(lambda: env.states()["one"] == "ready")
    env.settle()
    assert env.states() == {"one": "done"}


def test_songs_that_failed_to_prepare_are_not_trained_on(env):
    record(env, "a.mp3", caption="failed")
    (env.ds / "b.mp3").write_bytes(b"b")  # no record at all
    env.add("one", prepare=prep.default_form())
    env.add("two")
    failed = []
    env.until(lambda: failed.extend(env.tick()["failed"]) or env.states()["one"] == "failed")
    assert "2 songs could not be prepared: a.mp3 (caption), b.mp3 (" in env.note("one")
    assert not (env.out / "one").exists()
    env.settle()
    assert env.states() == {"one": "failed", "two": "done"}


def test_a_failed_preparation_is_reported(env):
    env.prep_mode = "fail"
    env.add("one", prepare=prep.default_form(), train_anyway=True)  # the tick is about single songs
    env.tick()
    env.st.prep._proc.wait()
    assert [(e["kind"], e["run"], e["detail"]) for e in env.tick()["failed"]] == [("run_failed", "one", "out of memory")]
    assert env.states() == {"one": "failed"} and not (env.out / "one").exists()


def test_train_anyway(env):
    record(env, "a.mp3", caption="failed")
    env.add("one", prepare=prep.default_form(), train_anyway=True)
    env.until(lambda: env.states()["one"] == "ready")
    assert env.note("one") == "1 song could not be prepared: a.mp3 (caption). Trained anyway."
    env.settle()
    assert env.states() == {"one": "done"}
    assert env.note("one") == "1 song could not be prepared: a.mp3 (caption). Trained anyway."  # still there afterwards


def test_a_failed_run_keeps_both_reasons(env):
    record(env, "a.mp3", caption="failed")
    env.add("one", "fail", prepare=prep.default_form(), train_anyway=True)
    env.settle()
    assert env.note("one") == "1 song could not be prepared: a.mp3 (caption). Trained anyway. out of memory"


@pytest.mark.parametrize("anyway", [False, True])
def test_songs_added_while_a_prepared_run_waits_are_prepared_first(env, monkeypatch, anyway):
    stamps = (f"stamp{n}" for n in range(9))  # the real ones are a second apart, the watcher's steps two
    monkeypatch.setattr(prep, "utc_stamp", lambda: next(stamps))
    record(env, "a.mp3", **({"caption": "failed"} if anyway else {}))
    env.add("one", prepare=prep.default_form(), train_anyway=anyway)
    env.until(lambda: env.states()["one"] == "ready")
    first = env.q._load()["items"][0]["prep_dir"]
    env.q.pause()
    (env.ds / "b.mp3").write_bytes(b"b")
    env.q.resume()
    env.tick()
    assert env.states() == {"one": "preparing"} and env.q._load()["items"][0]["prep_dir"] != first
    assert not (env.out / "one").exists()
    record(env, "b.mp3")
    env.settle()  # and not prepared over and over for the song that failed
    assert env.states() == {"one": "done"} and bool(env.note("one")) == anyway


def test_a_prepared_run_whose_songs_cannot_be_checked_fails(env, monkeypatch):
    record(env, "a.mp3")
    env.add("one", prepare=prep.default_form())
    env.until(lambda: env.states()["one"] == "ready")

    def refuse(*a):
        raise PermissionError("locked")

    monkeypatch.setattr(prep, "unprepared", refuse)
    env.tick()
    assert env.states() == {"one": "failed"} and "could not be checked: locked" in env.note("one")
    assert not (env.out / "one").exists()


def test_a_stopped_preparation_pauses_the_queue(env):
    env.prep_mode = "wait"
    env.add("one", prepare=prep.default_form()), env.add("two")
    env.until(lambda: jobs.read_status(env.st.prep.current_job_dir() or env.tmp) is not None)
    env.st.prep.request_stop()
    env.until(lambda: env.states()["one"] == "stopped")
    env.tick()
    assert env.q.view()["paused"] and env.states()["two"] == "waiting"


def test_stop_on_the_card_ends_a_preparation_and_pauses_the_queue(env):
    env.prep_mode = "wait"
    env.add("one", prepare=prep.default_form()), env.add("two")
    ids = {i["name"]: i["id"] for i in env.q.view()["items"]}
    env.until(lambda: jobs.read_status(env.st.prep.current_job_dir() or env.tmp) is not None)
    assert [i["stoppable"] for i in env.q.view()["items"]] == [True, False]
    env.q.stop_preparing(ids["one"])
    assert env.q.view()["paused"] and "You stopped one" in env.q.view()["note"]
    env.until(lambda: env.states()["one"] == "stopped")
    for name in ids:
        with pytest.raises(ValueError, match="already ended"):
            env.q.stop_preparing(ids[name])
    assert env.states() == {"one": "stopped", "two": "waiting"}


def test_the_prepare_choices_follow_the_run():
    form = {**prep.default_form(), "duplicates": True}
    got = prep.run_form(form, {"family": "acestep15", "model": {"audio_source": "instrumental", "section_crops": True}})
    assert got["stems"] and got["timing"] and got["lyrics"] and not got["duplicates"] and form["duplicates"]
    got = prep.run_form({"timing": True}, {"family": "stableaudio3", "model": {"audio_source": "mix"}})
    assert not got["lyrics"] and not got["timing"] and not got["stems"] and got["captions"]


# ---------------------------------------------------------------- the file


def test_after_a_restart_it_is_paused_and_keeps_its_list(env):
    env.add("one"), env.add("two")
    env.open()
    assert env.tick()["started"] is None
    view = env.q.view()
    assert view["paused"] and view["note"] == runqueue.RESTARTED and env.states() == {"one": "waiting", "two": "waiting"}
    env.q.resume()
    env.settle()
    assert env.states() == {"one": "done", "two": "done"}


def test_a_run_that_still_trains_after_a_restart_is_taken_over(env):
    env.add("one", "wait")
    env.until(lambda: jobs.read_status(env.out / "one") is not None)
    proc = env.st.jobs._proc
    env.open()
    assert env.add("two") == ("two", True)  # paused, though only the one that trains was left
    assert env.tick()["working"] and env.states() == {"one": "running", "two": "waiting"}
    jobs.request_stop(env.out / "one")
    proc.wait(timeout=20)
    env.until(lambda: env.states()["one"] == "stopped")


@pytest.mark.parametrize("status, state_", [('{"state": "done"}', "done"), ('{"state": "failed", "error": "x"}', "failed"),
                                            ('{"state": "training"}', "failed"), ("{", "failed"), (None, "failed")])
def test_a_run_that_ended_while_the_app_was_closed_is_not_started_again(env, status, state_):
    env.add("one", "wait"), env.add("two")
    env.until(lambda: jobs.read_status(env.out / "one") is not None)
    env.st.jobs._proc.kill()
    env.st.jobs._proc.wait()
    path = env.out / "one" / "status.json"
    path.unlink()
    if status is not None:
        path.write_text(status, encoding="utf-8")
    env.open()
    env.until(lambda: env.states()["one"] == state_)
    env.q.resume()
    env.until(lambda: env.states()["two"] == "done")
    assert env.states()["one"] == state_ and bool(env.note("one")) == (state_ == "failed")
    assert len(list(env.out.iterdir())) == 2


def test_an_app_that_closed_right_before_the_start_does_not_start_it_later(env, monkeypatch):
    env.add("one")

    def die(*a):
        raise KeyboardInterrupt

    monkeypatch.setattr(env.st.jobs, "start", die)
    with pytest.raises(KeyboardInterrupt):
        env.tick()
    env.open()
    env.settle()
    assert env.states() == {"one": "failed"} and "did not start" in env.note("one")


@pytest.mark.parametrize("text", ["{", "[]", '{"version": 99, "items": []}', '{"version": 1, "items": [{"id": "x"}]}'])
def test_a_damaged_file_is_kept_and_the_queue_starts_empty_and_paused(env, text):
    env.q.path.write_text(text, encoding="utf-8")
    env.tick()
    view = env.q.view()
    kept = list(env.app.glob(".webui_queue.json.corrupt-*"))
    assert len(kept) == 1 and kept[0].read_text(encoding="utf-8") == text
    assert view["paused"] and kept[0].name in view["note"] and view["items"] == []
    assert env.add("one") == ("one", True)


def test_a_file_that_cannot_be_read_or_saved_starts_nothing_and_loses_nothing(env, monkeypatch):
    env.add("one")
    before = env.q.path.read_bytes()

    def refuse(*a, **k):
        raise PermissionError("locked")

    for name in ("read", "write"):
        with monkeypatch.context() as m:
            m.setattr(runqueue.statefile, name, refuse)
            assert env.tick()["started"] is None and "locked" in env.q.reason
            with pytest.raises(OSError):
                env.add("two")
        assert env.q.path.read_bytes() == before and not (env.out / "one").exists()
    env.settle()


# ---------------------------------------------------------------- moving and removing


def test_move_remove_and_clear(env):
    env.q.pause()
    for name in ("a", "b", "c"):
        env.add(name)
    ids = {i["name"]: i["id"] for i in env.q.view()["items"]}
    assert [(i["up"], i["down"]) for i in env.q.view()["items"]] == [(False, True), (True, True), (True, False)]
    env.q.move(ids["c"], True)
    env.q.move(ids["a"], True)  # already first
    env.q.move("gone", False)
    assert list(env.states()) == ["a", "c", "b"]
    env.q.move(ids["a"], False)
    env.q.remove(ids["b"])
    env.q.remove("gone")
    assert list(env.states()) == ["c", "a"]
    env.modes["c"] = "wait"
    env.q.resume()
    env.tick()
    with pytest.raises(ValueError, match="stop it first"):
        env.q.remove(ids["c"])
    env.q.move(ids["a"], True)  # never above the one that runs
    assert list(env.states()) == ["c", "a"]
    env.until(lambda: jobs.read_status(env.out / "c") is not None)
    env.st.jobs.request_stop()
    env.until(lambda: env.states()["c"] == "stopped")
    env.q.clear_ended()
    assert env.states() == {"a": "waiting"}


# ---------------------------------------------------------------- the watcher thread


@pytest.fixture
def watch(env, monkeypatch):
    home = env.tmp / "home"
    home.mkdir()
    for name, value in (("_identity", lambda: types.SimpleNamespace(state_home=lambda: home)), ("_awake", False),
                        ("_jobs", {}), ("_baseline", False), ("_loaded", False), ("_action", "nothing"), ("_state", "idle"),
                        ("_seen_busy", False), ("_since", None), ("_last_tick", None), ("_fleet_events", lambda: None)):
        monkeypatch.setattr(watchers, name, value)
    env.events, env.awake, env.fired, env.now = [], [], [], 0
    monkeypatch.setattr(watchers, "post", env.events.append)
    monkeypatch.setattr(watchers, "clock", lambda: env.now)
    monkeypatch.setattr(power, "keep_awake", env.awake.append)
    monkeypatch.setattr(power, "run", lambda *a: env.fired.append(a))
    monkeypatch.setitem(sys.modules, "rulzmusic.power", power)
    return env


def test_every_end_is_reported_and_the_pc_stays_awake_throughout(watch):
    env = watch
    watchers.tick()
    env.add("one", "fail"), env.add("two")
    for _ in range(4):
        watchers.tick()
        if env.st.jobs._proc is not None:
            env.st.jobs._proc.wait()  # each run ends before the next tick
    assert [(e["kind"], e["run"]) for e in env.events] == [("run_failed", "one"), ("run_finished", "two")]
    watchers.tick()
    assert env.states() == {"one": "failed", "two": "done"} and env.awake == [True, False]


def test_an_error_lets_the_pc_sleep_again(watch, monkeypatch):
    env = watch
    env.add("one", "wait")
    watchers.tick()
    assert env.awake == [True]

    def boom(*a):
        raise RuntimeError("bug")

    monkeypatch.setattr(env.q, "tick", boom)
    watchers.tick()
    assert env.awake == [True, False]


def test_the_watcher_thread_releases_the_pc_when_it_ends(watch):
    env = watch
    env.add("one", "wait")
    watchers.start(None)
    end = time.time() + 20
    while not env.awake and time.time() < end:
        time.sleep(0.05)
    watchers.stop()
    assert env.awake == [True, False]


def test_the_power_action_waits_for_the_queue_but_not_for_a_paused_one(watch):
    env = watch
    env.add("one"), env.add("two")

    def run_to(target):
        while env.now < target:
            env.now += 2
            watchers.tick()

    with pytest.MonkeyPatch.context() as m:
        m.setattr(env.st.encoder, "is_running", lambda: True)  # the queue waits for this
        watchers.after_queue_arm("sleep")
        watchers.tick()
    env.q.pause()
    assert watchers.blockers_now() == []
    env.q.resume()
    assert watchers.blockers_now() == ["Queued runs are waiting on this PC"]
    watchers.tick()  # starts the first
    end = time.time() + 20
    while env.states() != {"one": "done", "two": "done"} and time.time() < end:
        watchers.tick()
        assert watchers.after_queue_view()["state"] == ("waiting" if env.q.holds_power() else "settling")
        time.sleep(0.03)
    assert env.fired == []
    run_to(env.now + 160)
    assert env.fired == [("sleep", "")]


def test_keep_awake_calls_windows_only_on_windows(monkeypatch):
    import ctypes

    calls = []
    kernel = types.SimpleNamespace(SetThreadExecutionState=lambda f: calls.append(f.value) or 1)
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(kernel32=kernel), raising=False)
    power.keep_awake(True, platform="linux")
    assert calls == []
    power.keep_awake(True, platform="win32")
    power.keep_awake(False, platform="win32")
    assert calls == [0x80000001, 0x80000000]


# ---------------------------------------------------------------- the pages


def test_queue_line():
    view = {"paused": False, "note": "", "reason": "", "items": []}
    item = {"name": "one", "state": "waiting"}
    line = queue_card.queue_line
    assert line(view).startswith("Nothing is waiting.")
    assert line({**view, "paused": True}) == "The queue is paused. Press Resume to go on."
    assert line({**view, "items": [item]}) == "The next run starts in a moment."
    assert line({**view, "items": [item], "reason": "A race is running on this PC"}) == \
        "Waiting: A race is running on this PC."
    assert line({**view, "items": [{**item, "state": "running"}]}) == "Training one."


pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402


@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def simulate():
    async with user_simulation(main_file=Path(__file__).with_name("webui_sim_main.py")) as user:
        if not hasattr(core.app.config, "reconnect_timeout"):
            core.app.config.reconnect_timeout = 3.0
        yield user


async def wait_until(fn, seconds=15.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        await asyncio.sleep(0.05)
    return False


@pytest.mark.anyio
async def test_add_on_the_train_page_while_a_run_trains_then_use_the_card(env, monkeypatch, caplog):
    caplog.set_level(logging.ERROR)
    monkeypatch.delenv("VAST_INSTANCE", raising=False)
    monkeypatch.delenv("CONTAINER_ID", raising=False)
    env.modes["hand"] = "wait"
    env.st.jobs.start(env.out / "hand", "a: 1\n")
    env.st.form.update(dataset=str(env.ds), output_root=str(env.out), name="one")
    async with simulate() as user:
        await user.open("/train")
        user.find(marker="add-to-queue").click()
        assert await wait_until(lambda: env.states() == {"one": "waiting"})
        user.find(marker="queue-prepare").click()
        user.find(marker="queue-anyway").click()
        user.find(marker="add-to-queue").click()
        assert await wait_until(lambda: env.states() == {"one": "waiting", "one-2": "waiting"})
        items = json.loads(env.q.path.read_text(encoding="utf-8"))["items"]
        assert items[0]["prepare"] is None and items[1]["prepare"]["lyrics"] and items[1]["train_anyway"]
        env.tick()
        await user.open("/monitor")
        await user.should_see("Waiting: Training is running on this PC.", retries=40)
        user.find(marker="queue-up-one-2").click()
        assert await wait_until(lambda: list(env.states()) == ["one-2", "one"])
        user.find(marker="queue-pause").click()
        await user.should_see("The queue is paused. Press Resume to go on.", retries=40)
        user.find(marker="queue-pause").click()
        assert await wait_until(lambda: not env.q.view()["paused"])
        user.find(marker="queue-remove-one-2").click()
        await user.should_see("Remove one-2 from the queue?", retries=40)
        user.find(marker="confirm-ok").click()
        assert await wait_until(lambda: list(env.states()) == ["one"])
        user.find(marker="queue-other-gpu").click()
        assert await wait_until(lambda: env.q.view()["other_gpu"])
        user.find(kind=ui.button, content="Stop").click()  # the run started by hand: not the queue's
        await user.should_see("Stop this run?", retries=40)
        await user.should_not_see("The run queue is paused")
    assert not [r for r in caplog.records if r.levelname == "ERROR"]


@pytest.mark.anyio
async def test_stop_a_preparation_on_the_monitor(env, monkeypatch):
    monkeypatch.delenv("VAST_INSTANCE", raising=False)
    monkeypatch.delenv("CONTAINER_ID", raising=False)
    env.prep_mode = "wait"
    env.add("one", prepare=prep.default_form())
    env.until(lambda: jobs.read_status(env.st.prep.current_job_dir() or env.tmp) is not None)
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see(marker="queue-stop-one", retries=40)
        user.find(marker="queue-stop-one").click()
        await user.should_see("Stop preparing?", retries=40)
        user.find(kind=ui.button, content="Stop preparing").click()
        assert await wait_until(lambda: env.q.view()["paused"])
    env.until(lambda: env.states()["one"] == "stopped")


@pytest.mark.anyio
async def test_no_queue_on_a_rented_instance(env, monkeypatch):
    monkeypatch.setenv("VAST_INSTANCE", "1")
    async with simulate() as user:
        await user.open("/train")
        await user.should_see("Start training")
        await user.should_not_see("Add to the queue")
        await user.open("/monitor")
        await user.should_see("Earlier runs")
        await user.should_not_see("Run queue")
