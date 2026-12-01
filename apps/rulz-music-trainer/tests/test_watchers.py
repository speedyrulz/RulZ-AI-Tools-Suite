"""rulzmusic/webui/watchers.py: blockers, the "when all work is done" countdown and the run notifications. Every power
action is a fake (RULZMUSIC_POWER_DRY_RUN=1 as well): no real sleep, shutdown or command ever runs."""
import importlib
import json
import os
import sys
import types

import pytest

import rulzmusic


@pytest.fixture
def watcher(monkeypatch, tmp_path):
    monkeypatch.setenv("RULZMUSIC_POWER_DRY_RUN", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(tmp_path))
    from rulzmusic.webui import state, watchers
    monkeypatch.setattr(state, "_state", None)  # a fresh AppState on the temp app folder
    w = importlib.reload(watchers)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(w, "app_dir", lambda: tmp_path)
    monkeypatch.setattr(w, "_identity", lambda: types.SimpleNamespace(state_home=lambda: home))
    monkeypatch.setattr(w, "rented_now", lambda: (2, 0.5))
    real_local_events = w._local_events
    monkeypatch.setattr(w, "_local_events", lambda: None)
    monkeypatch.setattr(w, "_fleet_events", lambda: None)
    now = [0]
    monkeypatch.setattr(w, "clock", lambda: now[0])
    events = []
    monkeypatch.setattr(w, "post", events.append)
    calls = []

    def run(action, command=""):
        calls.append((action, command, json.loads((tmp_path / ".webui_after_queue.json").read_text(encoding="utf-8"))))

    fake = types.SimpleNamespace(run=run)
    # Both: sys.modules and the package attribute (a real rulzmusic.power imported earlier sets the attribute).
    monkeypatch.setitem(sys.modules, "rulzmusic.power", fake)
    monkeypatch.setattr(rulzmusic, "power", fake, raising=False)
    return types.SimpleNamespace(w=w, now=now, events=events, path=tmp_path, home=home, calls=calls,
                                 local_events=real_local_events)


def run_to(t, target, step=2):
    """Tick every `step` seconds up to `target` (gaps over 10 s count as a sleep of the PC)."""
    while t.now[0] < target:
        t.now[0] = min(t.now[0] + step, target)
        t.w.tick()


def busy_switch(t, monkeypatch, start=True):
    busy = [start]
    monkeypatch.setattr(t.w, "blockers_now", lambda: ["busy"] if busy[0] else [])
    return busy


def to_counting(t, monkeypatch, action="sleep", command=""):
    busy = busy_switch(t, monkeypatch)
    t.w.after_queue_arm(action, command)
    t.w.tick()
    busy[0] = False
    t.w.tick()
    run_to(t, 90)
    assert t.w.after_queue_view()["state"] == "counting"
    return busy


def test_full_countdown_and_reset_before_power(watcher, monkeypatch):
    t = watcher
    busy = busy_switch(t, monkeypatch)
    t.w.after_queue_arm("command", "hello")
    t.w.tick()
    busy[0] = False
    t.w.tick()
    assert t.w.after_queue_view()["state"] == "settling"
    run_to(t, 90)
    assert t.w.after_queue_view()["seconds_left"] == 60
    run_to(t, 148)
    assert t.calls == []
    run_to(t, 150)
    t.w.tick()
    assert t.calls == [("command", "hello", {"action": "nothing", "command": ""})]
    assert [e["kind"] for e in t.events] == ["all_done", "after_queue"]


def test_watchers_takes_power_from_sys_modules(watcher, monkeypatch):
    """`from rulzmusic import power` takes the package attribute first (the real module once test_power imported it);
    watchers must take sys.modules. Here the attribute holds the fixture's fake and sys.modules another one."""
    t = watcher
    seen = []
    monkeypatch.setitem(sys.modules, "rulzmusic.power", types.SimpleNamespace(run=lambda a, c="": seen.append(a)))
    to_counting(t, monkeypatch)
    run_to(t, 150)
    assert seen == ["sleep"] and t.calls == []


def test_pause_and_restart(watcher, monkeypatch):
    t = watcher
    busy = busy_switch(t, monkeypatch)
    t.w.after_queue_arm("sleep")
    t.w.tick()
    busy[0] = False
    t.w.tick()
    run_to(t, 90)
    busy[0] = True
    t.w.tick()
    assert t.w.after_queue_view()["state"] == "waiting"
    run_to(t, 98)
    busy[0] = False
    run_to(t, 100)  # settling starts again at 100
    run_to(t, 189)
    assert t.w.after_queue_view()["state"] == "settling"
    run_to(t, 190)
    assert t.w.after_queue_view()["state"] == "counting"
    assert t.calls == []


def test_blocker_at_the_last_recheck_pauses_and_does_not_fire(watcher, monkeypatch):
    t = watcher
    to_counting(t, monkeypatch)
    run_to(t, 148)
    answers = [[], ["late work"]]  # the tick's own read is clear; the re-check right before firing is not
    monkeypatch.setattr(t.w, "blockers_now", lambda: answers.pop(0) if answers else [])
    t.now[0] = 150
    t.w.tick()
    view = t.w.after_queue_view()
    assert t.calls == [] and view["armed"] and view["state"] == "waiting"
    assert json.loads((t.path / ".webui_after_queue.json").read_text(encoding="utf-8"))["action"] == "sleep"
    run_to(t, 152)
    assert t.w.after_queue_view()["state"] == "settling"


@pytest.mark.parametrize("method", ["after_queue_cancel", "after_queue_disarm"])
def test_disarm(watcher, monkeypatch, method):
    t = watcher
    monkeypatch.setattr(t.w, "blockers_now", lambda: [])
    t.w.after_queue_arm("shutdown")
    getattr(t.w, method)()
    assert not t.w.after_queue_view()["armed"]
    assert json.loads((t.path / ".webui_after_queue.json").read_text(encoding="utf-8"))["action"] == "nothing"


@pytest.mark.parametrize("saved", ['{"action":"nothing","command":""}', '{"action":"shutdown","command":""}', "{"])
def test_file_changed_by_another_process_does_not_fire(watcher, monkeypatch, saved):
    t = watcher
    to_counting(t, monkeypatch)
    run_to(t, 140)
    (t.path / ".webui_after_queue.json").write_text(saved, encoding="utf-8")
    run_to(t, 160)
    view = t.w.after_queue_view()
    assert t.calls == [] and not view["armed"] and view["state"] == "idle"
    assert (t.path / ".webui_after_queue.json").read_text(encoding="utf-8") == saved  # left as the other side wrote it


def test_saved_action_waits_for_work(watcher, monkeypatch):
    t = watcher
    (t.path / ".webui_after_queue.json").write_text('{"action":"sleep","command":""}', encoding="utf-8")
    monkeypatch.setattr(t.w, "blockers_now", lambda: [])
    run_to(t, 500)
    assert t.w.after_queue_view()["state"] == "waiting"
    assert t.w.after_queue_view()["blockers"] == []  # the card says the action waits for the next work
    assert t.calls == []


def test_start_with_a_saved_action_waits_for_busy(watcher, monkeypatch):
    t = watcher
    (t.path / ".webui_after_queue.json").write_text('{"action":"shutdown","command":""}', encoding="utf-8")
    busy = busy_switch(t, monkeypatch, start=False)
    t.w.start(None)
    try:
        assert t.w.after_queue_view()["armed"]
    finally:
        t.w.stop()
    run_to(t, 400)
    assert t.w.after_queue_view()["state"] == "waiting" and t.calls == []
    busy[0] = True
    t.w.tick()
    busy[0] = False
    run_to(t, 402)
    assert t.w.after_queue_view()["state"] == "settling"


def test_power_error_stays_disarmed(watcher, monkeypatch):
    t = watcher

    def fail(*args):
        raise RuntimeError("failed")

    fake = types.SimpleNamespace(run=fail)
    monkeypatch.setitem(sys.modules, "rulzmusic.power", fake)
    monkeypatch.setattr(rulzmusic, "power", fake, raising=False)
    to_counting(t, monkeypatch)
    run_to(t, 150)
    assert not t.w.after_queue_view()["armed"]


def test_suspend_gap_restarts_the_phase(watcher, monkeypatch):
    t = watcher
    busy = busy_switch(t, monkeypatch)
    t.w.after_queue_arm("sleep")
    t.w.tick()
    busy[0] = False
    t.w.tick()
    run_to(t, 80)
    t.now[0] = 200  # the PC slept for two minutes during settling
    t.w.tick()
    assert t.w.after_queue_view()["state"] == "settling"
    run_to(t, 288)
    assert t.w.after_queue_view()["state"] == "settling" and t.events == []
    run_to(t, 290)
    assert t.w.after_queue_view()["state"] == "counting"
    assert [e["kind"] for e in t.events] == ["all_done", "after_queue"]  # the all_done timer restarted too
    run_to(t, 330)
    t.now[0] = 1000  # asleep during the countdown
    t.w.tick()
    assert t.w.after_queue_view()["seconds_left"] == 60 and t.calls == []
    assert [e["kind"] for e in t.events] == ["all_done", "after_queue", "after_queue"]
    run_to(t, 1058)
    assert t.calls == []
    run_to(t, 1060)
    assert [c[0] for c in t.calls] == ["sleep"]


def test_view_uses_the_last_tick(watcher, monkeypatch):
    t = watcher
    count = [0]

    def blockers():
        count[0] += 1
        return ["x"]

    monkeypatch.setattr(t.w, "blockers_now", blockers)
    assert t.w.after_queue_view()["blockers"] == ["x"] and count[0] == 1  # no tick yet: computed once
    t.w.after_queue_view()
    assert count[0] == 1
    t.w.tick()
    assert count[0] == 2
    for _ in range(3):
        assert t.w.after_queue_view()["blockers"] == ["x"]
    assert count[0] == 2


def test_sources_unreadable_are_blockers(watcher, monkeypatch):
    t = watcher

    def fail():
        raise ValueError()

    for name in ("_local", "_fleet", "_sends", "_render"):
        monkeypatch.setattr(t.w, name, fail)
    result = t.w.blockers_now()
    assert len(result) == 5
    assert all(s.startswith("Could not read") for s in result)
    t.w.tick()


def test_local_and_fleet_file_sources(watcher):
    t = watcher
    home = t.home / "fleet"
    home.mkdir()
    assert t.w._fleet()[0] == []
    (home / "state.json").write_text('{"queue":{"waiting":[{}],"active":[]}}', encoding="utf-8")
    assert t.w._fleet()[0]
    (home / "state.json").write_text('{', encoding="utf-8")
    with pytest.raises(ValueError):
        t.w._fleet()
    assert t.w._sends() == []
    (t.home / "sends.json").write_text('{"sends":[{"state":"running"}]}', encoding="utf-8")
    assert t.w._sends()


@pytest.mark.parametrize("name", ["stops", "pending_stops"])
def test_pending_stops_block(watcher, name):
    t = watcher
    sends = t.home / "sends.json"
    sends.write_text(json.dumps({"sends": [{"state": "done"}], name: []}), encoding="utf-8")
    assert t.w._sends() == []
    sends.write_text(json.dumps({"sends": [{"state": "done"}], name: [{"instance": 7}]}), encoding="utf-8")
    assert t.w._sends() == ["An instance stop or destroy is still pending"]
    for bad in ("x", ["x"]):
        sends.write_text(json.dumps({"sends": [], name: bad}), encoding="utf-8")
        with pytest.raises(ValueError):
            t.w._sends()
    assert "Could not read sends" in t.w.blockers_now()


def test_downloads(watcher):
    t = watcher
    assert not t.w._downloads({}, [])
    assert t.w._downloads({}, [{"final_pull": True}])
    assert not t.w._downloads({}, [{"final_pull": True, "pull_fails": 5}])
    home = t.home / "fleet"
    home.mkdir()
    (home / "downloads.json").write_text('{"x":{"state":"going"}}', encoding="utf-8")
    assert t.w._downloads({}, [])


# ---------------------------------------------------------------- local job records (real files, real processes)

psutil = pytest.importorskip("psutil")
ME = os.getpid()
ALIVE = psutil.Process(ME).create_time()
DEAD = ALIVE - 1000  # this process id with another start time: process_alive() says gone


def record(t, name, job_dir, create_time, started=1.0):
    t.path.joinpath(name).write_text(json.dumps({"pid": ME, "job_dir": str(job_dir), "started": started,
                                                 "create_time": create_time}), encoding="utf-8")


def race_dir(t, runs, state="training"):
    folder = t.path / "out" / "myrace"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "race.json").write_text(json.dumps({"name": "myrace", "state": state, "runs": runs}), encoding="utf-8")
    return folder


def run_dir(t, state=None):
    folder = t.path / "out" / "run1"
    folder.mkdir(parents=True, exist_ok=True)
    if state is not None:
        (folder / "status.json").write_text(json.dumps({"state": state}), encoding="utf-8")
    return folder


def test_local_reads_real_records(watcher):
    t = watcher
    assert t.w._local() == []
    record(t, ".webui_job.json", run_dir(t), ALIVE)
    assert t.w._local() == ["Training is running on this PC"]
    record(t, ".webui_job.json", run_dir(t), DEAD)
    assert t.w._local() == []


def test_race_child_alive_with_dead_runner_blocks(watcher):
    t = watcher
    folder = race_dir(t, [{"name": "a", "state": "done", "pid": None},
                          {"name": "b", "state": "running", "pid": ME, "create_time": ALIVE}])
    record(t, ".webui_race_job.json", folder, DEAD)
    assert t.w._local() == ["A race is running on this PC"]
    race_dir(t, [{"name": "b", "state": "running", "pid": ME, "create_time": DEAD}])
    assert t.w._local() == []


@pytest.mark.parametrize("text", ["{", '{"runs": 3}', '{"runs": ["x"]}', "[]"])
def test_damaged_race_json_blocks(watcher, text):
    t = watcher
    folder = race_dir(t, [])
    (folder / "race.json").write_text(text, encoding="utf-8")
    record(t, ".webui_race_job.json", folder, DEAD)
    with pytest.raises(ValueError):
        t.w._local()
    assert "Could not read local jobs" in t.w.blockers_now()


def test_run_events_baseline_and_once(watcher):
    t = watcher
    folder = run_dir(t, "training")
    record(t, ".webui_job.json", folder, ALIVE)
    t.local_events()  # baseline: nothing
    assert t.events == []
    t.local_events()
    assert t.events == []
    (folder / "status.json").write_text('{"state": "done"}', encoding="utf-8")
    record(t, ".webui_job.json", folder, DEAD)
    t.local_events()
    t.local_events()
    assert t.events == [{"kind": "run_finished", "run": "run1", "folder": str(folder), "detail": "done"}]


def test_finished_at_baseline_posts_nothing(watcher):
    t = watcher
    record(t, ".webui_job.json", run_dir(t, "done"), DEAD)
    t.local_events()
    t.local_events()
    assert t.events == []


def test_race_event_lists_each_run(watcher):
    t = watcher
    runs = [{"name": "a", "state": "done"}, {"name": "b", "state": "running", "pid": ME, "create_time": ALIVE}]
    folder = race_dir(t, runs)
    record(t, ".webui_race_job.json", folder, DEAD)
    t.local_events()
    race_dir(t, [{"name": "a", "state": "done"}, {"name": "b", "state": "failed"}], state="done")
    t.local_events()
    assert len(t.events) == 1
    assert t.events[0]["kind"] == "run_finished" and t.events[0]["run"] == "myrace"
    assert t.events[0]["runs"] == [{"run": "a", "result": "done"}, {"run": "b", "result": "failed"}]


def test_transient_read_failure_posts_once_and_spares_the_other_job(watcher):
    t = watcher
    train = run_dir(t, "training")
    record(t, ".webui_job.json", train, ALIVE)
    race = race_dir(t, [])
    record(t, ".webui_race_job.json", race, ALIVE)
    t.local_events()
    (train / "status.json").write_text('{"state": "stopped"}', encoding="utf-8")
    record(t, ".webui_job.json", train, DEAD)
    (race / "race.json").write_text("{", encoding="utf-8")  # half-written as the runner ends
    record(t, ".webui_race_job.json", race, DEAD)
    t.local_events()
    assert [e["kind"] for e in t.events] == ["run_stopped"]  # the race failed to read, training still posted
    race_dir(t, [{"name": "a", "state": "done"}], state="done")
    t.local_events()
    t.local_events()
    assert [(e["kind"], e["run"]) for e in t.events] == [("run_stopped", "run1"), ("run_finished", "myrace")]


def test_baseline_set_even_when_a_job_fails(watcher, monkeypatch):
    t = watcher
    from rulzmusic.webui import state
    st = state.get()

    def boom():
        raise OSError("gone")

    monkeypatch.setattr(st.race, "record", boom)
    folder = run_dir(t, "training")
    record(t, ".webui_job.json", folder, ALIVE)
    t.local_events()
    assert t.w._baseline
    (folder / "status.json").write_text('{"state": "failed"}', encoding="utf-8")
    record(t, ".webui_job.json", folder, DEAD)
    t.local_events()
    assert [e["kind"] for e in t.events] == ["run_failed"]
