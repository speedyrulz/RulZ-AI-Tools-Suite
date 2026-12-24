"""Automatic test when a run ends (rulztrainer/autotest.py and the hook in webui's queue loop): the order in the queue,
a busy GPU, a restarted WebUI, a stopped test, a test that cannot start, and the after-queue action that waits; then
which runs and saves are tested, and what the message says. No GPU, no process and no network: the runs and the tests
are files, and the tester's launch is a fake."""
import json
import os
import struct
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from rulztrainer import autotest, loratest, notify, power
from rulztrainer.config import TrainConfig
from rulztrainer.train_queue import TrainQueue

pytest.importorskip("nicegui")
import webui  # noqa: E402


def lora(path: Path, data: bytes, meta: str = "", **more) -> Path:
    """A file shaped like a .safetensors: the header's length, the header, the weights."""
    head = json.dumps({"__metadata__": {"note": meta, **more}, "a": {"dtype": "U8", "shape": [len(data)],
                                                              "data_offsets": [0, len(data)]}}).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + data)
    return path


@pytest.fixture
def ui(tmp_path, monkeypatch):
    """The queue loop's ticks over a folder of their own. `ui.run(job)` starts a stand-in run, `ui.end()` ends it,
    `ui.loop()` is one turn of the loop; `ui.started` the queued runs that started, `ui.launched` the test folders."""
    from rulztrainer import modelstore

    w = SimpleNamespace(root=tmp_path, out=tmp_path / "output", started=[], launched=[], sent=[], pid=None, next_pid=100,
                        clock=[1000.0], busy={}, sf=None, launch_error=None, dead=set(), action=None, ran=[])
    w.out.mkdir()
    w.settings = tmp_path / ".rulz_settings.json"
    w.queue = TrainQueue(w.out / "_queue.json")
    w.after = power.AfterQueue(now=lambda: w.clock[0])

    def start_queued(entry):
        assert webui.lt_live_test() is None, "a queued run started beside a live test"
        w.started.append(entry["job_name"])
        w.run(entry["job_name"])
        return True, "Started"

    def launch(test_dir, base=None):
        if w.launch_error is not None:
            raise w.launch_error
        w.launched.append(Path(test_dir))
        w.state("rendering")
        return 1

    def fresh():
        """What a WebUI that has just started knows: only the files."""
        monkeypatch.setattr(webui, "AUTO_TESTS", autotest.AutoTests(w.out / "_autotests.json", now=lambda: w.clock[0]))
        monkeypatch.setattr(webui.JOB, "watched", {}, raising=False)
        monkeypatch.setitem(webui._queue_empty, "was", None)

    for name, value in (("ROOT", tmp_path), ("SETTINGS_FILE", w.settings), ("QUEUE", w.queue), ("VAST_INSTANCE", None),
                        ("AFTER_QUEUE", w.after), ("_running", lambda: w.pid is not None), ("_job_pid", lambda: w.pid),
                        ("reattach_job", lambda *a: None), ("_process_created", lambda pid: 5.0 if pid == w.pid else None),
                        ("_start_queued", start_queued), ("sf_holder_text", lambda: w.sf),
                        ("lt_local_busy", lambda gpus, intruders=None: dict(w.busy)), ("lt_launch", launch),
                        ("slow_notify", lambda: None), ("notify_post", lambda e, **k: w.sent.append(e)),
                        ("run_media", lambda *a: {}), ("_RENDER_HELPERS", None), ("vastui", None),
                        ("pc_downloads", lambda: 0),
                        ("fleet", lambda: (_ for _ in ()).throw(OSError("no fleet")))):
        monkeypatch.setattr(webui, name, value)
    monkeypatch.setattr(webui.scoreruns, "holder", lambda root: None)
    monkeypatch.setattr(webui.rulz_power, "run", lambda action, *a, **k: (w.ran.append(action), (True, action))[1])
    monkeypatch.setattr(webui.rulz_jobnotes, "post_local_end", lambda *a: None)
    monkeypatch.setattr(webui.JOB, "job_dir", None)
    monkeypatch.setattr(webui.JOB, "proc", None)
    monkeypatch.setattr(webui.JOB, "killed_pids", set())
    monkeypatch.setattr(modelstore, "LOCK_FILE", tmp_path / "_model_cleanup.lock")
    fresh()

    def job(name, saves=("final", "best", 500, 1000), **config):
        d = w.out / name
        d.mkdir(exist_ok=True)
        cfg = {"job_name": name, "model_arch": "flux", "model_path": "m", "steps": 1500, "trigger_word": "zxq",
               "probe_face_prompt": "zxq, headshot", "probe_body_prompt": "zxq, full body", **config}
        TrainConfig.from_dict(cfg).save(d / "config.yaml")
        for i, s in enumerate(saves):
            tag = {"final": "", "best": "_best"}.get(s, f"_{s:06d}" if isinstance(s, int) else s)
            lora(d / f"{name}{tag}.safetensors", bytes([i]) * 64)
        return d

    def run(name, **kw):
        if not (w.out / name / "config.yaml").exists():
            job(name, **kw)
        w.next_pid += 1
        w.pid = w.next_pid
        webui.JOB.job_dir = w.out / name
        (w.out / name / "status.json").write_text(json.dumps({"step": 1, "total": 1500}))

    def end(status=None, stop=False, killed=False):
        d = webui.JOB.job_dir
        st = {"step": 1500, "total": 1500, "done": True, "stage": "finished"} if status is None else status
        (d / "status.json").write_text(json.dumps(st))
        if stop:
            (d / "STOP").write_text("stop\n")
        if killed:
            webui.JOB.killed_pids.add(w.pid)
        w.pid = None

    def state(value, **more):
        d = w.launched[-1]
        old = json.loads((d / "status.json").read_text())
        (d / "status.json").write_text(json.dumps({**old, "state": value, "pid": os.getpid(), "pid_created": None,
                                                   **more}))

    def results(winner=(0, 0.8, 61.24), **more):
        spec = json.loads((w.launched[-1] / "spec.json").read_text())
        win = None if winner is None else {"contestant": f"c{winner[0] + 1}", "strength": winner[1],
                                           "combined": winner[2]}
        (w.launched[-1] / "results.json").write_text(json.dumps(
            {"contestants": [{"id": c["id"], "label": c["label"]} for c in spec["contestants"]], "winner": win,
             "complete": True, "suggested": None, **more}))
        state("done")

    def loop():
        """One turn of queue_loop, in its order."""
        w.clock[0] += 3
        webui.autotest_tick()
        webui.queue_tick()
        webui.after_queue_tick()

    def loops(n=3):
        for _ in range(n):
            loop()

    def queued(*names):
        for n in names:
            job(n)
            w.queue.add({"job_name": n, "steps": 1500})

    def kinds():
        return [e["kind"] for e in w.sent]

    autotest.save(w.settings, True)
    for name, value in list(locals().items()):
        if callable(value) and name in ("job", "run", "end", "state", "results", "loop", "loops", "queued", "kinds",
                                        "fresh"):
            setattr(w, name, value)
    return w


def trained(ui, name="a", **kw):
    """A run that the loop saw going, and that has just ended."""
    end = {k: kw.pop(k) for k in ("status", "stop", "killed") if k in kw}
    ui.run(name, **kw)
    ui.loop()
    ui.end(**end)


# ---------------------------------------------------------------- the queue's order

def test_the_test_runs_before_the_next_queued_run(ui):
    ui.queued("b", "c")
    trained(ui)
    ui.loops(4)
    assert len(ui.launched) == 1 and ui.started == []  # the test goes, the queue waits
    spec = json.loads((ui.launched[0] / "spec.json").read_text())
    assert [c["label"] for c in spec["contestants"]] == ["best", "final", "step 1,000", "step 500"]
    assert spec["strengths"] == [0.0, 0.8, 1.0, 1.2] and spec["without_once"] is True and spec["devices"] == ["cuda:0"]
    assert spec["prompts"] == ["zxq, headshot", "zxq, full body"] and spec["prompt_kinds"] == ["face", "body"]
    assert len(spec["seeds"]) == 2 and loratest.validate(spec, ui.root).total == 52
    ui.results()
    ui.loops(2)
    assert ui.started == ["b"]
    assert ui.kinds() == ["run_finished", "test_finished"]  # (told before the next run starts)
    assert "Winner: the best save at strength 0.80 (combined 61.2)" in ui.sent[-1]["message"]
    ui.end()
    ui.loops(4)
    assert len(ui.launched) == 2 and ui.started == ["b"]  # b is tested as well, before c
    ui.results()
    ui.loops(2)
    assert ui.started == ["b", "c"]


def test_no_moment_between_the_run_and_its_test_looks_free(ui):
    """Whatever is asked between two ticks, the PC has work: nothing may start, sleep or shut down in the gap."""
    ui.after.configure("shutdown")
    trained(ui)
    webui.queue_tick()
    assert ui.launched == [] and webui.lt_live_test() is None
    assert webui.after_queue_blockers() == ["1 automatic LoRA test is waiting to start"]
    assert not ui.after.counting() and "queue_empty" not in ui.kinds()
    webui.autotest_tick()
    assert webui.after_queue_blockers() == ["a LoRA test is running"]


def test_a_run_started_by_hand_goes_first_and_both_are_tested(ui):
    trained(ui)
    webui.queue_tick()
    ui.run("b")
    ui.clock[0] += autotest.START_LIMIT * 3  # (a long run: the wait for it is not held against the test)
    ui.loops(3)
    ui.clock[0] += autotest.START_LIMIT * 3
    ui.loops(3)
    assert ui.launched == []
    ui.end()
    ui.loops(3)
    assert len(ui.launched) == 1 and webui.AUTO_TESTS.waiting() == ["b"]
    ui.clock[0] += autotest.START_LIMIT * 3  # (nor the first test's own time)
    ui.loops(2)
    ui.results()
    ui.loops(2)
    assert [json.loads((d / "spec.json").read_text())["name"] for d in ui.launched] == \
        ["Automatic test: a", "Automatic test: b"]


def test_a_waiting_test_does_not_stand_in_the_way_of_out_of_memory_recovery(ui, monkeypatch):
    """A run started by hand ran out of memory while the test of the run before it waits: the queue's tick deals with
    that end first (recover_after_oom leaves the run stopped beside a live test)."""
    def recover(job_dir, code, killed):
        assert webui.lt_live_test() is None, "the test started before the run's end was dealt with"
        ui.run("b")
        return "b: out of GPU memory at step 5; started again, same settings"

    trained(ui)
    webui.queue_tick()
    ui.run("b")
    ui.loops(2)
    monkeypatch.setattr(webui, "recover_after_oom", recover)
    ui.end(status={"step": 5, "error": "CUDA out of memory"})
    ui.loops(2)
    assert ui.pid is not None and ui.launched == [] and webui.AUTO_TESTS.waiting() == ["a"]
    monkeypatch.setattr(webui, "recover_after_oom", lambda *a: None)
    ui.end()
    ui.loops(2)
    assert len(ui.launched) == 1


def test_a_run_that_dies_as_the_test_starts_is_dealt_with_first(ui, monkeypatch):
    """The same, asked again under the start lock: the run was started, seen and gone since the first look."""
    real = webui.lt_form_spec

    def slow(*a, **k):
        webui.JOB.watched.update(pid=555, job_dir=ui.out / "a")
        return real(*a, **k)

    trained(ui)
    webui.queue_tick()
    monkeypatch.setattr(webui, "lt_form_spec", slow)
    webui.autotest_tick()
    assert ui.launched == [] and webui.AUTO_TESTS.waiting() == ["a"]
    monkeypatch.setattr(webui, "lt_form_spec", real)
    ui.loops(3)
    assert len(ui.launched) == 1


def test_a_run_that_ended_as_another_started_is_tested_too(ui):
    ui.run("a")
    ui.loop()
    ui.end()
    ui.run("b")
    ui.loop()
    assert webui.AUTO_TESTS.waiting() == ["a"]


# ---------------------------------------------------------------- a busy GPU

@pytest.mark.parametrize("what", ["scoring", "an intruder run", "a test by hand", "a model deletion"])
def test_a_busy_gpu_keeps_the_test_waiting(ui, monkeypatch, what):
    ui.queued("b")
    if what == "scoring":
        ui.sf = "a Score sample folders run uses it"
    elif what == "an intruder run":
        ui.busy = {"cuda:0": "an intruder reduction run uses it"}
    elif what == "a test by hand":
        d = ui.out / "_tests" / "t20261224-100000-abcd"
        d.mkdir(parents=True)
        (d / "status.json").write_text(json.dumps({"state": "rendering", "pid": os.getpid()}))
    else:
        from rulztrainer import modelstore

        real = modelstore.start_guard

        def refuse(wait=0):
            raise modelstore.CleanupBusy("models are being deleted")
    trained(ui)
    webui.queue_tick()  # (the end is seen; with a deletion going the queue's own tick would wait as well)
    if what == "a model deletion":
        monkeypatch.setattr(modelstore, "start_guard", refuse)
    ui.loops(5)
    assert ui.launched == [] and ui.started == [] and webui.AUTO_TESTS.waiting() == ["a"]
    assert "test_failed" not in ui.kinds()
    ui.sf, ui.busy = None, {}
    if what == "a test by hand":
        (d / "status.json").write_text(json.dumps({"state": "done"}))
    if what == "a model deletion":
        monkeypatch.setattr(modelstore, "start_guard", real)
    ui.loops(2)
    assert len(ui.launched) == 1 and ui.started == []


@pytest.mark.parametrize("what", ["scoring", "a test by hand"])
def test_the_time_limit_does_not_count_what_holds_the_queue_itself(ui, what):
    ui.queued("b")
    d = ui.out / "_tests" / "t20261224-100000-abcd"
    trained(ui)
    webui.queue_tick()
    if what == "scoring":
        ui.sf = "a Score sample folders run uses it"
    else:
        d.mkdir(parents=True)
        (d / "status.json").write_text(json.dumps({"state": "rendering", "pid": os.getpid()}))
    for _ in range(int(autotest.START_LIMIT / 30) * 2):
        ui.clock[0] += 27
        ui.loop()
    assert webui.AUTO_TESTS.waiting() == ["a"] and ui.started == [] and "test_failed" not in ui.kinds()
    ui.sf = None
    if d.is_dir():
        (d / "status.json").write_text(json.dumps({"state": "done"}))
    ui.loops(2)
    assert len(ui.launched) == 1


def test_a_gpu_that_stays_busy_drops_the_test_after_the_time_limit(ui):
    ui.queued("b")
    ui.busy = {"cuda:0": "an intruder reduction run uses it"}
    trained(ui)
    for _ in range(int(autotest.START_LIMIT / 30) - 2):
        ui.clock[0] += 27
        ui.loop()
    assert ui.started == [] and webui.AUTO_TESTS.waiting() == ["a"]
    for _ in range(4):
        ui.clock[0] += 27
        ui.loop()
    assert ui.launched == [] and ui.started == ["b"]  # the queue went on
    told = [e for e in ui.sent if e["kind"] == "test_failed"]
    assert len(told) == 1 and "60 minutes" in told[0]["message"] and "intruder" in told[0]["message"]


# ---------------------------------------------------------------- a restarted WebUI

def test_a_waiting_test_survives_a_restart(ui):
    ui.busy = {"cuda:0": "busy"}
    trained(ui)
    ui.loops(2)
    ui.fresh()
    ui.busy = {}
    ui.loops(2)
    assert len(ui.launched) == 1


def test_a_running_test_is_told_after_a_restart_and_not_started_twice(ui):
    trained(ui)
    ui.loops(2)
    ui.fresh()
    ui.loops(2)
    assert len(ui.launched) == 1
    ui.results()
    ui.fresh()  # it ended while the WebUI was closed
    ui.loops(3)
    assert len(ui.launched) == 1 and ui.kinds().count("test_finished") == 1


def test_a_webui_that_died_as_the_test_started_does_not_start_it_again(ui, monkeypatch):
    trained(ui)
    webui.queue_tick()
    monkeypatch.setattr(webui.AUTO_TESTS, "started", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):  # the process went away between the start and the note of it
        webui.autotest_tick()
    assert len(ui.launched) == 1
    ui.fresh()
    ui.results()
    ui.loops(3)
    assert len(ui.launched) == 1 and ui.kinds().count("test_finished") == 1


def test_two_webuis_on_the_same_folder_test_and_tell_once(ui):
    other = autotest.AutoTests(ui.out / "_autotests.json")
    trained(ui)
    webui.queue_tick()
    entry = other.pending()[0]
    assert other.add(ui.out / "a", entry["key"]) is False  # the same run, seen by the other one
    ui.loops(2)
    assert other.pending() == [] and len(other.watching()) == 1
    assert other.finish(other.watching()[0], "done", "x") is True
    assert webui.AUTO_TESTS.finish({**entry, "test_id": "t"}, "done", "x") is False


# ---------------------------------------------------------------- a stop during a test, and a test that fails

def test_a_test_you_stop_lets_the_queue_go_on_and_sends_nothing(ui):
    ui.queued("b")
    trained(ui)
    ui.loops(2)
    ui.state("stopped")
    ui.loops(2)
    assert ui.started == ["b"] and ui.kinds() == ["run_finished"]
    assert "stopped" in webui.auto_test_view()["note"]


def test_a_test_that_is_deleted_lets_the_queue_go_on(ui):
    import shutil

    ui.queued("b")
    trained(ui)
    ui.loops(2)
    shutil.rmtree(ui.launched[0])
    ui.loops(2)
    assert ui.started == ["b"] and webui.AUTO_TESTS.watching() == []


@pytest.mark.parametrize("state, more, words", [
    ("failed", {"error": "Traceback\n  File x\ntorch.OutOfMemoryError: CUDA out of memory. Tried"}, "Sampling model"),
    ("failed", {"error": "Traceback\n  File C:\\me\\x.py\nValueError: secret words"}, "Open it in Test LoRAs"),
    ("refused", {"reason": "contestants: at least one contestant is needed"}, "Open it in Test LoRAs"),
    ("rendering", {"pid": 0}, "Open it in Test LoRAs")])  # (its process is gone)
def test_a_test_that_fails_is_told_and_the_queue_goes_on(ui, state, more, words):
    ui.queued("b")
    trained(ui)
    ui.loops(2)
    ui.state(state, **more)
    ui.loops(2)
    assert ui.started == ["b"] and ui.kinds() == ["run_finished", "test_failed"]
    title, text = notify.message(ui.sent[-1])
    assert words in text and "secret" not in text and "Traceback" not in text


# ---------------------------------------------------------------- a test that cannot start

PRIVATE = r"C:\Users\John Smith\ai\output\a\a_best.safetensors"


@pytest.mark.parametrize("error", [OSError(2, "No such file", r"C:\John Smith\RulZ\python.exe"), RuntimeError("odd"),
                                   MemoryError()])
def test_a_launch_that_fails_is_not_tried_again_and_the_queue_goes_on(ui, error):
    ui.queued("b")
    ui.launch_error = error
    trained(ui)
    ui.loops(3)
    assert ui.started == ["b"] and ui.kinds() == ["run_finished", "test_failed"]
    (folder,) = (ui.out / "_tests").iterdir()
    assert json.loads((folder / "status.json").read_text())["state"] == "failed"  # (not "queued": that holds the queue)
    text = notify.message(ui.sent[-1])[1]
    assert "did not start" in text and "John" not in text and "Smith" not in text
    assert str(error) in webui.auto_test_view()["note"]  # (its own words stay on this PC)
    ui.loops(3)
    assert ui.kinds().count("test_failed") == 1


def test_a_refused_test_is_dropped_with_the_reason(ui, monkeypatch):
    ui.queued("b")
    monkeypatch.setattr(loratest, "validate",
                        lambda *a, **k: (_ for _ in ()).throw(loratest.SpecError(f"no such file {PRIVATE}")))
    trained(ui)
    ui.loops(3)
    assert ui.started == ["b"] and ui.launched == [] and ui.kinds() == ["run_finished", "test_failed"]
    text = notify.message(ui.sent[-1])[1]
    assert "could not start" in text and "Smith" not in text and "output" not in text
    assert f"no such file {PRIVATE}" in webui.auto_test_view()["note"]


@pytest.mark.parametrize("where", ["load", "add", "pending", "watching", "run_reason", "pick_saves", "prompts"])
def test_an_error_anywhere_in_the_hook_never_stalls_the_queue(ui, monkeypatch, where):
    ui.queued("b")

    def broken(*a, **k):
        raise RuntimeError("broken")

    monkeypatch.setattr(webui.AUTO_TESTS if where in ("add", "pending", "watching") else autotest, where, broken)
    trained(ui)
    for _ in range(4):
        try:
            webui.autotest_tick()
        except RuntimeError:
            pass  # (queue_loop catches and prints it)
        webui.queue_tick()
        if ui.launched:  # (with only the watching broken the test still starts: the queue goes on when it ends)
            ui.state("done")
    assert ui.started == ["b"] and ui.kinds()[0] == "run_finished"


def test_a_state_file_that_cannot_be_written_stalls_nothing(ui, monkeypatch):
    """The disk is full: at worst the run is not tested, or tested without a note of it; never twice, never for ever."""
    ui.queued("b")
    trained(ui)
    webui.queue_tick()
    monkeypatch.setattr(autotest, "write_whole", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    ui.loops(4)
    assert ui.launched == [] and ui.started == ["b"]


def test_a_broken_state_file_reads_as_nothing_waiting(ui):
    for text in ("{nope", "[]", '{"pending": 3, "watching": [1, {}], "last": []}'):
        (ui.out / "_autotests.json").write_text(text)
        t = autotest.AutoTests(ui.out / "_autotests.json")
        assert (t.pending(), t.watching(), t.last()) == ([], [], {})
        assert t.add(ui.out / "a", "k") and t.waiting() == ["a"]


# ---------------------------------------------------------------- sleep and shutdown wait

def test_the_after_queue_action_waits_for_the_test(ui):
    ui.after.configure("shutdown")
    trained(ui)
    ui.loops(3)
    ui.clock[0] += 5000
    ui.loops(2)
    assert not ui.after.counting() and ui.after.action == "shutdown" and ui.ran == []
    ui.results()
    ui.loops(2)
    assert ui.after.counting() and ui.kinds() == ["run_finished", "test_finished", "queue_empty"]
    ui.clock[0] += power.COUNTDOWN_SECONDS
    ui.loop()
    assert ui.ran == ["shutdown"]


def test_the_after_queue_action_comes_after_a_run_that_is_not_tested(ui):
    ui.after.configure("sleep")
    trained(ui, race=True, race_configs=[{"name": "x"}, {"name": "y"}])
    ui.loops(3)
    assert ui.launched == [] and ui.after.counting()


def test_a_waiting_test_counts_as_work(ui):
    assert webui.pc_work(0) == []
    webui.AUTO_TESTS.add(ui.out / "a", "k")
    assert webui.pc_work(0) == ["1 automatic LoRA test is waiting to start"]
    webui.VAST_INSTANCE = {"id": 7}  # (monkeypatch puts it back)
    assert webui.pc_work(0) == []


# ---------------------------------------------------------------- which runs are tested

def test_it_is_off_until_it_is_switched_on(ui, tmp_path):
    assert autotest.load(tmp_path / "none.json") is False
    for broken in ("{nope", '{"auto_test": true}', '{"auto_test": {"on": "yes"}}'):
        (tmp_path / "s.json").write_text(broken)
        assert autotest.load(tmp_path / "s.json") is False
    ui.settings.unlink()
    ui.queued("b")
    trained(ui)
    ui.loops(2)
    assert ui.launched == [] and ui.started == ["b"] and not (ui.out / "_autotests.json").exists()


def test_the_switch_keeps_the_other_settings(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"pc": {"keep_awake": False}, "auto_test": {"later": 1}}))
    assert autotest.save(path, True) is True
    assert json.loads(path.read_text()) == {"pc": {"keep_awake": False}, "auto_test": {"later": 1, "on": True}}


def test_switching_it_off_drops_the_waiting_test(ui):
    ui.queued("b")
    ui.busy = {"cuda:0": "busy"}
    trained(ui)
    ui.loops(2)
    autotest.save(ui.settings, False)
    ui.loops(2)
    assert ui.launched == [] and ui.started == ["b"] and "test_failed" not in ui.kinds()


def test_a_rented_instance_tests_nothing(ui, monkeypatch):
    monkeypatch.setattr(webui, "VAST_INSTANCE", {"id": 7})
    ui.queued("b")
    trained(ui)
    ui.loops(2)
    assert ui.launched == [] and ui.started == ["b"] and webui.auto_test_view() is None


FAILED = {"step": 90, "total": 1500, "error": "boom"}
EARLY = {"step": 900, "total": 1500, "done": True, "stage": "finished"}


@pytest.mark.parametrize("end, why", [
    (dict(status=EARLY, stop=True), "you stopped it"), (dict(status={"step": 5}, killed=True), "you stopped it"),
    (dict(status=FAILED), "it failed"), (dict(status={"step": 5}), "it failed")])
def test_stopped_and_failed_runs_are_not_tested(ui, end, why):
    ui.queued("b")
    trained(ui, **end)
    ui.loops(2)
    assert ui.launched == [] and ui.started == ["b"] and why in webui.auto_test_view()["note"]


def test_a_run_that_ended_early_by_its_own_rule_is_tested(ui):
    trained(ui, status=EARLY)
    ui.loops(2)
    assert len(ui.launched) == 1


def test_a_run_that_recovery_started_again_is_not_tested_yet(ui, monkeypatch):
    def recover(job_dir, code, killed):
        ui.run("a")
        return "a: out of GPU memory at step 5; started again, same settings"

    monkeypatch.setattr(webui, "recover_after_oom", recover)
    trained(ui, status={"step": 5, "error": "CUDA out of memory"})
    ui.loops(2)
    assert ui.launched == [] and webui.AUTO_TESTS.waiting() == [] and "note" in webui.auto_test_view()
    monkeypatch.setattr(webui, "recover_after_oom", lambda *a: None)
    ui.end()
    ui.loops(2)
    assert len(ui.launched) == 1


SKIPPED = {
    "a race": (dict(race=True, race_configs=[{"name": "x"}, {"name": "y"}]), "race"),
    "a fine-tune": (dict(finetune=True), "fine-tune"),
    "clips": (dict(probe_frames=17), "video"),
    "sample clips": (dict(sample_frames=17), "video"),
    "trained on clips": (dict(train_frames=17), "video"),
    "isolation": (dict(isolation=True), "LoRA Isolation"),
    "a soup": (dict(soup_files=["a", "b"]), "did not train"),
    "a noise check": (dict(noise_files=["a"]), "did not train"),
    "Wan A14B": (dict(model_arch="wan22_14b"), "Wan 2.2 A14B"),
    "block swap": (dict(block_swap=8), "block swap"),
    "a split model": (dict(multi_gpu="model_split"), "several GPUs"),
    "the CPU": (dict(device="cpu"), "NVIDIA"),
}


@pytest.mark.parametrize("what", sorted(SKIPPED))
def test_what_is_not_tested_says_why(ui, what):
    config, why = SKIPPED[what]
    ui.queued("b")
    trained(ui, **config)
    ui.loops(3)
    assert ui.launched == [] and ui.started == ["b"] and ui.kinds()[0] == "run_finished"
    assert why in notify.message(ui.sent[0])[1] and why in webui.auto_test_view()["note"]


def test_block_swap_with_a_sampling_model_is_tested(ui):
    trained(ui, block_swap=8, sample_model_path="turbo")
    ui.loops(2)
    assert len(ui.launched) == 1


def test_per_person_runs_workflow_runs_and_runs_without_saves_are_not_tested(ui):
    for i, (name, file, text, why) in enumerate((
            ("p", "likeness.jsonl", '{"step": 1, "people": {"x": {}}}\n', "each person"),
            ("w", "rulz-flow.key", "k", "workflow"), ("n", None, None, "no saved LoRA"))):
        d = ui.job(name, saves=() if file is None else ("final",))
        if file:
            (d / file).write_text(text)
        trained(ui, name)
        ui.loops(3)
        assert ui.launched == [] and why in webui.auto_test_view()["note"], name


def test_the_review_says_whether_this_run_will_be_tested(ui):
    cfg = TrainConfig.from_dict({"job_name": "a"})
    text = webui.auto_test_review(cfg)
    assert "tested before the next queued run" in text and "52 pictures" in text
    cfg.race = True
    assert "not tested" in webui.auto_test_review(cfg) and "race" in webui.auto_test_review(cfg)
    autotest.save(ui.settings, False)
    assert webui.auto_test_review(cfg) == ""


# ---------------------------------------------------------------- which saves

def names(d, job="a"):
    return [(s["label"], Path(s["path"]).name) for s in autotest.pick_saves(d, job)]


def test_the_best_the_final_and_the_two_newest_saves(tmp_path):
    d = tmp_path
    for i, n in enumerate(("a", "a_best", "a_000500", "a_001000", "a_001500", "a_best_face", "b_002000", "a_x")):
        lora(d / f"{n}.safetensors", bytes([i]) * 32)
    assert names(d) == [("best", "a_best.safetensors"), ("final", "a.safetensors"),
                        ("step 1,500", "a_001500.safetensors"), ("step 1,000", "a_001000.safetensors")]


def test_a_save_with_the_same_weights_is_tested_once(tmp_path):
    d = tmp_path
    lora(d / "a.safetensors", b"z" * 99, "final")
    lora(d / "a_001500.safetensors", b"z" * 99, "a step save, with another header")
    lora(d / "a_best.safetensors", b"y" * 99, "best")
    lora(d / "a_001000.safetensors", b"y" * 99)
    for i, step in enumerate((500, 400, 300)):
        lora(d / f"a_{step:06d}.safetensors", bytes([i]) * 99)
    assert [n for _, n in names(d)] == ["a_best.safetensors", "a.safetensors", "a_000500.safetensors",
                                        "a_000400.safetensors"]


def test_a_run_without_a_best_or_with_a_held_out_one(tmp_path):
    lora(tmp_path / "a.safetensors", b"1")
    assert [x for x, _ in names(tmp_path)] == ["final"]
    lora(tmp_path / "a_holdout_best.safetensors", b"2")
    assert [x for x, _ in names(tmp_path)] == ["best", "final"]
    (tmp_path / "a_000100.safetensors").write_bytes(b"")  # a save that broke off
    assert [x for x, _ in names(tmp_path)] == ["best", "final"]
    assert names(tmp_path / "gone") == []


def test_the_reward_stages_files_are_the_ones_tested(tmp_path):
    for i, n in enumerate(("a", "a_best", "a_001000", "a_reward", "a_reward_best", "a_reward_000050")):
        lora(tmp_path / f"{n}.safetensors", bytes([i]) * 8)
    assert [n for _, n in names(tmp_path)] == ["a_reward_best.safetensors", "a_reward.safetensors",
                                               "a_reward_000050.safetensors"]


def owned(d, saved, resumed=None, job="a"):
    """pick_saves for a run whose status.json lists `saved`, carried on from state_<resumed> in its own folder."""
    state = "" if resumed is None else str(d / f"state_{resumed:06d}")
    got = autotest.pick_saves(d, job, status={"saved": [str(d / f"{n}.safetensors") for n in saved]}, resume_state=state)
    return [s["path"].stem for s in got]


def test_an_earlier_runs_later_saves_in_the_same_folder_are_not_tested(tmp_path):
    """Trained to 2000 (best at 1500), carried on from 500, ended at 800: 1500, 2000 and that best are the old run's."""
    for i, step in enumerate((300, 500, 700, 1500, 2000)):
        lora(tmp_path / f"a_{step:06d}.safetensors", bytes([i]) * 8)
    lora(tmp_path / "a.safetensors", b"final")
    lora(tmp_path / "a_best.safetensors", b"best", ss_steps="1500")
    assert owned(tmp_path, ["a_000700", "a"], 500) == ["a", "a_000700", "a_000500"]
    lora(tmp_path / "a_best.safetensors", b"best", ss_steps="400")  # (up to 500 it is the run that was carried on)
    assert owned(tmp_path, ["a_000700", "a"], 500) == ["a_best", "a", "a_000700", "a_000500"]
    lora(tmp_path / "a_best.safetensors", b"best", ss_steps="700")
    assert owned(tmp_path, ["a_best", "a"], 500) == ["a_best", "a", "a_000500", "a_000300"]
    # a state of another folder makes a run of its own: nothing that lay here before is its
    got = autotest.pick_saves(tmp_path, "a", status={"saved": [str(tmp_path / "a.safetensors")]},
                              resume_state=str(tmp_path / "other" / "state_000500"))
    assert [s["label"] for s in got] == ["final"]


def test_an_earlier_reward_stages_files_are_not_tested(tmp_path):
    for i, n in enumerate(("a", "a_000500", "a_000700", "a_reward", "a_reward_best", "a_reward_000400")):
        lora(tmp_path / f"{n}.safetensors", bytes([i]) * 8, ss_steps="400")
    assert owned(tmp_path, ["a_000700", "a"], 500) == ["a", "a_000700", "a_000500"]
    assert owned(tmp_path, ["a_000700", "a", "a_reward"], 500) == ["a_reward"]  # (not the old stage's other files)


def test_the_best_of_a_try_that_recovery_carried_on_from_is_tested(tmp_path):
    """Best at 700, out of memory at 800, carried on from 500: the trainer keeps that best until a higher score."""
    from rulztrainer import oom_recovery

    lora(tmp_path / "a.safetensors", b"final")
    best = lora(tmp_path / "a_best.safetensors", b"best", ss_steps="700")
    assert owned(tmp_path, ["a"], 500) == ["a"]
    oom_recovery.add_try(tmp_path, "gpu", 800, "carried on")
    assert owned(tmp_path, ["a"], 500) == ["a_best", "a"]
    old = tmp_path / "status_segment1.json"  # (the run you carried on yourself before that ended after this best)
    old.write_text("{}")
    os.utime(old, (best.stat().st_mtime + 60,) * 2)
    assert owned(tmp_path, ["a"], 500) == ["a"]


def test_a_run_carried_on_in_its_folder_tests_its_own_saves(ui):
    d = ui.job("a", saves=("final", 500, 700, 1500, 2000), resume_state=str(ui.out / "a" / "state_000500"))
    trained(ui, status={"step": 800, "total": 800, "done": True,
                        "saved": [str(d / "a_000700.safetensors"), str(d / "a.safetensors")]})
    ui.loops(2)
    spec = json.loads((ui.launched[0] / "spec.json").read_text())
    assert [c["label"] for c in spec["contestants"]] == ["final", "step 700", "step 500"]


def test_the_prompts_are_the_runs_own_then_its_samples_then_presets():
    preset = webui.lt_preset_prompt
    cfg = TrainConfig.from_dict({"trigger_word": "zxq", "probe_body_prompt": "zxq at a lake",
                                 "sample_prompts": ["{trigger} one --seed 5", "two", "three"]})
    assert autotest.prompts(cfg, preset) == [{"text": "zxq at a lake", "kind": "body"}]
    cfg.probe_body_prompt = ""
    assert autotest.prompts(cfg, preset) == [{"text": "zxq one", "kind": "both"}, {"text": "two", "kind": "both"}]
    cfg.sample_prompts = []
    got = autotest.prompts(cfg, preset)
    assert [p["kind"] for p in got] == ["face", "body"] and all("zxq" in p["text"] for p in got)


# ---------------------------------------------------------------- what the message says

@pytest.mark.parametrize("winner, more, words", [
    ((0, 0.8, 61.24), {}, "Winner: the best save at strength 0.80 (combined 61.2)."),
    ((2, 1.0, 50), {"suggested": {"contestant": "c2", "strength": 0.8, "why": "x"}},
     "Winner: the save of step 1,000 at strength 1.00 (combined 50.0). Suggested instead (advice only): the final save "
     "at strength 0.80."),
    ((0, 0.8, 61), {"suggested": {"contestant": "c1", "strength": 0.8, "why": "x"}}, "(combined 61.0)."),
    ((0, 0.8, 61.24), {"suggested": {"contestant": None, "strength": None, "not_checked": [],
                                     "why": "Nothing passed: 1 copied a training photo (of the 12 columns)."}},
     "Winner: the best save at strength 0.80 (combined 61.2). Nothing passed: 1 copied a training photo (of the 12 "
     "columns)."),
    ((0, 0.0, 61), {"suggested": {"contestant": "c1", "strength": 0.8, "why": "x"}},
     "No save beat the base model (without a LoRA)."),
    (None, {}, "The pictures are ready, but nothing could be scored")])
def test_the_message_names_the_winner_or_says_none_beat_the_base_model(ui, winner, more, words):
    trained(ui)
    ui.loops(2)
    ui.results(winner, **more)
    ui.loop()
    title, text = notify.message(next(e for e in ui.sent if e["kind"] == "test_finished"))
    assert title == "LoRA test finished" and text.startswith("Run a: ")
    assert text.endswith(words) or words in text
    assert ("Suggested" in text) == ("Suggested" in words)
    assert text.removeprefix("Run a: ") in webui.auto_test_view()["note"]


def test_results_that_cannot_be_read_are_still_told(ui):
    trained(ui)
    ui.loops(2)
    ui.results()
    (ui.launched[0] / "results.json").write_text("{nope")
    ui.loop()
    assert "test_finished" in ui.kinds() and "Test LoRAs" in ui.sent[1]["message"]


def test_an_automatic_test_records_no_pick(ui, monkeypatch):
    from rulztrainer import comfycard, history

    for owner, name in ((comfycard, "remember_pick"), (history, "set_label")):
        monkeypatch.setattr(owner, name, lambda *a, **k: pytest.fail("a Pick was recorded"))
    trained(ui)
    ui.loops(2)
    ui.results()
    ui.loops(2)
    assert "test_finished" in ui.kinds()


def test_the_view_says_what_is_going_on(ui):
    assert webui.auto_test_view() == {"note": "", "state": ""}
    ui.busy = {"cuda:0": "busy"}
    trained(ui)
    ui.loops(2)
    assert webui.auto_test_view()["state"] == "waiting" and "a" in webui.auto_test_view()["note"]
    assert webui.auto_test_hold() == "Waiting for the automatic LoRA test of a to start"
    ui.busy = {}
    ui.loops(2)
    assert webui.auto_test_view()["state"] == "testing" and webui.auto_test_hold() == ""


def test_the_loop_asks_the_automatic_tests_before_the_queue():
    import inspect

    src = inspect.getsource(webui.queue_loop)
    assert src.index("autotest_tick()") < src.index("queue_tick()") < src.index("after_queue_tick()")
    assert time and autotest.START_LIMIT == 3600
