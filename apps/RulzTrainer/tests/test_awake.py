"""Keep this PC awake while it works (rulztrainer/awake.py): the request to Windows (faked: nothing is ever asked of
the real system), its setting, when the WebUI's queue thread holds it, the after-queue countdown that waits for a vast.ai
download, and the trainer's own request."""
import json
import sys

import pytest

from rulztrainer import awake, notify, power

HOLD, RELEASE = 0x80000001, 0x80000000


class Api:
    def __init__(self, answer=1):
        self.calls, self.answer = [], answer

    def __call__(self, flags):
        self.calls.append(flags)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def test_windows_is_told_once_per_change():
    api = Api()
    a = awake.Awake(api=api, platform="win32")
    assert a.set(False) is False and api.calls == []  # nothing was held
    assert a.set(True) and a.set(True) and api.calls == [HOLD]
    assert a.set(False) is False and a.set(False) is False and api.calls == [HOLD, RELEASE]
    a.set(True)
    assert api.calls == [HOLD, RELEASE, HOLD] and a.holding


@pytest.mark.parametrize("platform", ["linux", "darwin", "cygwin"])
def test_nothing_happens_anywhere_but_windows(platform):
    api = Api()
    a = awake.Awake(api=api, platform=platform)
    assert not a.supported
    assert a.set(True) is False and a.set(False) is False and api.calls == []


@pytest.mark.parametrize("answer", [OSError("no"), AttributeError("no windll"), 0])
def test_a_failed_call_raises_nothing_and_is_tried_again(answer):
    api = Api(answer)
    a = awake.Awake(api=api, platform="win32")
    assert a.set(True) is False and not a.holding
    api.answer = 1
    assert a.set(True) is True and api.calls == [HOLD, HOLD]


def test_the_setting_is_on_by_default_and_keeps_the_other_keys(tmp_path):
    path = tmp_path / ".rulz_settings.json"
    assert awake.load(path) == {"keep_awake": True}
    notify.save(path, {"channels": [{"id": "c", "kind": "ntfy", "url": "https://x.example/t"}]})
    power.save(path, {"action": "sleep", "command": ""})
    assert awake.save(path, {"keep_awake": False}) == {"keep_awake": False}
    assert awake.load(path) == {"keep_awake": False}
    assert notify.load(path)["channels"][0]["url"] == "https://x.example/t"
    assert power.load(path)["action"] == "sleep"
    # another value under "pc" is kept
    data = json.loads(path.read_text(encoding="utf-8"))
    data["pc"]["something_else"] = 3
    path.write_text(json.dumps(data), encoding="utf-8")
    awake.save(path, {"keep_awake": True})
    assert json.loads(path.read_text(encoding="utf-8"))["pc"] == {"keep_awake": True, "something_else": 3}


@pytest.mark.parametrize("text", ["not json", "[]", '{"pc": 3}', '{"pc": {"keep_awake": "no"}}', '{"pc": null}'])
def test_a_broken_setting_reads_as_the_default(tmp_path, text):
    path = tmp_path / "s.json"
    path.write_text(text, encoding="utf-8")
    assert awake.load(path) == {"keep_awake": True}


# ---------------------------------------------------------------- the countdown that waits


def counting(clock, action="sleep"):
    after = power.AfterQueue(now=lambda: clock[0])
    after.configure(action)
    after.on_queue_empty()
    return after


def test_a_held_countdown_keeps_the_action_and_starts_in_full_again():
    clock = [0.0]
    after = counting(clock)
    clock[0] = 50.0
    assert after.hold() and after.held() and after.counting()
    assert after.seconds_left() is None and not after.due()
    assert not after.hold()  # already held
    clock[0] = 5000.0
    assert not after.due() and after.action == "sleep"
    assert after.on_queue_empty() is None  # not started a second time
    assert after.resume() and not after.held() and after.seconds_left() == power.COUNTDOWN_SECONDS
    assert not after.resume()


@pytest.mark.parametrize("end", ["cancel", "nothing"])
def test_a_held_countdown_can_be_called_off(end):
    saved = []
    after = counting([0.0])
    after.save = lambda *a: saved.append(a)
    after.hold()
    if end == "cancel":
        assert after.cancel("Cancelled: the PC will stay on")
        assert after.action == "nothing" and saved == [("nothing", "")]
    else:
        after.configure("nothing")
    assert not after.counting() and not after.held() and not after.resume()


def test_nothing_to_hold_without_a_countdown():
    after = power.AfterQueue()
    assert not after.hold() and not after.resume() and not after.counting()


# ---------------------------------------------------------------- the WebUI's queue thread


class Fleet:
    def __init__(self):
        self.running, self.active, self.waiting, self.going = [], [], [], []
        self.paused = False

    def check_state(self):
        pass

    def read(self):
        return {"queue": {"paused": self.paused, "active": self.active, "waiting": self.waiting}}

    def runs(self, state=None):
        return self.running

    def downloads(self):
        return self.going


class Sends:
    def __init__(self):
        self.live = []

    def sends(self, active=False):
        return self.live


@pytest.fixture
def ui(tmp_path, monkeypatch):
    """webui's ticks with everything they read faked and idle; `ui.api.calls` what Windows was told."""
    pytest.importorskip("nicegui")
    import webui

    class World:
        pass

    w = World()
    w.webui, w.fleet, w.sends, w.api, w.clock = webui, Fleet(), Sends(), Api(), [1000.0]
    w.path = tmp_path / ".rulz_settings.json"
    w.queue = {"waiting": [], "paused": False}
    w.after = power.AfterQueue(now=lambda: w.clock[0])
    w.ran = []
    for name, value in (("VAST_INSTANCE", None), ("SETTINGS_FILE", w.path), ("AFTER_QUEUE", w.after),
                        ("AWAKE", awake.Awake(api=w.api, platform="win32")), ("_remote_work", {"at": 0.0, "data": None}),
                        ("REMOTE_WORK_SECONDS", 0.0), ("_running", lambda: False), ("lt_live_test", lambda: None),
                        ("_RENDER_HELPERS", None), ("fleet", lambda: w.fleet)):
        monkeypatch.setattr(webui, name, value)
    monkeypatch.setattr(webui.QUEUE, "snapshot", lambda strict=False: w.queue)
    monkeypatch.setattr(webui.scoreruns, "holder", lambda root: None)
    services = type("S", (), {"manager": w.sends})()
    monkeypatch.setattr(webui, "vastui", type("V", (), {"SERVICES": services})())
    monkeypatch.setattr(webui.rulz_power, "run",
                        lambda action, command="", dry_run=None, platform="": (
                            w.ran.append((action, w.api.calls[-1] if w.api.calls else None)), (True, action))[1])

    def tick():
        webui.keep_awake_tick()
        return webui.AWAKE.holding

    def start(action="sleep"):
        w.after.configure(action)
        w.after.on_queue_empty()

    w.tick, w.start = tick, start
    return w


def renderer(running):
    return type("R", (), {"_procs": {0: None}, "running": lambda self, i: running})()


BUSY = {
    "a run": lambda w, m: m.setattr(w.webui, "_running", lambda: True),
    "a waiting run": lambda w, m: w.queue.update(waiting=[{}]),
    "a LoRA test": lambda w, m: m.setattr(w.webui, "lt_live_test", lambda: "t"),
    "an automatic test that waits": lambda w, m: m.setattr(w.webui, "auto_tests_waiting", lambda: ["a"]),
    "scoring": lambda w, m: m.setattr(w.webui.scoreruns, "holder", lambda root: {"id": "s"}),
    "Render on this PC": lambda w, m: m.setattr(w.webui, "_RENDER_HELPERS", renderer(True)),
    "a vast.ai run": lambda w, m: w.fleet.running.append({}),
    "a vast.ai run being dispatched": lambda w, m: w.fleet.active.append({}),
    "a waiting vast.ai run": lambda w, m: w.fleet.waiting.append({}),
    "a send going": lambda w, m: w.sends.live.append({"state": "going"}),
    "a send waiting": lambda w, m: w.sends.live.append({"state": "waiting"}),
    "a send whose run trains": lambda w, m: w.sends.live.append({"state": "running"}),
    "a download": lambda w, m: w.fleet.going.append({"state": "going"}),
    "the countdown": lambda w, m: w.start(),
}


@pytest.mark.parametrize("what", sorted(BUSY))
def test_every_kind_of_work_keeps_the_pc_awake(ui, monkeypatch, what):
    assert ui.tick() is False and ui.api.calls == []
    BUSY[what](ui, monkeypatch)
    assert ui.tick() is True and ui.tick() is True
    assert ui.api.calls == [HOLD]


@pytest.mark.parametrize("what", ["a paused queue", "a paused Fleet queue", "an interrupted send",
                                  "a finished download", "render switched off"])
def test_what_does_not_keep_the_pc_awake(ui, monkeypatch, what):
    if what == "a paused queue":
        ui.queue.update(waiting=[{}], paused=True)
    elif what == "a paused Fleet queue":
        ui.fleet.waiting.append({})
        ui.fleet.paused = True
    elif what == "an interrupted send":
        ui.sends.live.append({"state": "interrupted"})
    elif what == "a finished download":
        ui.fleet.going += [{"state": "done"}, {"state": "failed"}]
    else:
        monkeypatch.setattr(ui.webui, "_RENDER_HELPERS", renderer(False))
    assert ui.tick() is False and ui.api.calls == []


def test_a_paused_fleet_queue_still_counts_what_runs_and_still_blocks_the_action(ui):
    ui.fleet.paused = True
    ui.fleet.waiting.append({})
    ui.fleet.active.append({})  # one that was already being dispatched when the queue was paused
    assert ui.tick()
    ui.fleet.active.clear()
    assert ui.tick() is False
    assert ui.webui.after_queue_blockers() == ["1 vast.ai run is waiting in the Fleet queue"]
    ui.fleet.paused = False  # resumed
    assert ui.tick()


def test_a_real_render_helper_that_is_on_but_idle_counts_until_it_ends(ui, tmp_path, monkeypatch):
    helpers = ui.webui.rulz_renderctl.RenderHelpers(status_dir=tmp_path)
    proc = type("P", (), {"code": None, "poll": lambda self: self.code})()
    helpers._procs["5"] = {"proc": proc}  # switched on; it has no run to render
    monkeypatch.setattr(ui.webui, "_RENDER_HELPERS", helpers)
    assert ui.tick()
    proc.code = 0  # switched off
    assert ui.tick() is False


def test_the_texts_say_that_render_counts_while_it_is_switched_on():
    from pathlib import Path

    root = Path(awake.__file__).resolve().parents[1]
    for name in ("webui.py", "web/src/SettingsPage.tsx", "rulztrainer/app/help/topics/quick-start.md", "README.md"):
        text = " ".join((root / name).read_text(encoding="utf-8").replace('"', " ").split()).replace("*", "")
        assert "Render on this PC is switched on" in text or "counts for as long as it is switched on" in text, name


def test_sleep_returns_when_the_work_ends_or_the_switch_is_off(ui, monkeypatch):
    monkeypatch.setattr(ui.webui, "_running", lambda: True)
    assert ui.tick()
    awake.save(ui.path, {"keep_awake": False})
    assert ui.tick() is False and ui.api.calls == [HOLD, RELEASE]
    ui.start()  # (not even the countdown)
    assert ui.tick() is False
    ui.after.cancel()
    awake.save(ui.path, {"keep_awake": True})
    assert ui.tick()
    monkeypatch.setattr(ui.webui, "_running", lambda: False)
    assert ui.tick() is False and ui.api.calls == [HOLD, RELEASE, HOLD, RELEASE]


def test_a_vast_instance_asks_for_nothing(ui, monkeypatch):
    monkeypatch.setattr(ui.webui, "VAST_INSTANCE", {"id": 7})
    monkeypatch.setattr(ui.webui, "_running", lambda: True)
    assert ui.tick() is False and ui.api.calls == []


def test_the_fleet_and_the_sends_are_not_read_at_every_tick(ui, monkeypatch):
    monkeypatch.setattr(ui.webui, "REMOTE_WORK_SECONDS", 3600.0)
    reads = []
    monkeypatch.setattr(ui.fleet, "read", lambda: (reads.append(1), {"queue": {}})[1])
    for _ in range(5):
        ui.tick()
    assert len(reads) == 1


def test_the_pc_may_sleep_before_it_is_told_to(ui):
    ui.start()
    assert ui.tick() and ui.api.calls == [HOLD]
    ui.clock[0] += power.COUNTDOWN_SECONDS
    ui.webui.after_queue_tick()
    assert ui.ran == [("sleep", RELEASE)]  # the request was already dropped when the action ran
    assert ui.tick() is False and ui.api.calls == [HOLD, RELEASE]


def test_a_download_holds_the_countdown_and_the_action_runs_after_it(ui):
    saved = []
    ui.after.save = lambda *a: saved.append(a)
    ui.start("shutdown")
    ui.clock[0] += 30
    ui.fleet.going.append({"state": "going"})
    ui.webui.after_queue_tick()
    assert ui.after.held() and ui.after.action == "shutdown" and ui.tick()
    ui.clock[0] += 3600
    ui.webui.after_queue_tick()
    assert ui.after.held() and not ui.ran and not saved  # nothing ran, nothing was switched off
    ui.fleet.going.clear()
    ui.webui.after_queue_tick()
    assert not ui.after.held() and ui.after.seconds_left() == power.COUNTDOWN_SECONDS and not ui.ran
    ui.clock[0] += power.COUNTDOWN_SECONDS
    ui.webui.after_queue_tick()
    assert [r[0] for r in ui.ran] == ["shutdown"]


def test_a_download_that_starts_at_the_last_moment_holds_too(ui):
    ui.start()
    ui.clock[0] += power.COUNTDOWN_SECONDS + 5
    ui.fleet.going.append({"state": "going"})
    ui.webui.after_queue_tick()
    assert ui.after.held() and ui.after.action == "sleep" and not ui.ran


@pytest.mark.parametrize("what", ["a send", "a vast.ai run", "a LoRA test"])
def test_anything_else_still_calls_the_action_off(ui, monkeypatch, what):
    ui.start()
    ui.fleet.going.append({"state": "going"})  # even with a download beside it
    BUSY["a send going" if what == "a send" else what](ui, monkeypatch)
    ui.webui.after_queue_tick()
    assert not ui.after.held() and ui.after.counting()  # the countdown goes on, as before
    ui.clock[0] += power.COUNTDOWN_SECONDS
    ui.webui.after_queue_tick()
    notice = ui.after.take_notice()
    assert not ui.ran and ui.after.action == "nothing" and "Not doing it" in notice
    assert "a download from vast.ai is in progress" in notice  # named beside what called it off


def test_the_countdowns_end_asks_after_queue_blockers(ui, monkeypatch):
    monkeypatch.setattr(ui.webui, "after_queue_blockers", lambda remote=None: ["something else is busy"])
    ui.start()
    ui.clock[0] += power.COUNTDOWN_SECONDS
    ui.webui.after_queue_tick()
    assert not ui.ran and ui.after.take_notice() == "Not doing it: something else is busy"


def test_an_interrupted_send_still_blocks_the_action(ui):
    ui.start()
    ui.sends.live.append({"state": "interrupted"})
    ui.clock[0] += power.COUNTDOWN_SECONDS
    ui.webui.after_queue_tick()
    assert not ui.ran and ui.after.action == "nothing"


def test_a_send_that_appears_while_held_ends_in_the_usual_refusal(ui):
    ui.start()
    ui.fleet.going.append({"state": "going"})
    ui.webui.after_queue_tick()
    ui.sends.live.append({"state": "going"})
    ui.webui.after_queue_tick()
    assert not ui.after.held() and ui.after.seconds_left() is not None
    ui.clock[0] += power.COUNTDOWN_SECONDS
    ui.webui.after_queue_tick()
    assert not ui.ran and ui.after.action == "nothing"


def test_the_blockers_name_a_download(ui):
    assert ui.webui.after_queue_blockers() == []
    ui.fleet.going.append({"state": "going"})
    assert ui.webui.after_queue_blockers() == ["a download from vast.ai is in progress"]


def test_the_queue_empty_message_does_not_promise_a_time_while_downloading(ui, monkeypatch):
    sent = []
    webui = ui.webui
    monkeypatch.setattr(webui, "notify_post", sent.append)
    monkeypatch.setattr(webui, "reattach_job", lambda: None)
    monkeypatch.setattr(webui, "slow_notify", lambda: None)
    monkeypatch.setattr(webui, "sf_holder_text", lambda: None)
    monkeypatch.setattr(webui.QUEUE, "advance", lambda busy, start: None)
    monkeypatch.setattr(webui.JOB, "watched", {"pid": None})
    for going, wanted in (([], "in 60 s"), ([{"state": "going"}], "after the download from vast.ai has finished")):
        sent.clear()
        ui.fleet.going[:] = going
        ui.after.cancel()
        ui.after.configure("sleep")
        monkeypatch.setattr(webui, "_queue_empty", {"was": False})
        webui._queue_tick_locked()
        assert [e["kind"] for e in sent] == ["queue_empty"] and wanted in sent[0]["countdown"]


def test_a_run_started_while_the_countdown_is_held_calls_the_action_off(ui, monkeypatch):
    webui = ui.webui
    for name in ("notify_post", "reattach_job", "slow_notify"):
        monkeypatch.setattr(webui, name, lambda *a: None)
    monkeypatch.setattr(webui, "sf_holder_text", lambda: None)
    monkeypatch.setattr(webui.QUEUE, "advance", lambda busy, start: None)
    monkeypatch.setattr(webui.JOB, "watched", {"pid": None})
    monkeypatch.setattr(webui, "_job_pid", lambda: None)
    ui.start()
    ui.fleet.going.append({"state": "going"})
    webui.after_queue_tick()
    assert ui.after.held()
    monkeypatch.setattr(webui, "_running", lambda: True)
    monkeypatch.setattr(webui, "_queue_empty", {"was": True})
    webui._queue_tick_locked()
    assert not ui.after.counting() and ui.after.action == "nothing"


# ---------------------------------------------------------------- the trainer's own request


@pytest.mark.parametrize("on,fail", [(True, False), (True, True), (False, False)])
def test_the_trainer_holds_its_own_request_for_the_run(tmp_path, monkeypatch, on, fail):
    pytest.importorskip("torch")
    from rulztrainer import train
    from rulztrainer.config import TrainConfig

    api, during = Api(), []
    real = awake.Awake
    monkeypatch.setattr(train.awake, "Awake", lambda: real(api=api, platform="win32"))
    monkeypatch.setattr(train, "SETTINGS_FILE", tmp_path / "s.json")
    awake.save(tmp_path / "s.json", {"keep_awake": on})

    class Trainer:
        def __init__(self, cfg):
            pass

        def run(self):
            during.append(list(api.calls))
            if fail:
                raise RuntimeError("out of memory")

    monkeypatch.setattr(train, "Trainer", Trainer)
    cfg = tmp_path / "c.yaml"
    TrainConfig(job_name="x").save(cfg)
    if fail:
        with pytest.raises(RuntimeError):
            train.main(["--config", str(cfg)])
    else:
        train.main(["--config", str(cfg)])
    assert during == [[HOLD] if on else []]
    assert api.calls == ([HOLD, RELEASE] if on else [])


def test_the_trainer_reads_the_webuis_settings_file():
    pytest.importorskip("torch")
    pytest.importorskip("nicegui")
    import webui
    from rulztrainer import train

    assert train.SETTINGS_FILE == webui.SETTINGS_FILE


@pytest.mark.skipif(sys.platform != "win32", reason="the real Windows call")
def test_the_real_call_answers():
    a = awake.Awake()
    assert a.set(True) is True and a.set(False) is False
