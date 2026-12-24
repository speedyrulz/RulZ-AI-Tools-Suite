"""control.py: the one command handler behind rcl and the HTTP service, driven by a fake window."""
from __future__ import annotations

import pytest

from rulz_comfy_launcher import control
from rulz_comfy_launcher.control import StartResult
from rulz_comfy_launcher.model import Profile


class FakeTarget:
    def __init__(self, profiles):
        self.profiles = profiles
        self.available = True
        self.calls: list[tuple] = []
        self.start_result: StartResult | None = None
        self.stop_answer = "stopping"

    def control_available(self):
        return self.available

    def control_profiles(self):
        return list(self.profiles)

    def control_orphans(self):
        return list(getattr(self, "orphans", []))

    def start_unattended(self, profiles, source):
        self.calls.append(("start", [p.id for p in profiles], source))
        if self.start_result is not None:
            return self.start_result
        return StartResult(started=[p.id for p in profiles])

    def stop_by_command(self, profile_id):
        self.calls.append(("stop", profile_id))
        return self.stop_answer

    def stop_all_by_command(self):
        self.calls.append(("stop-all",))

    def control_status(self):
        self.calls.append(("status",))
        return [{"name": p.name, "id": p.id, "state": "stopped"} for p in self.profiles]


@pytest.fixture
def target():
    return FakeTarget([Profile(id="aaa111", name="Main ComfyUI"), Profile(id="bbb222", name="Video")])


def run(target, request, source=control.SOURCE_RCL):
    return control.handle(target, request, source)


# ---------------------------------------------------------------- names
def test_names_match_exactly_ignoring_case_and_outer_spaces(target):
    for name in ("Main ComfyUI", "main comfyui", "  MAIN COMFYUI  "):
        answer = run(target, {"cmd": "start", "name": name})
        assert answer["code"] == control.OK and answer["id"] == "aaa111"
    assert run(target, {"cmd": "start", "name": "Main"})["code"] == control.UNKNOWN_NAME
    assert run(target, {"cmd": "start", "name": "Main  ComfyUI"})["code"] == control.UNKNOWN_NAME


def test_an_id_matches_too(target):
    answer = run(target, {"cmd": "stop", "name": "bbb222"})
    assert answer["code"] == control.OK and answer["name"] == "Video"
    assert target.calls[-1] == ("stop", "bbb222")


def test_several_configurations_with_that_name_is_an_error_listing_them():
    target = FakeTarget([Profile(id="a1", name="Same"), Profile(id="b2", name="same "), Profile(id="c3", name="Other")])
    answer = run(target, {"cmd": "start", "name": "SAME"})
    assert answer["ok"] is False and answer["code"] == control.USAGE
    assert "a1" in answer["message"] and "b2" in answer["message"]
    assert answer["matches"] == [{"name": "Same", "id": "a1"}, {"name": "same ", "id": "b2"}]
    assert target.calls == []   # nothing was started
    assert run(target, {"cmd": "start", "name": "b2"})["code"] == control.OK   # the id still picks one


def test_an_id_wins_over_a_name_that_looks_like_it():
    """C4 item 18: a configuration named like another one's id must not make that id unreachable."""
    target = FakeTarget([Profile(id="a1", name="Main"), Profile(id="b2", name="a1")])
    answer = run(target, {"cmd": "stop", "name": "a1"})
    assert answer["code"] == control.OK and answer["id"] == "a1"
    assert run(target, {"cmd": "stop", "name": "b2"})["id"] == "b2"


def test_unknown_name(target):
    answer = run(target, {"cmd": "stop", "name": "Nope"})
    assert answer == {"ok": False, "code": control.UNKNOWN_NAME, "message": "No configuration is called 'Nope'."}
    assert target.calls == []


# ---------------------------------------------------------------- usage errors
@pytest.mark.parametrize("request_", [
    None, [], "start", 5,
    {},
    {"cmd": "launch", "name": "Main ComfyUI"},
    {"cmd": 1},
    {"cmd": "start"},
    {"cmd": "start", "name": ""},
    {"cmd": "start", "name": "   "},
    {"cmd": "start", "name": 3},
    {"cmd": "stop", "name": None},
    {"cmd": "status", "name": "Main ComfyUI"},
    {"cmd": "stop-all", "name": "x"},
    {"cmd": "start", "name": "Main ComfyUI", "extra": True},
    {"cmd": "start", "name": "x" * (control.MAX_NAME + 1)},
])
def test_usage_errors(target, request_):
    answer = run(target, request_)
    assert answer["ok"] is False and answer["code"] == control.USAGE
    assert answer["message"]
    assert target.calls == []


# ---------------------------------------------------------------- codes
def test_start_replies_starting_with_the_source(target):
    answer = run(target, {"cmd": "start", "name": "Video"}, control.SOURCE_HTTP)
    assert answer == {"ok": True, "code": 0, "message": "Starting 'Video'.", "state": "starting",
                      "name": "Video", "id": "bbb222"}
    assert target.calls == [("start", ["bbb222"], control.SOURCE_HTTP)]


def test_start_of_a_running_one_is_ok_and_says_so(target):
    target.start_result = StartResult(already=["aaa111"])
    answer = run(target, {"cmd": "start", "name": "Main ComfyUI"})
    assert answer["ok"] is True and answer["state"] == "already running"


def test_refused_start_lists_the_reasons(target):
    target.start_result = StartResult(refused={"aaa111": ["Main ComfyUI: port 8188 is in use.", "WSL RAM is low."]})
    answer = run(target, {"cmd": "start", "name": "Main ComfyUI"})
    assert answer["code"] == control.REFUSED and answer["ok"] is False
    assert answer["reasons"] == ["Main ComfyUI: port 8188 is in use.", "WSL RAM is low."]


def test_a_start_that_did_nothing_is_never_reported_as_ok(target):
    target.start_result = StartResult()
    assert run(target, {"cmd": "start", "name": "Main ComfyUI"})["code"] == control.REFUSED


def test_start_while_closing(target):
    target.start_result = StartResult(unavailable=True)
    assert run(target, {"cmd": "start", "name": "Main ComfyUI"})["code"] == control.NOT_AVAILABLE


@pytest.mark.parametrize("request_", [{"cmd": "status"}, {"cmd": "stop-all"},
                                      {"cmd": "start", "name": "Video"}, {"cmd": "stop", "name": "Video"}])
def test_every_command_is_refused_while_the_launcher_closes(target, request_):
    target.available = False
    answer = run(target, request_)
    assert answer["code"] == control.NOT_AVAILABLE and answer["ok"] is False
    assert target.calls == []


def test_stop_words(target):
    for word, text in (("stopping", "Stopping 'Video'."),
                       ("cancelled", "'Video' was waiting to start and will not start now."),
                       ("not running", "'Video' is not running.")):
        target.stop_answer = word
        answer = run(target, {"cmd": "stop", "name": "Video"})
        assert answer["ok"] is True and answer["state"] == word and answer["message"] == text


def test_stop_all_and_status(target):
    assert run(target, {"cmd": "stop-all"}) == {"ok": True, "code": 0, "message": "Stopping every configuration."}
    answer = run(target, {"cmd": "status"})
    assert answer["ok"] is True and answer["code"] == 0
    assert [c["id"] for c in answer["configurations"]] == ["aaa111", "bbb222"]


def test_an_error_in_the_window_becomes_a_reply(target):
    def boom(profiles, source):
        raise RuntimeError("broken")
    target.start_unattended = boom
    answer = run(target, {"cmd": "start", "name": "Video"})
    assert answer["code"] == control.NOT_AVAILABLE and "broken" in answer["message"]


# ====================================================================== the window side
# The real main window, offscreen. Nothing reaches WSL, nvidia-smi or a GPU: the monitors, the status
# poller, the RAM and GPU readings and the instance manager's starts are stubs.
from PySide6.QtCore import QCoreApplication, QEvent, QObject, Signal  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

import ui_support  # noqa: E402
from rulz_comfy_launcher.gpus import GpuInfo  # noqa: E402
from rulz_comfy_launcher.instance import Instance, State  # noqa: E402
from rulz_comfy_launcher.model import GPU_AUTO, GPU_CPU, GPU_LEAST, GPU_SELECT, GpuRef  # noqa: E402
from rulz_comfy_launcher.ui import main_window  # noqa: E402
from rulz_comfy_launcher.wslmem import MemInfo  # noqa: E402

KB_PER_GB = 1024 * 1024
FINE = MemInfo(64 * KB_PER_GB, 40 * KB_PER_GB)
LOW = MemInfo(64 * KB_PER_GB, int(3.1 * KB_PER_GB))


class FakeRamMonitor(QObject):
    updated = Signal(object)
    unavailable = Signal(str)

    def __init__(self, job=None, interval_seconds=5, parent=None):
        super().__init__(parent)
        self.running, self.last, self.last_age = False, None, None

    def start(self, distro="", user=""):
        self.running = True

    def stop(self):
        self.running = False


class FakePoller(QObject):
    status = Signal(str, object)
    responding = Signal(str, bool)
    round_failed = Signal(str)
    jobs = Signal(str, object)

    def __init__(self, *args, **kwargs):
        super().__init__(kwargs.get("parent"))

    def watch(self, profile_id, url):
        pass

    def read_jobs(self, profile_id):
        return False

    def unwatch(self, profile_id):
        pass

    def unwatched_all(self):
        pass

    def set_interval(self, interval_ms):
        pass


class Recorder:
    def __init__(self):
        self.calls: list[tuple] = []

    def __getattr__(self, name):
        def call(*args):
            self.calls.append((name, *args))
        return call


def two_cards():
    # Both cards have 23.0 GB free; the lower index (GPU-aaaa) wins the tie.
    return [GpuInfo(0, "GPU-aaaa", "NVIDIA GeForce RTX 5090", "0:1", 9216, 32768, 41, 56),
            GpuInfo(1, "GPU-bbbb", "NVIDIA GeForce RTX 4090", "0:2", 1024, 24576, 3, 38)]


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def make(qapp, tmp_path, monkeypatch):
    windows = []
    monkeypatch.setattr(main_window, "WslMemoryMonitor", FakeRamMonitor)
    monkeypatch.setattr(main_window, "StatusPoller", FakePoller)
    reads = {"ram": FINE, "ram_count": 0, "gpus": None, "gpu_count": 0, "open": set(), "probes": []}

    def fake_ram(distro="", user="", timeout_seconds=5.0):
        reads["ram_count"] += 1
        return reads["ram"]

    def fake_gpus(timeout_seconds=5.0):
        reads["gpu_count"] += 1
        return reads["gpus"]

    monkeypatch.setattr(main_window.wslmem, "read_once", fake_ram)
    monkeypatch.setattr(main_window, "read_gpus_once", fake_gpus)

    def fake_probe(port, timeout=0.3):   # no test looks at a real port
        reads["probes"].append(port)
        return port in reads["open"]

    monkeypatch.setattr(main_window, "probe_port", fake_probe)
    rec = {"single": [], "many": []}

    def build(profiles=None, **kwargs):
        window = ui_support.make_window(tmp_path, monkeypatch, profiles=profiles, **kwargs)
        window.notifier = Recorder()
        monkeypatch.setattr(window, "_request_catalog", lambda *a, **k: None)
        monkeypatch.setattr(window.manager, "start", lambda profile, *a, **k: rec["single"].append(profile))
        monkeypatch.setattr(window.manager, "start_many", lambda items, *a, **k: rec["many"].append(items))
        windows.append(window)
        return window

    build.reads = reads
    build.rec = rec
    yield build
    for window in windows:
        window.control_http.stop()
        ui_support.close_window(window)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


@pytest.fixture
def no_dialogs(monkeypatch):
    """Any dialog on an unattended path fails the test."""
    def refuse(*args, **kwargs):
        raise AssertionError("a dialog was opened on an unattended path")
    for name in ("warning", "information", "critical", "question", "exec"):
        monkeypatch.setattr(QMessageBox, name, refuse)
    monkeypatch.setattr(main_window.MainWindow, "_confirm", refuse)


def activate(window, profile, state=State.RUNNING):
    inst = Instance(profile.id)
    inst.profile = profile.snapshot()
    inst.catalog = window.catalog_for(profile)
    inst.state = state
    inst.url = f"http://127.0.0.1:{profile.port}"
    window.manager._instances[profile.id] = inst
    window._on_state_changed(profile.id)
    return inst


def log_text(window, profile):
    log = window._logs.get(profile.id)
    if log is None:
        return ""
    log._flush()
    return log.toPlainText()


def test_a_clean_start_goes_to_the_manager_and_logs_who_started_it(make, no_dialogs):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    window = make([profile])

    def fake_start(snapshot, *a, **k):
        make.rec["single"].append(snapshot)
        activate(window, snapshot, State.STARTING)   # what the real start does at once
    window.manager.start = fake_start
    result = window.start_unattended([profile], control.SOURCE_RCL)
    assert result.started == [profile.id] and not result.refused and not result.already
    assert [p.id for p in make.rec["single"]] == [profile.id]
    assert "[launcher] Started by rcl." in log_text(window, profile)
    assert window._pending_sources == {}


def test_each_source_has_its_own_log_line(make, no_dialogs):
    profiles = [Profile(name=n, port=p, gpu_mode=GPU_CPU) for n, p in (("A", 8188), ("B", 8189))]
    window = make(profiles)
    window.start_unattended([profiles[0]], control.SOURCE_HTTP)
    assert window._pending_sources[profiles[0].id] == "Started by the control service."
    window.start_unattended([profiles[1]], control.SOURCE_AUTOSTART)
    assert window._pending_sources[profiles[1].id] == "Started at sign-in."


def test_a_warning_refuses_and_nothing_starts(make, no_dialogs):
    first = Profile(name="First", port=8188, gpu_mode=GPU_AUTO)
    second = Profile(name="Second", port=8189, gpu_mode=GPU_AUTO)
    window = make([first, second])
    activate(window, first)
    result = window.start_unattended([second], control.SOURCE_RCL)
    assert result.started == []
    assert any("every GPU" in r for r in result.refused[second.id])
    assert make.rec["single"] == [] and make.rec["many"] == []


def test_an_error_and_low_ram_refuse_with_every_reason(make, no_dialogs):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    window = make([profile])
    ui_support.FakePortWatcher.open_ports = {8188}
    make.reads["ram"] = LOW
    answer = control.handle(window, {"cmd": "start", "name": "a"}, control.SOURCE_RCL)
    assert answer["code"] == control.REFUSED
    text = " ".join(answer["reasons"])
    assert "8188" in text and "3.1 of 64.0 GB" in text
    assert make.rec["single"] == []


def test_a_foreign_server_the_watcher_has_not_seen_yet_is_refused(make, no_dialogs):
    """A cold start by rcl: the command comes before the port watcher's first answer."""
    profile = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    window = make([profile])
    make.reads["open"] = {8188}
    answer = control.handle(window, {"cmd": "start", "name": "A"}, control.SOURCE_RCL)
    assert answer["code"] == control.REFUSED
    assert any("port 8188 is already in use" in r for r in answer["reasons"])
    assert make.rec["single"] == []


def test_the_port_probe_is_skipped_when_the_watcher_knows_or_our_server_has_it(make, no_dialogs):
    a = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    b = Profile(name="B", port=8189, gpu_mode=GPU_CPU)
    window = make([a, b])
    window.start_unattended([b], control.SOURCE_RCL)
    assert make.reads["probes"] == [8189]
    make.reads["probes"].clear()
    ui_support.FakePortWatcher.open_ports = {8189}
    result = window.start_unattended([b], control.SOURCE_RCL)
    assert make.reads["probes"] == [] and b.id in result.refused   # the watcher's answer is enough


def test_quitting_refuses_everything(make, no_dialogs):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    window = make([profile])
    for flag in ("_quitting", "_closing_for_real", "_session_ending"):
        setattr(window, flag, True)
        assert window.start_unattended([profile], control.SOURCE_RCL).unavailable is True
        for request in ({"cmd": "start", "name": "A"}, {"cmd": "stop", "name": "A"}, {"cmd": "stop-all"},
                        {"cmd": "status"}):
            assert control.handle(window, request, control.SOURCE_RCL)["code"] == control.NOT_AVAILABLE
        setattr(window, flag, False)
    assert make.rec["single"] == [] and make.rec["many"] == []


def test_a_stop_command_during_quit_does_not_touch_the_manager(make, no_dialogs, monkeypatch):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    window = make([profile])
    activate(window, profile)
    stops = []
    monkeypatch.setattr(window.manager, "stop", lambda pid: stops.append(pid))
    window._quitting = True
    assert control.handle(window, {"cmd": "stop", "name": "A"}, control.SOURCE_HTTP)["code"] == 5
    assert stops == []


def test_a_stopping_server_is_refused_not_already_running(make, no_dialogs):
    """C4 item 9: rcl --stop then rcl --start must not answer 0 "already running" while nothing starts."""
    profile = Profile(name="Main", port=8188, gpu_mode=GPU_CPU)
    window = make([profile])
    activate(window, profile, State.STOPPING)
    result = window.start_unattended([profile], control.SOURCE_RCL)
    assert result.stopping == [profile.id] and not result.already and not result.started
    answer = control.handle(window, {"cmd": "start", "name": "Main"}, control.SOURCE_RCL)
    assert answer["code"] == control.REFUSED
    assert answer["message"] == "'Main' is stopping. Start it again when it has stopped."
    assert make.rec["single"] == []


def test_a_stopping_server_with_a_restart_waiting_counts_as_already_running(make, no_dialogs):
    profile = Profile(name="Main", port=8188, gpu_mode=GPU_CPU)
    window = make([profile])
    activate(window, profile, State.STOPPING)
    window.manager._restart[profile.id] = (profile.snapshot(), window.catalog_for(profile), 10)
    assert window.start_unattended([profile], control.SOURCE_RCL).already == [profile.id]


@pytest.mark.parametrize("state", [State.RUNNING, State.STARTING])
def test_already_running_is_reported_not_refused(make, no_dialogs, state):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    window = make([profile])
    activate(window, profile, state)
    result = window.start_unattended([profile], control.SOURCE_RCL)
    assert result.already == [profile.id] and not result.refused and not result.started
    answer = control.handle(window, {"cmd": "start", "name": "A"}, control.SOURCE_RCL)
    assert answer["ok"] is True and answer["state"] == "already running"
    assert make.rec["single"] == []


def test_a_queued_one_counts_as_already_running(make, no_dialogs):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    window = make([profile])
    window.manager._queue.append((profile.snapshot(), window.catalog_for(profile), 10))
    assert window.start_unattended([profile], control.SOURCE_RCL).already == [profile.id]


def test_in_the_tray_a_fresh_gpu_reading_is_used(make, no_dialogs):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_LEAST)
    stale = two_cards()        # the old readings: GPU-aaaa has the most free memory
    fresh = [GpuInfo(0, "GPU-aaaa", "NVIDIA GeForce RTX 5090", "0:1", 30000, 32768, 99, 80),
             GpuInfo(1, "GPU-bbbb", "NVIDIA GeForce RTX 4090", "0:2", 1024, 24576, 3, 38)]
    window = make([profile], gpus=stale)
    window._in_tray = True
    make.reads["gpus"] = fresh
    result = window.start_unattended([profile], control.SOURCE_RCL)
    assert result.started == [profile.id]
    assert make.reads["gpu_count"] == 1
    assert make.rec["single"][0].gpu_mode == GPU_SELECT
    assert make.rec["single"][0].gpus[0].uuid == "GPU-bbbb"


def test_with_live_readings_no_extra_reading_is_taken(make, no_dialogs):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_LEAST)
    window = make([profile], gpus=two_cards())
    window.start_unattended([profile], control.SOURCE_RCL)
    assert make.reads["gpu_count"] == 0
    assert make.rec["single"][0].gpus[0].uuid == "GPU-aaaa"


def test_no_readings_yet_takes_one(make, no_dialogs):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_LEAST)
    window = make([profile], gpus=[])     # a cold start: the monitor has nothing yet
    make.reads["gpus"] = two_cards()
    assert window.start_unattended([profile], control.SOURCE_RCL).started == [profile.id]
    assert make.reads["gpu_count"] == 1


def test_a_failed_reading_never_falls_back_to_old_ones(make, no_dialogs):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_LEAST)
    window = make([profile], gpus=two_cards())
    window._in_tray = True
    make.reads["gpus"] = None
    result = window.start_unattended([profile], control.SOURCE_RCL)
    assert result.started == [] and profile.id in result.refused
    assert make.rec["single"] == []


def test_a_batch_refuses_the_later_one_of_a_clash_and_reads_ram_once(make, no_dialogs):
    a = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    b = Profile(name="B", port=8188, gpu_mode=GPU_CPU)     # same port as A
    c = Profile(name="C", port=8190, gpu_mode=GPU_CPU)
    window = make([a, b, c])
    result = window.start_unattended([a, b, c], control.SOURCE_AUTOSTART)
    assert result.started == [a.id, c.id]
    assert list(result.refused) == [b.id]
    (items,) = make.rec["many"]
    assert [p.id for p, _catalog in items] == [a.id, c.id]
    assert make.reads["ram_count"] == 1


def test_a_batch_of_least_profiles_spreads_over_the_cards(make, no_dialogs):
    a = Profile(name="A", port=8188, gpu_mode=GPU_LEAST)
    b = Profile(name="B", port=8189, gpu_mode=GPU_LEAST)
    window = make([a, b], gpus=two_cards())
    result = window.start_unattended([a, b], control.SOURCE_AUTOSTART)
    assert result.started == [a.id, b.id]
    (items,) = make.rec["many"]
    assert [p.gpus[0].uuid for p, _c in items] == ["GPU-aaaa", "GPU-bbbb"]


def test_a_least_pick_leaves_the_card_of_a_later_fixed_one(make, no_dialogs):
    least = Profile(name="Least", port=8188, gpu_mode=GPU_LEAST)
    fixed = Profile(name="Fixed", port=8189, gpu_mode=GPU_SELECT, gpus=[GpuRef("GPU-aaaa")])
    window = make([least, fixed], gpus=two_cards())
    result = window.start_unattended([least, fixed], control.SOURCE_AUTOSTART)
    assert result.started == [least.id, fixed.id]
    (items,) = make.rec["many"]
    assert items[0][0].gpus[0].uuid == "GPU-bbbb"


def test_a_deleted_configuration_is_refused(make, no_dialogs):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    window = make([profile])
    ghost = Profile(name="Ghost", port=8190, gpu_mode=GPU_CPU)
    result = window.start_unattended([ghost], control.SOURCE_RCL)
    assert ghost.id in result.refused and result.started == []


def test_no_dialog_on_any_unattended_path(make, no_dialogs):
    good = Profile(name="Good", port=8188, gpu_mode=GPU_CPU)
    bad = Profile(name="Bad", port=0, gpu_mode=GPU_CPU)
    warn = Profile(name="Warn", port=8189, gpu_mode=GPU_AUTO)
    other = Profile(name="Other", port=8190, gpu_mode=GPU_AUTO)
    window = make([good, bad, warn, other])
    activate(window, other)
    for request in ({"cmd": "start", "name": "Good"}, {"cmd": "start", "name": "Bad"},
                    {"cmd": "start", "name": "Warn"}, {"cmd": "start", "name": "Nope"},
                    {"cmd": "stop", "name": "Other"}, {"cmd": "stop", "name": "Good"},
                    {"cmd": "status"}, {"cmd": "stop-all"}, {"cmd": "bogus"}):
        control.handle(window, request, control.SOURCE_RCL)
    make.reads["ram"] = LOW
    window.start_unattended([good, bad, warn], control.SOURCE_AUTOSTART)
    window._unattended_refusal(good)   # the crash-restart check shares the same rule


# ---------------------------------------------------------------- stop by command
def test_stop_of_a_running_server(make, no_dialogs, monkeypatch):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    window = make([profile])
    inst = activate(window, profile)
    monkeypatch.setattr(inst, "stop", lambda: setattr(inst, "state", State.STOPPING))
    assert window.stop_by_command(profile.id) == "stopping"


def test_stop_of_a_stopped_one(make, no_dialogs):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    window = make([profile])
    assert window.stop_by_command(profile.id) == "not running"


def test_stop_of_a_queued_start(make, no_dialogs):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    window = make([profile])
    window.manager._queue.append((profile.snapshot(), window.catalog_for(profile), 10))
    assert window.manager.state(profile.id) == State.QUEUED
    assert window.stop_by_command(profile.id) == "cancelled"
    assert window.manager.state(profile.id) == State.STOPPED and window.manager._queue == []


def test_stop_of_a_crash_restart_waiting_in_the_queue(make, no_dialogs):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_CPU, restart_on_crash=True)
    window = make([profile])
    inst = activate(window, profile, State.FAILED)
    inst.exit_code = 1
    window.manager._queue.append((profile.snapshot(), window.catalog_for(profile), 10))
    window.manager._auto_ids.add(profile.id)
    assert window.manager.state(profile.id) == State.QUEUED
    assert window.stop_by_command(profile.id) == "cancelled"
    assert window.manager.state(profile.id) == State.FAILED
    assert window.manager._queue == [] and profile.id not in window.manager._auto_ids


def test_stop_of_a_restart_waiting_for_the_old_process(make, no_dialogs):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    window = make([profile])
    activate(window, profile, State.STOPPING)    # the old run is still stopping
    window.manager._restart[profile.id] = (profile.snapshot(), window.catalog_for(profile), 10)
    assert window.stop_by_command(profile.id) == "stopping"
    assert profile.id not in window.manager._restart   # the new run will not start


def test_stop_of_a_restart_whose_old_process_has_ended(make, no_dialogs):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    window = make([profile])
    activate(window, profile, State.STOPPED)
    window.manager._restart[profile.id] = (profile.snapshot(), window.catalog_for(profile), 10)
    assert window.manager.state(profile.id) == State.QUEUED
    assert window.stop_by_command(profile.id) == "cancelled"
    window.manager._run_restart(profile.id)          # the pending second half finds nothing to do
    assert make.rec["single"] == []


def test_stop_all_by_command(make, no_dialogs, monkeypatch):
    window = make([Profile(name="A", port=8188)])
    calls = []
    monkeypatch.setattr(window.manager, "stop_all", lambda: calls.append(1))
    assert control.handle(window, {"cmd": "stop-all"}, control.SOURCE_RCL)["ok"] is True
    assert calls == [1]


# ---------------------------------------------------------------- status
def test_status_shape(make, no_dialogs):
    from rulz_comfy_launcher.comfyapi import DeviceStatus, ServerStatus
    a = Profile(name="A", port=8188, gpu_mode=GPU_CPU, checked=True)
    b = Profile(name="B", port=8189, gpu_mode=GPU_CPU)
    window = make([a, b])
    inst = activate(window, a)
    inst.profile.port = 9000           # started with another port than the saved one
    inst.url = "http://127.0.0.1:9000"
    answer = control.handle(window, {"cmd": "status"}, control.SOURCE_RCL)
    first, second = answer["configurations"]
    assert first == {"name": "A", "id": a.id, "state": "running", "port": 9000, "url": "http://127.0.0.1:9000",
                     "status": None, "responding": None, "checked": True}
    assert second == {"name": "B", "id": b.id, "state": "stopped", "port": 8189, "url": "http://127.0.0.1:8189",
                      "status": None, "responding": None, "checked": False}
    window._statuses[a.id] = ServerStatus(1, 2, (DeviceStatus("cuda:0", 0, 0, 0, 0),), 0.0)
    window._responding[a.id] = True
    first = control.handle(window, {"cmd": "status"}, control.SOURCE_RCL)["configurations"][0]
    assert first["status"].startswith("1 running") and first["responding"] is True
    window._responding[a.id] = False
    first = control.handle(window, {"cmd": "status"}, control.SOURCE_RCL)["configurations"][0]
    assert first["status"] is None and first["responding"] is False


# ---------------------------------------------------------------- --minimized on the real window
class FakeTray:
    def __init__(self):
        self.messages: list[tuple] = []

    def showMessage(self, *args):
        self.messages.append(args)

    def setToolTip(self, text):
        pass

    def hide(self):
        pass


def test_start_hidden_goes_to_the_tray_quietly(make, monkeypatch):
    window = make([Profile(name="A", port=8188)])
    window.show()
    stops = []
    monkeypatch.setattr(window.gpu_monitor, "stop", lambda: stops.append(1))
    tray = FakeTray()
    monkeypatch.setattr(main_window.QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: True))
    window._tray = None                                   # the notification area was not there at start
    monkeypatch.setattr(window, "_build_tray", lambda: setattr(window, "_tray", tray))
    old_notifier = window.notifier
    assert window.start_hidden() is True
    assert window._tray is tray
    assert window.notifier is not old_notifier and window.notifier._tray is tray   # messages reach the new icon
    assert not window.isVisible() and window._in_tray is True and stops == [1]
    assert tray.messages == []                            # no "still running here" hint at sign-in
    window.notifier.crashed("A", 1)
    assert len(tray.messages) == 1


def test_start_hidden_without_a_tray_leaves_the_window_alone(make, monkeypatch):
    window = make([Profile(name="A", port=8188)])
    monkeypatch.setattr(main_window.QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: False))
    window._tray = None
    assert window.ensure_tray() is False
    assert window.start_hidden() is False
    assert window._in_tray is False


def test_autostart_flag_defaults_off(make):
    assert make([Profile(name="A", port=8188)]).autostart_requested is False


def test_a_start_by_command_while_the_delete_question_is_open_keeps_the_configuration(make, monkeypatch):
    profile = Profile(name="A", port=8188, gpu_mode=GPU_CPU)
    window = make([profile, Profile(name="B", port=8189)])
    window._select_profile(profile)
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: shown.append(a))

    def answer_yes_after_a_command(*args, **kwargs):
        window.manager._queue.append((profile.snapshot(), window.catalog_for(profile), 10))   # rcl started it
        return True
    monkeypatch.setattr(window, "_confirm", answer_yes_after_a_command)
    window._delete_profile()
    assert window.store.find(profile.id) is profile and shown
