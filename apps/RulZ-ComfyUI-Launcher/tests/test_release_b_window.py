"""Release B in the window: server status in the list and header, "Not responding", the idle stop,
and the "least used GPU" choice at start. Offscreen; the status poller, the GPU monitor and WSL are
stubs, and the idle clock is a fake one."""
from __future__ import annotations

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QObject, QTimer, Signal
from PySide6.QtWidgets import QApplication, QMessageBox

import ui_support
from rulz_comfy_launcher.comfyapi import DeviceStatus, ServerStatus
from rulz_comfy_launcher.gpus import GpuInfo
from rulz_comfy_launcher.idle import IdleTracker
from rulz_comfy_launcher.instance import Instance, State
from rulz_comfy_launcher.model import GPU_AUTO, GPU_LEAST, GPU_SELECT, GpuRef, Profile
from rulz_comfy_launcher.ui import main_window, theme
from rulz_comfy_launcher.wslmem import MemInfo

GIB = 1024 ** 3
FINE = MemInfo(64 * 1024 * 1024, 40 * 1024 * 1024)


class FakePoller(QObject):
    """Stands in for StatusPoller: records what the window asks of it; tests emit its signals."""
    status = Signal(str, object)
    responding = Signal(str, bool)
    round_failed = Signal(str)
    jobs = Signal(str, object)

    def __init__(self, interval_ms=5000, timeout_ms=3000, fail_limit=3, parent=None):
        super().__init__(parent)
        self.interval = interval_ms
        self.urls: dict[str, str] = {}
        self.calls: list[tuple] = []
        self.all_unwatched = 0

    def watch(self, profile_id, url):
        self.calls.append(("watch", profile_id, url))
        self.urls[profile_id] = url

    def read_jobs(self, profile_id):
        return False

    def unwatch(self, profile_id):
        if profile_id in self.urls:
            self.calls.append(("unwatch", profile_id))
        self.urls.pop(profile_id, None)

    def unwatched_all(self):
        self.all_unwatched += 1
        self.urls.clear()

    def watched(self):
        return list(self.urls)

    def set_interval(self, interval_ms):
        self.interval = interval_ms

    def poll_now(self):
        pass


class FakeRamMonitor(QObject):
    updated = Signal(object)
    unavailable = Signal(str)

    def __init__(self, job=None, interval_seconds=5, parent=None):
        super().__init__(parent)
        self.running = False
        self.last = None
        self.last_age = None

    def start(self, distro="", user=""):
        self.running = True

    def stop(self):
        self.running = False


class Recorder:
    def __init__(self):
        self.calls: list[tuple] = []

    def __getattr__(self, name):
        def call(*args):
            self.calls.append((name, *args))
        return call


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def make(qapp, tmp_path, monkeypatch):
    windows = []
    monkeypatch.setattr(main_window, "WslMemoryMonitor", FakeRamMonitor)
    monkeypatch.setattr(main_window, "StatusPoller", FakePoller)
    monkeypatch.setattr(main_window.wslmem, "read_once", lambda *a, **k: FINE)

    def build(profiles=None, **kwargs):
        window = ui_support.make_window(tmp_path, monkeypatch, profiles=profiles, **kwargs)
        window.notifier = Recorder()
        window.clock = Clock()
        window.idle = IdleTracker(window.clock)
        window.show()
        qapp.processEvents()
        windows.append(window)
        return window

    yield build
    for window in windows:
        ui_support.close_window(window)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


def activate(window, profile: Profile, state: State = State.RUNNING) -> Instance:
    """An instance that looks active, without starting anything."""
    inst = Instance(profile.id)
    inst.profile = profile.snapshot()
    inst.catalog = window.catalog_for(profile)
    inst.state = state
    inst.url = f"http://127.0.0.1:{profile.port}"
    window.manager._instances[profile.id] = inst
    window._on_state_changed(profile.id)
    return inst


def end(window, inst: Instance, state: State = State.STOPPED):
    inst.state = state
    window._on_state_changed(inst.profile_id)


def status(running=0, pending=0, torch_gb=14.2, free_gb=6.1, name="cuda:0 NVIDIA GeForce RTX 4090 : cudaMallocAsync"):
    device = DeviceStatus(name=name, index=0, vram_total=24 * GIB, vram_free=int(free_gb * GIB),
                          torch_vram_total=int(torch_gb * GIB))
    return ServerStatus(running, pending, (device,), 0.0)


def log_text(window, profile) -> str:
    log = window._logs.get(profile.id)
    if log is None:
        return ""
    log._flush()   # the view shows fed text on a short timer
    return log.toPlainText()


def row_text(window, profile) -> str:
    return window._rows[profile.id].toolTip()


# ---------------------------------------------------------------- status in the list and header
def test_running_row_shows_the_status_text(make):
    profile = Profile(name="A", port=8188)
    window = make([profile])
    activate(window, profile)
    assert "Running" in row_text(window, profile)
    window.status_poller.status.emit(profile.id, status(2, 5))
    assert "2 running · 5 waiting · 14.2 GB" in row_text(window, profile)
    window.status_poller.status.emit(profile.id, status(0, 0))
    assert "Idle · 14.2 GB" in row_text(window, profile)
    assert window.pill.text() == "Running"   # the header keeps the state word


def test_header_line_shows_this_server_and_the_card(make):
    profile = Profile(name="A", port=8188)
    window = make([profile])
    assert window.server_line.isHidden()
    activate(window, profile)
    window.status_poller.status.emit(profile.id, status(1, 0, torch_gb=14.2, free_gb=6.1))
    assert not window.server_line.isHidden()
    assert window.server_line.text() == "This server: 14.2 GB on RTX 4090  ·  card free: 6.1 GB"


def test_header_line_has_one_line_for_each_card_and_skips_the_cpu(make):
    profile = Profile(name="A", port=8188)
    window = make([profile])
    activate(window, profile)
    cards = tuple(DeviceStatus(f"cuda:{i} NVIDIA GeForce RTX 40{i}0 : cudaMallocAsync", i, 24 * GIB,
                               8 * GIB, 4 * GIB) for i in range(2))
    cpu = DeviceStatus("cpu", 0, 0, 0, 0)
    window.status_poller.status.emit(profile.id, ServerStatus(0, 0, cards + (cpu,), 0.0))
    assert len(window.server_line.text().split("\n")) == 2


def test_header_line_only_for_the_selected_running_server(make):
    a, b = Profile(name="A", port=8188), Profile(name="B", port=8189)
    window = make([a, b])
    activate(window, a)
    activate(window, b)
    window.status_poller.status.emit(a.id, status())
    window.status_poller.status.emit(b.id, status(torch_gb=3.0))
    assert "14.2 GB" in window.server_line.text()
    window._select_profile(b)
    assert "3.0 GB" in window.server_line.text()


def test_a_late_reading_of_a_stopped_server_is_ignored(make):
    profile = Profile(name="A", port=8188)
    window = make([profile])
    inst = activate(window, profile)
    end(window, inst)
    window.status_poller.status.emit(profile.id, status(1, 1))
    assert profile.id not in window._statuses
    assert "waiting" not in row_text(window, profile)


def test_stopping_clears_the_status_and_the_header_line(make):
    profile = Profile(name="A", port=8188)
    window = make([profile])
    inst = activate(window, profile)
    window.status_poller.status.emit(profile.id, status(1, 0))
    end(window, inst, State.STOPPING)
    assert profile.id not in window._statuses and window.server_line.isHidden()


# ---------------------------------------------------------------- not responding
def test_not_responding_shows_a_yellow_state_and_logs_it(make):
    profile = Profile(name="A", port=8188)
    window = make([profile])
    activate(window, profile)
    window.status_poller.status.emit(profile.id, status(1, 0))
    window.status_poller.responding.emit(profile.id, False)
    assert window.pill.text() == "Not responding"
    assert window.pill._tone == theme.TONE_BUSY      # the warn colour, not the red of a failure
    assert window._rows[profile.id].dot._tone == theme.TONE_BUSY
    assert "Not responding" in row_text(window, profile) and "running" not in row_text(window, profile)
    assert window.server_line.isHidden()
    text = log_text(window, profile)
    assert "[launcher] ComfyUI has not answered for 15 s. It may be busy loading a model, or stuck." in text
    assert window.manager.state(profile.id) == State.RUNNING   # never stopped by this
    assert window.notifier.calls == [("not_responding", "A")]
    window.status_poller.responding.emit(profile.id, True)
    assert window.notifier.calls == [("not_responding", "A")]   # nothing when it answers again


def test_not_responding_uses_the_slower_interval_in_the_seconds(make):
    profile = Profile(name="A", port=8188)
    window = make([profile])
    activate(window, profile)
    window._hide_to_tray()
    window.status_poller.responding.emit(profile.id, False)
    assert "has not answered for 45 s" in log_text(window, profile)


def test_answering_again_goes_back_to_normal(make):
    profile = Profile(name="A", port=8188)
    window = make([profile])
    activate(window, profile)
    window.status_poller.responding.emit(profile.id, False)
    window.status_poller.responding.emit(profile.id, True)
    window.status_poller.status.emit(profile.id, status(0, 3))
    assert window.pill.text() == "Running" and window.pill._tone == theme.TONE_OK
    assert "0 running · 3 waiting" in row_text(window, profile)
    assert "[launcher] ComfyUI answers again." in log_text(window, profile)


def test_responding_signal_of_a_stopped_server_is_ignored(make):
    profile = Profile(name="A", port=8188)
    window = make([profile])
    inst = activate(window, profile)
    end(window, inst)
    window.status_poller.responding.emit(profile.id, False)
    assert window.pill.text() == "Stopped" and log_text(window, profile) == ""


# ---------------------------------------------------------------- the poller follows the instance
def test_poller_watches_a_running_server_and_stops_with_it(make):
    profile = Profile(name="A", port=8190)
    window = make([profile])
    poller = window.status_poller
    inst = activate(window, profile, State.STARTING)
    assert poller.watched() == []                  # not before it is ready
    inst.state = State.RUNNING
    window._on_state_changed(profile.id)
    assert poller.urls == {profile.id: "http://127.0.0.1:8190"}
    end(window, inst, State.STOPPING)
    assert poller.watched() == []
    assert poller.calls == [("watch", profile.id, "http://127.0.0.1:8190"), ("unwatch", profile.id)]


def test_poller_is_slower_while_hidden_in_the_tray_and_quick_again_when_shown(make):
    window = make([Profile(name="A")])
    assert window.status_poller.interval == 5000
    window._hide_to_tray()
    assert window.status_poller.interval == 15000
    window.show_and_raise()
    assert window.status_poller.interval == 5000


def test_quitting_stops_every_watch(make, monkeypatch):
    profile = Profile(name="A", port=8188)
    window = make([profile])
    activate(window, profile)
    monkeypatch.setattr(main_window.QApplication, "quit", staticmethod(lambda: None))
    window._finish_quit()
    assert window.status_poller.all_unwatched == 1 and window.status_poller.watched() == []


# ---------------------------------------------------------------- idle stop
@pytest.fixture
def stops(monkeypatch):
    calls: list[str] = []

    def install(window):
        monkeypatch.setattr(window.manager, "stop", lambda pid: calls.append(pid))
        return calls

    return install


def tick(window, profile, minutes: float, reading=None):
    window.clock.now += minutes * 60
    window.status_poller.status.emit(profile.id, reading or status(0, 0))


def test_idle_server_gets_a_warning_and_then_a_stop(make, stops):
    profile = Profile(name="A", port=8188, idle_stop_minutes=30)
    window = make([profile])
    calls = stops(window)
    activate(window, profile)
    assert window.idle.tracked(profile.id)
    tick(window, profile, 0)                        # the first reading starts the idle clock
    tick(window, profile, 10)
    tick(window, profile, 19)                       # 29 minutes: one minute left
    assert "Idle for 29 minutes: stopping in 1 minute unless a job starts." in log_text(window, profile)
    assert "stops in 1 minute" in window.statusBar().currentMessage()
    assert window.notifier.calls == [("idle_stopping", "A")]
    assert calls == []
    tick(window, profile, 1)
    assert calls == [profile.id]
    assert "[launcher] Idle for 30 minutes: stopping the server (Ctrl+C)." in log_text(window, profile)
    tick(window, profile, 5)
    assert calls == [profile.id]                    # one stop only


def test_a_job_resets_the_idle_time(make, stops):
    profile = Profile(name="A", port=8188, idle_stop_minutes=30)
    window = make([profile])
    calls = stops(window)
    activate(window, profile)
    tick(window, profile, 25)
    tick(window, profile, 3, status(1, 0))          # a job runs
    tick(window, profile, 20)
    assert calls == [] and "Idle for" not in log_text(window, profile)


def test_no_idle_stop_without_readings(make, stops):
    profile = Profile(name="A", port=8188, idle_stop_minutes=30)
    window = make([profile])
    calls = stops(window)
    activate(window, profile)
    window.clock.now += 3 * 3600                    # hours, and not one reading
    window.status_poller.responding.emit(profile.id, True)   # no reading in it either
    assert calls == []
    tick(window, profile, 1)
    assert calls == []                              # the clock started with the first answer


def test_no_idle_stop_while_not_responding(make, stops):
    profile = Profile(name="A", port=8188, idle_stop_minutes=30)
    window = make([profile])
    calls = stops(window)
    activate(window, profile)
    tick(window, profile, 28)
    window.status_poller.responding.emit(profile.id, False)
    window.clock.now += 3 * 3600
    window.status_poller.responding.emit(profile.id, True)   # it answers again after hours
    assert calls == []
    tick(window, profile, 1)                        # the old numbers do not count as idle time
    assert calls == []
    tick(window, profile, 29)
    assert calls == [profile.id]


def test_idle_zero_is_not_tracked(make, stops):
    profile = Profile(name="A", port=8188, idle_stop_minutes=0)
    window = make([profile])
    calls = stops(window)
    activate(window, profile)
    assert not window.idle.tracked(profile.id)
    tick(window, profile, 600)
    assert calls == []


def test_idle_uses_the_value_the_server_started_with(make, stops):
    profile = Profile(name="A", port=8188, idle_stop_minutes=0)
    window = make([profile])
    calls = stops(window)
    activate(window, profile)
    profile.idle_stop_minutes = 5                   # edited while it runs: applies from the next start
    window._on_state_changed(profile.id)
    assert not window.idle.tracked(profile.id)
    tick(window, profile, 60)
    assert calls == []


def test_idle_tracking_ends_with_the_server(make):
    profile = Profile(name="A", port=8188, idle_stop_minutes=30)
    window = make([profile])
    inst = activate(window, profile)
    assert window.idle.tracked(profile.id)
    end(window, inst, State.STOPPING)
    assert not window.idle.tracked(profile.id)


def test_idle_stop_is_a_normal_stop_the_notifier_calls_a_stop(make):
    """The window uses manager.stop (Ctrl+C first), never force_stop."""
    profile = Profile(name="A", port=8188, idle_stop_minutes=2)
    window = make([profile])
    seen = []
    window.manager.stop = lambda pid: seen.append(("stop", pid))
    window.manager.force_stop = lambda pid: seen.append(("force", pid))
    activate(window, profile)
    tick(window, profile, 0)
    tick(window, profile, 2)
    assert seen == [("stop", profile.id)]


def test_a_missed_reading_restarts_the_idle_time(make, stops):
    profile = Profile(name="A", port=8188, idle_stop_minutes=30)
    window = make([profile])
    calls = stops(window)
    activate(window, profile)
    tick(window, profile, 0)
    tick(window, profile, 29.9)
    window.status_poller.round_failed.emit(profile.id)    # one failed round, not yet "not responding"
    tick(window, profile, 0.5)
    assert calls == []                              # 30.4 minutes since start, but only 0.5 since the gap
    tick(window, profile, 30)
    assert calls == [profile.id]


def test_idle_time_before_the_first_reading_never_counts(make, stops):
    profile = Profile(name="A", port=8188, idle_stop_minutes=30)
    window = make([profile])
    calls = stops(window)
    activate(window, profile)
    tick(window, profile, 45)                       # first answer only after 45 minutes
    assert calls == []


# ---------------------------------------------------------------- editor
def test_editor_loads_and_saves_the_idle_stop(make):
    profile = Profile(name="A", idle_stop_minutes=45)
    other = Profile(name="B", port=8189)
    window = make([profile, other])
    editor = window.editor
    assert editor.idle_stop.isChecked() and editor.idle_stop_minutes.value() == 45
    assert editor.idle_stop_minutes.isEnabled()
    editor.idle_stop_minutes.setValue(90)
    assert profile.idle_stop_minutes == 90
    editor.idle_stop.setChecked(False)
    assert profile.idle_stop_minutes == 0 and not editor.idle_stop_minutes.isEnabled()
    window._select_profile(other)
    assert not editor.idle_stop.isChecked() and editor.idle_stop_minutes.value() == 30
    editor.idle_stop.setChecked(True)               # ticking starts at 30
    assert other.idle_stop_minutes == 30 and editor.idle_stop_minutes.isEnabled()
    editor.idle_stop_minutes.setValue(1440)
    assert other.idle_stop_minutes == 1440
    assert "Ctrl+C" in editor.idle_stop.toolTip()


# ---------------------------------------------------------------- least used GPU
def two_cards():
    return [GpuInfo(0, "GPU-aaaa", "NVIDIA GeForce RTX 5090", "0:1", 9216, 32768, 41, 56),
            GpuInfo(1, "GPU-bbbb", "NVIDIA GeForce RTX 4090", "0:2", 1024, 24576, 3, 38)]


@pytest.fixture
def starts(monkeypatch):
    """Records what a start does, so nothing reaches WSL."""
    rec = {"single": [], "many": [], "warned": []}

    def install(window):
        monkeypatch.setattr(window, "_request_catalog", lambda *a, **k: None)
        monkeypatch.setattr(window.manager, "start", lambda profile, *a, **k: rec["single"].append(profile))
        monkeypatch.setattr(window.manager, "start_many", lambda items, *a, **k: rec["many"].append(items))
        monkeypatch.setattr(window, "_confirm", lambda *a, **k: True)
        monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text, *a, **k: rec["warned"].append((title, text)))
        return rec

    return install


def least(name, port, allowed=()):
    return Profile(name=name, port=port, gpu_mode=GPU_LEAST, gpus=[GpuRef(u) for u in allowed])


def test_a_batch_of_least_profiles_spreads_over_the_cards(make, starts):
    a, b = least("A", 8188), least("B", 8189)
    window = make([a, b], gpus=two_cards())
    rec = starts(window)
    window._start_profiles([a, b])
    assert rec["warned"] == []
    (items,) = rec["many"]
    picked = [p.gpus[0].uuid for p, _catalog in items]
    assert picked == ["GPU-aaaa", "GPU-bbbb"]
    assert all(p.gpu_mode == GPU_SELECT for p, _catalog in items)
    assert [p.id for p, _c in items] == [a.id, b.id]
    assert a.gpu_mode == GPU_LEAST                  # the saved configuration is untouched


def test_a_fixed_card_later_in_the_batch_counts_as_taken(make, starts):
    """A least-used configuration listed first must not take the card a later fixed one needs."""
    new = least("New", 8188)
    fixed = Profile(name="Fixed", port=8190, gpu_mode=GPU_SELECT, gpus=[GpuRef("GPU-aaaa")])
    window = make([new, fixed], gpus=two_cards())
    rec = starts(window)
    window._start_profiles([new, fixed])
    assert rec["warned"] == []
    (items,) = rec["many"]
    assert [p.gpus[0].uuid for p, _catalog in items] == ["GPU-bbbb", "GPU-aaaa"]


def test_a_running_server_makes_its_card_count_as_taken(make, starts):
    busy = Profile(name="Busy", port=8190, gpu_mode=GPU_SELECT, gpus=[GpuRef("GPU-aaaa")])
    new = least("New", 8188)
    window = make([busy, new], gpus=two_cards())
    rec = starts(window)
    activate(window, busy)
    window._start_profiles([new])
    assert rec["single"][0].gpus[0].uuid == "GPU-bbbb"


def test_the_allowed_list_limits_the_choice(make, starts):
    new = least("New", 8188, allowed=["GPU-bbbb"])
    window = make([new], gpus=two_cards())
    rec = starts(window)
    window._start_profiles([new])
    assert rec["single"][0].gpus[0].uuid == "GPU-bbbb"


def test_a_least_profile_without_a_card_gives_cannot_start(make, starts):
    new = least("New", 8188)
    window = make([new], gpus=[])                   # no readings at all
    rec = starts(window)
    window._start_profiles([new])
    assert rec["single"] == [] and rec["many"] == []
    assert len(rec["warned"]) == 1
    title, text = rec["warned"][0]
    assert title == "Cannot start" and "New:" in text and "No GPU readings are available" in text


def test_one_unresolvable_profile_stops_the_whole_batch(make, starts):
    ok = least("Ok", 8188)
    bad = least("Bad", 8189, allowed=["GPU-gone"])
    window = make([ok, bad], gpus=two_cards())
    rec = starts(window)
    window._start_profiles([ok, bad])
    assert rec["single"] == [] and rec["many"] == []
    assert rec["warned"][0][0] == "Cannot start" and "None of the allowed GPUs" in rec["warned"][0][1]


def test_the_checks_see_the_picked_card(make, starts):
    """A least profile whose pick is the card a running server uses gets the usual same-GPU warning."""
    busy = Profile(name="Busy", port=8190, gpu_mode=GPU_SELECT, gpus=[GpuRef("GPU-aaaa", "RTX 5090")])
    new = least("New", 8188, allowed=["GPU-aaaa"])
    window = make([busy, new], gpus=two_cards())
    rec = starts(window)
    asked = []
    window._confirm = lambda title, text, ok, danger=False: asked.append(text) or True
    activate(window, busy)
    window._start_profiles([new])
    assert asked and "both use" in asked[0] and "Busy" in asked[0]
    assert rec["single"][0].gpus[0].uuid == "GPU-aaaa"


def test_the_reason_is_in_the_log_of_the_run(make, starts, monkeypatch):
    new = least("New", 8188)
    window = make([new], gpus=two_cards())
    rec = starts(window)
    window._start_profiles([new])
    assert "Picked GPU 0" not in log_text(window, new)   # not before the run begins
    started = rec["single"][0]
    activate(window, started, State.STARTING)
    text = log_text(window, new)
    assert "[launcher] Picked GPU 0 (NVIDIA GeForce RTX 5090)" in text
    assert new.id not in window._pending_reasons


def test_a_start_that_never_happens_leaves_no_stale_reason(make, starts):
    new = least("New", 8188)
    window = make([new], gpus=two_cards())
    starts(window)
    window._start_profiles([new])
    assert new.id in window._pending_reasons
    window._on_state_changed(new.id)                # nothing is running or queued
    assert window._pending_reasons == {}


def test_other_gpu_modes_start_as_before(make, starts):
    plain = Profile(name="Plain", port=8188, gpu_mode=GPU_AUTO)
    window = make([plain], gpus=two_cards())
    rec = starts(window)
    window._start_profiles([plain])
    assert rec["single"] == [plain]
    assert window._pending_reasons == {}


def test_a_restart_picks_again_with_its_own_card_free(make, monkeypatch):
    profile = least("A", 8188)
    window = make([profile], gpus=two_cards())
    monkeypatch.setattr(window, "_confirm", lambda *a, **k: True)
    monkeypatch.setattr(window, "_request_catalog", lambda *a, **k: None)
    picked = []
    monkeypatch.setattr(window.manager, "restart", lambda p, *a, **k: picked.append(p))
    running = profile.snapshot()
    running.gpu_mode, running.gpus = GPU_SELECT, [GpuRef("GPU-aaaa")]
    inst = Instance(profile.id)
    inst.profile, inst.state, inst.url = running, State.RUNNING, "http://127.0.0.1:8188"
    inst.catalog = window.catalog_for(profile)
    window.manager._instances[profile.id] = inst
    window._on_state_changed(profile.id)
    # A running server's queue is looked at before a restart: this one is idle.
    monkeypatch.setattr(window.status_poller, "read_queue",
                        lambda url, done, timeout_ms: QTimer.singleShot(0, window, lambda: done((0, 0))),
                        raising=False)
    window._restart_current()
    QCoreApplication.processEvents()
    assert picked[0].gpus[0].uuid == "GPU-aaaa"     # its own card is not "taken" by itself


def test_least_profile_shows_in_the_list_and_the_command_box(make):
    profile = least("A", 8188)
    window = make([profile], gpus=two_cards())
    assert "least used GPU" in row_text(window, profile)
    assert "(picked at start)" in window.editor.preview.toPlainText()


def test_the_unattended_check_accepts_a_resolved_snapshot(make):
    """A crash restart reuses the started-with snapshot, which already has a real card."""
    snapshot = Profile(name="A", port=8188, gpu_mode=GPU_SELECT, gpus=[GpuRef("GPU-aaaa")])
    window = make([snapshot], gpus=two_cards())
    assert window._unattended_refusal(snapshot) is None
