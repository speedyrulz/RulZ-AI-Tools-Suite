"""The phone alerts in the window: what the real InstanceManager's events send, and the dialog. The channels
are local HTTP servers; no request leaves the PC."""
from __future__ import annotations

import json
import time

import pytest
from PySide6.QtWidgets import QDialogButtonBox, QLabel, QLineEdit, QMessageBox

from rulz_comfy_launcher import alerts as A
from rulz_comfy_launcher.jobs import FAILED, Job, parse_jobs
from rulz_comfy_launcher.ui import alerts_ui, main_window
from test_alerts import Server, until
from test_comfyapi_idle import pump, qapp   # noqa: F401
from test_control import log_text
from test_jobs import Window, done
from test_render_guard import cpu, rig   # noqa: F401
from test_drive_check_window import check   # noqa: F401
from test_switch_window import _other_backends, card, make   # noqa: F401

SECRET = "s3cr3t-hook"
REASON = "Sizes differ: /home/me/private/a cat on a mat.png"


@pytest.fixture
def server():
    made = Server()
    yield made
    made.close()


def wire(window, server, clock=None, **channel):
    """One webhook channel at the local server; returns the events the window hands over."""
    phone = window.phone
    phone.alerts.configure([A.Channel(A.WEBHOOK, url=f"{server.base}/{SECRET}", **channel)])
    if clock is not None:
        phone.alerts._clock = phone._failures._clock = clock
    events = []
    real = phone.alerts.send

    def send(event, adapt=None):
        told = [adapt(c) for c in phone.alerts.channels if c.enabled and event.kind in c.events] if adapt else [event]
        events.extend(e for e in told if e is not None)
        return real(event, adapt) if adapt else real(event)
    phone.alerts.send = send
    return events


def received(server, count):
    until(lambda: len(server.requests) >= count)
    time.sleep(0.05)
    assert len(server.requests) == count
    return [json.loads(body)["event"] for _, _, body in server.requests]


def kinds(events):
    return [e.kind for e in events]


def fail(job_id, ended=2_000_000, node="KSampler"):
    return Job(job_id, FAILED, ended - 13000, ended - 12000, ended, node, REASON, "torch.OutOfMemoryError")


def restart_now(r):
    """The queued crash restart, without its wait."""
    r.manager._queue_timer.stop()
    r.manager._start_head()


# ================================================================ crashes
def test_off_by_default(rig):   # noqa: F811
    a = cpu("A", 8188, restart_on_crash=True)
    r = rig([a])
    inst = r.start(a)
    inst.end(1)
    assert r.w.phone.alerts.channels == () and r.w.phone.alerts._workers == []
    assert not r.w.phone.alerts.path.exists()


def test_crash_restart_and_gave_up_each_once(rig, server):   # noqa: F811
    a = cpu("A", 8188, restart_on_crash=True, restart_max_tries=1)
    r = rig([a])
    events = wire(r.w, server)
    r.start(a).end(3)
    assert kinds(events) == [A.CRASHED]
    restart_now(r)
    r.manager.instance(a.id).run()
    r.manager.instance(a.id).end(3)
    assert kinds(events) == [A.CRASHED, A.CRASHED, A.GAVE_UP]
    assert [e.server_id for e in events] == [a.id] * 3 and events[-1].tries == 1
    assert [e["kind"] for e in received(server, 3)] == ["crashed", "crashed", "gave_up"]


def test_a_refused_restart_sends_no_reason(rig, server):   # noqa: F811
    a = cpu("A", 8188, restart_on_crash=True)
    r = rig([a])
    events = wire(r.w, server)
    r.manager._unattended_check = lambda profile: f"the folder {REASON} is gone"
    r.start(a).end(3)
    restart_now(r)
    assert kinds(events) == [A.CRASHED, A.GAVE_UP] and events[-1].tries == 0
    data = received(server, 2)
    assert data[1] == {"kind": "gave_up", "server": "A", "tries": 0}
    assert b"cat on a mat" not in server.requests[1][2]


def test_a_server_that_keeps_running_and_is_gone(rig, server):   # noqa: F811
    a = cpu("A", 8188)
    r = rig([a])
    events = wire(r.w, server)
    r.manager.detached_gone.emit(a.id)
    assert kinds(events) == [A.CRASHED] and events[0].exit_code is None


@pytest.mark.parametrize("how", ["stop", "force", "stop all", "restart"])
def test_a_stop_on_purpose_sends_nothing(rig, server, how):   # noqa: F811
    a = cpu("A", 8188, restart_on_crash=True)
    r = rig([a])
    events = wire(r.w, server)
    inst = r.start(a)
    r.read(a, False)
    {"stop": lambda: r.manager.stop(a.id), "force": lambda: r.manager.force_stop(a.id),
     "stop all": r.manager.stop_all,
     "restart": lambda: r.manager.restart(a, r.w.catalog_for(a))}[how]()
    inst.end(1)
    r.w._on_round_failed(a.id)
    r.w._on_responding(a.id, False)      # a late verdict about a server that has ended
    assert events == []


@pytest.mark.parametrize("held", ["_stop_when_done", "_held_for_switch"])
def test_a_crash_before_a_deferred_stop_or_switch_is_one_alert(rig, server, held):   # noqa: F811
    a = cpu("A", 8188, restart_on_crash=True)
    r = rig([a])
    events = wire(r.w, server)
    inst = r.start(a)
    getattr(r.manager, held).add(a.id)
    inst.end(1)
    assert kinds(events) == [A.CRASHED]


def test_not_responding_once_in_15_minutes(rig, server):   # noqa: F811
    a = cpu("A", 8188)
    r = rig([a])
    r.w.store.settings.notify_crash = False              # the tray's settings do not decide
    wire(r.w, server, r.clock)
    r.start(a)
    r.silence(a)
    r.read(a, False)
    r.silence(a)
    assert [e["kind"] for e in received(server, 1)] == ["not_responding"]
    r.clock.now += 15 * 60
    r.silence(a)
    received(server, 2)


# ================================================================ jobs
def test_the_error_type_is_kept_apart_from_the_text():
    error = {"exception_type": "torch.OutOfMemoryError", "exception_message": REASON, "node_type": "KSampler"}
    job, = parse_jobs({"jobs": [{"id": "a", "status": "failed", "execution_error": error}]})
    assert (job.error, job.node) == ("torch.OutOfMemoryError", "KSampler")


@pytest.mark.parametrize("tray", ["on", "off", "none"])
def test_job_failed_whatever_the_tray_does(rig, server, tray):   # noqa: F811
    on = tray == "on"
    t = Window(rig, cpu("A", 8188), notify_job_failed=on, notify_queue_done=on)
    if tray == "none":
        t.r.w.notifier = None
    wire(t.r.w, server, t.r.clock)
    t.busy(2)
    t.history = [fail("a")]
    t.busy(3)
    data, = received(server, 1)
    assert data == {"kind": "job_failed", "server": "A", "node_type": "KSampler",
                    "error_type": "torch.OutOfMemoryError", "failed": 1}
    assert b"cat" not in server.requests[0][2] and b"/home" not in server.requests[0][2]


def test_failures_are_held_back_for_a_minute_and_counted(rig, server):   # noqa: F811
    t = Window(rig, cpu("A", 8188), notify_job_failed=False)
    events = wire(t.r.w, server, t.r.clock)
    t.busy(2)
    t.history = [fail("a")]
    t.busy(3)
    t.history += [fail("b", 2_000_001), fail("c", 2_000_002)]
    t.busy(3)
    assert len(events) == 1
    t.busy(12)
    assert [(e.kind, e.failed) for e in events] == [(A.JOB_FAILED, 1), (A.JOB_FAILED, 2)]
    assert received(server, 2)[1]["failed"] == 2


def test_queue_finished_follows_the_2_4_0_rules(rig, server):   # noqa: F811
    t = Window(rig, cpu("A", 8188), notify_queue_done=False, notify_job_failed=False)
    events = wire(t.r.w, server, t.r.clock)
    t.busy(2)
    t.history = [done("short", 2_000_000)]
    t.idle()
    assert events == []                                  # under a minute, nothing failed
    t.busy(13)
    t.history += [done("a", 2_100_000), done("b", 2_100_001)]
    t.idle()
    t.idle()
    assert [(e.kind, e.jobs, e.failed) for e in events] == [(A.QUEUE_FINISHED, 2, 0)]
    assert received(server, 1)[0]["seconds"] == 65


@pytest.mark.parametrize("events_wanted, sent", [
    (A.EVENTS, [A.JOB_FAILED]),                                     # it has had its alert
    ({A.QUEUE_FINISHED}, [A.QUEUE_FINISHED]),
])
def test_one_failed_job_is_told_once(rig, server, events_wanted, sent):   # noqa: F811
    t = Window(rig, cpu("A", 8188), notify_job_failed=True)
    wire(t.r.w, server, t.r.clock, events=frozenset(events_wanted))
    t.busy(2)
    t.history = [fail("a")]
    t.idle(5)
    assert [e["kind"] for e in received(server, 1)] == [e for e in sent]
    assert [e for e in t.events if "Job failed" in e[1]]            # the tray as before


def test_stop_when_done_sends_the_queue_and_no_crash(rig, server):   # noqa: F811
    t = Window(rig, cpu("A", 8188, restart_on_crash=True))
    events = wire(t.r.w, server, t.r.clock)
    t.busy(13)
    t.history = [done("a", 2_000_000)]
    t.busy(3)
    t.r.guard.stop_when_done(t.a.id)
    t.idle(4)
    t.r.looks[-1].answer((0, 0))
    t.inst.end(1)
    assert kinds(events) == [A.QUEUE_FINISHED]


# ================================================================ problems, exit
def test_a_delivery_problem_is_in_that_servers_log_once(rig, qapp):   # noqa: F811
    server = Server((404, {}))
    try:
        a = cpu("A", 8188, restart_on_crash=False)
        r = rig([a])
        wire(r.w, server)
        r.start(a).end(1)
        line = "Phone alert (JSON webhook) was not sent: The address answered 404."
        assert pump(lambda: line in log_text(r.w, a))
        r.start(a).end(1)
        until(lambda: len(server.requests) == 2)
        time.sleep(0.2)
        qapp.processEvents()
        text = log_text(r.w, a)
        assert text.count("was not sent") <= 1 and SECRET not in text and server.base not in text
    finally:
        server.close()


def test_secrets_stay_out_of_the_config_and_status_texts(rig, server):   # noqa: F811
    a = cpu("A", 8188)
    r = rig([a])
    wire(r.w, server)
    r.w._save_now()
    assert SECRET not in r.w.store.path.read_text(encoding="utf-8")
    assert SECRET not in r.w.statusBar().currentMessage()


def test_close_only_on_the_final_exit(rig, server, monkeypatch):   # noqa: F811
    a = cpu("A", 8188)
    r = rig([a])
    wire(r.w, server)
    closed = []
    monkeypatch.setattr(r.w.phone, "close", lambda *args: closed.append(args))
    r.start(a)
    monkeypatch.setattr(QMessageBox, "exec", lambda self: 0)         # the exit question, cancelled
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: None)
    r.w.close()
    assert closed == []
    r.w._begin_quit()
    r.manager.instance(a.id).end(0)
    assert closed == [()]


def test_a_logoff_does_not_wait(rig, server, monkeypatch):   # noqa: F811
    r = rig([cpu("A", 8188)])
    closed = []
    monkeypatch.setattr(r.w.phone, "close", lambda *args: closed.append(args))
    r.w._session_ending = True
    r.w.close()
    assert closed == [(0,)]


# ================================================================ the dialog
def texts(widget):
    out = [label.text() for label in widget.findChildren(QLabel)]
    out += [widget.picker.itemText(i) for i in range(widget.picker.count())]
    return " ".join(out)


def test_add_test_and_save(rig, qapp):   # noqa: F811
    server = Server((404, {}), (200, {}))
    try:
        r = rig([cpu("A", 8188)])
        dialog = alerts_ui.AlertsDialog(r.w.phone, r.w)
        assert dialog.editor.isHidden() and not dialog.remove_button.isEnabled()
        dialog.add_button.click()
        assert all(box.isChecked() for box in dialog.events.values())
        dialog.url.setText(f"{server.base}/{SECRET}")
        dialog.url.textEdited.emit(dialog.url.text())
        dialog.token.setText("tk_hidden")
        dialog.token.textEdited.emit("tk_hidden")
        assert dialog.url.echoMode() == dialog.token.echoMode() == QLineEdit.EchoMode.Password
        dialog.test_button.click()
        assert not dialog.test_button.isEnabled()
        assert pump(lambda: "404" in dialog.test_result.text())
        assert dialog.test_button.isEnabled() and dialog.test_result.objectName() == "notice"
        assert SECRET not in texts(dialog) and "tk_hidden" not in texts(dialog)
        assert not r.w.phone.alerts.path.exists()                    # tested, not saved
        dialog.test_button.click()
        assert pump(lambda: dialog.test_result.text() == "The test message was sent.")
        dialog.events[A.CRASHED].setChecked(False)
        assert dialog.test_result.text() == ""
        dialog.buttons.button(QDialogButtonBox.StandardButton.Save).click()
        channel, = r.w.phone.alerts.channels
        assert channel.token == "tk_hidden" and A.CRASHED not in channel.events
        assert r.w.phone.summary() == "1 channel"
    finally:
        server.close()


def test_testing_never_blocks_and_a_late_result_is_dropped(rig, qapp):   # noqa: F811
    server = Server("hang")
    try:
        r = rig([cpu("A", 8188)])
        dialog = alerts_ui.AlertsDialog(r.w.phone, r.w)
        dialog.add_button.click()
        dialog.url.setText(f"{server.base}/topic")
        dialog.url.textEdited.emit(dialog.url.text())
        start = time.monotonic()
        dialog.test_button.click()
        assert time.monotonic() - start < 1
        ticket = dialog._ticket
        dialog.add_button.click()
        r.w.phone.tested.emit(ticket, False, "too late")
        assert dialog.test_result.text() == "" and dialog.test_button.isEnabled()
    finally:
        server.close()


def test_cancel_changes_nothing(rig, server):   # noqa: F811
    r = rig([cpu("A", 8188)])
    wire(r.w, server)
    before = r.w.phone.alerts.path.read_bytes()
    dialog = alerts_ui.AlertsDialog(r.w.phone, r.w)
    dialog.remove_button.click()
    dialog.add_button.click()
    dialog.reject()
    assert r.w.phone.alerts.path.read_bytes() == before and len(r.w.phone.alerts.channels) == 1


def test_on_off_change_and_remove(rig, server):   # noqa: F811
    r = rig([cpu("A", 8188)])
    wire(r.w, server)
    dialog = alerts_ui.AlertsDialog(r.w.phone, r.w)
    dialog.enabled.setChecked(False)
    assert dialog.picker.itemText(0) == "1. JSON webhook (off)"
    dialog._save()
    assert r.w.phone.summary() == "Off" and not r.w.phone.alerts.channels[0].enabled
    dialog = alerts_ui.AlertsDialog(r.w.phone, r.w)
    dialog.remove_button.click()
    dialog._save()
    assert r.w.phone.alerts.channels == () and not r.w.phone.alerts.path.exists()


def test_a_bad_value_and_a_file_that_cannot_be_written_keep_the_old(rig, server, monkeypatch):   # noqa: F811
    r = rig([cpu("A", 8188)])
    wire(r.w, server)
    before = r.w.phone.alerts.path.read_bytes()
    dialog = alerts_ui.AlertsDialog(r.w.phone, r.w)
    dialog.url.setText(f"http://example.com/{SECRET}")
    dialog.url.textEdited.emit(dialog.url.text())
    dialog._save()
    assert dialog.result() == 0 and "Use https" in dialog.save_error.text()

    def refuse(path, data):
        raise OSError(13, "Permission denied")
    monkeypatch.setattr(A, "write_private_file", refuse)
    dialog.url.setText(f"{server.base}/other")
    dialog.url.textEdited.emit(dialog.url.text())
    dialog._save()
    assert dialog.result() == 0 and "old ones are kept" in dialog.save_error.text()
    assert r.w.phone.alerts.path.read_bytes() == before and SECRET not in dialog.save_error.text()


def test_a_damaged_file_is_said_and_left_alone(rig, tmp_path):   # noqa: F811
    path = tmp_path / "config.alerts.json"
    path.write_bytes(b"{ damaged")
    r = rig([cpu("A", 8188)])
    assert "could not be read" in r.w.statusBar().currentMessage()
    assert r.w.phone.summary() == "Off (saved settings could not be read)"
    dialog = alerts_ui.AlertsDialog(r.w.phone, r.w)
    assert not dialog.problem.isHidden() and "could not be read" in dialog.problem.text()
    dialog._save()
    assert path.read_bytes() == b"{ damaged"


def test_the_preferences_row(rig, monkeypatch):   # noqa: F811
    r = rig([cpu("A", 8188)])
    dialog = main_window.PreferencesDialog(r.w.store.settings, r.w, phone_alerts=r.w.phone)
    assert dialog.phone_state.text() == "Off"

    def add(self):
        self.add_button.click()
        self.url.setText("https://ntfy.sh/made-up-topic")
        self.url.textEdited.emit(self.url.text())
        self._save()
        return 1
    monkeypatch.setattr(alerts_ui.AlertsDialog, "exec", add)
    dialog.phone_setup.click()
    assert dialog.phone_state.text() == "1 channel"
    seen = []
    monkeypatch.setattr(main_window.PreferencesDialog, "exec", lambda self: seen.append(self.phone_alerts) or 0)
    r.w._open_preferences()
    assert seen == [r.w.phone]


@pytest.mark.parametrize("code", [0, 1])
def test_a_switch_sends_nothing(make, server, code):   # noqa: F811
    a, t = card("A", 8188, restart_on_crash=True), card("T", 8189)
    s = make([a, t])
    events = wire(s.w, server)
    s.start(a)
    s.go(t)
    s.look()
    assert s.inst(a).stops == 1
    s.end(a, code)              # whatever code the stopped server ends with
    assert events == []


# ================================================================ review fixes
def two_channels(window, first, second, clock, events_first, events_second):
    phone = window.phone
    phone.alerts.configure([
        A.Channel(A.WEBHOOK, url=f"{first.base}/a", events=frozenset(events_first)),
        A.Channel(A.WEBHOOK, url=f"{second.base}/b", events=frozenset(events_second))])
    phone.alerts._clock = phone._failures._clock = clock


def told(server, count):
    return [(e["kind"], e.get("failed"), e.get("jobs")) for e in received(server, count)]


@pytest.fixture
def two():
    made = Server(), Server()
    yield made
    for one in made:
        one.close()


def test_one_failed_job_reaches_each_channel_by_its_own_ticks(rig, two):   # noqa: F811
    t = Window(rig, cpu("A", 8188))
    two_channels(t.r.w, *two, t.r.clock, {A.JOB_FAILED}, {A.QUEUE_FINISHED})
    t.busy(2)
    t.history = [fail("a")]
    t.idle(5)
    assert told(two[0], 1) == [("job_failed", 1, None)]
    assert told(two[1], 1) == [("queue_finished", 1, 1)]


@pytest.mark.parametrize("second", [{A.QUEUE_FINISHED}, {A.QUEUE_FINISHED, A.JOB_FAILED}])
def test_held_failures_stay_for_the_channel_that_hears_no_queue(rig, two, second):   # noqa: F811
    t = Window(rig, cpu("A", 8188))
    two_channels(t.r.w, *two, t.r.clock, {A.JOB_FAILED}, second)
    t.busy(3)
    t.history = [fail("a")]
    t.busy(3)
    t.history += [fail("b", 2_000_001), fail("c", 2_000_002), fail("d", 2_000_003)]
    t.busy(3)
    t.idle(5)                                   # the queue is over, the minute is not
    t.idle(10)
    assert told(two[0], 2) == [("job_failed", 1, None), ("job_failed", 3, None)]
    expected = [("queue_finished", 4, 4)]
    if A.JOB_FAILED in second:
        expected = [("job_failed", 1, None)] + expected     # the queue message has the number
    assert told(two[1], len(expected)) == expected


def test_two_sorts_of_channel_use_one_slot_of_the_limit(rig, two):   # noqa: F811
    t = Window(rig, cpu("A", 8188))
    two_channels(t.r.w, *two, t.r.clock, {A.JOB_FAILED}, {A.QUEUE_FINISHED, A.JOB_FAILED})
    t.busy(2)
    t.history = [fail("a")]
    t.busy(3)
    assert len(t.r.w.phone.alerts._sent) == 1
    received(two[0], 1)
    received(two[1], 1)


def not_back(rig, server, **kwargs):   # noqa: F811
    """A crash and its restart run, not ready yet; only "not restarted" is ticked."""
    a = cpu("A", 8188, restart_on_crash=True, **kwargs)
    r = rig([a])
    events = wire(r.w, server, events=frozenset({A.GAVE_UP}))
    r.start(a).end(3)
    restart_now(r)
    return a, r, events


@pytest.mark.parametrize("code", [0, -1, 91, 93, 95, 96])
def test_a_restart_that_ends_before_it_is_ready(rig, server, code):   # noqa: F811
    a, r, events = not_back(rig, server)
    inst = r.manager.instance(a.id)
    inst.end(code)
    r.w._on_state_changed(a.id)
    assert [e.kind for e in events if e.kind == A.GAVE_UP] == [A.GAVE_UP]
    assert not r.manager.restart_pending(a.id)
    assert [e["tries"] for e in received(server, 1)] == [0]
    assert ("gave_up" not in str(r.w.notifier.calls)) and ("refused" not in str(r.w.notifier.calls))


def test_a_restart_that_cannot_be_started(rig, server, monkeypatch):   # noqa: F811
    a = cpu("A", 8188, restart_on_crash=True)
    r = rig([a])
    events = wire(r.w, server, events=frozenset({A.GAVE_UP}))
    r.start(a).end(3)
    monkeypatch.setattr(r.manager, "_start_now", lambda *args: False)
    restart_now(r)
    assert [e.kind for e in events if e.kind == A.GAVE_UP] == [A.GAVE_UP]


def test_a_crash_that_would_happen_again(rig, server):   # noqa: F811
    a, r, events = not_back(rig, server)
    r.manager._unknown_args[a.id] = ["--gone"]
    r.manager.instance(a.id).end(2)
    assert [e.kind for e in events if e.kind == A.GAVE_UP] == [A.GAVE_UP]


@pytest.mark.parametrize("how", ["ready, then exits", "ready, then killed", "stop", "force", "stop all",
                                 "crashes again"])
def test_no_not_restarted_for_these(rig, server, how):   # noqa: F811
    a, r, events = not_back(rig, server, restart_max_tries=3)
    inst = r.manager.instance(a.id)
    if how.startswith("ready"):
        inst.run()
        inst.end(0 if how.endswith("exits") else -1)
    elif how == "crashes again":
        inst.end(3)                              # restarted again: nothing to tell yet
    else:
        {"stop": lambda: r.manager.stop(a.id), "force": lambda: r.manager.force_stop(a.id),
         "stop all": r.manager.stop_all}[how]()
        inst.end(95)
    assert not [e for e in events if e.kind == A.GAVE_UP]


def test_giving_up_is_still_said_once(rig, server):   # noqa: F811
    a, r, events = not_back(rig, server, restart_max_tries=1)
    r.manager.instance(a.id).end(3)
    assert [(e.kind, e.tries) for e in events if e.kind == A.GAVE_UP] == [(A.GAVE_UP, 1)]
