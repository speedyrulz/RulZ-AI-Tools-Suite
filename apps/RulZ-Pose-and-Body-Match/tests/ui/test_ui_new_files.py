"""The new-files notice of the Library panel: when the library is checked, what is shown, and that
a slow or hanging check is never waited for. The window is real; the check is a stand-in except in
the test that adds files."""

from __future__ import annotations

import json
import os
import threading
import time

import pytest
from PySide6.QtCore import QEvent

from posematch.engine.fake import make_fake_image
from posematch.library import LibraryError
from posematch.library.check import CheckResult, check_library
from posematch.ui import new_files
from posematch.ui import settings as settings_module
from posematch.ui.dialogs import NEW_FILES_HINT, NEW_FILES_LABEL, SettingsDialog
from posematch.ui.new_files import NewFiles, counts_text, unchecked_short, unchecked_text
from posematch.ui.settings import Settings
from qtutil import pump, settle
from test_ui_flow import SlowFake, analyse, create_library, reference_folder
from test_ui_flow import build, windows  # noqa: F401 - the fixtures, used by name


class FakeCheck:
    """In place of check_library: each call waits on ``gate`` and returns ``result``."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []  # (library, engine id)
        self.cancelled: list = []  # the `cancelled` of each call
        self.gate = threading.Event()
        self.gate.set()
        self.result = CheckResult(12, 3, ())

    def __call__(self, data_dir, name, engine_id, cancelled=None):
        self.calls.append((name, engine_id))
        self.cancelled.append(cancelled)
        result = self.result
        self.gate.wait(30)
        if isinstance(result, BaseException):
            raise result
        return result


@pytest.fixture
def fake(monkeypatch):
    check = FakeCheck()
    monkeypatch.setattr(new_files, "check_library", check)
    yield check
    check.gate.set()  # no thread is left waiting


def note(window) -> str:
    return window.library_panel.new_files_note.text()


def unchecked(window) -> str:
    label = window.library_panel.unchecked_note
    return "" if label.isHidden() else label.text().replace("\u200b", "")


def shown(qapp, window, text: str) -> None:
    pump(qapp, lambda: note(window) == text, what=f"the notice {text!r}")


def checker_idle(qapp, window) -> None:
    pump(qapp, lambda: window.new_files._thread is None, what="the check thread")
    settle(qapp, 0.05)


@pytest.fixture
def ready(qapp, tmp_path, build, fake):  # noqa: F811
    window = build()
    create_library(qapp, window, reference_folder(tmp_path, extra=False))
    shown(qapp, window, "12 new images, 3 changed")
    return window


@pytest.mark.parametrize("new, changed, text", [
    (0, 0, ""), (1, 0, "1 new image"), (2, 0, "2 new images"), (0, 1, "1 changed"),
    (12, 3, "12 new images, 3 changed"), (1, 1, "1 new image, 1 changed"),
])
def test_the_words(new, changed, text):
    assert counts_text(new, changed) == text


def test_the_words_for_unchecked_sources():
    assert unchecked_text(()) == ""
    assert unchecked_text(("C:\\a",)) == "Could not be checked: C:\\a."
    assert unchecked_text(("C:\\a", "D:\\b", "E:\\c")) == "Could not be checked: C:\\a and 2 more."


def test_the_short_words_have_the_end_of_the_path():
    assert unchecked_short(()) == ""
    assert unchecked_short(("C:\\Users\\me\\shoot",)) == "Could not be checked: shoot."
    assert unchecked_short(("/home/me/shoot/", "D:\\b")) == "Could not be checked: shoot and 1 more."
    assert unchecked_short(("Z:\\",)) == "Could not be checked: Z:\\."
    assert len(unchecked_short(("C:\\" + "x" * 200,))) < 50


def test_the_unchecked_line_is_whole_in_the_smallest_window(qapp, ready):
    window = ready
    analyse(qapp, window)  # the summary is there too
    checker_idle(qapp, window)
    window.resize(1100, 700)
    panel = window.library_panel
    path = "C:\\Users\\someone\\Pictures\\a rather long folder name for references\\more poses from the second shoot"
    panel.show_new_files(CheckResult(12, 3, (path, "D:\\other")))
    settle(qapp, 0.1)
    line = panel.unchecked_note
    assert line.height() >= line.heightForWidth(line.width())
    assert path in line.toolTip()
    window.switch_look(True)
    assert "someone" in window.library_panel.unchecked_note.text()  # the whole path in the new look
    window.switch_look(False)
    assert "someone" not in window.library_panel.unchecked_note.text()


def test_it_is_counted_again_when_a_replaced_analysis_has_ended(qapp, tmp_path, build):  # noqa: F811
    slow, quick = SlowFake(), SlowFake()
    slow.delay, quick.delay = 0.5, 0.0
    window = build(engines=[slow, quick])
    create_library(qapp, window, reference_folder(tmp_path, extra=False))
    seen, ended = [], []
    window.host.index_progress.connect(lambda *a: seen.append(a))
    window.host.old_run_ended.connect(lambda: ended.append(1))
    window.library_panel.analyse_button.click()
    pump(qapp, lambda: seen, what="the first image")
    window._apply_engine("fake", "cpu", 5)  # the same engine id: the old run ends its image and saves it
    pump(qapp, lambda: ended, what="the end of the old analysis")
    checker_idle(qapp, window)
    left = check_library(window.data_dir, window.library_panel.current_library(), window.host.engine_id)
    assert 0 < left.new < 5
    assert note(window) == counts_text(left.new, 0)


def test_the_real_check_counts_what_was_added_and_changed(qapp, tmp_path, build):  # noqa: F811
    window = build()
    folder = reference_folder(tmp_path, extra=False)
    create_library(qapp, window, folder)
    shown(qapp, window, "5 new images")  # nothing is analysed yet
    analyse(qapp, window)
    checker_idle(qapp, window)
    assert note(window) == "" and unchecked(window) == ""
    make_fake_image(folder / "added.png", 10)
    os.utime(folder / "ref_p60.png", (1, 1))
    window.new_files.check()
    shown(qapp, window, "1 new image, 1 changed")


@pytest.mark.parametrize("new_look", [False, True])
def test_the_notice_never_widens_the_panel(qapp, ready, new_look):
    window = ready
    window.switch_look(new_look)
    window.resize(1100, 700)
    qapp.processEvents()
    panel = window.library_panel
    width = panel.width()
    hint = panel.minimumSizeHint().width()
    long = "C:\\" + "a_very_long_folder_name_without_any_break" * 4
    panel.show_new_files(CheckResult(123456, 654321, (long, "D:\\other")))
    settle(qapp, 0.05)
    assert panel.width() == width and panel.minimumSizeHint().width() <= max(hint, width)
    for widget in (panel.analyse_button, panel.new_files_note, panel.unchecked_note):
        assert widget.geometry().right() <= panel.contentsRect().right()
    assert panel.analyse_button.width() >= panel.analyse_button.sizeHint().width()
    assert panel.new_files_note.x() > panel.analyse_button.geometry().right()
    assert panel.unchecked_note.y() > panel.analyse_button.geometry().bottom()
    assert long in panel.unchecked_note.toolTip() and "and 1 more" in panel.unchecked_note.toolTip()
    assert "delet" not in panel.unchecked_note.text().lower()


def test_unchecked_sources_have_their_own_line(qapp, ready, fake):
    window = ready
    fake.result = CheckResult(0, 0, ("Z:\\gone",))
    window.new_files.check()
    pump(qapp, lambda: unchecked(window) == "Could not be checked: gone.")
    assert note(window) == ""


@pytest.mark.parametrize("error", [LibraryError("removed"), OSError("busy"), ValueError("damaged")])
def test_an_error_hides_the_notice_quietly(qapp, ready, fake, error):
    window = ready
    fake.result = error
    window.new_files.check(keep=True)
    shown(qapp, window, "")
    assert window.library_panel.message.isHidden() and window.message_dialog is None


def test_it_is_checked_at_the_start_with_a_library(qapp, ready, fake, build):  # noqa: F811
    ready.close()
    calls = len(fake.calls)
    window = build(settings=Settings(engine="fake", device="cpu", last_library="Poses"))
    shown(qapp, window, "12 new images, 3 changed")
    assert fake.calls[calls:] == [("Poses", window.host.engine_id)]


def test_no_library_no_check(qapp, build, fake):  # noqa: F811
    window = build()
    settle(qapp, 0.1)
    assert fake.calls == [] and note(window) == ""


def test_a_hanging_check_holds_one_request_and_only_the_newest_counts(qapp, ready, fake):
    window = ready
    checker_idle(qapp, window)
    calls = len(fake.calls)
    fake.gate.clear()
    fake.result = CheckResult(1, 0, ())
    window.new_files.check()
    assert note(window) == ""  # hidden while the new answer is on its way
    pump(qapp, lambda: len(fake.calls) == calls + 1)
    fake.result = CheckResult(2, 0, ())
    for _ in range(20):
        window.new_files.check()
    assert fake.cancelled[-1]() is True
    assert sum(t.name == "posematch-new-files" and t.is_alive() for t in threading.enumerate()) == 1
    assert len(fake.calls) == calls + 1
    fake.gate.set()
    shown(qapp, window, "2 new images")
    assert len(fake.calls) == calls + 2  # the one that waited


def test_a_late_answer_is_dropped(qapp, ready, fake):
    window = ready
    checker_idle(qapp, window)
    calls = len(fake.calls)
    fake.gate.clear()
    window.new_files.check()
    pump(qapp, lambda: len(fake.calls) == calls + 1)
    window.new_files.invalidate()
    fake.gate.set()
    checker_idle(qapp, window)
    assert note(window) == ""


def test_a_hanging_check_does_not_stop_the_window_closing(qapp, ready, fake):
    window = ready
    checker_idle(qapp, window)
    calls = len(fake.calls)
    fake.gate.clear()
    window.new_files.check()
    pump(qapp, lambda: len(fake.calls) == calls + 1)
    thread = window.new_files._thread
    started = time.monotonic()
    window.close()
    assert time.monotonic() - started < 10
    assert thread is not None and thread.is_alive() and thread.daemon
    fake.gate.set()
    thread.join(10)
    assert not thread.is_alive()


def test_coming_back_to_the_window_checks_at_most_once_a_minute(qapp, ready, fake):
    window = ready
    checker_idle(qapp, window)
    now = [1000.0]
    window.new_files._clock = lambda: now[0]
    window.new_files._started = now[0]
    calls = len(fake.calls)

    def activate():
        window.isActiveWindow = lambda: True
        qapp.sendEvent(window, QEvent(QEvent.Type.ActivationChange))

    now[0] += 59
    activate()
    checker_idle(qapp, window)
    assert len(fake.calls) == calls
    now[0] += 2
    fake.gate.clear()
    activate()
    assert note(window) == "12 new images, 3 changed"  # kept until the answer
    pump(qapp, lambda: len(fake.calls) == calls + 1)
    now[0] += 120
    activate()  # still running: not started over
    assert not fake.cancelled[-1]()
    fake.gate.set()
    checker_idle(qapp, window)
    assert len(fake.calls) == calls + 1
    window.isActiveWindow = lambda: False
    now[0] += 120
    qapp.sendEvent(window, QEvent(QEvent.Type.ActivationChange))
    checker_idle(qapp, window)
    assert len(fake.calls) == calls + 1


def test_after_sources_are_added_or_removed(qapp, tmp_path, ready, fake):
    window = ready
    panel = window.library_panel
    checker_idle(qapp, window)
    calls = len(fake.calls)
    extra = tmp_path / "more"
    make_fake_image(extra / "x.png", 0)
    panel.open_add_dialog()
    assert panel.dialog.add_path(extra)
    panel.dialog.create_button.click()
    pump(qapp, lambda: len(fake.calls) > calls)
    checker_idle(qapp, window)
    calls = len(fake.calls)
    panel.sources.setCurrentRow(1)
    panel.remove_source_button.click()
    pump(qapp, lambda: len(fake.calls) > calls)
    shown(qapp, window, "12 new images, 3 changed")


def test_an_analysis_hides_it_and_checks_when_it_ends(qapp, ready, fake):
    window = ready
    checker_idle(qapp, window)
    calls = len(fake.calls)
    fake.result = CheckResult(4, 0, ())
    during = []
    window.host.index_progress.connect(lambda *_a: during.append((note(window), len(fake.calls))))
    window.library_panel.analyse_button.click()
    assert note(window) == ""
    window.new_files.check()  # anything that asks during the run
    pump(qapp, lambda: not window.library_panel.is_running(), what="the analysis")
    assert set(during) <= {("", calls)}
    shown(qapp, window, "4 new images")


def test_removing_the_library_hides_it_and_checks_nothing(qapp, ready, fake):
    window = ready
    checker_idle(qapp, window)
    calls = len(fake.calls)
    fake.gate.clear()
    window.new_files.check()
    pump(qapp, lambda: len(fake.calls) == calls + 1)
    window.library_panel._remove_library("Poses")
    assert note(window) == "" and fake.cancelled[-1]()
    pump(qapp, lambda: not window.library_panel.removing)
    fake.gate.set()
    checker_idle(qapp, window)
    assert note(window) == "" and len(fake.calls) == calls + 1


def test_clearing_hides_it_and_checks_when_it_ends(qapp, ready, fake):
    window = ready
    checker_idle(qapp, window)
    calls = len(fake.calls)
    fake.result = CheckResult(5, 0, ())
    window._clear_results()
    assert window.clearing and note(window) == ""
    window.new_files.check()
    assert len(fake.calls) == calls
    pump(qapp, lambda: not window.clearing)
    shown(qapp, window, "5 new images")


def test_an_engine_change_checks_for_the_new_engine(qapp, ready, fake):
    window = ready
    checker_idle(qapp, window)
    calls = len(fake.calls)
    fake.result = CheckResult(7, 0, ())
    window._apply_engine("fake", "cpu", 5)
    shown(qapp, window, "7 new images")
    assert fake.calls[calls:][-1] == ("Poses", window.host.engine_id)


# -- the setting ------------------------------------------------------------------------------
def test_the_setting_is_checked_and_written_only_when_off(tmp_path):
    assert Settings().check_new_files is True
    assert "check_new_files" not in settings_module.to_mapping(Settings())
    assert settings_module.to_mapping(Settings(check_new_files=False))["check_new_files"] is False
    loaded, warnings = settings_module.from_mapping({"check_new_files": "no"})
    assert loaded.check_new_files is True and "check_new_files" in warnings[0]
    assert settings_module.from_mapping({"check_new_files": False})[0].check_new_files is False


def saved(window) -> dict:
    return json.loads((window.data_dir / "settings.json").read_text(encoding="utf-8"))


def test_the_old_dialog_applies_it_with_apply(qapp, ready, fake):
    window = ready
    window.open_settings()
    dialog = window.settings_dialog
    assert isinstance(dialog, SettingsDialog)
    switch = dialog.new_files_switch
    assert switch.isChecked() and switch.accessibleName() == NEW_FILES_LABEL
    assert switch.focusPolicy() & switch.focusPolicy().TabFocus
    assert any(NEW_FILES_HINT == child.text() for child in dialog.findChildren(type(dialog.title_label)))
    switch.click()
    assert window.settings.check_new_files and note(window)  # not before Apply
    dialog.apply_button.click()
    assert saved(window)["check_new_files"] is False and note(window) == ""
    checker_idle(qapp, window)
    calls = len(fake.calls)
    window.new_files.check()
    window.new_files._started = None
    window.new_files.window_activated()
    window.library_panel.library_edited.emit()
    checker_idle(qapp, window)
    assert len(fake.calls) == calls and note(window) == ""
    window.open_settings()
    window.settings_dialog.new_files_switch.click()
    window.settings_dialog.apply_button.click()
    shown(qapp, window, "12 new images, 3 changed")
    assert "check_new_files" not in saved(window)


def test_the_new_look_applies_it_at_once(qapp, ready):
    window = ready
    window.switch_look(True)
    window.open_settings()
    section = window.settings_dialog
    section.new_files_switch.click()
    assert window.settings.check_new_files is False and note(window) == ""
    assert saved(window)["check_new_files"] is False and section.changed() == {}
    section.new_files_switch.click()
    shown(qapp, window, "12 new images, 3 changed")


def test_off_at_the_start(qapp, build, fake, ready):  # noqa: F811
    ready.close()
    calls = len(fake.calls)
    window = build(settings=Settings(engine="fake", device="cpu", last_library="Poses", check_new_files=False))
    settle(qapp, 0.1)
    assert len(fake.calls) == calls and note(window) == ""


def test_the_thread_ends_when_there_is_nothing_to_do(qapp, fake):
    got = []
    checks = NewFiles(lambda: ("data", "Poses", "fake-v1"))
    checks.changed.connect(got.append)
    checks.check()
    pump(qapp, lambda: got[-1:] == [fake.result])
    pump(qapp, lambda: checks._thread is None)
    checks.close()
    checks.check()
    assert got[-1] is None and len(fake.calls) == 1
