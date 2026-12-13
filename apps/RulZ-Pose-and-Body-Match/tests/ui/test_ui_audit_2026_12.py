"""Audit 2026-12 window fixes: B4 group table fill, B5 broken settings file, B6 failing save,
B10 engine badge during an index run."""

from __future__ import annotations

import json
import os
import time

import pytest
from PySide6.QtWidgets import QHeaderView

from posematch.library.rank import GroupEntry, RankResult
from posematch.ui import app as ui_app
from posematch.ui import settings as s
from posematch.ui.results import ResultsPanel

from qtutil import pump
from test_engine_host import GateEngine, an_image, hosts, make_host, make_library  # noqa: F401


# -- B4 -------------------------------------------------------------------------------------


def _grouped(n: int) -> RankResult:
    entries = [GroupEntry(rf"D:\poses\f{i % 7}\img{i}.png", f"k{i}", f"error {i}") for i in range(n)]
    return RankResult("L", "fake-v1", {}, n, 0, 0.0, groups={"unreadable": entries})


def test_group_table_fill_is_not_quadratic(qapp):
    panel = ResultsPanel()
    panel.show()
    panel.set_result(_grouped(2000))
    started = time.perf_counter()
    panel.select_group("unreadable")
    took = time.perf_counter() - started
    assert panel.group_table.rowCount() == 2000
    assert took < 1.0, f"filling 2,000 rows took {took:.2f} s"
    # a slider tick while the group is shown must not refill (or freeze)
    started = time.perf_counter()
    panel.set_filters(10, 50)
    assert time.perf_counter() - started < 0.5


def test_group_table_rows_texts_and_look(qapp):
    panel = ResultsPanel()
    panel.show()
    panel.set_result(_grouped(5))
    panel.select_group("unreadable")
    table = panel.group_table
    assert table.rowCount() == 5
    assert table.item(3, 0).text() == "img3.png"
    assert table.item(3, 1).text() == r"D:\poses\f3"
    assert table.item(3, 2).text() == "error 3"
    header = table.horizontalHeader()
    assert header.sectionResizeMode(0) == QHeaderView.ResizeMode.ResizeToContents
    assert table.updatesEnabled()
    # another result with other entries does refill
    panel.set_result(_grouped(2))
    assert table.rowCount() == 2 and table.item(1, 0).text() == "img1.png"


# -- B5 -------------------------------------------------------------------------------------


def test_bom_file_loads_normally(tmp_path):
    (tmp_path / "settings.json").write_bytes(b"\xef\xbb\xbf" + json.dumps({"theme": "light", "x": 1}).encode())
    loaded, warnings = s.load(tmp_path)
    assert warnings == [] and loaded.theme == "light" and loaded.extra == {"x": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]


@pytest.mark.parametrize("data", [b'{"theme": "light", "last_lib', b"not json at all", b"\xff\xfe\x00bad"])
def test_unreadable_file_is_set_aside_not_lost(tmp_path, data):
    (tmp_path / "settings.json").write_bytes(data)
    loaded, warnings = s.load(tmp_path)
    assert loaded == s.Settings() and len(warnings) == 1
    copies = [p for p in tmp_path.iterdir() if p.name.startswith("settings.json.corrupt-")]
    assert len(copies) == 1 and copies[0].read_bytes() == data
    assert str(copies[0]) in warnings[0]
    assert not (tmp_path / "settings.json").exists()
    s.save(loaded, tmp_path)  # the next save no longer destroys the only copy
    assert copies[0].read_bytes() == data


def test_set_aside_never_overwrites_an_earlier_copy(tmp_path, monkeypatch):
    class _Fixed:
        @staticmethod
        def now(tz=None):
            import datetime as dt

            return dt.datetime(2026, 12, 12, 1, 2, 3, tzinfo=dt.timezone.utc)

    monkeypatch.setattr(s, "datetime", _Fixed)
    for text in (b"{one", b"{two"):
        (tmp_path / "settings.json").write_bytes(text)
        s.load(tmp_path)
    contents = sorted(p.read_bytes() for p in tmp_path.iterdir())
    assert contents == [b"{one", b"{two"]


def test_failed_set_aside_is_reported_and_load_does_not_raise(tmp_path, monkeypatch):
    (tmp_path / "settings.json").write_bytes(b"{broken")

    def refuse(src, dst):
        raise PermissionError("locked")

    monkeypatch.setattr(os, "rename", refuse)
    loaded, warnings = s.load(tmp_path)
    assert loaded == s.Settings()
    assert "could not be set aside" in warnings[0] and (tmp_path / "settings.json").read_bytes() == b"{broken"


def test_briefly_locked_file_is_not_set_aside(tmp_path, monkeypatch):
    """A read error (an antivirus scan holding the file) says nothing about its content: the file
    stays where it is."""
    path = tmp_path / "settings.json"
    path.write_text('{"theme": "light"}', encoding="utf-8")
    real = type(path).read_text

    def locked(self, *args, **kwargs):
        if self.name == "settings.json":
            raise PermissionError("in use by another program")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(type(path), "read_text", locked)
    monkeypatch.setattr(s.time, "sleep", lambda _s: None)
    loaded, warnings = s.load(tmp_path)
    assert loaded == s.Settings() and len(warnings) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["settings.json"]


def test_a_lock_that_clears_quickly_still_loads_the_settings(tmp_path, monkeypatch):
    """Giving up at the first PermissionError would start on the defaults, and the next save
    would replace the user's file."""
    path = tmp_path / "settings.json"
    path.write_text('{"theme": "light", "custom": 1}', encoding="utf-8")
    real = type(path).read_text
    calls = {"n": 0}

    def flaky(self, *args, **kwargs):
        if self.name == "settings.json" and calls["n"] < 2:
            calls["n"] += 1
            raise PermissionError("in use by another program")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(type(path), "read_text", flaky)
    monkeypatch.setattr(s.time, "sleep", lambda _s: None)
    loaded, warnings = s.load(tmp_path)
    assert warnings == [] and loaded.theme == "light" and loaded.extra == {"custom": 1}


def test_missing_file_and_single_bad_field_are_not_set_aside(tmp_path):
    assert s.load(tmp_path) == (s.Settings(), [])
    (tmp_path / "settings.json").write_text(json.dumps({"theme": "blue", "keep": 1}), encoding="utf-8")
    loaded, warnings = s.load(tmp_path)
    assert len(warnings) == 1 and (tmp_path / "settings.json").exists()
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]


def test_startup_warnings_are_shown_in_the_window(qapp, tmp_path):
    (tmp_path / "settings.json").write_bytes(b"{broken")
    window = ui_app.create_window(["--data-dir", str(tmp_path)])
    window.show()
    assert window.warnings
    ui_app.show_startup_warnings(window)
    assert "not valid JSON" in window.note.toolTip()
    window.close()


# -- B6 -------------------------------------------------------------------------------------


def test_save_retries_a_brief_permission_error(tmp_path, monkeypatch):
    real = os.replace
    calls = []

    def flaky(src, dst):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("in use")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    s.save(s.Settings(theme="light"), tmp_path)
    assert len(calls) == 3
    assert s.load(tmp_path)[0].theme == "light"
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]


def test_save_gives_up_and_cleans_the_temp_file(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "replace", lambda a, b: (_ for _ in ()).throw(PermissionError("in use")))
    monkeypatch.setattr(s.time, "sleep", lambda _s: None)
    with pytest.raises(PermissionError):
        s.save(s.Settings(), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_failing_save_is_shown_in_the_window(qapp, tmp_path, monkeypatch):
    window = ui_app.create_window(["--data-dir", str(tmp_path)])
    window.show()

    def fail(settings, data_dir):
        raise PermissionError("locked by another program")

    monkeypatch.setattr(s, "save", fail)
    window._save_settings()
    assert window.save_error
    assert "could not be saved" in window.note.toolTip() and "locked" in window.note.toolTip()
    window.close()


# -- B10 ------------------------------------------------------------------------------------


def test_badge_stays_analysing_after_a_search_inside_a_run(qapp, tmp_path, make_host):
    make_library(tmp_path, 8)
    query = an_image(tmp_path)
    host, ev, _ = make_host([GateEngine(delay=0.03)])
    seen: list[tuple[int, str]] = []

    def on_progress(done, total, path, status):
        if done == 1:
            host.search(7, str(query))
        seen.append((done, host.status))

    host.index_progress.connect(on_progress)
    host.start_index(1, "L")
    pump(qapp, lambda: ev.of("index_finished"), what="the index run")
    assert ev.of("input_ready"), "the search was never answered"
    later = [status for _done, status in seen[6:]]
    assert later and set(later) == {"analysing"}, seen


# -- preview thread after the panel is gone -----------------------------------------------


def test_preview_thread_ends_quietly_when_the_panel_signal_is_gone(tmp_path, monkeypatch):
    """PySide raises TypeError ("only accepts 0 argument(s)") instead of RuntimeError when a
    deleted panel's signal is emitted mid-teardown; the preview thread must just end."""
    import threading

    from posematch.ui import input_panel

    monkeypatch.setattr(input_panel, "decode_preview", lambda path: (None, 1, 1))
    errors: list = []
    monkeypatch.setattr(threading, "excepthook", lambda args: errors.append(args.exc_value))

    def gone(*_args):
        raise TypeError(" only accepts 0 argument(s), 4 given!")

    jobs = input_panel._PreviewJobs(gone)
    jobs.submit(1, str(tmp_path / "a.png"))
    jobs._thread.join(timeout=5)
    assert not jobs._thread.is_alive() and errors == []
