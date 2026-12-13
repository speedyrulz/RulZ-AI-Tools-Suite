from __future__ import annotations

import os
from datetime import datetime

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from rulz_comfy_launcher import logfile
from rulz_comfy_launcher.logfile import LogFileWriter, open_folder_path, safe_folder_name
from rulz_comfy_launcher.ui import theme
from rulz_comfy_launcher.ui.widgets import LogSearchBar, LogView

NOW = datetime(2026, 12, 13, 9, 5, 7)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def make(tmp_path, **kw):
    return LogFileWriter(tmp_path, "My config", now=lambda: NOW, **kw)


def read(writer) -> str:
    return writer.path.read_text(encoding="utf-8")


# -- safe_folder_name ---------------------------------------------------------------
@pytest.mark.parametrize("name,expected", [
    ("Main", "Main"),
    ('a<b>c:d"e/f\\g|h?i*j', "a_b_c_d_e_f_g_h_i_j"),
    ("name. .", "name"),
    ("  padded  ", "padded"),
    ("", "config"),
    ("...", "config"),
    ("CON", "_CON"),
    ("con", "_con"),
    ("Lpt1", "_Lpt1"),
    ("com3.txt", "_com3.txt"),
    ("Console", "Console"),
])
def test_safe_folder_name(name, expected):
    assert safe_folder_name(name) == expected


def test_open_folder_path(tmp_path):
    assert open_folder_path(tmp_path, "a/b") == tmp_path / "a_b"


# -- LogFileWriter ------------------------------------------------------------------
def test_nothing_created_before_first_write(tmp_path):
    w = make(tmp_path)
    assert w.path is None
    w.write("")
    w.write("partial")          # a partial line alone writes nothing yet
    assert w.path is None
    assert not (tmp_path / "My config").exists()


def test_file_name_and_lines(tmp_path):
    w = make(tmp_path)
    w.write("one\ntwo\n")
    assert w.path == tmp_path / "My config" / "2026-12-13_09-05-07.log"
    assert read(w) == "one\ntwo\n"
    assert w.error is None


def test_carriage_return_redraws_saved_once(tmp_path):
    w = make(tmp_path)
    w.write("start\n")
    for i in range(1000):
        w.write(f"\r  {i:4d}/1000 [####]")
    w.write("\n")
    w.write("done\n")
    lines = read(w).splitlines()
    assert lines == ["start", "   999/1000 [####]", "done"]
    assert len(lines) == 3


def test_crlf_is_a_normal_line_end(tmp_path):
    w = make(tmp_path)
    w.write("a\r\nb\r\n")
    assert read(w) == "a\nb\n"


def test_chunks_split_mid_line_and_mid_crlf(tmp_path):
    w = make(tmp_path)
    w.write("hel")
    assert w.path is None
    w.write("lo\r")
    assert w.path is None       # the \r might still start a redraw
    w.write("\nnext li")
    w.write("ne\n")
    assert read(w) == "hello\nnext line\n"


def test_ansi_codes_are_dropped(tmp_path):
    w = make(tmp_path)
    w.write("\x1b[31mred\x1b[0m text\n")
    assert read(w) == "red text\n"


def test_close_writes_partial_line_and_twice_is_safe(tmp_path):
    w = make(tmp_path)
    w.write("done\nrest")
    w.close()
    w.close()
    assert read(w) == "done\nrest\n"
    w.write("late\n")           # ignored after close
    assert read(w) == "done\nrest\n"
    assert w.error is None


def test_close_with_nothing_written_creates_nothing(tmp_path):
    w = make(tmp_path)
    w.close()
    assert w.path is None
    assert not (tmp_path / "My config").exists()


def test_unicode_is_kept(tmp_path):
    w = make(tmp_path)
    w.write("café → ok\n")
    assert read(w) == "café → ok\n"


def test_rollover_into_parts(tmp_path):
    w = make(tmp_path, max_mb=1)
    line = "x" * 1023 + "\n"                  # exactly 1 KiB
    for _ in range(2 * 1024 + 5):            # a little over 2 MiB
        w.write(line)
    w.close()
    names = sorted(p.name for p in (tmp_path / "My config").iterdir())
    assert names == ["2026-12-13_09-05-07.log", "2026-12-13_09-05-07_part2.log",
                     "2026-12-13_09-05-07_part3.log"]
    folder = tmp_path / "My config"
    assert (folder / names[0]).stat().st_size == 1024 * 1024
    assert w.path.name.endswith("_part3.log")
    total = sum(p.stat().st_size for p in folder.iterdir())
    assert total == (2 * 1024 + 5) * 1024


def test_prune_keeps_newest_and_touches_nothing_else(tmp_path):
    folder = tmp_path / "My config"
    folder.mkdir()
    for day in range(1, 8):
        (folder / f"2026-12-0{day}_10-00-00.log").write_text("old")
    (folder / "notes.txt").write_text("keep me")
    (folder / "old.log.bak").write_text("keep me too")
    (folder / "sub").mkdir()
    (tmp_path / "Other").mkdir()
    (tmp_path / "Other" / "2020-01-01_00-00-00.log").write_text("other config")
    w = make(tmp_path, keep=3)
    w.write("hi\n")
    logs = sorted(p.name for p in folder.glob("*.log"))
    assert logs == ["2026-12-06_10-00-00.log", "2026-12-07_10-00-00.log", "2026-12-13_09-05-07.log"]
    assert (folder / "notes.txt").exists() and (folder / "old.log.bak").exists()
    assert (folder / "sub").is_dir()
    assert (tmp_path / "Other" / "2020-01-01_00-00-00.log").exists()


def test_os_error_is_caught_and_recorded(tmp_path):
    blocker = tmp_path / "My config"
    blocker.write_text("a file where the folder should be")
    w = make(tmp_path)
    w.write("line\n")           # must not raise
    assert w.error
    assert w.path is None
    w.write("more\n")
    w.close()
    w.close()


def test_write_error_midway_is_recorded(tmp_path, monkeypatch):
    w = make(tmp_path)
    w.write("ok\n")

    class Boom:
        def write(self, data):
            raise OSError("disk full")

        def flush(self):
            pass

        def close(self):
            pass

    w._handle = Boom()
    w.write("next\n")
    assert w.error == "disk full"
    w.write("again\n")          # stopped: nothing more happens
    w.close()
    assert read(w) == "ok\n"


# -- LogView ------------------------------------------------------------------------
def feed(view, text):
    view.feed(text)
    view._flush()


def test_find_text_wraps_and_is_case_insensitive(app):
    view = LogView()
    feed(view, "alpha\nBeta\nalpha again\n")
    assert view.find_text("alpha")
    assert view.textCursor().selectedText() == "alpha"
    first = view.textCursor().selectionStart()
    assert view.find_text("ALPHA")
    second = view.textCursor().selectionStart()
    assert second > first
    assert view.find_text("alpha")           # wraps to the first again
    assert view.textCursor().selectionStart() == first
    assert view.find_text("alpha", backwards=True)   # wraps backwards to the last
    assert view.textCursor().selectionStart() == second
    assert view.find_text("beta")
    assert not view.find_text("missing")
    assert not view.find_text("")


def test_count_matches(app):
    view = LogView()
    feed(view, "Error one\nerror two\nfine\n")
    assert view.count_matches("error") == 2
    assert view.count_matches("nothing") == 0
    assert view.count_matches("") == 0


def test_find_sees_text_not_yet_flushed(app):
    view = LogView()
    view.feed("pending words\n")
    assert view.count_matches("pending") == 1
    assert view.find_text("words")


def test_highlighter_marks_error_lines_not_launcher_lines(app):
    view = LogView()
    feed(view, "all good\nTraceback (most recent call last)\n[launcher] Error: gone\n"
               "torch.OutOfMemoryError\nProcess Killed\nCUDA out of memory\n")
    doc = view.document()

    def red(block_number):
        block = doc.findBlockByNumber(block_number)
        formats = block.layout().formats()
        return bool(formats) and formats[0].format.foreground().color() == theme.colour("danger-text")

    assert not red(0)
    assert red(1)
    assert not red(2)           # the launcher's own lines keep their look
    assert red(3) and red(4) and red(5)


def test_highlighter_survives_both_themes(app):
    original = theme.mode()
    view = LogView()
    feed(view, "ERROR boom\nok\n")
    try:
        for name in (theme.LIGHT, theme.DARK, theme.LIGHT):
            theme._use(name)
            view.retheme()
            block = view.document().findBlockByNumber(0)
            assert block.layout().formats()[0].format.foreground().color() == theme.colour("danger-text")
    finally:
        theme._use(original)
        view.retheme()


def test_in_place_progress_bar_still_works(app):
    view = LogView()
    feed(view, "step\n  1/3\r  2/3\r  3/3\ndone\n")
    assert view.toPlainText().splitlines() == ["step", "  3/3", "done"]


def test_save_to_writes_text(app, tmp_path):
    view = LogView()
    feed(view, "café\nsecond\n")
    target = tmp_path / "out.log"
    view.save_to(target)
    assert target.read_bytes() == "café\nsecond\n".encode("utf-8")


def test_save_to_raises_oserror(app, tmp_path):
    view = LogView()
    feed(view, "x\n")
    with pytest.raises(OSError):
        view.save_to(tmp_path / "missing-folder" / "out.log")


# -- LogSearchBar -------------------------------------------------------------------
def test_search_bar_enter_shift_enter_escape(app):
    view = LogView()
    feed(view, "one hit\ntwo hit\nthree hit\nnone\n")
    bar = LogSearchBar(view)
    bar.show()
    assert bar.field.placeholderText() == "Search the log"
    QTest.keyClicks(bar.field, "hit")
    assert bar.count_label.text() == "3 matches"
    start = view.textCursor().selectionStart()
    assert view.textCursor().selectedText() == "hit"
    QTest.keyClick(bar.field, Qt.Key.Key_Return)
    after_next = view.textCursor().selectionStart()
    assert after_next > start
    QTest.keyClick(bar.field, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    assert view.textCursor().selectionStart() == start
    QTest.keyClick(bar.field, Qt.Key.Key_Escape)
    assert bar.field.text() == ""
    assert bar.count_label.text() == ""
    assert not view.textCursor().hasSelection()


def test_search_bar_counts_and_buttons(app):
    view = LogView()
    feed(view, "a hit\n")
    bar = LogSearchBar(view)
    bar.field.setText("hit")
    assert bar.count_label.text() == "1 match"
    bar.field.setText("zzz")
    assert bar.count_label.text() == "No match"
    bar.field.setText("hit")
    bar.next_button.click()
    bar.previous_button.click()
    assert view.textCursor().selectedText() == "hit"
    bar.focus_search()


def test_logfile_module_has_no_qt():
    source = open(logfile.__file__, encoding="utf-8").read()
    assert "PySide6" not in source
