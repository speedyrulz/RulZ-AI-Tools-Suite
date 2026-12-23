"""2.2.3: slow start-up, slow log and slow polls. These check that the faster ways give the same result."""
from __future__ import annotations

import random
import socket
import sys
from pathlib import Path

import pytest
from PySide6.QtGui import QTextCursor, QTextOption
from PySide6.QtWidgets import QApplication

from rulz_comfy_launcher import detachedrun, startup, winlaunch
from rulz_comfy_launcher.model import OptionState
from rulz_comfy_launcher.options import builtin_catalog
from rulz_comfy_launcher.textstream import TextStream
from rulz_comfy_launcher.ui.options_panel import OptionsPanel
from rulz_comfy_launcher.ui.widgets import LogView
from test_detached import BOOT


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _write(log: LogView, text: str):
    log.feed(text)
    log._flush()


# -- the log ------------------------------------------------------------------------
class _StepByStep:
    """The plain way: every step of the stream is one change of the document."""

    def __init__(self, max_lines):
        self.view = LogView(max_lines=max_lines)
        self.stream = TextStream()

    def write(self, text):
        cursor = QTextCursor(self.view.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        for step in self.stream.feed(text):
            if step[0] == "text":
                cursor.insertText(step[1])
            elif step[0] == "newline":
                cursor.insertBlock()
            else:
                cursor.movePosition(QTextCursor.MoveOperation.StartOfBlock, QTextCursor.MoveMode.KeepAnchor)
                cursor.removeSelectedText()


@pytest.mark.parametrize("max_lines", [1, 3, 8, 5000])
def test_a_batch_leaves_the_same_log_as_every_step_on_its_own(qapp, max_lines):
    rnd = random.Random(max_lines)
    pieces = ["\n", "\n", "\r", "\r\n", "a", "loss 0.1", " 50%|#####", "Error: x", "\x1b[31m", "\x1b[0m", "\x1b[K",
              "\x1b[A", "\t", "é", "\u4f60", "\U0001F600", "\u2028", "\u2029", "\x0c", "\x0b", "\x85", "\xa0", ""]
    for _ in range(60):
        log, plain = LogView(max_lines=max_lines), _StepByStep(max_lines)
        for _ in range(rnd.randint(1, 8)):
            text = "".join(rnd.choice(pieces) for _ in range(rnd.randint(0, 40)))
            _write(log, text)
            plain.write(text)
            assert log.toPlainText() == plain.view.toPlainText(), repr(text)
            assert log.blockCount() == plain.view.blockCount() <= max_lines


def test_a_big_batch_only_makes_the_lines_that_stay(qapp):
    log = LogView(max_lines=5)
    made = []
    log.document().contentsChange.connect(lambda _at, _gone, added: made.append(added))
    _write(log, "".join(f"line {i}\n" for i in range(10000)))
    assert log.toPlainText() == "line 9996\nline 9997\nline 9998\nline 9999\n"
    assert sum(made) < 200


def _breaks_anywhere(log):
    return log.wordWrapMode() == QTextOption.WrapMode.WrapAnywhere


def test_a_very_long_word_is_broken_anywhere_while_it_is_in_the_log(qapp):
    log = LogView(max_lines=10)
    log.show()
    _write(log, "some words\n" * 3)
    assert not _breaks_anywhere(log)
    for _ in range(3):   # no single piece is long, the line is
        _write(log, "x" * 20000)
    assert _breaks_anywhere(log)
    _write(log, "\n" + "line\n" * 5)
    assert _breaks_anywhere(log)
    _write(log, "line\n" * 5)
    assert not _breaks_anywhere(log) and "xx" not in log.toPlainText()
    _write(log, "x" * 60000)
    assert _breaks_anywhere(log)
    log.clear_log()
    assert not _breaks_anywhere(log)
    _write(log, "many words " * 10000)   # a long line of short words
    assert not _breaks_anywhere(log)


def test_a_very_long_word_that_stays_longer_after_the_limit_was_raised(qapp):
    log = LogView(max_lines=10)
    _write(log, "x" * 60000 + "\n" + "line\n" * 5)
    log.set_max_lines(20)
    _write(log, "line\n" * 10)
    assert "xx" in log.toPlainText() and _breaks_anywhere(log)
    _write(log, "line\n" * 10)
    assert "xx" not in log.toPlainText() and not _breaks_anywhere(log)


def test_a_search_for_something_that_is_not_there_reads_the_log_once(qapp, monkeypatch):
    log = LogView()
    _write(log, "one\ntwo Error\nthree\n")
    reads = []
    real = LogView._plain_pieces
    monkeypatch.setattr(LogView, "_plain_pieces", lambda self: reads.append(1) or real(self))
    monkeypatch.setattr(LogView, "find", lambda *a: pytest.fail("searched again"))
    for word in ("zq", "zqx", "zqxy"):
        assert log.find_text(word) is False and log.count_matches(word) == 0
        assert log.find_text(word, backwards=True) is False
    assert len(reads) == 1
    monkeypatch.undo()
    _write(log, "zqxy\n")
    assert log.count_matches("ZQXY") == 1 and log.find_text("zqxy") and log.textCursor().selectedText() == "zqxy"
    assert log.find_text("error") and log.textCursor().selectedText() == "Error"


# -- the options --------------------------------------------------------------------
def test_opening_a_section_shows_its_rows(qapp):
    catalog = builtin_catalog()
    panel = OptionsPanel()
    panel.set_catalog(catalog)
    panel.set_options({catalog.options[0].name: OptionState(True, "")})
    panel.show()
    for section in panel._sections.values():
        section.set_expanded(True)
        qapp.processEvents()
        assert section.content.isVisible()
    assert all(row.isVisible() and row.parentWidget() is not None for row in panel._rows.values())
    assert len(panel._rows) == sum(map(len, panel._section_specs.values()))
    panel.close()


# -- Windows ------------------------------------------------------------------------
def test_the_port_test_waits_shorter_for_this_pc(monkeypatch):
    waits = []

    def refuse(address, timeout):
        waits.append((address[0], timeout))
        raise ConnectionRefusedError

    monkeypatch.setattr(winlaunch.socket, "create_connection", refuse)
    for host in ("127.0.0.1", "::1", "localhost", "192.168.1.5"):
        assert winlaunch.port_in_use(host, 8188) is False
    assert [seconds for _host, seconds in waits] == [0.5, 0.5, 0.5, 2.0]


def test_the_port_test_finds_a_server():
    with socket.create_server(("127.0.0.1", 0)) as server:
        assert winlaunch.port_in_use("127.0.0.1", server.getsockname()[1]) is True


def test_an_unchanged_startup_shortcut_is_read_once(monkeypatch, tmp_path):
    monkeypatch.setattr(startup, "_last_read", None)
    monkeypatch.setattr(startup, "startup_folder", lambda: tmp_path)
    config = Path("config.json")
    program, _base, folder = startup.launch_target()
    good = "\n".join([program, startup.subprocess.list2cmdline(startup.shortcut_args(config, config)), folder])
    answers, reads = [startup.StartupError("no"), good, "other\nthing\nhere", good], []

    def powershell(_script, env):
        reads.append(env["RCL_LNK"])
        answer = answers[len(reads) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(startup, "_run_powershell", powershell)
    lnk = tmp_path / startup.shortcut_name(config, config)

    def state():
        return startup.shortcut_state(config, config)

    assert state() == "off" and not reads
    lnk.write_bytes(b"1")
    assert state() == "other"                               # a failed read is not kept
    assert [state(), state()] == ["on", "on"] and len(reads) == 2
    lnk.write_bytes(b"2")                                   # someone changed it
    assert [state(), state()] == ["other", "other"] and len(reads) == 3
    lnk.unlink()
    assert state() == "off"
    lnk.write_bytes(b"1")
    assert state() == "on" and len(reads) == 4


# -- the helper of a server that keeps running ----------------------------------------
def test_the_helper_starts_no_process_to_wait(bash):
    script = detachedrun.build_helper_script("/tmp/x", "0123456789", None, 321, "98765", BOOT)
    pause = next(line for line in script.split("\n") if line.startswith("rcl_pause()"))
    pipe = next(line for line in script.split("\n") if line.startswith("exec {RCL_W}"))
    test = f"{pipe}\nsleep() {{ echo slept; }}\n{pause}\nrcl_pause 0.05\nrcl_pause 0.05\necho done\n"
    # WSL has a Linux bash. Git Bash, which runs this test on Windows, cannot open such a pipe: it must then sleep.
    waits = [b"slept", b"slept"] if sys.platform == "win32" else []
    assert bash([], test).stdout.split() == [*waits, b"done"]
    test = f"sleep() {{ echo slept; }}\n{pause}\nrcl_pause 0.05\necho done\n"   # no pipe: the plain way
    assert bash([], test).stdout.split() == [b"slept", b"done"]
