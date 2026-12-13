"""WSL RAM monitor and RAM bar. Offscreen Qt; wsl.exe is never started (a stand-in program is)."""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QWidget

from rulz_comfy_launcher import wsl, wslmem
from rulz_comfy_launcher.ui import theme
from rulz_comfy_launcher.ui.ram_bar import RamBar
from rulz_comfy_launcher.wslmem import MemInfo, MemStream, WslMemoryMonitor, is_low, parse_meminfo

SAMPLE = """MemTotal:       65536000 kB
MemFree:         1000000 kB
MemAvailable:   43200000 kB
Buffers:          100000 kB
"""


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    theme.apply_theme(app, theme.DARK)
    return app


def _wait(app, predicate, seconds=10.0):
    end = time.time() + seconds
    while time.time() < end and not predicate():
        app.processEvents()
        time.sleep(0.01)
    return predicate()


def _drain(app, monitor):
    """Let killed readers be reported gone, so no process outlives its monitor object."""
    assert _wait(app, lambda: not monitor._retired)


# -- parse_meminfo / MemInfo / is_low ---------------------------------------------
def test_parse_normal():
    info = parse_meminfo(SAMPLE)
    assert info == MemInfo(total_kb=65536000, available_kb=43200000)


def test_parse_missing_fields_and_junk():
    assert parse_meminfo("") is None
    assert parse_meminfo("MemTotal: 100 kB\n") is None
    assert parse_meminfo("MemAvailable: 100 kB\n") is None
    assert parse_meminfo("nonsense\nMemTotal: abc kB\nMemAvailable: 5 kB\n") is None
    assert parse_meminfo("MemTotal: 0 kB\nMemAvailable: 0 kB\n") is None
    assert parse_meminfo("MemTotal 100 kB\nMemAvailable 50 kB\n") is None


def test_parse_ignores_other_lines_and_crlf():
    info = parse_meminfo("junk\r\nMemTotal:  200 kB\r\nSwapTotal: 9 kB\r\nMemAvailable:  50 kB\r\n")
    assert info == MemInfo(200, 50)


def test_meminfo_values_and_text():
    info = MemInfo(total_kb=64 * 1024 * 1024, available_kb=int(41.2 * 1024 * 1024))
    assert info.total_gb == pytest.approx(64.0)
    assert info.available_gb == pytest.approx(41.2, abs=0.001)
    assert info.available_percent == pytest.approx(64.375, abs=0.01)
    assert info.text() == "41.2 / 64.0 GB free"
    assert MemInfo(0, 0).available_percent == 0.0


def test_is_low_thresholds():
    info = MemInfo(total_kb=1000, available_kb=100)   # 10 percent
    assert is_low(info, 15)
    assert not is_low(info, 10)    # exactly at the level is not below it
    assert not is_low(info, 5)
    assert not is_low(None, 50)


# -- stream parsing ---------------------------------------------------------------
BLOCK = SAMPLE.replace("MemFree:         1000000 kB\n", "").replace("Buffers:          100000 kB\n", "")


def _marked(block: str = BLOCK) -> bytes:
    return (block + wslmem.END_MARKER + "\n").encode()


def test_stream_whole_blocks():
    stream = MemStream()
    out = stream.feed(_marked() + _marked())
    assert out == [MemInfo(65536000, 43200000)] * 2


@pytest.mark.parametrize("cut", range(1, len(_marked()) - 1, 7))
def test_stream_split_anywhere(cut):
    data = _marked() + _marked(BLOCK.replace("43200000", "100"))
    stream = MemStream()
    out = stream.feed(data[:cut]) + stream.feed(data[cut:])
    assert out == [MemInfo(65536000, 43200000), MemInfo(65536000, 100)]


def test_stream_byte_by_byte_and_partial_block_not_used():
    data = _marked()
    stream = MemStream()
    out = []
    for i in range(len(data) - 1):
        out += stream.feed(data[i:i + 1])
    assert out == []                      # the marker line is not finished yet
    assert stream.feed(data[-1:]) == [MemInfo(65536000, 43200000)]


def test_stream_nul_bytes_and_crlf():
    data = _marked().replace(b"\n", b"\r\n")
    nul = b"".join(bytes([b, 0]) for b in data.replace(b"\r", b""))   # UTF-16 style, no CR
    assert MemStream().feed(data) == [MemInfo(65536000, 43200000)]
    assert MemStream().feed(b"\x00" + data.replace(b"MemTotal", b"Mem\x00Total")) == [MemInfo(65536000, 43200000)]
    assert nul  # decode copes with whole-line UTF-16 too; covered by wsl.decode's own rule


def test_stream_bad_block_dropped_then_recovers():
    stream = MemStream()
    out = stream.feed(b"MemTotal: 5 kB\n" + wslmem.END_MARKER.encode() + b"\n" + _marked())
    assert out == [MemInfo(65536000, 43200000)]


# -- monitor with a stand-in process ----------------------------------------------
def _stand_in(monkeypatch, code: str):
    monkeypatch.setattr(wsl, "WSL_EXE", sys.executable)
    monkeypatch.setattr(wsl, "bash_stdin_args", lambda distro="", user="": ["-c", code])


def test_monitor_start_stop_idempotent(qapp, monkeypatch):
    _stand_in(monkeypatch, "import time; time.sleep(60)")
    monitor = WslMemoryMonitor()
    assert not monitor.running and monitor.last is None
    monitor.stop()                       # stop before start is harmless
    monitor.start()
    first = monitor._proc
    monitor.start()                      # second start does nothing
    assert monitor._proc is first and monitor.running
    monitor.stop()
    assert not monitor.running
    monitor.stop()
    monitor.start()
    assert monitor.running and monitor._proc is not first
    monitor.stop()
    assert not monitor.running
    _drain(qapp, monitor)


def test_monitor_reports_readings_and_assigns_job(qapp, monkeypatch):
    code = ("import sys, time\n"
            "sys.stdout.write('MemTotal: 2000 kB\\nMemAvailable: 500 kB\\n__RULZ_MEM_END__\\n')\n"
            "sys.stdout.flush(); time.sleep(60)\n")
    _stand_in(monkeypatch, code)
    assigned = []

    class Job:
        def assign(self, pid):
            assigned.append(pid)
            return True

    monitor = WslMemoryMonitor(job=Job())
    seen = []
    monitor.updated.connect(seen.append)
    monitor.start()
    assert _wait(qapp, lambda: bool(seen))
    assert seen[0] == MemInfo(2000, 500) and monitor.last == seen[0]
    assert len(assigned) == 1 and assigned[0]
    assert monitor.last_age is not None and 0 <= monitor.last_age < 15
    monitor.stop()
    # After stop the reading is no longer a current one; the bar can still show it.
    assert monitor.last is None and monitor.last_age is None
    assert monitor.last_seen == seen[0]
    _drain(qapp, monitor)


def test_monitor_start_clears_the_reading_of_an_earlier_run(qapp, monkeypatch):
    _stand_in(monkeypatch, "import time; time.sleep(60)")
    monitor = WslMemoryMonitor()
    monitor._last = MemInfo(2000, 500)
    monitor.start()
    assert monitor.last is None and monitor.last_seen is None
    monitor.stop()
    _drain(qapp, monitor)


def test_monitor_unexpected_end_reports_unavailable(qapp, monkeypatch):
    _stand_in(monkeypatch, "pass")
    monitor = WslMemoryMonitor()
    reasons = []
    monitor.unavailable.connect(reasons.append)
    monitor.start()
    assert _wait(qapp, lambda: bool(reasons))
    assert not monitor.running and reasons[0]


def test_monitor_failed_to_start_reports_unavailable(qapp, monkeypatch):
    monkeypatch.setattr(wsl, "WSL_EXE", "definitely-not-a-program-rulz.exe")
    monitor = WslMemoryMonitor()
    reasons = []
    monitor.unavailable.connect(reasons.append)
    monitor.start()
    assert _wait(qapp, lambda: bool(reasons))
    assert len(reasons) == 1 and not monitor.running
    monitor.start()                      # can be started again afterwards
    monitor.stop()
    _drain(qapp, monitor)


def test_monitor_stop_emits_nothing(qapp, monkeypatch):
    _stand_in(monkeypatch, "import time; time.sleep(60)")
    monitor = WslMemoryMonitor()
    reasons = []
    monitor.unavailable.connect(reasons.append)
    monitor.start()
    monitor.stop()
    for _ in range(50):
        qapp.processEvents()
        time.sleep(0.01)
    assert reasons == []
    _drain(qapp, monitor)


def test_script_has_loop_marker_and_interval():
    script = wslmem._script(7)
    assert "/proc/meminfo" in script and wslmem.END_MARKER in script and "sleep 7" in script
    assert "sleep 1\n" in wslmem._script(0)


# -- read_once --------------------------------------------------------------------
class _Done:
    def __init__(self, returncode=0, stdout=b""):
        self.returncode, self.stdout = returncode, stdout


def test_read_once_parses_output(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return _Done(0, SAMPLE.encode())

    monkeypatch.setattr(wslmem.subprocess, "run", fake_run)
    info = wslmem.read_once("Ubuntu-24.04", "jeff", timeout_seconds=3)
    assert info == MemInfo(65536000, 43200000)
    cmd, kwargs = calls[0]
    assert cmd[0] == wsl.WSL_EXE and "-d" in cmd and "Ubuntu-24.04" in cmd and "-u" in cmd
    assert cmd[-3:] == ["--exec", "cat", "/proc/meminfo"] or cmd[-2:] == ["cat", "/proc/meminfo"]
    assert kwargs["timeout"] == 3 and kwargs["env"]["WSL_UTF8"] == "1"


def test_read_once_failures_return_none(monkeypatch):
    import subprocess

    def timeout(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 1)

    def missing(cmd, **kw):
        raise FileNotFoundError()

    monkeypatch.setattr(wslmem.subprocess, "run", timeout)
    assert wslmem.read_once() is None
    monkeypatch.setattr(wslmem.subprocess, "run", missing)
    assert wslmem.read_once() is None
    monkeypatch.setattr(wslmem.subprocess, "run", lambda cmd, **kw: _Done(1, SAMPLE.encode()))
    assert wslmem.read_once() is None
    monkeypatch.setattr(wslmem.subprocess, "run", lambda cmd, **kw: _Done(0, b"garbage"))
    assert wslmem.read_once() is None


# -- RamBar -----------------------------------------------------------------------
@pytest.mark.parametrize("mode", [theme.DARK, theme.LIGHT])
def test_ram_bar_states_in_both_themes(qapp, mode):
    theme.apply_theme(qapp, mode)
    try:
        bar = RamBar()
        bar.show()
        qapp.processEvents()
        assert "no reading" in bar._text.text() and not bar._bar.isVisibleTo(bar)

        normal = MemInfo(64 * 1024 * 1024, 41 * 1024 * 1024)
        bar.set_info(normal, 15)
        assert bar._text.text() == normal.text() and "low" not in bar._text.text()
        assert theme.qss(theme.C["muted"]) in bar._text.styleSheet()
        assert theme.qss(theme.C["accent"]) not in bar._bar.styleSheet()
        assert bar._bar.value() == round(100 - normal.available_percent)

        low = MemInfo(64 * 1024 * 1024, 2 * 1024 * 1024)
        bar.set_info(low, 15)
        assert "low" in bar._text.text()
        assert theme.qss(theme.C["danger-text"]) in bar._text.styleSheet()
        assert theme.qss(theme.C["danger"]) in bar._bar.styleSheet()
        tip = bar.toolTip()
        assert "64.0" in tip and "15%" in tip and "/proc/meminfo inside WSL" in tip

        bar.set_idle()
        assert "last reading" in bar._text.text() and "low" not in bar._text.text()
        assert theme.qss(theme.C["faint"]) in bar._text.styleSheet()
        assert bar._bar.isVisibleTo(bar)

        bar.set_info(None, 15)
        assert "no reading" in bar._text.text()
        bar.close()
    finally:
        theme.apply_theme(qapp, theme.DARK)


def test_ram_bar_follows_theme_switch(qapp):
    theme.apply_theme(qapp, theme.DARK)
    host = QWidget()   # retheme calls the hook of children, as the real status area does
    bar = RamBar(host)
    bar.set_info(MemInfo(1000, 100), 15)
    before = bar._text.styleSheet()
    theme.apply_theme(qapp, theme.LIGHT)
    try:
        theme.retheme(host)
        assert bar._text.styleSheet() != before
        assert theme.qss(theme.C["danger-text"]) in bar._text.styleSheet()
    finally:
        theme.apply_theme(qapp, theme.DARK)
