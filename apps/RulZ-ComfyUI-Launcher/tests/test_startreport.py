"""The start-up report: reading ComfyUI's output, and the saved names."""
from __future__ import annotations

import pytest

from rulz_comfy_launcher.startreport import (LINES_AFTER_READY, MAX_PARTIAL, ReportParser, SeenStore, failed_text,
                                             format_report, new_since, node_name, seen_path)

N = "/home/u/ComfyUI/custom_nodes/"
INFO = "\x1b[32m[INFO]\x1b[0m "
WARN = "\x1b[1m\x1b[33m[WARNING]\x1b[0m "
LOG = (INFO + "\nPrestartup times for custom nodes:\n"
       + INFO + f"   0.3 seconds (PRESTARTUP FAILED): {N}early\n" + INFO + "\n"
       + WARN + "Traceback (most recent call last):\n  File \"x.py\"\n\n"
       + WARN + f"Cannot import {N}broken module for custom nodes: No module named 'foo'\nsecond line\n"
       + WARN + f"Error while calling comfy_entrypoint in {N}v3: bad thing\n"
       + INFO + "\nImport times for custom nodes:\n"
       + INFO + f"   0.0 seconds: {N}websocket_image_save.py\n"
       + "a print from a thread\n\n[launcher] a line of the launcher\n"
       + INFO + f"   0.2 seconds (IMPORT FAILED): {N}v3\n"
       + INFO + f"   1.5 seconds (IMPORT FAILED): {N}broken\n"
       + INFO + f"  12.0 seconds: {N}slow\n"
       + INFO + "\n" + INFO + "Starting server\n\n" + INFO + "To see the GUI go to: http://127.0.0.1:8188\n")


def read(text: str, step: int = 0) -> ReportParser:
    parser = ReportParser()
    pieces = [text] if not step else [text[i:i + step] for i in range(0, len(text), step)]
    assert sum(parser.feed(piece) for piece in pieces) == (1 if parser.report else 0)
    return parser


@pytest.mark.parametrize("step", [0, 1, 2, 3, 7, 61])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_the_table_is_read_from_pieces_cut_anywhere(step, newline):
    report = read(LOG.replace("\n", newline), step).report
    assert [(n.name, n.seconds, n.failed) for n in report.nodes] == [
        ("websocket_image_save.py", 0.0, False), ("v3", 0.2, True), ("broken", 1.5, True), ("slow", 12.0, False)]
    assert {n.name: n.reason for n in report.failed} == {"broken": "No module named 'foo'", "v3": "bad thing"}
    assert [n.name for n in report.slowest][:2] == ["slow", "broken"]
    assert report.total_seconds == pytest.approx(13.7)
    assert failed_text(report) == "2 custom nodes failed to load"


def test_windows_paths_timestamps_and_an_old_comfyui_without_tags():
    text = ("Import times for custom nodes:\n"
            "2026-01-02 03:04:05.123    0.1 seconds: C:\\Comfy UI\\custom_nodes\\a node\n"
            "[2026-01-02 03:04:05,1]    0.2 seconds (IMPORT FAILED): \\\\srv\\s\\custom_nodes\\b\n\n")
    report = read(text).report
    assert [n.name for n in report.nodes] == ["a node", "b"]
    assert failed_text(report) == "1 custom node failed to load"
    assert node_name("/a/b/") == "b"


def test_the_table_can_arrive_after_the_server_counts_as_running():
    parser = ReportParser()
    parser.server_ready()
    assert parser.feed(LOG) and len(parser.report.nodes) == 4


def test_a_start_without_a_table_gives_nothing_and_stops_reading():
    parser = read("Skipping all custom nodes\nTo see the GUI go to: http://x\nImport times for custom nodes:\n")
    assert parser.done and parser.report is None
    parser = ReportParser()
    parser.server_ready()
    parser.feed("line\n" * LINES_AFTER_READY)
    assert parser.done and parser.report is None


def test_a_table_cut_off_is_not_a_report():
    parser = read(INFO + "\nImport times for custom nodes:\n" + INFO + f"   0.1 seconds: {N}a\n")
    assert parser.report is None and not parser.done
    # A blank line without the table's tag is someone else's: still not ended.
    assert not parser.feed("\n\n") and parser.report is None


def test_a_table_ends_after_many_foreign_lines():
    parser = ReportParser()
    parser.feed("Import times for custom nodes:\n" + f"   0.1 seconds: {N}a\n")
    assert parser.feed("noise\n" * 40) and parser.report.names == {"a"}


def test_memory_stays_bounded():
    parser = ReportParser()
    parser.feed("x" * (MAX_PARTIAL * 4))
    assert len(parser._partial) <= MAX_PARTIAL
    parser.feed("\n" + "Cannot import /p/%s module for custom nodes: %s\n" % ("a", "y" * 5000))
    assert len(parser._reasons["/p/a"]) <= 200
    parser.feed("Import times for custom nodes:\n" + "".join(f"  0.1 seconds: /p/n{i}\n" for i in range(3000)) + "\n")
    assert len(parser.report.nodes) == 2000


def test_new_since_and_the_report_text():
    report = read(LOG).report
    assert new_since(report, None) is None
    text = format_report("<b>x</b>", report, None)
    assert "New since" not in text and "'<b>x</b>'" in text
    assert "4 custom nodes, 13.7 seconds of import time. 2 failed to load." in text
    assert "broken: No module named 'foo'" in text
    new = new_since(report, {"slow", "broken", "v3", "gone"})
    assert new == ["websocket_image_save.py"]
    assert "New since the last start\n  websocket_image_save.py" in format_report("x", report, new)
    assert "Nothing new." in format_report("x", report, [])


def test_the_saved_names(tmp_path):
    path = seen_path(tmp_path / "config.json")
    assert path == tmp_path / "config.startreports.json"
    store = SeenStore(path)
    assert store.names("a") is None
    store.save("a", {"x", "y"})
    store.save("b", {"z"})
    assert SeenStore(path).names("a") == {"x", "y"}
    store.remove("a")
    assert store.names("a") is None and store.names("b") == {"z"}
    for broken in ("{", "[1]", '{"b": 3}'):
        path.write_text(broken, encoding="utf-8")
        assert store.names("b") is None
    store.save("b", {"z"})
    assert store.names("b") == {"z"}
    (tmp_path / "file").write_text("")
    SeenStore(tmp_path / "file" / "below").save("a", {"x"})   # cannot be written: no error


@pytest.mark.parametrize("after, reason", [
    ("\n\nIMPORTANT: PLEASE READ THIS\n\nmore\n", "IMPORTANT: PLEASE READ THIS"),
    ("\n[INFO] another node says hello\nnot a reason\n", ""),
])
def test_a_reason_that_starts_on_a_later_line(after, reason):
    parser = read("[WARNING] Cannot import /c/np module for custom nodes: " + after
                  + "[INFO] \nImport times for custom nodes:\n[INFO]    0.1 seconds (IMPORT FAILED): /c/np\n[INFO] \n")
    assert [n.reason for n in parser.report.failed] == [reason]
