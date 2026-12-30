"""Regression tests for the audit of 2026-12-26 (the window)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from PIL import Image

from posematch.batch import BatchRow
from posematch.engine.fake import FakeEngine, fake_person
from posematch.library import add_sources, index_library
from posematch.library import rank as rank_module
from posematch.library import scan as scan_module
from posematch.library.rank import RankedEntry
from posematch.ui import batch as batch_names
from posematch.ui.batch_list import BatchList
from qtutil import pump
from test_engine_host import an_image, hosts, make_host  # noqa: F401 - the fixtures, used by name
from test_ui_batch import finished, images, ready, run_batch  # noqa: F401 - as above
from test_ui_flow import build, windows  # noqa: F401 - as above


def entry(name: str) -> RankedEntry:
    return RankedEntry(name, name, 90.0, 90.0, None, None, False, 10, False, None, None, 1, None)


# -- the rows of the Batch window: no layout of all of them for each one ----------------------------


@pytest.fixture
def rows(qapp, monkeypatch):
    """A list of 300 rows of a batch that waits, with what was measured and what was painted."""
    view = BatchList()
    view.resize(900, 600)
    view.top_n = 3
    view.batch.add([f"/in/{i:03d}.png" for i in range(300)])
    for item in view.batch.items:
        item.in_batch = True
    view.show()
    view.doItemsLayout()
    qapp.processEvents()
    measured, painted = [], []
    height, paint = BatchList.row_height, BatchList.paint_row
    monkeypatch.setattr(BatchList, "row_height", lambda self, item: (measured.append(1), height(self, item))[1])
    monkeypatch.setattr(BatchList, "paint_row", lambda self, p, rect, number, item: (
        painted.append(number), paint(self, p, rect, number, item))[1])
    yield view, measured, painted
    view.inputs.close()
    view.close()
    view.deleteLater()


def matched(index: int) -> BatchRow:
    return BatchRow(index, f"/in/{index:03d}.png", "ok", people=(fake_person(0),), width=96, height=144,
                    entries=tuple(entry(f"/r/{n}.jpg") for n in range(3)))


def unreadable(index: int) -> BatchRow:
    return BatchRow(index, f"/in/{index:03d}.png", "unreadable", "cannot read it")


def test_a_row_that_keeps_its_height_is_only_painted_again(qapp, rows):
    view, measured, painted = rows
    view.batch.items[1].row = matched(1)
    view.batch.changed(1)
    pump(qapp, lambda: 1 in painted, what="the row to be painted")
    assert len(measured) < 60, f"{len(measured)} rows were measured for one that changed"
    del measured[:], painted[:]
    view.toggle(1, 2)  # a click on a tile
    pump(qapp, lambda: 1 in painted, what="the row to be painted")
    assert len(measured) < 60


def test_the_rows_below_follow_a_row_that_gets_shorter(qapp, rows):
    view, _measured, painted = rows
    full = view.visualRect(view.batch.index(1)).height()
    view.batch.items[1].row = unreadable(1)
    view.batch.changed(1)
    pump(qapp, lambda: {1, 2} <= set(painted), what="the rows to be painted")
    this, below = (view.visualRect(view.batch.index(n)) for n in (1, 2))
    assert this.height() < full and below.top() == this.bottom() + 1
    last = len(view.batch.items) - 1  # and the end of the list is where the last row ends
    view.batch.items[last].row = unreadable(last)
    view.batch.changed(last)
    qapp.processEvents()
    view.scrollToBottom()
    assert view.visualRect(view.batch.index(last)).bottom() + 1 == view.viewport().height()


def test_many_rows_that_change_their_height_together_get_one_layout(qapp, rows):
    """As when a batch is stopped early: every row that was not reached gets shorter."""
    view, measured, _painted = rows
    for index in range(1, 300):
        view.batch.items[index].row = unreadable(index)
        view.batch.changed(index)
    qapp.processEvents()
    assert view.visualRect(view.batch.index(2)).top() == view.visualRect(view.batch.index(1)).bottom() + 1
    assert len(measured) < 3 * 300, f"{len(measured)} measured: laid out again and again"


# -- Start reads the input pictures again -----------------------------------------------------------


def test_a_repaired_and_a_replaced_input_get_their_new_picture(qapp, ready, tmp_path):  # noqa: F811
    window = ready()
    paths = images(tmp_path, 2)
    good = Path(paths[0]).read_bytes()
    Path(paths[0]).write_bytes(good[:40])  # a file that was still being copied
    batch = run_batch(qapp, window, paths)
    pictures = batch.list.inputs
    pump(qapp, lambda: len(pictures) == 2, what="the pictures of the first run")
    old = pictures.get(paths[1])
    assert pictures.get(paths[0]) is None and old is not None

    Path(paths[0]).write_bytes(good)
    Image.new("RGB", (96, 144), (0, 0, 255)).save(paths[1])
    batch.start_button.click()
    batch.discard_dialog.confirm_button.click()  # the first run's picks were not saved
    assert pictures.get(paths[1]) is old  # shown until the new one is there: nothing goes blank
    finished(qapp, batch)
    pump(qapp, lambda: pictures.get(paths[0]) is not None, timeout=10, what="the picture of the repaired file")
    pump(qapp, lambda: pictures.get(paths[1]) is not old, timeout=10, what="the picture of the replaced file")
    assert pictures.get(paths[1]).pixelColor(5, 5).name() == "#0000ff"


# -- a slow drive does not hold up the window ---------------------------------------------------------


def slow_library(tmp_path: Path, count: int = 300) -> None:
    folder = tmp_path / "refs"
    folder.mkdir()
    for i in range(count):
        (folder / f"{i:03d}.png").write_bytes(b"")
    add_sources(tmp_path / "data", "L", [folder])


def test_a_search_is_answered_while_the_folders_are_listed(qapp, tmp_path, make_host, monkeypatch):  # noqa: F811
    slow_library(tmp_path)
    host, ev, made = make_host()
    monkeypatch.setattr(scan_module, "_ASK_S", 0.0, raising=False)
    looked_at, analysed_at_the_last = [], []
    real = scan_module._stat

    def stat(path):
        looked_at.append(path)
        if len(looked_at) == 1:
            deadline = time.monotonic() + 20
            while host._search_slot is None and time.monotonic() < deadline:
                time.sleep(0.005)
        if len(looked_at) == 300:
            analysed_at_the_last.append(len(made[0].analysed) if made else 0)
        return real(path)

    monkeypatch.setattr(scan_module, "_stat", stat)
    host.start_index(1, "L")
    pump(qapp, lambda: looked_at, what="the listing")
    host.search(2, an_image(tmp_path))
    pump(qapp, lambda: ev.of("input_ready"), what="the search")
    host.stop_index()
    pump(qapp, lambda: ev.of("index_finished"), what="the end of the run")
    assert set(analysed_at_the_last) <= {1}  # it was analysed before the last file was looked at


@pytest.mark.parametrize("what", ["close", "another library"])
def test_a_library_that_is_still_being_read_holds_nothing_up(
        qapp, tmp_path, make_host, monkeypatch, what):  # noqa: F811
    slow_library(tmp_path)
    monkeypatch.setattr(scan_module, "_ASK_S", 1000.0, raising=False)
    index_library(tmp_path / "data", "L", FakeEngine(), "cpu", should_stop=lambda: True)  # lists it only
    host, ev, _ = make_host()
    looked_at = []
    real = rank_module._stamp_or_none

    def stamp(path):
        looked_at.append(path)
        if len(looked_at) == 1:
            deadline = time.monotonic() + 20
            while not host._shutdown and host._current["refs"] == 1 and time.monotonic() < deadline:
                time.sleep(0.005)
        return real(path)

    monkeypatch.setattr(rank_module, "_stamp_or_none", stamp)
    host.load_references(1, "L")
    pump(qapp, lambda: looked_at, what="the reading")
    if what == "close":
        host.shutdown()
        assert not host._score_thread.is_alive()
    else:
        host.load_references(2, "nothing of this name")
        pump(qapp, lambda: ev.of("references_failed"), what="the answer for the other library")
        assert ev.tokens("references_failed") == [2] and ev.of("references_ready") == []
    assert len(looked_at) < 300, "every file was looked at first"


# -- saving the picks -----------------------------------------------------------------------------------


def test_the_room_for_a_name_is_worked_out_once_per_suffix(tmp_path, monkeypatch):
    calls = []
    real = batch_names.safe_stem
    monkeypatch.setattr(batch_names, "safe_stem", lambda *a: (calls.append(a), real(*a))[1])
    found = [BatchRow(i, f"/in/{i}.png", "ok", entries=(entry(f"/r/{i}.jpg"), entry(f"/r/{'y' * 280}{i}.webp")))
             for i in range(50)]
    items = batch_names.pick_items(found, [(i, rank) for i in range(50) for rank in (1, 2)], tmp_path)
    assert len(items) == 100 and items[0].stem == "0__1__0"
    assert len(calls) == 2
    # The room is that of each suffix: a long name is cut so that saving cuts nothing more off.
    assert real(items[1].stem, tmp_path, ".webp") == items[1].stem != f"0__2__{'y' * 280}0"
