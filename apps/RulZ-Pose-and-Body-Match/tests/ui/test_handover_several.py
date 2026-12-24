"""Saving several copies in one go (``save_several``) and the names given by ``stem``. Everything
runs offscreen in tmp_path."""

from __future__ import annotations

import errno
import os
import shutil
import threading
from types import SimpleNamespace

import pytest
from PIL import Image

from posematch.ui import handover
from posematch.ui.handover import SaveItem, SeveralResult, safe_stem
from qtutil import pump, settle


@pytest.fixture
def world(tmp_path):
    refs, dest = tmp_path / "refs", tmp_path / "dest"
    refs.mkdir()
    dest.mkdir()
    return refs, dest


def picture(path, colour=(255, 0, 0)) -> str:
    image = Image.new("RGB", (8, 4), colour)
    image.paste((0, 0, 255), (4, 0, 8, 4))
    image.save(path)
    return str(path)


def run(qapp, items, dest, **kwargs) -> SeveralResult:
    box = []
    handover.save_several(items, str(dest), done=box.append, **kwargs)
    pump(qapp, lambda: bool(box), what="done")
    return box[0]


def names(result) -> list[str]:
    return [os.path.basename(path) for _index, path in result.saved]


# -- saving -----------------------------------------------------------------------------------
def test_saves_in_order_with_the_names_and_bytes_of_save_copy(qapp, world):
    refs, dest = world
    a, b = picture(refs / "a.png"), picture(refs / "b.jpg")
    (dest / "a.png").write_bytes(b"someone else's")
    before = {p: open(p, "rb").read() for p in (a, b)}
    result = run(qapp, [SaveItem(a), SaveItem(b, flipped=True), SaveItem(a, flipped=True),
                        SaveItem(a, stem="match 01"), SaveItem(b, flipped=True, stem="match 02")], dest)
    assert names(result) == ["a-2.png", "b-flipped.jpg", "a-flipped.png", "match 01.png", "match 02.jpg"]
    assert [i for i, _ in result.saved] == [0, 1, 2, 3, 4]
    assert result.ok and result.text == "5 saved" and result.failed == () and result.not_tried == 0
    assert (dest / "a.png").read_bytes() == b"someone else's"
    assert (dest / "a-2.png").read_bytes() == before[a] == (dest / "match 01.png").read_bytes()
    with Image.open(dest / "a-flipped.png") as image:
        assert image.convert("RGB").getpixel((0, 0)) == (0, 0, 255)
    assert {p: open(p, "rb").read() for p in (a, b)} == before


def test_the_same_source_twice_gives_two_files(qapp, world):
    refs, dest = world
    a = picture(refs / "a.png")
    assert names(run(qapp, [SaveItem(a), SaveItem(a)], dest)) == ["a.png", "a-2.png"]


def test_two_calls_at_once_never_overwrite_each_other(qapp, world):
    refs, dest = world
    a = picture(refs / "a.png")
    box = []
    for _ in range(2):
        handover.save_several([SaveItem(a)] * 20, str(dest), done=box.append)
    pump(qapp, lambda: len(box) == 2, what="both")
    paths = [path for result in box for _i, path in result.saved]
    assert len(paths) == len(set(paths)) == len(os.listdir(dest)) == 40


def test_one_bad_item_does_not_stop_the_rest(qapp, world):
    refs, dest = world
    a = picture(refs / "a.png")
    bad = refs / "bad.png"
    bad.write_bytes(b"not a picture")
    result = run(qapp, [SaveItem(a), SaveItem(str(refs / "gone.png")), SaveItem(str(bad), flipped=True),
                        SaveItem(a)], dest)
    assert names(result) == ["a.png", "a-2.png"] and sorted(os.listdir(dest)) == ["a-2.png", "a.png"]
    assert result.failed == ((1, "The file is no longer there"), (2, "Could not read bad.png"))
    assert not result.ok and result.text == "2 saved, 2 failed: The file is no longer there"


def test_a_folder_that_is_not_there_is_said_once(qapp, world):
    refs, dest = world
    a = picture(refs / "a.png")
    result = run(qapp, [SaveItem(a)] * 5, dest / "nope")
    assert result.failed == ((0, handover.NO_FOLDER),) and result.not_tried == 4
    assert not result.ok and result.text == "Nothing saved: The destination folder is not there"
    assert not (dest / "nope").exists()


def test_a_folder_that_goes_during_the_run_stops_it(qapp, world):
    refs, dest = world
    a = picture(refs / "a.png")
    asked = []

    def remove_after_two() -> bool:
        asked.append(1)
        if len(asked) == 4:
            shutil.rmtree(dest)
        return False

    items = [SaveItem(a), SaveItem(str(refs / "gone.png"))] + [SaveItem(a)] * 4
    result = run(qapp, items, dest, cancelled=remove_after_two)
    assert len(result.saved) == 2 and result.not_tried == 2 and len(asked) == 4
    assert result.failed[-1] == (3, handover.NO_FOLDER)
    assert result.text == "2 saved, 2 failed, 2 not tried: The destination folder is not there"
    assert not dest.exists()


@pytest.mark.parametrize("flipped", [False, True])
def test_a_full_disk_stops_and_leaves_no_half_file(qapp, world, monkeypatch, flipped):
    refs, dest = world
    a = picture(refs / "a.png")
    calls = []

    def full_at_two(real):
        def write(*args):
            calls.append(1)
            if len(calls) == 2:
                args[1].write(b"half")
                raise OSError(errno.ENOSPC, "No space left on device")
            return real(*args)

        return write

    if flipped:
        monkeypatch.setattr(handover, "_encode_flipped", full_at_two(handover._encode_flipped))
    else:
        monkeypatch.setattr(handover.shutil, "copyfileobj", full_at_two(shutil.copyfileobj))
    result = run(qapp, [SaveItem(a, flipped=flipped)] * 4, dest)
    assert len(result.saved) == 1 and len(os.listdir(dest)) == 1 and result.not_tried == 2
    assert not result.ok
    assert result.text == "1 saved, 1 failed, 2 not tried: Could not save the copy: No space left on device"


def test_windows_disk_full_codes_count_as_full():
    exc = OSError("full")
    exc.winerror = 112
    assert handover._disk_full(exc)
    assert not handover._disk_full(OSError(errno.EACCES, "no")) and not handover._disk_full(ValueError())


def test_no_items(qapp, world):
    result = run(qapp, [], world[1])
    assert result == SeveralResult() and result.ok and result.text == "Nothing to save"


# -- cancel, progress, the threads ------------------------------------------------------------
def test_cancel_stops_between_items_and_done_runs_once_on_the_ui_thread(qapp, world):
    refs, dest = world
    a = picture(refs / "a.png")
    asked, threads, box = [], [], []

    def cancel() -> bool:
        asked.append(threading.current_thread())
        return len(asked) > 2

    handover.save_several([SaveItem(a)] * 5, str(dest), cancelled=cancel,
                          done=lambda r: (threads.append(threading.current_thread()), box.append(r)))
    pump(qapp, lambda: bool(box), what="done")
    settle(qapp, 0.05)
    assert len(box) == 1 and threads == [threading.main_thread()]
    result = box[0]
    assert result.cancelled and result.not_tried == 3 and len(os.listdir(dest)) == 2
    assert result.ok and result.text == "2 saved, stopped"
    assert threading.main_thread() not in asked
    nothing = run(qapp, [SaveItem(a)], dest, cancelled=lambda: True)
    assert nothing.text == "Nothing saved, stopped" and nothing.ok and len(os.listdir(dest)) == 2


@pytest.mark.parametrize("step, expected", [(0.0, [1, 6]), (1.0, [1, 2, 3, 4, 5, 6])])
def test_progress_is_limited_and_ends_with_the_last(qapp, world, monkeypatch, step, expected):
    refs, dest = world
    a = picture(refs / "a.png")
    clock = [100.0]

    def monotonic() -> float:
        clock[0] += step
        return clock[0]

    monkeypatch.setattr(handover, "time", SimpleNamespace(monotonic=monotonic, time_ns=handover.time.time_ns))
    seen, box = [], []
    handover.save_several(
        [SaveItem(a)] * 6, str(dest), done=box.append,
        progress=lambda n, total: seen.append((n, total, threading.current_thread(), bool(box))),
    )
    pump(qapp, lambda: bool(box), what="done")
    assert seen == [(n, 6, threading.main_thread(), False) for n in expected]


def test_an_unexpected_error_still_ends_with_one_done(qapp, world):
    refs, dest = world
    a = picture(refs / "a.png")

    def broken() -> bool:
        raise RuntimeError("odd")

    result = run(qapp, [SaveItem(a)] * 3, dest, cancelled=broken)
    assert result.failed == ((0, "Could not save the copies"),) and result.not_tried == 2


def test_wait_for_jobs_finishes_the_file_and_drops_the_rest(qapp, world, monkeypatch):
    refs, dest = world
    a = picture(refs / "a.png")
    started, release = threading.Event(), threading.Event()
    real = shutil.copyfileobj

    def slow(*args):
        started.set()
        release.wait(10)
        return real(*args)

    monkeypatch.setattr(handover.shutil, "copyfileobj", slow)
    box, asked = [], []
    handover.save_several([SaveItem(a)] * 300, str(dest), done=box.append,
                          cancelled=lambda: bool(asked.append(1)))
    assert started.wait(10)
    assert handover.wait_for_jobs(0.05) is False  # still writing the first
    release.set()
    assert handover.wait_for_jobs(10) is True
    assert os.listdir(dest) == ["a.png"] and (dest / "a.png").read_bytes() == open(a, "rb").read()
    pump(qapp, lambda: bool(box), what="done")
    result = box[0]
    assert not result.cancelled and result.not_tried == 299 and len(asked) == 1
    assert not result.ok and result.text == "1 saved, stopped"
    assert not handover._several_stops
    # a later call is not affected
    assert run(qapp, [SaveItem(a)] * 2, dest).text == "2 saved"


# -- the texts --------------------------------------------------------------------------------
def test_the_texts():
    saved = tuple((i, f"p{i}") for i in range(8))
    assert SeveralResult(saved).text == "8 saved"
    assert SeveralResult(saved, ((8, "No."),)).text == "8 saved, 1 failed: No."
    failed = ((8, "First."), (9, "Second."), (10, "Third."))
    assert SeveralResult(saved, failed).text == "8 saved, 3 failed: First."
    assert SeveralResult(saved[:5], cancelled=True, not_tried=3).text == "5 saved, stopped"
    assert SeveralResult(saved[:5], failed[:1], True, 3).text == "5 saved, 1 failed, stopped: First."
    assert SeveralResult(failed=failed).text == "Nothing saved, 3 failed: First."
    assert SeveralResult(failed=failed[:1]).text == "Nothing saved: First."


# -- safe_stem --------------------------------------------------------------------------------
def units(text: str) -> int:
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


@pytest.mark.parametrize("stem, expected", [
    ("match 01", "match 01"),
    ('a<b>c:d"e/f\\g|h?i*j', "a_b_c_d_e_f_g_h_i_j"),
    ("a\x00b\tc\nd\x1fe\x7ff\x85", "a_b_c_d_e_f_"),
    ("name. . ", "name"),
    ("  lead", "  lead"),
    ("", "copy"),
    (" .. ", "copy"),
    ("CON", "_CON"),
    ("nul", "_nul"),
    ("Com1", "_Com1"),
    ("LPT9.old", "_LPT9.old"),
    ("aux .x", "_aux .x"),
    ("COM\u00b9", "_COM\u00b9"),
    ("CONSOLE", "CONSOLE"),
    ("com10", "com10"),
])
def test_safe_stem_makes_a_name_windows_allows(tmp_path, stem, expected):
    assert safe_stem(stem, tmp_path, ".png") == expected


def test_safe_stem_keeps_the_name_within_255_units():
    # "/" is one unit: the path limit cannot be met with a long name, so test the name limit alone
    folder = os.path.abspath("/" + "d" * 300)
    name = safe_stem("x" * 400, folder, ".png")
    assert units(f"{name}-999.png") == 255


def test_safe_stem_keeps_the_path_within_259_units(tmp_path):
    name = safe_stem("x" * 400, tmp_path, ".jpg")
    assert units(os.path.join(os.path.abspath(tmp_path), f"{name}-999.jpg")) == 259


def test_safe_stem_never_cuts_a_surrogate_pair(tmp_path):
    folder = os.path.abspath("/" + "d" * 300)
    for stem in ("\U0001f600" * 200, "a" + "\U0001f600" * 200, "\ud83d\ude00" * 200):
        name = safe_stem(stem, folder, ".png")
        assert 254 <= units(f"{name}-999.png") <= 255
        name.encode("utf-8")  # no half pair is left


def test_safe_stem_strips_again_after_shortening():
    folder = os.path.abspath("/" + "d" * 300)
    room = 255 - len("-999.png")
    assert safe_stem("x" * (room - 2) + " .yz", folder, ".png") == "x" * (room - 2)


def test_a_long_or_reserved_stem_is_saved(qapp, world):
    refs, dest = world
    a = picture(refs / "a.png")
    result = run(qapp, [SaveItem(a, stem="y" * 400), SaveItem(a, stem="y" * 400), SaveItem(a, stem="CON")],
                 dest)
    first, second, third = names(result)
    assert second == first[:-4] + "-2.png" and third == "_CON.png" and result.ok
