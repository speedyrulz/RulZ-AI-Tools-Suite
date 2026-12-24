"""Fill with clips: where the clips go (checked against a frame-by-frame version) and the dialog.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import random

import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel  # noqa: E402

from simplecut.fill import FillDialog, tile  # noqa: E402


# ------------------------------------------------------------------ tile
def brute(ranges, length, gap, limit):
    """Try every frame of every range as a start, in order."""
    starts = []
    for first, end in ranges:
        taken = []
        for at in range(first, end):
            inside = all(first <= f < end for f in range(at, at + length))
            clear = not taken or at >= taken[-1] + length + gap
            if inside and clear and (not limit or len(taken) < limit):
                taken.append(at)
        starts += taken
    return starts


def most(first, end, length, gap):
    """The largest number of clips the range can hold, over every possible placing."""
    best = [0] * (end - first + length + gap + 2)
    for i in range(end - first - 1, -1, -1):
        best[i] = best[i + 1]
        if i + length <= end - first:
            best[i] = max(best[i], 1 + best[i + length + gap])
    return best[0]


def random_ranges(rng):
    """Disjoint ranges in order, some touching (as scenes do), some empty."""
    ranges, at = [], rng.randrange(5)
    for _ in range(rng.randrange(6)):
        end = at + rng.randrange(40)
        ranges.append((at, end))
        at = end + rng.choice([0, 0, 1, rng.randrange(10)])
    return ranges


def test_tile_properties():
    rng = random.Random(1)
    for _ in range(3000):
        ranges = random_ranges(rng)
        length, gap, limit = rng.randrange(1, 12), rng.choice([0, 0, rng.randrange(8)]), rng.choice([0, 0, 1, 2, 5])
        starts = tile(ranges, length, gap, limit)
        case = (ranges, length, gap, limit, starts)
        assert starts == brute(ranges, length, gap, limit), case
        assert starts == sorted(starts), case
        assert all(b >= a + length for a, b in zip(starts, starts[1:])), case   # no overlap
        inside = 0
        for first, end in ranges:
            mine = [s for s in starts if first <= s < end]
            inside += len(mine)
            assert all(s + length <= end for s in mine), case
            assert not limit or len(mine) <= limit, case
            assert all(b - a == length + gap for a, b in zip(mine, mine[1:])), case
            best = most(first, end, length, gap)
            assert len(mine) == (min(best, limit) if limit else best), case
        assert inside == len(starts), case


def test_tile_examples():
    assert tile([(0, 10)], 5) == [0, 5]
    assert tile([(0, 9)], 5) == [0]
    assert tile([(0, 4), (4, 4)], 5) == []
    assert tile([(10, 30)], 5, gap=2) == [10, 17, 24]
    assert tile([(0, 100), (100, 200)], 30, limit=2) == [0, 30, 100, 130]
    assert tile([], 5) == []


def test_tile_overlapping_or_unsorted_ranges_give_no_overlapping_clips():
    assert tile([(20, 30), (0, 10)], 5) == [0, 5, 20, 25]
    assert tile([(0, 12), (7, 20)], 5) == [0, 5, 10, 15]


@pytest.mark.parametrize("length, gap, limit", [(0, 0, 0), (-1, 0, 0), (5, -1, 0), (5, 0, -1)])
def test_tile_refuses_bad_numbers(length, gap, limit):
    with pytest.raises(ValueError):
        tile([(0, 100)], length, gap, limit)


# ------------------------------------------------------------------ dialog
SOURCES = [("scenes", "Every scene", False, "find scene cuts first (X)"),
           ("marks", "Between In and Out", True, ""),
           ("video", "The whole video", True, "")]
RANGES = {"scenes": [(0, 100), (100, 103), (103, 200)], "marks": [(0, 50)], "video": [(0, 200)]}


def make_dialog(sources=SOURCES, length=20):
    asked = []

    def count(key, gap, limit):
        asked.append((key, gap, limit))
        short = sum(end - first < length for first, end in RANGES[key])
        return len(tile(RANGES[key], length, gap, limit)), short

    return FillDialog(sources, count, "20 frames at 16 fps"), asked


def texts(dlg):
    return [lab.text() for lab in dlg.findChildren(QLabel)]


def test_dialog_starts_on_the_first_source_that_can_be_used():
    dlg, asked = make_dialog()
    assert dlg.choice() == ("marks", 0, 0)
    assert asked == [("marks", 0, 0)]
    assert not dlg.radios["scenes"].isEnabled() and dlg.radios["video"].isEnabled()
    assert any("find scene cuts first (X)" in t for t in texts(dlg))
    assert any("20 frames at 16 fps" in t for t in texts(dlg))
    assert dlg.summary.text() == "Adds 2 clips"
    assert dlg.ok_btn.text() == "Add 2 clips" and dlg.ok_btn.isEnabled()
    assert dlg.summary.objectName() == "note"
    assert dlg.limit.text() == "no limit"
    assert (dlg.gap.minimum(), dlg.gap.maximum()) == (0, 100000)


def test_dialog_counts_again_on_every_change():
    dlg, asked = make_dialog()
    del asked[:]
    dlg.radios["video"].setChecked(True)
    assert asked == [("video", 0, 0)]   # once, not once per radio
    assert dlg.ok_btn.text() == "Add 10 clips"
    dlg.gap.setValue(10)
    assert dlg.summary.text() == "Adds 7 clips"
    dlg.limit.setValue(1)
    assert dlg.summary.text() == "Adds 1 clip" and dlg.ok_btn.text() == "Add 1 clip"
    assert dlg.choice() == ("video", 10, 1)
    assert asked[-1] == ("video", 10, 1)


def test_dialog_says_how_many_scenes_are_too_short():
    dlg, _ = make_dialog([("scenes", "Every scene", True, "")])
    assert dlg.summary.text() == "Adds 9 clips (1 scene is too short)"
    dlg, _ = make_dialog([("scenes", "Every scene", True, "")], length=98)
    assert dlg.summary.text() == "Adds 1 clip (2 scenes are too short)"


def test_dialog_with_nothing_to_add_cannot_be_accepted():
    dlg, _ = make_dialog(length=500)
    assert dlg.summary.text() == "Adds 0 clips (1 range is too short)"
    assert dlg.ok_btn.text() == "Add 0 clips" and not dlg.ok_btn.isEnabled()
    dlg.ok_btn.click()
    assert dlg.result() != QDialog.Accepted


def test_dialog_with_no_usable_source():
    dlg, asked = make_dialog([("scenes", "Every scene", False, "find scene cuts first (X)")])
    assert dlg.choice() == ("", 0, 0) and asked == []
    assert not dlg.ok_btn.isEnabled()


def test_dialog_ok_and_cancel():
    dlg, _ = make_dialog()
    dlg.ok_btn.click()
    assert dlg.result() == QDialog.Accepted
    dlg, _ = make_dialog()
    dlg.findChild(QDialogButtonBox).button(QDialogButtonBox.Cancel).click()
    assert dlg.result() == QDialog.Rejected
