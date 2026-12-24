"""The files picked from a batch and their names (posematch.ui.batch.pick_items)."""

from __future__ import annotations

from pathlib import Path

from posematch.batch import BatchRow
from posematch.library.rank import RankedEntry
from posematch.ui.batch import pick_items
from posematch.ui.handover import safe_stem, save_several
from qtutil import pump


def entry(path, mirrored=False) -> RankedEntry:
    return RankedEntry(str(path), str(path), 90.0, 90.0, None, None, mirrored, 10, False, None, None, 1, None)


def row(index, input_path, *references) -> BatchRow:
    return BatchRow(index, str(input_path), "ok", entries=tuple(references))


def units(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def test_the_rank_is_the_number_in_the_row_whatever_else_is_picked(tmp_path):
    rows = [
        row(0, "/in/first.jpg", entry("/r/a.jpg"), entry("/r/b.png", True), entry("/r/c.jpg")),
        row(3, "/in/other.v2.png", entry("/r/d.webp")),
    ]
    picks = [(3, 1), (0, 3), (0, 2), (0, 2), (0, 4), (0, 0), (9, 1)]  # any order, one twice, some nothing
    items = pick_items(rows, picks, tmp_path)
    assert [(i.path, i.stem, i.flipped) for i in items] == [
        ("/r/b.png", "first__2__b", False), ("/r/c.jpg", "first__3__c", False),
        ("/r/d.webp", "other.v2__1__d", False),
    ]
    flipped = pick_items(rows, picks, tmp_path, flip=True)
    assert [i.flipped for i in flipped] == [True, False, False]  # only the mirrored match
    assert [i.stem for i in flipped] == [i.stem for i in items]
    assert pick_items(rows, [], tmp_path) == []


def test_two_inputs_of_the_same_name_are_both_saved(qapp, tmp_path):
    reference = tmp_path / "refs" / "pose.jpg"
    reference.parent.mkdir()
    reference.write_bytes(b"the reference")
    out = tmp_path / "out"
    out.mkdir()
    rows = [row(0, "/a/shot.png", entry(reference)), row(1, "/b/shot.png", entry(reference))]
    items = pick_items(rows, [(0, 1), (1, 1)], out)
    assert [i.stem for i in items] == ["shot__1__pose"] * 2
    done = []
    save_several(items, str(out), done=done.append)
    pump(qapp, lambda: done, what="the saving")
    assert done[0].ok
    assert sorted(p.name for p in out.iterdir()) == ["shot__1__pose-2.jpg", "shot__1__pose.jpg"]
    assert reference.read_bytes() == b"the reference"


def saved_name(item, folder, suffix=".jpg") -> str:
    return safe_stem(item.stem, folder, suffix)


def test_a_long_name_is_cut_in_the_reference_part(tmp_path):
    name = "input_" + "i" * 100
    rows = [row(0, f"/in/{name}.png", *(entry(f"/r/{'r' * 250}.jpeg") for _ in range(12)))]
    item = pick_items(rows, [(0, 12)], tmp_path)[0]
    assert item.stem.startswith(f"{name}__12__rrr")
    assert saved_name(item, tmp_path, ".jpeg") == item.stem  # saving cuts nothing more off
    assert units(str(tmp_path / f"{item.stem}-999.jpeg")) <= 259


def test_a_long_input_name_still_keeps_its_start_and_the_rank(tmp_path):
    rows = [row(0, f"/in/{'x' * 300}.png", entry("/r/reference_" + "r" * 50 + ".jpg"))]
    item = pick_items(rows, [(0, 1)], tmp_path)[0]
    start, rank, reference = item.stem.split("__")
    assert rank == "1" and set(start) == {"x"} and len(start) > 20 and reference.startswith("reference_")
    assert saved_name(item, tmp_path) == item.stem


def test_a_deep_folder_and_characters_outside_the_basic_plane(tmp_path):
    folder = Path(str(tmp_path) + "/" + "d" * (200 - len(str(tmp_path))))
    rows = [row(0, "/in/" + "\U0001F600" * 60 + ".png", entry("/r/" + "\U0001F601" * 60 + ".png", True))]
    item = pick_items(rows, [(0, 1)], folder, flip=True)[0]
    assert "__1__" in item.stem and item.flipped
    assert saved_name(item, folder, ".png") == item.stem
    assert units(f"{folder}/{item.stem}-999.png") <= 259
