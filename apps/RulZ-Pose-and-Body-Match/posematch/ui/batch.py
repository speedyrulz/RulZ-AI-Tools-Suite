"""Which files to save from a batch, and under which names (docs/library.md section 15). The
matching itself is in ``posematch.batch``; saving is ``handover.save_several``."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from posematch.batch import BatchRow

from .handover import SaveItem, safe_stem

_REFERENCE_KEPT = 20  # of the reference's name, when the input's name is so long that it is cut too


def _units(text: str) -> int:
    """The length of a file name as Windows counts it (UTF-16 units)."""
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def _cut(text: str, room: int) -> str:
    """The start of `text`, at most `room` units long, never half a character."""
    text = text[:max(room, 0)]
    while text and _units(text) > room:
        text = text[:-1]
    return text


def _stem(input_name: str, rank: int, reference_name: str, room: int) -> str:
    """``<input>__<rank>__<reference>`` in at most `room` units: the reference's name is cut first,
    and the input's only when even that leaves no room for it, so the rank always stays."""
    middle = f"__{rank}__"
    left = room - _units(middle)
    if _units(input_name) + min(_units(reference_name), 1) > left:
        kept = min(_units(reference_name), _REFERENCE_KEPT, left // 2)
        input_name = _cut(input_name, max(left - kept, 1))
    return input_name + middle + _cut(reference_name, left - _units(input_name))


def pick_items(
    rows: Sequence[BatchRow], picks: Iterable[tuple[int, int]], dest_dir: str | Path, *, flip: bool = False,
) -> list[SaveItem]:
    """The items for ``save_several`` of the picked matches.

    picks     (row index, rank) pairs: ``BatchRow.index``, and 1 for the row's best match. A rank
              stays a match's number in its row, whatever else is picked. A pair that names no match
              is left out, and each is taken once.
    dest_dir  the folder they will be saved in: it limits how long the names may be.
    flip      hand over a flipped copy of the matches that are mirrored.

    The order is that of `rows`, then of the rank. Two inputs of the same name give the same stems;
    ``save_several`` numbers the second."""
    wanted: dict[int, set[int]] = {}
    for index, rank in picks:
        wanted.setdefault(index, set()).add(rank)
    rooms: dict[str, int] = {}  # by suffix: handover's own limit for this folder
    items = []
    for row in rows:
        for rank in sorted(wanted.get(row.index, ())):
            if not 1 <= rank <= len(row.entries):
                continue
            entry = row.entries[rank - 1]
            reference = Path(entry.path)
            flipped = flip and entry.mirrored
            # the longer of the two suffixes a saved file can get, so a flipped copy's name fits too
            suffix = max(reference.suffix, ".jpg", key=len)
            if suffix not in rooms:
                rooms[suffix] = _units(safe_stem("x" * 300, dest_dir, suffix))
            stem = _stem(Path(row.path).stem, rank, reference.stem, rooms[suffix])
            items.append(SaveItem(entry.path, flipped, stem))
    return items
