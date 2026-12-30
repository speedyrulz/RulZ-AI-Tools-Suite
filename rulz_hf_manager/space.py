"""How much disk space a download still needs, so that one that will not fit is found out before it starts.

The functions only do the sums (and look at what is already on disk, so call them off the event loop)."""

from __future__ import annotations

import os
import stat
from collections.abc import Iterable
from pathlib import Path
from typing import Any, NamedTuple

from .hub import Entry, download_groups, human_size, local_target, long_path, plural
from .platform_utils import Room

__all__ = ['MARGIN', 'Need', 'Room', 'browser_need', 'bucket_need', 'describe', 'planned_need', 'repo_need', 'short',
           'still_needed', 'temp_need']

MARGIN = 512 * 1024 * 1024  # spare room a download must leave: other programs write to the drive too


class Need(NamedTuple):
    bytes: int = 0  # new disk the download takes
    present: int = 0  # already on disk, so not counted
    unknown: int = 0  # files whose size is not known: not in ``bytes``, and said so


def _size_on_disk(path: Path) -> int | None:
    try:
        st = os.stat(long_path(path))
    except OSError:
        return None
    return st.st_size if stat.S_ISREG(st.st_mode) else None


def _split(files: Iterable[Entry], local_dir: Path) -> tuple[int, list[int], int]:
    """(bytes of the files missing or of another size, sizes of the ones already there, files of unknown size)."""
    new, there, unknown = 0, [], 0
    for f in files:
        if f.size is None:
            unknown += 1
        elif _size_on_disk(local_target(local_dir, f.path)) == f.size:
            there.append(f.size)
        else:
            new += f.size
    return new, there, unknown


def repo_need(files: Iterable[Entry], local_dir: Path) -> Need:
    """A repo download into ``local_dir``: a file of the same size counts as already there."""
    new, there, unknown = _split(files, local_dir)
    return Need(new, sum(there), unknown)


def bucket_need(files: Iterable[Entry], local_dir: Path) -> Need:
    """A bucket download fetches everything again. A group of files is written beside the old copies before it takes
    their place (see ``BucketFS.download``), so room for the group with the most same-size bytes is counted as well.
    A linked file is written on the drive it points to, but counted here: links are rare, and a full drive only makes
    the download fail."""
    new = kept = unknown = spare = 0
    for group in download_groups(list(files)):
        more, there, unsized = _split(group, local_dir)
        new, kept, unknown, spare = new + more, kept + sum(there), unknown + unsized, max(spare, sum(there))
    return Need(new + spare, kept - spare, unknown)


def temp_need(files: Iterable[Entry], copies: int = 1) -> Need:
    """A download into a new temporary folder: nothing is there yet."""
    sizes = [f.size for f in files]
    return Need(sum(s or 0 for s in sizes) * copies, 0, sizes.count(None))


def browser_need(files: Iterable[Entry], single_file: bool) -> Need:
    """A download for the browser. Several files or a folder are on disk twice for a while: the files and their zip."""
    return temp_need(files, 1 if single_file else 2)


def planned_need(operations: Iterable[Any]) -> Need:
    """A bucket sync down, from its plan: only what it downloads."""
    sizes = [op.size for op in operations if op.action == 'download']
    return Need(sum(s or 0 for s in sizes), 0, sizes.count(None))


def still_needed(jobs: Iterable[Any], volume: str) -> int:
    """What the downloads still running or waiting on the same drive have yet to write. Not from their progress: that
    counts files, and a model's small files come first. A bucket download reports each finished group (up to 1 GB, or
    one bigger file), so the one being written counts in full: better a question too many than a full drive."""
    return sum(max(0, j.need_bytes - j.written_bytes) for j in jobs if j.active and j.volume == volume)


def short(need: Need, free: int, others: int = 0) -> bool:
    """Whether to warn. A download that needs nothing new is never stopped."""
    return need.bytes > 0 and need.bytes + others + MARGIN > free


def describe(need: Need, folder: Path, free: int, others: int = 0) -> str:
    lines = [f'This needs {human_size(need.bytes)} on {folder}', f'{human_size(free)} is free there.']
    if need.present:
        lines.append(f'{human_size(need.present)} is already there and not counted.')
    if need.unknown:
        lines.append(f'{plural(need.unknown, "file")} of unknown size {"is" if need.unknown == 1 else "are"} not counted.')
    if others:
        lines.append(f'Other running downloads still need {human_size(others)}.')
    lines.append(f'The app keeps {human_size(MARGIN)} spare.')
    return '\n'.join(lines)
