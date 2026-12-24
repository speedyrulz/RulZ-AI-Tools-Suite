"""Next and previous video: the videos of the open file's folder, or the files that were dropped together, in the
order Explorer shows them.

A folder is read again at every step, because files come and go. Left out of it are this app's own files: exports
it was not asked to open and copies that are still being written. A fixed copy of joined recordings (joins.py)
stands in the place of its original. Files that were dropped are taken as they are.

No widgets here.
"""
from __future__ import annotations

import os
import re
from bisect import bisect_left
from collections.abc import Collection, Iterable
from typing import NamedTuple

# The videos the Open dialog shows, and the ones a folder's list is made of.
VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".m4v", ".3gp", ".avi", ".ts", ".m2ts", ".mts", ".webm", ".flv", ".wmv",
              ".mpg", ".mpeg", ".vob")
DIALOG_FILTER = f"Video files ({' '.join('*' + e for e in VIDEO_EXTS)});;All files (*.*)"
MPEG_EXTS = frozenset((".ts", ".m2ts", ".mts", ".mpg", ".mpeg", ".vob"))   # what a fixed copy is made from

# Names (without extension) as export.default_output_path and unique_path, app.partial_name and joins.copy_stem
# give them.
_EXPORT = re.compile(r"(.+)_clip_(?:full|\d+_\d\d-\d+_\d\d)(?:_repair)?(?:_crop)?(?:_\d+)?", re.DOTALL)
_PARTIAL = re.compile(r".*\.partial(?:_\d+)?", re.DOTALL)
_COPY = re.compile(r"(.+) \(fixed\)(?:_\d+)?", re.DOTALL)


def path_key(path: str) -> str:
    """One key per file, whatever the letter case or the way its path was typed."""
    return os.path.normcase(os.path.abspath(path))


def natural_key(name: str) -> tuple:
    """Sorts names as Explorer does, near enough: numbers by their value ("clip2" before "clip10"), letters
    whatever their case, signs before digits before letters. Two different names never compare equal."""
    parts = []
    for number, sign in re.findall(r"([0-9]+)|(.)", name.lower(), re.DOTALL):
        parts.append((1, int(number)) if number else (2 if sign.isalnum() else 0, ord(sign)))
    return tuple(parts), name.lower(), name


def _file_order(path: str) -> tuple:
    """Files of several folders: folder by folder."""
    folder, name = os.path.split(os.path.abspath(path))
    return natural_key(folder), natural_key(name)


def _stem(name: str) -> str:
    return os.path.normcase(os.path.splitext(name)[0])


def _ext(name: str) -> str:
    return os.path.splitext(name)[1].lower()


def is_partial(name: str) -> bool:
    """A file this app is still writing (or left behind when it was killed)."""
    # (splitext sees no extension in a bare ".partial")
    return _PARTIAL.fullmatch(os.path.splitext(name)[0]) is not None


def is_export(name: str, stems: Collection[str]) -> bool:
    """A clip this app exported: it has the exact name one gets, and the video it was cut from is there too
    (`stems`: the names of the folder's videos, see _stem)."""
    m = _EXPORT.fullmatch(os.path.splitext(name)[0])
    return m is not None and os.path.normcase(m[1]) in stems


class Place(NamedTuple):
    """One stop of the list."""
    path: str                # the file a step opens
    order: tuple             # where it stands
    keys: frozenset[str]     # path_key of every file that stands here (an original and its fixed copies)


def _read_folder(folder: str) -> list[os.DirEntry] | None:
    """The files of a folder, None when it can't be read."""
    def is_file(e: os.DirEntry) -> bool:
        try:
            return e.is_file()
        except OSError:
            return False
    try:
        with os.scandir(folder) as entries:
            return [e for e in entries if is_file(e)]
    except OSError:
        return None


def _stems(entries: Iterable[os.DirEntry]) -> set[str]:
    return {_stem(e.name) for e in entries if _ext(e.name) in VIDEO_EXTS and not is_partial(e.name)}


class Playlist:
    """The videos to step through: those in the folder of `first`, or `files` just as they are."""

    def __init__(self, first: str, files: list[str] | None = None):
        self.first = first               # the file that was opened
        self.dropped = files is not None
        self._files = files
        self._folder, name = os.path.split(os.path.abspath(first))
        self._copies: dict[str, str] = {}   # path_key of a file -> the fixed copy that was made of it or opened
        # Someone who opens an export wants to see the others too. (Settled now: its video can go meanwhile.)
        self._exports = not self.dropped and is_export(name, _stems(_read_folder(self._folder) or ()))

    @classmethod
    def of_dropped(cls, paths: Iterable[str], exts: Collection[str]) -> Playlist | None:
        """The files that were dropped together, a folder standing for the videos in it. Files without one of
        the extensions `exts` only count when nothing else is there. None when there is nothing to open."""
        inside, loose = [], []
        for p in paths:
            if os.path.isdir(p):
                inside += [e.path for e in _read_folder(p) or () if _ext(e.name) in exts]
            else:
                loose.append(p)
        files = inside + [p for p in loose if _ext(p) in exts] or loose
        files = sorted({path_key(p): p for p in reversed(files)}.values(), key=_file_order)
        return cls(files[0], files) if files else None

    def use_copy(self, original: str, copy: str):
        """The fixed copy takes the place of its original (in a folder's list only a copy that was saved
        elsewhere needs this, see _folder_places)."""
        self._copies[path_key(original)] = copy

    def _copy_of(self, key: str) -> str | None:
        copy = self._copies.get(key)
        return copy if copy is not None and os.path.isfile(copy) else None

    # ------------------------------------------------------------------
    def places(self, current: str) -> list[Place]:
        """The list as it is now. `current`, the video that is open (or was, last), holds its place and is in
        the list whatever its name, as long as it exists."""
        return self._dropped_places(current) if self.dropped else self._folder_places(current)

    def _dropped_places(self, current: str) -> list[Place]:
        here = path_key(current)
        copies = {k: c for k in map(path_key, self._files) if (c := self._copy_of(k)) is not None}
        stand_in = {path_key(c) for c in copies.values()}
        out = []
        for p in self._files:
            k = path_key(p)
            if k in stand_in:
                continue        # (dropped together with its original, whose place it took)
            copy = copies.get(k)
            keys = {k} if copy is None else {k, path_key(copy)}
            out.append(Place(current if here in keys else copy or p, _file_order(p), frozenset(keys)))
        return out

    def _folder_places(self, current: str) -> list[Place]:
        here = path_key(current)
        entries = _read_folder(self._folder)
        if entries is None:
            return [Place(current, natural_key(os.path.basename(current)), frozenset((here,)))]
        files = {path_key(e.path): e for e in entries}
        opened = {here, path_key(self.first)}
        # (with the open file: it can be of a kind the Open dialog doesn't show)
        stems = _stems(entries) | {_stem(files[k].name) for k in opened if k in files}
        videos = {k: e for k, e in files.items()
                  if k in opened or _ext(e.name) in VIDEO_EXTS and not is_partial(e.name)}
        listed = {k: e for k, e in videos.items() if k in opened or self._exports or not is_export(e.name, stems)}
        groups = self._with_copies(videos, listed)
        hidden = {c for copies in groups.values() for c in copies}
        out = []
        for k, e in listed.items():
            if k in hidden:
                continue
            path, keys = e.path, {k}
            if groups.get(k):
                path = files[groups[k][0]].path
                keys.update(groups[k])
            else:
                copy = self._copy_of(k)
                if copy is not None and path_key(copy) not in files:   # (saved in another folder)
                    path = copy
                    keys.add(path_key(copy))
            out.append(Place(current if here in keys else path, natural_key(e.name), frozenset(keys)))
        return sorted(out, key=lambda p: p.order)

    @staticmethod
    def _with_copies(videos: dict[str, os.DirEntry], listed: dict[str, os.DirEntry]) -> dict[str, list[str]]:
        """Key of an original -> the keys of its fixed copies, the newest first. By their names alone, so not
        where it is unclear which file a copy was made from (holiday.ts and holiday.mpg share it), nor when
        the original is newer (another recording got its name)."""
        originals: dict[str, list[str]] = {}
        copies: dict[str, list[str]] = {}
        for k, e in videos.items():
            if _ext(e.name) in MPEG_EXTS:
                originals.setdefault(_stem(e.name), []).append(k)
        for k, e in listed.items():
            m = _COPY.fullmatch(os.path.splitext(e.name)[0]) if _ext(e.name) == ".mkv" else None
            if m is not None:
                copies.setdefault(os.path.normcase(m[1]), []).append(k)
        out = {}
        for stem, found in copies.items():
            of = originals.get(stem, ())
            if len(of) != 1 or of[0] not in listed:
                continue
            try:
                age = {k: listed[k].stat().st_mtime_ns for k in (*found, of[0])}
            except OSError:
                continue        # (one was deleted this moment)
            found.sort(key=lambda k: (age[k], natural_key(listed[k].name)), reverse=True)
            if age[found[0]] >= age[of[0]]:
                out[of[0]] = found
        return out

    # ------------------------------------------------------------------
    @staticmethod
    def index(places: list[Place], at: Place) -> int | None:
        """Where `at` stands in the list now, None when its files are gone."""
        key = path_key(at.path)
        for i, p in enumerate(places):
            if key in p.keys:
                return i
        return next((i for i, p in enumerate(places) if p.order == at.order), None)

    def locate(self, places: list[Place], path: str) -> Place:
        """The place of a file, made up when it is not in the list (it was deleted since)."""
        order = _file_order(path) if self.dropped else natural_key(os.path.basename(path))
        at = Place(path, order, frozenset((path_key(path),)))
        i = self.index(places, at)
        return at if i is None else places[i]

    def step(self, places: list[Place], at: Place, direction: int) -> Place | None:
        """The next (1) or previous (-1) place, None at the end. When the file at `at` was deleted or renamed
        it goes on from where that was."""
        i = self.index(places, at)
        if i is None:
            i = bisect_left([p.order for p in places], at.order)   # (the first one after it)
            i = i if direction > 0 else i - 1
        else:
            i += direction
        return places[i] if 0 <= i < len(places) else None
