"""Writes matched images (original bytes) and matches.json into one folder per run."""

from __future__ import annotations

import io
import json
import logging
import os
import re
import threading
import time
import zipfile
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import islice
from pathlib import Path
from typing import Any, Iterable, Iterator

from image_detection.rubrics import TAG_ID_RE

from .fetcher import FetchedImage
from .neardup import Fingerprint, near
from .urls import file_stem, site_key, slug

log = logging.getLogger("crawler_app.storage")

SEND_BYTES = 1024 * 1024  # zip downloads are sent in pieces of at least this much
WRITE_BYTES = 64 * 1024  # matches.json is written in pieces of this size, never held whole
REPLACE_TRIES = 10  # matches.json replace attempts, 50 ms apart
# A run folder's name, as the history routes and re-checks take it: any plain folder name (also one the user renamed,
# "red hair (best)"), never a path. A leading space and a trailing dot or space (Windows drops those, so the name would
# mean another folder), and with them "." and "..", are refused.
RUN_FOLDER_RE = re.compile(r'^(?! )[^\\/:*?"<>|\x00-\x1f\x7f-\x9f]{1,200}(?<![. ])$')


def contained(path: Path | str, root: Path | str) -> Path | None:
    """The real path of `path` (symlinks resolved) if it lies strictly inside the real path of `root`, else None.
    Nothing a run's json files say is trusted to point outside the folder it belongs to."""
    try:
        real_root = os.path.realpath(root)
        real = os.path.realpath(path)
        if os.path.commonpath([real_root, real]) != real_root or real == real_root:
            return None
    except (OSError, ValueError):  # another drive, an unusable path
        return None
    return Path(real)


def json_bytes(doc: Any, **kwargs: Any) -> bytes:
    """`doc` as UTF-8 JSON that cannot fail on a lone surrogate. A Windows file name can end in half an
    emoji, and such text has no UTF-8 form: it is written as the JSON escape (\\ud83d), which is valid
    JSON and reads back as the same text. Everything else stays readable UTF-8."""
    return json.dumps(doc, ensure_ascii=False, **kwargs).encode("utf-8", "backslashreplace")


def manifest_pieces(doc: dict[str, Any]) -> Iterator[bytes]:
    """json_bytes(doc, indent=2), one match at a time: the whole text of a big run would be held twice (as str and
    as bytes). "matches" must be the last key, as _doc() makes it; anything else is made in one go."""
    entries = doc.get("matches")
    if not (isinstance(entries, list) and entries and next(reversed(doc)) == "matches"):
        yield json_bytes(doc, indent=2)
        return
    yield json_bytes({**doc, "matches": []}, indent=2)[:-3]  # up to and including the "["
    before = b"\n    "
    for e in entries:
        yield before + json_bytes(e, indent=2).replace(b"\n", b"\n    ")  # JSON text has no other line breaks
        before = b",\n    "
    yield b"\n  ]\n}"


def replace_retrying(tmp: Path, target: Path) -> None:
    """os.replace, tried again for a moment while a reader holds the target (Windows). The last PermissionError is
    raised; `tmp` is the caller's to remove."""
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(tmp, target)
            return
        except PermissionError:
            if attempt == REPLACE_TRIES - 1:
                raise
            time.sleep(0.05)


def write_atomic(path: Path, data: bytes) -> None:
    """Puts `data` in place as `path`, whole or not at all: written to <name>.part beside it, which then replaces it
    (retried while a reader holds the old one). Nothing is left of the .part when anything fails. The caller sees to it
    that no two writes of the same file run at once: they would share the .part."""
    tmp = path.with_name(path.name + ".part")
    try:
        tmp.write_bytes(data)
        replace_retrying(tmp, path)
    except BaseException:
        _unlink_quietly(tmp)
        raise


def move_aside(path: Path) -> Path:
    """Renames a damaged file to <name>.bad-<time>, never over another one; its new path. OSError when it can't."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    aside = path.with_name(f"{path.name}.bad-{stamp}")
    n = 2
    while aside.exists():  # two bad files in one second
        aside = path.with_name(f"{path.name}.bad-{stamp}-{n}")
        n += 1
    os.replace(path, aside)
    return aside


def _plain_name(name: object) -> bool:
    return isinstance(name, str) and name not in ("", ".", "..") and Path(name).name == name and "\\" not in name and ":" not in name


def joined(chunks: Iterable[bytes], size: int = SEND_BYTES) -> Iterator[bytes]:
    """The same bytes, as bytes, in pieces of at least `size` (the first, the last and one just before a big chunk may
    be smaller: a download starts at once). The web server takes each piece in a worker thread and sends it by itself,
    which costs more than a small picture. A chunk of `size` or more (a whole file) is cut into pieces instead of being
    copied whole, and is let go before the next one is asked for, so two files are never held together."""
    chunks = iter(chunks)
    for c in islice(chunks, 1):
        with memoryview(c) as view:
            for i in range(0, len(view), size):
                yield bytes(view[i : i + size])
        c = view = None
    held: list[bytes] = []
    n = 0
    for c in chunks:
        if len(c) < size:
            held.append(c)
            n += len(c)
            if n >= size:
                yield b"".join(held)
                held, n = [], 0
        else:
            if held:
                yield b"".join(held)
                held, n = [], 0
            with memoryview(c) as view:
                cut = len(view) - len(view) % size
                for i in range(0, cut, size):
                    yield bytes(view[i : i + size])
                if cut < len(view):  # the rest goes with what follows
                    held, n = [bytes(view[cut:])], len(view) - cut
        c = view = None  # not kept while the next file is read
    if held:
        yield b"".join(held)


def _files_in(folder: Path) -> set[str]:
    """The names of the files in `folder`, from one listing (a look at each file of a big run takes much longer)."""
    try:
        with os.scandir(folder) as found:
            return {f.name for f in found if f.is_file()}
    except OSError:
        return set()


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


MATCHES_FORMAT = 2  # matches.json: 2 = several descriptions per run ("tags"), 1 (no "format") = one

# Windows device names: a zip subfolder named like one can't be unpacked on Windows.
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


def run_dir_tag(tag_ids: list[str]) -> str:
    """The tag part of a run folder's name: the first description's id, plus "-and-<N>" for N more."""
    if len(tag_ids) <= 1:
        return tag_ids[0] if tag_ids else "x"
    return f"{slug(tag_ids[0], 22)}-and-{len(tag_ids) - 1}"  # within slug's 30 for make_run_dir


def zip_folder_name(tag_id: str) -> str:
    """A description's subfolder in a zip: its id, with "tag-" before a Windows device name."""
    return f"tag-{tag_id}" if tag_id.lower() in _RESERVED else tag_id


def is_visible(entry: dict[str, Any]) -> bool:
    """False for a match hidden behind a larger copy of the same picture (near-duplicates)."""
    return not entry.get("replaced_by")


def run_tags(meta: dict[str, Any]) -> list[dict[str, Any]]:
    """A run's descriptions [{id, rubric, threshold, prompt}], also for format-1 runs (one, from "tag")."""
    tags = meta.get("tags")
    if isinstance(tags, list) and tags and all(isinstance(t, dict) and isinstance(t.get("id"), str) for t in tags):
        return tags
    tag = meta.get("tag")
    if isinstance(tag, dict) and isinstance(tag.get("id"), str):
        return [{"id": tag["id"], "rubric": tag.get("rubric", ""), "threshold": meta.get("threshold"), "prompt": ""}]
    return []


def entry_tags(entry: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    """An entry's per-description results; a format-1 entry is read as its run's one description, passed."""
    tags = entry.get("tags")
    if isinstance(tags, dict):
        return tags
    first = run_tags(meta)
    if not first:
        return {}
    return {first[0]["id"]: {"match": True, "confidence": entry.get("confidence"), "evidence": entry.get("evidence", ""),
                             "passed": True}}


def _area(entry: dict[str, Any]) -> int:
    w, h = entry.get("width"), entry.get("height")
    return w * h if isinstance(w, int) and isinstance(h, int) else 0


def _passed(entry: dict[str, Any]) -> set[str]:
    tags = entry.get("tags")
    if not isinstance(tags, dict):
        return {""}  # a one-description entry: it passed its one description
    return {k for k, v in tags.items() if isinstance(v, dict) and v.get("passed")}


def make_run_dir(
    output_dir: Path, start_url: str, tag_id: str, now: datetime | None = None, label: str | None = None
) -> Path:
    """<date>_<site or label>_<tag>; `label` names a scanned folder instead of a website."""
    now = now or datetime.now()
    base = f"{now:%Y-%m-%d_%H%M}_{slug(label or site_key(start_url), 40)}_{slug(tag_id, 30)}"
    path = output_dir / base
    n = 2
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except FileExistsError:  # not "that name is taken" below, which would try the next number forever
        raise OSError(f"The output folder {output_dir} cannot be used: it is a file, or a link to a place that is "
                      "not there (an unplugged drive?).") from None
    while True:
        try:
            path.mkdir()  # not exist_ok: two runs started together get a folder each
            return path
        except FileExistsError:
            path = output_dir / f"{base}-{n}"
            n += 1


# ---- removed pictures (1.19.0) ------------------------------------------------------------------------
# removed.json, in a run's folder: the matches the user took out of a finished search. Neither matches.json nor a picture
# is touched, so a picture can always be put back. A search nobody removed anything from has no such file.
#
#     {"version": 1, "removed": {"<file>": {"at": "2026-12-24T10:00:00"}}}

REMOVED_FILE = "removed.json"
REMOVED_VERSION = 1
REMOVED_READ_TRIES = 4  # attempts to read a file another program holds, 50 ms apart
_ABOUT = f"The list of pictures you removed from this search ({REMOVED_FILE})"
# What is wrong with a removed.json, by Removed.state. A search with one of these opens and shows every picture, but gives
# no pictures out (zip, export, Send to, re-check): the removed ones would be among them, unnoticed.
_REMOVED_PROBLEMS = {
    "ok": "",
    "locked": f"{_ABOUT} could not be read: another program may be using it. Try again in a moment.",
    "damaged": f"{_ABOUT} is damaged. Repair or delete that file in the search's folder, or remove a picture to start a "
               "new list (the damaged file is kept).",
    "newer": f"{_ABOUT} was saved by a newer version of the app. Update the app to use it.",
}
_REMOVED_LOCK = threading.Lock()  # one for all runs: around every read and write of a removed.json and the swap after it


class RemovedError(Exception):
    """The removed pictures cannot be told or changed; `status` is the HTTP status the routes answer with."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class Removed:
    """What a removed.json says. Never changed, only replaced as a whole, so it is read without a lock."""

    names: frozenset[str] = frozenset()  # empty in every state but "ok"
    state: str = "ok"  # a key of _REMOVED_PROBLEMS; a missing file is "ok"
    stamp: tuple[int, ...] | None = None  # of the file that was read; None = there was none
    visible: int = 0  # a RunStorage's own: how many of its visible entries `names` takes out

    @property
    def problem(self) -> str:
        """Why the list cannot be used, in words for the user; "" when it can."""
        return _REMOVED_PROBLEMS[self.state]

    def usable(self) -> frozenset[str]:
        """The names, for something that gives pictures out. RemovedError (409) when they cannot be told."""
        if self.problem:
            raise RemovedError(409, self.problem)
        return self.names


def removed_stamp(folder: Path) -> tuple[int, ...] | None:
    """Changes whenever the folder's removed.json does (its file id too: each write makes a new file); None = no file."""
    try:
        st = (folder / REMOVED_FILE).stat()
    except FileNotFoundError:
        return None
    return st.st_mtime_ns, st.st_size, st.st_ino


def _load_removed(folder: Path) -> tuple[Removed, dict[str, Any] | None]:
    """(what removed.json says, its content when it is sound), with _REMOVED_LOCK held. "Not there", "cannot be read
    now", "damaged" and "of a newer version" are four different answers: only the first one means nothing is removed."""
    path = folder / REMOVED_FILE
    for attempt in range(REMOVED_READ_TRIES):
        try:
            stamp = removed_stamp(folder)  # before reading: a change meanwhile is noticed the next time
            raw = path.read_bytes()
            break
        except FileNotFoundError:
            return Removed(), None
        except OSError as e:
            if attempt == REMOVED_READ_TRIES - 1:
                log.warning("%s could not be read: %s", path, e)
                return Removed(state="locked"), None
            time.sleep(0.05)
    try:
        doc = json.loads(raw.decode("utf-8-sig"))  # (Notepad may put a byte order mark in front)
    except (ValueError, RecursionError):
        doc = None
    version = doc.get("version") if isinstance(doc, dict) else None
    if type(version) is int and version != REMOVED_VERSION:
        return Removed(state="newer", stamp=stamp), None
    if type(version) is not int or not isinstance(doc.get("removed"), dict):
        log.warning("%s could not be read as a list of removed pictures", path)
        return Removed(state="damaged", stamp=stamp), None
    # By name only: an entry with more (or less) in it than this version writes is removed all the same.
    return Removed(frozenset(doc["removed"]), "ok", stamp), doc


def read_removed(folder: Path) -> Removed:
    """What the folder's removed.json says now. Reads the disk: call it in a worker thread."""
    with _REMOVED_LOCK:
        return _load_removed(folder)[0]


def _write_removed(folder: Path, doc: dict[str, Any], damaged: bool) -> tuple[int, ...]:
    """Replaces removed.json (a damaged one is moved aside, never overwritten); the stamp of the new file."""
    path = folder / REMOVED_FILE
    tmp = folder / (REMOVED_FILE + ".part")
    aside = None
    try:
        tmp.write_bytes(json_bytes(doc, indent=2))
        st = tmp.stat()  # the rename below keeps all three
        if damaged:
            aside = move_aside(path)  # only once the new file is written: a full disk must not leave no file at all
            log.warning("%s was damaged; moved to %s and a new list started", path, aside.name)
        replace_retrying(tmp, path)
    except OSError as e:
        _unlink_quietly(tmp)
        if aside is not None:  # back again: without a file the search would pass for one with nothing removed
            try:
                os.replace(aside, path)
            except OSError:
                log.warning("%s could not be put back from %s", path, aside.name)
        raise RemovedError(500, f"Could not save the list of removed pictures: {e}")
    return st.st_mtime_ns, st.st_size, st.st_ino


def set_removed(folder: Path, file: str, removed: bool, storages: Iterable[RunStorage] = ()) -> None:
    """Removes a picture from a finished search, or puts it back, and gives the new list to every RunStorage of that
    folder (`storages`) in the same step: of two changes at once, the later one's list is the one kept in memory too.
    Nothing is written when the file cannot be read, or is of a newer version (RemovedError). Blocking: a worker thread
    runs it."""
    with _REMOVED_LOCK:
        now, doc = _load_removed(folder)
        if now.state == "locked":
            raise RemovedError(500, f"{now.problem} Nothing was changed.")
        damaged = now.state == "damaged"
        if now.state == "newer" or (damaged and not removed):  # a damaged list is replaced only by a Remove
            raise RemovedError(409, now.problem)
        if doc is None:
            doc = {"version": REMOVED_VERSION, "removed": {}}
        entries = doc["removed"]
        if (file in entries) != removed:
            if removed:
                entries[file] = {"at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            else:
                del entries[file]
            now = Removed(frozenset(entries), "ok", _write_removed(folder, doc, damaged))
        for st in storages:
            st._use_removed(now)


def removed_closure(entries: Iterable[dict[str, Any]], removed: frozenset[str]) -> set[str]:
    """The removed names, and every entry hidden behind one of them (directly, or behind a copy that is): the smaller
    copies of a removed picture are the same picture, and must not come back in its place."""
    larger = {
        e["file"]: e["replaced_by"] for e in entries
        if isinstance(e, dict) and isinstance(e.get("file"), str) and isinstance(e.get("replaced_by"), str)
        and not is_visible(e)
    }
    out, stay = set(removed), set()
    for name in larger:
        chain: dict[str, None] = {}
        while name in larger and name not in out and name not in stay and name not in chain:  # (a hand-made circle ends)
            chain[name] = None
            name = larger[name]
        (out if name in out else stay).update(chain)
    return out


class RunStorage:
    def __init__(self, folder: Path, meta: dict[str, Any]):
        self.folder = folder
        self.meta = meta
        self.entries: list[dict[str, Any]] = []
        self.visible = 0  # entries not hidden behind a larger copy (an int: read without the lock)
        self._hidden: set[str] = set()  # sha256 of entries hidden behind a larger copy
        # position in `entries` -> fingerprint, of the visible ones that have one: a save compares with these instead
        # of reading every entry's "dhash" again. None: not made yet (a run read back from disk is rarely added to).
        self._prints: dict[int, Fingerprint] | None = {}
        self._names: set[str] = set()  # files fully written (served and zipped)
        # file name -> sha256 of the picture that owns it, set before the (lock-free) write: two different
        # pictures whose names collide (same stem, same first 10 hash digits) never write the same file.
        self._owners: dict[str, str | None] = {}
        # Saves come from several classify batches at once (in worker threads). The list lock guards the
        # entries (and meta) and is never held across disk I/O, so the event loop's reads never wait for a
        # slow disk; the write lock lets one matches.json writer at a time.
        self._list_lock = threading.Lock()
        self._write_lock = threading.RLock()
        self._version = 0  # bumped by every change matches.json should show
        self._written = 0  # the version last written to matches.json
        # What the user removed, kept in memory so that no reader waits for the disk. Nothing in a run still going:
        # refresh_removed and set_removed are for finished ones, whose entries no longer change.
        self._removed = Removed()

    @classmethod
    def load(cls, folder: Path) -> RunStorage:
        """A finished (or interrupted) run read back from its matches.json; only files that are
        listed there and still on disk are served."""
        doc = json.loads((folder / "matches.json").read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise ValueError("matches.json is not an object")
        entries = doc.pop("matches", [])
        st = cls(folder, doc)
        there = _files_in(folder)
        # Plain file names only: a hand-edited "../x" or "C:\x" must never be served from outside the folder.
        st.entries = [
            e
            for e in (entries if isinstance(entries, list) else [])
            if isinstance(e, dict) and _plain_name(e.get("file"))
            and (e["file"] in there or (folder / e["file"]).is_file())  # (the name in another case, on Windows)
        ]
        st._names = {e["file"] for e in st.entries}
        st._owners = {e["file"]: e.get("sha256") for e in st.entries}
        st.visible = sum(1 for e in st.entries if is_visible(e))
        st._prints = None
        st.refresh_removed()
        return st

    # ---- removed pictures ----

    def _use_removed(self, new: Removed) -> None:
        """`new` from now on, cut to the entries it takes out: a name that is not (or no longer) a visible picture of
        this search means nothing. Called with _REMOVED_LOCK held."""
        files = [e["file"] for e in self.entries_copy() if is_visible(e)] if new.names else []
        self._removed = replace(new, names=new.names.intersection(files), visible=sum(f in new.names for f in files))

    def refresh_removed(self) -> None:
        """Reads removed.json again if it changed (another copy of this run wrote it, or a hand edit) or could not be
        read before. Only for a finished run, in a worker thread."""
        try:
            if self._removed.state != "locked" and removed_stamp(self.folder) == self._removed.stamp:
                return
        except OSError:
            pass  # read_bytes will say the same: "locked"
        with _REMOVED_LOCK:
            self._use_removed(_load_removed(self.folder)[0])

    @property
    def removed(self) -> Removed:
        """The visible pictures the user removed, as last read (memory only)."""
        return self._removed

    def save(self, img: FetchedImage, confidence: float, evidence: str) -> dict[str, Any]:
        """Content-hash naming means one file per distinct image; the caller already dedupes by hash.
        Returns a copy of the entry."""
        return self.save_match(img, confidence, evidence)[0]

    def save_match(
        self,
        img: FetchedImage,
        confidence: float,
        evidence: str,
        tags: dict[str, Any] | None = None,
        group: int | None = None,
        fp: Fingerprint | None = None,
        max_distance: int = 0,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Saves a match; (a copy of its entry, copies of the entries it hid). `tags`: the per-description
        results (format 2). `group`, `fp`: its near-duplicate group and fingerprint (kept as "group" and
        "dhash"). Of two visible matches that are near-duplicates of EACH OTHER (fingerprints within
        max_distance and the same shape; a shared group alone is not enough), the smaller one is hidden
        (`replaced_by` the larger one's file) only when the larger one passed every description the
        smaller one passed; otherwise both stay. The new entry itself can be the one hidden (a smaller copy
        that finished after the larger). Hidden files stay on disk.

        Locking: the image file is written first, with no lock held. Then, under the list lock (never held
        across disk I/O), the finished entry is added and the hiding decided in one step. Entries are never
        changed once in the list (a hidden one is replaced by an updated copy), so readers copy the list
        under that lock and never see a half-built or changing entry, nor wait for a slow disk."""
        name = self._write_file(img)
        entry: dict[str, Any] = {
            "file": name,
            "url": img.url if not img.url.startswith("data:") else "(inline data: image)",
            "page": img.page,
            "confidence": round(confidence, 4),
            "evidence": evidence,
            "sha256": img.sha256,
            "width": img.width,
            "height": img.height,
            "original": img.is_original,
        }
        if tags is not None:
            entry["tags"] = tags
        if group is not None:
            entry["group"] = group
        if fp is not None:
            entry["dhash"] = fp.to_json()
        hidden: list[dict[str, Any]] = []
        with self._list_lock:
            prints = self._prints
            if prints is None:
                prints = self._prints = {
                    k: known for k, e in enumerate(self.entries)
                    if is_visible(e) and (known := Fingerprint.from_json(e.get("dhash"))) is not None
                }
            if fp is not None and max_distance > 0:
                pairs = [
                    (k, self.entries[k]) for k, ofp in prints.items()
                    if (fp.hash ^ ofp.hash).bit_count() <= max_distance and near(fp, ofp, max_distance)
                ]
                # a larger copy that passed everything this one did stands for it
                cover = [o for _, o in pairs if _area(o) > _area(entry) and _passed(entry) <= _passed(o)]
                if cover:
                    entry["replaced_by"] = max(cover, key=_area)["file"]
                else:
                    for k, other in pairs:
                        if _area(other) < _area(entry) and _passed(other) <= _passed(entry):
                            self.entries[k] = {**other, "replaced_by": entry["file"]}
                            del prints[k]
                            hidden.append(dict(self.entries[k]))
                            self._hidden.add(other.get("sha256"))
                            self.visible -= 1
            self.entries.append(entry)
            if is_visible(entry):
                self.visible += 1
                if fp is not None:
                    prints[len(self.entries) - 1] = fp
            else:
                self._hidden.add(entry.get("sha256"))
            # matches.json is rewritten by flush() (the run's ticker, twice a second, and at the end),
            # not once per match: rewriting the whole list per match is O(n^2) bytes on big runs.
            self._version += 1
        return dict(entry), hidden

    def _write_file(self, img: FetchedImage) -> str:
        """Writes the image into the run folder (no lock held: the slow part of a save); its file name."""
        name = f"{file_stem(img.url)}_{img.sha256[:10]}{img.ext}"
        with self._list_lock:
            if name in self._owners and self._owners[name] != img.sha256:
                name = f"{file_stem(img.url)}_{img.sha256}{img.ext}"  # another picture owns the short name
            if name in self._owners:
                return name  # this picture's file is already written (or being written by its own save)
            self._owners[name] = img.sha256  # reserved before the write, so no other save takes the name
        path = self.folder / name
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            tmp.write_bytes(img.data)
            os.replace(tmp, path)
        except BaseException:
            _unlink_quietly(tmp)  # no half-written .part left behind (disk full, path too long)
            with self._list_lock:
                self._owners.pop(name, None)  # a later save of this picture tries again
            raise
        with self._list_lock:
            self._names.add(name)
        return name

    def state(self) -> tuple[list[dict[str, Any]], int, Removed]:
        """(the entries, how many are visible and not removed, the removed ones), read together in one step: a count
        that fits the lists. Removed entries are still in the first list: the page shows them on request."""
        with self._list_lock:
            gone = self._removed
            return list(self.entries), self.visible - gone.visible, gone

    def entries_copy(self) -> list[dict[str, Any]]:
        """The entries as they are now (the list copied under the list lock; entries are never changed in
        place). Never waits for disk I/O."""
        with self._list_lock:
            return list(self.entries)

    def visible_count(self) -> int:
        """How many matches the search keeps: not hidden behind a larger copy, not removed."""
        with self._list_lock:
            return self.visible - self._removed.visible

    def is_hidden(self, sha256: str) -> bool:
        """Hidden behind a larger copy (a set lookup: no lock)."""
        return sha256 in self._hidden

    def view(self) -> dict[str, Any]:
        """The run as the API gives it: format-1 runs read as one description ("tags", "mode", and each
        entry's "tags" filled in), with the names of the removed pictures ("removed"; they are still in "matches") and
        what is wrong with that list ("removed_problem", "" = nothing). Nothing on disk changes."""
        with self._list_lock:
            meta = dict(self.meta)
            entries = list(self.entries)
            gone = self._removed
        if not isinstance(meta.get("tags"), list):
            meta["tags"] = run_tags(meta)
        meta.setdefault("mode", "any")
        meta["removed"], meta["removed_problem"] = sorted(gone.names), gone.problem
        meta["matches"] = [e if isinstance(e.get("tags"), dict) else {**e, "tags": entry_tags(e, meta)} for e in entries]
        return meta

    def _doc(self) -> dict[str, Any]:
        """matches.json's content, copied under the list lock (meta, and the list of entries)."""
        with self._list_lock:
            return {**self.meta, "matches": list(self.entries)}

    def update_meta(self, **values: Any) -> None:
        with self._list_lock:
            self.meta.update(values)
            self._version += 1

    def write_manifest(self) -> None:
        """Rewrites matches.json. Marked clean only once the new file is in place: on Windows the
        replace fails while anyone has the old file open (the history list reading it), and the next
        flush has to try again rather than believe it was written. One writer at a time (the write
        lock); saves and readers only wait for the moment the list is copied, never for the disk."""
        with self._write_lock:
            with self._list_lock:
                version = self._version
            doc = self._doc()
            tmp = self.folder / "matches.json.part"
            try:
                with tmp.open("wb") as f:
                    for piece in joined(manifest_pieces(doc), WRITE_BYTES):
                        f.write(piece)
                replace_retrying(tmp, self.folder / "matches.json")
            except BaseException:  # a full disk too: the half-written file must not take up the last of it
                _unlink_quietly(tmp)
                raise
            # a save made while this was written leaves it dirty: written by the next flush
            self._written = max(self._written, version)

    @property
    def dirty(self) -> bool:
        return self._version != self._written

    def flush(self) -> bool:
        """Write matches.json if a match was saved since the last write. True when it wrote."""
        with self._write_lock:
            if not self.dirty:
                return False
            self.write_manifest()
            return True

    def has_file(self, name: str) -> bool:
        return name in self._names

    def file_path(self, name: str) -> Path | None:
        """The real path of a file this run saved, or None when it is not one of them or resolves (through a
        symlink) to somewhere outside the run folder."""
        if name not in self._names:
            return None
        return contained(self.folder / name, self.folder)

    def tag_ids(self) -> list[str]:
        return [t["id"] for t in run_tags(self.meta)]

    def iter_zip(self, min_confidence: float, tag: str | None = None) -> Iterator[bytes]:
        """Zip of saved files at or above min_confidence, plus matches.json, made while it is sent: the
        download starts at once, and no temporary copy of the matches is written (a big run's zip used
        to be built in full on disk first). Images are already compressed, so they are stored as-is.
        A plain (blocking) generator: the web server runs it in a worker thread.

        A run with one description (and every format-1 run): the files at the top, by the top-level
        confidence. Several descriptions: one subfolder per description (zip_folder_name), holding each
        file that passed it with at least min_confidence, so a file can be in two subfolders; `tag` keeps
        only that description's subfolder. Matches hidden behind a larger copy are never included, nor are the ones the
        user removed: those stay in the zip's matches.json, marked "removed": true. RemovedError, before anything is
        sent, when removed.json cannot be used."""
        return self._zip_pieces(min_confidence, tag, self._removed.usable())  # asked now, not when the first piece is

    def _zip_pieces(self, min_confidence: float, tag: str | None, removed: frozenset[str]) -> Iterator[bytes]:
        # Snapshot under the list lock, zip outside it: saves (and the manifest flush) carry on meanwhile.
        # Saved image files are never rewritten, so reading them unlocked is safe.
        doc = self._doc()  # a copy of the list; entries themselves are never changed in place
        if removed:
            doc["matches"] = [{**e, "removed": True} if is_visible(e) and e["file"] in removed else e
                              for e in doc["matches"]]
        several = len(run_tags(doc)) > 1
        # All mode, every description: an entry is in when its own (top-level) confidence, the lowest of
        # its descriptions', reaches min_confidence, as the page's "All" chip shows it; then it goes in
        # the folder of each description (all passed).
        whole = several and tag is None and doc.get("mode") == "all"
        out = _ZipStream()
        # strict_timestamps: a restored or copied output folder can have files dated 1970; a zip holds none before 1980
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED, strict_timestamps=False) as zf:
            for e in doc["matches"]:
                if not is_visible(e) or e["file"] in removed:
                    continue
                top = e.get("confidence")
                if whole and not (isinstance(top, (int, float)) and top >= min_confidence):
                    continue
                if several:
                    tags = e.get("tags") if isinstance(e.get("tags"), dict) else {}
                    names = [
                        f"{zip_folder_name(tid)}/{e['file']}"
                        for tid, r in tags.items()
                        if (tag is None or tid == tag)
                        and isinstance(tid, str) and TAG_ID_RE.fullmatch(tid)  # a hand-edited "../x" never names a folder
                        and isinstance(r, dict) and r.get("passed")
                        and (whole or isinstance(r.get("confidence"), (int, float)) and r["confidence"] >= min_confidence)
                    ]
                else:
                    conf = e.get("confidence")
                    # A hand-edited entry without a number is left out: an error here would cut off a
                    # download that has already started.
                    names = [e["file"]] if isinstance(conf, (int, float)) and conf >= min_confidence else []
                for name in names:
                    real = contained(self.folder / e["file"], self.folder)
                    if real is None:  # a link that leaves the run folder is never zipped
                        break
                    try:
                        zf.write(real, name)
                    except OSError:  # deleted (or locked) by hand since it was saved
                        break
                    yield out.take()
            # What writestr sets for a name, then written in pieces: the text of a big run is never held whole.
            info = zipfile.ZipInfo("matches.json", date_time=time.localtime(time.time())[:6])
            info.compress_type = zf.compression
            info.external_attr = 0o600 << 16
            with zf.open(info, "w") as f:
                for piece in joined(manifest_pieces(doc), WRITE_BYTES):
                    f.write(piece)
        yield out.take()


class _ZipStream(io.RawIOBase):
    """Where a zip being streamed is written. zipfile goes back to each entry's header to fill in its
    size and CRC once the entry's data is written, so the entry being written is held here until it
    is finished; take() hands out everything finished so far. Seeking back into bytes already handed
    out is refused (zipfile never does it)."""

    def __init__(self) -> None:
        super().__init__()
        self._buf = bytearray()
        self._base = 0  # stream offset of _buf[0]
        self._pos = 0

    def writable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_CUR:
            offset += self._pos
        elif whence == io.SEEK_END:
            offset += self._base + len(self._buf)
        if offset < self._base:
            raise OSError("cannot seek back into data that was already sent")
        self._pos = offset
        return offset

    def write(self, b) -> int:
        n = memoryview(b).nbytes  # copied straight into the buffer: a bytes(b) first would hold it twice
        i = self._pos - self._base
        if i > len(self._buf):
            self._buf.extend(bytes(i - len(self._buf)))
        self._buf[i : i + n] = b
        self._pos += n
        return n

    def take(self) -> bytes | bytearray:
        """Everything before the current position, which zipfile has finished with."""
        n = self._pos - self._base
        if n == len(self._buf):  # everything held (the usual case): handed over, not copied
            chunk, self._buf = self._buf, bytearray()
        else:
            with memoryview(self._buf) as view:  # released before the del, which resizes the buffer
                chunk = bytes(view[:n])
            del self._buf[:n]
        self._base = self._pos
        return chunk


def sweep_zips(zip_dir: Path, older_than_s: float = 3600.0) -> None:
    """Deletes zips left behind in zip_dir by versions before 1.4.0, which built each download there."""
    if not zip_dir.is_dir():
        return
    cutoff = time.time() - older_than_s
    for p in zip_dir.glob("*.zip"):
        try:
            if p.stat().st_mtime <= cutoff:
                p.unlink()
        except OSError:  # still being sent, or already gone
            pass
