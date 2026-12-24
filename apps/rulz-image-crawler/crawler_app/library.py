"""What past searches already saved (1.20.0), for "Skip pictures already saved by past searches" and for one training
dataset made from several searches (dataset_export.py).

A picture counts as saved when any search's matches.json lists it and its file is still on disk: smaller copies hidden
behind a larger one and pictures the user removed too, near-misses not. The folders of past searches are only read,
never written to.

Two files of its own:

    fingerprints.json   beside checklists.json:
        {"version": 1, "prints": {"<sha256>": {"hash", "width", "height"} | null}}
        The fingerprints (neardup.py) of saved pictures whose search kept none (it is from before 1.11.0, or ran with
        near-duplicates off), so that each is decoded once and not at every search. null = it has no usable one.
        Only a cache: deleting it costs time, nothing else.
    <run>/already_saved.json   in a search that skipped pictures:
        {"version": 1, "total": N, "pictures": [{"url", "page", "sha256", "width", "height", "same", "run", "file"}]}
        The first MAX_LISTED pictures it skipped and the copy each one is: `file` in the run folder `run`, the very same
        bytes (`same`) or a resized or re-compressed copy. `total` counts the ones past MAX_LISTED too.

Everything here that touches the disk is blocking and belongs in a worker thread, but for fill_prints, which starts its
own.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Protocol, Sequence
from urllib.parse import quote

from image_detection.decode_gate import DecodeGate, decode_pixels

from .config import AppSettings
from .fetcher import FetchedImage
from .neardup import MAX_DISTANCE, Fingerprint, fingerprint, near
from .storage import (
    RUN_FOLDER_RE, RunStorage, _plain_name, _unlink_quietly, contained, json_bytes, move_aside, replace_retrying,
)

log = logging.getLogger("crawler_app.library")

STRICT = MAX_DISTANCE["strict"]  # between searches always the Strict rule, whatever the Near-duplicates box says

PRINTS_FILE = "fingerprints.json"
PRINTS_VERSION = 1
MAX_PRINTS = 300_000  # the oldest ones go first
MAX_PRINTS_BYTES = 200 * 1024 * 1024  # a fingerprints.json bigger than this is not read (MAX_PRINTS take about 40 MB)
MAX_PICTURE_BYTES = 200 * 1024 * 1024  # nor is a saved picture bigger than this
AT_ONCE = 4  # pictures read and fingerprinted side by side (within the byte budget and the decode gate)
KEEP_EVERY_S = 60.0  # how often fingerprints.json is written while many are made: a crash costs at most this much work

ALREADY_FILE = "already_saved.json"
ALREADY_VERSION = 1
MAX_LISTED = 1000
MAX_TEXT = 2000  # of an address in the list
MAX_ALREADY_BYTES = 20 * 1024 * 1024  # an already_saved.json bigger than this is not read
ALREADY_PROBLEM = "The list of skipped pictures could not be read."


# ---- the saved pictures -------------------------------------------------------------------------------


@dataclass(slots=True)
class Picture:
    """One saved picture of a past search."""

    run: str  # the name of its run folder
    file: str
    sha256: str  # as matches.json says; "" when it does not
    fp: Fingerprint | None = None  # None: not known (fill_prints works it out), or it has no usable one
    path: Path | None = None  # its real path inside the run folder, only when `fp` still has to be worked out


def _print_from(d: object) -> Fingerprint | None:
    """A fingerprint as json holds it; None for anything that could not be one (a hand-edited file)."""
    try:
        fp = Fingerprint.from_json(d)
    except OverflowError:  # a width of 1e400
        return None
    sound = fp is not None and 0 <= fp.hash < 1 << 64 and 0 < fp.width <= 1_000_000 and 0 < fp.height <= 1_000_000
    return fp if sound else None


def pictures_of(st: RunStorage, names: Iterable[str] | None = None) -> list[Picture]:
    """The pictures of a run in the order of its matches.json; only the files in `names` when given. RunStorage.load has
    left out the ones that are not on disk any more."""
    wanted = None if names is None else set(names)
    out = []
    for e in st.entries_copy():
        if wanted is not None and e["file"] not in wanted:
            continue
        sha, fp = e.get("sha256"), _print_from(e.get("dhash"))
        out.append(Picture(st.folder.name, e["file"], sha if isinstance(sha, str) else "", fp,
                           st.file_path(e["file"]) if fp is None else None))
    return out


def past_runs(output_dir: Path) -> list[str]:
    """The names of the folders that may be searches, newest first; none when the output folder cannot be read."""
    try:
        with os.scandir(output_dir) as found:
            return sorted((d.name for d in found if RUN_FOLDER_RE.fullmatch(d.name) and d.is_dir()), reverse=True)
    except OSError:
        return []


def saved_pictures(output_dir: Path, run: str) -> list[Picture]:
    """Every picture the search saved that is still on disk; none for a folder that is not a search. ValueError when its
    matches.json cannot be read."""
    try:
        return pictures_of(RunStorage.load(output_dir / run))
    except FileNotFoundError:
        return []
    except (OSError, ValueError, TypeError, AttributeError, RecursionError) as e:  # held by a program, or damaged
        raise ValueError(f"{run}: {type(e).__name__}: {e}") from e


# ---- fingerprints.json --------------------------------------------------------------------------------

_PRINTS_LOCK = threading.Lock()  # around every read and write: the file is the only copy


def prints_path(settings: AppSettings) -> Path:
    return Path(settings.checklists_path).with_name(PRINTS_FILE)


def _load_prints(path: Path) -> tuple[dict[str, Any], str]:
    """(sha256 -> what the file says, why it must not be written, "" when it may), with _PRINTS_LOCK held. A damaged
    file is moved aside (never deleted or overwritten) and a new one started; another version's, or one that cannot be
    read now, is left alone and not used."""
    try:
        if path.stat().st_size > MAX_PRINTS_BYTES:
            return {}, f"{path.name} is too large"
        raw = path.read_bytes()
    except FileNotFoundError:
        return {}, ""
    except OSError as e:
        return {}, f"{path.name} could not be read: {e.strerror or type(e).__name__}"
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        doc = None
    version = doc.get("version") if isinstance(doc, dict) else None
    if type(version) is int and version != PRINTS_VERSION:
        return {}, f"{path.name} was written by another version of the app"
    if type(version) is int and isinstance(doc.get("prints"), dict):
        return doc["prints"], ""
    try:
        aside = move_aside(path)
    except OSError as e:
        return {}, f"{path.name} is damaged and could not be moved aside: {e.strerror or type(e).__name__}"
    log.warning("%s could not be read as a list of fingerprints; moved to %s and starting empty", path, aside.name)
    return {}, ""


def known_prints(path: Path, wanted: Iterable[str]) -> dict[str, Fingerprint | None]:
    """The kept fingerprints of `wanted` (sha256). One that is not in the answer still has to be made; None = this
    picture has no usable one."""
    with _PRINTS_LOCK:
        kept, _ = _load_prints(path)
    out: dict[str, Fingerprint | None] = {}
    for sha in wanted:
        if sha in kept:
            fp = _print_from(kept[sha])
            if fp is not None or kept[sha] is None:  # neither: a damaged entry, made again
                out[sha] = fp
    return out


def keep_prints(path: Path, made: dict[str, Fingerprint | None]) -> str:
    """Adds `made` to fingerprints.json, atomically; why that could not be done, "" when it was."""
    with _PRINTS_LOCK:
        kept, why = _load_prints(path)
        if why:
            return why
        for sha, fp in made.items():
            kept.pop(sha, None)  # to the end: the newest go last
            kept[sha] = None if fp is None else fp.to_json()
        for sha in list(islice(kept, max(0, len(kept) - MAX_PRINTS))):
            del kept[sha]
        tmp = path.with_name(path.name + ".part")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(json_bytes({"version": PRINTS_VERSION, "prints": kept}, separators=(",", ":")))
            replace_retrying(tmp, path)
        except OSError as e:
            _unlink_quietly(tmp)
            return f"{path.name} could not be written: {e.strerror or type(e).__name__}"
        except BaseException:
            _unlink_quietly(tmp)
            raise
    return ""


class Budget(Protocol):
    """runs.ByteBudget."""

    async def acquire(self, n_bytes: int) -> None: ...
    def release(self, n_bytes: int) -> None: ...


async def make_print(
    data: bytes, gate: DecodeGate | None, make: Callable[[bytes], Fingerprint | None] = fingerprint
) -> Fingerprint | None:
    """The picture's fingerprint, made in a worker thread within `gate`, the service's limit on pictures decoded at once
    (None: a test's stand-in service has none)."""
    if gate is None:
        return await asyncio.to_thread(make, data)
    return await gate.run(decode_pixels(data), make, data)


def _plan(pictures: list[Picture], path: Path) -> tuple[list[list[Picture]], dict[str, Fingerprint | None]]:
    """Fills in the fingerprints that another of `pictures` or fingerprints.json has. (what is left to make: the
    pictures of the same content together; the fingerprints known by content)"""
    known: dict[str, Fingerprint | None] = {p.sha256: p.fp for p in pictures if p.fp is not None and p.sha256}
    lacking = [p for p in pictures if p.fp is None]
    wanted = {p.sha256 for p in lacking if p.sha256} - known.keys()
    if wanted:
        known.update(known_prints(path, wanted))
    groups: dict[object, list[Picture]] = {}
    for p in lacking:
        if p.sha256 in known:
            p.fp = known[p.sha256]
        elif p.path is not None:
            groups.setdefault(p.sha256 or id(p), []).append(p)
    return list(groups.values()), known


def use_known_prints(pictures: list[Picture], path: Path) -> int:
    """fill_prints without decoding anything: sets the fingerprints that are known already. How many pictures it would
    decode for the others (one for all of the same content)."""
    return len(_plan(pictures, path)[0])


def _read(path: Path) -> tuple[bytes, str]:
    data = path.read_bytes()
    return data, hashlib.sha256(data).hexdigest()


async def fill_prints(
    pictures: list[Picture],
    path: Path,
    budget: Budget,
    make: Callable[[bytes], Awaitable[Fingerprint | None]],
    go: Callable[[], Awaitable[bool]],
    progress: Callable[[int, int], None] = lambda done, total: None,
) -> str:
    """Sets `fp` of every picture that has none, from fingerprints.json (`path`) or by decoding its file, and keeps what
    was made there. A picture that cannot be read keeps None, and is tried again the next time.

    `make`: a file's bytes -> its fingerprint (see make_print). `budget`: each file takes its size from it while it is
    read and decoded, so memory stays bounded whatever the number of pictures. `go`: awaited before each picture; it may
    wait (a pause), and False ends the work early. `progress(done, total)`: of the ones to decode, 0 first; not called
    when there is nothing to decode. Cancelling the task ends it too. What was made until then is kept in every case.
    Returns why it could not be kept, "" when it was (or there was nothing to keep)."""
    todo, known = await asyncio.to_thread(_plan, pictures, path)
    if not todo:
        return ""
    made: dict[str, Fingerprint | None] = {}  # not in the file yet
    done, why = 0, ""
    next_keep = time.monotonic() + KEEP_EVERY_S
    groups = iter(todo)
    progress(0, len(todo))

    async def keep() -> str:
        batch = dict(made)
        problem = await asyncio.to_thread(keep_prints, path, batch)
        if not problem:
            for sha in batch:
                made.pop(sha, None)
        return problem

    async def work_out(group: list[Picture]) -> None:
        for p in group:  # the same content by their matches.json: the first that can be read is enough
            try:
                size = (await asyncio.to_thread(p.path.stat)).st_size
                if size > MAX_PICTURE_BYTES:
                    raise OSError("the file is too large")
                await budget.acquire(size)
                try:
                    data, sha = await asyncio.to_thread(_read, p.path)
                    if sha not in known:
                        known[sha] = made[sha] = await make(data)
                    del data
                finally:
                    budget.release(size)
            except (OSError, MemoryError) as e:
                log.info("no fingerprint of %s in %s: %s", p.file, p.run, e)
                continue
            # Kept under what the file really holds: one changed by hand since must not give its fingerprint to the
            # picture that was saved.
            p.fp = known[sha]
            p.sha256 = p.sha256 or sha
            if sha == p.sha256:
                for same in group:
                    same.fp = same.fp or p.fp
                return

    async def worker() -> None:
        nonlocal done, why, next_keep
        for group in groups:
            if not await go():
                return
            await work_out(group)
            done += 1
            progress(done, len(todo))
            if made and time.monotonic() >= next_keep:
                next_keep = float("inf")  # one write at a time; none again once one failed
                why = await keep()
                if not why:
                    next_keep = time.monotonic() + KEEP_EVERY_S

    try:
        async with asyncio.TaskGroup() as tg:
            for _ in range(min(AT_ONCE, len(todo))):
                tg.create_task(worker())
    finally:
        if made:
            why = await keep()
    return why


# ---- which pictures are the same ----------------------------------------------------------------------


class PrintIndex:
    """Fingerprints, asked which of them are near-duplicates of one (neardup.near). Quick with 100,000 of them, as it is
    asked on the event loop: two hashes at most N bits apart are equal in at least one of N + 1 parts, so only the ones
    that share a part are compared."""

    def __init__(self, max_distance: int = STRICT):
        self.max_distance = max_distance
        cuts = [64 * i // (max_distance + 1) for i in range(max_distance + 2)]
        self._parts: list[tuple[int, int, dict[int, list[int]]]] = [
            (low, (1 << (high - low)) - 1, {}) for low, high in zip(cuts, cuts[1:])
        ]
        self._prints: list[Fingerprint] = []

    def __len__(self) -> int:
        return len(self._prints)

    def add(self, fp: Fingerprint) -> int:
        """Its number: 0 for the first one added, 1 for the next, ..."""
        n = len(self._prints)
        self._prints.append(fp)
        for low, mask, numbers in self._parts:
            numbers.setdefault(fp.hash >> low & mask, []).append(n)
        return n

    def near(self, fp: Fingerprint) -> list[int]:
        """The numbers of its near-duplicates, in the order they were added."""
        maybe: set[int] = set()
        for low, mask, numbers in self._parts:
            maybe.update(numbers.get(fp.hash >> low & mask, ()))
        return sorted(n for n in maybe if near(fp, self._prints[n], self.max_distance))


class SavedIndex:
    """The pictures past searches saved, as one search asks for them. Never changed once made."""

    def __init__(self, pictures: Iterable[Picture] = ()):
        self._by_sha: dict[str, Picture] = {}
        self._prints = PrintIndex(STRICT)
        self._with_print: list[Picture] = []  # by their number in _prints
        for p in pictures:
            if p.sha256 and p.sha256 in self._by_sha:
                continue  # the same content once more, in an older search
            if p.sha256:
                self._by_sha[p.sha256] = p
            if p.fp is not None:
                self._prints.add(p.fp)
                self._with_print.append(p)

    @property
    def has_prints(self) -> bool:
        return bool(self._with_print)

    def same(self, sha256: str) -> Picture | None:
        """The saved picture with the very same content."""
        return self._by_sha.get(sha256)

    def copy_of(self, fp: Fingerprint | None) -> Picture | None:
        """The largest saved near-duplicate that is at least as large as the picture `fp` is of. None when every saved
        copy is smaller: a larger one is still worth having."""
        if fp is None:
            return None
        found = [p for n in self._prints.near(fp) if (p := self._with_print[n]).fp.area >= fp.area]
        return max(found, key=lambda p: p.fp.area, default=None)


def group_copies(pictures: Sequence[Picture]) -> dict[int, list[int]]:
    """Which of `pictures` to keep so that each picture is there once: the position of every one to keep (in the order
    given) -> the positions of its copies, the very same content or a near-duplicate by the Strict rule. The largest
    copy is kept, the first of equally large ones. A picture without a fingerprint is only compared by its content."""
    order = sorted(range(len(pictures)), key=lambda i: -fp.area if (fp := pictures[i].fp) is not None else 0)
    prints = PrintIndex(STRICT)
    with_print: list[int] = []  # the kept ones by their number in `prints`, so the largest first
    by_sha: dict[str, int] = {}  # content -> the picture kept for it
    groups: dict[int, list[int]] = {}
    for i in order:
        p = pictures[i]
        kept = by_sha.get(p.sha256)
        if kept is None and p.fp is not None:
            kept = next((with_print[n] for n in prints.near(p.fp)), None)
        if kept is None:
            kept = i
            groups[i] = []
            if p.fp is not None:
                prints.add(p.fp)
                with_print.append(i)
        else:
            groups[kept].append(i)
        if p.sha256:
            by_sha.setdefault(p.sha256, kept)
    return {i: sorted(groups[i]) for i in sorted(groups)}


def removed_elsewhere(
    pictures: Sequence[Picture], groups: dict[int, list[int]], removed: Iterable[Picture]
) -> set[int]:
    """The keys of `groups` (group_copies of `pictures`) that the user removed from one search while another still keeps
    a copy. A search that itself keeps a copy of what was removed from it does not count: there the user took out a
    repeat, not the picture."""
    leader = {i: kept for kept, copies in groups.items() for i in (kept, *copies)}
    prints = PrintIndex(STRICT)
    with_print: list[int] = []
    by_sha: dict[str, list[int]] = {}
    for i, p in enumerate(pictures):
        if p.sha256:
            by_sha.setdefault(p.sha256, []).append(i)
        if p.fp is not None:
            prints.add(p.fp)
            with_print.append(i)
    out: set[int] = set()
    for gone in removed:
        found = set(by_sha.get(gone.sha256, ())) if gone.sha256 else set()
        if gone.fp is not None:
            found.update(with_print[n] for n in prints.near(gone.fp))
        if not any(pictures[i].run == gone.run for i in found):
            out.update(leader[i] for i in found)
    return out


# ---- already_saved.json -------------------------------------------------------------------------------


class AlreadySaved:
    """The pictures one search skipped because a past one saved them. Added to from the event loop, written from a
    worker thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()  # one write at a time: the ticker's and the final one share a .part file
        self._pictures: list[dict[str, Any]] = []
        self._total = 0  # also the version: every add changes it
        self._written = 0

    def add(self, img: FetchedImage, saved: Picture, same: bool) -> None:
        with self._lock:
            self._total += 1
            if len(self._pictures) < MAX_LISTED:
                self._pictures.append({
                    "url": "(inline data: image)" if img.url.startswith("data:") else img.url[:MAX_TEXT],
                    "page": img.page[:MAX_TEXT], "sha256": img.sha256, "width": img.width, "height": img.height,
                    "same": same, "run": saved.run, "file": saved.file,
                })

    def doc(self) -> dict[str, Any]:
        with self._lock:
            return {"version": ALREADY_VERSION, "total": self._total, "pictures": list(self._pictures)}

    @property
    def dirty(self) -> bool:
        return self._total != self._written

    def write(self, folder: Path) -> None:
        """already_saved.json in `folder`, atomically."""
        with self._write_lock:  # taken before the copy: a later write always holds the newer state
            doc = self.doc()
            tmp = folder / (ALREADY_FILE + ".part")
            try:
                tmp.write_bytes(json_bytes(doc, indent=2))
                replace_retrying(tmp, folder / ALREADY_FILE)
            except BaseException:
                _unlink_quietly(tmp)
                raise
            self._written = doc["total"]


def read_already_saved(folder: Path) -> tuple[dict[str, Any], str]:
    """(what AlreadySaved.doc gave, what is wrong with the file). No file: the search skipped nothing."""
    empty = {"version": ALREADY_VERSION, "total": 0, "pictures": []}
    path = folder / ALREADY_FILE
    try:
        if path.stat().st_size > MAX_ALREADY_BYTES:
            return empty, ALREADY_PROBLEM
        doc = json.loads(path.read_bytes().decode("utf-8"))
    except FileNotFoundError:
        return empty, ""
    except (OSError, ValueError, RecursionError):
        return empty, ALREADY_PROBLEM
    if not isinstance(doc, dict) or doc.get("version") != ALREADY_VERSION or not isinstance(doc.get("pictures"), list):
        return empty, ALREADY_PROBLEM
    pictures = [p for p in doc["pictures"] if isinstance(p, dict)][:MAX_LISTED]
    total = doc.get("total")
    return {**empty, "total": total if type(total) is int and total >= len(pictures) else len(pictures),
            "pictures": pictures}, ""


def already_saved_view(output_dir: Path, doc: dict[str, Any], problem: str = "") -> dict[str, Any]:
    """The list as the page gets it. Each picture has a `link` to its saved copy, None when that is gone by now. The
    names come from a file that can be edited by hand: only plain ones, of a file inside its run folder, get a link."""
    searches: dict[str, bool] = {}  # run folder -> there, with its matches.json

    def link(run: str, file: str) -> str | None:
        if not run or not file:
            return None
        folder = output_dir / run
        if run not in searches:
            searches[run] = (folder / "matches.json").is_file()
        real = contained(folder / file, folder) if searches[run] else None
        try:
            if real is None or not real.is_file():
                return None
            return f"/api/history/{quote(run, safe='')}/files/{quote(file, safe='')}"
        except (OSError, UnicodeEncodeError):  # half an emoji in the name has no address
            return None

    def text(value: object) -> str:
        return value if isinstance(value, str) else ""

    def number(value: object) -> int | None:
        return value if type(value) is int else None

    def row(p: dict[str, Any]) -> dict[str, Any]:
        run, file = text(p.get("run")), text(p.get("file"))
        run, file = run if RUN_FOLDER_RE.fullmatch(run) else "", file if _plain_name(file) else ""
        return {"url": text(p.get("url")), "page": text(p.get("page")), "width": number(p.get("width")),
                "height": number(p.get("height")), "same": p.get("same") is True, "run": run, "file": file,
                "link": link(run, file)}

    return {"total": doc["total"], "pictures": [row(p) for p in doc["pictures"]], "problem": problem}
