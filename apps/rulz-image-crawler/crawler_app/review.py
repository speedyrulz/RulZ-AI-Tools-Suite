"""Review and teach (1.12.0): near-misses kept for review, the marks a person makes (labels.json), the
examples a checklist suggestion is built from, the files a re-check reads, and the labels export.

Per run folder:

    _review/near_misses.json   {"version": 1, "capped": bool, "near_misses": [...]}   written by the run
    _review/<file>             website runs: the near-miss pictures themselves (copies)
    labels.json                {"version": 1, "labels": {tag_id: {key: true|false}}}   written by the page

A label key is a match's file name, or "nm:<sha256>" for a near-miss. true = this picture really matches the
description. matches.json is never touched by any of this, so runs from before 1.12.0 (format 1 included)
open, list and zip exactly as before.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
from pathlib import Path
from typing import Any, Iterator

from image_detection.prompts import REFINE_EVIDENCE_MAX, REFINE_EXAMPLES_BUDGET, REFINE_MAX_EXAMPLES

from .fetcher import FetchedImage
from .folder import LOCAL_IMAGE_EXTS
from .storage import (
    _plain_name, _unlink_quietly, _ZipStream, contained, entry_tags, is_visible, json_bytes, move_aside, read_removed,
    removed_closure, replace_retrying, run_tags,
)
from .urls import file_stem

REVIEW_DIR = "_review"
NEAR_MISSES_FILE = "near_misses.json"
LABELS_FILE = "labels.json"
FORMAT_VERSION = 1

# A picture is a near-miss when the model's chance of "yes" was at least this, yet it was not saved.
NEAR_MISS_MIN_P_YES = 0.2
# Per run: stop keeping near-misses at this many pictures, or this many bytes of copied files.
MAX_NEAR_MISSES = 1000
MAX_NEAR_MISS_BYTES = 2 * 1024**3
CAPPED_MESSAGE = "Near-miss limit reached (1,000 pictures or 2 GB); no more are kept for review."

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def p_yes(result: dict[str, Any]) -> float:
    """The model's chance of "yes" from one description's result. `confidence` is the probability of the
    model's OWN answer, so for a "no" the chance of yes is 1 - confidence."""
    conf = float(result.get("confidence") or 0.0)
    return conf if result.get("match") else 1.0 - conf


def is_near_miss(per_tag: dict[str, dict[str, Any]]) -> bool:
    """Not saved, but at least one description had P(yes) >= 0.2 (a "no" with confidence at most 0.8, or
    a "yes" under that description's threshold). Rounded so that 1 - 0.8 counts as 0.2."""
    return any(round(p_yes(r), 6) >= NEAR_MISS_MIN_P_YES for r in per_tag.values())


def near_miss_key(sha256: str) -> str:
    return f"nm:{sha256}"


# ---- near-misses ------------------------------------------------------------------------------------


class NearMissStore:
    """A run's near-misses, collected while it runs. `add` is called from worker threads. Website runs copy
    the picture into _review/ (`copy_files`); folder scans and re-checks of referenced originals keep only the
    original's path. The list is written to _review/near_misses.json by `flush` (the run's ticker and its end),
    atomically, the way matches.json is."""

    def __init__(self, folder: Path, copy_files: bool):
        self.folder = folder
        self.copy_files = copy_files
        self.entries: list[dict[str, Any]] = []
        self.capped = False
        self._count = 0  # kept or being written (reserved before the write)
        self._bytes = 0
        self._owners: dict[str, str] = {}  # file name -> sha256
        self._lock = threading.Lock()
        self._write_lock = threading.RLock()
        self._version = 0
        self._written = 0

    def add(self, img: FetchedImage, tags: dict[str, Any]) -> str:
        """"added", or "capped" when the run's limit is reached (nothing is added then)."""
        size = len(img.data)
        with self._lock:
            if self.capped or self._count >= MAX_NEAR_MISSES or (
                self.copy_files and self._bytes + size > MAX_NEAR_MISS_BYTES
            ):
                if not self.capped:
                    self.capped = True
                    self._version += 1
                return "capped"
            self._count += 1
            if self.copy_files:
                self._bytes += size
        entry: dict[str, Any] = {
            "key": near_miss_key(img.sha256),
            "sha256": img.sha256,
            "url": img.url if not img.url.startswith("data:") else "(inline data: image)",
            "page": img.page,
            "width": img.width,
            "height": img.height,
            "size": size,
            "tags": tags,
        }
        try:
            if self.copy_files:
                entry["file"] = self._write_file(img)
            else:
                entry["source_path"] = img.url
        except BaseException:
            with self._lock:  # give the reservation back
                self._count -= 1
                if self.copy_files:
                    self._bytes -= size
            raise
        with self._lock:
            self.entries.append(entry)
            self._version += 1
        return "added"

    def _write_file(self, img: FetchedImage) -> str:
        name = f"{file_stem(img.url)}_{img.sha256[:10]}{img.ext}"
        with self._lock:
            if name in self._owners and self._owners[name] != img.sha256:
                name = f"{file_stem(img.url)}_{img.sha256}{img.ext}"
            if name in self._owners:
                return name
            self._owners[name] = img.sha256  # reserved before the write
        folder = self.folder / REVIEW_DIR
        path = folder / name
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            folder.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(img.data)
            os.replace(tmp, path)
        except BaseException:
            _unlink_quietly(tmp)
            with self._lock:
                self._owners.pop(name, None)
            raise
        return name

    @property
    def dirty(self) -> bool:
        return self._version != self._written

    def __len__(self) -> int:
        with self._lock:
            return len(self.entries)

    def flush(self) -> bool:
        """Writes _review/near_misses.json if anything changed; True when it wrote."""
        with self._write_lock:
            with self._lock:
                version = self._version
                if version == self._written:
                    return False
                doc = {"version": FORMAT_VERSION, "capped": self.capped, "near_misses": list(self.entries)}
            folder = self.folder / REVIEW_DIR
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / (NEAR_MISSES_FILE + ".part")
            try:
                tmp.write_bytes(json_bytes(doc, indent=2))
                replace_retrying(tmp, folder / NEAR_MISSES_FILE)
            except BaseException:
                _unlink_quietly(tmp)
                raise
            self._written = max(self._written, version)
            return True


def read_near_misses(folder: Path) -> tuple[list[dict[str, Any]], bool]:
    """(the near-misses, capped?) of a run folder; none for a run without any (older runs, or nothing near).
    Entries that are not shaped like ours are left out. Never raises."""
    try:
        doc = json.loads((folder / REVIEW_DIR / NEAR_MISSES_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], False
    if not isinstance(doc, dict) or not isinstance(doc.get("near_misses"), list):
        return [], False
    out = []
    for e in doc["near_misses"]:
        if not (isinstance(e, dict) and isinstance(e.get("sha256"), str) and _SHA_RE.fullmatch(e["sha256"])
                and isinstance(e.get("tags"), dict)):
            continue
        if not (_plain_name(e.get("file")) or isinstance(e.get("source_path"), str)):
            continue
        out.append({**e, "key": near_miss_key(e["sha256"])})
    return out, bool(doc.get("capped"))


def scan_root_of(meta: dict[str, Any]) -> str | None:
    """The folder a folder-scan run read from, as recorded in its matches.json (`scan_root`); None for any other
    run, and for a run from before 1.12.0 (whose near-misses do not exist)."""
    root = meta.get("scan_root")
    return root if isinstance(root, str) and root else None


def near_miss_path(folder: Path, entry: dict[str, Any], scan_root: str | None = None) -> Path | None:
    """Where a near-miss's picture is: its copy, which must resolve inside <run>/_review/, or the original a
    folder scan referenced, which must resolve inside that scan's recorded root (`scan_root`; no root recorded
    means no reference is accepted). None when the entry has no acceptable location."""
    if _plain_name(entry.get("file")):
        # Inside _review/ AND inside the run folder: a _review that is itself a link to elsewhere is refused.
        real = contained(folder / REVIEW_DIR / entry["file"], folder / REVIEW_DIR)
        return real if real is not None and contained(real, folder) is not None else None
    src = entry.get("source_path")
    if isinstance(src, str) and scan_root and Path(src).suffix.lower() in LOCAL_IMAGE_EXTS:
        return contained(src, scan_root)
    return None


def public_near_miss(entry: dict[str, Any]) -> dict[str, Any]:
    """What the page gets: no file system layout beyond a referenced original's path."""
    return {k: entry.get(k) for k in ("key", "sha256", "url", "page", "width", "height", "size", "tags", "source_path")
            if k in entry}


# ---- labels -----------------------------------------------------------------------------------------


class LabelError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class LabelStore:
    """labels.json files, one per run folder. One lock for all of them (marks are rare and tiny)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    @staticmethod
    def _clean(doc: Any) -> dict[str, dict[str, bool]]:
        out: dict[str, dict[str, bool]] = {}
        labels = doc.get("labels") if isinstance(doc, dict) else None
        if isinstance(labels, dict):
            for tag, marks in labels.items():
                if isinstance(tag, str) and isinstance(marks, dict):
                    good = {k: v for k, v in marks.items() if isinstance(k, str) and isinstance(v, bool)}
                    if good:
                        out[tag] = good
        return out

    def read(self, folder: Path) -> dict[str, dict[str, bool]]:
        with self._lock:
            return self._read(folder)

    def _read(self, folder: Path) -> dict[str, dict[str, bool]]:
        try:
            doc = json.loads((folder / LABELS_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return self._clean(doc)

    def set(self, folder: Path, tag_id: str, key: str, value: bool | None) -> dict[str, bool]:
        """Sets (true / false) or clears (None) one mark; the marks of that description afterwards."""
        path = folder / LABELS_FILE
        with self._lock:
            # Read once, and written only from what was read: a file that another program holds for a moment is
            # neither damaged nor empty, and its marks must not be lost.
            try:
                raw = path.read_bytes()
            except FileNotFoundError:
                raw = None
            except OSError as e:
                raise LabelError(500, f"Could not read the marks, so nothing was changed. Try again. ({e})")
            labels: dict[str, dict[str, bool]] = {}
            if raw is not None:
                try:
                    doc = json.loads(raw.decode("utf-8"))
                except ValueError:
                    doc = None
                labels = self._clean(doc)
                if not isinstance(doc, dict) or not isinstance(doc.get("labels"), dict):
                    try:
                        move_aside(path)  # damaged: kept, never overwritten
                    except OSError as e:
                        raise LabelError(500, f"The saved marks are damaged and could not be moved aside: {e}")
                elif type(doc.get("version")) is int and doc["version"] != FORMAT_VERSION:
                    raise LabelError(409, "These marks were saved by a newer version of the app; update it to change them.")
            marks = labels.setdefault(tag_id, {})
            if value is None:
                marks.pop(key, None)
                if not marks:
                    labels.pop(tag_id)
            else:
                marks[key] = value
            tmp = folder / (LABELS_FILE + ".part")
            try:
                tmp.write_bytes(json_bytes({"version": FORMAT_VERSION, "labels": labels}, indent=2))
                replace_retrying(tmp, path)
            except OSError as e:
                _unlink_quietly(tmp)
                raise LabelError(500, f"Could not save the marks: {e}")
            return dict(labels.get(tag_id, {}))


# ---- checklist suggestion ---------------------------------------------------------------------------


def wrong_examples(
    tag_id: str, labels: dict[str, dict[str, bool]], meta: dict[str, Any], matches: list[dict[str, Any]],
    near_misses: list[dict[str, Any]],
) -> list[tuple[str, str, float]]:
    """(kind, evidence, confidence) for the pictures marked wrong for one description: matches marked Wrong
    ("false_positive") and near-misses marked Right ("missed"). The model's own evidence for that
    description. At most REFINE_MAX_EXAMPLES, the most confident mistakes first (newest first among equals),
    and the evidence text together within REFINE_EXAMPLES_BUDGET characters."""
    marks = labels.get(tag_id, {})
    found: list[tuple[int, str, str, float]] = []  # (order, kind, evidence, confidence)
    for i, m in enumerate(matches):
        if marks.get(m.get("file")) is False:
            r = entry_tags(m, meta).get(tag_id) or {}
            found.append((i, "false_positive", str(r.get("evidence") or ""), float(r.get("confidence") or 0.0)))
    base = len(matches)
    for i, nm in enumerate(near_misses):
        if marks.get(nm["key"]) is True:
            r = nm["tags"].get(tag_id) or {}
            found.append((base + i, "missed", str(r.get("evidence") or ""), float(r.get("confidence") or 0.0)))
    found.sort(key=lambda t: (-t[3], -t[0]))
    out: list[tuple[str, str, float]] = []
    used = 0
    for _, kind, evidence, conf in found[:REFINE_MAX_EXAMPLES]:
        text = " ".join(evidence.split())[:REFINE_EVIDENCE_MAX]
        if used + len(text) > REFINE_EXAMPLES_BUDGET:
            break
        used += len(text)
        out.append((kind, text, conf))
    return out


# ---- the suggested confidence (1.19.0) --------------------------------------------------------------

MEASURE_MIN = 3  # at least this many marked Right, and as many marked Wrong, before any figure is shown


def _judged(result: Any) -> tuple[bool, float] | None:
    """(the model said yes?, its confidence) of one description's result; None for one without a usable number."""
    if not isinstance(result, dict):
        return None
    conf = result.get("confidence")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not 0 <= conf <= 1:  # (NaN is refused here too)
        return None
    return bool(result.get("match")), float(conf)


def _step_below(conf: float) -> float:
    """The highest step of the page's confidence slider (0.01) that still keeps a picture with this confidence. Not just
    floor(conf * 100) / 100: 0.57 * 100 is 56.99... in floating point."""
    n = math.floor(conf * 100)
    if (n + 1) / 100 <= conf:
        n += 1
    return (n if n / 100 <= conf else n - 1) / 100


def measure_marks(
    tag_id: str, labels: dict[str, dict[str, bool]], meta: dict[str, Any], matches: list[dict[str, Any]],
    near_misses: list[dict[str, Any]], removed: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """How well a confidence separates the pictures marked Right from those marked Wrong, for one description:
    {right, wrong, removed, ready, current, suggested}. right / wrong: how many are marked; removed: how many of them the
    user removed from the search (they still count here: a mark says what the picture is, not whether it is wanted).
    `current` is measured at the confidence the search used, `suggested` at the one with the best balance of the two
    figures (F1); each is {threshold, kept_right, kept_wrong, precision, recall} or None.

    A picture is kept at a confidence as the run keeps it: the model said yes, and at least that surely. A "no" is never
    kept, so one marked Right counts against recall at every confidence. Pictures hidden behind a larger copy cannot be
    marked on the page and are left out, as are marks whose picture is not in the search any more."""
    marks = labels.get(tag_id, {})
    found: dict[str, tuple[bool, float]] = {}  # by key: a picture counts once
    gone = 0
    for m in matches:
        key = m.get("file")
        if key in marks and key not in found and is_visible(m):
            if (r := _judged(entry_tags(m, meta).get(tag_id))) is not None:
                found[key] = r
                gone += key in removed
    for nm in near_misses:
        if nm["key"] in marks and (r := _judged(nm["tags"].get(tag_id))) is not None:
            found[nm["key"]] = r
    right = sum(1 for k in found if marks[k])
    wrong = len(found) - right
    out: dict[str, Any] = {"right": right, "wrong": wrong, "removed": gone,
                           "ready": right >= MEASURE_MIN and wrong >= MEASURE_MIN, "current": None, "suggested": None}
    if not out["ready"]:
        return out
    yes = [(conf, marks[k]) for k, (match, conf) in found.items() if match]

    def at(threshold: float) -> dict[str, Any]:
        kept = [good for conf, good in yes if conf >= threshold]
        kept_right = sum(kept)
        return {"threshold": threshold, "kept_right": kept_right, "kept_wrong": len(kept) - kept_right,
                "precision": kept_right / len(kept) if kept else None, "recall": kept_right / right}

    def rank(m: dict[str, Any]) -> tuple[float, float, float]:
        """Best F1 first, then fewer wrong ones among the kept, then the higher confidence."""
        f1 = 2 * m["kept_right"] / (m["kept_right"] + m["kept_wrong"] + right)
        return f1, m["precision"] or 0.0, m["threshold"]

    tag = next((t for t in run_tags(meta) if t["id"] == tag_id), {})
    for thr in (tag.get("threshold"), meta.get("threshold")):
        if isinstance(thr, (int, float)) and not isinstance(thr, bool) and 0 <= thr <= 1:
            out["current"] = at(thr)
            break
    if any(good for _, good in yes):  # else no confidence keeps a single right one: there is nothing to suggest
        # Between two marked pictures the figures do not change, so the steps just below each one are all there is to try.
        out["suggested"] = max((at(t) for t in {_step_below(conf) for conf, _ in yes}), key=rank)
    return out


# ---- re-check ---------------------------------------------------------------------------------------


def recheck_items(folder: Path) -> list[dict[str, Any]]:
    """The pictures of a finished run, to be judged again: every match in matches.json (the ones hidden behind a
    larger copy too) and every near-miss, without the matches the user removed and their smaller copies.
    [{path, url, page, name}]; `path` is where the file should be (it may be missing: the run reports it), or None when
    the entry points outside where it may (the run reads nothing then). Raises OSError / ValueError when matches.json
    cannot be read, RemovedError when the list of removed pictures cannot."""
    doc = json.loads((folder / "matches.json").read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("matches.json is not an object")
    items: list[dict[str, Any]] = []
    left_out = removed_closure(doc.get("matches") or [], read_removed(folder).usable())
    for e in doc.get("matches") or []:
        if isinstance(e, dict) and _plain_name(e.get("file")) and e["file"] not in left_out:
            items.append({"path": contained(folder / e["file"], folder), "url": str(e.get("url") or ""),
                          "page": str(e.get("page") or ""), "name": e["file"]})
    near, _ = read_near_misses(folder)
    scan_root = scan_root_of(doc)
    for nm in near:
        path = near_miss_path(folder, nm, scan_root)
        items.append({"path": path, "url": str(nm.get("url") or ""), "page": str(nm.get("page") or ""),
                      "name": str(nm.get("file") or nm.get("source_path") or nm["key"])})
    return items


# ---- export -----------------------------------------------------------------------------------------


def export_labels(
    folder: Path, meta: dict[str, Any], tag_id: str, labels: dict[str, dict[str, bool]],
    matches: list[dict[str, Any]], near_misses: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[tuple[str, Path]]]:
    """The marks of one description in the format image_detection/scripts/eval_labeled.py reads from its
    --dir: a labels.json ({"tags": {id: checklist}, "thresholds": {id: number}, "images": {file: [id] or []}})
    and the pictures it names, which that script reads from next to labels.json. Returns (the labels.json
    content, [(name in the zip, file on disk)]). Only marked pictures are listed (eval_labeled treats a
    listed picture as a negative for every description not in its list, so unmarked ones must stay out);
    marked pictures whose file is gone are left out. One description per export for the same reason."""
    tags = {t["id"]: t for t in run_tags(meta)}
    tag = tags[tag_id]
    marks = labels.get(tag_id, {})
    images: dict[str, list[str]] = {}
    files: list[tuple[str, Path]] = []
    for m in matches:
        v = marks.get(m.get("file"))
        if v is None:  # before the paths are looked up on disk: a few marks among thousands of pictures
            continue
        path = contained(folder / m["file"], folder) if _plain_name(m.get("file")) else None
        if path is not None and path.is_file():
            images[m["file"]] = [tag_id] if v else []
            files.append((m["file"], path))
    scan_root = scan_root_of(meta)
    for nm in near_misses:
        v = marks.get(nm["key"])
        if v is None:
            continue
        path = near_miss_path(folder, nm, scan_root)
        if path is not None and path.is_file():
            name = f"nm_{nm['sha256'][:10]}{path.suffix.lower()}"
            images[name] = [tag_id] if v else []
            files.append((name, path))
    spec: dict[str, Any] = {"tags": {tag_id: tag.get("rubric") or ""}, "images": images}
    thr = tag.get("threshold")
    if isinstance(thr, (int, float)):
        spec["thresholds"] = {tag_id: thr}
    return spec, files


def iter_export_zip(spec: dict[str, Any], files: list[tuple[str, Path]]) -> Iterator[bytes]:
    """The export as a zip, made while it is sent (like RunStorage.iter_zip). Blocking: a worker thread runs it."""
    import zipfile

    out = _ZipStream()
    # strict_timestamps: a folder scan's originals keep their own dates, and zip cannot hold one before 1980
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED, strict_timestamps=False) as zf:
        zf.writestr("labels.json", json_bytes(spec, indent=2))
        yield out.take()
        for name, path in files:
            try:
                zf.write(path, name)
            except OSError:  # deleted since the list was made
                continue
            yield out.take()
    yield out.take()
