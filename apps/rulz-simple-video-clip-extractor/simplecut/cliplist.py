"""The clip list: selections kept for a batch export, one list per video.

ClipEntry      one clip: its range and everything that shapes its picture (rotation, flip, crop,
               scale, colour match, distortion repair), copied when it was added
ClipList       the entries of one video, stored in a small JSON file so opening the video again
               brings them back
BatchExport    exports entries one after another in the background
ClipListPanel  the list beside the video
"""
from __future__ import annotations

import hashlib
import json
import os
import textwrap
import time
from collections import deque
from dataclasses import dataclass, replace
from fractions import Fraction
from operator import is_

import numpy as np
from PySide6.QtCore import QEvent, QItemSelectionModel, QObject, Qt, Signal
from PySide6.QtGui import QBrush, QContextMenuEvent
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QHBoxLayout, QHeaderView, QLabel, QMenu,
                               QPushButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout)

from . import theme
from .colormatch import write_cube_1d
from .defaults import SETTINGS_ENV
from .export import (FRAMES_OFF_PREFIX, ExportSettings, default_output_path, exact_lossless_ok, lossless_can_rotate,
                     lossless_end_ok, lossless_start_ok, make_export_job, parse_fps, unique_path)
from .framegrid import rate_text
from .probe import VideoInfo

try:
    from .repair.export import RepairExport
    from .repair.pipeline import (PRESET_KIND, RepairSettings, RepairState, describe as describe_repair,
                                  from_json as corrections_from_json)
except ImportError:  # OpenCV missing: clips that need the repair fail with a message, the rest work
    RepairExport = RepairSettings = RepairState = describe_repair = corrections_from_json = None
    PRESET_KIND = ""

LIST_KIND = "rulz-clip-list"
LIST_VERSION = 2         # (1: every clip held its own copy of the colour tables)
NOTE_SHOWN = 240         # characters of a note in a clip's tooltip
STALE_DAYS = 90          # a stored list whose video has been gone this long is deleted
MISSING = ".missing"     # added to a list's name: a marker dated when its video was first found gone

PENDING, QUEUED, RUNNING, DONE, FAILED = "pending", "queued", "running", "done", "failed"
STATUS_TEXT = {PENDING: "", QUEUED: "queued", RUNNING: "exporting", DONE: "saved", FAILED: "failed"}
NO_REPAIR = "Distortion repair needs OpenCV, which is not installed."


def short_time(t: float) -> str:
    """m:ss.mmm for the list's narrow columns (hours are counted in the minutes)."""
    t = max(round(t, 3), 0.0)
    return f"{int(t // 60)}:{t % 60:06.3f}"


def _color_table(stored) -> np.ndarray | None:
    """The colour tables of a stored list as they are used, or None for anything else (the clips that need them
    are then left out)."""
    try:
        t = np.asarray(stored)
        return t.astype(np.uint8) if t.shape == (3, 256) and t.min() >= 0 and t.max() <= 255 else None
    except Exception:  # noqa: BLE001 - a hand-edited or damaged file: any shape, any type
        return None


def _hashable(v):
    """Stored settings (dicts, lists, numbers, texts) as something a set can hold; equal ones give equal values."""
    if isinstance(v, dict):
        return tuple((k, _hashable(v[k])) for k in sorted(v))
    return tuple(map(_hashable, v)) if isinstance(v, (list, tuple)) else v


# ------------------------------------------------------------------ entries
@dataclass(eq=False)   # (identity, not value: the list, the queue and the panel hold the same objects)
class ClipEntry:
    start: float                 # absolute pts of the first frame
    end: float                   # exclusive, as the Out mark
    rotation: int = 0            # the app's clockwise rotation, on top of the source's own flag
    hflip: bool = False
    crop: tuple[int, int, int, int] | None = None    # (x, y, w, h) in the frame as shown
    out_size: tuple[int, int] | None = None          # "Scale to" width and height
    color_tables: np.ndarray | None = None           # (3, 256) uint8 from the colour match
    color_desc: str = ""
    repair: object | None = None                     # RepairSettings
    repair_data: dict | None = None                  # the same as stored; kept when OpenCV is missing
    status: str = PENDING
    out_path: str = ""           # the file written (status DONE)
    error: str = ""              # what went wrong (status FAILED)
    progress: float = 0.0        # 0..1 while RUNNING
    # A clip made for a video model: exactly out_frames frames at out_fps (an ffmpeg rate). Both or neither;
    # `end` is then start + out_frames / out_fps.
    out_fps: str | None = None
    out_frames: int | None = None
    note: str = ""               # what the user wrote about it, for its caption in a dataset (dataset.py)

    @property
    def needs_reencode(self) -> bool:
        return (self.crop is not None or self.out_size is not None or self.hflip
                or self.color_tables is not None or self.repair is not None or self.repair_data is not None)

    def _repair_dict(self) -> dict | None:
        return self.repair.stored if self.repair is not None else self.repair_data

    def same_frames(self, other: "ClipEntry", near: float = 1e-4) -> bool:
        """The same range, to `near` seconds, and the same exact frame count and rate, if any."""
        if abs(self.start - other.start) > near or abs(self.end - other.end) > near:
            return False
        a, b = (Fraction(e.out_fps) if e.out_fps else None for e in (self, other))   # ("24/1" is "24")
        return a == b and self.out_frames == other.out_frames

    def same_clip(self, other: "ClipEntry", near: float = 1e-4) -> bool:
        """The same frames with the same picture settings (whatever the status)."""
        if not self.same_frames(other, near):
            return False
        if (self.rotation, self.hflip, self.crop, self.out_size) != (
                other.rotation, other.hflip, other.crop, other.out_size):
            return False
        a, b = self.color_tables, other.color_tables
        if (a is None) != (b is None) or (a is not None and not np.array_equal(a, b)):
            return False
        return self._repair_dict() == other._repair_dict()

    def key(self) -> tuple:
        """What same_clip() compares, exactly and as one value: the same clip read back from the store has the
        same one."""
        t = self.color_tables
        return (self.start, self.end, Fraction(self.out_fps) if self.out_fps else None, self.out_frames,
                self.rotation, self.hflip, _hashable(self.crop), _hashable(self.out_size),
                None if t is None else np.asarray(t, dtype=np.uint8).tobytes(), _hashable(self._repair_dict()))

    def stored_state(self) -> tuple:
        """What can change about a listed clip, as it is stored. A clip that was waiting or being written when the
        app closed is simply not exported yet."""
        return self.status if self.status in (DONE, FAILED) else PENDING, self.out_path, self.error, self.note

    def to_dict(self, colors: dict[bytes, int] | None = None) -> dict:
        """colors: the colour tables of the clips stored before this one, each with its number. The clip then only
        names its own by number (a new one is added): most clips of a list share one, which is a few KB."""
        color = None
        if self.color_tables is not None:
            t = np.asarray(self.color_tables, dtype=np.uint8)
            color = ({"tables": t.tolist()} if colors is None
                     else {"table": colors.setdefault(t.tobytes(), len(colors))}) | {"desc": self.color_desc}
        status, out_path, error, note = self.stored_state()
        return {
            "start": self.start, "end": self.end, "rotation": self.rotation, "hflip": self.hflip,
            "crop": list(self.crop) if self.crop else None,
            "out_size": list(self.out_size) if self.out_size else None,
            "color": color,
            "repair": self._repair_dict(),
            "status": status, "out_path": out_path, "error": error,
            "out_fps": self.out_fps, "out_frames": self.out_frames, "note": note,
        }

    @classmethod
    def from_dict(cls, d: dict, colors: dict | None = None, repairs: dict | None = None) -> "ClipEntry":
        """colors: the list's colour tables by number (see to_dict). repairs: the repairs of the clips read before
        this one, by their text; this one's is added. Most clips of a list share one, and checking it renders a picture.

        Raises for anything that is not a usable entry: ValueError, TypeError or KeyError,
        and OverflowError for a number JSON allows but a frame can't have (Infinity). Callers
        that read stored data catch every Exception."""
        start, end = float(d["start"]), float(d["end"])
        if not (np.isfinite(start) and np.isfinite(end) and end > start):
            raise ValueError("empty clip")
        rotation = int(d.get("rotation", 0))
        if rotation not in (0, 90, 180, 270):
            raise ValueError("bad rotation")
        hflip = d.get("hflip", False)
        if not isinstance(hflip, bool):
            raise ValueError("bad flip")   # ("false" as text would count as True)
        e = cls(start, end, rotation, hflip)
        crop, out_size = d.get("crop"), d.get("out_size")
        if crop is not None:
            if not isinstance(crop, (list, tuple)) or len(crop) != 4:
                raise ValueError("bad crop")   # (a string would be read digit by digit)
            x, y, w, h = (int(v) for v in crop)
            if x < 0 or y < 0 or w < 2 or h < 2:
                raise ValueError("bad crop")
            e.crop = (x, y, w, h)
        if out_size is not None:
            if not isinstance(out_size, (list, tuple)) or len(out_size) != 2:
                raise ValueError("bad output size")
            w, h = (int(v) for v in out_size)
            if w < 2 or h < 2:
                raise ValueError("bad output size")
            e.out_size = (w, h)
        color = d.get("color")
        if color is not None:
            e.color_tables = (_color_table(color["tables"]) if "tables" in color   # (a list of version 1)
                              else (colors or {}).get(color["table"]))
            if e.color_tables is None:
                raise ValueError("bad colour tables")
            e.color_desc = str(color.get("desc", ""))
        rep = d.get("repair")
        if rep is not None:
            if not isinstance(rep, dict) or not isinstance(rep.get("corrections"), dict):
                raise ValueError("bad repair settings")
            base_rotation = int(rep.get("base_rotation", 0))
            base_flip = rep.get("base_flip", False)
            if base_rotation not in (0, 90, 180, 270) or not isinstance(base_flip, bool):
                raise ValueError("bad repair orientation")
            e.repair_data = {"corrections": rep["corrections"], "base_rotation": base_rotation,
                             "base_flip": base_flip}
            if RepairSettings is not None:
                text = json.dumps(e.repair_data)
                e.repair = (repairs or {}).get(text)
                if e.repair is None:
                    # (checked the way a preset file is: nothing unusable reaches an export)
                    c = corrections_from_json(json.dumps({"kind": PRESET_KIND, "corrections": rep["corrections"]}))
                    e.repair = RepairSettings(c, base_rotation, base_flip)
                    if repairs is not None:
                        repairs[text] = e.repair
        out_fps, out_frames = d.get("out_fps"), d.get("out_frames")   # (not in lists from before 1.15)
        if out_fps is not None or out_frames is not None:
            if not isinstance(out_fps, str) or not isinstance(out_frames, int) or isinstance(out_frames, bool):
                raise ValueError("bad frame count")
            e.out_fps, e.out_frames = parse_fps(out_fps), out_frames
            if e.out_fps is None or out_frames < 1:   # (None: "" and "Same as source")
                raise ValueError("bad frame count")
        status = d.get("status", PENDING)
        e.status = status if status in (DONE, FAILED) else PENDING
        e.out_path = str(d.get("out_path", "") or "")
        e.error = str(d.get("error", "") or "")
        note = d.get("note")                    # (not in lists from before 1.18)
        e.note = note if isinstance(note, str) else ""
        return e

    def describe(self) -> str:
        """What is applied to the clip, one item per line ('' for a plain cut)."""
        parts = []
        if self.out_frames and self.out_fps:
            n = self.out_frames
            parts.append(f"{n} frame{'s' if n != 1 else ''} at {rate_text(self.out_fps)} fps")
        if self.rotation:
            parts.append(f"Rotated {self.rotation}°")
        if self.hflip:
            parts.append("Flipped horizontally")
        if self.crop:
            x, y, w, h = self.crop
            parts.append(f"Crop {w}×{h} at ({x}, {y})")
        if self.out_size:
            parts.append(f"Scaled to {self.out_size[0]}×{self.out_size[1]}")
        if self.color_tables is not None:
            parts.append("Colour matched" + (f": {self.color_desc}" if self.color_desc else ""))
        if self.repair is not None and describe_repair is not None:
            parts.append(f"Distortion repair: {describe_repair(self.repair.corrections)}")
        elif self.repair_data is not None:
            parts.append("Distortion repair")
        return "\n".join(parts)

    def tags(self) -> str:
        """The same, as a few short words for the list's column."""
        t = []
        if self.out_frames:
            t.append(f"{self.out_frames}f")
        if self.rotation or self.hflip:
            t.append("turned")
        if self.crop:
            t.append("crop")
        if self.color_tables is not None:
            t.append("colour")
        if self.repair is not None or self.repair_data is not None:
            t.append("repair")
        if self.note:
            t.append("note")
        return ", ".join(t)


# ------------------------------------------------------------------ storage
def store_dir() -> str:
    """Where the lists are kept: beside the settings file when SIMPLECUT_SETTINGS_INI names one
    (tests, a fresh profile), else in the user's local app data."""
    ini = os.environ.get(SETTINGS_ENV)
    if ini:
        return os.path.join(os.path.dirname(os.path.abspath(ini)), "clip-lists")
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(base, "SimpleCut", "clip-lists")


def video_key(path: str) -> str:
    """One key per video file, whatever the letter case or the way its path was typed."""
    return os.path.normcase(os.path.abspath(path))


def store_path(video: str) -> str:
    return os.path.join(store_dir(), hashlib.sha1(video_key(video).encode("utf-8")).hexdigest()[:24] + ".json")


def _file_stamp(path: str) -> tuple[int, float] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_size, st.st_mtime


def _version(path: str) -> tuple[int, int, int] | None:
    """Tells one saved version of a stored list from another (None: no file). Each save makes a new file, so its
    id differs even when two windows save lists of one size within a tick of the clock."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_ino, st.st_size, st.st_mtime_ns


class ClipList:
    """The clips kept for one video. Every change is written to the store at once (save()), which can also bring
    in clips that another window of the app has added."""

    def __init__(self, video: str):
        self.video = os.path.abspath(video)
        # The file the entries were made on (size, modified time). Saved with them, and not
        # refreshed later: a list must not follow a different file put in the video's place.
        self.stamp = _file_stamp(self.video)
        self.entries: list[ClipEntry] = []
        self.dropped = 0       # stored entries load() could not use
        self.replaced = False  # load() found a list made for another file of this name
        self.unreadable = False   # load() found a stored list it could not read at all
        self.save_error = ""   # why the last save() failed ('' when it worked)
        # load() left something of the stored file out: the next save() keeps that file as
        # "<name>.old" instead of writing over the only copy.
        self._keep_old = False
        # The app can be open twice on one video, and each window writes the whole list. So this one remembers
        # what it last read or wrote, to see what the other has changed since (_take_in):
        self._stored: tuple[int, int, int] | None = None    # the stored file (_version)
        self._then: list[tuple[ClipEntry, tuple]] = []      # its clips, each with its stored_state()
        self._removed: list[ClipEntry] = []                 # clips taken out of the list in this window

    def note(self) -> str:
        """What load() could not bring back, for the status bar ('' when everything was read)."""
        if self.replaced:
            return "the clip list stored for this video belongs to another version of the file and was not loaded"
        if self.unreadable:
            return ("the clip list stored for this video could not be read; it will be kept as "
                    f"{store_path(self.video)}.old when the list is next saved")
        if self.dropped:
            n = self.dropped
            return (f"{n} stored clip{'s' if n != 1 else ''} could not be read and "
                    f"{'were' if n != 1 else 'was'} left out")
        return ""

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    @classmethod
    def load(cls, video: str) -> "ClipList":
        """The stored list of this video, or an empty one. A list made for a different file of
        the same name (another size or date) is not used: its times would point at other frames."""
        lst = cls(video)
        if lst.stamp is not None:
            _remove(store_path(video) + MISSING)   # (the video is back)
        stored = _version(store_path(video))   # (before reading: a later change then shows at the next save)
        lst._read()
        lst._in_step(stored)
        return lst

    def _read(self):
        """Fill the (empty) list with the stored clips."""
        d = None         # (stays so when it is damaged, locked or not readable: the next save() keeps it, as .old)
        for tries_left in (2, 1, 0):
            try:
                with open(store_path(self.video), encoding="utf-8") as f:
                    d = json.load(f)
                break
            except FileNotFoundError:
                return   # (nothing kept for this video yet)
            except (ValueError, RecursionError):
                break
            except OSError:     # (Windows refuses while another window replaces the list, for a moment)
                if tries_left:
                    time.sleep(0.05)
        if not isinstance(d, dict) or d.get("kind") != LIST_KIND or not isinstance(d.get("clips"), list):
            self.unreadable = self._keep_old = True
            return
        stamp, meta = self.stamp, d.get("video")
        try:
            same = (stamp is not None and int(meta["size"]) == stamp[0]
                    and abs(float(meta["mtime"]) - stamp[1]) < 2.0)   # (FAT keeps 2 s steps)
        except Exception:  # noqa: BLE001 - a hand-edited or damaged file: any shape, any number
            same = False
        if not same:
            self.replaced = self._keep_old = bool(d["clips"])
            return
        colors = d.get("colors")
        colors = dict(enumerate(map(_color_table, colors))) if isinstance(colors, list) else {}
        repairs: dict[str, RepairSettings] = {}
        for c in d["clips"]:
            try:
                self.entries.append(ClipEntry.from_dict(c, colors, repairs))
            except Exception:  # noqa: BLE001 - one unusable entry must not cost the others
                self.dropped += 1
        self._keep_old = self.dropped > 0

    def _in_step(self, stored: tuple[int, int, int] | None):
        """The stored file (its _version) and this list are the same now."""
        here = {id(e) for e in self.entries}
        self._removed += [e for e, _ in self._then if id(e) not in here]
        self._stored, self._then = stored, [(e, e.stored_state()) for e in self.entries]

    def _take_in(self):
        """Another window of the app has written this video's list since this one did: take over the clips it
        added, and what it changed about a clip that didn't change here (that it was exported, its note).
        Writing this list then loses nothing. A clip removed here stays removed; one that only the other
        window removed stays here."""
        now = ClipList(self.video)
        now.stamp = self.stamp   # (a list made on another version of the file is set aside, as when it is opened)
        now._read()
        self._keep_old = now._keep_old
        if not now.entries:
            return
        here, then = {id(e) for e in self.entries}, {id(e): state for e, state in self._then}
        removed = {e.key() for e in self._removed + [e for e, _ in self._then if id(e) not in here]}
        mine = {e.key(): e for e in self.entries}
        for other in now.entries:
            key = other.key()
            e = mine.get(key)
            if e is None:
                if key not in removed:
                    self.entries.append(other)
            elif e.status not in (QUEUED, RUNNING) and e.stored_state() == then.get(id(e)):
                e.status, e.out_path, e.error, e.note = other.stored_state()

    def save(self) -> bool:
        """Write the list (an empty one removes its file). False when it could not be written;
        the list then lives on for this session only."""
        path = store_path(self.video)
        tmp = f"{path}.{os.getpid()}.tmp"
        self.save_error = ""
        try:
            stored = _version(path)
            if stored is not None and stored != self._stored:
                self._take_in()
            if self._keep_old:
                if os.path.exists(path):
                    os.replace(path, path + ".old")
                    try:
                        os.utime(path + ".old")   # (its age counts from now: clean_store keeps it STALE_DAYS)
                    except OSError:
                        pass
                self._keep_old = False   # (only once it is set aside: a failed rename is tried again)
            if not self.entries:
                if os.path.exists(path):
                    os.remove(path)
                self._in_step(None)
                return True
            stamp = self.stamp
            colors: dict[bytes, int] = {}
            clips = [e.to_dict(colors) for e in self.entries]
            data = {"kind": LIST_KIND, "version": LIST_VERSION,
                    "video": {"path": self.video, "size": stamp[0] if stamp else -1,
                              "mtime": stamp[1] if stamp else 0.0},
                    "colors": [np.frombuffer(t, np.uint8).reshape(3, 256).tolist() for t in colors],
                    "clips": clips}
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(json.dumps(data))   # (not json.dump: its pure-Python encoder is 5 times slower)
            stored = _version(tmp)   # (kept by the rename; asked for now, before another window can write)
            for tries_left in (2, 1, 0):
                try:
                    os.replace(tmp, path)   # (never a half-written list)
                    break
                except PermissionError:     # (Windows refuses while another window reads the list, for a moment)
                    if not tries_left:
                        raise
                    time.sleep(0.05)
            self._in_step(stored)
            return True
        except (OSError, TypeError, ValueError) as e:   # (the batch saves between clips: it must go on)
            self.save_error = str(e) or type(e).__name__
            _remove(tmp)
            return False

    def matches_file(self) -> bool:
        """The video is still the file this list was made on."""
        now = _file_stamp(self.video)
        return (now is not None and self.stamp is not None and now[0] == self.stamp[0]
                and abs(now[1] - self.stamp[1]) < 2.0)

    def busy(self) -> bool:
        return any(e.status in (QUEUED, RUNNING) for e in self.entries)

    def find(self, entry: ClipEntry, near: float = 1e-4) -> ClipEntry | None:
        for e in self.entries:
            if e.same_clip(entry, near):
                return e
        return None

    def waiting(self) -> list[ClipEntry]:
        """Entries "Export list" takes: not saved yet and not already queued."""
        return [e for e in self.entries if e.status in (PENDING, FAILED)]


def clean_store(now: float | None = None):
    """Delete stored lists whose video has been gone for STALE_DAYS (a list for a video on a drive
    that is merely unplugged is kept that long). The list's own date doesn't tell: it is that of its
    last change. So the first start that misses the video leaves a marker beside the list, and
    the days count from there."""
    d = store_dir()
    now = time.time() if now is None else now
    try:
        names = os.listdir(d)
    except OSError:
        return
    for name in names:
        p = os.path.join(d, name)
        try:
            if name.endswith(".tmp"):
                if now - os.path.getmtime(p) > 86400:
                    os.remove(p)
                continue
            if name.endswith(".old"):   # a list set aside by save(): kept as long as an orphaned one
                if now - os.path.getmtime(p) > STALE_DAYS * 86400:
                    os.remove(p)
                continue
            if name.endswith(MISSING):
                if not os.path.exists(p[:-len(MISSING)]):   # (its list was emptied since)
                    os.remove(p)
                continue
            if not name.endswith(".json"):
                continue
            with open(p, encoding="utf-8") as f:
                video = json.load(f)["video"]["path"]
            marker = p + MISSING
            if os.path.exists(video):
                _remove(marker)
            elif not os.path.exists(marker):
                with open(marker, "w"):
                    pass
                os.utime(marker, (now, now))
            elif min(now - os.path.getmtime(marker), now - os.path.getmtime(p)) > STALE_DAYS * 86400:
                os.remove(p)
                _remove(marker)
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            continue


# ------------------------------------------------------------------ one entry's export
def _repair_key(info: VideoInfo, e: ClipEntry) -> tuple:
    """Clips with the same one are repaired alike (their own rotation and flip aside)."""
    return json.dumps(e._repair_dict(), sort_keys=True), info.width, info.height, info.rotation


def entry_settings(info: VideoInfo, e: ClipEntry, base: ExportSettings, allow_lossless: bool,
                   known: RepairExport | None = None) -> ExportSettings:
    """The export settings of one entry: the encode options of `base` (Quick export's) with the
    entry's own picture settings and frame count. Lossless when allowed and the clip can be cut that way.
    known: another clip's export of the same repair, which is then not worked out again (see next_settings).
    Raises ValueError when the entry can't be exported."""
    if e.repair_data is not None and (e.repair is None or RepairExport is None):
        raise ValueError(NO_REPAIR)
    lossless = (allow_lossless and not e.needs_reencode
                and lossless_start_ok(info, e.start) and lossless_end_ok(info, e.end)
                and (not e.rotation or lossless_can_rotate(info))
                and (not e.out_frames or exact_lossless_ok(info, e.start, e.end, e.out_fps)))
    s = replace(base, mode="lossless" if lossless else "nvenc", rotation=e.rotation, hflip=e.hflip,
                crop=e.crop, out_size=e.out_size, lut_path=None, repair=None,
                fps=e.out_fps if e.out_frames else base.fps, frames=e.out_frames)
    if lossless:
        return s
    if e.color_tables is not None:
        s.lut_path = write_cube_1d(e.color_tables)
    if e.repair is not None:
        if known is not None:
            s.repair = known.alike(e.rotation, e.hflip)
            return s
        state = RepairState.build(e.repair, info.width, info.height, info.rotation)
        if not state.pipeline.changes_nothing:
            s.repair = RepairExport(state, e.rotation, e.hflip, info.rotation, (info.width, info.height))
    return s


def next_settings(prev, info: VideoInfo, e: ClipEntry, base: ExportSettings, allow_lossless: bool) -> ExportSettings:
    """entry_settings() of a clip that comes after others. prev: what shared_repair() gave for the one before; the
    same repair isn't worked out again."""
    if prev is not None and e.repair is not None and prev[0] == _repair_key(info, e):
        return entry_settings(info, e, base, allow_lossless, prev[1])
    return entry_settings(info, e, base, allow_lossless)


def shared_repair(prev, info: VideoInfo, e: ClipEntry, rx):
    """(repair export to use, what to pass as `prev` for the next clip). The previous clip's repair export
    in place of rx when it does exactly the same, or a new one on its pipeline when only the
    clip's own rotation or flip differs. Either way its remap tables are built only once."""
    if rx is None:
        return None, None
    key = _repair_key(info, e)
    if prev is not None and prev[0] == key:
        old = prev[1]
        if (old.rotation, old.flip) == (rx.rotation, rx.flip):
            return old, prev
        rx = old.alike(rx.rotation, rx.flip)
    return rx, (key, rx)


def entry_output_path(info: VideoInfo, e: ClipEntry, s: ExportSettings, out_dir: str | None) -> str:
    return unique_path(default_output_path(info, e.start, e.end, s.mode, out_dir, cropped=e.crop is not None,
                                           repaired=s.repair is not None, rotation=e.rotation))


def _remove(path: str | None):
    """Delete a file, if there is one."""
    if path:
        try:
            os.remove(path)
        except OSError:
            pass


# ------------------------------------------------------------------ batch
@dataclass(eq=False)
class _Item:
    info: VideoInfo
    clips: ClipList
    entry: ClipEntry
    base: ExportSettings
    allow_lossless: bool
    out_dir: str | None


class BatchExport(QObject):
    """Exports queued entries one at a time. It keeps what it needs of each entry's video, so
    another video can be opened (or this one closed) while it works."""
    changed = Signal()                  # an entry's status or progress changed
    clip_started = Signal(str, int, int)   # output file name, number of this clip, clips in this run
    progress = Signal(float)            # of the clip being written, 0..1
    exported = Signal(str)              # a clip was written: its path
    finished = Signal(int, int, bool)   # saved, failed, cancelled

    def __init__(self, parent=None):
        super().__init__(parent)
        self._queue: deque[_Item] = deque()
        self._item: _Item | None = None
        self._job = None
        self._out = ""
        self._saved = self._failed = self._count = 0
        self._cancelling = False
        self.first_failure = ""    # of the last run: the first failed clip's message
        self.warned = 0            # of the last run: how many clips were saved without their exact frame count
        self.first_warning = ""    # of the last run: what the first of those was told
        self.save_error = ""       # of the last run: why the clip list first could not be saved
        # (key, RepairExport) of the last clip with a distortion repair: the next clip with the
        # same repair on the same frames takes its remap tables instead of building them again
        # (seconds per clip at 4K). Held only while the run goes on: the tables are big.
        self._repair_reuse = None

    @property
    def running(self) -> bool:
        return self._item is not None

    def add(self, info: VideoInfo, clips: ClipList, entries: list[ClipEntry], base: ExportSettings,
            allow_lossless: bool, out_dir: str | None) -> int:
        """Queue entries (those already queued or running are skipped) and start if idle."""
        n = 0
        for e in entries:
            if e.status in (QUEUED, RUNNING):
                continue
            e.status, e.error, e.progress = QUEUED, "", 0.0
            self._queue.append(_Item(info, clips, e, replace(base), allow_lossless, out_dir))
            n += 1
        if n:
            self.changed.emit()
            if not self.running:
                self._start_run()
        return n

    def discard(self, entries) -> None:
        """Take entries that are still waiting out of the queue (the one being written stays)."""
        gone = {id(e) for e in entries}
        for it in [it for it in self._queue if id(it.entry) in gone]:
            self._queue.remove(it)
            it.entry.status = PENDING

    def cancel(self):
        """Stop the clip being written and leave everything not yet written for later."""
        if not self.running:
            return
        self._cancelling = True
        for it in self._queue:
            it.entry.status = PENDING
        self._queue.clear()
        if self._job is not None:
            self._job.cancel()

    def wait(self, msecs: int = 30000) -> bool:
        """Block until the running job has ended (after cancel(): `finished` is emitted first)."""
        job = self._job
        return job.wait(msecs) if job is not None else True

    # ---- internals
    def _start_run(self):
        self._saved = self._failed = self._count = 0
        self.first_failure = self.save_error = self.first_warning = ""
        self.warned = 0
        self._next()

    def _save(self, clips: ClipList):
        """Store the list's statuses; the first failure of the run is kept for its report."""
        if not clips.save() and not self.save_error:
            self.save_error = clips.save_error or "the clip list could not be saved"

    @staticmethod
    def _source_problem(it: _Item) -> str:
        if not os.path.isfile(it.info.path):
            return "The source video is no longer there."
        if it.clips.stamp is not None and not it.clips.matches_file():
            return "The source video was changed or replaced since the clip was added."
        return ""

    def _next(self):
        # When a video is gone, every clip of it that waits fails in this one call. So its file is looked for
        # once (on a drive that went away that can take seconds), and its list is saved once, afterwards: a save
        # per clip froze the window for 10 seconds and more with 1800 clips.
        failed: set[ClipList] = set()
        gone: dict[ClipList, str] = {}
        while self._queue:
            it = self._item = self._queue.popleft()
            e = it.entry
            self._count += 1
            try:
                problem = gone.get(it.clips) or self._source_problem(it)
                if problem:
                    gone[it.clips] = problem
                    raise ValueError(problem)
                s = next_settings(self._repair_reuse, it.info, e, it.base, it.allow_lossless)
                s.repair, self._repair_reuse = shared_repair(self._repair_reuse, it.info, e, s.repair)
                out = entry_output_path(it.info, e, s, it.out_dir)
                self._job = make_export_job(it.info, e.start, e.end, out, s, self)
            except Exception as err:  # noqa: BLE001 - whatever stops one clip must not stop the rest
                self._job = None
                self._mark_failed(it, str(err) or type(err).__name__)
                failed.add(it.clips)
                continue
            for clips in failed:
                self._save(clips)
            self._out = out
            e.status, e.progress = RUNNING, 0.0
            # (bound methods, not a lambda holding this object and the job: that kept each alive
            # through the other, and deleting the job then destroyed its parent from inside the
            # job's own destructor)
            self._job.progress.connect(self._on_progress)
            self._job.finished.connect(self._on_finished)
            self.clip_started.emit(os.path.basename(out), self._count, self._count + len(self._queue))
            self.changed.emit()
            self._job.start()
            return
        for clips in failed:
            self._save(clips)
        self._finish_run(False)

    def _finish_run(self, cancelled: bool):
        self._item = None
        self._repair_reuse = None   # (frees the remap tables)
        self._cancelling = False
        self.changed.emit()
        self.finished.emit(self._saved, self._failed, cancelled)
        # Clips queued after Cancel was pressed, while the stopped job was still ending, are a
        # run of their own (they were not part of what was cancelled).
        if cancelled and self._queue and not self.running:
            self._start_run()

    def _mark_failed(self, it: _Item, message: str):
        it.entry.status, it.entry.error, it.entry.progress = FAILED, message, 0.0
        self._failed += 1
        if not self.first_failure:
            self.first_failure = message

    def _on_progress(self, f: float):
        if self._item is not None:
            self._item.entry.progress = f
            self.progress.emit(f)

    def _on_finished(self, ok: bool, log: str):
        it, job = self._item, self._job
        if it is None or job is None:
            return   # (a job reports once; nothing is being written)
        self._job = None
        e = it.entry
        e.progress = 0.0
        cancelled = job.cancelled or self._cancelling
        if ok:
            # (also when Cancel came just after the clip was complete: the file is whole, and it
            # is kept rather than deleted and written again later)
            e.status, e.out_path, e.error = DONE, self._out, getattr(job, "warning", "") or ""
            self._saved += 1
            if FRAMES_OFF_PREFIX in e.error:
                self.warned += 1
                self.first_warning = self.first_warning or e.error
            self._save(it.clips)
            self.exported.emit(self._out)
        elif cancelled:
            _remove(self._out)   # no half-written clip left behind
            e.status = PENDING
        else:
            _remove(self._out)
            self._mark_failed(it, f"{getattr(job, 'reason', '') or 'ffmpeg failed.'}\n\nCommand:\n{job.cmd_text}\n\n"
                                  f"Log:\n{log}")
            self._save(it.clips)
        job.deleteLater()   # (a repair job holds the full-size remap tables)
        if cancelled:
            self._finish_run(True)
        else:
            self._next()


# ------------------------------------------------------------------ panel
class _Tree(QTreeWidget):
    """The rows. The keyboard focus comes with Tab alone, so after a click the single-key shortcuts keep
    working on the video."""
    enterPressed = Signal()
    deletePressed = Signal()
    menuPressed = Signal()

    KEYS = (Qt.Key_Home, Qt.Key_End, Qt.Key_PageUp, Qt.Key_PageDown)   # window shortcuts elsewhere

    def event(self, ev):
        if ev.type() == QEvent.ShortcutOverride and ev.key() in self.KEYS and not ev.modifiers() & Qt.ControlModifier:
            ev.accept()
            return True
        if ev.type() == QEvent.ContextMenu and ev.reason() == QContextMenuEvent.Keyboard:
            self.menuPressed.emit()   # (its position is the middle of the list, not the row)
            return True
        return super().event(ev)

    def keyPressEvent(self, ev):
        if ev.key() in (Qt.Key_Return, Qt.Key_Enter):
            if not ev.isAutoRepeat():
                self.enterPressed.emit()
        elif ev.key() == Qt.Key_Delete:
            if not ev.isAutoRepeat():
                self.deletePressed.emit()
        else:
            super().keyPressEvent(ev)

    def focusInEvent(self, ev):
        super().focusInEvent(ev)
        item = self.currentItem()
        if item is not None and not self.selectedItems():
            item.setSelected(True)   # (the row the keys start from is only seen when it is selected)


class ClipListPanel(QFrame):
    """The list beside the video. A click never gives it the keyboard focus, so the single-key
    shortcuts keep working; Tab does (Enter goes to the clip, Delete removes, the Menu key opens the menu)."""
    goRequested = Signal(object)        # entry: show this clip
    loadRequested = Signal(object)      # entry: bring its settings back into the window
    replaceRequested = Signal(object)   # entry: put the window's selection in its place
    removeRequested = Signal(object)    # list of entries
    resetRequested = Signal(object)     # list of entries: export them again
    exportRequested = Signal()
    clearRequested = Signal()
    framesRequested = Signal(object)    # list of entries: write every frame as PNG (status untouched)
    noteRequested = Signal(object)      # list of entries: edit their note
    datasetRequested = Signal(object)   # list of entries: write them as a dataset (status untouched)
    soundRequested = Signal(object)     # list of entries: save their sound as WAV (status untouched)

    COLUMNS = ("#", "In", "Out", "Length", "Applied", "Status")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("clipPanel")
        self.setFixedWidth(380)
        self._entries: list[ClipEntry] = []
        self._t0 = 0.0
        self._shown: list[tuple] = []   # _state() of each row as it is shown
        self.has_sound = True           # the open video has an audio track

        self.title = QLabel("Clip list")
        self.title.setObjectName("accent")
        self.tree = _Tree()
        self.tree.setAccessibleName("Clip list")
        self.tree.setColumnCount(len(self.COLUMNS))
        self.tree.setHeaderLabels(list(self.COLUMNS))
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setFocusPolicy(Qt.TabFocus)
        self.tree.enterPressed.connect(self._enter)
        self.tree.deletePressed.connect(lambda: self.b_remove.click())   # (nothing while it is disabled)
        self.tree.menuPressed.connect(self._key_menu)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._menu)
        self.tree.itemDoubleClicked.connect(lambda item, _c: self._go(item))
        self.tree.itemSelectionChanged.connect(self._update_buttons)
        hdr = self.tree.header()
        hdr.setStretchLastSection(True)
        for i in range(len(self.COLUMNS) - 1):
            hdr.setSectionResizeMode(i, QHeaderView.ResizeToContents)

        def btn(text, tip, signal):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(signal)
            return b

        self.b_export = btn("Export list", "Export every clip in the list that is not saved yet, one after "
                            "another, with the Quick export settings  [Ctrl+Shift+A]", self.exportRequested.emit)
        self.b_remove = btn("Remove", "Remove the selected clips from the list (exported files are kept)",
                            lambda: self.removeRequested.emit(self.selected()))
        self.b_clear = btn("Clear", "Empty the list (exported files are kept)", self.clearRequested.emit)
        row = QHBoxLayout()
        row.addWidget(self.b_export, 1)
        row.addWidget(self.b_remove)
        row.addWidget(self.b_clear)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(self.title)
        lay.addWidget(self.tree, 1)
        lay.addLayout(row)
        self._update_buttons()

    def selected(self) -> list[ClipEntry]:
        return [self._entries[self.tree.indexOfTopLevelItem(i)] for i in self.tree.selectedItems()]

    def select(self, entry: ClipEntry):
        """Select this clip alone (one that took another's place is a row of its own)."""
        self.tree.clearSelection()
        for i, e in enumerate(self._entries):
            if e is entry:
                item = self.tree.topLevelItem(i)
                self.tree.setCurrentItem(item, 0, QItemSelectionModel.NoUpdate)
                item.setSelected(True)
                self.tree.scrollToItem(item)

    def set_clips(self, entries: list[ClipEntry], t0: float = 0.0):
        """Show these entries; times are listed from t0, the video's first frame."""
        if t0 == self._t0 and len(entries) == len(self._entries) and all(map(is_, entries, self._entries)):
            self.update_status()   # (the same clips: only their statuses can have changed)
            self._show_title()
            return
        keep = {id(e) for e in self.selected()}
        row = self.tree.currentIndex().row()
        current = self._entries[row] if 0 <= row < len(self._entries) else None
        self._entries, self._t0 = list(entries), t0
        self.tree.blockSignals(True)
        self.tree.clear()
        for n, e in enumerate(self._entries, 1):
            item = QTreeWidgetItem(self.tree)
            item.setText(0, str(n))
            item.setText(1, short_time(e.start - t0))
            item.setText(2, short_time(e.end - t0))
            item.setText(3, f"{e.end - e.start:.2f} s")
            self._show_status(item, e)
            if id(e) in keep:
                item.setSelected(True)
        if current is not None and self._entries:   # the arrow keys go on from the same place
            row = next((i for i, e in enumerate(self._entries) if e is current), min(row, len(self._entries) - 1))
            self.tree.setCurrentItem(self.tree.topLevelItem(row), 0, QItemSelectionModel.NoUpdate)
        self.tree.blockSignals(False)
        self._shown = [self._state(e) for e in self._entries]
        self._show_title()
        self._update_buttons()

    def _show_title(self):
        waiting = sum(1 for e in self._entries if e.status != DONE)
        self.title.setText(f"Clip list   {len(self._entries)} clip{'s' if len(self._entries) != 1 else ''}"
                           + (f", {waiting} to export" if waiting else ", all saved"))

    def update_status(self):
        """Refresh what can change in a row (an export moved on, a note was written); the rows stay."""
        for i, e in enumerate(self._entries):
            state = self._state(e)
            if self._shown[i] != state:
                self._show_status(self.tree.topLevelItem(i), e)
                self._shown[i] = state
        self._update_buttons()

    @staticmethod
    def _state(e: ClipEntry) -> tuple:
        """Everything _show_status() draws from."""
        return (e.status, int(e.progress * 100) if e.status == RUNNING else 0, e.out_path, e.error, e.note,
                theme.mode())

    def _show_status(self, item: QTreeWidgetItem, e: ClipEntry):
        item.setText(4, e.tags())
        text = STATUS_TEXT.get(e.status, e.status)
        if e.status == RUNNING:
            text = f"{int(e.progress * 100)} %"
        colour = {DONE: theme.Q_MUTED, FAILED: theme.Q_ACCENT_TEXT, RUNNING: theme.Q_ACCENT_TEXT}.get(e.status)
        if e.status == DONE and FRAMES_OFF_PREFIX in e.error:
            text, colour = "saved, check", theme.Q_ACCENT_TEXT
        item.setText(5, text)
        item.setForeground(5, QBrush(colour) if colour is not None else QBrush())
        tip = e.describe() or "Plain cut"
        if e.note:
            note = " ".join(e.note.split())
            tip += "\n\n" + textwrap.fill("Note: " + note[:NOTE_SHOWN] + ("…" if len(note) > NOTE_SHOWN else ""), 80)
        if e.status == DONE and e.out_path:
            tip += f"\n\nSaved: {e.out_path}" + (f"\n{e.error}" if e.error else "")
        elif e.status == FAILED and e.error:
            tip += f"\n\nFailed: {e.error[:1500]}"
        for c in range(len(self.COLUMNS)):
            item.setToolTip(c, tip)

    def _update_buttons(self):
        sel = self.selected()
        self.b_export.setEnabled(any(e.status in (PENDING, FAILED) for e in self._entries))
        self.b_remove.setEnabled(any(e.status != RUNNING for e in sel))
        self.b_clear.setEnabled(any(e.status != RUNNING for e in self._entries))

    def _go(self, item):
        i = self.tree.indexOfTopLevelItem(item)
        if 0 <= i < len(self._entries):
            self.goRequested.emit(self._entries[i])

    def _enter(self):
        item = self.tree.currentItem()
        if item is not None and item.isSelected():
            self._go(item)

    def _key_menu(self):
        item = self.tree.currentItem()
        if item is not None:
            self.tree.scrollToItem(item)
            self._menu(self.tree.visualItemRect(item).center())

    def _menu(self, pos):
        item = self.tree.itemAt(pos)
        if item is None:
            return
        if not item.isSelected():
            self.tree.clearSelection()
            item.setSelected(True)
        sel = self.selected()
        i = self.tree.indexOfTopLevelItem(item)
        # (looked up now: while the menu is open an export can finish and rebuild the rows, and
        # `item` is then a deleted object)
        clicked = self._entries[i] if 0 <= i < len(self._entries) else None
        m = QMenu(self)
        theme.show_own_tooltips(m)
        a_go = m.addAction("Go to clip")
        # (these two are about one clip: with several selected it would not be clear which)
        one = clicked is not None and len(sel) == 1
        a_load = m.addAction("Load this clip's settings")
        a_load.setToolTip("Bring this clip back into the window to change it: its range, and its rotation, flip, "
                          "crop, colour match, distortion repair and length in place of the window's")
        a_load.setEnabled(one)
        a_replace = m.addAction("Replace with current selection")
        a_replace.setToolTip("Put the window's selection, with the picture settings as they are now, in this "
                             "clip's place in the list. A file exported earlier is kept")
        a_replace.setEnabled(one and clicked.status not in (QUEUED, RUNNING))
        a_note = m.addAction("Note…")
        a_note.setToolTip("What is seen or heard in the selected clips: their caption in a dataset export")
        a_again = m.addAction("Export again")
        a_again.setEnabled(any(e.status in (DONE, FAILED) for e in sel))
        a_frames = m.addAction("Export frames as PNG")
        a_frames.setToolTip("Every frame of the selected clips as PNGs, a folder each, with each clip's own "
                            "picture settings; the clips' export status stays as it is")
        a_dataset = m.addAction("Export as dataset…")
        a_dataset.setToolTip("The selected clips as numbered MP4s, each with its note in a caption file, for training "
                             "a video model; the clips' export status stays as it is")
        a_sound = m.addAction("Save sound as WAV")
        a_sound.setToolTip("The sound of each selected clip as a WAV file in the output folder" if self.has_sound
                           else "This video has no sound")
        a_sound.setEnabled(self.has_sound)
        a_remove = m.addAction("Remove")
        a_remove.setEnabled(any(e.status != RUNNING for e in sel))
        chosen = m.exec(self.tree.viewport().mapToGlobal(pos))
        m.deleteLater()   # (its parent, the panel, would keep every menu ever opened)
        if chosen is a_go:
            if clicked is not None:
                self.goRequested.emit(clicked)
        elif chosen is a_load:
            self.loadRequested.emit(clicked)
        elif chosen is a_replace:
            self.replaceRequested.emit(clicked)
        elif chosen is a_again:
            self.resetRequested.emit(sel)
        elif chosen is a_frames:
            self.framesRequested.emit(sel)
        elif chosen is a_note:
            self.noteRequested.emit(sel)
        elif chosen is a_dataset:
            self.datasetRequested.emit(sel)
        elif chosen is a_sound:
            self.soundRequested.emit(sel)
        elif chosen is a_remove:
            self.removeRequested.emit(sel)
