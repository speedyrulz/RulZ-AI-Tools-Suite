"""The training photos behind the "memorized" finding: which photo the probes above the copy limit were closest to, how
often, what the trainer says about it, and where that photo is on this PC.

Everything a run folder says is untrusted text. A path from a run is only ever read as words (its file name and its
dataset's name); the one kind that is looked at on disk is the run's own dataset folder, and only after unsafe() passed
it. It is only listed (walked) or served from when it lies in a folder the user scanned, saved or
gave. A photo is found by file name inside such a folder and served under a random id (Served). Nothing here writes
into, moves or deletes anything in a dataset folder. Photo names are the user's own: nothing here goes to Ask AI.
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
import secrets
import threading
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from . import bridge, diagnose, jsonstore, settings, thumbs
from .advisor import _NOT_NAMES
from .dataset_scan import IMAGE_EXTS

log = logging.getLogger("rulz_optimizer")

SKIP_DIRS = {".rulz_cache", "excluded_by_look"}  # never trained on (the trainer's pictures.SKIP_DIRS)
CROPS = {"face_crop": "face crop", "bust_crop": "head and shoulders crop"}  # "path#crop" keys of the loss watch
MAX_FILES = 100_000  # files looked through in one folder before giving up on being sure
MAX_LOSS_FILE = 20 * 1024 * 1024
# What a vast.ai push adds to a dataset name that was taken. A letter is required: 8 digits are read as a date.
_DIGEST = re.compile(r"_(?=\d*[a-f])[0-9a-f]{8}$")
# Words that say nothing about whose photos a folder holds: a name made of these alone is never matched by name
GENERIC_WORDS = _NOT_NAMES | frozenset((
    "source selected final women men girls boys male female lady guy child children kid kids adult persons characters "
    "subjects reg regularization regularisation class sample samples copy backup export edit control v px x k mp "
    "ohwx sks zwx token trigger subj selfie bodyshot background outfit smile casual pose candid headshot half waist "
    "up ups front back side profile angle sharp hi hd hires highres lowres male female extra more mix mixed original "
    "edited upscaled val validation eval heldout holdout shot").split())

LOSS_WORDS = {
    "new": "not judged yet",
    "healthy": "learning as usual",
    "easy": "low loss and still going down",
    "exhausted": "low loss that stopped going down",
    "suspect": "higher loss than most photos",
    "stuck": "high loss that does not go down",
    "excluded": "left out of training by the trainer",
}


# What the run says ----------------------------------------------------------------------------------------------------

@dataclass
class Photo:
    name: str  # the file name ('' when the path holds none)
    source: str  # the path as the run wrote it: only compared as text
    dataset: str  # the dataset's name ('' unknown)
    racer: str  # the race row, '' outside a race
    steps: list[int] = field(default_factory=list)
    own: list[str] = field(default_factory=list)  # the run's config paths of that dataset, as written
    shared_name: bool = False  # the run has two datasets of this name (or names only a vast.ai suffix tells apart)
    named: bool = False  # the photo's path itself names one of the run's dataset folders (own holds just that one)
    key: str = ""  # what the folder the user gives is kept under
    common_name: bool = False  # the dataset's name does not say whose it is: never matched by name
    partners: list[tuple[str, float | None]] = field(default_factory=list)  # near-duplicates the trainer listed
    loss: list[str] = field(default_factory=list)  # the loss watch's results, in words


@dataclass
class Report:
    photos: list[Photo] = field(default_factory=list)
    measured: bool = False  # the copy check ran on some probe after step 0
    over: int = 0  # probes above the copy limit
    unnamed: int = 0  # of them, without a photo's path
    pairs: str = "absent"  # 'absent' | 'full' | 'partial'
    listed: int = 0
    count: int = 0
    loss: str = "absent"  # 'absent' | 'ok' | 'race' | 'unreadable'
    root: Path | None = None  # the trainer folder the run's relative dataset paths start from, None when not known


def _parts(text: str) -> list[str]:
    return [p for p in text.replace("\\", "/").split("/") if p not in ("", ".")]


def file_name(path: str) -> str:
    """The last part of a path written on any system; '' when it is no usable file name."""
    name = re.split(r"[\\/]", path)[-1]
    return "" if name in ("", ".", "..") or "\0" in name else name


def dataset_name(folder: str) -> str:
    """The name of a dataset folder as a run writes it: without the digest a vast.ai push may add to a folder under
    datasets/. A folder on this PC keeps its own name (local_name)."""
    parts = _parts(folder)
    if len(parts) > 1 and parts[-2] == "datasets":
        return _DIGEST.sub("", parts[-1])
    return parts[-1] if parts else ""


def local_name(folder: str) -> str:
    parts = _parts(folder)
    return parts[-1] if parts else ""


def common_name(name: str) -> bool:
    """Is every word of a folder name a generic one? Digits, brackets and separators are no words."""
    return all({word, word.removesuffix("s"), word.removesuffix("es")} & GENERIC_WORDS
               for word in re.findall(r"[^\W\d_]+", name.casefold()))


def _relative(folder: str) -> bool:
    return not folder.startswith(("/", "\\")) and not re.match(r"[A-Za-z]:", folder)


def _trainer_root(run_path: Path) -> Path | None:
    """The trainer folder of a local run, which lies under <trainer>/output/. None when that cannot be known."""
    try:
        for folder in Path(os.path.abspath(run_path)).parents:  # links kept: output may be one to another drive
            if os.path.normcase(folder.name) == "output" and bridge.is_trainer_root(folder.parent):
                return folder.parent
    except (OSError, ValueError):
        pass
    return None


def _placed(folder: str, root: Path | None) -> str:
    """A dataset folder of a config as a full path: a relative one starts in the trainer folder (the trainer runs
    there), never in this process's current directory. '' when it cannot be placed."""
    if not _relative(folder):
        return folder
    parts = _parts(folder)
    return str(root.joinpath(*parts)) if root and parts and ".." not in parts else ""


def _config_folders(cfg: dict) -> tuple[list[str], list[str]]:
    """(the dataset folders a config names, the regularisation folder), as written."""
    entries = cfg.get("datasets")
    paths = [d.get("path") if isinstance(d, dict) else d for d in entries] if isinstance(entries, list) else []
    paths = [p.strip() for p in paths if isinstance(p, str) and p.strip()]
    if not paths and isinstance(cfg.get("dataset_dir"), str) and cfg["dataset_dir"].strip():
        paths = [cfg["dataset_dir"].strip()]
    reg = cfg.get("reg_dir")
    return list(dict.fromkeys(paths)), [reg.strip()] if isinstance(reg, str) and reg.strip() else []


def _holds(folder: str, photo: list[str]) -> int:
    """How long the match of a config's folder in a photo's path parts is, 0 for none. A relative folder may stand
    anywhere in the path (the trainer may have written it in full)."""
    parts = _parts(folder)
    n = len(parts)
    if not n or n >= len(photo):
        return 0
    if not _relative(folder):
        return n if photo[:n] == parts else 0
    return n if any(photo[i:i + n] == parts for i in range(len(photo) - n)) else 0


def _place(photo: Photo, datasets: list[str], others: list[str]) -> None:
    """Which dataset a photo is of."""
    parts = _parts(photo.source)
    best = max(datasets + others, key=lambda f: _holds(f, parts), default=None)
    if best is not None and _holds(best, parts):
        photo.dataset = dataset_name(best)
    elif "datasets" in parts[:-2]:
        photo.dataset = dataset_name("datasets/" + parts[len(parts) - parts[::-1].index("datasets")])
    elif len(parts) > 1:
        photo.dataset = dataset_name("/".join(parts[:-1]))
    photo.own = [f for f in datasets if dataset_name(f) == photo.dataset]
    photo.named = best in photo.own and _holds(best, parts) > 0
    if photo.named:  # the folder the path itself names
        photo.own = [best]
    photo.shared_name = len({tuple(_parts(f)) for f in datasets + others if dataset_name(f) == photo.dataset}) > 1


def _pairs(status: dict, report: Report) -> list[tuple[str, str, float | None]]:
    data = status.get("near_duplicates") if isinstance(status, dict) else None
    if not isinstance(data, dict) or not isinstance(data.get("pairs"), list):
        return []
    out = []
    for pair in data["pairs"]:
        if isinstance(pair, list) and len(pair) >= 2 and all(isinstance(n, str) for n in pair[:2]):
            score = pair[2] if len(pair) > 2 else None
            if not isinstance(score, (int, float)) or not -1 <= score <= 1.01:  # a cosine
                score = None
            out.append((file_name(pair[0]), file_name(pair[1]), score))
    count = data.get("count")
    count = count if isinstance(count, int) and not isinstance(count, bool) else len(out)
    report.listed, report.count = len(out), max(count, len(out))
    report.pairs = "partial" if report.count > report.listed else "full"
    return out


def _loss_text(key: str, stat: dict) -> str:
    """One entry of per_image_loss.json in words, no more than the trainer says."""
    crop = next((word for tail, word in CROPS.items() if key.endswith("#" + tail)), "")
    verdict = stat.get("verdict")
    text = LOSS_WORDS.get(verdict, "no result the app knows") if isinstance(verdict, str) else "no result recorded"
    history = stat.get("history")
    last = history[-1] if isinstance(history, list) and history else None
    if isinstance(last, (int, float)) and not isinstance(last, bool) and 0 <= last < 1000:
        text += f" (recent loss {last:.2f} times what is usual at the same noise level)"
    return f"Loss watch{f', {crop}' if crop else ''}: {text}."


def _loss_results(run, photos: list[Photo], report: Report) -> None:
    if any(p.racer for p in run.probes):  # every row of a race writes the same file
        report.loss = "race"
        return
    path = Path(run.path) / "per_image_loss.json"
    try:
        if not path.is_file():
            return
        if path.stat().st_size > MAX_LOSS_FILE:
            raise ValueError("too large")
        images = json.loads(path.read_text(encoding="utf-8", errors="replace"))["images"]
        if not isinstance(images, dict):
            raise ValueError("no images")
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        report.loss = "unreadable"
        return
    report.loss = "ok"
    by_path: dict[tuple, list[str]] = {}
    for key, stat in images.items():
        stem, sep, tail = key.rpartition("#")
        photo = stem if sep and tail in CROPS else key
        if isinstance(stat, dict):
            by_path.setdefault(tuple(_parts(photo)), []).append(_loss_text(key, stat))
    for p in photos:
        p.loss = by_path.get(tuple(_parts(p.source)), [])


def build(run) -> Report:
    """The photos of the probes above the copy limit, most often first. A race: the winner's probes, or every row's
    while there is no winner, each under its name (as the findings are). Blocking (reads per_image_loss.json)."""
    report = Report()
    racers = {p.racer for p in run.probes if p.racer}
    if racers:
        winner = (run.race or {}).get("winner")
        rows = [(name, diagnose._racer_run(run, name, racers))
                for name in ([winner] if winner in racers else sorted(racers))]
    else:
        rows = [("", run)]
    found: dict[tuple[str, str], Photo] = {}
    for racer, row in rows:
        for point in row.probes:
            report.measured = report.measured or (point.step > 0 and point.copy is not None)
            if not diagnose.is_copying(row, point):  # never step 0
                continue
            report.over += 1
            name = file_name(point.copy_of)
            if not name:
                report.unnamed += 1
                continue
            photo = found.setdefault((racer, point.copy_of), Photo(name, point.copy_of, "", racer))
            photo.steps.append(point.step)
    report.photos = sorted(found.values(), key=lambda p: (p.racer, -len(p.steps), p.name))
    if not report.photos:
        return report
    datasets, others = _config_folders(run.config)
    if any(map(_relative, datasets)):
        report.root = _trainer_root(run.path)
    pairs = _pairs(run.status, report)
    for photo in report.photos:
        photo.steps.sort()
        _place(photo, datasets, others)
        photo.common_name = common_name(photo.dataset)
        # a common name is another person's too: its folder is kept for this run only
        photo.key = f"{photo.dataset} @ {run.path}" if photo.common_name else photo.dataset
        photo.partners = [(b if a == photo.name else a, score) for a, b, score in pairs if photo.name in (a, b)]
    _loss_results(run, report.photos, report)
    return report


# Folders on this PC ---------------------------------------------------------------------------------------------------

REFUSED_NETWORK = "Network and device paths are not read."
REFUSED_PARTIAL = "Give the full path of a folder, without '..'."


def _drive_is_remote(letter: str) -> bool:
    """Is a Windows drive letter a mapped network drive?"""
    try:
        import ctypes

        return ctypes.windll.kernel32.GetDriveTypeW(f"{letter}:\\") == 4  # DRIVE_REMOTE
    except (AttributeError, OSError, ValueError):
        return False


def unsafe(text: str, windows: bool | None = None) -> str:
    """Why a path must not be looked at, '' when it may. Judged by its text alone, before any filesystem call."""
    windows = settings.IS_WINDOWS if windows is None else windows
    if not text or "\0" in text:
        return REFUSED_PARTIAL
    if (len(text) > 1 and text[0] in "\\/" and text[1] in "\\/") or text.startswith("\\??\\"):
        return REFUSED_NETWORK  # \\server, //server, \\.\ and \\?\
    if ".." in re.split(r"[\\/]", text):
        return REFUSED_PARTIAL
    if windows:
        drive = re.match(r"([A-Za-z]):[\\/]", text)
        if not drive:
            return REFUSED_PARTIAL
        return REFUSED_NETWORK if _drive_is_remote(drive.group(1)) else ""
    return "" if text.startswith("/") else REFUSED_PARTIAL


def open_folder(text: str) -> tuple[Path | None, str]:
    """(the resolved folder, '') for a folder that may be looked in, else (None, why not). Blocking."""
    if why := unsafe(text):
        return None, why
    try:
        folder = Path(text).resolve()
        if why := unsafe(str(folder)):  # a link to a share
            return None, why
        if not folder.is_dir():
            return None, "That folder was not found."
    except (OSError, ValueError, RuntimeError):
        return None, "That folder could not be read."
    return folder, ""


def _parse_entry(value: object) -> str | None:
    return value if isinstance(value, str) and not unsafe(value) else None


picked_store = jsonstore.Store(lambda: settings.config_dir() / "photo_folders.json", _parse_entry)


def keep_folder(key: str, text: str) -> str:
    """Keep the folder the user gave under a photo's key (its dataset's name), or forget it (empty text). Returns why
    it was refused, '' when done. Blocking."""
    text = text.strip().strip('"').strip("'")
    if text:
        text = str(settings.expand(text))
        folder, why = open_folder(text)
        if folder is None:
            return why
    try:
        picked_store.change(lambda data: data.__setitem__(key, text) if text else data.pop(key, None))
    except OSError as e:
        return f"Could not save the folder: {e}"
    return ""


# Finding the files ----------------------------------------------------------------------------------------------------

@dataclass
class Found:
    # 'found' | 'no_folder' | 'unlisted' | 'common' | 'not_found' | 'twice' | 'outside' | 'incomplete' | 'shared'
    state: str
    path: Path | None = None
    folder: Path | None = None  # the allowed folder the file lies in
    unplaced: bool = False  # 'no_folder', but the run's relative path could not be placed: it may well be on this PC


def _walk(folder: Path) -> tuple[dict[str, list[Path]], bool]:
    """({file name: its places}, whether every file was looked at)."""
    names: dict[str, list[Path]] = {}
    complete, seen = True, 0

    def failed(_exc: OSError) -> None:
        nonlocal complete
        complete = False

    for root, dirs, files in os.walk(folder, onerror=failed):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS]
        for name in files:
            names.setdefault(os.path.normcase(name), []).append(Path(root) / name)
        seen += len(files)
        if seen > MAX_FILES:
            return names, False
    return names, complete


def _inside(path: Path, folder: Path) -> Path | None:
    """The file behind path when it is an image inside folder (links followed), else None."""
    try:
        target = path.resolve()
        target.relative_to(folder)
        if target.suffix.lower() not in IMAGE_EXTS or not target.is_file():
            return None
    except (OSError, ValueError, RuntimeError):
        return None
    return target


def _look(name: str, folders: list[Path], walked: dict) -> Found | None:
    """The photo in these folders, None when none of them holds the name."""
    places: dict[str, tuple[Path, Path]] = {}
    complete = True
    for folder in folders:
        if folder not in walked:
            walked[folder] = _walk(folder)
        names, whole = walked[folder]
        complete = complete and whole
        for path in names.get(os.path.normcase(name), []):
            places.setdefault(os.path.normcase(str(path)), (path, folder))
    if len(places) > 1:
        return Found("twice")
    if not complete:
        return Found("incomplete")
    if not places:
        return None
    (path, folder), = places.values()
    target = _inside(path, folder)
    return Found("outside") if target is None else Found("found", target, folder)


def locate(report: Report, known: list[str], picked: dict[str, str]) -> list[Found]:
    """Where each photo of the report is, in its order. Only folders scanned or saved here (known) or given by the
    user (picked) are looked in. The run's own dataset folder comes first, when it lies in one of those; then the folder
    the user gave for that dataset; then (only when the run's own folder is not on this PC) known folders that carry the
    dataset's name, unless it is a common one. With two datasets of one name only the run's own folder can tell them
    apart. A relative folder of the run is read from its trainer folder (report.root). Blocking."""
    walked: dict = {}
    opened: dict[str, Path | None] = {}

    def folders(texts: list[str]) -> list[Path]:
        out = []
        for text in texts:
            if text not in opened:
                opened[text] = open_folder(text)[0]
            if opened[text] is not None and opened[text] not in out:
                out.append(opened[text])
        return out

    allowed = folders(known + list(picked.values()))
    results = []
    for photo in report.photos:
        placed = [_placed(t, report.root) for t in photo.own]
        here = folders(placed)  # named by the run: looked at only as far as "is it here"
        own = [f for f in here if any(f.is_relative_to(a) for a in allowed)]
        result = _look(photo.name, own, walked) if own else None
        looked = bool(own)
        if not photo.shared_name and photo.dataset and (result is None or result.state != "found"):
            by_name = [] if here or photo.common_name else [
                t for t in known if os.path.normcase(local_name(t)) == os.path.normcase(photo.dataset)]
            for texts in ([picked[photo.key]] if photo.key in picked else [], by_name):
                if tier := folders(texts):
                    looked = True
                    if other := _look(photo.name, tier, walked):
                        result = other
                        break
        if photo.shared_name and not photo.named:  # which folder is meant cannot be told
            missing = "shared"
        elif looked:
            missing = "not_found"
        else:
            missing = "unlisted" if here else "common" if photo.common_name and photo.dataset else "no_folder"
        results.append(result or Found(missing, unplaced=missing == "no_folder" and "" in placed))
    return results


# Serving --------------------------------------------------------------------------------------------------------------

_served: dict[str, tuple[Path, Path]] = {}  # random id -> (the file, the folder it must lie in)
_served_lock = threading.Lock()


class Served:
    """The pictures one page shows. drop() ends their ids (another run is opened, or the list is drawn again)."""

    def __init__(self) -> None:
        self.ids: list[str] = []

    def add(self, path: Path, folder: Path) -> str:
        key = secrets.token_urlsafe(16)
        with _served_lock:
            _served[key] = (path, folder)
        self.ids.append(key)
        return key

    def drop(self) -> None:
        with _served_lock:
            for key in self.ids:
                _served.pop(key, None)
        self.ids = []


def picture(key: str) -> bytes | None:
    """The small copy of the photo under an id, None for an unknown id or a file that may not or cannot be shown. The
    copy carries none of the file's metadata. Blocking."""
    entry = _served.get(key)
    target = _inside(*entry) if entry else None
    if target is None or unsafe(str(target)):
        return None
    try:
        with thumbs._decoding, Image.open(target) as im:
            thumbs.turn_upright(im)
            alpha = im.mode in ("RGBA", "LA") or "transparency" in im.info
            small = im.convert("RGBA" if alpha else "RGB")
            small.thumbnail((thumbs.MAX_WIDTH, thumbs.HEIGHT), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            small.save(out, "WEBP", quality=85, exif=b"")
    except Exception:  # noqa: BLE001  Pillow raises many kinds for a damaged file
        log.debug("no picture for %s", target, exc_info=True)
        return None
    return out.getvalue()
