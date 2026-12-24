"""Dataset folder helpers for the WebUI: the song table, sidecar editing, the rights file, the cache size estimate.

Sidecars are read by `rulzmusic.runsettings.read_sidecars`; the files written here are the ones it reads (see the contract):
`<name>.caption.txt` and `<name>.lyrics.txt`, UTF-8 without a byte order mark, LF line endings, next to the audio.
Nothing is written unless a caller asks for it (the Dataset page's Save button).
"""
from __future__ import annotations

import importlib
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Iterable

from ..prep import textlength
from ..prep.store import atomic_write, dataset_lock
from ..runsettings import AUDIO_EXTS, _read_text, read_sidecars, scan_dataset
from . import prep
from .audio import duration_seconds

RIGHTS_FILE = ".rulz_dataset.json"
RIGHTS_SOURCES = {
    "own": "Own work",
    "licensed": "Licensed",
    "public-domain": "Public domain",
    "other": "Other",
}
CACHE_MB_PER_MINUTE = 1.6  # latents (an estimate)
CACHE_MB_PER_SONG = 3.0  # text conditioning (an estimate)


def song_row(audio: Path, root: Path) -> dict[str, Any]:
    """One row of the song table."""
    side = read_sidecars(audio)
    record = prep.safe_load(root, audio)
    return {
        "prep": record, "read": prep.needs_read(record), "suggested": prep.suggestions(record),
        "stems": prep.stem_stamp(root, audio),  # None, or a stamp of the current stem files (changes on a rewrite)
        "path": str(audio),
        "rel": audio.relative_to(root).as_posix(),
        "duration": duration_seconds(audio),
        "caption": side.get("caption", ""),
        "lyrics": side.get("lyrics", ""),
        "has_caption": bool(side.get("caption")),
        "has_lyrics": bool(str(side.get("lyrics", "")).strip()),
        "bpm": side.get("bpm", ""),
        "keyscale": side.get("keyscale", ""),
        "tag": side.get("custom_tag", ""),
    }


def load_songs(folder: str | Path) -> list[dict[str, Any]]:
    """Every song of the folder (hidden files and folders skipped by scan_dataset) as a table row."""
    root = Path(folder)
    return [song_row(p, root) for p in scan_dataset(root)]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    seconds = sum(float(r.get("duration") or 0.0) for r in rows)
    return {
        "songs": len(rows),
        "seconds": seconds,
        "minutes": seconds / 60.0,
        "with_lyrics": sum(1 for r in rows if r.get("has_lyrics")),
        "with_captions": sum(1 for r in rows if r.get("has_caption")),
    }


def estimate_cache_bytes(minutes: float, songs: int) -> int:
    """About 1.6 MB per minute of audio (latents) plus 3 MB per song (text conditioning). An estimate."""
    return int((max(minutes, 0.0) * CACHE_MB_PER_MINUTE + max(songs, 0) * CACHE_MB_PER_SONG) * 1024 * 1024)


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} GB"  # pragma: no cover


def fmt_clock(seconds: float) -> str:
    seconds = max(0, int(round(seconds or 0)))
    return f"{seconds // 60}:{seconds % 60:02d}"


# ----------------------------------------------------------------------------------------------------------------
# Sidecars
# ----------------------------------------------------------------------------------------------------------------

def sidecar_paths(audio: Path) -> tuple[Path, Path]:
    """`<name>.caption.txt` and `<name>.lyrics.txt`, named the way read_sidecars finds them."""
    base = str(audio.with_suffix(""))
    return Path(base + ".caption.txt"), Path(base + ".lyrics.txt")


def normalize_text(text: str) -> str:
    """LF line endings, no trailing blank lines (read_sidecars strips them on reading anyway)."""
    return (text or "").replace("\r\n", "\n").replace("\r", "\n").strip("\n").rstrip()


def _write_text_atomic(path: Path, text: str) -> None:
    """UTF-8, no byte order mark, LF: written as bytes because `write_text` turns LF into CRLF on Windows."""
    atomic_write(path, normalize_text(text).encode("utf-8") + (b"\n" if normalize_text(text) else b""))


def _song_inside(audio: str | Path, root: str | Path) -> tuple[Path, Path]:
    """The song and its dataset folder as absolute paths; ValueError for a song outside the folder. A song that is a
    symbolic link keeps its own place: its texts go next to the link, where the trainer reads them."""
    song, folder = Path(os.path.abspath(audio)), Path(os.path.abspath(root))
    if not song.is_relative_to(folder):  # the same folder written in two ways
        song, folder = song.resolve(), folder.resolve()
        song.relative_to(folder)
    return song, folder


def save_sidecars(audio: str | Path, root: str | Path, caption: str, lyrics: str,
                  only: Iterable[str] | None = None) -> list[Path]:
    """Write the caption and lyrics files of one song, only the ones whose text changed, and only inside `root`.
    A missing file is not created for an empty text. Returns the paths written. `only` names the fields to touch
    (`"caption"`, `"lyrics"`): the page passes the ones the user edited, so the other file, which the prepare job may
    have written meanwhile, is never replaced by the editor's older text.

    Limit of the trainer's reader: an empty caption file is ignored and the JSON sidecar's caption is used instead,
    so clearing a caption that also sits in `<name>.json` does not stick. An empty lyrics file does win."""
    audio, root = _song_inside(audio, root)
    if audio.suffix.lower() not in AUDIO_EXTS or not audio.is_file():
        raise FileNotFoundError(str(audio))
    written = []
    wanted = None if only is None else set(only)
    with dataset_lock(root):
        for name, path, text in zip(("caption", "lyrics"), sidecar_paths(audio), (caption, lyrics)):
            if wanted is not None and name not in wanted:
                continue
            new = normalize_text(text)
            old = _read_text(path)  # the trainer's own reader: UTF-16 and cp1252 files compare as the trainer sees them
            if old is not None:
                old = normalize_text(old)
            if old is None and not new:
                continue
            if old == new:
                continue
            _write_text_atomic(path, new)
            written.append(path)
    return written


# ----------------------------------------------------------------------------------------------------------------
# Rights
# ----------------------------------------------------------------------------------------------------------------

def read_rights(folder: str | Path) -> dict[str, str]:
    """`{"source", "note"}` from `<dataset>/.rulz_dataset.json`; source "unknown" when it is not there."""
    try:
        data = json.loads((Path(folder) / RIGHTS_FILE).read_text(encoding="utf-8-sig"))
        rights = data.get("rights") if isinstance(data, dict) else None
    except (OSError, ValueError):
        rights = None
    if not isinstance(rights, dict):
        return {"source": "unknown", "note": ""}
    source = rights.get("source")
    return {"source": source if source in RIGHTS_SOURCES else "unknown", "note": str(rights.get("note") or "")}


def dataset_file_data(folder: str | Path, again: str) -> dict:
    """What `.rulz_dataset.json` holds, {} without one. A file that exists but is not a JSON object is refused
    (ValueError) rather than replaced: it may hold something the owner wants."""
    path = Path(folder) / RIGHTS_FILE
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(_read_text(path) or "{}")
    except ValueError as e:
        raise ValueError(f"{path} is not valid JSON ({e}); fix or delete it, then {again}") from e
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} is not a JSON object; fix or delete it, then {again}")
    return loaded


def dataset_file_bytes(data: dict) -> bytes:
    return json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")


def _update_dataset_file(folder: str | Path, mutate: Callable[[dict], None], again: str) -> Path:
    """Change `.rulz_dataset.json`, keeping any other keys the file has (see dataset_file_data)."""
    path = Path(folder) / RIGHTS_FILE
    with dataset_lock(folder):  # the read-modify-write must not interleave with another key's write (lost update)
        data = dataset_file_data(folder, again)
        mutate(data)
        atomic_write(path, dataset_file_bytes(data))
    return path


def save_rights(folder: str | Path, source: str, note: str) -> Path:
    """Write the rights into `.rulz_dataset.json`, keeping any other keys the file has (see _update_dataset_file)."""
    if source not in RIGHTS_SOURCES:
        raise ValueError(f"rights source must be one of {', '.join(RIGHTS_SOURCES)}")
    return _update_dataset_file(folder, lambda d: d.__setitem__("rights", {"source": source, "note": (note or "").strip()}),
                                "save the rights again")


def read_lrclib(folder: str | Path) -> bool:
    """Whether this dataset opted in to lyrics lookups on lrclib.net (`"lrclib": true`; off when missing or unreadable)."""
    try:
        data = json.loads((Path(folder) / RIGHTS_FILE).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("lrclib") is True


def save_lrclib(folder: str | Path, enabled: bool) -> Path:
    """Write `"lrclib": true|false` into `.rulz_dataset.json`, keeping the other keys; a malformed file is refused."""
    return _update_dataset_file(folder, lambda d: d.__setitem__("lrclib", bool(enabled)), "try again")


def read_trigger(folder: str | Path) -> str:
    """The trigger word set for this dataset (`"trigger"`; webui.bulkedit writes it), "" when it has none."""
    try:
        word = dataset_file_data(folder, "try again").get("trigger")
    except (OSError, ValueError):
        return ""
    return word if isinstance(word, str) else ""


def read_held_out(folder: str | Path, songs: Iterable[str] | None = None) -> tuple[list[str], bool]:
    """`(held_out, automatic)`: the dataset's held-out songs (relative POSIX paths). When `.rulz_dataset.json` has a
    `"held_out"` list, those songs (ignoring paths that no longer exist) are returned with `automatic=False`;
    otherwise `rulzmusic.probes.choose_held_out` is used (`automatic=True`) and nothing is written.
    `songs`: the folder's songs (relative POSIX paths) when the caller has just listed them."""
    root = Path(folder)
    try:
        data = json.loads((root / RIGHTS_FILE).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        data = None
    raw = data.get("held_out") if isinstance(data, dict) else None
    if isinstance(raw, list) and all(isinstance(p, str) for p in raw):
        if songs is None:
            songs = [p.relative_to(root).as_posix() for p in scan_dataset(root)] if root.is_dir() else []
        existing = set(songs)
        cleaned = [p.replace("\\", "/").strip() for p in raw if p.strip()]
        return [p for p in dict.fromkeys(cleaned) if p in existing], False
    try:
        mod = importlib.import_module("rulzmusic.probes")
        picked = [str(p).replace("\\", "/").strip() for p in mod.choose_held_out(root)]
    except Exception:  # noqa: BLE001
        picked = []
    return list(dict.fromkeys(picked)), True


def write_held_out(folder: str | Path, held_out: Iterable[str]) -> Path:
    """Write `"held_out": [...]` into `.rulz_dataset.json`, keeping any other keys; a malformed file is refused."""
    if isinstance(held_out, (str, bytes)) or not isinstance(held_out, Iterable):
        raise ValueError("held_out must be a list of relative song paths")
    items = list(dict.fromkeys(str(p).replace("\\", "/").strip() for p in held_out if str(p).strip()))
    return _update_dataset_file(folder, lambda d: d.__setitem__("held_out", items), "try again")


def health_long_seconds(form: dict | None) -> float:
    """How much of a song the chosen family encodes, for the health check's "long" note: ACE-Step 1.5 encodes the
    first 240 s; Stable Audio 3 crops from the whole song (0: no note)."""
    family = str((form or {}).get("family") or "acestep15")
    if family == "acestep15":
        from ..families.acestep15.settings import AceStepSettings
        return float(AceStepSettings.cache_max_seconds)
    return 0.0


def health_text_check(form: dict | None, hf_cache_dir: str = ""):
    """The health check's test for captions and lyrics too long for the chosen family, with the Train page's settings;
    None for a family without a known limit (YuE2, HeartMuLa)."""
    form = form or {}
    family = str(form.get("family") or "acestep15")
    if family not in textlength.FAMILIES:
        return None
    try:
        max_seconds = float(form.get("max_seconds") or 30.0)
    except (TypeError, ValueError):
        max_seconds = 30.0
    return textlength.TextCheck(family, variant=str(form.get("variant") or ""), hf_cache_dir=hf_cache_dir,
                                audio_source=str(form.get("audio_source") or "mix"),
                                section_crops=bool(form.get("section_crops")), max_seconds=max_seconds)


def meta_path(audio: Path) -> Path:
    return Path(str(audio.with_suffix("")) + ".json")


def parse_bpm(text: Any) -> int | float | None:
    """A BPM typed in the page: None for empty, else a number from 20 to 400 (ValueError otherwise)."""
    raw = str(text if text is not None else "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("BPM must be a number, like 120") from None
    if not 20 <= value <= 400:
        raise ValueError("BPM must be between 20 and 400")
    return int(value) if value == int(value) else round(value, 2)


def save_meta(audio: str | Path, root: str | Path, bpm: Any, keyscale: str,
              only: Iterable[str] | None = None) -> list[str]:
    """Write BPM and key into `<name>.json`, keeping every other key; only keys whose value changed are touched. An
    empty value removes the key. A JSON file that is not an object is refused. Returns the keys written. `only` names
    the keys to touch (`"bpm"`, `"keyscale"`): the page passes the ones the user edited."""
    audio, root = _song_inside(audio, root)
    if audio.suffix.lower() not in AUDIO_EXTS or not audio.is_file():
        raise FileNotFoundError(str(audio))
    wanted = {"bpm": parse_bpm(bpm), "keyscale": (keyscale or "").strip() or None}
    if only is not None:
        wanted = {k: v for k, v in wanted.items() if k in set(only)}
    path = meta_path(audio)
    with dataset_lock(root):
        data: dict = {}
        if path.is_file():
            try:
                loaded = json.loads(_read_text(path) or "{}")
            except ValueError as e:
                raise ValueError(f"{path.name} is not valid JSON ({e}); fix or delete it first") from e
            if not isinstance(loaded, dict):
                raise ValueError(f"{path.name} is not a JSON object; fix or delete it first")
            data = loaded
        changed = []
        for key, value in wanted.items():
            if value is None:
                if data.get(key) not in (None, ""):
                    del data[key]
                    changed.append(key)
            elif data.get(key) != value:
                data[key] = value
                changed.append(key)
        if changed:
            atomic_write(path, (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return changed


def folder_title(folder: str | Path) -> str:
    """A run name suggestion from a dataset folder's name."""
    name = Path(str(folder).rstrip("/\\")).name
    if re.fullmatch(r"[A-Za-z]:", name):  # a bare drive ("D:/"), whichever system reads the path
        name = ""
    name = re.sub(r"\s+", "-", name.strip())
    return re.sub(r"[^A-Za-z0-9._-]", "", name).strip(".-_")[:64] or "my-style"
