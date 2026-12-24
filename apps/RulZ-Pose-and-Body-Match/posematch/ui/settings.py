"""The app's settings, saved as ``settings.json`` in the data folder.

The caller gives the data folder; this module never looks for the default one. A missing,
broken or wrong-typed file never raises: each bad field falls back to its default and a
warning says so. Fields this version does not know are kept and written back on save, so
settings of a newer app survive.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from datetime import datetime, timezone
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from posematch.option_names import FACING_GROUPS, FACINGS, PARTS

SETTINGS_NAME = "settings.json"
THEMES = ("dark", "light")
LOOKS = ("old", "new")  # the compact look of 0.1, and the new look (a preview until 1.0.0)
PAGE_SIZE_DEFAULT = 90
# "Similar": how alike results must be to share a tile; higher means more alike. The start value
# is GROUP_LIMIT of library/grouping.py, which needs numpy and so is not imported here.
GROUP_LIMIT_DEFAULT = 85
GROUP_LIMIT_MIN, GROUP_LIMIT_MAX = 50, 100
# Written only when they differ from these, so an untouched choice stays out of the file.
_OMIT_WHEN = {
    "ui": "old", "page_size": PAGE_SIZE_DEFAULT, "facing_wanted": None, "ignore_parts": [],
    "show_facings": [], "legs_in_frame": False, "arms_in_frame": False, "min_limbs": 0,
    "check_new_files": True, "check_everyone": False, "save_flipped": True,
    "group_similar": False, "group_limit": GROUP_LIMIT_DEFAULT,
    "batch_top_n": 3,
}


@dataclass
class Settings:
    theme: str = "dark"
    engine: str = "nlf-l"
    device: str = "auto"  # a card name, "cpu", or "auto": the RTX 4060 Ti if present, else the first NVIDIA card
    idle_minutes: int = 5
    last_library: str | None = None
    pose_weight: int = 50
    facing_weight: int = 50
    allow_mirror: bool = True
    min_score: int = 0
    top_n: int = 200
    save_to_dir: str | None = None
    ui: str = "old"  # which look opens: "old" or "new" (Try the new UI / Back to the old UI)
    page_size: int = PAGE_SIZE_DEFAULT  # the new look's page size, in percent (75 to 110, 5% steps)
    # Search options (query_options and library.view): the defaults change nothing.
    facing_wanted: str | None = None  # a key of query_options.FACINGS; None: the input's own
    ignore_parts: list[str] = field(default_factory=list)  # body parts left out, sorted
    show_facings: list[str] = field(default_factory=list)  # facing groups shown; empty: all
    legs_in_frame: bool = False
    arms_in_frame: bool = False
    min_limbs: int = 0
    check_new_files: bool = True  # count new and changed images of the chosen library
    check_everyone: bool = False  # rank a picture by the best matching person in it, not the main one
    save_flipped: bool = True  # "Save N copies" saves the mirrored matches flipped
    group_similar: bool = False  # nearly equal results share a tile
    group_limit: int = GROUP_LIMIT_DEFAULT
    batch_top_n: int = 3  # matches kept per image of a batch (1 to 10)
    # Fields of a newer app, kept as they were read. Not a setting.
    extra: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _int_in(low: int, high: int):
    def check(value: Any) -> int:
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if not _is_int(value):
            raise ValueError("must be a whole number")
        if not low <= value <= high:
            raise ValueError(f"must be from {low} to {high}")
        return value

    return check


def _one_of(choices: tuple[str, ...]):
    def check(value: Any) -> str:
        if not isinstance(value, str) or value not in choices:
            raise ValueError("must be one of " + ", ".join(choices))
        return value

    return check


def _name(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("must be a non-empty text")
    return value.strip()


def _bool(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError("must be true or false")
    return value


def _page_size(value: Any) -> int:
    value = _int_in(75, 110)(value)
    if value % 5:
        raise ValueError("must be a step of 5")
    return value


def _text_or_none(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("must be a text or null")
    return value


def _facing_wanted(value: Any) -> str | None:
    return None if value is None else _one_of(tuple(FACINGS))(value)


def _names_from(choices: tuple[str, ...]):
    def check(value: Any) -> list[str]:
        if not isinstance(value, list) or not all(isinstance(v, str) and v in choices for v in value):
            raise ValueError("must be a list of " + ", ".join(choices))
        return sorted(set(value))

    return check


def _ignore_parts(value: Any) -> list[str]:
    value = _names_from(PARTS)(value)
    if {"arms", "legs"} <= set(value):
        raise ValueError("cannot leave out both arms and legs")
    return value


# One checker per field: returns the value or raises ValueError.
_CHECKS = {
    "theme": _one_of(THEMES),
    "engine": _name,
    "device": _name,
    "idle_minutes": _int_in(1, 1440),
    "last_library": _text_or_none,
    "pose_weight": _int_in(0, 100),
    "facing_weight": _int_in(0, 100),
    "allow_mirror": _bool,
    "min_score": _int_in(0, 100),
    "top_n": _int_in(1, 100000),
    "save_to_dir": _text_or_none,
    "ui": _one_of(LOOKS),
    "page_size": _page_size,
    "facing_wanted": _facing_wanted,
    "ignore_parts": _ignore_parts,
    "show_facings": _names_from(FACING_GROUPS),
    "legs_in_frame": _bool,
    "arms_in_frame": _bool,
    "min_limbs": _int_in(0, 10),
    "check_new_files": _bool,
    "check_everyone": _bool,
    "save_flipped": _bool,
    "group_similar": _bool,
    "group_limit": _int_in(GROUP_LIMIT_MIN, GROUP_LIMIT_MAX),
    "batch_top_n": _int_in(1, 10),
}

_KNOWN = tuple(f.name for f in fields(Settings) if f.name != "extra")


def settings_path(data_dir: str | os.PathLike) -> Path:
    return Path(data_dir) / SETTINGS_NAME


def from_mapping(raw: Any) -> tuple[Settings, list[str]]:
    """Build settings from decoded JSON. Returns the settings and a list of warnings."""
    settings = Settings()
    warnings: list[str] = []
    if not isinstance(raw, dict):
        warnings.append("settings file is not a JSON object; using the defaults")
        return settings, warnings
    for name in _KNOWN:
        if name not in raw:
            continue
        try:
            setattr(settings, name, _CHECKS[name](raw[name]))
        except ValueError as exc:
            warnings.append(f"setting '{name}' {exc}; using {getattr(settings, name)!r}")
    if settings.pose_weight == 0 and settings.facing_weight == 0:
        settings.pose_weight, settings.facing_weight = Settings().pose_weight, Settings().facing_weight
        warnings.append("settings 'pose_weight' and 'facing_weight' are both 0, so nothing would count; "
                        f"using {settings.pose_weight!r} and {settings.facing_weight!r}")
    settings.extra = {key: value for key, value in raw.items() if key not in _KNOWN}
    return settings, warnings


def load(data_dir: str | os.PathLike) -> tuple[Settings, list[str]]:
    """Read ``settings.json`` from ``data_dir``. Never raises."""
    path = settings_path(data_dir)
    try:
        text = _read_with_retry(path)  # a BOM (Notepad adds one) is fine
    except FileNotFoundError:
        return Settings(), []
    except UnicodeDecodeError as exc:
        return Settings(), [f"could not read {SETTINGS_NAME} ({exc}); using the defaults"
                            + _set_aside(path)]
    except OSError as exc:  # e.g. briefly locked: the file may be fine, so it is not moved
        return Settings(), [f"could not read {SETTINGS_NAME} ({exc}); using the defaults"]
    try:
        raw = json.loads(text)
    except (ValueError, RecursionError) as exc:  # (RecursionError: nested too deep)
        return Settings(), [f"{SETTINGS_NAME} is not valid JSON ({exc}); using the defaults"
                            + _set_aside(path)]
    return from_mapping(raw)


def _read_with_retry(path: Path, tries: int = 6, delay: float = 0.1) -> str:
    """Read the file as UTF-8 (BOM allowed), tried again for about half a second on
    PermissionError: an antivirus scanner may hold it open for a moment, and giving up at once
    would start the app on the defaults and let the next save replace the user's file."""
    for attempt in range(tries):
        try:
            return path.read_text(encoding="utf-8-sig")
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(delay)
    raise AssertionError("unreachable")


def _set_aside(path: Path) -> str:
    """Move a settings file that cannot be read to ``settings.json.corrupt-<UTC time>`` so the next
    save does not overwrite it. Returns the sentence for the warning. Never raises."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    try:
        n = 0
        while True:
            target = path.with_name(f"{path.name}.corrupt-{stamp}" + (f"-{n}" if n else ""))
            if not target.exists():  # never overwrite an earlier copy
                os.rename(path, target)
                return f"; the unreadable file was kept as {target}"
            n += 1
    except OSError as exc:
        return f"; it could not be set aside ({exc}) and the next save will replace it"


def to_mapping(settings: Settings) -> dict[str, Any]:
    data = dict(settings.extra)
    for name in _KNOWN:
        value = getattr(settings, name)
        if name in _OMIT_WHEN and value == _OMIT_WHEN[name]:
            data.pop(name, None)
            continue
        data[name] = value
    return data


def _replace_with_retry(src: str, dst: Path, tries: int = 6, delay: float = 0.1) -> None:
    """``os.replace``, tried again for about half a second on PermissionError: on Windows an
    antivirus scanner or another program may briefly hold the file open."""
    for attempt in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(delay)


def save(settings: Settings, data_dir: str | os.PathLike) -> Path:
    """Write ``settings.json`` atomically: a temp file in the same folder, then ``os.replace``.
    On failure the old file stays as it was and no temp file is left behind."""
    folder = Path(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = settings_path(folder)
    text = json.dumps(to_mapping(settings), indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=SETTINGS_NAME + ".", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return path
