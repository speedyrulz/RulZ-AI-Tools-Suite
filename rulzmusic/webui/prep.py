"""Dataset preparation, the WebUI side: the `.rulz_prep` records as the page needs them, the prep job's options.

No NiceGUI in here, so it can be tested on its own. The records and the Accept / Dismiss / reviewed calls belong to
`rulzmusic.prepare` (the contract in `_research/m3-contract.md`); they are looked up when used, so the WebUI still
starts, with no badges and no suggestions, when that module is missing or cannot be imported.
"""
from __future__ import annotations

import importlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..prep.store import fields_to_prepare, wanted_fields

FIELDS = ("caption", "lyrics", "bpm", "keyscale")  # the fields the page shows and edits
FIELD_LABELS = {"caption": "caption", "lyrics": "lyrics", "bpm": "BPM", "keyscale": "key"}
LYRICS_SOURCES = {
    "auto": "Automatic (the measured default)",
    "acestep": "ACE-Step transcriber",
    "whisper": "Whisper large-v3",
}
SOURCE_NAMES = {"acestep": "ACE-Step transcriber", "acestep-captioner": "ACE-Step captioner", "whisper": "Whisper large-v3",
                "lrclib": "lrclib.net", "beat_this": "beat tracker", "librosa": "beat tracker", "chroma": "key detector"}
LRCLIB_LABEL = "Look up lyrics on lrclib.net: sends each song's artist and title to that public service"
DOWNLOADS_NOTE = ("The first time, models are downloaded: the ACE-Step transcriber and captioner about 22 GB each, "
                  "Whisper large-v3 about 3 GB.")


def default_form() -> dict[str, Any]:
    return {"lyrics": True, "captions": True, "analysis": True, "lyrics_source": "auto"}


def backend() -> Any | None:
    """`rulzmusic.prepare`, or None when it is not there or fails to import."""
    try:
        return importlib.import_module("rulzmusic.prepare")
    except Exception:  # noqa: BLE001  (a missing module and a missing dependency look the same to the page)
        return None


def safe_load(dataset: str | Path, audio: str | Path) -> dict | None:
    """The song's `.rulz_prep` record, None when it has none or it cannot be read."""
    mod = backend()
    if mod is None:
        return None
    try:
        rec = mod.load_prep(Path(dataset), Path(audio))
    except Exception:  # noqa: BLE001
        return None
    return rec if isinstance(rec, dict) else None


def resolve(dataset: str | Path, audio: str | Path, field: str, action: str) -> None:
    """Accept or dismiss a suggestion (`rulzmusic.prepare.resolve_field`)."""
    if action not in ("accept", "dismiss"):
        raise ValueError(f"unknown action {action!r}")
    mod = backend()
    if mod is None:
        raise RuntimeError("The prepare module is not available.")
    mod.resolve_field(Path(dataset), Path(audio), field, action)


def mark_reviewed(dataset: str | Path, audio: str | Path, field: str) -> None:
    mod = backend()
    if mod is None:
        raise RuntimeError("The prepare module is not available.")
    mod.mark_reviewed(Path(dataset), Path(audio), field)


def field_info(record: dict | None, field: str) -> dict | None:
    fields = record.get("fields") if isinstance(record, dict) else None
    info = fields.get(field) if isinstance(fields, dict) else None
    return info if isinstance(info, dict) else None


def needs_read(record: dict | None) -> list[str]:
    """Fields the prep step wrote that came from a model or a transcript and that the user has not read through."""
    out = []
    for field in FIELDS:
        info = field_info(record, field)
        if info and info.get("status") == "written" and info.get("flag") and not info.get("reviewed"):
            out.append(field)
    return out


def suggestions(record: dict | None) -> list[str]:
    """Fields with a suggestion waiting for Accept or Dismiss."""
    return [f for f in FIELDS if (field_info(record, f) or {}).get("status") == "suggested"]


def source_text(info: dict) -> str:
    source = str(info.get("source") or "")
    return SOURCE_NAMES.get(source, source) or "the prepare step"


def build_args(form: dict[str, Any], *, only: list[str] | None = None, redo: bool = False,
               hf_cache_dir: str = "") -> list[str]:
    """The options of `python -m rulzmusic.prepare` for the Prepare card's choices. ValueError when nothing is chosen."""
    if not (form.get("lyrics") or form.get("captions") or form.get("analysis")):
        raise ValueError("Choose what to generate: lyrics, captions, or BPM and key.")
    source = form.get("lyrics_source") or "auto"
    if source not in LYRICS_SOURCES:
        raise ValueError(f"unknown lyrics source {source!r}")
    args = ["--lyrics", source if form.get("lyrics") else "none",
            "--captions", "acestep" if form.get("captions") else "none",
            "--analysis" if form.get("analysis") else "--no-analysis"]
    for rel in only or []:
        args.append(f"--only={rel}")  # "=" so that a name starting with "-" is still a value
    if redo:
        args.append("--redo")
    if hf_cache_dir.strip():
        args += ["--hf-cache-dir", hf_cache_dir.strip()]
    return args


def utc_stamp(now: datetime | None = None) -> str:
    return (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")


def missing_count(rows: list[dict], form: dict[str, Any] | None = None) -> int:
    """Songs "Prepare missing only" would work on: no `.rulz_prep` record, a record of other audio (size or modification
    time changed), or any field the form asks for that is missing or failed. The job uses the same rule."""
    form = form or default_form()
    wanted = wanted_fields(bool(form.get("lyrics")), bool(form.get("captions")), bool(form.get("analysis")))
    return sum(1 for r in rows if fields_to_prepare(r.get("prep"), Path(r["path"]), wanted))


def progress_text(status: dict | None, state_word: str) -> str:
    if not status:
        return state_word
    step, steps = int(status.get("step") or 0), int(status.get("steps") or 0)
    return f"{state_word}: {step} of {steps} songs" if steps else state_word
