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

from ..prep.store import fields_to_prepare, song_in_dataset, wanted_fields
from ..runsettings import scan_dataset, song_edits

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
STEMS_LABEL = "Stems (vocals and instrumental)"
LYRICS_VOCALS_LABEL = "Lyrics from the vocal stem"
DUPLICATES_LABEL = "Find duplicates"
TIMING_LABEL = "Time lyric lines (for section crops)"
STEMS_DIR = ".rulz_stems"  # `rulzmusic.prep.stems.STEMS_DIR`, used when that module is not there
STEM_LABELS = {"vocals": "Vocals", "instrumental": "Instrumental"}
STATE_WORDS = {"starting": "Starting", "downloading": "Downloading", "analysing": "Analysing",
               "separating": "Separating", "transcribing": "Transcribing", "timing": "Timing lyrics", "captioning": "Captioning",
               "comparing": "Comparing"}


def default_form() -> dict[str, Any]:
    return {"lyrics": True, "captions": True, "analysis": True, "lyrics_source": "auto",
            "stems": False, "lyrics_vocals": False, "duplicates": False,
            "timing": False}


def downloads_note() -> str:
    """The downloads note with the separator and the CLAP model added (their sizes when those modules are there)."""
    parts = []
    for module, name, use in (("stems", "HTDemucs", "stems"), ("duplicates", "the CLAP music model", "duplicates")):
        try:
            mod = importlib.import_module(f"rulzmusic.prep.{module}")
            size = int(getattr(mod, "SEPARATOR_DOWNLOAD_MB" if module == "stems" else "CLAP_DOWNLOAD_MB"))
            parts.append(f"{name} about {size} MB (for {use})")
        except Exception:  # noqa: BLE001  (the module or its size constant is not there: say it without a size)
            parts.append(f"{name} (for {use})")
    return f"{DOWNLOADS_NOTE} Also {parts[0]} and {parts[1]}."


def _module(name: str) -> Any | None:
    try:
        return importlib.import_module(f"rulzmusic.prep.{name}")
    except Exception:  # noqa: BLE001
        return None


def stems_dir(dataset: str | Path) -> Path:
    mod = _module("stems")
    return Path(dataset) / str(getattr(mod, "STEMS_DIR", STEMS_DIR))


def stem_files(dataset: str | Path, audio: str | Path) -> dict[str, Path]:
    """`{"vocals": path, "instrumental": path}` when the song's stems are current, else an empty dict."""
    mod = _module("stems")
    if mod is None:
        return {}
    try:
        if not mod.stems_current(Path(dataset), Path(audio)):
            return {}
        return {name: Path(mod.stem_path(Path(dataset), Path(audio), name)) for name in STEM_LABELS}
    except Exception:  # noqa: BLE001
        return {}


def _quiet_stems(dataset: str | Path, audio: str | Path) -> bool:
    """Current stems that Prepare makes again (`stems.quiet_mono_stems`: too quiet, from a mono song)."""
    mod = _module("stems")
    try:
        return mod is not None and bool(mod.quiet_mono_stems(dataset, audio))
    except Exception:  # noqa: BLE001
        return False


def duplicate_pairs(dataset: str | Path) -> tuple[bool, list[dict]]:
    """`(checked, pairs)`: whether a duplicate report exists, and its pairs that are not dismissed and whose songs both
    still exist (`{"a": rel, "b": rel, "score": float}`, best first). Nothing found or readable gives `(False, [])`."""
    mod = _module("duplicates")
    if mod is None:
        return False, []
    try:
        report = mod.load_report(Path(dataset))
        return bool(report.get("updated")), [dict(p) for p in mod.visible_pairs(report)]
    except Exception:  # noqa: BLE001
        return False, []


def duplicates_unchecked(dataset: str | Path) -> list[str]:
    """The songs the last duplicate check could not compare (the report is incomplete without them)."""
    mod = _module("duplicates")
    if mod is None:
        return []
    try:
        return list(mod.load_report(Path(dataset)).get("unchecked") or [])
    except Exception:  # noqa: BLE001
        return []


def dismiss_duplicate(dataset: str | Path, a: str, b: str) -> None:
    mod = _module("duplicates")
    if mod is None:
        raise RuntimeError("The duplicate finder is not available.")
    mod.dismiss_pair(Path(dataset), a, b)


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
    if not (form.get("lyrics") or form.get("captions") or form.get("analysis") or form.get("stems")
            or form.get("duplicates") or form.get("timing")):
        raise ValueError("Choose what to generate: lyrics, captions, BPM and key, stems, lyric timings or duplicates.")
    source = form.get("lyrics_source") or "auto"
    if source not in LYRICS_SOURCES:
        raise ValueError(f"unknown lyrics source {source!r}")
    args = ["--lyrics", source if form.get("lyrics") else "none",
            "--captions", "acestep" if form.get("captions") else "none",
            "--analysis" if form.get("analysis") else "--no-analysis"]
    if form.get("stems"):
        args.append("--stems")
    if form.get("lyrics") and form.get("lyrics_vocals"):
        args += ["--lyrics-from", "vocals"]
    if form.get("duplicates"):
        args.append("--duplicates")
    if form.get("timing"):
        args.append("--timing")
    if form.get("timing") and form.get("lyrics_vocals") and "--lyrics-from" not in args:
        args += ["--lyrics-from", "vocals"]  # timing reads the vocal stem too
    for rel in only or []:
        args.append(f"--only={rel}")  # "=" so that a name starting with "-" is still a value
    if redo:
        args.append("--redo")
    if hf_cache_dir.strip():
        args += ["--hf-cache-dir", hf_cache_dir.strip()]
    return args


def utc_stamp(now: datetime | None = None) -> str:
    return (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")


def _needs_timing(dataset: str | Path, audio: Path) -> bool:
    """A song whose sidecar lyrics are sung and have no lyric timings yet."""
    timing = _module("timing")
    if timing is None:
        return False
    try:
        from ..runsettings import read_sidecars

        return bool(timing.needs_timing(dataset, audio, read_sidecars(audio).get("lyrics") or ""))
    except Exception:  # noqa: BLE001  (an unreadable sidecar is the health check's business)
        return False


def missing_count(rows: list[dict], form: dict[str, Any] | None = None, dataset: str | Path | None = None) -> int:
    """Songs "Prepare missing only" would work on: no `.rulz_prep` record, a record of other audio (size or modification
    time changed), or any field the form asks for that is missing or failed (the job uses the same rule); also, when
    ticked, a song without current stems, a song that needs lyrics from a vocal stem it does not have yet, and (with
    the `dataset` folder given) a song without a cached embedding or with stems the job makes again (_quiet_stems).
    With every embedding cached but no duplicate report yet, the count is 1: the job still has the report to write."""
    form = form or default_form()
    wanted = wanted_fields(bool(form.get("lyrics")), bool(form.get("captions")), bool(form.get("analysis")))
    dup = None
    if form.get("duplicates") and dataset is not None:
        dup = _module("duplicates")
    count = 0
    for r in rows:
        audio = Path(r["path"])
        need = fields_to_prepare(r.get("prep"), audio, wanted)
        missing = bool(need)
        if form.get("stems") and not missing:
            missing = not r.get("stems") or (dataset is not None and _quiet_stems(dataset, audio))
        if form.get("lyrics") and form.get("lyrics_vocals") and need & {"lyrics", "language"} and not r.get("stems"):
            missing = True
        if form.get("timing") and dataset is not None and not missing:
            missing = _needs_timing(dataset, audio)
        if dup is not None and not missing:
            try:
                missing = dup.cached_embedding(Path(dataset), audio) is None
            except Exception:  # noqa: BLE001
                missing = False
        count += 1 if missing else 0
    if dup is not None and rows and count == 0:
        try:
            placed = [song_in_dataset(dataset, r["path"]) for r in rows]  # a linked song keeps its place in the dataset
            rels = [song.relative_to(root).as_posix() for root, song in placed]
            current = dup.report_current(Path(dataset), rels)
        except Exception:  # noqa: BLE001
            current = True
        if not current:  # songs added, removed or changed since the report, or some could not be compared
            return 1
    return count


def run_form(form: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """The Prepare card's choices for a queued run: what this run trains on is added (stems, lyric timings), what it
    has no use for is left out (lyrics for Stable Audio 3, the duplicate report)."""
    model = cfg.get("model") or {}
    out = {**default_form(), **form, "duplicates": False}
    if cfg.get("family") == "stableaudio3":
        out.update(lyrics=False, timing=False)
    elif model.get("section_crops"):
        out["timing"] = True
    if model.get("audio_source") == "instrumental":
        out["stems"] = True
    return out


def unprepared(dataset: str | Path, form: dict[str, Any], exclude: list[str] | None = None) -> list[str]:
    """The songs a finished preparation with these choices did not get done, each with what is missing: "a.mp3
    (caption)". The job itself ends as done when single songs failed. Songs the run leaves out do not count
    (`exclude`: its config's list; None: the dataset file's)."""
    wanted = wanted_fields(bool(form.get("lyrics")), bool(form.get("captions")), bool(form.get("analysis")))
    excluded, _ = song_edits(dataset, exclude, {})
    out = []
    for audio in scan_dataset(dataset):
        if audio.relative_to(dataset).as_posix() in excluded:
            continue
        need = fields_to_prepare(safe_load(dataset, audio), audio, wanted)
        missing = [FIELD_LABELS.get(f, f) for f in sorted(need)]
        if form.get("stems") and (not stem_files(dataset, audio) or _quiet_stems(dataset, audio)):
            missing.append("stems")
        if form.get("timing") and _needs_timing(dataset, audio):
            missing.append("lyric timings")
        if missing:
            out.append(f"{audio.name} ({', '.join(missing)})")
    return out


def stem_stamp(dataset: str | Path, audio: str | Path) -> tuple | None:
    """None when the song has no current stems, else the size and modification time of both stem files: it changes
    whenever the stems are written again, so an open song knows to rebuild its players."""
    files = stem_files(dataset, audio)
    if not files:
        return None
    try:
        out: list[int] = []
        for name in STEM_LABELS:
            st = files[name].stat()
            out += [st.st_size, st.st_mtime_ns]
        return tuple(out)
    except (OSError, KeyError):
        return None


def progress_text(status: dict | None, state_word: str = "") -> str:
    """"Separating: 3 of 10 songs". Without a word, the one of the status file's state (all the prepare job's states,
    separating and comparing included)."""
    if not state_word:
        state_word = STATE_WORDS.get(str((status or {}).get("state") or ""), "")
    if not status:
        return state_word
    step, steps = int(status.get("step") or 0), int(status.get("steps") or 0)
    return f"{state_word}: {step} of {steps} songs" if steps else state_word
