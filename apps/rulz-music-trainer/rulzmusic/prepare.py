"""Prepare a dataset: write the sidecars ACE-Step trains on, without ever overwriting the user's own.

    python -m rulzmusic.prepare <dataset> [--job-dir DIR] [--lyrics auto|acestep|whisper|none]
        [--captions acestep|none] [--analysis | --no-analysis] [--only <relative path> ...] [--redo]
        [--stems] [--lyrics-from mix|vocals] [--duplicates] [--precision bf16|nf4] [--device cuda|cuda:N|cpu]
        [--hf-cache-dir DIR]

For every song it produces lyrics (with section tags) and their language, a caption, BPM, key and duration:
- lyrics and language: a transcriber (`acestep` or `whisper`); when the dataset opted in (`"lrclib": true` in
  `<dataset>/.rulz_dataset.json`) lrclib's lyrics replace the transcript if they match it (`LRCLIB_MIN_SCORE`);
- caption: ACE-Step's captioner;
- BPM, key, duration: detectors, never a model;
- optional (`--stems`): vocal and instrumental stems in `<dataset>/.rulz_stems/` (HTDemucs). The transcriber can read
  the vocal stem instead of the mix (`--lyrics-from vocals`) and training can use the instrumental;
- optional (`--timing`): when each lyric line is sung (Whisper's timed transcript aligned to the song's lyrics), in
  `<dataset>/.rulz_prep/<cache name>.timing.json`, for ACE-Step's section crops (`rulzmusic.prep.timing`);
- optional (`--duplicates`): CLAP embeddings of every song and a report of near-identical pairs in
  `<dataset>/.rulz_prep/duplicates.json`. Nothing is deleted.

Never overwrite: a value is written to the song's sidecar only when the sidecar (or that JSON key) does not exist yet.
Otherwise it is stored as a suggestion for the Dataset page (Accept / Dismiss), or as `kept` when it equals the user's
value. What was done is kept per song in `<dataset>/.rulz_prep/<cache name>.json` (schema version 1, see
`_research/m3-contract.md`).

Models run one at a time over all songs (separator, transcriber, captioner, duplicate embedder), each freed before the
next one is loaded. With `--job-dir` the job writes `status.json` (states starting, downloading, analysing, separating,
transcribing, timing, captioning, comparing, done / stopped / failed; `step` / `steps` count songs within the state) and stops between songs when `STOP` appears there.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import importlib
import json
import logging
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np

from .common import machine
from .status import StatusWriter, stop_requested
from .prep import DEFAULT_LYRICS_FROM
from .prep.omni import has_words
from .prep.store import (ANALYSIS_FIELDS, CAPTION_FIELDS, LYRICS_FIELDS, STORE_DIR, atomic_write as _atomic_write,
                         dataset_lock, fields_to_prepare, json_bytes, record_is_current, song_in_dataset, temp_name,
                         wanted_fields)
from .runsettings import AUDIO_EXTS, _cache_name, _read_text, scan_dataset

log = logging.getLogger("rulzmusic")

STORE_VERSION = 1
DATASET_FILE = ".rulz_dataset.json"
LRCLIB_MIN_SCORE = 0.5  # lrclib's lyrics are used only when at least this much of the transcript's words are in them
NF4_BELOW_GIB = 23.0  # a "24 GB" card reports about 23.5 GiB: it gets bf16; smaller cards get nf4
LYRICS_CHOICES = ("auto", "acestep", "whisper", "none")
CAPTION_CHOICES = ("acestep", "none")
PRECISION_CHOICES = ("bf16", "nf4")
LYRICS_FROM_CHOICES = ("mix", "vocals")

FIELDS = ("lyrics", "language", "caption", "bpm", "keyscale", "duration")
TEXT_FILES = {"lyrics": (".lyrics.txt", ".lyrics"), "caption": (".caption.txt",)}  # the first one is written
STATUSES = ("written", "suggested", "accepted", "dismissed", "kept", "failed")
INSTRUMENTAL = "[Instrumental]"

CAPTIONER_REPO = "ACE-Step/acestep-captioner"
TRANSCRIBER_REPOS = {"acestep": "ACE-Step/acestep-transcriber", "whisper": "openai/whisper-large-v3"}
DOWNLOAD_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "*.tiktoken"]


# ----------------------------------------------------------------------------------------------------------------
# Seams (replaced in tests)
# ----------------------------------------------------------------------------------------------------------------

def get_lrclib():
    return importlib.import_module("rulzmusic.prep.lrclib")


def get_sections():
    return importlib.import_module("rulzmusic.prep.sections")


def get_analysis():
    return importlib.import_module("rulzmusic.prep.analysis")


def get_timing():
    return importlib.import_module("rulzmusic.prep.timing")


def get_stems():
    return importlib.import_module("rulzmusic.prep.stems")


def get_duplicates():
    return importlib.import_module("rulzmusic.prep.duplicates")


def default_transcriber() -> str:
    try:
        return str(getattr(importlib.import_module("rulzmusic.prep"), "DEFAULT_TRANSCRIBER"))
    except (ImportError, AttributeError):
        return "acestep"


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    """Mono float32 samples and the sample rate. soundfile first, PyAV for what libsndfile cannot read."""
    try:
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return np.ascontiguousarray(data.mean(axis=1)), int(sr)
    except Exception as first:  # m4a / aac / opus, or an mp3 older libsndfile cannot decode
        try:
            import av

            parts = []
            with av.open(str(path)) as container:
                stream = container.streams.audio[0]
                sr = int(stream.rate or stream.codec_context.sample_rate)
                resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
                for frame in container.decode(stream):
                    parts += [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
            if not parts:
                raise ValueError("no audio decoded")
            return np.concatenate(parts).astype(np.float32), sr
        except Exception as second:
            raise RuntimeError(f"cannot read {path.name}: {first}; {second}") from second


def gpu_memory_bytes(device: str) -> int | None:
    """Total memory of the CUDA device the job will use, None for the CPU or when CUDA is not available."""
    import torch

    if not device.startswith("cuda") or not torch.cuda.is_available():
        return None
    index = int(device.split(":", 1)[1]) if ":" in device else torch.cuda.current_device()
    return int(torch.cuda.get_device_properties(index).total_memory)


def download_model(repo: str, cache_dir: str | None, patterns: list[str] | None = None) -> str:
    """The local folder of a Hugging Face repository (the weights are downloaded the first time)."""
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=repo, cache_dir=cache_dir or None, allow_patterns=patterns or DOWNLOAD_PATTERNS)


class _WhisperAdapter:
    """Gives `WhisperTranscriber` the same `.transcribe(wave, sr) -> {"language", "lyrics"}` as the Omni one."""

    def __init__(self, model_path: str, device: str) -> None:
        from .prep.whisper import WhisperTranscriber

        self.model = WhisperTranscriber(model_path, device)

    def transcribe(self, wave: np.ndarray, sr: int) -> dict[str, Any]:
        from .prep.omni import resample

        sections = get_sections()
        out = self.model.transcribe(resample(wave, sr, 16000))
        chunks, _dropped = sections.clean_segments(list(out.get("chunks") or []))
        self.last_chunks = chunks  # what `chunks` gives for the same audio, so the timing stage need not hear it again
        lyrics = sections.collapse_loops(sections.heuristic_sections(chunks)).strip() if chunks else ""
        return {"language": out.get("language") or None, "lyrics": lyrics or INSTRUMENTAL}

    def chunks(self, wave: np.ndarray, sr: int) -> list[tuple[float, float, str]]:
        """The transcript's timed chunks (start, end, text), hallucinations dropped."""
        from .prep.omni import resample

        out = self.model.transcribe(resample(wave, sr, 16000))
        return get_sections().clean_segments(list(out.get("chunks") or []))[0]

    def close(self) -> None:
        self.model.close()


def load_transcriber(kind: str, model_path: str, device: str, precision: str):
    if kind == "whisper":
        return _WhisperAdapter(model_path, device)
    from .prep.omni import AceStepTranscriber

    return AceStepTranscriber(model_path, device, precision)


def load_captioner(model_path: str, device: str, precision: str):
    from .prep.omni import AceStepCaptioner

    return AceStepCaptioner(model_path, device, precision)


def resolve_precision(precision: str | None, device: str) -> str:
    """`bf16` or `nf4`: what was asked, else nf4 on a CUDA card under 24 GB and bf16 otherwise."""
    if precision:
        if precision not in PRECISION_CHOICES:
            raise ValueError(f"precision must be one of {', '.join(PRECISION_CHOICES)}")
        return precision
    memory = gpu_memory_bytes(device)
    return "nf4" if memory is not None and memory < NF4_BELOW_GIB * 1024 ** 3 else "bf16"


# ----------------------------------------------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------------------------------------------

def _normalize_text(text: str) -> str:
    return (text or "").replace("\r\n", "\n").replace("\r", "\n").strip("\n").rstrip()


def _file_identity(path: Path) -> tuple[int, int] | None:
    """(size, mtime_ns), None when the file cannot be read."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns


def _paths(dataset: str | Path, audio: str | Path) -> tuple[Path, Path]:
    return song_in_dataset(dataset, audio)


def prep_path(dataset: str | Path, audio: str | Path) -> Path:
    """`<dataset>/.rulz_prep/<cache name>.json` of a song."""
    root, song = _paths(dataset, audio)
    return root / STORE_DIR / (_cache_name(song, root)[:-3] + ".json")


def _sidecar_base(audio: Path) -> str:
    return str(audio.with_suffix(""))  # "song.v2.wav" has "song.v2.json"


def json_sidecar(audio: Path) -> Path:
    return Path(_sidecar_base(audio) + ".json")


def _read_json_sidecar(audio: Path) -> tuple[bool, dict | None]:
    """`(exists, content)`; content is None when the file is not valid JSON or not an object."""
    path = json_sidecar(audio)
    if not path.is_file():
        return False, {}
    raw = _read_text(path)
    if raw is None or not raw.strip():  # an empty file is the user's, not `{}`: leave it alone
        return True, None
    try:
        data = json.loads(raw)
    except ValueError:
        return True, None
    return True, data if isinstance(data, dict) else None


def existing_value(audio: Path, field: str) -> tuple[bool, Any, bool]:
    """What the user already has for a field: `(exists, value, writable)`. `exists` is true when the sidecar file or the
    JSON key is there at all (an empty value counts: it is the user's). `writable` is false when the value would have
    to go into a JSON file that cannot be merged (not an object)."""
    if field in TEXT_FILES:
        for ending in TEXT_FILES[field]:
            path = Path(_sidecar_base(audio) + ending)
            if path.is_file():
                return True, _read_text(path), True
    exists, data = _read_json_sidecar(audio)
    if data is None:  # unreadable JSON: it may hold the value, so assume it does; never touch the file
        return True, None, field in TEXT_FILES
    if field in data:
        return True, data[field], True
    return False, None, True


def _equal(field: str, mine: Any, theirs: Any) -> bool:
    if theirs is None:
        return False
    if field in TEXT_FILES:
        return _normalize_text(str(mine)) == _normalize_text(str(theirs))
    if field in ("bpm", "duration"):
        try:
            return abs(float(mine) - float(theirs)) <= (0.5 if field == "bpm" else 1.0)
        except (TypeError, ValueError):
            return False
    return str(mine).strip().lower() == str(theirs).strip().lower()


def _create_exclusively(path: Path, payload: bytes) -> bool:
    """Create `path` with `payload` only if it does not exist: the content goes to a temp file that is hard-linked to the
    final name (the name appears complete or not at all, and an existing file is never replaced). Where the file system
    has no hard links, the name is created with O_EXCL and written into. False when the file already exists."""
    tmp = temp_name(path)
    try:
        tmp.write_bytes(payload)
        try:
            os.link(tmp, path)
            return True
        except FileExistsError:
            return False
        except OSError:
            pass  # no hard links here
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        return True
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def write_value(audio: Path, field: str, value: Any, *, only_if_missing: bool = False) -> bool:
    """Write one value into the sidecar (the caller has decided it may). Text goes into `<name>.<field>.txt`, the rest
    is merged into `<name>.json` keeping every other key. With `only_if_missing` nothing is replaced: a text file that
    exists, or a JSON key that is there, is left alone and False is returned (call it inside `dataset_lock`)."""
    if field in TEXT_FILES:
        path = Path(_sidecar_base(audio) + TEXT_FILES[field][0])
        text = _normalize_text(str(value))
        payload = text.encode("utf-8") + (b"\n" if text else b"")
        if only_if_missing:
            return _create_exclusively(path, payload)
        _atomic_write(path, payload)
        return True
    exists, data = _read_json_sidecar(audio)
    if data is None:
        raise ValueError(f"{json_sidecar(audio).name} is not a JSON object; fix or delete it first")
    if only_if_missing and field in data:
        return False
    data[field] = value
    _atomic_write(json_sidecar(audio), json_bytes(data, indent=2) + b"\n")
    return True


def lrclib_opted_in(dataset: str | Path) -> bool:
    """True only when `<dataset>/.rulz_dataset.json` is an object with `"lrclib": true` (anything else is off)."""
    try:
        data = json.loads(_read_text(Path(dataset) / DATASET_FILE) or "{}")
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("lrclib") is True


# ----------------------------------------------------------------------------------------------------------------
# The store: <dataset>/.rulz_prep/<cache name>.json
# ----------------------------------------------------------------------------------------------------------------

def load_prep(dataset: str | Path, audio: str | Path) -> dict | None:
    """A song's prep record, or None when there is none (or it is unreadable or of another version)."""
    try:
        data = json.loads(prep_path(dataset, audio).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("version") != STORE_VERSION or not isinstance(data.get("fields"), dict):
        return None
    data.setdefault("notes", [])
    return data


def save_prep(dataset: str | Path, audio: str | Path, record: dict) -> Path:
    """Write a whole record (a new one). Code that changes a record that may already exist reloads it inside
    `dataset_lock` and changes only its own fields (`PrepJob._save`, `resolve_field`, `mark_reviewed`)."""
    root, _song = _paths(dataset, audio)
    path = prep_path(dataset, audio)
    with dataset_lock(root):
        record["prepared"] = time.time()
        _atomic_write(path, json_bytes(record, indent=2))
    return path


def _new_record(dataset: Path, audio: Path) -> dict:
    stat = audio.stat()
    return {"version": STORE_VERSION, "audio": audio.relative_to(dataset).as_posix(), "audio_size": stat.st_size,
            "audio_mtime_ns": stat.st_mtime_ns, "prepared": time.time(), "fields": {}, "notes": []}


_is_current = record_is_current


def _set_note(record: dict, key: str, text: str | None) -> None:
    """Replace the notes starting with `key:` by `text` (None: just drop them)."""
    record["notes"] = [n for n in record.get("notes", []) if not n.startswith(key + ":")]
    if text:
        record["notes"].append(f"{key}: {text}")


def _is_made(entry: Any) -> bool:
    return isinstance(entry, dict) and entry.get("status") != "failed"


def _unread_entries(record: dict | None) -> dict[str, dict]:
    """The entries of text a model wrote into the sidecars and nobody has read yet. A field that was not made again since
    (the audio changed, or it failed) has its entry under the record's `previous` key."""
    fields = (record or {}).get("fields") or {}
    previous = (record or {}).get("previous")
    entries = {**(previous if isinstance(previous, dict) else {}), **{k: e for k, e in fields.items() if _is_made(e)}}
    return {k: e for k, e in entries.items()
            if isinstance(e, dict) and e.get("status") == "written" and e.get("flag") and not e.get("reviewed")}


def _keep_unread(record: dict, unread: dict[str, dict]) -> None:
    """Carry the `unread` entries of the record this one replaces along, for the fields it has not made itself."""
    record.pop("previous", None)
    waiting = {k: e for k, e in unread.items() if not _is_made(record["fields"].get(k))}
    if waiting:
        record["previous"] = waiting


def apply_value(dataset: Path, audio: Path, record: dict, field: str, value: Any, source: str, flag: bool) -> str:
    """Store a generated value under the never-overwrite rule and return its status: `written` (nothing was there),
    `kept` (the user's value equals it) or `suggested` (the user has another value). Text that an earlier run wrote and
    nobody has read yet (see `_unread_entries`) is not the user's: when it comes out the same it stays `written`, with
    its flag. The check and the write happen inside the dataset lock and the write creates the
    file only if it is still missing, so a sidecar that appeared in between is never replaced: the value becomes a
    suggestion."""
    with dataset_lock(dataset):
        exists, mine, writable = existing_value(audio, field)
        status = ""
        if not exists:
            if write_value(audio, field, value, only_if_missing=True):
                status = "written"
            else:  # it appeared since the check: look again, now it is the user's
                exists, mine, writable = existing_value(audio, field)
        if not status:
            status = "kept" if writable and _equal(field, value, mine) else "suggested"
            if status == "kept" and flag:
                old = _unread_entries(load_prep(dataset, audio)).get(field)
                if old and _equal(field, old.get("value"), mine):
                    status = "written"
    record["fields"][field] = {"value": value, "source": source,
                               "flag": bool(flag) and status != "kept", "status": status}
    return status


def resolve_field(dataset: str | Path, audio: str | Path, field: str, action: str) -> dict:
    """The user's answer to a suggestion. `accept` writes the suggested value into the sidecar, over the user's own
    (they asked for it) and marks the field accepted and reviewed; `dismiss` marks it dismissed (it is not suggested
    again for this audio). Returns the field's record. ValueError when there is nothing to resolve, or when the song
    changed since it was prepared (the suggestion belongs to the old audio)."""
    if action not in ("accept", "dismiss"):
        raise ValueError("action must be 'accept' or 'dismiss'")
    root, song = _paths(dataset, audio)
    with dataset_lock(root):
        record = load_prep(root, song)
        entry = (record or {}).get("fields", {}).get(field)
        if not record or not isinstance(entry, dict):
            raise ValueError(f"no prepared {field} for {song.name}")
        allowed = ("suggested", "dismissed") if action == "accept" else ("suggested",)
        if entry.get("status") not in allowed:
            raise ValueError(f"the {field} of {song.name} is {entry.get('status')}: nothing to {action}")
        if action == "accept":
            if not _is_current(record, song):
                raise ValueError(f"the song changed since it was prepared: prepare {song.name} again")
            write_value(song, field, entry["value"])
            entry.update(status="accepted", reviewed=True, flag=False)
        else:
            entry["status"] = "dismissed"
        save_prep(root, song, record)
    return entry


def mark_reviewed(dataset: str | Path, audio: str | Path, field: str) -> dict | None:
    """The user has read (or saved) a field: its review flag is cleared. None when the record
    has no entry for it (text of an earlier run that is still to be made again is marked as read all the same)."""
    root, song = _paths(dataset, audio)
    with dataset_lock(root):
        record = load_prep(root, song)
        entry = (record or {}).get("fields", {}).get(field)
        waiting = (record or {}).get("previous")
        read = isinstance(waiting, dict) and waiting.pop(field, None) is not None  # its text is on disk, not made again
        if not record or not (read or isinstance(entry, dict)):
            return None
        if isinstance(entry, dict):
            entry.update(reviewed=True, flag=False)
        save_prep(root, song, record)
    return entry


# ----------------------------------------------------------------------------------------------------------------
# The job
# ----------------------------------------------------------------------------------------------------------------

@dataclasses.dataclass
class PrepOptions:
    lyrics: str = "auto"
    captions: str = "acestep"
    analysis: bool = True
    only: tuple[str, ...] = ()
    redo: bool = False
    precision: str | None = None
    device: str | None = None
    hf_cache_dir: str | None = None
    stems: bool = False
    lyrics_from: str = DEFAULT_LYRICS_FROM
    duplicates: bool = False
    timing: bool = False

    def __post_init__(self) -> None:
        if self.lyrics not in LYRICS_CHOICES:
            raise ValueError(f"lyrics must be one of {', '.join(LYRICS_CHOICES)}")
        if self.captions not in CAPTION_CHOICES:
            raise ValueError(f"captions must be one of {', '.join(CAPTION_CHOICES)}")
        if self.precision is not None and self.precision not in PRECISION_CHOICES:
            raise ValueError(f"precision must be one of {', '.join(PRECISION_CHOICES)}")
        if self.lyrics_from not in LYRICS_FROM_CHOICES:
            raise ValueError(f"lyrics_from must be one of {', '.join(LYRICS_FROM_CHOICES)}")


def select_songs(dataset: Path, only: tuple[str, ...]) -> list[Path]:
    """The songs of the dataset (a resolved folder; a song that is a link keeps its own path), narrowed to `only`
    (relative paths) when given."""
    songs = scan_dataset(dataset)
    if not only:
        return songs
    wanted = {Path(o.replace("\\", "/")).as_posix() for o in only}
    chosen = [s for s in songs if s.relative_to(dataset).as_posix() in wanted]
    missing = sorted(wanted - {s.relative_to(dataset).as_posix() for s in chosen})
    if missing:
        raise ValueError(f"not a song of this dataset: {', '.join(missing)}")
    return chosen


class PrepJob:
    def __init__(self, dataset: str | Path, options: PrepOptions, status: StatusWriter | None = None) -> None:
        self.dataset = Path(dataset).resolve()
        self.options = options
        self.status = status
        if not self.dataset.is_dir():
            raise FileNotFoundError(f"dataset folder {self.dataset} does not exist")
        self.device = options.device or _default_device()
        self.transcriber = default_transcriber() if options.lyrics == "auto" else options.lyrics
        self.lrclib = lrclib_opted_in(self.dataset)
        self.records: dict[Path, dict] = {}
        self.need: dict[Path, set[str]] = {}
        self.planned: dict[Path, dict[str, Any]] = {}  # each song's field entries as the plan saw them
        self.touched: dict[Path, set[str]] = {}  # the fields (and note keys) this job produced since the last save
        self.load_errors: list[str] = []
        self.save_errors: dict[Path, str] = {}  # songs whose record could not be written yet
        self.stopped = False
        self.durations: dict[Path, float] = {}
        self.stem_counts = {"written": 0, "failed": 0}
        self.duplicate_pairs = 0
        self.timing_counts = {"timed": 0, "unmatched": 0, "failed": 0}
        # Whisper's timed chunks from the lyrics stage, for the timing stage: (chunks, song's identity, file read, its
        # identity), see _file_identity
        self.heard: dict[Path, tuple[list, tuple[int, int], Path, tuple[int, int]]] = {}

    # ---- plan
    def wanted(self) -> set[str]:
        o = self.options
        return wanted_fields(o.lyrics != "none", o.captions != "none", o.analysis)

    def plan(self, songs: list[Path]) -> None:
        wanted = self.wanted()
        for song in songs:
            record = load_prep(self.dataset, song)
            if not _is_current(record, song):
                record = _new_record(self.dataset, song)  # new or changed audio: everything is prepared again
            self.records[song] = record
            self.planned[song] = copy.deepcopy(record["fields"])
            # the same rule as the Dataset page's "Prepare missing only" (rulzmusic.prep.store)
            self.need[song] = fields_to_prepare(record, song, wanted, self.options.redo)

    # ---- status
    def _state(self, state: str, steps: int = 0) -> None:
        log.info("%s", state)
        if self.status is not None:  # the writer's own set_state knows only the training states
            self.status.update(force=True, state=state, step=0, steps=steps)

    def _progress(self, step: int) -> None:
        if self.status is not None:
            self.status.update(force=True, step=step)  # songs take seconds: no need to throttle

    def _stop(self) -> bool:
        if self.status is not None and stop_requested(self.status.job_dir):
            self.stopped = True
        return self.stopped

    # ---- store
    def _save(self, song: Path) -> None:
        """Write what this job produced for the song. The record is loaded again from disk inside the lock and only the
        fields produced since the last save (and their notes) are changed, so what the user did meanwhile (accepted,
        dismissed, reviewed, a status set by another job) is kept. A field the user accepted or dismissed since the plan
        is not overwritten."""
        memory = self.records[song]
        touched = self.touched.pop(song, set())
        with dataset_lock(self.dataset):
            disk = load_prep(self.dataset, song)
            unread = _unread_entries(disk)
            if disk is None or not _is_current(disk, song):
                _keep_unread(memory, unread)
                save_prep(self.dataset, song, memory)  # no record yet, or one of other audio: this one replaces it
                return
            planned = self.planned.setdefault(song, {})
            for key in touched:
                mine, theirs = memory["fields"].get(key), disk["fields"].get(key)
                if isinstance(theirs, dict) and theirs != planned.get(key) and theirs.get("status") in ("accepted", "dismissed"):
                    memory["fields"][key] = theirs  # the user answered since the plan: their answer stands
                    continue
                if mine is None:
                    disk["fields"].pop(key, None)
                else:
                    disk["fields"][key] = mine
            for key in touched | ({"lrclib"} if "lyrics" in touched else set()):
                notes = [n for n in memory.get("notes", []) if n.startswith(key + ":")]
                disk["notes"] = [n for n in disk.get("notes", []) if not n.startswith(key + ":")] + notes
            _keep_unread(disk, unread)
            save_prep(self.dataset, song, disk)
            self.records[song] = disk
            for key in touched:  # what the plan knows is what this job last wrote; the user's answers stay "new"
                if key in disk["fields"]:
                    planned[key] = copy.deepcopy(disk["fields"][key])
                else:
                    planned.pop(key, None)

    def _save_song(self, song: Path) -> bool:
        """`_save`, but a record that cannot be written now (the dataset is busy, the disk is full) does not end the job:
        what this song still has to save waits for its next stage, or for the end of the job."""
        touched = set(self.touched.get(song, ()))
        try:
            self._save(song)
        except OSError as e:
            self._touch(song, *touched)
            self.save_errors[song] = f"could not save the record of {song.name}: {e}"
            log.warning("%s", self.save_errors[song])
            return False
        self.save_errors.pop(song, None)
        return True

    def _save_leftovers(self) -> None:
        """Try the records that could not be saved once more; those that still cannot are the job's errors."""
        for song in list(self.save_errors):
            if not self._save_song(song):
                self.load_errors.append(self.save_errors[song])

    def _touch(self, song: Path, *fields: str) -> None:
        self.touched.setdefault(song, set()).update(fields)

    def _fail(self, song: Path, fields: set[str], source: str, error: Exception | str) -> None:
        record = self.records[song]
        message = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
        self._touch(song, *fields)
        for field in sorted(fields):
            record["fields"][field] = {"value": None, "source": source, "flag": False, "status": "failed"}
            _set_note(record, field, message)
        log.warning("%s: %s failed: %s", song.name, ", ".join(sorted(fields)), message)

    def _store(self, song: Path, field: str, value: Any, source: str, flag: bool) -> None:
        record = self.records[song]
        self._touch(song, field)
        try:
            status = apply_value(self.dataset, song, record, field, value, source, flag)
        except (OSError, ValueError) as e:  # its sidecar cannot be written: the other songs still can
            self._fail(song, {field}, source, e)
            return
        _set_note(record, field, None)
        log.info("%s: %s %s", song.name, field, status)

    # ---- stages
    def run(self, songs: list[Path]) -> dict[str, Any]:
        self.plan(songs)
        self._state("starting")
        if any(self.need.values()):
            with dataset_lock(self.dataset):  # a folder that cannot be written is an error now, not after the models ran
                pass
        if any(self.need[s] & set(ANALYSIS_FIELDS) for s in songs):
            self._analyse(songs)
        if not self._stop():
            self._separate(songs)
        if not self._stop() and any(self.need[s] & set(LYRICS_FIELDS) for s in songs):
            self._transcribe(songs)
        if not self._stop() and self.options.timing:
            self._time_lyrics(songs)
        if not self._stop() and any(self.need[s] & set(CAPTION_FIELDS) for s in songs):
            self._caption(songs)
        if not self._stop() and self.options.duplicates:
            self._find_duplicates()
        self._save_leftovers()
        return self.summary()

    def summary(self) -> dict[str, Any]:
        counts = {s: 0 for s in STATUSES}
        for record in self.records.values():
            for entry in record["fields"].values():
                counts[entry["status"]] = counts.get(entry["status"], 0) + 1
        return {"songs": len(self.records), "fields": counts, "stopped": self.stopped, "errors": self.load_errors,
                "stems": dict(self.stem_counts), "duplicates": {"pairs": self.duplicate_pairs},
                "timing": dict(self.timing_counts)}

    def _duration(self, song: Path) -> float:
        if song not in self.durations:
            try:
                self.durations[song] = float(get_analysis().duration(song) or 0.0)
            except Exception:
                self.durations[song] = 0.0
        return self.durations[song]

    def _analyse(self, songs: list[Path]) -> None:
        todo = [s for s in songs if self.need[s] & set(ANALYSIS_FIELDS)]
        self._state("analysing", len(todo))
        analysis = get_analysis()
        on_device = getattr(analysis, "on_device", lambda device: nullcontext())
        with on_device(self.device):
            self._analyse_songs(analysis, todo)

    def _analyse_songs(self, analysis: Any, todo: list[Path]) -> None:
        for i, song in enumerate(todo, 1):
            if self._stop():
                return
            need = self.need[song] & set(ANALYSIS_FIELDS)
            if "duration" in need:
                dur = self._duration(song)
                if dur > 0:
                    self._store(song, "duration", round(dur, 2), "file", False)
                else:
                    self._fail(song, {"duration"}, "file", "could not read the duration")
            if need & {"bpm", "keyscale"}:
                try:
                    wave, sr = load_audio(song)
                except Exception as e:  # an unreadable file: both detectors failed for this song
                    self._fail(song, need & {"bpm", "keyscale"}, "analysis", e)
                else:
                    if "bpm" in need:
                        self._detect(song, "bpm", lambda: analysis.bpm(wave, sr), lambda v: int(round(float(v))),
                                     lambda: getattr(analysis, "BPM_SOURCE", "beat_tracker"))
                    if "keyscale" in need:
                        self._detect(song, "keyscale", lambda: analysis.keyscale(wave, sr), str,
                                     lambda: getattr(analysis, "KEY_SOURCE", "chroma"))
            self._save_song(song)
            self._progress(i)

    def _detect(self, song: Path, field: str, run, convert, source) -> None:
        """`source` is called after the detector ran: which tracker ran (beat_this or the librosa fallback) is known then."""
        try:
            value = run()
        except Exception as e:
            self._fail(song, {field}, source(), e)
            return
        source = source()
        if value is None:  # looked, found nothing: recorded, so "prepare missing" does not run it again
            self._touch(song, field)
            self.records[song]["fields"][field] = {"value": None, "source": source, "flag": False, "status": "none"}
            _set_note(self.records[song], field, "not detected")
            return
        try:
            converted = convert(value)
        except (ValueError, TypeError, OverflowError) as e:  # a NaN or infinite BPM: this song's field fails, not the stage
            self._fail(song, {field}, source, f"the detector returned {value!r}: {e}")
            return
        self._store(song, field, converted, source, False)

    def _load_model(self, repo: str, make, patterns: list[str] | None = None):
        """Download (state `downloading`) and load a model; None when that fails (the error is remembered) or when STOP
        came during the download (`self.stopped`: nothing is loaded and no song is marked failed)."""
        self._state("downloading")
        try:
            path = (download_model(repo, self.options.hf_cache_dir, patterns) if patterns
                    else download_model(repo, self.options.hf_cache_dir))
            if self._stop():
                return None
            return make(path)
        except Exception as e:
            log.error("could not load %s: %s", repo, e, exc_info=not isinstance(e, ValueError))
            self.load_errors.append(f"could not load {repo}: {e}")
            return None

    @staticmethod
    def _release(model: Any) -> None:
        """Close a model and give its GPU memory back before the next one is loaded."""
        try:
            model.close()
        finally:
            torch = sys.modules.get("torch")  # not imported yet: there is nothing to empty
            try:
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # a driver problem must never end the job
                pass

    def _note(self, song: Path, key: str, text: str | None) -> None:
        """Set (or, with None, clear) a note on the song's record and keep it for the next save."""
        self._touch(song, key)
        _set_note(self.records[song], key, text)

    def _load_separator(self):
        """Load the stem separator (it fetches its own checkpoint, state `downloading`); None when that fails (the
        error is remembered) or when STOP came meanwhile."""
        self._state("downloading")
        model = None
        try:
            cache = str(Path(self.options.hf_cache_dir) / "demucs") if self.options.hf_cache_dir else None  # not loose in the HF cache
            model = get_stems().Separator(device=self.device, cache_dir=cache)
            load = getattr(model, "load", None)
            if callable(load):  # the weights are fetched here, not on the first song
                load()
        except Exception as e:
            if model is not None:
                try:
                    self._release(model)
                except Exception:
                    pass
            log.error("could not load the stem separator: %s", e, exc_info=not isinstance(e, ValueError))
            self.load_errors.append(f"could not load the stem separator: {e}")
            return None
        if self._stop():
            self._release(model)
            return None
        return model

    def _stem_todo(self, songs: list[Path], stems: Any) -> list[Path]:
        """Songs to separate: with `--stems` those whose stems are not current or were made too quiet from a mono file
        (all of them with `redo`), and with `--lyrics-from vocals` the songs that need lyrics and have no current
        stems."""
        from .prep.stems import quiet_mono_stems

        out = []
        for song in songs:
            current = stems.stems_current(self.dataset, song)
            if self.options.stems and (self.options.redo or not current or quiet_mono_stems(self.dataset, song)):
                out.append(song)
            elif self.options.lyrics_from == "vocals" and not current and self.need[song] & set(LYRICS_FIELDS):
                out.append(song)
        return out

    def _separate(self, songs: list[Path]) -> None:
        if not (self.options.stems or self.options.lyrics_from == "vocals"):
            return
        try:
            stems = get_stems()
            todo = self._stem_todo(songs, stems)
        except Exception as e:  # no separator module: the transcriber falls back to the mix, with a note
            log.error("stems are not available: %s", e)
            self.load_errors.append(f"stems are not available: {e}")
            return
        if not todo:
            return
        model = self._load_separator()
        if model is None:
            if self.stopped:
                return
            for song in todo:
                self.stem_counts["failed"] += 1
                self._note(song, "stems", self.load_errors[-1])
                self._save_song(song)
            return
        try:
            self._state("separating", len(todo))
            for i, song in enumerate(todo, 1):
                if self._stop():
                    return
                try:
                    stat = song.stat()  # before reading: write_stems refuses when the song changed meanwhile
                    stems.write_stems(self.dataset, song, model.separate_file(song),
                                      source_stat=(stat.st_size, stat.st_mtime_ns))
                except Exception as e:  # one bad song never stops the job
                    self.stem_counts["failed"] += 1
                    self._note(song, "stems", f"{type(e).__name__}: {e}")
                    log.warning("%s: stems failed: %s", song.name, e)
                else:
                    self.stem_counts["written"] += 1
                    self._note(song, "stems", None)
                    log.info("%s: stems written", song.name)
                self._save_song(song)
                self._progress(i)
        finally:
            self._release(model)

    def _lyrics_source(self, song: Path, stems: Any) -> Path:
        """What the transcriber reads: with `--lyrics-from vocals` the vocal stem when it is current, else the mix (and
        a note says the stem was missing)."""
        if self.options.lyrics_from != "vocals":
            self._note(song, "lyrics_source", None)
            return song
        try:
            current = stems is not None and bool(stems.stems_current(self.dataset, song))
        except Exception:
            current = False
        if current:
            self._note(song, "lyrics_source", None)
            return Path(stems.stem_path(self.dataset, song, "vocals"))
        self._note(song, "lyrics_source", "vocal stem missing: transcribed from the mix")
        return song

    def _transcribe(self, songs: list[Path]) -> None:
        todo = [s for s in songs if self.need[s] & set(LYRICS_FIELDS)]
        kind = self.transcriber
        precision = resolve_precision(self.options.precision, self.device)
        model = self._load_model(TRANSCRIBER_REPOS[kind],
                                 lambda path: load_transcriber(kind, path, self.device, precision))
        if model is None:
            if self.stopped:
                return
            for song in todo:
                self._fail(song, self.need[song] & set(LYRICS_FIELDS), kind, self.load_errors[-1])
                self._save_song(song)
            return
        stems = None
        if self.options.lyrics_from == "vocals":
            try:
                stems = get_stems()
            except Exception as e:
                log.warning("stems are not available, transcribing from the mix: %s", e)
        try:
            self._state("transcribing", len(todo))
            for i, song in enumerate(todo, 1):
                if self._stop():
                    return
                need = self.need[song] & set(LYRICS_FIELDS)
                try:
                    source = self._lyrics_source(song, stems)
                    song_id, source_id = _file_identity(song), _file_identity(source)  # before reading
                    wave, sr = load_audio(source)
                    result = model.transcribe(wave, sr)
                except Exception as e:  # one bad song never stops the job
                    self._fail(song, need, kind, e)
                else:
                    chunks = getattr(model, "last_chunks", None)  # Whisper only
                    if self.options.timing and kind == "whisper" and chunks is not None and song_id and source_id:
                        self.heard[song] = (chunks, song_id, source, source_id)
                    self._apply_transcript(song, need, kind, result)
                self._save_song(song)
                self._progress(i)
        finally:
            self._release(model)

    def _timing_source(self, song: Path, stems: Any) -> Path:
        if stems is not None and stems.stems_current(self.dataset, song):
            return Path(stems.stem_path(self.dataset, song, "vocals"))
        return song

    def _heard_chunks(self, song: Path, source: Path) -> list | None:
        """The chunks the lyrics stage already heard, None when there are none or a file changed since."""
        chunks, song_id, heard_from, source_id = self.heard.get(song, (None, None, None, None))
        if chunks is None or heard_from != source:
            return None
        return chunks if (_file_identity(song), _file_identity(source)) == (song_id, source_id) else None

    def _time_lyrics(self, songs: list[Path]) -> None:
        """Time the lyric lines of every song whose sidecar lyrics have no current timings (all with `--redo`). The
        lyrics themselves are never changed; a song whose transcript is too far from its lyrics gets an empty timing
        file (training then pairs its whole lyrics with every crop, as without timings)."""
        from .runsettings import read_sidecars

        timing = get_timing()
        todo = []
        for song in songs:
            try:
                lyrics = read_sidecars(song).get("lyrics") or ""
            except (OSError, ValueError) as e:
                log.warning("timing: %s", e)
                continue
            if timing.needs_timing(self.dataset, song, lyrics, self.options.redo):
                todo.append((song, lyrics))
        if not todo:
            return
        stems = None
        if self.options.lyrics_from == "vocals":
            try:
                stems = get_stems()
            except Exception as e:
                log.warning("stems are not available, timing from the mix: %s", e)

        def heard(song: Path) -> bool:
            try:
                return self._heard_chunks(song, self._timing_source(song, stems)) is not None
            except Exception:  # reported when the song's turn comes
                return False

        def load() -> Any:
            return self._load_model(TRANSCRIBER_REPOS["whisper"], lambda path: _WhisperAdapter(path, self.device))

        model, tried = None, False
        if not all(heard(song) for song, _lyrics in todo):  # else the lyrics stage's Whisper heard every one of them
            model, tried = load(), True
            if self.stopped:
                return
        try:
            self._state("timing", len(todo))
            for i, (song, lyrics) in enumerate(todo, 1):
                if self._stop():
                    return
                try:
                    stat = song.stat()  # before reading: timings belong to the file they were made from
                    source = self._timing_source(song, stems)
                    chunks = self._heard_chunks(song, source)
                    if chunks is None:
                        if not tried:  # the song changed since the check above
                            model, tried = load(), True
                            if self.stopped:
                                return
                            self._state("timing", len(todo))
                        if model is None:
                            raise RuntimeError(self.load_errors[-1])
                        wave, sr = load_audio(source)
                        chunks = model.chunks(wave, sr)
                    lines = timing.align(lyrics, chunks)
                    timing.write_timing(self.dataset, song, lyrics, lines, "whisper",
                                        source_stat=(stat.st_size, stat.st_mtime_ns))
                    self.timing_counts["timed" if lines else "unmatched"] += 1
                    if not lines:
                        log.info("timing: the transcript of %s does not match its lyrics well enough", song.name)
                except Exception as e:  # one bad song never stops the job
                    log.warning("timing %s failed: %s", song.name, e)
                    self.timing_counts["failed"] += 1
                self._progress(i)
        finally:
            self.heard.clear()
            if model is not None:
                self._release(model)

    def _apply_transcript(self, song: Path, need: set[str], kind: str, result: dict[str, Any]) -> None:
        record = self.records[song]
        if "language" in need:
            if result.get("language"):
                self._store(song, "language", str(result["language"]), kind, False)
            else:
                self._touch(song, "language")
                record["fields"]["language"] = {"value": None, "source": kind, "flag": False, "status": "none"}
                _set_note(record, "language", "the transcriber reported none")
        if "lyrics" in need:
            value, source, flag = self._lyrics_choice(song, result.get("lyrics") or INSTRUMENTAL, kind, record)
            self._store(song, "lyrics", value, source, flag)

    def _lyrics_choice(self, song: Path, transcript: str, kind: str, record: dict) -> tuple[str, str, bool]:
        """The transcript, or lrclib's lyrics when the dataset opted in and they match the transcript."""
        _set_note(record, "lrclib", None)
        if not self.lrclib:
            return transcript, kind, True
        if not has_words(transcript):
            _set_note(record, "lrclib", "not asked: the transcript has no words")
            return transcript, kind, True
        lrclib = get_lrclib()
        try:
            meta = lrclib.file_metadata(song) or {}
            if not meta.get("artist") or not meta.get("title"):
                _set_note(record, "lrclib", "no artist and title in the file's tags or name")
                return transcript, kind, True
            duration = self._duration(song) or float(meta.get("duration") or 0.0)
            hit = lrclib.fetch(meta["artist"], meta["title"], duration)
        except Exception as e:
            _set_note(record, "lrclib", f"lookup failed ({type(e).__name__}: {e})")
            return transcript, kind, True
        if not hit or not hit.get("lyrics"):
            _set_note(record, "lrclib", "no match within 3 s of the file's duration")
            return transcript, kind, True
        score = float(lrclib.match_score(hit["lyrics"], transcript))
        if score < LRCLIB_MIN_SCORE:
            _set_note(record, "lrclib", f"lyrics found but they match the transcript only {score:.2f} "
                                        f"(below {LRCLIB_MIN_SCORE}); the transcript was used")
            return transcript, kind, True
        try:
            lyrics = get_sections().plain_to_sections(hit["lyrics"]).strip()
        except Exception:
            lyrics = hit["lyrics"].strip()
        _set_note(record, "lrclib", f"lyrics from lrclib (match {score:.2f})")
        return lyrics or transcript, "lrclib", False

    def _caption(self, songs: list[Path]) -> None:
        todo = [s for s in songs if self.need[s] & set(CAPTION_FIELDS)]
        precision = resolve_precision(self.options.precision, self.device)
        model = self._load_model(CAPTIONER_REPO, lambda path: load_captioner(path, self.device, precision))
        if model is None:
            if self.stopped:
                return
            for song in todo:
                self._fail(song, {"caption"}, "acestep-captioner", self.load_errors[-1])
                self._save_song(song)
            return
        try:
            self._state("captioning", len(todo))
            for i, song in enumerate(todo, 1):
                if self._stop():
                    return
                try:
                    wave, sr = load_audio(song)
                    text = model.caption(wave, sr)
                    if not text.strip():
                        raise ValueError("the captioner returned nothing")
                except Exception as e:
                    self._fail(song, {"caption"}, "acestep-captioner", e)
                else:
                    self._store(song, "caption", text, "acestep-captioner", True)
                self._save_song(song)
                self._progress(i)
        finally:
            self._release(model)

    def _find_duplicates(self) -> None:
        """Embed every song of the dataset that has no cached embedding (not only the selected ones: a pair needs both
        songs), then write the report of the pairs at the measured threshold. Nothing is deleted."""
        try:
            dup = get_duplicates()
            everything = scan_dataset(self.dataset)
            todo = [s for s in everything if dup.cached_embedding(self.dataset, s) is None]
        except Exception as e:
            log.error("duplicates are not available: %s", e)
            self.load_errors.append(f"duplicates are not available: {e}")
            return
        if todo:
            model = self._load_model(dup.CLAP_REPO, lambda path: dup.ClapEmbedder(path, self.device),
                                    getattr(dup, "CLAP_DOWNLOAD_PATTERNS", None))
            if model is None:
                return  # stopped, or the error is in load_errors: no report from a partial set
            try:
                self._state("comparing", len(todo))
                for i, song in enumerate(todo, 1):
                    if self._stop():
                        return
                    try:
                        stat = song.stat()  # before reading: save_embedding refuses when the song changed meanwhile
                        wave, sr = load_audio(song)
                        dup.save_embedding(self.dataset, song, model.embed(wave, sr),
                                           source_stat=(stat.st_size, stat.st_mtime_ns))
                    except Exception as e:  # one bad song never stops the job
                        log.warning("%s: duplicate check failed: %s", song.name, e)
                        failure: str | None = f"{type(e).__name__}: {e}"
                    else:
                        failure = None
                    if song in self.records:  # only the selected songs have a record to write the note into
                        self._note(song, "duplicates", failure)
                        self._save_song(song)
                    self._progress(i)
            finally:
                self._release(model)
        else:
            self._state("comparing", 0)
        embeddings, songs, unchecked = {}, {}, []
        for song in everything:
            rel = song.relative_to(self.dataset).as_posix()
            try:
                stat = song.stat()  # before the cache read: a song changed after it is compared again next time
            except OSError:
                continue  # deleted while the others were compared: no longer part of the dataset
            vector = dup.cached_embedding(self.dataset, song)
            if vector is None:
                unchecked.append(rel)  # could not be compared: the report says it is incomplete
            else:
                embeddings[rel] = vector
                songs[rel] = [stat.st_size, stat.st_mtime_ns]
        pairs = dup.find_pairs(embeddings, dup.DUPLICATE_THRESHOLD)
        dup.save_report(self.dataset, pairs, dup.DUPLICATE_THRESHOLD, songs=songs, unchecked=unchecked)
        self.duplicate_pairs = len(pairs)
        log.info("duplicates: %d possible pair(s) among %d songs (%d could not be compared)", len(pairs),
                 len(embeddings), len(unchecked))


def _default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def run(dataset: str | Path, options: PrepOptions | None = None, status: StatusWriter | None = None) -> dict[str, Any]:
    """Prepare the dataset; returns a summary. With a status writer it ends in `done`, `stopped` or `failed`."""
    options = options or PrepOptions()
    job = PrepJob(dataset, options, status)
    songs = select_songs(job.dataset, options.only)
    if not songs:
        raise ValueError(f"no audio files ({', '.join(AUDIO_EXTS)}) in {job.dataset}")
    summary = job.run(songs)
    if status is not None:
        if job.load_errors:
            status.finish("failed", "; ".join(job.load_errors))
        else:
            status.finish("stopped" if job.stopped else "done")
    return summary


def quiet_libraries() -> None:
    """A job's log is a file the WebUI shows: no progress bars (a model or checkpoint download writes thousands of
    them into one line), no per-request HTTP lines and no transformers load report (the Omni checkpoints carry talker
    and token2wav weights the thinker does not use, listed key by key as UNEXPECTED)."""
    os.environ["TQDM_DISABLE"] = "1"  # tqdm >= 4.66 reads TQDM_<argument>; torch.hub and beat_this use it
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        from huggingface_hub.utils import disable_progress_bars
        disable_progress_bars()
    except Exception:
        pass
    try:
        import transformers
        transformers.logging.set_verbosity_error()
        transformers.logging.disable_progress_bar()
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rulzmusic.prepare", description=(__doc__ or "").splitlines()[0])
    parser.add_argument("dataset", help="dataset folder")
    parser.add_argument("--job-dir", help="run folder: status.json is written there and a STOP file there ends the "
                                          "job between songs (the WebUI's contract)")
    parser.add_argument("--lyrics", choices=LYRICS_CHOICES, default="auto",
                        help="lyrics source; auto = the measured default transcriber")
    parser.add_argument("--captions", choices=CAPTION_CHOICES, default="acestep")
    parser.add_argument("--analysis", action=argparse.BooleanOptionalAction, default=True,
                        help="BPM, key and duration (--no-analysis to skip)")
    parser.add_argument("--only", nargs="+", default=[], metavar="PATH", help="only these songs (paths relative to "
                                                                             "the dataset folder)")
    parser.add_argument("--redo", action="store_true", help="prepare the selected songs again, even if done")
    parser.add_argument("--stems", action="store_true", help="write vocal and instrumental stems (HTDemucs) into "
                                                             ".rulz_stems/ for the songs that have none")
    parser.add_argument("--lyrics-from", choices=LYRICS_FROM_CHOICES, default=DEFAULT_LYRICS_FROM,
                        help="audio the transcriber reads: the whole mix or the vocal stem (made when missing)")
    parser.add_argument("--duplicates", action="store_true", help="find near-identical songs (CLAP embeddings); "
                                                                  "report only, nothing is deleted")
    parser.add_argument("--timing", action="store_true", help="time each lyric line with Whisper, for ACE-Step's "
                                                              "section crops (the lyrics are not changed)")
    parser.add_argument("--precision", choices=PRECISION_CHOICES, help="default: nf4 below 24 GB of GPU memory")
    parser.add_argument("--device", help="cuda, cuda:N or cpu (default: cuda when available)")
    parser.add_argument("--hf-cache-dir", help="Hugging Face cache folder for the model downloads")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    status: StatusWriter | None = None
    try:
        if args.job_dir:
            quiet_libraries()
            status = StatusWriter(args.job_dir, Path(args.job_dir).name, 0)
        machine.cap_cpu_threads()  # a rented container may show more CPUs than it may use
        options = PrepOptions(lyrics=args.lyrics, captions=args.captions, analysis=args.analysis,
                              only=tuple(args.only), redo=args.redo, precision=args.precision, device=args.device,
                              hf_cache_dir=args.hf_cache_dir, stems=args.stems, lyrics_from=args.lyrics_from,
                              duplicates=args.duplicates, timing=args.timing)
        summary = run(args.dataset, options, status)
    except KeyboardInterrupt:
        log.error("interrupted")
        if status is not None and status.data["state"] not in ("done", "stopped", "failed"):
            status.finish("failed", "interrupted")
        return 130
    except Exception as e:  # ValueError / FileNotFoundError are mistakes in the setup: the message is enough
        log.error("%s", e, exc_info=not isinstance(e, (ValueError, FileNotFoundError)))
        if status is not None and status.data["state"] != "failed":
            status.finish("failed", str(e) or type(e).__name__)
        return 1
    log.info("done: %s", json.dumps(summary, indent=2))
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
