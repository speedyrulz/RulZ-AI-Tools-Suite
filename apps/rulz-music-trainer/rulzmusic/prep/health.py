"""Dataset health check: problems in the songs that are cheap to find before a run spends GPU time on them.

Runs on the CPU and never changes a song. Each song is decoded once (PyAV, at its own sample rate) and checked for:

| Code | Severity | What it means |
| --- | --- | --- |
| unreadable | error | The file does not decode, or holds samples that are not numbers (NaN, infinite) |
| too_short | error | Under 5 s of audio |
| clipping | warn | More than 0.1% of samples at full scale, in runs of 3 or more |
| silence | warn | A silent stretch (below -60 dBFS) of 5 s or more, or 3 s or more at the start or end |
| quiet | warn | The loudest sample is below -20 dBFS |
| low_rate | warn | Recorded below 32 kHz: the models train at 44.1 or 48 kHz, so its top octave is empty |
| fake_stereo | info | Both channels are the same (or the file is mono) |
| long | info | Longer than the trainer encodes (240 s for ACE-Step 1.5): the rest is not used |
| no_caption | warn | No caption |
| no_lyrics | info | No lyrics (trains as an instrumental) |
| bad_sidecar | error | The song's JSON sidecar does not parse (training refuses it) |
| shared_caption | warn | (dataset) Half or more of the songs have the same caption |
| shared_lyrics | warn | (dataset) Two or more songs have the same lyrics (not counting instrumentals) |
| long_caption | warn | The caption is longer than the family's text encoder reads (ACE-Step 1.5, Stable Audio 3) |
| long_lyrics | warn | The lyrics are longer than ACE-Step 1.5 reads (with Section crops: the lines of one crop) |

The two length checks count with the model's tokenizer when it is already on this computer, else they estimate and say
so. The text checks are made anew at every check, from the sidecars and the family asked for: they are not stored.

The result of each song is kept in `<dataset>/.rulz_health.json`, keyed by the file's size and modification time, so a
second check only decodes songs that changed. `python -m rulzmusic.prep.health <folder>` prints the report.
"""
from __future__ import annotations

import argparse
import errno
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from .textlength import FAMILIES as TEXT_FAMILIES
from .textlength import TextCheck

HEALTH_FILE = ".rulz_health.json"
VERSION = 2  # bump when a check changes: stored results of an older version are not reused

MIN_SECONDS = 5.0
CLIP_LEVEL = 0.999
CLIP_RUN = 3
CLIP_FRACTION = 0.001
SILENCE_DB = -60.0
SILENCE_INNER_S = 5.0
SILENCE_EDGE_S = 3.0
QUIET_PEAK_DB = -20.0
LOW_RATE = 32000
DEFAULT_LONG_S = 240.0
SHARED_CAPTION_SHARE = 0.5
BLOCK = 1 << 17  # samples looked at together: about what fits the processor's cache with its copies (_blocks)

SEVERITY_ORDER = {"error": 0, "warn": 1, "info": 2}
SEVERITY_LABELS = {"error": "Problem", "warn": "Check", "info": "Note"}


def _issue(code: str, severity: str, text: str) -> dict[str, str]:
    return {"code": code, "severity": severity, "text": text}


def _db(x: float) -> float:
    return float(20.0 * np.log10(max(float(x), 1e-12)))


def decode(path: str | Path) -> tuple[np.ndarray, int]:
    """Float32 samples [channels, samples] at the file's own sample rate, and that rate (PyAV)."""
    import av

    with av.open(str(path)) as container:
        stream = next(s for s in container.streams if s.type == "audio")
        rate = int(stream.codec_context.sample_rate or stream.rate or 0)
        chunks = []
        for frame in container.decode(stream):
            arr = frame.to_ndarray()
            if arr.dtype.kind == "u":  # 8-bit samples: silence is 128
                half = (float(np.iinfo(arr.dtype).max) + 1.0) / 2.0
                arr = (arr.astype(np.float32) - half) / half
            elif arr.dtype.kind == "i":
                arr = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
            arr = arr.astype(np.float32, copy=False)
            if frame.format.is_planar:
                arr = arr.reshape(len(frame.layout.channels), -1)
            else:
                arr = arr.reshape(-1, len(frame.layout.channels)).T
            chunks.append(arr)
    if not chunks:
        return np.zeros((1, 0), dtype=np.float32), rate
    return np.concatenate(chunks, axis=1), rate


def _blocks(wave: np.ndarray, multiple: int = 1) -> Iterable[np.ndarray]:
    """`wave` in stretches of about BLOCK samples, each a multiple of `multiple` (the last one has what is left). The
    sums below make copies of what they look at: those of a stretch stay in the processor's cache, those of a whole song
    are up to 100 MB each."""
    step = max(1, BLOCK // multiple) * multiple
    return (wave[:, i:i + step] for i in range(0, wave.shape[1], step))


def _clip_fraction(wave: np.ndarray) -> float:
    """Share of samples at full scale that sit in runs of CLIP_RUN or more (a single loud peak is not clipping)."""
    hits = np.abs(wave) >= CLIP_LEVEL
    if not hits.any():
        return 0.0
    total = 0
    for row in hits:
        padded = np.concatenate(([False], row, [False])).astype(np.int8)
        edges = np.flatnonzero(np.diff(padded))
        lengths = edges[1::2] - edges[0::2]
        total += int(lengths[lengths >= CLIP_RUN].sum())
    return total / float(hits.size)


def _silences(wave: np.ndarray, rate: int) -> list[tuple[float, float]]:
    """Silent stretches as (start, end) seconds, from 100 ms windows whose RMS over all channels is below
    SILENCE_DB."""
    win = max(1, rate // 10)
    n = wave.shape[1] // win
    if n == 0:
        return []
    rms = []
    for part in _blocks(wave[:, : n * win], win):
        part = np.ascontiguousarray(part)  # channel after channel: WAV and FLAC are decoded sample after sample
        level = np.sqrt(np.mean(part ** 2, axis=0))  # not the mean: an inverted channel would cancel the other
        rms.append(np.sqrt(np.mean(level.reshape(-1, win) ** 2, axis=1) + 1e-20))
    quiet = 20.0 * np.log10(np.concatenate(rms)) < SILENCE_DB
    padded = np.concatenate(([False], quiet, [False])).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return [(s * 0.1, e * 0.1) for s, e in zip(edges[0::2], edges[1::2])]


def _long_issues(seconds: float, long_seconds: float) -> list[dict]:
    if not long_seconds or seconds <= long_seconds + 1.0:
        return []
    return [_issue("long", "info", f"{seconds / 60:.1f} minutes long: only the first {long_seconds:.0f} s "
                                   "are encoded for training.")]


def check_wave(wave: np.ndarray, rate: int, long_seconds: float = DEFAULT_LONG_S) -> tuple[list[dict], dict]:
    """The audio checks of one decoded song. Returns (issues, facts)."""
    issues: list[dict] = []
    channels, samples = wave.shape
    seconds = samples / float(rate) if rate else 0.0
    facts: dict[str, Any] = {"seconds": round(seconds, 2), "rate": rate, "channels": channels}
    if seconds < MIN_SECONDS:
        issues.append(_issue("too_short", "error", f"Only {seconds:.1f} s long (at least {MIN_SECONDS:.0f} s is needed)."))
        if samples == 0:
            return issues, facts
    if rate and rate < LOW_RATE:
        issues.append(_issue("low_rate", "warn", f"Recorded at {rate / 1000:g} kHz: the model learns its missing top "
                                                 "octave as part of the style. Use a 44.1 or 48 kHz copy if you have one."))
    high, low = np.max(wave), np.min(wave)
    if not (np.isfinite(high) and np.isfinite(low)):  # a NaN anywhere makes both NaN
        issues.append(_issue("unreadable", "error", "Holds samples that are not numbers (NaN or infinite): export the "
                                                    "song again."))
        return issues, facts
    loudest = max(high, -low)
    peak = float(loudest)
    facts["peak_db"] = round(_db(peak), 1)
    clip = _clip_fraction(wave) if loudest >= CLIP_LEVEL else 0.0
    facts["clip_share"] = round(clip, 5)
    if clip > CLIP_FRACTION:
        issues.append(_issue("clipping", "warn", f"Clipped: {clip * 100:.2f}% of samples are at full scale. "
                                                 "The model learns the distortion too."))
    elif peak < 10 ** (QUIET_PEAK_DB / 20.0):
        issues.append(_issue("quiet", "warn", f"Very quiet: the loudest sample is {_db(peak):.0f} dBFS. "
                                              "Set a loudness target on the Train page, or use a louder copy."))
    gaps = _silences(wave, rate) if rate else []
    head = next((e - s for s, e in gaps if s <= 0.0), 0.0)
    tail = next((e - s for s, e in gaps if e >= seconds - 0.1), 0.0)
    inner = max((e - s for s, e in gaps if s > 0.0 and e < seconds - 0.1), default=0.0)
    facts["silence"] = {"head": round(head, 1), "tail": round(tail, 1), "longest_inner": round(inner, 1)}
    parts = []
    if head >= SILENCE_EDGE_S:
        parts.append(f"{head:.0f} s at the start")
    if tail >= SILENCE_EDGE_S:
        parts.append(f"{tail:.0f} s at the end")
    if inner >= SILENCE_INNER_S:
        parts.append(f"{inner:.0f} s in the middle")
    if parts and head < seconds - 0.1:
        issues.append(_issue("silence", "warn", "Silence: " + ", ".join(parts) + ". Crops that land there train on nothing."))
    elif parts:
        issues.append(_issue("silence", "error", "The whole song is silent."))
    if channels == 1:
        issues.append(_issue("fake_stereo", "info", "Mono file: it trains as the same sound on both sides."))
    elif channels >= 2:
        if all(float(np.max(np.abs(part[0] - part[1]))) < 1e-4 for part in _blocks(wave)):
            issues.append(_issue("fake_stereo", "info", "Both channels are the same (mono in a stereo file)."))
    return issues + _long_issues(seconds, long_seconds), facts


def _stamp(path: Path) -> list:
    st = path.stat()
    return [st.st_size, st.st_mtime_ns]


def _load_store(root: Path) -> dict:
    try:
        data = json.loads((root / HEALTH_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("version") != VERSION or not isinstance(data.get("songs"), dict):
        return {}
    return data


def _stored_songs(store: dict, long_seconds: float) -> dict[str, dict]:
    """The store's results as a check with `long_seconds` gives them: only the "long" note depends on it, and the stored
    length is enough to make that note again."""
    songs = {rel: old for rel, old in store.get("songs", {}).items() if isinstance(old, dict)}
    if store.get("long_seconds") == long_seconds:
        return songs
    for rel, old in songs.items():
        facts = old.get("facts") or {}
        if "silence" in facts:  # else check_wave stopped before the length check (NaN samples, no audio)
            kept = [x for x in old.get("issues") or [] if x.get("code") != "long"]
            songs[rel] = {**old, "issues": kept + _long_issues(facts["seconds"], long_seconds)}
    return songs


def _save_store(root: Path, data: dict) -> None:
    from .store import atomic_write, json_bytes

    try:
        atomic_write(root / HEALTH_FILE, json_bytes(data, indent=1))
    except OSError:
        pass  # a read-only folder: the check still reports, it just decodes again next time


def _may_pass(error: Exception) -> bool:
    """True for an error that says nothing about the song itself (locked by another program, no permission, out of
    memory, a network folder that went away): the song is read again next time."""
    return (isinstance(error, (PermissionError, FileNotFoundError, MemoryError, ImportError))
            or getattr(error, "errno", None) in (errno.EACCES, errno.EIO, errno.EMFILE, errno.ENFILE, errno.ENOMEM))


def _norm_text(text: str) -> str:
    return " ".join((text or "").lower().split())


def text_issues(rels: list[str], sidecars: dict[str, dict],
                length: Callable[[str, dict], list[tuple[str, str]]] | None = None
                ) -> tuple[dict[str, list[dict]], list[dict]]:
    """Caption and lyrics checks: per song (missing or too long text) and for the whole dataset (the same caption or
    lyrics in several songs). `length(rel, sidecar)` gives the too long ones. Returns ({rel: issues},
    dataset_issues)."""
    per: dict[str, list[dict]] = {rel: [] for rel in rels}
    for rel in rels:
        side = sidecars.get(rel) or {}
        if not str(side.get("caption") or "").strip():
            per[rel].append(_issue("no_caption", "warn", "No caption: Prepare can write one."))
        if side.get("_error"):
            per[rel].append(_issue("bad_sidecar", "error", side["_error"]))
        elif not str(side.get("lyrics") or "").strip():
            per[rel].append(_issue("no_lyrics", "info", "No lyrics: it trains as an instrumental."))
        if length is not None and not side.get("_error"):
            per[rel].extend(_issue(code, "warn", text) for code, text in length(rel, side))
    out: list[dict] = []
    captions = Counter(_norm_text(str((sidecars.get(r) or {}).get("caption") or "")) for r in rels)
    captions.pop("", None)
    if captions and len(rels) >= 4:
        text, n = captions.most_common(1)[0]
        if n >= max(2, int(np.ceil(SHARED_CAPTION_SHARE * len(rels)))):
            out.append(_issue("shared_caption", "warn",
                              f"{n} of {len(rels)} songs have the same caption. The model cannot tell them apart, and "
                              "the held-out probes render the same thing. Give songs their own captions."))
    lyrics: dict[str, list[str]] = {}
    for rel in rels:
        text = _norm_text(str((sidecars.get(rel) or {}).get("lyrics") or ""))
        if text and text not in ("[instrumental]", "[inst]"):
            lyrics.setdefault(text, []).append(rel)
    for songs in lyrics.values():
        if len(songs) > 1:
            shown = ", ".join(songs[:3]) + (f" and {len(songs) - 3} more" if len(songs) > 3 else "")
            out.append(_issue("shared_lyrics", "warn", f"The same lyrics in {len(songs)} songs: {shown}. "
                                                       "A copy of a song, or lyrics pasted into the wrong file?"))
    return per, out


def check_folder(folder: str | Path, long_seconds: float = DEFAULT_LONG_S,
                 progress: Callable[[int, int, str], None] | None = None,
                 stop: Callable[[], bool] | None = None, songs: Iterable[Path] | None = None,
                 text: TextCheck | None = None) -> dict[str, Any]:
    """Check every song of a dataset folder. Returns {"songs": {rel: {"issues", "facts"}}, "dataset": [issues],
    "counts": {severity: n}, "checked": n, "decoded": n, "stopped": bool}. Stored results of unchanged songs are reused.
    `text` adds the check for captions and lyrics too long for a family."""
    from ..runsettings import read_sidecars, scan_dataset

    root = Path(folder)
    paths = list(songs) if songs is not None else scan_dataset(root)
    stored = _stored_songs(_load_store(root), long_seconds)
    results: dict[str, dict] = {}
    sidecars: dict[str, dict] = {}
    decoded = 0
    stopped = False
    for i, path in enumerate(paths):
        if stop is not None and stop():
            stopped = True
            break
        rel = path.relative_to(root).as_posix()
        if progress is not None:
            progress(i, len(paths), rel)
        try:
            sidecars[rel] = read_sidecars(path)
        except Exception as e:  # noqa: BLE001 (the trainer refuses such a song: say so here first)
            sidecars[rel] = {"_error": str(e)}
        try:
            stamp = _stamp(path)
        except OSError as e:
            results[rel] = {"issues": [_issue("unreadable", "error", f"Cannot read the file: {e}")], "facts": {}}
            continue
        old = stored.get(rel)
        if old is not None and old.get("stamp") == stamp:
            results[rel] = {"issues": list(old.get("issues") or []), "facts": dict(old.get("facts") or {}), "stamp": stamp}
            continue
        try:
            wave, rate = decode(path)
            issues, facts = check_wave(wave, rate, long_seconds)
        except Exception as e:  # noqa: BLE001 (any decode failure is the finding)
            issues, facts = [_issue("unreadable", "error", f"Does not decode: {type(e).__name__}: {e}")], {}
            if _may_pass(e):
                stamp = None  # never equal to a file's: not kept as this file's result
        decoded += 1
        results[rel] = {"issues": issues, "facts": facts, "stamp": stamp}
    if progress is not None:
        progress(len(results), len(paths), "")
    if not stopped or decoded:  # stopped: what was decoded is kept, with the older results of the songs not reached
        songs_kept = {**stored, **results} if stopped else results
        _save_store(root, {"version": VERSION, "long_seconds": long_seconds, "songs": songs_kept})
    length = None
    if text is not None:
        def length(rel: str, side: dict) -> list[tuple[str, str]]:
            return text.issues(root, root / rel, side, results[rel]["facts"].get("seconds") or 0)
    per_text, dataset_issues = text_issues(list(results), sidecars, length)
    report: dict[str, dict] = {}
    for rel, res in results.items():
        issues = sorted(res["issues"] + per_text.get(rel, []), key=lambda x: SEVERITY_ORDER.get(x["severity"], 9))
        report[rel] = {"issues": issues, "facts": res["facts"]}
    counts = Counter(x["severity"] for r in report.values() for x in r["issues"])
    counts.update(x["severity"] for x in dataset_issues)
    return {"songs": report, "dataset": dataset_issues, "counts": {k: counts.get(k, 0) for k in SEVERITY_ORDER},
            "checked": len(report), "decoded": decoded, "stopped": stopped,
            "flagged": sum(1 for r in report.values() if any(x["severity"] != "info" for x in r["issues"]))}


def last_report_counts(folder: str | Path, skip: Iterable[str] = ()) -> dict[str, int] | None:
    """{severity: n} of the stored audio results that are still current (no decoding, no text checks), or None when the
    folder was never checked or a song changed since. For the wizard's quick look. `skip`: songs not counted."""
    from ..runsettings import scan_dataset

    root = Path(folder)
    store = _load_store(root)
    songs = store.get("songs")
    if not songs:
        return None
    counts: Counter = Counter()
    try:
        paths = scan_dataset(root)
    except OSError:
        return None
    for path in paths:
        rel = path.relative_to(root).as_posix()
        if rel in skip:
            continue
        res = songs.get(rel)
        try:
            if not isinstance(res, dict) or res.get("stamp") != _stamp(path):
                return None
        except OSError:
            return None
        counts.update(x["severity"] for x in res.get("issues") or [])
    return {k: counts.get(k, 0) for k in SEVERITY_ORDER}


def format_report(report: dict[str, Any]) -> str:
    lines = []
    for issue in report["dataset"]:
        lines.append(f"[{SEVERITY_LABELS[issue['severity']]}] dataset: {issue['text']}")
    for rel, res in report["songs"].items():
        for issue in res["issues"]:
            lines.append(f"[{SEVERITY_LABELS[issue['severity']]}] {rel}: {issue['text']}")
    c = report["counts"]
    lines.append(f"{report['checked']} songs checked: {c['error']} problems, {c['warn']} to check, {c['info']} notes.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rulzmusic.prep.health", description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--long-seconds", type=float, default=DEFAULT_LONG_S,
                    help="songs longer than this are noted (the trainer's encode limit; 0 turns it off)")
    ap.add_argument("--family", default="acestep15", choices=("acestep15", "stableaudio3", "yue2", "heartmula"),
                    help="check captions and lyrics against this family's text limits (ACE-Step 1.5, Stable Audio 3)")
    ap.add_argument("--hf-cache-dir", default="", help="the Hugging Face cache that may hold the family's tokenizer")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(argv)
    text = TextCheck(args.family, hf_cache_dir=args.hf_cache_dir) if args.family in TEXT_FAMILIES else None
    report = check_folder(args.folder, args.long_seconds, text=text)
    text = json.dumps(report, indent=1) if args.json else format_report(report)
    print(text.encode("utf-8", "replace").decode("utf-8"))  # a file name may hold what UTF-8 cannot
    return 1 if report["counts"]["error"] else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
