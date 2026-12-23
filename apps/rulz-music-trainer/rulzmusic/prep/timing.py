"""Lyric line timings, so a training crop can be paired with the lyrics sung inside it (ACE-Step "section crops").

A song's timings live in `<dataset>/.rulz_prep/<cache name>.timing.json`: which lyric line starts when, found by
aligning the song's lyrics (the sidecar text, never changed here) to a Whisper transcript's timed chunks. The file
records a hash of the lyrics and the song's size and modification time; once either changes it is ignored until timed
again.

Everything here runs on the CPU; the transcript comes from `rulzmusic.prepare` (its Whisper adapter).
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

VERSION = 1
SUFFIX = ".timing.json"
MATCH_RATIO = 0.6  # a lyric line and a transcript chunk match from this similarity on
MIN_MATCHED = 0.5  # timings are kept only when at least this share of the sung lines matched a chunk
LOOKAHEAD = 8  # chunks searched past the last match for the next line
MAX_SEGMENTS = 12  # condition encodings kept per song (each is about 3 MB in the cache)
INSTRUMENTAL = "[Instrumental]"

_HEADER = re.compile(r"^\s*\[[^\]]*\]\s*$")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def normalise_lyrics(lyrics: str) -> str:
    return (lyrics or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def lyrics_hash(lyrics: str) -> str:
    return hashlib.sha256(normalise_lyrics(lyrics).encode("utf-8")).hexdigest()


def is_header(line: str) -> bool:
    return bool(_HEADER.match(line))


def sung_lines(lyrics: str) -> list[int]:
    """Indexes (into the normalised lyrics' lines) of the lines that are sung: not blank, not a [section] header."""
    lines = normalise_lyrics(lyrics).split("\n")
    return [i for i, line in enumerate(lines) if line.strip() and not is_header(line) and _norm(line)]


def is_instrumental(lyrics: str) -> bool:
    return not sung_lines(lyrics)


def _chunks(chunks: Iterable[Any]) -> list[tuple[float, float, str]]:
    """(start, end, text) chunks, in time order; Whisper gives tuples, dicts with "timestamp" are accepted too."""
    out = []
    for c in chunks:
        if isinstance(c, dict):
            stamp = c.get("timestamp") or (c.get("start"), c.get("end"))
            start, end, text = stamp[0], stamp[1], c.get("text", "")
        else:
            start, end, text = c
        if start is None or not _norm(str(text)):
            continue
        start = float(start)
        end = float(end) if end is not None else start
        out.append((start, max(start, end), str(text)))
    return sorted(out, key=lambda c: c[0])


def _score(line: str, chunk: str) -> tuple[float, bool]:
    """Similarity of a lyric line to a chunk, and whether the chunk holds the line among others (so the next line
    can match the same chunk)."""
    if len(line) >= 6 and len(chunk) > len(line) + 3 and line in chunk:
        return 0.95, True
    ratio = difflib.SequenceMatcher(None, line, chunk).ratio()
    if len(chunk) > len(line) * 1.5:  # a chunk with more than one line: compare the line with its best stretch
        block = difflib.SequenceMatcher(None, chunk, line).find_longest_match(0, len(chunk), 0, len(line))
        if block.size >= max(6, int(len(line) * 0.7)):
            return max(ratio, block.size / len(line) * 0.9), True
    return ratio, False


def align(lyrics: str, chunks: Iterable[Any]) -> list[dict]:
    """Time each sung line of `lyrics` from a transcript's `chunks`, in order (repeated choruses match their own
    occurrence). Lines between two matched ones get a time spread between them; lines before the first or after the
    last match stay untimed. Returns [{"line", "start", "end", "matched"}] for the timed lines, or [] when fewer than
    MIN_MATCHED of the sung lines matched (the transcript is too far from the lyrics to trust)."""
    lines = normalise_lyrics(lyrics).split("\n")
    sung = sung_lines(lyrics)
    timed_chunks = _chunks(chunks)
    if not sung or not timed_chunks:
        return []
    texts = [_norm(c[2]) for c in timed_chunks]
    found: dict[int, tuple[float, float]] = {}
    pointer = 0
    for index in sung:
        line = _norm(lines[index])
        best, best_j, best_same = 0.0, -1, False
        for j in range(pointer, min(len(texts), pointer + LOOKAHEAD)):
            score, same = _score(line, texts[j])
            if score > best:
                best, best_j, best_same = score, j, same
        if best >= MATCH_RATIO:
            start, end, _ = timed_chunks[best_j]
            if best_same:  # several lines in one chunk: spread them over it in order
                previous = found.get(sung[sung.index(index) - 1]) if sung.index(index) > 0 else None
                if previous is not None and previous[0] >= start:
                    start = min(end, previous[0] + max(0.5, (end - start) / 4))
            found[index] = (start, end)
            pointer = best_j if best_same else best_j + 1
    if len(found) < MIN_MATCHED * len(sung):
        return []
    out = []
    matched = [i for i in sung if i in found]
    first, last = matched[0], matched[-1]
    for i in sung:
        if i < first or i > last:
            continue
        if i in found:
            out.append({"line": i, "start": round(found[i][0], 2), "end": round(found[i][1], 2), "matched": True})
            continue
        before = max(m for m in matched if m < i)
        after = min(m for m in matched if m > i)
        gap = [s for s in sung if before < s < after]
        share = (gap.index(i) + 1) / (len(gap) + 1)
        t = found[before][0] + (found[after][0] - found[before][0]) * share
        out.append({"line": i, "start": round(t, 2), "end": round(t, 2), "matched": False})
    return out


def segments(lyrics: str, timing: Sequence[dict], song_seconds: float, max_seconds: float) -> list[tuple[float, str]]:
    """Training windows of a song with the lyrics sung inside each: [(start seconds, lyrics)].

    A window starts at the song start and at each section (the first timed line after a [header], or the first timed
    line when there are no headers) and is `max_seconds` long; a start too close to the end is moved back so the
    window fits. A window holds the lines that start inside it (up to a second before its end), with their headers.
    When sung lines at the start of the song could not be timed, no window starts before the first timed line: what is
    sung there is not known, so it must not be called instrumental.
    Returns [] when the song fits in one window or has no timings (training then pairs the whole lyrics as before)."""
    if not timing or song_seconds <= max_seconds or max_seconds <= 0:
        return []
    lines = normalise_lyrics(lyrics).split("\n")
    times = {int(t["line"]): float(t["start"]) for t in timing if 0 <= int(t["line"]) < len(lines)}
    if not times:
        return []
    headers = {}  # line -> the header it falls under
    current = None
    for i, line in enumerate(lines):
        if is_header(line):
            current = i
        elif i in times:
            headers[i] = current
    starts = [0.0]
    seen_sections = set()
    for i in sorted(times):
        section = headers.get(i)
        if section not in seen_sections:
            seen_sections.add(section)
            starts.append(times[i])
    latest = song_seconds - max_seconds
    starts = sorted(min(max(0.0, s - 0.25), latest) for s in starts)
    first = min(times)
    if any(i < first for i in sung_lines(lyrics)):  # before close starts are merged, so the section keeps its own
        starts = [start for start in starts if start >= times[first] - 1.0]
    fitted = []
    for start in starts:
        if not fitted or start - fitted[-1] >= 1.0:
            fitted.append(round(start, 2))
    out = []
    for start in fitted[:MAX_SEGMENTS]:
        end = start + max_seconds - 1.0
        picked, shown = [], set()
        for i in sorted(times):
            if start - 0.5 <= times[i] < end:
                header = headers.get(i)
                if header is not None and header not in shown:
                    shown.add(header)
                    picked.append(lines[header].strip())
                picked.append(lines[i].strip())
        out.append((start, "\n".join(picked) if any(not is_header(p) for p in picked) else INSTRUMENTAL))
    return out


# ---- the file
def timing_path(dataset: str | Path, audio: str | Path) -> Path:
    from ..runsettings import _cache_name
    from .store import STORE_DIR, song_in_dataset

    root, song = song_in_dataset(dataset, audio)
    return root / STORE_DIR / (_cache_name(song, root)[:-3] + SUFFIX)


def write_timing(dataset: str | Path, audio: str | Path, lyrics: str, lines: list[dict], source: str,
                 source_stat: tuple[int, int] | None = None) -> Path:
    """`source_stat` is the song's (size, mtime_ns) taken before it was read (default: as it is now), so timings of a
    song that was replaced meanwhile are not taken for the new one's."""
    from .store import atomic_write

    if source_stat is None:
        stat = Path(audio).stat()
        source_stat = (stat.st_size, stat.st_mtime_ns)
    path = timing_path(dataset, audio)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"version": VERSION, "lyrics_sha256": lyrics_hash(lyrics), "source": source,
            "size": source_stat[0], "mtime_ns": source_stat[1],
            "matched": sum(1 for t in lines if t.get("matched")), "sung": len(sung_lines(lyrics)), "lines": lines}
    atomic_write(path, json.dumps(data, indent=1).encode("utf-8"))
    return path


def read_timing(dataset: str | Path, audio: str | Path, lyrics: str) -> list[dict] | None:
    """The song's line timings when they were made for exactly these lyrics and this audio file, else None. An empty
    list means the song was timed but the transcript did not match its lyrics well enough. A copied song may differ by
    2 s in its modification time (as for stems); a file of an older version, without size and time, is taken as is."""
    from .stems import COPY_MTIME_SLACK_NS

    path = timing_path(dataset, audio)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("version") != VERSION or data.get("lyrics_sha256") != lyrics_hash(lyrics):
        return None
    if "size" in data:
        try:
            stat = Path(audio).stat()
            if data["size"] != stat.st_size or abs(data["mtime_ns"] - stat.st_mtime_ns) > COPY_MTIME_SLACK_NS:
                return None
        except (OSError, KeyError, TypeError):
            return None
    lines = data.get("lines")
    if not isinstance(lines, list):
        return None
    return [{"line": int(t["line"]), "start": float(t["start"])} for t in lines
            if isinstance(t, dict) and "line" in t and "start" in t]


def needs_timing(dataset: str | Path, audio: str | Path, lyrics: str, redo: bool = False) -> bool:
    """True for a song with sung lyrics and no timings for them yet (or always, with `redo`)."""
    if is_instrumental(lyrics):
        return False
    return redo or read_timing(dataset, audio, lyrics) is None
