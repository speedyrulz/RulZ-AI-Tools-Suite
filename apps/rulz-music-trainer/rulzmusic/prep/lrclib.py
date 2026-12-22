# Adapted from ComfyUI-YuE2-Trainer yue2_trainer/sidecars.py (Apache-2.0, same author)
from __future__ import annotations
import json
import logging
import re
from pathlib import Path
from typing import Optional
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from rulzmusic import __version__
from rulzmusic.scores.lyrics import _CJK, normalise_words

LOG = logging.getLogger(__name__)
_NO_SPACES = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff]")  # Thai, Lao, Burmese, Khmer: words run together

def file_metadata(path: Path) -> dict:
    """artist/title/duration from tags (mutagen) or an 'Artist - Title' file name."""
    meta = {"artist": None, "title": None, "duration": None}
    try:
        import mutagen
        tags = mutagen.File(str(path), easy=True)
        if tags is not None:
            meta["artist"] = (tags.get("artist") or [None])[0]
            meta["title"] = (tags.get("title") or [None])[0]
            meta["duration"] = float(tags.info.length) if getattr(tags, "info", None) else None
    except Exception as exc:  # noqa: BLE001
        LOG.debug("mutagen failed on %s: %s", path, exc)
    if not meta["title"] or not meta["artist"]:
        artist, title = parse_stem(path.stem)
        meta["artist"] = meta["artist"] or artist
        meta["title"] = meta["title"] or title
    return meta


def parse_stem(stem: str) -> tuple[Optional[str], str]:
    stem = re.sub(r"^\d{1,3}[\s._-]+", "", stem)                      # track numbers
    stem = re.sub(r"\[(official|lyrics?|audio|video|hd|4k)[^\]]*\]", "", stem, flags=re.I)
    stem = re.sub(r"\((official|lyrics?|audio|video|hd|4k)[^)]*\)", "", stem, flags=re.I)
    parts = re.split(r"\s+-\s+|\s+–\s+|_-_", stem, maxsplit=1)
    if len(parts) == 2:
        return parts[0].strip() or None, parts[1].strip()
    return None, stem.replace("_", " ").strip()


def _get(url, params, headers, timeout):
    try:
        import requests
    except ImportError:
        request = Request(url + "?" + urlencode(params), headers=headers)
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    response = requests.get(url, params=params, headers=headers, timeout=timeout)
    response.raise_for_status()
    return response.json()


def _within(candidate, duration, tolerance) -> bool:
    """True when the candidate has a duration and it is within `tolerance` seconds of the file's (a candidate without
    one is never accepted)."""
    try:
        length = float(candidate.get("duration") or 0)
    except (TypeError, ValueError):
        return False
    return length > 0 and abs(length - duration) <= tolerance


def fetch(artist, title, duration, timeout=15.0, tolerance=3.0):
    """lrclib's lyrics of the recording, or None when it has none. A lookup that fails (offline, server error) raises:
    that is not the same as "not found"."""
    headers = {"User-Agent": f"RulZ-Music-Trainer/{__version__}"}
    def pack(c):
        return {"lyrics": c["plainLyrics"].strip(), "artist": c.get("artistName"),
                "title": c.get("trackName"), "duration": c.get("duration")}
    if artist and duration:
        try:
            hit = _get("https://lrclib.net/api/get", {"artist_name": artist, "track_name": title,
                       "duration": int(round(duration))}, headers, timeout)
        except Exception:  # not found is an HTTP error here; the search below tells whether the site works
            hit = None
        if hit and hit.get("plainLyrics") and _within(hit, duration, tolerance):
            return pack(hit)
    params = {"track_name": title}
    if artist:
        params["artist_name"] = artist
    if not duration:
        return None  # without the file's length a search hit cannot be told from another recording
    try:
        found = _get("https://lrclib.net/api/search", params, headers, timeout)
    except Exception as exc:
        LOG.warning("LRCLIB lookup failed: %s", exc)
        raise
    candidates = [c for c in found if c.get("plainLyrics") and _within(c, duration, tolerance)]
    if not candidates:
        return None
    candidates.sort(key=lambda c: abs(float(c["duration"]) - duration))
    return pack(candidates[0])


def match_score(lyrics: str, transcript: str) -> float:
    """Fraction of distinct transcript words that occur in the lyrics: words of 3 letters or more in any script, single
    CJK characters, and runs of 3 characters where words are written without spaces (Thai and its neighbours)."""
    def tokens(text):
        out = set()
        for word in normalise_words(text):  # section tags such as [Verse 1] are already dropped
            if _NO_SPACES.search(word):
                out.update(word[i:i + 3] for i in range(max(1, len(word) - 2)))
            elif len(word) >= 3 or _CJK.match(word):
                out.add(word)
        return out
    have, want = tokens(lyrics), tokens(transcript)
    if not want:
        return 0.0
    return len(want & have) / len(want)


