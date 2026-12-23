"""Melody and lyric overlap checks against training songs."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import numpy as np

from rulzmusic.prep.analysis import CQT_MIN_RATE

from .lyrics import _CJK

CHROMA_HOP_SECONDS = 0.25
CHROMA_VERSION = 1  # bump when chroma() changes: the training songs' chroma is cached (prep/chroma_cache.py)
MELODY_WINDOW_SECONDS = 10.0
# Measured 2026-11-29 with tools/eval_memorization.py on JamendoLyrics' 20 English songs: a 30 s excerpt of a song
# scored at least 0.999 against it, re-encoded at 96 kbps 0.989, 2 semitones higher 0.982, 6% faster 0.936 to 0.981;
# excerpts against the 19 other songs scored at most 0.954 (380 pairs). At 0.955 nothing different is flagged and every
# plain, re-encoded or transposed copy is; half of the faster copies are missed (the windows drift out of line).
# Renders match by chance more closely than real songs do: on a real run (RTX 5090, 8 training songs) the base model's
# own step-0 renders reached 0.954 against the training songs, and a step-100 render 0.957. The threshold sits between
# that and the lowest copy (0.982).
MELODY_THRESHOLD = 0.975
LYRIC_NGRAM = 6
LYRIC_THRESHOLD = 0.3  # not measured: a render whose transcript shares 30% of its 6-word runs with one training song


def chroma(wave: np.ndarray, sr: int) -> np.ndarray:
    """Return frame-normalised CQT chroma at approximately the configured hop."""
    import librosa

    wave = np.asarray(wave, dtype=np.float32)
    if not wave.size:
        return np.zeros((12, 0), dtype=np.float32)
    if sr < CQT_MIN_RATE:
        wave, sr = librosa.resample(wave, orig_sr=sr, target_sr=22050), 22050
    # CQT's seven octaves require a hop divisible by 64 for downsampling.
    hop = max(64, round(sr * CHROMA_HOP_SECONDS / 64) * 64)
    values = librosa.feature.chroma_cqt(y=wave, sr=sr, hop_length=hop)
    norms = np.linalg.norm(values, axis=0, keepdims=True)
    return np.divide(values, norms, out=np.zeros_like(values), where=norms > 0)


def melody_copy(render: np.ndarray, track: np.ndarray) -> float:
    """Best mean frame cosine of a MELODY_WINDOW_SECONDS stretch of the render against an equally long stretch of the
    track, over every time offset and all 12 key shifts (0..1)."""
    render, track = np.asarray(render, dtype=np.float32), np.asarray(track, dtype=np.float32)
    window = round(MELODY_WINDOW_SECONDS / CHROMA_HOP_SECONDS)
    n, m = render.shape[1], track.shape[1]
    if n < window or m < window:
        return 0.0
    shifted = np.concatenate([np.roll(render, shift, axis=0).T for shift in range(12)])  # [12 * n, 12 bins]
    sim = (shifted @ track).reshape(12, n, m)  # frame cosines for every key shift
    # sums[:, j + 1]: the last `window` frames of the diagonal ending at render frame i and track frame j; one loop over
    # the render's frames (a few hundred), each a vector operation over every shift and track frame
    sums, after = np.zeros((12, m + 1), dtype=np.float64), np.zeros((12, m + 1), dtype=np.float64)
    best = 0.0
    for i in range(n):
        np.add(sums[:, :-1], sim[:, i], out=after[:, 1:])
        if i >= window:  # the frame that falls out of the window
            after[:, window + 1:] -= sim[:, i - window, :m - window]
        sums, after = after, sums
        if i >= window - 1:
            best = np.maximum(best, sums[:, window:].max())
    return float(np.clip(best / window, 0.0, 1.0))


def _ngrams(text: str) -> list[tuple[str, ...]]:
    text = re.sub(r"\[[^\]]*\]", " ", unicodedata.normalize("NFKC", text or "").casefold())
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    # Chinese, Japanese and Korean characters count one by one, as in the word error rate (line breaks differ between a
    # transcript and the lyrics, and there are no spaces). Each is worth half a word: a run of 6 matches by chance.
    words = _CJK.sub(lambda m: f" {m.group(0)} ", text).split()
    halves = [1 if _CJK.match(w) else 2 for w in words]
    grams, end, size = [], 0, 0
    for start in range(len(words)):
        while size < 2 * LYRIC_NGRAM and end < len(words):
            size += halves[end]
            end += 1
        if size < 2 * LYRIC_NGRAM:
            break
        grams.append(tuple(words[start:end]))
        size -= halves[start]
    return grams


@lru_cache(maxsize=1024)
def _gram_set(text: str) -> frozenset[tuple[str, ...]]:
    """A training song's six-grams: every render of a run is compared with the same songs."""
    return frozenset(_ngrams(text))


def lyric_overlap(transcript: str, lyrics: str, exclude: str = "") -> float:
    """Share of eligible transcript six-grams appearing in a training lyric."""
    excluded = set(_ngrams(exclude))
    grams = [gram for gram in _ngrams(transcript) if gram not in excluded]
    found = set(_ngrams(lyrics))
    return sum(gram in found for gram in grams) / len(grams) if grams else 0.0


def check(render_chroma: np.ndarray, tracks: dict[str, np.ndarray], transcript: str | None,
          lyrics: dict[str, str], prompt_lyrics: str = "") -> dict:
    """Return the strongest training-song matches and the threshold flag."""
    melody_scores = {name: melody_copy(render_chroma, value) for name, value in tracks.items()}
    melody_track = max(melody_scores, key=melody_scores.get) if melody_scores else None
    melody = melody_scores[melody_track] if melody_track is not None else 0.0
    lyric_scores = {}
    if transcript is not None and lyrics:  # lyric_overlap for every song, with the render's side worked out once
        excluded = set(_ngrams(prompt_lyrics))
        grams = [gram for gram in _ngrams(transcript) if gram not in excluded]
        for name, value in lyrics.items():
            found = _gram_set(value)
            lyric_scores[name] = sum(gram in found for gram in grams) / len(grams) if grams else 0.0
    lyrics_track = max(lyric_scores, key=lyric_scores.get) if lyric_scores else None
    lyric_score = lyric_scores[lyrics_track] if lyrics_track is not None else (0.0 if transcript is not None else None)
    return {"melody": melody, "melody_track": melody_track, "lyrics": lyric_score, "lyrics_track": lyrics_track,
            "flagged": melody >= MELODY_THRESHOLD or (lyric_score is not None and lyric_score >= LYRIC_THRESHOLD)}
