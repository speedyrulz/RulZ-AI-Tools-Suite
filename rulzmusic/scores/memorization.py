"""Melody and lyric overlap checks against training songs."""
from __future__ import annotations

import re
import unicodedata

import numpy as np

CHROMA_HOP_SECONDS = 0.25
MELODY_WINDOW_SECONDS = 10.0
# Placeholders until measured with tools/eval_memorization.py.
MELODY_THRESHOLD = 0.9
LYRIC_NGRAM = 6
LYRIC_THRESHOLD = 0.3


def chroma(wave: np.ndarray, sr: int) -> np.ndarray:
    """Return frame-normalised CQT chroma at approximately the configured hop."""
    import librosa

    # CQT's seven octaves require a hop divisible by 64 for downsampling.
    hop = max(64, round(sr * CHROMA_HOP_SECONDS / 64) * 64)
    if not np.asarray(wave).size:
        return np.zeros((12, 0), dtype=np.float32)
    values = librosa.feature.chroma_cqt(y=np.asarray(wave, dtype=np.float32), sr=sr, hop_length=hop)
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
    shifted = np.stack([np.roll(render, shift, axis=0) for shift in range(12)])  # [12, 12 bins, n]
    sim = np.einsum("skn,km->snm", shifted, track)  # [12, n, m] frame cosines for every key shift
    # cumulative sums along the diagonals: run[:, i, j] = sim[:, i, j] + run[:, i - 1, j - 1]; one loop over the
    # render's frames (a few hundred), each a vector operation over every shift and track frame
    run = np.zeros((12, n + 1, m + 1), dtype=np.float64)
    for i in range(n):
        run[:, i + 1, 1:] = run[:, i, :-1] + sim[:, i, :]
    # a window of `window` frames ending at render frame i and track frame j
    sums = run[:, window:, window:] - run[:, :-window, :-window]
    return float(np.clip(sums.max() / window, 0.0, 1.0))


def _ngrams(text: str) -> list[tuple[str, ...]]:
    text = re.sub(r"\[[^\]]*\]", " ", unicodedata.normalize("NFKC", text or "").casefold())
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    words = text.split()
    return [tuple(words[i:i + LYRIC_NGRAM]) for i in range(len(words) - LYRIC_NGRAM + 1)]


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
    lyric_scores = ({name: lyric_overlap(transcript, value, prompt_lyrics) for name, value in lyrics.items()}
                    if transcript is not None else {})
    lyrics_track = max(lyric_scores, key=lyric_scores.get) if lyric_scores else None
    lyric_score = lyric_scores[lyrics_track] if lyrics_track is not None else (0.0 if transcript is not None else None)
    return {"melody": melody, "melody_track": melody_track, "lyrics": lyric_score, "lyrics_track": lyrics_track,
            "flagged": melody >= MELODY_THRESHOLD or (lyric_score is not None and lyric_score >= LYRIC_THRESHOLD)}
