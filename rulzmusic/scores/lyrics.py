"""Lyric accuracy of a render: Whisper transcribes it and the transcript is compared with the expected lyrics.

The WER helpers live here (tools/eval_lyrics.py imports them). Normalisation (both sides): Unicode NFKC, lower case,
section tags such as `[Chorus]` removed, apostrophes dropped ("don't" -> "dont"), every other punctuation or symbol
character turned into a space, whitespace collapsed. Words are whitespace-separated tokens, except that every Chinese,
Japanese kana or Korean character is a token of its own (those scripts have no spaces).
"""
from __future__ import annotations

import logging
import re
import unicodedata

import numpy as np

log = logging.getLogger(__name__)

WHISPER_REPO = "openai/whisper-large-v3"
_TAG = re.compile(r"\[[^\]]*\]")
_APOSTROPHES = "'’‘`´"
_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")


def normalize(text: str) -> str:
    """Lower case, no section tags, no punctuation, single spaces (see the module text)."""
    text = unicodedata.normalize("NFKC", text or "").casefold()
    text = _TAG.sub(" ", text)
    text = "".join(c for c in text if c not in _APOSTROPHES)
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(text.split())


def normalise_words(text: str) -> list[str]:
    """The tokens WER counts: the normalised text's words, with each CJK character on its own."""
    spaced = _CJK.sub(lambda m: f" {m.group(0)} ", normalize(text))
    return spaced.split()


words = normalise_words  # the name tools/eval_lyrics.py has always used


def edit_distance(a: list, b: list) -> int:
    """Levenshtein distance between two sequences (insert, delete, substitute, each 1)."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def rate(edits: int, length: int) -> float:
    """edits / length; with an empty reference 0.0 for no edits and 1.0 otherwise."""
    if length == 0:
        return 0.0 if edits == 0 else 1.0
    return edits / length


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate of `hypothesis` against `reference` (an empty reference: 0.0, or 1.0 when words were heard)."""
    ref, hyp = normalise_words(reference), normalise_words(hypothesis)
    return rate(edit_distance(ref, hyp), len(ref))


class LyricScorer:
    """Whisper large-v3 on the whole render (no vocal separation: it measured no better in 0.3.0)."""

    def __init__(self, device: str, hf_cache_dir: str | None = None):
        from rulzmusic import prepare
        from rulzmusic.prep.whisper import WhisperTranscriber

        path = prepare.download_model(WHISPER_REPO, hf_cache_dir)
        self.device = device
        self.transcriber = WhisperTranscriber(path, device)

    def _require(self):
        if self.transcriber is None:
            raise RuntimeError("the lyric scorer is closed")
        return self.transcriber

    def score(self, wave: np.ndarray, sr: int, expected_lyrics: str) -> dict:
        """`{"wer": float | None, "transcript": str}`; wer is None when the expected lyrics have no words."""
        from rulzmusic.prep.omni import resample

        transcriber = self._require()
        out = transcriber.transcribe(resample(np.asarray(wave, dtype=np.float32), sr, 16000))
        transcript = str(out.get("text") or "")
        value = wer(expected_lyrics, transcript) if normalise_words(expected_lyrics) else None
        return {"wer": value, "transcript": transcript}

    def to(self, device: str) -> None:
        """Move the model (offload to "cpu" and back). Half precision on CUDA, float32 on the CPU."""
        import torch

        transcriber = self._require()
        target = torch.device(device)
        dtype = torch.float16 if target.type == "cuda" else torch.float32
        transcriber.model.to(target, dtype)
        transcriber.device, transcriber.dtype = target, dtype
        self.device = device

    def close(self) -> None:
        if self.transcriber is not None:
            self.transcriber.close()
        self.transcriber = None
