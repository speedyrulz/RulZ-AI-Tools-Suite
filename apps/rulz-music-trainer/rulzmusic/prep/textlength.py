"""How long captions and lyrics are in the text encoder's tokens. ACE-Step 1.5 and Stable Audio 3 read a fixed number of
tokens and drop the rest: the health check warns before a run, and the trainer logs it while encoding.

Torch-free and transformers-free (the WebUI process imports it). The health check counts with the model's own tokenizer
when its tokenizer.json is already in the Hugging Face cache (read with the `tokenizers` library, never downloaded), and
otherwise gives an estimate, which it says."""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

FAMILIES = ("acestep15", "stableaudio3")  # the families whose text is cut at a token limit
CHARS_PER_TOKEN = 3.5  # the estimate: on the high side for English; other scripts count one token per character


def estimate_tokens(text: str) -> int:
    ascii_chars = sum(1 for c in text if c < "\x80")
    return math.ceil(ascii_chars / CHARS_PER_TOKEN) + len(text) - ascii_chars


def warn_if_cut(log: logging.Logger, tokenizer: Any, text: str, mask: Any, limit: int, what: str) -> None:
    """Log that `text` was longer than the `limit` tokens the text encoder was given. `mask` is the attention mask of
    the cut encoding: only a full one can have been cut, and only then is the whole text tokenized to count it. Never
    raises and never changes what is encoded. An empty `what` says nothing."""
    try:
        if not what or int(mask.sum()) < limit:
            return
        ids = tokenizer(text, padding=False, max_length=None, truncation=False, return_tensors=None)["input_ids"]
        total = ids.shape[-1] if hasattr(ids, "shape") else len(ids)
    except Exception:  # noqa: BLE001  (a warning must not stop an encode)
        return
    if total > limit:
        log.warning("%s: %d tokens, but the text encoder reads only the first %d; the rest is cut off", what, total,
                    limit)


def _cached_tokenizer(repos: list[tuple[str, str]], cache_dir: str) -> Any:
    """The first of `repos` [(repo, file)] whose tokenizer.json is in the Hugging Face cache, loaded, else None."""
    try:
        from huggingface_hub import try_to_load_from_cache
        from tokenizers import Tokenizer

        for repo, name in repos:
            path = try_to_load_from_cache(repo, name, cache_dir=cache_dir or None)
            if isinstance(path, str) and Path(path).is_file():
                tokenizer = Tokenizer.from_file(path)
                tokenizer.no_truncation()
                tokenizer.no_padding()
                return tokenizer
    except Exception:  # noqa: BLE001  (no library, a damaged file: the estimate is used)
        return None
    return None


class TextCheck:
    """The health check's length test of one family's captions and lyrics, with the run's settings that change them."""

    def __init__(self, family: str = "acestep15", *, variant: str = "", hf_cache_dir: str = "",
                 audio_source: str = "mix", section_crops: bool = False, max_seconds: float = 30.0) -> None:
        if family not in FAMILIES:
            raise ValueError(f"no text length check for {family!r}")
        self.family, self.variant, self.hf_cache_dir = family, str(variant or ""), str(hf_cache_dir or "").strip()
        self.instrumental = audio_source == "instrumental"
        self.section_crops, self.max_seconds = bool(section_crops), float(max_seconds or 0)
        self._tokenizer: Any = False  # not looked for yet

    def _repos(self) -> list[tuple[str, str]]:
        if self.family == "acestep15":
            from ..families.acestep15.settings import MAIN_REPO, TEXT_FOLDER

            return [(MAIN_REPO, f"{TEXT_FOLDER}/tokenizer.json")]
        from ..families.stableaudio3.settings import REPOS, TEXT_FOLDER

        chosen = [REPOS[self.variant]] if self.variant in REPOS else []  # every variant has the same tokenizer
        return [(repo, f"{TEXT_FOLDER}/tokenizer.json") for repo in dict.fromkeys(chosen + list(REPOS.values()))]

    def count(self, text: str) -> tuple[int, bool]:
        """(tokens, whether the model's tokenizer counted them)."""
        if self._tokenizer is False:
            self._tokenizer = _cached_tokenizer(self._repos(), self.hf_cache_dir)
        if self._tokenizer is not None:
            return len(self._tokenizer.encode(text).ids), True
        return estimate_tokens(text), False

    def _too_long(self, text: str, limit: int) -> str:
        """"" when `text` fits, else how long it is, as words."""
        tokens, exact = self.count(text)
        if tokens <= limit:
            return ""
        if exact:
            return f"{tokens} tokens, and only the first {limit} are read"
        return (f"about {tokens} tokens (an estimate: the model's tokenizer is not on this computer), and only the "
                f"first {limit} are read")

    def issues(self, root: Path, song: Path, side: dict, seconds: float) -> list[tuple[str, str]]:
        """[(code, text)] of one song. `side` is its sidecar item, `seconds` its length (0 when unknown)."""
        if self.family == "stableaudio3":
            from ..families.stableaudio3.settings import TEXT_TOKENS, prompt_text

            long = self._too_long(prompt_text(side), TEXT_TOKENS)
            return [("long_caption", f"Caption too long: {long}. The end of the caption is cut off.")] if long else []
        from ..families.acestep15.settings import (LYRIC_TOKENS, TEXT_TOKENS, AceStepSettings, build_text_prompt)

        seconds = min(float(seconds or 0), AceStepSettings.cache_max_seconds)
        try:  # as the trainer writes it into the prompt
            duration = int(float(side.get("duration") or 0)) or int(seconds)
        except (TypeError, ValueError, OverflowError):
            duration = int(seconds)
        out = []
        long = self._too_long(build_text_prompt(side.get("caption", ""), side.get("bpm"),
                                                side.get("timesignature", ""), side.get("keyscale", ""), duration,
                                                side.get("custom_tag", "")), TEXT_TOKENS)
        if long:
            out.append(("long_caption", f"Caption too long: the prompt (caption, BPM, key and length) is {long}. The "
                                        "BPM, key and length are cut off first, then the end of the caption."))
        if self.instrumental:
            return out
        lyrics = str(side.get("lyrics") or "")
        windows = self._windows(root, song, lyrics, seconds)
        if windows:  # section crops: each crop is paired with the lines of its own window
            start, longest = max(windows, key=lambda w: self.count(w[1])[0])
            long = self._too_long(longest, LYRIC_TOKENS)
            if long:
                out.append(("long_lyrics", f"Lyrics too long in the section crop at {start:.0f} s: {long}. The last "
                                           "lines of that crop are cut off."))
        else:
            long = self._too_long(lyrics, LYRIC_TOKENS)
            if long:
                out.append(("long_lyrics", f"Lyrics too long: {long}. The song trains without the words after that."))
        return out

    def _windows(self, root: Path, song: Path, lyrics: str, seconds: float) -> list[tuple[float, str]]:
        if not self.section_crops or not lyrics:
            return []
        from .timing import read_timing, segments

        lines = read_timing(root, song, lyrics)
        return segments(lyrics, lines, seconds, self.max_seconds) if lines else []
