"""ACE-Step's annotation models: the transcriber (lyrics with section tags and the language) and the captioner (a
detailed description of the music). Both are Qwen2.5-Omni-7B fine-tunes (MIT), used through the thinker-only class of
transformers: audio in, text out, no speech output.

Prompts (the model cards): "*Task* Transcribe this audio in detail" and "*Task* Describe this audio in detail", the
task text first and then the audio, with the chat template's own default system message.

Audio length: Qwen2.5-Omni's feature extractor (`preprocessor_config.json`: `chunk_length` 300 s, `n_samples`
4,800,000 at 16 kHz) pads every clip to 300 s and TRUNCATES anything longer without a warning. A song over the limit
would lose its end, so a song longer than `MAX_WINDOW_SECONDS` (240 s, inside the limit with room to spare) is cut into
windows. The transcriber cuts at the quietest moment near each boundary and joins the windows' lyrics; the captioner
describes the middle window (one description of the song, the part with the full arrangement).

The models are loaded and freed by the caller one at a time (`close()` frees the memory).
"""
from __future__ import annotations

import gc
import logging
import re
from typing import Any, Callable

import numpy as np

log = logging.getLogger("rulzmusic")

TRANSCRIBER_REPO = "ACE-Step/acestep-transcriber"
CAPTIONER_REPO = "ACE-Step/acestep-captioner"
TRANSCRIBE_PROMPT = "*Task* Transcribe this audio in detail"
CAPTION_PROMPT = "*Task* Describe this audio in detail"
SAMPLE_RATE = 16000  # the processor's own rate is read when it is loaded; this is the fallback
PROCESSOR_LIMIT_SECONDS = 300.0  # Qwen2.5-Omni's feature extractor truncates beyond this
MAX_WINDOW_SECONDS = 240.0
BOUNDARY_SEARCH_SECONDS = 10.0  # the transcriber's windows are cut at the quietest point within this of a boundary
TRANSCRIBE_MAX_NEW_TOKENS = 2048  # a four-minute song is some 400 words (about 800 tokens; CJK and loops more)
CAPTION_MAX_NEW_TOKENS = 512
# A greedy answer that used up the token limit ran into a decoder loop ("doo do do do ..." to the end). Measured on
# JamendoLyrics' 20 English songs, 3 looped: in one the loop began in the intro and the song lost every word, in the
# other two it began near the end and collapsing it left good lyrics. Such a window is asked once more with this
# n-gram block, and the retry is kept only when it ends on its own and the first answer (loops collapsed) has fewer
# than RETRY_KEEP_RATIO of its words, i.e. the loop ate most of the song. The block on every song, or keeping every
# retry, made other songs worse (the model dodges the block by varying the loop: "Aaa han", "Aaa gan", ...).
RETRY_NO_REPEAT_NGRAM = 12
RETRY_KEEP_RATIO = 1 / 3
INSTRUMENTAL = "[Instrumental]"
PRECISIONS = ("bf16", "nf4")


# ----------------------------------------------------------------------------------------------------------------
# Audio
# ----------------------------------------------------------------------------------------------------------------

def to_mono(wave: np.ndarray) -> np.ndarray:
    """Float32 mono from (n,), (n, channels) or (channels, n) audio (the shorter axis is the channels)."""
    w = np.asarray(wave, dtype=np.float32)
    if w.ndim == 2:
        w = w.mean(axis=1 if w.shape[1] < w.shape[0] else 0)
    return np.ascontiguousarray(w.reshape(-1))


def resample(wave: np.ndarray, sr: int, target: int) -> np.ndarray:
    """Mono `wave` at `sr` as float32 at `target`. Anti-aliased, through PyAV's resampler (already a requirement)."""
    wave = to_mono(wave)
    if int(sr) == int(target) or wave.size == 0:
        return wave
    import av
    from av.audio.frame import AudioFrame

    resampler = av.AudioResampler(format="flt", layout="mono", rate=int(target))
    frame = AudioFrame.from_ndarray(wave.reshape(1, -1), format="flt", layout="mono")
    frame.sample_rate = int(sr)
    frames = list(resampler.resample(frame)) + list(resampler.resample(None))
    parts = [f.to_ndarray().reshape(-1) for f in frames]
    return np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, dtype=np.float32)


def window_bounds(wave: np.ndarray, sr: int, max_seconds: float = MAX_WINDOW_SECONDS,
                  search_seconds: float = BOUNDARY_SEARCH_SECONDS) -> list[tuple[int, int]]:
    """Sample ranges `(start, end)` covering the wave, none longer than `max_seconds`. A boundary is moved to the
    quietest 50 ms block within `search_seconds` before the nominal cut, so a sung line is rarely cut in half."""
    n = len(wave)
    size = int(max_seconds * sr)
    if n <= size:
        return [(0, n)]
    block = max(1, int(0.05 * sr))
    search = int(search_seconds * sr)
    bounds: list[tuple[int, int]] = []
    start = 0
    while n - start > size:
        lo = max(start + size - search, start + block)
        hi = start + size
        seg = np.abs(wave[lo:hi])
        blocks = len(seg) // block
        cut = hi
        if blocks >= 1:
            energy = seg[: blocks * block].reshape(blocks, block).mean(axis=1)
            cut = lo + int(np.argmin(energy)) * block + block // 2
        bounds.append((start, cut))
        start = cut
    bounds.append((start, n))
    return bounds


def middle_window(wave: np.ndarray, sr: int, max_seconds: float = MAX_WINDOW_SECONDS) -> np.ndarray:
    size = int(max_seconds * sr)
    if len(wave) <= size:
        return wave
    start = (len(wave) - size) // 2
    return wave[start:start + size]


# ----------------------------------------------------------------------------------------------------------------
# Answers
# ----------------------------------------------------------------------------------------------------------------

_FENCE = re.compile(r"^\s*```[A-Za-z]*\s*$")
_LANG_HEADER = re.compile(r"^\s*#+\s*languages?\s*:?\s*(.*)$", re.IGNORECASE)
_LYRICS_HEADER = re.compile(r"^\s*#+\s*lyrics?\s*:?\s*(.*)$", re.IGNORECASE)
_ROLE_LINE = re.compile(r"^\s*(assistant|system|user)\s*:?\s*$", re.IGNORECASE)
_CHATTER = re.compile(r"^\s*(sure|certainly|of course|okay|ok|here(?:'s| is| are)|the (?:transcription|lyrics|audio)|"
                      r"transcription|i (?:can|will|have|hear)|this (?:audio|song))\b.*[:.]\s*$", re.IGNORECASE)
_CAPTION_INTRO = re.compile(r"^\s*(sure|certainly|of course|okay|ok|here(?:'s| is| are))\b"
                            r"(?:.*:|[^.]*\b(?:description|caption)\b[^.]*\.)\s*$", re.IGNORECASE)
_TAG = re.compile(r"\[[^\]]*\]")


def _strip_chatter(lines: list[str], chatter: re.Pattern = _CHATTER) -> list[str]:
    out = [ln for ln in lines if not _FENCE.match(ln) and not _ROLE_LINE.match(ln)]
    while out and (not out[0].strip() or (chatter.match(out[0]) and not out[0].lstrip().startswith("["))):
        out.pop(0)
    return out


def has_words(lyrics: str) -> bool:
    """True when the text holds anything but section tags and whitespace."""
    return bool(re.search(r"\w", _TAG.sub(" ", lyrics or "")))


def word_count(lyrics: str) -> int:
    """Words in the text, section tags not counted."""
    return sum(1 for token in _TAG.sub(" ", lyrics or "").split() if re.search(r"\w", token))


def _collapse_loops(text: str) -> str:
    from . import sections

    return sections.collapse_loops(text)


def _clean_language(raw: str) -> str | None:
    """`en`, `zh`, `pt-BR` from the model's language line (the first code in it); None for none/unknown."""
    m = re.search(r"[A-Za-z]+(?:[-_][A-Za-z]+)?", raw or "")
    if not m:
        return None
    parts = m.group(0).replace("_", "-").split("-")
    if not 2 <= len(parts[0]) <= 3 or parts[0].lower() in ("nan", "n"):  # "none", "unknown", a word instead of a code
        return None
    return parts[0].lower() + ("-" + parts[1].upper() if len(parts) > 1 else "")


def parse_transcript(text: str, collapse: bool = True) -> dict[str, Any]:
    """The transcriber's answer as `{"language": str | None, "lyrics": str}`.

    The model answers `# Languages`, a language code, a blank line, `# Lyrics` and the sectioned lyrics. Missing
    headers are tolerated (no language header: language None; no lyrics header: everything after the language line,
    or the whole answer). Leading chatter, code fences and role lines are dropped, and lines a looping model repeated
    are collapsed (`sections.collapse_loops`). Lyrics without a single word become `[Instrumental]`."""
    lines = _strip_chatter((text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"))
    language: str | None = None
    body: list[str] = []
    mode = "start"  # start -> language -> after_language / lyrics
    seen_lyrics_header = False
    for ln in lines:
        m_lang = _LANG_HEADER.match(ln)
        m_lyr = _LYRICS_HEADER.match(ln)
        if m_lang and mode == "start":
            if m_lang.group(1).strip():
                language = _clean_language(m_lang.group(1))
                mode = "after_language"
            else:
                mode = "language"
            continue
        if m_lyr and not seen_lyrics_header:
            seen_lyrics_header = True
            mode = "lyrics"
            if m_lyr.group(1).strip():
                body.append(m_lyr.group(1))
            continue
        if mode == "language":
            if ln.strip():
                language = _clean_language(ln)
                mode = "after_language"
            continue
        body.append(ln)
    lyrics = re.sub(r"\n{3,}", "\n\n", "\n".join(body).strip())
    if collapse and lyrics:
        lyrics = _collapse_loops(lyrics).strip()
    if not has_words(lyrics):
        lyrics = INSTRUMENTAL
    return {"language": language, "lyrics": lyrics}


def clean_caption(text: str) -> str:
    """The captioner's answer without code fences, role lines, an introduction ("Here is the description:") and
    surrounding blank space. A first line such as "This song is ..." is the caption itself."""
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines = [ln.rstrip() for ln in _strip_chatter(raw, _CAPTION_INTRO)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def join_transcripts(answers: list[str], parsed: list[dict[str, Any]]) -> dict[str, Any]:
    """One result from the windows' parsed answers: the first language found, the lyrics joined by blank lines
    (windows without words skipped), loops collapsed, `[Instrumental]` when no window has a word."""
    language = next((p["language"] for p in parsed if p.get("language")), None)
    pieces = [p["lyrics"] for p in parsed if p["lyrics"] != INSTRUMENTAL]
    lyrics = "\n\n".join(pieces).strip()
    if lyrics:
        lyrics = _collapse_loops(lyrics).strip()
    if not has_words(lyrics):
        lyrics = INSTRUMENTAL
    return {"language": language, "lyrics": lyrics, "text": "\n---\n".join(answers)}


# ----------------------------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------------------------

def quantization_config(precision: str):
    """bitsandbytes 4-bit (NF4, double quantisation, bf16 compute) for `nf4`, None for `bf16`."""
    if precision in ("", "bf16", "none"):
        return None
    if precision != "nf4":
        raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}, not {precision!r}")
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                              bnb_4bit_use_double_quant=True)


def load_omni(model_name: str, device: str, precision: str, cache_dir: str | None = None):
    """`(processor, thinker model)` of a Qwen2.5-Omni checkpoint. `nf4` needs bitsandbytes and a CUDA device."""
    import torch
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

    dev = torch.device(device)
    if precision == "nf4" and dev.type != "cuda":
        raise ValueError("nf4 needs a CUDA device; use --precision bf16 on the CPU")
    kwargs: dict[str, Any] = {"cache_dir": cache_dir} if cache_dir else {}
    processor = Qwen2_5OmniProcessor.from_pretrained(model_name, **kwargs)
    if precision == "nf4":
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            model_name, quantization_config=quantization_config(precision),
            device_map={"": str(dev) if dev.index is not None else "cuda:0"}, **kwargs)
    else:
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(model_name, dtype=dtype, **kwargs)
        model.to(dev)
    return processor, model.eval()


class _OmniModel:
    """One Qwen2.5-Omni thinker with its processor. `loader` is replaced in tests."""

    repo = ""

    def __init__(self, model_name: str | None = None, device: str = "cuda", precision: str = "bf16",
                 cache_dir: str | None = None, loader: Callable[..., tuple[Any, Any]] | None = None) -> None:
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}, not {precision!r}")
        self.model_name = model_name or self.repo
        self.device = device
        self.precision = precision
        log.info("loading %s (%s)", self.model_name, precision)
        self.processor, self.model = (loader or load_omni)(self.model_name, device, precision, cache_dir)
        extractor = getattr(self.processor, "feature_extractor", None)
        self.sample_rate = int(getattr(extractor, "sampling_rate", 0) or SAMPLE_RATE)

    def close(self) -> None:
        """Drop the model and processor and give the GPU memory back."""
        self.model = None
        self.processor = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # freeing is best effort
            pass

    def _ask(self, wave16k: np.ndarray, prompt: str, max_new_tokens: int, **generate_kwargs) -> str:
        """One greedy answer to `prompt` about `wave16k` (mono at the processor's rate, within the length limit).
        `self.hit_limit` tells afterwards whether the answer used up `max_new_tokens`."""
        if self.model is None or self.processor is None:
            raise RuntimeError("the model was closed")
        import torch

        conversation = [{"role": "user", "content": [{"type": "text", "text": prompt},
                                                      {"type": "audio", "audio": wave16k}]}]
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=text, audio=[wave16k], sampling_rate=self.sample_rate, return_tensors="pt",
                                padding=True)
        inputs = inputs.to(self.model.device)
        if "input_features" in inputs:
            inputs["input_features"] = inputs["input_features"].to(self.model.dtype)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, **generate_kwargs)
        generated = out[:, inputs["input_ids"].shape[1]:]
        self.hit_limit = generated.shape[1] >= max_new_tokens
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0]


class AceStepTranscriber(_OmniModel):
    """ACE-Step's transcriber: lyrics with section tags and the language."""

    repo = TRANSCRIBER_REPO
    hit_limit = False
    name = "acestep"

    def transcribe(self, wave: np.ndarray, sr: int = SAMPLE_RATE) -> dict[str, Any]:
        """`{"language", "lyrics", "text"}` for one song (mono or stereo `wave` at `sr`; any length). `text` holds the
        raw answers (one per window, joined by a line of `---`)."""
        w = resample(wave, sr, self.sample_rate)
        windows = window_bounds(w, self.sample_rate)
        if len(windows) > 1:
            log.info("song is %.0f s: transcribing in %d windows", len(w) / self.sample_rate, len(windows))
        answers, parsed = [], []
        for start, end in windows:
            answer = self._ask(w[start:end], TRANSCRIBE_PROMPT, TRANSCRIBE_MAX_NEW_TOKENS)
            if self.hit_limit:
                retry = self._ask(w[start:end], TRANSCRIBE_PROMPT, TRANSCRIBE_MAX_NEW_TOKENS,
                                  no_repeat_ngram_size=RETRY_NO_REPEAT_NGRAM)
                first_words = word_count(parse_transcript(answer)["lyrics"])
                retry_words = word_count(parse_transcript(retry)["lyrics"])
                kept = not self.hit_limit and first_words < RETRY_KEEP_RATIO * retry_words
                log.info("transcript ran into a loop (%d words left): asked again without repeats (%d words, %s)",
                         first_words, retry_words, "kept" if kept else "first answer kept")
                if kept:
                    answer = retry
            answers.append(answer)
            parsed.append(parse_transcript(answer, collapse=False))
        return join_transcripts(answers, parsed)


class AceStepCaptioner(_OmniModel):
    """ACE-Step's captioner: a detailed description of the music."""

    repo = CAPTIONER_REPO
    name = "acestep-captioner"

    def caption(self, wave: np.ndarray, sr: int = SAMPLE_RATE) -> str:
        w = middle_window(resample(wave, sr, self.sample_rate), self.sample_rate)
        return clean_caption(self._ask(w, CAPTION_PROMPT, CAPTION_MAX_NEW_TOKENS))
