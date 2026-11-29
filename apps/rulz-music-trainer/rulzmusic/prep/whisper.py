# Adapted from ComfyUI-YuE2-Trainer yue2_trainer/sidecars.py (Apache-2.0, same author)
from __future__ import annotations
import gc
import logging
import re
from typing import Optional
import numpy as np
import torch

LOG = logging.getLogger(__name__)
DEFAULT_WHISPER = "openai/whisper-large-v3"


class WhisperTranscriber:
    """Whisper through the model API directly (no ASR pipeline, no torchcodec dependency)."""

    CHUNK = 30 * 16000
    MIN_WINDOW = 16000  # a last window shorter than 1 s is dropped: silence padding would be transcribed as words

    def __init__(self, model: str = DEFAULT_WHISPER, device: str = "cuda", dtype=None):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.device = torch.device(device)
        self.dtype = dtype or (torch.float16 if self.device.type == "cuda" else torch.float32)
        LOG.info("loading %s", model)
        self.processor = WhisperProcessor.from_pretrained(model)
        self.model = WhisperForConditionalGeneration.from_pretrained(model, dtype=self.dtype)
        self.model.to(self.device).eval()

    def close(self):
        self.model = None
        self.processor = None
        gc.collect()  # the weights must be unreachable before the cache is emptied, or the memory stays reserved
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _features(self, pieces: list[np.ndarray]) -> torch.Tensor:
        feats = self.processor(pieces, sampling_rate=16000, return_tensors="pt").input_features
        return feats.to(self.device, self.dtype)

    @torch.no_grad()
    def detect_language(self, wave16k: np.ndarray, windows: int = 3) -> Optional[str]:
        """Majority vote over the loudest windows so instrumental passages do not decide the language."""
        try:
            starts = list(range(0, max(1, len(wave16k) - self.CHUNK + 1), self.CHUNK // 2)) or [0]
            starts.sort(key=lambda i: -float(np.abs(wave16k[i:i + self.CHUNK]).mean()))
            votes: dict[str, int] = {}
            for i in starts[:windows]:
                ids = self.model.detect_language(self._features([wave16k[i:i + self.CHUNK]]))
                code = self.processor.tokenizer.decode(ids.reshape(-1)[:1]).strip("<|>")
                if code and code != "nospeech":
                    votes[code] = votes.get(code, 0) + 1
            return max(votes, key=votes.get) if votes else None
        except Exception as exc:  # noqa: BLE001
            LOG.debug("language detection failed: %s", exc)
            return None

    @staticmethod
    def _segments(text: str, offset: float, chunk_seconds: float) -> list[tuple[float, float, str]]:
        parts = re.split(r"<\|(\d+\.\d+)\|>", text)
        out = []
        for i in range(1, len(parts) - 1, 2):
            start, body = float(parts[i]), parts[i + 1].strip()
            if not body:
                continue
            end = float(parts[i + 2]) if i + 2 < len(parts) else chunk_seconds
            out.append((offset + start, offset + end, body))
        if not out and text.strip():
            plain = re.sub(r"<\|[^|]*\|>", "", text).strip()
            if plain:
                out.append((offset, offset + chunk_seconds, plain))
        return out

    @staticmethod
    def _split_sentences(segments: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
        """large-v3 often packs several sung lines into one segment; split on sentence punctuation."""
        out = []
        for start, end, text in segments:
            parts = [p.strip(" ,;") for p in re.split(r"(?<=[.!?。！？])\s+|(?<=[。！？])", text) if p.strip(" ,;")]
            if len(parts) <= 1:
                out.append((start, end, text.strip().rstrip(".。")))
                continue
            step = (end - start) / len(parts)
            for i, part in enumerate(parts):
                out.append((start + i * step, start + (i + 1) * step, part.rstrip(".。")))
        return out

    @torch.no_grad()
    def transcribe(self, wave16k: np.ndarray, language: Optional[str] = None,
                   batch_size: int = 8) -> list[tuple[float, float, str]]:
        language = language or self.detect_language(wave16k)
        pieces = [wave16k[i:i + self.CHUNK] for i in range(0, len(wave16k), self.CHUNK)]
        pieces = [pc for pc in pieces if len(pc) >= self.MIN_WINDOW]
        segments = []
        for b in range(0, len(pieces), batch_size):
            batch = pieces[b:b + batch_size]
            kwargs = {"task": "transcribe", "return_timestamps": True}
            if language:
                kwargs["language"] = language
            ids = self.model.generate(self._features(batch), **kwargs)
            texts = [self.processor.tokenizer.decode(seq.tolist(), skip_special_tokens=True, decode_with_timestamps=True)
                     for seq in ids]
            for j, text in enumerate(texts):
                offset = (b + j) * 30.0
                segments.extend(self._segments(text, offset, len(batch[j]) / 16000))
        segments = self._split_sentences(segments)
        return {"text": "\n".join(t for _, _, t in segments), "language": language, "chunks": segments}


