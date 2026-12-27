"""CLAP style scores: how close a render's music is to a set of songs, and to a caption.

Definitions (see the M4 contract): a song vector is `unit(mean(unit(window - reference)))` over the song's CLAP window
embeddings; the style similarity of a render to a set of songs is the cosine of its song vector with
`unit(mean(song vectors of the set))`; the prompt match is the cosine of a caption's text embedding with the render's
uncentred `unit(mean(windows))`.
"""
from __future__ import annotations

import gc
import logging

import numpy as np

log = logging.getLogger(__name__)

MAX_TEXT_TOKENS = 512  # what CLAP's text model has positions for; a longer caption is an index error


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norm)) or np.any(norm == 0):
        raise ValueError("embedding has no finite magnitude")
    return x / norm


def _rows(windows: np.ndarray) -> np.ndarray:
    x = np.asarray(windows, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or not x.shape[0]:
        raise ValueError("expected a [windows, dim] embedding")
    return x


def song_vector(windows: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    """The song's centred vector: unit(mean(unit(window - reference)))."""
    if ref is None:
        from rulzmusic.prep import duplicates

        ref = duplicates.reference()
    rows = _unit(_unit(_rows(windows)) - _unit(ref))
    return _unit(rows.mean(axis=0))


def style_similarity(render_windows: np.ndarray, set_vectors: list[np.ndarray], ref: np.ndarray | None = None) -> float:
    """Cosine of the render's song vector with the unit mean of the set's song vectors."""
    if not len(set_vectors):
        raise ValueError("no song vectors to compare with")
    target = _unit(np.mean(np.stack([_unit(v) for v in set_vectors]), axis=0))
    return float(song_vector(render_windows, ref) @ target)


def prompt_match(render_windows: np.ndarray, text_vector: np.ndarray) -> float:
    """Cosine of a caption's text embedding with the render's uncentred unit mean of windows."""
    mean = _unit(_rows(render_windows).mean(axis=0))
    return float(mean @ _unit(np.asarray(text_vector, dtype=np.float32).reshape(-1)))


class ClapScorer:
    """Audio windows and caption embeddings from one CLAP model (wraps `duplicates.ClapEmbedder`)."""

    def __init__(self, model_path: str, device: str):
        from rulzmusic.prep.duplicates import ClapEmbedder

        self.device = device
        self.embedder = ClapEmbedder(model_path, device)

    def _require(self):
        if self.embedder is None or self.embedder.model is None:
            raise RuntimeError("the CLAP scorer is closed")
        return self.embedder

    def windows(self, wave: np.ndarray, sr: int) -> np.ndarray:
        """[windows, D] unit rows of the audio, as `ClapEmbedder.embed`."""
        return self._require().embed(wave, sr)

    def texts(self, captions: list[str]) -> np.ndarray:
        """[n, D] unit rows, one per caption (of a very long one, its first MAX_TEXT_TOKENS tokens)."""
        import torch

        embedder = self._require()
        inputs = embedder.processor(text=list(captions), return_tensors="pt", padding=True, truncation=True,
                                    max_length=MAX_TEXT_TOKENS)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            features = embedder.model.get_text_features(**inputs)
        if hasattr(features, "pooler_output"):  # transformers 5 returns an output object
            features = features.pooler_output
        return _unit(features.detach().float().cpu().numpy())

    def to(self, device: str) -> None:
        """Move the model (offload to "cpu" and back)."""
        embedder = self._require()
        embedder.model.to(device)
        embedder.device = device
        self.device = device

    def close(self) -> None:
        if self.embedder is not None:
            self.embedder.close()
        self.embedder = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
