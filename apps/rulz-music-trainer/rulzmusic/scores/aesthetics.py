"""Audiobox Aesthetics (Meta, CC-BY-4.0): four 1-10 scores of how a piece of audio sounds.

CE content enjoyment, CU content usefulness, PC production complexity, PQ production quality. The model code is
vendored in `vendor/audiobox/`; the weights are the `model.safetensors` and `config.json` of the Hugging Face repo.
"""
from __future__ import annotations

import gc
import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

AESTHETICS_REPO = "facebook/audiobox-aesthetics"
AESTHETICS_DOWNLOAD_PATTERNS = ["config.json", "model.safetensors"]  # the repo also holds a 415 MB checkpoint.pt
AXES = ("CE", "CU", "PC", "PQ")  # content enjoyment, content usefulness, production complexity, production quality
RATE = 16000
WINDOW_SECONDS = 10  # the model scores 10 s windows; a short last window is zero-padded, masked and weighted by length
BATCH = 8


def load_model(model_path: str, device: str):
    """`(model, target_transform)` from a folder holding config.json and model.safetensors."""
    import torch
    from safetensors.torch import load_file

    from .vendor.audiobox.aes import AesMultiOutput

    folder = Path(model_path)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    transform = config.pop("target_transform")
    with torch.device("meta"):  # no random weights in memory beside the checkpoint's
        model = AesMultiOutput(**config, target_transform=transform)
    model.load_state_dict(load_file(str(folder / "model.safetensors")), assign=True)
    empty = [name for name, t in (*model.named_parameters(), *model.named_buffers()) if t.is_meta]
    if empty:
        raise RuntimeError(f"the aesthetics checkpoint does not fill {', '.join(empty[:5])}")
    model.to(device).eval()
    return model, transform


def windows(wave: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cut 16 kHz mono audio into zero-padded 10 s windows: `(wavs [n, size], masks [n, size] bool, weights [n])`."""
    size = WINDOW_SECONDS * RATE
    starts = range(0, max(1, len(wave)), size)
    wavs = np.zeros((len(starts), size), dtype=np.float32)
    masks = np.zeros((len(starts), size), dtype=bool)
    weights = np.zeros(len(starts), dtype=np.float32)
    for i, start in enumerate(starts):
        piece = wave[start:start + size]
        wavs[i, :len(piece)] = piece
        masks[i, :len(piece)] = True
        weights[i] = len(piece) / size
    return wavs, masks, weights


class AestheticsScorer:
    def __init__(self, model_path: str, device: str):
        self.device = device
        self.model, self.transform = load_model(model_path, device)

    def _require(self):
        if self.model is None:
            raise RuntimeError("the aesthetics scorer is closed")
        return self.model

    def score(self, wave: np.ndarray, sr: int) -> dict[str, float]:
        """`{"CE", "CU", "PC", "PQ"}` of the whole render: window scores averaged, weighted by window length."""
        import torch

        from rulzmusic.prep.omni import resample

        model = self._require()
        audio = resample(np.asarray(wave, dtype=np.float32), sr, RATE)
        if not audio.size:
            raise ValueError("expected nonempty audio")
        wavs, masks, weights = windows(audio)
        total = {axis: 0.0 for axis in AXES}
        with torch.inference_mode():
            for i in range(0, len(wavs), BATCH):
                batch = {"wav": torch.from_numpy(wavs[i:i + BATCH]).unsqueeze(1).to(self.device),
                         "mask": torch.from_numpy(masks[i:i + BATCH]).unsqueeze(1).to(self.device)}
                preds = model(batch)
                w = torch.from_numpy(weights[i:i + BATCH]).to(self.device)
                for axis in AXES:
                    mean, std = self.transform[axis]["mean"], self.transform[axis]["std"]
                    total[axis] += float(((preds[axis].float() * std + mean) * w).sum())
        return {axis: total[axis] / float(weights.sum()) for axis in AXES}

    def to(self, device: str) -> None:
        """Move the model (offload to "cpu" and back)."""
        self._require().to(device)
        self.device = device

    def close(self) -> None:
        self.model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
