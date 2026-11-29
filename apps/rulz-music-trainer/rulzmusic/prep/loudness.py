"""Measure and match integrated loudness without changing the source audio."""
from __future__ import annotations

import numpy as np
import pyloudnorm as pyln

LUFS_RANGE = (-40.0, -5.0)


def integrated_lufs(wave: np.ndarray, sr: int) -> float:
    """Measure a channel-first waveform; short or silent audio has no loudness."""
    audio = np.asarray(wave)
    if sr <= 0 or audio.ndim not in (1, 2):
        raise ValueError("expected a positive sample rate and mono or channel-first audio")
    if audio.shape[-1] < 0.4 * sr or not np.any(audio):
        return float("-inf")
    return float(pyln.Meter(sr).integrated_loudness(audio.T if audio.ndim == 2 else audio))


def match_loudness(wave: np.ndarray, sr: int, target_lufs: float, peak_ceiling_db: float = -1.0
                   ) -> tuple[np.ndarray, dict]:
    if not LUFS_RANGE[0] <= target_lufs <= LUFS_RANGE[1]:
        raise ValueError(f"target loudness must be between {LUFS_RANGE[0]} and {LUFS_RANGE[1]} LUFS")
    measured = integrated_lufs(wave, sr)
    if not np.isfinite(measured):
        return wave.copy(), {"measured": measured, "gain_db": 0.0, "limited": False}
    gain = target_lufs - measured
    result = np.asarray(wave, dtype=np.float64) * 10 ** (gain / 20)
    peak = float(np.max(np.abs(result)))
    ceiling = 10 ** (peak_ceiling_db / 20)
    limited = peak > ceiling
    if limited:
        factor = ceiling / peak
        result *= factor
        gain += 20 * np.log10(factor)
    return result.astype(wave.dtype), {"measured": measured, "gain_db": float(gain), "limited": limited}
