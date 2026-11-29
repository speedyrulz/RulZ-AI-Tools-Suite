# Adapted from ComfyUI-YuE2-Trainer yue2_trainer/sidecars.py (Apache-2.0, same author)
"""CPU audio analysis for dataset preparation."""
from functools import lru_cache

import numpy as np

KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


@lru_cache(maxsize=1)
def _tracker():
    from beat_this.inference import Audio2Beats
    return Audio2Beats(device="cpu")


def bpm(wave, sr) -> float | None:
    wave = np.asarray(wave, dtype=np.float32)
    if not wave.size or not np.any(wave):
        return None
    beats, _ = _tracker()(wave, sr)
    intervals = np.diff(np.asarray(beats))
    intervals = intervals[np.isfinite(intervals) & (intervals > 0)]
    return float(60.0 / np.median(intervals)) if intervals.size else None


def keyscale(wave, sr) -> str | None:
    import librosa

    wave = np.asarray(wave, dtype=np.float32)
    if not wave.size or not np.any(wave):
        return None
    chroma = librosa.feature.chroma_cqt(y=wave, sr=sr).mean(axis=1)
    if not np.isfinite(chroma).all() or np.std(chroma) == 0:
        return None
    scores = [(np.corrcoef(chroma, np.roll(profile, i))[0, 1], f"{KEYS[i]} {mode}")
              for mode, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)) for i in range(12)]
    return max(scores)[1]


def duration(path) -> float:
    try:
        import soundfile as sf
        info = sf.info(str(path))
        return info.frames / info.samplerate if info.samplerate else 0.0
    except Exception:
        try:
            import av
            with av.open(str(path)) as container:
                if container.duration:
                    return container.duration / av.time_base
                stream = container.streams.audio[0]
                return float(stream.duration * stream.time_base) if stream.duration else 0.0
        except Exception:
            return 0.0
