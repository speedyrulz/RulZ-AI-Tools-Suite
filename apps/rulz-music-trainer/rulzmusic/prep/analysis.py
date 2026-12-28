# Adapted from ComfyUI-YuE2-Trainer yue2_trainer/sidecars.py (Apache-2.0, same author)
"""Audio analysis for dataset preparation: the beat tracker runs where on_device() says, the rest on the CPU."""
import logging
import sys
from contextlib import contextmanager
from functools import lru_cache

import numpy as np

LOG = logging.getLogger(__name__)

KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

BPM_SOURCE = "beat_this"  # which beat tracker ran last: "beat_this", or "librosa" when beat_this could not be used
KEY_SOURCE = "chroma"
CQT_MIN_RATE = 11025  # librosa's seven-octave CQT reaches above 4 kHz, more than an 8 kHz song holds
_tracker_state = {"failed": False, "device": "cpu"}


@lru_cache(maxsize=1)
def _load_tracker(device: str):
    from beat_this.inference import Audio2Beats
    return Audio2Beats(device=device)


def _tracker():
    return _load_tracker(_tracker_state["device"])


@contextmanager
def on_device(device: str):
    """Inside, bpm() runs beat_this on `device` (the network goes over the whole song: on the CPU that is most of the
    time Prepare needs for its first step). Afterwards the model is dropped and its GPU memory is free again for the
    models that follow."""
    _tracker_state["device"] = str(device)
    try:
        yield
    finally:
        _back_to_cpu()


def _back_to_cpu() -> None:
    if _tracker_state["device"] == "cpu":
        return
    _tracker_state["device"] = "cpu"
    _load_tracker.cache_clear()
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # a driver problem must never end the job
        pass


def _mono(wave) -> np.ndarray:
    """Float32 samples as one channel. Stereo or multichannel input is averaged over its channels (the shorter axis:
    soundfile gives (samples, channels), librosa (channels, samples))."""
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim <= 1:
        return wave.reshape(-1)
    wave = np.squeeze(wave)
    if wave.ndim == 2:
        return np.ascontiguousarray(wave.mean(axis=int(np.argmin(wave.shape))))
    return wave.reshape(-1)


def _beat_times(wave: np.ndarray, sr) -> np.ndarray:
    """Beat times in seconds: beat_this when it imports and its checkpoint loads (it is not available otherwise, then a
    warning says so once), else librosa's beat tracker. `BPM_SOURCE` names the one that ran."""
    global BPM_SOURCE
    if not _tracker_state["failed"] and _tracker_state["device"] != "cpu":
        try:
            beats, _ = _tracker()(wave, sr)
            BPM_SOURCE = "beat_this"
            return np.asarray(beats, dtype=float)
        except ImportError:  # said once below
            pass
        except Exception as exc:  # mostly out of memory
            LOG.warning("beat_this does not run on %s (%s: %s); using the CPU instead", _tracker_state["device"],
                        type(exc).__name__, exc)
        _back_to_cpu()  # (after the except: the error held on to the model)
    tracker = None
    if not _tracker_state["failed"]:
        try:
            tracker = _tracker()
        except Exception as exc:  # ImportError, a checkpoint that cannot be downloaded or loaded
            _tracker_state["failed"] = True
            LOG.warning("beat_this is not available (%s: %s); using librosa's beat tracker instead",
                        type(exc).__name__, exc)
    if tracker is not None:
        BPM_SOURCE = "beat_this"
        beats, _ = tracker(wave, sr)
        return np.asarray(beats, dtype=float)
    import librosa

    BPM_SOURCE = "librosa"
    _tempo, frames = librosa.beat.beat_track(y=wave, sr=sr)
    return np.asarray(librosa.frames_to_time(frames, sr=sr), dtype=float)


def bpm(wave, sr) -> float | None:
    wave = _mono(wave)
    if not wave.size or not np.any(wave):
        return None
    beats = _beat_times(wave, sr)
    intervals = np.diff(beats)
    intervals = intervals[np.isfinite(intervals) & (intervals > 0)]
    return float(60.0 / np.median(intervals)) if intervals.size else None


def keyscale(wave, sr) -> str | None:
    import librosa

    wave = _mono(wave)
    if not wave.size or not np.any(wave):
        return None
    if sr < CQT_MIN_RATE:
        wave, sr = librosa.resample(wave, orig_sr=sr, target_sr=22050), 22050
    chroma = librosa.feature.chroma_cqt(y=wave, sr=sr).mean(axis=1)
    if not np.isfinite(chroma).all() or np.std(chroma) == 0:
        return None
    scores = [(np.corrcoef(chroma, np.roll(profile, i))[0, 1], f"{KEYS[i]} {mode}")
              for mode, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)) for i in range(12)]
    return max(scores)[1]


UNKNOWN_FRAMES = 2 ** 62  # libsndfile gives 2**63 - 1 frames for a FLAC without a stored length (written to a pipe)


def decoded_seconds(path) -> float:
    """The length found by decoding the whole file: for one that does not say how long it is."""
    import av
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        rate = stream.codec_context.sample_rate or 0
        samples = sum(frame.samples for frame in container.decode(stream))
    return samples / rate if rate else 0.0


def duration(path) -> float:
    try:
        import soundfile as sf
        info = sf.info(str(path))
        if info.frames >= UNKNOWN_FRAMES:
            try:
                return decoded_seconds(path)
            except Exception:
                return 0.0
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
