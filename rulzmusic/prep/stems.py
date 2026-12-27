"""Vocal and instrumental stems for dataset preparation, from Meta's HTDemucs (Demucs v4, MIT; vendored in
`prep/vendor/demucs`).

Stems sit in a hidden folder inside the dataset, which `scan_dataset` skips, and the originals are never changed:

    <dataset>/.rulz_stems/<path of the song>.vocals.flac
    <dataset>/.rulz_stems/<path of the song>.instrumental.flac
    <dataset>/.rulz_stems/<path of the song>.stems.json      (written last: it says the pair is complete and current)

The model code needs torch (already a requirement); the path and freshness helpers need only the standard library and
numpy, so the WebUI can import this module without loading a model.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import pickle
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from . import store

log = logging.getLogger(__name__)

STEMS_DIR = ".rulz_stems"
SEPARATOR_MODEL = "htdemucs_ft"
STEM_NAMES = ("vocals", "instrumental")
STEM_SAMPLE_RATE = 44100  # Demucs' own rate; stems are stereo FLAC at this rate
AUDIO_RULE = 1  # how decode_stereo makes stereo, kept in the info file: see quiet_mono_stems
OVERLAP = 0.25  # between neighbouring segments, as Demucs' apply_model

_BASE_URL = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/"

# Pinned checkpoints. The file name's second half is the first 8 hex digits of the file's sha256 (upstream checks
# it); the full sha256 below was computed from the downloaded files. `weights[m][k]` is how much model m counts for
# source k (sources: drums, bass, other, vocals). htdemucs_ft is four fine-tuned models, each used for ONE source
# (upstream remote/htdemucs_ft.yaml: the identity matrix), so the vocals come from the fourth model and the
# instrumental is the sum of the drums, bass and other outputs of the first three.
MODELS: dict[str, dict] = {
    "htdemucs_ft": {
        "files": [
            ("f7e0c4bc-ba3fe64a.th", "ba3fe64ae8ef66ac9a4857222ce48efbdc5eb3ad375cb79dd13debee5aaa4066"),
            ("d12395a8-e57c48e6.th", "e57c48e6b0e38af4f7118d7bd08c49f0a0c0edf7d09143bdd902ea0d237303e6"),
            ("92cfc3b6-ef3bcb9c.th", "ef3bcb9c8b40d14ae5d51b6db2587339cc12c6b77c0be151ce6d69002e087bf2"),
            ("04573f0d-f3cf25b2.th", "f3cf25b222c4eed7cd49dd8b2c9597d50c18bd154090f7b919cfa5f93cf22c49"),
        ],
        "weights": [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]],
    },
    "htdemucs": {
        "files": [("955717e8-8726e21a.th", "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4")],
        "weights": [[1., 1., 1., 1.]],
    },
}
COPY_MTIME_SLACK_NS = 2_000_000_000  # stems_current: how far a copied audio file's mtime may differ from the recorded one
SEPARATOR_DOWNLOAD_MB = 337  # four checkpoints of about 84 MB (htdemucs_ft); for the WebUI's downloads note


# ----------------------------------------------------------------------------------------------------------------
# Where stems live, and whether they are current (no model needed)
# ----------------------------------------------------------------------------------------------------------------

def _relative(dataset: str | Path, audio: str | Path) -> Path:
    dataset, audio = Path(dataset), Path(audio)
    try:
        return audio.relative_to(dataset)
    except ValueError:
        pass
    try:
        return audio.resolve().relative_to(dataset.resolve())
    except ValueError:
        raise ValueError(f"{audio} is not inside the dataset {dataset}") from None


def stem_path(dataset: str | Path, audio: str | Path, stem: str) -> Path:
    """`<dataset>/.rulz_stems/<audio relative to the dataset>.<stem>.flac`; the original suffix stays, so
    `a/song.mp3` gives `.rulz_stems/a/song.mp3.vocals.flac`."""
    if stem not in STEM_NAMES:
        raise ValueError(f"unknown stem {stem!r} (expected one of {', '.join(STEM_NAMES)})")
    rel = _relative(dataset, audio)
    return Path(dataset) / STEMS_DIR / rel.parent / f"{rel.name}.{stem}.flac"


def stems_info_path(dataset: str | Path, audio: str | Path) -> Path:
    """`<dataset>/.rulz_stems/<audio relative to the dataset>.stems.json`."""
    rel = _relative(dataset, audio)
    return Path(dataset) / STEMS_DIR / rel.parent / f"{rel.name}.stems.json"


def stems_current(dataset: str | Path, audio: str | Path) -> bool:
    """True when the info file names `SEPARATOR_MODEL` and the audio's current size and mtime_ns, and both stem
    files exist. After a copy (tar keeps whole and fractional seconds of a file's time, but not its nanoseconds) the
    size must match and the mtime may differ by at most `COPY_MTIME_SLACK_NS` (2 s)."""
    try:
        info = json.loads(stems_info_path(dataset, audio).read_text(encoding="utf-8"))
        stat = Path(audio).stat()
        files = [stem_path(dataset, audio, name) for name in STEM_NAMES]
    except (OSError, ValueError):
        return False
    if not isinstance(info, dict) or info.get("model") != SEPARATOR_MODEL:
        return False
    if info.get("size") != stat.st_size:
        return False
    recorded = info.get("mtime_ns")
    if recorded != stat.st_mtime_ns:
        # the copy rule: the same size and a time within 2 s (a file sent to another machine keeps its time to the
        # second or so, not to the nanosecond)
        if (not isinstance(recorded, int) or isinstance(recorded, bool)
                or abs(recorded - stat.st_mtime_ns) > COPY_MTIME_SLACK_NS):
            return False
    return all(p.is_file() for p in files)


def quiet_mono_stems(dataset: str | Path, audio: str | Path) -> bool:
    """True when the song is mono and its stems are from before decode_stereo kept mono at full level (the info file
    holds "audio_rule" since then): they are 3 dB too quiet. They still count as current, so a run that uses them goes
    on; Prepare with Stems makes them again."""
    import av

    try:
        info = json.loads(stems_info_path(dataset, audio).read_text(encoding="utf-8"))
        if not isinstance(info, dict) or "audio_rule" in info:
            return False
        with av.open(str(audio)) as container:
            return container.streams.audio[0].codec_context.layout.nb_channels == 1
    except (OSError, ValueError, IndexError, av.error.FFmpegError):
        return False


def write_stems(dataset: str | Path, audio: str | Path, stems: dict[str, np.ndarray],
                model: str = SEPARATOR_MODEL, source_stat: tuple[int, int] | None = None) -> dict[str, Path]:
    """Write both stems ([2, S] float32 at `STEM_SAMPLE_RATE`) as FLAC, then the info file. Each FLAC goes to a temp
    name first and is moved in with `os.replace`; the info file comes last, under the dataset lock, so a failed
    write never leaves an info file that vouches for missing or half-written stems.

    `source_stat` is (size, mtime_ns) of the audio, taken by the caller BEFORE it read the audio. When given, the audio
    is checked again under the lock; if it changed meanwhile nothing is written and ValueError is raised."""
    import soundfile as sf

    missing = [name for name in STEM_NAMES if name not in stems]
    if missing:
        raise ValueError(f"missing stems: {', '.join(missing)}")
    stat = Path(audio).stat()
    targets = {name: stem_path(dataset, audio, name) for name in STEM_NAMES}
    info_path = stems_info_path(dataset, audio)
    info_path.parent.mkdir(parents=True, exist_ok=True)
    temps: dict[str, Path] = {}
    try:
        for name, target in targets.items():
            tmp = store.temp_name(target)
            temps[name] = tmp
            data = np.clip(np.asarray(stems[name], dtype=np.float32).T, -1.0, 1.0)  # soundfile: (samples, channels)
            sf.write(str(tmp), data, STEM_SAMPLE_RATE, format="FLAC", subtype="PCM_24")
        with store.dataset_lock(dataset):
            if source_stat is not None:
                now = Path(audio).stat()
                if (now.st_size, now.st_mtime_ns) != tuple(source_stat):
                    raise ValueError("the song changed while it was being separated")
                stat = now
            with contextlib.suppress(FileNotFoundError):
                info_path.unlink()  # until the new pair is complete the old claim must not stand
            for name, target in targets.items():
                os.replace(temps[name], target)
            info = {"model": model, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                    "sample_rate": STEM_SAMPLE_RATE, "audio_rule": AUDIO_RULE,
                    "written": datetime.now(timezone.utc).isoformat()}
            store.atomic_write(info_path, json.dumps(info, indent=2).encode("utf-8"))
    finally:
        for tmp in temps.values():
            with contextlib.suppress(OSError):
                tmp.unlink()
    return targets


# ----------------------------------------------------------------------------------------------------------------
# Checkpoints: download, verify, load
# ----------------------------------------------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_dir(cache_dir: str | None) -> Path:
    if cache_dir:
        return Path(cache_dir)
    import torch

    return Path(torch.hub.get_dir()) / "checkpoints"


def ensure_checkpoint(name: str, sha256: str, cache_dir: str | None = None) -> Path:
    """The pinned checkpoint file `name`, downloaded once into `cache_dir` (default: the torch hub cache) and checked
    against `sha256`. A file that fails the check is never used."""
    folder = _checkpoint_dir(cache_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if path.is_file():
        if _sha256(path) == sha256:
            return path
        log.warning("%s does not match its pinned sha256; downloading it again", path)
        path.unlink()
    import urllib.request

    url = _BASE_URL + name
    tmp = store.temp_name(path)
    log.info("Downloading %s", url)
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as out:
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                out.write(block)
        got = _sha256(tmp)
        if got != sha256:
            raise RuntimeError(f"{name}: the download has sha256 {got}, expected {sha256}")
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()
    return path


def _allowed_globals() -> dict[tuple[str, str], object]:
    import collections
    import fractions

    import torch

    from .vendor.demucs.htdemucs import HTDemucs

    allowed: dict[tuple[str, str], object] = {
        ("demucs.htdemucs", "HTDemucs"): HTDemucs,  # upstream's class path, mapped to the vendored class
        ("fractions", "Fraction"): fractions.Fraction,
        ("collections", "OrderedDict"): collections.OrderedDict,
        ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
        ("_codecs", "encode"): __import__("_codecs").encode,
        ("numpy", "dtype"): np.dtype,
    }
    for storage in ("HalfStorage", "FloatStorage", "BFloat16Storage", "LongStorage"):
        allowed[("torch", storage)] = getattr(torch, storage)
    scalar = (np._core if hasattr(np, "_core") else np.core).multiarray.scalar  # numpy 2 renamed numpy.core
    for module in ("numpy.core.multiarray", "numpy._core.multiarray"):
        allowed[(module, "scalar")] = scalar
    return allowed


def _restricted_pickle_module() -> types.SimpleNamespace:
    """A `pickle_module` for torch.load that resolves only the classes a Demucs checkpoint holds. Upstream stores the
    model class itself in the file ("klass"); it is mapped to the vendored HTDemucs and everything else is refused,
    so a swapped file cannot run arbitrary code."""
    allowed = _allowed_globals()

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):  # noqa: D401
            try:
                return allowed[(module, name)]
            except KeyError:
                raise pickle.UnpicklingError(f"checkpoint refers to {module}.{name}, which is not allowed") from None

    def load(file, **kwargs):
        # torch.load calls pickle_module.load for the legacy (non-zip) format, so it must be restricted too
        return _Unpickler(file, **kwargs).load()

    return types.SimpleNamespace(Unpickler=_Unpickler, UnpicklingError=pickle.UnpicklingError, load=load,
                                 Pickler=pickle.Pickler, dump=pickle.dump, __name__="rulz_demucs_pickle")


def load_checkpoint(path: str | Path):
    """Build the vendored HTDemucs from an upstream `.th` file (a torch pickle of klass/args/kwargs/state)."""
    import torch

    from .vendor.demucs.htdemucs import HTDemucs

    # Unpickling is restricted to the allow-list above (not arbitrary pickle), so weights_only=False is safe here.
    package = torch.load(str(path), map_location="cpu", weights_only=False, pickle_module=_restricted_pickle_module())
    if package.get("klass") is not HTDemucs:
        raise ValueError(f"{path} is not an HTDemucs checkpoint")
    model = HTDemucs(*package["args"], **package["kwargs"])
    state = package["state"]
    if state.get("__quantized"):
        raise ValueError(f"{path} is a quantized checkpoint, which is not supported")
    model.load_state_dict(state)  # stored as half precision; copied into the float32 weights
    return model.eval()


# ----------------------------------------------------------------------------------------------------------------
# The separator
# ----------------------------------------------------------------------------------------------------------------

def _to_stereo(wave: np.ndarray) -> np.ndarray:
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim == 1:
        wave = wave[None]
    if wave.ndim != 2:
        raise ValueError(f"expected [channels, samples] or [samples], got shape {wave.shape}")
    if wave.shape[0] == 1:
        wave = np.repeat(wave, 2, axis=0)
    return np.ascontiguousarray(wave[:2])


def _resample(wave: np.ndarray, sr: int, target: int) -> np.ndarray:
    if int(sr) == target:
        return wave
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(int(sr), target)
    return resample_poly(wave, target // g, int(sr) // g, axis=-1).astype(np.float32)


def decode_stereo(path: str | Path, sample_rate: int = STEM_SAMPLE_RATE) -> np.ndarray:
    """Decode any audio file with PyAV to float32 stereo [2, S] at `sample_rate`. A mono file is copied to both
    channels at full level, as the trainer's load_audio_stereo does (FFmpeg's own mono to stereo mix is 3 dB quieter)."""
    import av

    chunks: list[np.ndarray] = []
    with av.open(str(path)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError(f"{path} has no audio stream")
        resampler = None

        def take(frames):
            for frame in frames:
                chunks.append(frame.to_ndarray())

        for packet in container.demux(stream):
            for decoded in packet.decode():
                if resampler is None:
                    layout = "mono" if decoded.layout.nb_channels == 1 else "stereo"
                    resampler = av.AudioResampler(format="fltp", layout=layout, rate=sample_rate)
                take(resampler.resample(decoded))
        if resampler is not None:
            take(resampler.resample(None))
    if not chunks:
        return np.zeros((2, 0), dtype=np.float32)
    return _to_stereo(np.concatenate(chunks, axis=1))


class Separator:
    """Splits a mix into `vocals` and `instrumental` with HTDemucs. Loads the checkpoint(s) on first use, one model
    at a time on the device (an htdemucs_ft bag is four models); call `close()` to free them."""

    def __init__(self, device: str = "cuda", model: str = SEPARATOR_MODEL, cache_dir: str | None = None):
        if model not in MODELS:
            raise ValueError(f"unknown separator model {model!r} (expected one of {', '.join(MODELS)})")
        import torch

        if str(device).startswith("cuda") and not torch.cuda.is_available():
            log.warning("CUDA is not available; separating stems on the CPU")
            device = "cpu"
        self.device = str(device)
        self.model = model
        self.cache_dir = cache_dir
        self._models: list = []  # loaded lazily, kept on the CPU between uses
        self._weights: list[list[float]] = [list(w) for w in MODELS[model]["weights"]]

    @classmethod
    def from_models(cls, models: list, weights: list[list[float]], device: str = "cpu") -> "Separator":
        """A separator around ready-made models (tests, or callers that load checkpoints themselves)."""
        sep = cls.__new__(cls)
        sep.device, sep.model, sep.cache_dir = str(device), SEPARATOR_MODEL, None
        sep._models, sep._weights = list(models), [list(w) for w in weights]
        return sep

    def load(self) -> None:
        """Download (once, sha256 checked) and build the model(s); does nothing when already loaded. A failure here is
        a model-load failure, so a caller can tell it from a failure on one song. `separate` calls it when needed."""
        self._ensure_models()

    def _ensure_models(self) -> None:
        if self._models:
            return
        models = []
        for name, sha in MODELS[self.model]["files"]:
            models.append(load_checkpoint(ensure_checkpoint(name, sha, self.cache_dir)))
        first = models[0]
        for other in models:
            if list(other.sources) != list(first.sources) or other.samplerate != STEM_SAMPLE_RATE:
                raise ValueError("the checkpoints disagree about their sources or sample rate")
        self._models = models

    def separate(self, wave: np.ndarray, sr: int,
                 progress: Callable[[float], None] | None = None) -> dict[str, np.ndarray]:
        """`wave` is [C, S] or [S] at `sr`. Returns `{"vocals", "instrumental"}`, each float32 [2, S'] at
        `STEM_SAMPLE_RATE`; the instrumental is the sum of the non-vocal sources. `progress` gets 0..1."""
        import torch

        from .vendor.demucs.apply import apply_model

        self._ensure_models()
        audio = _to_stereo(_resample(_to_stereo(wave), sr, STEM_SAMPLE_RATE))
        length = audio.shape[-1]
        zeros = {name: np.zeros((2, length), dtype=np.float32) for name in STEM_NAMES}
        if length == 0:
            return zeros
        mix = torch.from_numpy(audio)
        ref = mix.mean(0)
        mean, std = ref.mean(), ref.std()
        del ref
        if not torch.isfinite(std):
            raise ValueError("the song holds samples that are not numbers (NaN or infinite): export it again")
        if float(std) < 1e-8:  # one channel is the other inverted: their mean is silent, the song is not
            mean, std = mix.mean(), mix.std()
        if not torch.isfinite(std) or float(std) < 1e-8:  # silence
            return zeros
        mix = ((mix - mean) / std)[None]  # [1, 2, S], normalised the way Demucs' own separate does
        del wave, audio

        sources = list(self._models[0].sources)
        vocal = sources.index("vocals")
        totals = [sum(w[k] for w in self._weights) for k in range(len(sources))]
        vocals = torch.zeros(2, length)
        instrumental = torch.zeros(2, length)
        count = len(self._models)
        with torch.inference_mode():
            for index, (model, weights) in enumerate(zip(self._models, self._weights)):
                if not any(weights):
                    continue
                model.to(self.device).eval()

                def on_segment(done: int, total: int, base=index) -> None:
                    if progress is not None:
                        progress((base + done / total) / count)

                keep = [k for k, weight in enumerate(weights) if weight]
                try:
                    out = apply_model(model, mix, overlap=OVERLAP, device=self.device, on_segment=on_segment,
                                      keep=keep)[0]
                finally:
                    model.to("cpu")
                    if self.device.startswith("cuda"):
                        torch.cuda.empty_cache()
                out.mul_(std).add_(mean)  # [len(keep), 2, S]
                for row, k in enumerate(keep):
                    part = out[row] * (weights[k] / totals[k])
                    if k == vocal:
                        vocals += part
                    else:
                        instrumental += part
                del out
        if progress is not None:
            progress(1.0)
        return {"vocals": vocals.numpy(), "instrumental": instrumental.numpy()}

    def separate_file(self, path: str | Path,
                      progress: Callable[[float], None] | None = None) -> dict[str, np.ndarray]:
        """Decode `path` with PyAV at 44.1 kHz stereo and separate it."""
        return self.separate(decode_stereo(path), STEM_SAMPLE_RATE, progress)

    def close(self) -> None:
        """Free the models (and the GPU memory they held)."""
        self._models = []
        try:
            import gc

            gc.collect()
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - closing must not fail
            pass
