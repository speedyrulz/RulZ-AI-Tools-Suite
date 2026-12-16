"""MiniMax H3's sound for training: clips with their own sound, plain sound recordings, and the samples' MP4 sound.

Geometry (diffusers' MiniMaxH3 pipeline, the audio VAE): the audio VAE is mono at 32 kHz with a hop of 800 samples (40
latents per second, 32 channels); stereo is two batch items. A clip of F pixel frames (24 fps) has A =
h3.model.audio_latent_frames(F) = round(F / 24 * 40) audio latent frames per channel. A waveform is cut or
zero-padded to exactly A * 800 samples before it is encoded: the VAE gives ceil(samples / 800) latents, which is one
more than A at F = 56 and 107 (A * 800 is 25 ms short of the clip's length there). The latents are the posterior
mode, normalized by the VAE's latents_mean / latents_std, and packed channel-major: [2 * A, 32], the left channel's A
rows, then the right's (what the model reads as audio_states, and writes with return_audio).

Recordings (sound files in the dataset, Item.audio_only): the length is the smallest 17n + 5 frame count from
RECORDING_MIN_FRAMES to RECORDING_MAX_FRAMES that covers the file, an excess of up to RECORDING_TOLERANCE_S over a
length trimmed rather than rounded up; the end is padded with silence. Past the longest length the first 15.083 s train.

The audio VAE itself (0.6 GB) hangs on the video VAE object as `vae.rz_audio` (an AudioVae), loaded on first use only:
a run without sound never opens it. It runs on the video VAE's device, on the CPU after an out-of-memory, and goes back
to the CPU afterwards."""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import torch

from .model import AUDIO_CHANNELS, AUDIO_LATENTS_PER_SECOND, FPS, VAE_CHUNK_FRAMES, audio_latent_frames

log = logging.getLogger("rulztrainer")

RATE = 32000  # the audio VAE's sampling rate
HOP = RATE // AUDIO_LATENTS_PER_SECOND  # 800 samples per audio latent frame
MIN_SECONDS = 0.3  # a recording shorter than this trains nothing worth an item
RECORDING_MIN_FRAMES = 22  # 17n + 5 with n = 1: the 5-frame length (0.208 s) is left out
RECORDING_MAX_FRAMES = 362  # n = 21: 15.083 s, the longest clip the model makes
RECORDING_TOLERANCE_S = 0.025  # one audio latent frame: an excess this small over a length is trimmed
RECORDING_SIDE = 128  # a recording's video side is a zeros latent of this many pixels (8 x 8 latent cells)
VIDEO_CHANNELS = 24  # the H3 video VAE's latent channels
SILENCE_FLOOR = 0.0  # a recording whose every sample is exactly this is digital silence


def audio_latents(frames: int) -> int:
    """Audio latent frames per channel of a clip of `frames` pixel frames."""
    return audio_latent_frames(frames)


def audio_samples(frames: int) -> int:
    """The waveform length (32 kHz samples) a clip of `frames` frames is encoded at: audio_latents * 800."""
    return audio_latents(frames) * HOP


def fit_wave(wave: torch.Tensor, latents: int) -> torch.Tensor:
    """[2, n] (or [1, n], duplicated) cut or zero-padded at the end to exactly `latents` * 800 samples."""
    if wave.ndim != 2 or wave.shape[0] not in (1, 2):
        raise ValueError(f"a waveform is [2, n] or [1, n], got {tuple(wave.shape)}")
    if wave.shape[0] == 1:
        wave = wave.repeat(2, 1)
    want = int(latents) * HOP
    if wave.shape[1] >= want:
        return wave[:, :want].contiguous()
    return torch.nn.functional.pad(wave, (0, want - wave.shape[1]))


def swap_channels(rows: torch.Tensor) -> torch.Tensor:
    """Audio rows [..., 2 * A, 32] with the left and right channels swapped (a mirrored clip: the model pins the two
    channels to the ends of the picture's width)."""
    a = rows.shape[-2] // AUDIO_CHANNELS
    return torch.cat([rows[..., a:, :], rows[..., :a, :]], dim=-2)


# ---------------------------------------------------------------- recordings


@dataclass
class Recording:
    """What a sound file becomes as a training item."""
    seconds: float  # the file's length
    frames: int  # the item's frame count (17n + 5)
    trained: float  # seconds of the file that train (the whole file, up to the item's length)
    pad: float  # seconds of silence added at the end (0 when the file is as long as the item or longer)
    capped: bool  # longer than the longest length: only the first RECORDING_MAX_FRAMES / 24 s train


def recording_frames(seconds: float) -> tuple[int, bool]:
    """(frame count, capped): the smallest 17n + 5 from RECORDING_MIN_FRAMES to RECORDING_MAX_FRAMES whose length plus
    RECORDING_TOLERANCE_S covers `seconds`; the longest one, capped, when none does."""
    frames = RECORDING_MIN_FRAMES
    while frames <= RECORDING_MAX_FRAMES:
        if frames / FPS + RECORDING_TOLERANCE_S >= seconds - 1e-9:
            return frames, False
        frames += VAE_CHUNK_FRAMES
    return RECORDING_MAX_FRAMES, True


def plan_recording(seconds: float) -> Recording | None:
    """The item a sound file of `seconds` makes, None when it is too short (MIN_SECONDS)."""
    if seconds < MIN_SECONDS:
        return None
    frames, capped = recording_frames(seconds)
    length = frames / FPS
    return Recording(seconds=seconds, frames=frames, trained=min(seconds, length), pad=max(0.0, length - seconds),
                     capped=capped)


def recording_length(path: Path) -> float | None:
    """A sound file's length in seconds: the header's, else measured by decoding (at most a little over the longest
    length: a file that long is capped anyway). None when it has no sound stream. Raises when it cannot be read."""
    from ..ltx2.audio import audio_file_info, read_audio_file

    seconds, has = audio_file_info(path)
    if not has:
        return None
    if seconds is not None and seconds > 0:
        return float(seconds)
    wave = read_audio_file(path, RATE, max_seconds=RECORDING_MAX_FRAMES / FPS + 1.0)
    if wave is None:
        return None
    return wave.shape[1] / RATE


def read_recording(path: Path) -> torch.Tensor:
    """A sound file's waveform [2, n] at 32 kHz (the first RECORDING_MAX_FRAMES / 24 s of it at most)."""
    from ..ltx2.audio import read_audio_file

    wave = read_audio_file(path, RATE, max_seconds=RECORDING_MAX_FRAMES / FPS + 1.0)
    if wave is None:
        raise ValueError(f"{Path(path).name} has no sound stream any more (it had one when the dataset was scanned): "
                         "start the run again")
    return wave


def check_not_silent(wave: torch.Tensor, name: str) -> None:
    """Digital silence is no voice: a clear error naming the file (a recording is its sound, nothing else)."""
    if not bool((wave != SILENCE_FLOOR).any()):
        raise ValueError(f"The recording {name} is digital silence (every sample is zero): there is no voice to train "
                         "on. Remove it from the dataset, then start again")


# ---------------------------------------------------------------- the audio VAE


class AudioVae:
    """The audio VAE of a video VAE object, loaded on first use under a lock. `loader()` returns (model, mean, std)
    on the CPU in fp32. Copies of the video VAE for other GPUs (multigpu.clone_to deep-copies it) each get their own
    unloaded AudioVae, which loads its own copy when that GPU needs sound."""

    def __init__(self, loader):
        self._loader = loader
        self._lock = threading.RLock()
        self._parts = None

    def __deepcopy__(self, memo):
        return AudioVae(self._loader)

    @property
    def loaded(self) -> bool:
        return self._parts is not None

    def parts(self):
        with self._lock:
            if self._parts is None:
                self._parts = self._loader()
            return self._parts

    def run(self, fn, device):
        """fn(model, mean, std, device) with the model on `device`; after an out-of-memory on a GPU, once more on the
        CPU; the model is parked on the CPU afterwards."""
        model, mean, std = self.parts()
        dev = torch.device(device if device is not None else "cpu")
        with self._lock:  # one use at a time: the model moves between devices
            try:
                try:
                    model.to(dev)
                    return fn(model, mean.to(dev), std.to(dev), dev)
                except torch.OutOfMemoryError:
                    if dev.type != "cuda":
                        raise
                    model.to("cpu")
                    torch.cuda.empty_cache()
                    log.warning("The audio VAE ran out of memory on %s: running it on the CPU this time", dev)
                    return fn(model, mean, std, torch.device("cpu"))
            finally:
                model.to("cpu")
                if dev.type == "cuda":
                    torch.cuda.empty_cache()


def audio_of(vae) -> AudioVae:
    audio = getattr(vae, "rz_audio", None)
    if audio is None:
        raise ValueError("this MiniMax H3 VAE has no audio VAE attached (h3.loading.get_vae attaches it)")
    return audio


def _vae_device(vae):
    dev = getattr(vae, "device", None)
    return dev if dev is not None else "cpu"


@torch.no_grad()
def encode_wave(vae, wave: torch.Tensor, latents: int | None = None) -> torch.Tensor:
    """A waveform [2, n] (or [1, n]) at 32 kHz -> its normalized audio rows [2 * A, 32] (fp32, on the CPU), channel-major.
    latents: A (the clip's audio_latents); None: ceil(n / 800). The wave is cut or zero-padded to A * 800 samples."""
    if latents is None:
        latents = -(-int(wave.shape[-1]) // HOP)
    wave = fit_wave(wave.float(), int(latents))

    def go(model, mean, std, dev):
        post = model.encode(wave.to(dev).unsqueeze(1)).latent_dist  # [2, 1, A * 800]: the channels as the batch
        z = post.mode().float().transpose(1, 2)  # [2, A, 32]
        z = (z - mean.view(1, 1, -1)) / std.view(1, 1, -1)
        return z.reshape(-1, z.shape[-1]).cpu()

    rows = audio_of(vae).run(go, _vae_device(vae))
    if rows.shape[0] != AUDIO_CHANNELS * int(latents):
        raise ValueError(f"the audio VAE gave {rows.shape[0] // AUDIO_CHANNELS} latent frames for {latents} asked")
    return rows.contiguous()


@torch.no_grad()
def decode_rows(vae, rows: torch.Tensor) -> torch.Tensor:
    """Normalized audio rows [2 * A, 32] (or [1, 2 * A, 32]) -> the waveform [2, A * 800] at 32 kHz (fp32, CPU, in
    [-1, 1])."""
    if rows.ndim == 3:
        rows = rows[0]
    a = rows.shape[0] // AUDIO_CHANNELS

    def go(model, mean, std, dev):
        z = rows.to(dev, torch.float32).reshape(AUDIO_CHANNELS, a, -1)  # [2, A, 32]
        z = (z * std.view(1, 1, -1) + mean.view(1, 1, -1)).transpose(1, 2)  # [2, 32, A], denormalized
        out = model.decode(z)
        out = out.sample if hasattr(out, "sample") else (out[0] if isinstance(out, (tuple, list)) else out)
        return out.float().reshape(AUDIO_CHANNELS, -1).clamp(-1, 1).cpu()

    return audio_of(vae).run(go, _vae_device(vae))


def fit_to_clip(wave: torch.Tensor, clip_frames: int, rate: int = RATE) -> torch.Tensor:
    """A decoded waveform [2, n] cut or zero-padded to exactly the clip's length: round(frames / 24 * rate) samples
    (the audio latents cover A * 800 of them, up to 25 ms less)."""
    want = int(round(int(clip_frames) / FPS * rate))
    if wave.shape[-1] >= want:
        return wave[..., :want]
    return torch.nn.functional.pad(wave, (0, want - wave.shape[-1]))
