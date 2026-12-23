"""Audio preprocessing and MP4 muxing for LTX-2.3 training and sampling.

Computes the exact LTX-2.3 log-mel spectrogram (matching Lightricks' ltx-core
AudioProcessor / torchaudio MelSpectrogram with slaney scale & norm) using
plain PyTorch, reads time-aligned audio clips via PyAV (imported lazily), and
muxes H.264 + AAC stereo MP4 sample videos.
"""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

SAMPLE_RATE = 16000
N_FFT = 1024
WIN_LENGTH = 1024
HOP_LENGTH = 160
N_MELS = 64
F_MIN = 0.0
F_MAX = 8000.0
LOG_MEL_CLAMP = 1e-5
AUDIO_VAE_TEMPORAL_COMPRESSION_RATIO = 4
VIDEO_FPS = 24.0


# ---------------------------------------------------------------- mel spectrogram


def _hz_to_mel_slaney(freq: float) -> float:
    """Slaney Hz -> mel conversion (matches torchaudio mel_scale='slaney')."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    if freq >= min_log_hz:
        return min_log_mel + math.log(freq / min_log_hz) / logstep
    return freq / f_sp


def _mel_to_hz_slaney(mels: torch.Tensor) -> torch.Tensor:
    """Slaney mel -> Hz conversion (matches torchaudio mel_scale='slaney')."""
    f_sp = 200.0 / 3.0
    freqs = f_sp * mels
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    log_mask = mels >= min_log_mel
    return torch.where(log_mask, min_log_hz * torch.exp(logstep * (mels - min_log_mel)), freqs)


def mel_filterbank(
    n_freqs: int = N_FFT // 2 + 1,
    f_min: float = F_MIN,
    f_max: float = F_MAX,
    n_mels: int = N_MELS,
    sample_rate: int = SAMPLE_RATE,
) -> torch.Tensor:
    """Slaney-scale, Slaney-normalized triangular mel filterbank [n_freqs, n_mels].

    Matches torchaudio.functional.melscale_fbanks(..., norm='slaney', mel_scale='slaney').
    """
    all_freqs = torch.linspace(0, sample_rate // 2, n_freqs, dtype=torch.float32)
    m_pts = torch.linspace(_hz_to_mel_slaney(float(f_min)), _hz_to_mel_slaney(float(f_max)), n_mels + 2,
                           dtype=torch.float32)
    f_pts = _mel_to_hz_slaney(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]  # [n_mels + 1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)  # [n_freqs, n_mels + 2]

    down_slopes = (-slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    fb = torch.clamp(torch.minimum(down_slopes, up_slopes), min=0.0)

    # Slaney area normalization: 2 / (f_high - f_low) for each mel band
    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
    return fb * enorm.unsqueeze(0)


def log_mel(
    wave: torch.Tensor,
    *,
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    win_length: int = WIN_LENGTH,
    hop_length: int = HOP_LENGTH,
    f_min: float = F_MIN,
    f_max: float = F_MAX,
    n_mels: int = N_MELS,
) -> torch.Tensor:
    """Stereo waveform [B, 2, N] (or mono [B, 1, N] / unbatched [C, N]) -> log-mel [B, 2, time, n_mels].

    Computed in float32 on wave's device, matching Lightricks' ltx-core AudioProcessor:
    periodic Hann window, center=True, pad_mode='reflect', magnitude (power=1.0),
    Slaney mel filterbank, log(clamp(mel, min=1e-5)).
    """
    if wave.ndim == 2:
        wave = wave.unsqueeze(0)
    if wave.ndim != 3 or wave.shape[1] not in (1, 2):
        raise ValueError(f"wave must have shape [B, 2, N] or [B, 1, N] (or [C, N]), got {tuple(wave.shape)}")

    device = wave.device
    x = wave.to(dtype=torch.float32)
    if x.shape[1] == 1:
        x = x.repeat(1, 2, 1)

    b, c, n = x.shape
    window = torch.hann_window(win_length, periodic=True, dtype=torch.float32, device=device)
    stft = torch.stft(
        x.reshape(b * c, n),
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    mag = stft.abs()  # [B*2, n_freqs, time]
    fb = mel_filterbank(
        n_freqs=n_fft // 2 + 1,
        f_min=f_min,
        f_max=f_max,
        n_mels=n_mels,
        sample_rate=sample_rate,
    ).to(device=device, dtype=torch.float32)
    mel = torch.matmul(mag.transpose(-1, -2), fb).reshape(b, c, -1, n_mels)
    return torch.log(mel.clamp(min=LOG_MEL_CLAMP))


# ---------------------------------------------------------------- latent & clip timing


def audio_latent_frames(
    duration_s: float,
    *,
    sample_rate: int = SAMPLE_RATE,
    hop_length: int = HOP_LENGTH,
    temporal_compression_ratio: int = AUDIO_VAE_TEMPORAL_COMPRESSION_RATIO,
) -> int:
    """Audio VAE latent time length for a clip of `duration_s` seconds.

    Matches diffusers.pipelines.ltx2.pipeline_ltx2.LTX2Pipeline.__call__
    (diffusers/pipelines/ltx2/pipeline_ltx2.py lines 278-293 and 1296-1299):
        audio_latents_per_second = audio_sampling_rate / audio_hop_length / float(audio_vae_temporal_compression_ratio)
        audio_num_frames = round(duration_s * audio_latents_per_second)
    """
    audio_latents_per_second = sample_rate / hop_length / float(temporal_compression_ratio)
    return int(round(duration_s * audio_latents_per_second))


def clip_window(
    info_frames: int,
    fps: float,
    frames: int,
    mode: str = "fps",
    *,
    target_fps: float = VIDEO_FPS,
) -> tuple[float, float] | None:
    """(start_s, duration_s) of the real-time audio window matching `dataset.load_clip_fit`, or None.

    Mirrors:
      - rulztrainer/dataset.py lines 653-660 (`load_clip_fit`: calls `clips.read_frames` with `cfg.train_video_mode`)
      - rulztrainer/clips.py lines 102-113 (`pick_frames`: real-time sampling from frame 0 when
        `mode == 'fps'` and `round((frames - 1) * ratio) <= total - 1`; otherwise falls back to
        spreading/stretching across the whole video)
      - rulztrainer/clips.py lines 142-160 (`read_frames`)

    Returns None whenever frames are squeezed or stretched (`mode != 'fps'` or a short video that
    triggers `pick_frames`'s spread fallback), because audio cannot be time-stretched to match.
    """
    if mode != "fps":
        return None
    total = max(1, int(info_frames))
    n_frames = max(1, int(frames))
    if n_frames == 1:
        return (0.0, 1.0 / float(target_fps))
    last = total - 1
    ratio = (float(fps) / float(target_fps)) if fps and fps > 0 else 1.0
    if round((n_frames - 1) * ratio) <= last:
        return (0.0, n_frames / float(target_fps))
    return None


# ---------------------------------------------------------------- PyAV audio reading


def _as_frame_list(result) -> list:
    if result is None:
        return []
    if isinstance(result, (list, tuple)):
        return list(result)
    return [result]


def _frame_to_stereo_f32(frame) -> np.ndarray:
    arr = np.asarray(frame.to_ndarray(), dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0)
    if arr.shape[0] == 1:
        return np.repeat(arr, 2, axis=0)
    if arr.shape[0] > 2:
        return arr[:2]
    return arr


def _frame_time_s(resampled_frame, source_frame) -> float | None:
    if resampled_frame.pts is not None and resampled_frame.time_base is not None:
        return float(resampled_frame.pts * resampled_frame.time_base)
    if source_frame is not None and source_frame.pts is not None and source_frame.time_base is not None:
        return float(source_frame.pts * source_frame.time_base)
    return None


def _video_start_s(container) -> float:
    """The first video stream's start time in seconds (0 when the file has no video stream or no start time)."""
    if not container.streams.video:
        return 0.0
    v = container.streams.video[0]
    if v.start_time is None or v.time_base is None:
        return 0.0
    return max(0.0, float(v.start_time * v.time_base))


def read_clip_audio(
    path: str | Path,
    start_s: float,
    duration_s: float,
    sample_rate: int = SAMPLE_RATE,
) -> torch.Tensor | None:
    """Read `[start_s, start_s + duration_s)` from the first audio stream as [2, n] float32.

    Resamples to `sample_rate` Hz stereo planar float via PyAV's AudioResampler (mono is
    duplicated to stereo). Returns None when the file has no audio stream. Output length is
    always `round(duration_s * sample_rate)`, zero-padded at the end when shorter and trimmed
    when longer.
    """
    import av

    start_s = max(0.0, float(start_s))
    duration_s = max(0.0, float(duration_s))
    target_samples = int(round(duration_s * sample_rate))
    start_sample = int(round(start_s * sample_rate))
    end_sample = start_sample + target_samples

    with av.open(str(path)) as container:
        if not container.streams.audio:
            return None
        if target_samples == 0:
            return torch.zeros((2, 0), dtype=torch.float32)

        # The clip's frames are counted from the first decoded video frame (clips.read_frames), so `start_s` is
        # measured from the video stream's start time, not from 0: a file whose video starts at, say, 1.2 s would
        # otherwise pair its first frames with the sound of 0-1.2 s. Audio frame times below are absolute.
        video_start = _video_start_s(container)
        start_s += video_start
        start_sample = int(round(start_s * sample_rate))
        end_sample = start_sample + target_samples

        stream = container.streams.audio[0]
        if start_s > 0.5:
            seek_s = max(0.0, start_s - 0.5)
            try:
                if stream.time_base is not None:
                    container.seek(int(seek_s / float(stream.time_base)), backward=True, stream=stream)
                else:
                    container.seek(int(seek_s * 1_000_000), backward=True)
            except Exception:  # noqa: BLE001 - unseekable stream: decode from start
                pass

        # a mono file is resampled as mono and duplicated: swresample's own mono -> stereo mix is 3 dB quieter
        mono = int(getattr(stream.layout, "nb_channels", 0) or getattr(stream.codec_context, "channels", 0) or 2) == 1
        resampler = av.AudioResampler(format="fltp", layout="mono" if mono else "stereo", rate=int(sample_rate))
        out = np.zeros((2, target_samples), dtype=np.float32)
        cur_sample: int | None = None

        def _consume(rf, src_frame) -> bool:
            nonlocal cur_sample
            arr = _frame_to_stereo_f32(rf)
            n = arr.shape[1]
            if n == 0:
                return False
            if cur_sample is None:
                t_s = _frame_time_s(rf, src_frame)
                cur_sample = int(round(t_s * sample_rate)) if t_s is not None else 0
            lo = max(cur_sample, start_sample)
            hi = min(cur_sample + n, end_sample)
            if hi > lo:
                out[:, lo - start_sample : hi - start_sample] = arr[:, lo - cur_sample : hi - cur_sample]
            cur_sample += n
            return cur_sample >= end_sample

        done = False
        for frame in container.decode(stream):
            for rf in _as_frame_list(resampler.resample(frame)):
                if _consume(rf, frame):
                    done = True
                    break
            if done:
                break

        if not done:
            for rf in _as_frame_list(resampler.resample(None)):
                if _consume(rf, None):
                    break

    return torch.from_numpy(out)


# ---------------------------------------------------------------- whole sound files (recordings)


def audio_file_info(path: str | Path) -> tuple[float | None, bool]:
    """(seconds the file's first audio stream holds, whether it has one) from the headers: the stream's own duration,
    else the container's. None for the seconds when the headers hold no usable length (a stream without one, an
    mp3 without a length header): read_audio_file then measures it by decoding. A cover-art stream (an mp3's or
    an m4a's picture) is a video stream and never counts."""
    import av

    with av.open(str(path)) as container:
        if not container.streams.audio:
            return None, False
        stream = container.streams.audio[0]
        if stream.duration is not None and stream.time_base is not None and stream.duration > 0:
            return float(stream.duration * stream.time_base), True
        if container.duration is not None and container.duration > 0:
            return float(container.duration) / 1_000_000.0, True
    return None, True


def read_audio_file(path: str | Path, sample_rate: int = SAMPLE_RATE, max_seconds: float | None = None) -> torch.Tensor | None:
    """A sound file's first audio stream, from its start, as [2, n] float32 at `sample_rate` (mono duplicated, more than
    two channels cut to two), at most `max_seconds` of it (None: all). None when the file has no audio stream. The
    start is the stream's own start, not a video stream's (a cover picture beside the sound shifts nothing)."""
    import av

    limit = None if max_seconds is None else max(0, int(round(float(max_seconds) * sample_rate)))
    chunks: list[np.ndarray] = []
    have = 0
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        # a mono file is resampled as mono and duplicated: swresample's own mono -> stereo mix is 3 dB quieter
        mono = int(getattr(stream.layout, "nb_channels", 0) or getattr(stream.codec_context, "channels", 0) or 2) == 1
        resampler = av.AudioResampler(format="fltp", layout="mono" if mono else "stereo", rate=int(sample_rate))
        done = False
        for frame in container.decode(stream):
            for rf in _as_frame_list(resampler.resample(frame)):
                arr = _frame_to_stereo_f32(rf)
                chunks.append(arr)
                have += arr.shape[1]
                if limit is not None and have >= limit:
                    done = True
                    break
            if done:
                break
        if not done:
            for rf in _as_frame_list(resampler.resample(None)):
                arr = _frame_to_stereo_f32(rf)
                chunks.append(arr)
                have += arr.shape[1]
    out = np.concatenate(chunks, axis=1) if chunks else np.zeros((2, 0), dtype=np.float32)
    if limit is not None:
        out = out[:, :limit]
    return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32))


# ---------------------------------------------------------------- PyAV MP4 writer


def _frames_to_even_rgb_uint8(frames: torch.Tensor | np.ndarray) -> np.ndarray:
    """[F, 3, H, W] uint8 or [-1, 1] float -> [F, H_even, W_even, 3] contiguous uint8."""
    if isinstance(frames, torch.Tensor):
        t = frames.detach().cpu()
        if t.ndim != 4 or t.shape[1] != 3 or t.shape[0] < 1:
            raise ValueError(f"frames must have shape [F, 3, H, W] with F >= 1, got {tuple(t.shape)}")
        if t.dtype == torch.uint8:
            rgb = t.permute(0, 2, 3, 1).numpy()
        else:
            rgb = ((t.float() + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
    else:
        arr = np.asarray(frames)
        if arr.ndim != 4 or arr.shape[1] != 3 or arr.shape[0] < 1:
            raise ValueError(f"frames must have shape [F, 3, H, W] with F >= 1, got {arr.shape}")
        if arr.dtype == np.uint8:
            rgb = np.transpose(arr, (0, 2, 3, 1))
        else:
            rgb = np.clip(np.rint((arr.astype(np.float32) + 1.0) * 127.5), 0, 255).astype(np.uint8)
            rgb = np.transpose(rgb, (0, 2, 3, 1))

    pad_h = rgb.shape[1] % 2
    pad_w = rgb.shape[2] % 2
    if pad_h or pad_w:
        rgb = np.pad(rgb, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def _audio_to_stereo_f32(audio: torch.Tensor | np.ndarray) -> np.ndarray:
    """[2, n] (or [1, n]) float -> [2, n] contiguous float32 clipped to [-1, 1]."""
    arr = audio.detach().float().cpu().numpy() if isinstance(audio, torch.Tensor) else np.asarray(audio, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] not in (1, 2):
        raise ValueError(f"audio must have shape [2, n] or [1, n], got {arr.shape}")
    if arr.shape[0] == 1:
        arr = np.repeat(arr, 2, axis=0)
    return np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32)


def write_mp4(
    path: str | Path,
    frames: torch.Tensor | np.ndarray,
    fps: float = VIDEO_FPS,
    audio: torch.Tensor | np.ndarray | None = None,
    audio_rate: int = 48000,
) -> Path:
    """Write an H.264 (yuv420p) + optional AAC stereo MP4 via PyAV.

    `frames`: [F, 3, H, W] uint8 or float in [-1, 1]; odd dimensions are edge-padded to even.
    `audio`: optional [2, n] float waveform at `audio_rate` (e.g. 48000 Hz from LTX's vocoder).
    Raises RuntimeError if PyAV or a required encoder is unavailable.
    """
    try:
        import av
    except ImportError as exc:
        raise RuntimeError(f"PyAV is not installed; cannot write MP4: {exc}") from exc

    out_path = Path(path)
    rgb = _frames_to_even_rgb_uint8(frames)
    n_frames, h, w, _ = rgb.shape
    rate = Fraction(float(fps)).limit_denominator(100000)

    audio_np: np.ndarray | None = None
    if audio is not None:
        audio_np = _audio_to_stereo_f32(audio)
        if audio_np.shape[1] == 0:
            audio_np = None

    try:
        with av.open(str(out_path), mode="w") as container:
            vstream = None
            last_err: Exception | None = None
            for codec in ("libx264", "h264"):
                try:
                    vstream = container.add_stream(codec, rate=rate)
                    if codec == "libx264":
                        vstream.options = {"crf": "18"}
                    break
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
            if vstream is None:
                raise RuntimeError(f"PyAV lacks an H.264 video encoder (tried libx264, h264): {last_err}")

            vstream.width = w
            vstream.height = h
            vstream.pix_fmt = "yuv420p"

            astream = None
            resampler = None
            if audio_np is not None:
                try:
                    astream = container.add_stream("aac", rate=int(audio_rate))
                    astream.layout = "stereo"
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError(f"PyAV lacks an AAC audio encoder: {exc}") from exc
                target_fmt = astream.format.name if getattr(astream, "format", None) is not None else "fltp"
                if target_fmt != "fltp":
                    resampler = av.AudioResampler(format=target_fmt, layout="stereo", rate=int(audio_rate))

            for i in range(n_frames):
                vf = av.VideoFrame.from_ndarray(rgb[i], format="rgb24").reformat(format="yuv420p")
                vf.pts = i
                for pkt in vstream.encode(vf):
                    container.mux(pkt)
            for pkt in vstream.encode():
                container.mux(pkt)

            if astream is not None and audio_np is not None:
                chunk_size = 1024
                n_samples = audio_np.shape[1]
                for start in range(0, n_samples, chunk_size):
                    chunk = np.ascontiguousarray(audio_np[:, start : start + chunk_size], dtype=np.float32)
                    af = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
                    af.sample_rate = int(audio_rate)
                    af.pts = start
                    af.time_base = Fraction(1, int(audio_rate))
                    frames_to_encode = _as_frame_list(resampler.resample(af)) if resampler is not None else [af]
                    for rf in frames_to_encode:
                        for pkt in astream.encode(rf):
                            container.mux(pkt)
                if resampler is not None:
                    for rf in _as_frame_list(resampler.resample(None)):
                        for pkt in astream.encode(rf):
                            container.mux(pkt)
                for pkt in astream.encode():
                    container.mux(pkt)
    except RuntimeError:
        out_path.unlink(missing_ok=True)
        raise
    except Exception as exc:  # noqa: BLE001
        out_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to encode MP4 {out_path}: {exc}") from exc

    return out_path
