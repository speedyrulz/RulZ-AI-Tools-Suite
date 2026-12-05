"""Tests for LTX-2.3 audio preprocessing, clip windowing, and MP4 muxing."""
from __future__ import annotations

import builtins
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import clips  # noqa: E402
from rulztrainer.ltx2 import audio as A  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "ltx23_mel_golden.pt"


def _load_golden() -> dict:
    return torch.load(FIXTURE, weights_only=True)


def _peak_freq_hz(signal: torch.Tensor, sample_rate: int = 16000) -> float:
    x = signal.detach().float().cpu()
    spec = torch.fft.rfft(x * torch.hann_window(x.numel())).abs()
    freqs = torch.fft.rfftfreq(x.numel(), d=1.0 / sample_rate)
    return float(freqs[int(spec.argmax())])


# ---------------------------------------------------------------- mel & log-mel


def test_mel_filterbank_matches_golden():
    golden = _load_golden()
    fb = A.mel_filterbank()
    want = golden["filterbank"]
    assert fb.shape == want.shape == (513, 64)
    assert fb.dtype == torch.float32
    max_diff = (fb - want).abs().max().item()
    assert max_diff < 1e-6, f"mel_filterbank max abs diff {max_diff} >= 1e-6"


def test_log_mel_matches_golden_and_handles_mono():
    golden = _load_golden()
    got = A.log_mel(golden["wave"])
    want = golden["log_mel"]
    assert got.shape == want.shape == (1, 2, 131, 64)
    assert got.dtype == torch.float32
    # float32 rounding of the STFT and mel sums differs a little between CPU types (CI runners vs the PC that made the
    # golden): an absolute error of about 1e-8 to 1e-6 in a mel value, which the log turns into e / mel. In loud bins
    # (mel above 1e-3) that stays far below 1e-4, so they keep the strict check; in near-silent bins, down to the
    # LOG_MEL_CLAMP floor of 1e-5, it grows to a few 1e-3 (measured: 0.0033 on a GitHub runner, 0.0027 against a
    # float64 reference of the same pipeline). Those get 1e-2. A real change (a 0.1% louder wave) moves loud bins by
    # about 1e-3, so the strict part still catches it.
    loud = want > math.log(1e-3)
    assert loud.sum().item() > want.numel() // 2
    diff = (got - want).abs()
    max_diff = diff[loud].max().item()
    assert max_diff < 1e-4, f"log_mel max abs diff {max_diff} >= 1e-4 in bins above mel 1e-3"
    quiet_diff = diff[~loud].max().item()
    assert quiet_diff < 1e-2, f"log_mel max abs diff {quiet_diff} >= 1e-2 in near-silent bins"

    # mono [B, 1, N] duplicates to two identical channels
    mono = golden["wave"][:, :1, :]
    got_mono = A.log_mel(mono)
    assert got_mono.shape == (1, 2, 131, 64)
    assert torch.equal(got_mono[:, 0], got_mono[:, 1])
    assert torch.equal(got_mono[:, 0], got[:, 0])

    # unbatched [2, N] and low-precision input compute in float32
    got_bf16 = A.log_mel(golden["wave"][0].to(torch.bfloat16))
    assert got_bf16.shape == (1, 2, 131, 64)
    assert got_bf16.dtype == torch.float32


# ---------------------------------------------------------------- latent frames & clip window


@pytest.mark.parametrize("duration_s", [1 / 24, 2.0, 49 / 24, 121 / 24])
def test_audio_latent_frames_matches_diffusers(duration_s):
    # Diffusers formula from diffusers/pipelines/ltx2/pipeline_ltx2.py lines 278-293, 1296-1299
    audio_sampling_rate = 16000
    audio_hop_length = 160
    audio_vae_temporal_compression_ratio = 4
    audio_latents_per_second = audio_sampling_rate / audio_hop_length / float(audio_vae_temporal_compression_ratio)
    expected = round(duration_s * audio_latents_per_second)
    assert A.audio_latent_frames(duration_s) == expected


def test_clip_window_both_modes_and_short_fallback():
    # "fps" mode: real time from start when video has enough frames for real-time 24 fps
    assert A.clip_window(120, 24.0, 49, "fps") == (0.0, 49 / 24.0)
    assert A.clip_window(61, 30.0, 49, "fps") == (0.0, 49 / 24.0)
    assert A.clip_window(10, 24.0, 1, "fps") == (0.0, 1 / 24.0)

    # "fps" mode fallback: video too short -> pick_frames stretches/spreads it -> None
    assert A.clip_window(10, 24.0, 49, "fps") is None
    assert A.clip_window(60, 30.0, 49, "fps") is None  # round(48 * 30/24) = 60 > last (59)

    # "spread" mode: always None (sound cannot be squeezed)
    assert A.clip_window(120, 24.0, 49, "spread") is None
    assert A.clip_window(10, 24.0, 1, "spread") is None

    # Cross-check against clips.pick_frames real-time branch across several cases
    for total, src_fps, n_frames in [(49, 24.0, 49), (48, 24.0, 49), (61, 30.0, 49), (60, 30.0, 49), (100, 60.0, 25)]:
        want_idx = clips.pick_frames(total, src_fps, n_frames, 24.0, "fps")
        realtime_idx = [min(int(round(i * (src_fps / 24.0))), total - 1) for i in range(n_frames)]
        is_realtime = (round((n_frames - 1) * (src_fps / 24.0)) <= total - 1)
        win = A.clip_window(total, src_fps, n_frames, "fps")
        assert (win is not None) == is_realtime
        if is_realtime:
            assert want_idx == realtime_idx


# ---------------------------------------------------------------- MP4 helpers & error handling


def test_frames_padding_and_missing_encoder_error(tmp_path, monkeypatch):
    # Odd-sized float [-1, 1] frames are edge-padded to even dimensions
    frames = torch.linspace(-1.0, 1.0, 2 * 3 * 15 * 17).reshape(2, 3, 15, 17)
    rgb = A._frames_to_even_rgb_uint8(frames)
    assert rgb.shape == (2, 16, 18, 3) and rgb.dtype == np.uint8

    # Missing PyAV raises RuntimeError
    real_import = builtins.__import__

    def _no_av(name, *args, **kwargs):
        if name == "av":
            raise ImportError("no av")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_av)
    out = tmp_path / "fail.mp4"
    with pytest.raises(RuntimeError, match="PyAV"):
        A.write_mp4(out, frames, fps=24.0)
    assert not out.exists()


# ---------------------------------------------------------------- PyAV integration tests


def test_pyav_write_mp4_and_read_clip_audio_440hz_and_padding(tmp_path):
    pytest.importorskip("av")

    # 1.0 s clip at 24 fps, odd spatial size (63x47), float [-1, 1], 48 kHz 440 Hz stereo tone
    fps = 24
    n_frames = 24
    audio_rate = 48000
    duration_s = 1.0
    t = torch.arange(int(audio_rate * duration_s), dtype=torch.float32) / audio_rate
    tone = 0.5 * torch.sin(2.0 * math.pi * 440.0 * t)
    stereo = torch.stack([tone, tone], dim=0)  # [2, 48000]
    frames = torch.zeros((n_frames, 3, 47, 63), dtype=torch.float32)

    mp4_path = tmp_path / "tone440.mp4"
    ret = A.write_mp4(mp4_path, frames, fps=fps, audio=stereo, audio_rate=audio_rate)
    assert ret == mp4_path and mp4_path.exists() and mp4_path.stat().st_size > 0

    # Read a window from the start
    win = A.read_clip_audio(mp4_path, start_s=0.0, duration_s=0.8, sample_rate=16000)
    assert win is not None
    assert win.shape == (2, round(0.8 * 16000))
    assert win.dtype == torch.float32
    assert abs(_peak_freq_hz(win[0], 16000) - 440.0) < 5.0
    assert abs(_peak_freq_hz(win[1], 16000) - 440.0) < 5.0

    # Read a window past the end: exact length, zero-padded tail
    padded = A.read_clip_audio(mp4_path, start_s=0.2, duration_s=1.5, sample_rate=16000)
    assert padded is not None
    assert padded.shape == (2, round(1.5 * 16000))
    assert abs(_peak_freq_hz(padded[0, : int(0.6 * 16000)], 16000) - 440.0) < 5.0
    # After 0.8 s in the window (1.0 s in file) plus AAC frame slack (~0.1 s), tail must be exact zeros
    tail = padded[:, int(1.0 * 16000) :]
    assert torch.equal(tail, torch.zeros_like(tail))


def test_pyav_video_without_audio_returns_none(tmp_path):
    pytest.importorskip("av")

    frames = torch.zeros((8, 3, 32, 32), dtype=torch.uint8)
    mp4_path = tmp_path / "silent.mp4"
    A.write_mp4(mp4_path, frames, fps=24, audio=None)
    assert A.read_clip_audio(mp4_path, start_s=0.0, duration_s=0.5, sample_rate=16000) is None


def test_pyav_mono_file_duplicated_to_stereo(tmp_path):
    av = pytest.importorskip("av")

    audio_rate = 16000
    duration_s = 0.75
    n_samples = int(audio_rate * duration_s)
    t = np.arange(n_samples, dtype=np.float32) / audio_rate
    mono = (0.5 * np.sin(2.0 * math.pi * 440.0 * t))[None, :]  # [1, n]

    mp4_path = tmp_path / "mono.mp4"
    with av.open(str(mp4_path), mode="w") as container:
        vstream = container.add_stream("mpeg4", rate=24)
        vstream.width, vstream.height, vstream.pix_fmt = 32, 32, "yuv420p"
        astream = container.add_stream("aac", rate=audio_rate)
        astream.layout = "mono"

        img = np.zeros((32, 32, 3), dtype=np.uint8)
        for i in range(18):
            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
            vf.pts = i
            for pkt in vstream.encode(vf):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)

        for start in range(0, n_samples, 1024):
            chunk = np.ascontiguousarray(mono[:, start : start + 1024], dtype=np.float32)
            af = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="mono")
            af.sample_rate = audio_rate
            af.pts = start
            af.time_base = Fraction(1, audio_rate)
            for pkt in astream.encode(af):
                container.mux(pkt)
        for pkt in astream.encode():
            container.mux(pkt)

    got = A.read_clip_audio(mp4_path, start_s=0.0, duration_s=0.5, sample_rate=16000)
    assert got is not None
    assert got.shape == (2, round(0.5 * 16000))
    assert got.abs().max().item() > 0.05
    assert torch.allclose(got[0], got[1], atol=1e-5)
    assert abs(_peak_freq_hz(got[0], 16000) - 440.0) < 5.0
    assert abs(_peak_freq_hz(got[1], 16000) - 440.0) < 5.0
