"""A mono clip's sound keeps its level (LTX-2 and MiniMax H3 clips are read with read_clip_audio)."""

import wave

import numpy as np
import pytest
import torch

from rulztrainer.ltx2 import audio as A


def _wav(path, channels, rate=16000):
    tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(channels)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.repeat(tone[:, None], channels, axis=1) * 32767).astype("<i2").tobytes())
    return path


@pytest.mark.parametrize("sample_rate", [16000, 44100])
def test_a_mono_clips_sound_is_as_loud_as_the_same_sound_in_stereo(tmp_path, sample_rate):
    pytest.importorskip("av")
    mono = A.read_clip_audio(_wav(tmp_path / "mono.wav", 1), 0.0, 1.0, sample_rate=sample_rate)
    stereo = A.read_clip_audio(_wav(tmp_path / "stereo.wav", 2), 0.0, 1.0, sample_rate=sample_rate)
    assert mono.shape == stereo.shape == (2, sample_rate)
    assert torch.equal(mono[0], mono[1])
    assert mono.std().item() == pytest.approx(stereo.std().item(), rel=0.01)
