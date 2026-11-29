import numpy as np

from rulzmusic.scores import memorization as m


def test_transposed_excerpt_and_unrelated_chroma():
    rng = np.random.default_rng(42)
    track = np.eye(12, dtype=np.float32)[:, rng.integers(0, 12, 130)]
    excerpt = np.roll(track[:, 20:80], 3, axis=0)
    noise = np.eye(12, dtype=np.float32)[:, rng.integers(0, 12, 60)]
    assert m.melody_copy(excerpt, track) == 1.0
    assert m.melody_copy(noise, track) < m.MELODY_THRESHOLD
    assert m.melody_copy(excerpt[:, :10], track) == 0.0


def test_lyrics_exclusion_and_result():
    text = "[Verse] One two three four five six seven eight"
    assert m.lyric_overlap(text, "one two three four five six seven eight") == 1.0
    assert m.lyric_overlap(text, text, text) == 0.0
    result = m.check(np.zeros((12, 1)), {}, text, {"song": text})
    assert result == {"melody": 0.0, "melody_track": None, "lyrics": 1.0,
                      "lyrics_track": "song", "flagged": True}
    assert m.check(np.zeros((12, 1)), {}, None, {})["lyrics"] is None


def test_chroma_audio_shape_and_normalisation():
    sr = 22050
    wave = np.sin(2 * np.pi * 440 * np.arange(sr * 2) / sr).astype(np.float32)
    result = m.chroma(wave, sr)
    assert result.shape[0] == 12
    assert 7 <= result.shape[1] <= 10
    np.testing.assert_allclose(np.linalg.norm(result, axis=0), 1, atol=1e-5)
