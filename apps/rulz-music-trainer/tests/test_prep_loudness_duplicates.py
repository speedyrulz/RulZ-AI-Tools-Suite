import sys
import types

import numpy as np
import pytest
import torch

from rulzmusic.prep import duplicates, loudness


def test_loudness_and_peak_ceiling():
    sr = 48000
    tone = (0.1 * np.sin(2 * np.pi * 1000 * np.arange(sr) / sr)).astype(np.float32)
    stereo = np.stack([tone, tone])
    measured = loudness.integrated_lufs(stereo, sr)
    result, info = loudness.match_loudness(stereo, sr, -14)
    assert result.shape == stereo.shape and result.dtype == stereo.dtype
    assert info["measured"] == pytest.approx(measured)
    assert loudness.integrated_lufs(result, sr) == pytest.approx(-14, abs=0.05)
    limited, info = loudness.match_loudness(stereo, sr, -5, peak_ceiling_db=-20)
    assert info["limited"]
    assert np.max(np.abs(limited)) == pytest.approx(0.1, abs=1e-6)


def test_silence_short_and_invalid_target():
    wave = np.zeros(100, dtype=np.float32)
    assert loudness.integrated_lufs(wave, 48000) == -float("inf")
    out, info = loudness.match_loudness(wave, 48000, -14)
    assert np.array_equal(out, wave) and info["gain_db"] == 0
    with pytest.raises(ValueError):
        loudness.match_loudness(wave, 48000, -50)


def test_embedding_with_fake_model(monkeypatch):
    calls = []
    class Processor:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()
        def __call__(self, audio, **kwargs):
            calls.append([len(piece) for piece in audio])
            start = sum(len(c) for c in calls[:-1])
            return {"input_features": torch.tensor([[float(start + j + 1), 1.0] for j in range(len(audio))])}
    class Model:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()
        def to(self, device):
            return self
        def eval(self):
            return self
        def get_audio_features(self, input_features):
            return input_features
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoProcessor=Processor, ClapModel=Model))
    embedder = duplicates.ClapEmbedder("local", "cpu")
    tone = 0.1 * np.sin(2 * np.pi * 440 * np.arange(25 * 48000) / 48000)
    windows = embedder.embed(tone.astype(np.float32), 48000, batch=3)
    # 25 s at a 5 s hop: windows start at 0, 5, 10 and 15 s, sent in batches of 3 and 1
    assert calls == [[480000] * 3, [480000]]
    expected = np.array([[i, 1.0] for i in (1, 2, 3, 4)])
    assert np.allclose(windows, expected / np.linalg.norm(expected, axis=1, keepdims=True))
    embedder.close()


def test_window_starts_cap_long_songs():
    assert duplicates.window_starts(9 * 48000) == [0]
    assert duplicates.window_starts(20 * 48000) == [0, 5 * 48000, 10 * 48000]
    long = duplicates.window_starts(60 * 60 * 48000)
    assert len(long) == duplicates.MAX_WINDOWS and long[0] == 0


def test_score_removes_the_shared_direction():
    ref = np.array([1.0, 0.0, 0.0])
    a = np.array([[1.0, 0.1, 0.0]])  # raw cosine of a and b is about 0.99: both lean on the shared direction
    b = np.array([[1.0, 0.0, 0.1]])
    assert duplicates.score(a, b, ref) == pytest.approx(0.0, abs=0.01)
    assert duplicates.score(a, a, ref) == pytest.approx(1.0)
    crop = np.array([[1.0, 0.1, 0.0]])  # one window of a longer song matches window by window
    song = np.array([[1.0, 0.1, 0.0], [1.0, -0.1, 0.05], [1.0, 0.0, -0.1]])
    assert duplicates.score(crop, song, ref) == pytest.approx(1.0)


def test_shipped_reference_matches_the_model():
    ref = duplicates.reference()
    assert ref.shape == (512,) and np.linalg.norm(ref) == pytest.approx(1.0, abs=1e-5)


def test_cache_and_reports(tmp_path):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    a.write_bytes(b"a")
    b.write_bytes(b"b")
    duplicates.save_embedding(tmp_path, a, np.array([[3, 4], [0, 2]]))
    assert np.allclose(duplicates.cached_embedding(tmp_path, a), [[0.6, 0.8], [0, 1]])
    duplicates.save_embedding(tmp_path, a, np.array([1, 0]), model="other")
    assert duplicates.cached_embedding(tmp_path, a) is None
    duplicates.save_embedding(tmp_path, a, np.array([1, 0]))
    stat = a.stat()
    a.write_bytes(b"changed")
    assert duplicates.cached_embedding(tmp_path, a) is None
    with pytest.raises(ValueError):
        duplicates.save_embedding(tmp_path, a, np.array([1, 0]), source_stat=(stat.st_size, stat.st_mtime_ns))
    assert duplicates.cached_embedding(tmp_path, a) is None
    ref = np.array([0.0, 0.0, 1.0])
    pairs = duplicates.find_pairs({"b.wav": np.array([1, 0, 0]), "a.wav": np.array([1, 0, 0]),
                                   "c.wav": np.array([0, 1, 0])}, 0.9, ref)
    assert pairs == [{"a": "a.wav", "b": "b.wav", "score": 1.0}]
    report = duplicates.save_report(tmp_path, pairs, 0.9)
    assert duplicates.visible_pairs(report) == pairs
    report = duplicates.dismiss_pair(tmp_path, "b.wav", "a.wav")
    assert not duplicates.visible_pairs(report)
    assert [(e["a"], e["b"]) for e in duplicates.save_report(tmp_path, pairs, 0.8)["dismissed"]] == [("a.wav", "b.wav")]
    a.write_bytes(b"replaced")  # a dismissal stops counting once either song changes
    assert duplicates.visible_pairs(duplicates.load_report(tmp_path)) == pairs
    duplicates.dismiss_pair(tmp_path, "a.wav", "b.wav")
    b.unlink()
    assert not duplicates.visible_pairs(duplicates.save_report(tmp_path, pairs, 0.8))


def test_score_is_the_same_either_way_round():
    ref = np.array([0.0, 0.0, 0.0, 1.0])
    u, v = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]
    a, b = np.array([u, u]), np.array([u, v])
    assert duplicates.score(a, b, ref) == pytest.approx(duplicates.score(b, a, ref))


def test_a_short_song_must_line_up_with_the_long_one():
    ref = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    e = ref + 0.01 * np.eye(5)[:4]  # close to the reference, so centring leaves four near-orthogonal directions
    long = np.array([e[0], e[1], e[2], e[3]])
    in_order = np.array([e[1], e[2], e[3]])  # windows 1..3 of the long song
    scattered = np.array([e[3], e[0], e[2]])  # each window exists in the long song, but not in this order
    assert duplicates.score(in_order, long, ref) == pytest.approx(1.0)
    assert duplicates.score(scattered, long, ref) < 0.5


def test_report_current_and_unchecked(tmp_path):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    a.write_bytes(b"a")
    b.write_bytes(b"b")
    songs = {"a.wav": duplicates.file_identity(tmp_path, "a.wav"), "b.wav": duplicates.file_identity(tmp_path, "b.wav")}
    assert not duplicates.report_current(tmp_path, ["a.wav", "b.wav"])  # no report yet
    duplicates.save_report(tmp_path, [], 0.85, songs=songs)
    assert duplicates.report_current(tmp_path, ["a.wav", "b.wav"])
    assert not duplicates.report_current(tmp_path, ["a.wav", "b.wav", "c.wav"])  # a song was added
    a.write_bytes(b"changed")
    assert not duplicates.report_current(tmp_path, ["a.wav", "b.wav"])  # a song changed
    duplicates.save_report(tmp_path, [], 0.85, songs={"b.wav": songs["b.wav"]}, unchecked=["a.wav"])
    assert duplicates.load_report(tmp_path)["unchecked"] == ["a.wav"]
    assert not duplicates.report_current(tmp_path, ["a.wav", "b.wav"])  # incomplete: run it again
