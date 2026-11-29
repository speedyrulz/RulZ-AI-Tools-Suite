import numpy as np
import pytest
import soundfile as sf

from rulzmusic.webui import audio


def make_wav(path, seconds=2.0, rate=8000, amp=0.5):
    t = np.arange(int(seconds * rate)) / rate
    data = (amp * np.sin(2 * np.pi * 220 * t)).astype("float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.stack([data, data], axis=1), rate)
    return path


@pytest.fixture
def roots(tmp_path):
    ds = tmp_path / "ds"
    make_wav(ds / "a.wav")
    make_wav(ds / "sub" / "b.wav")
    make_wav(ds / ".hidden" / "c.wav")
    make_wav(ds / ".d.wav")
    (ds / "notes.txt").write_text("x")
    (tmp_path / "secret.wav").write_bytes(b"RIFF")
    r = audio.AudioRoots()
    return r, r.add(ds), ds, tmp_path


def test_route_serves_only_audio_inside_a_registered_root(roots):
    r, key, ds, tmp = roots
    assert r.resolve(key, "a.wav") == (ds / "a.wav").resolve()
    assert r.resolve(key, "sub/b.wav") == (ds / "sub" / "b.wav").resolve()
    assert r.resolve(key, "sub\\b.wav") == (ds / "sub" / "b.wav").resolve()


@pytest.mark.parametrize("rel", ["../secret.wav", "sub/../../secret.wav", "..\\secret.wav", "/etc/passwd",
                                 "C:/Windows/win.ini", "C:\\secret.wav", ".hidden/c.wav", ".d.wav", "notes.txt",
                                 "missing.wav", "", ".", "sub", "a.wav\x00.txt"])
def test_route_refuses_everything_else(roots, rel):
    r, key, ds, tmp = roots
    assert r.resolve(key, rel) is None


def test_route_refuses_an_unknown_root_and_a_cleared_one(roots):
    r, key, ds, tmp = roots
    assert r.resolve("nope", "a.wav") is None
    r.clear()
    assert r.resolve(key, "a.wav") is None


def test_symlink_out_of_the_root_is_refused(roots):
    r, key, ds, tmp = roots
    link = ds / "link.wav"
    try:
        link.symlink_to(tmp / "secret.wav")
    except (OSError, NotImplementedError):
        pytest.skip("no symlinks here")
    assert r.resolve(key, "link.wav") is None


def test_url_round_trip(roots):
    r, key, ds, tmp = roots
    assert r.url(ds, ds / "sub" / "b.wav") == f"{audio.AUDIO_ROUTE}/{key}/sub/b.wav"


def test_peaks_are_bounded_scaled_and_memoised(tmp_path):
    wav = make_wav(tmp_path / "p.wav", seconds=3.0)
    data = audio.compute_peaks(wav)
    assert 0 < len(data["peaks"]) <= audio.PEAK_BINS
    assert data["duration"] == pytest.approx(3.0, abs=0.01)
    assert max(max(abs(a), abs(b)) for a, b in data["peaks"]) == pytest.approx(1.0)
    assert all(lo <= hi for lo, hi in data["peaks"])
    assert audio.compute_peaks(wav) is data  # memoised by path, size and mtime


def test_peaks_av_fallback_agrees_with_soundfile(tmp_path):
    wav = make_wav(tmp_path / "q.wav", seconds=2.0)
    lo, hi, seconds = audio._peaks_av(wav, 100)
    lo2, hi2, seconds2 = audio._peaks_soundfile(wav, 100)
    assert seconds == pytest.approx(seconds2, abs=0.02)
    assert len(lo) >= 10  # PyAV frames are coarse for a WAV; AAC frames (1024 samples) fill every bin
    assert float(np.abs(hi).max()) == pytest.approx(float(np.abs(hi2).max()), abs=0.05)


def test_duration_and_unreadable_files(tmp_path):
    wav = make_wav(tmp_path / "d.wav", seconds=1.5)
    assert audio.duration_seconds(wav) == pytest.approx(1.5, abs=0.01)
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio at all")
    assert audio.duration_seconds(bad) == 0.0
    with pytest.raises(ValueError):
        audio.compute_peaks(bad)
    assert audio.duration_seconds(tmp_path / "missing.wav") == 0.0
