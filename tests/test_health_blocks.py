"""rulzmusic.prep.health looks at a song a stretch at a time: the same findings and figures as from the whole song at
once, without copies of it."""
import tracemalloc

import numpy as np
import pytest

from rulzmusic.prep import health

RATE = 48000


def whole(wave, rate):
    """(finite, peak in dB, share of clipped samples, silences, channels are the same) from the whole song at once."""
    if not np.isfinite(wave).all():
        return False, None, None, None, None
    win = max(1, rate // 10)
    level = np.sqrt(np.mean(wave ** 2, axis=0))
    n = level.size // win
    gaps = []
    if n:
        rms = np.sqrt(np.mean(level[: n * win].reshape(n, win) ** 2, axis=1) + 1e-20)
        quiet = np.concatenate(([False], 20.0 * np.log10(rms) < health.SILENCE_DB, [False])).astype(np.int8)
        edges = np.flatnonzero(np.diff(quiet))
        gaps = [(s * 0.1, e * 0.1) for s, e in zip(edges[0::2], edges[1::2])]
    clipped = 0
    for row in np.abs(wave) >= health.CLIP_LEVEL:
        run = 0
        for hit in [*np.flatnonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0])))).reshape(-1, 2)]:
            run = hit[1] - hit[0]
            clipped += int(run) if run >= health.CLIP_RUN else 0
    same = wave.shape[0] >= 2 and float(np.max(np.abs(wave[0] - wave[1]))) < 1e-4
    return True, round(health._db(float(np.max(np.abs(wave)))), 1), round(clipped / wave.size, 5), gaps, same


def song(seconds, channels=2, amp=0.3, rate=RATE, seed=0):
    return (np.random.default_rng(seed).standard_normal((channels, int(seconds * rate))) * amp / 4).astype(np.float32)


def changed(wave, at, value):
    wave = wave.copy()
    wave[at] = value
    return wave


def half(wave):
    """A right channel that differs only after the first stretches."""
    return np.stack([wave[0], np.where(np.arange(wave.shape[1]) < wave.shape[1] - 5, wave[0], wave[1])])


ODD = {
    "stereo": song(7), "mono": song(7, 1), "three channels": song(6, 3), "short": song(0.05),
    "one sample": song(1 / RATE),
    "shorter than a stretch": song(1.3), "zeros": np.zeros((2, RATE * 6), np.float32),
    "minus zeros": -np.zeros((2, RATE * 6), np.float32),
    "same channels": np.repeat(song(6, 1), 2, axis=0), "almost the same": half(song(8)),
    "inverted": song(6, 1) * np.array([[1], [-1]], np.float32), "loud": np.clip(song(7, amp=9), -1, 1),
    "clipped low": np.clip(song(7, amp=9), -1, 0.5), "one peak": changed(song(6), (0, 9), 1.0),
    "just at the level": changed(song(6), (0, slice(9, 13)), np.float32(health.CLIP_LEVEL)),
    "just below": changed(song(6), (0, slice(9, 13)), np.nextafter(np.float32(health.CLIP_LEVEL), np.float32(0))),
    "silent start": changed(song(12), (slice(None), slice(0, RATE * 4)), 0),
    "silent middle": changed(song(20), (slice(None), slice(RATE * 5, RATE * 12)), 1e-5),
    "silent end": changed(song(11), (slice(None), slice(-RATE * 4, None)), 0),
    "nan at the end": changed(song(6), (1, -1), np.nan), "minus infinite": changed(song(6), (0, 70000), -np.inf),
    "infinite": changed(song(6), (0, 0), np.inf),
}


@pytest.mark.parametrize("interleaved", [False, True])  # (as WAV and FLAC are decoded)
@pytest.mark.parametrize("name", ODD)
def test_a_song_in_stretches_gives_what_the_whole_song_gives(name, interleaved):
    wave = np.asfortranarray(ODD[name]) if interleaved else ODD[name]
    before = wave.copy()
    issues, facts = health.check_wave(wave, RATE)
    codes = {i["code"] for i in issues}
    finite, peak, clip, gaps, same = whole(wave, RATE)
    assert ("unreadable" in codes) == (not finite)
    if finite:
        assert (facts["peak_db"], facts["clip_share"]) == (peak, clip)
        assert health._silences(wave, RATE) == gaps
        assert ("fake_stereo" in codes) == (same or wave.shape[0] == 1)
    assert np.array_equal(wave, before, equal_nan=True)


def test_no_audio_and_no_rate():
    assert health.check_wave(np.zeros((1, 0), np.float32), RATE)[1] == {"seconds": 0.0, "rate": RATE, "channels": 1}
    issues, facts = health.check_wave(song(2), 0)
    assert [i["code"] for i in issues] == ["too_short"]
    assert facts["silence"] == {"head": 0.0, "tail": 0.0, "longest_inner": 0.0}


@pytest.mark.parametrize("order", ["C", "F"])
def test_the_check_makes_no_copy_of_the_song(order):
    wave = np.array(song(60), order=order)
    tracemalloc.start()
    try:
        health.check_wave(wave, RATE)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < wave.nbytes / 4  # it was twice the song and more
