"""Work the dataset side does only once: the reference songs of the probe scores, Whisper for lyrics and timings, the
health check's stored results, the melody and lyric comparison, and the shared file helpers. CPU only, fake models."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import conftest  # noqa: F401
from rulzmusic import export_checkpoint, prepare, probes, race
from rulzmusic.prep import duplicates, health, stems, store, timing
from rulzmusic.scores import memorization as mem
from test_health import codes, tone
from test_section_crops import CHUNKS, LYRICS

RATE = 22050


# ---- the reference songs of the probe scores (id 34)
class FakeClap:
    def __init__(self):
        self.calls = 0

    def windows(self, wave, sr):
        self.calls += 1
        rows = np.stack([np.abs(np.fft.rfft(part))[:32] + 0.01 for part in np.array_split(wave[: sr * 2], 3)])
        return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)

    def to(self, device):
        pass


@pytest.fixture
def refs(tmp_path, monkeypatch):
    """Three songs, and `make()`: what a new run's scorer reads and works out for them."""
    import librosa

    data = tmp_path / "data"
    data.mkdir()
    for i, name in enumerate(("a", "b", "held")):
        write_song(data / f"{name}.wav", 220.0 * (i + 1))
    real = librosa.feature.chroma_cqt
    chromas = []
    monkeypatch.setattr(librosa.feature, "chroma_cqt", lambda **kw: chromas.append(1) or real(**kw))
    monkeypatch.setattr(duplicates, "reference", lambda: np.full(32, 0.01, dtype=np.float32))

    def make(load=None, **kw):
        clap, decoded = FakeClap(), []

        def load_audio(path):
            decoded.append(Path(path).name)
            return (load or prepare.load_audio)(path)

        chromas.clear()
        scorer = probes.Scorer(data, probes.ProbeSettings(scores=["clap", "memorization"]), train_rels=["a.wav", "b.wav"],
                               held_out=["held.wav"], factories={"clap": lambda device: clap}, load_audio=load_audio, **kw)
        scorer.prepare_references()
        return scorer, {"decoded": sorted(decoded), "clap": clap.calls, "chroma": len(chromas)}

    make.data = data
    return make


def write_song(path: Path, freq: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(4 * RATE) / RATE
    sf.write(str(path), (0.4 * np.sin(2 * np.pi * freq * t)).astype(np.float32), RATE)


def assert_same_references(one, two):
    assert len(one.train_vectors) == len(two.train_vectors) == 2
    for x, y in zip(one.train_vectors, two.train_vectors):
        np.testing.assert_allclose(x, y, atol=1e-6)
    np.testing.assert_allclose(one.held_vectors["held.wav"], two.held_vectors["held.wav"], atol=1e-6)
    assert list(one.tracks) == list(two.tracks) == ["a.wav", "b.wav"]
    assert all(np.array_equal(one.tracks[k], two.tracks[k]) and one.tracks[k].dtype == two.tracks[k].dtype
               for k in one.tracks)


def test_a_second_run_reads_no_reference_song_again(refs):
    first, work = refs()
    assert work == {"decoded": ["a.wav", "b.wav", "held.wav"], "clap": 3, "chroma": 2}  # each song decoded once
    second, work = refs()
    assert work == {"decoded": [], "clap": 0, "chroma": 0}
    assert_same_references(first, second)
    write_song(refs.data / "b.wav", 500.0)
    os.utime(refs.data / "b.wav", ns=(1, 10 ** 18))
    third, work = refs()
    assert work == {"decoded": ["b.wav"], "clap": 1, "chroma": 1}
    assert not np.array_equal(third.tracks["b.wav"], first.tracks["b.wav"])


def test_another_chroma_method_or_a_damaged_file_is_worked_out_again(refs, monkeypatch):
    refs()
    for path in (refs.data / store.STORE_DIR / "chroma").iterdir():
        path.write_bytes(b"PK\x03\x04 not a zip")
    assert refs()[1] == {"decoded": ["a.wav", "b.wav"], "clap": 0, "chroma": 2}
    monkeypatch.setattr(mem, "CHROMA_VERSION", mem.CHROMA_VERSION + 1)
    assert refs()[1] == {"decoded": ["a.wav", "b.wav"], "clap": 0, "chroma": 2}
    assert refs()[1]["decoded"] == []


def test_a_dataset_that_cannot_be_written_still_scores_and_is_tried_once(refs, monkeypatch):
    tries = []

    def refused(path, timeout):
        tries.append(timeout)
        raise TimeoutError("the dataset is busy")

    with monkeypatch.context() as m:
        m.setattr(store, "_acquire", refused)
        locked, work = refs()
    assert work["decoded"] == ["a.wav", "b.wav", "held.wav"] and len(tries) == 1 and tries[0] <= 5.0
    assert not list(refs.data.rglob("*.npz"))
    assert_same_references(locked, refs()[0])


def test_a_song_replaced_while_it_is_read_is_not_cached(refs):
    def load(path):
        audio = prepare.load_audio(path)
        if Path(path).name == "a.wav":
            os.utime(path, ns=(1, Path(path).stat().st_mtime_ns + 10 ** 9))
        return audio

    refs(load=load)
    assert refs()[1] == {"decoded": ["a.wav"], "clap": 1, "chroma": 1}


def test_one_failing_part_does_not_lose_the_other(refs, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(FakeClap, "windows", lambda self, wave, sr: (_ for _ in ()).throw(RuntimeError("no memory")))
        scorer, work = refs()
    assert scorer.broken == {"clap"} and sorted(scorer.tracks) == ["a.wav", "b.wav"]
    assert work["decoded"] == ["a.wav", "b.wav", "held.wav"]
    assert refs()[1] == {"decoded": ["a.wav", "b.wav", "held.wav"], "clap": 3, "chroma": 0}


def test_the_instrumental_chroma_follows_the_stem(refs):
    paths = [stems.stem_path(refs.data, refs.data / f"{n}.wav", "instrumental") for n in ("a", "b", "held")]
    for i, path in enumerate(paths):
        write_song(path, 300.0 + 50 * i)
    names = [p.name for p in paths]
    assert refs(audio_source="instrumental")[1] == {"decoded": names, "clap": 3, "chroma": 2}
    assert refs(audio_source="instrumental")[1]["chroma"] == 0
    assert not (refs.data / store.STORE_DIR / "embeddings").exists()  # that cache is for the songs themselves
    write_song(paths[1], 600.0)
    os.utime(paths[1], ns=(1, 10 ** 18))
    assert refs(audio_source="instrumental")[1]["chroma"] == 1
    assert refs()[1]["chroma"] == 2  # the mix has chroma of its own
    assert refs(audio_source="instrumental")[1]["chroma"] == 0


def test_chroma_of_another_module_is_not_cached(refs):
    import types

    fake = types.SimpleNamespace(chroma=lambda wave, sr: np.ones((12, 3), dtype=np.float32))
    refs(memorization=fake)
    assert not (refs.data / store.STORE_DIR / "chroma").exists()
    assert refs()[1]["chroma"] == 2


# ---- Whisper for lyrics and timings (id 35)
class FakeWhisperModel:
    loads = 0
    heard: list = []

    def __init__(self, path, device):
        type(self).loads += 1

    def transcribe(self, wave):
        type(self).heard.append(len(wave))
        return {"language": "en", "chunks": list(CHUNKS)}

    def close(self):
        pass


@pytest.fixture
def whisper(tmp_path, monkeypatch):
    from rulzmusic.prep import whisper as module

    FakeWhisperModel.loads, FakeWhisperModel.heard = 0, []
    monkeypatch.setattr(module, "WhisperTranscriber", FakeWhisperModel)
    monkeypatch.setattr(prepare, "download_model", lambda repo, cache_dir, patterns=None: "/fake/" + repo)
    monkeypatch.setattr(prepare, "load_audio", lambda path: (np.zeros(16000, dtype=np.float32), 16000))
    for name in ("a", "b", "c"):
        (tmp_path / f"{name}.wav").write_bytes(b"x" * 10)
        (tmp_path / f"{name}.lyrics.txt").write_text(LYRICS, encoding="utf-8")
    return FakeWhisperModel


def prep(folder, **kw):
    options = {"lyrics": "whisper", "captions": "none", "analysis": False, "timing": True, "device": "cpu", **kw}
    return prepare.run(folder, prepare.PrepOptions(**options))


def timing_files(folder):
    return {p.name: p.read_bytes() for p in (folder / store.STORE_DIR).glob("*.timing.json")}


def test_whisper_hears_each_song_once_for_lyrics_and_timings(tmp_path, whisper):
    summary = prep(tmp_path)
    assert summary["timing"] == {"timed": 3, "unmatched": 0, "failed": 0} and summary["errors"] == []
    assert whisper.loads == 1 and len(whisper.heard) == 3
    together = timing_files(tmp_path)
    prep(tmp_path, lyrics="none", redo=True)  # the timings alone: the model is loaded for them
    assert whisper.loads == 2 and len(whisper.heard) == 6
    assert timing_files(tmp_path) == together and len(together) == 3


def test_only_a_song_changed_since_its_lyrics_is_heard_again(tmp_path, whisper, monkeypatch):
    real = prepare.PrepJob._time_lyrics

    def change_first(self, songs):
        (tmp_path / "b.wav").write_bytes(b"y" * 20)
        return real(self, songs)

    monkeypatch.setattr(prepare.PrepJob, "_time_lyrics", change_first)
    assert prep(tmp_path)["timing"]["timed"] == 3
    assert whisper.loads == 2 and len(whisper.heard) == 4
    assert timing.read_timing(tmp_path, tmp_path / "b.wav", LYRICS)


@pytest.mark.parametrize("late", [False, True])
def test_timings_reuse_only_what_was_heard_in_the_same_audio(tmp_path, whisper, monkeypatch, late):
    """With the vocal stems there from the start both stages read them; stems that appear in between are heard again."""
    import types

    ready = [not late]
    fake = types.SimpleNamespace(stems_current=lambda dataset, audio: ready[0],
                                 stem_path=lambda dataset, audio, stem: tmp_path / ".vocals" / (Path(audio).name + ".flac"))
    monkeypatch.setattr(prepare, "get_stems", lambda: fake)
    monkeypatch.setattr(prepare.PrepJob, "_separate", lambda self, songs: None)
    (tmp_path / ".vocals").mkdir()
    for name in ("a", "b", "c"):
        (tmp_path / ".vocals" / f"{name}.wav.flac").write_bytes(b"v")
    real = prepare.PrepJob._time_lyrics

    def stems_ready(self, songs):
        ready[0] = True
        return real(self, songs)

    monkeypatch.setattr(prepare.PrepJob, "_time_lyrics", stems_ready)
    assert prep(tmp_path, lyrics_from="vocals")["timing"]["timed"] == 3
    assert (whisper.loads, len(whisper.heard)) == ((2, 6) if late else (1, 3))


def test_a_model_that_does_not_load_fails_only_the_songs_not_heard(tmp_path, whisper, monkeypatch):
    real = prepare.PrepJob._time_lyrics

    def change_first(self, songs):
        (tmp_path / "b.wav").write_bytes(b"y" * 20)
        monkeypatch.setattr(prepare, "download_model", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
        return real(self, songs)

    monkeypatch.setattr(prepare.PrepJob, "_time_lyrics", change_first)
    summary = prep(tmp_path)
    assert summary["timing"] == {"timed": 2, "unmatched": 0, "failed": 1} and len(summary["errors"]) == 1


# ---- the health check's stored results (ids 39 and 40)
def health_folder(root: Path) -> Path:
    root.mkdir()
    for name in "abcd":
        sf.write(str(root / f"{name}.wav"), tone(seconds=6, rate=16000).T, 16000)
    return root


def stop_after(n):
    calls = []
    return lambda: calls.append(1) or len(calls) > n


def test_a_stopped_health_check_keeps_what_it_decoded(tmp_path):
    root = health_folder(tmp_path / "ds")
    report = health.check_folder(root, stop=stop_after(2))
    assert report["stopped"] and report["decoded"] == 2
    assert health.last_report_counts(root) is None  # two songs were never checked
    full = health.check_folder(root)
    assert full["decoded"] == 2 and full["checked"] == 4 and health.last_report_counts(root) is not None
    # a stop keeps the older results of the songs it did not reach; a full check drops deleted songs
    sf.write(str(root / "a.wav"), tone(seconds=7, rate=16000).T, 16000)
    assert health.check_folder(root, stop=stop_after(1))["decoded"] == 1
    assert health.check_folder(root)["decoded"] == 0
    (root / "d.wav").unlink()
    health.check_folder(root)
    assert set(json.loads((root / health.HEALTH_FILE).read_text(encoding="utf-8"))["songs"]) == {"a.wav", "b.wav", "c.wav"}


def test_another_length_limit_decodes_nothing_and_reports_the_same(tmp_path):
    root = tmp_path / "ds"
    root.mkdir()
    rate = 16000
    sf.write(str(root / "normal.wav"), tone(seconds=6, rate=rate).T, rate)
    sf.write(str(root / "long.wav"), tone(seconds=20, rate=rate).T, rate)
    nan = tone(seconds=20, rate=rate)
    nan[:, 5] = np.nan
    sf.write(str(root / "nan.wav"), nan.T, rate, subtype="FLOAT")
    sf.write(str(root / "empty.wav"), np.zeros((0, 2), dtype=np.float32), rate)
    (root / "broken.wav").write_bytes(b"RIFF0000WAVEjunk")

    def fresh(limit):
        (root / health.HEALTH_FILE).unlink(missing_ok=True)
        return health.check_folder(root, limit)

    want = {limit: fresh(limit) for limit in (0, 10, 15)}
    assert "long" in codes(want[10]["songs"]["long.wav"]["issues"])
    assert "long" not in codes(want[10]["songs"]["nan.wav"]["issues"])
    fresh(10)
    for limit in (0, 10, 15, 0):
        report = health.check_folder(root, limit)
        assert report["decoded"] == 0
        assert report["songs"] == want[limit]["songs"] and report["counts"] == want[limit]["counts"]


def test_a_stop_with_another_limit_leaves_one_limit_in_the_store(tmp_path):
    root = health_folder(tmp_path / "ds")
    health.check_folder(root, 2)
    (root / "a.wav").write_bytes((root / "a.wav").read_bytes() + b"\0\0")
    assert health.check_folder(root, 0, stop=stop_after(1))["decoded"] == 1
    data = json.loads((root / health.HEALTH_FILE).read_text(encoding="utf-8"))
    assert data["long_seconds"] == 0 and len(data["songs"]) == 4
    assert not any("long" in codes(s["issues"]) for s in data["songs"].values())


# ---- melody and lyrics (ids 42 and 43)
def melody_by_cubes(render, track):
    """The score as it was worked out before: every key shift's similarity and cumulative cube at once."""
    window = round(mem.MELODY_WINDOW_SECONDS / mem.CHROMA_HOP_SECONDS)
    n, m = render.shape[1], track.shape[1]
    if n < window or m < window:
        return 0.0
    sim = np.einsum("skn,km->snm", np.stack([np.roll(render, s, axis=0) for s in range(12)]), track)
    run = np.zeros((12, n + 1, m + 1), dtype=np.float64)
    for i in range(n):
        run[:, i + 1, 1:] = run[:, i, :-1] + sim[:, i, :]
    return float(np.clip((run[:, window:, window:] - run[:, :-window, :-window]).max() / window, 0.0, 1.0))


def random_chroma(rng, frames):
    x = rng.random((12, frames)).astype(np.float32) ** 3
    return x / np.linalg.norm(x, axis=0, keepdims=True)


def test_melody_scores_are_the_same_as_before():
    rng = np.random.default_rng(0)
    track = random_chroma(rng, 300)
    zeros = random_chroma(rng, 90)
    zeros[:, 20:35] = 0.0
    cases = [(random_chroma(rng, n), random_chroma(rng, m)) for n, m in
             ((120, 300), (40, 300), (120, 40), (40, 40), (300, 90), (39, 300), (120, 39), (41, 41))]
    cases += [(np.roll(track[:, 60:130], 5, axis=0), track), (zeros, track), (np.zeros((12, 50), np.float32), track)]
    for render, other in cases:
        got = mem.melody_copy(render, other)
        assert type(got) is float and got == pytest.approx(melody_by_cubes(render, other), abs=1e-6)
    assert mem.melody_copy(*cases[8]) == pytest.approx(1.0, abs=1e-6)


def test_melody_copy_does_not_allocate_a_cube_of_running_sums(monkeypatch):
    rng = np.random.default_rng(1)
    render, track = random_chroma(rng, 120), random_chroma(rng, 960)
    made, real = [], np.zeros
    monkeypatch.setattr(mem.np, "zeros", lambda shape, *a, **k: made.append(int(np.prod(shape))) or real(shape, *a, **k))
    mem.melody_copy(render, track)
    assert sum(made) <= 2 * 12 * 961


SONGS = {"one": "[Verse]\nwalking down the empty road tonight and nobody is here with me",
         "two": "something else entirely is sung in this other little song of mine",
         "cjk": "\u6211\u60f3\u548c\u4f60\u4e00\u8d77\u53bb\u6d77\u8fb9\u770b\u4e00\u770b\u98ce\u666f\u548c\u5929\u7a7a", "none": ""}


@pytest.mark.parametrize("transcript", [None, "", SONGS["cjk"], SONGS["one"], SONGS["two"] + " " + SONGS["one"], "la la"])
@pytest.mark.parametrize("prompt", ["", SONGS["two"]])
def test_check_gives_the_scores_of_each_pair(transcript, prompt):
    track = {"one": random_chroma(np.random.default_rng(2), 60)}
    out = mem.check(track["one"], track, transcript, SONGS, prompt)
    if transcript is None:
        assert out["lyrics"] is None and out["lyrics_track"] is None
        return
    want = {name: mem.lyric_overlap(transcript, text, prompt) for name, text in SONGS.items()}
    assert out["lyrics_track"] == max(want, key=want.get) and out["lyrics"] == max(want.values())
    assert mem.check(track["one"], track, transcript, {}, prompt)["lyrics"] == 0.0


def test_a_songs_lyrics_are_split_once_for_all_renders(monkeypatch):
    calls, real = [], mem._ngrams
    monkeypatch.setattr(mem, "_ngrams", lambda text: calls.append(text) or real(text))
    lyrics = {f"s{i}": f"song number {i} has these seven or more words to count {i}" for i in range(20)}
    for render in range(5):
        mem.check(np.zeros((12, 1)), {}, f"render {render} sings a few words that nobody else sings", lyrics, "prompt")
    assert len(calls) == 20 + 5 * 2


# ---- shared helpers (ids 45 and 46) and the thread cap (id 6)
@pytest.mark.parametrize("write, name", [(lambda d: probes.write_state(d / "new" / "p.json", {"x": "z\udce9"}), "new/p.json"),
                                         (lambda d: race.write_race(d, {"runs": []}), race.RACE_FILE)])
def test_state_files_survive_a_reader_that_holds_them(tmp_path, monkeypatch, write, name):
    real, left = os.replace, [1]

    def replace(src, dst):
        if left[0]:
            left[0] -= 1
            raise PermissionError(13, "in use")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(store.time, "sleep", lambda s: None)
    write(tmp_path)
    before = (tmp_path / name).read_bytes()
    assert json.loads(before) and not list(tmp_path.rglob("*.tmp"))
    left[0] = 1000
    with pytest.raises(PermissionError):
        write(tmp_path)
    assert (tmp_path / name).read_bytes() == before and not list(tmp_path.rglob("*.tmp"))


def test_an_export_reads_the_run_config_in_one_place(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="no run_config.json or config.yaml"):
        export_checkpoint.export_checkpoint(tmp_path, 1)
    base = {"family": "acestep15", "dataset": "d", "output_dir": "o"}
    (tmp_path / "config.yaml").write_text(json.dumps({**base, "name": "yaml"}), encoding="utf-8")  # JSON is YAML
    assert export_checkpoint._run_config(tmp_path).name == "yaml"
    (tmp_path / "run_config.json").write_text(json.dumps({**base, "name": "json"}), encoding="utf-8")
    assert export_checkpoint._run_config(tmp_path).name == "json"
    asked = []
    monkeypatch.setattr(export_checkpoint, "_run_config", lambda run: asked.append(run) or (_ for _ in ()).throw(KeyError()))
    with pytest.raises(KeyError):
        export_checkpoint._export_checkpoint(tmp_path, 1)
    assert asked == [tmp_path]


def test_prepare_caps_the_cpu_threads_before_it_works(tmp_path, monkeypatch):
    from rulzmusic.common import machine

    order = []
    monkeypatch.setattr(machine, "cap_cpu_threads", lambda: order.append("cap"), raising=False)
    monkeypatch.setattr(prepare, "run", lambda *a, **k: order.append("run") or {"errors": []})
    assert prepare.main([str(tmp_path), "--device", "cpu"]) == 0
    assert order == ["cap", "run"]
