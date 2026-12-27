"""Stems: paths, freshness, atomic writes, and the separator with a tiny randomly initialised HTDemucs (CPU, no download)."""
import json
import os
import sys
import types
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from rulzmusic.prep import stems
from rulzmusic.prep.vendor.demucs.apply import apply_model
from rulzmusic.prep.vendor.demucs.htdemucs import HTDemucs

SOURCES = ["drums", "bass", "other", "vocals"]


def tiny_model(seed: int = 0) -> HTDemucs:
    torch.manual_seed(seed)
    model = HTDemucs(SOURCES, audio_channels=2, samplerate=44100, segment=Fraction(1, 2), channels=4,
                     channels_time=None, growth=2, nfft=512, depth=2, freq_emb=0.0, t_layers=1, t_heads=2,
                     t_hidden_scale=2.0, bottom_channels=0, dconv_depth=1, dconv_comp=2, kernel_size=8, stride=4,
                     time_stride=2, t_dropout=0.0, cac=True, multi_freqs=[], rewrite=True)
    return model.eval()


def make_song(folder: Path, rel: str = "song.mp3", payload: bytes = b"audio") -> Path:
    path = folder / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def fake_stems(n: int = 4410) -> dict:
    rng = np.random.default_rng(1)
    return {name: (rng.standard_normal((2, n)) * 0.1).astype(np.float32) for name in stems.STEM_NAMES}


# ---------------------------------------------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------------------------------------------

def test_stem_path_keeps_suffix_and_nested_folders(tmp_path):
    song = make_song(tmp_path, "a/b/song.mp3")
    assert stems.stem_path(tmp_path, song, "vocals") == tmp_path / ".rulz_stems" / "a" / "b" / "song.mp3.vocals.flac"
    assert stems.stem_path(tmp_path, song, "instrumental").name == "song.mp3.instrumental.flac"
    assert stems.stems_info_path(tmp_path, song) == tmp_path / ".rulz_stems" / "a" / "b" / "song.mp3.stems.json"


def test_same_stem_in_two_formats_does_not_collide(tmp_path):
    a, b = make_song(tmp_path, "x.mp3"), make_song(tmp_path, "x.wav")
    assert stems.stem_path(tmp_path, a, "vocals") != stems.stem_path(tmp_path, b, "vocals")


def test_stems_folder_is_hidden_so_scan_dataset_skips_it(tmp_path):
    from rulzmusic.train import scan_dataset

    song = make_song(tmp_path, "song.wav")
    stems.write_stems(tmp_path, song, fake_stems())
    assert stems.STEMS_DIR.startswith(".")
    assert scan_dataset(tmp_path) == [song]


def test_stem_path_rejects_unknown_stem_and_outside_audio(tmp_path):
    song = make_song(tmp_path, "song.wav")
    with pytest.raises(ValueError):
        stems.stem_path(tmp_path, song, "drums")
    other = make_song(tmp_path.parent / (tmp_path.name + "_other"), "x.wav")
    with pytest.raises(ValueError):
        stems.stem_path(tmp_path, other, "vocals")


# ---------------------------------------------------------------------------------------------------------------
# freshness and writing
# ---------------------------------------------------------------------------------------------------------------

def test_write_stems_then_current(tmp_path):
    song = make_song(tmp_path, "sub/song.mp3")
    assert not stems.stems_current(tmp_path, song)
    written = stems.write_stems(tmp_path, song, fake_stems())
    assert set(written) == set(stems.STEM_NAMES) and all(p.is_file() for p in written.values())
    assert stems.stems_current(tmp_path, song)
    info = json.loads(stems.stems_info_path(tmp_path, song).read_text(encoding="utf-8"))
    stat = song.stat()
    assert info["model"] == stems.SEPARATOR_MODEL and info["size"] == stat.st_size
    assert info["mtime_ns"] == stat.st_mtime_ns and info["sample_rate"] == stems.STEM_SAMPLE_RATE and info["written"]
    data, rate = sf.read(str(written["vocals"]), always_2d=True)
    assert rate == 44100 and data.shape == (4410, 2)
    assert not [p for p in (tmp_path / ".rulz_stems").rglob("*") if p.suffix == ".tmp"]


def test_stems_current_goes_false_when_audio_changes(tmp_path):
    song = make_song(tmp_path)
    stems.write_stems(tmp_path, song, fake_stems())
    assert stems.stems_current(tmp_path, song)
    stat = song.stat()
    os.utime(song, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))  # touched
    assert not stems.stems_current(tmp_path, song)
    stems.write_stems(tmp_path, song, fake_stems())
    assert stems.stems_current(tmp_path, song)
    song.write_bytes(b"different length")  # size changed
    assert not stems.stems_current(tmp_path, song)


def test_stems_current_needs_the_model_and_both_files(tmp_path, monkeypatch):
    song = make_song(tmp_path)
    stems.write_stems(tmp_path, song, fake_stems(), model="htdemucs")
    assert not stems.stems_current(tmp_path, song)  # written by another model than SEPARATOR_MODEL
    monkeypatch.setattr(stems, "SEPARATOR_MODEL", "htdemucs")
    assert stems.stems_current(tmp_path, song)
    stems.stem_path(tmp_path, song, "instrumental").unlink()
    assert not stems.stems_current(tmp_path, song)


def test_stems_current_false_for_missing_audio_or_bad_info(tmp_path):
    song = make_song(tmp_path)
    stems.write_stems(tmp_path, song, fake_stems())
    stems.stems_info_path(tmp_path, song).write_text("{not json", encoding="utf-8")
    assert not stems.stems_current(tmp_path, song)
    stems.stems_info_path(tmp_path, song).write_text("[]", encoding="utf-8")
    assert not stems.stems_current(tmp_path, song)
    song.unlink()
    assert not stems.stems_current(tmp_path, song)


def test_failed_flac_write_leaves_no_info_and_no_temp_files(tmp_path, monkeypatch):
    song = make_song(tmp_path)
    real_write = sf.write
    calls = {"n": 0}

    def flaky(file, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:  # the second stem fails
            raise RuntimeError("disk full")
        return real_write(file, *args, **kwargs)

    monkeypatch.setattr(sf, "write", flaky)
    with pytest.raises(RuntimeError):
        stems.write_stems(tmp_path, song, fake_stems())
    assert not stems.stems_info_path(tmp_path, song).exists()
    assert not stems.stems_current(tmp_path, song)
    assert not any(stems.stem_path(tmp_path, song, n).exists() for n in stems.STEM_NAMES)
    assert not list((tmp_path / ".rulz_stems").glob("*.tmp"))


def test_failed_rewrite_drops_the_old_claim(tmp_path, monkeypatch):
    song = make_song(tmp_path)
    stems.write_stems(tmp_path, song, fake_stems())
    monkeypatch.setattr(sf, "write", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        stems.write_stems(tmp_path, song, fake_stems())
    # the old pair is still complete and still described by its info file, because nothing was replaced
    assert stems.stems_current(tmp_path, song)


def test_write_stems_needs_both_stems(tmp_path):
    song = make_song(tmp_path)
    with pytest.raises(ValueError):
        stems.write_stems(tmp_path, song, {"vocals": fake_stems()["vocals"]})
    assert not stems.stems_info_path(tmp_path, song).exists()


# ---------------------------------------------------------------------------------------------------------------
# the separator, with a tiny random HTDemucs
# ---------------------------------------------------------------------------------------------------------------

def reference(model, wave: np.ndarray):
    """What the separator should return for one model, computed by hand: normalised mix through apply_model."""
    mix = torch.from_numpy(wave)
    ref = mix.mean(0)
    mean, std = ref.mean(), ref.std()
    with torch.inference_mode():
        out = apply_model(model, ((mix - mean) / std)[None], overlap=0.25, device="cpu")[0] * std + mean
    return out


def test_separate_shapes_rate_and_instrumental_is_sum_of_non_vocal_sources():
    model = tiny_model()
    sep = stems.Separator.from_models([model], [[1., 1., 1., 1.]])
    rng = np.random.default_rng(3)
    wave = (rng.standard_normal((2, 44100 + 123)) * 0.1).astype(np.float32)  # 1.003 s: three half-second segments
    out = sep.separate(wave, 44100)
    assert set(out) == {"vocals", "instrumental"}
    for stem in out.values():
        assert stem.shape == wave.shape and stem.dtype == np.float32
    ref = reference(model, wave)
    np.testing.assert_allclose(out["vocals"], ref[3].numpy(), atol=1e-5)
    np.testing.assert_allclose(out["instrumental"], (ref[0] + ref[1] + ref[2]).numpy(), atol=1e-5)
    # the stems add up to the model's whole output
    np.testing.assert_allclose(out["vocals"] + out["instrumental"], ref.sum(0).numpy(), atol=1e-5)


def test_bag_weights_pick_each_models_sources():
    a, b = tiny_model(1), tiny_model(2)
    # model a counts for drums, bass and other; model b only for the vocals (the htdemucs_ft layout, shortened)
    sep = stems.Separator.from_models([a, b], [[1., 1., 1., 0.], [0., 0., 0., 1.]])
    rng = np.random.default_rng(4)
    wave = (rng.standard_normal((2, 30000)) * 0.1).astype(np.float32)
    out = sep.separate(wave, 44100)
    ra, rb = reference(a, wave), reference(b, wave)
    np.testing.assert_allclose(out["vocals"], rb[3].numpy(), atol=1e-5)
    np.testing.assert_allclose(out["instrumental"], (ra[0] + ra[1] + ra[2]).numpy(), atol=1e-5)


def test_bag_with_shared_source_averages_the_models():
    a, b = tiny_model(1), tiny_model(2)
    sep = stems.Separator.from_models([a, b], [[1., 1., 1., 1.], [1., 1., 1., 1.]])
    wave = (np.random.default_rng(5).standard_normal((2, 20000)) * 0.1).astype(np.float32)
    out = sep.separate(wave, 44100)
    ra, rb = reference(a, wave), reference(b, wave)
    np.testing.assert_allclose(out["vocals"], ((ra[3] + rb[3]) / 2).numpy(), atol=1e-5)


def test_separate_accepts_mono_and_other_rates_and_reports_progress():
    sep = stems.Separator.from_models([tiny_model()], [[1., 1., 1., 1.]])
    seen = []
    mono = (np.random.default_rng(6).standard_normal(22050) * 0.1).astype(np.float32)  # 1 s at 22.05 kHz
    out = sep.separate(mono, 22050, progress=seen.append)
    assert out["vocals"].shape == (2, 44100) and out["instrumental"].shape == (2, 44100)
    assert seen and seen[-1] == 1.0 and seen == sorted(seen)


def test_separate_silence_and_empty_come_back_as_zeros():
    sep = stems.Separator.from_models([tiny_model()], [[1., 1., 1., 1.]])
    for wave in (np.zeros((2, 8000), dtype=np.float32), np.zeros((2, 0), dtype=np.float32)):
        out = sep.separate(wave, 44100)
        assert out["vocals"].shape == wave.shape and not out["vocals"].any() and not out["instrumental"].any()


def test_separate_file_decodes_with_pyav_and_close_frees_models(tmp_path):
    path = tmp_path / "tone.wav"
    t = np.arange(22050) / 22050
    sf.write(str(path), (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), 22050)  # mono, 22.05 kHz
    sep = stems.Separator.from_models([tiny_model()], [[1., 1., 1., 1.]])
    out = sep.separate_file(path)
    assert out["vocals"].shape[0] == 2 and abs(out["vocals"].shape[1] - 44100) <= 2
    sep.close()
    assert sep._models == []


def test_unknown_model_name_is_refused():
    with pytest.raises(ValueError):
        stems.Separator(device="cpu", model="nope")


def test_pinned_checkpoint_table_is_consistent():
    for name, spec in stems.MODELS.items():
        assert len(spec["files"]) == len(spec["weights"])
        for file, sha in spec["files"]:
            assert len(sha) == 64 and file.endswith(".th")
            assert file.split("-")[1][:-3] == sha[:8]  # the file name's tag is the start of its sha256 (upstream checks it)
        for k in range(4):
            assert sum(w[k] for w in spec["weights"]) > 0
    assert stems.SEPARATOR_MODEL in stems.MODELS


# ---------------------------------------------------------------------------------------------------------------
# checkpoint loading and download checks
# ---------------------------------------------------------------------------------------------------------------

def _save_upstream_style_checkpoint(path: Path, model: HTDemucs) -> None:
    """Write a file shaped like upstream's: the model class pickled under its upstream path `demucs.htdemucs`."""
    fake = types.ModuleType("demucs.htdemucs")
    fake.HTDemucs = HTDemucs
    parent = types.ModuleType("demucs")
    old = (HTDemucs.__module__, sys.modules.get("demucs"), sys.modules.get("demucs.htdemucs"))
    HTDemucs.__module__ = "demucs.htdemucs"
    sys.modules["demucs"], sys.modules["demucs.htdemucs"] = parent, fake
    try:
        args, kwargs = model._init_args_kwargs
        state = {k: v.half() for k, v in model.state_dict().items()}
        torch.save({"klass": HTDemucs, "args": args, "kwargs": kwargs, "state": state}, str(path))
    finally:
        HTDemucs.__module__ = old[0]
        for name, mod in (("demucs", old[1]), ("demucs.htdemucs", old[2])):
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


def test_load_checkpoint_maps_upstream_class_to_the_vendored_one(tmp_path):
    model = tiny_model(7)
    path = tmp_path / "x.th"
    _save_upstream_style_checkpoint(path, model)
    loaded = stems.load_checkpoint(path)
    assert isinstance(loaded, HTDemucs) and not loaded.training
    x = torch.randn(1, 2, 22050)
    with torch.no_grad():
        assert (loaded(x) - model(x)).abs().max() < 0.05  # half precision on disk


def test_load_checkpoint_refuses_other_classes(tmp_path):
    marker = tmp_path / "ran"

    class Evil:
        def __reduce__(self):
            return (os.system, (f"echo hi > {marker}",))

    path = tmp_path / "evil.th"
    torch.save({"klass": Evil()}, str(path))
    with pytest.raises(Exception):
        stems.load_checkpoint(path)
    assert not marker.exists()


def test_ensure_checkpoint_uses_a_verified_file_and_never_a_wrong_one(tmp_path, monkeypatch):
    import hashlib

    payload = b"pretend weights"
    sha = hashlib.sha256(payload).hexdigest()
    (tmp_path / "m.th").write_bytes(payload)
    assert stems.ensure_checkpoint("m.th", sha, str(tmp_path)) == tmp_path / "m.th"  # no download needed

    class Response:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, n):
            data, self.data = self.data[:n], self.data[n:]
            return data

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=0: Response(b"corrupted"))
    (tmp_path / "m.th").write_bytes(b"damaged")
    with pytest.raises(RuntimeError):
        stems.ensure_checkpoint("m.th", sha, str(tmp_path))
    assert not (tmp_path / "m.th").exists() and not list(tmp_path.glob("*.tmp"))
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=0: Response(payload))
    assert stems.ensure_checkpoint("m.th", sha, str(tmp_path)).read_bytes() == payload


# ---------------------------------------------------------------------------------------------------------------
# review fixes: legacy-format pickles, explicit load(), a song that changes while it is separated
# ---------------------------------------------------------------------------------------------------------------

RAN = []


def _mark():
    RAN.append(1)


class _Marker:
    def __reduce__(self):
        return (_mark, ())


def test_load_checkpoint_refuses_a_non_zip_pickle_without_running_it(tmp_path):
    import pickle

    RAN.clear()
    path = tmp_path / "legacy.th"
    path.write_bytes(pickle.dumps(_Marker()))  # plain pickle: torch takes its legacy path
    with pytest.raises(Exception):
        stems.load_checkpoint(path)
    assert RAN == []
    marker = tmp_path / "ran"

    class Evil:
        def __reduce__(self):
            return (os.system, (f"echo hi > {marker}",))

    path.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(Exception):
        stems.load_checkpoint(path)
    assert not marker.exists()


def test_separator_load_is_explicit_and_idempotent(monkeypatch):
    calls = []
    monkeypatch.setattr(stems, "ensure_checkpoint", lambda name, sha, cache: calls.append(name) or Path(name))
    monkeypatch.setattr(stems, "load_checkpoint", lambda path: tiny_model())
    sep = stems.Separator(device="cpu", model="htdemucs")
    assert calls == []  # constructing downloads nothing
    sep.load()
    sep.load()
    assert calls == [stems.MODELS["htdemucs"]["files"][0][0]] and len(sep._models) == 1

    def fail(name, sha, cache):
        raise RuntimeError("offline")

    monkeypatch.setattr(stems, "ensure_checkpoint", fail)
    with pytest.raises(RuntimeError):
        stems.Separator(device="cpu", model="htdemucs").load()


def test_write_stems_refuses_a_song_that_changed_while_separating(tmp_path):
    song = make_song(tmp_path)
    before = song.stat()
    source = (before.st_size, before.st_mtime_ns)
    song.write_bytes(b"replaced while the model ran")
    with pytest.raises(ValueError, match="changed while"):
        stems.write_stems(tmp_path, song, fake_stems(), source_stat=source)
    assert not stems.stems_info_path(tmp_path, song).exists()
    assert not any(stems.stem_path(tmp_path, song, n).exists() for n in stems.STEM_NAMES)
    assert not list((tmp_path / ".rulz_stems").glob("*.tmp"))


def test_write_stems_with_matching_source_stat_records_it(tmp_path):
    song = make_song(tmp_path)
    stat = song.stat()
    stems.write_stems(tmp_path, song, fake_stems(), source_stat=(stat.st_size, stat.st_mtime_ns))
    assert stems.stems_current(tmp_path, song)
    info = json.loads(stems.stems_info_path(tmp_path, song).read_text(encoding="utf-8"))
    assert (info["size"], info["mtime_ns"]) == (stat.st_size, stat.st_mtime_ns)


def test_changed_song_keeps_the_old_pair_untouched(tmp_path):
    song = make_song(tmp_path)
    stems.write_stems(tmp_path, song, fake_stems())
    old = stems.stem_path(tmp_path, song, "vocals").read_bytes()
    stat = song.stat()
    song.write_bytes(b"new content here")
    with pytest.raises(ValueError):
        stems.write_stems(tmp_path, song, fake_stems(), source_stat=(stat.st_size, stat.st_mtime_ns))
    assert stems.stem_path(tmp_path, song, "vocals").read_bytes() == old
    assert not stems.stems_current(tmp_path, song)  # the song changed, so the old pair is stale


# ---------------------------------------------------------------------------------------------------------------
# mono songs keep their level (FFmpeg's mono to stereo mix is 3 dB quieter)
# ---------------------------------------------------------------------------------------------------------------

def make_tone(folder: Path, name: str, channels: int) -> Path:
    tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(44100) / 44100)).astype(np.float32)
    sf.write(str(folder / name), np.stack([tone] * channels, axis=1), 44100, subtype="FLOAT")
    return folder / name


def forget_audio_rule(folder: Path, song: Path) -> None:
    """Make the song's info file one of an older version."""
    path = stems.stems_info_path(folder, song)
    info = json.loads(path.read_text(encoding="utf-8"))
    del info["audio_rule"]
    path.write_text(json.dumps(info), encoding="utf-8")


@pytest.mark.parametrize("rate", [44100, 22050])
def test_decode_stereo_keeps_the_level_the_trainer_uses(tmp_path, rate):
    from rulzmusic.families.acestep15.stage import load_audio_stereo

    for channels in (1, 2):
        path = make_tone(tmp_path, f"{channels}.wav", channels)
        wave = stems.decode_stereo(path, rate)
        assert wave.dtype == np.float32 and wave.shape == (2, rate)
        np.testing.assert_allclose(wave, load_audio_stereo(path, rate).numpy(), atol=1e-6)
        assert np.sqrt((wave ** 2).mean()) == pytest.approx(0.5 / np.sqrt(2), rel=0.01)


def test_quiet_mono_stems_names_only_old_stems_of_mono_songs(tmp_path):
    mono, stereo = make_tone(tmp_path, "mono.wav", 1), make_tone(tmp_path, "stereo.wav", 2)
    assert not stems.quiet_mono_stems(tmp_path, mono)  # no stems yet
    for song in (mono, stereo):
        stems.write_stems(tmp_path, song, fake_stems())
        assert not stems.quiet_mono_stems(tmp_path, song)
        forget_audio_rule(tmp_path, song)
    assert stems.quiet_mono_stems(tmp_path, mono) and not stems.quiet_mono_stems(tmp_path, stereo)
    assert stems.stems_current(tmp_path, mono)  # a run that uses them is not refused
    unreadable = make_song(tmp_path, "bad.mp3")
    stems.write_stems(tmp_path, unreadable, fake_stems())
    forget_audio_rule(tmp_path, unreadable)
    assert not stems.quiet_mono_stems(tmp_path, unreadable)


def test_prepare_with_stems_makes_quiet_mono_stems_again(tmp_path):
    from rulzmusic import prepare

    mono, stereo = make_tone(tmp_path, "mono.wav", 1), make_tone(tmp_path, "stereo.wav", 2)
    for song in (mono, stereo):
        stems.write_stems(tmp_path, song, fake_stems())
        forget_audio_rule(tmp_path, song)
    job = prepare.PrepJob(tmp_path, prepare.PrepOptions(stems=True))
    assert job._stem_todo([mono, stereo], stems) == [mono]
    stems.write_stems(tmp_path, mono, fake_stems())
    assert job._stem_todo([mono, stereo], stems) == []


def test_training_on_quiet_mono_stems_warns_unless_a_loudness_target_evens_them_out(tmp_path, caplog):
    from rulzmusic import train
    from rulzmusic.families.acestep15.settings import AceStepSettings
    from test_cli import CliFakeStage
    from test_train_stems_loudness import _cfg

    data = tmp_path / "data"
    data.mkdir()
    mono = make_tone(data, "mono.wav", 1)
    stems.write_stems(data, mono, fake_stems())
    forget_audio_rule(data, mono)
    for loudness, warned in ((None, True), (-14.0, False)):
        settings = AceStepSettings(audio_source="instrumental", loudness_lufs=loudness)
        caplog.clear()
        train.encode_dataset(_cfg(data, tmp_path / "out", audio_source="instrumental", loudness_lufs=loudness),
                             types.SimpleNamespace(settings=settings), CliFakeStage())
        assert ("3 dB too quiet" in caplog.text) is warned


def test_prepare_missing_only_counts_quiet_mono_stems(tmp_path):
    from rulzmusic.webui import prep as webprep

    mono, stereo = make_tone(tmp_path, "mono.wav", 1), make_tone(tmp_path, "stereo.wav", 2)
    for song in (mono, stereo):
        stems.write_stems(tmp_path, song, fake_stems())
        forget_audio_rule(tmp_path, song)
    form = {"stems": True}
    rows = [{"path": str(p), "prep": None, "stems": webprep.stem_stamp(tmp_path, p)} for p in (mono, stereo)]
    assert all(r["stems"] for r in rows)
    assert webprep.missing_count(rows, form, tmp_path) == 1
    assert webprep.missing_count(rows, {"stems": False, "lyrics": False}, tmp_path) == 0
    assert webprep.unprepared(tmp_path, form) == ["mono.wav (stems)"]
    stems.write_stems(tmp_path, mono, fake_stems())
    assert webprep.missing_count(rows, form, tmp_path) == 0 and webprep.unprepared(tmp_path, form) == []
