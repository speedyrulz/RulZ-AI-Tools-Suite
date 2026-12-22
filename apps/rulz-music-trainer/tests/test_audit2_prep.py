"""Dataset preparation, second audit: locks and temp files, songs the job must survive, read-through marks, lyric
timings, lrclib, the health check and the memorization check. CPU only, fake models, no network."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import conftest  # noqa: F401
from rulzmusic import prepare
from rulzmusic.prep import analysis, duplicates, health, lrclib, sections, stems, store, timing
from rulzmusic.prepare import load_prep, mark_reviewed
from rulzmusic.scores import memorization
from rulzmusic.webui import prep as webprep
from rulzmusic.webui.prep import needs_read
from test_prep_stems import tiny_model
from test_prepare import fields, run, song, text, world  # noqa: F401  (`world` is a fixture)

ODD_NAME = "z\udce9.wav"  # what Python makes of a Latin-1 "zé.wav" on Linux: not encodable as UTF-8


def odd_song(folder: Path) -> Path:
    path = folder / ODD_NAME
    try:
        path.write_bytes(b"x" * 10)
    except (OSError, ValueError):
        pytest.skip("this file system refuses names that are not UTF-8")
    return path


def link_or_skip(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("no symlinks here")


# ---- the lock and the temp files
@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_lock_in_a_folder_that_cannot_be_written_is_an_error(tmp_path, monkeypatch, platform):
    (tmp_path / store.STORE_DIR).mkdir()
    real, calls = os.open, []

    def refused(path, *args, **kwargs):
        if not str(path).endswith(store.LOCK_NAME):
            return real(path, *args, **kwargs)
        calls.append(path)
        assert len(calls) < 200, "still trying"
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(store.os, "open", refused)
    monkeypatch.setattr(store.sys, "platform", platform)
    with pytest.raises(PermissionError, match="cannot write in"):
        with store.dataset_lock(tmp_path, timeout=0.2):
            pass


def test_a_long_file_name_is_prepared(tmp_path, world):  # noqa: F811
    audio = song(tmp_path, "\u591c" * 76)  # 232 bytes with .wav; <name>.lyrics.txt still fits in 255
    run(tmp_path)
    assert fields(tmp_path, audio)["lyrics"]["status"] == "written"
    assert text(tmp_path / (audio.stem + ".lyrics.txt")) == "[Verse 1]\nhello world\n"


def test_a_sidecar_that_cannot_be_written_fails_only_that_song(tmp_path, world, monkeypatch):  # noqa: F811
    a, b = song(tmp_path, "a"), song(tmp_path, "b")
    real = prepare.write_value

    def write(audio, field, value, **kwargs):
        if audio.name == "a.wav":
            raise PermissionError(13, "Permission denied")
        return real(audio, field, value, **kwargs)

    monkeypatch.setattr(prepare, "write_value", write)
    summary = run(tmp_path)
    assert {f["status"] for f in fields(tmp_path, a).values()} == {"failed"}
    assert any(n.startswith("lyrics: PermissionError") for n in load_prep(tmp_path, a)["notes"])
    assert {f["status"] for f in fields(tmp_path, b).values()} == {"written"} and summary["fields"]["written"] == 6


def test_a_record_that_cannot_be_saved_is_kept_for_the_next_save(tmp_path, world, monkeypatch):  # noqa: F811
    a, b = song(tmp_path, "a"), song(tmp_path, "b")
    real, failed = prepare.save_prep, []

    def save(dataset, audio, record):
        if audio.name == "a.wav" and not failed:
            failed.append(audio)
            raise TimeoutError("the dataset is busy")
        return real(dataset, audio, record)

    monkeypatch.setattr(prepare, "save_prep", save)
    summary = run(tmp_path)
    assert failed and set(fields(tmp_path, a)) == set(fields(tmp_path, b)) == set(prepare.FIELDS)
    assert summary["errors"] == []


def test_a_record_that_is_never_saved_is_an_error_of_the_job(tmp_path, world, monkeypatch):  # noqa: F811
    song(tmp_path, "a"), song(tmp_path, "b")
    real = prepare.save_prep

    def save(dataset, audio, record):
        if audio.name == "a.wav":
            raise TimeoutError("the dataset is busy")
        return real(dataset, audio, record)

    monkeypatch.setattr(prepare, "save_prep", save)
    summary = run(tmp_path)
    assert len(summary["errors"]) == 1 and "a.wav" in summary["errors"][0]
    assert set(fields(tmp_path, tmp_path / "b.wav")) == set(prepare.FIELDS)


def test_a_dataset_that_cannot_be_written_ends_the_job_before_any_model(tmp_path, world, monkeypatch):  # noqa: F811
    song(tmp_path)

    def refused(path, timeout):
        raise PermissionError("cannot write in .rulz_prep")

    monkeypatch.setattr(store, "_acquire", refused)
    with pytest.raises(PermissionError):
        run(tmp_path)
    assert world.events == []


# ---- songs the job must survive
def test_a_linked_song_is_prepared_like_any_other(tmp_path, world):  # noqa: F811
    data = tmp_path / "data"
    real = song(tmp_path / "elsewhere", "real")
    b = song(data, "b")
    link = data / "link.wav"
    link_or_skip(link, real)
    run(data)
    assert text(data / "link.lyrics.txt") == "[Verse 1]\nhello world\n"  # next to the link, where training looks
    assert load_prep(data, link)["audio"] == "link.wav" and fields(data, b)["lyrics"]["status"] == "written"
    assert sorted(p.name for p in real.parent.iterdir()) == ["real.wav"]
    timing.write_timing(data, link, "a line", [{"line": 0, "start": 1.0}], "whisper")
    assert timing.read_timing(data, link, "a line") == [{"line": 0, "start": 1.0}]
    duplicates.save_embedding(data, link, np.ones((1, 4), dtype=np.float32))
    assert duplicates.cached_embedding(data, link) is not None
    assert duplicates.file_identity(data, "link.wav") and duplicates.file_identity(data, "../elsewhere/real.wav") is None


def test_missing_only_sees_an_outdated_duplicate_report_of_linked_songs(tmp_path, monkeypatch):
    data, library = tmp_path / "data", tmp_path / "library"
    data.mkdir(), library.mkdir()
    (library / "one.wav").write_bytes(b"x" * 10)
    link_or_skip(data / "a.wav", library / "one.wav")
    monkeypatch.setattr(duplicates, "cached_embedding", lambda dataset, audio: np.ones(4))
    form = {"duplicates": True}
    rows = [{"path": str(data / "a.wav")}]
    asked = []
    monkeypatch.setattr(duplicates, "report_current", lambda dataset, rels: asked.append(rels) or len(asked) > 1)
    assert webprep.missing_count(rows, form, data) == 1  # the report has still to be written
    assert webprep.missing_count(rows, form, data) == 0 and asked == [["a.wav"], ["a.wav"]]


def test_the_dataset_may_be_given_through_a_link(tmp_path):
    data = tmp_path / "data"
    audio = song(data / "sub")
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(data, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("no symlinks here")
    expected = prepare.prep_path(data, audio)
    assert prepare.prep_path(alias, alias / "sub" / "a.wav") == expected == prepare.prep_path(alias, audio)
    assert prepare.prep_path(data, alias / "sub" / "a.wav") == expected
    with pytest.raises(ValueError):
        prepare.prep_path(data, data / ".." / "other.wav")


def test_a_song_deleted_during_the_duplicate_check_is_left_out(tmp_path, monkeypatch):
    a, b, c = (song(tmp_path, n) for n in "abc")
    vectors = iter(np.random.default_rng(0).standard_normal((3, 2, 512)))

    class Embedder:
        calls = 0

        def __init__(self, path, device):
            pass

        def embed(self, wave, sr):
            Embedder.calls += 1
            if Embedder.calls == 3:
                a.unlink()
            return next(vectors)

        def close(self):
            pass

    monkeypatch.setattr(duplicates, "ClapEmbedder", Embedder)
    monkeypatch.setattr(prepare, "download_model", lambda repo, cache_dir, patterns=None: "/fake")
    monkeypatch.setattr(prepare, "load_audio", lambda path: (np.zeros(16000, dtype=np.float32), 16000))
    summary = run(tmp_path, lyrics="none", captions="none", analysis=False, duplicates=True)
    assert summary["errors"] == [] and set(duplicates.load_report(tmp_path)["songs"]) == {"b.wav", "c.wav"}


def test_a_name_that_is_not_utf8_does_not_break_the_check_or_the_records(tmp_path, monkeypatch, capsys):
    audio = odd_song(tmp_path)
    monkeypatch.setattr(health, "decode", lambda path: (np.zeros((2, 48000 * 6), dtype=np.float32), 48000))
    assert health.check_folder(tmp_path)["decoded"] == 1
    assert health.check_folder(tmp_path)["decoded"] == 0  # the results were kept
    assert health.main([str(tmp_path)]) == 1 and "silent" in capsys.readouterr().out
    duplicates.save_embedding(tmp_path, audio, np.ones((1, 4), dtype=np.float32))
    assert duplicates.cached_embedding(tmp_path, audio) is not None
    duplicates.save_report(tmp_path, [], 0.9, songs={ODD_NAME: [1, 2]})
    assert duplicates.load_report(tmp_path)["songs"] == {ODD_NAME: [1, 2]}


def test_a_name_that_is_not_utf8_is_prepared(tmp_path, world):  # noqa: F811
    audio, b = odd_song(tmp_path), song(tmp_path, "b")
    run(tmp_path)
    assert load_prep(tmp_path, audio)["audio"] == ODD_NAME and fields(tmp_path, b)["lyrics"]["status"] == "written"


# ---- the read-through mark
@pytest.mark.parametrize("change", ["redo", "audio"])
def test_unread_text_stays_marked_when_it_is_made_again(tmp_path, world, change):  # noqa: F811
    audio = song(tmp_path)

    def again():
        if change == "audio":
            song(tmp_path, size=audio.stat().st_size + 1)
        run(tmp_path, redo=change == "redo")
        return needs_read(load_prep(tmp_path, audio))

    run(tmp_path)
    assert set(again()) == {"caption", "lyrics"}
    mark_reviewed(tmp_path, audio, "lyrics")
    assert again() == ["caption"]
    (tmp_path / "a.caption.txt").write_text("my own words", encoding="utf-8")
    assert again() == [] and fields(tmp_path, audio)["caption"]["status"] == "suggested"
    assert text(tmp_path / "a.caption.txt") == "my own words"


def test_text_read_while_the_job_runs_is_not_marked_again(tmp_path, world):  # noqa: F811
    audio = song(tmp_path)
    run(tmp_path)
    world.on_transcribe = lambda i: [mark_reviewed(tmp_path, audio, f) for f in ("lyrics", "caption")]
    run(tmp_path, redo=True)
    assert needs_read(load_prep(tmp_path, audio)) == []


def new_audio(folder: Path, audio: Path) -> None:
    song(folder, size=audio.stat().st_size + 1)


def test_unread_text_stays_marked_when_changed_audio_is_prepared_in_two_runs(tmp_path, world):  # noqa: F811
    audio = song(tmp_path)
    run(tmp_path)
    for _ in range(2):  # the audio changes again before the text is made
        new_audio(tmp_path, audio)
        run(tmp_path, lyrics="none", captions="none")
    assert set(fields(tmp_path, audio)) == {"bpm", "keyscale", "duration"}
    run(tmp_path)
    assert set(needs_read(load_prep(tmp_path, audio))) == {"caption", "lyrics"}
    assert "previous" not in load_prep(tmp_path, audio)


def test_text_read_between_two_runs_is_not_marked_again(tmp_path, world):  # noqa: F811
    audio = song(tmp_path)
    run(tmp_path)
    new_audio(tmp_path, audio)
    run(tmp_path, lyrics="none", captions="none")
    mark_reviewed(tmp_path, audio, "lyrics")
    run(tmp_path)
    assert needs_read(load_prep(tmp_path, audio)) == ["caption"]


@pytest.mark.parametrize("changed", [False, True])
def test_unread_text_stays_marked_after_a_failed_run(tmp_path, world, changed):  # noqa: F811
    audio = song(tmp_path)
    run(tmp_path)
    if changed:
        new_audio(tmp_path, audio)
    world.fail_load = {"transcriber", "captioner"}
    run(tmp_path, redo=True)
    assert fields(tmp_path, audio)["lyrics"]["status"] == "failed"
    world.fail_load = set()
    run(tmp_path)
    assert set(needs_read(load_prep(tmp_path, audio))) == {"caption", "lyrics"}


# ---- lyric timings
VERSES = """[Verse 1]
walking down the empty road
looking for a sign of you
[Chorus]
hold on hold on to me
we are what we want to be
[Verse 2]
frost upon my window glass
letters that you never read"""


def timed(*pairs):
    return [{"line": line, "start": float(start)} for line, start in pairs]


def test_no_window_calls_a_verse_that_was_not_heard_instrumental():
    lines = timed((4, 40), (5, 44), (7, 70), (8, 74))
    segs = timing.segments(VERSES, lines, 150.0, 30.0)
    assert [s for s, _ in segs] == [39.75, 69.75] and all("[Instrumental]" not in t for _, t in segs)
    # a real intro is still instrumental: the first sung line is timed
    assert timing.segments(VERSES, timed((1, 35), (2, 38)) + lines, 150.0, 30.0)[0] == (0.0, timing.INSTRUMENTAL)
    # the only window that fits starts before the first line that was heard
    assert timing.segments(VERSES, timed((7, 70), (8, 74)), 80.0, 30.0) == []


@pytest.mark.parametrize("start", [1.0, 1.1, 1.2, 1.25, 1.3, 2.0])
def test_the_first_section_keeps_its_window_when_the_song_starts_with_it(start):
    segs = timing.segments(VERSES, timed((2, start), (4, 60), (5, 64)), 150.0, 30.0)  # line 1 was not heard
    assert len(segs) == 2 and segs[0][0] <= start and "looking for a sign" in segs[0][1]
    assert segs[1][0] == 59.75


def test_timings_are_dropped_when_the_song_changes(tmp_path):
    audio = song(tmp_path)
    before = audio.stat()
    path = timing.write_timing(tmp_path, audio, VERSES, timed((1, 5)), "whisper")
    assert not timing.needs_timing(tmp_path, audio, VERSES)
    os.utime(audio, ns=(before.st_atime_ns, before.st_mtime_ns + 1_500_000_000))  # a copy keeps the time roughly
    assert not timing.needs_timing(tmp_path, audio, VERSES)
    os.utime(audio, ns=(before.st_atime_ns, before.st_mtime_ns + 5_000_000_000))
    assert timing.needs_timing(tmp_path, audio, VERSES)
    song(tmp_path, size=99)
    os.utime(audio, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert timing.read_timing(tmp_path, audio, VERSES) is None
    data = json.loads(path.read_text(encoding="utf-8"))  # a file of an older version does not know the song
    del data["size"], data["mtime_ns"]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert timing.read_timing(tmp_path, audio, VERSES) == timed((1, 5))


def test_a_song_replaced_while_it_is_timed_is_timed_again(tmp_path, monkeypatch):
    audio = song(tmp_path)
    (tmp_path / "a.lyrics.txt").write_text("walking down the empty road", encoding="utf-8")

    class Whisper:
        def __init__(self, path, device):
            pass

        def chunks(self, wave, sr):
            song(tmp_path, size=99)
            return [(5.0, 9.0, "walking down the empty road")]

        def close(self):
            pass

    monkeypatch.setattr(prepare, "_WhisperAdapter", Whisper)
    monkeypatch.setattr(prepare, "download_model", lambda repo, cache_dir, patterns=None: "/fake")
    monkeypatch.setattr(prepare, "load_audio", lambda path: (np.zeros(16000, dtype=np.float32), 16000))
    run(tmp_path, lyrics="none", captions="none", analysis=False, timing=True)
    assert timing.needs_timing(tmp_path, audio, "walking down the empty road")


# ---- lrclib and sections
@pytest.mark.parametrize("lyrics, other", [
    ("\u041f\u0443\u0441\u0442\u044c \u0432\u0441\u0435\u0433\u0434\u0430 \u0431\u0443\u0434\u0435\u0442 \u0441\u043e\u043b\u043d\u0446\u0435",
     "\u0422\u0438\u0445\u043e \u0432 \u043b\u0435\u0441\u0443"),
    ("\u03ba\u03b1\u03bb\u03b7\u03bc\u03ad\u03c1\u03b1 \u03ae\u03bb\u03b9\u03b5", "\u03b8\u03ac\u03bb\u03b1\u03c3\u03c3\u03b1"),
    ("\u064a\u0627 \u062d\u0628\u064a\u0628\u064a \u062a\u0639\u0627\u0644", "\u0644\u064a\u0644\u0629 \u0637\u0648\u064a\u0644\u0629"),
    ("\u0e09\u0e31\u0e19\u0e23\u0e31\u0e01\u0e40\u0e18\u0e2d", "\u0e23\u0e31\u0e19\u0e09\u0e2d\u0e40\u0e01\u0e18"),
    ("\u0924\u0941\u092e \u0939\u0940 \u0939\u094b \u092e\u0947\u0930\u0940", "\u0930\u093e\u0924 \u0915\u093e\u0932\u0940")],
    ids=["russian", "greek", "arabic", "thai", "hindi"])
def test_match_score_reads_every_script(lyrics, other):
    assert lrclib.match_score("[Verse]\n" + lyrics, lyrics) == 1.0
    assert lrclib.match_score(other, lyrics) < 0.2


def test_a_failed_lrclib_lookup_is_noted_as_failed(tmp_path, world, monkeypatch):  # noqa: F811
    audio = song(tmp_path, "Some Band - Some Song")
    (tmp_path / prepare.DATASET_FILE).write_text('{"lrclib": true}', encoding="utf-8")

    def offline(*args):
        raise ConnectionError("network down")

    monkeypatch.setattr(lrclib, "_get", offline)
    monkeypatch.setattr(prepare, "get_lrclib", lambda: lrclib)
    run(tmp_path, captions="none", analysis=False)
    notes = [n for n in load_prep(tmp_path, audio)["notes"] if n.startswith("lrclib:")]
    assert notes == ["lrclib: lookup failed (ConnectionError: network down)"]


def test_the_artist_of_the_file_name_is_used_when_the_tags_have_only_a_title(tmp_path):
    mutagen = pytest.importorskip("mutagen")
    path = tmp_path / "My Band - Some Take.flac"
    sf.write(str(path), np.zeros((8000, 1), dtype=np.float32), 8000)
    tags = mutagen.File(str(path), easy=True)
    tags["title"] = "My Song"
    tags.save()
    meta = lrclib.file_metadata(path)
    assert (meta["artist"], meta["title"]) == ("My Band", "My Song")


def test_lyrics_with_their_own_tags_get_no_second_tag():
    text = "[Verse 1]\nline one\n\n[Chorus]\n\nsing it loud\n\nlast words"
    assert sections.plain_to_sections(text) == ("[Verse 1]\nline one\n\n[Chorus]\nsing it loud\n\n"
                                                "[Verse]\nlast words\n")


@pytest.mark.parametrize("tag", ["[Pre-Chorus]", "[Verse 2: Some Singer]", "[HOOK]", "[Bridge x2]"])
def test_a_sung_tag_on_its_own_names_the_next_stanza(tag):
    assert sections.plain_to_sections(f"{tag}\n\nline one\nline two") == f"{tag}\nline one\nline two\n"


@pytest.mark.parametrize("before", ["[Guitar Solo]", "[Instrumental Bridge]", "[Break]", "[x2]",
                                    "[Verse 1]\nhold on to me\nnever let go\n[x2]",
                                    "[Verse 1]\nhold on to me\nnever let go\n[Chorus]"])
def test_a_verse_after_a_tag_that_is_not_its_own_gets_one(before):
    verse = "frost upon my window\nletters never read"
    assert sections.plain_to_sections(f"{before}\n\n{verse}") == f"{before}\n\n[Verse]\n{verse}\n"


def test_collapse_loops_counts_whole_words_only():
    for line in ("goodbye, bye, bye", "all through tonight, night, night", "goodbye bye bye my love"):
        assert sections.collapse_loops(line) == line
    assert sections.collapse_loops("oh my heart, my heart, my heart") == "oh my heart"
    assert sections.collapse_loops("(hey hey hey hey you)") == "(hey you)"


# ---- health check and stems
def test_a_song_that_could_not_be_opened_is_read_again_next_time(tmp_path, monkeypatch):
    sf.write(str(tmp_path / "a.wav"), np.full((48000 * 6, 2), 0.5, dtype=np.float32), 48000)
    real = health.decode

    def locked(path):
        raise PermissionError(13, "used by another program")

    monkeypatch.setattr(health, "decode", locked)
    assert "PermissionError" in health.check_folder(tmp_path)["songs"]["a.wav"]["issues"][0]["text"]
    assert health.last_report_counts(tmp_path) is None
    monkeypatch.setattr(health, "decode", real)
    report = health.check_folder(tmp_path)
    assert report["decoded"] == 1 and "unreadable" not in {i["code"] for i in report["songs"]["a.wav"]["issues"]}
    assert health.last_report_counts(tmp_path) is not None


def test_eight_bit_songs_are_centred(tmp_path):
    t = np.arange(48000 * 6) / 48000
    quiet = 0.03 * np.sin(2 * np.pi * 220 * t)
    for name, wave in (("silent", quiet * 0), ("quiet", quiet)):
        sf.write(str(tmp_path / f"{name}.wav"), np.stack([wave, wave], 1), 48000, subtype="PCM_U8")
    songs = health.check_folder(tmp_path)["songs"]
    assert ("silence", "error") in {(i["code"], i["severity"]) for i in songs["silent.wav"]["issues"]}
    assert "quiet" in {i["code"] for i in songs["quiet.wav"]["issues"]}


def test_a_song_with_one_channel_inverted_is_not_silent():
    left = 0.3 * np.sin(2 * np.pi * 220 * np.arange(48000 * 6) / 48000).astype(np.float32)
    issues, _ = health.check_wave(np.stack([left, -left]), 48000)
    assert "silence" not in {i["code"] for i in issues}
    out = stems.Separator.from_models([tiny_model()], [[1., 1., 1., 1.]]).separate(np.stack([left, -left])[:, :30000], 44100)
    assert np.isfinite(out["vocals"]).all() and out["instrumental"].any()


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_song_with_samples_that_are_not_numbers_is_a_problem(bad):
    wave = np.full((2, 48000 * 6), 0.3, dtype=np.float32)
    wave[0, 1000] = bad
    issues, facts = health.check_wave(wave, 48000)
    assert [(i["severity"], "NaN" in i["text"]) for i in issues] == [("error", True)]
    json.dumps(facts, allow_nan=False)


# ---- memorization and key detection
def test_copied_lyrics_without_spaces_are_found():
    lyrics = "\u4eca\u665a\u7684\u6708\u4eae\u5f88\u5706\n\u6211\u60f3\u548c\u4f60\u4e00\u8d77\u8df3\u821e\n\u76f4\u5230\u592a\u9633\u5347\u8d77\u6765\u4e86"
    heard = lyrics.replace("\n", "", 1)  # Whisper breaks the lines elsewhere
    assert memorization.lyric_overlap(heard, lyrics) == 1.0
    assert memorization.lyric_overlap(heard, lyrics, exclude=lyrics) == 0.0
    # six characters in common are a phrase, not a copy
    assert memorization.lyric_overlap(lyrics, "\u6211\u60f3\u548c\u4f60\u4e00\u8d77\u53bb\u6d77\u8fb9\u770b\u4e00\u770b\u98ce\u666f") == 0.0


def test_key_and_chroma_of_an_8_khz_song():
    pytest.importorskip("librosa")
    t = np.arange(8000 * 5) / 8000
    wave = sum(np.sin(2 * np.pi * f * t) for f in (220, 261.63, 329.63)).astype(np.float32)
    assert analysis.keyscale(wave, 8000) == "A minor"
    assert 18 <= memorization.chroma(wave, 8000).shape[1] <= 22


@pytest.mark.parametrize("tag", ["[Repeat Chorus]", "[Chorus - Repeat x2]"])
def test_a_verse_after_a_repeat_tag_is_a_verse(tag):
    from rulzmusic.prep.sections import plain_to_sections

    assert plain_to_sections(f"[Verse 1]\na b c\n\n{tag}\n\nfrost upon my window\nletters never read").endswith(
        f"{tag}\n\n[Verse]\nfrost upon my window\nletters never read\n")
