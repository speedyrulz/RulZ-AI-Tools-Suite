"""M3 part 2, preparation side: stems, lyrics from the vocal stem and duplicates in the prep job, and their WebUI parts.
The separator and the embedder are fakes (no weights, no network, no GPU)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import conftest  # noqa: F401  (sets up sys.path and hides the GPU)
from rulzmusic import prepare
from rulzmusic.prepare import PrepOptions, load_prep
from rulzmusic.status import StatusWriter
from rulzmusic.webui import prep as webprep
from test_prepare import World, fields, run, song  # noqa: F401  (World is used through the `world` fixture below)
from test_webui_prepare import anyio_backend, env, open_dataset, simulate, wait_until  # noqa: F401

pytestmark = pytest.mark.anyio


class Extras:
    """A fake separator and a fake embedder, with the module-level functions the job calls."""

    def __init__(self, world: World, monkeypatch, dataset_hint=None):
        self.world = world
        self.current: set[str] = set()  # audio names whose stems are current
        self.written: list[str] = []
        self.fail_separate: set[str] = set()
        self.fail_embed: set[str] = set()
        self.embedded: list[str] = []
        self.cache: dict[str, np.ndarray] = {}
        self.vectors: dict[str, np.ndarray] = {}
        self.report = None
        self.load_audio_calls: list[str] = []
        self.separator_fail_load = False
        self.load_fails = False  # Separator.load() (the weights download) raises
        self.source_stats: dict[str, tuple] = {}
        self.refuse: set[str] = set()  # write_stems / save_embedding refuse these songs ("the song changed")
        extras = self

        class Separator:
            def __init__(self, device="cuda", model="m", cache_dir=None):
                if extras.separator_fail_load:
                    raise OSError("no network")
                world.events.append(("load", "separator", device, cache_dir))

            def load(self):
                if extras.load_fails:
                    raise OSError("download failed")
                world.events.append(("weights", "separator"))

            def separate_file(self, path):
                if Path(path).name in extras.fail_separate:
                    raise RuntimeError("separation exploded")
                world.events.append(("separate", Path(path).name))
                return {"vocals": np.zeros((2, 10), np.float32), "instrumental": np.zeros((2, 10), np.float32)}

            def close(self):
                world.events.append(("close", "separator"))

        class Embedder:
            def __init__(self, model_path, device):
                world.events.append(("load", "clap", model_path))

            def embed(self, wave, sr):
                name = extras.load_audio_calls[-1]
                if name in extras.fail_embed:
                    raise RuntimeError("embed exploded")
                world.events.append(("embed", name))
                return extras.vectors.get(name, np.ones(4, np.float32))

            def close(self):
                world.events.append(("close", "clap"))

        def write_stems(dataset, audio, stems, model="m", source_stat=None):
            if Path(audio).name in extras.refuse:
                raise ValueError("the song changed while it was separated")
            extras.source_stats[Path(audio).name] = source_stat
            extras.written.append(Path(audio).name)
            extras.current.add(Path(audio).name)
            return {}

        def save_embedding(dataset, audio, vector, model="clap", source_stat=None):
            if Path(audio).name in extras.refuse:
                raise ValueError("the song changed while it was embedded")
            extras.source_stats["emb:" + Path(audio).name] = source_stat
            extras.cache[Path(audio).name] = vector

        def find_pairs(embeddings, threshold):
            extras.pair_input = dict(embeddings)
            names = sorted(embeddings)
            return [{"a": names[0], "b": names[1], "score": 0.99}] if len(names) > 1 else []

        def save_report(dataset, pairs, threshold, model="clap", songs=None, unchecked=None):
            extras.report = (pairs, threshold)
            extras.report_songs = (sorted(songs or {}), sorted(unchecked or []))
            return {}

        self.stems = SimpleNamespace(
            Separator=Separator, write_stems=write_stems,
            stems_current=lambda dataset, audio: Path(audio).name in extras.current,
            stem_path=lambda dataset, audio, stem: Path(dataset) / ".rulz_stems" / f"{Path(audio).name}.{stem}.flac")
        self.dups = SimpleNamespace(
            CLAP_REPO="laion/larger_clap_music", CLAP_DOWNLOAD_PATTERNS=["*.json", "*.txt", "*.bin"],
            DUPLICATE_THRESHOLD=0.95, ClapEmbedder=Embedder, save_embedding=save_embedding, find_pairs=find_pairs,
            save_report=save_report,
            cached_embedding=lambda dataset, audio: extras.cache.get(Path(audio).name))
        monkeypatch.setattr(prepare, "get_stems", lambda: self.stems)
        monkeypatch.setattr(prepare, "get_duplicates", lambda: self.dups)

        def load_audio(path):
            extras.load_audio_calls.append(Path(path).name)
            return np.zeros(16000, dtype=np.float32), 16000

        monkeypatch.setattr(prepare, "load_audio", load_audio)
        downloads = []
        extras.downloads = downloads

        def download(repo, cache_dir, patterns=None):
            downloads.append((repo, patterns))
            world.events.append(("download", repo))
            return f"/fake/{repo}"

        monkeypatch.setattr(prepare, "download_model", download)


@pytest.fixture
def world(monkeypatch):
    return World(monkeypatch)


@pytest.fixture
def extras(world, monkeypatch):
    return Extras(world, monkeypatch)


# ---- options and the command line -------------------------------------------------------------------------------

def test_options_defaults_and_validation():
    o = PrepOptions()
    assert (o.stems, o.lyrics_from, o.duplicates) == (False, "mix", False)
    assert prepare.LYRICS_FROM_CHOICES == ("mix", "vocals")
    with pytest.raises(ValueError):
        PrepOptions(lyrics_from="drums")


def test_cli_flags_reach_the_options(tmp_path, world, extras, monkeypatch):
    song(tmp_path)
    seen = {}
    monkeypatch.setattr(prepare, "run", lambda dataset, options, status=None: seen.update(o=options) or
                        {"errors": []})
    assert prepare.main([str(tmp_path), "--stems", "--lyrics-from", "vocals", "--duplicates"]) == 0
    assert (seen["o"].stems, seen["o"].lyrics_from, seen["o"].duplicates) == (True, "vocals", True)
    prepare.main([str(tmp_path)])
    assert (seen["o"].stems, seen["o"].lyrics_from, seen["o"].duplicates) == (False, "mix", False)


# ---- stems ------------------------------------------------------------------------------------------------------

def test_stems_run_before_transcription_and_the_separator_is_closed_first(tmp_path, world, extras):
    a = song(tmp_path, "a")
    summary = run(tmp_path, stems=True, hf_cache_dir="/hf")
    assert extras.written == ["a.wav"]
    assert [e[1] for e in world.events if e[0] == "load"][:2] == ["separator", "transcriber:acestep"]
    assert world.events.index(("close", "separator")) < world.events.index(("load", "transcriber:acestep", "bf16"))
    assert ("load", "separator", "cpu", str(Path("/hf") / "demucs")) in world.events
    assert summary["stems"] == {"written": 1, "failed": 0} and summary["duplicates"] == {"pairs": 0}
    assert load_prep(tmp_path, a)["fields"]["lyrics"]["status"] == "written"


def test_current_stems_are_not_made_again_unless_redo(tmp_path, world, extras):
    song(tmp_path, "a")
    extras.current.add("a.wav")
    run(tmp_path, stems=True)
    assert extras.written == [] and ("load", "separator", "cpu", None) not in world.events
    run(tmp_path, stems=True, redo=True)
    assert extras.written == ["a.wav"]


def test_a_failed_song_is_a_note_and_not_a_failed_field(tmp_path, world, extras):
    a, b = song(tmp_path, "a"), song(tmp_path, "b")
    extras.fail_separate.add("a.wav")
    summary = run(tmp_path, stems=True)
    assert summary["stems"] == {"written": 1, "failed": 1}
    record = load_prep(tmp_path, a)
    assert any(n.startswith("stems: ") and "separation exploded" in n for n in record["notes"])
    assert record["fields"]["lyrics"]["status"] == "written"  # the job went on
    assert not any(n.startswith("stems:") for n in load_prep(tmp_path, b)["notes"])
    assert "stems" not in record["fields"]


def test_a_separator_that_cannot_load_is_noted_on_every_song(tmp_path, world, extras):
    a = song(tmp_path, "a")
    extras.separator_fail_load = True
    summary = run(tmp_path, stems=True)
    assert summary["errors"] and "stem separator" in summary["errors"][0]
    assert summary["stems"]["failed"] == 1
    assert any(n.startswith("stems:") for n in load_prep(tmp_path, a)["notes"])
    assert load_prep(tmp_path, a)["fields"]["caption"]["status"] == "written"  # the other stages still ran


def test_a_success_clears_an_old_stems_note(tmp_path, world, extras):
    a = song(tmp_path, "a")
    extras.fail_separate.add("a.wav")
    run(tmp_path, stems=True)
    extras.fail_separate.clear()
    run(tmp_path, stems=True)
    assert not any(n.startswith("stems:") for n in load_prep(tmp_path, a)["notes"])


# ---- lyrics from the vocal stem -----------------------------------------------------------------------------------

def test_vocals_choice_separates_and_reads_the_stem(tmp_path, world, extras):
    a = song(tmp_path, "a")
    run(tmp_path, lyrics_from="vocals")  # no --stems: the songs that need lyrics are separated anyway
    assert extras.written == ["a.wav"]
    assert "a.wav.vocals.flac" in extras.load_audio_calls  # the transcriber read the stem
    assert not any(n.startswith("lyrics_source:") for n in load_prep(tmp_path, a)["notes"])


def test_missing_stem_falls_back_to_the_mix_with_a_note(tmp_path, world, extras):
    a = song(tmp_path, "a")
    extras.fail_separate.add("a.wav")
    run(tmp_path, lyrics_from="vocals")
    assert "a.wav.vocals.flac" not in extras.load_audio_calls
    record = load_prep(tmp_path, a)
    assert "lyrics_source: vocal stem missing: transcribed from the mix" in record["notes"]
    assert record["fields"]["lyrics"]["status"] == "written"


def test_mix_choice_never_touches_stems(tmp_path, world, extras):
    song(tmp_path, "a")
    run(tmp_path)
    assert extras.written == [] and not [e for e in world.events if e[:2] == ("load", "separator")]


def test_caption_always_reads_the_mix(tmp_path, world, extras):
    song(tmp_path, "a")
    extras.current.add("a.wav")
    run(tmp_path, lyrics_from="vocals", lyrics="none")
    assert extras.load_audio_calls.count("a.wav") >= 1 and "a.wav.vocals.flac" not in extras.load_audio_calls


# ---- duplicates -------------------------------------------------------------------------------------------------

def test_duplicates_embed_the_whole_dataset_even_with_only(tmp_path, world, extras):
    song(tmp_path, "a"), song(tmp_path, "b"), song(tmp_path, "c")
    extras.cache["c.wav"] = np.ones(4, np.float32)  # cached already
    summary = run(tmp_path, duplicates=True, only=("a.wav",), lyrics="none", captions="none", analysis=False)
    assert sorted(set(extras.cache)) == ["a.wav", "b.wav", "c.wav"]
    assert [e[1] for e in world.events if e[0] == "embed"] == ["a.wav", "b.wav"]  # c was not embedded again
    assert set(extras.pair_input) == {"a.wav", "b.wav", "c.wav"}
    assert extras.report == ([{"a": "a.wav", "b": "b.wav", "score": 0.99}], 0.95)
    assert summary["duplicates"] == {"pairs": 1}
    assert extras.downloads == [("laion/larger_clap_music", ["*.json", "*.txt", "*.bin"])]


def test_duplicates_with_every_embedding_cached_loads_no_model(tmp_path, world, extras):
    song(tmp_path, "a"), song(tmp_path, "b")
    extras.cache.update({"a.wav": np.ones(4, np.float32), "b.wav": np.ones(4, np.float32)})
    summary = run(tmp_path, duplicates=True, lyrics="none", captions="none", analysis=False)
    assert extras.downloads == [] and summary["duplicates"] == {"pairs": 1}


def test_a_song_that_cannot_be_embedded_is_a_note_and_is_left_out(tmp_path, world, extras):
    a, b = song(tmp_path, "a"), song(tmp_path, "b")
    extras.fail_embed.add("a.wav")
    run(tmp_path, duplicates=True, lyrics="none", captions="none", analysis=False)
    assert any(n.startswith("duplicates:") for n in load_prep(tmp_path, a)["notes"])
    assert set(extras.pair_input) == {"b.wav"}
    assert load_prep(tmp_path, b)["notes"] == []


def test_duplicates_model_that_cannot_load_fails_the_job_without_a_report(tmp_path, world, extras, monkeypatch):
    song(tmp_path, "a"), song(tmp_path, "b")
    monkeypatch.setattr(prepare, "download_model", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    summary = run(tmp_path, duplicates=True, lyrics="none", captions="none", analysis=False)
    assert summary["errors"] and extras.report is None


def test_stop_during_duplicates_writes_no_partial_report(tmp_path, world, extras):
    song(tmp_path, "a"), song(tmp_path, "b")
    status = StatusWriter(tmp_path / "job", "j", 0)
    world.on_transcribe = None
    original = prepare.PrepJob._find_duplicates

    def stop_first(self):
        (tmp_path / "job" / "STOP").write_text("x")
        return original(self)

    prepare.PrepJob._find_duplicates = stop_first
    try:
        run(tmp_path, status, duplicates=True, lyrics="none", captions="none", analysis=False)
    finally:
        prepare.PrepJob._find_duplicates = original
    assert extras.report is None


def test_status_states_for_the_new_stages(tmp_path, world, extras):
    song(tmp_path, "a"), song(tmp_path, "b")
    seen = []

    class Spy(StatusWriter):
        def update(self, force=False, **fields):
            if "state" in fields:
                seen.append((fields["state"], fields.get("steps")))
            super().update(force=force, **fields)

    run(tmp_path, Spy(tmp_path / "job", "j", 0), stems=True, duplicates=True)
    states = [s for s, _ in seen]
    assert states.index("separating") < states.index("transcribing") < states.index("captioning") < states.index("comparing")
    assert ("separating", 2) in seen and ("comparing", 2) in seen


# ---- the WebUI's helpers ------------------------------------------------------------------------------------------

def test_build_args_passes_the_new_flags():
    form = {**webprep.default_form(), "stems": True, "lyrics_vocals": True, "duplicates": True}
    args = webprep.build_args(form)
    assert "--stems" in args and "--duplicates" in args and args[args.index("--lyrics-from") + 1] == "vocals"
    plain = webprep.build_args(webprep.default_form())
    assert not {"--stems", "--duplicates", "--lyrics-from"} & set(plain)
    only_dups = {"lyrics": False, "captions": False, "analysis": False, "duplicates": True}
    assert "--duplicates" in webprep.build_args(only_dups)
    # vocal-stem lyrics mean nothing when lyrics are off
    assert "--lyrics-from" not in webprep.build_args({**form, "lyrics": False})
    with pytest.raises(ValueError):
        webprep.build_args({"lyrics": False, "captions": False, "analysis": False})


def test_forms_default_to_off():
    f = webprep.default_form()
    assert (f["stems"], f["lyrics_vocals"], f["duplicates"]) == (False, False, False)


def test_downloads_note_names_demucs_and_clap():
    note = webprep.downloads_note()
    assert "22 GB each" in note and "HTDemucs" in note and "CLAP" in note


def test_progress_text_and_display_state_know_the_new_states():
    assert webprep.progress_text({"state": "separating", "step": 2, "steps": 5}) == "Separating: 2 of 5 songs"
    assert webprep.progress_text({"state": "comparing", "step": 0, "steps": 0}) == "Comparing"
    from rulzmusic.webui import jobs
    assert jobs.prep_display_state({"state": "separating"}, True) == "separating"
    assert jobs.prep_display_state({"state": "comparing"}, False) == "interrupted"
    assert jobs.prep_display_state({"state": "done"}, False) == "done"


def test_stem_files_need_current_stems(tmp_path, monkeypatch):
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"x")
    stems = SimpleNamespace(stems_current=lambda d, a: True, STEMS_DIR=".rulz_stems",
                            stem_path=lambda d, a, s: Path(d) / ".rulz_stems" / f"{Path(a).name}.{s}.flac")
    monkeypatch.setattr(webprep, "_module", lambda name: stems if name == "stems" else None)
    assert set(webprep.stem_files(tmp_path, audio)) == {"vocals", "instrumental"}
    stems.stems_current = lambda d, a: False
    assert webprep.stem_files(tmp_path, audio) == {}
    monkeypatch.setattr(webprep, "_module", lambda name: None)
    assert webprep.stem_files(tmp_path, audio) == {} and webprep.duplicate_pairs(tmp_path) == (False, [])


# ---- the page ---------------------------------------------------------------------------------------------------

async def test_prepare_card_has_the_three_options_off_by_default(env):
    async with simulate() as user:
        await open_dataset(user, env)
        await user.should_see(webprep.STEMS_LABEL)
        await user.should_see(webprep.LYRICS_VOCALS_LABEL)
        await user.should_see(webprep.DUPLICATES_LABEL)
        await user.should_see("Possible duplicates")
        await user.should_see("Not checked yet")
        for text in (webprep.STEMS_LABEL, webprep.LYRICS_VOCALS_LABEL, webprep.DUPLICATES_LABEL):
            from nicegui import ui
            assert not [e.value for e in user.find(kind=ui.checkbox, content=text).elements][0]


async def test_ticked_options_reach_the_job_arguments(env):
    from nicegui import ui
    async with simulate() as user:
        await open_dataset(user, env)
        for text in (webprep.STEMS_LABEL, webprep.LYRICS_VOCALS_LABEL, webprep.DUPLICATES_LABEL):
            next(iter(user.find(kind=ui.checkbox, content=text).elements)).set_value(True)
        user.find(kind=ui.button, content="Prepare all").click()
        assert await wait_until(lambda: env["commands"])
        options = env["commands"][0]["options"]
        assert "--stems" in options and "--duplicates" in options and "vocals" in options
        env["state"].prep.request_stop()


async def test_duplicate_pairs_are_listed_and_can_be_dismissed(env):
    from rulzmusic.prep import duplicates
    ds = env["ds"]
    duplicates.save_report(ds, [{"a": "one.wav", "b": "two.wav", "score": 0.987}], 0.95)
    async with simulate() as user:
        await open_dataset(user, env)
        await user.should_see("1 possible pair", retries=50)
        await user.should_see("Similarity 0.987")
        await user.should_see("two.wav")
        user.find(marker="dismiss-duplicate").click()
        await user.should_see("No possible duplicates", retries=50)
    assert [(e["a"], e["b"]) for e in duplicates.load_report(ds)["dismissed"]] == [("one.wav", "two.wav")]
    assert webprep.duplicate_pairs(ds) == (True, [])


async def test_an_opened_song_shows_players_for_current_stems(env, monkeypatch):
    from rulzmusic.webui.player import Player
    import soundfile as sf
    ds = env["ds"]
    stems_dir = ds / ".rulz_stems"
    stems_dir.mkdir()
    data = (0.3 * np.sin(np.arange(16000) / 20)).astype("float32")
    for stem in ("vocals", "instrumental"):
        sf.write(str(stems_dir / f"one.wav.{stem}.flac"), data, 8000)
    fake = SimpleNamespace(stems_current=lambda d, a: Path(a).name == "one.wav", STEMS_DIR=".rulz_stems",
                           stem_path=lambda d, a, s: Path(d) / ".rulz_stems" / f"{Path(a).name}.{s}.flac")
    real = webprep._module
    monkeypatch.setattr(webprep, "_module", lambda name: fake if name == "stems" else real(name))
    from test_webui_prepare import open_row
    async with simulate() as user:
        await open_dataset(user, env)
        await open_row(user)
        await user.should_see("Vocals stem", retries=50)
        await user.should_see("Instrumental stem")
        # the mix and the two stems (the players are built one after the other)
        assert await wait_until(lambda: len(list(user.find(kind=Player).elements)) == 3)


# ---- review fixes -----------------------------------------------------------------------------------------------

def test_separator_weights_download_failure_fails_the_job(tmp_path, world, extras):
    a = song(tmp_path, "a")
    extras.load_fails = True
    summary = run(tmp_path, stems=True)
    assert summary["errors"] and "download failed" in summary["errors"][0]
    assert ("close", "separator") in world.events  # the half-built separator is released
    assert any(n.startswith("stems:") for n in load_prep(tmp_path, a)["notes"])
    assert ("weights", "separator") not in world.events


def test_the_songs_stat_from_before_reading_goes_to_write_stems_and_save_embedding(tmp_path, world, extras):
    a = song(tmp_path, "a")
    st = a.stat()
    run(tmp_path, stems=True, duplicates=True, lyrics="none", captions="none", analysis=False)
    assert extras.source_stats["a.wav"] == (st.st_size, st.st_mtime_ns)
    assert extras.source_stats["emb:a.wav"] == (st.st_size, st.st_mtime_ns)


def test_a_refused_write_is_a_note_for_that_song_only(tmp_path, world, extras):
    a, b = song(tmp_path, "a"), song(tmp_path, "b")
    extras.refuse.add("a.wav")
    summary = run(tmp_path, stems=True, duplicates=True)
    assert summary["stems"] == {"written": 1, "failed": 1}
    notes = load_prep(tmp_path, a)["notes"]
    assert any(n.startswith("stems: ValueError") for n in notes)
    assert any(n.startswith("duplicates: ValueError") for n in notes)
    assert load_prep(tmp_path, a)["fields"]["lyrics"]["status"] == "written"
    assert "b.wav" in extras.cache and "a.wav" not in extras.cache


def row_for(path: Path, prep_record=None, stems=None):
    return {"path": str(path), "prep": prep_record, "stems": stems}


def prepared_row(tmp_path, name="a", **kw):
    audio = song(tmp_path, name)
    run(tmp_path, **kw)
    return row_for(audio, load_prep(tmp_path, audio))


def test_missing_count_sees_stems_vocal_lyrics_and_duplicates(tmp_path, world, extras):
    row = prepared_row(tmp_path)  # lyrics, caption, bpm, key all done
    form = webprep.default_form()
    assert webprep.missing_count([row], form, tmp_path) == 0
    assert webprep.missing_count([row], {**form, "stems": True}, tmp_path) == 1
    assert webprep.missing_count([{**row, "stems": (1, 2, 3, 4)}], {**form, "stems": True}, tmp_path) == 0
    # lyrics from vocals: nothing is missing while the lyrics are done, even without stems
    assert webprep.missing_count([row], {**form, "lyrics_vocals": True}, tmp_path) == 0
    fresh = row_for(tmp_path / "a.wav", None)  # nothing prepared: lyrics needed and no stems
    assert webprep.missing_count([fresh], {**form, "lyrics_vocals": True}, tmp_path) == 1


def test_missing_count_for_duplicates_uses_the_cache_and_the_report(tmp_path, world, extras, monkeypatch):
    row = prepared_row(tmp_path)
    form = {**webprep.default_form(), "duplicates": True}
    state = {"cached": False, "report": False}
    dups = SimpleNamespace(cached_embedding=lambda d, a: np.ones(2) if state["cached"] else None,
                           load_report=lambda d: {"updated": "now" if state["report"] else None},
                           report_current=lambda d, rels: state["report"] and rels == ["a.wav"],
                           visible_pairs=lambda r: [])
    monkeypatch.setattr(webprep, "_module", lambda name: dups if name == "duplicates" else None)
    assert webprep.missing_count([row], form, tmp_path) == 1  # no embedding
    state["cached"] = True
    assert webprep.missing_count([row], form, tmp_path) == 1  # embeddings cached but no current report
    state["report"] = True
    assert webprep.missing_count([row], form, tmp_path) == 0
    assert webprep.missing_count([row], {**form, "duplicates": False}, tmp_path) == 0
    assert webprep.missing_count([row], form) == 0  # no dataset folder given: duplicates are not looked at


def test_missing_only_runs_without_redo_for_stems_and_duplicates(tmp_path, world, extras):
    """The job side of "Prepare missing only": only what is missing is done, nothing prepared is redone."""
    song(tmp_path, "a")
    run(tmp_path)
    world.events.clear()
    summary = run(tmp_path, stems=True, duplicates=True)
    assert [e[1] for e in world.events if e[0] == "load"] == ["separator", "clap"]  # no transcriber, no captioner
    assert extras.written == ["a.wav"] and summary["duplicates"] == {"pairs": 0}


def test_the_stem_stamp_changes_when_the_stems_are_written_again(tmp_path, monkeypatch):
    import os
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"x")
    folder = tmp_path / ".rulz_stems"
    folder.mkdir()
    for stem in ("vocals", "instrumental"):
        (folder / f"a.wav.{stem}.flac").write_bytes(b"flac")
    fake = SimpleNamespace(stems_current=lambda d, a: True, STEMS_DIR=".rulz_stems",
                           stem_path=lambda d, a, s: Path(d) / ".rulz_stems" / f"{Path(a).name}.{s}.flac")
    monkeypatch.setattr(webprep, "_module", lambda name: fake if name == "stems" else None)
    first = webprep.stem_stamp(tmp_path, audio)
    assert first and webprep.stem_stamp(tmp_path, audio) == first
    from rulzmusic.webui import dataset
    assert dataset.song_row(audio, tmp_path)["stems"] == first
    later = folder / "a.wav.vocals.flac"
    os.utime(later, ns=(1, later.stat().st_mtime_ns + 5_000_000_000))
    assert webprep.stem_stamp(tmp_path, audio) != first
    fake.stems_current = lambda d, a: False
    assert webprep.stem_stamp(tmp_path, audio) is None
