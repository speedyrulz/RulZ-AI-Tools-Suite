"""The prep job with fake models: never-overwrite, the `.rulz_prep` store, accept / dismiss, re-runs, lrclib opt-in, STOP,
status states and model sequencing. No weights, no network, no GPU."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import conftest  # noqa: F401  (sets up sys.path and hides the GPU)
from rulzmusic import prepare
from rulzmusic.prepare import PrepOptions, apply_value, load_prep, mark_reviewed, resolve_field
from rulzmusic.status import StatusWriter


def song(folder: Path, name: str = "a", size: int = 10) -> Path:
    audio = folder / f"{name}.wav"
    audio.parent.mkdir(parents=True, exist_ok=True)
    audio.write_bytes(b"x" * size)
    return audio


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


class World:
    """Fakes for everything outside the app: models, detectors, lrclib, downloads. `events` records the order."""

    def __init__(self, monkeypatch):
        self.events: list = []
        self.transcripts: list[dict] = []  # popped one per transcribed song; the last one repeats
        self.captions: list[str] = []
        self.lrclib_hit: dict | None = None
        self.lrclib_score = 1.0
        self.lrclib_calls: list = []
        self.meta_calls: list = []
        self.bpm_value: float | None = 82.4
        self.on_transcribe = None  # called with the call index
        self.on_caption = None
        self.fail_transcribe: set[int] = set()
        self.fail_load: set[str] = set()
        self.gpu_bytes: int | None = None
        world = self

        class Transcriber:
            def __init__(self, kind, path, device, precision):
                world.events.append(("load", f"transcriber:{kind}", precision))
                self.calls = 0

            def transcribe(self, wave, sr):
                index = self.calls
                self.calls += 1
                world.events.append(("transcribe", index))
                if world.on_transcribe:
                    world.on_transcribe(index)
                if index in world.fail_transcribe:
                    raise RuntimeError("model exploded")
                items = world.transcripts
                return dict(items[min(index, len(items) - 1)])

            def close(self):
                world.events.append(("close", "transcriber"))

        class Captioner:
            def __init__(self, path, device, precision):
                world.events.append(("load", "captioner", precision))
                self.calls = 0

            def caption(self, wave, sr):
                index = self.calls
                self.calls += 1
                world.events.append(("caption", index))
                if world.on_caption:
                    world.on_caption(index)
                items = world.captions
                return items[min(index, len(items) - 1)]

            def close(self):
                world.events.append(("close", "captioner"))

        def load_transcriber(kind, path, device, precision):
            if "transcriber" in world.fail_load:
                raise OSError("no network")
            return Transcriber(kind, path, device, precision)

        def load_captioner(path, device, precision):
            if "captioner" in world.fail_load:
                raise OSError("no network")
            return Captioner(path, device, precision)

        def download(repo, cache_dir):
            world.events.append(("download", repo))
            return f"/fake/{repo}"

        analysis = SimpleNamespace(bpm=lambda wave, sr: world.bpm_value, keyscale=lambda wave, sr: "A minor",
                                   duration=lambda path: 100.0)

        def file_metadata(path):
            world.meta_calls.append(Path(path).name)
            return {"artist": "Some Band", "title": "Some Song", "duration": 100.0}

        def fetch(artist, title, duration, timeout=15.0, tolerance=3.0):
            world.lrclib_calls.append((artist, title, duration))
            return world.lrclib_hit

        lrclib = SimpleNamespace(file_metadata=file_metadata, fetch=fetch,
                                 match_score=lambda lyrics, transcript: world.lrclib_score)
        sections = SimpleNamespace(plain_to_sections=lambda t: "[Verse]\n" + t.strip() + "\n")
        monkeypatch.setattr(prepare, "load_transcriber", load_transcriber)
        monkeypatch.setattr(prepare, "load_captioner", load_captioner)
        monkeypatch.setattr(prepare, "download_model", download)
        monkeypatch.setattr(prepare, "get_analysis", lambda: analysis)
        monkeypatch.setattr(prepare, "get_lrclib", lambda: lrclib)
        monkeypatch.setattr(prepare, "get_sections", lambda: sections)
        monkeypatch.setattr(prepare, "load_audio", lambda path: (np.zeros(16000, dtype=np.float32), 16000))
        monkeypatch.setattr(prepare, "gpu_memory_bytes", lambda device: world.gpu_bytes)
        self.transcripts = [{"language": "en", "lyrics": "[Verse 1]\nhello world"}]
        self.captions = ["A warm ballad."]

    def loads(self) -> list:
        return [e[1] for e in self.events if e[0] == "load"]


@pytest.fixture
def world(monkeypatch):
    return World(monkeypatch)


def run(dataset: Path, status=None, **kwargs):
    kwargs.setdefault("device", "cpu")
    return prepare.run(dataset, PrepOptions(**kwargs), status)


def fields(dataset: Path, audio: Path) -> dict:
    return load_prep(dataset, audio)["fields"]


# ---- the sidecars and the never-overwrite rule
def test_no_sidecar_everything_is_written(tmp_path, world):
    audio = song(tmp_path)
    summary = run(tmp_path)
    assert text(tmp_path / "a.lyrics.txt") == "[Verse 1]\nhello world\n"
    assert text(tmp_path / "a.caption.txt") == "A warm ballad.\n"
    meta = json.loads(text(tmp_path / "a.json"))
    assert meta == {"duration": 100.0, "bpm": 82, "keyscale": "A minor", "language": "en"}
    f = fields(tmp_path, audio)
    assert {k: v["status"] for k, v in f.items()} == {k: "written" for k in prepare.FIELDS}
    assert summary["fields"]["written"] == 6 and summary["songs"] == 1
    # flags: only what a model produced is to be read through; the source is named
    assert f["lyrics"]["flag"] and f["caption"]["flag"] and not f["bpm"]["flag"] and not f["keyscale"]["flag"]
    assert f["lyrics"]["source"] == "acestep" and f["caption"]["source"] == "acestep-captioner"
    # the trainer reads what was written
    from rulzmusic.train import read_sidecars

    item = read_sidecars(audio)
    assert item["caption"] == "A warm ballad." and item["bpm"] == 82 and item["keyscale"] == "A minor"
    assert item["lyrics"] == "[Verse 1]\nhello world"
    raw = (tmp_path / "a.caption.txt").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw


def test_own_caption_is_suggested_not_overwritten(tmp_path, world):
    audio = song(tmp_path)
    (tmp_path / "a.caption.txt").write_text("my own words", encoding="utf-8")
    run(tmp_path)
    assert text(tmp_path / "a.caption.txt") == "my own words"
    entry = fields(tmp_path, audio)["caption"]
    assert entry["status"] == "suggested" and entry["value"] == "A warm ballad." and entry["flag"]


def test_equal_value_is_kept(tmp_path, world):
    audio = song(tmp_path)
    (tmp_path / "a.caption.txt").write_bytes(b"A warm ballad.\r\n")  # same text, other line ending
    (tmp_path / "a.json").write_text(json.dumps({"bpm": 82, "keyscale": "a MINOR"}), encoding="utf-8")
    run(tmp_path)
    f = fields(tmp_path, audio)
    assert f["caption"]["status"] == f["bpm"]["status"] == f["keyscale"]["status"] == "kept"
    assert not f["caption"]["flag"]  # nothing to read through: it is the user's own text
    assert (tmp_path / "a.caption.txt").read_bytes() == b"A warm ballad.\r\n"  # untouched


def test_json_key_present_is_suggested_and_other_keys_survive(tmp_path, world):
    audio = song(tmp_path)
    original = {"bpm": 120, "custom_tag": "keep me", "caption": "from json"}
    (tmp_path / "a.json").write_text(json.dumps(original), encoding="utf-8")
    run(tmp_path)
    meta = json.loads(text(tmp_path / "a.json"))
    assert meta["bpm"] == 120 and meta["custom_tag"] == "keep me" and meta["caption"] == "from json"
    assert meta["keyscale"] == "A minor" and meta["language"] == "en"  # missing keys are merged in
    f = fields(tmp_path, audio)
    assert f["bpm"]["status"] == "suggested" and f["bpm"]["value"] == 82
    assert f["caption"]["status"] == "suggested" and not (tmp_path / "a.caption.txt").exists()


def test_json_that_is_not_an_object_is_left_alone(tmp_path, world):
    audio = song(tmp_path)
    (tmp_path / "a.json").write_text("[1, 2, 3]", encoding="utf-8")
    run(tmp_path)
    assert text(tmp_path / "a.json") == "[1, 2, 3]"
    f = fields(tmp_path, audio)
    for name in prepare.FIELDS:  # a lyrics or caption key could hide in the file, so those are suggestions too
        assert f[name]["status"] == "suggested"
    assert not (tmp_path / "a.lyrics.txt").exists()
    with pytest.raises(ValueError, match="not a JSON object"):
        resolve_field(tmp_path, audio, "bpm", "accept")
    assert text(tmp_path / "a.json") == "[1, 2, 3]" and fields(tmp_path, audio)["bpm"]["status"] == "suggested"


def test_invalid_json_is_never_rewritten(tmp_path, world):
    song(tmp_path)
    (tmp_path / "a.json").write_text("{not json", encoding="utf-8")
    run(tmp_path)
    assert text(tmp_path / "a.json") == "{not json"


def test_legacy_lyrics_file_counts_as_the_users(tmp_path, world):
    audio = song(tmp_path)
    (tmp_path / "a.lyrics").write_text("simpletuner lyrics", encoding="utf-8")
    run(tmp_path)
    assert not (tmp_path / "a.lyrics.txt").exists() and text(tmp_path / "a.lyrics") == "simpletuner lyrics"
    assert fields(tmp_path, audio)["lyrics"]["status"] == "suggested"


def test_empty_user_file_is_still_theirs(tmp_path, world):
    audio = song(tmp_path)
    (tmp_path / "a.lyrics.txt").write_text("", encoding="utf-8")  # an empty lyrics file is a choice (instrumental)
    run(tmp_path)
    assert text(tmp_path / "a.lyrics.txt") == "" and fields(tmp_path, audio)["lyrics"]["status"] == "suggested"


def test_apply_value_statuses_directly(tmp_path):
    audio = song(tmp_path)
    record = {"fields": {}}
    assert apply_value(tmp_path, audio, record, "caption", "x", "t", True) == "written"
    assert apply_value(tmp_path, audio, record, "caption", "x", "t", True) == "kept"
    assert apply_value(tmp_path, audio, record, "caption", "y", "t", True) == "suggested"
    assert text(tmp_path / "a.caption.txt") == "x\n"


# ---- accept / dismiss / mark_reviewed
def test_accept_writes_over_the_users_value(tmp_path, world):
    audio = song(tmp_path)
    (tmp_path / "a.caption.txt").write_text("mine", encoding="utf-8")
    (tmp_path / "a.json").write_text(json.dumps({"bpm": 120, "other": 1}), encoding="utf-8")
    run(tmp_path)
    entry = resolve_field(tmp_path, audio, "caption", "accept")
    assert entry["status"] == "accepted" and entry["reviewed"] and not entry["flag"]
    assert text(tmp_path / "a.caption.txt") == "A warm ballad.\n"
    resolve_field(tmp_path, audio, "bpm", "accept")
    assert json.loads(text(tmp_path / "a.json")) == {"bpm": 82, "other": 1, "duration": 100.0, "keyscale": "A minor",
                                                     "language": "en"}
    assert fields(tmp_path, audio)["bpm"]["status"] == "accepted"
    with pytest.raises(ValueError):  # nothing left to accept
        resolve_field(tmp_path, audio, "caption", "accept")


def test_dismiss_keeps_the_users_value(tmp_path, world):
    audio = song(tmp_path)
    (tmp_path / "a.caption.txt").write_text("mine", encoding="utf-8")
    run(tmp_path)
    assert resolve_field(tmp_path, audio, "caption", "dismiss")["status"] == "dismissed"
    assert text(tmp_path / "a.caption.txt") == "mine"
    with pytest.raises(ValueError):
        resolve_field(tmp_path, audio, "caption", "bogus")
    with pytest.raises(ValueError):
        resolve_field(tmp_path, audio, "lyrics", "dismiss")  # was written: nothing to dismiss
    with pytest.raises(ValueError):
        resolve_field(tmp_path, audio, "nothing", "accept")


def test_a_dismissed_suggestion_can_still_be_accepted_later(tmp_path, world):
    audio = song(tmp_path)
    (tmp_path / "a.caption.txt").write_text("mine", encoding="utf-8")
    run(tmp_path)
    resolve_field(tmp_path, audio, "caption", "dismiss")
    assert resolve_field(tmp_path, audio, "caption", "accept")["status"] == "accepted"


def test_mark_reviewed_clears_the_flag(tmp_path, world):
    audio = song(tmp_path)
    run(tmp_path)
    assert fields(tmp_path, audio)["lyrics"]["flag"]
    entry = mark_reviewed(tmp_path, audio, "lyrics")
    assert entry["reviewed"] and not entry["flag"]
    stored = fields(tmp_path, audio)["lyrics"]
    assert stored["reviewed"] and not stored["flag"] and stored["status"] == "written"
    assert mark_reviewed(tmp_path, audio, "nope") is None
    assert mark_reviewed(tmp_path, song(tmp_path, "other"), "lyrics") is None


def test_load_prep_missing_or_damaged_is_none(tmp_path, world):
    audio = song(tmp_path)
    assert load_prep(tmp_path, audio) is None
    run(tmp_path)
    path = prepare.prep_path(tmp_path, audio)
    assert path.parent.name == ".rulz_prep" and path.suffix == ".json"
    path.write_text("{broken", encoding="utf-8")
    assert load_prep(tmp_path, audio) is None
    path.write_text(json.dumps({"version": 2, "fields": {}}), encoding="utf-8")
    assert load_prep(tmp_path, audio) is None


def test_record_schema(tmp_path, world):
    audio = song(tmp_path, "sub/s")
    run(tmp_path)
    record = load_prep(tmp_path, audio)
    assert record["version"] == 1 and record["audio"] == "sub/s.wav"
    assert record["audio_size"] == 10 and isinstance(record["audio_mtime_ns"], int) and record["prepared"] > 0
    assert set(record["fields"]["bpm"]) == {"value", "source", "flag", "status"}
    assert isinstance(record["notes"], list)
    assert not list(tmp_path.glob("**/*.tmp"))  # atomic writes leave nothing behind


# ---- re-runs
def test_rerun_skips_unchanged_songs_and_redoes_changed_ones(tmp_path, world):
    a, b = song(tmp_path, "a"), song(tmp_path, "b")
    run(tmp_path)
    first = len([e for e in world.events if e[0] in ("transcribe", "caption")])
    world.events.clear()
    run(tmp_path)
    assert world.events == []  # nothing needed: no model was even downloaded or loaded
    song(tmp_path, "b", size=99)  # the audio of b changed
    world.transcripts = [{"language": "fr", "lyrics": "[Verse]\nsalut"}]
    run(tmp_path)
    assert [e for e in world.events if e[0] in ("transcribe", "caption")] == [("transcribe", 0), ("caption", 0)]
    assert load_prep(tmp_path, b)["audio_size"] == 99
    # b's old lyrics sit in the sidecar, so the new transcript is a suggestion, never an overwrite
    assert text(tmp_path / "b.lyrics.txt") == "[Verse 1]\nhello world\n"
    assert fields(tmp_path, b)["lyrics"]["status"] == "suggested"
    assert fields(tmp_path, a)["lyrics"]["status"] == "written" and first == 4


def test_a_later_run_fills_only_the_missing_fields(tmp_path, world):
    audio = song(tmp_path)
    run(tmp_path, captions="none")
    assert "caption" not in fields(tmp_path, audio) and not (tmp_path / "a.caption.txt").exists()
    world.events.clear()
    run(tmp_path)  # captions on now: only the captioner runs
    assert world.loads() == ["captioner"]
    assert fields(tmp_path, audio)["caption"]["status"] == "written"


def test_redo_regenerates_but_never_overwrites_its_own_earlier_output(tmp_path, world):
    audio = song(tmp_path)
    run(tmp_path)
    world.captions = ["A different caption."]
    run(tmp_path, redo=True)
    entry = fields(tmp_path, audio)["caption"]
    assert entry["status"] == "suggested" and entry["value"] == "A different caption."
    assert text(tmp_path / "a.caption.txt") == "A warm ballad.\n"
    world.captions = ["A warm ballad."]
    run(tmp_path, redo=True)
    assert fields(tmp_path, audio)["caption"]["status"] == "kept"


def test_dismissed_field_is_not_suggested_again_for_unchanged_audio(tmp_path, world):
    audio = song(tmp_path)
    (tmp_path / "a.caption.txt").write_text("mine", encoding="utf-8")
    run(tmp_path)
    resolve_field(tmp_path, audio, "caption", "dismiss")
    world.events.clear()
    world.captions = ["Something new."]
    run(tmp_path, redo=True)
    assert "captioner" not in world.loads()  # not even generated: the field is dismissed
    entry = fields(tmp_path, audio)["caption"]
    assert entry["status"] == "dismissed" and entry["value"] == "A warm ballad."
    # but a changed audio file starts over
    song(tmp_path, "a", size=77)
    run(tmp_path)
    assert fields(tmp_path, audio)["caption"]["status"] == "suggested"


def test_failed_field_is_retried(tmp_path, world):
    audio = song(tmp_path)
    world.fail_transcribe = {0}
    run(tmp_path)
    f = fields(tmp_path, audio)
    assert f["lyrics"]["status"] == f["language"]["status"] == "failed"
    assert any("RuntimeError: model exploded" in n for n in load_prep(tmp_path, audio)["notes"])
    assert not (tmp_path / "a.lyrics.txt").exists()
    world.fail_transcribe = set()
    world.events.clear()
    run(tmp_path)
    assert world.loads() == ["transcriber:acestep"]  # only what failed runs again
    assert fields(tmp_path, audio)["lyrics"]["status"] == "written"
    assert not any("exploded" in n for n in load_prep(tmp_path, audio)["notes"])


def test_one_failed_song_does_not_stop_the_job(tmp_path, world):
    a, b = song(tmp_path, "a"), song(tmp_path, "b")
    world.fail_transcribe = {0}
    summary = run(tmp_path)
    assert fields(tmp_path, a)["lyrics"]["status"] == "failed"
    assert fields(tmp_path, b)["lyrics"]["status"] == "written" and fields(tmp_path, b)["caption"]["status"] == "written"
    assert summary["fields"]["failed"] == 2 and summary["errors"] == []


def test_undetected_bpm_is_noted_not_failed(tmp_path, world):
    audio = song(tmp_path)
    world.bpm_value = None
    run(tmp_path)
    entry = fields(tmp_path, audio)["bpm"]
    assert entry["status"] == "none" and entry["value"] is None and not entry["flag"]  # looked, nothing written
    assert "bpm: not detected" in load_prep(tmp_path, audio)["notes"]


# ---- lrclib
def test_lrclib_is_off_by_default(tmp_path, world):
    audio = song(tmp_path)
    world.lrclib_hit = {"lyrics": "official words", "artist": "x", "title": "y", "duration": 100.0}
    run(tmp_path)
    assert world.lrclib_calls == [] and world.meta_calls == []  # nothing about the song left the PC
    assert fields(tmp_path, audio)["lyrics"]["source"] == "acestep"


@pytest.mark.parametrize("value", [False, "yes", 1, None])
def test_lrclib_only_for_a_true_setting(tmp_path, world, value):
    song(tmp_path)
    (tmp_path / ".rulz_dataset.json").write_text(json.dumps({"lrclib": value, "rights": {"source": "own"}}),
                                                 encoding="utf-8")
    run(tmp_path)
    assert world.lrclib_calls == []


def test_lrclib_accepted_when_it_matches_the_transcript(tmp_path, world):
    audio = song(tmp_path)
    (tmp_path / ".rulz_dataset.json").write_text(json.dumps({"lrclib": True}), encoding="utf-8")
    world.lrclib_hit = {"lyrics": "official words", "artist": "Some Band", "title": "Some Song", "duration": 100.0}
    world.lrclib_score = 0.5  # the limit itself counts
    run(tmp_path)
    assert world.lrclib_calls == [("Some Band", "Some Song", 100.0)]
    entry = fields(tmp_path, audio)["lyrics"]
    assert entry["source"] == "lrclib" and not entry["flag"] and entry["value"] == "[Verse]\nofficial words"
    assert text(tmp_path / "a.lyrics.txt") == "[Verse]\nofficial words\n"
    assert fields(tmp_path, audio)["language"]["source"] == "acestep"  # the language still comes from the transcriber
    assert any(n.startswith("lrclib: lyrics from lrclib") for n in load_prep(tmp_path, audio)["notes"])


def test_lrclib_match_below_half_is_rejected_with_a_note(tmp_path, world):
    audio = song(tmp_path)
    (tmp_path / ".rulz_dataset.json").write_text(json.dumps({"lrclib": True}), encoding="utf-8")
    world.lrclib_hit = {"lyrics": "some other song", "artist": "a", "title": "b", "duration": 100.0}
    world.lrclib_score = 0.49
    run(tmp_path)
    entry = fields(tmp_path, audio)["lyrics"]
    assert entry["source"] == "acestep" and entry["flag"] and "hello world" in entry["value"]
    assert any("0.49" in n and "transcript was used" in n for n in load_prep(tmp_path, audio)["notes"])
    assert prepare.LRCLIB_MIN_SCORE == 0.5


def test_lrclib_no_hit_and_errors_fall_back_to_the_transcript(tmp_path, world, monkeypatch):
    audio = song(tmp_path)
    (tmp_path / ".rulz_dataset.json").write_text(json.dumps({"lrclib": True}), encoding="utf-8")
    run(tmp_path)  # fetch returns None
    assert fields(tmp_path, audio)["lyrics"]["source"] == "acestep"
    assert any("no match" in n for n in load_prep(tmp_path, audio)["notes"])
    lrclib = prepare.get_lrclib()
    monkeypatch.setattr(lrclib, "fetch", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    run(tmp_path, redo=True)
    assert any("lookup failed" in n for n in load_prep(tmp_path, audio)["notes"])


def test_lrclib_not_asked_for_instrumentals(tmp_path, world):
    song(tmp_path)
    (tmp_path / ".rulz_dataset.json").write_text(json.dumps({"lrclib": True}), encoding="utf-8")
    world.transcripts = [{"language": None, "lyrics": "[Instrumental]"}]
    run(tmp_path)
    assert world.lrclib_calls == []


def test_lrclib_never_runs_without_a_transcript(tmp_path, world):
    song(tmp_path)
    (tmp_path / ".rulz_dataset.json").write_text(json.dumps({"lrclib": True}), encoding="utf-8")
    run(tmp_path, lyrics="none")
    assert world.lrclib_calls == [] and not (tmp_path / "a.lyrics.txt").exists()


# ---- one model at a time, states, STOP
def test_models_load_one_at_a_time_and_are_freed_in_between(tmp_path, world):
    song(tmp_path, "a"), song(tmp_path, "b")
    run(tmp_path)
    kinds = [e for e in world.events if e[0] in ("load", "close", "download")]
    assert kinds == [("download", "ACE-Step/acestep-transcriber"), ("load", "transcriber:acestep", "bf16"),
                     ("close", "transcriber"), ("download", "ACE-Step/acestep-captioner"),
                     ("load", "captioner", "bf16"), ("close", "captioner")]
    # all of the transcriber's songs come before the captioner's
    calls = [e[0] for e in world.events if e[0] in ("transcribe", "caption")]
    assert calls == ["transcribe", "transcribe", "caption", "caption"]


def test_a_model_is_closed_even_when_it_fails_midway(tmp_path, world):
    song(tmp_path)
    world.on_transcribe = lambda i: (_ for _ in ()).throw(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path)
    assert ("close", "transcriber") in world.events


def test_whisper_choice_and_default_come_from_the_package(tmp_path, world, monkeypatch):
    song(tmp_path)
    run(tmp_path, lyrics="whisper", captions="none", analysis=False)
    assert world.loads() == ["transcriber:whisper"]
    assert ("download", "openai/whisper-large-v3") in world.events
    world.events.clear()
    monkeypatch.setattr(prepare, "default_transcriber", lambda: "whisper")
    run(tmp_path, redo=True, captions="none", analysis=False)
    assert world.loads() == ["transcriber:whisper"]
    assert prepare.default_transcriber.__name__  # the real one is covered below


def test_default_transcriber_constants():
    from rulzmusic import prep

    assert prep.DEFAULT_TRANSCRIBER == "acestep" and prep.TRANSCRIBERS == ("acestep", "whisper")
    assert prepare.default_transcriber() == prep.DEFAULT_TRANSCRIBER


def test_status_states_and_progress(tmp_path, world):
    song(tmp_path, "a"), song(tmp_path, "b"), song(tmp_path, "c")
    job = tmp_path / "_prepare" / "run"
    status = StatusWriter(job, "run", 0)
    seen: list[tuple[str, int, int]] = []

    def watch(index):
        data = json.loads((job / "status.json").read_text(encoding="utf-8"))
        seen.append((data["state"], data["step"], data["steps"]))

    world.on_transcribe = watch
    world.on_caption = watch
    dataset = tmp_path / "ds"
    dataset.mkdir()
    for n in "abc":
        (tmp_path / f"{n}.wav").replace(dataset / f"{n}.wav")
    prepare.run(dataset, PrepOptions(device="cpu"), status)
    data = json.loads((job / "status.json").read_text(encoding="utf-8"))
    assert data["state"] == "done" and data["error"] is None and data["eta_seconds"] == 0
    assert seen[0] == ("transcribing", 0, 3) and seen[1] == ("transcribing", 1, 3) and seen[2] == ("transcribing", 2, 3)
    assert seen[3] == ("captioning", 0, 3) and seen[5] == ("captioning", 2, 3)
    assert sorted(p.name for p in job.iterdir()) == ["status.json"]


def test_analysing_and_downloading_states(tmp_path, world):
    song(tmp_path)
    states: list[str] = []
    job = tmp_path / "job"
    status = StatusWriter(job, "job", 0)
    original = status.update

    def spy(force=False, **fields):
        if "state" in fields:
            states.append(fields["state"])
        return original(force=force, **fields)

    status.update = spy
    prepare.run(tmp_path, PrepOptions(device="cpu"), status)
    assert states == ["starting", "analysing", "downloading", "transcribing", "downloading", "captioning"]


def test_stop_between_songs_ends_the_job_as_stopped(tmp_path, world):
    dataset = tmp_path / "ds"
    for n in "abc":
        song(dataset, n)
    job = tmp_path / "job"
    status = StatusWriter(job, "job", 0)
    world.on_transcribe = lambda i: (job / "STOP").write_text("", encoding="utf-8") if i == 1 else None
    prepare.run(dataset, PrepOptions(device="cpu"), status)
    data = json.loads((job / "status.json").read_text(encoding="utf-8"))
    assert data["state"] == "stopped" and data["error"] is None
    assert ("close", "transcriber") in world.events
    assert "captioner" not in world.loads()  # the next stage never started
    assert fields(dataset, dataset / "a.wav")["lyrics"]["status"] == "written"
    assert fields(dataset, dataset / "b.wav")["lyrics"]["status"] == "written"  # the song being worked on finishes
    assert load_prep(dataset, dataset / "c.wav")["fields"].get("lyrics") is None  # c was not reached
    world.events.clear()
    (job / "STOP").unlink()
    prepare.run(dataset, PrepOptions(device="cpu"), StatusWriter(job, "job", 0))  # a new run carries on with c
    assert [e for e in world.events if e[0] == "transcribe"] == [("transcribe", 0)]


def test_stop_before_the_start_does_nothing(tmp_path, world):
    dataset = tmp_path / "ds"
    song(dataset, "a")
    job = tmp_path / "job"
    job.mkdir()
    (job / "STOP").write_text("", encoding="utf-8")
    prepare.run(dataset, PrepOptions(device="cpu"), StatusWriter(job, "job", 0))
    assert json.loads((job / "status.json").read_text(encoding="utf-8"))["state"] == "stopped"
    assert world.loads() == []


def test_model_that_cannot_load_fails_the_job_but_the_other_stage_still_runs(tmp_path, world):
    dataset = tmp_path / "ds"
    audio = song(dataset, "a")
    job = tmp_path / "job"
    world.fail_load = {"transcriber"}
    status = StatusWriter(job, "job", 0)
    summary = prepare.run(dataset, PrepOptions(device="cpu"), status)
    data = json.loads((job / "status.json").read_text(encoding="utf-8"))
    assert data["state"] == "failed" and "acestep-transcriber" in data["error"] and "no network" in data["error"]
    f = fields(dataset, audio)
    assert f["lyrics"]["status"] == "failed" and f["caption"]["status"] == "written" and f["bpm"]["status"] == "written"
    assert summary["errors"]


# ---- selection and options
def test_only_prepares_just_those_songs(tmp_path, world):
    a, b = song(tmp_path, "a"), song(tmp_path, "sub/b")
    run(tmp_path, only=("sub/b.wav",))
    assert load_prep(tmp_path, a) is None and load_prep(tmp_path, b) is not None
    assert [e for e in world.events if e[0] == "transcribe"] == [("transcribe", 0)]
    run(tmp_path, only=("sub\\b.wav",), redo=True)  # Windows separators work too
    with pytest.raises(ValueError, match="not a song"):
        run(tmp_path, only=("nope.wav",))


def test_no_analysis_and_no_captions_options(tmp_path, world):
    audio = song(tmp_path)
    run(tmp_path, analysis=False, captions="none")
    assert set(fields(tmp_path, audio)) == {"lyrics", "language"}
    assert json.loads(text(tmp_path / "a.json")) == {"language": "en"}  # no BPM, key or duration
    assert world.loads() == ["transcriber:acestep"]


def test_hidden_files_and_the_store_are_not_songs(tmp_path, world):
    song(tmp_path, "a")
    run(tmp_path)
    assert [p.name for p in prepare.scan_dataset(tmp_path)] == ["a.wav"]  # .rulz_prep holds only JSON anyway


def test_empty_dataset_and_missing_folder_are_errors(tmp_path):
    with pytest.raises(ValueError, match="no audio"):
        prepare.run(tmp_path, PrepOptions(device="cpu"))
    with pytest.raises(FileNotFoundError):
        prepare.run(tmp_path / "missing", PrepOptions(device="cpu"))
    with pytest.raises(ValueError):
        PrepOptions(lyrics="gpt")


def test_precision_default_depends_on_gpu_memory(world):
    gib = 1024 ** 3
    world.gpu_bytes = int(15.9 * gib)
    assert prepare.resolve_precision(None, "cuda") == "nf4"
    world.gpu_bytes = int(23.6 * gib)  # what a "24 GB" card reports
    assert prepare.resolve_precision(None, "cuda") == "bf16"
    world.gpu_bytes = int(31.8 * gib)
    assert prepare.resolve_precision(None, "cuda") == "bf16"
    world.gpu_bytes = None  # CPU
    assert prepare.resolve_precision(None, "cpu") == "bf16"
    assert prepare.resolve_precision("nf4", "cpu") == "nf4"
    with pytest.raises(ValueError):
        prepare.resolve_precision("fp8", "cuda")


def test_nf4_is_passed_to_the_loaders_on_a_small_card(tmp_path, world):
    song(tmp_path)
    world.gpu_bytes = 16 * 1024 ** 3
    run(tmp_path, device="cuda:0")
    assert [e[2] for e in world.events if e[0] == "load"] == ["nf4", "nf4"]
    world.events.clear()
    run(tmp_path, device="cuda:0", redo=True, precision="bf16")
    assert [e[2] for e in world.events if e[0] == "load"] == ["bf16", "bf16"]


# ---- the command line
def test_main_exit_codes_and_status(tmp_path, world, capsys):
    dataset = tmp_path / "ds"
    song(dataset, "a")
    job = tmp_path / "job"
    assert prepare.main([str(dataset), "--job-dir", str(job), "--device", "cpu", "--no-analysis"]) == 0
    assert json.loads((job / "status.json").read_text(encoding="utf-8"))["state"] == "done"
    assert prepare.main([str(tmp_path / "missing"), "--device", "cpu"]) == 1
    bad_job = tmp_path / "bad"
    assert prepare.main([str(dataset), "--job-dir", str(bad_job), "--only", "zzz.wav", "--device", "cpu"]) == 1
    data = json.loads((bad_job / "status.json").read_text(encoding="utf-8"))
    assert data["state"] == "failed" and "zzz.wav" in data["error"]
    world.fail_load = {"captioner"}
    assert prepare.main([str(dataset), "--device", "cpu", "--redo"]) == 1  # a model that cannot load is an error
    world.fail_load = set()
    world.on_transcribe = lambda i: (_ for _ in ()).throw(KeyboardInterrupt())
    interrupted = tmp_path / "int"
    assert prepare.main([str(dataset), "--job-dir", str(interrupted), "--device", "cpu", "--redo"]) == 130
    assert json.loads((interrupted / "status.json").read_text(encoding="utf-8"))["state"] == "failed"


def test_main_argument_parsing(tmp_path, world):
    dataset = tmp_path / "ds"
    song(dataset, "a")
    song(dataset, "b")
    assert prepare.main([str(dataset), "--lyrics", "whisper", "--captions", "none", "--no-analysis", "--only",
                         "a.wav", "b.wav", "--redo", "--precision", "bf16", "--device", "cpu",
                         "--hf-cache-dir", str(tmp_path / "hf")]) == 0
    assert load_prep(dataset, dataset / "a.wav")["fields"]["lyrics"]["source"] == "whisper"
    with pytest.raises(SystemExit):
        prepare.main([str(dataset), "--lyrics", "bogus"])


def test_whisper_adapter_builds_sectioned_lyrics(monkeypatch):
    sections = SimpleNamespace(clean_segments=lambda chunks: (chunks[:2], len(chunks) - 2),
                               heuristic_sections=lambda chunks: "[Verse]\n" + "\n".join(t for _, _, t in chunks),
                               collapse_loops=lambda t: t)
    monkeypatch.setattr(prepare, "get_sections", lambda: sections)
    fake = SimpleNamespace(transcribe=lambda wave: {"text": "", "language": "de",
                                                    "chunks": [(0, 1, "eins"), (1, 2, "zwei"), (2, 3, "drei")]},
                           close=lambda: None)
    adapter = prepare._WhisperAdapter.__new__(prepare._WhisperAdapter)
    adapter.model = fake
    out = adapter.transcribe(np.zeros(16000, dtype=np.float32), 16000)
    assert out == {"language": "de", "lyrics": "[Verse]\neins\nzwei"}
    fake.transcribe = lambda wave: {"text": "", "language": None, "chunks": []}
    assert adapter.transcribe(np.zeros(16000, dtype=np.float32), 16000) == {"language": None,
                                                                            "lyrics": "[Instrumental]"}


def test_load_audio_reads_wav_files(tmp_path):
    import soundfile as sf

    path = tmp_path / "t.wav"
    sf.write(str(path), np.stack([np.ones(800), np.zeros(800)], axis=1).astype("float32"), 8000)
    wave, sr = prepare.load_audio(path)
    assert sr == 8000 and wave.shape == (800,) and np.allclose(wave, 0.5, atol=1e-3)
    with pytest.raises(RuntimeError, match="cannot read"):
        prepare.load_audio(tmp_path / "missing.wav")


def test_job_logs_are_kept_free_of_progress_bars(monkeypatch):
    import logging
    monkeypatch.delenv("TQDM_DISABLE", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_PROGRESS_BARS", raising=False)
    httpx_level = logging.getLogger("httpx").level
    try:
        prepare.quiet_libraries()
        import os
        assert os.environ["TQDM_DISABLE"] == "1" and os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] == "1"
        assert logging.getLogger("httpx").level == logging.WARNING
    finally:
        logging.getLogger("httpx").setLevel(httpx_level)
