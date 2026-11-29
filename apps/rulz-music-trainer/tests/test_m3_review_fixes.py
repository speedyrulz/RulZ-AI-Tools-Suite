"""Fixes from the reviews of M3 (commit acd5246): the dataset lock, check-then-write, stale records, blank JSON, accept on
changed audio, "Prepare missing only", STOP during a download, and the ports (whisper, analysis, lrclib).
No weights, no network, no GPU."""
from __future__ import annotations

import gc
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

import conftest  # noqa: F401  (sets up sys.path and hides the GPU)
from rulzmusic import prepare
from rulzmusic.prep import analysis, lrclib, store
from rulzmusic.prep.whisper import WhisperTranscriber
from rulzmusic.prepare import PrepJob, PrepOptions, apply_value, load_prep, mark_reviewed, resolve_field, save_prep
from rulzmusic.status import StatusWriter
from rulzmusic.webui import dataset as webui_dataset
from rulzmusic.webui import prep as webui_prep

from test_prepare import World, fields, run, song, text


@pytest.fixture
def world(monkeypatch):
    return World(monkeypatch)


def dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


# ---- 1. one lock per dataset ------------------------------------------------------------------------------------
def test_lock_excludes_other_threads_and_is_reentrant(tmp_path):
    counter = {"value": 0, "inside": 0, "max_inside": 0}

    def work():
        for _ in range(5):
            with store.dataset_lock(tmp_path):
                with store.dataset_lock(tmp_path):  # re-entrant in the same thread
                    counter["inside"] += 1
                    counter["max_inside"] = max(counter["max_inside"], counter["inside"])
                    value = counter["value"]
                    time.sleep(0.005)
                    counter["value"] = value + 1
                    counter["inside"] -= 1

    threads = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert counter["value"] == 20 and counter["max_inside"] == 1
    assert not (tmp_path / ".rulz_prep" / ".lock").exists()  # released


def test_lock_is_released_when_the_body_fails(tmp_path):
    with pytest.raises(RuntimeError):
        with store.dataset_lock(tmp_path):
            assert int((tmp_path / ".rulz_prep" / ".lock").read_text()) == os.getpid()
            raise RuntimeError("boom")
    assert not (tmp_path / ".rulz_prep" / ".lock").exists()


def test_lock_of_a_dead_process_is_taken_over(tmp_path):
    lock = tmp_path / ".rulz_prep" / ".lock"
    lock.parent.mkdir()
    lock.write_text(str(dead_pid()))
    with store.dataset_lock(tmp_path, timeout=2.0):
        assert int(lock.read_text()) == os.getpid()
    assert not lock.exists()


def test_lock_of_a_live_process_is_waited_for_and_left_alone(tmp_path):
    lock = tmp_path / ".rulz_prep" / ".lock"
    lock.parent.mkdir()
    lock.write_text(str(os.getpid()))  # a holder that is alive (another thread, from this thread's point of view)
    with pytest.raises(TimeoutError):
        with store.dataset_lock(tmp_path, timeout=0.2):
            pass
    assert lock.read_text() == str(os.getpid())


def test_every_read_modify_write_takes_the_lock(tmp_path, world, monkeypatch):
    audio = song(tmp_path)
    (tmp_path / "a.caption.txt").write_text("mine", encoding="utf-8")
    run(tmp_path)  # leaves a record with a suggested caption
    record = load_prep(tmp_path, audio)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    lock = tmp_path / ".rulz_prep" / ".lock"
    lock.write_text(str(os.getpid()))  # someone else holds it
    monkeypatch.setattr(store, "LOCK_TIMEOUT", 0.15)
    calls = [
        lambda: apply_value(tmp_path, audio, record, "bpm", 99, "x", False),
        lambda: save_prep(tmp_path, audio, record),
        lambda: resolve_field(tmp_path, audio, "caption", "accept"),
        lambda: resolve_field(tmp_path, audio, "caption", "dismiss"),
        lambda: mark_reviewed(tmp_path, audio, "lyrics"),
        lambda: webui_dataset.save_sidecars(audio, tmp_path, "new caption", "new lyrics"),
        lambda: webui_dataset.save_meta(audio, tmp_path, "120", "C major"),
        lambda: _job_save(tmp_path, audio),
    ]
    for call in calls:
        with pytest.raises(TimeoutError):
            call()
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == before


def _job_save(dataset: Path, audio: Path):
    job = PrepJob(dataset, PrepOptions(device="cpu"))
    job.plan([audio])
    job._touch(audio, "bpm")
    job._save(audio)


def test_temp_files_have_unique_names_and_none_are_left(tmp_path):
    target = tmp_path / "a.json"
    assert store.temp_name(target) != store.temp_name(target) and store.temp_name(target).name.endswith(".tmp")
    other = tmp_path / "a.caption.txt.tmp"  # the fixed name the old code used: another writer's file
    other.write_text("other writer", encoding="utf-8")
    store.atomic_write(tmp_path / "a.caption.txt", b"x\n")
    assert other.read_text(encoding="utf-8") == "other writer"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.caption.txt", "a.caption.txt.tmp"]


def test_prep_leaves_a_fixed_tmp_name_alone(tmp_path, world):
    audio = song(tmp_path)
    for name in ("a.caption.txt.tmp", "a.lyrics.txt.tmp", "a.json.tmp"):
        (tmp_path / name).write_text("other writer", encoding="utf-8")
    run(tmp_path)
    assert all(text(tmp_path / n) == "other writer" for n in ("a.caption.txt.tmp", "a.lyrics.txt.tmp", "a.json.tmp"))
    assert fields(tmp_path, audio)["caption"]["status"] == "written"


# ---- 2. check, then write: a file that appeared in between is never replaced ------------------------------------
def racing_existing_value(monkeypatch, make):
    real = prepare.existing_value
    calls = []

    def racing(audio, field):
        result = real(audio, field)
        if not calls:
            calls.append(1)
            make()  # the user saves a file right after the check said "missing"
        return result

    monkeypatch.setattr(prepare, "existing_value", racing)


def test_a_sidecar_that_appears_between_check_and_write_is_not_replaced(tmp_path, monkeypatch):
    audio = song(tmp_path)
    racing_existing_value(monkeypatch, lambda: (tmp_path / "a.caption.txt").write_text("mine", encoding="utf-8"))
    record = {"fields": {}, "notes": []}
    status = apply_value(tmp_path, audio, record, "caption", "generated", "acestep-captioner", True)
    assert status == "suggested" and text(tmp_path / "a.caption.txt") == "mine"
    assert record["fields"]["caption"]["value"] == "generated" and record["fields"]["caption"]["flag"]
    assert sorted(p.name for p in tmp_path.iterdir() if p.name != ".rulz_prep") == ["a.caption.txt", "a.wav"]


def test_a_json_key_that_appears_between_check_and_write_is_not_replaced(tmp_path, monkeypatch):
    audio = song(tmp_path)
    racing_existing_value(monkeypatch, lambda: (tmp_path / "a.json").write_text(
        json.dumps({"bpm": 100, "custom_tag": "keep"}), encoding="utf-8"))
    record = {"fields": {}, "notes": []}
    assert apply_value(tmp_path, audio, record, "bpm", 82, "beat_this", False) == "suggested"
    assert json.loads(text(tmp_path / "a.json")) == {"bpm": 100, "custom_tag": "keep"}
    # a key that is still missing is merged into the file the user just made
    assert apply_value(tmp_path, audio, record, "keyscale", "A minor", "chroma", False) == "written"
    assert json.loads(text(tmp_path / "a.json")) == {"bpm": 100, "custom_tag": "keep", "keyscale": "A minor"}


def test_exclusive_create_refuses_an_existing_file(tmp_path):
    target = tmp_path / "a.caption.txt"
    target.write_text("mine", encoding="utf-8")
    assert prepare._create_exclusively(target, b"theirs\n") is False and text(target) == "mine"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.caption.txt"]  # no temp file left
    assert prepare._create_exclusively(tmp_path / "b.caption.txt", b"new\n") is True
    assert text(tmp_path / "b.caption.txt") == "new\n"


# ---- 3. stale records: only the fields the job produced are written ---------------------------------------------
def test_a_suggestion_accepted_while_the_job_runs_stays_accepted(tmp_path, world):
    audio = song(tmp_path)
    (tmp_path / "a.caption.txt").write_text("my own words", encoding="utf-8")
    run(tmp_path)
    assert fields(tmp_path, audio)["caption"]["status"] == "suggested"
    world.on_transcribe = lambda i: resolve_field(tmp_path, audio, "caption", "accept")
    run(tmp_path, captions="none", redo=True)
    entry = fields(tmp_path, audio)["caption"]
    assert entry["status"] == "accepted" and entry["reviewed"] is True
    assert text(tmp_path / "a.caption.txt") == "A warm ballad.\n"


def test_a_field_dismissed_or_reviewed_while_the_job_runs_keeps_the_users_answer(tmp_path, world):
    audio = song(tmp_path)
    (tmp_path / "a.caption.txt").write_text("my own words", encoding="utf-8")
    run(tmp_path)

    def meanwhile(i):
        resolve_field(tmp_path, audio, "caption", "dismiss")
        mark_reviewed(tmp_path, audio, "keyscale")

    world.on_transcribe = meanwhile
    run(tmp_path, redo=True)  # the captioner stage comes after the user dismissed the caption suggestion
    f = fields(tmp_path, audio)
    assert f["caption"]["status"] == "dismissed" and text(tmp_path / "a.caption.txt") == "my own words"
    assert f["keyscale"].get("reviewed") is True and f["keyscale"]["status"] == "kept"  # the lyrics stage does not touch it


def test_notes_and_untouched_fields_of_a_newer_record_survive(tmp_path, world):
    audio = song(tmp_path)
    run(tmp_path)

    def meanwhile(i):
        record = load_prep(tmp_path, audio)
        record["notes"].append("user: a note")
        record["fields"]["bpm"]["status"] = "kept"
        save_prep(tmp_path, audio, record)

    world.on_transcribe = meanwhile
    run(tmp_path, redo=True, analysis=False)
    record = load_prep(tmp_path, audio)
    assert "user: a note" in record["notes"] and record["fields"]["bpm"]["status"] == "kept"


# ---- 4. an empty song.json is the user's ------------------------------------------------------------------------
@pytest.mark.parametrize("content", [b"", b"  \r\n \n"])
def test_empty_or_blank_json_is_left_alone(tmp_path, world, content):
    audio = song(tmp_path)
    (tmp_path / "a.json").write_bytes(content)
    run(tmp_path)
    assert (tmp_path / "a.json").read_bytes() == content
    f = fields(tmp_path, audio)
    # every field is a suggestion: the file may hold any of them (the old code merged into it as if it were {})
    assert {e["status"] for e in f.values()} == {"suggested"} and len(f) == 6
    assert not (tmp_path / "a.caption.txt").exists() and not (tmp_path / "a.lyrics.txt").exists()


# ---- 5. accept on changed audio ---------------------------------------------------------------------------------
def test_accept_refuses_when_the_song_changed_since_it_was_prepared(tmp_path, world):
    audio = song(tmp_path)
    (tmp_path / "a.caption.txt").write_text("my own words", encoding="utf-8")
    run(tmp_path)
    audio.write_bytes(b"y" * 25)  # a different recording under the same name
    with pytest.raises(ValueError, match="changed since it was prepared: prepare"):
        resolve_field(tmp_path, audio, "caption", "accept")
    assert text(tmp_path / "a.caption.txt") == "my own words"
    assert fields(tmp_path, audio)["caption"]["status"] == "suggested"
    resolve_field(tmp_path, audio, "caption", "dismiss")  # answering "no" needs nothing from the audio
    assert fields(tmp_path, audio)["caption"]["status"] == "dismissed"


def test_accept_refuses_when_only_the_modification_time_changed(tmp_path, world):
    audio = song(tmp_path)
    (tmp_path / "a.caption.txt").write_text("my own words", encoding="utf-8")
    run(tmp_path)
    stat = audio.stat()
    os.utime(audio, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    with pytest.raises(ValueError, match="changed since it was prepared"):
        resolve_field(tmp_path, audio, "caption", "accept")


# ---- 6. Save writes only what the user changed ------------------------------------------------------------------
def test_save_sidecars_touches_only_the_named_fields(tmp_path):
    audio = song(tmp_path)
    (tmp_path / "a.caption.txt").write_text("the job wrote this", encoding="utf-8")
    written = webui_dataset.save_sidecars(audio, tmp_path, "stale editor text", "new lyrics", only=["lyrics"])
    assert [p.name for p in written] == ["a.lyrics.txt"]
    assert text(tmp_path / "a.caption.txt") == "the job wrote this"
    assert webui_dataset.save_sidecars(audio, tmp_path, "now mine", "ignored", only=["caption"])[0].name == "a.caption.txt"
    assert text(tmp_path / "a.lyrics.txt") == "new lyrics\n"
    assert webui_dataset.save_sidecars(audio, tmp_path, "now mine", "ignored", only=[]) == []


def test_save_meta_touches_only_the_named_keys(tmp_path):
    audio = song(tmp_path)
    (tmp_path / "a.json").write_text(json.dumps({"bpm": 82, "keyscale": "A minor", "x": 1}), encoding="utf-8")
    assert webui_dataset.save_meta(audio, tmp_path, "120", "stale key", only=["bpm"]) == ["bpm"]
    assert json.loads(text(tmp_path / "a.json")) == {"bpm": 120, "keyscale": "A minor", "x": 1}
    assert webui_dataset.save_meta(audio, tmp_path, "", "F major", only=["keyscale"]) == ["keyscale"]
    assert json.loads(text(tmp_path / "a.json")) == {"bpm": 120, "keyscale": "F major", "x": 1}


# ---- 7. "Prepare missing only" and the job agree ----------------------------------------------------------------
def test_missing_count_and_the_job_pick_the_same_songs(tmp_path, world):
    ds = tmp_path / "ds"
    complete, stale, failed, absent = (song(ds, n) for n in ("complete", "stale", "failed", "absent"))
    world.transcripts = [{"language": "en", "lyrics": "[Verse 1]\nhello world"}]
    prepare.run(ds, PrepOptions(device="cpu", only=("complete.wav", "stale.wav", "failed.wav")))
    stale.write_bytes(b"z" * 40)  # audio changed after it was prepared
    record = load_prep(ds, failed)
    record["fields"]["caption"] = {"value": None, "source": "acestep-captioner", "flag": False, "status": "failed"}
    save_prep(ds, failed, record)
    rows = [{"path": str(p), "prep": load_prep(ds, p)} for p in (complete, stale, failed, absent)]
    form = webui_prep.default_form()
    assert webui_prep.missing_count(rows, form) == 3
    job = PrepJob(ds, PrepOptions(device="cpu"))
    job.plan([complete, stale, failed, absent])
    assert {p.stem for p, need in job.need.items() if need} == {"stale", "failed", "absent"}
    assert job.need[failed] == {"caption"}
    # only what the form asks for counts: with captions off the failed caption is no reason
    assert webui_prep.missing_count(rows, {**form, "captions": False}) == 2


def test_missing_count_ignores_dismissed_fields_and_counts_a_missing_one(tmp_path, world):
    ds = tmp_path / "ds"
    audio = song(ds, "a")
    prepare.run(ds, PrepOptions(device="cpu"))
    record = load_prep(ds, audio)
    row = lambda: [{"path": str(audio), "prep": record}]  # noqa: E731
    assert webui_prep.missing_count(row()) == 0
    record["fields"]["caption"]["status"] = "dismissed"
    assert webui_prep.missing_count(row()) == 0
    del record["fields"]["keyscale"]
    assert webui_prep.missing_count(row()) == 1
    assert webui_prep.missing_count(row(), {"lyrics": True, "captions": True, "analysis": False}) == 0


def test_the_cli_default_runs_stale_incomplete_and_new_songs_only(tmp_path, world):
    ds = tmp_path / "ds"
    a, b = song(ds, "a"), song(ds, "b")
    prepare.run(ds, PrepOptions(device="cpu"))
    world.events.clear()
    assert prepare.run(ds, PrepOptions(device="cpu"))["fields"]["written"] == 12  # nothing to do: no model is loaded
    assert world.loads() == []
    b.write_bytes(b"q" * 33)
    prepare.run(ds, PrepOptions(device="cpu"))
    assert [e for e in world.events if e[0] == "transcribe"] == [("transcribe", 0)]  # one song: b


# ---- 8. STOP during a model download ----------------------------------------------------------------------------
def stop_during_download(world, monkeypatch, job: Path, repo_part: str):
    def download(repo, cache_dir):
        world.events.append(("download", repo))
        if repo_part in repo:
            (job / "STOP").write_text("", encoding="utf-8")
        return f"/fake/{repo}"

    monkeypatch.setattr(prepare, "download_model", download)


def test_stop_during_the_transcriber_download_loads_nothing_and_ends_stopped(tmp_path, world, monkeypatch):
    ds, job = tmp_path / "ds", tmp_path / "job"
    audio = song(ds, "a")
    stop_during_download(world, monkeypatch, job, "transcriber")
    status = StatusWriter(job, "job", 0)
    summary = prepare.run(ds, PrepOptions(device="cpu"), status)
    data = json.loads((job / "status.json").read_text(encoding="utf-8"))
    assert data["state"] == "stopped" and data["error"] is None and summary["stopped"] and not summary["errors"]
    assert world.loads() == []  # neither model was loaded
    f = fields(ds, audio)
    assert "lyrics" not in f and "language" not in f and "caption" not in f  # pending songs untouched, not failed
    assert not any(e["status"] == "failed" for e in f.values())
    assert f["bpm"]["status"] == "written"  # the analysis before it is kept


def test_stop_during_the_captioner_download_does_not_load_it(tmp_path, world, monkeypatch):
    ds, job = tmp_path / "ds", tmp_path / "job"
    audio = song(ds, "a")
    stop_during_download(world, monkeypatch, job, "captioner")
    prepare.run(ds, PrepOptions(device="cpu"), StatusWriter(job, "job", 0))
    assert json.loads((job / "status.json").read_text(encoding="utf-8"))["state"] == "stopped"
    assert world.loads() == ["transcriber:acestep"]
    f = fields(ds, audio)
    assert f["lyrics"]["status"] == "written" and "caption" not in f


def test_a_failed_download_is_still_a_failure(tmp_path, world):
    ds, job = tmp_path / "ds", tmp_path / "job"
    song(ds, "a")
    world.fail_load = {"transcriber"}
    prepare.run(ds, PrepOptions(device="cpu"), StatusWriter(job, "job", 0))
    assert json.loads((job / "status.json").read_text(encoding="utf-8"))["state"] == "failed"


# ---- 9. whisper -------------------------------------------------------------------------------------------------
class FakeWhisper:
    """The pieces `WhisperTranscriber.transcribe` calls, recording how many 30 s windows reach the model."""

    def __init__(self):
        self.windows = []
        outer = self

        class Tokenizer:
            def decode(self, ids, **kwargs):
                return "<|en|>" if not kwargs else "<|0.00|>Hello world.<|2.00|>"

        class Processor:
            tokenizer = Tokenizer()

            def __call__(self, pieces, **kwargs):
                outer.windows.append([len(p) for p in pieces])

                class Features:
                    input_features = torch.zeros((len(pieces), 1))

                return Features()

        class Model:
            def detect_language(self, features):
                return torch.tensor([1])

            def generate(self, features, **kwargs):
                return torch.ones((len(features), 1), dtype=torch.long)

        self.transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
        self.transcriber.device, self.transcriber.dtype = torch.device("cpu"), torch.float32
        self.transcriber.model, self.transcriber.processor = Model(), Processor()


def test_whisper_drops_a_last_window_shorter_than_one_second():
    fake = FakeWhisper()
    chunk = WhisperTranscriber.CHUNK
    result = fake.transcriber.transcribe(np.ones(chunk + 8000, dtype=np.float32), language="en")  # 0.5 s tail
    assert fake.windows[-1] == [chunk] and result["text"] == "Hello world"
    fake = FakeWhisper()
    fake.transcriber.transcribe(np.ones(chunk + 16000, dtype=np.float32), language="en")  # a 1 s tail is kept
    assert fake.windows[-1] == [chunk, 16000]


def test_whisper_close_drops_the_model_and_processor_and_collects_before_emptying_the_cache(monkeypatch):
    fake = FakeWhisper()
    order = []
    monkeypatch.setattr(gc, "collect", lambda *a: order.append("collect") or 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: order.append("empty_cache"))
    fake.transcriber.close()
    assert fake.transcriber.model is None and fake.transcriber.processor is None
    assert order == ["collect", "empty_cache"]


def test_whisper_loads_with_dtype_not_the_deprecated_torch_dtype(monkeypatch):
    import types

    seen = {}

    class FakeModel:
        def to(self, device):
            return self

        def eval(self):
            return self

    class FakeForCG:
        @staticmethod
        def from_pretrained(name, **kwargs):
            seen.update(kwargs)
            return FakeModel()

    class FakeProcessor:
        @staticmethod
        def from_pretrained(name):
            return object()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.WhisperForConditionalGeneration, fake_transformers.WhisperProcessor = FakeForCG, FakeProcessor
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    WhisperTranscriber("m", "cpu", dtype=torch.float16)
    assert seen == {"dtype": torch.float16}


# ---- 10. analysis -----------------------------------------------------------------------------------------------
@pytest.fixture
def tracker_state(monkeypatch):
    monkeypatch.setitem(analysis._tracker_state, "failed", False)
    monkeypatch.setattr(analysis, "BPM_SOURCE", "beat_this")


def click_track(tempo, seconds=12, sr=22050):
    wave = np.zeros(sr * seconds, dtype=np.float32)
    positions = np.arange(0, seconds, 60 / tempo)
    wave[(positions * sr).astype(int)] = 1
    return wave, sr, positions


def test_bpm_downmixes_multichannel_input(monkeypatch, tracker_state):
    wave, sr, positions = click_track(100)
    seen = []

    def fake_tracker(samples, rate):
        seen.append(samples.shape)
        return positions, []

    monkeypatch.setattr(analysis, "_tracker", lambda: fake_tracker)
    stereo = np.stack([wave, wave], axis=1)  # soundfile layout: (samples, channels)
    assert analysis.bpm(stereo, sr) == pytest.approx(100, rel=.02)
    assert analysis.bpm(stereo.T, sr) == pytest.approx(100, rel=.02)  # librosa layout: (channels, samples)
    assert seen == [(len(wave),), (len(wave),)] and analysis.BPM_SOURCE == "beat_this"


def test_keyscale_downmixes_stereo():
    pytest.importorskip("librosa")
    sr = 22050
    t = np.arange(sr * 5) / sr
    mono = sum(np.sin(2 * np.pi * f * t) for f in (220, 261.63, 329.63)).astype(np.float32)
    assert analysis.keyscale(np.stack([mono, mono], axis=1), sr) == "A minor"
    assert analysis.keyscale(np.stack([mono, 0.5 * mono]), sr) == "A minor"


def test_bpm_falls_back_to_librosa_and_says_so_once(monkeypatch, caplog, tracker_state):
    pytest.importorskip("librosa")
    calls = []

    def broken():
        calls.append(1)
        raise ImportError("No module named 'beat_this'")

    monkeypatch.setattr(analysis, "_tracker", broken)
    wave, sr, _ = click_track(120)
    with caplog.at_level(logging.WARNING, logger=analysis.LOG.name):
        first = analysis.bpm(wave, sr)
        second = analysis.bpm(wave, sr)
    assert analysis.BPM_SOURCE == "librosa" and first == pytest.approx(120, rel=.06) and second == first
    assert calls == [1]  # the failure is remembered: beat_this is not tried again for every song
    warnings = [r for r in caplog.records if "beat_this" in r.getMessage()]
    assert len(warnings) == 1


def test_bpm_source_is_beat_this_when_it_works(monkeypatch, tracker_state):
    wave, sr, positions = click_track(90)
    monkeypatch.setattr(analysis, "BPM_SOURCE", "librosa")
    monkeypatch.setattr(analysis, "_tracker", lambda: lambda samples, rate: (positions, []))
    analysis.bpm(wave, sr)
    assert analysis.BPM_SOURCE == "beat_this"


def test_the_record_names_the_tracker_that_ran_for_this_song(tmp_path, world, monkeypatch):
    audio = song(tmp_path)

    def bpm(wave, sr):
        analysis_fake.BPM_SOURCE = "librosa"  # set while it runs, like the real module
        return 100.0

    analysis_fake = type("A", (), {"bpm": staticmethod(bpm), "keyscale": staticmethod(lambda w, s: "A minor"),
                                   "duration": staticmethod(lambda p: 10.0), "BPM_SOURCE": "beat_this"})
    monkeypatch.setattr(prepare, "get_analysis", lambda: analysis_fake)
    run(tmp_path)
    assert fields(tmp_path, audio)["bpm"]["source"] == "librosa"


# ---- 11. lrclib -------------------------------------------------------------------------------------------------
def fake_lrclib(monkeypatch, search, get=None):
    def fake(url, params, headers, timeout):
        if url.endswith("get"):
            if get is None:
                raise OSError("404")
            return get
        return search

    monkeypatch.setattr(lrclib, "_get", fake)


def hit(duration, lyrics="words"):
    item = {"plainLyrics": lyrics, "trackName": "Song", "artistName": "Artist"}
    if duration is not None:
        item["duration"] = duration
    return item


def test_a_search_hit_needs_a_known_file_duration(monkeypatch):
    fake_lrclib(monkeypatch, [hit(100)])
    assert lrclib.fetch("Artist", "Song", None) is None
    assert lrclib.fetch("Artist", "Song", 0) is None
    assert lrclib.fetch(None, "Song", None) is None
    assert lrclib.fetch("Artist", "Song", 101)["lyrics"] == "words"


def test_a_candidate_without_a_duration_is_never_accepted(monkeypatch):
    fake_lrclib(monkeypatch, [hit(None, "nameless"), hit(0, "zero"), hit(100, "right")])
    assert lrclib.fetch("Artist", "Song", 100)["lyrics"] == "right"
    fake_lrclib(monkeypatch, [hit(None), hit(0)])
    assert lrclib.fetch("Artist", "Song", 100) is None
    fake_lrclib(monkeypatch, [hit(130)])
    assert lrclib.fetch("Artist", "Song", 100) is None  # outside the tolerance
    fake_lrclib(monkeypatch, [hit(130), hit(102, "near")])
    assert lrclib.fetch("Artist", "Song", 100)["lyrics"] == "near"


def test_an_exact_get_hit_without_a_duration_is_not_accepted_either(monkeypatch):
    fake_lrclib(monkeypatch, [], get=hit(None))
    assert lrclib.fetch("Artist", "Song", 100) is None
    fake_lrclib(monkeypatch, [], get=hit(100, "exact"))
    assert lrclib.fetch("Artist", "Song", 100)["lyrics"] == "exact"


def test_match_score_ignores_section_tags():
    lyrics = "hello there world\nfoo bar baz"
    transcript = "[Verse 1]\nhello there world\n[Chorus - Piano]\nfoo bar baz"
    assert lrclib.match_score(lyrics, transcript) == 1.0
    assert lrclib.match_score("[Verse 1]\n" + lyrics + "\n[Outro]", "hello there world foo bar baz") == 1.0
    assert lrclib.match_score("[Verse 1]\n[Chorus]", transcript) < 1.0  # only tags in common is no match


def test_a_field_found_empty_is_not_prepared_again(tmp_path):
    """A detector that found nothing (an instrumental's language, a key it could not read) records status "none", so
    "prepare missing only" does not load the models again for it; a redo still runs it."""
    from rulzmusic.prep import store

    song = tmp_path / "song.wav"
    song.write_bytes(b"RIFF0000")
    st = song.stat()
    record = {"version": 1, "audio": "song.wav", "audio_size": st.st_size, "audio_mtime_ns": st.st_mtime_ns,
              "fields": {"language": {"value": None, "source": "acestep", "flag": False, "status": "none"},
                         "lyrics": {"value": "[Instrumental]", "source": "acestep", "flag": True, "status": "written"}}}
    assert store.fields_to_prepare(record, song, ["language", "lyrics"]) == set()
    assert store.fields_to_prepare(record, song, ["language", "lyrics"], redo=True) == {"language", "lyrics"}
