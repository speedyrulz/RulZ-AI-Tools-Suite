"""Section crops: lyric timings (alignment, windows, the timing file), the prepare step that writes them, the ACE-Step
stage's per-section conditions and the Train / Dataset page wiring. CPU only, fake models."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import conftest  # noqa: F401
from rulzmusic import prepare
from rulzmusic.core.window import Window
from rulzmusic.families.acestep15.stage import AceStepSettings
from rulzmusic.prep import timing
from rulzmusic.webui import prep as webprep
from rulzmusic.webui.runconfig import form_defaults, to_config
from test_acestep15_stage import cache_stage

LYRICS = """[Verse 1]
Walking down the empty road tonight
Every light is fading out of sight
[Chorus]
Hold on hold on to me
We are what we want to be
[Verse 2]
Morning comes and finds us on the run
Chasing shadows underneath the sun
[Chorus]
Hold on hold on to me
We are what we want to be"""

CHUNKS = [(12.0, 16.0, "Walking down the empty road tonight"), (16.2, 20.0, "every light is fading out of sight"),
          (40.0, 44.0, "Hold on, hold on to me"), (44.0, 48.0, "we are what we want to be"),
          (80.0, 84.0, "morning comes and finds us on the run chasing shadows underneath the sun"),
          (110.0, 114.0, "hold on hold on to me"), (114.0, 118.0, "We are what we want to be")]


def starts(lines):
    return {t["line"]: t["start"] for t in lines}


# ---- alignment
def test_align_times_each_line_in_order_with_repeated_choruses():
    lines = timing.align(LYRICS, CHUNKS)
    got = starts(lines)
    assert got[1] == 12.0 and got[2] == 16.2
    assert got[4] == 40.0 and got[10] == 110.0  # the first and the second chorus each match their own occurrence
    assert 80.0 <= got[7] < got[8] <= 84.0  # two lines sung in one chunk keep their order
    assert all(t["matched"] for t in lines) and set(got) == set(timing.sung_lines(LYRICS))


def test_align_spreads_an_unmatched_line_and_drops_untimed_ends():
    chunks = [c for c in CHUNKS if not c[2].lower().startswith("hold on")]  # the choruses' first lines are missed
    lines = timing.align(LYRICS, chunks)
    got = starts(lines)
    assert not next(t for t in lines if t["line"] == 4)["matched"]
    assert 16.2 < got[4] < 44.0  # between its matched neighbours
    first_only = timing.align(LYRICS, CHUNKS[:5])
    assert max(starts(first_only)) == 8  # nothing after the last match is timed


def test_align_refuses_a_transcript_that_does_not_match():
    assert timing.align(LYRICS, [(1.0, 3.0, "completely different words here"), (4.0, 6.0, "and more of them")]) == []
    assert timing.align("[Instrumental]", CHUNKS) == []
    assert timing.align(LYRICS, []) == []


def test_align_accepts_dict_chunks():
    lines = timing.align(LYRICS, [{"timestamp": (a, b), "text": t} for a, b, t in CHUNKS])
    assert starts(lines)[1] == 12.0


# ---- windows
def test_segments_start_at_sections_and_hold_the_lines_sung_inside():
    segs = timing.segments(LYRICS, timing.align(LYRICS, CHUNKS), 150.0, 30.0)
    assert [s for s, _ in segs] == [0.0, 11.75, 39.75, 79.75, 109.75]
    text = dict(segs)
    assert text[39.75] == "[Chorus]\nHold on hold on to me\nWe are what we want to be"
    assert text[79.75].startswith("[Verse 2]\nMorning comes")
    assert "Walking" not in text[109.75]


def test_segments_move_late_starts_back_and_skip_short_songs():
    lines = timing.align(LYRICS, CHUNKS)
    segs = timing.segments(LYRICS, lines, 125.0, 30.0)
    assert segs[-1][0] == 95.0 and all(s + 30.0 <= 125.0 for s, _ in segs)
    assert timing.segments(LYRICS, lines, 30.0, 30.0) == []  # one crop holds the whole song
    assert timing.segments(LYRICS, [], 150.0, 30.0) == []


def test_a_window_with_no_sung_line_is_instrumental():
    lines = [{"line": 1, "start": 100.0}]
    segs = dict(timing.segments(LYRICS, lines, 200.0, 30.0))
    assert segs[0.0] == timing.INSTRUMENTAL
    assert segs[99.75] == "[Verse 1]\nWalking down the empty road tonight"


# ---- the file
def test_timing_file_round_trip_and_lyrics_change(tmp_path):
    audio = tmp_path / "songs" / "a.wav"
    audio.parent.mkdir()
    audio.write_bytes(b"x")
    assert timing.needs_timing(tmp_path, audio, LYRICS)
    lines = timing.align(LYRICS, CHUNKS)
    path = timing.write_timing(tmp_path, audio, LYRICS, lines, "whisper")
    assert path.parent.name == ".rulz_prep" and path.name.endswith(".timing.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["matched"] == len(lines) and data["sung"] == 8
    assert starts(timing.read_timing(tmp_path, audio, LYRICS.replace("\n", "\r\n"))) == starts(lines)
    assert not timing.needs_timing(tmp_path, audio, LYRICS)
    assert timing.read_timing(tmp_path, audio, LYRICS + "\nOne more line") is None
    assert timing.needs_timing(tmp_path, audio, LYRICS, redo=True)
    assert not timing.needs_timing(tmp_path, audio, "[Instrumental]")
    timing.write_timing(tmp_path, audio, LYRICS, [], "whisper")  # timed, but no match: not asked again
    assert timing.read_timing(tmp_path, audio, LYRICS) == [] and not timing.needs_timing(tmp_path, audio, LYRICS)


# ---- prepare --timing
class FakeWhisper:
    loads = 0

    def __init__(self, path, device):
        FakeWhisper.loads += 1
        self.closed = False

    def chunks(self, wave, sr):
        return list(CHUNKS)

    def close(self):
        self.closed = True


def test_prepare_timing_times_songs_with_lyrics_only(tmp_path, monkeypatch):
    for name, lyrics in (("sung", LYRICS), ("instrumental", "[Instrumental]")):
        (tmp_path / f"{name}.wav").write_bytes(b"x" * 10)
        (tmp_path / f"{name}.lyrics.txt").write_text(lyrics, encoding="utf-8")
    FakeWhisper.loads = 0
    monkeypatch.setattr(prepare, "_WhisperAdapter", FakeWhisper)
    monkeypatch.setattr(prepare, "download_model", lambda repo, cache_dir, patterns=None: "/fake/" + repo)
    monkeypatch.setattr(prepare, "load_audio", lambda path: (np.zeros(16000, dtype=np.float32), 16000))
    options = prepare.PrepOptions(lyrics="none", captions="none", analysis=False, timing=True, device="cpu")
    summary = prepare.run(tmp_path, options)
    assert summary["timing"] == {"timed": 1, "unmatched": 0, "failed": 0} and FakeWhisper.loads == 1
    assert timing.read_timing(tmp_path, tmp_path / "sung.wav", LYRICS)
    assert timing.read_timing(tmp_path, tmp_path / "instrumental.wav", "[Instrumental]") is None
    summary = prepare.run(tmp_path, options)  # nothing left to time: Whisper is not even loaded
    assert summary["timing"]["timed"] == 0 and FakeWhisper.loads == 1


def test_prepare_cli_and_page_args_carry_timing():
    assert "--timing" in webprep.build_args({**webprep.default_form(), "lyrics": False, "captions": False,
                                             "analysis": False, "timing": True})
    with pytest.raises(ValueError, match="lyric timings"):
        webprep.build_args({**webprep.default_form(), "lyrics": False, "captions": False, "analysis": False})
    args = webprep.build_args({**webprep.default_form(), "lyrics": False, "captions": False, "analysis": False,
                               "timing": True, "lyrics_vocals": True})
    assert args[-2:] == ["--lyrics-from", "vocals"]
    from rulzmusic.webui.frame import STATUS

    assert STATUS["timing"][0] == "Timing lyrics"


# ---- the ACE-Step stage
def test_cache_key_changes_only_with_section_crops_on():
    stage, _, _ = cache_stage()
    assert "section_crops" not in stage.cache_settings()  # existing caches stay valid
    stage.settings.section_crops = True
    assert stage.cache_settings()["section_crops"] is True


def test_build_cache_encodes_one_condition_per_section_and_make_example_uses_it():
    stage, tokenizer, _ = cache_stage()
    stage.settings = AceStepSettings(model_dtype="float32", device="cpu", max_seconds=30.0, section_crops=True)
    stage.max_seconds = 30.0
    stage.settings.cache_max_seconds = 240.0
    # 150 s of audio at the codec's 1920 samples per frame: 3750 frames, 25 per second
    item = {"waveform": torch.zeros(2, 1920 * 3750), "caption": "rock", "lyrics": LYRICS,
            "timing": [{"line": t["line"], "start": t["start"]} for t in timing.align(LYRICS, CHUNKS)]}
    cached = stage.build_cache(item)
    assert cached["segment_starts"].tolist() == [0, 294, 994, 1994, 2744]
    assert cached["segment_states"].shape[0] == 5 and cached["segment_states"].shape[1:] == \
        cached["encoder_hidden_states"].shape
    assert cached["segment_lyrics"][2] == "[Chorus]\nHold on hold on to me\nWe are what we want to be"
    assert [c[0] for c in tokenizer.calls[1:]] == [LYRICS] + cached["segment_lyrics"]
    # the loop's random start 1000 snaps to the chorus at 994, with that chorus' condition
    example = stage.make_example(cached, Window(1000, 750, 3750), np.random.default_rng(0), False)
    assert torch.equal(example["latents"], cached["target_latents"][994:1744])
    assert torch.equal(example["encoder_hidden_states"], cached["segment_states"][2])
    # without sections (or a window holding the whole song) the whole song's condition is used, as before
    plain = {k: v for k, v in cached.items() if not k.startswith("segment_")}
    example = stage.make_example(plain, Window(1000, 750, 3750), np.random.default_rng(0), False)
    assert torch.equal(example["latents"], cached["target_latents"][1000:1750])
    assert torch.equal(example["encoder_hidden_states"], cached["encoder_hidden_states"])


def test_no_sections_without_timings_or_with_the_setting_off():
    stage, _, _ = cache_stage()
    item = {"waveform": torch.zeros(2, 1920 * 2000), "caption": "x", "lyrics": LYRICS,
            "timing": [{"line": 1, "start": 12.0}]}
    stage.max_seconds = stage.settings.max_seconds = 30.0
    assert stage.section_windows(item, 2000) == []
    stage.settings.section_crops = True
    assert stage.section_windows({**item, "timing": []}, 2000) == []
    assert stage.section_windows(item, 2000)


def test_encode_dataset_passes_timings_only_with_section_crops(tmp_path):
    from rulzmusic import train as cli
    from test_cli import CliFakeStage

    data = tmp_path / "data"
    data.mkdir()
    (data / "a.wav").write_bytes(b"x")
    (data / "a.lyrics.txt").write_text(LYRICS, encoding="utf-8")
    timing.write_timing(data, data / "a.wav", LYRICS, timing.align(LYRICS, CHUNKS), "whisper")

    class Stage(CliFakeStage):
        crops = False

        def cache_settings(self):
            return {"section_crops": True} if self.crops else {}

        def build_cache(self, item):
            self.items = getattr(self, "items", []) + [item]
            return super().build_cache(item)

    cfg = cli.RunConfig.from_dict({"family": "acestep15", "dataset": str(data), "output_dir": str(tmp_path / "o")})
    stage = Stage()
    cli.encode_dataset(cfg, None, stage)
    assert "timing" not in stage.items[-1]
    stage.crops = True
    cli.encode_dataset(cfg, None, stage)  # the item key changes with the setting: encoded again, with timings
    assert len(stage.items) == 2 and stage.items[-1]["timing"][0] == {"line": 1, "start": 12.0}


def test_train_form_writes_section_crops_only_when_on():
    form = form_defaults(dataset="d", output_root="o")
    assert "section_crops" not in to_config(form)["model"]
    assert to_config({**form, "section_crops": True})["model"]["section_crops"] is True
