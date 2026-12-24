"""Captions and lyrics longer than the text encoders read: the health check's Check notes and the trainer's log."""
from __future__ import annotations

import json
import logging

import numpy as np
import pytest
import soundfile as sf
import torch

from rulzmusic.families.acestep15.settings import MAIN_REPO, TEXT_FOLDER
from rulzmusic.families.stableaudio3.settings import REPOS
from rulzmusic.families.stableaudio3.settings import TEXT_FOLDER as SA3_TEXT_FOLDER
from rulzmusic.prep import health
from rulzmusic.prep.textlength import TextCheck

from test_acestep15_stage import FakeTokenizer, cache_stage

LONG = "warm analog pad " * 90  # 1440 characters, 270 words
LYRICS = "la la la la\n" * 200  # 2400 characters, 800 words


def make_song(folder, name="a", caption="warm pad", lyrics="la", seconds=6):
    folder.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * 44100)) / 44100
    sf.write(str(folder / f"{name}.wav"), np.stack([np.sin(440 * t), np.sin(441 * t)], axis=1) * 0.3, 44100)
    (folder / f"{name}.caption.txt").write_text(caption, encoding="utf-8")
    (folder / f"{name}.lyrics.txt").write_text(lyrics, encoding="utf-8")


def codes(report, name="a.wav"):
    return {i["code"]: i for i in report["songs"][name]["issues"]}


def put_tokenizer(cache, repo, folder):
    """A word-level tokenizer.json in a Hugging Face cache laid out as huggingface_hub writes it."""
    tokenizers = pytest.importorskip("tokenizers")
    repo_dir = cache / ("models--" + repo.replace("/", "--"))
    (repo_dir / "refs").mkdir(parents=True)
    (repo_dir / "refs" / "main").write_text("abc", encoding="utf-8")
    target = repo_dir / "snapshots" / "abc" / folder
    target.mkdir(parents=True)
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel({"<unk>": 0}, unk_token="<unk>"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tok.enable_truncation(16)  # a tokenizer.json may carry truncation: the count must not be cut by it
    tok.save(str(target / "tokenizer.json"))


def test_an_estimate_flags_long_text_and_says_it_is_one(tmp_path):
    data, cache = tmp_path / "data", tmp_path / "hf"
    make_song(data, caption=LONG, lyrics=LYRICS)
    make_song(data, "b", caption="short", lyrics="la")
    report = health.check_folder(data, text=TextCheck(hf_cache_dir=str(cache)))
    got = codes(report)
    assert got["long_caption"]["severity"] == "warn" and "an estimate" in got["long_caption"]["text"]
    assert "256" in got["long_caption"]["text"] and "512" in got["long_lyrics"]["text"]
    assert not {"long_caption", "long_lyrics"} & set(codes(report, "b.wav"))
    assert report["flagged"] >= 1
    stored = (data / health.HEALTH_FILE).read_text(encoding="utf-8")
    assert "long_caption" not in stored and "long_lyrics" not in stored  # never a stored result
    assert not cache.exists()  # nothing is downloaded


def test_text_and_family_changes_are_seen_without_decoding_again(tmp_path):
    data, cache = tmp_path / "data", str(tmp_path / "hf")
    make_song(data, caption="warm pad", lyrics="la")
    ace, sa3 = TextCheck(hf_cache_dir=cache), TextCheck("stableaudio3", hf_cache_dir=cache)
    assert "long_caption" not in codes(health.check_folder(data, text=ace))
    (data / "a.caption.txt").write_text(LONG, encoding="utf-8")
    (data / "a.lyrics.txt").write_text(LYRICS, encoding="utf-8")
    changed = health.check_folder(data, text=ace)
    assert changed["decoded"] == 0 and {"long_caption", "long_lyrics"} <= set(codes(changed))
    other = health.check_folder(data, text=sa3)  # Stable Audio 3 reads no lyrics
    assert other["decoded"] == 0 and "long_caption" in codes(other) and "long_lyrics" not in codes(other)


def test_the_cached_tokenizer_is_used_when_it_is_there(tmp_path):
    data, cache = tmp_path / "data", tmp_path / "hf"
    put_tokenizer(cache, MAIN_REPO, TEXT_FOLDER)
    put_tokenizer(cache, REPOS["small-music-base"], SA3_TEXT_FOLDER)
    make_song(data, caption=LONG, lyrics=LYRICS)
    got = codes(health.check_folder(data, text=TextCheck(hf_cache_dir=str(cache))))
    assert "estimate" not in got["long_caption"]["text"] + got["long_lyrics"]["text"]
    assert "800 tokens" in got["long_lyrics"]["text"]  # one per word, past the file's own truncation
    sa3 = TextCheck("stableaudio3", variant="medium-base", hf_cache_dir=str(cache))  # any variant's tokenizer serves
    assert sa3.count(LONG) == (270, True)


def test_instrumental_runs_and_section_crops_change_the_lyric_check(tmp_path):
    data, cache = tmp_path / "data", str(tmp_path / "hf")
    make_song(data, lyrics=LYRICS, seconds=12)
    check = TextCheck(hf_cache_dir=cache, audio_source="instrumental")
    assert "long_lyrics" not in codes(health.check_folder(data, text=check))
    # section crops with no timings: the whole lyrics go with every crop, so they are checked
    crops = TextCheck(hf_cache_dir=cache, section_crops=True, max_seconds=5)
    assert "long_lyrics" in codes(health.check_folder(data, text=crops))
    # with timings only the lines of a crop's window are encoded for it
    from rulzmusic.prep import timing

    lyrics = "\n".join(f"line number {i} of the song" for i in range(200))
    (data / "a.lyrics.txt").write_text(lyrics, encoding="utf-8")
    store = timing.timing_path(data, data / "a.wav")
    store.parent.mkdir(parents=True, exist_ok=True)
    lines = [{"line": i, "start": i * 0.05} for i in range(200)]  # 100 lines in every 5 s
    store.write_text(json.dumps({"version": timing.VERSION, "lyrics_sha256": timing.lyrics_hash(lyrics),
                                 "lines": lines}), encoding="utf-8")
    issue = codes(health.check_folder(data, text=crops))["long_lyrics"]
    assert "section crop at" in issue["text"]
    short = [{"line": i, "start": i * 1.0} for i in range(12)]  # a few lines in a window: all of them fit
    store.write_text(json.dumps({"version": timing.VERSION, "lyrics_sha256": timing.lyrics_hash(lyrics),
                                 "lines": short}), encoding="utf-8")
    assert "long_lyrics" not in codes(health.check_folder(data, text=crops))


class Countable(FakeTokenizer):
    """FakeTokenizer that, like a real one, also gives every id when asked not to cut."""

    def __call__(self, text, padding, max_length, truncation, return_tensors):
        if not truncation:
            return {"input_ids": list(text.encode("utf-8"))}
        return super().__call__(text, padding, max_length, truncation, return_tensors)


def test_encoding_logs_a_warning_when_it_cuts_and_encodes_the_same(caplog):
    stage, _, _ = cache_stage()
    stage._tokenizer = Countable()
    item = {"waveform": torch.zeros(2, 1920 * 10), "caption": "c" * 300, "lyrics": "l" * 600, "duration": 7,
            "song_name": "dir/long.wav"}
    with caplog.at_level(logging.WARNING, logger="rulzmusic"):
        stage.build_cache(item)
    text = caplog.text
    assert "the caption prompt of dir/long.wav" in text and "first 256" in text
    assert "the lyrics of dir/long.wav: 600 tokens" in text and "first 512" in text
    assert [limit for _, limit in stage._tokenizer.calls] == [256, 512]  # what is encoded did not change
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="rulzmusic"):
        stage.build_cache({**item, "caption": "c", "lyrics": "l" * 512})  # exactly full is not cut
    assert caplog.text == ""


def test_the_dataset_page_checks_against_the_chosen_family():
    from rulzmusic.webui import dataset

    check = dataset.health_text_check({"family": "stableaudio3", "variant": "medium-base"}, "x")
    assert check.family == "stableaudio3" and check.hf_cache_dir == "x"
    assert dataset.health_text_check({}).family == "acestep15"
    assert dataset.health_text_check({"family": "yue2"}) is None


def test_the_length_check_and_the_workflow_need_no_torch(tmp_path):
    from test_webui_without_torch import run

    make_song(tmp_path / "data", caption=LONG, lyrics=LYRICS)
    job = tmp_path / "run" / "tryit" / "job"
    job.mkdir(parents=True)
    header = json.dumps({"__metadata__": {"rulzmusic_steps": "5"}}).encode("utf-8")
    (tmp_path / "run" / "r.safetensors").write_bytes(len(header).to_bytes(8, "little") + header)
    (tmp_path / "run" / "run_config.json").write_text(json.dumps(
        {"family": "acestep15", "dataset": str(tmp_path / "data"), "output_dir": "-", "name": "r"}), encoding="utf-8")
    (tmp_path / "run" / "status.json").write_text(json.dumps({"exports": {"lora": "r.safetensors"}}), encoding="utf-8")
    (job / "status.json").write_text(json.dumps({"step": 5}), encoding="utf-8")
    (job / "request.json").write_text(json.dumps({"run": "r", "prompts": [{"caption": "x"}]}), encoding="utf-8")
    run(f"""
from rulzmusic.prep import health, textlength
for family in textlength.FAMILIES:
    got = health.check_folder({str(tmp_path / "data")!r}, text=textlength.TextCheck(family, hf_cache_dir="hf"))
    assert any(i["code"] == "long_caption" for i in got["songs"]["a.wav"]["issues"])
clean("health")
from rulzmusic.webui import tryit_page
path, lora = tryit_page.workflow_at({str(job)!r}, 0.5)
assert lora.name == "r.safetensors" and path.is_file()
clean("workflow")
""", tmp_path)
