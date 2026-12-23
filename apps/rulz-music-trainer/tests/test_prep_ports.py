# Adapted from ComfyUI-YuE2-Trainer yue2_trainer/sidecars.py (Apache-2.0, same author)
import numpy as np
import pytest
import torch

from rulzmusic import __version__
from rulzmusic.prep import analysis, lrclib, sections
from rulzmusic.prep.whisper import WhisperTranscriber


def test_metadata_and_match(tmp_path):
    path = tmp_path / "01 - Daft Punk - Get Lucky (Official Audio).mp3"
    assert lrclib.file_metadata(path)["title"] == "Get Lucky"
    assert lrclib.parse_stem("Artist_-_Title") == ("Artist", "Title")
    assert lrclib.parse_stem("my_demo_take3") == (None, "my demo take3")
    assert lrclib.match_score("今晚不眠 快乐无限", "今晚不灭快乐无限") > .7
    assert lrclib.match_score("hello world", "") == 0


def test_fetch(monkeypatch):
    hit = {"plainLyrics": " words ", "duration": 100, "trackName": "Song", "artistName": "Artist"}
    calls = []
    def fake(url, params, headers, timeout):
        calls.append((url, headers, timeout))
        return hit if url.endswith("get") else [hit]
    monkeypatch.setattr(lrclib, "_get", fake)
    assert lrclib.fetch("Artist", "Song", 100)["lyrics"] == "words"
    assert calls[0][1] == {"User-Agent": f"RulZ-Music-Trainer/{__version__}"}
    assert lrclib.fetch(None, "Song", 102)["title"] == "Song"
    assert lrclib.fetch(None, "Song", 104) is None
    def fail(*args):
        raise OSError("offline")
    monkeypatch.setattr(lrclib, "_get", fail)
    with pytest.raises(OSError):  # a failed lookup is not "no match": the prepare job notes the difference
        lrclib.fetch(None, "Song", 100)


def test_sections():
    chunks = [(0, 2, "walking down the road"), (2, 4, "thinking of you"),
              (8, 10, "hold on tonight"), (10, 12, "hold on till the light"),
              (20, 22, "another day is gone"), (22, 24, "and i carry on"),
              (30, 32, "hold on tonight"), (32, 34, "hold on till the light")]
    out = sections.heuristic_sections(chunks)
    assert out.count("[Chorus]") == 2 and out.count("[Verse]") == 2
    assert sections.heuristic_sections([]) == ""
    assert sections.heuristic_sections([(15, 17, "late start")]).startswith("[Intro]")
    assert sections.plain_to_sections("a\nb\n\nx\ny\n\nc\nd\n\nx\ny").count("[Chorus]") == 2
    assert sections.collapse_loops("my heart, my heart, my heart") == "my heart"
    kept, dropped = sections.clean_segments([(0, 1, "编曲 李宗盛"), (1, 2, "real line")])
    assert dropped == 1 and kept[0][2] == "real line"


def test_whisper_fake():
    class Tokenizer:
        def decode(self, ids, **kwargs):
            return "<|en|>" if not kwargs else "<|0.00|>Hello world.<|2.00|>"
    class Processor:
        tokenizer = Tokenizer()
        def __call__(self, pieces, **kwargs):
            class Features:
                input_features = torch.zeros((len(pieces), 1))
            return Features()
    class Model:
        def detect_language(self, features):
            return torch.tensor([1])
        def generate(self, features, **kwargs):
            return torch.ones((len(features), 1), dtype=torch.long)
    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
    transcriber.device, transcriber.dtype = torch.device("cpu"), torch.float32
    transcriber.model, transcriber.processor = Model(), Processor()
    result = transcriber.transcribe(np.ones(31 * 16000, dtype=np.float32))
    assert result["language"] == "en" and result["chunks"][1][0] == 30
    assert result["text"] == "Hello world\nHello world"
    transcriber.close()
    assert transcriber.model is None


@pytest.mark.parametrize("notes, expected", [([220, 261.63, 329.63], "A minor"),
                                             ([185, 233.08, 277.18], "F# major")])
def test_keyscale(notes, expected):
    pytest.importorskip("librosa")
    sr = 22050
    t = np.arange(sr * 5) / sr
    wave = sum(np.sin(2 * np.pi * freq * t) for freq in notes).astype(np.float32)
    assert analysis.keyscale(wave, sr) == expected


@pytest.mark.parametrize("tempo", [90, 128])
def test_bpm_with_fake_tracker(monkeypatch, tempo):
    sr = 22050
    wave = np.zeros(sr * 12, dtype=np.float32)
    positions = np.arange(0, len(wave) / sr, 60 / tempo)
    wave[(positions * sr).astype(int)] = 1
    monkeypatch.setattr(analysis, "_tracker", lambda: lambda samples, rate: (positions, []))
    assert analysis.bpm(wave, sr) == pytest.approx(tempo, rel=.02)
