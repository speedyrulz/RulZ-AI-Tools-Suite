"""ACE-Step's Omni models with a fake processor and model: the answer parser, windowing of long songs, the prompts."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import conftest  # noqa: F401  (sets up sys.path and hides the GPU)
from rulzmusic.prep import omni
from rulzmusic.prep.omni import (AceStepCaptioner, AceStepTranscriber, clean_caption, has_words, join_transcripts,
                                 middle_window, parse_transcript, window_bounds)

NORMAL = """# Languages
en

# Lyrics
[Intro - Acoustic Guitar]

[Verse 1]
Walking down the empty street tonight
Stars are shining oh so bright

[Chorus]
This is where we belong
Singing our favorite song
"""


@pytest.fixture(autouse=True)
def fake_collapse(monkeypatch):
    """The real `sections.collapse_loops` belongs to another module; a faithful stand-in keeps these tests local:
    consecutive identical lines are reduced to one."""
    def collapse(text: str) -> str:
        out: list[str] = []
        for line in text.split("\n"):
            if out and line.strip() and line.strip() == out[-1].strip():
                continue
            out.append(line)
        return "\n".join(out)

    monkeypatch.setattr(omni, "_collapse_loops", collapse)


def test_parse_normal_answer():
    parsed = parse_transcript(NORMAL)
    assert parsed["language"] == "en"
    assert parsed["lyrics"].startswith("[Intro - Acoustic Guitar]")
    assert "[Chorus]\nThis is where we belong" in parsed["lyrics"]
    assert "# Lyrics" not in parsed["lyrics"] and "# Languages" not in parsed["lyrics"]


def test_parse_without_language_header():
    parsed = parse_transcript("# Lyrics\n[Verse 1]\nHello there\nGeneral Kenobi")
    assert parsed["language"] is None
    assert parsed["lyrics"] == "[Verse 1]\nHello there\nGeneral Kenobi"


def test_parse_without_any_header_and_with_chatter():
    parsed = parse_transcript("Sure, here is the transcription:\n```\n[Verse]\nla la land\n```")
    assert parsed["language"] is None
    assert parsed["lyrics"] == "[Verse]\nla la land"


def test_parse_language_header_without_lyrics_header():
    parsed = parse_transcript("# Languages\nzh\n\n[Verse 1]\n你好世界")
    assert parsed["language"] == "zh"
    assert parsed["lyrics"] == "[Verse 1]\n你好世界"


def test_parse_language_on_the_header_line_and_region_codes():
    assert parse_transcript("# Languages: ja\n# Lyrics\nこんにちは")["language"] == "ja"
    assert parse_transcript("# Languages\npt_br\n# Lyrics\nolá")["language"] == "pt-BR"
    assert parse_transcript("# Languages\nnone\n# Lyrics\n[Instrumental]")["language"] is None


def test_parse_instrumental_only():
    for text in ("# Languages\nen\n\n# Lyrics\n[Instrumental]", "# Lyrics\n[Intro]\n\n[Guitar Interlude]", "", "  \n"):
        assert parse_transcript(text)["lyrics"] == "[Instrumental]"
    assert not has_words("[Intro]\n[Outro]") and has_words("[Verse]\nhey")


def test_parse_collapses_repeated_loop_lines():
    looped = "# Languages\nen\n\n# Lyrics\n[Verse 1]\n" + "I love you\n" * 40 + "[Outro]\nBye"
    parsed = parse_transcript(looped)
    assert parsed["lyrics"].count("I love you") == 1
    assert parsed["lyrics"].endswith("[Outro]\nBye")
    assert parse_transcript(looped, collapse=False)["lyrics"].count("I love you") == 40


def test_parse_keeps_unix_line_endings():
    assert "\r" not in parse_transcript("# Lyrics\r\n[Verse]\r\nhello\r\n")["lyrics"]


def test_clean_caption_strips_fences_and_roles():
    assert clean_caption("assistant\n```\nA warm, slow song.\n\n\n\nVocals enter late.\n```\n") == \
        "A warm, slow song.\n\nVocals enter late."


# ---- windows
def test_window_bounds_short_song_is_one_window():
    assert window_bounds(np.zeros(16000 * 200, dtype=np.float32), 16000) == [(0, 16000 * 200)]


def test_window_bounds_cover_the_song_and_cut_at_the_quietest_point():
    sr = 1000
    wave = np.ones(sr * 500, dtype=np.float32)
    wave[sr * 236:sr * 236 + 50] = 0.0  # silence 4 s before the nominal cut at 240 s
    bounds = window_bounds(wave, sr)
    assert bounds[0][0] == 0 and bounds[-1][1] == len(wave)
    assert all(b[0] == a[1] for a, b in zip(bounds, bounds[1:]))  # contiguous
    assert all(e - s <= 240 * sr for s, e in bounds)
    assert abs(bounds[0][1] - (sr * 236 + 25)) <= 50  # moved into the gap


def test_window_bounds_never_exceed_the_processor_limit():
    sr = 100
    bounds = window_bounds(np.random.default_rng(0).standard_normal(sr * 1000).astype(np.float32), sr)
    assert len(bounds) == 5 and all(e - s <= omni.MAX_WINDOW_SECONDS * sr for s, e in bounds)
    assert omni.MAX_WINDOW_SECONDS < omni.PROCESSOR_LIMIT_SECONDS


def test_middle_window():
    w = np.arange(1000, dtype=np.float32)
    assert middle_window(w, 1, max_seconds=100)[0] == 450 and len(middle_window(w, 1, max_seconds=100)) == 100
    assert middle_window(w, 1, max_seconds=5000) is w


def test_to_mono_and_resample_identity():
    stereo = np.stack([np.ones(100), np.zeros(100)], axis=1)
    assert np.allclose(omni.to_mono(stereo), 0.5)
    assert np.allclose(omni.to_mono(stereo.T), 0.5)
    w = np.ones(64, dtype=np.float32)
    assert omni.resample(w, 16000, 16000).shape == (64,)


def test_resample_changes_length_by_the_rate_ratio():
    out = omni.resample(np.sin(np.linspace(0, 400, 44100)).astype(np.float32), 44100, 16000)
    assert out.dtype == np.float32 and abs(len(out) - 16000) < 400


# ---- fake model
class FakeInputs(dict):
    def to(self, device):
        return self


class FakeProcessor:
    feature_extractor = SimpleNamespace(sampling_rate=16000)

    def __init__(self):
        self.chat_calls, self.audio_lengths = [], []

    def apply_chat_template(self, conversation, add_generation_prompt, tokenize):
        assert add_generation_prompt and not tokenize
        self.chat_calls.append(conversation)
        return "PROMPT"

    def __call__(self, text, audio, sampling_rate, return_tensors, padding):
        self.audio_lengths.append(len(audio[0]))
        assert sampling_rate == 16000 and text == "PROMPT"
        return FakeInputs(input_ids=torch.zeros(1, 4, dtype=torch.long), input_features=torch.zeros(1, 3))

    def batch_decode(self, generated, skip_special_tokens):
        assert skip_special_tokens
        return [self.answers.pop(0)]


class FakeModel:
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self):
        self.kwargs = []

    def generate(self, **kwargs):
        self.kwargs.append(kwargs)
        return torch.zeros(1, 9, dtype=torch.long)


def make(cls, answers):
    processor, model = FakeProcessor(), FakeModel()
    processor.answers = list(answers)
    return cls("repo/path", "cpu", "bf16", loader=lambda *a: (processor, model)), processor, model


def test_transcriber_asks_with_the_card_prompt_and_greedy_decoding():
    tr, processor, model = make(AceStepTranscriber, [NORMAL])
    out = tr.transcribe(np.zeros(16000 * 30, dtype=np.float32), 16000)
    assert out["language"] == "en" and "[Verse 1]" in out["lyrics"]
    content = processor.chat_calls[0][0]["content"]
    assert content[0] == {"type": "text", "text": "*Task* Transcribe this audio in detail"}  # task first, then audio
    assert content[1]["type"] == "audio"
    assert model.kwargs[0]["do_sample"] is False and model.kwargs[0]["max_new_tokens"] == omni.TRANSCRIBE_MAX_NEW_TOKENS
    assert processor.audio_lengths == [16000 * 30]


def test_transcriber_resamples_to_the_processor_rate():
    tr, processor, _ = make(AceStepTranscriber, [NORMAL])
    tr.transcribe(np.zeros(44100 * 10, dtype=np.float32), 44100)
    assert abs(processor.audio_lengths[0] - 16000 * 10) < 400


def test_long_song_is_transcribed_in_windows_and_joined():
    answers = ["# Languages\nen\n\n# Lyrics\n[Verse 1]\nfirst half line", "# Languages\nen\n\n# Lyrics\n[Verse 2]\nsecond half line"]
    tr, processor, model = make(AceStepTranscriber, answers)
    out = tr.transcribe(np.random.default_rng(1).standard_normal(16000 * 300).astype(np.float32) * 0.1, 16000)
    assert len(model.kwargs) == 2 and all(n <= 16000 * 240 for n in processor.audio_lengths)
    assert sum(processor.audio_lengths) == 16000 * 300  # nothing dropped
    assert out["lyrics"] == "[Verse 1]\nfirst half line\n\n[Verse 2]\nsecond half line"
    assert out["language"] == "en" and out["text"].count("---") == 1


def test_join_transcripts_instrumental_windows_and_loops():
    parsed = [parse_transcript("# Lyrics\n[Intro]"), parse_transcript("# Languages\nfr\n# Lyrics\n[Verse]\nsalut")]
    out = join_transcripts(["a", "b"], parsed)
    assert out["language"] == "fr" and out["lyrics"] == "[Verse]\nsalut"
    assert join_transcripts(["a"], [parse_transcript("# Lyrics\n[Intro]")])["lyrics"] == "[Instrumental]"


def test_captioner_uses_the_card_prompt_and_a_middle_window_for_long_songs():
    cap, processor, model = make(AceStepCaptioner, ["A mellow song with piano.\n"])
    wave = np.random.default_rng(2).standard_normal(16000 * 400).astype(np.float32) * 0.1
    assert cap.caption(wave, 16000) == "A mellow song with piano."
    assert processor.chat_calls[0][0]["content"][0]["text"] == "*Task* Describe this audio in detail"
    assert processor.audio_lengths == [int(omni.MAX_WINDOW_SECONDS * 16000)]
    assert model.kwargs[0]["max_new_tokens"] == omni.CAPTION_MAX_NEW_TOKENS


def test_close_drops_the_model_and_asking_afterwards_fails():
    tr, _, _ = make(AceStepTranscriber, [NORMAL])
    tr.close()
    assert tr.model is None and tr.processor is None
    with pytest.raises(RuntimeError, match="closed"):
        tr.transcribe(np.zeros(16000, dtype=np.float32), 16000)


def test_bad_precision_and_quantization_config():
    with pytest.raises(ValueError, match="precision"):
        AceStepTranscriber("x", "cpu", "int3", loader=lambda *a: (None, None))
    assert omni.quantization_config("bf16") is None
    with pytest.raises(ValueError):
        omni.quantization_config("int3")
    cfg = omni.quantization_config("nf4")
    assert cfg.load_in_4bit and cfg.bnb_4bit_quant_type == "nf4"


def test_nf4_refuses_the_cpu():
    with pytest.raises(ValueError, match="CUDA"):
        omni.load_omni("x", "cpu", "nf4")


class LoopingModel(FakeModel):
    """Answers that use up the token limit unless the call blocks repeats (`loops_on_retry` makes the retry loop too)."""

    def __init__(self, loops_on_retry=False):
        super().__init__()
        self.loops_on_retry = loops_on_retry

    def generate(self, **kwargs):
        self.kwargs.append(kwargs)
        loops = "no_repeat_ngram_size" not in kwargs or self.loops_on_retry
        return torch.zeros(1, 4 + (kwargs["max_new_tokens"] if loops else 5), dtype=torch.long)


def make_looping(answers, loops_on_retry=False):
    processor, model = FakeProcessor(), LoopingModel(loops_on_retry)
    processor.answers = list(answers)
    return AceStepTranscriber("repo/path", "cpu", "bf16", loader=lambda *a: (processor, model)), model


def test_a_looping_transcript_is_asked_again_without_repeats():
    tr, model = make_looping(["# Languages\nen\n\n# Lyrics\n[Intro]\n(Doo do do do do do", NORMAL])
    out = tr.transcribe(np.zeros(16000 * 30, dtype=np.float32), 16000)
    assert len(model.kwargs) == 2 and "no_repeat_ngram_size" not in model.kwargs[0]
    assert model.kwargs[1]["no_repeat_ngram_size"] == omni.RETRY_NO_REPEAT_NGRAM
    assert model.kwargs[1]["do_sample"] is False
    assert "[Verse 1]" in out["lyrics"]


def test_a_retry_that_loops_too_keeps_the_first_answer():
    tr, model = make_looping(["# Languages\nen\n\n# Lyrics\n[Verse 1]\nfirst answer", "# Lyrics\n[Verse]\nsecond"],
                             loops_on_retry=True)
    out = tr.transcribe(np.zeros(16000 * 30, dtype=np.float32), 16000)
    assert len(model.kwargs) == 2 and out["lyrics"] == "[Verse 1]\nfirst answer"


def test_a_loop_at_the_end_keeps_the_first_answer():
    """The loop began late: collapsing it left most of the lyrics, and a retry that varies the loop is not better."""
    first = "# Languages\nen\n\n# Lyrics\n[Verse 1]\nnow that i have found you\ni am okay\n[Outro]\n(Aaah aaah aaah aaah)"
    retry = first.replace("(Aaah aaah aaah aaah)", "(Aaa han)\n(Aaa gan)\n(Aaa tan)\n(Aaa god)")
    tr, model = make_looping([first, retry])
    out = tr.transcribe(np.zeros(16000 * 30, dtype=np.float32), 16000)
    assert len(model.kwargs) == 2 and "han" not in out["lyrics"] and "found you" in out["lyrics"]


def test_word_count_skips_section_tags():
    assert omni.word_count("[Verse 1]\nnow that I've\n[Chorus - Piano]\nfound you") == 5
    assert omni.word_count("[Instrumental]") == 0


def test_an_answer_within_the_limit_is_not_asked_again():
    tr, processor, model = make(AceStepTranscriber, [NORMAL])
    tr.transcribe(np.zeros(16000 * 30, dtype=np.float32), 16000)
    assert len(model.kwargs) == 1 and tr.hit_limit is False
