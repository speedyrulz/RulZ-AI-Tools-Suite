"""rulzmusic.scores clap / lyrics / aesthetics: the maths, the WER helpers and the model wrappers on fakes and tiny
random modules (CPU, no downloads)."""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from rulzmusic import prepare
from rulzmusic.prep import duplicates
from rulzmusic.scores import aesthetics, clap, lyrics

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


# ---------------------------------------------------------------- CLAP maths

def test_song_vector_is_unit_mean_of_centred_unit_windows():
    ref = unit([1, 0, 0, 0])
    windows = unit([[1, 1, 0, 0], [1, 0, 1, 0]])
    expected = unit(np.mean(unit(windows - ref), axis=0))
    got = clap.song_vector(windows, ref)
    assert np.allclose(got, expected, atol=1e-6)
    assert np.linalg.norm(got) == pytest.approx(1.0, abs=1e-6)
    # a single vector counts as one window; the reference is not needed to be unit
    assert np.allclose(clap.song_vector(windows[0], ref * 3), unit(unit(windows[0]) - ref), atol=1e-6)


def test_song_vector_uses_the_shipped_reference_by_default():
    dim = len(duplicates.reference())
    rng = np.random.RandomState(0)
    windows = unit(rng.randn(3, dim))
    assert np.allclose(clap.song_vector(windows), clap.song_vector(windows, duplicates.reference()))


def test_style_similarity_against_a_set():
    ref = unit([0, 0, 0, 1])
    a = unit([[1, 0.1, 0, 0.2]])
    b = unit([[0.1, 1, 0, 0.2]])
    vectors = [clap.song_vector(a, ref), clap.song_vector(b, ref)]
    target = unit(np.mean(vectors, axis=0))
    assert clap.style_similarity(a, vectors, ref) == pytest.approx(float(vectors[0] @ target), abs=1e-6)
    assert clap.style_similarity(a, [vectors[0]], ref) == pytest.approx(1.0, abs=1e-6)
    far = unit([[0, 0, 1, 0.2]])
    assert clap.style_similarity(far, vectors, ref) < clap.style_similarity(a, vectors, ref)
    with pytest.raises(ValueError):
        clap.style_similarity(a, [], ref)


def test_prompt_match_uses_the_uncentred_mean():
    windows = unit([[1, 0, 0], [0, 1, 0]])
    text = np.array([2.0, 2.0, 0.0], dtype=np.float32)  # not unit: the function normalises it
    assert clap.prompt_match(windows, text) == pytest.approx(1.0, abs=1e-6)
    assert clap.prompt_match(windows, [0, 0, 1]) == pytest.approx(0.0, abs=1e-6)
    assert clap.prompt_match(windows[:1], text) == pytest.approx(float(unit([1, 0, 0]) @ unit([1, 1, 0])), abs=1e-6)


# ---------------------------------------------------------------- WER helpers

def test_normalise_words_drops_tags_punctuation_and_splits_cjk():
    assert lyrics.normalise_words("[Verse 1]\nDon't STOP, believin'!\n[Chorus]\nHold on") == [
        "dont", "stop", "believin", "hold", "on"]
    assert lyrics.normalise_words("") == [] and lyrics.normalise_words("[Instrumental]") == []
    assert lyrics.normalise_words("你好 world") == ["你", "好", "world"]
    assert lyrics.words is lyrics.normalise_words


def test_wer_values():
    assert lyrics.wer("a b c d", "a b c d") == 0.0
    assert lyrics.wer("a b c d", "a x c") == pytest.approx(2 / 4)  # one substitution, one deletion
    assert lyrics.wer("[Verse] Hello, World", "hello world extra") == pytest.approx(1 / 2)
    assert lyrics.wer("", "") == 0.0 and lyrics.wer("", "words") == 1.0
    assert lyrics.edit_distance(list("kitten"), list("sitting")) == 3
    assert lyrics.rate(1, 4) == 0.25


def test_eval_lyrics_tool_uses_the_moved_helpers():
    sys.path.insert(0, str(TOOLS))
    try:
        import eval_lyrics as ev
    finally:
        sys.path.remove(str(TOOLS))
    assert ev.words is lyrics.normalise_words and ev.normalize is lyrics.normalize
    assert ev.edit_distance is lyrics.edit_distance and ev.rate is lyrics.rate
    assert ev.score("a b c", "a b")["wer"] == pytest.approx(lyrics.wer("a b c", "a b"))


# ---------------------------------------------------------------- ClapScorer on a fake embedder

class FakeEmbedder:
    def __init__(self, model_path, device):
        self.model_path, self.device = model_path, device
        self.model = torch.nn.Linear(3, 3)
        self.calls = []
        self.processor = self

    def __call__(self, text=None, return_tensors=None, padding=None, truncation=None, max_length=None):
        self.calls.append((list(text), return_tensors, padding))
        return {"input_ids": torch.ones(len(text), 3)}

    def embed(self, wave, sr, batch=8):
        return unit(np.ones((2, 3)))

    def close(self):
        self.model = None
        self.processor = None


def test_clap_scorer_texts_accept_tensor_and_output_object(monkeypatch):
    monkeypatch.setattr(duplicates, "ClapEmbedder", FakeEmbedder)
    scorer = clap.ClapScorer("model-dir", "cpu")
    embedder = scorer.embedder
    assert embedder.model_path == "model-dir"
    # transformers 4: a tensor; transformers 5: an object with pooler_output
    embedder.model.get_text_features = lambda **kw: torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 2.0]])
    out = scorer.texts(["a song", "another"])
    assert out.shape == (2, 3) and np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)
    assert embedder.calls[-1] == (["a song", "another"], "pt", True)
    embedder.model.get_text_features = lambda **kw: types.SimpleNamespace(
        pooler_output=torch.tensor([[0.0, 5.0, 0.0]]), last_hidden_state=None)
    assert np.allclose(scorer.texts(["x"]), [[0.0, 1.0, 0.0]])
    assert scorer.windows(np.zeros(10, dtype=np.float32), 48000).shape == (2, 3)


def test_clap_scorer_cuts_a_caption_that_is_longer_than_the_text_model_reads(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import (ClapConfig, ClapFeatureExtractor, ClapModel, ClapProcessor, PreTrainedTokenizerFast)

    words = Tokenizer(models.WordLevel({"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "piano": 4}, unk_token="<unk>"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    words.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=words, bos_token="<s>", eos_token="</s>", pad_token="<pad>",
                                        unk_token="<unk>")
    small = {"num_hidden_layers": 1, "hidden_size": 8, "num_attention_heads": 2, "intermediate_size": 8}
    config = ClapConfig(text_config={**small, "vocab_size": 5, "max_position_embeddings": 514},
                        audio_config={"depths": [1], "num_attention_heads": [2], "patch_embeds_hidden_size": 8,
                                      "hidden_size": 8, "num_hidden_layers": 1}, projection_dim=8)
    torch.manual_seed(0)
    scorer = object.__new__(clap.ClapScorer)
    scorer.device = "cpu"
    scorer.embedder = types.SimpleNamespace(model=ClapModel(config).eval(),
                                            processor=ClapProcessor(ClapFeatureExtractor(), tokenizer))
    long = "piano " * 600  # 602 tokens; it raised an index error, and the probe lost all its CLAP scores
    out = scorer.texts([long, "piano"])
    assert out.shape == (2, 8) and np.isfinite(out).all()
    assert np.allclose(out[0], scorer.texts(["piano " * 510])[0], atol=1e-5)  # exactly the part that fits


def test_clap_scorer_to_moves_the_model_and_close_releases_it(monkeypatch):
    monkeypatch.setattr(duplicates, "ClapEmbedder", FakeEmbedder)
    scorer = clap.ClapScorer("model-dir", "cpu")
    model = scorer.embedder.model
    scorer.to("meta")  # a device that can be told apart from the CPU
    assert next(model.parameters()).device.type == "meta"
    assert scorer.device == "meta" and scorer.embedder.device == "meta"
    scorer.close()
    assert scorer.embedder is None
    for call in (lambda: scorer.texts(["x"]), lambda: scorer.windows(np.zeros(4), 48000), lambda: scorer.to("cpu")):
        with pytest.raises(RuntimeError):
            call()
    scorer.close()  # closing twice is fine


def test_clap_scorer_to_keeps_working_after_moving_back(monkeypatch):
    monkeypatch.setattr(duplicates, "ClapEmbedder", FakeEmbedder)
    scorer = clap.ClapScorer("model-dir", "cpu")
    moves = []
    original = scorer.embedder.model.to
    scorer.embedder.model.to = lambda device, *a, **k: (moves.append(device), original(device, *a, **k))[1]
    scorer.embedder.model.get_text_features = lambda **kw: torch.eye(3)[:1]
    scorer.to("cpu")
    scorer.to("cpu")
    assert moves == ["cpu", "cpu"]
    assert scorer.texts(["x"]).shape == (1, 3)


# ---------------------------------------------------------------- LyricScorer on a fake transcriber

class FakeTranscriber:
    def __init__(self, model, device):
        self.model_path, self.device = model, device
        self.dtype = torch.float32
        self.model = torch.nn.Linear(2, 2)
        self.heard = []
        self.text = "hello world"
        self.closed = False

    def transcribe(self, wave16k, language=None, batch_size=8):
        self.heard.append(len(wave16k))
        return {"text": self.text, "language": "en", "chunks": []}

    def close(self):
        self.closed = True
        self.model = None


@pytest.fixture
def lyric_scorer(monkeypatch):
    from rulzmusic.prep import whisper

    seen = {}

    def fake_download(repo, cache_dir, patterns=None):
        seen.update(repo=repo, cache_dir=cache_dir)
        return "whisper-dir"

    monkeypatch.setattr(prepare, "download_model", fake_download)
    monkeypatch.setattr(whisper, "WhisperTranscriber", FakeTranscriber)
    scorer = lyrics.LyricScorer("cpu", "cache-dir")
    scorer.seen = seen
    return scorer


def test_lyric_scorer_scores_and_is_none_safe(lyric_scorer):
    assert lyric_scorer.seen == {"repo": "openai/whisper-large-v3", "cache_dir": "cache-dir"}
    assert lyric_scorer.transcriber.model_path == "whisper-dir"
    wave = np.zeros(32000, dtype=np.float32)
    out = lyric_scorer.score(wave, 16000, "[Verse]\nHello, world")
    assert out == {"wer": 0.0, "transcript": "hello world"}
    out = lyric_scorer.score(np.zeros(8000, dtype=np.float32), 8000, "hello there world")
    assert out["wer"] == pytest.approx(1 / 3)
    assert lyric_scorer.transcriber.heard == [32000, 16000]  # resampled to 16 kHz
    for expected in ("", "[Instrumental]", "  "):
        assert lyric_scorer.score(wave, 16000, expected) == {"wer": None, "transcript": "hello world"}


def test_lyric_scorer_to_and_close(lyric_scorer):
    transcriber = lyric_scorer.transcriber
    model = transcriber.model
    lyric_scorer.to("cpu")
    assert transcriber.device == torch.device("cpu") and transcriber.dtype == torch.float32
    lyric_scorer.to("meta")
    assert next(model.parameters()).device.type == "meta" and lyric_scorer.device == "meta"
    lyric_scorer.close()
    assert transcriber.closed and lyric_scorer.transcriber is None
    with pytest.raises(RuntimeError):
        lyric_scorer.score(np.zeros(16000, dtype=np.float32), 16000, "x")
    with pytest.raises(RuntimeError):
        lyric_scorer.to("cpu")
    lyric_scorer.close()


# ---------------------------------------------------------------- aesthetics

def tiny_audio_cfg():
    from rulzmusic.scores.vendor.audiobox.aes import DEFAULT_AUDIO_CFG
    from rulzmusic.scores.vendor.audiobox.wavlm import WavLMConfig

    values = dict(DEFAULT_AUDIO_CFG.__dict__)
    values.update(encoder_layers=2, encoder_embed_dim=16, encoder_ffn_embed_dim=32, encoder_attention_heads=2,
                  conv_feature_layers="[(8,10,5)] + [(8,3,2)] * 4 + [(8,2,2)] * 2", conv_pos=8, conv_pos_groups=2,
                  num_buckets=16, max_distance=32)
    return WavLMConfig(values)


CONFIG = {"normalize_embed": True, "nth_layer": 3, "output_dim": 1, "precision": "32", "proj_act_fn": "gelu",
          "proj_dropout": 0.0, "proj_ln": True, "proj_num_layer": 2, "use_weighted_layer_sum": True,
          "target_transform": {"CE": {"mean": 5.0, "std": 2.0}, "CU": {"mean": 6.0, "std": 1.0},
                               "PC": {"mean": 3.0, "std": 1.5}, "PQ": {"mean": 7.0, "std": 0.5}}}


@pytest.fixture
def tiny_repo(tmp_path, monkeypatch):
    """A folder laid out like the HF repo (config.json + model.safetensors) holding a tiny random model."""
    from safetensors.torch import save_file

    from rulzmusic.scores.vendor.audiobox import aes

    monkeypatch.setattr(aes, "DEFAULT_AUDIO_CFG", tiny_audio_cfg())
    torch.manual_seed(0)
    config = dict(CONFIG)
    model = aes.AesMultiOutput(**{k: v for k, v in config.items()})
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return tmp_path


def test_windows_pad_mask_and_weight():
    wave = np.ones(25 * 16000, dtype=np.float32)
    wavs, masks, weights = aesthetics.windows(wave)
    assert wavs.shape == (3, 160000) and masks.shape == (3, 160000)
    assert weights.tolist() == [1.0, 1.0, 0.5]
    assert masks[2].sum() == 80000 and wavs[2, 80000:].sum() == 0 and masks[:2].all()
    assert aesthetics.windows(np.ones(160000, dtype=np.float32))[0].shape[0] == 1  # exactly one window, no empty second
    assert aesthetics.windows(np.ones(5, dtype=np.float32))[2] == pytest.approx([5 / 160000])


def test_aesthetics_scorer_loads_the_safetensors_and_scores(tiny_repo):
    scorer = aesthetics.AestheticsScorer(str(tiny_repo), "cpu")
    assert not scorer.model.training
    rng = np.random.RandomState(1)
    wave = (0.1 * rng.randn(16000 * 12)).astype(np.float32)
    out = scorer.score(wave, 16000)
    assert tuple(out) == aesthetics.AXES == ("CE", "CU", "PC", "PQ")
    assert all(isinstance(v, float) and np.isfinite(v) for v in out.values())
    assert scorer.score(wave, 16000) == out  # eval mode: deterministic
    # de-normalised with each axis' target transform: the window average of mean + std * raw
    raw = scorer.model({"wav": torch.from_numpy(aesthetics.windows(wave)[0]).unsqueeze(1),
                        "mask": torch.from_numpy(aesthetics.windows(wave)[1]).unsqueeze(1)})
    weights = aesthetics.windows(wave)[2]
    for axis in aesthetics.AXES:
        t = CONFIG["target_transform"][axis]
        values = raw[axis].detach().numpy() * t["std"] + t["mean"]
        assert out[axis] == pytest.approx(float((values * weights).sum() / weights.sum()), abs=1e-4)


def test_aesthetics_scorer_resamples_and_rejects_empty_audio(tiny_repo):
    scorer = aesthetics.AestheticsScorer(str(tiny_repo), "cpu")
    out = scorer.score(np.zeros(8000 * 3, dtype=np.float32), 8000)  # resampled to 16 kHz, one short padded window
    assert set(out) == set(aesthetics.AXES)
    with pytest.raises(ValueError):
        scorer.score(np.zeros(0, dtype=np.float32), 16000)


def test_aesthetics_scorer_to_and_close(tiny_repo):
    scorer = aesthetics.AestheticsScorer(str(tiny_repo), "cpu")
    model = scorer.model
    scorer.to("cpu")
    assert scorer.device == "cpu" and scorer.score(np.ones(16000, dtype=np.float32) * 0.01, 16000)
    scorer.to("meta")
    assert all(p.device.type == "meta" for p in model.parameters()) and scorer.device == "meta"
    scorer.close()
    assert scorer.model is None
    with pytest.raises(RuntimeError):
        scorer.score(np.ones(16000, dtype=np.float32), 16000)
    with pytest.raises(RuntimeError):
        scorer.to("cpu")
    scorer.close()


def test_vendored_audiobox_has_no_heavy_imports():
    root = Path(aesthetics.__file__).parent / "vendor" / "audiobox"
    text = "\n".join(p.read_text(encoding="utf-8") for p in root.glob("*.py"))
    for name in ("submitit", "torchaudio", "tqdm", "import PyTorchModelHubMixin", "huggingface_hub"):
        assert name not in text, name
    assert (root / "LICENSE").is_file() and (root / "NOTICE.md").is_file()


def test_window_wer_scores_the_stretch_the_render_sang():
    from rulzmusic.scores.lyrics import window_wer
    song = "[Verse] " + " ".join(f"w{i}" for i in range(300))
    sung = " ".join(f"w{i}" for i in range(100, 130))
    assert window_wer(song, sung) == 0.0  # the whole text would give about 0.9 for a perfect 30-word render
    assert window_wer(song, "w100") == pytest.approx(19 / 20)  # one stray word heard: not a match
    assert window_wer(song, " ".join(f"w{i}" for i in range(100, 120) if i != 105)) == pytest.approx(1 / 20)
    assert window_wer(song, "") == 1.0  # nothing heard
    assert window_wer("", "") == 0.0 and window_wer("", "a") == 1.0
    assert window_wer("a b c", "a b c d e f") == pytest.approx(1.0)  # longer than the lyrics: the whole text counts
