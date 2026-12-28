"""Optimization audit of 28 December 2026, the part that is about the GPU: a fresh ACE-Step run reads its whole
checkpoint once, and Prepare finds the BPM on the device of its other models. Tiny random models and stand-ins on the
CPU, no weights."""
import importlib.util
import logging
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from safetensors import SafetensorError
from safetensors.torch import save_file

import test_acestep15_stage as ace
import test_acestep15_xl as ace_xl
from rulzmusic import prepare
from rulzmusic.families.acestep15 import stage as ace_stage
from rulzmusic.families.acestep15.family import AceStepCodec
from rulzmusic.families.acestep15.stage import AceStepAcousticStage, AceStepFiles, AceStepSettings
from rulzmusic.prep import analysis
from test_acestep15_adapters import save_shards

warnings.filterwarnings("ignore")

APP = Path(__file__).resolve().parents[1]
VARIANTS = ("base", "turbo", "xl-base", "xl-turbo")


def tiny(variant: str, seed: int = 0) -> torch.nn.Module:
    if variant.startswith("xl-"):
        return ace_xl.tiny_xl(variant, seed)
    torch.manual_seed(seed)
    cls = ace_stage.model_class(variant)
    return cls(cls.config_class(**ace.TINY_CONFIG, attn_implementation="sdpa")).eval()


# ---------------------------------------------------------------- the condition encoder without the decoder


def wants(name: str) -> bool:
    return name.startswith("encoder.") or name == "null_condition_emb"


@pytest.mark.parametrize("shards", [1, 3])
@pytest.mark.parametrize("variant", VARIANTS)
def test_the_condition_model_is_that_part_of_the_whole_model(tmp_path, variant, shards):
    folder = tmp_path / "dit"
    if shards == 1:
        model = tiny(variant)
        folder.mkdir()
        model.config.save_pretrained(folder)
        save_file({k: v.contiguous().clone() for k, v in model.state_dict().items()}, str(folder / "model.safetensors"))
    else:
        save_shards(tiny(variant), folder, shards)
    whole = ace_stage.load_official_model(variant, folder, torch.bfloat16)
    before = torch.get_rng_state()
    part = ace_stage.load_condition_model(variant, folder, torch.bfloat16)
    assert torch.equal(torch.get_rng_state(), before) and torch.get_default_dtype() == torch.float32

    have, want = dict(part.named_parameters()), {k: v for k, v in whole.named_parameters() if wants(k)}
    have.update(part.named_buffers())
    want.update({k: v for k, v in whole.named_buffers() if wants(k)})  # the rotary frequencies among them
    assert have.keys() == want.keys() and any("inv_freq" in k for k in want)
    for name, value in want.items():
        assert have[name].dtype == value.dtype and torch.equal(have[name], value), name
    assert not part.training and type(part.encoder) is type(whole.encoder)

    g = torch.Generator().manual_seed(1)
    text, lyrics = (torch.randn(1, n, ace.TEXT_DIM, generator=g).to(torch.bfloat16) for n in (5, 7))
    call = dict(text_hidden_states=text, text_attention_mask=torch.ones(1, 5, dtype=torch.bfloat16),
                lyric_hidden_states=lyrics, lyric_attention_mask=torch.ones(1, 7, dtype=torch.bfloat16),
                refer_audio_acoustic_hidden_states_packed=torch.randn(1, 10, 64, generator=g).to(torch.bfloat16),
                refer_audio_order_mask=torch.zeros(1, dtype=torch.long))
    with torch.no_grad():
        for a, b in zip(part.encoder(**call), whole.encoder(**call)):
            assert torch.equal(a, b)


def test_the_condition_model_reads_only_its_own_weights(tmp_path, monkeypatch):
    import safetensors

    folder = tmp_path / "dit"
    state = save_shards(tiny("base"), folder)
    real, read, opened = safetensors.safe_open, [], []

    class Spy:
        def __init__(self, path, **kw):
            opened.append(str(path))
            self.file = real(path, **kw)

        def __enter__(self):
            self.inner = self.file.__enter__()
            return self

        def __exit__(self, *args):
            return self.file.__exit__(*args)

        def keys(self):
            return self.inner.keys()

        def get_tensor(self, name):
            read.append(name)
            return self.inner.get_tensor(name)

    monkeypatch.setattr(safetensors, "safe_open", Spy)
    ace_stage.load_condition_model("base", folder, torch.float32)
    assert sorted(read) == sorted(k for k in state if wants(k)) and len(read) < len(state)
    assert len(opened) == 3  # every shard, so a cut one shows before the songs are encoded and not after it


def test_the_condition_model_refuses_a_damaged_checkpoint(tmp_path):
    model = tiny("base")
    state = {k: v.contiguous().clone() for k, v in model.state_dict().items()}
    name = next(k for k in state if k.startswith("encoder."))
    for case, weights, error in (("lacks", {k: v for k, v in state.items() if k != name}, "lacks 1 weights"),
                                 ("extra", {**state, "encoder.other": torch.zeros(1)}, "encoder.other")):
        folder = tmp_path / case  # (a folder each: Windows does not write to a file that is still mapped)
        folder.mkdir()
        model.config.save_pretrained(folder)
        save_file(weights, str(folder / "model.safetensors"))
        with pytest.raises(RuntimeError, match=error):
            ace_stage.load_condition_model("base", folder, torch.float32)

    save_shards(model, tmp_path / "cut")
    last = tmp_path / "cut" / "model-00003-of-00003.safetensors"
    last.write_bytes(last.read_bytes()[:-100])  # a download that was cut off
    with pytest.raises(SafetensorError):
        ace_stage.load_condition_model("base", tmp_path / "cut", torch.float32)


class Codec:
    sample_rate = 48000

    def encode(self, waveform):
        return torch.zeros(1, max(1, waveform.shape[-1] // 1920), 64)

    def release(self):
        pass


def run_stage(folder, dtype: str = "bfloat16") -> AceStepAcousticStage:
    """A stage on real (tiny) checkpoint files, with made-up text encoder outputs."""
    stage = AceStepAcousticStage(
        AceStepSettings(model_dtype=dtype, rank=4, alpha=8.0, max_seconds=0.6, device="cpu"),
        AceStepFiles("base", folder, folder, folder, folder / "silence_latent.pt"), codec=Codec())
    stage._silence = torch.zeros(1, 100, 64)
    g = torch.Generator().manual_seed(1)
    text, lyrics = (torch.randn(1, 16, ace.TEXT_DIM, generator=g).to(getattr(torch, dtype)) for _ in range(2))
    mask = torch.ones(1, 16, dtype=getattr(torch, dtype))
    stage._tokenizer_and_text_encoder = lambda device, dtype: (None, None)
    stage._encode_text = lambda *a, **k: (text, mask)
    stage._encode_lyrics = lambda *a, **k: (lyrics, mask)
    return stage


SONG = {"waveform": torch.zeros(2, 48000), "caption": "warm pad", "lyrics": "[Verse]\nla", "bpm": 100}


def test_a_fresh_run_reads_the_whole_checkpoint_once_and_trains_the_same(tmp_path, monkeypatch):
    """What train.run does: encode the songs, release the encoders, seed, load what trains."""
    save_shards(tiny("base"), tmp_path / "dit")
    whole, loads = ace_stage.load_official_model, []
    monkeypatch.setattr(ace_stage, "load_official_model", lambda *a, **k: (loads.append(1), whole(*a, **k))[1])

    def fresh(stage):
        cached = [stage.build_cache(dict(SONG)) for _ in range(2)]
        stage.release_encoders()
        torch.manual_seed(5)
        net = stage.load_trainable(None)["dit"]
        return cached, {k: v.detach().clone() for k, v in net.state_dict().items()}

    cached, state = fresh(run_stage(tmp_path / "dit"))
    assert len(loads) == 1

    reference = run_stage(tmp_path / "dit")
    reference._condition_model = whole("base", tmp_path / "dit", torch.bfloat16)  # the encoder of the whole model
    want_cached, want_state = fresh(reference)
    for got, want in zip(cached, want_cached):
        assert got.keys() == want.keys()
        for key, value in want.items():
            assert torch.equal(got[key], value) if torch.is_tensor(value) else got[key] == value, key
    assert state.keys() == want_state.keys() and any("lora_down" in k for k in state)
    for name, value in want_state.items():
        assert torch.equal(state[name], value), name


def test_with_the_model_loaded_its_own_encoder_is_used(tmp_path, monkeypatch):
    save_shards(tiny("base"), tmp_path / "dit")
    stage = run_stage(tmp_path / "dit")
    model = stage.load_trainable(None)["dit"]
    monkeypatch.setattr(ace_stage, "load_official_model", None)
    monkeypatch.setattr(ace_stage, "load_condition_model", None, raising=False)
    stage.build_cache(dict(SONG))
    assert stage._condition_model is model


# ---------------------------------------------------------------- the VAE between render sets

def test_a_render_set_frees_the_vae(tmp_path):
    """It is read from disk again for the next set. Kept in system RAM it saved 0.15 s, but its first decode then
    reserved 0.8 GB more VRAM (measured on an RTX 3090)."""
    from diffusers import AutoencoderOobleck

    torch.manual_seed(0)
    vae = AutoencoderOobleck(encoder_hidden_size=8, downsampling_ratios=[2, 2], channel_multiples=[1, 2],
                             decoder_channels=8, decoder_input_channels=64, audio_channels=2, sampling_rate=48000)
    vae.save_pretrained(tmp_path / "vae")
    stage = ace.tiny_stage()
    nets = stage.load_trainable(None)
    nets["dit"].eval()
    dim = nets["dit"].config.text_hidden_dim
    stage._tokenizer_and_text_encoder = lambda device, dtype: (None, None)
    stage._encode_text = stage._encode_lyrics = lambda *a, **k: (torch.zeros(1, 6, dim), torch.ones(1, 6))
    stage._silence = torch.zeros(1, 40, 64)
    stage.files = types.SimpleNamespace(text_encoder_dir="unused", vae_dir=tmp_path / "vae")
    stage.codec = AceStepCodec(tmp_path / "vae", device="cpu")
    prompts = [{"name": "a", "caption": "x", "lyrics": "la"}, {"name": "b", "caption": "y"}]
    songs = stage.render(nets, prompts, 0.4, 1, 2, 1.0, tmp_path / "out", 0)
    next(songs)
    assert stage.codec._vae is not None  # (one read for all the songs of a set)
    list(songs)
    assert stage.codec._vae is None


def test_the_gpu_check_script_of_the_vae_runs(tmp_path, monkeypatch):
    """tools/gpu_memory_check.py is what shows the VAE's VRAM on a real card."""
    spec = importlib.util.spec_from_file_location("gpu_memory_check", APP / "tools" / "gpu_memory_check.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    monkeypatch.setattr(tool, "CPU", True)
    monkeypatch.setattr(tool, "DEV", "cpu")
    for name in ("vae", "render"):
        (tmp_path / name).mkdir()
    result = tool.check_4(tmp_path / "vae")
    assert result["last_equals_first"] and len(result["sets"]) == 4
    assert len(tool.check_ace(tmp_path / "render")["sha"]) == 2


# ---------------------------------------------------------------- the BPM on the job's device


class Trackers:
    """Stands in for beat_this' Audio2Beats: 120 beats a minute, or the error set for a device."""

    def __init__(self) -> None:
        self.built, self.ran, self.errors = [], [], {}

    def __call__(self, checkpoint_path="final0", device="cpu"):
        self.built.append(device)

        def run(wave, sr):
            self.ran.append(device)
            if device in self.errors:
                raise self.errors[device]
            return np.arange(0, 10, 0.5), []

        return run


@pytest.fixture
def trackers(monkeypatch):
    fake = Trackers()
    package = types.ModuleType("beat_this")
    package.inference = types.ModuleType("beat_this.inference")
    package.inference.Audio2Beats = fake
    monkeypatch.setitem(sys.modules, "beat_this", package)
    monkeypatch.setitem(sys.modules, "beat_this.inference", package.inference)
    monkeypatch.setitem(analysis._tracker_state, "failed", False)
    monkeypatch.setattr(analysis, "BPM_SOURCE", "beat_this")
    analysis._load_tracker.cache_clear()
    yield fake
    analysis._load_tracker.cache_clear()


WAVE = np.ones(22050, dtype=np.float32)


def test_the_bpm_runs_on_the_device_and_lets_go_of_it(trackers):
    with analysis.on_device("cuda:1"):
        assert [analysis.bpm(WAVE, 22050) for _ in range(3)] == [120.0] * 3
    assert trackers.built == ["cuda:1"] and trackers.ran == ["cuda:1"] * 3
    assert analysis._load_tracker.cache_info().currsize == 0  # nothing holds the model on the GPU any more
    assert analysis.bpm(WAVE, 22050) == 120.0 and trackers.ran[-1] == "cpu"  # tools that ask on their own: as before


def test_a_stop_and_an_error_let_go_of_it_too(trackers):
    with pytest.raises(KeyboardInterrupt), analysis.on_device("cuda"):
        analysis.bpm(WAVE, 22050)
        raise KeyboardInterrupt
    assert analysis._load_tracker.cache_info().currsize == 0 and analysis._tracker_state["device"] == "cpu"


def test_without_room_on_the_gpu_the_cpu_does_the_rest(trackers, caplog):
    trackers.errors["cuda"] = torch.cuda.OutOfMemoryError("CUDA out of memory")
    with caplog.at_level(logging.WARNING, logger=analysis.LOG.name), analysis.on_device("cuda"):
        assert [analysis.bpm(WAVE, 22050) for _ in range(3)] == [120.0] * 3
    assert trackers.ran == ["cuda", "cpu", "cpu", "cpu"] and trackers.built == ["cuda", "cpu"]
    assert analysis.BPM_SOURCE == "beat_this"
    assert [r.getMessage() for r in caplog.records] == [
        "beat_this does not run on cuda (OutOfMemoryError: CUDA out of memory); using the CPU instead"]


def test_without_the_package_librosa_does_it_and_one_line_says_so(monkeypatch, trackers, caplog):
    pytest.importorskip("librosa")
    monkeypatch.setitem(sys.modules, "beat_this.inference", None)
    with caplog.at_level(logging.WARNING, logger=analysis.LOG.name), analysis.on_device("cuda"):
        analysis.bpm(WAVE, 22050)
        analysis.bpm(WAVE, 22050)
    assert analysis.BPM_SOURCE == "librosa" and len(caplog.records) == 1
    assert "beat_this is not available" in caplog.text


def test_prepare_asks_for_the_device_of_its_other_models(tmp_path, monkeypatch, trackers):
    sf.write(tmp_path / "one.wav", np.random.default_rng(0).normal(0, 0.1, 22050 * 3), 22050)
    options = prepare.PrepOptions(lyrics="none", captions="none", device="cuda:1")
    out = prepare.PrepJob(tmp_path, options).run([tmp_path / "one.wav"])
    assert out["errors"] == [] and trackers.ran == ["cuda:1"]
    assert analysis._load_tracker.cache_info().currsize == 0
