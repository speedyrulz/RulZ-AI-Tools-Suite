"""VRAM the families held or filled for nothing: a render's codec kept on the GPU through training (HeartMuLa, YuE2),
ACE-Step's VAE read from disk for every seed, HeartMuLa's 6 GB decoder loaded for its quantizer, and Stable Audio 3's
adapters merged again at every sampler step."""
import json
import types

import pytest
import torch
from torch.nn.utils import parametrize

import test_heartmula
import test_stableaudio3
import test_yue2
from rulzmusic.families.acestep15.family import AceStepCodec
from rulzmusic.families.heartmula import stage as hm
from rulzmusic.families.stableaudio3 import stage as sa3
from rulzmusic.families.yue2.vendor.pipeline import YuE2Pipeline
from test_audit_data import FakeTextEncoder, render_stage
from test_acestep15_stage import FakeTokenizer

PROMPTS = [{"name": "a", "caption": "x"}, {"name": "b", "caption": "y"}]


def full(stage, nets, folder):
    assert len(stage.render_all(nets, PROMPTS, 0.4, 1, 2, 1.0, folder, 0)) == 2


def abandoned(stage, nets, folder):
    songs = stage.render(nets, PROMPTS, 0.4, 1, 2, 1.0, folder, 0)
    next(songs)
    songs.close()


# ---- the codec leaves the GPU after a render set (findings 1, 19, 24)

class StubDecoder(torch.nn.Linear):
    """A HeartCodec decoder that records where it was moved and decodes to silence, or fails."""

    def __init__(self):
        super().__init__(2, 2)
        self.moves, self.fail = [], False

    def to(self, device, *args, **kwargs):
        self.moves.append(str(device))
        return super().to(device, *args, **kwargs)

    def detokenize(self, codes, num_steps, disable_progress):
        if self.fail:
            raise RuntimeError("out of memory")
        return torch.zeros(2, int(codes.shape[1] / 12.5 * 48000) + 100)


def heartmula_stage():
    stage = test_heartmula.tiny_stage()
    nets = stage.load_trainable(None)
    stage.files = types.SimpleNamespace()  # loaded from files, not injected
    codec = stage._codec = hm.HeartMuLaCodec(stage.files, "cpu:0")  # (told apart from the offload's "cpu")
    codec._decoder = decoder = StubDecoder()
    return stage, nets, codec, decoder


@pytest.mark.parametrize("run", [full, abandoned])
def test_heartmula_moves_its_decoder_off_the_gpu_after_a_set(tmp_path, run):
    stage, nets, codec, decoder = heartmula_stage()
    codec._encoder = object()
    run(stage, nets, tmp_path)
    assert decoder.moves[0] == "cpu:0" and decoder.moves[-1] == "cpu"
    assert codec._encoder is None and codec._decoder is decoder  # kept: with no files, loading it again would raise
    full(stage, nets, tmp_path)
    assert decoder.moves[-2:] == ["cpu:0", "cpu"]


def test_heartmula_moves_its_decoder_off_the_gpu_after_a_failure(tmp_path):
    stage, nets, _, decoder = heartmula_stage()
    decoder.fail = True
    with pytest.raises(RuntimeError, match="out of memory"):
        full(stage, nets, tmp_path)
    assert decoder.moves == ["cpu:0", "cpu"]


def test_heartmula_leaves_an_injected_codec_alone(tmp_path):
    stage, nets, _, decoder = heartmula_stage()
    stage.files = None
    full(stage, nets, tmp_path)
    assert set(decoder.moves) == {"cpu:0"}


def yue2_stage(monkeypatch):
    stage = test_yue2.tiny_stage(device="cpu:0")
    nets = stage.load_trainable(None)
    stage.files = types.SimpleNamespace()
    moves, to = [], stage._vae.to
    monkeypatch.setattr(stage._vae, "to", lambda device: (moves.append(str(device)), to(device))[1])
    return stage, nets, moves


@pytest.mark.parametrize("run", [full, abandoned])
def test_yue2_moves_its_vae_off_the_gpu_after_a_set(tmp_path, monkeypatch, run):
    stage, nets, moves = yue2_stage(monkeypatch)
    vae = stage._vae
    run(stage, nets, tmp_path)
    assert moves == ["cpu:0", "cpu"]
    full(stage, nets, tmp_path)
    assert moves == ["cpu:0", "cpu"] * 2 and stage._vae is vae  # moved back, not read again


def test_yue2_moves_its_vae_off_the_gpu_after_a_failure_and_leaves_an_injected_one(tmp_path, monkeypatch):
    stage, nets, moves = yue2_stage(monkeypatch)
    with monkeypatch.context() as m:
        m.setattr(YuE2Pipeline, "decode", lambda *a: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            full(stage, nets, tmp_path)
    assert moves == ["cpu:0", "cpu"]
    stage.files = None
    full(stage, nets, tmp_path)
    assert moves[2:] == ["cpu:0"]


# ---- ACE-Step's VAE is read once per run, not once per seed (findings 4, 25)

@pytest.fixture
def vae_dir(tmp_path):
    from diffusers import AutoencoderOobleck

    torch.manual_seed(0)
    vae = AutoencoderOobleck(encoder_hidden_size=8, downsampling_ratios=[2, 4], channel_multiples=[1, 2],
                             decoder_channels=8, decoder_input_channels=64)
    vae.save_pretrained(tmp_path / "vae")
    return tmp_path / "vae"


def test_acestep_reads_its_vae_once_over_the_seeds_of_a_probe_set(tmp_path, monkeypatch, vae_dir):
    from diffusers import AutoencoderOobleck

    loads, load = [], AutoencoderOobleck.from_pretrained
    monkeypatch.setattr(AutoencoderOobleck, "from_pretrained", lambda *a, **k: (loads.append(a), load(*a, **k))[1])
    stage, nets, _ = render_stage(tmp_path, FakeTextEncoder().eval(), FakeTokenizer(), [])
    codec = stage.codec = AceStepCodec(vae_dir, "float32", "cpu")
    del stage.get_codec  # the stage's own, not render_stage's stand-in
    for seed in (42, 7, 1234, 99):
        stage.render_all(nets, PROMPTS, 0.4, seed, 8, 5.0, tmp_path / "s", 0)
        assert codec._offloaded and codec._vae is not None
    assert len(loads) == 1
    stage.release_encoders()  # after caching it is still dropped
    assert codec._vae is None
    codec.vae
    assert len(loads) == 2 and not codec._offloaded


def test_an_offloaded_acestep_vae_leaves_nothing_behind_and_decodes_the_same(monkeypatch, vae_dir):
    codec = AceStepCodec(vae_dir, "float32", "cpu")
    latents = torch.randn(1, 6, 64, generator=torch.Generator().manual_seed(1))
    before = codec.decode(latents)
    vae = codec.vae
    codec.offload()
    assert torch.equal(codec.decode(latents), before) and codec.vae is vae
    # the old weight_norm hook keeps its computed weight outside the parameters, where .to() does not reach: watch
    # with a move to "meta" in place of "cpu", the only other device here
    to = vae.to
    monkeypatch.setattr(vae, "to", lambda device: to("meta" if device == "cpu" else device))
    moved = []
    tensor_to = torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, "to", lambda t, *a, **k: (moved.append(a), tensor_to(t, "meta"))[1])
    codec.offload()
    monkeypatch.undo()
    left = [name for name, m in vae.named_modules() for v in vars(m).values()
            if isinstance(v, torch.Tensor) and v.device.type != "meta"]
    assert moved and left == []
    injected = AceStepCodec(vae=torch.nn.Linear(2, 2))
    injected.offload()
    assert not injected._offloaded


# ---- HeartMuLa's quantizer without its decoder (finding 21)

TINY_CODEC = dict(dim=16, codebook_size=32, codebook_dim=8, num_quantizers=8, attention_head_dim=8, in_channels=48,
                  num_attention_heads=2, num_layers=1, num_layers_2=1, out_channels=16, latent_hidden_dim=8,
                  init_channel=4, downsample_factors=[2, 2], downsample_kernel_sizes=[4, 4], upsample_factors=[2, 2],
                  upsample_kernel_sizes=[4, 4])


@pytest.mark.parametrize("prefix", ["", "decoder."])
def test_heartmula_reads_only_the_quantizer_to_encode(tmp_path, monkeypatch, prefix):
    from safetensors.torch import save_file

    from rulzmusic.families.heartmula.vendor.heartcodec.configuration_heartcodec import HeartCodecConfig
    from rulzmusic.families.heartmula.vendor.heartcodec.models import decoder as module

    torch.manual_seed(0)
    made = module.HeartCodecDecoder(HeartCodecConfig(**TINY_CODEC)).eval()
    save_file({prefix + k: v.contiguous().clone() for k, v in made.state_dict().items()},
              str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({**TINY_CODEC, "encoder_config": {"x": 1}}), encoding="utf-8")
    files = types.SimpleNamespace(codec=tmp_path, encoder=tmp_path)
    whole = hm.HeartMuLaCodec(files, torch.device("cpu")).decoder().quantizer

    built, make = [], module.HeartCodecDecoder.__init__
    monkeypatch.setattr(module.HeartCodecDecoder, "__init__", lambda s, *a: (built.append(1), make(s, *a))[1])
    features = torch.randn(2, 40, 16, generator=torch.Generator().manual_seed(3))
    codec = hm.HeartMuLaCodec(files, torch.device("cpu"))
    codec._encoder = types.SimpleNamespace(to=lambda device: None,
                                           tokenize=lambda wave, rate, quantizer: (quantizer, quantizer(features)[1]))
    alone, codes = codec.tokenize(torch.zeros(2, 10), 24000)
    assert built == []  # encoding never builds the decoder
    assert not alone.training and not any(p.requires_grad for p in alone.parameters())
    a, b = whole.state_dict(), alone.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) and a[k].dtype == b[k].dtype for k in a)
    assert torch.equal(codes, whole(features)[1]) and len(codes.unique()) > 4
    assert codec.quantizer() is alone  # once per run, not per song
    codec.release()
    assert codec._quantizer is None
    decoder = codec.decoder()
    assert codec.quantizer() is decoder.quantizer and built == [1]  # a decoder that is there is used


# ---- Stable Audio 3 merges its adapters once per render (finding 22)

@pytest.fixture
def merges(monkeypatch):
    from rulzmusic.families.stableaudio3.vendor.models.lora import LoRAParametrization

    calls, forward = [], LoRAParametrization.forward
    monkeypatch.setattr(LoRAParametrization, "forward", lambda self, x: (calls.append(self), forward(self, x))[1])
    return calls


def adapted(adapter):
    stage, _, _ = test_stableaudio3.make_stage(adapter=adapter)
    nets = stage.load_trainable({})
    nets["dit"].eval()
    for _, layer in stage.lora_layers:
        torch.nn.init.normal_(layer.lora_B, std=0.05, generator=torch.Generator().manual_seed(2))
    return stage, nets["dit"]


def sample(stage, model, steps=4):
    with torch.no_grad():
        return stage.adapted_wave(model, "lofi", 1.0, 3, steps, 3.0, torch.device("cpu"))


def latents_of(stage, model):
    """What the sampler hands the codec (the stand-in decodes to silence)."""
    given, stage.codec = [], types.SimpleNamespace(decode=lambda z: (given.append(z), torch.zeros(1, 2, 44100))[1])
    sample(stage, model)
    return given[0]


def dit_layers(stage):
    return sum(name.startswith("model.") for name, _ in stage.lora_layers)


@pytest.mark.parametrize("adapter", ["lora", "dora-rows"])
def test_sa3_merges_each_layer_once_per_render(monkeypatch, merges, adapter):
    stage, model = adapted(adapter)
    with torch.no_grad():  # the DiT starts with zeroed output layers: give the adapted layers something to change
        for p in model.model.parameters():
            p.add_(0.02 * torch.randn(p.shape, generator=torch.Generator().manual_seed(4)))
    layers = dit_layers(stage)
    merges.clear()
    out = latents_of(stage, model)
    assert 0 < len(merges) == layers and out.abs().sum() > 0
    assert not parametrize._cache and not parametrize._cache_enabled
    with monkeypatch.context() as m:  # the same samples as merging at every step
        m.setattr(sa3.parametrize, "cached", sa3.contextlib.nullcontext)
        merges.clear()
        assert torch.equal(latents_of(stage, model), out) and len(merges) >= 4 * layers
    stage.set_strength(0.5)  # nothing of the first render's weights is left for the next
    assert not torch.equal(latents_of(stage, model), out)


def test_sa3_frees_the_merged_weights_before_the_decode_and_after_a_failure(monkeypatch, merges):
    stage, model = adapted("lora")
    seen = []
    stage.codec = types.SimpleNamespace(decode=lambda z: (seen.append(bool(parametrize._cache_enabled)),
                                                          torch.zeros(1, 2, 44100))[1])
    from rulzmusic.families.stableaudio3.vendor.inference import sampling

    merges.clear()
    sample(stage, model)
    assert seen == [False] and len(merges) == dit_layers(stage)

    cached = []

    def fail(model, **kwargs):
        next(m for m in model.modules() if parametrize.is_parametrized(m)).weight
        cached.append(len(parametrize._cache))
        raise RuntimeError("out of memory")

    monkeypatch.setattr(sampling, "sample_diffusion", fail)
    with pytest.raises(RuntimeError, match="out of memory"):
        sample(stage, model)
    assert cached == [1] and not parametrize._cache and not parametrize._cache_enabled


def test_sa3_caches_merged_weights_on_cuda_only_with_free_vram_to_spare(monkeypatch):
    _, model = adapted("lora")
    need = sum(m.parametrizations.weight.original.numel() * 4 for m in model.model.modules()
               if parametrize.is_parametrized(m))
    vram = {"free": 0, "reserved": 0, "allocated": 0}
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d=None: (vram["free"], 0))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d=None: vram["reserved"])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d=None: vram["allocated"])

    def used(**values):
        vram.update(values)
        with sa3.merged_weights_cache(model.model, torch.device("cuda")):
            return bool(parametrize._cache_enabled)

    enough = need + sa3.MERGE_CACHE_MARGIN
    assert not used(free=enough - 1)
    assert used(free=enough)
    assert used(free=enough - 1000, reserved=5000, allocated=4000)  # reserved by torch but unused counts as free
    assert not used(free=enough - 1000, reserved=5000, allocated=4001)
    with sa3.merged_weights_cache(torch.nn.Linear(2, 2), torch.device("cuda")):  # a full fine-tune: no adapters
        assert not parametrize._cache_enabled
