"""The model families, the ComfyUI workflow and the copied common modules: cut songs, mono files, the exported
prompt, fine-tune renders. Tiny models on the CPU, no downloads."""
from __future__ import annotations

import gc
import dataclasses
import json
import types
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
from torch import nn

import test_acestep15_stage as ace
import test_heartmula as heart
import test_yue2 as yue
from rulzmusic import comfy_workflow as cw
from rulzmusic.common import finetune as F
from rulzmusic.common.lora import inject_lora
from rulzmusic.core.loop import eval_mode
from rulzmusic.core.window import Window, pick_window
from rulzmusic.families.acestep15 import stage as ace_stage
from rulzmusic.families.heartmula.stage import HeartMuLaSettings
from rulzmusic.families.stableaudio3.stage import prompt_text
from rulzmusic.families.yue2.stage import YuE2Settings
from rulzmusic.families.yue2.vendor.model import MUSIC_END
from rulzmusic.families.yue2.vendor.tokenizer import MERT_LAYER, SemanticTokenizer


# ---- songs longer than the cache

@pytest.mark.parametrize("seconds,ends", [(1.0, True), (3.0, False)])
def test_yue2_learns_the_song_end_only_from_whole_songs(seconds, ends):
    stage = yue.tiny_stage(cache_max_seconds=2.0)
    cached = stage.build_cache(yue.item(seconds))
    batch = stage.collate([stage.make_example(cached, Window(0, 10, cached["song_length"]),
                                              np.random.default_rng(0), False)])
    nets = stage.load_trainable(None)
    seen = []
    inputs = stage._inputs

    def spy(*args, **kwargs):
        embeds, after = inputs(*args, **kwargs)
        seen.append(after)
        return embeds, after

    stage._inputs = spy
    stage.predict(nets, batch, torch.zeros(1, 10, 64), torch.tensor([0.5]))
    targets = max(seen, key=len)  # the AR loss reads the whole cached song, the flow side only the crop
    assert (int(targets[-1]) == MUSIC_END) is ends
    assert len(targets) == cached["song_length"] + int(ends)


def test_heartmula_crops_longer_than_the_cache_setting():
    stage = heart.tiny_stage(cache_max_seconds=2.0, max_seconds=3.0)
    cached = stage.build_cache(heart.item(5.0))
    window = pick_window(np.random.default_rng(0), stage.song_length(cached), stage.max_frames, 1, "head")
    assert window.length == int(3.0 * 12.5)  # the crop asked for, not the 2 s of the cache setting
    example = stage.make_example(cached, window, np.random.default_rng(0), False)
    assert example["whole"] is False  # the cut-off point is not the song's end
    short = stage.build_cache(heart.item(1.0))
    assert stage.make_example(short, Window(0, 13, 13), np.random.default_rng(0), False)["whole"] is True
    assert HeartMuLaSettings().cache_max_seconds == 360.0  # the default runs keep their caches


def test_a_whole_number_cache_setting_keeps_the_cached_songs():
    # the setting is part of each cached song's key, where 240 and 240.0 differ
    assert json.dumps(HeartMuLaSettings(cache_max_seconds=240).cache_max_seconds) == "240"
    assert json.dumps(HeartMuLaSettings(cache_max_seconds=120, max_seconds=120).cache_max_seconds) == "120"
    assert HeartMuLaSettings(cache_max_seconds=120, max_seconds=240).cache_max_seconds == 240.0


# ---- YuE2's semantic tokenizer reads 30 s blocks

class RampTokenizer:
    """The real block handling with a stand-in MERT whose features are the mean sample value of each 40 ms."""

    device = torch.device("cpu")
    mert_features = SemanticTokenizer.mert_features

    def to(self, device):
        return self

    def processor(self, waves, sampling_rate, return_tensors):
        return {"x": torch.stack([torch.tensor(w) for w in waves])}

    def mert(self, x, output_hidden_states):
        n = x.shape[1] // 960
        h = x[:, : n * 960].reshape(x.shape[0], n, 960).mean(-1)
        return types.SimpleNamespace(hidden_states={MERT_LAYER: h[..., None].expand(-1, -1, 1024)})

    def tokenize(self, wave, sample_rate):
        assert sample_rate == 48000
        return (self.mert_features(wave.mean(0)[::2])[:, 0] * 1000).long()  # milliseconds


@pytest.mark.parametrize("seconds", [30.96, 30.5, 31.5, 30.0])
def test_yue2_tokens_stay_aligned_with_a_short_last_block(seconds):
    stage = yue.tiny_stage()
    stage._semantic = RampTokenizer()

    class Vae(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

        def encode(self, x):
            return torch.zeros(1, 64, x.shape[-1] // 1920)

    stage._vae = Vae()
    ramp = torch.arange(int(seconds * 48000)).float() / 48000  # each sample holds its own time
    cached = stage.build_cache({"waveform": ramp, "caption": "x"})
    n = cached["song_length"]
    assert n == int(seconds * 25 + 1e-6)
    times = (torch.arange(n) + 0.5) * 40
    assert (cached["tokens"].float() - times)[:-2].abs().max() < 45  # one frame


def test_yue2_encodes_a_clip_under_one_second():
    stage = yue.tiny_stage()
    stage._semantic = RampTokenizer()
    assert stage.build_cache(yue.item(0.8))["song_length"] == 20


def test_yue2_refuses_an_ar_run_without_its_loss():
    with pytest.raises(ValueError, match="ar_loss_weight"):
        YuE2Settings(experts="ar", ar_loss_weight=0.0)
    YuE2Settings(experts="nar", ar_loss_weight=0.0)
    YuE2Settings(experts="both", ar_loss_weight=0.0)


# ---- mono files

def write_tone(path, channels, seconds=1.0, rate=48000):
    tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(int(rate * seconds)) / rate).astype("float32")
    sf.write(str(path), np.stack([tone] * channels, axis=1), rate)
    return path


@pytest.mark.parametrize("rate", [48000, 44100])
def test_a_mono_file_is_as_loud_as_the_same_audio_in_stereo(tmp_path, rate):
    mono = ace_stage.load_audio_stereo(write_tone(tmp_path / "m.wav", 1, rate=rate))
    stereo = ace_stage.load_audio_stereo(write_tone(tmp_path / "s.wav", 2, rate=rate))
    assert mono.shape == stereo.shape and mono.shape[0] == 2
    assert torch.allclose(mono, stereo, atol=1e-3)
    assert ace_stage.load_audio_stereo(tmp_path / "m.wav", max_seconds=0.25).shape == (2, 12000)


def test_only_cache_entries_that_would_change_are_out_of_date(tmp_path):
    mono = {"audio_path": str(write_tone(tmp_path / "m.wav", 1)), "caption": "x"}
    stereo = {"audio_path": str(write_tone(tmp_path / "s.wav", 2)), "caption": "x"}
    for stage in (yue.tiny_stage(), heart.tiny_stage()):
        for item in (mono, stereo):
            entry = stage.build_cache(item)
            assert stage.entry_current(entry, item)
            entry.pop("audio_rule")  # as an earlier version wrote it
            assert stage.entry_current(entry, item) is (item is stereo)
    stage = yue.tiny_stage()
    # YuE2: also the songs whose last 30 s block is under a second long
    assert stage.entry_current({"song_length": 1500}, stereo) and stage.entry_current({"song_length": 1530}, stereo)
    assert not stage.entry_current({"song_length": 1522}, stereo)


# ---- the metadata ACE-Step reads

@pytest.mark.parametrize("duration,shown", [(183.42, 183), ("90.6", 90), (None, 2), ("long", 2), (float("inf"), 2)])
def test_ace_prompts_hold_whole_seconds(duration, shown):
    stage = ace.cache_stage()
    stage = stage[0] if isinstance(stage, tuple) else stage
    texts = []
    text_prompt = stage.text_prompt
    stage.text_prompt = lambda item, d=None: (texts.append(text_prompt(item, d)), texts[-1])[1]
    stage.build_cache({"waveform": torch.zeros(2, 48000 * 2), "caption": "x", "duration": duration})
    assert f"- duration: {shown} seconds\n" in texts[-1]


# ---- the exported workflow and Try it's suggested prompt

def run_config(tmp_path, family, meta, **model):
    ds = tmp_path / "ds"
    ds.mkdir()
    sf.write(str(ds / "a.wav"), np.zeros((800, 2), dtype="float32"), 8000)
    (ds / "a.json").write_text(json.dumps(meta), encoding="utf-8")
    return SimpleNamespace(family=family, dataset=str(ds), probes=None, samples=None, model=model)


def widgets(graph, kind):
    return next(n for n in graph["nodes"] if n["type"] == kind)["widgets_values"]


def test_the_suggested_prompt_is_the_trained_one(tmp_path):
    meta = {"caption": "warm pad", "custom_tag": "rulzstyle", "bpm": 90}
    cfg = run_config(tmp_path, "stableaudio3", meta, variant="small-music-base")
    assert widgets(cw.workflow_for(cfg, "x.safetensors"), "CLIPTextEncode") == [prompt_text(meta)]
    assert prompt_text(meta) == "rulzstyle, warm pad, 90 BPM"
    for family, stage in (("yue2", yue.tiny_stage(tag_position="append")),
                          ("heartmula", heart.tiny_stage(tag_position="append"))):
        cfg.family, cfg.model = family, {"tag_position": "append"}
        assert cw._first_prompt(cfg)["caption"] == stage.sample_caption(meta) == "warm pad, rulzstyle"


@pytest.mark.parametrize("value,node", [
    ("Am", "A minor"), ("F#m", "F# minor"), ("Dmaj", "D major"), ("F#min", "F# minor"), ("B\u266d minor", "Bb minor"),
    ("F\u266f", "F# major"), ("bb Minor", "Bb minor"), ("CM", "C major"), ("d", "D major"), ("G major", "G major"),
    ("A minor (relative C major)", "A minor"), ("D dorian", "C major"), ("Bass", "C major"), ("", "C major"),
    (None, "C major")])
def test_workflow_key(value, node):
    assert cw._key(value) == node


def test_workflow_language_and_meter(tmp_path):
    cfg = run_config(tmp_path, "acestep15", {"caption": "x", "language": "pt-BR", "timesignature": 3}, variant="base")
    text = widgets(cw.workflow_for(cfg, "x.safetensors"), "TextEncodeAceStepAudio1.5")
    assert text[6] == "3" and text[7] == "pt"
    assert [cw._language(v) for v in ("zh-CN", "yue", "no", "DE", "", None)] == ["zh", "zh", "en", "de", "en", "en"]
    assert [cw._meter(v) for v in ("6/8", "3/4", 2, "5/4", "", None)] == ["6", "3", "2", "4", "4", "4"]


# ---- sample files

def test_prompt_names_that_differ_only_in_case_get_their_own_file(tmp_path, monkeypatch):
    """Windows would write both to one file."""
    import test_samples
    import test_stableaudio3 as sa3

    prompts = [{"name": "Verse", "caption": "a", "lyrics": ""}, {"name": "verse", "caption": "a", "lyrics": ""}]
    for i, stage in enumerate([yue.tiny_stage(), heart.tiny_stage(), sa3.make_stage()[0]]):
        nets = stage.load_trainable(None)
        if hasattr(stage, "adapted_wave"):
            monkeypatch.setattr(stage, "adapted_wave", lambda *a, **k: torch.zeros(2, 100))
        out = stage.render_all(nets, prompts, 0.4, 7, 1, 1.0, tmp_path / str(i), 0)
        assert [o["name"] for o in out] == ["Verse", "verse_2"]
    out = test_samples.fake_stage()[0].render_all({"dit": test_samples.FakeGenModel()}, prompts, test_samples.T_SECONDS, 1,
                                               2, 1.0, tmp_path / "ace", 0)
    assert [o["name"] for o in out] == ["Verse", "verse_2"]


# ---- full fine-tune

def test_stable_audio_renders_while_a_bf16_fine_tune_window_is_active(tmp_path):
    import test_stableaudio3_finetune as sft

    stage, model, nets = sft.loaded(tmp_path=tmp_path)
    model.to(torch.bfloat16)
    stage.trained_settings = dataclasses.replace(stage.trained_settings, model_dtype="bfloat16")
    ctl = sft.controller(stage, nets, windows_hint=2)
    for i in range(len(ctl.windows)):
        ctl.activate(i)
        with eval_mode(nets):
            out = stage.render_all(nets, [{"name": "a", "caption": "lofi"}], 1.0, 7, 1, 3.0, tmp_path, i)
        ctl.deactivate()
        assert len(out) == 1


def test_a_loaded_delta_does_not_hold_its_file(tmp_path, monkeypatch):
    """Windows refuses to replace a file that is still mapped, and the save writes to the same name."""
    def controller():
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
        ctl = F.FineTuneController({"m": net}, [("m", "0"), ("m", "1")], identity=F.DeltaIdentity("f", "v", "b"))
        ctl.plan(10 ** 9, 10)
        return ctl

    first = controller()
    first.activate(0)
    with torch.no_grad():
        for slot in first.slots.values():
            slot.live.weight.add_(0.01)
    first.deactivate()
    path = first.save_delta(tmp_path / "finetune-delta.safetensors")
    read = []
    load = F.load_delta_file
    monkeypatch.setattr(F, "load_delta_file", lambda p: (read.append(load(p)), read[-1])[1])
    second = controller()
    assert second.load_delta(path) == 2
    for slot in second.slots.values():
        mapped = read[0].deltas[(slot.root, slot.name)]
        assert torch.equal(slot.delta, mapped) and slot.delta.data_ptr() != mapped.data_ptr()
    del mapped
    read.clear()
    gc.collect()
    assert second.save_delta(path) == path and F.load_delta_file(path).deltas  # over the file it was read from


@pytest.mark.parametrize("kind", ["lora", "lokr"])
def test_adapter_dropout_works_for_both_adapters(kind):
    torch.manual_seed(0)
    net = nn.ModuleDict({"q_proj": nn.Linear(16, 16)})
    layer = next(iter(inject_lora(net, 4, 4.0, (), dropout=0.5, names=["q_proj"], kind=kind).values()))
    with torch.no_grad():
        for p in layer.adapter_params().values():
            p.normal_()
    x = torch.randn(2, 16)
    layer.train()
    assert not torch.equal(layer(x), layer(x))
    layer.eval()
    assert torch.equal(layer(x), layer(x))
