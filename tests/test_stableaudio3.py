"""Stable Audio 3 family and stage on tiny random models (CPU, no downloads)."""
from __future__ import annotations

import json
import math
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from rulzmusic.core.config import LoopConfig
from rulzmusic.core.loop import train, trainable_parameters
from rulzmusic.core.window import Window
from rulzmusic.families.stableaudio3 import build, export, keep
from rulzmusic.families.stableaudio3 import family as fam
from rulzmusic.families.stableaudio3 import stage as st

LATENT = 16


class FakeCodec:
    """SAME stand-in: one latent frame per 4096 samples (the mean of each chunk, spread over the channels)."""

    def __init__(self) -> None:
        self.encoded = 0
        self.released = False

    def encode(self, wave: torch.Tensor) -> torch.Tensor:
        self.encoded += 1
        wave = wave if wave.ndim == 3 else wave.unsqueeze(0)
        frames = -(-wave.shape[-1] // st.DOWNSAMPLING)
        padded = torch.nn.functional.pad(wave, (0, frames * st.DOWNSAMPLING - wave.shape[-1]))
        means = padded.reshape(wave.shape[0], 2, frames, st.DOWNSAMPLING).mean(dim=(1, 3))
        return (means.unsqueeze(-1) + torch.linspace(0, 1, LATENT)).float()

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return torch.zeros(latents.shape[0], 2, latents.shape[1] * st.DOWNSAMPLING)

    def release(self) -> None:
        self.released = True


class FakeTokenizer:
    def __call__(self, prompts, truncation=True, max_length=256, padding="max_length", return_tensors="pt"):
        ids = torch.zeros(len(prompts), max_length, dtype=torch.long)
        mask = torch.zeros(len(prompts), max_length, dtype=torch.long)
        for i, text in enumerate(prompts):
            codes = [ord(c) % 97 + 1 for c in text][:max_length]
            ids[i, : len(codes)] = torch.tensor(codes, dtype=torch.long)
            mask[i, : len(codes)] = 1
        return {"input_ids": ids, "attention_mask": mask}


class FakeEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(128, st.TEXT_DIM)

    def forward(self, input_ids, attention_mask=None):
        return {"last_hidden_state": self.embed(input_ids)}


def tiny_model(medium: bool = False, seed: int = 0) -> tuple[torch.nn.Module, dict]:
    cfg = st.tiny_model_config(medium_like=medium)
    torch.manual_seed(seed)
    model = st.build_model(cfg)
    with torch.no_grad():
        for p in model.parameters():  # the zero-initialised layers too, so every input matters
            p.copy_(torch.randn(p.shape) * 0.05)
    return model, cfg


def make_stage(adapter: str = "lora", medium: bool = False, max_seconds: float = 8.0, tmp_path: Path | None = None,
               **kw) -> tuple[st.StableAudio3Stage, torch.nn.Module, dict]:
    model, cfg = tiny_model(medium)
    licence = None
    if tmp_path is not None:
        licence = tmp_path / "LICENSE.md"
        licence.write_text("STABILITY AI COMMUNITY LICENSE AGREEMENT (test copy)\n", encoding="utf-8")
    settings = st.SA3Settings(variant="medium-base" if medium else "small-music-base", adapter=adapter,
                              model_dtype="float32", device="cpu", max_seconds=max_seconds, **kw)
    stage = st.StableAudio3Stage(settings, model_factory=lambda: model, model_config=cfg, codec=FakeCodec(),
                                 tokenizer=FakeTokenizer(), text_encoder=FakeEncoder(), license_path=licence)
    return stage, model, cfg


def cached_item(frames: int = 40, samples: int | None = None, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    samples = samples if samples is not None else frames * st.DOWNSAMPLING - 100
    return {"latents": torch.randn(frames, LATENT, generator=g),
            "silence_latents": torch.randn(st.SILENCE_FRAMES, LATENT, generator=g) * 0.01,
            "prompt_hidden": torch.randn(8, st.TEXT_DIM, generator=g),
            "prompt_mask": torch.tensor([True] * 5 + [False] * 3),
            "song_length": frames, "song_samples": samples, "seconds_total": math.ceil(samples / st.SAMPLE_RATE)}


# ---- settings, prompt and cache

def test_settings_validate_and_cap_max_seconds():
    s = st.SA3Settings(variant="small-music-base")
    assert s.max_seconds == pytest.approx(5324800 / 44100)  # None = the variant's maximum
    assert st.SA3Settings(variant="medium-base", max_seconds=1000).max_seconds == pytest.approx(16777216 / 44100)
    assert st.SA3Settings(variant="small-sfx-base", max_seconds=30).max_seconds == 30
    for bad in ({"variant": "medium"}, {"adapter": "lokr"}, {"rank": 0}, {"audio_source": "vocals"},
                {"loudness_lufs": -60.0}, {"max_seconds": 0.01}, {"alpha": 0}):
        with pytest.raises(ValueError):
            st.SA3Settings(**bad)
    assert st.SA3Settings(license_accepted="yes").license_accepted is False  # only True accepts
    assert st.crop_frames(30.0) == 322  # train_lora.py: (int(30 * 44100) // 4096) frames
    assert st.crop_frames(16777216 / 44100) == 4096


def test_lora_config_matches_the_official_keys():
    assert st.SA3Settings().lora_config() == {"rank": 16, "alpha": 16.0, "adapter_type": "lora", "dropout": 0.0,
                                              "include": None, "exclude": ["seconds_total"]}
    with_cond = st.SA3Settings(include_conditioner=True, targets=["transformer.layers"]).lora_config()
    assert with_cond["exclude"] is None and with_cond["include"] == ["transformer.layers"]


def test_prompt_adds_bpm_only_when_missing():
    assert st.prompt_text({"caption": "warm house groove", "bpm": 124}) == "warm house groove, 124 BPM"
    assert st.prompt_text({"caption": "techno at 130 bpm", "bpm": 130}) == "techno at 130 bpm"
    assert st.prompt_text({"caption": "slow", "bpm": 92.5}) == "slow, 92.5 BPM"
    assert st.prompt_text({"caption": "ambient", "bpm": None}) == "ambient"
    assert st.prompt_text({"caption": "pad", "bpm": "n/a"}) == "pad"
    assert st.prompt_text({"caption": "beat", "custom_tag": "mystyle", "bpm": 100}) == "mystyle, beat, 100 BPM"


def test_build_cache_fields_and_song_length(tmp_path):
    stage, _, _ = make_stage()
    samples = 5 * st.DOWNSAMPLING + 17
    wave = torch.rand(1, samples) * 0.5  # mono: made stereo
    cached = stage.build_cache({"waveform": wave, "caption": "lofi", "bpm": 80})
    assert cached["latents"].shape == (6, LATENT)
    assert cached["song_length"] == 6 and cached["song_samples"] == samples
    assert cached["seconds_total"] == math.ceil(samples / st.SAMPLE_RATE)
    assert cached["silence_latents"].shape == (st.SILENCE_FRAMES, LATENT)
    assert cached["prompt_hidden"].shape == (st.TEXT_TOKENS, st.TEXT_DIM)
    assert cached["prompt_mask"].dtype == torch.bool and int(cached["prompt_mask"].sum()) == len("lofi, 80 BPM")
    assert [f.name for f in stage.cache_fields()] == ["latents", "silence_latents", "prompt_hidden", "prompt_mask"]
    assert {f.producer for f in stage.cache_fields()} == {"unresolved"}
    stage.build_cache({"waveform": wave, "caption": "x"})
    assert stage.codec.encoded == 3  # two songs and one silence encode (the silence is kept)


def test_loudness_is_applied_before_same(monkeypatch):
    import rulzmusic.prep.loudness as loudness

    seen = {}

    def fake_match(wave, sr, target):
        seen["args"] = (wave.shape, sr, target)
        return wave * 0.0 + 0.25, {}

    monkeypatch.setattr(loudness, "match_loudness", fake_match)
    stage, _, _ = make_stage(loudness_lufs=-14.0)
    cached = stage.build_cache({"waveform": torch.rand(2, 3 * st.DOWNSAMPLING), "caption": "x"})
    assert seen["args"] == ((2, 3 * st.DOWNSAMPLING), st.SAMPLE_RATE, -14.0)
    assert torch.allclose(cached["latents"][:, 0], torch.full((3,), 0.25))
    assert stage.cache_settings()["loudness_lufs"] == -14.0


def test_audio_source_reaches_the_cache_key_and_train_reads_it():
    from rulzmusic.train import RunConfig, _audio_source

    stage, _, _ = make_stage(audio_source="instrumental")
    assert stage.cache_settings()["audio_source"] == "instrumental"
    cfg = RunConfig.from_dict({"family": "stableaudio3", "dataset": ".", "output_dir": "."})
    assert _audio_source(cfg, stage) == "instrumental"  # encode_dataset then reads the instrumental stems


# ---- crops, masks, timesteps

def test_short_song_gets_silence_extension_and_masks():
    stage, _, _ = make_stage(max_seconds=8.0)  # 86 frames
    cached = cached_item(frames=30)
    rng = np.random.default_rng(3)
    lengths = []
    for _ in range(200):
        ex = stage.make_example(cached, Window(0, 30, 30), rng, False)
        n = ex["latents"].shape[0]
        lengths.append(n)
        assert 30 <= n <= stage.max_frames
        assert torch.equal(ex["latents"][:30], cached["latents"])
        ext = n - 30
        if ext:
            tiled = cached["silence_latents"].repeat(-(-ext // st.SILENCE_FRAMES), 1)[:ext]
            assert torch.equal(ex["latents"][30:], tiled)
        assert torch.equal(ex["frame_mask"], ~ex["context_mask"])
        assert torch.equal(ex["context_mask"], ex["inpaint_mask"] != 0)
        assert ex["seconds_total"] == cached["seconds_total"]
    assert max(lengths) > 30 and min(lengths) < stage.max_frames  # extensions vary and are capped


def test_long_song_is_cropped_without_extension_and_keeps_its_seconds():
    stage, _, _ = make_stage(max_seconds=8.0)
    cached = cached_item(frames=300, samples=300 * st.DOWNSAMPLING)
    ex = stage.make_example(cached, Window(100, stage.max_frames, 300), np.random.default_rng(0), False)
    assert ex["latents"].shape[0] == stage.max_frames
    assert torch.equal(ex["latents"], cached["latents"][100:100 + stage.max_frames])
    assert ex["seconds_total"] == math.ceil(300 * st.DOWNSAMPLING / st.SAMPLE_RATE)  # the whole song, not the crop


def test_mask_types_follow_official_probabilities():
    stage, _, _ = make_stage(max_seconds=8.0)
    cached = cached_item(frames=86)
    rng = np.random.default_rng(1)
    full = 0
    for _ in range(1500):
        full += int(not stage.make_example(cached, Window(0, 86, 86), rng, False)["context_mask"].any())
    assert 0.76 < full / 1500 < 0.86  # 0.8 full masks, plus causal draws with an empty prefix


def test_collate_refuses_more_than_one_example():
    stage, _, _ = make_stage()
    ex = stage.make_example(cached_item(), Window(0, 40, 40), np.random.default_rng(0), False)
    batch = stage.collate([ex])
    assert batch["latents"].shape[0] == 1 and batch["seconds_total"].tolist() == [ex["seconds_total"]]
    with pytest.raises(ValueError, match="batch_size 1"):
        stage.collate([ex, ex])


def test_reference_timesteps_shift_by_length():
    from rulzmusic.families.stableaudio3.vendor.inference.distribution_shift import DistributionShift
    from rulzmusic.families.stableaudio3.vendor.inference.sampling import truncated_logistic_normal_rescaled

    stage, _, _ = make_stage()
    n = 4000
    short = stage.reference_timesteps(n, torch.Generator().manual_seed(5),
                                      batch={"seconds_total": torch.full((n,), 10.0)})
    expected = DistributionShift(min_length=256, max_length=4096).shift(
        1 - truncated_logistic_normal_rescaled(n, generator=torch.Generator().manual_seed(5)),
        torch.full((n,), st.effective_length(10.0)))
    assert torch.allclose(short, expected.float())
    long = stage.reference_timesteps(n, torch.Generator().manual_seed(5),
                                     batch={"seconds_total": torch.full((n,), 300.0)})
    assert float(long.mean()) > float(short.mean())  # longer songs are pushed toward noise
    assert st.effective_length(10.0) == math.ceil(441000 / 4096)
    fallback = stage.reference_timesteps(3, torch.Generator().manual_seed(1))
    assert fallback.shape == (3,) and bool(((fallback > 0) & (fallback <= 1)).all())


# ---- adapters, predict, training

@pytest.mark.parametrize("adapter,medium", [("lora", False), ("dora-rows", True)])
def test_adapter_starts_at_zero_delta(adapter, medium):
    stage, model, _ = make_stage(adapter, medium)
    ex = stage.make_example(cached_item(), Window(0, 40, 40), np.random.default_rng(0), False)
    batch = stage.collate([ex])
    x_t = torch.randn_like(batch["latents"])
    t = torch.tensor([0.4])
    with torch.no_grad():
        before = stage.predict({"dit": model}, batch, x_t, t)
        nets = stage.load_trainable({})
        after = stage.predict(nets, batch, x_t, t)
    assert torch.allclose(before, after, atol=1e-6)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    allowed = {"lora_A", "lora_B"} | ({"magnitude"} if adapter == "dora-rows" else set())
    assert names and {n.rsplit(".", 1)[-1] for n in names} == allowed
    layers = {name for name, _ in stage.lora_layers}
    assert "model.preprocess_conv" in layers and "model.transformer.layers.0.self_attn.to_qkv" in layers
    assert not any(name.startswith("conditioners.") for name in layers)  # include_conditioner False


def test_include_conditioner_adapts_seconds_total():
    stage, _, _ = make_stage(include_conditioner=True)
    stage.load_trainable({})
    assert "conditioners.seconds_total.embedder.embedding.1" in {name for name, _ in stage.lora_layers}


def test_dropped_condition_zeroes_the_whole_cross_attention():
    stage, model, _ = make_stage()
    ex = stage.make_example(cached_item(), Window(0, 40, 40), np.random.default_rng(0), True)
    batch = stage.collate([ex])
    x_t, t = torch.randn_like(batch["latents"]), torch.tensor([0.7])
    with torch.no_grad():
        got = stage.predict({"dit": model}, batch, x_t, t)
        cond = stage.conditioning(model, batch["prompt_hidden"], batch["prompt_mask"], [ex["seconds_total"]], "cpu")
        mask = batch["inpaint_mask"].float().unsqueeze(1)
        cond["inpaint_mask"], cond["inpaint_masked_input"] = [mask], [batch["latents"].transpose(1, 2) * mask]
        inputs = model.get_conditioning_inputs(cond)
        inputs["cross_attn_cond"] = torch.zeros_like(inputs["cross_attn_cond"])
        want = model.model(x_t.transpose(1, 2), t, **inputs).transpose(1, 2)
        kept = stage.predict({"dit": model}, {**batch, "drop_cond": torch.tensor([False])}, x_t, t)
    assert torch.allclose(got, want, atol=1e-6)
    assert not torch.allclose(got, kept)


def test_flow_loss_adds_the_context_mean():
    stage, _, _ = make_stage()
    pred, target = torch.randn(1, 10, 4), torch.randn(1, 10, 4)
    context = torch.tensor([[True] * 3 + [False] * 7])
    batch = {"frame_mask": ~context, "context_mask": context}
    sq = (pred - target) ** 2
    want = sq[0, 3:].mean() + sq[0, :3].mean()
    assert torch.allclose(stage.flow_loss(pred, target, batch), want)
    none = {"frame_mask": torch.ones(1, 10, dtype=torch.bool), "context_mask": torch.zeros(1, 10, dtype=torch.bool)}
    assert torch.allclose(stage.flow_loss(pred, target, none), sq.mean())


@pytest.mark.parametrize("adapter", ["lora", "dora-rows"])
def test_training_steps_move_only_the_adapter(adapter):
    stage, model, _ = make_stage(adapter, medium=adapter == "dora-rows")
    base = {k: v.clone() for k, v in model.state_dict().items() if "lora_" not in k and "magnitude" not in k}
    nets = stage.load_trainable({})
    start = {k: v.detach().clone() for k, v in trainable_parameters(nets).items()}
    items = [cached_item(frames=30, seed=1), cached_item(frames=120, seed=2)]
    cfg = LoopConfig(steps=3, lr=1e-2, timestep_mode="reference", caption_dropout=0.3, seed=0)
    result = train(stage, items, cfg, nets=nets)
    assert len(result.losses) == 3 and all(math.isfinite(x) for x in result.losses)
    after = trainable_parameters(nets)
    assert any(not torch.equal(start[k], after[k].detach()) for k in start)
    state = model.state_dict()
    for key, value in base.items():
        stored = state.get(key, state.get(key.replace(".weight", ".parametrizations.weight.original")))
        assert stored is not None and torch.equal(stored, value), key


# ---- exports and Keep

@pytest.mark.parametrize("adapter,medium", [("lora", False), ("dora-rows", True)])
def test_export_writes_both_layouts_and_the_licence_files(tmp_path, adapter, medium):
    stage, _, _ = make_stage(adapter, medium, tmp_path=tmp_path)
    stage.load_trainable({})
    with torch.no_grad():
        for _, p in stage.lora_layers:
            p.lora_B.normal_(0, 0.1)
    paths = stage.export_run(tmp_path / "out", "mine", {"trainer": "RulZ Music Trainer", "steps": 5,
                                                        "rights_source": "own", "rights_note": ""})
    assert set(paths) == {"lora", "sa3_lora", "notice", "license"}
    assert {p.name for p in paths.values()} == {"mine.safetensors", "mine_sa3.safetensors", "mine.NOTICE.txt",
                                                "mine.LICENSE.md"}
    comfy = load_file(str(paths["lora"]))
    stem = "diffusion_model.transformer.layers.0.self_attn.to_qkv"
    assert comfy[f"{stem}.lora_A.weight"].shape[0] == 16 and comfy[f"{stem}.lora_A.weight"].dtype == torch.float16
    assert float(comfy[f"{stem}.alpha"]) == 16.0
    assert f"diffusion_model.preprocess_conv.lora_B.weight" in comfy
    official = load_file(str(paths["sa3_lora"]))
    key = "model.transformer.layers.0.self_attn.to_qkv.parametrizations.weight.0.lora_A"
    assert key in official and official[key].dtype == torch.float16
    with safe_open(str(paths["sa3_lora"]), framework="pt") as f:
        meta = f.metadata()
    config = json.loads(meta["lora_config"])
    assert config["adapter_type"] == adapter and config["rank"] == 16 and config["exclude"] == ["seconds_total"]
    assert meta["license"] == fam.LICENSE_NAME and fam.LICENSE_NOTICE in meta["notice"]
    assert meta["rulzmusic_steps"] == "5"
    if adapter == "dora-rows":
        rows = comfy[f"{stem}.dora_scale"]
        assert rows.dtype == torch.float32 and rows.shape == (rows.shape[0], 1)
        assert comfy["diffusion_model.preprocess_conv.dora_scale"].ndim == 3  # Conv1d: [out, 1, 1]
        baked = [k for k in official if k.endswith(".baked_vnorm_row")]
        assert baked and official[baked[0]].dtype == torch.float32 and config["baked_norms"] == len(baked)
        assert config["norm_base"] == "stabilityai/stable-audio-3-medium-base"
    else:
        assert not any(k.endswith(".dora_scale") for k in comfy)
    notice = paths["notice"].read_text(encoding="utf-8")
    for part in (fam.LICENSE_NOTICE, "Powered by Stability AI", fam.GEMMA_NOTICE, fam.CHANGED_TEXT):
        assert part in notice
    assert paths["license"].read_bytes() == (tmp_path / "LICENSE.md").read_bytes()


def test_notice_sentence_is_the_licence_wording():
    assert fam.LICENSE_NOTICE.startswith("This Stability AI Model is licensed under the Stability AI Community License")
    assert fam.LICENSE_NOTICE.endswith("Stability AI Ltd. All Rights Reserved")
    assert fam.StableAudio3Family.NOTICE_TEXT == fam.NOTICE_TEXT and "Powered by Stability AI" in fam.NOTICE_TEXT


def write_model_dir(folder: Path, model: torch.nn.Module, cfg: dict, licence: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / st.TEXT_FOLDER).mkdir(exist_ok=True)
    state = {k: v for k, v in model.state_dict().items() if "parametrizations" not in k}
    save_file({k: v.contiguous() for k, v in state.items()}, str(folder / "model.safetensors"))
    (folder / "model_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (folder / "LICENSE.md").write_bytes(licence.read_bytes())
    return folder


@pytest.mark.parametrize("adapter,medium", [("lora", False), ("dora-rows", True)])
def test_keep_matches_the_live_export(tmp_path, adapter, medium):
    from rulzmusic.train import RunConfig

    stage, model, cfg = make_stage(adapter, medium, tmp_path=tmp_path)
    model_dir = write_model_dir(tmp_path / "model", model, cfg, tmp_path / "LICENSE.md")  # base weights only
    nets = stage.load_trainable({})
    with torch.no_grad():
        for _, p in stage.lora_layers:
            p.lora_B.copy_(torch.randn(p.lora_B.shape).half().float() * 0.1)
            p.lora_A.copy_(p.lora_A.half().float())
            if hasattr(p, "magnitude"):
                p.magnitude.copy_((p.magnitude * 1.1).half().float())
    live = stage.export_run(tmp_path / "live", "x", {"trainer": "RulZ Music Trainer", "steps": 1})
    run = tmp_path / "run"
    ck = run / "checkpoints" / "checkpoint-000001"
    ck.mkdir(parents=True)
    save_file({k: v.detach().contiguous() for k, v in trainable_parameters(nets).items()},
              str(ck / "trainable.safetensors"))
    (ck / "state.json").write_text('{"format": 1, "step": 1}', encoding="utf-8")
    cfg_run = RunConfig.from_dict({
        "family": "stableaudio3", "dataset": str(tmp_path), "output_dir": str(run), "name": "song",
        "model": {"variant": stage.settings.variant, "adapter": adapter, "model_dtype": "float32",
                  "max_seconds": 8.0, "model_dir": str(model_dir)}})
    kept = keep.export_from_checkpoint(run, 1, None, cfg_run)
    assert kept["step"] == 1 and Path(kept["lora"]).name == "song-chosen.safetensors"
    assert set(kept) == {"lora", "sa3_lora", "notice", "license", "step"}
    for key in ("lora", "sa3_lora"):
        a, b = load_file(str(live[key])), load_file(kept[key])
        assert set(a) == set(b)
        for k in a:
            assert torch.equal(a[k], b[k]), k
    assert Path(kept["license"]).read_bytes() == live["license"].read_bytes()
    assert not list(run.glob(".keep-*"))  # the staging folder is gone


def test_keep_reads_only_the_adapted_base_weights(tmp_path, monkeypatch):
    stage, model, cfg = make_stage("dora-rows", True, tmp_path=tmp_path)
    write_model_dir(tmp_path / "model", model, cfg, tmp_path / "LICENSE.md")
    stage.load_trainable({})
    modules = sorted({name for name, _ in stage.lora_layers})
    read: list[str] = []
    real = safe_open

    class Spy:
        def __init__(self, *a, **k):
            self.inner = real(*a, **k)

        def __enter__(self):
            self.f = self.inner.__enter__()
            return self

        def __exit__(self, *a):
            return self.inner.__exit__(*a)

        def keys(self):
            return self.f.keys()

        def get_tensor(self, key):
            read.append(key)
            return self.f.get_tensor(key)

    monkeypatch.setattr(keep, "safe_open", Spy)
    stream = keep.base_weights(tmp_path / "model" / "model.safetensors", modules, torch.float32)
    first = next(stream)[0]
    assert read == [keep.base_key(first)]  # one weight in memory at a time
    weights = [first, *(module for module, _ in stream)]
    assert set(weights) == set(modules)
    assert sorted(read) == sorted(keep.base_key(m) for m in modules)
    assert not any(k.startswith("pretransform.") for k in read)


# ---- family: licence, files, build

def test_resolve_refuses_without_the_licence(monkeypatch):
    import huggingface_hub

    def no_download(*a, **k):
        raise AssertionError("nothing may be downloaded before the licence is accepted")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", no_download)
    family = fam.StableAudio3Family()
    for cfg in ({}, {"license_accepted": False}, {"license_accepted": "true"}):
        with pytest.raises(fam.LicenseNotAccepted):
            family.resolve({"variant": "small-music-base", **cfg})


def test_resolve_downloads_without_svd_bases_and_redirects_t5gemma(tmp_path, monkeypatch):
    import huggingface_hub

    _, cfg = tiny_model()
    licence = tmp_path / "src-LICENSE.md"
    licence.write_text("licence\n", encoding="utf-8")
    model, _ = tiny_model()
    folder = write_model_dir(tmp_path / "repo", model, cfg, licence)
    calls = []

    def fake_download(repo, allow_patterns=None, cache_dir=None, **kw):
        calls.append((repo, allow_patterns, kw))
        return str(folder)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    files = fam.StableAudio3Family().resolve({"variant": "medium-base", "license_accepted": True})
    repo, patterns, kw = calls[0]
    assert repo == "stabilityai/stable-audio-3-medium-base" and not kw.get("local_files_only")
    assert "svd_bases.pt" not in patterns and not any(p in ("*", "*.pt") for p in patterns)
    prompt = files.model_config["model"]["conditioning"]["configs"][0]["config"]
    assert "repo_id" not in prompt and "subfolder" not in prompt
    assert Path(prompt["model_path"]) == folder / st.TEXT_FOLDER
    raw = json.loads(files.config_path.read_text(encoding="utf-8"))
    assert raw["model"]["conditioning"]["configs"][0]["config"]["repo_id"]  # the file itself is not changed
    assert files.license_path == folder / "LICENSE.md" and files.variant == "medium-base"


def test_build_checks_keys_and_the_licence():
    from rulzmusic.train import RunConfig

    def cfg(model):
        return RunConfig.from_dict({"family": "stableaudio3", "dataset": ".", "output_dir": ".", "model": model})

    with pytest.raises(ValueError, match="unknown model keys"):
        build(cfg({"variant": "small-music-base", "lokr_factor": 4}))
    with pytest.raises(fam.LicenseNotAccepted):
        build(cfg({"variant": "small-music-base", "adapter": "dora-rows"}))


def test_family_constants():
    f = fam.StableAudio3Family()
    assert (f.name, f.label, f.gated) == ("stableaudio3", "Stable Audio 3", False)
    assert f.variants == ("small-music-base", "small-sfx-base", "medium-base")
    assert f.LICENSE_NAME == "Stability AI Community License" and f.LICENSE_URL == "https://stability.ai/license"
    assert f.REGISTER_URL == "https://stability.ai/community-license"
    assert f.GEMMA_URL == "https://ai.google.dev/gemma/terms"
    assert f.stages["acoustic"].supports_lyrics is False


# ---- renders

def test_render_writes_a_wav_with_the_base_sampler(tmp_path):
    import soundfile as sf

    stage, _, _ = make_stage()
    nets = stage.load_trainable({})
    out = stage.render_all(nets, [{"name": "in style", "caption": "lofi"}], 1.0, 7, 2, 3.0, tmp_path, 4)
    assert len(out) == 1 and out[0]["step"] == 4 and out[0]["name"] == "in_style"
    data, sr = sf.read(out[0]["path"])
    assert sr == st.SAMPLE_RATE and data.shape == (st.SAMPLE_RATE, 2)


def test_render_captions_are_encoded_once_and_the_text_encoder_loads_only_for_new_ones(tmp_path, monkeypatch):
    """A probe set renders once per seed and again at every probe step with the same captions: the text encoder used
    to be loaded (and freed) for every one of those calls. Now each caption is encoded once, the encoder is loaded
    only for a caption not seen before and freed before the songs render, and the renders are unchanged."""
    stage, _, _ = make_stage()
    nets = stage.load_trainable({})
    prompts = [{"name": "a", "caption": "lofi"}, {"name": "b", "caption": "jazz"}, {"name": "c", "caption": "lofi"}]
    reference = stage.adapted_wave(nets["dit"], "jazz", 1.0, 3, 2, 3.0, torch.device("cpu"))
    stage._render_prompts.clear()

    loads, encoded = [], []
    real_load = stage._tokenizer_and_text_encoder
    real_encode = stage.encode_prompts
    tokenizer, encoder = FakeTokenizer(), FakeEncoder()
    encoder.load_state_dict(stage._text_encoder.state_dict())

    def load(device):  # a stage on real files loads the encoder again after it was freed
        if stage._text_encoder is None:
            loads.append(1)
            stage._tokenizer, stage._text_encoder = tokenizer, encoder
        return real_load(device)

    monkeypatch.setattr(stage, "_tokenizer_and_text_encoder", load)
    monkeypatch.setattr(stage, "encode_prompts", lambda p, d=None: (encoded.extend(p), real_encode(p, d))[1])
    monkeypatch.setattr(stage, "_reloadable", lambda: True)
    stage._text_encoder = stage._tokenizer = None

    for step in (0, 10):
        for seed in (1, 2, 3):
            stage.render_all(nets, prompts, 1.0, seed, 2, 3.0, tmp_path, step)
            assert stage._text_encoder is None  # freed again after each set
    assert sorted(encoded) == ["jazz", "lofi"]  # each caption once over 6 render sets
    assert len(loads) == 1
    stage.render_all(nets, [{"name": "d", "caption": "new"}], 1.0, 1, 2, 3.0, tmp_path, 20)
    assert len(loads) == 2 and encoded[-1] == "new"
    again = stage.adapted_wave(nets["dit"], "jazz", 1.0, 3, 2, 3.0, torch.device("cpu"))
    assert torch.equal(again, reference)


def test_same_is_read_from_disk_once_and_kept_in_system_ram_between_render_sets(tmp_path, monkeypatch):
    """SAME used to be dropped after every render set and read from model.safetensors again by the next one (every
    seed of every probe set). Now a render set moves it to system RAM and the next one moves it back to the device;
    only the cache's release (after encoding) still drops it."""
    import rulzmusic.families.stableaudio3.vendor.loading_utils as loading

    moves, loads = [], []

    class Tracked(torch.nn.Linear):
        def to(self, *args, **kw):
            moves.append(str(args[0]))
            return super().to(*args, **kw)

    def fake_load(config_path, ckpt_path, device="cpu"):
        loads.append(ckpt_path)
        return Tracked(2, 2)

    monkeypatch.setattr(loading, "load_autoencoder", fake_load)
    codec = fam.StableAudio3Codec(tmp_path / "model_config.json", tmp_path / "model.safetensors", device="cpu",
                                  chunked=False)
    first = codec.autoencoder
    assert len(loads) == 1 and moves == ["cpu"]  # read on the CPU, then moved to the device
    codec.offload()
    assert moves == ["cpu"] * 2 and codec._autoencoder is first
    assert codec.autoencoder is first and moves == ["cpu"] * 3  # back to the device, not read again
    assert codec.autoencoder is first and len(moves) == 3  # no move when it was not offloaded
    codec.release()
    codec.autoencoder
    assert len(loads) == 2  # a release still drops it

    stage, _, _ = make_stage()
    nets = stage.load_trainable({})
    calls = []

    class KeptCodec(FakeCodec):
        def offload(self) -> None:
            calls.append("offload")

        def release(self) -> None:
            calls.append("release")

    stage.codec = KeptCodec()
    monkeypatch.setattr(stage, "_reloadable", lambda: True)
    for seed in (1, 2, 3):
        stage.render_all(nets, [{"name": "a", "caption": "lofi"}], 1.0, seed, 2, 3.0, tmp_path, 0)
    assert calls == ["offload"] * 3
    stage.release_encoders()  # after encoding the cache
    assert calls[-1] == "release"


# ---- the whole run through train.run (encode, train, render, export, Keep via the CLI)

def _songs(folder: Path, n: int = 3) -> Path:
    import soundfile as sf

    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        wave = (rng.standard_normal((st.SAMPLE_RATE * (2 + i), 2)) * 0.1).astype(np.float32)
        sf.write(str(folder / f"song{i}.wav"), wave, st.SAMPLE_RATE)
        (folder / f"song{i}.json").write_text(json.dumps({"caption": f"test groove {i}", "bpm": 100 + i}),
                                              encoding="utf-8")
    return folder


def _run_config(tmp_path: Path, probes: dict | None = None):
    from rulzmusic.train import RunConfig

    return RunConfig.from_dict({
        "family": "stableaudio3", "dataset": str(_songs(tmp_path / "songs")), "output_dir": str(tmp_path / "out"),
        "name": "e2e", "model": {"variant": "small-music-base", "adapter": "dora-rows", "model_dtype": "float32",
                                 "device": "cpu", "max_seconds": 4.0},
        "train": {"steps": 2, "lr": 1e-3, "timestep_mode": "reference", "caption_dropout": 0.1},
        "samples": {"every": 0, "at_start": False, "seconds": 1.0, "steps": 2, "guidance": 3.0},
        "probes": probes})


@pytest.mark.parametrize("with_probes", [False, True])
def test_a_whole_run_encodes_trains_renders_and_exports(tmp_path, with_probes):
    from rulzmusic import train as cli

    cfg = _run_config(tmp_path, {"seeds": [3], "scores": []} if with_probes else None)
    stage, _, _ = make_stage("dora-rows", tmp_path=tmp_path, max_seconds=4.0)
    family = fam.StableAudio3Family(settings=stage.settings)
    family.stages = {"acoustic": stage}
    job = tmp_path / "job"
    written = cli.run(cfg, family_factory=lambda c: (family, stage), job_dir=job)
    assert {"lora", "sa3_lora", "notice", "license"} <= set(written)
    for key in ("lora", "sa3_lora", "notice", "license"):
        assert Path(written[key]).is_file()
    assert written["samples"] and all(Path(p).is_file() for p in written["samples"])
    status = json.loads((job / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "done" and set(status["exports"]) == {"lora", "sa3_lora", "notice", "license", "workflow"}
    cache = next((tmp_path / "songs" / ".rulz_cache").iterdir())
    assert "stableaudio3" in cache.name and list(cache.glob("*.pt"))
    entry = torch.load(next(cache.glob("*.pt")), weights_only=True)
    assert {"latents", "silence_latents", "prompt_hidden", "prompt_mask", "seconds_total"} <= set(entry)
    if with_probes:
        assert all("_s3" in Path(p).stem for p in written["samples"])
        assert not any("instrumental" in Path(p).stem for p in written["samples"])  # no lyrics: no such probe


def test_keep_through_the_cli_prints_only_json(tmp_path):
    import os
    import subprocess
    import sys

    from rulzmusic import train as cli

    cfg = _run_config(tmp_path)
    stage, model, mcfg = make_stage("dora-rows", tmp_path=tmp_path, max_seconds=4.0)
    model_dir = write_model_dir(tmp_path / "model", model, mcfg, tmp_path / "LICENSE.md")
    cfg.model["model_dir"] = str(model_dir)
    family = fam.StableAudio3Family(settings=stage.settings)
    family.stages = {"acoustic": stage}
    cli.run(cfg, family_factory=lambda c: (family, stage), job_dir=tmp_path / "job")
    app = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(app), "CUDA_VISIBLE_DEVICES": "-1"}
    done = subprocess.run([sys.executable, "-m", "rulzmusic.export_checkpoint", str(tmp_path / "out"), "--step", "2",
                           "--name", "kept"], cwd=app, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)  # a fresh process: nothing else on stdout
    assert result["step"] == 2 and Path(result["sa3_lora"]).is_file() and Path(result["notice"]).is_file()


def test_build_with_local_files_loads_the_weights_from_model_safetensors(tmp_path):
    from rulzmusic.train import RunConfig

    model, cfg = tiny_model()
    licence = tmp_path / "LICENSE.md"
    licence.write_text("licence\n", encoding="utf-8")
    folder = write_model_dir(tmp_path / "repo", model, cfg, licence)
    run_cfg = RunConfig.from_dict({"family": "stableaudio3", "dataset": ".", "output_dir": ".", "model": {
        "variant": "small-music-base", "model_dtype": "float32", "device": "cpu", "license_accepted": True,
        "model_dir": str(folder)}})
    family, stage = build(run_cfg)
    assert stage.files is not None and stage.files.root == folder and family.codec.chunked is True
    assert all(f.producer != "unresolved" for f in stage.cache_fields())
    nets = stage.load_trainable(run_cfg.model)
    loaded = {k.replace(".parametrizations.weight.original", ".weight"): v
              for k, v in nets["dit"].state_dict().items() if "parametrizations.weight.0." not in k}
    source = model.state_dict()
    assert set(loaded) == set(source)
    for key, value in loaded.items():
        assert torch.equal(value, source[key]), key
    assert stage.license_file() == folder / "LICENSE.md"


# ---- SAME chunked encode and one text-encoder load per encode run

def test_codec_encodes_in_chunks_as_the_official_pretransform():
    from rulzmusic.families.stableaudio3.vendor.factory import create_autoencoder_from_config
    from rulzmusic.families.stableaudio3.vendor.models.pretransforms import AutoencoderPretransform

    cfg = st.tiny_model_config(medium_like=True)
    torch.manual_seed(0)
    ae = create_autoencoder_from_config(cfg["model"], st.SAMPLE_RATE).eval()
    official = AutoencoderPretransform(ae, chunked=cfg["model"]["pretransform"]["chunked"])
    codec = fam.StableAudio3Codec(autoencoder=ae, chunked=True)
    audio = torch.randn(2, 300 * st.DOWNSAMPLING) * 0.1  # longer than one 128-frame chunk
    with torch.no_grad():
        torch.manual_seed(5)
        want = official.encode(ae.preprocess_audio_for_encoder(audio, st.SAMPLE_RATE))
        torch.manual_seed(5)
        got = codec.encode(audio)
    assert got.shape == (1, 300, 16) and torch.equal(got, want.transpose(1, 2))
    stage, _, _ = make_stage()
    assert stage.cache_settings()["codec_chunked"] is True  # the tiny config, like the real ones, says chunked


def test_the_text_encoder_is_loaded_once_per_encode_run(tmp_path, monkeypatch):
    import transformers

    from rulzmusic import train as cli
    from rulzmusic.families.stableaudio3.family import files_in

    loads = []

    def fake_load(folder, config=None, **kw):
        loads.append(folder)
        return FakeEncoder()

    monkeypatch.setattr(transformers.T5GemmaEncoderModel, "from_pretrained", staticmethod(fake_load))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda folder: FakeTokenizer()))
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained",
                        staticmethod(lambda folder: types.SimpleNamespace()))
    model, cfg = tiny_model()
    licence = tmp_path / "L.md"
    licence.write_text("x", encoding="utf-8")
    files = files_in(write_model_dir(tmp_path / "repo", model, cfg, licence), "medium-base")
    stage = st.StableAudio3Stage(st.SA3Settings(variant="medium-base", model_dtype="float32", device="cpu",
                                                max_seconds=4.0), files, codec=FakeCodec())
    family = fam.StableAudio3Family(settings=stage.settings)
    family.stages = {"acoustic": stage}
    run_cfg = _run_config(tmp_path)
    items = cli.encode_dataset(run_cfg, family, stage)
    assert len(items) == 3 and len(loads) == 1
    assert stage._text_encoder is None  # released after the run


# ---- ComfyUI DoRA scale and the all-or-nothing install

def _comfy_weight(base: torch.Tensor, comfy: dict, stem: str) -> torch.Tensor:
    """ComfyUI's LoRA / DoRA math (comfy/weight_adapter: LoRAAdapter.calculate_weight, base.weight_decompose)."""
    w = base.float().clone()
    up, down = comfy[f"{stem}.lora_B.weight"].float(), comfy[f"{stem}.lora_A.weight"].float()
    alpha = float(comfy[f"{stem}.alpha"]) / down.shape[0]
    diff = torch.mm(up.flatten(1), down.flatten(1)).reshape(w.shape)
    scale = comfy.get(f"{stem}.dora_scale")
    if scale is None:
        return w + alpha * diff
    calc = w + alpha * diff
    assert scale.shape[0] == w.shape[0] and scale.ndim == w.ndim  # the output (row) axis
    norm = w.reshape(w.shape[0], -1).norm(dim=1, keepdim=True).reshape(w.shape[0], *[1] * (w.dim() - 1))
    return calc * (scale.float() / (norm + torch.finfo(w.dtype).eps))


@pytest.mark.parametrize("adapter,medium", [("lora", False), ("dora-rows", True)])
def test_comfyui_math_gives_the_adapted_weight(tmp_path, adapter, medium):
    stage, model, _ = make_stage(adapter, medium, tmp_path=tmp_path)
    stage.load_trainable({})
    with torch.no_grad():
        for _, p in stage.lora_layers:
            p.lora_A.copy_(p.lora_A.half().float())
            p.lora_B.copy_((torch.randn(p.lora_B.shape) * 0.1).half().float())
            if hasattr(p, "magnitude"):
                p.magnitude.mul_(1 + 0.2 * torch.randn(p.magnitude.shape))
    comfy = load_file(str(stage.export_run(tmp_path / "out", "c", {"steps": 1})["lora"]))
    worst = 0.0
    for name, module in model.model.named_modules():
        params = getattr(module, "parametrizations", None)
        if params is None or not hasattr(params, "weight"):
            continue
        stem = "diffusion_model." + name[len("model."):]
        got = _comfy_weight(params.weight.original.detach(), comfy, stem)
        worst = max(worst, float((got - module.weight.detach()).abs().max()))
    assert worst < 1e-5


def _fail_on_nth_replace(monkeypatch, n: int):
    real = export.os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        if Path(src).parent.name.startswith(".export-") and not Path(dst).parent.name.startswith(".export-"):
            # a new file moved from the staging folder to its final name (not a temporary file or a backup)
            calls["n"] += 1
            if calls["n"] == n:
                raise PermissionError("file in use")
        return real(src, dst)

    monkeypatch.setattr(export.os, "replace", flaky)


def test_live_export_failure_leaves_the_earlier_set(tmp_path, monkeypatch):
    stage, _, _ = make_stage("dora-rows", True, tmp_path=tmp_path)
    stage.load_trainable({})
    out = tmp_path / "out"
    first = stage.export_run(out, "x", {"steps": 1})
    before = {k: p.read_bytes() for k, p in first.items()}
    with torch.no_grad():
        for _, p in stage.lora_layers:
            p.lora_B.add_(0.5)
    _fail_on_nth_replace(monkeypatch, 3)  # the third new file cannot be moved in
    with pytest.raises(PermissionError):
        stage.export_run(out, "x", {"steps": 2})
    assert {k: p.read_bytes() for k, p in first.items()} == before
    assert sorted(p.name for p in out.iterdir()) == sorted(p.name for p in first.values())  # no staging or backups
    monkeypatch.undo()
    second = stage.export_run(out, "x", {"steps": 2})
    assert second["lora"].read_bytes() != before["lora"]
    assert sorted(p.name for p in out.iterdir()) == sorted(p.name for p in first.values())


def test_keep_failure_leaves_the_earlier_keep(tmp_path, monkeypatch):
    from rulzmusic.train import RunConfig

    stage, model, cfg = make_stage("dora-rows", True, tmp_path=tmp_path)
    model_dir = write_model_dir(tmp_path / "model", model, cfg, tmp_path / "LICENSE.md")
    nets = stage.load_trainable({})
    run = tmp_path / "run"
    for step in (1, 2):
        with torch.no_grad():
            for _, p in stage.lora_layers:
                p.lora_B.add_(0.1 * step)
        ck = run / "checkpoints" / f"checkpoint-{step:06d}"
        ck.mkdir(parents=True)
        save_file({k: v.detach().contiguous() for k, v in trainable_parameters(nets).items()},
                  str(ck / "trainable.safetensors"))
        (ck / "state.json").write_text(json.dumps({"format": 1, "step": step}), encoding="utf-8")
    cfg_run = RunConfig.from_dict({
        "family": "stableaudio3", "dataset": str(tmp_path), "output_dir": str(run), "name": "song",
        "model": {"variant": "medium-base", "adapter": "dora-rows", "model_dtype": "float32", "max_seconds": 8.0,
                  "model_dir": str(model_dir)}})
    kept = keep.export_from_checkpoint(run, 1, "pick", cfg_run)
    before = {k: Path(v).read_bytes() for k, v in kept.items() if k != "step"}
    _fail_on_nth_replace(monkeypatch, 2)
    with pytest.raises(PermissionError):
        keep.export_from_checkpoint(run, 2, "pick", cfg_run)
    assert {k: Path(v).read_bytes() for k, v in kept.items() if k != "step"} == before
    assert not [p for p in run.iterdir() if p.name.startswith(".")]
