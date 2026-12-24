"""Regression tests for the review findings on M1: cache keys and names, producer fingerprints, resume with
dropout, sidecar paths, context latents, tiled VAE joins, NaN padding, empty parameters, device placement, the PEFT
folder, the batch guard and window limits."""
from __future__ import annotations

import json
import os
import shutil
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import fakes
from rulzmusic import train as cli
from rulzmusic.core.config import LoopConfig
from rulzmusic.core.loop import train, trainable_parameters
from rulzmusic.core.losses import masked_ce, masked_mse
from rulzmusic.core.window import Window, pick_window
from rulzmusic.families.acestep15 import export as ace_export
from rulzmusic.families.acestep15 import stage as ace_stage
from rulzmusic.families.acestep15.family import AceStepCodec
from rulzmusic.families.acestep15.stage import (AceStepAcousticStage, AceStepFiles, AceStepSettings,
                                                build_context_latents, fingerprint)

from test_acestep15_stage import cached_item, fake_files, tiny_model, tiny_stage
from test_cli import CliFakeStage, _run, _song

warnings.filterwarnings("ignore")


# ---- 1. sidecar edits and stage settings invalidate cached entries

def test_sidecar_edit_leaves_no_stale_cache(tmp_path):
    audio = _song(tmp_path / "data", "s0", caption="first", lyrics="la")
    _song(tmp_path / "data", "s1", caption="other")
    _run(tmp_path, CliFakeStage(), steps=2)
    same = CliFakeStage()
    _run(tmp_path, same, steps=2)
    assert same.built == []
    (audio.parent / "s0.caption.txt").write_text("second", encoding="utf-8")  # the audio file is untouched
    edited = CliFakeStage()
    _run(tmp_path, edited, steps=2)
    assert edited.built == ["s0.wav"]
    (audio.parent / "s0.json").write_text(json.dumps({"bpm": 90}), encoding="utf-8")
    json_edit = CliFakeStage()
    _run(tmp_path, json_edit, steps=2)
    assert json_edit.built == ["s0.wav"]


def test_cached_entries_store_an_item_key(tmp_path):
    _song(tmp_path / "data", "s0", caption="a")
    _run(tmp_path, CliFakeStage(), steps=2)
    entries = list((tmp_path / "data" / ".rulz_cache" / "fake-v1").glob("*.pt"))
    assert len(entries) == 1
    key = torch.load(entries[0], map_location="cpu", weights_only=True)["item_key"]
    assert isinstance(key, str) and len(key) == 64


def test_cache_relevant_stage_settings_invalidate_cache(tmp_path):
    class Tagged(CliFakeStage):
        tag_position = "prepend"

        def cache_settings(self):
            return {"tag_position": self.tag_position}

    _song(tmp_path / "data", "s0", caption="a")
    _run(tmp_path, Tagged(), steps=2)
    same = Tagged()
    _run(tmp_path, same, steps=2)
    assert same.built == []
    other = Tagged()
    other.tag_position = "append"
    _run(tmp_path, other, steps=2)
    assert other.built == ["s0.wav"]


def test_acestep_stage_lists_its_cache_relevant_settings():
    stage = AceStepAcousticStage(AceStepSettings(tag_position="append", cache_max_seconds=60.0, model_dtype="float16",
                                                 vae_dtype="float32"))
    assert stage.cache_settings() == {"tag_position": "append", "cache_max_seconds": 60.0,
                                      "model_dtype": "float16", "vae_dtype": "float32",
                                      "loudness_lufs": None, "audio_source": "mix"}


# ---- 2. cache names

def test_cache_names_of_distinct_files_never_collide(tmp_path):
    ds = tmp_path / "ds"
    rels = ["song.wav", "song.mp3", "a/b.wav", "a__b.wav", "A/B.wav", "x y/z?.wav"]
    names = {cli._cache_name(ds / r, ds) for r in rels}
    assert len(names) == len(rels)
    for name in names:
        assert name.endswith(".pt") and "/" not in name and "\\" not in name and "?" not in name and " " not in name
    assert cli._cache_name(ds / "a/b.wav", ds) == cli._cache_name(ds / "a" / "b.wav", ds)  # stable


def test_colliding_looking_files_each_get_their_own_cache_entry(tmp_path):
    data = tmp_path / "data"
    _song(data, "song", caption="wav")
    (data / "song.mp3").write_bytes(b"ID3 fake")
    _song(data / "a", "b", caption="nested")
    _song(data, "a__b", caption="flat")
    stage = CliFakeStage()
    _run(tmp_path, stage, steps=2)
    assert len(stage.built) == 4
    assert len(list((data / ".rulz_cache" / "fake-v1").glob("*.pt"))) == 4
    again = CliFakeStage()
    _run(tmp_path, again, steps=2)
    assert again.built == []


def test_a_stale_cache_clean_up_deletes_only_the_files_the_cache_names(tmp_path):
    _song(tmp_path / "data", "s0", caption="a")
    _song(tmp_path / "data", "Loud One", caption="b")
    (tmp_path / "data" / "Loud One.wav").rename(tmp_path / "data" / "Loud One.WAV")
    _run(tmp_path, CliFakeStage(), steps=2)
    cache = tmp_path / "data" / ".rulz_cache" / "fake-v1"
    ours = sorted(p.name for p in cache.glob("*.pt"))
    assert len(ours) == 2
    # files of the user's in the same folder (cache_dir can be any folder), some with names close to the cache's
    theirs = ["model.pt", "checkpoint-1234567890.pt", "epoch-0000000001.pt", "song.wav-012345678.pt",
              "my song.wav-0123456789.pt", "song.txt-0123456789.pt"]
    for name in theirs:
        (cache / name).write_bytes(b"not ours")
    (cache / "gone.flac-0123456789.pt").write_bytes(b"an entry of a song that was removed")
    (cache / "manifest.json").write_text("{broken", encoding="utf-8")  # no readable manifest: the cache is stale
    again = CliFakeStage()
    _run(tmp_path, again, steps=2)
    assert sorted(again.built) == ["Loud One.WAV", "s0.wav"]  # the stale entries are not reused
    assert sorted(p.name for p in cache.glob("*.pt")) == sorted(ours + theirs)
    assert all((cache / name).read_bytes() == b"not ours" for name in theirs)


# ---- 3. producer fingerprints

def test_fingerprints_cover_config_and_weight_mtime(tmp_path):
    files = fake_files(tmp_path)
    (files.text_encoder_dir / "tokenizer.json").write_text("{\"a\": 1}", encoding="utf-8")
    (files.text_encoder_dir / "tokenizer_config.json").write_text("{\"b\": 1}", encoding="utf-8")
    stage = AceStepAcousticStage(AceStepSettings(), files)
    base = stage.fingerprints()

    (files.vae_dir / "config.json").write_text("{ }", encoding="utf-8")  # same size, other content
    after_vae_config = stage.fingerprints()
    assert after_vae_config["vae"] != base["vae"] and after_vae_config["condition"] == base["condition"]

    (files.dit_dir / "config.json").write_text("{ }", encoding="utf-8")
    assert stage.fingerprints()["condition"] != base["condition"]

    before = stage.fingerprints()
    (files.text_encoder_dir / "tokenizer.json").write_text("{\"a\": 2}", encoding="utf-8")
    after_tok = stage.fingerprints()
    assert after_tok["condition"] != before["condition"]
    before = after_tok
    (files.text_encoder_dir / "tokenizer_config.json").write_text("{\"b\": 2}", encoding="utf-8")
    assert stage.fingerprints()["condition"] != before["condition"]

    before = stage.fingerprints()
    weight = files.vae_dir / "diffusion_pytorch_model.safetensors"
    stat = weight.stat()
    os.utime(weight, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))  # same name and size, newer file
    assert stage.fingerprints()["vae"] != before["vae"]


def test_fingerprints_do_not_depend_on_where_the_folders_are(tmp_path):
    """Files are ordered by name, not by full path: a moved tree (folders sorting the other way round) keeps the hash."""
    (tmp_path / "one").mkdir()
    one = fake_files(tmp_path / "one")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (one.text_encoder_dir / name).write_text("{}", encoding="utf-8")
    other_root = tmp_path / "two"
    other_root.mkdir()
    moved = {}
    for src, name in ((one.dit_dir, "b_dit"), (one.vae_dir, "c_vae"), (one.text_encoder_dir, "a_text")):
        shutil.copytree(src, other_root / name)  # copytree keeps the modification times
        moved[src] = other_root / name
    two = AceStepFiles("base", moved[one.dit_dir], moved[one.vae_dir], moved[one.text_encoder_dir],
                       moved[one.dit_dir] / "silence_latent.pt")
    assert AceStepAcousticStage(AceStepSettings(), one).fingerprints() == \
        AceStepAcousticStage(AceStepSettings(), two).fingerprints()


# ---- 4. resume with dropout, seeding

class DropoutFlowStage(fakes.FakeFlowStage):
    """The fake flow stage with a dropout layer in the net and an empty trainable placeholder next to it."""

    def load_trainable(self, cfg):
        torch.manual_seed(self.seed)
        net = nn.Sequential(nn.Linear(self.channels + 1 + self.cond_dim, 64), nn.Tanh(), nn.Dropout(0.5),
                            nn.Linear(64, self.channels))
        net.placeholder = nn.Parameter(torch.empty(0))
        return {"net": net}


def test_resume_is_exact_with_dropout_and_empty_placeholders(tmp_path):
    def run(cfg, resume_from=None, stop_after=None):
        stage = DropoutFlowStage()
        nets = stage.load_trainable(cfg)
        train(stage, stage.make_items(), cfg, nets=nets, resume_from=resume_from, stop_after=stop_after)
        return {k: v.detach().clone() for k, v in nets["net"].state_dict().items()}

    base = dict(lr=1e-2, batch_size=2, grad_accum=2, seed=5, lr_scheduler="cosine", warmup_steps=3,
                caption_dropout=0.3)
    straight = run(LoopConfig(steps=20, **base))
    run(LoopConfig(steps=20, save_every=10, output_dir=str(tmp_path), **base), stop_after=10)
    ckpt = tmp_path / "checkpoint-000010"
    names = json.loads((ckpt / "state.json").read_text(encoding="utf-8"))["param_names"]
    assert names and not any("placeholder" in n for n in names)
    resumed = run(LoopConfig(steps=20, **base), resume_from=ckpt)
    for name, value in straight.items():
        assert torch.allclose(value, resumed[name], atol=1e-6), name


def test_checkpoint_holds_the_global_rng_state(tmp_path):
    from safetensors.torch import load_file

    stage = DropoutFlowStage()
    cfg = LoopConfig(steps=2, lr=1e-3, output_dir=str(tmp_path))
    result = train(stage, stage.make_items(), cfg)
    saved = load_file(str(result.checkpoints[-1] / "rng.safetensors"))
    assert "torch_global" in saved and torch.equal(saved["torch_global"], torch.get_rng_state())


def test_empty_parameters_are_not_trainable_parameters():
    net = nn.Linear(2, 2)
    net.placeholder = nn.Parameter(torch.empty(0))
    assert net.placeholder.requires_grad
    assert sorted(trainable_parameters({"n": net})) == ["n.bias", "n.weight"]


def test_train_seeds_torch_before_loading_the_modules():
    drawn = []

    class Probe(fakes.FakeFlowStage):
        def load_trainable(self, cfg):
            drawn.append(float(torch.rand(1)))
            return super().load_trainable(cfg)

    for seed in (3, 3, 4):
        stage = Probe()
        train(stage, stage.make_items(), LoopConfig(steps=1, seed=seed))
    assert drawn[0] == drawn[1] != drawn[2]
    torch.manual_seed(3)
    assert drawn[0] == float(torch.rand(1))


def test_cli_run_seeds_torch_before_loading_the_modules(tmp_path):
    drawn = []

    class Probe(CliFakeStage):
        def load_trainable(self, cfg):
            drawn.append(float(torch.rand(1)))
            return super().load_trainable(cfg)

    _song(tmp_path / "data", "s0", caption="a")
    for seed in (1, 1):
        _run(tmp_path, Probe(), steps=1)
    assert drawn[0] == drawn[1]
    torch.manual_seed(1)  # _run trains with seed 1
    assert drawn[0] == float(torch.rand(1))


# ---- 5. sidecars of dotted names

def test_dotted_audio_names_read_their_own_json(tmp_path):
    audio = _song(tmp_path, "song.v2")
    (tmp_path / "song.v2.json").write_text(json.dumps({"caption": "right", "bpm": 100}), encoding="utf-8")
    (tmp_path / "song.json").write_text(json.dumps({"caption": "wrong", "bpm": 50}), encoding="utf-8")
    item = cli.read_sidecars(audio)
    assert item["caption"] == "right" and item["bpm"] == 100
    only_other = _song(tmp_path, "take.2")
    (tmp_path / "take.json").write_text(json.dumps({"caption": "someone else"}), encoding="utf-8")
    assert cli.read_sidecars(only_other)["caption"] == ""


def test_json_lyrics_get_unix_line_endings(tmp_path):
    audio = _song(tmp_path, "song", meta={"lyrics": "[Verse]\r\nla la\rlo lo\n"})
    assert cli.read_sidecars(audio)["lyrics"] == "[Verse]\nla la\nlo lo\n"


# ---- 6. context latents

def test_context_latents_tile_a_short_silence_latent_for_long_songs():
    silence = torch.arange(6, dtype=torch.float32).view(1, 6, 1).expand(1, 6, 64).clone()
    context = build_context_latents(silence, 20, torch.float32)
    assert context.shape == (20, 128)
    assert context[:, 0].tolist() == [0, 1, 2, 3, 4, 5] * 3 + [0, 1]
    assert (context[:, 64:] == 1).all()
    assert build_context_latents(silence, 6, torch.float32)[:, 0].tolist() == [0, 1, 2, 3, 4, 5]


def test_context_mask_is_made_on_the_source_device():
    silence = torch.empty(1, 6, 64, device="meta")
    context = build_context_latents(silence, 9, torch.float32)
    assert context.device.type == "meta" and context.shape == (9, 128)


# ---- 7. tiled VAE encode

class _Dist:
    def __init__(self, x):
        self.x = x

    def sample(self):
        return self.x

    def mode(self):
        return self.x


class CeilVAE(nn.Module):
    """One latent frame per 1920-sample hop (a partial last hop counts as one, zero padded); a frame is the sum of
    its hop's samples, so it depends on nothing outside the hop."""

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))

    def encode(self, x):
        n = x.shape[-1]
        frames = -(-n // 1920)
        padded = nn.functional.pad(x.mean(1, keepdim=True), (0, frames * 1920 - n))
        pooled = padded.view(x.shape[0], 1, frames, 1920).sum(-1)
        return types.SimpleNamespace(latent_dist=_Dist(pooled.expand(-1, 64, -1).contiguous()))


@pytest.mark.parametrize("samples", [1920 * 47, 1920 * 47 + 1, 1920 * 47 + 1919, 19200 * 3, 19200 * 3 + 7,
                                     11520 * 4, 11520 * 4 + 1, 11520 * 2 + 3840, 1920 * 5 + 11])
def test_tiled_encode_equals_one_shot_at_every_length(samples):
    codec = AceStepCodec(vae=CeilVAE(), dtype="float32", device="cpu")
    wave = torch.randn(1, 2, samples, generator=torch.Generator().manual_seed(samples))
    one_shot = codec.encode(wave, chunk_seconds=1000, deterministic=True)
    tiled = codec.encode(wave, chunk_seconds=0.4, overlap=3840, deterministic=True)  # 10-hop chunks, 2-hop overlap
    assert one_shot.shape[1] == -(-samples // 1920)
    assert tiled.shape == one_shot.shape and torch.allclose(tiled, one_shot)


def test_tiled_encode_rejects_chunks_that_do_not_fall_on_the_vae_hop():
    codec = AceStepCodec(vae=CeilVAE(), dtype="float32", device="cpu")
    with pytest.raises(ValueError, match="hop"):
        codec.encode(torch.randn(1, 2, 48000), chunk_seconds=0.4, overlap=3000)


# ---- 8. NaN padding

def test_nan_padding_gives_finite_gradients_in_mse():
    pred = torch.randn(2, 5, 3)
    target = torch.randn(2, 5, 3)
    pred[1, 3:] = float("nan")
    target[1, 3:] = float("nan")
    pred.requires_grad_(True)
    mask = torch.tensor([[True] * 5, [True] * 3 + [False] * 2])
    loss = masked_mse(pred, target, mask)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(pred.grad).all()
    assert (pred.grad[1, 3:] == 0).all() and pred.grad[0].abs().sum() > 0


@pytest.mark.parametrize("codebooks", [0, 2])
def test_nan_padding_gives_finite_gradients_in_ce(codebooks):
    shape = (2, 5, codebooks, 7) if codebooks else (2, 5, 7)
    logits = torch.randn(shape)
    targets = torch.randint(0, 7, shape[:-1])
    logits[1, 3:] = float("nan")
    logits.requires_grad_(True)
    mask = torch.tensor([[True] * 5, [True] * 3 + [False] * 2])
    loss = masked_ce(logits, targets, mask)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()


# ---- 10. only the decoder goes to the training device, RoPE stays float32

def test_load_trainable_moves_only_the_decoder_to_the_device():
    stage = tiny_stage(device="meta")
    nets = stage.load_trainable(None)
    model = nets["dit"]
    assert all(p.device.type == "meta" for p in model.decoder.parameters())
    assert model.null_condition_emb.device.type == "meta"
    for part in (model.encoder, model.tokenizer, model.detokenizer):
        assert all(p.device.type == "cpu" for p in part.parameters())
    assert stage.null_condition is not None and stage.null_condition.device.type == "cpu"


def test_official_model_keeps_rotary_inverse_frequencies_in_float32(tmp_path):
    model = tiny_model(seed=4)
    folder = tmp_path / "dit"
    model.save_pretrained(folder)
    loaded = ace_stage.load_official_model("base", folder, torch.bfloat16)
    freqs = {n: b for n, b in loaded.named_buffers() if n.endswith("inv_freq")}
    assert freqs
    reference = {n: b for n, b in tiny_model(seed=4).named_buffers() if n.endswith("inv_freq")}
    for name, buf in freqs.items():
        assert buf.dtype == torch.float32, name
        assert torch.equal(buf, reference[name]), name
    assert loaded.null_condition_emb.dtype == torch.bfloat16
    assert next(loaded.decoder.layers[0].self_attn.q_proj.parameters()).dtype == torch.bfloat16


# ---- 11. PEFT folder config

@pytest.fixture()
def lora_stage():
    stage = tiny_stage(seed=7)
    stage.load_trainable(None)
    return stage


def test_peft_config_is_minimal_and_widely_compatible(lora_stage, tmp_path):
    folder = lora_stage.export(fmt="peft_folder", path=tmp_path / "adapter")
    config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    assert config == {
        "peft_type": "LORA", "task_type": "FEATURE_EXTRACTION", "r": 4, "lora_alpha": 4.0, "lora_dropout": 0.0,
        "target_modules": ["k_proj", "o_proj", "q_proj", "v_proj"], "bias": "none", "fan_in_fan_out": False,
        "base_model_name_or_path": "ACE-Step/acestep-v15-base"}


def test_peft_config_lists_rank_patterns_only_when_ranks_differ(lora_stage):
    config = ace_export.peft_adapter_config(lora_stage.injected)
    assert "rank_pattern" not in config and "alpha_pattern" not in config
    injected = dict(lora_stage.injected)
    other = tiny_stage()
    other._model_factory = lambda: tiny_model()
    other.load_trainable({"rank": 2, "alpha": 2.0})
    injected["layers.0.self_attn.q_proj"] = next(iter(other.injected.values()))
    config = ace_export.peft_adapter_config(injected)
    assert config["rank_pattern"] == {"layers.0.self_attn.q_proj": 2}
    assert config["alpha_pattern"] == {"layers.0.self_attn.q_proj": 2.0}


def test_turbo_base_model_is_a_repo_id_with_the_subfolder_kept_apart(lora_stage, tmp_path):
    folder = ace_export.save_peft_folder(lora_stage.injected, tmp_path / "turbo", variant="turbo")
    config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    assert config["base_model_name_or_path"] == "ACE-Step/Ace-Step1.5"
    side = json.loads((folder / "rulzmusic_adapter.json").read_text(encoding="utf-8"))
    assert side["base_model"] == "ACE-Step/Ace-Step1.5" and side["base_model_subfolder"] == "acestep-v15-turbo"
    assert side["variant"] == "turbo"
    from safetensors import safe_open

    with safe_open(str(folder / "adapter_model.safetensors"), "pt") as f:
        assert f.metadata()["rulzmusic_base_model_subfolder"] == "acestep-v15-turbo"
    base = ace_export.save_peft_folder(lora_stage.injected, tmp_path / "base", variant="base")
    side = json.loads((base / "rulzmusic_adapter.json").read_text(encoding="utf-8"))
    assert side["base_model"] == "ACE-Step/acestep-v15-base" and side["base_model_subfolder"] == ""


# ---- 12. batch guard and resume_from

def test_collate_refuses_to_pad_different_lengths():
    stage = tiny_stage()
    a = stage.make_example(cached_item(9, seed=1), Window(0, 9, 9), np.random.default_rng(0), False)
    b = stage.make_example(cached_item(5, seed=2), Window(0, 5, 5), np.random.default_rng(0), False)
    with pytest.raises(ValueError, match="batch_size 1"):
        stage.collate([a, b])
    c = stage.make_example(cached_item(9, seed=3), Window(0, 9, 9), np.random.default_rng(0), False)
    assert stage.collate([a, c])["latents"].shape == (2, 9, 64)
    assert stage.collate([a])["latents"].shape == (1, 9, 64)


def test_collate_refuses_different_encoder_lengths():
    stage = tiny_stage()
    a = stage.make_example(cached_item(9, enc_len=9, seed=1), Window(0, 9, 9), np.random.default_rng(0), False)
    b = stage.make_example(cached_item(9, enc_len=4, seed=2), Window(0, 9, 9), np.random.default_rng(0), False)
    with pytest.raises(ValueError, match="batch_size 1"):
        stage.collate([a, b])


def test_run_config_takes_resume_from_and_passes_it_to_train(tmp_path):
    cfg = cli.RunConfig.from_dict({"family": "fake", "dataset": "d", "output_dir": "o", "resume_from": "ckpt"})
    assert cfg.resume_from == "ckpt"
    assert cli.RunConfig.from_dict({"family": "fake", "dataset": "d", "output_dir": "o"}).resume_from is None

    _song(tmp_path / "data", "s0", caption="a")

    def config(**extra):
        return cli.RunConfig.from_dict({
            "family": "fake", "dataset": str(tmp_path / "data"), "output_dir": str(tmp_path / "out"), "name": "t",
            "train": {"steps": 6, "lr": 3e-3, "seed": 1, "save_every": 3}, **extra})

    family = types.SimpleNamespace(settings=types.SimpleNamespace(variant="v1"))
    first = cli.run(config(), family_factory=lambda c: (family, CliFakeStage()))
    assert [Path(p).name for p in first["checkpoints"]] == ["checkpoint-000003", "checkpoint-000006"]
    resumed = cli.run(config(resume_from=str(tmp_path / "out" / "checkpoints" / "checkpoint-000003")),
                      family_factory=lambda c: (family, CliFakeStage()))
    assert [Path(p).name for p in resumed["checkpoints"]] == ["checkpoint-000006"]  # steps 4-6 only


# ---- 13. windows

def test_window_shorter_than_one_crop_multiple_is_an_error():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="max_length is shorter than one crop multiple"):
        pick_window(rng, 100, 5, 8)
    assert pick_window(rng, 100, 8, 8, "head") == Window(0, 8, 100)
    assert pick_window(rng, 4, 5, 8) == Window(0, 4, 4)  # a short song is still returned whole
    assert pick_window(rng, 100, 5, 8, "whole") == Window(0, 100, 100)
