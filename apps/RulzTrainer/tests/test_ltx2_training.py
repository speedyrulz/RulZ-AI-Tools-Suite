"""LTX-2.3 through the trainer on the CPU: the real training loop (Trainer.run) on a tiny LtxTransformer with the
caches written ahead (no VAE, text encoder or PyAV needed), batches with and without sound, the audio loss, the audio
LoRA layers kept off a silent batch's optimizer step, the single-stream model calls, the saved LoRA's names and
metadata, and the sampler's clip with sound."""
import contextlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from rulztrainer import archs
from rulztrainer import dataset as D
from rulztrainer import lora as L
from rulztrainer import trainer as T
from rulztrainer.config import TrainConfig
from rulztrainer.ltx2 import loading
from rulztrainer.ltx2.model import LtxTransformer
from rulztrainer.ltx2.sampler import audio_latent_frames

torch.set_num_threads(1)

TINY = dict(num_attention_heads=2, attention_head_dim=8, in_channels=16, out_channels=16, num_layers=2,
            cross_attention_dim=16, audio_num_attention_heads=2, audio_attention_head_dim=4, audio_in_channels=8,
            audio_out_channels=8, audio_cross_attention_dim=8)
TEXT = 16 + 8  # the cached features: video connector width + audio connector width
FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "ltx23_headers.json").read_text(encoding="utf-8"))
LICENSE = "LTX-2 Community License Agreement (test copy)"


def _tiny():
    torch.manual_seed(0)
    return LtxTransformer(**TINY).to(torch.bfloat16)


class TinyVAE(torch.nn.Module):
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))


CALLS: list = []  # (audio passed?) per training forward of the tiny model


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """A tiny LTX run: clips a.mp4 (with sound), b.mp4 (silent) and a picture c.png; which ones the dataset holds is
    the test's choice (make(names))."""
    arch = archs.arch_by_name("ltx2")

    def get_transformer(c, d, device=None):
        loading._remember_meta({"license": LICENSE, "model_version": "2.3.0"})
        return _tiny()

    for name, fn in (("resolve_for_config", lambda c: tmp_path),
                     ("get_transformer", get_transformer),
                     ("get_vae", lambda c, d: TinyVAE()),
                     ("sample", lambda *a, **k: torch.zeros(1, 16, 2, 2)),
                     ("decode_latents", lambda v, lat: torch.zeros(1, 3, 64, 64))):
        monkeypatch.setattr(arch, name, fn)
    monkeypatch.setattr("rulztrainer.comfy_files.resolve_downloads", lambda c, progress=None: c)
    monkeypatch.setattr(T, "detect_arch", lambda c, d: arch)
    monkeypatch.setattr(T.Trainer, "_save_history", lambda self, state="running": None)
    monkeypatch.setattr("rulztrainer.clips.video_info", lambda p: (64, 64, 48, 24.0))
    monkeypatch.setattr(D, "has_audio_stream", lambda p: Path(p).stem == "a")
    real_forward = LtxTransformer.forward

    def forward(self, *a, **k):
        if torch.is_grad_enabled():
            CALLS.append(k.get("audio") is not None)
        return real_forward(self, *a, **k)

    monkeypatch.setattr(LtxTransformer, "forward", forward)
    CALLS.clear()

    def make(names, **over):
        root = tmp_path / "set"
        root.mkdir(exist_ok=True)
        for n in names:
            path = root / n
            if path.suffix == ".png":
                Image.new("RGB", (64, 64), (90, 90, 90)).save(path)
            else:
                path.write_bytes(b"not decoded: the caches are written ahead")
            (root / f"{path.stem}.txt").write_text(f"a clip number {path.stem}", encoding="utf-8")
        cfg = TrainConfig(**{**dict(dataset_dir=str(root), output_dir=str(tmp_path / "out"), job_name="job",
                                    device="cpu", model_arch="ltx2", resolution=64, video_resolution=64,
                                    min_bucket_side=32, steps=4, save_every=0, sample_every=0, lora_rank=2,
                                    lora_alpha=2.0, optimizer="adamw", weight_decay=0.1, learning_rate=1e-3,
                                    warmup_steps=0, compile_model=False, caption_dropout=0.0, save_state=False,
                                    train_frames=9, batch_size=1), **over})
        _prepare(cfg)
        return cfg

    return make


def _prepare(cfg):
    """The caches of every item, written ahead (latents with their sound where the clip has it, text features)."""
    g = torch.Generator().manual_seed(1)
    for it in D.scan_dataset(cfg):
        it.latent_path.parent.mkdir(parents=True, exist_ok=True)
        h, w = it.height // 32, it.width // 32
        shape = (16, it.latent_frames, h, w) if it.frames > 1 else (16, h, w)
        tensors = {"latent": torch.randn(shape, generator=g)}
        if it.has_audio:
            tensors["audio"] = torch.randn(audio_latent_frames(it.audio_window[1]), 8, generator=g)
        save_file(tensors, str(it.latent_path))
        save_file({"embeds": torch.randn(32, TEXT, generator=g).to(torch.bfloat16)}, str(it.text_path))
    negative = T.Trainer.negative_prompt(SimpleNamespace(cfg=cfg, arch=archs.arch_by_name("ltx2")))
    for p in (D.dropout_prompt(cfg), *cfg.sample_prompts, negative, cfg.probe_face_prompt):
        path = D.text_cache_path(cfg, p or "")
        if not path.exists():
            save_file({"embeds": torch.randn(32, TEXT, generator=g).to(torch.bfloat16)}, str(path))


def _run(cfg):
    tr = T.Trainer(cfg)
    tr.run()
    return tr


def _saved(cfg):
    path = Path(cfg.output_dir) / cfg.job_name / f"{cfg.job_name}.safetensors"
    with safe_open(str(path), "pt") as f:
        meta = f.metadata() or {}
    return load_file(str(path)), meta


def _audio_b(state):
    arch = archs.arch_by_name("ltx2")
    return {k: v for k, v in state.items() if k.endswith(".lora_B.weight")
            and arch.audio_module(k[len("diffusion_model."):])}


def _video_b(state):
    arch = archs.arch_by_name("ltx2")
    return {k: v for k, v in state.items() if k.endswith(".lora_B.weight")
            and not arch.audio_module(k[len("diffusion_model."):])}


# ---------------------------------------------------------------- the training loop


def test_silent_batches_leave_the_audio_lora_alone(rig):
    cfg = rig(["b.mp4", "c.png"])
    tr = _run(cfg)
    st = json.loads((Path(cfg.output_dir) / "job" / "status.json").read_text(encoding="utf-8"))
    assert st["stage"] == "finished" and st["step"] == 4 and all(v == v for v in st["losses"])
    assert CALLS and not any(CALLS)  # the audio stream never ran
    assert tr.audio_gradless_names and all(archs.arch_by_name("ltx2").audio_module(n) for n in tr.audio_gradless_names)
    state, _ = _saved(cfg)
    assert all(float(v.abs().max()) == 0.0 for v in _audio_b(state).values())  # never stepped (weight decay too)
    assert any(float(v.abs().max()) > 0.0 for v in _video_b(state).values())


def test_batches_with_sound_train_the_audio_lora(rig):
    cfg = rig(["a.mp4"])
    _run(cfg)
    assert CALLS and all(CALLS)
    state, meta = _saved(cfg)
    assert any(float(v.abs().max()) > 0.0 for v in _audio_b(state).values())
    assert meta.get("license") == LICENSE and meta.get("model_version") == "2.3.0"
    assert meta.get("modelspec.architecture") == "ltx2"


def test_the_loss_adds_the_audio_loss(rig):
    """The same first step (same seeds) with audio_loss_weight 1, 2 and 3: each loss is the one before plus the
    audio MSE once more (about 2 for unit-normal audio latents and noise)."""
    first = {}
    for weight in (1.0, 2.0, 3.0):
        cfg = rig(["a.mp4"], audio_loss_weight=weight, steps=1, job_name=f"w{weight:g}")
        _run(cfg)
        st = json.loads((Path(cfg.output_dir) / cfg.job_name / "status.json").read_text(encoding="utf-8"))
        first[weight] = st["losses"][0]
    assert all(CALLS)  # the sound runs through the model at any weight above 0
    audio = first[2.0] - first[1.0]
    assert audio > 0.5 and first[3.0] - first[1.0] == pytest.approx(2 * audio, rel=1e-3)


def test_audio_loss_weight_zero_trains_a_batch_with_sound_as_a_silent_one(rig):
    """audio_loss_weight 0 "trains nothing" of the sound: the audio stream does not run (so the audio layers take no
    gradient through the cross attention either), the audio LoRA layers are masked and never stepped (weight decay
    included), and the first step's loss is the silent clip's video loss."""
    cfg = rig(["a.mp4"], audio_loss_weight=0.0)
    _run(cfg)
    assert CALLS and not any(CALLS)
    state, _ = _saved(cfg)
    assert all(float(v.abs().max()) == 0.0 for v in _audio_b(state).values())
    assert any(float(v.abs().max()) > 0.0 for v in _video_b(state).values())
    tr, model, inj = _trainer_with_lora()
    names = tr.audio_gradless_names
    with tr._still_mask(inj, _batch(True), sound=False):  # the job without its sound: masked as a silent batch
        assert all(not p.requires_grad for n in names for p in inj[n].adapter_params().values())


def test_the_parallel_race_drops_the_sound_at_weight_zero():
    from rulztrainer.race_parallel import forward_backward

    torch.manual_seed(0)
    model = LtxTransformer(**TINY)
    arch = archs.arch_by_name("ltx2")
    inj = L.inject_lora(model, 2, 2.0, list(arch.default_targets),
                        names=arch.lora_module_names(model, list(arch.default_targets), None))
    for m in inj.values():
        with torch.no_grad():
            m.adapter_params()["lora_up"].normal_(0, 0.1)
    ctx = SimpleNamespace(cfg=TrainConfig(model_arch="ltx2", audio_loss_weight=0.0), loss_watch=None, look=None,
                          arch=arch)
    video, t, emb, mask, audio = _inputs()
    seen = []
    real = model.forward

    def spy(*a, **k):
        seen.append(k.get("audio") is not None)
        return real(*a, **k)

    model.forward = spy
    forward_backward(((model, inj, "cpu"), [SimpleNamespace(reg=False, loss_scale=1.0)], video, emb, mask,
                      torch.full((1,), 0.5), torch.randn_like(video), None, 1, 1, ctx,
                      (audio, torch.randn_like(audio))))
    assert seen == [False]
    assert all(inj[n].adapter_params()["lora_up"].grad is None for n in inj if arch.audio_module(n))


def test_weight_noise_leaves_the_masked_audio_layers_alone(rig):
    """weight_noise after a step without sound skips the audio layers that step masked (absolute noise would move
    even their zero lora_B); a step with sound noises them like the rest."""
    cfg = rig(["b.mp4", "c.png"], weight_noise=0.01, weight_noise_mode="absolute", job_name="silent")
    _run(cfg)
    state, _ = _saved(cfg)
    assert all(float(v.abs().max()) == 0.0 for v in _audio_b(state).values())
    tr, model, inj = _trainer_with_lora()
    tr._wn_logged, tr.ft = set(), None
    before = {n: {k: v.detach().clone() for k, v in inj[n].adapter_params().items()} for n in inj}
    wn = TrainConfig(model_arch="ltx2", weight_noise=0.01, weight_noise_mode="absolute")
    tr._apply_weight_noise(wn, inj, 3, False, skip=tr.audio_gradless_names)
    for n in inj:
        moved = any(not torch.equal(before[n][k], v) for k, v in inj[n].adapter_params().items())
        assert moved == (n not in tr.audio_gradless_names), n
    tr._apply_weight_noise(wn, inj, 4, False)
    assert all(not torch.equal(before[n]["lora_up"], inj[n].adapter_params()["lora_up"])
               for n in tr.audio_gradless_names)


def test_mixed_dataset_batches_are_all_with_sound_or_all_without(rig):
    cfg = rig(["a.mp4", "b.mp4", "c.png"], steps=6)
    seen = []
    real = D.load_batch

    def load(batch, c, rng):
        out = real(batch, c, rng)
        seen.append((len({it.has_audio for it in batch}), out.audio is not None, batch[0].has_audio))
        return out

    T.load_batch, keep = load, T.load_batch
    try:
        _run(cfg)
    finally:
        T.load_batch = keep
    assert seen and all(n == 1 and with_audio == has for n, with_audio, has in seen)
    assert {has for _, _, has in seen} == {True, False}


def test_saved_lora_names_are_lightricks(rig):
    cfg = rig(["a.mp4"], lora_targets=list(archs.arch_by_name("ltx2").target_groups))
    _run(cfg)
    state, _ = _saved(cfg)
    dev = FIXTURE["ltx-2.3-22b-dev.safetensors"]["tensors"]
    import re

    for key in state:
        assert key.startswith("diffusion_model.") and key.endswith((".lora_A.weight", ".lora_B.weight"))
        module = key[len("diffusion_model."):].rsplit(".lora_", 1)[0]
        block0 = re.sub(r"^transformer_blocks\.\d+\.", "transformer_blocks.0.", module)  # the fixture keeps block 0
        assert f"model.diffusion_model.{block0}.weight" in dev, key


# ---------------------------------------------------------------- the pieces, without the loop


def _trainer_with_lora(targets=None):
    tr = T.Trainer.__new__(T.Trainer)
    tr.arch = archs.arch_by_name("ltx2")
    tr.cfg = TrainConfig(model_arch="ltx2")
    torch.manual_seed(0)
    model = LtxTransformer(**TINY)
    inj = L.inject_lora(model, 2, 2.0, list(targets or tr.arch.default_targets) + ["ffn_up_gate"],
                        names=tr.arch.lora_module_names(model, list(targets or tr.arch.default_targets)
                                                        + ["ffn_up_gate"], None))
    tr.still_gradless_names = []
    tr._audio_gradless(inj)
    return tr, model, inj


def _batch(sound, frames=9):
    return [SimpleNamespace(frames=frames, has_audio=sound)]


def _inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(1, 16, 2, 2, 2, generator=g), torch.tensor([500.0]), torch.randn(1, 6, TEXT, generator=g),
            torch.ones(1, 6, dtype=torch.bool), torch.randn(1, 9, 8, generator=g))


def test_audio_mask_by_batch():
    tr, model, inj = _trainer_with_lora()
    assert isinstance(tr._still_mask(inj, _batch(True)), contextlib.nullcontext)
    names = tr.audio_gradless_names
    with tr._still_mask(inj, _batch(False)):
        assert all(not p.requires_grad for n in names for p in inj[n].adapter_params().values())
        assert all(p.requires_grad for n in inj if n not in names for p in inj[n].adapter_params().values())
    assert all(p.requires_grad for m in inj.values() for p in m.adapter_params().values())
    other = T.Trainer.__new__(T.Trainer)  # a family without sound: nothing masked, as before
    other.arch = archs.arch_by_name("wan22_5b")
    other._audio_gradless(inj)
    assert other.audio_gradless_names == []


def test_adamw_moves_no_audio_weight_on_a_silent_batch_and_moves_it_on_a_sound_batch():
    tr, model, inj = _trainer_with_lora()
    params = [p for m in inj.values() for p in m.adapter_params().values()]
    for m in inj.values():  # a trained LoRA: lora_B off zero, so lora_A gets gradients too
        with torch.no_grad():
            m.adapter_params()["lora_up"].normal_(0, 0.1)
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.1)
    video, t, emb, mask, audio = _inputs()
    before = {n: {k: v.detach().clone() for k, v in inj[n].adapter_params().items()} for n in inj}

    opt.zero_grad(set_to_none=True)
    with tr._still_mask(inj, _batch(False)):
        out = tr._forward(model, video, t, emb, mask, None)
        assert isinstance(out, torch.Tensor)
        out.float().pow(2).mean().backward()
    opt.step()
    for n in inj:
        moved = any(not torch.equal(before[n][k], v) for k, v in inj[n].adapter_params().items())
        assert moved == (n not in tr.audio_gradless_names), n

    opt.zero_grad(set_to_none=True)
    with tr._still_mask(inj, _batch(True)):
        v, a = tr._forward(model, video, t, emb, mask, None, audio=audio)
        (v.float().pow(2).mean() + a.float().pow(2).mean()).backward()
    opt.step()
    for n in tr.audio_gradless_names:
        assert any(not torch.equal(before[n][k], v) for k, v in inj[n].adapter_params().items()), n


def test_single_stream_calls_get_the_video_alone():
    tr, model, inj = _trainer_with_lora()
    video, t, emb, mask, audio = _inputs()
    with torch.no_grad():
        plain = model(video, t, emb, mask)  # probes, sweeps, the block audit, DOP: the cached features as they are
        split = model(video, t, emb[..., :16], mask, audio_embeds=emb[..., 16:])
        assert isinstance(plain, torch.Tensor) and torch.equal(plain, split)
        L.set_multiplier(inj, 0.0)  # lora_off_pred: the same call with the LoRA off
        off = tr._forward(model, video, t, emb, mask, None)
        L.set_multiplier(inj, 1.0)
        assert isinstance(off, torch.Tensor) and off.shape == video.shape
        both = tr._forward(model, video, t, emb, mask, None, audio=audio)
        assert isinstance(both, tuple) and both[1].shape == audio.shape
        still = model(video[:, :, 0], t, emb, mask)  # a still (probes render stills)
        assert still.shape == video[:, :, 0].shape


def test_sigma_tokens_count_every_video_frame():
    lat = torch.zeros(2, 16, 3, 4, 5)
    assert T.sigma_tokens(archs.arch_by_name("ltx2"), lat) == 60
    assert T.sigma_tokens(archs.arch_by_name("wan22_5b"), lat) == 20  # the others: one frame's cells, as before


def test_render_job_shape_key_with_sound():
    job = T.RenderJob("p", 768, 512, 8, 1.0, 0, Path("x.png"), "s", frames=49)
    assert job.shape_key == (768, 512, False, 49, False)
    job.audio = True
    assert job.shape_key == (768, 512, False, 49, False, True)


def test_sample_jobs_ask_for_sound_on_clips_only(tmp_path):
    tr = T.Trainer.__new__(T.Trainer)
    tr.arch = archs.arch_by_name("ltx2")
    tr.cfg = TrainConfig(model_arch="ltx2", sample_prompts=["a dog barks"], sample_frames=49, output_dir=str(tmp_path))
    tr.job_dir, tr.race = tmp_path, None
    jobs = tr._sample_jobs(0)
    assert jobs[0].frames == 49 and jobs[0].audio
    tr.cfg.sample_frames = 1
    assert not tr._sample_jobs(0)[0].audio
    tr.arch = archs.arch_by_name("wan22_5b")
    tr.cfg = TrainConfig(model_arch="wan22_5b", sample_prompts=["x"], sample_frames=49, output_dir=str(tmp_path))
    assert not tr._sample_jobs(0)[0].audio


def test_a_failed_mp4_keeps_the_webp_and_says_so_once(caplog, monkeypatch):
    import logging

    tr = T.Trainer.__new__(T.Trainer)
    tr.arch = archs.arch_by_name("ltx2")
    monkeypatch.setattr(tr.arch, "decode_audio", lambda vae, lat: torch.zeros(2, 4800))

    def no_av(*a, **k):
        raise RuntimeError("PyAV is not installed")

    monkeypatch.setattr("rulztrainer.ltx2.audio.write_mp4", no_av)
    import numpy as np

    frames = np.zeros((9, 64, 64, 3), dtype="uint8")
    job = SimpleNamespace(out_path=Path("x.png"))
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        tr._save_sound_clip(SimpleNamespace(vae=None), job, frames, torch.zeros(1, 9, 8))
        tr._save_sound_clip(SimpleNamespace(vae=None), job, frames, torch.zeros(1, 9, 8))
    assert sum("without sound" in r.message for r in caplog.records) == 1


def test_sampler_renders_a_clip_with_sound_and_a_still_without():
    arch = archs.arch_by_name("ltx2")
    model = LtxTransformer(**TINY).eval()
    emb, mask = loading.pad_embeds([torch.randn(6, TEXT)])
    neg, nmask = loading.pad_embeds([torch.zeros(6, TEXT)])
    video, sound = arch.sample(model, emb, mask, neg, nmask, width=64, height=96, steps=3, cfg=3.0, frames=9,
                               with_audio=True, device="cpu")
    assert video.shape == (1, 16, 2, 3, 2) and sound.shape == (1, audio_latent_frames(9 / 24), 8)
    assert torch.isfinite(video).all() and torch.isfinite(sound).all()
    plain = arch.sample(model, emb, mask, neg, nmask, width=64, height=96, steps=3, cfg=3.0, frames=9, device="cpu")
    assert isinstance(plain, torch.Tensor) and torch.equal(plain, video)  # the same draw, video only returned
    still = arch.sample(model, emb, mask, None, None, width=64, height=96, steps=2, cfg=1.0, device="cpu")
    assert still.shape == (1, 16, 3, 2)
    model.turbo_lora_attached = True  # the distilled LoRA attached for samples: its 8 sigmas
    from rulztrainer.ltx2.sampler import DISTILLED_SIGMAS

    assert arch.sample_sigmas(model, 30, 512, 768, 5.0).tolist() == pytest.approx(DISTILLED_SIGMAS)


def test_the_distilled_lora_matches_the_model_s_modules():
    """Every module Lightricks' distilled LoRA names (block 0 in the fixture) is one of the port's: the sampling-only
    turbo LoRA (ARCH_TURBO) attaches by these names."""
    with torch.device("meta"):
        model = LtxTransformer()
    names = dict(model.named_modules())
    lora = FIXTURE["ltx-2.3-22b-distilled-lora-384.safetensors"]["tensors"]
    modules = {k[len("diffusion_model."):].rsplit(".lora_", 1)[0] for k in lora}
    assert modules and all(m in names and isinstance(names[m], torch.nn.Linear) for m in modules)
    assert any(m.startswith("transformer_blocks.0.audio_attn1") for m in modules)


# ---------------------------------------------------------------- the parallel race, the latent cache, the distilled LoRA


def test_the_parallel_race_trains_the_sound_too():
    from rulztrainer.race_parallel import forward_backward

    torch.manual_seed(0)
    model = LtxTransformer(**TINY)
    arch = archs.arch_by_name("ltx2")
    inj = L.inject_lora(model, 2, 2.0, list(arch.default_targets),
                        names=arch.lora_module_names(model, list(arch.default_targets), None))
    for m in inj.values():
        with torch.no_grad():
            m.adapter_params()["lora_up"].normal_(0, 0.1)
    ctx = SimpleNamespace(cfg=TrainConfig(model_arch="ltx2"), loss_watch=None, look=None, arch=arch)
    video, t, emb, mask, audio = _inputs()
    sigma = torch.full((1,), 0.5)
    base = ((model, inj, "cpu"), [SimpleNamespace(reg=False, loss_scale=1.0)], video, emb, mask, sigma,
            torch.randn_like(video), None, 1, 1, ctx)
    seen = []
    real = model.forward

    def spy(*a, **k):
        seen.append(k.get("audio") is not None)
        return real(*a, **k)

    model.forward = spy
    silent_loss, _, _ = forward_backward(base)
    names = [n for n in inj if arch.audio_module(n)]
    assert names and all(inj[n].adapter_params()["lora_up"].grad is None for n in names)
    for m in inj.values():
        for p in m.adapter_params().values():
            p.grad = None
    sound_loss, _, _ = forward_backward(base + ((audio, torch.randn_like(audio)),))
    assert seen == [False, True]
    assert sound_loss > silent_loss  # the audio MSE on top of the same video loss
    assert all(inj[n].adapter_params()["lora_up"].grad is not None for n in names)


def test_cache_latents_stores_the_sound_of_clips_with_sound(tmp_path, monkeypatch):
    from test_ltx2_arch import tiny_vae

    vae = tiny_vae()
    cfg = TrainConfig(model_arch="ltx2", flip_augment=True, cache_dir=str(tmp_path / "cache"))
    monkeypatch.setattr(D, "load_clip_fit", lambda *a, **k: torch.rand(3, 9, 64, 64) * 2 - 1)
    reads = []

    def read(path, start, duration, sample_rate=16000):
        reads.append(Path(path).name)
        return torch.randn(2, round(duration * sample_rate)) * 0.1

    monkeypatch.setattr("rulztrainer.ltx2.audio.read_clip_audio", read)
    (tmp_path / "lat").mkdir()
    items = []
    for name, sound in (("a", True), ("b", False)):
        items.append(D.Item(image=tmp_path / f"{name}.mp4", caption=name, width=64, height=64,
                            latent_path=tmp_path / "lat" / f"{name}.safetensors",
                            latent_flip_path=tmp_path / "lat" / f"{name}_flip.safetensors", text_path=tmp_path / "t",
                            frames=9, latent_frames=2, has_audio=sound, audio_window=(0.0, 0.375) if sound else None,
                            category="clip"))
    D.cache_latents(items, cfg, vae)
    a, b = (load_file(str(it.latent_path)) for it in items)
    assert a["latent"].shape == b["latent"].shape == (16, 2, 2, 2)
    assert a["audio"].shape == (9, 128) and "audio" not in b
    assert reads == ["a.mp4"]
    assert set(load_file(str(items[0].latent_flip_path))) == {"latent"}  # the sound stays in the plain file


def test_the_distilled_lora_attaches_for_samples_at_scale_one(tmp_path):
    """A Lightricks-format LoRA (diffusion_model.<module>.lora_A / lora_B, mixed ranks, lora_alpha / lora_rank in the
    metadata as the distilled LoRA has them) adds B @ A x strength to every module it names, blocks or not, and the
    sampler then takes the distilled schedule."""
    import copy

    torch.manual_seed(0)
    model = LtxTransformer(**TINY).eval()
    base = dict(copy.deepcopy(model).named_modules())
    modules = {"transformer_blocks.0.attn1.to_q": 4, "transformer_blocks.1.attn1.to_gate_logits": 2,
               "transformer_blocks.0.audio_attn2.to_v": 4, "adaln_single.linear": 4, "patchify_proj": 3,
               "proj_out": 4, "audio_proj_out": 2}
    state = {}
    for name, rank in modules.items():
        lin = base[name]
        state[f"diffusion_model.{name}.lora_A.weight"] = torch.randn(rank, lin.in_features) * 0.1
        state[f"diffusion_model.{name}.lora_B.weight"] = torch.randn(lin.out_features, rank) * 0.1
    path = tmp_path / "ltx-2.3-22b-distilled-lora-384.safetensors"
    save_file(state, str(path), metadata={"lora_alpha": "384", "lora_rank": "384"})
    tr = T.Trainer.__new__(T.Trainer)
    tr.arch = archs.arch_by_name("ltx2")
    tr.cfg = TrainConfig(model_arch="ltx2", turbo_lora=str(path), turbo_lora_strength=0.5, sample_lora="")
    tr._attach_sampling_loras(model)
    assert model.turbo_lora_attached
    L.set_extras_enabled(model, True)  # (on while samples render, as a sample round turns them on)
    named = dict(model.named_modules())
    for name in modules:
        x = torch.randn(3, base[name].in_features)
        with torch.no_grad():
            got = named[name](x) - base[name](x)
        a, b = state[f"diffusion_model.{name}.lora_A.weight"], state[f"diffusion_model.{name}.lora_B.weight"]
        assert torch.allclose(got, 0.5 * x @ (b @ a).T, atol=1e-4), name
    from rulztrainer.ltx2.sampler import DISTILLED_SIGMAS

    assert tr.arch.sample_sigmas(model, 30, 64, 64, 5.0).tolist() == pytest.approx(DISTILLED_SIGMAS)
    emb, mask = loading.pad_embeds([torch.randn(6, TEXT)])
    video, sound = tr.arch.sample(model, emb, mask, None, None, width=64, height=64, steps=8, cfg=1.0, frames=9,
                                  with_audio=True, device="cpu")
    assert torch.isfinite(video).all() and torch.isfinite(sound).all()
