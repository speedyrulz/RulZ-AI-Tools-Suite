"""MiniMax H3 trains sound: video clips with their own sound and plain sound recordings, mixed with pictures; on the CPU,
with a tiny transformer and a stubbed audio VAE (the installed diffusers has no AutoencoderKLMiniMaxH3Audio).

Covers the audio grid (rows, padding, trimming, the 15 s cap), the recording scan (same-stem rule, weight 0, short and
silent files), the cache (the clip's old latent file reused, its sound in a side file, a flipped clip's swapped
channels), the loss (audio sigma in the step, the EVA pass and the race step; no video loss for a recording), resume of an
old state, the sampler's tuple, and that P-H3-Image / H3-Image / LTX are untouched."""
import logging
import math
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import archs  # noqa: E402
from rulztrainer import capabilities as CAP  # noqa: E402
from rulztrainer import dataset as D  # noqa: E402
from rulztrainer.config import AUDIO_EXTS, TrainConfig  # noqa: E402
from rulztrainer.h3 import audio as HA  # noqa: E402

torch.set_num_threads(1)


# ------------------------------------------------------------------ helpers
def write_wav(path: Path, seconds: float, rate: int = 32000, channels: int = 1, freq: float = 220.0, silent=False):
    n = int(round(seconds * rate))
    frames = bytearray()
    for i in range(n):
        v = 0 if silent else int(8000 * math.sin(2 * math.pi * freq * i / rate))
        frames += int(v).to_bytes(2, "little", signed=True) * channels
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))
    return path


def h3_cfg(tmp_path, **over):
    return TrainConfig(**{**dict(model_path="MiniMaxAI/MiniMax-H3", dataset_dir=str(tmp_path / "set"),
                                 output_dir=str(tmp_path / "out"), job_name="job", resolutions=[0.25], train_frames=17,
                                 video_resolution=128, device="cpu"), **over})


@pytest.fixture
def fake_clips(monkeypatch):
    """Video files are not decoded: a 64x64 24 fps clip of 48 frames; `sound_stems` have an audio stream."""
    state = {"sound": set()}
    monkeypatch.setattr("rulztrainer.clips.video_info", lambda p: (64, 64, 48, 24.0))
    monkeypatch.setattr(D, "has_audio_stream", lambda p: Path(p).stem in state["sound"])
    return state


# ------------------------------------------------------------------ the audio grid
def test_grid_rows_and_padding():
    assert HA.audio_latents(56) == 93 and HA.audio_latents(107) == 178
    assert HA.audio_samples(56) == 93 * 800
    w = torch.ones(2, 74667)  # 56 frames of video time: off by one latent frame from the rows
    fit = HA.fit_wave(w, 93)
    assert fit.shape == (2, 93 * 800) and float(fit.abs().min()) == 1.0
    short = HA.fit_wave(torch.ones(2, 1000), 3)
    assert short.shape == (2, 2400) and float(short[:, 1000:].abs().sum()) == 0.0
    rows = torch.arange(2 * 4 * 32, dtype=torch.float32).view(8, 32)
    swapped = HA.swap_channels(rows)
    assert torch.equal(swapped[:4], rows[4:]) and torch.equal(swapped[4:], rows[:4])


def test_recording_plan_lengths_trim_and_cap():
    assert HA.plan_recording(0.29) is None
    r = HA.plan_recording(0.3)
    assert r.frames == 22 and r.pad > 0 and not r.capped
    assert HA.plan_recording(2.333).frames == 56  # 56 frames = 2.333 s
    assert HA.plan_recording(2.36).frames == 73  # over by more than the 25 ms: the next length
    top = HA.plan_recording(15.1)  # within 25 ms of 15.083 s: trimmed, not capped
    assert top.frames == 362 and not top.capped
    long = HA.plan_recording(40.0)
    assert long.frames == 362 and long.capped and long.trained == pytest.approx(362 / 24.0, abs=1e-6)
    assert (HA.plan_recording(1.0).frames - 5) % 17 == 0


def test_silence_is_refused_by_name():
    with pytest.raises(ValueError, match="quiet.wav"):
        HA.check_not_silent(torch.zeros(2, 100), "quiet.wav")
    HA.check_not_silent(torch.full((2, 100), 0.01), "fine.wav")


def test_audio_files_are_read_at_the_vae_rate_mono_duplicated(tmp_path):
    pytest.importorskip("av")
    p = write_wav(tmp_path / "v.wav", 1.0, rate=16000)
    assert HA.recording_length(p) == pytest.approx(1.0, abs=0.01)
    w = HA.read_recording(p)
    assert w.shape[0] == 2 and abs(w.shape[1] - 32000) < 400 and torch.equal(w[0], w[1])
    assert float(w.abs().max()) > 0.2  # not 3 dB down: mono is resampled as mono
    st = write_wav(tmp_path / "s.wav", 0.5, channels=2)
    assert HA.read_recording(st).shape[0] == 2


# ------------------------------------------------------------------ capabilities and the arch
def test_capabilities_and_arch_flags():
    assert CAP.trains_sound("minimax_h3") and CAP.trains_sound("ltx2") and CAP.trains_sound("ltx25")
    assert CAP.trains_recordings("minimax_h3") and not CAP.trains_recordings("ltx2")
    for name in ("minimax_h3_image", "p_h3_image"):
        assert not CAP.trains_sound(name) and not CAP.trains_recordings(name)
    h3 = archs.arch_by_name("minimax_h3")
    assert h3.trains_audio and h3.trains_recordings and h3.audio_rate == 32000
    assert h3.model_kwargs(None) == {}
    rows = torch.zeros(1, 4, 32)
    assert h3.model_kwargs(None, audio=rows) == {"audio_states": rows, "return_audio": True}
    for name in ("minimax_h3_image", "p_h3_image"):
        a = archs.arch_by_name(name)
        assert not a.trains_audio and not a.trains_recordings
    ltx = archs.arch_by_name("ltx2")
    sigma = torch.tensor([0.3, 0.9])
    assert torch.equal(ltx.audio_sigma(sigma), sigma) and not ltx.trains_recordings
    from rulztrainer.h3.model import audio_sigma

    assert torch.allclose(h3.audio_sigma(sigma), audio_sigma(sigma))
    assert not torch.allclose(h3.audio_sigma(sigma), sigma)  # shift 3 beside the video's 12


def test_audio_loss_weight_is_validated_for_h3(tmp_path):
    cfg = h3_cfg(tmp_path, audio_loss_weight=-1.0)
    with pytest.raises(ValueError, match="audio_loss_weight"):
        cfg.validate()
    h3_cfg(tmp_path, audio_loss_weight=0.0).validate()
    h3_cfg(tmp_path, audio_loss_weight=2.0).validate()


# ------------------------------------------------------------------ the scan
def make_set(tmp_path, names=(), recordings=()):
    root = tmp_path / "set"
    root.mkdir(exist_ok=True)
    for n in names:
        p = root / n
        if p.suffix == ".png":
            Image.new("RGB", (128, 128), (90, 90, 90)).save(p)
        else:
            p.write_bytes(b"not decoded")
        (root / f"{p.stem}.txt").write_text(f"caption {p.stem}", encoding="utf-8")
    for n, secs in recordings:
        write_wav(root / n, secs)
        (root / f"{Path(n).stem}.txt").write_text(f"voice {Path(n).stem}", encoding="utf-8")
    return root


def test_recordings_are_items_with_their_own_bucket(tmp_path, fake_clips):
    pytest.importorskip("av")
    make_set(tmp_path, ["pic.png", "clip.mp4"], [("v1.wav", 2.0), ("v2.wav", 2.0)])
    fake_clips["sound"] = {"clip"}
    cfg = h3_cfg(tmp_path)
    items = D.scan_dataset(cfg)
    recs = [it for it in items if it.audio_only]
    assert sorted(it.image.name for it in recs) == ["v1.wav", "v2.wav"]
    for it in recs:
        assert it.category == "audio" and it.has_audio and it.frames == 56 and it.region_path is None
        assert it.latent_flip_path is None and it.audio_path == it.latent_path and it.caption == f"voice {it.image.stem}"
        assert it.latent_frames == archs.arch_by_name("minimax_h3").latent_frames(56)
    clip = next(it for it in items if it.image.name == "clip.mp4")
    assert clip.has_audio and clip.audio_path is not None and clip.audio_path != clip.latent_path
    assert not clip.audio_only
    keys = {D.bucket_key(it) for it in items}
    assert len({k for k in keys if len(k) > 5}) == 1  # recordings batch with recordings only
    assert D.bucket_key(recs[0]) != D.bucket_key(clip)


def test_the_clip_latent_file_keeps_its_old_name(tmp_path, fake_clips):
    make_set(tmp_path, ["clip.mp4"])
    cfg = h3_cfg(tmp_path)
    silent = D.scan_dataset(cfg)[0]
    fake_clips["sound"] = {"clip"}
    voiced = D.scan_dataset(cfg)[0]
    assert silent.latent_path == voiced.latent_path  # the key has no |audio part for H3
    assert voiced.audio_path.name.startswith(voiced.latent_path.name.split("_h3vae")[0])
    assert voiced.audio_path.exists() is False and D.audio_missing(voiced)
    voiced.latent_path.parent.mkdir(parents=True, exist_ok=True)
    voiced.latent_path.write_bytes(b"x")
    assert D.latents_todo([voiced], cfg) == [voiced]  # only the sound is missing
    save_file({"audio": torch.zeros(4, 32)}, str(voiced.audio_path))
    assert not D.audio_missing(voiced)


def test_weight_zero_leaves_recordings_out_with_a_warning(tmp_path, fake_clips, caplog):
    pytest.importorskip("av")
    make_set(tmp_path, ["pic.png"], [("v1.wav", 1.0)])
    cfg = h3_cfg(tmp_path, audio_loss_weight=0.0)
    with caplog.at_level(logging.WARNING):
        items = D.scan_dataset(cfg)
    assert [it.image.name for it in items] == ["pic.png"]
    assert "left out" in caplog.text and "audio_loss_weight" in caplog.text
    root = tmp_path / "only"
    root.mkdir()
    write_wav(root / "a.wav", 1.0)
    with pytest.raises(ValueError, match="audio_loss_weight"):
        D.scan_dataset(h3_cfg(tmp_path, dataset_dir=str(root), audio_loss_weight=0.0))


def test_weight_zero_makes_h3_clips_silent_items(tmp_path, fake_clips):
    make_set(tmp_path, ["c.mp4"])
    fake_clips["sound"] = {"c.mp4", "c"}
    loud, = D.scan_dataset(h3_cfg(tmp_path, train_frames=22))
    quiet, = D.scan_dataset(h3_cfg(tmp_path, train_frames=22, audio_loss_weight=0.0))
    assert loud.has_audio and not quiet.has_audio and quiet.audio_path is None
    assert loud.latent_path == quiet.latent_path and len(D.bucket_key(quiet)) == 4


def test_a_recordings_only_dataset_is_valid(tmp_path):
    pytest.importorskip("av")
    root = tmp_path / "only"
    root.mkdir()
    write_wav(root / "a.wav", 1.0)
    (root / "a.txt").write_text("a voice", encoding="utf-8")
    items = D.scan_dataset(h3_cfg(tmp_path, dataset_dir=str(root), train_frames=1))
    assert len(items) == 1 and items[0].audio_only


def test_same_stem_as_a_trained_clip_is_left_out(tmp_path, fake_clips, caplog):
    pytest.importorskip("av")
    make_set(tmp_path, ["take.mp4"], [("take.wav", 1.0), ("other.wav", 1.0)])
    fake_clips["sound"] = {"take"}
    with caplog.at_level(logging.INFO):
        items = D.scan_dataset(h3_cfg(tmp_path))
    assert sorted(it.image.name for it in items) == ["other.wav", "take.mp4"]
    assert "take.wav" in caplog.text


def test_short_unreadable_and_long_files(tmp_path, caplog):
    pytest.importorskip("av")
    root = tmp_path / "set"
    root.mkdir()
    write_wav(root / "tiny.wav", 0.1)
    (root / "bad.wav").write_bytes(b"not audio")
    write_wav(root / "long.wav", 17.0, rate=8000)
    write_wav(root / "ok.wav", 0.5)
    cfg = h3_cfg(tmp_path, train_frames=1)
    with caplog.at_level(logging.INFO):
        items = D.scan_dataset(cfg)
    names = {it.image.name: it for it in items}
    assert set(names) == {"ok.wav", "long.wav"}
    assert names["long.wav"].frames == 362 and "long.wav" in caplog.text and "first" in caplog.text
    assert "tiny.wav" in caplog.text and "bad.wav" in caplog.text
    assert "Sound recordings: 2 file" in caplog.text


def test_families_without_recordings_leave_them_out(tmp_path, caplog):
    pytest.importorskip("av")
    root = tmp_path / "set"
    root.mkdir()
    Image.new("RGB", (128, 128)).save(root / "p.png")
    write_wav(root / "a.wav", 1.0)
    cfg = TrainConfig(model_path="MiniMaxAI/MiniMax-H3-Image", dataset_dir=str(root), resolutions=[0.25])
    assert cfg.arch_name() == "minimax_h3_image"
    with caplog.at_level(logging.INFO):
        items = D.scan_dataset(cfg)
    assert [it.image.name for it in items] == ["p.png"] and "left out" in caplog.text


def test_a_stray_sound_file_does_not_stop_an_edit_dataset(tmp_path):
    from PIL import Image

    root, ctl = tmp_path / "set", tmp_path / "set" / "control"
    for d in (root, ctl):
        d.mkdir(exist_ok=True)
        Image.new("RGB", (128, 128), (90, 60, 30)).save(d / "a.png")
    (root / "a.txt").write_text("edit it", encoding="utf-8")
    write_wav(root / "note.wav", 0.5)
    cfg = TrainConfig(model_path="briaai/FIBO-2", model_arch="fibo2", datasets=[dict(path=str(root), control_dir="control")],
                      job_name="job", output_dir=str(tmp_path / "out"), cache_dir=str(tmp_path / "cache2"))
    items = D.scan_dataset(cfg)
    assert [it.image.name for it in items] == ["a.png"] and items[0].ref is not None


def test_audio_extensions_exist():
    assert ".wav" in AUDIO_EXTS and ".mp3" in AUDIO_EXTS


# ================================================================== the training loop on a tiny transformer
from rulztrainer import lora as L  # noqa: E402
from rulztrainer import trainer as T  # noqa: E402
from rulztrainer.h3 import convert as C  # noqa: E402
from rulztrainer.h3.model import MiniMaxH3Transformer  # noqa: E402

TINY_DIFFUSERS = dict(num_attention_heads=2, attention_head_dim=32, hidden_size=48, num_layers=2, num_refiner_layers=1,
                      ffn_dim=64, in_channels=24, audio_in_channels=32, patch_size=(1, 2, 2), text_dim=40,
                      freq_dim=256, time_embed_hidden_dim=56, time_embed_dim=24, rope_freq_dim=4, rope_theta=10000.0)
TINY = C.diffusers_config_to_port(TINY_DIFFUSERS)
TEXT_DIM = 40


def tiny_model(seed=0):
    torch.manual_seed(seed)
    m = MiniMaxH3Transformer(**TINY).float()
    m.audio_silence = torch.zeros(4, 32)
    return m


class TinyVAE(torch.nn.Module):
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))


CALLS: list = []  # per training forward of the tiny model: was an audio stream passed


@pytest.fixture
def rig(tmp_path, monkeypatch, fake_clips):
    """A tiny H3 run: caches written ahead (no VAE, text encoder or PyAV decode of clips), the real training loop."""
    arch = archs.arch_by_name("minimax_h3")
    for name, fn in (("resolve_for_config", lambda c: tmp_path),
                     ("get_transformer", lambda c, d, device=None: tiny_model()),
                     ("get_vae", lambda c, d: TinyVAE()),
                     ("sample", lambda *a, **k: torch.zeros(1, 24, 2, 2)),
                     ("decode_latents", lambda v, lat: torch.zeros(1, 3, 64, 64))):
        monkeypatch.setattr(arch, name, fn)
    monkeypatch.setattr("rulztrainer.comfy_files.resolve_downloads", lambda c, progress=None: c)
    monkeypatch.setattr(T, "detect_arch", lambda c, d: arch)
    monkeypatch.setattr(T.Trainer, "_save_history", lambda self, state="running": None)
    real_forward = MiniMaxH3Transformer.forward

    def forward(self, *a, **k):
        if torch.is_grad_enabled():
            CALLS.append(k.get("audio_states") is not None)
        return real_forward(self, *a, **k)

    monkeypatch.setattr(MiniMaxH3Transformer, "forward", forward)
    CALLS.clear()

    def make(names=(), recordings=(), sound=(), **over):
        make_set(tmp_path, list(names), list(recordings))
        fake_clips["sound"] = set(sound)
        cfg = h3_cfg(tmp_path, **{**dict(resolutions=[0.0165], steps=3, save_every=0, sample_every=0, lora_rank=2,
                                         lora_alpha=2.0, optimizer="adamw", learning_rate=1e-3, warmup_steps=0,
                                         compile_model=False, caption_dropout=0.0, save_state=False, batch_size=1,
                                         lora_blocks="all", min_bucket_side=32, probe_every=0), **over})
        prepare(cfg)
        return cfg

    return make


def prepare(cfg):
    """The caches of every item, written ahead: video latents, the clips' sound in its side file, the recordings' rows."""
    g = torch.Generator().manual_seed(1)
    for it in D.scan_dataset(cfg):
        it.latent_path.parent.mkdir(parents=True, exist_ok=True)
        h, w = it.height // 16, it.width // 16
        if it.audio_only:
            save_file({"audio": torch.randn(2 * HA.audio_latents(it.frames), 32, generator=g)}, str(it.latent_path))
        else:
            shape = (24, it.latent_frames, h, w) if it.frames > 1 else (24, h, w)
            save_file({"latent": torch.randn(shape, generator=g)}, str(it.latent_path))
            if it.latent_flip_path:
                save_file({"latent": torch.randn(shape, generator=g)}, str(it.latent_flip_path))
            if it.audio_path is not None:
                save_file({"audio": torch.randn(2 * HA.audio_latents(it.frames), 32, generator=g)}, str(it.audio_path))
        save_file({"embeds": torch.randn(8, TEXT_DIM, generator=g).to(torch.bfloat16)}, str(it.text_path))
    negative = T.Trainer.negative_prompt(SimpleNamespace(cfg=cfg, arch=archs.arch_by_name("minimax_h3")))
    for p in (D.dropout_prompt(cfg), *cfg.sample_prompts, negative, cfg.probe_face_prompt):
        path = D.text_cache_path(cfg, p or "")
        if not path.exists():
            save_file({"embeds": torch.randn(8, TEXT_DIM, generator=g).to(torch.bfloat16)}, str(path))


def run(cfg):
    tr = T.Trainer(cfg)
    tr.run()
    return tr


def test_smoke_recordings_train_and_log_the_audio_loss(rig, caplog):
    pytest.importorskip("av")
    cfg = rig(recordings=[("v1.wav", 0.5), ("v2.wav", 0.5)], train_frames=1, video_resolution=128)
    with caplog.at_level(logging.INFO):
        run(cfg)
    assert CALLS and all(CALLS)
    assert "audio" in caplog.text


def _spy_model(monkeypatch):
    """Records each training forward's (timestep, audio rows) and the audio prediction it returned."""
    seen = []
    real = MiniMaxH3Transformer.forward

    def forward(self, hidden_states, timestep, *a, **k):
        out = real(self, hidden_states, timestep, *a, **k)
        if torch.is_grad_enabled() and k.get("audio_states") is not None:
            seen.append((timestep.detach().clone(), k["audio_states"].detach().clone(), out[1].detach().clone()))
        return out

    monkeypatch.setattr(MiniMaxH3Transformer, "forward", forward)
    return seen


def test_step_noises_audio_at_the_audio_sigma_and_has_no_video_loss(rig, monkeypatch):
    pytest.importorskip("av")
    cfg = rig(recordings=[("v1.wav", 0.5)], train_frames=1, steps=1)
    item = next(it for it in D.scan_dataset(cfg) if it.audio_only)
    lat = load_file(str(item.latent_path))["audio"]
    seen = _spy_model(monkeypatch)

    def boom(*a, **k):
        raise AssertionError("the video loss was computed for a recording")

    monkeypatch.setattr(T, "elementwise_loss", boom)
    run(cfg)
    st = __import__("json").loads((Path(cfg.output_dir) / "job" / "status.json").read_text(encoding="utf-8"))
    (ts, rows, pred), = seen
    arch = archs.arch_by_name("minimax_h3")
    sv = (ts / 1000.0).to(torch.float32)

    def hand(sa):
        noise = (rows.float() - (1 - sa) * lat) / sa  # the noise the trainer must have used, if its level was sa
        target = noise - lat
        return float((pred.float() - target).pow(2).mean())

    weights = float(arch.loss_weight(cfg, sv)[0])
    assert st["losses"][0] == pytest.approx(weights * hand(arch.audio_sigma(sv).view(-1, 1, 1)), rel=3e-2)
    assert abs(weights * hand(sv.view(-1, 1, 1)) - st["losses"][0]) > 0.1 * st["losses"][0]  # the video sigma would not


def test_the_loss_watch_never_judges_a_recording_and_reads_a_clips_video_loss(rig, monkeypatch):
    """A recording's loss is the sound's, on another scale than a picture's: judged beside pictures it would be throttled
    or excluded. A clip with sound is judged on its video loss alone."""
    pytest.importorskip("av")
    from rulztrainer.losswatch import LossWatch

    seen = {}
    real = LossWatch.observe

    def observe(self, step, key, loss, sigma):
        seen.setdefault(Path(key.split("#")[0]).name, []).append(loss)
        return real(self, step, key, loss, sigma)

    monkeypatch.setattr(LossWatch, "observe", observe)
    cfg = rig(names=["a.png", "c.mp4"], sound=["c.mp4"], recordings=[("v1.wav", 0.5)], train_frames=22,
              video_resolution=128, steps=6, loss_watch=True, per_image_lr=True, audio_loss_weight=1000.0)
    tr = run(cfg)
    assert set(seen) == {"a.png", "c.mp4"}
    assert max(seen["c.mp4"]) < 100  # (the sound's part, weighed 1000, would put it far above)
    assert not any("v1.wav" in k for k in tr.loss_watch.stats)


def test_eva_start_pass_noises_audio_at_the_audio_sigma(rig, monkeypatch):
    pytest.importorskip("av")
    from rulztrainer import eva as EVA

    cfg = rig(recordings=[("v1.wav", 0.5)], train_frames=1, steps=1)
    items = [it for it in D.scan_dataset(cfg)]
    tr = T.Trainer.__new__(T.Trainer)
    tr.arch = archs.arch_by_name("minimax_h3")
    tr.devices = ["cpu"]
    tr.cfg = cfg
    tr.ts_logit_shift = 0.0
    tr.ts_strata = None
    model = tiny_model()
    inj = L.inject_lora(model, 2, 2.0, list(tr.arch.default_targets),
                        names=tr.arch.lora_module_names(model, list(tr.arch.default_targets), None))
    tr.replicas = [(model, inj, "cpu")]
    tr.still_gradless_names, tr.audio_gradless_names = [], []
    seen = []
    real = MiniMaxH3Transformer.forward

    def forward(self, hidden_states, timestep, *a, **k):
        seen.append((timestep.clone(), k.get("audio_states")))
        return real(self, hidden_states, timestep, *a, **k)

    monkeypatch.setattr(MiniMaxH3Transformer, "forward", forward)
    run_batch = tr._eva_batches(cfg, items, model)
    assert run_batch(0) is True
    (ts, rows), = seen
    assert rows is not None
    lat = load_file(str(items[0].latent_path))["audio"]
    seed = cfg.seed + EVA.EVA_SEED_OFFSET
    gen = torch.Generator("cpu").manual_seed(seed)
    sigma, _ = T.draw_sigmas(cfg, 1, gen, 0.0, T.sigma_tokens(tr.arch, torch.zeros(1, 24, items[0].latent_frames, 8, 8)),
                             tr.arch, None, None)
    torch.randn((1, 24, items[0].latent_frames, 8, 8), generator=gen)
    noise = torch.randn((1, lat.shape[0], 32), generator=gen)
    sa = tr.arch.audio_sigma(sigma).view(-1, 1, 1)
    want = ((1 - sa) * lat[None] + sa * noise).to(torch.bfloat16)
    assert torch.allclose(ts, sigma * 1000.0) and torch.allclose(rows.float(), want.float(), atol=1e-2)


def _race_ctx(weight):
    arch = archs.arch_by_name("minimax_h3")
    return SimpleNamespace(cfg=TrainConfig(model_path="MiniMaxAI/MiniMax-H3", audio_loss_weight=weight),
                           loss_watch=None, look=None, arch=arch), arch


def _race_job(model, inj, ctx, frames, sound):
    A = HA.audio_latents(frames)
    T_lat = archs.arch_by_name("minimax_h3").latent_frames(frames)
    g = torch.Generator().manual_seed(3)
    lat = torch.zeros(1, 24, T_lat, 4, 4)
    batch = [SimpleNamespace(reg=False, loss_scale=1.0, audio_only=True, frames=frames, has_audio=True)]
    job = ((model, inj, "cpu"), batch, lat, torch.randn(1, 5, TEXT_DIM, generator=g), torch.ones(1, 5, dtype=torch.bool),
           torch.full((1,), 0.7), torch.randn(lat.shape, generator=g), None, 1, 1, ctx)
    audio = torch.randn(1, 2 * A, 32, generator=g)
    return job, audio, torch.randn(audio.shape, generator=g)


@pytest.mark.parametrize("frames", [22, 56])
def test_race_step_audio_sigma_and_no_video_loss(frames):
    from rulztrainer.race_parallel import forward_backward

    model = tiny_model()
    ctx, arch = _race_ctx(2.0)
    inj = L.inject_lora(model, 2, 2.0, list(arch.default_targets),
                        names=arch.lora_module_names(model, list(arch.default_targets), None))
    for m in inj.values():
        with torch.no_grad():
            m.adapter_params()["lora_up"].normal_(0, 0.1)
    job, audio, anoise = _race_job(model, inj, ctx, frames, None)
    loss, mults, _ = forward_backward(job + ((audio, anoise),))
    sigma = job[5]
    sa = arch.audio_sigma(sigma).view(-1, 1, 1)
    rows = ((1 - sa) * audio + sa * anoise).to(torch.bfloat16)
    with torch.no_grad():
        _, pa = model((sigma.view(-1, 1, 1, 1, 1) * job[6]).to(torch.bfloat16), sigma * 1000.0, job[3], job[4], **arch.model_kwargs(None, audio=rows))
    want = 2.0 * float((pa.float() - (anoise - audio)).pow(2).mean())
    assert loss == pytest.approx(want, rel=1e-4)
    video_out = [n for n, m in inj.items() if "final" in n or "proj_out" in n]
    assert all(inj[n].adapter_params()["lora_up"].grad is None or float(inj[n].adapter_params()["lora_up"].grad.abs().sum()) == 0
               for n in video_out)


def test_a_parallel_race_watches_the_video_loss_and_skips_recordings():
    from rulztrainer.race_parallel import forward_backward

    model = tiny_model()
    seen = []
    watch = SimpleNamespace(observe=lambda step, key, loss, sigma: seen.append((key, loss)), multiplier=lambda key: 0.5)
    losses = {}
    for weight in (1.0, 1000.0):
        ctx, arch = _race_ctx(weight)
        ctx.loss_watch = watch
        inj = {}
        job, audio, anoise = _race_job(model, inj, ctx, 22, None)
        for p in model.parameters():
            p.requires_grad_(True)
        assert forward_backward(job + ((audio, anoise),))[1] == [1.0] and not seen  # a recording
        job[1][0].audio_only, job[1][0].key = False, "c.mp4"  # the same rows as a clip with sound
        job[1][0].loss_mask_path = None
        assert forward_backward(job + ((audio, anoise),))[1] == [0.5]
        (_, losses[weight]), = seen
        seen.clear()
    assert losses[1.0] == pytest.approx(losses[1000.0])  # the sound's weight does not reach the watch


def test_race_row_at_weight_zero_gets_a_zero_contribution_without_a_forward(monkeypatch):
    from rulztrainer.race_parallel import forward_backward

    model = tiny_model()
    ctx, arch = _race_ctx(0.0)
    inj = L.inject_lora(model, 2, 2.0, list(arch.default_targets),
                        names=arch.lora_module_names(model, list(arch.default_targets), None))
    job, audio, anoise = _race_job(model, inj, ctx, 22, None)
    calls = []
    real = model.forward
    model.forward = lambda *a, **k: calls.append(1) or real(*a, **k)
    assert forward_backward(job) == (0.0, [1.0], None)  # no sound passed: a zero contribution
    assert not calls
    assert all(p.grad is None for m in inj.values() for p in m.adapter_params().values())
    # the same batch for a row with weight 1 trains
    ctx1, _ = _race_ctx(1.0)
    job1 = job[:10] + (ctx1,)
    loss, _, _ = forward_backward(job1 + ((audio, anoise),))
    assert loss > 0 and calls


@pytest.mark.parametrize("optimizer", ["adamw", "keel5", "automagic5", "came"])
def test_a_step_of_silent_recordings_alone_does_not_stop_the_run(rig, monkeypatch, optimizer):
    """A race row at audio_loss_weight 0 can meet a step whose batches are all recordings: no gradient anywhere."""
    pytest.importorskip("av")
    cfg = rig(["a.png"], [("v1.wav", 0.5), ("v2.wav", 0.5)], train_frames=1, steps=6, optimizer=optimizer)
    monkeypatch.setattr(T, "audio_trains", lambda c: False)  # (as the row's own weight 0, with the recordings scanned)
    tr = run(cfg)
    assert tr._silent_rec_warned and CALLS and not any(CALLS)  # the picture trained, no recording ran



@pytest.mark.parametrize("weight, every", [(0.0, 1), (0.5, 1), (0.5, 2)])
def test_audio_preservation_follows_silent_batches(rig, caplog, weight, every):
    """audio_preservation_weight (test_h3_audio_keep.py has the pass itself): a run of pictures alone gets one more
    forward with gradients after each batch on the steps picked, with made-up sound on a 56-frame clip, and logs it."""
    cfg = rig(names=["a.png", "b.png"], steps=4, audio_preservation_weight=weight, audio_preservation_every=every)
    with caplog.at_level(logging.INFO):
        tr = run(cfg)
    runs = sum(1 for step in range(1, 5) if weight > 0 and step % every == 0)
    assert CALLS.count(True) == runs and CALLS.count(False) == 4  # the pass's forwards carry sound, the pictures' none
    # the step line (step 1, then every 5th) reports the passes since the last one: step 1 has one at every=1 only
    assert ("| audio keep " in caplog.text) == (weight > 0 and every == 1)
    assert len(tr.audio_keep_values) == runs - (weight > 0 and every == 1)  # (the passes after step 1's line)

def test_mixed_batches_of_two_and_recording_buckets(rig):
    pytest.importorskip("av")
    cfg = rig(["clip.mp4", "pic.png"], [("v1.wav", 0.5), ("v2.wav", 0.5)], sound=["clip"], batch_size=2, steps=4)
    run(cfg)
    assert CALLS and any(CALLS)  # clips and recordings carry sound; stills batches ran silent
    items = D.scan_dataset(cfg)
    batcher = D.BucketBatcher(items, 2, 0)
    seen_rec = False
    for _ in range(12):
        b = next(iter(batcher))
        kinds = {it.audio_only for it in b}
        assert len(kinds) == 1  # a recording never shares a batch with a picture or clip
        seen_rec |= True in kinds
    assert seen_rec


def test_load_batch_zero_video_and_flip_swaps_channels(rig):
    pytest.importorskip("av")
    cfg = rig(["clip.mp4"], [("v1.wav", 0.5)], sound=["clip"], flip_augment=True)
    items = D.scan_dataset(cfg)
    clip = next(it for it in items if it.image.name == "clip.mp4")
    rec = next(it for it in items if it.audio_only)
    side = load_file(str(clip.audio_path))["audio"]

    class Always:
        def random(self):
            return 0.0

    class Never:
        def random(self):
            return 0.9

    got = D.load_batch([clip], cfg, Always())
    assert torch.equal(got.audio[0], HA.swap_channels(side))
    assert torch.equal(D.load_batch([clip], cfg, Never()).audio[0], side)
    lb = D.load_batch([rec], cfg, Always())
    assert lb.audio_only and rec.latent_flip_path is None
    assert float(lb[0].abs().sum()) == 0.0 and lb[0].shape[:2] == (1, 24) and tuple(lb[0].shape[-2:]) == (8, 8)
    assert lb.audio.shape == (1, 2 * HA.audio_latents(rec.frames), 32)
    with pytest.raises(ValueError, match="mix"):
        D.load_batch([clip, rec], cfg, Never())


def test_old_clip_cache_is_reused_and_only_the_sound_is_encoded(rig, monkeypatch):
    pytest.importorskip("av")
    cfg = rig(["clip.mp4"], sound=["clip"])
    clip = D.scan_dataset(cfg)[0]
    clip.audio_path.unlink()  # a cache from before sound: video latents there, no side file
    before = clip.latent_path.stat().st_mtime_ns
    assert D.latents_todo([clip], cfg) == [clip]
    arch = archs.arch_by_name("minimax_h3")
    seen = {"video": 0}
    monkeypatch.setattr(D, "load_clip_fit", lambda *a, **k: seen.__setitem__("video", seen["video"] + 1))
    monkeypatch.setattr(D, "encode_clip_audio", lambda it, v, a: torch.zeros(2 * HA.audio_latents(it.frames), 32))
    D.cache_latents([clip], cfg, TinyVAE())
    assert clip.audio_path.exists() and clip.latent_path.stat().st_mtime_ns == before and seen["video"] == 0
    assert arch.audio_in_latent_file is False


def test_block_defaults_ignore_recordings():
    tr = T.Trainer.__new__(T.Trainer)
    tr.arch = archs.arch_by_name("minimax_h3")
    tr.race_rows = []

    def blocks(clips, recs):
        cfg = h3_cfg(Path("."), lora_blocks="")
        tr._h3_still_blocks(cfg, clips, recs)
        return cfg.lora_blocks

    clip = SimpleNamespace(audio_only=False)
    assert blocks([], 2) == T.Trainer.H3_STILL_BLOCKS  # pictures + recordings
    assert blocks([], 0) == T.Trainer.H3_STILL_BLOCKS
    assert blocks([clip], 2) == ""  # real video trains every block


def test_old_h3_state_resumes_without_sound(tmp_path, monkeypatch, caplog):
    tr = T.Trainer.__new__(T.Trainer)
    tr.arch = archs.arch_by_name("minimax_h3")
    cfg = h3_cfg(tmp_path, resume_state="x.state")
    monkeypatch.setattr(T, "load_train_state", lambda p: {"step": 3})
    monkeypatch.setattr(T, "state_cache_key", lambda p: p)
    with caplog.at_level(logging.INFO):
        tr._h3_sound_resume(cfg)
    assert cfg.audio_loss_weight == 0.0 and "resume_from" in caplog.text
    tr2 = T.Trainer.__new__(T.Trainer)
    tr2.arch = tr.arch
    cfg2 = h3_cfg(tmp_path, resume_state="x.state")
    monkeypatch.setattr(T, "load_train_state", lambda p: {"step": 3, "sound_training": 1.0})
    tr2._h3_sound_resume(cfg2)
    assert cfg2.audio_loss_weight == 1.0
    cfg2 = h3_cfg(tmp_path, resume_state="x.state")  # the silent resumed run's own save: still silent
    tr3 = T.Trainer.__new__(T.Trainer)
    tr3.arch = tr.arch
    monkeypatch.setattr(T, "load_train_state", lambda p: {"step": 5, "sound_training": 0.0})
    tr3._h3_sound_resume(cfg2)
    assert cfg2.audio_loss_weight == 0.0
    cfg3 = h3_cfg(tmp_path)  # a fresh run, and resume_from (a LoRA): sound trains
    tr2._h3_sound_resume(cfg3)
    assert cfg3.audio_loss_weight == 1.0


def test_sampler_default_return_and_tuple():
    from rulztrainer.h3.sampler import sample

    model = tiny_model()
    emb, mask = torch.randn(1, 5, TEXT_DIM), torch.ones(1, 5, dtype=torch.bool)
    kw = dict(width=64, height=64, steps=2, cfg=1.0, shift=12.0, seed=1, device="cpu", frames=22)
    with torch.no_grad():
        plain = sample(model, emb, mask, emb, mask, **kw)
        both = sample(model, emb, mask, emb, mask, with_audio=True, **kw)
    assert torch.is_tensor(plain) and isinstance(both, tuple)
    assert torch.equal(plain, both[0])  # the same RNG, the same video
    assert both[1].shape == (1, 2 * HA.audio_latents(22), 32)


def test_a_runs_clip_sample_is_an_mp4_with_the_clips_sound(rig, monkeypatch):
    """The whole sample path on the CPU: the tiny model's real sampler, its audio rows decoded, the MP4 written."""
    av = pytest.importorskip("av")
    arch = archs.arch_by_name("minimax_h3")
    cfg = rig(["a.png"], train_frames=1, steps=1, sample_every=1, sample_frames=22, sample_width=64, sample_height=64,
              sample_steps=2, sample_cfg=1.0, sample_prompts=["a voice"])
    real = archs.MiniMaxH3Arch.sample.__get__(arch)
    asked, shapes = [], []

    def sample(*a, **k):
        asked.append(k.get("with_audio"))
        return real(*a, **k)

    class Audio(torch.nn.Module):
        def decode(self, z):
            shapes.append(tuple(z.shape))
            n = z.shape[-1] * HA.HOP
            return SimpleNamespace(sample=0.3 * torch.sin(torch.arange(n) * 0.05).repeat(z.shape[0], 1, 1))

    def vae(c, d):
        v = TinyVAE()
        v.rz_audio = HA.AudioVae(lambda: (Audio(), torch.zeros(32), torch.ones(32)))
        return v

    monkeypatch.setattr(arch, "sample", sample)
    monkeypatch.setattr(arch, "get_vae", vae)
    monkeypatch.setattr(arch, "decode_video", lambda v, lat: torch.zeros(22, 3, 64, 64))
    tr = run(cfg)
    assert any(asked) and shapes[0] == (2, 32, HA.audio_latents(22)) and not getattr(tr, "_mp4_warned", False)
    out = sorted((Path(cfg.output_dir) / "job" / "samples").glob("*.mp4"))
    assert out
    with av.open(str(out[0])) as c:
        s = c.streams.audio[0]
        assert s.rate == 32000 and s.codec_context.layout.nb_channels == 2
        got = [f.to_ndarray() for f in c.decode(s)]
    assert sum(g.shape[-1] for g in got) / 32000 == pytest.approx(22 / 24, abs=0.07)  # (AAC pads to whole frames)
    assert max(float(abs(g).max()) for g in got) > 0.1


def test_sound_clip_is_exactly_the_clips_length():
    w = archs.arch_by_name("minimax_h3").fit_audio(torch.ones(2, 93 * 800), 56)
    assert w.shape == (2, round(56 / 24 * 32000))


def test_sound_with_one_frame_samples_warns(caplog):
    tr = T.Trainer.__new__(T.Trainer)
    tr.arch = archs.arch_by_name("minimax_h3")
    cfg = TrainConfig(model_path="MiniMaxAI/MiniMax-H3", sample_frames=1, sample_prompts=["a"])
    with caplog.at_level(logging.WARNING):
        tr._sound_start_notes(cfg, [SimpleNamespace(has_audio=True)])
    assert "sample_frames" in caplog.text and "56" in caplog.text
