"""Wan 2.2 A14B through the trainer on the CPU: the real training loop (Trainer.run) on a tiny expert pair with the
caches written ahead. Which expert trains each step and at what noise, the idle expert left alone, the pair's saved
files (one per expert, ComfyUI names), pruning and the status, samples that swap experts and put the training one
back, the Lightning pair, resume with the switch position, I2V's cached first-frame condition, and the refusals."""
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from rulztrainer import archs
from rulztrainer import ckptnames
from rulztrainer import dataset as D
from rulztrainer import runplan
from rulztrainer import trainer as T
from rulztrainer.config import TrainConfig
from rulztrainer.wan22.model import Wan22Transformer
from rulztrainer.wan22.pair import WanExpertPair, grid_range

torch.set_num_threads(1)

TINY = dict(patch_size=(1, 2, 2), out_channels=16, num_attention_heads=2, attention_head_dim=16, num_layers=2,
            ffn_dim=64, freq_dim=32, text_dim=32, cross_attn_norm=True, eps=1e-6)
CALLS: list = []  # per training forward of an expert: (expert, grid step, condition shape or None)


class TinyVAE(torch.nn.Module):
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))


def tiny_pair(family, device="cpu"):
    arch = archs.arch_by_name(family)
    torch.manual_seed(0)
    cfg = {**TINY, "in_channels": 36 if arch.i2v else 16}
    pair = WanExpertPair(Wan22Transformer(**cfg), Wan22Transformer(**cfg), arch.boundary, device)
    pair.high.rz_name, pair.low.rz_name = "high", "low"
    return pair


@pytest.fixture
def rig(tmp_path, monkeypatch):
    real_forward = Wan22Transformer.forward

    def forward(self, hidden_states, timestep, *a, **k):
        if torch.is_grad_enabled():
            cond = k.get("condition")
            for t in torch.as_tensor(timestep).reshape(-1).tolist():
                CALLS.append((getattr(self, "rz_name", "?"), round(t), None if cond is None else tuple(cond.shape)))
        return real_forward(self, hidden_states, timestep, *a, **k)

    monkeypatch.setattr(Wan22Transformer, "forward", forward)
    CALLS.clear()
    made = {}

    def make(family="wan22_14b", names=("a.png", "b.png"), **over):
        arch = archs.arch_by_name(family)
        cls = type(arch)
        monkeypatch.setattr(cls, "resolve_for_config", lambda self, c: tmp_path)
        monkeypatch.setattr(cls, "get_transformer", lambda self, c, d, device=None: tiny_pair(family, c.device))
        monkeypatch.setattr(cls, "get_vae", lambda self, c, d: TinyVAE())
        monkeypatch.setattr(cls, "decode_latents", lambda self, v, lat: torch.zeros(1, 3, 64, 64))
        monkeypatch.setattr(cls, "decode_video", lambda self, v, lat: torch.zeros(5, 3, 64, 64))
        monkeypatch.setattr(cls, "condition_latent", lambda self, v, first, frames, h, w: torch.full(
            (first.shape[0], 20, (frames - 1) // 4 + 1, h // 8, w // 8), 0.5))
        monkeypatch.setattr("rulztrainer.comfy_files.resolve_downloads", lambda c, progress=None: c)
        monkeypatch.setattr(T, "detect_arch", lambda c, d: arch)
        monkeypatch.setattr(T.Trainer, "_save_history", lambda self, state="running": None)
        monkeypatch.setattr("rulztrainer.clips.video_info", lambda p: (64, 64, 48, 16.0))
        for folder in ("transformer", "transformer_2"):  # the model folder the experts "come from" (resume's check)
            (tmp_path / folder).mkdir(exist_ok=True)
            (tmp_path / folder / "model.safetensors").write_bytes(b"x" * (10 if folder == "transformer" else 11))
        root = tmp_path / "set"
        root.mkdir(exist_ok=True)
        for n in names:
            path = root / n
            if path.suffix == ".png":
                Image.new("RGB", (64, 64), (90, 90, 90)).save(path)
            else:
                path.write_bytes(b"not decoded: the caches are written ahead")
            (root / f"{path.stem}.txt").write_text(f"a picture number {path.stem}", encoding="utf-8")
        cfg = TrainConfig(**{**dict(dataset_dir=str(root), output_dir=str(tmp_path / "out"), job_name="job",
                                    device="cpu", model_arch=family, resolution=64, video_resolution=64,
                                    min_bucket_side=32, steps=6, save_every=0, sample_every=0, lora_rank=2,
                                    lora_alpha=2.0, optimizer="adamw", weight_decay=0.1, learning_rate=1e-3,
                                    warmup_steps=0, compile_model=False, caption_dropout=0.0, save_state=False,
                                    batch_size=1, wan_experts="both", expert_switch_every=2, turbo_lora="",
                                    turbo_lora_2="", lora_ema=0.0, remote_render="off", sample_prompts=[],
                                    sample_before_training=False, probe_every=0), **over})
        _prepare(cfg, arch)
        made["arch"] = arch
        return cfg

    return make


def _prepare(cfg, arch):
    """Every item's caches written ahead: latents [16, (T,) 8, 8] (and I2V's conditions [20, (T,) 8, 8]), texts."""
    g = torch.Generator().manual_seed(1)
    for it in D.scan_dataset(cfg):
        it.latent_path.parent.mkdir(parents=True, exist_ok=True)
        h, w = it.height // 8, it.width // 8
        shape = (16, it.latent_frames, h, w) if it.frames > 1 else (16, h, w)
        for p in [it.latent_path] + ([it.latent_flip_path] if it.latent_flip_path else []):
            save_file({"latent": torch.randn(shape, generator=g)}, str(p))
            if arch.i2v:
                save_file({"condition": torch.randn((20,) + shape[1:], generator=g)}, str(D.condition_path(p)))
        save_file({"embeds": torch.randn(16, 32, generator=g).to(torch.bfloat16)}, str(it.text_path))
    negative = T.Trainer.negative_prompt(SimpleNamespace(cfg=cfg, arch=arch))
    for p in (D.dropout_prompt(cfg), *cfg.sample_prompts, negative, cfg.probe_face_prompt):
        path = D.text_cache_path(cfg, p or "")
        if not path.exists():
            save_file({"embeds": torch.randn(16, 32, generator=g).to(torch.bfloat16)}, str(path))


def _run(cfg):
    tr = T.Trainer(cfg)
    tr.run()
    return tr


def _job(cfg) -> Path:
    return Path(cfg.output_dir) / cfg.job_name


def _status(cfg) -> dict:
    return json.loads((_job(cfg) / "status.json").read_text(encoding="utf-8"))


def _steps_of(calls, per_step=1):
    return [calls[i:i + per_step] for i in range(0, len(calls), per_step)]


# ---------------------------------------------------------------- the training loop


def test_both_experts_alternate_inside_their_noise_ranges(rig):
    cfg = rig(steps=6, expert_switch_every=2)
    tr = _run(cfg)
    st = _status(cfg)
    assert st["stage"] == "finished" and st["step"] == 6 and all(v == v for v in st["losses"])
    assert [c[0] for c in CALLS] == ["high", "high", "low", "low", "high", "high"]
    for expert, k, _ in CALLS:
        lo, hi = grid_range(expert, 0.875)
        assert lo <= k <= hi, (expert, k)
    assert tr.pair.active == "high" and st["expert"] == "high"


def test_keel_pair_sigma_and_accumulation_keep_one_expert_per_step(rig):
    cfg = rig(steps=4, expert_switch_every=1, optimizer="keel5", keel_pair_sigma=True, gradient_accumulation=2,
              weight_decay=0.0)
    _run(cfg)
    steps = _steps_of(CALLS, 2)
    assert [s[0][0] for s in steps] == ["high", "low", "high", "low"]
    for s in steps:
        assert s[0][0] == s[1][0] and s[0][1] == s[1][1]  # one expert and one sigma for the step's micro-batches


def test_saved_files_are_one_per_expert_in_comfy_names(rig):
    cfg = rig(steps=4, save_every=1, keep_checkpoints=2)
    _run(cfg)
    job = _job(cfg)
    assert not (job / "job.safetensors").exists()
    files = {p.name for p in job.glob("*.safetensors")}
    assert files == {"job_high_noise.safetensors", "job_low_noise.safetensors",
                     "job_000002_high_noise.safetensors", "job_000002_low_noise.safetensors",
                     "job_000003_high_noise.safetensors", "job_000003_low_noise.safetensors"}  # pruned as pairs
    saved = {Path(p).name for p in _status(cfg)["saved"]}
    assert saved == files
    for expert in ("high", "low"):
        path = job / f"job_{expert}_noise.safetensors"
        state = load_file(str(path))
        with safe_open(str(path), "pt") as f:
            meta = f.metadata()
        assert state and all(k.startswith("diffusion_model.blocks.") for k in state)
        assert meta["rz_expert"] == f"{expert}_noise" and meta["rz_boundary"] == "0.875"
        assert meta["ss_steps"] == "4"
        # trained: the up weights moved off zero (steps 1-2 high, 3-4 low)
        assert any(float(v.abs().max()) > 0 for k, v in state.items() if k.endswith(".lora_up.weight"))
    assert ckptnames.complete(job / "job.safetensors", ("high", "low"))


def test_one_expert_trains_alone(rig):
    cfg = rig(steps=4, wan_experts="low", save_every=0)
    tr = _run(cfg)
    assert {c[0] for c in CALLS} == {"low"}
    assert all(n.startswith("low.") for n in tr.injected)
    files = {p.name for p in _job(cfg).glob("*.safetensors")}
    assert files == {"job_low_noise.safetensors"}


def test_the_idle_expert_is_left_alone_in_the_loop(rig):
    """Three steps on the high expert (switch every 3) with weight decay and weight noise: the low expert's LoRA is
    exactly as it was made (lora_up zero, lora_down its initial values)."""
    cfg = rig(steps=3, expert_switch_every=3, weight_noise=0.01)
    tr = _run(cfg)
    assert {c[0] for c in CALLS} == {"high"}
    low = {n: m for n, m in tr.injected.items() if n.startswith("low.")}
    assert low and all(float(m.lora_up.weight.detach().abs().max()) == 0.0 for m in low.values())
    fresh = tiny_pair("wan22_14b")  # the same names; their initial lora_down is drawn in the run's own order, so
    assert set(tr.injected) == {f"{e}.{n}" for e in ("high", "low") for n in  # compare structure here, and below
                                archs.Wan22Arch().lora_module_names(fresh.high, archs.Wan22Arch.default_targets, None)}
    saved = load_file(str(_job(cfg) / "job_low_noise.safetensors"))
    for name, m in low.items():
        key = "diffusion_model." + name[len("low."):]
        assert torch.equal(saved[key + ".lora_down.weight"].float(), m.lora_down.weight.detach().to(torch.bfloat16).float())


def test_keel5_keeps_each_experts_vote_pools_to_that_expert(rig, monkeypatch):
    """Keel5 through the loop, the experts switching every 2 steps: Automagic 5 builds its vote pools inside a param
    group, and the pair's groups are per expert, so no pool (and no pooled lr) mixes the two experts' weights, and
    both experts' weights get optimizer state."""
    built = []
    real = T.build_optimizer

    def build(*a, **k):
        opt = real(*a, **k)
        built.append(opt)
        return opt

    monkeypatch.setattr(T, "build_optimizer", build)
    cfg = rig(steps=8, expert_switch_every=2, optimizer="keel5")
    tr = _run(cfg)
    assert {c[0] for c in CALLS} == {"high", "low"}
    opt = built[-1]
    expert = {}
    for n, m in tr.injected.items():
        for p in m.adapter_params().values():
            expert[p] = n.split(".")[0]
            assert "lr" in opt.state[p]
    assert set(expert.values()) == {"high", "low"}
    for _, pool, _, _ in opt._pools:
        assert len({expert[p] for p in pool if p in expert}) <= 1


def test_samples_swap_experts_and_put_the_training_one_back(rig, monkeypatch):
    seen = []
    real_set_active = WanExpertPair.set_active

    def set_active(self, name):
        seen.append((name, torch.is_grad_enabled()))
        return real_set_active(self, name)

    monkeypatch.setattr(WanExpertPair, "set_active", set_active)
    cfg = rig(steps=3, expert_switch_every=1, sample_prompts=["a test"], sample_every=1, sample_width=64,
              sample_height=64, sample_steps=3, sample_cfg=4.0)
    tr = _run(cfg)
    samples = _status(cfg)["samples"]
    assert len(samples) >= 3 and all(Path(p).name.startswith("step") for p in samples)
    # the training forwards still follow the schedule, every one in grad mode on the step's expert
    assert [c[0] for c in CALLS] == ["high", "low", "high"]
    assert tr.pair.active == "high"
    assert any(name == "low" and not grad for name, grad in seen)  # a render crossed into the low expert


def test_default_on_settings_are_skipped_and_the_step_zero_sample_renders(rig, caplog):
    """lora_ema and remote_render as their defaults have them (on): the run turns both off for the pair, says so, and
    the step-0 sample renders with the training expert back in place after it."""
    caplog.set_level(logging.INFO, logger="rulztrainer")
    cfg = rig(steps=3, expert_switch_every=1, lora_ema=0.98, remote_render="auto", sample_before_training=True,
              sample_prompts=["a test"], sample_every=0, sample_width=64, sample_height=64, sample_steps=3,
              sample_cfg=4.0)
    tr = _run(cfg)
    assert tr.ema is None and tr.remote is None and tr.cfg.lora_ema == 0.0 and tr.cfg.remote_render == "off"
    assert "the weight average (lora_ema) is off" in caplog.text and "remote_render is off" in caplog.text
    assert (_job(cfg) / "samples" / "step000000_0.png").is_file()
    assert [c[0] for c in CALLS] == ["high", "low", "high"]  # step 1 on the high expert, after the step-0 render
    assert tr.pair.active == "high"


def test_best_files_of_a_pair_are_read_back(rig, tmp_path):
    """_resume_controller's best scores and the check run's final-file check read an expert pair's files."""
    from rulztrainer import checkrun, lora as L

    job = tmp_path / "j"
    job.mkdir()
    pair = tiny_pair("wan22_14b")
    names = archs.Wan22Arch().lora_module_names(pair.high, archs.Wan22Arch.default_targets, None)
    inj = L.inject_lora(pair.high, 2, 2.0, [], names=names)
    for e in ("high", "low"):
        L.save_lora(inj, ckptnames.expert_file(job / "x_best.safetensors", e),
                    metadata={"likeness_best": "61.50", "ss_steps": "40"})
    found = ckptnames.first_existing(job / "x_best.safetensors")
    assert found is not None and L.read_metadata(found)["likeness_best"] == "61.50"
    # rulz_agent --what best keeps both expert files
    import importlib.util
    spec = importlib.util.spec_from_file_location("rulz_agent_t", checkrun.ROOT / "scripts" / "vast" / "rulz_agent.py")
    agent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agent)
    assert agent.lora_stem("x_best_high_noise") == "x_best" and agent.lora_stem("x_best") == "x_best"


def _lightning_files(tmp_path, pair):
    out = {}
    for expert in ("high", "low"):
        names = archs.Wan22Arch().lora_module_names(pair.expert(expert), archs.Wan22Arch.default_targets, None)
        state = {}
        for n in names:
            mod = pair.expert(expert).get_submodule(n)
            state[f"diffusion_model.{n}.lora_down.weight"] = torch.zeros(4, mod.in_features)
            state[f"diffusion_model.{n}.lora_up.weight"] = torch.zeros(mod.out_features, 4)
            state[f"diffusion_model.{n}.alpha"] = torch.tensor(4.0)
        path = tmp_path / f"lightning_{expert}.safetensors"
        save_file(state, str(path))
        out[expert] = str(path)
    return out


def test_lightning_pair_attaches_per_expert_and_samples_four_steps(rig, tmp_path, monkeypatch, caplog):
    files = _lightning_files(tmp_path, tiny_pair("wan22_14b"))
    got = []
    arch_cls = type(archs.arch_by_name("wan22_14b"))
    real_sample = arch_cls.sample

    def sample(self, model, *a, **kw):
        got.append(kw)
        return real_sample(self, model, *a, **kw)

    monkeypatch.setattr(arch_cls, "sample", sample)
    cfg = rig(steps=2, sample_prompts=["a test"], sample_every=0, sample_width=64, sample_height=64, sample_steps=12,
              sample_cfg=3.0, turbo_lora=files["high"], turbo_lora_2=files["low"])
    caplog.set_level(logging.INFO, logger="rulztrainer")
    tr = _run(cfg)
    text = caplog.text
    assert "Lightning LoRA (high-noise expert)" in text and "Lightning LoRA (low-noise expert)" in text
    assert "matched 20 modules" in text  # 10 Linears per block x 2 blocks
    assert tr.pair.turbo_lora_attached and tr.lightning == files
    assert got and all(len(kw["sigmas"]) == 5 and kw["cfg"] == 1.0 and kw["steps"] == 4 for kw in got)
    # never merged into the trained LoRA
    assert set(load_file(str(_job(cfg) / "job_high_noise.safetensors"))) == \
        set(load_file(str(_job(cfg) / "job_low_noise.safetensors")))


def test_lightning_needs_both_files(rig, tmp_path):
    files = _lightning_files(tmp_path, tiny_pair("wan22_14b"))
    cfg = rig(steps=1, turbo_lora=files["high"], turbo_lora_2="")
    with pytest.raises(ValueError, match="is a pair"):
        _run(cfg)


def test_resume_carries_on_the_stretch_and_refuses_another_schedule(rig, caplog):
    cfg = rig(steps=4, expert_switch_every=2, save_state=True, save_state_every=2, keep_states=0)
    _run(cfg)
    state = _job(cfg) / "state_000002"
    st = torch.load(state / "train_state.pt", weights_only=True)
    assert st["experts"]["expert"] == "low" and st["experts"]["in_stretch"] == 0
    assert any(k.startswith("diffusion_model.high.blocks.") for k in load_file(str(state / "lora.safetensors")))
    CALLS.clear()
    caplog.set_level(logging.INFO, logger="rulztrainer")
    resumed = TrainConfig.from_dict({**cfg.to_dict(), "resume_state": str(state), "steps": 4})
    _run(resumed)
    assert [c[0] for c in CALLS] == ["low", "low"]
    assert "Expert pair resumed at step 2: the low-noise expert" in caplog.text
    other = TrainConfig.from_dict({**cfg.to_dict(), "resume_state": str(state), "steps": 4, "wan_experts": "high"})
    with pytest.raises(ValueError, match="wan_experts"):
        _run(other)
    forced = TrainConfig.from_dict({**cfg.to_dict(), "resume_state": str(state), "steps": 4, "wan_experts": "high",
                                    "resume_force": True})
    with pytest.raises(ValueError, match="wan_experts"):  # resume_force does not make it a warning
        _run(forced)
    assert st["experts"]["sources"]["low"]["fingerprint"] == runplan.source_fingerprint(
        Path(cfg.output_dir).parent / "transformer_2")
    # another low-noise expert (its folder's files changed) is refused, resume_force or not
    (Path(cfg.output_dir).parent / "transformer_2" / "model.safetensors").write_bytes(b"y" * 12)
    changed = TrainConfig.from_dict({**cfg.to_dict(), "resume_state": str(state), "steps": 4, "resume_force": True})
    with pytest.raises(ValueError, match="low-noise expert differs"):
        _run(changed)


def test_expert_source_problems():
    a = {"high": {"path": "D:\\models\\a\\transformer", "fingerprint": "f1"},
         "low": {"path": "D:\\models\\a\\transformer_2", "fingerprint": "f2"}}
    assert runplan.expert_source_problems(a, a) == []
    moved = {"high": {"path": "/workspace/b/transformer", "fingerprint": "f1"},
             "low": {"path": "/workspace/x.safetensors", "fingerprint": "f2"}}
    assert runplan.expert_source_problems(a, moved) == []  # the same weights elsewhere (a Windows state on Linux)
    same_name = {**a, "high": {"path": "D:\\models\\a\\transformer", "fingerprint": "other"}}
    assert any("high-noise expert differs" in p for p in runplan.expert_source_problems(a, same_name))
    assert runplan.expert_source_problems(None, a)  # a state without sources: refused
    assert runplan.expert_source_problems(a, {**a, "high": {"path": "x", "fingerprint": None}})
    assert runplan.expert_source_problems(a, {**a, "high": {"path": "", "fingerprint": None}}, ("low",)) == []


def _safetensors(path, fill: int, n: int = 64):
    save_file({"w": torch.full((n,), float(fill))}, str(path))


def test_source_fingerprint_follows_content_not_names(tmp_path, monkeypatch):
    """Two diffusers folders both called transformer/ with same-sized but different weights differ; the same weights
    under another name or folder match; shards count in name order; each file is read once per (path, size, mtime)."""
    a, b, c = (tmp_path / x / "transformer" for x in ("v1", "v2", "copy"))
    for d in (a, b, c):
        d.mkdir(parents=True)
    _safetensors(a / "diffusion_pytorch_model-00001-of-00002.safetensors", 1)
    _safetensors(a / "diffusion_pytorch_model-00002-of-00002.safetensors", 2)
    _safetensors(b / "diffusion_pytorch_model-00001-of-00002.safetensors", 1)
    _safetensors(b / "diffusion_pytorch_model-00002-of-00002.safetensors", 3)  # same size, other weights
    _safetensors(c / "diffusion_pytorch_model-00001-of-00002.safetensors", 1)
    _safetensors(c / "diffusion_pytorch_model-00002-of-00002.safetensors", 2)
    fa, fb, fc = (runplan.source_fingerprint(d) for d in (a, b, c))
    assert fa and fb and fa != fb and fa == fc
    single = tmp_path / "wan2.2_t2v_high_noise_14B_fp16.safetensors"
    _safetensors(single, 1)
    renamed = tmp_path / "renamed.safetensors"
    renamed.write_bytes(single.read_bytes())
    assert runplan.source_fingerprint(single) == runplan.source_fingerprint(renamed)
    assert runplan.source_fingerprint(tmp_path / "nothing") is None
    # a large data section: only its ends and the header are read (a change in the middle is not seen, by design)
    monkeypatch.setattr(runplan, "FINGERPRINT_EDGE", 16)
    big = tmp_path / "big.safetensors"
    _safetensors(big, 0, n=1000)
    raw = bytearray(big.read_bytes())
    start = 8 + int.from_bytes(raw[:8], "little")
    end_changed = bytearray(raw)
    end_changed[-1] ^= 1
    other = tmp_path / "big2.safetensors"
    other.write_bytes(bytes(end_changed))
    assert runplan.source_fingerprint(big) != runplan.source_fingerprint(other)
    raw[start + 2000] ^= 1  # the middle: not read
    middle = tmp_path / "big3.safetensors"
    middle.write_bytes(bytes(raw))
    assert runplan.source_fingerprint(big) == runplan.source_fingerprint(middle)
    # computed once per file (path, size, mtime)
    reads = []
    real_open = open

    def counting_open(p, *k, **kw):
        reads.append(str(p))
        return real_open(p, *k, **kw)

    monkeypatch.setattr("builtins.open", counting_open)
    runplan.source_fingerprint(a)
    runplan.source_fingerprint(a)
    assert not [r for r in reads if "v1" in r]  # (already read above)


def test_a_pair_best_that_lost_a_file_is_not_read(tmp_path):
    """The best-score reader with the run's experts: a complete pair is read; one surviving expert file of a
    two-expert best is not; a one-expert run's file and a legacy single file are read as before."""
    from rulztrainer import lora as L

    pair = tiny_pair("wan22_14b")
    names = archs.Wan22Arch().lora_module_names(pair.high, archs.Wan22Arch.default_targets, None)
    inj = L.inject_lora(pair.high, 2, 2.0, [], names=names)
    best = tmp_path / "x_best.safetensors"
    meta = {"likeness_best": "61.50", "ss_steps": "40", ckptnames.PAIR_ID_KEY: "p", ckptnames.PAIR_STEP_KEY: "40"}
    for e in ("high", "low"):
        L.save_lora(inj, ckptnames.expert_file(best, e), metadata=meta)
    assert ckptnames.checkpoint_metadata(best, ("high", "low"))["likeness_best"] == "61.50"
    ckptnames.expert_file(best, "high").unlink()
    assert ckptnames.checkpoint_metadata(best, ("high", "low")) is None
    assert ckptnames.checkpoint_metadata(best, ("low",))["likeness_best"] == "61.50"  # a one-expert run's
    assert ckptnames.checkpoint_metadata(best) is None  # (a single file named so: not there)
    L.save_lora(inj, best, metadata={"likeness_best": "50.00", "ss_steps": "10"})
    assert ckptnames.checkpoint_metadata(best)["likeness_best"] == "50.00"


def test_a_pair_is_written_whole_or_not_at_all(rig, monkeypatch):
    """The pair's files share one stamp; an error writing the second leaves the earlier pair as it was; a pair of
    files from two saves is not one checkpoint (complete, the best reader, resume_from)."""
    from rulztrainer import lora as L

    cfg = rig(steps=2, expert_switch_every=1)
    tr = _run(cfg)
    job = _job(cfg)
    final = job / "job.safetensors"
    stamps = [L.read_metadata(ckptnames.expert_file(final, e)) for e in ("high", "low")]
    assert stamps[0]["rz_pair_id"] == stamps[1]["rz_pair_id"] and stamps[0]["rz_pair_step"] == "2"
    assert ckptnames.complete(final, ("high", "low"))
    assert ckptnames.checkpoint_metadata(final, ("high", "low"))["ss_steps"] == "2"
    before = {e: ckptnames.expert_file(final, e).read_bytes() for e in ("high", "low")}
    real = L.save_lora
    n = [0]

    def flaky(injected, path, *a, **k):
        n[0] += 1
        if n[0] == 2:
            raise OSError("disk full (simulated)")
        return real(injected, path, *a, **k)

    monkeypatch.setattr(L, "save_lora", flaky)
    with pytest.raises(OSError):
        tr._save_adapter(tr.injected, final, {"ss_steps": "3"}, "bf16")
    monkeypatch.setattr(L, "save_lora", real)
    assert {e: ckptnames.expert_file(final, e).read_bytes() for e in ("high", "low")} == before
    assert not [p for p in job.iterdir() if p.name.endswith(".tmp")]
    # a low file of another save beside this high one
    other = job / "other.safetensors"
    tr._save_adapter(tr.injected, other, {"ss_steps": "9"}, "bf16")
    ckptnames.expert_file(final, "low").write_bytes(ckptnames.expert_file(other, "low").read_bytes())
    assert "different saves" in ckptnames.pair_problem([ckptnames.expert_file(final, e) for e in ("high", "low")])
    assert not ckptnames.complete(final, ("high", "low"))
    assert ckptnames.checkpoint_metadata(final, ("high", "low")) is None
    mixed = TrainConfig.from_dict({**cfg.to_dict(), "job_name": "job4", "steps": 1, "resume_from": str(final)})
    with pytest.raises(ValueError, match="not one checkpoint"):
        _run(mixed)


def test_ignored_noise_settings_are_named_once(rig, caplog):
    caplog.set_level(logging.INFO, logger="rulztrainer")
    cfg = rig(steps=1, timestep_shift=3.0, sigma_min=0.1, resolution_shift=True)
    _run(cfg)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Wan 2.2 A14B noise levels")]
    assert len(lines) == 1 and "timestep_shift 3.0" in lines[0] and "sigma_min 0.1" in lines[0]
    assert "resolution_shift True" in lines[0]
    assert not any(r.getMessage().startswith("Resolution shift:") for r in caplog.records)


def test_resume_from_loads_each_expert_file(rig, caplog):
    cfg = rig(steps=2, expert_switch_every=1)
    _run(cfg)
    caplog.set_level(logging.INFO, logger="rulztrainer")
    again = TrainConfig.from_dict({**cfg.to_dict(), "job_name": "job2", "steps": 1,
                                   "resume_from": str(_job(cfg) / "job_high_noise.safetensors")})
    tr = _run(again)
    assert f"Resumed {len(tr.injected)} LoRA modules" in caplog.text
    missing = TrainConfig.from_dict({**cfg.to_dict(), "job_name": "job3", "steps": 1,
                                     "resume_from": str(_job(cfg) / "nothing.safetensors")})
    with pytest.raises(ValueError, match="resume_from"):
        _run(missing)


# ---------------------------------------------------------------- I2V


def test_i2v_trains_with_each_items_cached_condition(rig):
    cfg = rig("wan22_14b_i2v", names=("a.png", "v.mp4"), steps=4, expert_switch_every=2, train_frames=5)
    _run(cfg)
    assert CALLS and all(c[2] is not None and c[2][1] == 20 for c in CALLS)
    shapes = {c[2][2:] for c in CALLS}
    assert shapes <= {(8, 8), (2, 8, 8)}  # a picture's [B, 20, h, w], a clip's [B, 20, T, h, w]
    for expert, k, _ in CALLS:
        lo, hi = grid_range(expert, 0.9)
        assert lo <= k <= hi


def test_i2v_samples_start_from_the_first_training_frames(rig, monkeypatch, caplog):
    got = []
    arch_cls = type(archs.arch_by_name("wan22_14b_i2v"))
    real_sample = arch_cls.sample

    def sample(self, model, *a, **kw):
        got.append(kw)
        return real_sample(self, model, *a, **kw)

    monkeypatch.setattr(arch_cls, "sample", sample)
    monkeypatch.setattr("rulztrainer.clips.first_frame", lambda p: Image.new("RGB", (80, 64), (10, 20, 30)))
    cfg = rig("wan22_14b_i2v", names=("a.png", "v.mp4", "w.mp4"), steps=1, train_frames=5, sample_frames=5,
              sample_prompts=["one", "two"], sample_every=0, sample_width=64, sample_height=64, sample_steps=2,
              sample_cfg=3.5)
    caplog.set_level(logging.INFO, logger="rulztrainer")
    tr = _run(cfg)
    assert [Path(p).name for p in tr.start_images] == ["v.mp4", "w.mp4"]  # the clips first; pictures only without
    assert got and all(kw["condition"].shape == (1, 20, 2, 8, 8) for kw in got)
    assert "start pictures for samples" in caplog.text


def test_i2v_condition_cache_beside_each_latent(tmp_path, monkeypatch):
    arch_cls = type(archs.arch_by_name("wan22_14b_i2v"))
    seen = []

    def condition_latent(self, vae, first, frames, h, w):
        seen.append((tuple(first.shape), frames, h, w, float(first.mean())))
        return torch.full((first.shape[0], 20, (frames - 1) // 4 + 1, h // 8, w // 8), float(first.mean()))

    monkeypatch.setattr(arch_cls, "condition_latent", condition_latent)
    monkeypatch.setattr(arch_cls, "encode_images", lambda self, v, x: torch.zeros(x.shape[0], 16, 8, 8))
    root = tmp_path / "set"
    root.mkdir()
    Image.new("RGB", (64, 64), (200, 10, 10)).save(root / "a.png")
    (root / "a.txt").write_text("a", encoding="utf-8")
    cfg = TrainConfig(dataset_dir=str(root), output_dir=str(tmp_path / "out"), job_name="job", device="cpu",
                      model_arch="wan22_14b_i2v", resolution=64, min_bucket_side=32, flip_augment=True)
    items = D.scan_dataset(cfg)
    assert all(D.conditions_missing(it, cfg) for it in items)
    assert D.latents_todo(items, cfg) == items
    D.cache_latents(items, cfg, TinyVAE())
    it = items[0]
    for p in (it.latent_path, it.latent_flip_path):
        cond = load_file(str(D.condition_path(p)))["condition"]
        assert cond.shape == (20, 8, 8) and D.condition_path(p) != p
    assert seen[0][:4] == ((1, 3, 64, 64), 1, 64, 64)
    assert not any(D.conditions_missing(x, cfg) for x in items) and D.latents_todo(items, cfg) == []
    # a T2V cache of the same latents: only the conditions are missing, and only they are encoded
    D.condition_path(it.latent_path).unlink()
    seen.clear()
    before = it.latent_path.stat().st_mtime_ns
    D.cache_latents(items, cfg, TinyVAE())
    assert len(seen) == 1 and it.latent_path.stat().st_mtime_ns == before
    # load_batch hands the condition of the latent it picked (plain or flipped)
    it.text_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"embeds": torch.zeros(4, 32)}, str(it.text_path))
    batch = D.load_batch([it], cfg, __import__("random").Random(0))
    assert batch.condition.shape == (1, 20, 8, 8)
    t2v = TrainConfig(**{**cfg.to_dict(), "model_arch": "wan22_14b"})
    assert not D.conditions_missing(it, t2v)
    # the source replaced and its latents deleted (the conditions left): the conditions are encoded again with them
    old = load_file(str(D.condition_path(it.latent_path)))["condition"].clone()
    Image.new("RGB", (64, 64), (10, 200, 10)).save(root / "a.png")
    it.latent_path.unlink()
    it.latent_flip_path.unlink()
    seen.clear()
    D.cache_latents([it], cfg, TinyVAE())
    assert len(seen) == 2  # the plain condition and the flipped one
    new = load_file(str(D.condition_path(it.latent_path)))["condition"]
    assert not torch.equal(old, new)


@pytest.mark.parametrize("family", ["wan22_14b", "wan22_14b_i2v"])
def test_arch_get_transformer_builds_a_working_pair(family, monkeypatch):
    """The family's own get_transformer (archs.py) around tiny experts: a WanExpertPair with the family's boundary, the
    LoRA names of both experts, a training step on one and a no-grad render that crosses into the other."""
    from rulztrainer import lora as L

    arch = archs.arch_by_name(family)
    src = tiny_pair(family)
    monkeypatch.setattr(type(arch), "get_experts", lambda self, c, d, device=None: (src.high, src.low))
    cfg = TrainConfig(model_arch=family, device="cpu")
    pair = arch.get_transformer(cfg, None)
    assert isinstance(pair, WanExpertPair) and pair.boundary == arch.boundary and str(pair.home) == "cpu"
    names = arch.lora_module_names(pair, list(arch.default_targets), None)
    injected = L.inject_lora(pair, 2, 2.0, [], names=names)
    pair.home_adapters()
    pair.set_active("high")
    cond = torch.zeros(1, 20, 8, 8) if arch.i2v else None
    kw = arch.model_kwargs(None, condition=cond)
    out = pair(torch.randn(1, 16, 8, 8), torch.tensor([990.0]), torch.randn(1, 8, 32), **kw)
    out.float().pow(2).mean().backward()
    assert all((m.lora_down.weight.grad is not None) == n.startswith("high.") for n, m in injected.items())
    with torch.no_grad(), pair.sampling():
        pair(torch.randn(1, 16, 8, 8), torch.tensor(100.0), torch.randn(1, 8, 32), **kw)
        assert pair.active == "low"
    assert pair.active == "high"


# ---------------------------------------------------------------- settings and refusals


def test_expert_pair_settings_and_refusals():
    cfg = TrainConfig(model_arch="wan22_14b", lora_ema=0.98, remote_render="auto")
    notes = runplan.expert_pair_settings(cfg)
    assert cfg.lora_ema == 0.0 and cfg.remote_render == "off" and len(notes) == 2
    assert runplan.expert_pair_settings(TrainConfig(model_arch="wan22_5b", lora_ema=0.98)) == []
    for over, word in (({"isolation": True}, "isolation"), ({"block_swap": 4}, "block_swap"),
                       ({"compile_model": True}, "compile_model"), ({"checkpoint_keep_blocks": 3}, "checkpoint_keep"),
                       ({"soup_files": ["x.safetensors"]}, "soup_files"), ({"noise_files": ["x"]}, "noise_files"),
                       ({"block_audit_every": 2}, "block_audit_every"), ({"probe_async": True}, "probe_async"),
                       ({"activation_offload": True}, "activation_offload")):
        with pytest.raises(ValueError, match=word):
            runplan.expert_pair_settings(TrainConfig(model_arch="wan22_14b", **over))
    runplan.expert_pair_settings(TrainConfig(model_arch="wan22_14b", compile_model="auto", checkpoint_keep_blocks=-1))


def test_resume_identity_for_both_experts():
    base = dict(model_arch="wan22_14b", model_source="files", transformer_file="/a/t2v_high_fp16.safetensors",
                transformer_file_2="/a/t2v_low_fp16.safetensors")
    saved = TrainConfig(**base).to_dict()
    refusals, _ = runplan.resume_identity(saved, TrainConfig(**{**base, "transformer_file": "/b/t2v_high_fp16.safetensors"}))
    assert refusals == []  # the same files elsewhere (a state brought from an instance)
    refusals, _ = runplan.resume_identity(saved, TrainConfig(**{**base, "transformer_file_2": "/a/other_low.safetensors"}))
    assert any("low-noise expert" in r for r in refusals)
    refusals, _ = runplan.resume_identity(saved, TrainConfig(**{**base, "wan_experts": "high"}))
    assert any("wan_experts" in r for r in refusals)
    refusals, _ = runplan.resume_identity(saved, TrainConfig(**{**base, "expert_switch_every": 5}))
    assert any("every 10" in r for r in refusals)
    refusals, _ = runplan.resume_identity(saved, TrainConfig(**{**base, "transformer_file": ""}))
    assert refusals == []  # a file left to the download: not known before it runs


def test_adapter_memory_counts_both_experts():
    one = runplan._adapter_gb(TrainConfig(model_arch="wan22_14b", wan_experts="high", lora_ema=0.0), {})
    both = runplan._adapter_gb(TrainConfig(model_arch="wan22_14b", wan_experts="both", lora_ema=0.0), {})
    assert one > 0 and abs(both - 2 * one) < 1e-9


def test_signal_correction_noise_reaches_the_step(rig, monkeypatch):
    """The noise with the picture mixed in is what the loss, the target and the noised input are built from."""
    from rulztrainer.losses import signal_correction

    seen, plain = [], []

    def spy(noise, latents, sigma, scale):
        plain.append((noise.clone(), latents.clone(), sigma.clone(), scale))
        return signal_correction(noise, latents, sigma, scale)

    real_loss = T.elementwise_loss
    monkeypatch.setattr(T, "signal_correction", spy)
    monkeypatch.setattr(T, "elementwise_loss",
                        lambda kind, pred, target, latents, noise, sigma: seen.append((target.clone(), noise.clone()))
                        or real_loss(kind, pred, target, latents, noise, sigma))
    T.Trainer(rig(steps=2, signal_correction_noise=0.1)).run()
    assert len(seen) == len(plain) == 2
    for (target, noise), (raw, latents, sigma, scale) in zip(seen, plain):
        want = signal_correction(raw, latents, sigma, 0.1)
        assert scale == 0.1 and torch.equal(noise, want) and torch.equal(target, want - latents)
    seen.clear(), plain.clear()
    T.Trainer(rig(steps=2, job_name="off")).run()
    assert len(seen) == 2 and not plain  # off: the step never asks
