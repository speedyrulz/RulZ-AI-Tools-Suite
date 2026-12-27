"""Memory the training loop used to hold longer than it needs: a failed step's tensors through its retry, the first
stage's optimizer under the reward stage, the sampling VAE and the body scorer's models during training steps, a resumed
state's optimizer through the model load, the sampling copies on the other GPUs, and the fp32 copies made on the way to
a file. Every value stays what it was."""
import copy
import gc
import random
import tracemalloc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from rulztrainer import bodysim, clips
from rulztrainer import finetune as FT
from rulztrainer import lora as L
from rulztrainer import personlikeness as PL
from rulztrainer import trainer as T
from rulztrainer.config import TrainConfig
from rulztrainer.dataset import dropout_prompt
from rulztrainer.multigpu import DataParallelLoRA, clone_to, run_queue
from test_run_safety import _go, _job, rig  # noqa: F401  (rig: the fixture)

CUDA = torch.cuda.is_available()


@pytest.fixture
def no_gc():
    """Reference counting alone: what is freed here is freed at that moment, not at some later collection."""
    gc.collect()
    gc.disable()
    yield
    gc.enable()


def _bare(**attrs) -> T.Trainer:
    t = T.Trainer.__new__(T.Trainer)
    for k, v in attrs.items():
        setattr(t, k, v)
    return t


# ------------------------------------------------------------ errors of worker threads


def _failing(bad):
    """(fn(job), the weakrefs of the tensors each failing call held)"""
    held = []

    def fn(job):
        activations = torch.zeros(64)
        if job in bad:
            held.append(weakref.ref(activations))
            raise torch.OutOfMemoryError(f"job {job}")
        return job * 10

    return fn, held


@pytest.mark.parametrize("bad", [(0,), (1,), (2,), (0, 2)])
def test_a_failed_data_parallel_step_is_gone_before_its_retry(no_gc, bad):
    dp = DataParallelLoRA({}, [(None, {}, "cpu")] * 2)
    fn, held = _failing(bad)
    said = ""
    try:
        dp.run(fn, [0, 1, 2])
    except torch.OutOfMemoryError as e:
        said = str(e)
        gc.collect()  # the trainer's free_cuda(), inside its except block
    assert said == f"job {bad[0]}"  # the first failed job's error, as before
    assert len(held) == len(bad) and not any(r() is not None for r in held)
    assert dp.run(lambda j: j * 10, [3, 1, 2]) == [30, 10, 20]


def test_a_failed_parallel_render_is_gone_after_the_error(no_gc):
    fn, held = _failing((0, 1))
    try:
        run_queue(["cpu", "cpu"], [0, 1], lambda w, j: fn(j))
    except torch.OutOfMemoryError:
        gc.collect()
    assert held and not any(r() is not None for r in held)


# ------------------------------------------------------------ copies on another GPU


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(256, 256).to(torch.bfloat16).requires_grad_(False)
        self.b = nn.Linear(256, 256, bias=False)
        self.tied = nn.Linear(256, 256, bias=False)
        self.tied.weight = self.b.weight
        self.register_buffer("scale", torch.arange(4))
        self.extras = [torch.ones(3)]


def test_clone_to_makes_no_second_copy_on_the_way(monkeypatch):
    m = _Net()
    cloned = []
    real = torch.Tensor.clone
    monkeypatch.setattr(torch.Tensor, "clone", lambda t, *a, **k: cloned.append(t.numel()) or real(t, *a, **k))
    on_meta = clone_to(m, "meta")  # (another device than the source's)
    assert not cloned  # deepcopy cloned every weight where it was, then moved the clone
    assert all(t.device.type == "meta" for t in (*on_meta.parameters(), *on_meta.buffers()))
    assert all(t.device.type == "cpu" for t in (*m.parameters(), *m.buffers()))


def test_clone_to_is_the_same_module_as_before():
    m = _Net()
    old, new = copy.deepcopy(m).to("cpu"), clone_to(m, "cpu")
    want, got = old.state_dict(), new.state_dict()
    assert want.keys() == got.keys()
    source = {t.untyped_storage().data_ptr() for t in m.state_dict().values()}
    for k in want:
        assert torch.equal(want[k], got[k]) and want[k].dtype == got[k].dtype
        assert got[k].untyped_storage().data_ptr() not in source  # nothing is shared with the original
    assert [p.requires_grad for p in new.parameters()] == [p.requires_grad for p in m.parameters()]
    assert new.tied.weight is new.b.weight and new.b.weight is not m.b.weight
    assert torch.equal(new.extras[0], m.extras[0]) and new.extras[0] is not m.extras[0]


def test_clone_to_a_quantized_layer():
    from rulztrainer import quant as Q

    w = torch.randn(128, 128)
    m = nn.Sequential(Q.QuantLinear(Q.quantize_weight(w, "int8_convrot", group=64), None, torch.bfloat16,
                                    int8_matmul=False))
    old, new = copy.deepcopy(m), clone_to(m, "cpu")
    x = torch.randn(3, 128, dtype=torch.bfloat16)
    assert torch.equal(old(x), new(x)) and torch.equal(m(x), new(x))


class _Render(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = L.LoRALinear(nn.Linear(4, 4), rank=2, alpha=2.0)


def _slots_trainer(monkeypatch, sample_model):
    """Two "GPUs" whose copies are plain modules; returns (trainer, training model, weakrefs of the sampling copies,
    what was alive as the training copies moved back)."""
    refs, alive = [], []

    class Train(_Render):
        def to(self, dev):
            if dev != "cpu":
                alive.append(sum(r() is not None for r in refs))
            return self

    def clone(module, device):
        c = copy.deepcopy(module)
        refs.append(weakref.ref(c))
        return c

    monkeypatch.setattr(T, "clone_to", clone)
    model = Train()
    base = _Render()
    base.to = lambda dev: base
    t = _bare(cfg=SimpleNamespace(sample_model_path=sample_model, multi_gpu="data_parallel"), block_swap=None,
              replicas=[(model, None, "cuda:0"), (Train(), None, "cuda:1")],
              status=SimpleNamespace(update=lambda **k: None), compiled=False, vaes={},
              vae=SimpleNamespace(device="cuda:0"), id_loss=None, vae_parked=None)
    t.side_devices = lambda: ["cuda:0", "cuda:1"]
    t._get_sample_model = lambda: base
    t._vae_on = lambda d: t.vae if d == "cuda:0" else t.vaes.setdefault(d, clone(nn.Linear(2, 2), d))
    t._park_vae = lambda: (t.vaes.clear(), alive.append(sum(r() is not None for r in refs)))
    return t, model, refs, alive


@pytest.mark.parametrize("sample_model", ["", "turbo.safetensors"])
def test_the_copies_on_the_other_gpus_go_before_training_comes_back(monkeypatch, no_gc, sample_model):
    t, model, refs, alive = _slots_trainer(monkeypatch, sample_model)
    with t._sampling_slots(model, 1) as slots:  # (the callers' form: the name `slots` outlives the block)
        assert len(slots) == 2 and all(s.model is not None and s.vae is not None for s in slots)
        assert len(refs) == (2 if sample_model else 1)  # the sampling model's copy and the VAE's
    assert alive and not any(alive)
    assert len(slots) == 2


def test_the_block_audit_lets_the_sampling_copies_go(monkeypatch, no_gc):
    from rulztrainer import blockaudit

    t, model, refs, alive = _slots_trainer(monkeypatch, "turbo.safetensors")
    t.cfg = SimpleNamespace(sample_model_path="turbo.safetensors", multi_gpu="data_parallel", block_audit_seeds=1,
                            probe_checks=[], probe_seeds=1)
    t.last_probe = (None, None, [], {"face": [50.0]})
    t.controller = SimpleNamespace(check_ref=None, normalize=False)
    t.block_audit = SimpleNamespace(groups=[{"name": "g", "span": "0", "blocks": [0], "modules": ["lin"]}],
                                    record=lambda row: None, history=[])
    t._free_for_rendering = lambda: None
    t._probe_with = lambda slots, step, **k: (None, None, [], {"face": [40.0]})
    monkeypatch.setattr("rulztrainer.promptcheck.checks", lambda cfg: [])
    monkeypatch.setattr("rulztrainer.likeness.probe_seed_count", lambda cfg, step: 1)
    monkeypatch.setattr(blockaudit, "describe", lambda row: "")
    t._run_block_audit(model, 1)
    assert len(refs) == 2 and alive and not any(alive)


# ------------------------------------------------------------ clips


def _old_to_uint8(frames):
    return ((frames.permute(0, 2, 3, 1).float().cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype("uint8")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n", [0, 1, 7])
def test_a_clips_frames_are_the_same_bytes(n, dtype):
    g = torch.Generator().manual_seed(n)
    x = (torch.randn(n, 3, 16, 24, generator=g) * 0.8).to(dtype)  # (some values outside [-1, 1])
    want, got = _old_to_uint8(x), clips.to_uint8(x)
    assert got.dtype == np.uint8 and got.shape == want.shape == (n, 16, 24, 3) and np.array_equal(got, want)
    assert got.flags.c_contiguous and got.flags.owndata


def test_a_clip_is_converted_without_whole_fp32_copies():
    x = torch.rand(24, 3, 64, 64) * 2 - 1
    tracemalloc.start()
    try:
        out = clips.to_uint8(x)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2 * out.nbytes  # (the fp32 clip alone is 4 times its size)


# ------------------------------------------------------------ a fine-tune's extraction


def _deltas():
    g = torch.Generator().manual_seed(3)
    return {f"layers.{i}.q": torch.randn(24, 3, generator=g) @ torch.randn(3, 16, generator=g) * 0.05
            for i in range(3)}


def _tuner(deltas):
    ft = FT.FineTuner.__new__(FT.FineTuner)
    ft.device, ft.cycles, ft.held = "cpu", 0, {}
    ft.slots = {n: SimpleNamespace(delta=d, live=None) for n, d in deltas.items()}
    ft.delta_of = lambda slot, device=None: slot.delta
    return ft


@pytest.mark.parametrize("fmt", ["comfy", "peft", "folded", "comfy_ab", "kohya"])
@pytest.mark.parametrize("dtype", ["bf16", "fp16", "fp32"])
def test_an_extracted_lora_is_the_same_file(tmp_path, fmt, dtype):
    ft = _tuner(_deltas())
    for name, stubs in (("old", ft.extract(4)), ("new", ft.extract(4, dtype=L.SAVE_DTYPES[dtype]))):
        L.save_lora(stubs, tmp_path / f"{name}.safetensors", dtype=dtype, fmt=fmt)
    old, new = (load_file(str(tmp_path / f"{n}.safetensors")) for n in ("old", "new"))
    assert old.keys() == new.keys() and len(old) >= 6
    assert all(old[k].dtype == new[k].dtype and torch.equal(old[k], new[k]) for k in old)
    held = [p for s in ft.extract(4).values() for p in s.adapter_params().values()]
    assert all(p.dtype == torch.float32 for p in held)  # without a dtype: fp32, as before


@pytest.mark.parametrize("fmt", ["comfy", "peft"])
def test_extract_file_holds_the_factors_in_the_files_dtype(tmp_path, monkeypatch, fmt):
    deltas = _deltas()
    save_file({f"{n}.delta": d for n, d in deltas.items()}, str(tmp_path / "d.safetensors"))
    seen = []
    real = L.save_lora
    monkeypatch.setattr(L, "save_lora", lambda stubs, *a, **k: (
        seen.extend(p.dtype for s in stubs.values() for p in s.adapter_params().values()), real(stubs, *a, **k)))
    assert FT.extract_file(tmp_path / "d.safetensors", tmp_path / "x.safetensors", 4, fmt) == 3
    assert set(seen) == {torch.bfloat16}
    real(_tuner(deltas).extract(4), tmp_path / "old.safetensors", dtype=torch.bfloat16, fmt=fmt)
    old, new = load_file(str(tmp_path / "old.safetensors")), load_file(str(tmp_path / "x.safetensors"))
    assert old.keys() == new.keys() and all(torch.equal(old[k], new[k]) for k in old)


def test_a_fine_tune_save_drops_each_ranks_factors(tmp_path, monkeypatch, no_gc):
    ft = _tuner(_deltas())
    refs, alive, dtypes = [], [], set()
    real = ft.extract

    def extract(rank, **k):
        alive.append(sum(r() is not None for r in refs))
        out = real(rank, **k)
        for s in out.values():
            refs.extend(weakref.ref(p) for p in s.adapter_params().values())
            dtypes.update(p.dtype for p in s.adapter_params().values())
        return out

    def save_delta(path, meta):
        alive.append(sum(r() is not None for r in refs))
        path.write_bytes(b"x")

    ft.extract, ft.save_delta = extract, save_delta
    cfg = TrainConfig(finetune=True, finetune_extract_ranks=[4, 2], finetune_save_delta=True, job_name="job")
    t = _bare(cfg=cfg, ft=ft, job_dir=tmp_path, devices=["cpu"], _merge_ident=[],
              arch=SimpleNamespace(name="x", lora_format="comfy"),
              status=SimpleNamespace(data={"saved": []}, write=lambda: None))
    monkeypatch.setattr(T, "arch_metadata", lambda arch: {})
    t._finetune_save(5, True)
    assert len(refs) == 12 and alive == [0, 0, 0] and dtypes == {torch.bfloat16}


# ------------------------------------------------------------ the first stage's optimizer


def test_the_reward_stage_starts_without_the_first_optimizer(rig, monkeypatch, no_gc):  # noqa: F811
    cfg, _, _ = rig
    cfg.steps, cfg.save_state = 2, True
    cfg.reward_steps, cfg.face_refs, cfg.lora_ema = 2, ["x.png"], 0.9
    cfg.reward_prompts = [dropout_prompt(cfg)]  # (a prompt the fixture has cached)
    monkeypatch.setattr(TrainConfig, "validate", lambda self, *a, **k: None)
    made, got = [], {}
    real = T.build_optimizer

    def build(*a, **k):
        opt = real(*a, **k)
        made.append(opt)
        return opt

    def stage(self, model, injected, step):
        got["state"] = [len(o.state) for o in made]
        got["exp_avg"] = sum(1 for r in refs if r() is not None)
        got["lora"] = {n: p.detach().clone() for n, m in injected.items() for n, p in m.adapter_params().items()}
        got["grads"] = [p.grad for m in injected.values() for p in m.adapter_params().values()]

    refs = []
    real_state = T.Trainer.save_state

    def save_state(self, step, injected, optimizer, *a, **k):
        refs.extend(weakref.ref(s["exp_avg"]) for s in optimizer.state.values())
        return real_state(self, step, injected, optimizer, *a, **k)

    for name in ("_make_face_scorer", "_make_body_scorer", "_make_controller"):
        monkeypatch.setattr(T.Trainer, name, lambda self, *a: None)
    monkeypatch.setattr(T.Trainer, "_check_face_scoring", lambda self: None)
    monkeypatch.setattr(T, "build_optimizer", build)
    monkeypatch.setattr(T.Trainer, "save_state", save_state)
    monkeypatch.setattr(T.Trainer, "_reward_stage", stage)
    _go(cfg)
    assert made and refs and got["state"] == [0] * len(made) and got["exp_avg"] == 0
    assert got["grads"] and all(g is None for g in got["grads"])  # (the stage's zero_grad does the same)
    assert any(float(p.abs().sum()) > 0 for p in got["lora"].values())
    assert list(_job(cfg).glob("state_*/train_state.pt"))  # the state was saved with its optimizer first


# ------------------------------------------------------------ the sampling VAE beside the identity loss


class _Vae(nn.Module):
    """A VAE that says it is on a GPU; its weights are on the CPU here."""
    config = {}

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(4, 4, 3, padding=1)
        self.register_buffer("scale", torch.full((4,), 0.5))
        self.on = "cuda:0"

    @classmethod
    def from_config(cls, config):
        return cls()

    @property
    def device(self):
        return torch.device(self.on)

    def enable_gradient_checkpointing(self):
        pass

    def forward(self, x):
        return self.conv(x) * self.scale.view(1, -1, 1, 1)


def _identity_trainer(monkeypatch, vae, grad_vae):
    from rulztrainer import idloss

    built = SimpleNamespace(pick_ref=lambda: 0, refs=[0])

    def build(cfg, scorer, decode, dev, **k):
        built.decode = decode
        return built

    monkeypatch.setattr(idloss, "build", build)
    t = _bare(cfg=TrainConfig(id_loss_weight=0.1, face_refs=["x"]), devices=["cuda:0"], vae=vae, vaes={}, id_loss=None,
              face_scorer=SimpleNamespace(model_name="buffalo_l"), controller=None, vae_parked=None, vae_park_rows=None,
              arch=SimpleNamespace(name="x", grad_vae=grad_vae, decode_latents_grad=lambda v, z: v(z)),
              status=SimpleNamespace(update=lambda **k: None))
    monkeypatch.setattr(T, "refuse_without_velocity", lambda *a: None)
    t.id_loss = t._make_id_loss()
    return t


def test_the_vae_parks_beside_an_identity_loss_with_its_own_copy(monkeypatch):
    from rulztrainer.moss.loading import grad_vae

    vae = _Vae().requires_grad_(False)
    t = _identity_trainer(monkeypatch, vae, grad_vae)
    z = torch.randn(1, 4, 8, 8, dtype=torch.bfloat16)
    want, full = t.id_loss.decode(z), vae(z.float())
    before = vae.conv.weight.data_ptr()
    t._park_vae()
    assert t.vae_parked == "cuda:0" and vae.conv.weight.data_ptr() != before
    assert torch.equal(t.id_loss.decode(z), want)  # the loss's own copy, its shared buffers included, is untouched
    vae.on = "cpu"
    t.vae_parked = "cpu"
    assert t._vae_on("cpu") is vae and t.vae_parked is None and torch.equal(vae(z.float()), full)


def test_the_vae_stays_when_the_identity_loss_decodes_with_it(monkeypatch):
    vae = _Vae()
    t = _identity_trainer(monkeypatch, vae, lambda v: v)
    before = vae.conv.weight.data_ptr()
    t._park_vae()
    assert t.vae_parked is None and vae.conv.weight.data_ptr() == before


# ------------------------------------------------------------ a resumed state


def _state(folder, params, lr=0.1):
    folder.mkdir()
    opt = torch.optim.AdamW(params, lr=lr)
    sum((p ** 2).sum() for p in params).backward()
    opt.step()
    torch.save({"step": 7, "optimizer": opt.state_dict(), "ema": {"shadow": [p.detach().clone() for p in params]},
                "id_aligner": {"w": torch.ones(8)}, "id_align_opt": {"state": {0: torch.ones(8)}},
                "config": TrainConfig().to_dict(), "sound_training": 1.0, "likeness_mode": "single"},
               folder / "train_state.pt")
    return opt


def test_the_preflight_keeps_only_the_settings_of_a_training_state(tmp_path, monkeypatch, no_gc):
    _state(tmp_path / "state_000007", [nn.Parameter(torch.randn(64, 64))])
    refs = []
    real = T.load_train_state

    def load(path):
        st = real(path)
        refs.extend(weakref.ref(s["exp_avg"]) for s in st["optimizer"]["state"].values())
        refs.extend(weakref.ref(s) for s in st["ema"]["shadow"])
        return st

    monkeypatch.setattr(T, "load_train_state", load)
    t = _bare(status=SimpleNamespace(update=lambda **k: None))
    cfg = TrainConfig(resume_state=str(tmp_path / "state_000007"))
    t._preflight_resume(cfg)
    assert len(refs) == 2 and all(r() is None for r in refs)
    st = t._resume_state_cache[1]
    assert not {"optimizer", "ema", "id_aligner", "id_align_opt"} & st.keys()
    assert st["step"] == 7 and st["config"] == TrainConfig().to_dict()
    monkeypatch.setattr(T, "load_train_state", lambda path: pytest.fail("read again"))
    assert t._resumed_likeness_mode(cfg) == "single"  # the later checks still read the cache


def test_load_state_after_the_preflight_restores_everything(tmp_path):
    from test_ema import _trainer, lora

    model, inj = lora()
    tr = _trainer(tmp_path, inj, model)
    opt = T.build_optimizer(tr.cfg, list(L.lora_parameters(inj)))
    sched = T.build_scheduler(tr.cfg, opt)
    for p in L.lora_parameters(inj):
        p.grad = torch.ones_like(p)
    opt.step()
    path = tr.save_state(4, inj, opt, sched, torch.Generator().manual_seed(1), random.Random(1))
    got = []
    for preflight in (False, True):
        model2, inj2 = lora(seed=1)
        t = _trainer(tmp_path, inj2, model2)
        if preflight:
            t._read_resume_state(path)
            assert "optimizer" not in t._resume_state_cache[1]
        opt2 = T.build_optimizer(t.cfg, list(L.lora_parameters(inj2)))
        assert t.load_state(path, inj2, opt2, T.build_scheduler(t.cfg, opt2), torch.Generator(), random.Random()) == 4
        assert t._resume_state_cache is None
        got.append([v for s in opt2.state.values() for v in s.values() if torch.is_tensor(v)])
    saved = [v for s in opt.state.values() for v in s.values() if torch.is_tensor(v)]
    assert saved and all(torch.equal(a, b) and torch.equal(a, c) for a, b, c in zip(saved, *got))


# ------------------------------------------------------------ the body scorer's models between scoring rounds


class _Dino(nn.Module):
    """DINOv2's shape for the scorer: pixel_values -> last_hidden_state."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, 8, 32, stride=32)
        self.register_buffer("bias", torch.linspace(0, 1, 8))

    @property
    def dtype(self):
        return self.proj.weight.dtype

    def forward(self, pixel_values):
        x = self.proj(pixel_values).flatten(2).transpose(1, 2)
        return SimpleNamespace(last_hidden_state=x + self.bias.to(x.dtype))


def _appearance(tmp_path, device="cpu"):
    from PIL import Image

    torch.manual_seed(0)
    s = bodysim.AppearanceScorer.__new__(bodysim.AppearanceScorer)
    s.device, s.min_cover, s.processor = device, 0.9, None
    s.model = _Dino().to(torch.bfloat16).to(device).eval().requires_grad_(False)
    s.window = lambda p: (Image.open(p).convert("RGB"), 1.0)
    pics = []
    for i in range(4):
        pics.append(tmp_path / f"{i}.png")
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (48, 32, 3), dtype=np.uint8)).save(pics[-1])
    s.set_references(pics[:2])
    return s, pics


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not CUDA, reason="CUDA"))])
def test_parked_body_models_score_the_same(tmp_path, device):
    scorer, pics = _appearance(tmp_path, device)
    person = PL.scorer_copy(scorer, pics[2:])  # (a shallow copy: the models are shared)
    want = [(scorer.score(p), person.score(p)) for p in pics]
    parking = T.ParkedModels([scorer.model], device)
    old = scorer.model.proj.weight.data_ptr()
    for _ in range(2):
        parking.park()
        parking.park()
        assert parking.parked and scorer.model.proj.weight.data_ptr() != old
        assert all(t.device.type == "cpu" for t in (*scorer.model.parameters(), *scorer.model.buffers()))
        assert [(scorer.score(p), person.score(p)) for p in pics] == want
        assert not parking.parked and str(scorer.model.proj.weight.device) == device
    assert person.model is scorer.model


def test_parking_frees_the_models_weights(no_gc):
    m = _Dino()
    refs = [weakref.ref(t) for t in m.buffers()]
    parking = T.ParkedModels([m], "cpu")
    parking.park()
    assert all(r() is None for r in refs) and len(parking.rows) == 3
    rows = parking.rows
    m(torch.zeros(1, 3, 32, 32))
    parking.park()
    assert parking.rows is rows  # the RAM copies are made once


def test_models_that_do_not_fit_wait_in_ram_for_the_next_picture():
    class Full:
        """A RAM copy whose upload runs out of memory."""

        def __init__(self, t):
            self.t = t

        def is_pinned(self):
            return False

        def to(self, *a, **k):
            raise torch.OutOfMemoryError("simulated")

    m = _Dino()
    x = torch.randn(1, 3, 64, 64)
    want = m(x).last_hidden_state
    parking = T.ParkedModels([m], "cpu")
    parking.park()
    good = list(parking.rows)
    back = []
    parking._point_at_ram = lambda: back.append(1)
    parking.rows = [*good[:-1], (*good[-1][:3], Full(good[-1][3]))]
    with pytest.raises(torch.OutOfMemoryError):
        m(x)
    assert back == [1] and parking.parked
    parking.rows = good
    assert torch.equal(m(x).last_hidden_state, want) and not parking.parked


@pytest.mark.parametrize("kind,ft,device,parks", [
    ("appearance", None, "cuda:0", True), ("anchored", None, "cuda:0", True),
    ("appearance", object(), "cuda:0", False),  # a fine-tune
    ("appearance", None, "cuda:1", False),  # a GPU that does not train
    ("appearance", None, "cpu", False)])
def test_only_a_run_that_trains_on_that_gpu_parks_the_body_models(monkeypatch, kind, ft, device, parks):
    from rulztrainer import bodyanchor

    models = {"siglip": _Dino(), "dino": _Dino()}

    class Scorer:
        ready, needs_strangers, ref_self_similarity, ref_count = True, False, None, 2

        def __init__(self, *a, **k):
            self.device, self.model, self.models = device, models["dino"], models

        def set_references(self, refs):
            pass

    monkeypatch.setattr(bodysim, "available", lambda: (True, ""))
    monkeypatch.setattr(bodysim, "AppearanceScorer", Scorer)
    monkeypatch.setattr(bodyanchor, "AnchoredScorer", Scorer)
    t = _bare(cfg=TrainConfig(body_refs=["x"], body_score=kind, body_device=device), ft=ft, devices=["cuda:0"],
              status=SimpleNamespace(update=lambda **k: None), _stage_progress=lambda *a: None)
    assert isinstance(t._make_body_scorer(), Scorer)
    assert (t.body_parking is not None) == parks
    t._park_body_models()
    if parks:
        assert t.body_parking.parked and len(t.body_parking.models) == (1 if kind == "appearance" else 2)


def test_every_step_starts_with_the_body_models_parked(rig, monkeypatch):  # noqa: F811
    """The real loop: something scores a picture between steps, and no step runs with the models still up."""
    cfg, _, _ = rig
    cfg.steps = 2
    m = _Dino()
    parking = T.ParkedModels([m], "cpu")
    monkeypatch.setattr(T.Trainer, "body_parking", parking)
    seen = []
    real = T.load_batch

    def load_batch(*a, **k):
        seen.append(parking.parked)
        m(torch.zeros(1, 3, 32, 32))  # (scored after this step began: the next one parks them again)
        return real(*a, **k)

    monkeypatch.setattr(T, "load_batch", load_batch)
    _go(cfg)
    assert len(seen) == 2 and all(seen)
