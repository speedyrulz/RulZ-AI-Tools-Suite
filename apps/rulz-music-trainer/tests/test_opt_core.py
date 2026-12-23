"""Work the core and the families must not do twice, or at all: DoRA norms per render, thread counts above the quota,
the walk of hidden dataset folders, a random init of weights that are loaded, unused norms; and one naming rule."""
import json
import logging
import os
import warnings
from pathlib import Path

import pytest
import torch

import test_heartmula
import test_stableaudio3
import test_yue2
from rulzmusic import extract_finetune
from rulzmusic import remoterender
from rulzmusic import train as cli
from rulzmusic.common import machine
from rulzmusic.common.lora import LoRALinear
from rulzmusic.core.loop import default_optimizer, eval_mode
from test_acestep15_adapters import make_stage, randomize
from test_samples import CaptureCodec, FakeGenModel, FakeTextEncoder, FakeTokenizer, fake_stage

warnings.filterwarnings("ignore")


# ---- DoRA norms (finding 2)

@pytest.fixture
def norm_calls(monkeypatch):
    calls = []
    original = LoRALinear.merged_col_norm
    monkeypatch.setattr(LoRALinear, "merged_col_norm", lambda self: calls.append(self) or original(self))
    return calls


@pytest.mark.parametrize("adapter", ["lora", "lokr"])
def test_a_render_computes_each_dora_norm_once(tmp_path, norm_calls, adapter):
    stage = make_stage(adapter, dora=True)
    nets = stage.load_trainable(None)
    randomize(stage)
    stage.codec = CaptureCodec()
    stage._tokenizer, stage._text_encoder = FakeTokenizer(), FakeTextEncoder()
    stage._silence = torch.randn(1, 60, 64, generator=torch.Generator().manual_seed(5))
    prompts = [{"name": "a", "caption": "lofi", "lyrics": ""}, {"name": "b", "caption": "jazz", "lyrics": "la"}]

    def render():
        norm_calls.clear()
        stage.codec.latents.clear()
        stage.render_all(nets, prompts, 0.4, 7, 4, 3.0, tmp_path, 0)
        return torch.stack(stage.codec.latents), len(norm_calls)

    def uncached():
        nets["dit"].eval()
        return render()

    layers = len(stage.injected)
    plain, n_plain = uncached()
    with eval_mode(nets):
        kept, n_kept = render()
    assert n_kept == layers and n_plain > 4 * layers
    assert torch.equal(kept, plain)

    # weights changed in place (an optimizer step, an EMA swap, a remote round's state) are seen, also inside one render
    with eval_mode(nets):
        render()
        with torch.no_grad():
            for m in stage.injected.values():
                for p in m.adapter_params().values():
                    p.copy_(p * 1.5)
        changed, n_changed = render()
    assert n_changed == layers
    fresh, _ = uncached()
    assert torch.equal(changed, fresh) and not torch.equal(changed, plain)

    # training computes it once for all micro-batches (and checkpointing recomputes) of a step, and again after it
    m = next(iter(stage.injected.values()))
    params = list(m.adapter_params().values())
    optimizer = default_optimizer(params, 0.01)  # the loop's own: one that hides its writes would fail here
    norm_calls.clear()
    x = torch.randn(1, 3, m.in_features)
    for _ in range(2):
        norm_calls.clear()
        (m(x).square().mean() + m(x).square().mean()).backward()
        assert len(norm_calls) == 1
        optimizer.step()
        optimizer.zero_grad()
    after = m(x)
    m._dora_norm = None
    assert torch.equal(after, m(x))
    m.scale *= 2
    norm_calls.clear()
    m(x)
    assert len(norm_calls) == 1
    m.init_adapter()
    assert m._dora_norm is None


# ---- the CPU quota (finding 6)

@pytest.fixture
def threads(monkeypatch):
    for name in machine.THREAD_ENV:
        monkeypatch.delenv(name, raising=False)
    calls = []
    monkeypatch.setattr(torch, "get_num_threads", lambda: 24)
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    monkeypatch.setattr(machine, "cpu_quota", lambda: 2.5)
    return calls


def test_the_cpu_quota_caps_the_threads(threads, monkeypatch):
    assert machine.cap_cpu_threads() == 2 and threads == [2]
    threads.clear()
    monkeypatch.setenv("OMP_NUM_THREADS", "8")  # the user's own count wins
    assert machine.cap_cpu_threads() is None
    monkeypatch.delenv("OMP_NUM_THREADS")
    monkeypatch.setattr(machine, "cpu_quota", lambda: None)  # Windows, or no limit
    assert machine.cap_cpu_threads() is None

    def broken():
        raise OSError("no cgroup")

    monkeypatch.setattr(machine, "cpu_quota", broken)
    assert machine.cap_cpu_threads() is None
    assert threads == []


def test_a_run_from_the_command_line_caps_the_threads_first(threads, tmp_path, monkeypatch, caplog):
    at_start = []
    monkeypatch.setattr(cli, "run", lambda *a, **k: at_start.append(list(threads)) or {})
    config = tmp_path / "run.yaml"
    config.write_text(json.dumps({"family": "acestep15", "dataset": str(tmp_path), "output_dir": str(tmp_path / "o")}),
                      encoding="utf-8")
    with caplog.at_level(logging.INFO, logger="rulzmusic"):
        assert cli.main([str(config)]) == 0
    assert at_start == [[2]]
    assert any("2 instead of 24" in r.getMessage() for r in caplog.records)


def test_an_extraction_from_the_command_line_caps_the_threads_first(threads, monkeypatch):
    at_start = []
    monkeypatch.setattr(extract_finetune, "extract", lambda *a, **k: at_start.append(list(threads)) or [])
    assert extract_finetune.main(["delta.safetensors"]) == 0
    assert at_start == [[2]]


# ---- scan_dataset (finding 8)

def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def _old_scan(root: Path) -> list[Path]:
    return [p for p in sorted(root.rglob("*"))
            if not any(part.startswith(".") for part in p.relative_to(root).parts)
            and p.is_file() and p.suffix.lower() in cli.AUDIO_EXTS]


def _dataset(root: Path) -> Path:
    for name in ("a/q.wav", "a b/q.wav", "a.wav", "B.WAV", "b/c/d.Mp3", "b/notes.txt", "x.mp3/in.flac", "two.v1.ogg",
                 ".hidden.wav", ".rulz_cache/x.wav", ".rulz_cache/deep/y.wav", "b/.rulz_stems/vocals.wav",
                 "b/c/.more/deep/z.wav", "a/.wav"):
        _touch(root / name)
    return root


def test_scan_dataset_finds_what_it_always_found(tmp_path):
    root = _dataset(tmp_path / ".set")  # a hidden dataset folder itself is fine
    found = cli.scan_dataset(root)
    assert found == _old_scan(root) and len(found) == 7
    outside = tmp_path / "outside"
    _touch(outside / "linked.wav")
    try:
        (root / "folder link").symlink_to(outside, target_is_directory=True)
        (root / "file link.wav").symlink_to(outside / "linked.wav")
        (root / "gone.wav").symlink_to(outside / "missing.wav")
    except OSError:
        pytest.skip("no symbolic links here")
    found = cli.scan_dataset(root)
    assert found == _old_scan(root) and root / "file link.wav" in found and len(found) == 8


def test_scan_dataset_never_lists_a_hidden_folder(tmp_path, monkeypatch):
    root = _dataset(tmp_path / "set")
    listed = []
    original = os.scandir
    monkeypatch.setattr(os, "scandir", lambda path=".": listed.append(Path(path)) or original(path))
    cli.scan_dataset(root)
    assert sorted(p.relative_to(root).as_posix() for p in listed) == [".", "a", "a b", "b", "b/c", "x.mp3"]


# ---- HeartCodec imports without torch.jit.script (findings 7 and 18)

def test_the_real_heartcodec_decoder_can_be_built(monkeypatch):
    monkeypatch.delattr(torch.jit, "script", raising=False)  # as torch 2.16, whatever torch runs the tests
    import sys

    prefix = "rulzmusic.families.heartmula.vendor.heartcodec"
    for name in [n for n in sys.modules if n.startswith(prefix)]:
        monkeypatch.delitem(sys.modules, name)
    from rulzmusic.families.heartmula.vendor.heartcodec.configuration_heartcodec import HeartCodecConfig
    from rulzmusic.families.heartmula.vendor.heartcodec.models.decoder import HeartCodecDecoder

    with torch.device("meta"):
        decoder = HeartCodecDecoder(HeartCodecConfig())
    assert sum(p.numel() for p in decoder.parameters()) > 0


# ---- YuE2 is not initialised before its weights load (finding 20)

@pytest.fixture
def yue2_checkpoint(monkeypatch):
    """(YuE2Model, a source model, its Comfy-Org style bf16 state dict) at the tiny size."""
    from rulzmusic.families.yue2.vendor import model as ym

    monkeypatch.setattr(ym, "YuE2Config", test_yue2.TinyConfig)
    torch.manual_seed(1)
    source = ym.YuE2Model().to(torch.bfloat16)
    sd = {f"model.diffusion_model.{k}": v.clone() for k, v in source.nar.state_dict().items()}
    sd.update({f"text_encoders.{k}": v.clone() for k, v in source.ar.state_dict().items()})
    sd["text_encoders.yue2_tokenizer_json"] = torch.zeros(3, dtype=torch.uint8)
    return ym.YuE2Model, source, sd


def test_yue2_loads_without_a_random_init_or_a_copy(yue2_checkpoint):
    cls, source, sd = yue2_checkpoint
    rng = torch.get_rng_state()
    model = cls.load_from_state_dict(sd)
    assert torch.equal(torch.get_rng_state(), rng)
    want, got = source.state_dict(), model.state_dict()
    assert want.keys() == got.keys()
    for k, v in want.items():
        assert got[k].dtype == v.dtype == torch.bfloat16 and torch.equal(got[k], v), k
    assert not any(t.is_meta for t in (*model.parameters(), *model.buffers()))
    # the checkpoint's own tensors: no second copy of 3.6 billion elements in memory
    assert model.nar.vae2llm.weight.data_ptr() == sd["model.diffusion_model.vae2llm.weight"].data_ptr()
    # and the model computes the same
    prompt = torch.arange(5)
    with torch.no_grad():
        for expert in (source, model):
            expert.eval()
        assert torch.equal(source.ar.embed(prompt), model.ar.embed(prompt))
        cache = [(torch.zeros(1, 2, 3, 8, dtype=torch.bfloat16),) * 2] * 2
        x = torch.randn(1, 6, 64)
        a, b = (m.nar(x, torch.tensor([0.4]), cache, 3) for m in (source, model))
    assert torch.equal(a, b)


def test_yue2_float32_load_and_a_missing_key(yue2_checkpoint):
    cls, source, sd = yue2_checkpoint
    model = cls.load_from_state_dict(sd, dtype=torch.float32)
    assert all(torch.equal(v, source.state_dict()[k].float()) for k, v in model.state_dict().items())
    del sd["model.diffusion_model.vae2llm.weight"]
    with pytest.raises(ValueError, match="NAR missing keys.*vae2llm"):
        cls.load_from_state_dict(sd)


# ---- Stable Audio 3's magnitude blend (finding 27)

@pytest.mark.parametrize("kind", ["dora-rows", "dora-cols", "bora", "dora-rows-xs", "dora-cols-xs", "bora-xs"])
def test_sa3_dora_skips_the_base_norm_at_strength_1(kind, monkeypatch):
    from rulzmusic.families.stableaudio3.vendor.models.lora.model import LoRAParametrization

    g = torch.Generator().manual_seed(0)
    weight = torch.randn(6, 5, generator=g)
    extra = {}
    if kind.endswith("-xs"):
        u, _, v = torch.linalg.svd(weight, full_matrices=False)
        extra["svd_bases"] = {"U": u[:, :2], "V": v[:2].T}
    torch.manual_seed(0)
    p = LoRAParametrization(5, 6, rank=2, adapter_type=kind, W0=weight, **extra)
    with torch.no_grad():
        for q in p.parameters():
            q.add_(0.1 * torch.randn(q.shape, generator=g))

    def expected(s: float) -> torch.Tensor:
        """The forward written out, with every base norm computed."""
        def blend(mag, dim):
            base = weight.norm(dim=dim, keepdim=True)
            return mag if s == 1.0 else base + p.lora_strength * (mag - base)

        if s == 0:
            return weight
        v = weight + p.scaling * p.lora_strength * p._delta()
        if kind.startswith("bora"):
            rows = blend(p.magnitude_r.unsqueeze(1), 1) * (v / (v.norm(dim=1, keepdim=True) + 1e-12))
            return rows / (rows.norm(dim=0, keepdim=True) + 1e-12) * blend(p.magnitude_c.unsqueeze(0), 0)
        d = p._norm_dim
        return v / (v.norm(dim=d, keepdim=True) + 1e-12) * blend(p.magnitude.unsqueeze(d), d)

    def with_grads(out):
        params = list(p.parameters())
        grads = torch.autograd.grad(out.square().sum(), params, allow_unused=True) if out.requires_grad else []
        return [out, *(x for x in grads if x is not None)]

    for s in (0.0, 0.5, 1.0):
        p.lora_strength.fill_(s)
        ours, want = with_grads(p(weight)), with_grads(expected(s))
        assert len(ours) == len(want) and all(torch.equal(a, b) for a, b in zip(ours, want)), s

    calls = []
    original = torch.Tensor.norm
    monkeypatch.setattr(torch.Tensor, "norm", lambda self, *a, **k: calls.append(1) or original(self, *a, **k))
    p(weight)
    assert len(calls) == (2 if kind.startswith("bora") else 1)  # the adapted direction only


# ---- one rule for the file names (finding 33)

NAMES = [None, "", "a/b: c", "a/b: c", "Song", "song", "SONG", "song_2", "..intro", "../x", "é", 7]
STEMS = ["prompt", "prompt_2", "a_b_c", "a_b_c_2", "Song", "song_2", "SONG_3", "song_2_2", "intro", "x", "prompt_3",
         "7"]


def _ace():
    return fake_stage("base")[0], {"dit": FakeGenModel()}


def _loaded(stage):
    return stage, stage.load_trainable(None)


STAGES = {"acestep15": _ace, "stableaudio3": lambda: _loaded(test_stableaudio3.make_stage()[0]),
          "heartmula": lambda: _loaded(test_heartmula.tiny_stage()), "yue2": lambda: _loaded(test_yue2.tiny_stage())}


def test_remote_names_do_not_differ_only_in_case():
    assert remoterender.stage_names(NAMES) == STEMS


@pytest.mark.parametrize("family", STAGES)
def test_remote_render_expects_the_names_the_stage_writes(family, tmp_path):
    stage, nets = STAGES[family]()
    prompts = [{"name": n, "caption": "x", "lyrics": ""} for n in NAMES]
    with eval_mode(nets):
        out = stage.render_all(nets, prompts, 0.1, 1, 1, 1.0, tmp_path, 3)
    assert [r["name"] for r in out] == STEMS == remoterender.stage_names(NAMES)
    assert [Path(r["path"]).name for r in out] == [f"{n}.wav" for n in STEMS]
    assert sorted(p.name for p in (tmp_path / "step-000003").iterdir()) == sorted(f"{n}.wav" for n in STEMS)


# ---- weights that a checkpoint overwrites are not drawn first

def test_heartcodec_loads_the_checkpoint_and_draws_nothing(tmp_path):
    from safetensors.torch import save_file

    from rulzmusic.families.heartmula import stage as heart
    from rulzmusic.families.heartmula.vendor.heartcodec.configuration_heartcodec import HeartCodecConfig
    from rulzmusic.families.heartmula.vendor.heartcodec.models.decoder import HeartCodecDecoder

    small = {"num_layers": 1, "num_layers_2": 1, "num_attention_heads": 2, "codebook_size": 64}
    source = HeartCodecDecoder(HeartCodecConfig(**small)).float()
    (tmp_path / "config.json").write_text(json.dumps(small), encoding="utf-8")
    save_file({k: v.contiguous().clone() for k, v in source.state_dict().items()}, str(tmp_path / "model.safetensors"))
    codec = heart.HeartMuLaCodec(heart.HeartMuLaFiles(tmp_path, tmp_path, tmp_path, tmp_path), torch.device("cpu"))
    rng = torch.get_rng_state()
    built = codec.decoder()
    assert torch.equal(torch.get_rng_state(), rng)
    want = {**dict(source.named_parameters()), **dict(source.named_buffers())}
    have = {**dict(built.named_parameters()), **dict(built.named_buffers())}
    assert set(want) == set(have)
    for name, value in want.items():
        assert torch.equal(value, have[name].to(value.dtype)), name


def test_stable_audio_3_is_built_without_random_weights(tmp_path, monkeypatch):
    st = test_stableaudio3.st
    model, cfg = test_stableaudio3.tiny_model()
    folder = tmp_path / "repo"
    licence = tmp_path / "LICENSE.md"
    licence.write_text("licence\n", encoding="utf-8")
    test_stableaudio3.write_model_dir(folder, model, cfg, licence)
    filled = []
    real = torch.nn.init.kaiming_uniform_
    monkeypatch.setattr(torch.nn.init, "kaiming_uniform_", lambda t, *a, **k: (filled.append(1), real(t, *a, **k))[1])
    rng = torch.get_rng_state()
    loaded = st.load_model(cfg, folder / "model.safetensors", torch.float32)
    assert not filled and torch.equal(torch.get_rng_state(), rng)
    want = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    have = {**dict(loaded.named_parameters()), **dict(loaded.named_buffers())}
    assert set(want) == set(have) and all(torch.equal(want[k], have[k]) for k in want)


# ---- the Stable Audio 3 DiT does not walk its modules for adapters that are on already

def test_a_default_forward_does_not_switch_adapters(monkeypatch):
    from rulzmusic.families.stableaudio3.vendor.models import dit

    calls = []
    for name in ("has_lora", "enable_lora", "filter_lora_layers", "disable_lora"):
        real = getattr(dit, name)
        monkeypatch.setattr(dit, name, lambda *a, _real=real, _name=name, **k: (calls.append(_name), _real(*a, **k))[1])
    stage, _, _ = test_stableaudio3.make_stage()
    nets = stage.load_trainable({})
    from rulzmusic.core.config import LoopConfig
    from rulzmusic.core.loop import train
    items = [test_stableaudio3.cached_item()]
    train(stage, items, LoopConfig(steps=1, lr=1e-3), nets=nets)
    assert calls == []
    real_forward = dit.DiffusionTransformer.forward  # a filter still reaches the layers
    monkeypatch.setattr(dit.DiffusionTransformer, "forward",
                        lambda self, *a, **k: real_forward(self, *a, **{**k, "lora_layer_filter": "to_q"}))
    train(stage, items, LoopConfig(steps=1, lr=1e-3), nets=nets)
    assert "enable_lora" in calls and "filter_lora_layers" in calls
