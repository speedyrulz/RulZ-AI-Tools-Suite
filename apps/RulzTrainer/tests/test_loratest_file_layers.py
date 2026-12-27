"""LoRA tests of a file with more layers than its run's lora_targets / lora_blocks name: a fine-tune continued with fewer
of them keeps the first run's layers in every save (finetune_resume). The pictures must show the whole file on one GPU
(LocalRunner) and on several (renderpool's workers: probeworker.Renderer.render). A real Renderer on the CPU with a tiny
model; no weights, no GPU."""
import io
import logging
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from rulztrainer import finetune as FT
from rulztrainer import lora as L
from rulztrainer import loratest as T
from rulztrainer import soup as S
from test_loratest import FakeRunner, FakeScorer, hooks, make_spec, make_test, status_of
from test_loratest_companions import TABLE

D = 24


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Module()
        self.attn.q, self.attn.k = nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False)
        self.ff = nn.Linear(D, D)

    def forward(self, x):
        return x + self.ff(self.attn.q(x) + self.attn.k(x))


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.txt_in = nn.Linear(D, D)
        self.layers = nn.ModuleList(Block() for _ in range(3))
        self.requires_grad_(False)

    def forward(self, x):
        x = self.txt_in(x)
        for b in self.layers:
            x = b(x)
        return x


ALL = ["txt_in"] + [f"layers.{i}.{n}" for i in range(3) for n in ("attn.q", "attn.k", "ff")]
RUN = {"finetune": True, "network_type": "lora", "lora_rank": 4, "lora_alpha": 4.0, "lora_targets": ["q"],
       "lora_blocks": "1-2", "sample_model_path": "other.safetensors"}  # what the continued run trains
RUN_NAMES = ["layers.1.attn.q", "layers.2.attn.q"]
X = torch.randn(5, D, generator=torch.Generator().manual_seed(9))


def _names(model, targets, blocks, text=False):
    """A family's lookup: text_in is no block, the other groups follow lora_blocks."""
    where = {"q": "attn.q", "k": "attn.k", "ff": "ff"}
    out = ["txt_in"] if "text_in" in targets else []
    return out + [f"layers.{i}.{where[t]}" for i in range(3) if blocks is None or i in blocks
                  for t in targets if t in where]


@pytest.fixture
def make_renderer(monkeypatch):
    """make(**cfg) -> a real probeworker.Renderer over Tiny; .pictures holds what the model gave in each render."""
    from rulztrainer import archs, attention, int8_attention, lora_merge, multigpu, trainer
    from rulztrainer import probeworker as PW

    arch = SimpleNamespace(label="Tiny", name="tiny", check_lora_file=lambda *a, **k: None, get_vae=lambda *a: None,
                           lora_module_names=_names, pad_embeds=lambda rows: (None, None))
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(archs, "detect_arch", lambda cfg, mdir=None: arch)
    monkeypatch.setattr(archs, "get_arch", lambda cfg: arch)
    monkeypatch.setattr(attention, "set_backend", lambda *a: None)
    monkeypatch.setattr(int8_attention, "configure", lambda *a: None)
    monkeypatch.setattr(lora_merge, "load_sample", lambda *a: Tiny())
    monkeypatch.setattr(lora_merge, "require_merged", lambda *a: None)
    monkeypatch.setattr(multigpu, "gpu_memory_summary", lambda devices: "")
    monkeypatch.setattr(trainer, "load_text_embeds", lambda *a: None)

    def make(**over):
        r = PW.Renderer(T.trainer_cfg_dict({**RUN, "turbo_lora": "", **over}), None, "cpu")
        r.pictures = []
        r.tr.negative_prompt = lambda kind: ""

        def round_(slots, jobs, *a):
            r.pictures.append(slots[0].model(X))
            return [str(j) for j in jobs]

        r.tr._render_round = round_
        return r

    return make


def _runner(renderer):
    r = T.LocalRunner.__new__(T.LocalRunner)
    r.renderer, r.gpus, r.payload = renderer, ["x"], b""
    return r


def _train(ft, seed):
    g = torch.Generator().manual_seed(seed)
    ft.plan(10**9, 10)
    for i in range(len(ft.windows)):
        with torch.no_grad():
            for p in ft.activate(i):
                p.add_(0.05 * torch.randn(p.shape, generator=g))
        ft.deactivate()


@pytest.fixture
def continued(tmp_path):
    """A fine-tune of every layer, continued on RUN's two layers: (the LoRA extracted from it, the model's output)."""
    first = FT.FineTuner(Tiny(), ALL, "cpu")
    _train(first, 1)
    first.save_delta(tmp_path / "first.safetensors")
    ft = FT.FineTuner(Tiny(), RUN_NAMES, "cpu")
    ft.load_delta(tmp_path / "first.safetensors")
    _train(ft, 2)
    path = tmp_path / "job.safetensors"
    L.save_lora(ft.extract(D), path, metadata={}, dtype="fp32", fmt="comfy")
    assert len(L.file_module_names(path)) == len(ALL)
    return path, ft.model(X)


def _plain(path, names, seed=3, prefix="diffusion_model.", rank=4):
    """A LoRA of these layers; returns the output of the model with it."""
    g, model, tensors = torch.Generator().manual_seed(seed), Tiny(), {}
    for n in names:
        down, up = 0.1 * torch.randn(rank, D, generator=g), 0.1 * torch.randn(D, rank, generator=g)
        key = prefix + (n.replace(".", "_") if prefix == "lora_unet_" else n)
        tensors[f"{key}.lora_down.weight"], tensors[f"{key}.lora_up.weight"] = down, up
        tensors[f"{key}.alpha"] = torch.tensor(float(rank))
        model.get_submodule(n).weight += up @ down
    save_file(tensors, str(path))
    return model(X)


def test_one_gpu_renders_every_layer_of_a_continued_fine_tune(make_renderer, continued, caplog):
    path, want = continued
    r = _runner(make_renderer())
    assert sorted(r.renderer.injected) == RUN_NAMES
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        assert not r.use(path, RUN)
    r.render(["a"], 1.0)
    assert torch.allclose(r.renderer.pictures[-1], want, atol=1e-3)
    assert any("8 layers" in rec.getMessage() for rec in caplog.records)  # the log says which file brought them
    r.render(["a"], 0.0)  # the strength reaches the added layers too
    assert torch.allclose(r.renderer.pictures[-1], Tiny()(X), atol=1e-5)


def test_the_next_file_shows_nothing_of_the_added_layers(make_renderer, continued, tmp_path):
    path, want = continued
    r = _runner(make_renderer())
    small = _plain(tmp_path / "small.safetensors", RUN_NAMES)
    kohya = _plain(tmp_path / "kohya.safetensors", RUN_NAMES, seed=4, prefix="lora_unet_")
    for file, out in ((path, want), (tmp_path / "small.safetensors", small), (path, want),
                      (tmp_path / "kohya.safetensors", kohya), (path, want)):
        r.use(file, RUN)
        r.render(["a"], 1.0)
        assert torch.allclose(r.renderer.pictures[-1], out, atol=1e-3), file.name


@pytest.mark.parametrize("prefix", ["transformer.", "lora_unet_", "diffusion_model.language_model."])
def test_every_file_layout_brings_its_layers(make_renderer, tmp_path, prefix, caplog):
    """PEFT names, kohya's flattened ones and Ostris MGIT's longer ones: the layers are the model's own."""
    path = tmp_path / "f.safetensors"
    want = _plain(path, ALL, prefix=prefix)
    if prefix == "transformer.":
        save_file({k.replace("lora_down", "lora_A").replace("lora_up", "lora_B"): v for k, v in load_file(str(path)).items()
                   if not k.endswith(".alpha")}, str(path))
    r = _runner(make_renderer())
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        assert not r.use(path, RUN)
    r.render(["a"], 1.0)
    assert torch.allclose(r.renderer.pictures[-1], want, atol=1e-3)
    assert not [rec for rec in caplog.records if "match no layer" in rec.getMessage()]


def test_a_layer_a_turbo_lora_already_sits_on(make_renderer, continued, tmp_path):
    """The turbo LoRA's wrapper is on the layer before the file asks for a slot there: both act, and the tested LoRA's
    strength moves its own part alone."""
    path, _ = continued
    turbo = tmp_path / "turbo.safetensors"
    _plain(turbo, ["layers.0.ff", "layers.1.attn.q"], seed=8)
    r = _runner(make_renderer(turbo_lora=str(turbo), turbo_lora_strength=1.0))
    assert not r.use(path, RUN)
    r.render(["a"], 1.0)
    r.render(["a"], 0.0)
    whole = Tiny()
    for file in (path, turbo):
        for name, entry in S.read_ingredient(file).items():
            whole.get_submodule(name).weight += S.delta_of(entry)
    assert torch.allclose(r.renderer.pictures[-2], whole(X), atol=1e-3)
    only = Tiny()
    for name, entry in S.read_ingredient(turbo).items():
        only.get_submodule(name).weight += S.delta_of(entry)
    assert torch.allclose(r.renderer.pictures[-1], only(X), atol=1e-4)


@pytest.mark.parametrize("prefix", ["diffusion_model.", "diffusion_model.language_model."])
def test_the_workers_of_several_gpus_render_every_layer(make_renderer, tmp_path, prefix):
    path = tmp_path / "f.safetensors"
    want = _plain(path, ALL, prefix=prefix)
    worker = make_renderer()
    worker.render(["a"], T.payload_from_file(path, RUN, 1.0))  # what PoolRunner sends
    assert torch.allclose(worker.pictures[-1], want, atol=1e-3)


def test_layers_the_model_does_not_have_are_never_left_out_without_a_word(make_renderer, tmp_path, caplog):
    path = tmp_path / "f.safetensors"
    want = _plain(path, ALL)
    state = load_file(str(path))
    for part in ("lora_down.weight", "lora_up.weight", "alpha"):
        state[f"diffusion_model.layers.7.ff.{part}"] = state[f"diffusion_model.layers.0.ff.{part}"].clone()
    save_file(state, str(path))
    r = _runner(make_renderer())
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        note = r.use(path, RUN)
    assert "1 of 11 layers" in note and "match no layer of this model" in note
    assert any("layers.7.ff" in rec.getMessage() for rec in caplog.records)
    r.render(["a"], 1.0)
    assert torch.allclose(r.renderer.pictures[-1], want, atol=1e-3)
    with pytest.raises(ValueError, match=r"1 of the 11 layers.*layers\.7\.ff"):  # (a worker cannot send a note back)
        make_renderer().render(["a"], T.payload_from_file(path, RUN, 1.0))


def test_a_file_of_the_runs_own_layers_adds_nothing(make_renderer, tmp_path, monkeypatch):
    """A plain LoRA run: no slot is made, the model is not searched, the state is what it was."""
    renderer = make_renderer()
    monkeypatch.setattr(renderer, "add_layers", lambda *a: pytest.fail("searched the model"), raising=False)
    r = _runner(renderer)
    for prefix in ("diffusion_model.", "transformer.", "lora_unet_", "diffusion_model.language_model."):
        want = _plain(tmp_path / "f.safetensors", RUN_NAMES, prefix=prefix)
        assert not r.use(tmp_path / "f.safetensors", {**RUN, "finetune": False})
        r.render(["a"], 1.0)
        assert torch.allclose(renderer.pictures[-1], want, atol=1e-3), prefix
    assert sorted(torch.load(io.BytesIO(r.payload), weights_only=True)) == RUN_NAMES == sorted(renderer.injected)


def test_the_page_shows_what_was_left_out(tmp_path):
    """status.json's notes, which the test's page lists, name the LoRA."""

    class Partial(FakeRunner):
        def use(self, path, cfg):
            super().use(path, cfg)
            return "Partial match: 1 of 11 layers." if path.stem == "elena_best" else None

    d = make_test(tmp_path, make_spec(tmp_path))
    assert T.run(d, tmp_path, hooks(Partial(), FakeScorer(TABLE))) == 0
    assert status_of(d)["notes"] == ["c1: Partial match: 1 of 11 layers."]
