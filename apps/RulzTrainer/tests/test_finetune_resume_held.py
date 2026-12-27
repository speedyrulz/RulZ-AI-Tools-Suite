"""finetune_resume with a file that holds layers this run does not train (fewer lora_targets or lora_blocks than the
run that saved it): their changes stay in the model, frozen, and go into every later save and extraction (CPU)."""
import dataclasses
import logging
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from rulztrainer import finetune as FT
from rulztrainer import lora as L
from rulztrainer import quant as Q
from rulztrainer.config import TrainConfig
from rulztrainer.trainer import Trainer
from test_run_safety import _go, _job, _status, rig  # noqa: F401  (rig: the fixture)


class Block(nn.Module):
    def __init__(self, d, big):
        super().__init__()
        self.q = nn.Linear(d, d, bias=False)
        self.ff = nn.Linear(d, big, bias=True)

    def forward(self, x):
        return x + self.ff(self.q(x))[..., : x.shape[-1]]


class Tiny(nn.Module):
    def __init__(self, d=32, big=64, n=2):
        super().__init__()
        torch.manual_seed(0)
        self.layers = nn.ModuleList(Block(d, big) for _ in range(n))

    def forward(self, x):
        for b in self.layers:
            x = b(x)
        return x


Q_NAMES = ["layers.0.q", "layers.1.q"]
FF_NAMES = ["layers.0.ff", "layers.1.ff"]
FORMATS = ["none", "int8", "int8_convrot", "nvfp4"]


def _model(fmt="int8"):
    m = Tiny().to(torch.bfloat16).requires_grad_(False)  # as a loaded model: bf16, frozen
    if fmt != "none":
        Q.quantize_module_linears(m.layers, fmt, min_dim=32)
        assert all(isinstance(FT._inner(m, n), Q.QuantLinear) for n in Q_NAMES + FF_NAMES)
    for mod in m.modules():
        if isinstance(mod, Q.QuantLinear):
            mod.int8_matmul = False  # the CPU path: dequantize per forward
    return m


def _train(ft, seed, steps=1):
    """Move every weight of every window a little, as an optimizer would."""
    g = torch.Generator().manual_seed(seed)
    ft.plan(10**9, 10)
    for i in range(len(ft.windows)):
        params = ft.activate(i)
        with torch.no_grad():
            for p in params:
                p.add_(0.01 * torch.randn(p.shape, generator=g))
        ft.deactivate()


def _first_run(tmp_path, fmt="int8", names=None):
    """A fine-tune of every layer: (its model, its delta file)."""
    model = _model(fmt)
    ft = FT.FineTuner(model, names or Q_NAMES + FF_NAMES, "cpu")
    _train(ft, 1)
    path = tmp_path / "job_finetune.safetensors"
    ft.save_delta(path, {"lora_format": "comfy"})
    return model, path


def _same(a, b):
    return a.keys() == b.keys() and all(a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("fmt", FORMATS)
def test_the_layers_this_run_does_not_train_keep_their_changes(tmp_path, fmt):
    first, path = _first_run(tmp_path, fmt)
    model = _model(fmt)
    ft = FT.FineTuner(model, Q_NAMES, "cpu")
    assert ft.load_delta(path) == 2  # this run's own layers
    x = torch.randn(3, 32, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        assert torch.equal(model(x), first(x))  # the model the first run ended with, not half of it
    saved, again = load_file(str(path)), tmp_path / "again.safetensors"
    ft.save_delta(again)
    assert _same(load_file(str(again)), saved)  # nothing trained yet: the same state


@pytest.mark.parametrize("fmt", FORMATS)
def test_they_are_frozen_and_go_into_every_save(tmp_path, fmt):
    _, path = _first_run(tmp_path, fmt)
    saved = load_file(str(path))
    model = _model(fmt)
    ft = FT.FineTuner(model, Q_NAMES, "cpu")
    ft.anchored = True
    ft.load_delta(path)
    ft.plan(10**9, 10)
    assert sorted(n for w in ft.windows for n in w) == Q_NAMES and ft.n_params == 2 * 32 * 32  # trained: q alone
    before = {n: [t.clone() for t in FT._inner(model, n).state_dict().values()] for n in FF_NAMES}
    params = ft.activate(0)
    assert len(params) == 2 and {id(p) for p in model.parameters() if p.requires_grad} == {id(p) for p in params}
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.0)
    model(torch.randn(3, 32, dtype=torch.bfloat16)).float().pow(2).mean().backward()
    opt.step()
    ft.pull_to_base(0.1)
    # while a window trains (a best-likeness save) and after it
    for path2 in (tmp_path / "live.safetensors", tmp_path / "done.safetensors"):
        ft.save_delta(path2)
        out = load_file(str(path2))
        assert sorted(out) == sorted(saved)
        assert all(torch.equal(out[n + ".delta"], saved[n + ".delta"]) for n in FF_NAMES)  # as the file had them
        assert not any(torch.equal(out[n + ".delta"], saved[n + ".delta"]) for n in Q_NAMES)
        stubs = ft.extract(32)
        assert sorted(stubs) == sorted(Q_NAMES + FF_NAMES)
        for n in FF_NAMES:  # the whole rank: the extraction holds the first run's change
            parts = stubs[n].adapter_params()
            assert torch.allclose(parts["lora_up"] @ parts["lora_down"], saved[n + ".delta"].float(), atol=1e-4)
        ft.deactivate()
    for n in FF_NAMES:
        assert all(torch.equal(a, b) for a, b in zip(before[n], FT._inner(model, n).state_dict().values()))
    # a third run that trains every layer again takes them all from there
    third = FT.FineTuner(_model(fmt), Q_NAMES + FF_NAMES, "cpu")
    assert third.load_delta(tmp_path / "done.safetensors") == 4
    assert all(third.slots[n].delta is not None for n in FF_NAMES) and not third.held


def test_a_file_of_other_layers_alone_is_continued_from_too(tmp_path):
    _, path = _first_run(tmp_path, names=FF_NAMES)
    ft = FT.FineTuner(_model(), Q_NAMES, "cpu")
    assert ft.load_delta(path) == 0 and sorted(ft.held) == FF_NAMES
    _train(ft, 2)
    ft.save_delta(tmp_path / "both.safetensors")
    assert sorted(load_file(str(tmp_path / "both.safetensors"))) == sorted(f"{n}.delta" for n in Q_NAMES + FF_NAMES)


def test_the_same_layers_load_and_save_as_before(tmp_path):
    _, path = _first_run(tmp_path)
    ft = FT.FineTuner(_model(), Q_NAMES + FF_NAMES, "cpu")
    assert ft.load_delta(path) == 4 and not ft.held and not ft.unmatched
    ft.save_delta(tmp_path / "again.safetensors")
    assert _same(load_file(str(tmp_path / "again.safetensors")), load_file(str(path)))


def test_a_training_adapter_on_such_a_layer_stays_on_it(tmp_path):
    """Some families keep their training adapter in a fine-tune: its wrapper sits on the layer when the file loads."""
    _, path = _first_run(tmp_path)
    model = _model()
    state = {}
    for n in Q_NAMES + FF_NAMES:
        lin = FT._inner(model, n)
        state[f"diffusion_model.{n}.lora_down.weight"] = torch.full((2, lin.in_features), 0.01)
        state[f"diffusion_model.{n}.lora_up.weight"] = torch.full((lin.out_features, 2), 0.01)
    save_file(state, str(tmp_path / "adapter.safetensors"))
    ft = FT.FineTuner(model, Q_NAMES, "cpu")
    assert L.attach_training_adapter(model, str(tmp_path / "adapter.safetensors"), 1.0) == 4
    ft.load_delta(path)
    saved = load_file(str(path))
    for n in FF_NAMES:
        wrapper = model.get_submodule(n)
        assert isinstance(wrapper, L.LoRALinear) and isinstance(wrapper.base, Q.QuantLinear)
        got = wrapper.base.qw.dequantize(torch.float32) - FT._inner(_model(), n).qw.dequantize(torch.float32)
        assert torch.allclose(got, saved[n + ".delta"].float(), atol=5e-3)  # (int8's own step)


def test_saving_over_the_file_it_continued_from(tmp_path):
    """The same job name again: the save replaces the file the changes were read from. A tensor still mapped from it
    would keep it open, and Windows does not replace an open file."""
    _, path = _first_run(tmp_path)
    saved = load_file(str(path))
    saved = {k: v.clone() for k, v in saved.items()}
    ft = FT.FineTuner(_model(), Q_NAMES, "cpu")
    ft.load_delta(path)
    ft.save_delta(path)
    assert _same(load_file(str(path)), saved)
    maps = "/proc/self/maps"
    ft2 = FT.FineTuner(_model(), Q_NAMES, "cpu")
    ft2.load_delta(path)
    try:
        with open(maps, encoding="utf-8") as f:
            assert path.name not in f.read()
    except FileNotFoundError:  # (Windows: the save above is the check)
        pass


def _setup_trainer(tmp_path, resume, names):
    tr = Trainer.__new__(Trainer)
    tr.cfg = TrainConfig(job_name="ft", output_dir=str(tmp_path), finetune=True, optimizer="adamw", learning_rate=1e-5,
                         batch_size=1, gradient_accumulation=1, finetune_window_gb=1.0, finetune_resume=str(resume))
    tr.job_dir, tr.devices = tmp_path, ["cpu"]
    tr.status = SimpleNamespace(update=lambda **k: None, write=lambda: None, data={"saved": []})
    tr.ft = FT.FineTuner(_model(), names, "cpu")
    return tr


def test_the_log_names_what_stays_and_what_the_model_does_not_have(tmp_path, caplog):
    _, path = _first_run(tmp_path)
    state = dict(load_file(str(path)))
    state["layers.7.q.delta"] = torch.ones(32, 32, dtype=torch.bfloat16)  # no such block
    state["layers.1.q.delta"] = torch.ones(16, 32, dtype=torch.bfloat16)  # another width
    state["layers.delta"] = torch.ones(32, 32, dtype=torch.bfloat16)  # a module, not a layer
    odd = tmp_path / "odd.safetensors"
    save_file(state, str(odd))
    tr = _setup_trainer(tmp_path, odd, Q_NAMES)
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        tr._finetune_setup(tr.cfg, [SimpleNamespace(repeats=1)])
    text = caplog.text
    assert "1 layers' deltas" in text
    kept = next(r.getMessage() for r in caplog.records if "does not train" in r.getMessage())
    assert "2 " in kept and "layers.*.ff" in kept
    lost = next(r for r in caplog.records if "left out" in r.getMessage())
    assert lost.levelno == logging.WARNING
    assert "3 deltas" in lost.getMessage() and "layers.*.q blocks 1-7 (2); layers)" in lost.getMessage()
    assert "0.00B weights in 2 layers" in text  # the plan counts the trained ones


def test_the_log_is_the_old_one_when_every_layer_is_trained(tmp_path, caplog):
    _, path = _first_run(tmp_path)
    tr = _setup_trainer(tmp_path, path, Q_NAMES + FF_NAMES)
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        tr._finetune_setup(tr.cfg, [SimpleNamespace(repeats=1)])
    assert "4 layers' deltas" in caplog.text
    assert "does not train" not in caplog.text and "left out" not in caplog.text


# ---------------------------------------------------------------- the real training loop


def _finetune(cfg, **kw):
    return dataclasses.replace(cfg, job_name="job", finetune=True, optimizer="adafactor", learning_rate=1e-3,
                               finetune_window_gb=100000 / 2**30, finetune_extract_ranks=[2], finetune_save_delta=True,
                               finetune_anchor=0.01, lora_ema=0.0, **kw)


def test_a_run_continued_with_fewer_targets_keeps_the_first_runs_layers(rig):  # noqa: F811
    cfg, _, _ = rig
    _go(_finetune(cfg, lora_targets=["q", "k"]))
    path = _job(cfg) / "job_finetune.safetensors"
    one = {k: v.clone() for k, v in load_file(str(path)).items()}
    assert {k.split(".")[-2] for k in one} == {"q", "k"}
    second = _go(_finetune(cfg, lora_targets=["q"], finetune_resume=str(path)))  # the same job folder and name
    assert _status(cfg)["stage"] == "finished"
    two = load_file(str(path))
    assert sorted(two) == sorted(one)
    kept = [k for k in one if k[: -len(".delta")] not in second.ft.slots]
    assert kept and all(torch.equal(two[k], one[k]) for k in kept)
    assert any(not torch.equal(two[k], one[k]) for k in one if k not in kept)
    lora = L.file_module_names(_job(cfg) / "job.safetensors")
    assert lora == {k[: -len(".delta")].replace(".", "_") for k in one}


# ---------------------------------------------------------------- the record of what a file holds


def test_the_files_name_the_layers_they_hold_and_a_lora_run_keeps_them(rig):  # noqa: F811
    """The LoRA extracted from a fine-tune continued on block 1 holds both blocks. Its record named block 1 alone, so a
    LoRA run that continued from it with lora_blocks empty trained block 1 and lost the rest."""
    cfg, _, _ = rig
    _go(_finetune(cfg, lora_targets=["q", "k"], lora_blocks=""))
    path = _job(cfg) / "job_finetune.safetensors"
    first = L.read_metadata(path)
    assert (first["ss_blocks"], L.recorded_config(path)["lora_blocks"]) == ("all", "")  # nothing kept: as before
    assert L.recorded_config(path)["lora_targets"] == ["q", "k"]
    _go(_finetune(cfg, lora_targets=["q"], lora_blocks="1", finetune_resume=str(path)))
    extracted = _job(cfg) / "job.safetensors"
    for file in (path, extracted):  # (extract_finetune copies the delta file's record into the LoRAs it makes)
        record = L.recorded_config(file)
        assert (record["lora_targets"], record["lora_blocks"]) == (["q", "k"], "all")
        assert L.read_metadata(file)["ss_blocks"] == "all"
        assert "layers kept" in L.read_metadata(file)["rulztrainer_finetune"]
    kept = _job(cfg).parent / "continued.safetensors"
    kept.write_bytes(extracted.read_bytes())
    _go(dataclasses.replace(cfg, job_name="job", lora_targets=["q", "k"], lora_blocks="", lora_rank=2, lora_alpha=2.0,
                            resume_from=str(kept)))
    assert L.file_module_names(_job(cfg) / "job.safetensors") == L.file_module_names(kept)


FAMILIES = [  # (family, the run the file is from, the run that continues it), as (targets, blocks, text)
    ("moss_image", (["q", "k", "v", "o", "ffn_gate"], "", True), (["q"], "3-4", False)),
    ("minimax_h3", (["q", "ff"], "20-49", False), (["o"], "10-12", False)),
    ("flux2_klein", (["q", "ff", "modulation"], "0-9", False), (["o"], "7-12", False)),
    ("flux3_klein", (["q", "ff", "mode_blocks"], "", False), (["q"], "0", False)),
    ("sdxl", (["q", "k"], "", False), (["q"], "2", False)),
    ("krea2", (["text_in"], "", False), (["ff"], "1-3", False)),
]


@pytest.mark.parametrize("family,first,second", FAMILIES, ids=[f[0] for f in FAMILIES])
def test_the_layout_names_every_layer_of_both_runs(family, first, second):
    """layout_of on each kind of family lookup: fused layers, layers outside the blocks, groups that act only together,
    blocks counted over two lists, SDXL's three parts."""
    from rulztrainer import latechecks
    from rulztrainer.archs import arch_by_name

    arch, model = arch_by_name(family), latechecks._model(family)  # (on the meta device: no weights)
    n = len(model.layers)

    def names(layout):
        targets, blocks, text = layout
        return arch.lora_module_names(model, targets, L.parse_blocks(blocks, n), text)

    held = set(names(first)) | set(names(second))
    assert held > set(names(second))
    out = FT.layout_of(arch, model, held, second[0], second[2], n)
    got = set(names((out["lora_targets"], out["lora_blocks"], out["train_text_embedder"])))
    assert held <= got
    kinds = {FT.component_key(x)[0] for x in held}
    assert {FT.component_key(x)[0] for x in got} == kinds  # no layer type neither run trained
    assert out["lora_targets"][: len(second[0])] == second[0]
    same = FT.layout_of(arch, model, names(second), second[0], second[2], n)
    assert set(names((same["lora_targets"], same["lora_blocks"], same["train_text_embedder"]))) == set(names(second))
