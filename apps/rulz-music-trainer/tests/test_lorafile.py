"""Try it with LoRA files (rulzmusic.lorafile, the stages' load_lora_files, tryit and its page), on tiny stand-in models."""
from __future__ import annotations

import json
import pickle
import struct
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from rulzmusic import lorafile, tryit
from rulzmusic.families.acestep15 import export as ace_export
from rulzmusic.lorafile import LoraFileError, inspect
from test_acestep15_adapters import make_stage as ace_stage
from test_acestep15_adapters import randomize
from test_acestep15_stage import FakeTextEncoder, FakeTokenizer
from test_acestep15_stage import cached_item as ace_item
from test_acestep15_stage import tiny_model as ace_model
from test_stableaudio3 import cached_item as sa3_item
from test_stableaudio3 import make_stage as sa3_stage

warnings.filterwarnings("ignore")


# ---- what the models give ------------------------------------------------------------------------------------------

def output(stage, nets) -> torch.Tensor:
    """The model's prediction for one fixed input, at the strength the stage has now."""
    from rulzmusic.core.window import Window

    sa3 = hasattr(stage, "lora_layers")
    item = (sa3_item if sa3 else ace_item)(12, seed=5)
    batch = stage.collate([stage.make_example(item, Window(0, 12, 12), np.random.default_rng(0), False)])
    x = torch.randn(batch["latents"].shape, generator=torch.Generator().manual_seed(6))
    with torch.no_grad():
        return stage.predict(nets, batch, x, torch.tensor([0.4]))


def at(stage, nets, strength: float) -> torch.Tensor:
    stage.set_strength(strength)
    return output(stage, nets)


def bare(family: str, medium: bool = False) -> torch.Tensor:
    """The untouched base model's output: no adapter and no wrapper was ever put on it."""
    if family == "acestep15":
        stage = ace_stage()
        nets = stage.load_trainable({"finetune": {"enabled": True}})
    else:
        stage = sa3_stage("lora", medium)[0]
        nets = stage.load_trainable({"finetune": {"enabled": True}})
    return output(stage, nets)


def ace_file(folder: Path, name="a", adapter="lora", seed=3, dora=False, variant="base", **settings):
    """(the trained stage, its nets, the file it exports)"""
    stage = ace_stage(adapter, dora, **settings)
    nets = stage.load_trainable(None)
    randomize(stage, seed)
    return stage, nets, ace_export.save_ace_peft(stage.injected, folder / f"{name}.safetensors", variant)


def sa3_file(folder: Path, name="a", adapter="lora", seed=3, medium=False, **settings):
    stage = sa3_stage(adapter, medium, tmp_path=folder, rank=4, alpha=6.0, **settings)[0]
    nets = stage.load_trainable({})
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, p in stage.lora_layers:
            p.lora_B.copy_(torch.randn(p.lora_B.shape, generator=g) * 0.05)
            if adapter == "dora-rows":
                p.magnitude.mul_(1 + 0.2 * torch.rand(p.magnitude.shape, generator=g))
    return stage, nets, stage.export_run(folder, name, {"steps": 5})["lora"]


def distinct(outs: list[torch.Tensor]) -> bool:
    return all((a - b).abs().max() > 1e-3 for i, a in enumerate(outs) for b in outs[i + 1:])


CASES = [("acestep15", "lora"), ("acestep15", "lokr"), ("stableaudio3", "lora"), ("stableaudio3", "dora-rows")]


def make(family, adapter, folder, **kw):
    """(the trained stage, its nets, its file, a fresh stage of the same base model, whether it is the Medium one)"""
    folder.mkdir(parents=True, exist_ok=True)
    if family == "acestep15":
        return (*ace_file(folder, adapter=adapter, **kw), ace_stage(), False)
    medium = adapter == "dora-rows"
    return (*sa3_file(folder, adapter=adapter, medium=medium, **kw), sa3_stage("lora", medium)[0], medium)


@pytest.mark.parametrize("family,adapter", CASES)
def test_a_file_gives_what_its_checkpoint_gives_at_every_strength(tmp_path, family, adapter):
    trained, trained_nets, path, stage, medium = make(family, adapter, tmp_path)
    if family == "stableaudio3":  # its files hold float16: that rounding is the only difference allowed
        with torch.no_grad():
            for _, p in trained.lora_layers:
                for q in p.parameters():
                    q.copy_(q.half().float())
    nets = stage.load_lora_files([inspect(path)])
    base = bare(family, medium)
    outs = []
    for s in (0.5, 1.0, 1.5):
        outs.append(at(stage, nets, s))
        assert torch.allclose(outs[-1], at(trained, trained_nets, s), atol=1e-5)
    assert distinct([base, *outs])
    assert torch.equal(at(stage, nets, 0.0), base)  # strength 0, also after others: the untouched model
    assert torch.equal(at(stage, nets, 1.0), outs[1])


@pytest.mark.parametrize("family,adapter", CASES)
def test_a_second_file_stays_fixed_while_the_first_is_swept(tmp_path, family, adapter):
    _, _, one, stage, medium = make(family, adapter, tmp_path / "1")
    two = make(family, adapter, tmp_path / "2", seed=8)[2]
    nets = stage.load_lora_files([inspect(one), inspect(two)], second=0.7)
    base = bare(family, medium)
    outs = [at(stage, nets, s) for s in (0.5, 1.0, 1e-6)]
    assert distinct([base, *outs])
    alone = make(family, adapter, tmp_path / "3")[3]
    alone_nets = alone.load_lora_files([inspect(two)])
    # with the first file at next to nothing, the second one alone at its own strength is left
    assert torch.allclose(outs[2], at(alone, alone_nets, 0.7), atol=1e-3)
    assert torch.equal(at(stage, nets, 0.0), base)  # the base column has neither


def test_two_ace_files_add_up_on_a_layer(tmp_path):
    one = ace_file(tmp_path, "a")[2]
    two = ace_file(tmp_path, "b", adapter="lokr", seed=9)[2]
    stage = ace_stage()
    stage.load_lora_files([inspect(one), inspect(two)], second=0.5)
    stage.set_strength(0.25)
    name = "layers.0.self_attn.q_proj"
    layer = stage.injected[name]
    a, b = load_file(str(one)), load_file(str(two))
    stem = "lycoris_" + name.replace(".", "_")
    weight = (layer.base.weight + 0.25 * b_a(a, f"base_model.model.{name}")
              + 0.5 * torch.kron(b[f"{stem}.lokr_w1"], b[f"{stem}.lokr_w2"]))
    x = torch.randn(3, layer.in_features, generator=torch.Generator().manual_seed(1))
    assert torch.allclose(layer(x), torch.nn.functional.linear(x, weight, layer.base.bias), atol=1e-5)


def b_a(state: dict, stem: str) -> torch.Tensor:
    return state[f"{stem}.lora_B.weight"] @ state[f"{stem}.lora_A.weight"]


def test_ace_files_work_on_an_int8_base(tmp_path, monkeypatch):
    from rulzmusic.families.acestep15 import quantize

    monkeypatch.setattr(quantize, "QUANT_MIN_DIM", 8)
    path = ace_file(tmp_path)[2]
    stage = ace_stage(base_precision="int8")
    nets = stage.load_lora_files([inspect(path)])
    assert any(type(m.base).__name__ == "QuantLinear" for m in stage.injected.values())
    plain = ace_stage(base_precision="int8")
    base = output(plain, plain.load_trainable({"finetune": {"enabled": True}}))
    assert torch.equal(at(stage, nets, 0.0), base) and distinct([base, at(stage, nets, 0.5), at(stage, nets, 1.0)])


def test_lora_extracted_from_a_fine_tune_loads(tmp_path):
    from rulzmusic.common.finetune import LoraFactors
    from rulzmusic.families.stableaudio3 import finetune as sa3_ft

    g = torch.Generator().manual_seed(2)

    def factors(root, sizes):
        return {4: {(root, n): LoraFactors(root, n, torch.randn(k, i, generator=g), torch.randn(o, k, generator=g) * 0.1,
                                           k, float(k)) for n, (o, i), k in sizes}}

    model = ace_model(seed=7).decoder
    size = {n: tuple(m.weight.shape) for n, m in model.named_modules() if n.endswith("_proj")}
    names = ["layers.0.self_attn.q_proj", "layers.1.cross_attn.o_proj"]
    ace = factors("decoder", [(names[0], size[names[0]], 4), (names[1], size[names[1]], 2)])
    made = ace_export.finetune_export(ace, tmp_path / "ace", "x", variant="base", step=3, final=True, partial=False)
    for path in (made[0], made[1] / "adapter_model.safetensors"):  # the ComfyUI file, and the PEFT folder's
        stage = ace_stage()
        nets = stage.load_lora_files([inspect(path)])
        assert set(stage.injected) == set(names)
        assert distinct([bare("acestep15"), at(stage, nets, 0.5), at(stage, nets, 1.0)])
        stage.set_strength(0.5)
        for (_, n), f in ace[4].items():  # exactly the extracted change, at its own scale
            layer = stage.injected[n]
            x = torch.randn(3, layer.in_features, generator=g)
            weight = layer.base.weight + 0.5 * f.alpha / f.down.shape[0] * f.up @ f.down
            assert torch.allclose(layer(x), torch.nn.functional.linear(x, weight, layer.base.bias), atol=1e-5)

    stage, model, _ = sa3_stage(tmp_path=tmp_path)
    layers = ["model.transformer.layers.0.self_attn.to_qkv", "model.transformer.layers.1.self_attn.to_qkv"]
    sizes = [(n, tuple(model.model.get_submodule(n).weight.shape), k) for n, k in zip(layers, (4, 2))]
    before = {n: model.model.get_submodule(n).weight.detach().clone() for n in layers}
    sa3 = factors("model", sizes)
    made = sa3_ft.export_factors(sa3, tmp_path / "sa3", "y", step=3, final=True, partial=False, meta={},
                                 settings=stage.settings, license_path=tmp_path / "LICENSE.md")
    nets = stage.load_lora_files([inspect(made[0])])
    assert [n for n, _ in stage.lora_layers] == layers
    assert distinct([bare("stableaudio3"), at(stage, nets, 0.5), at(stage, nets, 1.0)])
    stage.set_strength(0.5)
    for (_, n), f in sa3[4].items():
        weight = before[n] + 0.5 * f.alpha / f.down.shape[0] * f.up @ f.down
        assert torch.allclose(model.model.get_submodule(n).weight, weight, atol=1e-3)  # the file holds float16


@pytest.mark.parametrize("family", ["acestep15", "stableaudio3"])
def test_weights_that_are_not_finite_are_refused_before_the_model_loads(tmp_path, monkeypatch, family):
    good = make(family, "lora", tmp_path / "good", seed=8)[2]
    _, _, path, stage, _ = make(family, "lora", tmp_path)
    path = inspect(path).path  # the _sa3 file of Stable Audio 3
    key = next(k for k in load_file(str(path)) if "lora_B" in k)
    monkeypatch.setattr(stage, "_build_model", lambda *a: pytest.fail("the model was loaded"))
    for value in (float("inf"), float("nan")):
        weight = load_file(str(path))[key]
        weight[0, 0] = value
        bad = rewrite(path, tmp_path / "bad.safetensors", **{key: weight})
        for files in ([bad], [good, bad]):
            with pytest.raises(LoraFileError, match="bad.safetensors is damaged: .* not finite"):
                stage.load_lora_files([inspect(p) for p in files])


def test_the_conditioner_part_of_a_stable_audio_file_is_used(tmp_path):
    trained, trained_nets, path = sa3_file(tmp_path, include_conditioner=True)
    assert any(n.startswith("conditioners.") for n, _ in trained.lora_layers)
    stage = sa3_stage()[0]
    nets = stage.load_lora_files([inspect(path)])
    assert {n for n, _ in stage.lora_layers} == {n for n, _ in trained.lora_layers}
    assert torch.allclose(at(stage, nets, 1.0), at(trained, trained_nets, 1.0), atol=2e-3)


# ---- what a file is ------------------------------------------------------------------------------------------------

def rewrite(path: Path, out: Path, meta: dict | None = None, **changes) -> Path:
    """A copy of a file with some metadata changed and some tensors replaced (None: dropped)."""
    with safe_open(str(path), "pt") as f:
        info = {**f.metadata(), **(meta or {})}
    state = {k: v for k, v in {**load_file(str(path)), **changes}.items() if v is not None}
    save_file(state, str(out), metadata={k: v for k, v in info.items() if v is not None})
    return out


def test_inspect_says_what_each_file_is(tmp_path):
    lora = ace_file(tmp_path, variant="xl-sft")[2]
    got = inspect(f' "{lora}" ')  # as Windows' "Copy as path" gives it
    assert (got.path, got.family, got.variant, got.adapter, got.alpha) == (lora, "acestep15", "xl-sft", "lora", None)
    assert got.label() == "ACE-Step 1.5 (xl-sft), LoRA, 16 layers"
    assert inspect(ace_file(tmp_path, "k", adapter="lokr")[2]).adapter == "lokr"
    comfy = sa3_file(tmp_path, "s", adapter="dora-rows", medium=True)[2]
    for path in (comfy, comfy.with_name("s_sa3.safetensors")):  # the ComfyUI copy stands for the whole file beside it
        got = inspect(path)
        assert (got.path.name, got.family, got.variant) == ("s_sa3.safetensors", "stableaudio3", "medium-base")
        assert (got.adapter, got.alpha) == ("dora-rows", 6.0)
    upper = tmp_path / "UPPER.SAFETENSORS"
    upper.write_bytes(lora.read_bytes())
    assert inspect(upper).family == "acestep15" and len(inspect(upper).tensors()) == 16


class Boom:
    def __reduce__(self):
        return (Path.touch, (Path(BOOM),))


BOOM = "never-made"


@pytest.mark.parametrize("name", ["x.ckpt", "x.pt", "x.safetensors", "X.SAFETENSORS", "x.safetensors.pt"])
def test_a_pickle_is_never_read_whatever_its_name(tmp_path, monkeypatch, name):
    monkeypatch.setattr(sys.modules[__name__], "BOOM", str(tmp_path / "ran"))
    path = tmp_path / name
    path.write_bytes(pickle.dumps({"state_dict": Boom()}))
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unpickled"))
    with pytest.raises(LoraFileError, match="safetensors"):
        inspect(path)
    job = write_job(tmp_path / "job", loras=[{"path": str(path)}])
    assert "safetensors" in tryit.render_job(job)["error"] and not (tmp_path / "ran").exists()


def raw(header: bytes, data: bytes = b"", length: int | None = None) -> bytes:
    return struct.pack("<Q", len(header) if length is None else length) + header + data


def test_a_damaged_or_hostile_header_is_refused(tmp_path):
    good = ace_file(tmp_path)[2].read_bytes()
    n = lorafile.MAX_HEADER + 8
    entry = b'{"a": {"dtype": "F32", "shape": %s, "data_offsets": %s}}'
    bad = {"empty": b"", "short": b"abc", "cut": good[:-4], "more": good + b"PK", "huge": raw(b"{}", length=2 ** 63),
           "past the bound": raw(b"{}" + b" " * n), "no json": raw(b"\xff\xfe{}"), "a list": raw(b"[]"),
           "deep": raw(b"[" * 200_000), "meta": raw(b'{"__metadata__": {"a": {"b": 1}}}'), "entry": raw(b'{"a": 1}'),
           "shape": raw(entry % (b'"x"', b"[0, 0]")), "negative": raw(entry % (b"[-1]", b"[0, 0]")),
           "offsets": raw(entry % (b"[1]", b"[0]"))}
    for what, data in bad.items():
        path = tmp_path / "bad.safetensors"
        path.write_bytes(data)
        with pytest.raises(LoraFileError, match="not a whole, real .safetensors file"):
            inspect(path)
            pytest.fail(what)
    with pytest.raises(LoraFileError, match="There is no file"):
        inspect(tmp_path / "gone.safetensors")
    with pytest.raises(LoraFileError, match="not a .safetensors file"):
        inspect(tmp_path)


def test_files_that_are_not_ours_to_load_are_refused_with_the_reason(tmp_path):
    from rulzmusic.families.heartmula.export import write_lora as heartmula
    from rulzmusic.families.heartmula.settings import HeartMuLaSettings
    from rulzmusic.families.yue2.export import write_lora as yue2
    from rulzmusic.families.yue2.settings import YuE2Settings

    pairs = {"backbone.layers.0.attn.q_proj": (torch.zeros(2, 4), torch.zeros(4, 2))}
    lora = ace_file(tmp_path)[2]
    key = "base_model.model.layers.0.self_attn.q_proj.lora_%s.weight"
    out = tmp_path / "out.safetensors"
    sa3 = sa3_file(tmp_path, "s")[2]
    official = sa3.with_name("s_sa3.safetensors")
    other = tmp_path / "other"
    other.mkdir()
    lonely = other / "s.safetensors"
    lonely.write_bytes(sa3.read_bytes())
    cases = [
        (ace_file(tmp_path, "d", dora=True)[2], "ACE-Step DoRA"),
        (rewrite(ace_file(tmp_path, "d", dora=True)[2], out, {"rulzmusic_dora": "false"}), "ACE-Step DoRA"),
        (heartmula(tmp_path, "h", pairs, HeartMuLaSettings(), {})["lora"], "is a HeartMuLa LoRA"),
        (tmp_path / "h_peft" / "adapter_model.safetensors", "is a HeartMuLa LoRA"),
        (yue2(tmp_path / "y.safetensors", {"nar.layers.0.q_proj": pairs["backbone.layers.0.attn.q_proj"]}, YuE2Settings(),
              {}), "is a YuE2 LoRA"),
        (lambda: rewrite(lora, out, {"rulzmusic_base_model": None, "rulzmusic_variant": None}), "other tools"),
        (lambda: rewrite(lora, out, {"rulzmusic_variant": "turbo"}), "'turbo', which cannot be tried"),
        (lambda: rewrite(lora, out, {"rulzmusic_finetune": "delta"}), "change file, not a LoRA"),
        (lambda: rewrite(lora, out, {"rulzmusic_family": "stableaudio3", "rulzmusic_variant": "medium-base"}),
         "this app does not write"),
        (lambda: rewrite(lora, out, **{"layers.0.hada_w1_a": torch.zeros(2, 2)}), "this app does not write"),
        (lambda: rewrite(lora, out, **{key % "A": None}), "do not go together"),
        (lambda: rewrite(lora, out, **{key % "A": torch.zeros(3, 32)}), "do not go together"),
        (lambda: rewrite(official, other / "t_sa3.safetensors", {"rulzmusic_alpha": "nan"}), "settings do not match"),
        (lambda: rewrite(official, other / "t_sa3.safetensors", {"rulzmusic_adapter": "lora-xs"}), "settings do not match"),
        (lonely, "needs s_sa3.safetensors"),
        (lambda: rewrite(official, other / "s_sa3.safetensors", {"rulzmusic_steps": "9"}) and lonely, "from another export"),
    ]
    for path, reason in cases:
        path = path() if callable(path) else path
        with pytest.raises(LoraFileError, match=reason):
            inspect(path)
            pytest.fail(reason)


def test_a_file_that_does_not_fit_the_model_is_refused(tmp_path):
    lora = ace_file(tmp_path)[2]
    stems = ["base_model.model.layers.%s.self_attn.q_proj.lora_%s.weight" % (i, p) for i in (0, 9) for p in "AB"]
    state = load_file(str(lora))
    extra = rewrite(lora, tmp_path / "extra.safetensors", **{stems[2]: state[stems[0]], stems[3]: state[stems[1]]})
    with pytest.raises(LoraFileError, match=r"1 of its 17 layers .*layers\.9"):
        ace_stage().load_lora_files([inspect(extra)])
    wide = rewrite(lora, tmp_path / "wide.safetensors", **{stems[0]: torch.zeros(4, 33)})
    with pytest.raises(LoraFileError, match="does not fit"):
        ace_stage().load_lora_files([inspect(wide)])
    lokr = ace_file(tmp_path, "k", adapter="lokr")[2]
    odd = rewrite(lokr, tmp_path / "odd.safetensors", **{"lycoris_layers_0_self_attn_q_proj.lokr_w1": torch.zeros(3, 4)})
    with pytest.raises(LoraFileError, match="does not fit"):
        ace_stage().load_lora_files([inspect(odd)])
    sa3 = sa3_file(tmp_path, "s", adapter="dora-rows", medium=True)[2].with_name("s_sa3.safetensors")
    stem = "model.transformer.layers.7.self_attn.to_qkv.parametrizations.weight.0."
    more = rewrite(sa3, tmp_path / "m_sa3.safetensors", **{stem + "lora_A": torch.zeros(4, 8), stem + "magnitude":
                                                           torch.zeros(8), stem + "lora_B": torch.zeros(8, 4)})
    with pytest.raises(LoraFileError, match=r"does not fit .*layers\.7"):
        sa3_stage("lora", True)[0].load_lora_files([inspect(more)])


def test_two_files_must_be_for_one_model(tmp_path):
    one, xl = inspect(ace_file(tmp_path)[2]), inspect(ace_file(tmp_path, "b", variant="xl-base")[2])
    sa3 = inspect(sa3_file(tmp_path, "s")[2])
    for other in (xl, sa3):
        with pytest.raises(LoraFileError, match="must be for the same model"):
            lorafile.check_pair([one, other])
    with pytest.raises(LoraFileError, match="chosen twice"):
        lorafile.check_pair([one, one])


# ---- the job -------------------------------------------------------------------------------------------------------

def write_job(job: Path, **req) -> Path:
    job.mkdir(parents=True)
    (job / tryit.REQUEST_FILE).write_text(json.dumps(
        {"prompts": [{"name": "a", "caption": "x"}], "device": "cpu", "seconds": 1, "seed": 3, **req}), encoding="utf-8")
    return job


def test_check_request_takes_one_or_two_files():
    ok = tryit.check_request({"loras": [{"path": " a "}, {"path": "b", "strength": 0.5}], "prompts": [{"caption": "x"}]})
    assert ok["loras"] == [{"path": "a", "strength": 1.0}, {"path": "b", "strength": 0.5}] and ok["run"] == ""
    assert ok["base_precision"] == "bf16" and ok["license_accepted"] is False
    for bad in ({"run": "r"}, {"loras": [{"path": "a"}] * 3}, {"loras": [{"path": ""}]}, {"loras": "a"}, {"loras": ["a"]},
                {"loras": [{"path": "a", "strength": 0}]}, {"base_precision": "int4"},
                {"model_dirs": {"hf_cache_dir": "x"}}, {"model_dirs": ["x"]}):
        with pytest.raises(ValueError):
            tryit.check_request({"loras": [{"path": "a"}], "prompts": [{"caption": "x"}], **bad})


def test_the_job_renders_files_and_a_checkpoint_alike(tmp_path, monkeypatch):
    """The whole job on the tiny Stable Audio 3 model, its sampler included: a run's checkpoint and its exported file give
    the same songs, each strength another one, and the base is the same in both."""
    from rulzmusic import train
    from rulzmusic.core.loop import trainable_parameters

    trained, nets, path = sa3_file(tmp_path)
    run = tmp_path / "run"
    ck = run / "checkpoints" / "checkpoint-000005"
    ck.mkdir(parents=True)
    save_file({k: v.detach().contiguous() for k, v in trainable_parameters(nets).items()}, str(ck / "trainable.safetensors"))
    (ck / "state.json").write_text("{}", encoding="utf-8")
    (run / "run_config.json").write_text(json.dumps({"family": "stableaudio3", "dataset": "-", "output_dir": str(run),
                                                     "model": {"variant": "small-music-base", "rank": 4, "alpha": 6.0}}),
                                         encoding="utf-8")
    asked = []

    class Codec:  # the latents as sound, so that the songs differ when they do
        def decode(self, latents):
            return latents.mean(-1, keepdim=True).expand(-1, -1, 2 * 4096).reshape(1, 2, -1)

    def build_family(cfg):
        asked.append(cfg)
        stage = sa3_stage(rank=4, alpha=6.0)[0]
        torch.manual_seed(1)
        stage._text_encoder = type(stage._text_encoder)()  # the same one every time
        stage.codec = Codec()
        return None, stage

    monkeypatch.setattr(train, "build_family", build_family)
    sweep = {"strengths": [0.5, 1.0], "steps": 2, "guidance": 3.0}
    songs = {}
    for name, what in (("ck", {"run": str(run)}), ("file", {"loras": [{"path": str(path)}], "license_accepted": True}),
                       ("two", {"loras": [{"path": str(path)}, {"path": str(sa3_file(tmp_path, "b", seed=9)[2]),
                                                                "strength": 0.6}], "license_accepted": True})):
        job = write_job(tmp_path / name, **what, **sweep)
        done = tryit.render_job(job)
        assert done["state"] == "done", done["error"]
        songs[name] = {r["label"]: torch.from_numpy(sf.read(str(job / r["path"]))[0]) for r in done["renders"]}
        assert list(songs[name]) == ["base", "s0.5", "s1"]
    assert "step" not in done and done["family"] == "stableaudio3"
    assert done["loras"] == [{"name": "a_sa3.safetensors"}, {"name": "b_sa3.safetensors", "strength": 0.6}]
    assert asked[1].model == {"variant": "small-music-base", "license_accepted": True, "device": "cpu"}
    for label in ("base", "s0.5", "s1"):  # far closer than two strengths are (distinct: 1e-3)
        assert torch.allclose(songs["ck"][label], songs["file"][label], atol=1e-4), label
    assert torch.equal(songs["ck"]["base"], songs["file"]["base"]) and torch.equal(songs["ck"]["base"], songs["two"]["base"])
    for name in songs:
        assert distinct(list(songs[name].values())), name
    assert distinct([songs["file"]["s1"], songs["two"]["s1"]])


def test_the_job_renders_an_int8_run_and_its_file_on_the_same_base(tmp_path, monkeypatch):
    """The whole job on the tiny ACE-Step model, from the page's request: the run's int8 base and model folder reach the
    stage, so its exported file gives the songs of its checkpoint."""
    from rulzmusic import train
    from rulzmusic.core.loop import trainable_parameters
    from rulzmusic.families.acestep15 import AceStepSettings, quantize
    from rulzmusic.families.acestep15.stage import AceStepAcousticStage

    monkeypatch.setattr(quantize, "QUANT_MIN_DIM", 8)
    run, dit = tmp_path / "out" / "run", tmp_path / "dit"
    ck = run / "checkpoints" / "checkpoint-000005"
    ck.mkdir(parents=True)
    dit.mkdir()
    _, nets, path = ace_file(run)
    save_file({k: v.detach().contiguous() for k, v in trainable_parameters(nets).items()}, str(ck / "trainable.safetensors"))
    (ck / "state.json").write_text("{}", encoding="utf-8")
    (run / "run_config.json").write_text(json.dumps({"family": "acestep15", "dataset": "-", "output_dir": str(run), "model": {
        "variant": "base", "rank": 4, "alpha": 8.0, "base_precision": "int8", "dit_dir": str(dit)}}), encoding="utf-8")
    built = []

    class Codec:  # the latents as sound, so that the songs differ when they do
        def decode(self, latents):
            return latents.mean(-1, keepdim=True).expand(-1, -1, 2 * 1920).reshape(1, 2, -1)

        def release(self):
            pass

    def build_family(cfg):
        settings = AceStepSettings(**{k: v for k, v in cfg.model.items() if k != "dit_dir"})
        stage = AceStepAcousticStage(settings, model_factory=lambda: ace_model(7), codec=Codec(), tokenizer=FakeTokenizer(),
                                     text_encoder=FakeTextEncoder(),
                                     silence_latent=torch.randn(1, 40, 64, generator=torch.Generator().manual_seed(3)))
        built.append((cfg.model, stage))
        return None, stage

    monkeypatch.setattr(train, "build_family", build_family)
    file = tryit_page.files_request([str(path)], None, tmp_path / "out", 24.0)
    assert file.pop("family") == "acestep15"
    songs = {}
    for name, what in (("ck", {"run": str(run)}), ("file", file)):
        job = write_job(tmp_path / name, **what, strengths=[0.5, 1.0], steps=2, guidance=3.0)
        done = tryit.render_job(job)
        assert done["state"] == "done", done["error"]
        songs[name] = {r["label"]: torch.from_numpy(sf.read(str(job / r["path"]))[0]) for r in done["renders"]}
        model, stage = built[-1]
        assert (model["base_precision"], model["dit_dir"]) == ("int8", str(dit))
        assert any(type(m.base).__name__ == "QuantLinear" for m in stage.injected.values())
    for label in ("base", "s0.5", "s1"):
        assert torch.allclose(songs["ck"][label], songs["file"][label], atol=1e-4), label
    assert torch.equal(songs["ck"]["base"], songs["file"]["base"]) and distinct(list(songs["file"].values()))


def test_the_job_refuses_before_the_model_is_built(tmp_path, monkeypatch):
    from rulzmusic import train

    monkeypatch.setattr(train, "build_family", lambda cfg: pytest.fail("built"))
    good = str(ace_file(tmp_path)[2])
    for i, (loras, reason) in enumerate((
            ([{"path": str(ace_file(tmp_path, "d", dora=True)[2])}], "ACE-Step DoRA"),
            ([{"path": good}, {"path": str(ace_file(tmp_path, "x", variant="xl-base")[2])}], "same model"),
            ([{"path": str(tmp_path / "gone.safetensors")}], "There is no file"))):
        done = tryit.render_job(write_job(tmp_path / f"job{i}", loras=loras))
        assert done["state"] == "failed" and reason in done["error"]


def test_stable_audio_files_need_the_licence(tmp_path):
    done = tryit.render_job(write_job(tmp_path / "job", loras=[{"path": str(sa3_file(tmp_path)[2])}]))
    assert done["state"] == "failed" and "LicenseNotAccepted" in done["error"]


# ---- the page ------------------------------------------------------------------------------------------------------

pytest.importorskip("nicegui.testing.user_simulation")
from rulzmusic.webui import tryit_page  # noqa: E402
from test_audit_webui import anyio_backend, env, simulate, wait_until  # noqa: E402,F401


def make_runs(out: Path) -> tuple[Path, Path]:
    """An XL run with a LoRA and a DoRA, its base model in a folder of its own, and a Stable Audio 3 run."""
    ace, sa3 = out / "ace", out / "sa3"
    for run in (ace, sa3):
        run.mkdir(parents=True)
        (run / "status.json").write_text(json.dumps({"state": "done"}), encoding="utf-8")
    ace_file(ace, "song", variant="xl-base")
    ace_file(ace, "dora", variant="xl-base", dora=True)
    sa3_file(sa3, "pad")
    (ace / "run_config.json").write_text(json.dumps({
        "family": "acestep15", "dataset": "-", "output_dir": str(ace),
        "model": {"variant": "xl-base", "dit_dir": "D:/models/xl", "rank": 4}}), encoding="utf-8")
    return ace, sa3


def test_files_request_fills_in_what_the_file_says(tmp_path):
    ace, sa3 = make_runs(tmp_path / "out")
    assert set(tryit_page.lora_choices(tmp_path / "out").values()) == {"ace / song.safetensors", "sa3 / pad.safetensors"}
    song = str(ace / "song.safetensors")
    got = tryit_page.files_request([song], 1.0, tmp_path / "out", 16.0)
    assert got == {"family": "acestep15", "loras": [{"path": song}], "base_precision": "int8",
                   "model_dirs": {"dit_dir": "D:/models/xl"}}
    assert tryit_page.files_request([song], 1.0, tmp_path / "out", 24.0)["base_precision"] == "bf16"
    assert "model_dirs" not in tryit_page.files_request([song], 1.0, tmp_path, 24.0)  # not a run of this output folder
    peft = ace / "song_peft" / "adapter_model.safetensors"  # the run's PEFT folder is part of the run
    peft.parent.mkdir()
    peft.write_bytes(Path(song).read_bytes())
    assert tryit_page.files_request([str(peft)], 1.0, tmp_path / "out", 24.0)["model_dirs"] == {"dit_dir": "D:/models/xl"}
    config = json.loads((ace / "run_config.json").read_text(encoding="utf-8"))
    for trained, gb, want in (("int8", 24.0, "int8"), ("bf16", 24.0, "bf16"), ("bf16", 16.0, "int8")):
        config["model"]["base_precision"] = trained
        (ace / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
        assert tryit_page.files_request([song], 1.0, tmp_path / "out", gb)["base_precision"] == want
    for wrong in (None, 0, 2.5):
        with pytest.raises(ValueError, match="second LoRA file a strength above 0 and at most 2"):
            tryit_page.files_request([song, str(ace_file(tmp_path, "c", variant="xl-base")[2])], wrong, tmp_path, 24.0)
    two = tryit_page.files_request([str(sa3 / "pad.safetensors"), str(sa3_file(tmp_path, "b")[2])], 0.5, tmp_path, None)
    assert two["family"] == "stableaudio3" and "base_precision" not in two
    assert two["loras"] == [{"path": str(sa3 / "pad_sa3.safetensors")},
                            {"path": str(tmp_path / "b_sa3.safetensors"), "strength": 0.5}]


@pytest.mark.anyio
async def test_the_page_renders_a_file_with_the_same_job_lock(env):
    from rulzmusic.webui import jobs

    st = env["state"]
    ace, sa3 = make_runs(st.output_root())
    st.gpu_loaded, st.gpu = True, {"name": "a card", "gb": 16.0}
    fake = Path(env["tmp"]) / "fake_tryit.py"
    fake.write_text(
        "import json, sys, pathlib\n"
        "import numpy as np, soundfile as sf\n"
        "job = pathlib.Path(sys.argv[1])\n"
        "(job / 's1').mkdir()\n"
        "sf.write(str(job / 's1' / 'prompt1.wav'), np.zeros((800, 2), dtype='float32'), 8000)\n"
        "(job / 'status.json').write_text(json.dumps({'state': 'done', 'done': 1, 'total': 1, 'family': 'acestep15', "
        "'loras': [{'name': 'song.safetensors'}, {'name': 'b.safetensors', 'strength': 0.6}], 'renders': "
        "[{'name': 'prompt1', 'strength': 1.0, 'label': 's1', 'path': 's1/prompt1.wav'}]}))\n", encoding="utf-8")
    st.tryit = jobs.TryJob(folder=env["app"], cwd=Path(env["tmp"]), command=lambda jd: [sys.executable, str(fake), str(jd)])
    st.link_jobs()
    home = Path(st.output_root()) / jobs.LORA_FILES_DIR

    def one(user, marker):
        return next(iter(user.find(marker=marker).elements))

    async with simulate() as user:
        await user.open("/tryit")
        await user.should_see("A run's checkpoint")
        one(user, "tryit-source").set_value("files")
        await user.should_see(marker="tryit-pick-1", retries=50)
        assert await wait_until(lambda: len(one(user, "tryit-pick-1").options) == 2)
        user.find(marker="tryit-render").click()
        await user.should_see("Choose a LoRA file first.", retries=50)
        one(user, "tryit-file-1").set_value(str(ace / "dora.safetensors"))  # the reason shows before anything starts
        await user.should_see("is an ACE-Step DoRA", retries=100)
        one(user, "tryit-pick-1").set_value(str(sa3 / "pad.safetensors"))
        await user.should_see("pad_sa3.safetensors: Stable Audio 3 (small-music-base), LoRA", retries=100)
        await user.should_not_see("Lyrics")
        one(user, "tryit-pick-1").set_value(str(ace / "song.safetensors"))
        await user.should_see("song.safetensors: ACE-Step 1.5 (xl-base), LoRA, 16 layers", retries=100)
        await user.should_see("Lyrics")
        assert one(user, "tryit-file-1").value == str(ace / "song.safetensors")
        user.find("Caption").type("warm pad")
        other = ace_file(Path(env["tmp"]), "b", variant="xl-base", seed=9)[2]
        one(user, "tryit-file-2").set_value(str(other))
        one(user, "tryit-second").set_value(0.6)

        busy = [True]
        st.jobs.is_running = lambda: busy[0]  # a training runs: the same refusal as for a checkpoint
        user.find(marker="tryit-render").click()
        await user.should_see("one job at a time uses the GPU", retries=100)
        assert not list(home.glob("tryit/*/request.json"))
        busy[0] = False
        user.find(marker="tryit-render").click()
        await user.should_see("song.safetensors + b.safetensors at 0.6", retries=150)
        await user.should_see("Strength 1", retries=50)
        await user.should_not_see("ComfyUI workflow at 1")
    made = list(home.glob("tryit/*/request.json"))
    assert len(made) == 1
    request = json.loads(made[0].read_text(encoding="utf-8"))
    assert request["loras"] == [{"path": str(ace / "song.safetensors")}, {"path": str(other), "strength": 0.6}]
    assert request["base_precision"] == "int8" and "run" not in request and request["prompts"][0]["caption"] == "warm pad"
    assert tryit.check_request(request)["model_dirs"] == {"dit_dir": "D:/models/xl"}
    assert {r["name"] for r in jobs.list_runs(st.output_root())} == {"ace", "sa3"}  # its folder is not taken for a run
