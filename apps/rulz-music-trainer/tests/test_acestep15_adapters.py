"""LoKr and DoRA in the ACE-Step stage: the four exports, the int8 hook, export_checkpoint without the base model, a run
without a PEFT folder, the shard-by-shard model load and the render's generate_audio arguments (CPU, no weights)."""
import copy
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from rulzmusic import train as cli
from rulzmusic.common.lora import LoRALinear, factorization
from rulzmusic.core.loop import save_checkpoint, trainable_parameters
from rulzmusic.export_checkpoint import export_checkpoint
from rulzmusic.families.acestep15 import export as ace_export
from rulzmusic.families.acestep15 import stage as ace_stage
from rulzmusic.families.acestep15.export import ACE_PREFIX
from test_acestep15_stage import cached_item, tiny_model, tiny_stage
from test_cli import CliFakeStage, _song

warnings.filterwarnings("ignore")

COMBOS = [("lora", False), ("lora", True), ("lokr", False), ("lokr", True)]
IDS = ["lora", "lora+dora", "lokr", "lokr+dora"]
FACTOR = 4


def make_stage(adapter="lora", dora=False, seed=7, **settings):
    return tiny_stage(seed=seed, adapter=adapter, dora=dora, lokr_factor=FACTOR, **settings)


def randomize(stage, seed=3):
    """Non-zero adapter tensors, and for DoRA a magnitude that is not the starting one."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in stage.injected.values():
            for part, p in m.adapter_params().items():
                if part != "dora_scale":
                    p.copy_(torch.randn(p.shape, generator=g) * 0.2)
            if m.dora:
                m.dora_scale.copy_(m.weight_col_norm() * (1.0 + 0.2 * torch.randn(m.dora_scale.shape, generator=g)))


@pytest.fixture(params=COMBOS, ids=IDS)
def combo(request):
    adapter, dora = request.param
    stage = make_stage(adapter, dora)
    base = copy.deepcopy(tiny_model(seed=7))  # the untouched model with the same weights
    stage.load_trainable(None)
    return adapter, dora, stage, base


# ---- the four exports

def test_injection_follows_the_settings(combo):
    adapter, dora, stage, _ = combo
    assert len(stage.injected) == 16
    for m in stage.injected.values():
        assert m.kind == adapter and m.dora == dora and m.factor == FACTOR


def test_zero_delta_at_init(combo):
    adapter, dora, stage, base = combo
    for m in stage.injected.values():
        assert float(m.delta_weight().abs().max()) == 0.0  # LoRA B and LoKr w2 start at zero
        if dora:  # the magnitude starts at the column norms, so the input scale is 1
            assert torch.allclose(m.dora_input_scale(), torch.ones(m.in_features), atol=1e-5)
    from rulzmusic.core.window import Window
    model = stage.model
    batch = stage.collate([stage.make_example(cached_item(9), Window(0, 9, 9), np.random.default_rng(0), False)])
    x_t, t = torch.randn(1, 9, 64), torch.tensor([0.4])
    model.eval(), base.eval()
    with torch.no_grad():
        ours = stage.predict({"dit": model}, batch, x_t, t)
        ref = base.decoder(hidden_states=x_t, timestep=t, timestep_r=t, attention_mask=batch["attention_mask"],
                           encoder_hidden_states=batch["encoder_hidden_states"],
                           encoder_attention_mask=batch["encoder_attention_mask"],
                           context_latents=batch["context_latents"])[0]
    assert torch.allclose(ours, ref, atol=1e-5)


def expected_names(stage, adapter):
    if adapter == "lokr":
        return {name: "lycoris_" + name.replace(".", "_") for name in stage.injected}
    return {name: ACE_PREFIX + name for name in stage.injected}


def test_key_names_and_shapes(combo):
    adapter, dora, stage, base = combo
    randomize(stage)
    state = stage.export(fmt="ace_peft")
    stems = expected_names(stage, adapter)
    parts = {"lora": (".lora_A.weight", ".lora_B.weight"), "lokr": (".lokr_w1", ".lokr_w2", ".alpha")}[adapter]
    want = {stem + part for stem in stems.values() for part in parts}
    if dora:
        want |= {stem + ".dora_scale" for stem in stems.values()}
    assert set(state) == want
    for name, stem in stems.items():
        out_f, in_f = base.decoder.get_submodule(name).weight.shape
        if adapter == "lora":
            assert tuple(state[stem + ".lora_A.weight"].shape) == (4, in_f)
            assert tuple(state[stem + ".lora_B.weight"].shape) == (out_f, 4)
        else:
            (a, c), (b, d) = factorization(out_f, FACTOR), factorization(in_f, FACTOR)
            assert tuple(state[stem + ".lokr_w1"].shape) == (a, b)
            assert tuple(state[stem + ".lokr_w2"].shape) == (c, d)
            assert state[stem + ".alpha"].ndim == 0 and float(state[stem + ".alpha"]) == 1.0
        if dora:  # on the input axis, [1, in], in float32
            scale = state[stem + ".dora_scale"]
            assert tuple(scale.shape) == (1, in_f) and scale.dtype == torch.float32
            assert torch.equal(scale.reshape(-1), stage.injected[name].dora_scale.detach())


def merged_weight(m):
    with torch.no_grad():
        return m(torch.eye(m.in_features)).t()


def comfy_weight(w, delta, dora_scale=None):
    """What ComfyUI's weight_decompose (comfy/weight_adapter/base.py) makes of weight w and added weight delta: with a
    [1, in] scale, the norm of w + delta per input column."""
    calc = w + delta
    if dora_scale is None:
        return calc
    norm = calc.transpose(0, 1).reshape(calc.shape[1], -1).norm(dim=1, keepdim=True).transpose(0, 1)
    return calc * (dora_scale / (norm + torch.finfo(w.dtype).eps))


def test_merged_weight_is_the_comfy_formula_on_the_exported_keys(combo):
    """The exported tensors, read the way ComfyUI reads them, give the weight this module computes (DoRA's axis)."""
    adapter, dora, stage, base = combo
    randomize(stage)
    state = stage.export(fmt="ace_peft")
    stems = expected_names(stage, adapter)
    for name, m in stage.injected.items():
        stem = stems[name]
        w = base.decoder.get_submodule(name).weight.detach()
        if adapter == "lora":
            delta = state[stem + ".lora_B.weight"] @ state[stem + ".lora_A.weight"]  # no alpha key: scale 1
        else:
            delta = torch.kron(state[stem + ".lokr_w1"], state[stem + ".lokr_w2"])
        theirs = comfy_weight(w, delta, state.get(stem + ".dora_scale"))
        assert torch.allclose(theirs, merged_weight(m), atol=1e-5), name
        if dora:  # ComfyUI takes the output axis only when dora_scale.shape[0] == out: [1, in] never does
            scale = state[stem + ".dora_scale"]
            assert scale.shape == (1, w.shape[1]) and scale.shape[0] != w.shape[0]


def test_metadata_names_the_adapter(combo, tmp_path):
    adapter, dora, stage, _ = combo
    path = tmp_path / "a.safetensors"
    stage.export(fmt="ace_peft", path=path)
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata()
    assert meta["rulzmusic_adapter"] == adapter and meta["rulzmusic_dora"] == ("true" if dora else "false")
    if adapter == "lokr":
        assert meta["rulzmusic_lokr_factor"] == str(FACTOR) and "rulzmusic_rank" not in meta
    else:
        assert meta["rulzmusic_rank"] == "4" and "rulzmusic_lokr_factor" not in meta
    assert meta["rulzmusic_variant"] == "base"


def test_peft_folder_is_plain_lora_only(combo, tmp_path):
    adapter, dora, stage, _ = combo
    plain = adapter == "lora" and not dora
    assert stage.supports_peft_folder() is plain
    if plain:
        assert (stage.export(fmt="peft_folder", path=tmp_path / "p") / "adapter_config.json").is_file()
    else:
        with pytest.raises(ValueError, match="plain LoRA"):
            stage.export(fmt="peft_folder", path=tmp_path / "p")
        assert not (tmp_path / "p").exists()


def test_cfg_overrides_the_adapter_settings():
    stage = tiny_stage()
    stage.load_trainable({"adapter": "lokr", "dora": True, "lokr_factor": 2})
    assert {(m.kind, m.dora, m.factor) for m in stage.injected.values()} == {("lokr", True, 2)}
    with pytest.raises(ValueError, match="adapter must be"):
        tiny_stage().load_trainable({"adapter": "oft"})


def test_a_few_steps_train_every_combination(combo):
    adapter, dora, stage, _ = combo
    from rulzmusic.core.config import LoopConfig
    from rulzmusic.core.loop import train
    result = train(stage, [cached_item(15)], LoopConfig(steps=3, lr=1e-2, seed=1), nets={"dit": stage.model})
    assert result.step == 3 and all(np.isfinite(result.losses))
    assert any(float(m.delta_weight().abs().max()) > 0 for m in stage.injected.values())


# ---- the int8 hook

def test_int8_runs_before_the_move_and_before_the_injection(monkeypatch):
    from rulzmusic.families.acestep15 import quantize
    seen = []

    def fake(decoder, work_device=None, fmt="int8"):
        seen.append({"device": work_device, "fmt": fmt, "decoder_on": next(decoder.parameters()).device.type,
                     "injected": any(isinstance(m, LoRALinear) for m in decoder.modules())})
        return 7

    monkeypatch.setattr(quantize, "quantize_decoder", fake)
    stage = make_stage("lokr", False, base_precision="int8", device="meta")  # (meta cannot hold DoRA's norms)
    nets = stage.load_trainable(None)
    assert len(seen) == 1
    assert seen[0]["decoder_on"] == "cpu" and seen[0]["injected"] is False  # not moved, not injected yet
    assert seen[0]["device"].type == "meta" and seen[0]["fmt"] == "int8"
    assert next(nets["dit"].decoder.parameters()).device.type == "meta"  # and moved afterwards
    assert all(m.kind == "lokr" for m in stage.injected.values())


def test_bf16_never_calls_the_quantizer(monkeypatch):
    from rulzmusic.families.acestep15 import quantize
    monkeypatch.setattr(quantize, "quantize_decoder", lambda *a, **k: pytest.fail("quantized a bf16 run"))
    make_stage().load_trainable(None)


def test_int8_can_come_from_cfg(monkeypatch):
    from rulzmusic.families.acestep15 import quantize
    calls = []
    monkeypatch.setattr(quantize, "quantize_decoder", lambda decoder, work_device=None, fmt="int8": calls.append(1) or 3)
    make_stage().load_trainable({"base_precision": "int8"})
    assert calls == [1]


# ---- export_checkpoint without the base model

def checkpoint_run(tmp_path, adapter, dora, model_extra=None):
    stage = make_stage(adapter, dora)
    nets = stage.load_trainable(None)
    randomize(stage, seed=5)
    params = trainable_parameters(nets)
    optimizer = torch.optim.AdamW(list(params.values()))
    save_checkpoint(tmp_path / "checkpoints" / "checkpoint-000003", 3, params, optimizer,
                    torch.Generator().manual_seed(1), np.random.default_rng(1))
    cfg = {"family": "acestep15", "dataset": str(tmp_path), "output_dir": str(tmp_path), "name": "song",
           "model": {"rank": 4, "alpha": 8, "adapter": adapter, "dora": dora, "lokr_factor": FACTOR,
                     **(model_extra or {})},
           "rights": {"source": "own", "note": "test"}}
    (tmp_path / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return stage


@pytest.mark.parametrize("adapter,dora", [("lokr", False), ("lokr", True), ("lora", True)])
def test_export_checkpoint_rebuilds_lokr_and_dora_without_the_base_model(tmp_path, adapter, dora):
    stage = checkpoint_run(tmp_path, adapter, dora)
    result = export_checkpoint(tmp_path, 3)
    assert result["peft_folder"] is None and not (tmp_path / "song-chosen_peft").exists()
    meta = dict(trainer="RulZ Music Trainer", steps=3, rights_source="own", rights_note="test")
    ace_export.save_ace_peft(stage.injected, tmp_path / "live.safetensors", **meta)
    a, b = load_file(result["lora"]), load_file(str(tmp_path / "live.safetensors"))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    with safe_open(result["lora"], framework="pt") as af, safe_open(str(tmp_path / "live.safetensors"),
                                                                    framework="pt") as bf:
        actual = af.metadata()
        assert actual.pop("rulzmusic_chosen_step") == "3"
        assert actual == bf.metadata()
    if dora:  # the magnitude is the checkpoint's own, not the column norms of a base weight
        key = next(k for k in a if k.endswith(".dora_scale"))
        assert a[key].dtype == torch.float32 and a[key].shape[0] == 1


def test_export_checkpoint_keeps_the_peft_folder_for_plain_lora(tmp_path):
    checkpoint_run(tmp_path, "lora", False)
    result = export_checkpoint(tmp_path, 3)
    assert Path(result["peft_folder"]).is_dir() and Path(result["lora"]).is_file()


def test_export_checkpoint_replaces_an_earlier_single_file(tmp_path):
    checkpoint_run(tmp_path, "lokr", True)
    first = export_checkpoint(tmp_path, 3)
    export_checkpoint(tmp_path, 3)
    assert Path(first["lora"]).is_file() and not list(tmp_path.glob(".*"))  # no backups or temporaries left


def test_export_checkpoint_refuses_tensors_that_do_not_match_the_run_config(tmp_path):
    checkpoint_run(tmp_path, "lokr", False)
    cfg = json.loads((tmp_path / "run_config.json").read_text(encoding="utf-8"))
    cfg["model"]["adapter"] = "lora"
    (tmp_path / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected checkpoint parameter|mismatched"):
        export_checkpoint(tmp_path, 3)
    cfg["model"].update(adapter="lokr", dora=True)  # the checkpoint has no dora_scale
    (tmp_path / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatched"):
        export_checkpoint(tmp_path, 3)
    cfg["model"].update(dora=False, lokr_factor=2)  # w1 / w2 shapes of another factor
    (tmp_path / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="factor"):
        export_checkpoint(tmp_path, 3)


# ---- a run without a PEFT folder

class AdapterRunStage(CliFakeStage):
    peft = False

    def supports_peft_folder(self, adapters=None):
        return self.peft

    def export(self, adapters=None, fmt="ace_peft", path=None, **metadata):
        if fmt == "peft_folder":
            Path(path).mkdir(parents=True)
            return Path(path)
        return super().export(adapters, fmt, path, **metadata)


class PeftRunStage(AdapterRunStage):
    peft = True


@pytest.mark.parametrize("stage_cls,expects_folder", [(AdapterRunStage, False), (PeftRunStage, True)])
def test_run_exports_a_peft_folder_only_when_the_stage_supports_it(tmp_path, stage_cls, expects_folder):
    from types import SimpleNamespace
    _song(tmp_path / "data", "s0", caption="x")
    job = tmp_path / "job"
    cfg = cli.RunConfig.from_dict({
        "family": "acestep15", "dataset": str(tmp_path / "data"), "output_dir": str(job), "name": "test",
        "train": {"steps": 3, "lr": 3e-3, "seed": 1, "timestep_mode": "uniform"}})
    family = SimpleNamespace(settings=SimpleNamespace(variant="base"))
    stage = stage_cls()
    written = cli.run(cfg, family_factory=lambda c: (family, stage), job_dir=job)
    status = json.loads((job / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "done" and Path(written["lora"]).is_file()
    assert ("peft_folder" in written) is expects_folder and ("peft_folder" in status["exports"]) is expects_folder
    assert (job / "test_peft").exists() is expects_folder
    assert status["exports"]["lora"] == "test.safetensors"


# ---- load_official_model: shard by shard

def save_shards(model, folder, n=3, dtype=torch.float32):
    folder.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().to(dtype).contiguous().clone() for k, v in model.state_dict().items()}
    keys = sorted(state)
    weight_map = {}
    for i in range(n):
        part = {k: state[k] for k in keys[i::n]}
        name = f"model-{i + 1:05d}-of-{n:05d}.safetensors"
        save_file(part, str(folder / name))
        weight_map.update({k: name for k in part})
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    model.config.save_pretrained(folder)
    return state


def test_load_official_model_reads_shard_by_shard(tmp_path, monkeypatch):
    model = tiny_model(seed=4)
    state = save_shards(model, tmp_path / "dit")
    live, peak = [], [0]
    import safetensors.torch as st
    real = st.load_file

    def spy(path, *a, **k):
        shard = real(path, *a, **k)
        live.append(len(shard))
        peak[0] = max(peak[0], len(shard))
        return shard

    monkeypatch.setattr(st, "load_file", spy)
    loaded = ace_stage.load_official_model("base", tmp_path / "dit", torch.bfloat16)
    assert len(live) == 3 and peak[0] < len(state)  # three loads, none of them the whole state
    for key, value in loaded.state_dict().items():
        assert value.dtype == torch.bfloat16 or key.endswith("inv_freq"), key
        assert torch.allclose(value.float(), state[key].to(torch.bfloat16).float()), key


def test_load_official_model_refuses_missing_and_extra_weights(tmp_path):
    model = tiny_model(seed=4)
    save_shards(model, tmp_path / "missing")
    index = tmp_path / "missing" / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    dropped = sorted(weight_map)[0]
    shard = tmp_path / "missing" / weight_map[dropped]
    part = load_file(str(shard))
    del part[dropped]
    save_file(part, str(shard))
    with pytest.raises(RuntimeError, match="lacks 1 weights"):
        ace_stage.load_official_model("base", tmp_path / "missing", torch.float32)

    save_shards(model, tmp_path / "extra")
    shard = tmp_path / "extra" / "model-00001-of-00003.safetensors"
    part = load_file(str(shard))
    part["decoder.surplus.weight"] = torch.zeros(2)
    save_file(part, str(shard))
    with pytest.raises(RuntimeError, match="does not have.*surplus"):
        ace_stage.load_official_model("base", tmp_path / "extra", torch.float32)


def test_load_official_model_single_file_still_loads(tmp_path):
    model = tiny_model(seed=4)
    folder = tmp_path / "dit"
    model.save_pretrained(folder)
    loaded = ace_stage.load_official_model("base", folder, torch.float32)
    assert torch.equal(loaded.null_condition_emb, model.null_condition_emb)


# ---- render: generate_audio arguments

def render_args(variant, takes):
    """The keyword arguments `_render` passes to generate_audio of a fake model that takes `takes`."""
    import tempfile

    captured = {}
    stage = tiny_stage(variant=variant)
    stage.load_trainable(None)
    model = stage.model

    namespace = {}
    defaults = {"shift": "3.0", "use_progress_bar": "True"}  # a model's own defaults
    params = ", ".join(f"{t}={defaults.get(t, '7.0')}" for t in takes)
    exec(f"def generate_audio(self, text_hidden_states, text_attention_mask, lyric_hidden_states, lyric_attention_mask, "
         f"refer_audio_acoustic_hidden_states_packed, refer_audio_order_mask, src_latents, chunk_masks, is_covers, "
         f"silence_latent, seed, precomputed_lm_hints_25Hz=None, {params}):\n"
         f"    captured.update(locals())\n    del captured['self']\n"
         f"    return {{'target_latents': src_latents}}\n", {"captured": captured}, namespace)
    import types
    fake = namespace["generate_audio"]
    model.generate_audio = types.MethodType(fake, model)

    class Codec:
        def decode(self, latents):
            return torch.zeros(1, 2, 480)

    stage.get_codec = lambda: Codec()
    stage._tokenizer_and_text_encoder = lambda device, dtype: (None, None)
    stage._encode_text = lambda *a, **k: (torch.zeros(1, 2, 3), torch.ones(1, 2))
    stage._encode_lyrics = lambda *a, **k: (torch.zeros(1, 2, 3), torch.ones(1, 2))
    stage.silence_latent = lambda: torch.zeros(1, 20, 64)
    with tempfile.TemporaryDirectory() as tmp:
        stage.render_all({"dit": model}, [{"name": "a", "caption": "x"}], 0.4, 1, 12, 5.5, tmp, 0)
    return captured


@pytest.mark.parametrize("variant,takes,name", [
    ("base", ["infer_steps", "diffusion_guidance_sale", "shift", "use_progress_bar"], "diffusion_guidance_sale"),
    ("xl-base", ["infer_steps", "diffusion_guidance_scale", "diffusion_guidance_sale", "shift", "use_progress_bar"],
     "diffusion_guidance_scale"),
    ("xl-sft", ["infer_steps", "diffusion_guidance_scale", "shift", "use_progress_bar"], "diffusion_guidance_scale"),
])
def test_render_passes_the_guidance_name_each_model_takes(variant, takes, name):
    got = render_args(variant, takes)
    assert got["infer_steps"] == 12 and got[name] == 5.5 and got["shift"] == 1.0 and got["use_progress_bar"] is False
    other = ({"diffusion_guidance_sale", "diffusion_guidance_scale"} - {name}) & set(got)
    assert all(got[o] == 7.0 for o in other)  # an accepted second name keeps the model's own default


@pytest.mark.parametrize("variant", ["turbo", "xl-turbo"])
def test_turbo_variants_take_the_few_step_path(variant):
    got = render_args(variant, ["shift", "use_progress_bar"])
    assert "infer_steps" not in got and "diffusion_guidance_sale" not in got and "diffusion_guidance_scale" not in got
    assert got["shift"] == 3.0 and got["use_progress_bar"] is True  # the model's own defaults, nothing passed


def test_the_real_xl_signatures_take_the_names_render_checks_for():
    import inspect
    from rulzmusic.families.acestep15.stage import model_class
    base = inspect.signature(model_class("xl-base").generate_audio).parameters
    turbo = inspect.signature(model_class("xl-turbo").generate_audio).parameters
    assert "diffusion_guidance_scale" in base and "infer_steps" in base
    assert "fix_nfe" in turbo and "infer_steps" not in turbo
    assert "diffusion_guidance_sale" in inspect.signature(model_class("base").generate_audio).parameters


def test_keep_without_a_peft_folder_removes_an_older_one_of_the_same_name(tmp_path):
    from rulzmusic import export_checkpoint as ec
    single, folder = tmp_path / "x-chosen.safetensors", tmp_path / "x-chosen_peft"
    single.write_bytes(b"old lora")
    folder.mkdir()
    (folder / "adapter_model.safetensors").write_bytes(b"old lora folder")
    ec._write_both(tmp_path, single, None, lambda path: path.write_bytes(b"new lokr"), None, drop=folder)
    assert single.read_bytes() == b"new lokr" and not folder.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x-chosen.safetensors"]


def test_a_weight_in_two_shards_is_refused(tmp_path):
    import json as _json

    import torch as _torch
    from safetensors.torch import save_file

    from rulzmusic.families.acestep15 import stage as st
    w = {"a.weight": _torch.zeros(2, 2)}
    save_file(w, str(tmp_path / "s1.safetensors"))
    save_file(w, str(tmp_path / "s2.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(_json.dumps(
        {"weight_map": {"a.weight": "s1.safetensors", "b.weight": "s2.safetensors"}}))
    (tmp_path / "config.json").write_text("{}")

    class Tiny(_torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = _torch.nn.Linear(2, 2, bias=False)

    class Cfg:
        @classmethod
        def from_pretrained(cls, _):
            return cls()

    Tiny.config_class = Cfg
    Tiny.__init__.__defaults__ = None
    orig = st.model_class
    st.model_class = lambda variant: type("T", (Tiny,), {"__init__": lambda self, config: Tiny.__init__(self)})
    try:
        with pytest.raises(RuntimeError, match="more than one shard"):
            st.load_official_model("base", tmp_path, _torch.float32)
    finally:
        st.model_class = orig
