"""The Wan 2.2 transformers' block weights stay in their file until install_state quantizes them, layer by layer: an
fp8, fp16 or fp32 checkpoint never stands in RAM whole in bf16. The weights are the ones the whole-file read made."""
from __future__ import annotations

import json
import os
import weakref
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode

from rulztrainer import lora_merge
from rulztrainer import quant as Q
from rulztrainer.moss import single_file as sf
from rulztrainer.wan22 import loading as W
from rulztrainer.wan22 import single_file as wsf

DIM = 1024  # (install_state quantizes Linears from 1024 up)
LAYERS = 3
LAYER_MB = DIM * DIM * 2 / 2**20  # one block Linear in bf16
MODEL = dict(patch_size=(1, 2, 2), in_channels=16, out_channels=16, num_attention_heads=8, attention_head_dim=128,
             num_layers=LAYERS, ffn_dim=DIM, freq_dim=32, text_dim=32, cross_attn_norm=True, eps=1e-6)
FLOAT8 = torch.float8_e4m3fn
Q_KEY = "blocks.0.self_attn.q.weight"


@pytest.fixture(autouse=True)
def tiny_family_ok(monkeypatch):
    monkeypatch.setattr(W.wsf, "wan_family_problem", lambda state, family=None, name="": None)


def _is_block(key, v):
    return key.startswith("blocks.") and key.endswith(".weight") and v.ndim == 2


@pytest.fixture(scope="module")
def weights():
    with torch.device("meta"):
        shapes = {k: v.shape for k, v in W.WanTransformer.from_config(MODEL).state_dict().items()}
    g = torch.Generator().manual_seed(0)
    return {k: torch.randn(s, generator=g) * 0.05 for k, s in shapes.items()}


def _single_file(weights, kind):
    out = {}
    for k, v in weights.items():
        if kind.startswith("fp8") and _is_block(k, v):
            legacy, per_row = kind == "fp8_legacy", kind == "fp8_rows"
            scale = (v.abs().amax(1, keepdim=True) if per_row else v.abs().max().reshape(1)) / 448
            out[k] = (v / scale).to(FLOAT8)
            out[k[: -len(".weight")] + (".scale_weight" if legacy else ".weight_scale")] = scale
        else:
            out[k] = v.to(torch.float32 if kind == "fp32" else torch.bfloat16 if kind == "bf16" else torch.float16)
    if kind == "fp8_diffusers_names":
        out = {wsf._convert(k, True): v for k, v in out.items()}
    prefix = "" if kind == "fp8_legacy" else "model.diffusion_model."
    out = {prefix + k: v for k, v in out.items()}
    if kind == "fp8_legacy":
        out["scaled_fp8"] = torch.zeros(2, dtype=FLOAT8)
    return out


@pytest.fixture(scope="module")
def files(weights, tmp_path_factory):
    folder, made = tmp_path_factory.mktemp("wan"), {}

    def get(kind):
        if kind not in made:
            made[kind] = folder / f"{kind}.safetensors"
            save_file(_single_file(weights, kind), str(made[kind]))
        return made[kind]

    return get


@pytest.fixture(scope="module")
def fp32_folder(weights, tmp_path_factory):
    tdir = tmp_path_factory.mktemp("wan_dir") / "transformer"
    tdir.mkdir()
    state, where = wsf.comfy_to_diffusers(weights), {}
    keys = list(state)
    for i in range(3):
        name = f"diffusion_pytorch_model-0000{i + 1}-of-00003.safetensors"
        save_file({k: state[k] for k in keys[i::3]}, str(tdir / name))  # (interleaved: a layer's neighbours are apart)
        where.update({k: name for k in keys[i::3]})
    (tdir / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps({"weight_map": where}),
                                                                         encoding="utf-8")
    (tdir / "config.json").write_text(json.dumps({"_class_name": "WanTransformer3DModel", "num_attention_heads": 8,
                                                  "attention_head_dim": 128}), encoding="utf-8")
    return tdir


def _whole_file_state(path, dtype=torch.bfloat16):
    """The read as it was: every tensor converted at once (read_state, the legacy scales, the fp32 islands)."""
    state = {}
    with safe_open(str(path), "pt") as f:
        keys = set(f.keys())
        for k in sorted(keys):
            if k.endswith((".weight_scale", ".scale_weight")) or k == "scaled_fp8":
                continue
            t, base = f.get_tensor(k), k[: -len(".weight")]
            if k.endswith(".weight") and f"{base}.weight_scale" in keys:
                t = t.to(torch.float32) * f.get_tensor(f"{base}.weight_scale").to(torch.float32)
            if t.dtype == FLOAT8:
                t = t.to(torch.float32)
            t = t.to(dtype)
            if k.endswith(".weight") and f"{base}.scale_weight" in keys:
                t = (t.to(torch.float32) * f.get_tensor(f"{base}.scale_weight").to(torch.float32)).to(dtype)
            name = k.split("diffusion_model.", 1)[-1]
            if wsf.is_fp32_key(wsf._convert(name)):
                t = f.get_tensor(k).to(torch.float32)
            state[name] = t
    return state


def _tensors(model):
    """Every tensor of a model, a QuantLinear's codes, scales and bias included."""
    return {**dict(model.named_parameters()), **dict(model.named_buffers())}


def _assert_same(got, want):
    got, want = _tensors(got), _tensors(want)
    assert set(got) == set(want) and len(got) > 0
    for k, v in want.items():
        assert got[k].dtype == v.dtype and got[k].device == v.device and torch.equal(got[k], v), k


class _LiveMemory(TorchDispatchMode):
    """The peak of the MB in CPU memory that ops allocate while it is on (tensors mapped from a file are no op's)."""

    def __init__(self):
        super().__init__()
        self.peak, self.storages = 0.0, {}

    def live(self) -> float:
        self.storages = {k: v for k, v in self.storages.items() if not v[0].expired()}
        return sum(mb for _, mb in self.storages.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if any(r.alias_info is not None for r in func._schema.returns):  # (a view or an in-place op)
            return out
        for t in out if isinstance(out, (tuple, list)) else [out]:
            if isinstance(t, torch.Tensor) and t.device.type == "cpu":
                storage = t.untyped_storage()
                self.storages[storage._cdata] = (StorageWeakRef(storage), storage.nbytes() / 2**20)
        self.peak = max(self.peak, self.live())
        return out


KINDS = ("fp8_legacy", "fp8_scaled", "fp8_rows", "fp8_diffusers_names", "fp16", "fp32")


@pytest.mark.parametrize("kind,quant", [*((k, "int8") for k in KINDS), ("fp8_legacy", "none"), ("fp16", "none"),
                                        ("bf16", "int8"), ("bf16", "none")])
def test_a_single_file_gives_the_same_weights(files, kind, quant):
    path = files(kind)
    want = W.build_transformer(_whole_file_state(path), "cpu", quant)
    got = W.load_transformer_file(path, "cpu", quant)
    _assert_same(got, want)
    assert sum(isinstance(m, Q.QuantLinear) for m in got.modules()) == (10 * LAYERS if quant == "int8" else 0)


@pytest.mark.parametrize("quant", ("int8", "none"))
def test_a_sharded_fp32_folder_gives_the_same_weights(fp32_folder, quant):
    whole = {}
    for shard in sorted(fp32_folder.glob("*.safetensors")):
        for k, v in load_file(str(shard)).items():
            whole[wsf._convert(k)] = v if wsf.is_fp32_key(wsf._convert(k)) else v.to(torch.bfloat16)
    _assert_same(W.load_transformer_dir(fp32_folder, "cpu", quant), W.build_transformer(whole, "cpu", quant))


@pytest.mark.parametrize("kind", ("fp8_legacy", "fp8_scaled", "fp16", "fp32_folder"))
def test_the_peak_is_the_quantized_model_and_a_few_layers(files, fp32_folder, kind):
    path = fp32_folder if kind == "fp32_folder" else files(kind)
    with _LiveMemory() as memory:
        model = (W.load_transformer_dir if path.is_dir() else W.load_transformer_file)(path, "cpu", "int8")
    assert sum(isinstance(m, Q.QuantLinear) for m in model.modules()) == 10 * LAYERS
    # one layer at a time: its fp32 forms and its bf16 weight. (With every block in bf16 first, the peak was half of
    # them, 15 layers' bf16, above the int8 model.)
    assert memory.peak < memory.live() + 8 * LAYER_MB


def test_only_the_block_weights_that_need_converting_wait(files):
    for kind in ("fp8_legacy", "fp16"):
        state = sf.strip_prefix(W._read_dit_state(files(kind)), W.DIT_PREFIXES)
        lazy = {k for k, v in state.items() if isinstance(v, sf.LazyWeight)}
        assert lazy == {k for k, v in state.items() if _is_block(k, v)} and len(lazy) == 10 * LAYERS
        w = state[Q_KEY]
        assert tuple(w.shape) == (DIM, DIM) and w.ndim == 2 and w.dtype == torch.bfloat16 and w.is_floating_point()
        assert torch.equal(w.resolve(), _whole_file_state(files(kind))[Q_KEY])
        assert Q.can_quantize(w, "int8") and wsf.config_from_state(state)["ffn_dim"] == DIM
    # a bf16 file is mapped as it is, and no other reader sees a LazyWeight
    assert not any(isinstance(v, sf.LazyWeight) for v in W._read_dit_state(files("bf16")).values())
    for read in (sf.read_state, W._read_scaled_state):
        assert all(isinstance(v, torch.Tensor) for v in read(files("fp16")).values())


def test_a_layer_the_file_holds_quantized_keeps_its_format(weights, tmp_path):
    state = _single_file(weights, "fp16")
    qw = Q.quantize_weight(weights[Q_KEY], "int8")
    name = "model.diffusion_model." + Q_KEY
    state[name] = qw.qdata
    state[name + "_scale"] = qw.scale
    spec = json.dumps({"format": "int8_tensorwise"}).encode()
    state[name[: -len("weight")] + "comfy_quant"] = torch.tensor(list(spec), dtype=torch.uint8)
    save_file(state, str(tmp_path / "mixed.safetensors"))
    model = W.load_transformer_file(tmp_path / "mixed.safetensors", "cpu", "auto")
    first, second = model.blocks[0].self_attn.q, model.blocks[0].self_attn.k
    assert torch.equal(first.qdata, qw.qdata) and first.qw.fmt == "int8"
    assert torch.equal(second.weight, weights["blocks.0.self_attn.k.weight"].to(torch.float16).to(torch.bfloat16))


@pytest.mark.parametrize("quant", ("int8", "none"))
def test_a_lora_merges_into_a_waiting_weight(files, tmp_path, quant):
    g = torch.Generator().manual_seed(5)
    stem = "diffusion_model." + Q_KEY[: -len(".weight")]
    lora = tmp_path / "a.safetensors"
    save_file({f"{stem}.lora_down.weight": torch.randn(4, DIM, generator=g) * 0.1,
               f"{stem}.lora_up.weight": torch.randn(DIM, 4, generator=g) * 0.1}, str(lora))
    arch = SimpleNamespace(name="wan22_14b", label="Wan", modelspec="wan", expert_pair=True,
                           lora_metadata=lambda: {}, check_lora_file=lambda path, model=None, cfg=None: None)
    cfg = SimpleNamespace(merge_loras=[{"path": str(lora), "strength": 0.8, "expert": "both"}])
    path = files("fp8_legacy")
    got = lora_merge.load_merged(arch, cfg, lambda: W.load_transformer_file(path, "cpu", quant))
    want = lora_merge.load_merged(arch, cfg, lambda: W.build_transformer(_whole_file_state(path), "cpu", quant))
    _assert_same(got, want)
    plain = _tensors(W.load_transformer_file(path, "cpu", quant))
    key = Q_KEY if quant == "none" else Q_KEY[: -len("weight")] + "qdata"
    assert not torch.equal(_tensors(got)[key], plain[key])


def test_what_no_linear_takes_is_read_before_the_state_dict_loads():
    class Odd(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin, self.emb = nn.Linear(4, 4, bias=False), nn.Embedding(3, 4)

    def lazy(t):
        return sf.LazyWeight(t.shape, torch.bfloat16, lambda: t.to(torch.bfloat16))

    lin, emb = torch.randn(4, 4), torch.randn(3, 4)
    with torch.device("meta"):
        model, other = Odd(), Odd()
    sf.install_state(model, {"lin.weight": lazy(lin), "emb.weight": lazy(emb)}, "none")
    assert torch.equal(model.emb.weight, emb.to(torch.bfloat16))
    assert torch.equal(model.lin.weight, lin.to(torch.bfloat16))
    with pytest.raises(ValueError, match=r"State mismatch. missing=\[\] unexpected=\['more.weight'\]"):
        sf.install_state(other, {"lin.weight": lazy(lin), "emb.weight": lazy(emb), "more.weight": lazy(lin)}, "none")


def _mapped(folder) -> bool:
    return str(folder) in open("/proc/self/maps", encoding="utf-8").read()


@pytest.mark.parametrize("folder", (False, True))
def test_the_files_are_let_go_when_the_model_is_built(weights, fp32_folder, tmp_path, folder):
    if folder:
        path = tmp_path / "transformer"
        path.mkdir()
        for f in fp32_folder.iterdir():
            if f.suffix == ".safetensors":  # (fp32 islands stay backed by the file, as they always were: fp16 here)
                save_file({k: v.to(torch.float16) if wsf.is_fp32_key(wsf._convert(k)) else v
                           for k, v in load_file(str(f)).items()}, str(path / f.name))
            else:
                (path / f.name).write_bytes(f.read_bytes())
        model = W.load_transformer_dir(path, "cpu", "none")
    else:
        path = tmp_path / "wan.safetensors"
        save_file(_single_file(weights, "fp8_legacy"), str(path))
        model = W.load_transformer_file(path, "cpu", "none")
    if os.path.exists("/proc/self/maps"):
        assert not _mapped(path)
    for f in ([path] if not folder else sorted(path.glob("*.safetensors"))):
        f.with_suffix(".new").write_bytes(b"new")
        os.replace(f.with_suffix(".new"), f)  # (Windows refuses this for a file still mapped)
    assert float(model.blocks[2].ffn[2].weight.float().abs().sum()) > 0


def test_a_folders_shards_are_open_one_at_a_time(fp32_folder, monkeypatch):
    opened, real = [], W.safe_open

    class Spy:
        def __init__(self, path, framework):
            assert not any(ref() is not None for ref in opened)  # the last one is closed first
            self.file = real(path, framework)
            opened.append(weakref.ref(self))

        def get_tensor(self, key):
            return self.file.get_tensor(key)

    monkeypatch.setattr(W, "safe_open", Spy)
    W.load_transformer_dir(fp32_folder, "cpu", "none")
    assert len(opened) >= 3 and not any(ref() is not None for ref in opened)
