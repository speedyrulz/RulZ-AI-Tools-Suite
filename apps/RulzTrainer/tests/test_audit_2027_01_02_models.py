"""The model loaders and averaging tools after the audit of 2027-01-02: single int8 scales, mixed LoRA key styles and
convolution layers in a soup, LTX-2.3 paths, Klein 4B's memory thresholds, scaled fp8 H3 files, the longest H3 clip's
silence, interrupted tokenizer copies and shard names that leave their folder."""
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from rulztrainer import averaging as A
from rulztrainer import quant as Q
from rulztrainer import soup as S
from rulztrainer.config import TrainConfig
from rulztrainer.lora import file_module_names
from rulztrainer.moss import single_file as sf


def comfy_quant(meta: dict) -> torch.Tensor:
    return torch.tensor(list(json.dumps(meta).encode()), dtype=torch.uint8)


# ---------------------------------------------------------------- int8_tensorwise scales


@pytest.mark.parametrize("convrot", [False, True])
@pytest.mark.parametrize("shape", [(), (1,), (1, 1), (768,), (768, 1)])
def test_every_int8_scale_layout_reads_as_one_scale_per_row(tmp_path, shape, convrot):
    torch.manual_seed(0)
    codes = torch.randint(-127, 128, (768, 768), dtype=torch.int8)  # square: a [768] scale would fit the columns too
    scale = torch.rand(shape) * 0.01 + 0.001
    path = tmp_path / "int8.safetensors"
    save_file({"q.weight": codes, "q.weight_scale": scale,
               "q.comfy_quant": comfy_quant({"format": "int8_tensorwise", "convrot": convrot})}, str(path))
    qw = sf.read_state(path)["q.weight"]
    assert tuple(qw.scale.shape) == (768, 1)
    whole = qw.dequantize(torch.float32)
    rows = codes.float() * (scale.reshape(-1, 1) if scale.numel() > 1 else scale.reshape(()))
    assert torch.allclose(whole, Q.rotate_weight(rows, 256) if convrot else rows)
    assert torch.equal(qw.dequantize_rows(100, 200), whole[100:200])
    parts = qw.split_rows(3)
    assert len(parts) == 3 and torch.equal(torch.cat([p.dequantize(torch.float32) for p in parts]), whole)
    assert Q.requantize(qw, "nvfp4").orig_shape == (768, 768)


@pytest.mark.parametrize("shape", [(3,), (1, 768), (768, 3)])
def test_an_int8_scale_of_another_layout_is_refused(shape):
    with pytest.raises(ValueError, match="int8_tensorwise.*scale"):
        Q.quant_weight_from_comfy({"format": "int8_tensorwise"}, torch.ones(768, 768, dtype=torch.int8),
                                  torch.ones(shape), None)


# ---------------------------------------------------------------- scaled fp8 scales


@pytest.mark.parametrize("shape", [(), (1,), (1, 1), (4,), (4, 1)])
def test_a_scaled_fp8_weight_takes_its_scale_per_row(tmp_path, shape):
    from rulztrainer.h3 import single_file as HSF

    weight = torch.arange(1.0, 17.0).reshape(4, 4)
    scale = torch.arange(1.0, 1.0 + max(1, torch.Size(shape).numel())).reshape(shape)
    path = tmp_path / "fp8.safetensors"
    save_file({"q.weight": weight.to(torch.float8_e4m3fn), "q.weight_scale": scale}, str(path))
    want = weight * (scale.reshape(-1, 1) if scale.numel() > 1 else scale.reshape(()))
    assert torch.equal(sf.read_state(path, torch.float32)["q.weight"], want)
    assert torch.equal(HSF.read_state(path, torch.float32)["q.weight"], want)


# ---------------------------------------------------------------- soups


def lora_file(path, layers: dict, prefix="diffusion_model.") -> Path:
    save_file({f"{prefix}{name}.{k}": v.contiguous() for name, (down, up) in layers.items() for k, v in (
        ("lora_down.weight", down), ("lora_up.weight", up), ("alpha", torch.tensor(4.0)))}, str(path))
    return path


def factors(seed: int, out=64, inp=64, rank=4):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rank, inp, generator=g), torch.randn(out, rank, generator=g)


@pytest.mark.parametrize("rank", [0, 4])
@pytest.mark.parametrize("dotted,flat,prefix", [
    ("blocks.0.self_attn.q_proj", "blocks_0_self_attn_q_proj", "diffusion_model."),
    ("layers.0.attention.to_q", "layers_0_attention_to_q", "diffusion_model."),
    ("unet.down_blocks.1.attn1.to_q", "down_blocks_1_attn1_to_q", "")])
def test_a_soup_of_two_key_styles_is_one_layer(tmp_path, rank, dotted, flat, prefix):
    down, up = factors(1)
    files = [lora_file(tmp_path / "kohya.safetensors", {flat: (down, up)}, "lora_unet_"),
             lora_file(tmp_path / "comfy.safetensors", {dotted: (down, up)}, prefix)]
    rep = S.make_soup(files, tmp_path / "soup.safetensors", rank=rank)
    assert rep["layers"] == 1 and rep["agreement"] == pytest.approx(1.0) and rep["norm_ratio"] == pytest.approx(1.0)
    entry, = S.read_ingredient(rep["out"]).values()
    assert torch.allclose(S.delta_of(entry), up @ down, atol=0.05)
    assert len(file_module_names(rep["out"])) == 1


def test_a_file_with_one_layer_under_two_names_is_refused_in_a_soup(tmp_path):
    both = {"blocks.0.q": factors(1), "blocks_0_q": factors(2)}
    files = [lora_file(tmp_path / "a.safetensors", both),
             lora_file(tmp_path / "b.safetensors", {"blocks.0.q": factors(3)})]
    with pytest.raises(ValueError, match="blocks.0.q.*blocks_0_q.*same layer"):
        S.make_soup(files, tmp_path / "soup.safetensors", rank=4)


def conv_layers(seed: int, kernel: int) -> dict:
    down, up = factors(seed, 320, 320 * kernel * kernel)
    return {"input_blocks_4_1_attn1_to_q": factors(seed + 10),
            "input_blocks_1_0_in_layers_2": (down.reshape(4, 320, kernel, kernel), up.reshape(320, 4, 1, 1))}


def test_a_soup_refuses_convolution_layers_by_file_and_layer(tmp_path):
    files = [lora_file(tmp_path / f"{n}.safetensors", conv_layers(i, 3), "lora_unet_") for i, n in enumerate("ab")]
    with pytest.raises(ValueError, match=r"a\.safetensors.*input_blocks_1_0_in_layers_2.*convolution"):
        S.make_soup(files, tmp_path / "soup.safetensors", rank=4)
    why = A.ingredient_refusal(files, 4)
    assert why and why.startswith("a.safetensors") and "input_blocks_1_0_in_layers_2" in why


def test_a_soup_refuses_a_tucker_convolution(tmp_path):
    """LoCon's Tucker form has 1x1 down and up factors: its kernel is in lora_mid, which the average would lose."""
    from safetensors.torch import load_file

    path = lora_file(tmp_path / "a.safetensors", conv_layers(1, 1), "lora_unet_")
    state = load_file(str(path))
    save_file({**state, "lora_unet_input_blocks_1_0_in_layers_2.lora_mid.weight": torch.ones(4, 4, 3, 3)}, str(path))
    with pytest.raises(ValueError, match="convolution"):
        S.read_ingredient(path)
    assert "convolution" in A.ingredient_refusal([path], 4)


@pytest.mark.parametrize("rank", [0, 4])
def test_a_soup_reads_a_1x1_convolution_as_the_linear_layer_it_is(tmp_path, rank):
    got = []
    for name, flatten in (("conv", False), ("flat", True)):
        layers = [{k: tuple(t.flatten(1) for t in v) if flatten else v for k, v in conv_layers(i, 1).items()}
                  for i in (1, 2)]
        files = [lora_file(tmp_path / f"{name}{i}.safetensors", v, "lora_unet_") for i, v in enumerate(layers)]
        assert A.ingredient_refusal(files, rank) is None
        out = S.make_soup(files, tmp_path / f"{name}.safetensors", rank=rank)["out"]
        got.append({k: S.delta_of(e) for k, e in S.read_ingredient(out).items()})
    assert got[0].keys() == got[1].keys() and len(got[0]) == 2
    assert all(torch.allclose(got[0][k], got[1][k], atol=1e-4) for k in got[0])


# ---------------------------------------------------------------- LTX-2.3 paths


@pytest.fixture
def ltx(tmp_path, monkeypatch):
    """(loading, the files it asked the Hub for, the files it loaded); nothing is downloaded or loaded."""
    from rulztrainer import downloads
    from rulztrainer.ltx2 import loading as L

    asked, loaded = [], []

    def ensure(repo, file, label, progress=None):
        asked.append((repo, file))
        (tmp_path / "hub" / repo).mkdir(parents=True, exist_ok=True)
        (tmp_path / "hub" / repo / file).write_bytes(b"x")
        return tmp_path / "hub" / repo / file

    monkeypatch.setattr(downloads, "ensure_hf_file", ensure)
    monkeypatch.setattr(L, "load_transformer_file", lambda path, *a, **kw: loaded.append(Path(path).name))
    return L, asked, loaded


def ltx_config(model_path: str) -> TrainConfig:
    return TrainConfig(model_arch="ltx2", model_source="hf", model_path=model_path)


@pytest.mark.parametrize("path", ["D:/models/ltx-2.3-typo.safetensors", "someone/LTX-2.3-finetune"])
def test_an_unknown_ltx_path_is_an_error_not_the_dev_model(ltx, path):
    L, asked, loaded = ltx
    with pytest.raises(FileNotFoundError, match="model_path.*Lightricks/LTX-2.3-fp8") as e:
        L.resolve_for_config(ltx_config(path))
    assert path in str(e.value)
    with pytest.raises(FileNotFoundError, match="sample_model_path"):
        L.load_any_transformer(path, "cpu")
    assert not asked and not loaded


@pytest.mark.parametrize("path,repo,file", [
    ("", "Lightricks/LTX-2.3", "ltx-2.3-22b-dev.safetensors"),
    ("Lightricks/LTX-2.3", "Lightricks/LTX-2.3", "ltx-2.3-22b-dev.safetensors"),
    ("Lightricks/LTX-2.3-fp8", "Lightricks/LTX-2.3-fp8", "ltx-2.3-22b-dev-fp8.safetensors")])
def test_an_ltx_repo_id_loads_that_repos_file(ltx, path, repo, file):
    L, asked, loaded = ltx
    cfg = ltx_config(path)
    L.get_transformer(cfg, L.resolve_for_config(cfg), "cpu")
    L.load_any_transformer(path, "cpu")
    assert asked == [(repo, file)] * 2 and loaded == [file] * 2


def ltx_model_file(**kw):
    from rulztrainer.comfy_files import planned_downloads

    cfg = TrainConfig(model_arch="ltx2", model_source="files", turbo_lora="", **kw)
    return [(repo, file) for field, repo, file in planned_downloads(cfg) if field == "transformer_file"]


@pytest.mark.parametrize("path", ["D:/models/ltx-2.3-typo.safetensors", "someone/LTX-2.3-finetune", "krea/Krea-2-Raw"])
def test_single_files_refuse_an_unknown_ltx_path_too(path):
    """Seen on a rented GPU: with the default source the dev model was fetched before the path was looked at."""
    with pytest.raises(ValueError, match="diffusion model file") as e:
        ltx_model_file(model_path=path)
    assert path in str(e.value)
    assert ltx_model_file(model_path=path, transformer_file="D:/mine.safetensors") == []  # (the path is not read then)


def test_single_files_take_the_repo_the_ltx_path_names():
    dev, fp8 = ("Lightricks/LTX-2.3", "ltx-2.3-22b-dev.safetensors"), (
        "Lightricks/LTX-2.3-fp8", "ltx-2.3-22b-dev-fp8.safetensors")
    for path in ("", "Lightricks/LTX-2.3", "lightricks/ltx-2.3/", TrainConfig.model_path):
        assert ltx_model_file(model_path=path) == [dev]
        assert ltx_model_file(model_path=path, model_file_quant="fp8") == [fp8]
    for quant in ("int8_convrot", "fp8", "fp8_scaled"):
        assert ltx_model_file(model_path="Lightricks/LTX-2.3-fp8", model_file_quant=quant) == [fp8]
    with pytest.raises(ValueError, match="bf16.*Lightricks/LTX-2.3-fp8"):
        ltx_model_file(model_path="Lightricks/LTX-2.3-fp8", model_file_quant="bf16")


def test_the_default_model_path_still_means_the_ltx_dev_file(ltx):
    """TrainConfig's default names another family's repo: a config that only sets model_arch has always trained the dev
    file."""
    L, asked, _ = ltx
    L.resolve_for_config(TrainConfig(model_arch="ltx2", model_source="hf"))
    assert asked == [(L.REPO, L.DEV_FILE)]


# ---------------------------------------------------------------- FLUX.2 Klein 4B


@pytest.mark.parametrize("size", ["4b", None])
@pytest.mark.parametrize("gb,want", [(16.0, "int8_convrot"), (24.0, "none")])
def test_a_klein_4b_file_is_quantized_by_the_4bs_thresholds(tmp_path, monkeypatch, size, gb, want):
    from rulztrainer.flux2 import loading as FL
    from rulztrainer.flux2 import single_file as FSF
    from rulztrainer.flux2.model import Flux2KleinTransformer

    model = Flux2KleinTransformer(context_in_dim=7680, in_channels=16, hidden_size=32, num_heads=2, depth=1,
                                  depth_single_blocks=1, axes_dim=(4, 4, 4, 4), timestep_channels=32)
    path = tmp_path / "flux-2-klein-base-4b.safetensors"
    save_file({f"diffusion_model.{k}": v.contiguous() for k, v in model.state_dict().items()}, str(path))
    used, install = [], FSF.sf.install_state
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(FL, "_gpu_gb", lambda d: gb)
    monkeypatch.setattr(FSF.sf, "quant_target", lambda *a, **kw: {})
    monkeypatch.setattr(FSF.sf, "install_state", lambda m, state, quant, *a, **kw: (
        used.append(quant), install(m, state, "none", *a, **kw)))
    FL.load_any_transformer(str(path), "cpu", "auto", size=size)
    assert used == [want]


# ---------------------------------------------------------------- MiniMax H3


def h3_file(path, model, fp8: bool) -> Path:
    """The tiny pruned H3 as a file: its fp32 islands, the blocks' weights in bf16 or scaled fp8."""
    import test_h3 as T
    from rulztrainer.h3.model import inv_freq

    state = {"diffusion_model.rope.inv_freq": inv_freq(T.TINY["rope_inv_freq_len"])}
    for k, v in model.state_dict().items():
        key = f"diffusion_model.{k}"
        if fp8 and k.startswith("blocks.") and k.endswith(".weight") and v.ndim == 2 and "adaln" not in k:
            scale = v.abs().max() / 448
            state[key], state[f"{key}_scale"] = (v / scale).to(torch.float8_e4m3fn), scale
            state[key[: -len("weight")] + "comfy_quant"] = comfy_quant({"format": "float8_e4m3fn"})
        else:
            island = k.startswith(("video_patch_proj", "audio_patch_proj", "adaln_t_table", "final_layer"))
            state[key] = (v.half() if "adaln_proj" in k else v if island else v.to(torch.bfloat16)).contiguous()
    save_file(state, str(path))
    return path


def test_a_scaled_fp8_h3_file_loads_as_the_bf16_one_does(tmp_path):
    import test_h3 as T
    from rulztrainer.h3 import single_file as HSF

    _, pruned, _ = T.pruned_pair(6)
    plain = HSF.load_transformer_file(h3_file(tmp_path / "bf16.safetensors", pruned, False), "cpu", quant="none")
    fp8 = HSF.load_transformer_file(h3_file(tmp_path / "fp8.safetensors", pruned, True), "cpu", quant="none")
    assert {k: v.dtype for k, v in fp8.state_dict().items()} == {k: v.dtype for k, v in plain.state_dict().items()}
    assert fp8.blocks[0].attn.qkv_proj.weight.dtype == torch.bfloat16
    x, enc, audio = torch.randn(1, 24, 4, 4), torch.randn(1, 6, 40), torch.randn(1, 4, 32)
    with torch.no_grad():
        want, got = (m(x, 900.0, enc, None, audio_states=audio).float() for m in (plain, fp8))
    assert torch.nn.functional.cosine_similarity(got.flatten(), want.flatten(), dim=0) > 0.99


def test_auto_quant_sizes_a_scaled_fp8_h3_file_by_its_bf16_weights(tmp_path, monkeypatch):
    """It has no format to keep (it is read up to bf16), and takes twice the file's size in memory."""
    import test_h3 as T
    from rulztrainer.h3 import loading as HL
    from rulztrainer.h3 import single_file as HSF

    _, pruned, _ = T.pruned_pair(6)
    got = []
    monkeypatch.setattr(HL, "build_transformer", lambda *a, quantized, source_bytes, **kw: got.append(
        (quantized, source_bytes)))
    for name, fp8 in (("bf16", False), ("fp8", True)):
        HSF.load_transformer_file(h3_file(tmp_path / f"{name}.safetensors", pruned, fp8), "cpu")
    (_, plain), (quantized, fp8_bytes) = got
    assert not quantized and fp8_bytes == pytest.approx(plain, rel=0.1)


def test_the_longest_h3_clip_gets_the_long_silence():
    import test_h3 as T
    from rulztrainer.h3 import audio as HA
    from rulztrainer.h3 import loading as HL
    from rulztrainer.h3.model import audio_latent_frames

    frames = audio_latent_frames(HA.RECORDING_MAX_FRAMES)
    ours, _ = T.pair(4)
    ours.audio_silence = torch.zeros(4, 32)
    ours.audio_silence_long = long = torch.randn(2, HL.LONG_SILENCE_FRAMES, 32)
    assert torch.equal(ours._clip_silence(frames), long[:, :frames].reshape(-1, 32))


# ---------------------------------------------------------------- tokenizers


@pytest.mark.parametrize("family", ["h3.single_file", "ph3.loading", "qwen21.single_file"])
@pytest.mark.parametrize("fail_at", [1, 2, 3])
def test_an_interrupted_tokenizer_copy_is_done_again(tmp_path, monkeypatch, family, fail_at):
    import importlib

    from rulztrainer import downloads

    mod = importlib.import_module(f"rulztrainer.{family}")
    src = tmp_path / "hub" / "processor"
    src.mkdir(parents=True)
    for f in mod.TOKENIZER_FILES:
        (src / f).write_bytes(f.encode() * 100)
    monkeypatch.setattr(downloads, "hf_file", lambda repo, f, **kw: str(src / Path(f).name))
    monkeypatch.setattr(mod, "hf_file", downloads.hf_file, raising=False)
    monkeypatch.setattr(downloads, "hf_snapshot", lambda *a, **kw: str(src.parent))
    write, calls = Path.write_bytes, []

    def full_disk(self, data):
        calls.append(self)
        if len(calls) == fail_at:
            write(self, data[:10])
            raise OSError(28, "No space left on device")
        return write(self, data)

    monkeypatch.setattr(Path, "write_bytes", full_disk)
    with pytest.raises(OSError, match="No space left"):
        mod.resolve_tokenizer("", str(tmp_path / "models"))
    got = mod.resolve_tokenizer("", str(tmp_path / "models"))
    assert sorted(p.name for p in got.iterdir()) == sorted(mod.TOKENIZER_FILES)  # whole, and no partial file left
    assert all((got / f).read_bytes() == (src / f).read_bytes() for f in mod.TOKENIZER_FILES)


@pytest.mark.parametrize("family,folder", [
    ("flux2.single_file", "tokenizer__Qwen3-8B"), ("krea2.single_file", "tokenizer__Qwen3-VL-4B"),
    ("zimage.loading", "tokenizer__Z-Image-Turbo/tokenizer")])
def test_a_tokenizer_download_without_its_vocabulary_is_resumed(tmp_path, monkeypatch, family, folder):
    """The small tokenizer_config.json arrives before the 11 MB tokenizer.json: alone it is an interrupted download."""
    import importlib

    from rulztrainer import downloads

    mod = importlib.import_module(f"rulztrainer.{family}")
    got = tmp_path / folder
    got.mkdir(parents=True)
    (got / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    asked = []

    def snapshot(repo, **kw):
        asked.append(repo)
        (got / "tokenizer.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(downloads, "hf_snapshot", snapshot)
    monkeypatch.setattr(mod, "hf_snapshot", snapshot, raising=False)
    assert mod.resolve_tokenizer("", str(tmp_path)) == got and len(asked) == 1
    assert mod.resolve_tokenizer("", str(tmp_path)) == got and len(asked) == 1


# ---------------------------------------------------------------- shard names


@pytest.mark.parametrize("kind", ["parent", "absolute"])
@pytest.mark.parametrize("reader", ["ideogram4", "h3", "h3 text encoder", "h3 vision"])
def test_an_index_that_leaves_its_folder_is_refused(tmp_path, reader, kind):
    from rulztrainer.h3 import loading as HL
    from rulztrainer.h3 import reference as HR
    from rulztrainer.ideogram4 import loading as IL

    keys = ("model.language_model.layers.0.x.weight", "model.visual.a")
    outside = tmp_path / "outside.safetensors"
    save_file({k: torch.ones(2) for k in keys}, str(outside))
    folder = tmp_path / "repo"
    folder.mkdir()
    name = "../outside.safetensors" if kind == "parent" else str(outside.resolve())
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(keys, name)}),
                                                         encoding="utf-8")
    read = {"ideogram4": lambda: IL._component_files(folder, "model"),
            "h3": lambda: HL._shard_reader(folder, "model", torch.bfloat16, dict),
            "h3 text encoder": lambda: HL._te_reader(folder), "h3 vision": lambda: HR.read_vision_dir(folder)}[reader]
    with pytest.raises(ValueError, match="outside this folder"):
        read()
