"""Reading Ostris MGIT's one checkpoint file (rulztrainer/mgit/loading.py): which tensors each part takes, on a tiny
file with the real names (tests/fixtures/mgit/tiny.py) and on the released file's header, the prompt and the
fingerprint."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "mgit"
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(FIXTURES)]
import tiny  # noqa: E402

from rulztrainer.mgit import loading as LD  # noqa: E402
from rulztrainer.mgit import model as M  # noqa: E402
from rulztrainer.mgit import tokenizer as T  # noqa: E402

REAL = {k: tuple(shape) for k, (_, shape) in
        json.loads((FIXTURES / "mgit_header.json").read_text(encoding="utf-8")).items()}


def config(**kw):
    base = dict(model_source="files", transformer_file="", model_path="", models_dir="models", tokenizer_path="",
                device="cpu", devices="", multi_gpu="none", transformer_quant="none", blocks_to_swap=0)
    return SimpleNamespace(**{**base, **kw})


@pytest.fixture
def file(tmp_path):
    return tiny.write(tmp_path / "some name.safetensors", torch.bfloat16)


# ---------------------------------------------------------------- the released file


def test_the_released_files_names_map_with_none_missing_and_none_left_over():
    shapes = {LD.facade_name(k): s for k, s in REAL.items() if LD.facade_name(k)}
    with torch.device("meta"):
        model = M.MGITTransformer(**M.config_from_shapes(shapes, (8, 8, 8, 5, 5, 5), 8))
    want = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    assert want == shapes
    assert (model.codebook_size, model.code_side, model.state_dim, model.dim, len(model.layers)) == (
        64000, 2, 1024, 4096, 36)
    assert model.config["n_heads"] == 32 and model.config["n_kv_heads"] == 8 and model.head_dim == 128
    quantized = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and LD.QUANT_FILTER(n)]
    assert len(quantized) == 7 * 36


def test_the_released_tokenizers_names_map_with_none_missing_and_none_left_over():
    shapes = {LD._tokenizer_name(k): s for k, s in REAL.items() if LD._tokenizer_name(k)}
    q = T.FSQuantizer((8, 8, 8, 5, 5, 5), 8)
    cfg = T.config_from_shapes(shapes, q._levels, q._basis)
    assert (cfg.levels, cfg.groups, cfg.patch, cfg.latent_channels, cfg.spatial_compression) == (
        (8, 8, 8, 5, 5, 5), 8, 2, 32, 16)
    assert (cfg.enc_width, cfg.enc_depth, cfg.dec_width, cfg.dec_depth, cfg.midblock_gn) == (512, 4, 768, 16, True)
    with torch.device("meta"):
        want = {k: tuple(v.shape) for k, v in T.LatentDI(cfg).state_dict().items()}
    assert want == shapes


def test_every_tensor_of_the_released_file_has_one_reader():
    for k in REAL:
        readers = [LD.facade_name(k) is not None, LD._tokenizer_name(k) is not None, k == LD.EMBED_KEY,
                   k in LD.CODE_VALUES, k.startswith(LD.SKIPPED)]
        assert sum(readers) == 1, k


def test_looks_like_mgit():
    assert LD.looks_like_mgit(REAL)
    assert not LD.looks_like_mgit(k for k in REAL if not k.startswith("model.code_"))


# ---------------------------------------------------------------- a small file


def test_a_files_parts(file, caplog):
    cfg = config(transformer_file=str(file))
    assert LD.resolve_for_config(cfg) is None and LD.is_mgit_file(file)
    assert LD.weights_path(cfg, None) == file == LD.local_weights_path(cfg)
    model = LD.get_transformer(cfg, None)
    state = tiny.state(torch.bfloat16)
    assert model.dtype == torch.bfloat16 and not model.training
    assert not any(p.requires_grad or p.is_meta for p in model.parameters())
    assert torch.equal(model.layers[1].mlp.up_proj.weight, state["model.language_model.layers.1.mlp.up_proj.weight"])
    assert torch.equal(model.code_in.bias, state["model.code_in.bias"])
    vae = LD.get_vae(cfg, None)
    assert vae.dtype == torch.float32 and vae.device.type == "cpu"
    assert vae.fingerprint == LD.tokenizer_fingerprint(file)
    assert not any(p.requires_grad or p.is_meta for p in vae.parameters())
    key = "tokenizer_di.decoder.level_embed.weight"
    assert torch.equal(vae.decoder.level_embed.weight, state[key].float())


def test_loading_leaves_the_global_random_stream_alone(file):
    """A run's LoRA starts from that stream: a part loaded, or not (its work was cached), must not change it."""
    table = tiny.state(torch.bfloat16)[LD.EMBED_KEY]
    before = torch.get_rng_state()
    LD.load_transformer_file(file, "cpu", "none")
    vae = LD.load_tokenizer_file(file, "cpu")
    LD.encode_images(vae, torch.zeros(1, 3, 64, 96))
    LD.MGITTextEncoder(table)
    assert torch.equal(before, torch.get_rng_state())


def test_a_folder_and_load_any_transformer(tmp_path, file):
    cfg = config(model_source="diffusers", model_path=str(tmp_path), transformer_file="ignored")
    folder = LD.resolve_for_config(cfg)
    assert folder == tmp_path.resolve() and LD.weights_path(cfg, folder) == folder / file.name
    assert LD.local_weights_path(cfg) == tmp_path / file.name
    for path in (tmp_path, file):
        assert len(LD.load_any_transformer(str(path), "cpu", "none").layers) == tiny.DEPTH
    other = tmp_path / "other.safetensors"
    other.write_bytes(file.read_bytes())
    with pytest.raises(FileNotFoundError, match="found 2"):
        LD.find_weights(tmp_path)
    (tmp_path / "config.json").write_text('{"weights_file": "other.safetensors"}', encoding="utf-8")
    assert LD.find_weights(tmp_path) == other
    (tmp_path / "config.json").write_text('{"weights_file": "../other.safetensors"}', encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        LD.find_weights(tmp_path)


def test_a_downloaded_repo_copy_is_used_without_the_network(tmp_path, monkeypatch):
    import huggingface_hub

    def no_network(*a, **kw):
        raise AssertionError("no download was needed")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", no_network)
    local = tmp_path / "ostris__ostris_mgit_preview"
    (local / "tokenizer").mkdir(parents=True)
    (local / "tokenizer" / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    weights = tiny.write(local / LD.WEIGHTS_FILE)
    cfg = config(model_source="diffusers", model_path=LD.REPO, models_dir=str(tmp_path))
    assert LD.resolve_for_config(cfg) == local.resolve() and LD.local_weights_path(cfg) == weights
    assert LD.tokenizer_dir(cfg, weights) == (local / "tokenizer").resolve()
    weights.unlink()
    assert LD.local_weights_path(cfg) is None
    with pytest.raises(AssertionError):
        LD.resolve_for_config(cfg)


def test_a_repo_is_downloaded_file_by_file(tmp_path, monkeypatch):
    """Only config.json, tokenizer/ and the checkpoint config.json names; the calls fit the real functions."""
    import inspect

    import huggingface_hub

    from rulztrainer import downloads

    asked = []

    def fake(real):
        signature = inspect.signature(real)

        def call(*args, **kw):
            given = signature.bind(*args, **kw).arguments
            patterns = given.get("allow_patterns") or given["kwargs"]["allow_patterns"]
            folder = Path(given.get("local_dir") or given.get("kwargs", {}).get("local_dir") or tmp_path / "hub")
            asked.append(patterns)
            (folder / "tokenizer").mkdir(parents=True, exist_ok=True)
            if "config.json" in patterns:
                (folder / "config.json").write_text('{"weights_file": "v2.safetensors"}', encoding="utf-8")
            if "v2.safetensors" in patterns:
                tiny.write(folder / "v2.safetensors")
            return str(folder)

        return call

    for module, name in ((huggingface_hub, "snapshot_download"), (downloads, "_snapshot_download"),
                         (downloads, "ensure_hf_snapshot")):
        monkeypatch.setattr(module, name, fake(getattr(module, name)))
    folder = LD.resolve_model_dir(LD.REPO, str(tmp_path))
    assert folder == (tmp_path / "ostris__ostris_mgit_preview").resolve()
    assert LD.find_weights(folder).name == "v2.safetensors"
    assert asked == [["config.json", "tokenizer/*"], ["v2.safetensors"]]
    # a checkpoint file with no tokenizer/ beside it: the repo's, and nothing else of the repo
    asked.clear()
    cfg = config(models_dir=str(tmp_path / "none"))
    assert LD.tokenizer_dir(cfg, tmp_path / "x" / "model.safetensors") == tmp_path / "hub" / "tokenizer"
    assert asked == [["tokenizer/*"]]
    with pytest.raises(ValueError, match="No Ostris MGIT checkpoint"):
        LD.resolve_model_dir("", str(tmp_path))


def broken(file, tmp_path, change):
    state = load_file(str(file))
    change(state)
    out = tmp_path / "broken.safetensors"
    save_file(state, str(out))
    return out


@pytest.mark.parametrize("change, message", [
    (lambda s: s.pop("model.language_model.layers.1.mlp.up_proj.weight"), "missing 1"),
    (lambda s: s.update({"model.surprise": torch.ones(1)}), "unexpected 1"),
    (lambda s: s.pop("model.code_head.weight"), "not an Ostris MGIT checkpoint"),
    (lambda s: s.pop("model.code_groups"), "code_groups"),
    (lambda s: s.update({"model.code_levels": torch.tensor([4, 5, 3])}), "image tokenizer writes"),
    (lambda s: s.update({"model.code_levels": torch.tensor([4, 3, 4])}), "do not fit together"),
    (lambda s: s.update({"model.language_model.norm.weight": torch.ones(tiny.DIM).half()}), "low-precision"),
])
def test_a_file_that_does_not_fit_is_refused(file, tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        LD.load_transformer_file(broken(file, tmp_path, change), "cpu", "none")


def test_fp16_is_refused_and_so_is_a_file_that_is_no_safetensors(file, tmp_path):
    with pytest.raises(ValueError, match="overflow"):
        LD.load_transformer_file(file, "cpu", "none", dtype=torch.float16)
    junk = tmp_path / "junk.safetensors"
    junk.write_bytes(b"no")
    with pytest.raises(ValueError, match="not a .safetensors"):
        LD.load_transformer_file(junk, "cpu", "none")
    assert not LD.is_mgit_file(junk) and not LD.is_mgit_file(tmp_path / "absent.safetensors")


def test_the_fingerprint_follows_the_encoder_half_alone(file, tmp_path):
    first = LD.tokenizer_fingerprint(file)
    assert len(first) == 12 and int(first, 16) >= 0

    def scaled(key):
        return lambda s: s.update({key: s[key] * 2})

    for key, same in (("tokenizer_di.decoder.proj_out.weight", True), ("model.code_in.weight", True),
                      ("tokenizer_di.tae.decoder.1.weight", True), ("tokenizer_di.encoder.proj_in.weight", False),
                      ("tokenizer_di.tae.encoder.0.weight", False), ("tokenizer_di.quantizer._levels", False)):
        out = broken(file, tmp_path, scaled(key))
        LD._FINGERPRINTS.clear()  # (two writes within one tick of the file clock would share a cache entry)
        assert (LD.tokenizer_fingerprint(out) == first) is same, key
    with pytest.raises(ValueError, match="no image tokenizer"):
        LD.tokenizer_fingerprint(broken(file, tmp_path, lambda s: [s.pop(k) for k in list(s) if "tokenizer" in k]))


def test_features_path():
    assert LD.features_path("a/b_di16.safetensors") == Path("a/b_di16_feat.safetensors")
    assert LD.features_path(Path("a/b_di16_flip.safetensors")).name == "b_di16_flip_feat.safetensors"


def test_auto_quant_follows_the_memory(monkeypatch):
    from rulztrainer.flux3 import loading as flux3_loading

    assert LD.resolve_quant("nvfp4", "cpu") == "nvfp4"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert LD.resolve_quant("auto", "cpu") == "none"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    gb = {"cuda:0": 12, "cuda:1": 16}  # (int8 peaks at 12.2 GB: a 12 GB card needs nvfp4)
    monkeypatch.setattr(flux3_loading, "_gpu_gb", lambda d: gb[str(d)])
    assert LD.resolve_quant("auto", "cuda:0") == "nvfp4" and LD.resolve_quant("auto", "cuda:1") == "int8_convrot"
    assert LD.resolve_quant("auto", ["cuda:0", "cuda:1"]) == "none" and LD.resolve_quant("auto", "cpu") == "nvfp4"


# ---------------------------------------------------------------- text

TEMPLATE = ("{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")


@pytest.fixture
def tokenizer_folder(tmp_path):
    """A word-level tokenizer with a chat template, of fewer tokens than the tiny table has rows."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = ["<unk>", "user", "assistant", "\n", " "] + [f"w{i}" for i in range(20)]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"\s"), "isolated")
    tok.decoder = decoders.Fuse()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>",
                                   additional_special_tokens=["<|im_start|>", "<|im_end|>", LD.BOI_TOKEN])
    fast.chat_template = TEMPLATE
    fast.save_pretrained(str(tmp_path / "tokenizer"))
    return tmp_path / "tokenizer"


def test_a_prompt_becomes_the_rows_of_the_token_table(file, tokenizer_folder):
    """(the tokenizer/ folder beside the checkpoint is found)"""
    encoder, tokenizer = LD.get_text_encoder(config(transformer_file=str(file)), None)
    assert encoder.get_input_embeddings().weight.device.type == "cpu"
    text = LD.prompt_text(tokenizer, "w1 w2")
    assert text == "<|im_start|>user\nw1 w2<|im_end|>\n<|im_start|>assistant\n<|boi_token|>"
    ids = tokenizer.encode(text, add_special_tokens=False)
    assert tokenizer.unk_token_id not in ids and ids[-1] == tokenizer.convert_tokens_to_ids(LD.BOI_TOKEN)
    rows = LD.encode_prompts(encoder, tokenizer, ["w1 w2", ""])
    table = tiny.state(torch.bfloat16)[LD.EMBED_KEY]
    assert rows[0].dtype == torch.bfloat16 and torch.equal(rows[0], table[torch.tensor(ids)])
    assert len(rows[1]) == len(rows[0]) - 3
    assert torch.equal(LD.encode_prompt(encoder, tokenizer, "w1 w2"), rows[0])
    embeds, mask = LD.pad_embeds(rows)
    assert embeds.shape == (2, len(rows[0]), tiny.DIM) and mask.sum(1).tolist() == [len(r) for r in rows]
    assert mask[1].tolist() == sorted(mask[1].tolist(), reverse=True)  # right padded


def test_a_prompt_is_cut_at_256_of_its_own_tokens(file, tokenizer_folder):
    tokenizer = LD.get_tokenizer(config(tokenizer_path=str(tokenizer_folder)))
    frame = len(LD.prompt_tokens(tokenizer, "")[1])
    long = " ".join(f"w{i % 20}" for i in range(400))  # 799 tokens
    for limit, kept in ((512, 256), (256, 256), (9, 9)):
        text, offsets, dropped, length = LD.prompt_tokens(tokenizer, long, limit)
        assert (dropped, length) == (0, frame + kept) and len(offsets) == length
        assert text.endswith("<|im_start|>assistant\n<|boi_token|>") and text[slice(*offsets[-1])] == LD.BOI_TOKEN
    short = LD.prompt_tokens(tokenizer, "w3 w4")
    assert [short[0][a:b] for a, b in short[1]][3:6] == ["w3", " ", "w4"]


def test_a_tokenizer_without_the_image_token_is_refused(file, tokenizer_folder):
    for name in ("tokenizer.json", "tokenizer_config.json"):
        p = tokenizer_folder / name
        p.write_text(p.read_text(encoding="utf-8").replace("<|boi_token|>", "<|another|>"), encoding="utf-8")
    with pytest.raises(ValueError, match="boi_token"):
        LD.get_tokenizer(config(transformer_file=str(file)))
    with pytest.raises(FileNotFoundError, match="holds no tokenizer"):
        LD.get_tokenizer(config(tokenizer_path=str(file.parent / "nowhere")))


# ---------------------------------------------------------------- another release of the checkpoint


def _config(path, tmp_path, **kw):
    from rulztrainer.config import TrainConfig

    return TrainConfig(model_arch="ostris_mgit", model_source="files", transformer_file=str(path),
                       dataset_dir=str(tmp_path), models_dir=str(tmp_path / "models"), **kw)


def test_prompts_cached_with_another_word_table_are_not_read(file, tmp_path):
    from rulztrainer.dataset import text_cache_path

    other = broken(file, tmp_path, lambda s: s.update({LD.EMBED_KEY: s[LD.EMBED_KEY] + 0.5}))
    same = tmp_path / "a_copy.safetensors"
    same.write_bytes(Path(file).read_bytes())
    mine = text_cache_path(_config(file, tmp_path), "a cat")
    assert mine != text_cache_path(_config(other, tmp_path), "a cat")
    assert mine == text_cache_path(_config(same, tmp_path), "a cat")  # the table counts, not the file's name
    gone = text_cache_path(_config(tmp_path / "not_here.safetensors", tmp_path), "a cat")
    assert "ostris_mgit_wo_r" in gone.name and gone != mine


def test_a_sampling_model_of_another_release_is_refused(file, tmp_path):
    from rulztrainer.archs import get_arch

    cfg = _config(file, tmp_path)
    arch = get_arch(cfg)
    blocks = broken(file, tmp_path, lambda s: s.update({k: v + 0.1 for k, v in s.items() if ".layers.0.mlp." in k}))
    arch.check_sample_model(cfg, str(blocks))  # other blocks alone: the same words and the same codes
    arch.check_sample_model(cfg, "ostris/not_downloaded")
    words = broken(file, tmp_path, lambda s: s.update({LD.EMBED_KEY: s[LD.EMBED_KEY] + 0.5}))
    with pytest.raises(ValueError, match="another word table"):
        arch.check_sample_model(cfg, str(words))
    with pytest.raises(ValueError, match="another word table"):  # the route every sampling model is loaded by
        from rulztrainer import lora_merge

        lora_merge.load_sample(arch, cfg, str(words), "cpu", "none", cfg.models_dir)
    codes = broken(file, tmp_path, lambda s: s.update(
        {k: v + 0.1 for k, v in s.items() if k.startswith("tokenizer_di.encoder.") and v.is_floating_point()}))
    with pytest.raises(ValueError, match="another image tokenizer"):
        arch.check_sample_model(cfg, str(codes))
