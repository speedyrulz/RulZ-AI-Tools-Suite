"""Anima's loaders (rulztrainer/anima/single_file.py, loading.py) and sampler (sampler.py): the file readers and their
refusals, the adapter's fingerprint, building the DiT from a file, the text encoder + adapter path with tiny models and
real (tiny) fast tokenizers, and the Euler sampler. CPU only, no real weights, no network."""
import json
import os
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import config as C  # noqa: E402
from rulztrainer.anima import loading as L  # noqa: E402
from rulztrainer.anima import model as M  # noqa: E402
from rulztrainer.anima import sampler as S  # noqa: E402
from rulztrainer.anima import single_file as SF  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures"
TINY = dict(model_channels=48, num_blocks=2, num_heads=2, crossattn_emb_channels=16, adaln_lora_dim=8, max_img_h=64,
            max_img_w=64, max_frames=8, adapter_source_dim=12, adapter_model_dim=16, adapter_heads=2, adapter_layers=1,
            adapter_vocab=40)
TINY_QWEN = dict(vocab_size=64, hidden_size=12, intermediate_size=24, num_hidden_layers=2, num_attention_heads=2,
                 num_key_value_heads=1, head_dim=6, max_position_embeddings=128)


def _tiny_model(seed=0, **kw):
    torch.manual_seed(seed)
    m = M.AnimaTransformer(**{**TINY, **kw})
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape) * 0.1 + (1.0 if p.ndim == 1 else 0.0))
    return m.eval()


def _bf16_state(model, prefix="net.", edit=None):
    state = {prefix + k: v.detach().to(torch.bfloat16).contiguous().clone() for k, v in model.state_dict().items()}
    for k, fn in (edit or {}).items():
        state[prefix + k] = fn(state[prefix + k])
    return state


def _write(tmp_path, name, model=None, prefix="net.", edit=None, extra=None):
    path = tmp_path / name
    state = _bf16_state(model or _tiny_model(), prefix, edit)
    state.update(extra or {})
    save_file(state, str(path))
    return path


# ---------------------------------------------------------------- single_file: refusals and headers


def test_prefixes():
    assert SF.strip_prefix("net.blocks.0.x") == "blocks.0.x"
    assert SF.strip_prefix("model.diffusion_model.blocks.0.x") == "blocks.0.x"
    assert SF.strip_prefix("diffusion_model.blocks.0.x") == "blocks.0.x"
    assert SF.strip_prefix("blocks.0.x") == "blocks.0.x"


@pytest.mark.parametrize("name,blocks", [("anima_base_v1.0", 28), ("anima_turbo_v1.2", 28),
                                         ("anima_29b_preview_v1", 40)])
def test_block_count_of_file_from_a_synthetic_file_with_the_real_names(tmp_path, name, blocks):
    header = json.loads((FIX / "anima" / f"{name}_header.json").read_text(encoding="utf-8"))["tensors"]
    path = tmp_path / f"{name}.safetensors"
    save_file({k: torch.zeros(1, dtype=torch.bfloat16) for k in header}, str(path))
    assert SF.block_count_of_file(path) == blocks
    assert SF.is_anima_file(path)
    assert len(SF.read_header(path)) == len(header)
    assert SF.header_keys(path)[0] == SF.strip_prefix(next(iter(SF.read_header(path))))


def test_fp8_gguf_and_foreign_files_are_refused(tmp_path):
    state = _bf16_state(_tiny_model())
    fp8 = dict(state)
    k = "net.blocks.0.mlp.layer1.weight"
    fp8[k] = state[k].to(torch.float32).to(torch.float8_e4m3fn)
    path = tmp_path / "fp8.safetensors"
    save_file(fp8, str(path))
    with pytest.raises(ValueError, match="bf16 file"):
        SF.load_state(path)
    with pytest.raises(ValueError, match="fp8"):
        SF.load_adapter_state(path)
    gguf = tmp_path / "anima-q4.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 64)
    with pytest.raises(ValueError, match="GGUF"):
        SF.load_state(gguf)
    with pytest.raises(ValueError, match="GGUF"):
        SF.adapter_fingerprint(gguf)
    junk = tmp_path / "junk.safetensors"
    junk.write_bytes(b"not a safetensors file at all, just text")
    with pytest.raises(ValueError, match="not a .safetensors"):
        SF.load_state(junk)
    ckpt = tmp_path / "anima.ckpt"
    ckpt.write_bytes(b"\x80\x04" + b"\x00" * 64)
    with pytest.raises(ValueError, match="not a .safetensors"):
        SF.read_header(ckpt)
    other = tmp_path / "other.safetensors"
    save_file({"model.layers.0.weight": torch.zeros(2, 2)}, str(other))
    with pytest.raises(ValueError, match="not an Anima"):
        SF.load_state(other)
    assert not SF.is_anima_file(other) and not SF.is_anima_file(tmp_path / "missing.safetensors")


def test_load_state_strips_either_prefix_and_drops_the_rope_constants(tmp_path):
    model = _tiny_model()
    constants = {"model.diffusion_model.pos_embedder.seq": torch.arange(4.0),
                 "model.diffusion_model.pos_embedder.dim_spatial_range": torch.zeros(2)}
    a = SF.load_state(_write(tmp_path, "a.safetensors", model, "net."))
    b = SF.load_state(_write(tmp_path, "b.safetensors", model, "model.diffusion_model.", extra=constants))
    c = SF.load_state(_write(tmp_path, "c.safetensors", model, "diffusion_model."), dtype=torch.float32)
    assert set(a) == set(b) == set(c) == set(model.state_dict())
    assert a["blocks.0.mlp.layer1.weight"].dtype == torch.bfloat16 and c["blocks.0.mlp.layer1.weight"].dtype == torch.float32
    assert SF.load_state(_write(tmp_path, "d.safetensors", model), expected_keys=model.state_dict().keys())
    del a["blocks.0.mlp.layer1.weight"]
    with pytest.raises(ValueError, match="missing 1"):
        SF.check_keys(a, model.state_dict().keys())
    assert SF.check_keys(a, model.state_dict().keys(), strict=False)[0] == ["blocks.0.mlp.layer1.weight"]


def test_load_adapter_state_reads_only_the_adapter(tmp_path):
    model = _tiny_model()
    path = _write(tmp_path, "a.safetensors", model)
    state = SF.load_adapter_state(path)
    want = {k[len("llm_adapter."):] for k in model.state_dict() if k.startswith("llm_adapter.")}
    assert set(state) == want and "embed.weight" in state
    adapter = M.build_adapter(TINY)
    adapter.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
    only = tmp_path / "no_adapter.safetensors"
    save_file({"net.blocks.0.mlp.layer1.weight": torch.zeros(2, 2)}, str(only))
    with pytest.raises(ValueError, match="llm_adapter"):
        SF.load_adapter_state(only)


# ---------------------------------------------------------------- the adapter fingerprint


def test_fingerprint_is_the_same_across_prefixes_and_ignores_the_rest(tmp_path):
    model = _tiny_model()
    a = _write(tmp_path, "net.safetensors", model, "net.")
    b = _write(tmp_path, "md.safetensors", model, "model.diffusion_model.")
    c = _write(tmp_path, "other_blocks.safetensors", model, "net.",
               edit={"blocks.0.mlp.layer1.weight": lambda t: t + 1})  # not the adapter: the same fingerprint
    fa = SF.adapter_fingerprint(a)
    assert fa == SF.adapter_fingerprint(b) == SF.adapter_fingerprint(c)
    assert len(fa) == SF.FINGERPRINT_CHARS and all(ch in "0123456789abcdef" for ch in fa)


def test_fingerprint_changes_with_one_adapter_byte_dtype_or_shape(tmp_path):
    model = _tiny_model()
    base = SF.adapter_fingerprint(_write(tmp_path, "a.safetensors", model))

    def poke(t):
        t = t.clone()
        t.view(torch.int16).view(-1)[0] ^= 1  # one bit of one stored bf16 value
        return t

    one = SF.adapter_fingerprint(_write(tmp_path, "one.safetensors", model,
                                        edit={"llm_adapter.blocks.0.mlp.0.weight": poke}))
    assert one != base
    renamed = SF.adapter_fingerprint(_write(tmp_path, "dtype.safetensors", model,
                                            edit={"llm_adapter.norm.weight": lambda t: t.float()}))
    assert renamed != base and renamed != one
    reshaped = SF.adapter_fingerprint(_write(tmp_path, "shape.safetensors", model,
                                             edit={"llm_adapter.norm.weight": lambda t: t.reshape(1, -1)}))
    assert reshaped != base


def test_fingerprint_is_cached_by_path_size_and_mtime(tmp_path, monkeypatch):
    path = _write(tmp_path, "a.safetensors", _tiny_model())
    calls = []
    real = SF._read_header
    monkeypatch.setattr(SF, "_read_header", lambda p: (calls.append(p), real(p))[1])
    first = SF.adapter_fingerprint(path)
    assert SF.adapter_fingerprint(path) == SF.adapter_fingerprint(str(path)) == first
    assert len(calls) == 1
    other = _write(tmp_path, "b.safetensors", _tiny_model(seed=9))  # the same size, other bytes
    assert SF.adapter_fingerprint(other) != first and len(calls) == 2
    # the file rewritten in place (same path and size, a later modified time) is hashed again
    _write(tmp_path, "a.safetensors", _tiny_model(seed=9))
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    assert SF.adapter_fingerprint(path) == SF.adapter_fingerprint(other) != first


def test_fingerprint_reads_a_hugging_face_cache_link(tmp_path, monkeypatch):
    """The Hugging Face cache keeps the file as blobs/<sha256> (no .safetensors ending) and the snapshot's
    anima-base-v1.0.safetensors as a link to it: on a rented Linux machine the fingerprint refused the blob's name, so
    both Anima runs stopped before training (2026-12-07). The link and the blob share one cache entry."""
    blob = _write(tmp_path, "blob.safetensors", _tiny_model())
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    target = blobs / "4382bf9d5d21eb34262f5136ea9c6de49b3209b71a6fc9581e20460934dcddec"
    blob.rename(target)
    link = tmp_path / "snapshots" / "1bb9a04f" / "anima-base-v1.0.safetensors"
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("this account cannot make symbolic links (Windows without Developer Mode)")
    want = SF.adapter_fingerprint(_write(tmp_path, "plain.safetensors", _tiny_model()))
    calls = []
    real = SF._read_header
    monkeypatch.setattr(SF, "_read_header", lambda p: (calls.append(p), real(p))[1])
    assert SF.adapter_fingerprint(link) == want
    assert SF.adapter_fingerprint(link) == want and len(calls) == 1
    assert set(SF.load_adapter_state(link)) and SF.is_anima_file(link)
    with pytest.raises(ValueError, match="not a .safetensors"):
        SF.read_header(target)  # the blob under its own name is still refused


def test_fingerprint_of_a_file_without_an_adapter(tmp_path):
    path = tmp_path / "x.safetensors"
    save_file({"net.blocks.0.mlp.layer1.weight": torch.zeros(2, 2)}, str(path))
    with pytest.raises(ValueError, match="llm_adapter"):
        SF.adapter_fingerprint(path)


# ---------------------------------------------------------------- building the DiT from a file


def test_config_from_state_recovers_the_options(tmp_path):
    state = SF.load_state(_write(tmp_path, "a.safetensors", _tiny_model()), torch.float32)
    cfg = L.config_from_state(state)
    for k, v in cfg.items():
        assert TINY.get(k, v) == v, k
    assert cfg["num_blocks"] == 2 and cfg["in_channels"] == 16 and cfg["mlp_ratio"] == 4.0


@pytest.mark.parametrize("name,blocks", [("anima_base_v1.0", 28), ("anima_turbo_v1.2", 28),
                                         ("anima_29b_preview_v1", 40)])
def test_config_from_the_real_shapes(name, blocks):
    """The released files' real tensor shapes (meta tensors made from the header fixtures) give the released config."""
    header = json.loads((FIX / "anima" / f"{name}_header.json").read_text(encoding="utf-8"))["tensors"]
    state = {SF.strip_prefix(k): torch.empty(v["shape"], device="meta") for k, v in header.items()
             if "pos_embedder." not in k}
    cfg = L.config_from_state(state)
    assert cfg["num_blocks"] == blocks and cfg["model_channels"] == 2048 and cfg["num_heads"] == 16
    assert cfg["adapter_layers"] == 6 and cfg["adapter_vocab"] == 32128 and cfg["adapter_heads"] == 16
    assert cfg["adapter_source_dim"] == cfg["adapter_model_dim"] == cfg["crossattn_emb_channels"] == 1024
    assert cfg["adaln_lora_dim"] == 256 and cfg["in_channels"] == 16 and cfg["mlp_ratio"] == 4.0
    for k, v in M.ANIMA_CONFIG.items():  # everything it reads equals the released config (the block count aside)
        assert cfg.get(k, v) == (blocks if k == "num_blocks" else v), k
    with torch.device("meta"):
        assert set(M.AnimaTransformer(**cfg).state_dict()) == set(state)


def test_load_transformer_file_matches_the_model_it_was_saved_from(tmp_path):
    model = _tiny_model().to(torch.bfloat16).float()  # the bf16 rounding the file stores
    for name, distilled in (("anima-base-v1.0.safetensors", False), ("anima-turbo-v1.2b.safetensors", True)):
        path = _write(tmp_path, name, model, "net." if not distilled else "model.diffusion_model.")
        loaded = L.load_transformer_file(path, "cpu", "none", dtype=torch.float32)
        assert loaded.is_distilled is distilled and not loaded.training
        assert not any(p.requires_grad for p in loaded.parameters())
        assert loaded.config["num_blocks"] == 2 and loaded.latent_channels == 64
        g = torch.Generator().manual_seed(1)
        hidden, ctx = torch.randn(2, 64, 3, 4, generator=g), torch.randn(2, 7, 16, generator=g)
        with torch.no_grad():
            assert torch.equal(loaded(hidden, 450.0, ctx), model(hidden, 450.0, ctx))


def test_a_file_with_the_wrong_keys_is_refused_with_the_difference(tmp_path):
    state = _bf16_state(_tiny_model())
    del state["net.blocks.1.cross_attn.k_proj.weight"]
    state["net.blocks.1.extra.weight"] = torch.zeros(2, 2, dtype=torch.bfloat16)
    path = tmp_path / "bad.safetensors"
    save_file(state, str(path))
    with pytest.raises(ValueError, match="missing 1.*unexpected 1"):
        L.load_transformer_file(path, "cpu", "none")


def test_find_dit_and_load_any_transformer(tmp_path):
    model = _tiny_model()
    folder = tmp_path / "anima" / "split_files" / "diffusion_models"
    folder.mkdir(parents=True)
    _write(folder, "anima-turbo-v1.2.safetensors", model)
    _write(folder, "anima-base-v1.0.safetensors", model)
    assert L._find_dit(tmp_path / "anima").name == "anima-base-v1.0.safetensors"
    loaded = L.load_any_transformer(str(tmp_path / "anima"), "cpu", "none")
    assert loaded.is_distilled is False
    assert L.load_any_transformer(str(folder / "anima-turbo-v1.2.safetensors"), "cpu", "none").is_distilled
    with pytest.raises(FileNotFoundError):
        L._find_dit(tmp_path / "empty")


def test_resolve_for_config_and_file_lookup(tmp_path):
    files = {f: str(tmp_path / f"{f}.safetensors") for f in L.HF_FILES}
    cfg = C.TrainConfig(model_arch="moss_image", model_source="files", **files)
    assert L.resolve_for_config(cfg) is None
    with pytest.raises(FileNotFoundError):
        L._file_for(cfg, None, "transformer_file", "diffusion model")
    cfg2 = C.TrainConfig(model_arch="moss_image", model_source="files")
    with pytest.raises(ValueError, match="No diffusion model file"):
        L._file_for(cfg2, None, "transformer_file", "diffusion model")
    root = tmp_path / "repo"
    for rel in L.HF_FILES.values():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"x")
    assert L._file_for(cfg2, root, "vae_file", "VAE") == root / L.HF_FILES["vae_file"]
    assert L.resolve_model_dir(str(root)) == root.resolve()
    with pytest.raises(FileNotFoundError, match="split_files"):
        L._file_for(cfg2, tmp_path, "vae_file", "VAE")


def test_constants():
    assert L.MAX_TOKENS == 512 and L.HELPER_REPO == "circlestone-labs/Anima-Base-v1.0-Diffusers"
    assert L.QWEN_PAD == 151643 and L.T5_EOS == 1  # an empty caption: Qwen's <|endoftext|>, T5's </s>
    assert L.QWEN3_06B["rope_theta"] == 1000000.0 and L.QWEN3_06B["num_hidden_layers"] == 28
    from transformers import Qwen3Config

    assert Qwen3Config(**L.QWEN3_06B).rope_parameters["rope_theta"] == 1000000.0
    assert L.pad_embeds.__module__ and callable(L.encode_images) and callable(L.decode_latents)


def test_pad_embeds():
    rows = [torch.ones(3, 8), torch.ones(5, 8) * 2]
    e, m = L.pad_embeds(rows)
    assert e.shape == (2, 5, 8) and m.dtype == torch.bool and m.sum(1).tolist() == [3, 5]
    assert torch.all(e[0, 3:] == 0)


# ---------------------------------------------------------------- tokenizers and the text encoder


def _word_tokenizer(eos: bool):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2, "red": 3, "hair": 4, "blue": 5, "eyes": 6, "a": 7, "girl": 8, ",": 9}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    if eos:
        tok.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    return tok, PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="</s>", pad_token="<pad>", unk_token="<unk>")


def _helper_dir(tmp_path):
    root = tmp_path / "helper"
    (root / "t5_tokenizer").mkdir(parents=True)
    _word_tokenizer(True)[0].save(str(root / "t5_tokenizer" / "tokenizer.json"))
    _word_tokenizer(False)[1].save_pretrained(str(root / "tokenizer"))
    return root


def test_prompt_tokens_gives_the_t5_offsets_with_the_eos(tmp_path):
    t5 = L.load_t5_tokenizer(_helper_dir(tmp_path))
    text, offsets, drop, n = L.prompt_tokens(t5, "red hair, blue eyes")
    assert text == "red hair, blue eyes" and drop == 0
    assert offsets == [(0, 3), (4, 8), (8, 9), (10, 14), (15, 19), (0, 0)] and n == 6  # the </s> has no span
    from rulztrainer.alignment import token_positions

    assert token_positions(text, offsets, ["blue eyes"], drop) == [3, 4]
    assert L.prompt_tokens(t5, "")[1:] == ([(0, 0)], 0, 1)
    long = " ".join(["red"] * 600)
    assert L.prompt_tokens(t5, long, 99)[3] == 512  # cut at 512 (the </s> kept), whatever max_length says


def test_helper_dir_and_tokenizer_loading(tmp_path):
    root = _helper_dir(tmp_path)
    assert L.resolve_helper_dir(str(root)) == root
    with pytest.raises(FileNotFoundError, match="t5_tokenizer"):
        L.resolve_helper_dir(str(tmp_path))
    t5, qwen = L.load_t5_tokenizer(root), L.load_qwen_tokenizer(root)
    assert t5("red hair").input_ids == [3, 4, 1]  # the </s> comes from the post-processor
    assert qwen("red hair", add_special_tokens=False).input_ids == [3, 4]
    cfg = C.TrainConfig(model_arch="moss_image", tokenizer_path=str(root))
    assert L.get_tokenizer(cfg, None)("a girl").input_ids == [7, 8, 1]


@pytest.fixture
def tiny_ids(monkeypatch):
    """The stand-in Qwen has 64 token ids: its <|endoftext|> is 0, not 151643 (the constant keeps the real one)."""
    monkeypatch.setattr(L, "QWEN_PAD", 0)


def _tiny_text_encoder(tmp_path, with_files=False):
    from transformers import Qwen3Config, Qwen3Model

    torch.manual_seed(3)
    qwen = Qwen3Model(Qwen3Config(**TINY_QWEN, rope_theta=1e6)).eval()
    model = _tiny_model(seed=4)
    adapter = M.build_adapter(TINY).to(torch.bfloat16)
    adapter.load_state_dict({k: v.to(torch.bfloat16) for k, v in SF.load_adapter_state(
        _write(tmp_path, "dit.safetensors", model)).items()})
    helper = _helper_dir(tmp_path)
    te = L.AnimaTextEncoder(qwen, adapter.float(), L.load_qwen_tokenizer(helper), L.load_t5_tokenizer(helper), "tiny")
    return te, qwen, model


def test_build_qwen3_from_a_files_tensors(tmp_path):
    from transformers import Qwen3Config, Qwen3Model

    torch.manual_seed(1)
    ref = Qwen3Model(Qwen3Config(**TINY_QWEN, rope_theta=1e6)).eval()
    state = {"model." + k: v.clone() for k, v in ref.state_dict().items()}
    state["lm_head.weight"] = torch.zeros(64, 12)
    built = L.build_qwen3(state, TINY_QWEN)
    assert not state and all(p.dtype == torch.float32 and not p.requires_grad for p in built.parameters())
    ids = torch.tensor([[3, 4, 5, 6, 7]])
    with torch.no_grad():
        assert torch.allclose(built(input_ids=ids).last_hidden_state, ref(input_ids=ids).last_hidden_state, atol=1e-6)
    with pytest.raises(ValueError, match="does not match"):
        L.build_qwen3({"model.embed_tokens.weight": torch.zeros(64, 12)}, TINY_QWEN)


def test_encode_prompts_gives_one_adapter_row_per_t5_token(tmp_path, tiny_ids):
    te, qwen, model = _tiny_text_encoder(tmp_path)
    t5 = te.t5_tokenizer
    rows = L.encode_prompts(te, t5, ["red hair, blue eyes", "a girl"], max_length=77)
    assert [tuple(r.shape) for r in rows] == [(6, 16), (3, 16)]  # the T5 tokens + </s> of each caption
    assert all(r.dtype == torch.bfloat16 and r.device.type == "cpu" and r.is_contiguous() for r in rows)
    assert L.encode_prompt(te, t5, "a girl").shape == (3, 16)
    # the path by hand: Qwen3's last hidden state of the raw ids, the adapter on it and the T5 ids
    q_ids = te.qwen_tokenizer("red hair, blue eyes", add_special_tokens=False).input_ids
    with torch.no_grad():
        hidden = qwen(input_ids=torch.tensor([q_ids])).last_hidden_state.bfloat16().float()
        want = M.adapter_context(te.adapter, hidden, None, torch.tensor([t5("red hair, blue eyes").input_ids]))[0]
    assert torch.allclose(rows[0].float(), want.bfloat16().float(), atol=2e-2)
    assert rows[0].abs().sum() > 0


def test_encode_prompts_does_not_depend_on_the_batch(tmp_path, tiny_ids):
    te, _, _ = _tiny_text_encoder(tmp_path)
    t5 = te.t5_tokenizer
    prompts = ["red hair, blue eyes, a girl", "a girl", "blue"]
    together = L.encode_prompts(te, t5, prompts)
    for p, row in zip(prompts, together):
        alone = L.encode_prompt(te, t5, p)
        assert alone.shape == row.shape and torch.allclose(alone.float(), row.float(), atol=2e-2)


def test_empty_prompt_and_the_512_cap(tmp_path, tiny_ids):
    te, _, _ = _tiny_text_encoder(tmp_path)
    t5 = te.t5_tokenizer
    empty = L.encode_prompt(te, t5, "")
    assert empty.shape == (1, 16)  # [QWEN_PAD] and [</s>] alone, as ComfyUI feeds an empty caption
    long = L.encode_prompt(te, t5, " ".join(["red hair"] * 400), max_length=77)
    assert long.shape == (512, 16)  # cut at 512 rows, not at max_length
    assert L.encode_prompt(te, None, "a girl").shape == (3, 16)  # no tokenizer given: the encoder's own T5


def test_the_whole_text_encoder_from_files(tmp_path, monkeypatch, tiny_ids):
    """load_text_encoder_file: Qwen3 from its file, the adapter from the DiT file, the tokenizers from the helper folder,
    and the fingerprint of the DiT file; on tiny stand-in sizes."""
    from transformers import Qwen3Config, Qwen3Model

    monkeypatch.setattr(L, "QWEN3_06B", {**L.QWEN3_06B, **TINY_QWEN})
    monkeypatch.setattr(M, "ANIMA_CONFIG", {**M.ANIMA_CONFIG, **TINY})
    torch.manual_seed(5)
    ref = Qwen3Model(Qwen3Config(**TINY_QWEN, rope_theta=1e6)).eval()
    te_state = {"model." + k: v.clone() for k, v in ref.state_dict().items()}
    te_state["lm_head.weight"] = torch.zeros(64, 12)
    te_path = tmp_path / "qwen_3_06b_base.safetensors"
    save_file(te_state, str(te_path))
    dit = _write(tmp_path, "anima-base-v1.0.safetensors", _tiny_model(seed=6))
    helper = _helper_dir(tmp_path)
    te = L.load_text_encoder_file(te_path, dit, "cpu", "int8", str(helper))
    assert te.fingerprint == SF.adapter_fingerprint(dit)
    # on the CPU the adapter runs in fp32 (bf16 matmuls die on some CPUs), on the file's bf16 values
    assert next(te.model.parameters()).dtype == torch.float32 and next(te.adapter.parameters()).dtype == torch.float32
    assert torch.equal(te.adapter.out_proj.weight, te.adapter.out_proj.weight.bfloat16().float())
    assert not any(p.requires_grad for p in te.parameters())
    rows = L.encode_prompts(te, te.t5_tokenizer, ["red hair, blue eyes"])
    assert rows[0].shape == (6, 16) and torch.isfinite(rows[0].float()).all()
    with torch.no_grad():  # it is Qwen3's real output: the stand-in reference gives the same context
        q = ref(input_ids=torch.tensor([te.qwen_tokenizer("red hair, blue eyes", add_special_tokens=False).input_ids]))
        want = M.adapter_context(te.adapter, q.last_hidden_state.bfloat16(), None,
                                 torch.tensor([te.t5_tokenizer("red hair, blue eyes").input_ids]))[0]
    assert torch.allclose(rows[0].float(), want.float(), atol=2e-2)
    te.to("meta")  # what the trainer's unload_model does: both modules go
    assert next(te.adapter.parameters()).device.type == "meta"
    monkeypatch.undo()
    with pytest.raises(ValueError, match="not Qwen3 0.6B"):
        L.load_text_encoder_file(te_path, dit, "cpu", "auto", str(helper))


# ---------------------------------------------------------------- the sampler


def test_sigmas():
    s = S.anima_sigmas(4)
    assert s.shape == (5,) and s.dtype == torch.float32
    assert torch.allclose(s, torch.tensor([1.0, 0.9, 0.75, 0.5, 0.0]))
    assert torch.allclose(S.anima_sigmas(4, 1.0), torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0]))
    assert S.anima_sigmas(30)[0] == 1.0 and S.anima_sigmas(30)[-1] == 0.0 and S.SHIFT == 3.0
    assert torch.all(S.anima_sigmas(30)[1:] < S.anima_sigmas(30)[:-1])


def test_initial_noise_is_the_seeds_and_in_the_house_layout():
    n = S.initial_noise(5, 128, 64)  # 64 x 128 px: latents 8 x 16, patches 4 x 8
    assert n.shape == (1, 64, 4, 8) and n.dtype == torch.float32
    g = torch.Generator("cpu").manual_seed(5)
    raw = torch.randn((1, 16, 1, 8, 16), generator=g, dtype=torch.float32)  # Fizgig's initial_noise
    assert torch.equal(M.unpatchify(n), raw[:, :, 0])
    assert torch.equal(n, S.initial_noise(5, 128, 64)) and not torch.equal(n, S.initial_noise(6, 128, 64))


class _Fake:
    """Predicts the exact velocity of a known x0: v = (x - x0) / sigma, reading sigma as t / 1000."""
    latent_channels = 64

    def __init__(self, x0, distilled=False):
        self.x0, self.calls, self.is_distilled = x0, [], distilled

    def __call__(self, x, t, embeds, mask):
        self.calls.append((float(t), embeds.shape[0]))
        sigma = float(t) / 1000.0
        return ((x.float() - self.x0) / sigma).to(x.dtype)


def _embeds(n=5):
    return torch.randn(1, n, 1024), torch.ones(1, n, dtype=torch.bool)


def test_sample_follows_the_velocity_to_x0():
    """x_t = (1 - sigma) x0 + sigma noise with the model predicting noise - x0: Euler on the sigmas lands on x0. This pins
    the convention the facade is built to (time = sigma, output = velocity)."""
    x0 = torch.randn(1, 64, 2, 3)
    fake = _Fake(x0)
    e, m = _embeds()
    out = S.sample(fake, e, m, e, m, width=48, height=32, steps=6, cfg=1.0, seed=3, device="cpu")
    assert out.shape == (1, 64, 2, 3) and out.dtype == torch.float32
    # the bf16 the model is fed limits it: x0 recovered to bf16 precision
    assert torch.allclose(out, x0, atol=0.05)
    assert fake.calls[0][0] == 1000.0 and len(fake.calls) == 6


def test_sample_is_deterministic_per_seed_and_passes_the_sigmas_times_1000():
    class Echo(_Fake):
        def __call__(self, x, t, embeds, mask):
            self.calls.append((float(t), embeds.shape[0]))
            return x * 0.1

    e, m = _embeds()
    a, b, c = (Echo(None) for _ in range(3))
    la = S.sample(a, e, m, None, None, width=64, height=64, steps=4, cfg=1.0, seed=1, device="cpu")
    lb = S.sample(b, e, m, None, None, width=64, height=64, steps=4, cfg=1.0, seed=1, device="cpu")
    lc = S.sample(c, e, m, None, None, width=64, height=64, steps=4, cfg=1.0, seed=2, device="cpu")
    assert torch.equal(la, lb) and not torch.equal(la, lc)
    assert [round(t, 3) for t, _ in a.calls] == [1000.0, 900.0, 750.0, 500.0]


def test_cfg_runs_one_pass_per_step_at_1_and_two_above():
    x0 = torch.zeros(1, 64, 2, 2)
    e, m = _embeds()
    ne, nm = _embeds(3)
    for cfg, per_step in ((1.0, 1), (4.5, 2)):
        fake = _Fake(x0)
        S.sample(fake, e, m, ne, nm, width=32, height=32, steps=5, cfg=cfg, device="cpu")
        assert len(fake.calls) == 5 * per_step
    distilled = _Fake(x0, distilled=True)  # Turbo: no guidance whatever cfg says
    S.sample(distilled, e, m, ne, nm, width=32, height=32, steps=5, cfg=4.5, device="cpu")
    assert len(distilled.calls) == 5


def test_cfg_formula_and_ignored_arguments():
    class Cond(_Fake):
        def __call__(self, x, t, embeds, mask):
            return torch.full_like(x, float(embeds.mean()))

    e = torch.full((1, 3, 1024), 2.0)
    ne = torch.full((1, 3, 1024), 0.5)
    m = torch.ones(1, 3, dtype=torch.bool)
    out = S.sample(Cond(None), e, m, ne, m, width=32, height=32, steps=1, cfg=3.0, shift=5.0, skip_layer=3,
                   frames=1, context_latents=None, device="cpu")
    noise = S.initial_noise(0, 32, 32)
    assert torch.allclose(out, noise + (0.0 - 1.0) * (0.5 + 3.0 * (2.0 - 0.5)), atol=1e-4)  # uncond + cfg * (cond - uncond)


def test_a_custom_schedule_and_progress():
    fake = _Fake(torch.zeros(1, 64, 2, 2))
    e, m = _embeds()
    seen = []
    S.sample(fake, e, m, None, None, width=32, height=32, steps=3, cfg=1.0, device="cpu",
             sigmas=[1.0, 0.5, 0.25], progress=lambda i, n: seen.append((i, n)))  # steps values: the 0 is appended
    assert [t for t, _ in fake.calls] == [1000.0, 500.0, 250.0] and seen == [(1, 3), (2, 3), (3, 3)]


def test_sample_with_the_real_facade_and_no_negative():
    """A guided sample without a negative uses the model's own adapter on an empty caption; shapes and finiteness."""
    model = _tiny_model()
    e, m = torch.randn(1, 6, 16), torch.ones(1, 6, dtype=torch.bool)
    out = S.sample(model, e, m, None, None, width=96, height=64, steps=2, cfg=4.5, seed=4, device="cpu")
    assert out.shape == (1, 64, 4, 6) and torch.isfinite(out).all()
    again = S.sample(model, e, m, None, None, width=96, height=64, steps=2, cfg=4.5, seed=4, device="cpu")
    assert torch.equal(out, again)
    assert model.anima_shift == 3.0 and S.model_shift(model) == 3.0
