"""rulzllm.model.load / quantize / prepared: loading rules, quantization and the prepared base. CPU, tiny models."""
from __future__ import annotations

import os

import pytest
import torch
from safetensors.torch import load_file, save_file

from test_model_common import LOG, MIN_DIM, hf_model, load_tiny, logits, maxdiff, memory_cfg, model_cfg, model_dir  # noqa: F401


def _qlinears(model):
    from rulzllm.common.quant import QuantLinear

    return {n: m for n, m in model.named_modules() if isinstance(m, QuantLinear)}


def test_load_bf16_info_and_frozen(model_dir, tiny_tokenizer):
    loaded = load_tiny(model_dir, "bf16")
    info = loaded.info
    assert (info.family, info.model_type, info.n_layers, info.hidden) == ("qwen3", "qwen3", 2, 64)
    assert info.vocab == len(tiny_tokenizer) and info.tied is False
    assert info.softcap is None and info.logit_scale == 1.0 and info.prepared_path is None
    m = loaded.model
    assert not m.training and not any(p.requires_grad for p in m.parameters())
    assert maxdiff(logits(m, torch.tensor([[1, 2, 3, 4]])), logits(hf_model(model_dir), torch.tensor([[1, 2, 3, 4]]))) == 0
    assert loaded.tokenizer.chat_template  # the folder's tokenizer came along


def test_load_refuses_a_missing_weight(model_dir):
    from rulzllm.model import LoadError

    f = model_dir / "model.safetensors"
    state = load_file(str(f))
    del state["model.layers.1.mlp.down_proj.weight"]
    save_file(state, str(f), metadata={"format": "pt"})
    with pytest.raises(LoadError, match=r"model\.layers\.1\.mlp\.down_proj\.weight"):
        load_tiny(model_dir, "bf16")


def test_assert_plain_flags_a_swapped_forward(model_dir):
    from rulzllm.model.seam import assert_plain, kernel_state

    m = load_tiny(model_dir, "bf16").model
    assert_plain(m)  # load checked it too
    m.model.layers[0].mlp.forward = lambda x: x  # what kernelize does: a per-instance forward
    assert kernel_state(m)["instance_forward_replaced"] == ["model.layers.0.mlp"]
    with pytest.raises(RuntimeError, match="not plain"):
        assert_plain(m)


@pytest.mark.parametrize("fmt,qfmt", [("int8", "int8"), ("4bit", "nvfp4")])
def test_quantize_decoder_linears_only(model_dir, fmt, qfmt):
    m = load_tiny(model_dir, fmt).model
    q = _qlinears(m)
    assert len(q) == 7 * 2 and all(n.startswith("model.layers.") for n in q)  # every decoder Linear
    assert {x.fmt for x in q.values()} == {qfmt}
    assert type(m.lm_head) is torch.nn.Linear and type(m.model.embed_tokens) is torch.nn.Embedding
    if qfmt == "nvfp4":
        assert all(x.nvfp4_matmul is False for x in q.values())  # storage only: both card generations
    else:
        assert all(x.int8_matmul and x.int8_backward == "bf16" for x in q.values())  # W8A8 on CUDA, exact backward


def test_expert_count_is_experts_only(tiny_tokenizer, caplog):
    """The 'fused expert tensors stay unquantized' warning counts routed-expert tensors only: linear attention's
    3-D conv1d.weight is not one, so a dense Qwen3.6 logs nothing."""
    import logging

    from rulzllm.model.quantize import expert_parameters, quantize_decoder

    from test_model_common import tiny_qwen36

    vocab = len(tiny_tokenizer)
    dense = tiny_qwen36(vocab, moe=False)
    assert any(n.endswith("conv1d.weight") for n, _ in dense.named_parameters())
    assert expert_parameters(dense) == []
    with caplog.at_level(logging.WARNING):
        assert quantize_decoder(dense, "int8", min_dim=MIN_DIM, log=LOG) > 0
    assert not [r for r in caplog.records if "expert" in r.getMessage()]
    moe = tiny_qwen36(vocab, moe=True)
    ex = expert_parameters(moe)
    assert sorted(ex) == sorted(f"model.layers.{i}.mlp.experts.{t}" for i in range(4)
                                for t in ("gate_up_proj", "down_proj"))


def test_default_min_dim_quantizes_nothing_small(model_dir):
    """RulZ AI Trainer's rule: a Linear whose smaller side is under 1024 stays unquantized."""
    m = load_tiny(model_dir, "int8", min_dim=1024).model
    assert _qlinears(m) == {}


@pytest.mark.parametrize("fmt", ["int8", "4bit"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prepared_base_round_trip(model_dir, monkeypatch, fmt, dtype):
    import importlib

    from rulzllm.model import prepared

    load_mod = importlib.import_module("rulzllm.model.load")  # the package attribute `load` is the function
    first = load_tiny(model_dir, fmt, dtype=dtype)
    folder = model_dir / ".rulz_prepared" / fmt
    assert first.info.prepared_path == str(folder)
    manifest = prepared.read_manifest(folder)
    assert manifest["format"] == prepared.FORMAT and manifest["base_format"] == fmt
    assert manifest["source"]["kind"] == "local" and "sha256" in manifest["source"]["shards"]["model.safetensors"]
    assert manifest["quant"]["sha256"] and manifest["min_dim"] == MIN_DIM
    assert len(manifest["quantized"]) == 14 and manifest["shards"]
    ids = torch.tensor([[5, 9, 2, 7, 3, 1, 8]])
    want = logits(first.model, ids)

    def no_original(*a, **k):
        raise AssertionError("the original weights were loaded although a prepared base exists")

    monkeypatch.setattr(load_mod, "from_pretrained_checked", no_original)
    second = load_tiny(model_dir, fmt, dtype=dtype)
    assert second.info.prepared_path == str(folder)
    assert maxdiff(want, logits(second.model, ids)) == 0.0
    sd1 = {k: v for k, v in first.model.state_dict().items()}
    sd2 = second.model.state_dict()
    assert sd1.keys() == sd2.keys()
    assert all(torch.equal(sd1[k], sd2[k]) and sd1[k].dtype == sd2[k].dtype for k in sd1)
    for (n1, b1), (n2, b2) in zip(first.model.named_buffers(), second.model.named_buffers()):  # rotary tables too
        assert n1 == n2 and b1.dtype == b2.dtype and torch.equal(b1, b2)
    q2 = _qlinears(second.model)
    assert len(q2) == 14
    if fmt == "4bit":
        assert all(x.nvfp4_matmul is False for x in q2.values())


def test_prepared_base_refuses_a_corrupted_shard(model_dir):
    from rulzllm.model import PreparedBaseError

    load_tiny(model_dir, "int8")
    folder = model_dir / ".rulz_prepared" / "int8"
    shard = sorted(folder.glob("*.safetensors"))[0]
    data = bytearray(shard.read_bytes())
    data[len(data) // 2] ^= 0x01  # one flipped bit, as a faulty RAM module would leave it
    shard.write_bytes(bytes(data))
    with pytest.raises(PreparedBaseError, match=shard.name):
        load_tiny(model_dir, "int8")


def test_prepared_base_shards_and_tied_alias(tmp_path, tiny_tokenizer):
    """Several shards (a tiny shard limit) and a tied model: lm_head is saved once and comes back as the embedding's
    own Parameter."""
    from rulzllm.model import prepared
    from rulzllm.model.quantize import quantize_decoder

    from test_model_common import tiny_model

    m = tiny_model(len(tiny_tokenizer), tie_word_embeddings=True)
    assert m.lm_head.weight is m.model.embed_tokens.weight
    quantize_decoder(m, "int8", min_dim=MIN_DIM)
    header = {"format": prepared.FORMAT, "base_format": "int8", "dtype": "float32", "min_dim": MIN_DIM}
    folder = tmp_path / "prep"
    manifest = prepared.save(m, folder, header, shard_bytes=20_000)
    assert len(manifest["shards"]) > 1
    assert manifest["aliases"] == {"lm_head.weight": "model.embed_tokens.weight"}
    back = prepared.load(folder, manifest, torch.float32)
    assert back.lm_head.weight is back.model.embed_tokens.weight
    ids = torch.tensor([[3, 1, 4, 1, 5, 9]])
    assert maxdiff(logits(m, ids), logits(back, ids)) == 0.0


def test_changed_source_is_prepared_again(model_dir):
    load_tiny(model_dir, "int8")
    src = model_dir / "model.safetensors"
    st = src.stat()
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000_000))  # the weight file was replaced
    from rulzllm.model import prepared

    old = prepared.read_manifest(model_dir / ".rulz_prepared" / "int8")["created"]
    load_tiny(model_dir, "int8")
    new = prepared.read_manifest(model_dir / ".rulz_prepared" / "int8")
    assert new["source"]["shards"]["model.safetensors"]["mtime_ns"] == st.st_mtime_ns + 10_000_000_000
    assert new["created"] >= old


def test_prepared_dir_from_config(model_dir, tmp_path):
    from rulzllm.model import load

    where = tmp_path / "elsewhere" / "int8"
    loaded = load(model_cfg(model_dir, "int8", prepared_dir=where), memory_cfg(), torch.device("cpu"), log=LOG,
                  dtype=torch.float32, min_dim=MIN_DIM)
    assert loaded.info.prepared_path == str(where) and (where / "manifest.json").is_file()
    assert not (model_dir / ".rulz_prepared").exists()


def test_hub_repo_prepared_base_lives_in_its_cache_folder(tmp_path, tiny_model_dir, monkeypatch):
    """A repo id resolves to its HF cache snapshot; the prepared base goes beside the snapshots and records the repo
    and revision; another revision is prepared again. snapshot_download is faked (no network)."""
    import shutil

    import huggingface_hub

    from rulzllm.model import prepared

    repo_root = tmp_path / "hub" / "models--someone--tiny"
    calls = []

    def fake_snapshot_download(repo_id, allow_patterns=None, **kw):
        calls.append((repo_id, tuple(allow_patterns or ())))
        snap = repo_root / "snapshots" / fake_snapshot_download.revision
        if not snap.exists():
            shutil.copytree(tiny_model_dir, snap)
        return str(snap)

    fake_snapshot_download.revision = "a" * 40
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    loaded = load_tiny("someone/tiny", "int8")
    folder = repo_root / ".rulz_prepared" / "int8"
    assert loaded.info.prepared_path == str(folder)
    src = prepared.read_manifest(folder)["source"]
    assert (src["kind"], src["repo"], src["revision"]) == ("hub", "someone/tiny", "a" * 40)
    assert not any("*.safetensors" in c[1] for c in calls[:1]) and any("*.safetensors" in c[1] for c in calls)

    calls.clear()
    load_tiny("someone/tiny", "int8")  # same revision: the prepared base, no weight download
    assert calls and not any("*.safetensors" in c[1] for c in calls)
    fake_snapshot_download.revision = "b" * 40
    load_tiny("someone/tiny", "int8")
    assert prepared.read_manifest(folder)["source"]["revision"] == "b" * 40


def test_model_revision_pins_every_hub_download(tmp_path, tiny_model_dir, monkeypatch, caplog):
    """model.revision goes to snapshot_download for the metadata; the weights are fetched by the commit that resolved
    to (a branch or tag may move in between); the prepared base records that commit. Without a pin no revision is
    passed (the repo's main branch). A local folder ignores the pin with a warning."""
    import logging
    import shutil

    import huggingface_hub

    from rulzllm.config import ModelConfig
    from rulzllm.model import load, prepared
    from rulzllm.model.load import resolve_source

    repo_root = tmp_path / "hub" / "models--someone--tiny"
    commits = {None: "a" * 40, "v1.0": "c" * 40, "c" * 40: "c" * 40}
    calls = []

    def fake_snapshot_download(repo_id, allow_patterns=None, **kw):
        calls.append((kw.get("revision"), any("safetensors" in p for p in (allow_patterns or ()))))
        snap = repo_root / "snapshots" / commits[kw.get("revision")]
        if not snap.exists():
            shutil.copytree(tiny_model_dir, snap)
        return str(snap)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    assert resolve_source("someone/tiny", weights=False).revision == "a" * 40 and calls[-1] == (None, False)
    calls.clear()
    loaded = load(ModelConfig(path="someone/tiny", base_format="int8", revision="v1.0"), memory_cfg(),
                  torch.device("cpu"), log=LOG, dtype=torch.float32, min_dim=MIN_DIM)
    assert calls == [("v1.0", False), ("c" * 40, True)]
    src = prepared.read_manifest(repo_root / ".rulz_prepared" / "int8")["source"]
    assert (src["repo"], src["revision"]) == ("someone/tiny", "c" * 40)
    assert loaded.tokenizer.name_or_path.endswith("c" * 40)
    with caplog.at_level(logging.WARNING, logger="rulzllm"):
        local = load(ModelConfig(path=str(tiny_model_dir), base_format="bf16", revision="v1.0"), memory_cfg(),
                     torch.device("cpu"), dtype=torch.float32, min_dim=MIN_DIM)
    assert local.info.n_layers == 2 and any("is ignored" in r.getMessage() for r in caplog.records)

    # a Source resolved earlier (the trainer resolves once per run): no metadata lookup here, the weights are fetched
    # by that Source's commit even though the tag has moved since
    src = resolve_source("someone/tiny", weights=False, revision="v1.0")
    commits["v1.0"] = commits["d" * 40] = "d" * 40
    calls.clear()
    pinned = load(ModelConfig(path="someone/tiny", base_format="bf16", revision="v1.0"), memory_cfg(),
                  torch.device("cpu"), log=LOG, dtype=torch.float32, min_dim=MIN_DIM, source=src)
    assert calls == [("c" * 40, True)] and pinned.tokenizer.name_or_path.endswith("c" * 40)


def test_gemma4_multimodal_checkpoint_loads_text_weights(tmp_path, tiny_tokenizer):
    """Gemma 4 repos ship ForConditionalGeneration checkpoints (model.language_model.*): load picks the text class and
    maps the keys, so no text weight is left random (M0 seam.md)."""
    from test_model_common import save_tiny_gemma4_multimodal

    folder = tmp_path / "gemma4"
    mm = save_tiny_gemma4_multimodal(folder, tiny_tokenizer)

    loaded = load_tiny(folder, "bf16")
    m, info = loaded.model, loaded.info
    assert type(m).__name__ == "Gemma4ForCausalLM"
    assert (info.family, info.model_type, info.tied) == ("gemma4", "gemma4", True)
    src = mm.state_dict()
    for k, v in m.state_dict().items():
        if k.startswith("model."):
            assert torch.equal(v, src["model.language_model." + k[len("model."):]]), k

    # int8 + prepared base on this family too (text config saved with it, tied head restored as one Parameter)
    ids = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]])
    first = load_tiny(folder, "int8")
    second = load_tiny(folder, "int8")
    assert second.info.prepared_path == first.info.prepared_path and second.info.tied
    assert type(second.model).__name__ == "Gemma4ForCausalLM"
    assert second.model.lm_head.weight is second.model.model.embed_tokens.weight
    assert maxdiff(logits(first.model, ids), logits(second.model, ids)) == 0.0
