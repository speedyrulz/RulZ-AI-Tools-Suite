"""The shared pieces every agent builds on: config, status, fixtures, copied modules."""
import hashlib
import json

import pytest

from conftest import APP, make_re_sample


def test_config_defaults_and_unknown_keys():
    from rulzllm import config

    cfg = config.from_dict({"output_dir": "x", "model": {"path": "m"}, "data": {"sources": ["a.jsonl"]}})
    assert cfg.model.base_format == "int8" and cfg.data.sources[0].kind == "auto" and cfg.data.max_tokens == 16384
    with pytest.raises(config.ConfigError, match="train.lrr"):
        config.from_dict({"output_dir": "x", "model": {"path": "m"}, "data": {"sources": ["a"]},
                          "train": {"lrr": 1}})
    with pytest.raises(config.ConfigError, match="base_format"):
        config.from_dict({"output_dir": "x", "model": {"path": "m", "base_format": "fp8"}, "data": {"sources": ["a"]}})


def test_run_name_is_a_plain_file_name():
    from rulzllm import config

    base = {"output_dir": "x", "model": {"path": "m"}, "data": {"sources": ["a"]}}
    assert config.from_dict({**base, "name": "re-qwen3_8b.v2"}).name == "re-qwen3_8b.v2"
    for bad in ("../evil", "a/b", "a\\b", "C:x", "/abs", "a..b", "", ".hidden", "x" * 65):
        with pytest.raises(config.ConfigError, match="name must be"):
            config.from_dict({**base, "name": bad})


def test_training_hash_ignores_output_settings():
    from rulzllm import config

    base = {"output_dir": "x", "model": {"path": "m"}, "data": {"sources": ["a"]}}
    a = config.training_hash(config.from_dict(base))
    b = config.training_hash(config.from_dict({**base, "output_dir": "y", "train": {"save_every": 5}}))
    c = config.training_hash(config.from_dict({**base, "train": {"lr": 2e-4}}))
    assert a == b != c
    # the same data in another folder, and 2 vs 2.0, do not change the hash; the data's kind does
    moved = config.training_hash(config.from_dict({**base, "data": {"sources": ["elsewhere/a"]}, "train": {"epochs": 2}}))
    as_float = config.training_hash(config.from_dict({**base, "train": {"epochs": 2.0}}))
    kind = config.training_hash(config.from_dict({**base, "data": {"sources": [{"path": "a", "kind": "chat"}]}}))
    assert moved == as_float == a != kind
    # the model folder's path is left out too (the trainer compares the weights themselves on resume)
    assert config.training_hash(config.from_dict({**base, "model": {"path": "/workspace/m"}})) == a


def test_model_revision_config():
    """model.revision: empty by default, a string pins a hub revision; a bare number (YAML reads an all-digit commit
    so) is refused. It is outside training_hash: the hash of every existing config is the same as before M2 (an M1
    checkpoint still resumes), and pinning changes nothing in it (the base identity compares the commit)."""
    from rulzllm import config

    base = {"output_dir": "x", "model": {"path": "m"}, "data": {"sources": ["a"]}}
    cfg = config.from_dict(base)
    assert cfg.model.revision is None and config.to_dict(cfg)["model"]["revision"] is None
    assert config.training_hash(cfg) == "ec7a43b584cecf8ce65d361df8cf69556bdee2a9f801a40fc4b89e9c9a3a532a"  # M1's
    pinned = config.from_dict({**base, "model": {"path": "m", "revision": "0123abc"}})
    assert pinned.model.revision == "0123abc" and config.training_hash(pinned) == config.training_hash(cfg)
    for bad in (1234567, "", "  "):
        with pytest.raises(config.ConfigError, match="model.revision"):
            config.from_dict({**base, "model": {"path": "m", "revision": bad}})


def test_status_states(tmp_path):
    from rulzllm import status

    s = status.StatusWriter(tmp_path, "job", 10)
    s.set_state("training")
    s.step(1, 2.5, 1e-4)
    s.finish("done")
    d = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert d["state"] == "done"


def test_tiny_fixtures(tiny_tokenizer, tiny_model_dir):
    from transformers import AutoModelForCausalLM

    s = make_re_sample()
    ids = tiny_tokenizer.apply_chat_template(s["messages"], tools=s["tools"], tokenize=True, return_dict=True)
    assert len(ids["input_ids"]) > 50
    m = AutoModelForCausalLM.from_pretrained(tiny_model_dir, use_kernels=False)
    assert m.config.num_hidden_layers == 2


def _norm_sha(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def test_copied_modules_unchanged():
    """rulzllm/common files marked "same" are byte-identical (line endings aside) to the RulZ AI Trainer version
    recorded in COPIED.json. A change in RulZ AI Trainer since then is reported, not failed (copy it over on purpose)."""
    common = APP / "rulzllm" / "common"
    root = APP.parents[1]
    drift = []
    for e in json.loads((common / "COPIED.json").read_text(encoding="utf-8")):
        ours = _norm_sha((APP / e["file"]).read_bytes())
        assert ours == e["source_sha256"], f"{e['file']} was edited; it must stay a copy"
        src = root / e["source"]
        if src.exists() and _norm_sha(src.read_bytes()) != e["source_sha256"]:
            drift.append(e["source"])
    if drift:
        print("RulZ AI Trainer changed since the copy:", drift)
