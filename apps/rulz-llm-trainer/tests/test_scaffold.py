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


def test_gpus_config():
    """gpus (M3): one card by default; two_copies and split need two cards; split refuses block swap; a split plan
    only with split. The whole section is outside training_hash: a 0.1.0 config's hash is unchanged and every mode
    hashes the same (a resume may switch modes)."""
    from rulzllm import config

    base = {"output_dir": "x", "model": {"path": "m"}, "data": {"sources": ["a"]}}
    cfg = config.from_dict(base)
    assert (cfg.gpus.mode, cfg.gpus.devices, cfg.gpus.balance, cfg.gpus.split_plan) == ("one", [0], "auto", "")
    pinned = "ec7a43b584cecf8ce65d361df8cf69556bdee2a9f801a40fc4b89e9c9a3a532a"  # 0.1.0's hash of this config
    assert config.training_hash(cfg) == pinned
    two = config.from_dict({**base, "gpus": {"mode": "two_copies", "devices": [1, 0], "balance": "even"}})
    split = config.from_dict({**base, "gpus": {"mode": "split", "devices": [0, 1], "split_plan": "cuda:0=0-1"}})
    one_b = config.from_dict({**base, "gpus": {"devices": [1]}})
    assert config.training_hash(two) == config.training_hash(split) == config.training_hash(one_b) == pinned
    assert config.to_dict(two)["gpus"] == {"mode": "two_copies", "devices": [1, 0], "balance": "even",
                                           "split_plan": ""}
    bad = [({"mode": "pipeline"}, "gpus.mode"),
           ({"mode": "two_copies"}, "needs two cards"),
           ({"mode": "split", "devices": [0, 1, 2]}, "needs two cards"),
           ({"devices": [0, 1]}, "needs one card"),
           ({"devices": []}, "needs one card"),
           ({"mode": "two_copies", "devices": [1, 1]}, "twice"),
           ({"devices": [-1]}, "card numbers"),
           ({"devices": ["cuda:0"]}, "card numbers"),
           ({"devices": [True]}, "card numbers"),
           ({"devices": 0}, "card numbers"),
           ({"mode": "two_copies", "devices": [0, 1], "balance": "grow"}, "gpus.balance"),
           ({"split_plan": "cuda:0=0-1"}, "only used with gpus.mode split"),
           ({"mode": "split", "devices": [0, 1], "split_plan": 3}, "split_plan must be text"),
           ({"gpu": 1}, "unknown key gpus.gpu")]
    for g, msg in bad:
        with pytest.raises(config.ConfigError, match=msg):
            config.from_dict({**base, "gpus": g})
    with pytest.raises(config.ConfigError, match="block_swap"):
        config.from_dict({**base, "gpus": {"mode": "split", "devices": [0, 1]}, "memory": {"block_swap": 2}})
    # block swap is fine with two copies (each copy swaps its own layers)
    config.from_dict({**base, "gpus": {"mode": "two_copies", "devices": [0, 1]}, "memory": {"block_swap": 2}})


def test_eval_config_and_train_helper():
    """eval (M4): probes and preference pairs, outside training_hash (the 0.1.0 hash stays); gpus.mode train_helper
    needs two cards."""
    from rulzllm import config

    base = {"output_dir": "x", "model": {"path": "m"}, "data": {"sources": ["a"]}}
    cfg = config.from_dict(base)
    e = cfg.eval
    assert (e.probes, e.probe_every, e.max_new_tokens, e.pairs, e.pairs_every) == ("", 1, 256, [], 0)
    pinned = "ec7a43b584cecf8ce65d361df8cf69556bdee2a9f801a40fc4b89e9c9a3a532a"
    full = config.from_dict({**base, "eval": {"probes": "p.jsonl", "probe_every": 2, "max_new_tokens": 128,
                                              "pairs": ["pairs.jsonl"], "pairs_every": 10},
                             "gpus": {"mode": "train_helper", "devices": [0, 1]}})
    assert config.training_hash(cfg) == config.training_hash(full) == pinned
    assert config.to_dict(full)["eval"]["pairs"] == ["pairs.jsonl"]
    for ev, msg in (({"probe_every": 0}, "probe_every"), ({"max_new_tokens": 0}, "max_new_tokens"),
                    ({"max_new_tokens": 9000}, "max_new_tokens"), ({"pairs": "p.jsonl"}, "eval.pairs"),
                    ({"pairs": [""]}, "eval.pairs"), ({"pairs_every": -1}, "pairs_every"),
                    ({"probes": 3}, "eval.probes"), ({"probe_every": True}, "probe_every"),
                    ({"temperature": 1}, "unknown key eval.temperature")):
        with pytest.raises(config.ConfigError, match=msg):
            config.from_dict({**base, "eval": ev})
    with pytest.raises(config.ConfigError, match="needs two cards"):
        config.from_dict({**base, "gpus": {"mode": "train_helper", "devices": [0]}})


def test_two_copies_warning():
    from rulzllm import config

    base = {"output_dir": "x", "model": {"path": "m"}, "data": {"sources": ["a"], "max_tokens": 16384}}
    assert config.two_copies_warning(config.from_dict(base)) is None  # one card: never
    two = {**base, "gpus": {"mode": "two_copies", "devices": [0, 1]}}
    w = config.two_copies_warning(config.from_dict(two))  # the default 16384 tokens per step: one sample a step
    assert w and "second card waits" in w and "32768" in w and "65536" in w
    assert config.two_copies_warning(config.from_dict({**two, "train": {"tokens_per_step": 32768}})) is None
    split = {**base, "gpus": {"mode": "split", "devices": [0, 1]}}
    assert config.two_copies_warning(config.from_dict(split)) is None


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
