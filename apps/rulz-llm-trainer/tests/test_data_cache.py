"""rulzllm.data.cache: a built dataset stored as JSON + safetensors and loaded instead of being built again; any
change of what the build reads misses, a damaged entry is rebuilt and never trusted. CPU, the tiny tokenizer."""
from __future__ import annotations

import copy
import json
import os
import shutil

import pytest

from conftest import make_re_sample, write_jsonl


def _cfg(sources, **over):
    return {"sources": sources, "held_out": {"every": 4}, **over}


@pytest.fixture
def data(tmp_path):
    rows = [make_re_sample(f"s1-keygen-{i:03d}", turns=2 + i % 3, filler=1 + i % 3) for i in range(12)]
    return write_jsonl(tmp_path / "train.jsonl", rows)


def _no_building(monkeypatch):
    """Make building any sample fail loudly: a cache hit must not render or tokenize a row."""
    from rulzllm.data import cutting

    def refuse(*a, **k):
        raise AssertionError("a sample was built although the cache should have been used")

    monkeypatch.setattr(cutting, "encode_conversation", refuse)
    monkeypatch.setattr(cutting, "document_ids", refuse)


def _strip(report):
    return {k: v for k, v in report.items() if k not in ("cache", "cache_key")}


def _entries(folder):
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


def test_hit_returns_identical_samples_and_fingerprint(tmp_path, tiny_tokenizer, data, monkeypatch):
    from rulzllm.data import build_dataset

    cache = tmp_path / "job" / "data_cache"
    plain = build_dataset(_cfg([{"path": str(data)}]), tiny_tokenizer, max_tokens=1100)
    first = build_dataset(_cfg([{"path": str(data)}]), tiny_tokenizer, max_tokens=1100, cache_dir=cache)
    assert first.report["cache"] == "miss" and len(first.report["cache_key"]) == 64
    key = first.report["cache_key"]
    assert _entries(cache) == [f"{key}.json", f"{key}.safetensors"]  # JSON + safetensors only: nothing runs code
    with monkeypatch.context() as m:
        _no_building(m)
        hit = build_dataset(_cfg([{"path": str(data)}]), tiny_tokenizer, max_tokens=1100, cache_dir=cache)
    assert hit.report["cache"] == "hit" and hit.report["cache_key"] == key
    assert hit.train == plain.train == first.train and hit.held_out == plain.held_out and hit.held_out
    assert hit.fingerprint == plain.fingerprint == first.fingerprint
    assert _strip(hit.report) == _strip(first.report) == json.loads(json.dumps(plain.report))
    s = hit.train[0]
    assert type(s.input_ids) is tuple and type(s.input_ids[0]) is int and type(s.labels[-1]) is int
    assert type(s.n_trained) is int and (s.task_id is None or type(s.task_id) is str)
    # without a cache dir the build is the plain one (no cache keys in its report)
    assert "cache" not in plain.report


def test_read_only_lookup_writes_nothing(tmp_path, tiny_tokenizer, data, monkeypatch):
    from rulzllm.data import build_dataset

    cache = tmp_path / "job" / "data_cache"
    miss = build_dataset(_cfg([{"path": str(data)}]), tiny_tokenizer, max_tokens=1100, cache_dir=cache,
                         cache_write=False)
    assert miss.report["cache"] == "miss" and not (tmp_path / "job").exists()
    build_dataset(_cfg([{"path": str(data)}]), tiny_tokenizer, max_tokens=1100, cache_dir=cache)
    before = {p: p.read_bytes() for p in cache.iterdir()}
    with monkeypatch.context() as m:
        _no_building(m)
        hit = build_dataset(_cfg([{"path": str(data)}]), tiny_tokenizer, max_tokens=1100, cache_dir=cache,
                            cache_write=False)
    assert hit.report["cache"] == "hit" and {p: p.read_bytes() for p in cache.iterdir()} == before


def _changed_byte(data, cfg, tok):
    text = data.read_text(encoding="utf-8")
    data.write_text(text.replace("ALICE-5A13", "ALICE-5A14", 1), encoding="utf-8")
    return cfg, tok, 1100


def _changed_template(data, cfg, tok):
    tok = copy.deepcopy(tok)
    tok.chat_template = tok.chat_template + "{#- other template text, same tokens #}"
    return cfg, tok, 1100


def _changed_setting(data, cfg, tok):
    return {**cfg, "long_sessions": "drop"}, tok, 1100


def _changed_held_out(data, cfg, tok):
    return {**cfg, "held_out": {"every": 3}}, tok, 1100


def _changed_max_tokens(data, cfg, tok):
    return cfg, tok, 1200


def _changed_kind(data, cfg, tok):
    return {**cfg, "sources": [{"path": str(data), "kind": "chat"}]}, tok, 1100


def _added_sidecar(data, cfg, tok):
    (data.parent / "pairs.jsonl").write_text("", encoding="utf-8")  # steers auto detection and Writing extras
    return cfg, tok, 1100


@pytest.mark.parametrize("change", [_changed_byte, _changed_template, _changed_setting, _changed_held_out,
                                    _changed_max_tokens, _changed_kind, _added_sidecar],
                         ids=["source-byte", "template", "long_sessions", "held_out", "max_tokens", "kind",
                              "sidecar"])
def test_any_change_misses(tmp_path, tiny_tokenizer, data, change):
    from rulzllm.data import build_dataset

    cache = tmp_path / "data_cache"
    cfg = _cfg([{"path": str(data)}])
    first = build_dataset(cfg, tiny_tokenizer, max_tokens=1100, cache_dir=cache)
    cfg2, tok2, max_tokens = change(data, cfg, tiny_tokenizer)
    again = build_dataset(cfg2, tok2, max_tokens=max_tokens, cache_dir=cache)
    fresh = build_dataset(cfg2, tok2, max_tokens=max_tokens)
    assert again.report["cache"] == "miss" and again.report["cache_key"] != first.report["cache_key"]
    assert again.fingerprint == fresh.fingerprint and again.train == fresh.train
    # and the new entry is then a hit
    assert build_dataset(cfg2, tok2, max_tokens=max_tokens, cache_dir=cache).report["cache"] == "hit"


def test_moved_data_misses(tmp_path, tiny_tokenizer, data):
    """The resolved path is part of the key: a hit's samples always carry this machine's source path."""
    from rulzllm.data import build_dataset

    cache = tmp_path / "data_cache"
    first = build_dataset(_cfg([{"path": str(data)}]), tiny_tokenizer, max_tokens=1100, cache_dir=cache)
    moved = tmp_path / "elsewhere" / "train.jsonl"
    moved.parent.mkdir()
    shutil.copy(data, moved)
    again = build_dataset(_cfg([{"path": str(moved)}]), tiny_tokenizer, max_tokens=1100, cache_dir=cache)
    assert again.report["cache"] == "miss" and again.fingerprint == first.fingerprint
    assert all(s.source == str(moved) for s in again.train)


def test_tokenizer_file_change_misses(tmp_path, tiny_model_dir, data):
    from transformers import AutoTokenizer

    from rulzllm.data import build_dataset

    folder = tmp_path / "tok"
    folder.mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json"):
        if (tiny_model_dir / name).is_file():
            shutil.copy(tiny_model_dir / name, folder / name)
    cache = tmp_path / "data_cache"
    cfg = _cfg([{"path": str(data)}])
    first = build_dataset(cfg, AutoTokenizer.from_pretrained(folder), max_tokens=1100, cache_dir=cache)
    assert build_dataset(cfg, AutoTokenizer.from_pretrained(folder), max_tokens=1100,
                         cache_dir=cache).report["cache"] == "hit"
    conf = json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8"))
    conf["rulz_note"] = "a byte changed"
    (folder / "tokenizer_config.json").write_text(json.dumps(conf, indent=1), encoding="utf-8")
    again = build_dataset(cfg, AutoTokenizer.from_pretrained(folder), max_tokens=1100, cache_dir=cache)
    assert again.report["cache"] == "miss" and again.report["cache_key"] != first.report["cache_key"]


def _flip_array_byte(cache, key):
    p = cache / f"{key}.safetensors"
    b = bytearray(p.read_bytes())
    b[-3] ^= 0x01
    p.write_bytes(bytes(b))


def _truncate_json(cache, key):
    p = cache / f"{key}.json"
    p.write_bytes(p.read_bytes()[:100])


def _edit_json_value(cache, key):
    """Valid JSON, one count changed: the stored sha256 of the payload catches it."""
    p = cache / f"{key}.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["payload"]["samples"][0][4] += 1  # n_trained of the first sample
    p.write_text(json.dumps(doc), encoding="utf-8")


def _forged_json(cache, key):
    """A consistent JSON (its sha256 recomputed) whose labels count is wrong: the sample check catches it."""
    from rulzllm.data import cache as dc

    p = cache / f"{key}.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["payload"]["samples"][0][4] += 1
    doc["sha256"] = dc._sha256_json(doc["payload"])
    p.write_text(json.dumps(doc), encoding="utf-8")


def _swapped_split(cache, key):
    """A consistent JSON with one sample moved to the other split: the recomputed fingerprint differs."""
    from rulzllm.data import cache as dc

    p = cache / f"{key}.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    row = doc["payload"]["samples"][0]
    row[6] = "held_out" if row[6] == "train" else "train"
    doc["sha256"] = dc._sha256_json(doc["payload"])
    p.write_text(json.dumps(doc), encoding="utf-8")


def _missing_arrays(cache, key):
    (cache / f"{key}.safetensors").unlink()


def _garbage(cache, key):
    (cache / f"{key}.json").write_bytes(b"\x80\x04\x95 not json at all")


@pytest.mark.parametrize("damage", [_flip_array_byte, _truncate_json, _edit_json_value, _forged_json, _swapped_split,
                                    _missing_arrays, _garbage],
                         ids=["array-bit", "truncated-json", "edited-json", "forged-n_trained", "swapped-split",
                              "missing-arrays", "garbage"])
def test_damaged_entry_is_rebuilt_never_trusted(tmp_path, tiny_tokenizer, data, damage):
    from rulzllm.data import build_dataset

    cache = tmp_path / "data_cache"
    cfg = _cfg([{"path": str(data)}])
    first = build_dataset(cfg, tiny_tokenizer, max_tokens=1100, cache_dir=cache)
    key = first.report["cache_key"]
    damage(cache, key)
    again = build_dataset(cfg, tiny_tokenizer, max_tokens=1100, cache_dir=cache)
    assert again.report["cache"] == "miss"
    assert again.train == first.train and again.held_out == first.held_out and again.fingerprint == first.fingerprint
    # the entry was written anew and is valid again
    third = build_dataset(cfg, tiny_tokenizer, max_tokens=1100, cache_dir=cache)
    assert third.report["cache"] == "hit" and third.train == first.train


def test_a_damaged_entry_is_not_removed_by_a_read_only_lookup(tmp_path, tiny_tokenizer, data):
    from rulzllm.data import build_dataset

    cache = tmp_path / "data_cache"
    cfg = _cfg([{"path": str(data)}])
    key = build_dataset(cfg, tiny_tokenizer, max_tokens=1100, cache_dir=cache).report["cache_key"]
    _truncate_json(cache, key)
    before = {p.name: p.read_bytes() for p in cache.iterdir()}
    again = build_dataset(cfg, tiny_tokenizer, max_tokens=1100, cache_dir=cache, cache_write=False)
    assert again.report["cache"] == "miss" and {p.name: p.read_bytes() for p in cache.iterdir()} == before


def test_text_folder_source(tmp_path, tiny_tokenizer, monkeypatch):
    """A text folder: every .txt / .md file is part of the key by its path inside the folder."""
    from rulzllm.data import build_dataset

    folder = tmp_path / "corpus"
    (folder / "sub").mkdir(parents=True)
    (folder / "a.txt").write_text("The river ran past the mill. " * 80, encoding="utf-8")
    (folder / "sub" / "b.md").write_text("The miller counted sacks of grain. " * 80, encoding="utf-8")
    cache = tmp_path / "data_cache"
    cfg = {"sources": [{"path": str(folder), "kind": "text"}], "text_window": 256, "text_overlap": 32,
           "held_out": {"every": 0}}
    first = build_dataset(cfg, tiny_tokenizer, max_tokens=512, cache_dir=cache)
    with monkeypatch.context() as m:
        _no_building(m)
        hit = build_dataset(cfg, tiny_tokenizer, max_tokens=512, cache_dir=cache)
    assert hit.report["cache"] == "hit" and hit.train == first.train and len(hit.train) > 2
    (folder / "sub" / "c.txt").write_text("A new document. " * 60, encoding="utf-8")
    assert build_dataset(cfg, tiny_tokenizer, max_tokens=512, cache_dir=cache).report["cache"] == "miss"


def test_tokenizer_without_files_or_serialisation_is_not_cached(tmp_path, tiny_tokenizer, data):
    from rulzllm.data import build_dataset

    class Opaque:
        """Forwards everything to the tiny tokenizer but has no folder and no backend to key it by."""
        name_or_path = ""
        backend_tokenizer = None

        def __getattr__(self, name):
            return getattr(tiny_tokenizer, name)

        def __len__(self):
            return len(tiny_tokenizer)

    cache = tmp_path / "data_cache"
    build = build_dataset(_cfg([{"path": str(data)}]), Opaque(), max_tokens=1100, cache_dir=cache)
    assert build.report["cache"] == "off" and build.train and not cache.exists()


def test_prune_keeps_the_newest_entries(tmp_path, tiny_tokenizer, data):
    from rulzllm.data import build_dataset
    from rulzllm.data import cache as dc

    cache = tmp_path / "data_cache"
    keys = []
    for i, mt in enumerate((1000, 1050, 1100, 1150, 1200)):
        keys.append(build_dataset(_cfg([{"path": str(data)}]), tiny_tokenizer, max_tokens=mt,
                                  cache_dir=cache).report["cache_key"])
        os.utime(cache / f"{keys[-1]}.json", (1_000_000 + i, 1_000_000 + i))  # strictly increasing times
    names = _entries(cache)
    assert len(names) == 2 * dc.KEEP
    assert {n.split(".")[0] for n in names} == set(keys[-dc.KEEP:])
