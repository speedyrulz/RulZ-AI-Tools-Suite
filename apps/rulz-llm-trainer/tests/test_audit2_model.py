"""Second audit, rulzllm.model: the prepared base (what it may replace, leftovers, a full disk, .bin weights, the
generation config) and an exclude list that leaves nothing to train. CPU, tiny models."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest
import torch

from test_model_common import LOG, MIN_DIM, load_tiny, logits, lora_cfg, maxdiff, memory_cfg, model_cfg, model_dir  # noqa: F401


def _load_to(model, prepared_dir):
    from rulzllm.model import load

    return load(model_cfg(model, "int8", prepared_dir=prepared_dir), memory_cfg(), torch.device("cpu"), log=LOG,
                dtype=torch.float32, min_dim=MIN_DIM)


def _files(folder) -> dict:
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def _dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", ""])
    p.wait()
    return p.pid


# ------------------------------------------------------------------------------------------ the generation config
@pytest.mark.parametrize("fmt", ["int8", "4bit"])
def test_prepared_base_keeps_the_generation_config(model_dir, tiny_tokenizer, fmt):
    """An end token only generation_config.json lists still ends an answer when the prepared base is loaded."""
    from rulzllm.evals.probes import stop_ids

    (model_dir / "generation_config.json").write_text(json.dumps({"eos_token_id": [0, 7, 9]}), encoding="utf-8")
    first, second = load_tiny(model_dir, fmt), load_tiny(model_dir, fmt)
    want = {0, 7, 9, tiny_tokenizer.eos_token_id}
    assert stop_ids(first.tokenizer, first.model) == want
    assert stop_ids(second.tokenizer, second.model) == want


@pytest.mark.parametrize("content", [None, "{broken"])
def test_prepared_base_without_a_usable_generation_config_file(tmp_path, tiny_tokenizer, content):
    """Missing or damaged: both loads take the end tokens of the source's config.json, whose top level lists more
    than the text config saved with the prepared base (as Gemma 4's does)."""
    from rulzllm.evals.probes import stop_ids

    from test_model_common import save_tiny_gemma4_multimodal

    folder = tmp_path / "gemma4"
    save_tiny_gemma4_multimodal(folder, tiny_tokenizer)
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    cfg["eos_token_id"] = [2, 7]
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (folder / "generation_config.json").unlink(missing_ok=True)
    if content is not None:
        (folder / "generation_config.json").write_text(content, encoding="utf-8")
    first, second = load_tiny(folder, "int8"), load_tiny(folder, "int8")
    assert 7 in stop_ids(first.tokenizer, first.model)
    assert stop_ids(second.tokenizer, second.model) == stop_ids(first.tokenizer, first.model)


def test_prepared_base_loads_with_a_nonsense_generation_config(model_dir):
    load_tiny(model_dir, "int8")
    (model_dir / "generation_config.json").write_text("[1, 2]", encoding="utf-8")
    assert load_tiny(model_dir, "int8").model.generation_config is not None


# ------------------------------------------------------------------------------------- what a save may replace
def test_prepared_dir_with_other_files_is_refused(model_dir, tmp_path, monkeypatch):
    import importlib

    from rulzllm.model import PreparedBaseError

    def quantized(*a, **k):
        raise AssertionError("refused only after the weights were loaded")

    monkeypatch.setattr(importlib.import_module("rulzllm.model.load"), "from_pretrained_checked", quantized)
    where = tmp_path / "models"
    (where / "other").mkdir(parents=True)
    (where / "other" / "my-model.gguf").write_text("precious", encoding="utf-8")
    for folder in (where, model_dir, tmp_path):  # a models folder, the source model's folder, its parent
        before = _files(tmp_path)
        with pytest.raises(PreparedBaseError, match="prepared_dir"):
            _load_to(model_dir, folder)
        assert _files(tmp_path) == before


def test_a_prepared_base_with_a_file_added_is_not_replaced(model_dir, tmp_path):
    from rulzllm.model import PreparedBaseError

    where = tmp_path / "int8"
    _load_to(model_dir, where)
    (where / "notes.txt").write_text("mine", encoding="utf-8")
    assert _load_to(model_dir, where).info.prepared_path == str(where)  # it is still used
    cfg = model_dir / "config.json"
    cfg.write_text(cfg.read_text(encoding="utf-8") + "\n", encoding="utf-8")  # now it would have to be replaced
    with pytest.raises(PreparedBaseError, match="notes.txt"):
        _load_to(model_dir, where)
    assert (where / "notes.txt").read_text(encoding="utf-8") == "mine"


def test_save_itself_never_replaces_a_foreign_folder(tmp_path, tiny_tokenizer):
    """Files that appear while the base is quantized: the check at the swap, with no temporary folder left."""
    from rulzllm.model import PreparedBaseError, prepared

    from test_model_common import tiny_model

    where = tmp_path / "int8"
    where.mkdir()
    (where / "a.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(PreparedBaseError, match="a.txt"):
        prepared.save(tiny_model(len(tiny_tokenizer)), where, {"format": prepared.FORMAT})
    assert [p.name for p in tmp_path.iterdir()] == ["int8"] and [p.name for p in where.iterdir()] == ["a.txt"]


def test_ctrl_c_while_waiting_for_a_locked_file_keeps_the_older_base(tmp_path, tiny_tokenizer, monkeypatch):
    import os

    from rulzllm import keep
    from rulzllm.model import prepared

    from test_model_common import tiny_model

    where, model = tmp_path / "int8", tiny_model(len(tiny_tokenizer))
    prepared.save(model, where, {"format": prepared.FORMAT, "which": "old"})
    real = os.replace

    def locked(src, dst):
        if ".tmp-" in os.path.basename(src):
            raise PermissionError(13, "Access is denied", str(src))
        return real(src, dst)

    def ctrl_c(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", locked)
    monkeypatch.setattr(keep.time, "sleep", ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        prepared.save(model, where, {"format": prepared.FORMAT, "which": "new"})
    assert json.loads((where / prepared.MANIFEST).read_text(encoding="utf-8"))["which"] == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["int8"]


def _reader_for(monkeypatch, os_module, wanted, seconds=1.2):
    """The first os.replace of a path `wanted` accepts finds a file of it open for `seconds`, as a scanner has it."""
    import threading
    from pathlib import Path

    real, held = os_module.replace, []

    def replace(src, dst):
        if not held and wanted(str(src)):
            path = Path(src)
            held.append(open(next(p for p in sorted(path.rglob("*")) if p.is_file()) if path.is_dir() else path, "rb"))
            threading.Timer(seconds, held[0].close).start()
        return real(src, dst)

    monkeypatch.setattr(os_module, "replace", replace)
    return held


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to move a folder with an open file in it")
def test_a_real_reader_of_a_new_shard_is_waited_out(tmp_path, tiny_tokenizer, monkeypatch):
    import os

    from rulzllm.model import prepared

    from test_model_common import tiny_model

    where, model = tmp_path / "int8", tiny_model(len(tiny_tokenizer))
    prepared.save(model, where, {"format": prepared.FORMAT, "which": "old"})
    held = _reader_for(monkeypatch, os, lambda src: ".tmp-" in os.path.basename(src) and os.path.isdir(src))
    prepared.save(model, where, {"format": prepared.FORMAT, "which": "new"})
    assert held and json.loads((where / prepared.MANIFEST).read_text(encoding="utf-8"))["which"] == "new"
    assert [p.name for p in tmp_path.iterdir()] == ["int8"]


@pytest.mark.parametrize("fails,kept", [(3, "new"), (10**6, "old")])
def test_a_locked_file_does_not_cost_the_prepared_base(tmp_path, tiny_tokenizer, monkeypatch, fails, kept):
    """A virus scanner that still reads a new shard makes Windows refuse the folder's rename for a moment. When it never
    lets go, the older base is put back."""
    import os

    from rulzllm import keep
    from rulzllm.model import prepared

    from test_model_common import tiny_model

    where, model = tmp_path / "int8", tiny_model(len(tiny_tokenizer))
    prepared.save(model, where, {"format": prepared.FORMAT, "which": "old"})
    real, left = os.replace, [fails]

    def locked(src, dst):
        if ".tmp-" in os.path.basename(src) and left[0] > 0:
            left[0] -= 1
            raise PermissionError(13, "Access is denied", str(src))
        return real(src, dst)

    monkeypatch.setattr(os, "replace", locked)
    monkeypatch.setattr(keep.time, "sleep", lambda s: None)
    if kept == "new":
        prepared.save(model, where, {"format": prepared.FORMAT, "which": "new"})
    else:
        with pytest.raises(PermissionError):
            prepared.save(model, where, {"format": prepared.FORMAT, "which": "new"})
    assert json.loads((where / prepared.MANIFEST).read_text(encoding="utf-8"))["which"] == kept
    assert [p.name for p in tmp_path.iterdir()] == ["int8"]


@pytest.mark.parametrize("manifest,ours", [
    ('{"format": "rulz-llm-prepared-base/0"}', True),  # another version's
    ('{"format": "rulz-llm-pre', True),  # damaged
    ("", True),
    ("[1, 2]", False),  # somebody else's manifest.json
    ('{"name": "x"}', False),
    (None, False),  # a model's config and shards
])
def test_only_a_prepared_base_is_replaced(model_dir, tmp_path, manifest, ours):
    from rulzllm.model import PreparedBaseError, prepared

    where = tmp_path / "int8"
    where.mkdir()
    (where / "config.json").write_text("{}", encoding="utf-8")
    (where / "model-00001-of-00001.safetensors").write_bytes(b"old")
    if manifest is not None:
        (where / "manifest.json").write_text(manifest, encoding="utf-8")
    before = _files(where)
    if ours:
        assert _load_to(model_dir, where).info.prepared_path == str(where)
        assert prepared.read_manifest(where)["format"] == prepared.FORMAT
        assert not [p.name for p in tmp_path.iterdir() if p.name.startswith(".int8.")]
    else:
        with pytest.raises(PreparedBaseError):
            _load_to(model_dir, where)
        assert _files(where) == before


def test_an_empty_prepared_dir_is_used(model_dir, tmp_path):
    (tmp_path / "empty").mkdir()
    assert _load_to(model_dir, tmp_path / "empty").info.prepared_path == str(tmp_path / "empty")


# --------------------------------------------------------------------------------------- full disk, leftovers
def test_full_disk_while_saving_only_skips_the_prepared_base(model_dir, monkeypatch):
    """safetensors reports a full disk as SafetensorError, not OSError."""
    from safetensors import SafetensorError

    from rulzllm.model import prepared

    def full(*a, **k):
        raise SafetensorError("Error while serializing: I/O error: No space left on device (os error 28)")

    monkeypatch.setattr(prepared, "save_file", full)
    loaded = load_tiny(model_dir, "int8")
    assert loaded.info.prepared_path is None
    assert list((model_dir / ".rulz_prepared").iterdir()) == []


def test_leftovers_of_a_killed_save_are_removed(model_dir):
    import os

    load_tiny(model_dir, "int8")
    root, dead = model_dir / ".rulz_prepared", _dead_pid()
    base = _files(root / "int8")

    def folder(name, files):
        (root / name).mkdir()
        for n, data in files.items():
            (root / name / n).write_bytes(data)
        return name

    gone = [folder(f".int8.tmp-{dead}-0123abcd", {"model-00001-of-00001.safetensors": b"half"}),
            folder(f".int8.old-{dead}-0123abcd", base)]
    kept = [folder(f".int8.tmp-{os.getpid()}-0123abcd", {"config.json": b"{}"}),  # its process runs
            folder(f".int8.old-{dead}-0123abce", {**base, "mine.gguf": b"precious"}),  # moved there by the old swap
            folder(f".4bit.tmp-{dead}-0123abcd", {}), folder(f".int8.tmp-{dead}-mine", {}), folder("int8.tmp", {})]
    loaded = load_tiny(model_dir, "int8")
    assert loaded.info.prepared_path == str(root / "int8") and _files(root / "int8") == base
    assert not [n for n in gone if (root / n).exists()]
    assert sorted(p.name for p in root.iterdir()) == sorted(["int8", *kept])
    assert (root / kept[1] / "mine.gguf").read_bytes() == b"precious"


# ------------------------------------------------------------------------------------------- .bin weights, LoRA
def test_changed_bin_weights_are_prepared_again(model_dir):
    import gc

    from safetensors.torch import load_file

    st = model_dir / "model.safetensors"
    state = load_file(str(st))
    state = {k: v.clone() for k, v in state.items()}  # (off the mapped file, which Windows cannot delete)
    st.unlink()
    torch.save(state, model_dir / "pytorch_model.bin")
    ids = torch.tensor([[5, 9, 2, 7, 3, 1, 8]])
    first = logits(load_tiny(model_dir, "int8").model, ids)
    assert maxdiff(first, logits(load_tiny(model_dir, "int8").model, ids)) == 0.0
    created = (model_dir / ".rulz_prepared" / "int8" / "manifest.json").stat().st_mtime_ns
    load_tiny(model_dir, "int8")
    assert (model_dir / ".rulz_prepared" / "int8" / "manifest.json").stat().st_mtime_ns == created  # reused
    state["lm_head.weight"] = state["lm_head.weight"] * 2
    gc.collect()  # a loaded model may map the file, which Windows cannot overwrite then
    torch.save({**state, "extra": torch.zeros(64)}, model_dir / "pytorch_model.bin")  # (another size: no mtime race)
    assert maxdiff(first * 2, logits(load_tiny(model_dir, "int8").model, ids)) < 1e-4


def test_exclude_that_leaves_nothing_is_refused(model_dir):
    from rulzllm.model import inject_lora

    loaded = load_tiny(model_dir)
    with pytest.raises(ValueError, match="lora.exclude leaves out every targeted module"):
        inject_lora(loaded.model, lora_cfg(targets=["q_proj", "v_proj"], exclude=["q_proj", "v_proj"]), loaded.info)
    assert len(inject_lora(loaded.model, lora_cfg(targets=["q_proj", "v_proj"], exclude=["q_proj"]),
                           loaded.info).layers) == 2
