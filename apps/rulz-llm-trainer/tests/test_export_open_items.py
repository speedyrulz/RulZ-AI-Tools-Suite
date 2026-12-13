"""GGUF base cache cleanup (keep the 2 most recently used, clear on request) and the CLI's own export folder."""
from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path

import pytest
import yaml

from rulzllm.export import gguf as G
from rulzllm.export import __main__ as cli
from test_export_support import make_peft_adapter, write_fake_llama

HEX = "0123456789abcdef"


def cached(cache: Path, name: str, age: float, size: int = 10) -> Path:
    """A cache file `<name>-<16 hex>-f16.gguf` whose last use was `age` seconds ago."""
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"{name}-{HEX}-f16.gguf"
    f.write_bytes(b"x" * size)
    t = time.time() - age
    os.utime(f, (t, t))
    return f


# ------------------------------------------------------------------------------------------------------------------
# prune
# ------------------------------------------------------------------------------------------------------------------

def test_base_cache_keeps_the_two_most_recently_used(tiny_model_dir, tmp_path):
    assert G.BASE_CACHE_KEEP == 2
    cache = tmp_path / "cache"
    old1 = cached(cache, "m1", 5000)
    old2 = cached(cache, "m2", 4000)
    old3 = cached(cache, "m3", 3000)
    ll = write_fake_llama(tmp_path / "ll")
    got = G.base_gguf(tiny_model_dir, llama_cpp_dir=ll, cache_dir=cache)  # new conversion: now the newest
    assert got.is_file()
    left = sorted(p.name for p in cache.glob("*.gguf"))
    assert left == sorted([got.name, old3.name]) and not old1.exists() and not old2.exists()


def test_base_cache_hit_counts_as_use(tiny_model_dir, tmp_path):
    cache = tmp_path / "cache"
    ll = write_fake_llama(tmp_path / "ll")
    a = G.base_gguf(tiny_model_dir, llama_cpp_dir=ll, cache_dir=cache)
    t = time.time() - 9000  # made long ago, so a hit must refresh it
    os.utime(a, (t, t))
    other = cached(cache, "other", 100)
    newer = cached(cache, "newer", 50)
    hit = G.base_gguf(tiny_model_dir, llama_cpp_dir=ll, cache_dir=cache)
    assert hit == a and a.is_file()  # the file just returned is never deleted
    assert a.stat().st_mtime > time.time() - 60
    # kept: a (just used) and newer; the least recently used (other) went
    assert newer.exists() and not other.exists()


def test_base_cache_never_deletes_the_returned_file_even_with_an_older_stamp(tiny_model_dir, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    ll = write_fake_llama(tmp_path / "ll")
    a = G.base_gguf(tiny_model_dir, llama_cpp_dir=ll, cache_dir=cache)
    future = time.time() + 5000
    c1, c2 = cached(cache, "f1", -5000), cached(cache, "f2", -6000)  # both "newer" than a
    monkeypatch.setattr(os, "utime", lambda *a_, **k: None)  # the use stamp fails to apply
    assert G.base_gguf(tiny_model_dir, llama_cpp_dir=ll, cache_dir=cache) == a
    assert a.exists()


def test_prune_leaves_other_files_alone(tmp_path):
    cache = tmp_path / "cache"
    for i in range(4):
        cached(cache, f"m{i}", 1000 * (i + 1))
    (cache / "fingerprints.json").write_text('{"version": 1, "entries": {}}', encoding="utf-8")
    (cache / "notes.txt").write_text("keep", encoding="utf-8")
    (cache / "model-notahash-f16.gguf").write_bytes(b"x")
    (cache / "sub").mkdir()
    (cache / "sub" / f"deep-{HEX}-f16.gguf").write_bytes(b"x")
    young = cache / f"m9-{HEX}-f16.gguf.part"
    young.write_bytes(b"half")
    G.prune_base_cache(cache)
    assert len(list(cache.glob(f"*-{HEX}-f16.gguf"))) == 2
    for keep in ("fingerprints.json", "notes.txt", "model-notahash-f16.gguf"):
        assert (cache / keep).is_file()
    assert (cache / "sub" / f"deep-{HEX}-f16.gguf").is_file() and young.is_file()


def test_old_part_file_is_stale_and_removed(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    stale = cache / f"m-{HEX}-f16.gguf.part"
    stale.write_bytes(b"x")
    t = time.time() - 48 * 3600
    os.utime(stale, (t, t))
    G.prune_base_cache(cache)
    assert not stale.exists()


def test_delete_failure_is_ignored(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    for i in range(4):
        cached(cache, f"m{i}", 1000 * (i + 1))

    def locked(self, *a, **k):
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "unlink", locked)
    G.prune_base_cache(cache)  # must not raise
    assert G.clear_cache(cache)[0] == 0  # nothing could be deleted, nothing raised
    monkeypatch.undo()
    assert len(list(cache.glob("*.gguf"))) == 4


def test_a_failed_prune_does_not_fail_base_gguf(tiny_model_dir, tmp_path, monkeypatch):
    ll = write_fake_llama(tmp_path / "ll")

    def boom(*a, **k):
        raise OSError("disk")

    monkeypatch.setattr(G, "prune_base_cache", boom)
    assert G.base_gguf(tiny_model_dir, llama_cpp_dir=ll, cache_dir=tmp_path / "c").is_file()


# ------------------------------------------------------------------------------------------------------------------
# usage and clear
# ------------------------------------------------------------------------------------------------------------------

def test_cache_usage_and_clear_cache(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    assert G.cache_usage(cache) == (0, 0) and G.clear_cache(cache) == (0, 0)  # no folder yet
    cached(cache, "a", 10, size=100)
    cached(cache, "b", 20, size=250)
    (cache / "fingerprints.json").write_text("{}", encoding="utf-8")
    young = cache / f"c-{HEX}-f16.gguf.part"
    young.write_bytes(b"123")
    other = cache / "readme.txt"
    other.write_text("x", encoding="utf-8")
    assert G.cache_usage(cache) == (2, 350)
    assert G.clear_cache(cache) == (2, 350)
    assert G.cache_usage(cache) == (0, 0)
    assert (cache / "fingerprints.json").is_file() and young.is_file() and other.is_file()
    monkeypatch.setenv("RULZ_LLM_TRAINER_CACHE", str(tmp_path / "env"))
    cached(G.default_cache_dir(), "z", 5, size=7)  # None means the default cache folder
    assert G.cache_usage() == (1, 7) and G.clear_cache() == (1, 7)


# ------------------------------------------------------------------------------------------------------------------
# CLI export folder
# ------------------------------------------------------------------------------------------------------------------

def make_job(tmp_path: Path, base: Path, llama: Path) -> Path:
    job = tmp_path / "job"
    job.mkdir()
    cfg = {"name": "demo", "output_dir": str(job), "model": {"path": str(base)},
           "data": {"sources": [{"path": "x.jsonl"}]}, "export": {"llama_cpp_dir": str(llama)}}
    (job / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return job


def snapshot(folder: Path) -> dict:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def test_cli_without_out_writes_a_fresh_exports_folder(tiny_model_dir, tmp_path, capsys):
    ll = write_fake_llama(tmp_path / "ll")
    job = make_job(tmp_path, tiny_model_dir, ll)
    trainer_peft = job / "export" / "peft"  # what the trainer wrote at the end of the run
    trainer_peft.mkdir(parents=True)
    (trainer_peft / "adapter_model.safetensors").write_bytes(b"final adapter")
    before = snapshot(job / "export")
    peft = make_peft_adapter(tiny_model_dir, tmp_path / "peft")
    assert cli.main([str(job), "--peft-dir", str(peft), "--gguf"]) == 0
    assert snapshot(job / "export") == before  # the trainer's export is untouched
    made = sorted((job / "exports").iterdir())
    assert len(made) == 1 and re.fullmatch(r"adapter-\d{8}-\d{6}", made[0].name)
    assert (made[0] / "peft" / "adapter_model.safetensors").is_file() and list(made[0].glob("*.gguf"))
    assert str(made[0]) in capsys.readouterr().out  # says where it wrote


def test_cli_step_names_the_folder_after_the_step(tiny_model_dir, tmp_path, monkeypatch, capsys):
    job = make_job(tmp_path, tiny_model_dir, write_fake_llama(tmp_path / "ll"))
    for n in (25, 50):
        (job / "checkpoints" / f"step-{n}").mkdir(parents=True)
        (job / "checkpoints" / f"step-{n}" / "trainer_state.json").write_text("{}", encoding="utf-8")
    seen = []

    def fake_export(job_dir, step=None, **kw):
        seen.append((step, kw["out_dir"]))
        return {"step": step, "out_dir": str(kw["out_dir"]), "logits_check": None}

    monkeypatch.setattr(cli, "export_job", fake_export)
    assert cli.main([str(job), "--step", "25"]) == 0
    assert cli.main([str(job)]) == 0  # the latest step
    names = [Path(o).name for _s, o in seen]
    assert re.fullmatch(r"step-25-\d{8}-\d{6}", names[0]) and re.fullmatch(r"step-50-\d{8}-\d{6}", names[1])
    assert all(Path(o).parent == job / "exports" for _s, o in seen)
    assert seen[0][0] == 25


def test_cli_with_out_is_unchanged(tiny_model_dir, tmp_path):
    job = make_job(tmp_path, tiny_model_dir, write_fake_llama(tmp_path / "ll"))
    peft = make_peft_adapter(tiny_model_dir, tmp_path / "peft")
    out = tmp_path / "elsewhere"
    assert cli.main([str(job), "--peft-dir", str(peft), "--gguf", "--out", str(out)]) == 0
    assert (out / "peft").is_dir() and list(out.glob("*.gguf"))
    assert not (job / "exports").exists() and not (job / "export").exists()


def test_trainer_path_still_writes_the_run_export_folder(tiny_model_dir, tmp_path):
    job = make_job(tmp_path, tiny_model_dir, write_fake_llama(tmp_path / "ll"))
    peft = make_peft_adapter(tiny_model_dir, tmp_path / "peft")
    res = cli.export_job(job, 30, peft_dir=peft, do_gguf=True, do_check=False, log=lambda *_: None)
    assert Path(res["out_dir"]) == job / "export" and list((job / "export").glob("*.gguf"))
    assert not (job / "exports").exists()
