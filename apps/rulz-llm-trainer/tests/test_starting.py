"""rulzllm.starting without a training run: which checkpoint is picked, whole or refused, and <job>/start on disk."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save

from conftest import make_re_sample, write_jsonl
from rulzllm import config, keep, starting
from rulzllm.data import _build, rows
from rulzllm.data.history import History
from rulzllm.starting import StartRefused, StartUnknown

LORA = {"rank": 4, "alpha": 8.0, "rslora": False, "targets": "all-linear", "exclude": [], "modules": ["a.q", "a.v"]}
TENSORS = {f"{m}.lora_{x}": np.full((4, 3), i, dtype=np.float32) for i, m in enumerate(LORA["modules"]) for x in "AB"}


def checkpoint(job, step, state, lora=None, name=None):
    folder = job / "checkpoints" / (name or f"step-{step}")
    folder.mkdir(parents=True)
    for n in keep.CHECKPOINT_FILES:
        (folder / n).write_bytes(b"-")
    (folder / "lora.safetensors").write_bytes(lora or save(TENSORS))
    (folder / "lora_config.json").write_text(json.dumps(LORA), encoding="utf-8")
    (folder / "trainer_state.json").write_text(json.dumps({"format": "rulzllm-checkpoint-1", "step": step, **state}),
                                               encoding="utf-8")
    return folder


@pytest.fixture
def parent(tmp_path, tiny_tokenizer):
    """A run folder with three checkpoints, made by hand."""
    job = tmp_path / "run-a"
    data = write_jsonl(tmp_path / "a.jsonl", [make_re_sample(f"s1-k-{i}") for i in range(8)])
    cfg = config.from_dict({"output_dir": str(job), "model": {"path": str(tmp_path), "base_format": "bf16"},
                            "data": {"sources": [{"path": str(data)}], "max_tokens": 1024, "held_out": {"every": 4}},
                            "lora": {"rank": 4, "alpha": 8}})
    build = _build(cfg.data, tiny_tokenizer, max_tokens=1024)
    held = [[0, 3.0], [10, 2.0], [20, 1.5], [30, 1.8]]
    for step in (10, 20, 30):
        checkpoint(job, step, {"config": config.to_dict(cfg), "data_fingerprint": build.fingerprint, "epoch_progress":
                               step / 10, "base": {"kind": "local", "base_format": "bf16", "path": "m"},
                               "training_hash": "t", "held_out": held[:1 + step // 10]})
    rows.write(job, build)
    return job


def cfg_for(parent, **start):
    raw = config.normalised(starting._state(parent, 30)["config"])
    return config.from_dict({**raw, "output_dir": str(parent.parent / "run-b"), "start": {"run": str(parent),
                                                                                          **start}})


def test_which_checkpoint_is_picked(tmp_path, parent):
    assert starting.complete_steps(parent) == [10, 20, 30]
    assert starting.pick(parent) == 20 and starting.pick(parent, 10) == 10
    (parent / "checkpoints" / "step-20" / "optimizer.pt").unlink()  # not complete: it does not count
    checkpoint(parent, 40, {}, name="damaged-step-40")
    checkpoint(parent, 50, {}, name=".tmp-step-50-1-abc")
    assert starting.complete_steps(parent) == [10, 30] and starting.pick(parent) == 30
    with pytest.raises(StartRefused, match="run-a has no complete checkpoint step-20. It has step-10, step-30"):
        starting.pick(parent, 20)
    state = parent / "checkpoints" / "step-30" / "trainer_state.json"
    state.write_text(json.dumps({**json.loads(state.read_text(encoding="utf-8")), "held_out": [[0, 3.0]]}),
                     encoding="utf-8")
    assert starting.pick(parent) == 30  # never measured: the newest
    state.write_text("{", encoding="utf-8")
    with pytest.raises(StartRefused, match="step-30 of run-a cannot be read"):
        starting.pick(parent)
    for empty in (tmp_path / "none", tmp_path):
        assert starting.complete_steps(empty) == [] and not starting.can_resume(empty)
        with pytest.raises(StartRefused, match="has no complete checkpoint to continue from"):
            starting.pick(empty)
    shutil.rmtree(parent / "checkpoints" / "step-10")
    shutil.rmtree(parent / "checkpoints" / "step-30")
    assert starting.can_resume(parent)  # the one that could not be moved into place
    (parent / "checkpoints" / ".tmp-step-50-1-abc" / "rng.pt").unlink()
    assert not starting.can_resume(parent)


@pytest.mark.parametrize("half", [False, True])
def test_the_parent_is_read_whole_or_not_at_all(parent, monkeypatch, half):
    """The earlier run deletes the checkpoint while it is read: before every single look at its files in turn, whole or
    (`half`) just begun."""
    folder, spare = parent / "checkpoints" / "step-20", parent.parent / "spare"
    shutil.copytree(folder, spare)
    whole = (spare / "lora.safetensors").read_bytes()
    count = {"n": 0, "at": 0}

    def delete():  # as rulzllm.checkpoint._delete: incomplete first, then file by file
        (folder / "trainer_state.json").replace(folder / "trainer_state.json.deleting")
        if not half:
            shutil.rmtree(folder)

    def watched(real):
        def fn(self, *args, **kw):
            if self.parent == folder:
                count["n"] += 1
                if count["n"] == count["at"]:
                    delete()
            return real(self, *args, **kw)
        return fn
    cfg = cfg_for(parent, step=20)
    for name in ("read_bytes", "read_text", "is_file"):
        monkeypatch.setattr(Path, name, watched(getattr(Path, name)))
    got = []
    for at in range(1, 99):
        count.update(n=0, at=at)
        try:
            start = starting.read_parent(cfg)
            assert start.files["lora.safetensors"] == whole and start.info["held_out"] == 1.5
            got.append(True)
        except StartRefused as e:
            assert "run-a" in str(e)
            got.append(False)
        if count["n"] < at:
            break  # it never looked that often: nothing was deleted
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(spare, folder)
    assert got[-1] and not any(got[:-1]) and len(got) > 10


def test_store_and_read(parent, tmp_path):
    job = tmp_path / "run-b"
    job.mkdir()
    cfg = cfg_for(parent)
    start = starting.of(cfg, job, with_lora=True)
    assert starting.of(cfg, job).files.keys() == {"lora_config.json"}  # (nobody but the trainer needs the factors)
    assert start.info["held_out"] == 1.5 and start.info["epoch_progress"] == 2.0 and start.info["generation"] == 1
    assert start.info["held_out_texts"] is None  # (no data cache here)
    starting.store(job, start)
    assert [p.name for p in job.iterdir()] == ["start"] and not start.files and start.folder == job / "start"
    back = starting.read(job)
    assert (back.info, back.lora_config, back.history) == (start.info, start.lora_config, start.history)
    got = starting.factors(back)
    assert got.keys() == TENSORS.keys() and all((got[k].numpy() == v).all() for k, v in TENSORS.items())
    # a run with a checkpoint of its own asks its own copy
    checkpoint(job, 5, {})
    shutil.rmtree(parent)
    assert starting.of(cfg, job).info == start.info
    good = {p.name: p.read_bytes() for p in (job / "start").iterdir()}
    for name in ("history.json", "start.json", "lora_config.json"):
        for bad in (None, b"", good[name][:-9], b"[1]"):
            path = job / "start" / name
            path.unlink() if bad is None else path.write_bytes(bad)
            if (name, bad) != ("lora_config.json", b"[1]"):
                with pytest.raises(StartRefused, match="missing or damaged"):
                    starting.read(job)
            path.write_bytes(good[name])
    (job / "start" / "lora.safetensors").write_bytes(save({**TENSORS, "a.q.lora_A": TENSORS["a.v.lora_A"]}))
    with pytest.raises(StartRefused, match="step-20 is damaged .*not the file this run started with"):
        starting.factors(starting.read(job))
    (job / "start" / "lora.safetensors").unlink()
    with pytest.raises(StartRefused, match="is not there any more"):
        starting.factors(starting.read(job))


def test_a_lora_file_that_cannot_be_used(parent):
    for data, why in ((save({k: v.astype(np.float16) for k, v in TENSORS.items()}), "finite fp32"),
                      (save({**TENSORS, "a.q.lora_A": np.full((4, 3), np.inf, dtype=np.float32)}), "finite fp32"),
                      (b"", "damaged"), (save(TENSORS)[:-1], "damaged")):
        (parent / "checkpoints" / "step-20" / "lora.safetensors").write_bytes(data)
        with pytest.raises(StartRefused, match=why):
            starting.of(cfg_for(parent), None, with_lora=True)
        assert starting.of(cfg_for(parent, step=10), None, with_lora=True).info["step"] == 10


def test_problem_says_why_a_start_would_be_refused(parent, tmp_path):
    import dataclasses

    cfg = cfg_for(parent)
    assert starting.problem(cfg) is None
    assert starting.problem(dataclasses.replace(cfg, start=config.StartConfig())) is None

    def other(section, **kw):
        return dataclasses.replace(cfg, **{section: dataclasses.replace(getattr(cfg, section), **kw)})
    for c, why in ((other("start", step=11), "no complete checkpoint step-11"),
                   (other("start", run=str(tmp_path / "x")), "is not there"),
                   (other("lora", rank=16), "lora.rank is 16, but run-a was trained with 4"),
                   (other("model", base_format="int8"), "Set it to bf16, or start from the base model"),
                   (other("model", path="some/repo"), "another base model"),
                   (dataclasses.replace(cfg, output_dir=str(parent)), "cannot continue from its own folder")):
        assert why in starting.problem(c)
        with pytest.raises(StartRefused):
            starting.of(c, c.output_dir)
    # a folder with checkpoints that is no continued run: it is not said to have lost anything
    other_run = tmp_path / "plain"
    checkpoint(other_run, 5, {})
    with pytest.raises(StartRefused, match="already has checkpoints, but no start folder"):
        starting.of(cfg, other_run)
    with pytest.raises(StartRefused, match="cannot continue from its own folder"):
        starting.of(cfg, parent)
    (parent / rows.FILE).unlink()  # (what the earlier run trained is only looked at when the data is)
    assert starting.problem(cfg) is None
    with pytest.raises(StartUnknown):
        starting.of(cfg, None)
    start = starting.of(cfg_for(parent, unchecked=True), None)
    assert start.history.unknown and start.history.digest != History().digest


def test_the_config_section(tmp_path):
    raw = {"output_dir": "x", "model": {"path": "m"}, "data": {"sources": [{"path": "d"}]}}
    plain = config.from_dict(raw)
    assert "start" not in config.to_dict(plain)
    for same in ({}, None, {"run": ""}, {"run": None, "step": None, "data": None, "unchecked": None}):
        cfg = config.from_dict({**raw, "start": same})
        assert config.to_dict(cfg) == config.to_dict(plain)
        assert config.training_hash(cfg) == config.training_hash(plain)
    a = config.from_dict({**raw, "start": {"run": "a"}})
    assert config.to_dict(a)["start"] == {"run": "a", "step": None, "data": "all", "unchecked": False}
    assert config.from_dict(config.to_dict(a)) == a and config.training_hash(a) != config.training_hash(plain)
    moved = config.from_dict({**raw, "start": {"run": "b", "step": "7", "unchecked": True}})
    assert moved.start.step == 7 and config.training_hash(moved) == config.training_hash(a)
    assert config.training_hash(config.from_dict({**raw, "start": {"run": "a", "data": "new"}})) != \
        config.training_hash(a)
    for bad, why in (({"run": "a", "data": "some"}, "start.data must be one of all, new"),
                     ({"run": "a", "step": 0}, "start.step"), ({"run": "a", "step": True}, "start.step"),
                     ({"run": "a", "step": 1.5}, "start.step"), ({"run": 7}, "start.run must be text"),
                     ({"run": "a", "unchecked": "maybe"}, "start.unchecked"), ({"run": "a", "stop": 1}, "start.stop"),
                     ({"step": 5}, "need start.run"), ({"data": "new"}, "need start.run"),
                     ({"unchecked": True}, "need start.run")):
        with pytest.raises(config.ConfigError, match=why):
            config.from_dict({**raw, "start": bad})


def test_torch_is_not_imported():
    code = "import sys, rulzllm.starting, rulzllm.data.history; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
