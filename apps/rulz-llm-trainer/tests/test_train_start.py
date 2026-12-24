"""A run that starts from a checkpoint of an earlier run (start.run): it begins with exactly that LoRA in every GPU
mode, needs nothing of the earlier run's folder afterwards, and is refused before anything is written when it cannot."""
from __future__ import annotations

import dataclasses
import json
import shutil

import pytest
import torch

from conftest import make_re_sample, write_jsonl
from rulzllm import checkpoint as ckptio
from rulzllm import config, datainspect, prepare, starting, train
from rulzllm.data import cache, rows
from test_train_revision import A, B, REPO, hub  # noqa: F401
from test_train_split import SPLIT, _save_tiny
from test_train_support import (assert_same_tensors, lora_tensors, make_cfg, model_copy, status, stop_at, trainer_state,
                                write_cfg)

CPU2 = ["cpu", "cpu"]
MODES = {"one": ({}, None), "two_copies": ({"mode": "two_copies", "devices": [0, 1]}, CPU2), "split": (SPLIT, CPU2)}
STEPS = {"max_steps": 4, "eval_every": 2, "save_every": 2, "lr": 3e-3, "keep_checkpoints": 9}


def sessions(a, b):
    out = []
    for i in range(a, b):
        out.append(make_re_sample(f"s1-keygen-{i:03d}", turns=2 + i % 3))
        out[-1]["meta"]["conversation"] = f"c{i}"
    return out


def files(job):
    return {p.relative_to(job).as_posix(): p.read_bytes() for p in sorted(job.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def world(tmp_path_factory, tiny_tokenizer):
    """(model folder, a finished run's folder `run-a`)."""
    root = tmp_path_factory.mktemp("start")
    model = _save_tiny(root / "model", tiny_tokenizer)
    data = write_jsonl(root / "train.jsonl", sessions(0, 12))
    train.run(make_cfg(root / "run-a", model, data, train={**STEPS, "max_steps": 6}))
    return model, root / "run-a"


@pytest.fixture
def newer(tmp_path):
    """The next export: more rows, in another order."""
    return write_jsonl(tmp_path / "train.jsonl", sessions(0, 18)[::-1])


def child_cfg(job, model, data, parent, /, step=None, rule="all", unchecked=False, **over):
    return make_cfg(job, model, data, start={"run": str(parent), "step": step, "data": rule, "unchecked": unchecked},
                    **{"train": STEPS, **over})


@pytest.mark.parametrize("mode", MODES)
def test_the_child_begins_with_the_parents_lora_and_resumes_without_the_parent(tmp_path, world, newer, monkeypatch,
                                                                               mode):
    model, run_a = world
    parent = shutil.copytree(run_a, tmp_path / "run-a")
    before = files(parent)
    best = starting.pick(parent)
    want = lora_tensors(ckptio.step_dir(parent, best))
    loss = dict(trainer_state(ckptio.step_dir(parent, 6))["held_out"])
    began = []
    real = train.Trainer.train

    def look(self):
        if self.resume_state is None and not self.step:
            began.append([c.lora.raw_state() for c in self.copies])
            assert not self.optimizer.state and self.scheduler.last_epoch == 0
        return real(self)
    monkeypatch.setattr(train.Trainer, "train", look)

    gpus, devs = MODES[mode]
    # (0: nothing new is held out, so the held-out rows are the parent's)
    over = {"gpus": gpus, "data": {"held_out": {"every": 0}}}
    job, whole = tmp_path / "run-b", tmp_path / "whole"
    res = train.run(child_cfg(job, model, newer, parent, **over), devices=devs, on_step=stop_at(2))
    assert res["state"] == "stopped" and len(began[0]) == (2 if mode == "two_copies" else 1)
    for got in began[0]:
        assert_same_tensors(got, want)
    assert res["held_out"][0] == [0, pytest.approx(loss[best], rel=1e-6 if mode != "one" else 1e-12)]
    train.run(child_cfg(whole, model, newer, parent, **over), devices=devs)
    assert files(parent) == before  # only read

    shutil.rmtree(parent)
    saved = config.load(job / "config.yaml")
    assert saved.start == config.StartConfig(run=str(parent), step=best)
    started = files(job / "start")
    assert sorted(started) == ["history.json", "lora.safetensors", "lora_config.json", "start.json"]
    assert started["lora.safetensors"] == before[f"checkpoints/step-{best}/lora.safetensors"]
    res = train.run(saved, resume=True, devices=devs)
    assert res["state"] == "done" and res["resumed_from"] == 2 and files(job / "start") == started
    a, b = ckptio.step_dir(job, 4), ckptio.step_dir(whole, 4)
    assert_same_tensors(lora_tensors(a), lora_tensors(b))
    assert (a / "lora.safetensors").read_bytes() == (b / "lora.safetensors").read_bytes()
    x, y = (torch.load(c / ckptio.OPTIMIZER_FILE, weights_only=True) for c in (a, b))
    assert str(x) == str(y)
    x, y = trainer_state(a), trainer_state(b)
    assert all(x[k] == y[k] for k in ("losses", "held_out", "data_fingerprint", "training_hash", "epoch_progress"))
    assert "The LoRA starts from run-a step-" in (job / "train.log").read_text(encoding="utf-8")


def test_three_generations_and_only_new_rows(tmp_path, world, newer):
    model, run_a = world
    b, c = tmp_path / "run-b", tmp_path / "run-c"
    train.run(child_cfg(b, model, newer, run_a, step=2))
    first, second = (rows.read(x)["rows"] for x in (run_a, b))
    side = {r[2]: r[7] for r in first}
    assert all(side.get(r[2], r[7]) == r[7] for r in second) and len(second) == 18
    start = starting.read(b)
    assert start.info["step"] == 2 and start.info["generation"] == 1 and start.label() == "run-a step-2"
    assert start.info["held_out"] == dict(trainer_state(ckptio.step_dir(run_a, 6))["held_out"])[2]
    assert start.info["base"] == trainer_state(ckptio.step_dir(run_a, 2))["base"]
    data = write_jsonl(tmp_path / "more.jsonl", sessions(0, 21))
    res = train.run(child_cfg(c, model, data, b, rule="new"))
    assert res["state"] == "done"
    got, trained = rows.read(c)["rows"], {r[2] for r in second if r[7] == "train"}
    assert [r[7] for r in got if r[2] in trained] == ["trained_before"] * len(trained)
    assert not {r[2] for r in got if r[7] == "train"} & trained
    start = starting.read(c)
    assert [x["name"] for x in start.history.runs] == ["run-a", "run-b"] and start.info["generation"] == 2
    n = status(c)["data"]["held_out_split"]["start"]
    assert n["data"] == "new" and n["trained_before"] == len(trained) and n["new_train"] + n["new_held_out"] == 3

    # nothing is new any more, and no list of the first run's data is needed to know it
    job = tmp_path / "run-d"
    with pytest.raises(starting.StartRefused, match="There is nothing new to train: of 21 rows"):
        train.run(child_cfg(job, model, data, c, rule="new"))
    assert [p.name for p in job.iterdir()] == [".run.lock"]
    answer = train.check(write_cfg(tmp_path / "d.yaml", child_cfg(job, model, data, c, rule="new")))
    assert not answer["ok"] and "nothing new to train" in answer["error"] and "start_unknown" not in answer
    with pytest.raises(starting.StartRefused, match="nothing new to train"):
        train.fit_check(child_cfg(job, model, data, c, rule="new"))


def test_every_builder_of_the_data_makes_the_same_split(tmp_path, world, newer, monkeypatch):
    model, run_a = world
    job = tmp_path / "run-b"
    cfg = child_cfg(job, model, newer, run_a)
    path = write_cfg(tmp_path / "b.yaml", cfg)
    check = train.check(path)
    assert check["ok"] and check["data"]["held_out_split"]["start"]["trained_before"] > 0
    out, seen = tmp_path / "report.json", tmp_path / "seen"
    assert prepare.main([str(path), "--out", str(out), "--inspect", str(seen)]) == 0
    assert train.fit_check(cfg)["fits"] is True
    assert not job.exists()  # none of them writes there
    report = json.loads(out.read_text(encoding="utf-8"))
    loose = prepare.build_data(cfg, prepare.load_tokenizer(cfg.model))
    train.run(cfg, on_step=stop_at(2))
    state = trainer_state(ckptio.step_dir(job, 2))
    want = state["data_fingerprint"]
    assert want == check["data"]["fingerprint"] == report["fingerprint"] == loose.fingerprint
    assert state["training_hash"] == check["training_hash"] == config.training_hash(cfg)
    assert train.build_data(cfg, job, write=False).fingerprint == want
    # a run that has started asks its own copy, never the earlier run's folder
    monkeypatch.setattr(starting, "read_parent", None)
    gone = dataclasses.replace(cfg, start=dataclasses.replace(cfg.start, run=str(tmp_path / "gone")))
    assert train.check(write_cfg(path, gone))["data"]["fingerprint"] == want
    build, _ = datainspect.collect(gone, prepare.load_tokenizer(cfg.model))
    assert build.fingerprint == want
    res = train.run(gone, resume=True)
    assert res["state"] == "done" and "now name another checkpoint" in (job / "train.log").read_text(encoding="utf-8")


def refused(cfg, match, error=starting.StartRefused, **kw):
    """The refusal of a start, and that it leaves the new folder and the earlier run as they were."""
    from pathlib import Path

    job, parent = Path(cfg.output_dir), Path(cfg.start.run)
    before = [files(p) if p.is_dir() else None for p in (job, parent)]
    with pytest.raises(error, match=match) as e:
        train.run(cfg, **kw)
    after = [files(p) if p.is_dir() else None for p in (job, parent)]
    if after[0] is not None:
        after[0].pop(".run.lock", None)
        before[0] and before[0].pop(".run.lock", None)
    assert after[0] == before[0] or (before[0] is None and after[0] == {})
    assert after[1] == before[1]
    return str(e.value)


def test_refusals(tmp_path, world, newer, tiny_tokenizer):
    model, run_a = world
    job = tmp_path / "run-b"

    def cfg(parent=run_a, **over):
        return child_cfg(job, model, newer, parent, **over)

    refused(cfg(tmp_path / "nothing"), "The run to continue from is not there")
    (tmp_path / "empty").mkdir()
    refused(cfg(tmp_path / "empty"), "empty has no complete checkpoint")
    refused(cfg(step=77), "run-a has no complete checkpoint step-77. It has step-2, step-4, step-6")
    refused(cfg(lora={"rank": 8}), "lora.rank is 8, but run-a was trained with 4")
    refused(cfg(lora={"alpha": 7.5}), "lora.alpha is 7.5, but run-a was trained with 8")
    refused(cfg(lora={"rslora": True}), "lora.rslora is true, but run-a was trained with false")
    refused(cfg(lora={"targets": ["q_proj"]}), "The LoRA of run-a step-. covers other modules than this run")
    refused(cfg(lora={"targets": ["no_proj"]}), "cannot continue from run-a step-.: lora.targets entry 'no_proj'")
    refused(cfg(lora={"exclude": ["o_proj"]}), "covers other modules")
    refused(cfg(model={"base_format": "int8"}), "model.base_format is int8, but run-a was trained on bf16")
    refused(cfg(model={"path": "someone/tiny"}), "was trained on another base model")
    for p in ("run-b", "start.yaml"):
        assert not (tmp_path / p / "start").exists()

    # other weights, found by their sha256; a moved folder is fine
    other = _save_tiny(tmp_path / "other", tiny_tokenizer, hidden_size=32)
    msg = refused(child_cfg(job, other, newer, run_a), "cannot continue from run-a step-.: run-a was trained on other")
    assert "resume" not in msg and msg.endswith("Put the original files back, or choose another run or start from the "
                                                "base model.")
    moved = model_copy(tmp_path / "moved", model)
    assert train.run(child_cfg(tmp_path / "ok", moved, newer, run_a), on_step=stop_at(1))["state"] == "stopped"

    # targets written in another way that pick the same modules
    names = sorted({m.rsplit(".", 1)[-1] for m in
                    json.loads((run_a / "checkpoints/step-2/lora_config.json").read_text(encoding="utf-8"))["modules"]})
    same = child_cfg(tmp_path / "same", model, newer, run_a, lora={"targets": names[::-1]})
    assert train.run(same, on_step=stop_at(1))["state"] == "stopped"

    # its own folder, a folder that has a run, and a damaged LoRA
    refused(child_cfg(run_a, model, newer, run_a), "already has checkpoints", error=train.TrainError)
    parent = shutil.copytree(run_a, tmp_path / "run-a")
    path = parent / "checkpoints" / "step-4" / "lora.safetensors"
    good = path.read_bytes()
    path.write_bytes(good[:-8])
    refused(cfg(parent, step=4), "The LoRA of run-a step-4 is damaged")
    path.write_bytes(good[:-4] + b"\x00\x00\xc0\x7f")  # a NaN
    refused(cfg(parent, step=4), "is not made of finite fp32 numbers")


def test_a_run_whose_data_is_not_known(tmp_path, world, newer):
    model, run_a = world
    parent, job = shutil.copytree(run_a, tmp_path / "run-a"), tmp_path / "run-b"
    (parent / rows.FILE).unlink()
    shutil.rmtree(parent / cache.CACHE_DIR)
    cfg = child_cfg(job, model, newer, parent)
    msg = refused(cfg, "What run-a was trained on is not known: it has no list of its data", starting.StartUnknown)
    assert "start.unchecked" in msg
    answer = train.check(write_cfg(tmp_path / "b.yaml", cfg))
    assert answer == {"ok": False, "error": msg, "start_unknown": True}
    refused(child_cfg(job, model, newer, parent, rule="new", unchecked=True), "it is not known which rows are new")
    train.run(child_cfg(job, model, newer, parent, unchecked=True), on_step=stop_at(2))
    assert status(job)["data"]["held_out_split"]["start"]["unknown"] is True
    # it stays unknown for the runs after it, whose own data is known
    refused(child_cfg(tmp_path / "run-c", model, newer, job), "it was started without this check itself")
    train.run(child_cfg(tmp_path / "run-c", model, newer, job, unchecked=True), on_step=stop_at(1))
    assert starting.read(tmp_path / "run-c").history.unknown is True
    # a parent whose own start folder is gone
    broken = shutil.copytree(job, tmp_path / "run-d")
    (broken / "start" / "history.json").unlink()
    refused(child_cfg(tmp_path / "run-e", model, newer, broken), "its start folder cannot be read")


def test_a_resume_needs_the_same_start(tmp_path, world, newer):
    model, run_a = world
    job, plain = tmp_path / "run-b", tmp_path / "plain"
    cfg = child_cfg(job, model, newer, run_a)
    train.run(cfg, on_step=stop_at(2))
    base = make_cfg(plain, model, newer, train=STEPS)
    train.run(base, on_step=stop_at(2))
    for c, match in ((child_cfg(job, model, newer, run_a, rule="new"), 'start.data: "all" -> "new"'),
                     (make_cfg(job, model, newer, train=STEPS), 'start.data: "all" -> \\(none\\)'),
                     (child_cfg(plain, model, newer, run_a), 'start.data: \\(none\\) -> "all"')):
        with pytest.raises(train.ResumeRefused, match=match):
            train.run(c, resume=True)
    # (what a start left in the folder, and a folder of that name that is not one)
    before = files(job)
    (job / "start" / "history.json").write_bytes(b"{}")
    with pytest.raises(starting.StartRefused, match="missing or damaged .* cannot split its data"):
        train.run(cfg, resume=True)
    (job / "start" / "history.json").write_bytes(before["start/history.json"])
    (job / "start" / "lora.safetensors").unlink()  # (only the first start needs it)
    assert cfg.start.step is None and train.run(cfg, resume=True)["state"] == "done"
    kept, info = config.load(job / "config.yaml").start, starting.read(job).info
    assert (kept.run, kept.step) == (info["path"], info["step"])  # "Use these settings" repeats the run as it was


def test_a_folder_an_earlier_start_was_left_in(tmp_path, world, newer):
    model, run_a = world
    job = tmp_path / "run-b"
    train.run(child_cfg(job, model, newer, run_a, step=2), on_step=stop_at(1))
    shutil.rmtree(job / "checkpoints")
    (job / ".start-1-abc").mkdir()
    train.run(child_cfg(job, model, newer, run_a, step=4), on_step=stop_at(1))
    assert starting.read(job).info["step"] == 4 and not list(job.glob(".start-*"))
    shutil.rmtree(job / "checkpoints")
    train.run(make_cfg(job, model, newer, train=STEPS), on_step=stop_at(1))
    assert not (job / "start").exists()
    assert "start" not in config.to_dict(config.load(job / "config.yaml"))
    shutil.rmtree(job / "checkpoints")
    (job / "start").mkdir()
    (job / "start" / "mine.txt").write_text("keep", encoding="utf-8")
    train.run(make_cfg(job, model, newer, train=STEPS), on_step=stop_at(1))
    assert (job / "start" / "mine.txt").is_file()
    shutil.rmtree(job / "checkpoints")
    refused(child_cfg(job, model, newer, run_a), "start is in the way: this trainer did not make it")


def test_the_child_uses_the_commit_the_parent_trained_on(tmp_path, tiny_model_dir, newer, hub):  # noqa: F811
    parent, job = tmp_path / "run-a", tmp_path / "run-b"
    train.run(make_cfg(parent, REPO, newer, train={"max_steps": 2, "eval_every": 0}))
    hub.main = hub.tags["dev"] = B
    hub.calls.clear()
    cfg = child_cfg(job, REPO, newer, parent, train={"max_steps": 2, "eval_every": 0}, model={"revision": "dev"})
    path = write_cfg(tmp_path / "b.yaml", cfg)
    assert train.check(path)["ok"] and train.fit_check(cfg)["commit"] == A and prepare.main([str(path)]) == 0
    assert train.run(cfg)["state"] == "done"
    assert hub.calls and all(rev == A for _, rev, _ in hub.calls)
    base = trainer_state(ckptio.step_dir(job, 2))["base"]
    assert (base["revision"], base["pinned"]) == (A, "dev")
    c = child_cfg(tmp_path / "run-c", REPO, newer, parent, model={"revision": B})
    msg = refused(c, "model.revision b{40} is another commit than the a{12} run-a trained on")
    assert "job dir" not in msg
    hub.unavailable.add(A)
    refused(cfg_of(c, "dev"), "is not on disk and cannot be fetched")


def cfg_of(cfg, revision):
    return dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, revision=revision))
