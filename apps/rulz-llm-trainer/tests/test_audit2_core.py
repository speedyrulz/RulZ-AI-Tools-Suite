"""Second audit, the trainer's core (rulzllm.train, checkpoint, status, config, runlock): damaged and locked
checkpoints, a resume that ends early, evaluations lost to a kill, the ETA, blank and textual numbers in the config, the
run folder's lock. CPU, tiny model."""
from __future__ import annotations

import copy
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from conftest import write_jsonl
from rulzllm import checkpoint as ckptio
from rulzllm import config as rcfg
from rulzllm import evals, train
from rulzllm.status import StatusWriter
from test_train_support import assert_same_tensors, lora_tensors, make_cfg, status, stop_at, trainer_state

RAW = {"output_dir": "o", "model": {"path": "m"}, "data": {"sources": ["a.jsonl"]}}


def _raw(**sections) -> dict:
    raw = copy.deepcopy(RAW)
    for sec, over in sections.items():
        raw.setdefault(sec, {}).update(over)
    return raw


def _snapshot(job):
    return {p.relative_to(job).as_posix(): p.read_bytes() for p in sorted(job.rglob("*")) if p.is_file()}


def _run_to(tmp_path, tiny_model_dir, re_jsonl, stop: int, name: str = "job", total: int = 4, **over):
    job = tmp_path / name
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": total, "eval_every": 0, "save_every": 1}, **over)
    assert train.run(cfg, on_step=stop_at(stop))["state"] == "stopped"
    return job, cfg


# ------------------------------------------------------------------------------------------------ 1: damaged files
@pytest.mark.parametrize("name,fill", [("trainer_state.json", "zeros"), ("lora_config.json", "empty"),
                                       ("lora.safetensors", "zeros"), ("optimizer.pt", "zeros"), ("rng.pt", "empty")])
def test_resume_passes_over_a_damaged_checkpoint(tmp_path, tiny_model_dir, re_jsonl, name, fill):
    job, cfg = _run_to(tmp_path, tiny_model_dir, re_jsonl, 3)
    bad = ckptio.step_dir(job, 3) / name
    bad.write_bytes(b"\0" * bad.stat().st_size if fill == "zeros" else b"")
    res = train.run(cfg, resume=True)
    assert res["state"] == "done" and res["resumed_from"] == 2 and res["step"] == 4
    # step 3 was trained and saved again: readable, and the broken one is out of the way
    assert ckptio.list_steps(job) == [2, 3, 4] and trainer_state(ckptio.step_dir(job, 3))["step"] == 3
    assert (job / "checkpoints" / "damaged-step-3").is_dir()
    log = (job / "train.log").read_text(encoding="utf-8")
    assert "damaged checkpoint step-3" in log and "Resumed from step-2" in log


def test_a_refused_resume_leaves_a_damaged_checkpoint_where_it_is(tmp_path, tiny_model_dir, re_jsonl):
    job, cfg = _run_to(tmp_path, tiny_model_dir, re_jsonl, 2)
    (ckptio.step_dir(job, 2) / "optimizer.pt").write_bytes(b"")
    before = _snapshot(job)
    other = make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 4, "eval_every": 0, "lr": 0.5})
    with pytest.raises(train.ResumeRefused, match="cannot resume from step-1: the training settings changed"):
        train.run(other, resume=True)
    assert _snapshot(job) == before
    (ckptio.step_dir(job, 1) / "rng.pt").write_bytes(b"")
    before = _snapshot(job)
    with pytest.raises(train.ResumeRefused, match=r"(?s)step-2: optimizer\.pt cannot be read.*step-1: rng\.pt"):
        train.run(cfg, resume=True)
    assert _snapshot(job) == before


def test_a_file_that_cannot_be_opened_is_not_called_damaged(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """A locked file or too little memory says nothing about the content: no step back to an older checkpoint."""
    job, cfg = _run_to(tmp_path, tiny_model_dir, re_jsonl, 2)
    real = ckptio.torch.load

    def load(path, *a, **k):
        if Path(path).name == "optimizer.pt":
            raise PermissionError(13, "Access is denied", str(path))
        return real(path, *a, **k)

    monkeypatch.setattr(ckptio.torch, "load", load)
    with pytest.raises(train.ResumeRefused, match=r"step-2: optimizer\.pt cannot be read \(PermissionError"):
        train.run(cfg, resume=True)
    assert ckptio.list_steps(job) == [1, 2]


def test_a_save_reaches_the_disk_before_the_rename(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    order = []
    sync, rename = os.fsync, os.rename
    monkeypatch.setattr(os, "fsync", lambda fd: (order.append("sync"), sync(fd))[1])
    monkeypatch.setattr(os, "rename", lambda a, b: (order.append("rename"), rename(a, b))[1])
    _run_to(tmp_path, tiny_model_dir, re_jsonl, 1)
    assert order.index("rename") >= len(ckptio.FILES)


def test_the_export_names_a_damaged_checkpoint(tmp_path, tiny_model_dir, re_jsonl):
    job, _ = _run_to(tmp_path, tiny_model_dir, re_jsonl, 1)
    (ckptio.step_dir(job, 1) / "lora.safetensors").write_bytes(b"\0" * 64)
    with pytest.raises(ckptio.CheckpointError, match=r"step-1: lora\.safetensors cannot be read"):
        ckptio.lora_from_checkpoint(ckptio.step_dir(job, 1))


# ------------------------------------------------------------------------------------------------ 2: a locked folder
def _locked(monkeypatch, tries: int | None):
    """os.rename of a temporary checkpoint is refused `tries` times (None: always); waiting takes no time."""
    real, clock, seen = os.rename, [0.0], []

    def rename(a, b, **k):
        if ".tmp-step-" in str(a) and (tries is None or len(seen) < tries):
            seen.append(str(a))
            raise PermissionError(13, "Access is denied", str(a))
        return real(a, b, **k)

    class Time:  # checkpoint.py's clock alone
        time = staticmethod(__import__("time").time)
        monotonic = staticmethod(lambda: clock[0])
        sleep = staticmethod(lambda s: clock.__setitem__(0, clock[0] + s))

    monkeypatch.setattr(os, "rename", rename)
    monkeypatch.setattr(ckptio, "time", Time)
    return seen


def test_a_checkpoint_folder_locked_for_a_while_is_waited_for(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    seen = _locked(monkeypatch, 20)
    job = tmp_path / "job"
    res = train.run(make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 2, "eval_every": 0}))
    assert res["state"] == "done" and len(seen) == 20 and ckptio.list_steps(job) == [2]
    assert (job / "train.log").read_text(encoding="utf-8").count("waiting up to") == 1


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to rename a folder with an open file")
def test_a_really_open_file_holds_the_rename_up(tmp_path):
    """No simulation: a file of the folder is open in this process for 2 s (longer than the old 0.75 s of retries)."""
    import threading

    src, dst = tmp_path / ".tmp-step-1-1-aa", tmp_path / "step-1"
    src.mkdir()
    (src / "optimizer.pt").write_bytes(b"x")
    f = open(src / "optimizer.pt", "rb")
    with pytest.raises(PermissionError):
        os.rename(src, dst)
    t = threading.Timer(2.0, f.close)
    t.start()
    try:
        ckptio._rename(src, dst)
    finally:
        t.join()
    assert (dst / "optimizer.pt").read_bytes() == b"x" and not src.exists()


def test_a_checkpoint_that_stays_locked_is_kept_and_resumed(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    over = dict(train={"max_steps": 4, "eval_every": 0, "save_every": 2})
    whole = train.run(make_cfg(tmp_path / "whole", tiny_model_dir, re_jsonl, **over))
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, **over)
    with monkeypatch.context() as m:
        _locked(m, None)
        with pytest.raises(ckptio.CheckpointError, match="complete and kept as") as e:
            train.run(cfg)
    kept = [p for p in (job / "checkpoints").iterdir()]
    assert len(kept) == 1 and str(kept[0]) in str(e.value) and ckptio.is_complete(kept[0])
    assert ckptio.list_steps(job, complete_only=False) == [] and status(job)["state"] == "failed"
    with pytest.raises(train.TrainError, match="already has checkpoints"):  # a fresh run must not mix with it
        train.run(cfg)
    with monkeypatch.context() as m:  # still locked at the resume: said so, still kept
        _locked(m, None)
        with pytest.raises(ckptio.CheckpointError, match="close the program"):
            train.run(cfg, resume=True)
    assert ckptio.is_complete(kept[0])
    res = train.run(cfg, resume=True)
    assert res["state"] == "done" and res["resumed_from"] == 2 and res["losses"] == whole["losses"]
    assert sorted(p.name for p in (job / "checkpoints").iterdir()) == ["step-2", "step-4"]
    assert_same_tensors(lora_tensors(ckptio.step_dir(job, 4)), lora_tensors(ckptio.step_dir(tmp_path / "whole", 4)))


def test_temporary_folders_kept_and_swept(tmp_path):
    """A torn one of an earlier process goes at the next save; a complete one only once its step is in place."""
    root = tmp_path / "checkpoints"
    for name, files in ((".tmp-step-3-1-ab", ckptio.FILES), (".tmp-step-4-1-ab", ckptio.FILES[:2])):
        (root / name).mkdir(parents=True)
        for f in files:
            (root / name / f).write_bytes(b"")
    ckptio._sweep_tmp(root)
    assert [p.name for p in root.iterdir()] == [".tmp-step-3-1-ab"] and ckptio.latest(tmp_path) is None
    assert ckptio.candidates(tmp_path) == [(3, root / ".tmp-step-3-1-ab")]
    ckptio._drop_superseded(tmp_path, 2)
    assert ckptio.kept_tmp(tmp_path)
    ckptio._drop_superseded(tmp_path, 3)
    assert not ckptio.kept_tmp(tmp_path)


# ------------------------------------------------------------------------------------------------ 3: the status
KEEP = ("step", "steps", "losses", "held_out", "checkpoints", "exports", "epoch")


def test_a_resume_that_ends_early_keeps_the_runs_status(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 5, "eval_every": 2})
    train.run(cfg, on_step=stop_at(3))
    before = {k: status(job)[k] for k in KEEP}
    assert before["step"] == 3 and len(before["losses"]) == 3 and before["held_out"] and before["exports"]

    with monkeypatch.context() as m:
        real = train.Trainer.prepare_data
        m.setattr(train.Trainer, "prepare_data", lambda self, b: (real(self, b), (job / "STOP").write_text("")))
        res = train.run(cfg, resume=True)
    st = status(job)
    assert res["state"] == "stopped" and res["step"] == 3 and res["checkpoint"] == str(ckptio.step_dir(job, 3))
    assert len(res["losses"]) == 3 and res["held_out"] == before["held_out"]
    assert st["stop_reason"].endswith("nothing was saved (the checkpoint step-3 stands)")
    assert {k: st[k] for k in KEEP} == before
    # that STOP is from an earlier stop: seconds old, not within the same tick of the clock as the next resume's start
    old = time.time() - 10
    os.utime(job / "STOP", (old, old))

    with monkeypatch.context() as m:
        def fail(self):
            raise train.TrainError("the card is taken")

        m.setattr(train.Trainer, "load_model", fail)
        with pytest.raises(train.TrainError, match="the card is taken"):
            train.run(cfg, resume=True)
    st = status(job)
    assert st["state"] == "failed" and {k: st[k] for k in KEEP} == before

    done = train.run(cfg, resume=True)  # and the history is there once, not twice
    st = status(job)
    assert done["state"] == "done" and [x[0] for x in st["losses"]] == [1, 2, 3, 4, 5]
    assert st["exports"] == {"peft": "export/peft"}


def test_an_old_logits_check_is_not_kept_for_a_new_export(tmp_path, tiny_model_dir, re_jsonl):
    job, cfg = _run_to(tmp_path, tiny_model_dir, re_jsonl, 2, total=3)
    st = status(job)
    st["logits_check"] = {"passed": True}
    (job / "status.json").write_text(json.dumps(st), encoding="utf-8")
    seen = []
    train.run(cfg, resume=True, on_step=lambda t, s: seen.append(t.status.data.get("logits_check")))
    assert seen == [{"passed": True}] and "logits_check" not in status(job)


# ------------------------------------------------------------------------------------------------ 4: lost probes
def _killed_in_probes(monkeypatch, cfg, at: int):
    real = evals.Evaluator.run_probes

    def killed(self, step):
        if step == at:
            raise KeyboardInterrupt
        return real(self, step)

    with monkeypatch.context() as m:
        m.setattr(evals.Evaluator, "run_probes", killed)
        with pytest.raises(KeyboardInterrupt):
            train.run(cfg)


@pytest.mark.parametrize("at,save_every", [(3, 0), (2, 2)], ids=["last", "between"])
def test_probes_lost_to_a_kill_are_made_on_resume(tmp_path, tiny_model_dir, re_jsonl, monkeypatch, at, save_every):
    probes = write_jsonl(tmp_path / "p.jsonl", [{"id": "a", "prompt": "hi", "max_new_tokens": 3}])
    cfg = make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl, eval={"probes": str(probes)},
                   train={"max_steps": 3, "eval_every": 0, "save_every": save_every})
    _killed_in_probes(monkeypatch, cfg, at)
    res = train.run(cfg, resume=True)
    assert res["state"] == "done" and res["resumed_from"] == at
    st = status(tmp_path / "job")
    assert st["probes"]["done_steps"] == ([0, 3] if at == 3 else [0, 2, 3]) and st["eval_errors"] == []


def test_a_stops_checkpoint_gets_no_probes_on_resume(tmp_path, tiny_model_dir, re_jsonl):
    """A STOP does not wait for probes, and neither does the resume after it."""
    probes = write_jsonl(tmp_path / "p.jsonl", [{"id": "a", "prompt": "hi", "max_new_tokens": 3}])
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, eval={"probes": str(probes)},
                   train={"max_steps": 3, "eval_every": 0, "save_every": 2})
    train.run(cfg, on_step=stop_at(1))
    train.run(cfg, resume=True)
    assert status(job)["probes"]["done_steps"] == [0, 2, 3]


# ------------------------------------------------------------------------------------------------ 5: the ETA
def test_eta_with_a_pause_after_every_step(tmp_path, tiny_model_dir, re_jsonl):
    eta = []
    train.run(make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl, train={"max_steps": 4, "eval_every": 1}),
              on_step=lambda t, s: eta.append(t.status.data["eta_seconds"]))
    assert len(eta) == 4 and None not in eta
    now = [0.0]
    st = StatusWriter(tmp_path / "s", "j", 10, clock=lambda: now[0], vram=lambda: None)
    for s in (1, 2):
        now[0] += 100
        st.step(s, 1.0, 1e-4, seconds=3.0)
        st.set_state("evaluating")
        st.set_state("training")
    assert st.data["eta_seconds"] == 24


# ------------------------------------------------------------------------------------------------ 6, 7, 8: the config
def test_blank_values_mean_the_default():
    base = rcfg.from_dict(_raw())
    blank = {"train": ["warmup_steps", "weight_decay", "seed", "eval_every", "save_every", "lr", "tokens_per_step"],
             "eval": ["probes", "pairs", "probe_every"], "gpus": ["split_plan"], "memory": ["ce_chunk"]}
    for sec, keys in blank.items():
        cfg = rcfg.from_dict(_raw(**{sec: dict.fromkeys(keys)}))
        assert rcfg.to_dict(cfg) == rcfg.to_dict(base)
    assert rcfg.from_dict(_raw(train={"epochs": None, "max_steps": 5})).train.epochs == 0
    assert rcfg.from_dict(_raw(train={"epochs": None})).train.epochs == 2.0
    # these had a meaning of their own when blank (off, none): an existing run keeps it, and its hash
    cfg = rcfg.from_dict(_raw(train={"max_grad_norm": None}, lora={"exclude": None, "rslora": None},
                              memory={"activation_offload": None}, export={"gguf": None, "logits_check": None}))
    assert cfg.train.max_grad_norm is None and cfg.lora.exclude is None and cfg.lora.rslora is None
    assert cfg.memory.activation_offload is None and cfg.export.gguf is None and cfg.export.logits_check is None


@pytest.mark.parametrize("over,key", [({"warmup_steps": -10}, "warmup_steps"), ({"weight_decay": -0.1}, "weight_decay"),
                                      ({"seed": "abc"}, "seed"), ({"lr": "fast"}, "lr"), ({"lr": [1]}, "lr"),
                                      ({"warmup_steps": "2.5"}, "warmup_steps")])
def test_wrong_numbers_are_refused_by_name(over, key):
    with pytest.raises(rcfg.ConfigError, match=rf"train\.{key} "):
        rcfg.from_dict(_raw(train=over))


def test_numbers_given_as_text_are_numbers():
    texts = ("lr: 1e-4", "lr: 0.0001", "lr: 1.0e-4", "lr: 1E-4", "{lr: 1e-4, seed: '1234', warmup_steps: '1e1'}")
    cfgs = [rcfg.from_dict(_raw(train=yaml.safe_load(t))) for t in texts]
    assert {rcfg.training_hash(c) for c in cfgs} == {rcfg.training_hash(rcfg.from_dict(_raw()))}
    assert cfgs[-1].train.warmup_steps == 10 and isinstance(cfgs[-1].train.seed, int)
    assert rcfg.from_dict(_raw(lora={"rslora": True}, memory={"keep_blocks": "auto"})).lora.rslora is True


def _old_hash(raw: dict) -> str:
    """training_hash as a version wrote it that kept the text of a number."""
    cfg = rcfg.from_dict(raw)
    cfg.train.lr = raw["train"]["lr"]
    return rcfg.training_hash(cfg)


def test_a_run_whose_lr_was_text_still_resumes(tmp_path, tiny_model_dir, re_jsonl):
    job, cfg = _run_to(tmp_path, tiny_model_dir, re_jsonl, 1, total=2)
    ckpt = ckptio.step_dir(job, 1)
    saved = trainer_state(ckpt)["config"]
    saved["train"]["lr"] = "1e-3"
    old = _old_hash(saved)
    assert old != rcfg.training_hash(cfg)
    ckptio.update_state(ckpt, config=saved, training_hash=old)
    other = make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 2, "eval_every": 0, "seed": 8})
    with pytest.raises(train.ResumeRefused, match=r"changed \(train\.seed: 7 -> 8\)"):  # and lr is not listed
        train.run(other, resume=True)
    assert train.run(cfg, resume=True)["state"] == "done"
    assert not rcfg.same_training("x", {"unknown": 1}, cfg) and not rcfg.same_training("x", None, cfg)


def test_a_moved_data_file_is_not_a_changed_setting():
    saved = rcfg.to_dict(rcfg.from_dict(_raw()))
    moved = _raw(data={"sources": ["elsewhere/a.jsonl"]}, train={"lr": 0.01})
    assert train.config_changes(saved, rcfg.from_dict(moved)) == ["train.lr: 0.0001 -> 0.01"]
    kind = _raw(data={"sources": [{"path": "a.jsonl", "kind": "chat"}]})
    assert train.config_changes(saved, rcfg.from_dict(kind)) == [
        'data.sources: [{"kind": "auto"}] -> [{"kind": "chat"}]']
    del saved["data"]["sources"]
    assert any(c.startswith("data.sources: ") for c in train.config_changes(saved, rcfg.from_dict(_raw())))


# ------------------------------------------------------------------------------------------------ 22, 45
def test_a_checkpoint_that_lists_no_bin_weights_resumes_with_a_warning(tmp_path, tiny_model_dir, monkeypatch, caplog):
    cfg = rcfg.from_dict(_raw(model={"path": str(tiny_model_dir)}))
    now = {"path": str(tiny_model_dir), "base_format": "int8", "kind": "local", "config_sha256": "c",
           "shards": {"pytorch_model.bin": {"size": 1, "sha256": "a" * 64}}}
    monkeypatch.setattr(train, "base_identity", lambda *a, **k: copy.deepcopy(now))
    old = {"base": {**now, "shards": {}}}
    with caplog.at_level(logging.WARNING, logger="rulzllm"):
        assert train.check_resume_base(Path("step-1"), old, cfg)[2] == now
    assert "records no weight files" in caplog.text
    with pytest.raises(train.ResumeRefused, match=r"config\.json sha256"):  # the rest is still compared
        train.check_resume_base(Path("step-1"), {"base": {**now, "shards": {}, "config_sha256": "d"}}, cfg)
    now["shards"] = {"model.safetensors": {"size": 1, "sha256": "a" * 64}}
    with pytest.raises(train.ResumeRefused, match=r"model\.safetensors is new"):
        train.check_resume_base(Path("step-1"), old, cfg)


@pytest.mark.parametrize("gap,text,other", [(1e-5, "too little to prove the conversion", "does not match"),
                                            (1e-2, "does not match", "too little"),
                                            (float("nan"), "does not match", "too little")])
def test_the_logits_check_warning_says_what_was_measured(tmp_path, tiny_model_dir, re_jsonl, monkeypatch, gap, text,
                                                         other):
    from rulzllm.export import __main__ as cli

    real = cli.export_job

    def export_job(job_dir, step=None, **k):
        if not k["do_gguf"]:
            return real(job_dir, step, **k)
        return {"out_dir": str(job_dir), "logits_check": {"passed": False, "gap": gap, "gap_limit": 2.4e-4, "G": 1e-5,
                                                          "effect": 5e-3, "effect_min": 1.2e-2}}

    monkeypatch.setattr(cli, "export_job", export_job)
    job = tmp_path / "job"
    train.run(make_cfg(job, tiny_model_dir, re_jsonl, export={"gguf": True, "logits_check": True},
                       train={"max_steps": 1, "eval_every": 0}))
    log = (job / "train.log").read_text(encoding="utf-8")
    assert text in log and other not in log and status(job)["logits_check"]["passed"] is False


# ------------------------------------------------------------------------------------------------ 48: the run lock
HOLD = """import sys
sys.path.insert(0, sys.argv[1])
from rulzllm.runlock import RunLock
print(RunLock(sys.argv[2]).acquire(), flush=True)
sys.stdin.readline()
"""


def _holder(job: Path):
    p = subprocess.Popen([sys.executable, "-c", HOLD, str(Path(train.__file__).resolve().parents[1]), str(job)],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "True"
    return p


def test_run_lock(tmp_path, monkeypatch):
    from rulzllm import runlock

    monkeypatch.setattr(runlock, "ACQUIRE_SECONDS", 0.1)
    assert not runlock.is_held(tmp_path / "none") and not (tmp_path / "none").exists()
    assert not runlock.is_held(tmp_path) and list(tmp_path.iterdir()) == []
    lock = runlock.RunLock(tmp_path)
    assert lock.acquire() and lock.acquire() and runlock.is_held(tmp_path)
    assert not os.get_inheritable(lock._fd)
    assert not runlock.RunLock(tmp_path).acquire()
    with pytest.raises(BlockingIOError):
        with runlock.RunLock(tmp_path):
            pass
    assert (tmp_path / runlock.RUN_LOCK_FILE).read_bytes() == b""  # readable while it is held
    lock.release()
    lock.release()
    assert not runlock.is_held(tmp_path)
    with runlock.RunLock(tmp_path):  # is_held() did not keep it
        assert runlock.is_held(tmp_path)
    p = _holder(tmp_path)
    try:
        assert runlock.is_held(tmp_path) and not runlock.RunLock(tmp_path).acquire()
    finally:
        p.kill()
        p.communicate()
    assert not runlock.is_held(tmp_path) and runlock.RunLock(tmp_path).acquire()  # a dead holder holds nothing


def test_a_file_system_without_locks_warns_and_goes_on(tmp_path, monkeypatch, caplog):
    import errno

    from rulzllm import runlock

    def no_locks(fd, **k):
        raise OSError(errno.EINVAL, "no locks here")

    monkeypatch.setattr(runlock, "_lock", no_locks)
    with caplog.at_level(logging.WARNING, logger="rulzllm"):
        lock = runlock.RunLock(tmp_path)
        assert lock.acquire()
        lock.release()
    assert "cannot be locked" in caplog.text and not runlock.is_held(tmp_path)


def test_a_second_trainer_in_the_folder_is_refused(tmp_path, tiny_model_dir, re_jsonl):
    from rulzllm import runlock

    job, cfg = _run_to(tmp_path, tiny_model_dir, re_jsonl, 1, total=3)  # (leaves its STOP file there)
    assert not runlock.is_held(job)
    p = _holder(job)
    try:
        before = _snapshot(job)
        assert "STOP" in before
        with pytest.raises(train.TrainError, match="another trainer is running in"):
            train.run(cfg, resume=True)
        assert _snapshot(job) == before
    finally:
        p.communicate("\n")
    held = []
    assert train.run(cfg, resume=True, on_step=lambda t, s: held.append(runlock.is_held(job)))["state"] == "done"
    assert held == [True, True] and not runlock.is_held(job)


def test_a_resume_beside_a_live_run_changes_nothing(tmp_path, tiny_model_dir, re_jsonl):
    """Two real runs in one folder: the second is refused, the first goes on as if nothing happened."""
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 3, "eval_every": 0, "save_every": 1})
    second = []

    def on_step(trainer, step):
        if step == 2:
            with pytest.raises(train.TrainError, match="another trainer is running in"):
                train.run(cfg, resume=True)
            second.append(step)

    res = train.run(cfg, on_step=on_step)
    assert second == [2] and res["state"] == "done" and ckptio.list_steps(job) == [1, 2, 3]
    assert "resuming run" not in (job / "train.log").read_text(encoding="utf-8")


def test_the_run_lock_is_given_back_after_a_failure(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    from rulzllm import runlock

    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 1, "eval_every": 0})

    def fail(self):
        assert runlock.is_held(job)
        raise RuntimeError("broken")

    with monkeypatch.context() as m:
        m.setattr(train.Trainer, "load_model", fail)
        with pytest.raises(RuntimeError, match="broken"):
            train.run(cfg)
    assert not runlock.is_held(job)
    assert train.run(cfg)["state"] == "done"  # the lock file does not make the folder one that holds a run
