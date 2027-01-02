"""Saves that fail while training goes on, a state written again at the same step, the loss watch's exclusions and
retried steps, and adam_eps over a resume."""
import dataclasses
import json
import os
import random
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from safetensors import SafetensorError

from rulztrainer import atomic
from rulztrainer import dataset as D
from rulztrainer import lora as L
from rulztrainer import trainer as T
from rulztrainer.config import TrainConfig
from rulztrainer.losswatch import LossWatch, _caption_hash
from test_ema import _trainer, lora
from test_run_safety import _go, _job, _status, rig  # noqa: F401


# ---------------------------------------------------------------- saves that fail between steps
def _disk(monkeypatch, fails):
    """The real writers on a disk that is full while fails(file name) says so, with the errors a full disk raises in
    safetensors (its own class) and in torch.save (a RuntimeError)."""
    real_file, real_save = atomic.save_file, torch.save

    def save_file(tensors, filename, metadata=None):
        if fails(str(filename)):
            raise SafetensorError("Error while serializing: I/O error: No space left on device (os error 28)")
        return real_file(tensors, filename, metadata=metadata)

    def save(obj, f, *a, **k):
        if fails(str(f)):
            raise RuntimeError("basic_ios::clear: iostream error")
        return real_save(obj, f, *a, **k)

    monkeypatch.setattr(atomic, "save_file", save_file)
    monkeypatch.setattr(torch, "save", save)


def test_one_failed_checkpoint_does_not_end_the_run(rig, monkeypatch, caplog):  # noqa: F811
    cfg, _, _ = rig
    cfg.save_every = 2
    _disk(monkeypatch, lambda name: "job_000002" in name)
    shown, real = [], T.Trainer._periodic_save
    monkeypatch.setattr(T.Trainer, "_periodic_save", lambda self, *a: (
        real(self, *a), shown.append(self.status.data.get("side_job_error")))[0])
    _go(cfg)
    st = _status(cfg)
    assert st["stage"] == "finished" and st["step"] == 6
    assert "Saving at step 2" in shown[0] and "Saving at step 2 failed" in caplog.text
    assert shown[1] is None and "side_job_error" not in st  # (the save at step 4 worked: nothing is wrong any more)
    assert sorted(p.name for p in _job(cfg).glob("*.safetensors")) == ["job.safetensors", "job_000004.safetensors"]


def test_a_disk_that_stays_full_ends_the_run_at_the_third_checkpoint(rig, monkeypatch):  # noqa: F811
    cfg, _, _ = rig
    cfg.save_every, cfg.steps = 1, 8
    _disk(monkeypatch, lambda name: "job_" in name)
    with pytest.raises(SafetensorError):
        _go(cfg)
    st = _status(cfg)
    assert T.SAVE_FAIL_LIMIT == 3 and st["stage"] == "error" and st["step"] == 3


def test_a_failed_final_save_still_fails_the_run(rig, monkeypatch):  # noqa: F811
    cfg, _, _ = rig
    cfg.steps = 2
    _disk(monkeypatch, lambda name: name.rpartition("job.safetensors")[1] != "")
    with pytest.raises(SafetensorError):
        _go(cfg)


def test_a_failed_state_does_not_end_the_run_and_leaves_no_half_folder(rig, monkeypatch):  # noqa: F811
    cfg, _, _ = rig
    cfg.save_state, cfg.save_state_every, cfg.keep_states = True, 2, 0
    _disk(monkeypatch, lambda name: "state_000004" in name and "train_state" in name)
    _go(cfg)
    st = _status(cfg)
    assert st["stage"] == "finished" and "training state at step 4" in st["side_job_error"]
    assert sorted(p.name for p in _job(cfg).glob("*state_*")) == ["state_000002", "state_000006"]


def test_a_failed_fine_tune_save_waits_for_the_next_cycle():
    t = T.Trainer.__new__(T.Trainer)
    t.save_fails, t.ft, t.ft_pending_save = 0, object(), False
    t.status = SimpleNamespace(update=lambda **k: None)

    def broken(injected, step):
        raise OSError(28, "No space left on device")

    t.save = broken
    t._periodic_save({}, 10)
    assert t.ft_pending_save and t.save_fails == 1
    t.save = lambda injected, step: None
    t._periodic_save({}, 20)
    assert t.save_fails == 0


# ---------------------------------------------------------------- a state of a step that has one already
def test_a_stop_at_a_saved_state_never_loses_it(rig, monkeypatch):  # noqa: F811
    """Stopped at the step whose state was just written: the final save writes it again, and fails."""
    cfg, _, _ = rig
    cfg.save_state, cfg.save_state_every, cfg.keep_states = True, 2, 1
    original, calls = T.Trainer.save_state, []

    def save_state(self, step, *a, **k):
        calls.append(step)
        out = original(self, step, *a, **k)
        if step == 4:
            self.stop_file.write_text("")
        return out

    monkeypatch.setattr(T.Trainer, "save_state", save_state)
    _disk(monkeypatch, lambda name: len(calls) == 3 and "train_state" in name)
    _go(cfg)
    assert calls == [2, 4, 4] and _status(cfg)["stage"] == "finished"
    assert [p.name for p in _job(cfg).glob("*state_*")] == ["state_000004"]
    state = _job(cfg) / "state_000004"
    assert (state / "lora.safetensors").is_file()
    assert torch.load(state / "train_state.pt", weights_only=False)["step"] == 4


def _saver(tmp_path):
    model, inj = lora()
    tr = _trainer(tmp_path, inj, model)
    tr.cfg.optimizer = "adamw"
    opt = T.build_optimizer(tr.cfg, list(L.lora_parameters(inj)))
    return tr, (inj, opt, T.build_scheduler(tr.cfg, opt), torch.Generator(), random.Random(0))


def test_the_old_state_is_whole_until_the_new_one_is(tmp_path, monkeypatch):
    tr, args = _saver(tmp_path)
    state = tr.save_state(1, *args)
    (state / "mark").write_text("first", encoding="utf-8")

    class Killed(BaseException):
        pass

    def killed(*a, **k):
        assert (state / "train_state.pt").is_file() and (state / "mark").is_file()
        raise Killed

    with monkeypatch.context() as m:
        m.setattr(torch, "save", killed)
        with pytest.raises(Killed):
            tr.save_state(1, *args)
    assert (state / "train_state.pt").is_file() and (state / "lora.safetensors").is_file()
    left = tr.job_dir / ".state_000001.new"  # as a process that died without unwinding leaves it
    left.mkdir()
    (left / "lora.safetensors").write_bytes(b"half")
    assert tr.save_state(1, *args) == state
    assert not (state / "mark").exists() and not list(tr.job_dir.glob(".state_*"))


@pytest.mark.parametrize("locked", ["old", "new"])
def test_a_locked_state_folder_stays_as_it_was(tmp_path, monkeypatch, caplog, locked):
    tr, args = _saver(tmp_path)
    state = tr.save_state(1, *args)
    (state / "mark").write_text("first", encoding="utf-8")
    real = atomic.os.replace

    def replace(src, dst):
        if str(src).endswith("state_000001" if locked == "old" else ".new"):
            raise PermissionError("a file in it is open (Windows)")
        return real(src, dst)

    monkeypatch.setattr(atomic.os, "replace", replace)
    monkeypatch.setattr(atomic.time, "sleep", lambda s: None)
    assert tr.save_state(1, *args) is None
    assert "step 1 not saved" in caplog.text
    assert (state / "mark").is_file() and (state / "train_state.pt").is_file()
    assert not list(tr.job_dir.glob(".state_*"))


def test_a_scan_of_the_new_state_is_waited_out(tmp_path, monkeypatch):
    """Windows moves no folder while a scanner reads a file in it, and the new files are scanned as they appear."""
    tr, args = _saver(tmp_path)
    state = tr.save_state(1, *args)
    (state / "mark").write_text("first", encoding="utf-8")
    real, scans = atomic.os.replace, []

    def replace(src, dst):
        if str(src).endswith(".new") and len(scans) < 3 * atomic.REPLACE_TRIES:
            scans.append(src)
            raise PermissionError("a scanner reads it")
        return real(src, dst)

    monkeypatch.setattr(atomic.os, "replace", replace)
    monkeypatch.setattr(atomic.time, "sleep", lambda s: None)
    assert tr.save_state(1, *args) == state and not (state / "mark").exists()
    assert not list(tr.job_dir.glob(".state_*"))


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


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to move a folder with an open file in it")
def test_a_real_reader_of_the_new_state_is_waited_out(tmp_path, monkeypatch):
    tr, args = _saver(tmp_path)
    state = tr.save_state(1, *args)
    (state / "mark").write_text("first", encoding="utf-8")
    held = _reader_for(monkeypatch, atomic.os, lambda src: src.endswith(".new"))
    assert tr.save_state(1, *args) == state and not (state / "mark").exists()
    assert held and not list(tr.job_dir.glob(".state_*"))


# ---------------------------------------------------------------- the loss watch
def _rows(cfg) -> list[dict]:
    text = (_job(cfg) / "per_image_loss.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def test_a_picture_excluded_before_is_never_trained(rig):  # noqa: F811
    cfg, _, _ = rig
    cfg.loss_watch, cfg.batch_size = True, 1
    items = D.scan_dataset(cfg)
    path = cfg.resolved_cache_dir() / "excluded.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({items[0].key: {"caption_hash": _caption_hash(items[0].caption), "epoch": 9}}),
                    encoding="utf-8")
    tr = _go(cfg)
    assert {r["image"] for r in _rows(cfg)} == {it.key for it in items[1:]}
    assert tr.loss_watch.stats[items[0].key].seen == 0


def test_a_step_trained_again_after_out_of_memory_is_read_once(rig, monkeypatch):  # noqa: F811
    cfg, _, _ = rig
    cfg.loss_watch, cfg.gradient_accumulation, cfg.steps = True, 3, 2
    calls, real = [0], T.elementwise_loss

    def loss(*a, **k):
        calls[0] += 1
        if calls[0] == 3:
            raise torch.OutOfMemoryError("the third batch of step 1")
        return real(*a, **k)

    monkeypatch.setattr(T, "elementwise_loss", loss)
    monkeypatch.setattr(T.Trainer, "_shrink_kept_blocks", lambda self: True)
    _go(cfg)
    assert calls[0] == 9  # 3, the same 3 again, 3
    assert Counter(r["step"] for r in _rows(cfg)) == {1: 3, 2: 3}


def test_saving_exclusions_keeps_other_datasets_records(tmp_path):
    item = D.Item(image=tmp_path / "a.png", caption="c", width=64, height=64, latent_path=tmp_path / "l",
                  latent_flip_path=None, text_path=tmp_path / "t")
    path = tmp_path / "excluded.json"
    other = {"caption_hash": "abc", "epoch": 9}
    path.write_text(json.dumps({"/other/x.png": other, item.key: {"caption_hash": "an older caption", "epoch": 1}}),
                    encoding="utf-8")
    watch = LossWatch(TrainConfig(), [item], tmp_path, path)
    watch._save_exclusions()  # nothing excluded: this run's own record goes with its caption, the other one stays
    assert json.loads(path.read_text(encoding="utf-8")) == {"/other/x.png": other}
    watch.stats[item.key].excluded = True
    watch._save_exclusions()
    assert set(json.loads(path.read_text(encoding="utf-8"))) == {"/other/x.png", item.key}
    path.write_text("[1, 2", encoding="utf-8")  # half a file: this run's records alone
    watch._save_exclusions()
    assert set(json.loads(path.read_text(encoding="utf-8"))) == {item.key}


# ---------------------------------------------------------------- adam_eps over a resume
def test_a_resumed_adamw_takes_the_configs_epsilon(tmp_path, caplog):
    tr, (inj, opt, sched, gen, rng) = _saver(tmp_path)
    state = tr.save_state(1, inj, opt, sched, gen, rng)
    model2, inj2 = lora(seed=1)
    other = _trainer(tmp_path, inj2, model2)
    other.cfg = dataclasses.replace(other.cfg, optimizer="adamw", adam_eps=1e-4)
    opt2 = T.build_optimizer(other.cfg, list(L.lora_parameters(inj2)))
    caplog.set_level("INFO")
    other.load_state(state, inj2, opt2, T.build_scheduler(other.cfg, opt2), gen, rng)
    assert [g["eps"] for g in opt2.param_groups] == [1e-4] * len(opt2.param_groups)
    assert "adam_eps changed" in caplog.text
