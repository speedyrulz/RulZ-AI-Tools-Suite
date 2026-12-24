"""Real tiny runs that keep the best checkpoint, stop early and export the best one (rulzllm.train, rulzllm.helper).
CPU, fp32, the tiny Qwen3. The tiny model's held-out loss only ever falls, so these runs really measure it and then
write down a scripted number instead: what is kept and when a run ends depends on the numbers alone."""
from __future__ import annotations

import pytest
import torch

from rulzllm import checkpoint as ckptio
from rulzllm import keep, train
from rulzllm.evals import probes
from test_evals_train import files, same_run  # noqa: F401  (files: a fixture)
from test_helper import drain, make_job, new_helper
from test_model_common import model_dir  # noqa: F401  (a fixture)
from test_train_support import assert_same_tensors, lora_tensors, make_cfg, status, stop_at, trainer_state

# every second step; the best is step 4, then two that are worse
WORSE = {0: 6.0, 2: 5.0, 4: 4.0, 6: 4.5, 8: 4.5, 10: 4.2, 12: 4.1}


@pytest.fixture
def script(monkeypatch):
    """script({step: loss}): what the held-out measurements of the following runs say."""
    real = train.Trainer.evaluate

    def use(losses):
        def evaluate(self):
            loss = real(self)
            if loss is None or self.step not in losses:
                return loss
            self.held_out[-1][1] = losses[self.step]
            self.status.update(held_out=[list(x) for x in self.held_out])
            return losses[self.step]

        monkeypatch.setattr(train.Trainer, "evaluate", evaluate)

    return use


def cfg_of(job, model, rows, **over):
    tr = {"max_steps": 12, "epochs": 0, "eval_every": 2, "save_every": 5, "keep_checkpoints": 1}
    return make_cfg(job, model, rows, train={**tr, **over.pop("train", {})}, **over)


def on_disk(job):
    return ckptio.list_steps(job, complete_only=False)


def watch(monkeypatch):
    """[(step, the checkpoints on disk, those marked extra)] after every step of the following runs."""
    seen, real = [], train.Trainer.eval_after_step

    def after(self, **kw):
        steps = on_disk(self.job)
        seen.append((self.step, steps, [s for s in steps if trainer_state(ckptio.step_dir(self.job, s)).get("extra")]))
        return real(self, **kw)

    monkeypatch.setattr(train.Trainer, "eval_after_step", after)
    return seen


# ------------------------------------------------------------------------------------------------ the best checkpoint
def test_a_new_best_off_the_grid_is_saved_and_the_one_before_goes(tmp_path, tiny_model_dir, re_jsonl, files, script,
                                                                  monkeypatch):
    pf, qf = files
    ev = {"probes": str(pf), "pairs": [str(qf)], "pairs_every": 5, "max_new_tokens": 3}
    script({0: 6.0, 2: 5.0, 4: 4.0, 6: 4.5, 8: 3.0, 10: 3.5, 12: 3.6})
    plain = train.run(cfg_of(tmp_path / "plain", tiny_model_dir, re_jsonl, eval=ev))
    seen = watch(monkeypatch)
    job = tmp_path / "best"
    res = train.run(cfg_of(job, tiny_model_dir, re_jsonl, train={"keep_best": True}, eval=ev))
    at = {step: (disk, extra) for step, disk, extra in seen}
    assert at[2] == ([2], [2]) and at[3] == at[2]
    assert at[4] == ([4], [4])  # better: the one before goes, only once this one is in place
    assert at[5] == ([4, 5], [4]) and at[6] == at[5]
    assert at[8] == ([5, 8], [8])  # the extra one does not take the one keep_checkpoints place
    assert at[10] == ([8, 10], [8]) and at[12] == ([8, 12], [8])
    st = status(job)
    assert st["checkpoints"] == ["checkpoints/step-8", "checkpoints/step-12"] and st["state"] == "done"
    assert "early_stopped" not in st and "best_export" not in st
    # nothing about the training or what is evaluated changed
    same_run(tmp_path / "plain", job, plain, res)
    assert probes.done_steps(job) == probes.done_steps(tmp_path / "plain") == [0, 5, 10, 12]
    assert [r[0] for r in st["preference"]] == [0, 5, 10, 12]
    assert on_disk(tmp_path / "plain") == [12]


def test_pins_set_during_a_run_and_pins_that_cannot_be_read(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    monkeypatch.setattr(keep, "WAIT_SECONDS", 0)
    job = tmp_path / "job"
    job.mkdir()
    (job / "pins.json").write_text('{"format": 1, "steps": [2]}', encoding="utf-8")  # an earlier run's: it goes

    def on_step(trainer, step):
        if step == 4:
            keep.set_pin(job, 3, True)
        if step == 7:
            (job / "pins.json").write_text("{", encoding="utf-8")

    cfg = cfg_of(job, tiny_model_dir, re_jsonl, train={"max_steps": 8, "save_every": 1, "eval_every": 0})
    seen = watch(monkeypatch)
    assert train.run(cfg, on_step=on_step)["state"] == "done"
    assert [disk for _, disk, _ in seen] == [[1], [2], [3], [3, 4], [3, 5], [3, 6], [3, 6, 7], [3, 6, 7, 8]]
    assert (job / "train.log").read_text(encoding="utf-8").count("No old checkpoint is deleted") == 2


def test_a_stop_at_an_extra_checkpoint_makes_it_an_ordinary_one(tmp_path, tiny_model_dir, re_jsonl, script):
    script({2: 5.0, 4: 6.0, 6: 4.0, 8: 7.0, 10: 8.0, 12: 9.0})
    job = tmp_path / "job"
    cfg = cfg_of(job, tiny_model_dir, re_jsonl, train={"keep_best": True})
    assert train.run(cfg, on_step=stop_at(6))["state"] == "stopped"
    assert on_disk(job) == [6] and trainer_state(ckptio.step_dir(job, 6))["extra"] is False
    assert status(job)["checkpoints"] == ["checkpoints/step-6"]
    assert train.run(cfg, resume=True)["state"] == "done"
    assert on_disk(job) == [6, 12]


# ------------------------------------------------------------------------------------------------ early stop
def ended_early(job, res, *, step, best, patience, planned=12):
    """Everything says the run ended at `step`; the plan is still there to read."""
    want = {"step": step, "best_step": best, "patience": patience, "planned_steps": planned}
    assert res["state"] == "done" and res["step"] == res["total_steps"] == step and res["planned_steps"] == planned
    assert res["early_stopped"] == want
    st, ts = status(job), trainer_state(ckptio.step_dir(job, step))
    assert st["state"] == "done" and st["step"] == step and st["steps"] == planned and st["early_stopped"] == want
    assert st["eta_seconds"] == 0 and st["error"] is None and st["exports"]["peft"] == "export/peft"
    assert ts["total_steps"] == step and ts["planned_steps"] == planned and ts["early_stopped"] == want
    assert ts.get("extra") is not True and ckptio.list_steps(job)[-1] == step
    return st


@pytest.fixture(scope="module")
def tiny4(tmp_path_factory, tiny_tokenizer):
    from test_train_split import _save_tiny

    return _save_tiny(tmp_path_factory.mktemp("tiny4_keep"), tiny_tokenizer)


@pytest.mark.parametrize("mode", ["one", "two_copies", "split", "train_helper"])
def test_early_stop_ends_the_run_everywhere(tmp_path, tiny4, re_jsonl, files, script, monkeypatch, mode):
    pf, qf = files
    script(WORSE)
    asked, real = [], probes.answer_probes
    monkeypatch.setattr(probes, "answer_probes", lambda *a, **k: (asked.append(k["step"]), real(*a, **k))[1])
    job = tmp_path / mode
    gpus = {"mode": mode, "devices": [0] if mode == "one" else [0, 1]}
    # step 8 is on the save grid, but its probes are due there only as the run's last step
    cfg = cfg_of(job, tiny4, re_jsonl, gpus=gpus, train={"early_stop": 2, "save_every": 2, "keep_best": True},
                 eval={"probes": str(pf), "pairs": [str(qf)], "pairs_every": 5, "probe_every": 3, "max_new_tokens": 3})
    res = train.run(cfg, **({} if mode == "one" else {"devices": ["cpu", "cpu"]}))
    st = ended_early(job, res, step=8, best=4, patience=2)
    assert [r[0] for r in res["held_out"]] == [0, 2, 4, 6, 8] and len(res["losses"]) == 8
    assert on_disk(job) == [4, 8] and st["eval_errors"] == []
    assert st["probes"]["done_steps"][0] == 0 and st["probes"]["last_step"] == 8
    assert st["preference"][-1][0] == 8
    if mode == "train_helper":
        assert st["helper"]["result"] == "finished" and st["helper"]["stop"]["requested"] == "drain"
    else:
        assert asked == [0, 6, 8]  # the last step's once
    assert "Early stop: 2 held-out measurements" in (job / "train.log").read_text(encoding="utf-8")


def test_early_stop_off_the_save_grid_saves_that_step(tmp_path, tiny_model_dir, re_jsonl, script):
    script(WORSE)
    job = tmp_path / "job"
    res = train.run(cfg_of(job, tiny_model_dir, re_jsonl, train={"early_stop": 1}))
    ended_early(job, res, step=6, best=4, patience=1)
    assert on_disk(job) == [6]


def test_early_stop_due_at_the_last_step_is_a_normal_end(tmp_path, tiny_model_dir, re_jsonl, script):
    script(WORSE)
    job = tmp_path / "job"
    res = train.run(cfg_of(job, tiny_model_dir, re_jsonl, train={"early_stop": 2, "max_steps": 8}))
    assert res["state"] == "done" and res["step"] == 8 and res["early_stopped"] is None
    assert "early_stopped" not in status(job)


@pytest.mark.parametrize("raised", [0, 9])
def test_a_resume_with_early_stop_raised_goes_on_as_if_it_never_stopped(tmp_path, tiny_model_dir, re_jsonl, files,
                                                                        script, raised):
    pf, _ = files
    script(WORSE)
    ev = {"probes": str(pf), "max_new_tokens": 3}
    whole = train.run(cfg_of(tmp_path / "whole", tiny_model_dir, re_jsonl, eval=ev))
    job = tmp_path / "job"
    first = train.run(cfg_of(job, tiny_model_dir, re_jsonl, train={"early_stop": 2}, eval=ev))
    ended_early(job, first, step=8, best=4, patience=2)
    res = train.run(cfg_of(job, tiny_model_dir, re_jsonl, train={"early_stop": raised}, eval=ev), resume=True)
    assert res["state"] == "done" and res["resumed_from"] == 8 and res["step"] == res["total_steps"] == 12
    assert res["early_stopped"] is None
    st = status(job)
    assert "early_stopped" not in st and st["steps"] == 12
    assert trainer_state(ckptio.step_dir(job, 12))["early_stopped"] is None
    same_run(tmp_path / "whole", job, whole, res)  # the learning rates too: they followed the plan all along
    lr = [trainer_state(ckptio.step_dir(j, 12))["lr"] for j in (job, tmp_path / "whole")]
    assert lr[0] == lr[1]


def test_a_resume_with_the_same_setting_trains_nothing(tmp_path, tiny_model_dir, re_jsonl, files, script):
    pf, qf = files
    script(WORSE)
    job = tmp_path / "job"
    cfg = cfg_of(job, tiny_model_dir, re_jsonl, train={"early_stop": 2}, eval={"probes": str(pf), "max_new_tokens": 3})
    train.run(cfg)
    ck = ckptio.step_dir(job, 8)
    before = {p.name: p.read_bytes() for p in ck.iterdir()}
    answers = (job / "probes" / "step-8.jsonl").stat().st_mtime_ns
    ran = []
    res = train.run(cfg, resume=True, on_step=lambda t, s: ran.append(s))
    ended_early(job, res, step=8, best=4, patience=2)
    assert ran == [] and {p.name: p.read_bytes() for p in ck.iterdir()} == before
    assert (job / "probes" / "step-8.jsonl").stat().st_mtime_ns == answers


def test_killed_right_after_the_early_stop_save(tmp_path, tiny_model_dir, re_jsonl, files, script, monkeypatch):
    """The checkpoint is there, the last probes, the pairs and the export are not: a resume makes just those."""
    pf, qf = files
    script(WORSE)
    job = tmp_path / "job"
    cfg = cfg_of(job, tiny_model_dir, re_jsonl, train={"early_stop": 2, "save_every": 4},
                 eval={"probes": str(pf), "pairs": [str(qf)], "pairs_every": 5, "probe_every": 5, "max_new_tokens": 3})
    real = train.Trainer.eval_after_step

    def killed(self, **kw):
        if kw["final"]:
            raise SystemExit("killed")
        return real(self, **kw)

    monkeypatch.setattr(train.Trainer, "eval_after_step", killed)
    with pytest.raises(SystemExit):
        train.run(cfg)
    assert ckptio.list_steps(job) == [8] and probes.done_steps(job) == [0] and not (job / "export").exists()
    monkeypatch.setattr(train.Trainer, "eval_after_step", real)
    ran = []
    res = train.run(cfg, resume=True, on_step=lambda t, s: ran.append(s))
    st = ended_early(job, res, step=8, best=4, patience=2)
    assert ran == [] and probes.done_steps(job) == [0, 8] and [r[0] for r in st["preference"]] == [0, 5, 8]


def test_early_stop_switched_on_for_a_resume_ends_it_there(tmp_path, tiny_model_dir, re_jsonl, files, script):
    """A run stopped by hand at step 9, resumed with early_stop 2: due already. Its checkpoint becomes the last one,
    which the helper reads from trainer_state.json."""
    pf, _ = files
    script(WORSE)
    job = tmp_path / "job"
    over = {"eval": {"probes": str(pf), "probe_every": 4, "max_new_tokens": 3},
            "gpus": {"mode": "train_helper", "devices": [0, 1]}}
    first = train.run(cfg_of(job, tiny_model_dir, re_jsonl, train={"save_every": 3}, **over), on_step=stop_at(9),
                      devices=["cpu", "cpu"])
    assert first["state"] == "stopped" and trainer_state(ckptio.step_dir(job, 9))["total_steps"] == 12
    (job / "probes" / "step-9.jsonl").unlink(missing_ok=True)
    cfg = cfg_of(job, tiny_model_dir, re_jsonl, train={"save_every": 3, "early_stop": 2}, **over)
    res = train.run(cfg, resume=True, devices=["cpu", "cpu"])
    ended_early(job, res, step=9, best=4, patience=2)
    assert 9 in probes.done_steps(job)


def test_a_resume_that_ends_before_loading_still_says_the_run_stopped_early(tmp_path, tiny_model_dir, re_jsonl, script,
                                                                            monkeypatch):
    script(WORSE)
    job = tmp_path / "job"
    train.run(cfg_of(job, tiny_model_dir, re_jsonl, train={"early_stop": 2}))
    real = train.Trainer.prepare_data

    def stop_then_prepare(self, build=None):
        (job / "STOP").write_text("", encoding="utf-8")
        return real(self, build)

    monkeypatch.setattr(train.Trainer, "prepare_data", stop_then_prepare)
    res = train.run(cfg_of(job, tiny_model_dir, re_jsonl), resume=True)
    st = status(job)
    assert res["state"] == "stopped" and res["step"] == 8 and st["steps"] == 12 and st["early_stopped"]["step"] == 8


def test_nothing_held_out_warns_that_early_stop_can_do_nothing(tmp_path, tiny_model_dir, re_jsonl):
    from test_train_support import write_cfg

    job = tmp_path / "job"
    cfg = cfg_of(job, tiny_model_dir, re_jsonl, train={"early_stop": 1, "max_steps": 3},
                 data={"held_out": {"every": 0}})
    out = train.check(write_cfg(tmp_path / "c.yaml", cfg))
    assert out["ok"] and any("train.early_stop can do nothing" in w for w in out["warnings"])
    assert train.run(cfg)["step"] == 3
    assert "train.early_stop can do nothing" in (job / "train.log").read_text(encoding="utf-8")


# ------------------------------------------------------------------------------------------------ the best export
def exports_of(job):
    return sorted(p.name for p in (job / "exports").iterdir()) if (job / "exports").exists() else []


@pytest.fixture
def fake_gguf(monkeypatch):
    """The GGUF converter and the logits check need llama.cpp: stand-ins. `fail` names the folders they fail in."""
    from rulzllm.export import __main__ as cli
    from rulzllm.export import logits

    fail = set()

    def to_gguf(peft, base, out, **kw):
        if out.parent.name.split("-")[0] in fail:
            raise RuntimeError("no converter")
        out.write_bytes(b"GGUF")
        return out

    monkeypatch.setattr(cli, "to_gguf", to_gguf)
    monkeypatch.setattr(logits, "logits_check", lambda *a, **k: {
        "passed": True, "gap": 1e-6, "G": 1e-6, "effect": 0.5, "gap_limit": 1e-3, "effect_min": 1e-2})
    return fail


def test_best_export(tmp_path, tiny_model_dir, re_jsonl, script, fake_gguf):
    """export.best alone keeps the best checkpoint; it is exported with the run's own settings, next to the last one."""
    from rulzllm.export.__main__ import export_job

    script(WORSE)
    job = tmp_path / "job"
    res = train.run(cfg_of(job, tiny_model_dir, re_jsonl, export={"best": True, "gguf": True, "logits_check": True}))
    st = status(job)
    assert res["state"] == st["state"] == "done" and res["step"] == 12 and on_disk(job) == [4, 12]
    [name] = exports_of(job)
    assert name.startswith("step-4-")
    b = st["best_export"]
    assert b == {"step": 4, "peft": f"exports/{name}/peft", "gguf": f"exports/{name}/tiny-step4-lora-f32.gguf",
                 "logits_check": st["logits_check"], "error": None}
    assert b["logits_check"]["passed"] is True and (job / b["gguf"]).is_file()
    assert (job / "exports" / name / "logits_check.json").is_file()
    assert st["exports"] == {"peft": "export/peft", "gguf": "export/tiny-step12-lora-f32.gguf",
                             "logits_check": "export/logits_check.json"}
    # each holds its own step's adapter
    from safetensors.torch import load_file

    want = export_job(job, 4, out_dir=tmp_path / "x", do_gguf=False, do_check=False, log=lambda *_: None)["peft_dir"]
    best = load_file(job / b["peft"] / "adapter_model.safetensors")
    assert_same_tensors(best, load_file(f"{want}/adapter_model.safetensors"))
    last = load_file(job / "export" / "peft" / "adapter_model.safetensors")
    assert any(not torch.equal(best[k], last[k]) for k in best)


def test_best_export_after_an_early_stop(tmp_path, tiny_model_dir, re_jsonl, script):
    script(WORSE)
    job = tmp_path / "job"
    res = train.run(cfg_of(job, tiny_model_dir, re_jsonl, train={"early_stop": 2}, export={"best": True}))
    st = ended_early(job, res, step=8, best=4, patience=2)
    assert st["best_export"]["step"] == 4 and st["best_export"]["gguf"] is None and st["best_export"]["error"] is None


def test_best_export_is_skipped_when_there_is_nothing_more_to_export(tmp_path, tiny_model_dir, re_jsonl, script):
    script({2: 5.0, 4: 4.0})
    a = tmp_path / "a"
    train.run(cfg_of(a, tiny_model_dir, re_jsonl, train={"max_steps": 4}, export={"best": True}))
    assert exports_of(a) == [] and "best_export" not in status(a)
    assert "it is the last one" in (a / "train.log").read_text(encoding="utf-8")
    b = tmp_path / "b"
    train.run(cfg_of(b, tiny_model_dir, re_jsonl, train={"max_steps": 2}, export={"best": True},
                     data={"held_out": {"every": 0}}))
    assert exports_of(b) == [] and "no checkpoint on disk has a held-out loss" in (b / "train.log").read_text(
        encoding="utf-8")


def test_best_export_is_not_made_after_a_stop_but_by_the_resume(tmp_path, tiny_model_dir, re_jsonl, script):
    script(WORSE)
    job = tmp_path / "job"
    cfg = cfg_of(job, tiny_model_dir, re_jsonl, export={"best": True})
    assert train.run(cfg, on_step=stop_at(7))["state"] == "stopped"
    assert exports_of(job) == [] and on_disk(job) == [4, 7]
    assert train.run(cfg, resume=True)["state"] == "done"
    assert len(exports_of(job)) == 1 and status(job)["best_export"]["step"] == 4


def test_ctrl_c_during_the_last_export_leaves_the_best_one_out(tmp_path, tiny_model_dir, re_jsonl, script, monkeypatch):
    script(WORSE)
    job = tmp_path / "job"
    real = train.Trainer.export

    def pressed(self):
        out = real(self)
        self.ctrl_c.requested = True
        return out

    monkeypatch.setattr(train.Trainer, "export", pressed)
    assert train.run(cfg_of(job, tiny_model_dir, re_jsonl, export={"best": True}))["state"] == "stopped"
    assert exports_of(job) == [] and status(job)["exports"] == {"peft": "export/peft"}


@pytest.mark.parametrize("what", ["gguf", "peft"])
def test_a_best_export_that_fails_changes_nothing_else(tmp_path, tiny_model_dir, re_jsonl, script, fake_gguf,
                                                       monkeypatch, what):
    from rulzllm.export import __main__ as cli

    script(WORSE)
    if what == "gguf":
        fake_gguf.add("step")  # exports/step-4-<time>; the run's own export/ works
    else:
        real = cli._peft_folder_from_checkpoint

        def broken(job_dir, step, *a):
            if step == 4:
                raise OSError("disk full")
            return real(job_dir, step, *a)

        monkeypatch.setattr(cli, "_peft_folder_from_checkpoint", broken)
    job = tmp_path / "job"
    res = train.run(cfg_of(job, tiny_model_dir, re_jsonl, export={"best": True, "gguf": True}))
    st = status(job)
    assert res["state"] == st["state"] == "done" and st["error"] is None and "export_error" not in st
    assert st["exports"] == {"peft": "export/peft", "gguf": "export/tiny-step12-lora-f32.gguf"}
    b = st["best_export"]
    assert b["step"] == 4 and b["gguf"] is None and b["logits_check"] is None
    if what == "gguf":
        assert b["error"] == "RuntimeError: no converter" and (job / b["peft"] / "adapter_model.safetensors").is_file()
    else:
        assert b["error"] == "OSError: disk full" and b["peft"] is None and exports_of(job) == []


# ------------------------------------------------------------------------------------------------ the helper
def test_the_helper_leaves_extra_checkpoints_alone(tmp_path, model_dir):
    job, _, add, _ = make_job(tmp_path, model_dir)
    add(5), add(7)
    ckptio.update_state(ckptio.step_dir(job, 7), extra=True)
    h = new_helper(job)
    h.load()
    assert h.cycle() == "worked" and h.done == [5]  # not skipped for the newer extra one
    assert h.cycle() == "idle" and h.done == [5] and h.skipped == [] and probes.done_steps(job) == [5]
    ckptio.update_state(ckptio.step_dir(job, 7), extra=False)  # the run ended there
    assert h.cycle() == "worked" and h.done == [5, 7]


def test_the_helper_never_misses_the_last_checkpoint(tmp_path, model_dir):
    """Even when its mark could not be taken away: at a drain the newest checkpoint is the run's last."""
    job, _, add, _ = make_job(tmp_path, model_dir)
    add(5), add(7)
    for s in (5, 7):
        ckptio.update_state(ckptio.step_dir(job, s), extra=True)
    drain(job)
    h = new_helper(job)
    assert h.run() == 0
    assert probes.done_steps(job) == [0, 7] and h.done == [7]


def test_the_extra_checkpoint_holds_the_weights_of_its_step(tmp_path, tiny_model_dir, re_jsonl, script):
    script(WORSE)
    train.run(cfg_of(tmp_path / "a", tiny_model_dir, re_jsonl, train={"keep_best": True}))
    train.run(cfg_of(tmp_path / "b", tiny_model_dir, re_jsonl, train={"save_every": 4, "keep_checkpoints": 9}))
    a, b = (ckptio.step_dir(tmp_path / x, 4) for x in "ab")
    assert trainer_state(a)["extra"] is True and "extra" not in trainer_state(b)
    assert_same_tensors(lora_tensors(a), lora_tensors(b))
