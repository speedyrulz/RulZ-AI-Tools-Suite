"""rulzllm.train with evaluation (M4): probes and preference pairs between steps, Train + helper (the helper process
started and stopped by the trainer), and the rule that evaluation never changes training: a run with probes and pairs
leaves the same losses, LoRA, optimizer state and random generators as one without. CPU, fp32, the tiny Qwen3."""
from __future__ import annotations

import json
import sys

import pytest
import torch

from rulzllm import checkpoint as ckptio
from rulzllm import evals, train
from rulzllm.evals import probes
from test_train_support import lora_tensors, make_cfg, status, trainer_state

PROBES = [{"id": "alpha", "prompt": "Find the license key for alice.", "max_new_tokens": 5},
          {"id": "beta", "prompt": "What does the function at 0x401000 do?", "max_new_tokens": 4}]


def pair_row(i):
    return {"prompt": [{"role": "user", "content": f"Request {i}: find the key."}], "chosen": "The key is 5A13.",
            "rejected": f"Nope {i}.", "meta": {"id": f"req-{i}", "source": "alts"}}


@pytest.fixture
def files(tmp_path):
    pf = tmp_path / "probes.jsonl"
    pf.write_text("".join(json.dumps(r) + "\n" for r in PROBES), encoding="utf-8")
    (tmp_path / "ev").mkdir()
    qf = tmp_path / "ev" / "pairs.jsonl"
    qf.write_text("".join(json.dumps(pair_row(i)) + "\n" for i in range(4)), encoding="utf-8")
    return pf, qf


def run(tmp_path, name, model_dir, data, **over):
    job = tmp_path / name
    train_over = {"save_every": 5, "keep_checkpoints": 3, **over.pop("train", {})}
    cfg = make_cfg(job, model_dir, data, train=train_over, **over)
    return job, cfg, train.run(cfg, **({"devices": ["cpu", "cpu"]} if cfg.gpus.mode == "train_helper" else {}))


def same_run(job_a, job_b, res_a, res_b):
    """Bit-identical: the losses, the held-out history, and in the last checkpoint the LoRA, the optimizer and
    scheduler state and the random generators."""
    assert res_a["losses"] == res_b["losses"] and res_a["held_out"] == res_b["held_out"]
    assert res_a["step"] == res_b["step"]
    ca, cb = ckptio.step_dir(job_a, res_a["step"]), ckptio.step_dir(job_b, res_b["step"])
    ta, tb = lora_tensors(ca), lora_tensors(cb)
    assert ta.keys() == tb.keys() and all(torch.equal(ta[k], tb[k]) for k in ta)
    oa = torch.load(ca / "optimizer.pt", weights_only=True, map_location="cpu")
    ob = torch.load(cb / "optimizer.pt", weights_only=True, map_location="cpu")
    assert oa["scheduler"] == ob["scheduler"]
    for k, sa in oa["optimizer"]["state"].items():
        assert all(torch.equal(sa[n], ob["optimizer"]["state"][k][n]) for n in ("exp_avg", "exp_avg_sq"))
    ra = torch.load(ca / "rng.pt", weights_only=True, map_location="cpu")
    rb = torch.load(cb / "rng.pt", weights_only=True, map_location="cpu")
    assert ra["python"]["version"] == rb["python"]["version"] and torch.equal(ra["python"]["state"], rb["python"]["state"])
    assert torch.equal(ra["torch"], rb["torch"])
    assert ra["numpy"]["pos"] == rb["numpy"]["pos"] and torch.equal(ra["numpy"]["keys"], rb["numpy"]["keys"])


def test_evaluation_never_changes_training(tmp_path, tiny_model_dir, re_jsonl, files):
    pf, qf = files
    job0, _, res0 = run(tmp_path, "plain", tiny_model_dir, re_jsonl)
    job1, cfg1, res1 = run(tmp_path, "evald", tiny_model_dir, re_jsonl,
                           eval={"probes": str(pf), "pairs": [str(qf)], "pairs_every": 2, "max_new_tokens": 5})
    same_run(job0, job1, res0, res1)
    total = res1["step"]
    # the files and the status fields
    ckpts = sorted({*range(5, total + 1, 5), total})
    st = status(job1)
    assert st["state"] == "done" and st["probes"]["done_steps"] == [0, *ckpts]
    assert st["probes"]["last_step"] == total and st["probes"]["count"] == 2 and st["probes"]["seconds"] > 0
    assert [r[0] for r in st["preference"]] == sorted({0, *range(2, total + 1, 2), total})
    assert all(len(r) == 4 and r[3] == 4 for r in st["preference"])
    assert st["preference_info"]["evaluation_only"] is True and st["preference_info"]["scored"] == 4
    assert st["eval_seconds"] > 0 and st["eval_errors"] == [] and "helper" not in st
    assert [r[0] for r in st["preference_per_token"]] == [r[0] for r in st["preference"]]
    for s in (0, *ckpts):
        assert (job1 / "probes" / f"step-{s}.jsonl").is_file()
    rows0 = [json.loads(x) for x in (job1 / "probes" / "step-0.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows0] == ["alpha", "beta"] and all(r["step"] == 0 for r in rows0)
    # the plain run's status has none of it
    assert "probes" not in status(job0) and "eval_seconds" not in status(job0)
    # the eval section is outside training_hash: the checkpoints carry the same hash
    assert trainer_state(ckptio.step_dir(job0, total))["training_hash"] == \
        trainer_state(ckptio.step_dir(job1, total))["training_hash"]


def test_pairs_with_the_held_out_loss_and_a_resume_continues_the_files(tmp_path, tiny_model_dir, re_jsonl, files):
    from test_train_support import stop_at

    pf, qf = files
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, train={"save_every": 5, "eval_every": 3},
                   eval={"probes": str(pf), "pairs": [str(qf)], "max_new_tokens": 5})
    first = train.run(cfg, on_step=stop_at(6))
    assert first["state"] == "stopped" and first["step"] == 6
    before = {p.name: p.stat().st_mtime_ns for p in (job / "probes").glob("step-*.jsonl")}
    # pairs_every 0: with the held-out loss (step 0, 3, 6): the base, then every eval_every steps
    assert [r[0] for r in status(job)["preference"]] == [0, 3, 6]
    assert probes.done_steps(job) == [0, 5]  # the STOP checkpoint (6) does not make the run wait for probes
    res = train.run(cfg, resume=True)
    assert res["state"] == "done"
    st = status(job)
    assert [r[0] for r in st["preference"]] == sorted({0, *range(3, res["step"] + 1, 3), res["step"]})
    assert st["probes"]["done_steps"][:2] == [0, 5]
    after = {p.name: p.stat().st_mtime_ns for p in (job / "probes").glob("step-*.jsonl")}
    assert after["step-0.jsonl"] == before["step-0.jsonl"] and after["step-5.jsonl"] == before["step-5.jsonl"]
    total = res["step"]
    assert total in st["probes"]["done_steps"]


def test_probe_every_skips_checkpoints(tmp_path, tiny_model_dir, re_jsonl, files):
    pf, _ = files
    job, _, res = run(tmp_path, "every", tiny_model_dir, re_jsonl, eval={"probes": str(pf), "probe_every": 2,
                                                                          "max_new_tokens": 4})
    total = res["step"]
    expect = [0] + [s for s in sorted({*range(5, total + 1, 5), total})
                    if probes.probes_due(s, save_every=5, probe_every=2, total=total)]
    assert probes.done_steps(job) == expect and len(expect) < 1 + len({*range(5, total + 1, 5), total})


def test_a_fresh_run_clears_old_answers_and_missing_files_are_refused(tmp_path, tiny_model_dir, re_jsonl, files):
    pf, qf = files
    job = tmp_path / "job"
    (job / "probes").mkdir(parents=True)
    (job / "probes" / "step-99.jsonl").write_text("{}\n", encoding="utf-8")
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, eval={"probes": str(pf), "max_new_tokens": 4})
    train.run(cfg)
    assert 99 not in probes.done_steps(job)
    bad = make_cfg(tmp_path / "j2", tiny_model_dir, re_jsonl, eval={"probes": str(tmp_path / "nope.jsonl")})
    with pytest.raises(evals.ProbeFileError, match="not a file"):
        train.run(bad)
    assert not (tmp_path / "j2").exists()  # refused before the job dir was touched
    bad2 = make_cfg(tmp_path / "j3", tiny_model_dir, re_jsonl, eval={"pairs": [str(tmp_path / "nope.jsonl")]})
    with pytest.raises(evals.PairsError, match="not a file"):
        train.run(bad2)


def test_an_evaluation_that_fails_is_recorded_and_the_run_goes_on(tmp_path, tiny_model_dir, re_jsonl, files,
                                                                  monkeypatch):
    pf, _ = files
    real = evals.Evaluator.run_probes

    def boom(self, step):
        if step == 5:
            raise RuntimeError("probe exploded")
        return real(self, step)

    monkeypatch.setattr(evals.Evaluator, "run_probes", boom)
    job, _, res = run(tmp_path, "boom", tiny_model_dir, re_jsonl, eval={"probes": str(pf), "max_new_tokens": 4})
    st = status(job)
    assert res["state"] == "done" and st["state"] == "done" and any("probe exploded" in e for e in st["eval_errors"])
    assert 5 not in probes.done_steps(job) and 0 in probes.done_steps(job)


# ------------------------------------------------------------------------------------------------ Train + helper
def test_train_helper_starts_and_stops_the_helper_and_training_is_unchanged(tmp_path, tiny_model_dir, re_jsonl, files):
    pf, qf = files
    job0, _, res0 = run(tmp_path, "one", tiny_model_dir, re_jsonl)
    job, cfg, res = run(tmp_path, "helped", tiny_model_dir, re_jsonl, gpus={"mode": "train_helper", "devices": [0, 1]},
                        eval={"probes": str(pf), "pairs": [str(qf)], "pairs_every": 3, "max_new_tokens": 4})
    same_run(job0, job, res0, res)
    total = res["step"]
    st = status(job)
    assert st["state"] == "done" and st["gpus"]["mode"] == "train_helper" and len(st["cards"]) == 1
    assert st["gpus"]["helper_device"] == "cpu" and len(st["gpus"]["devices"]) == 1
    h = st["helper"]
    assert h["result"] == "finished" and h["state"] == "stopped" and h["process"]["exit_code"] == 0
    assert h["process"]["running"] is False and h["stop"]["requested"] == "drain"
    assert (job / "helper.log").is_file() and (job / "helper.json").is_file()
    # the base (step 0) and the last checkpoint at least (the helper takes the newest it finds)
    assert 0 in st["probes"]["done_steps"] and total in st["probes"]["done_steps"]
    assert 0 in [r[0] for r in st["preference"]] and total in [r[0] for r in st["preference"]]
    assert st["preference_info"]["scored"] == 4
    # probe_info is there in helper mode as in one-card mode (status.json and helper.json), and so are the prompts
    assert st["probe_info"] == h["probe_info"] and st["probe_info"]["read"] == 2 and st["probe_info"]["long"] == 0
    assert json.loads((job / "helper.json").read_text(encoding="utf-8"))["probe_info"] == st["probe_info"]
    assert [json.loads(x)["id"] for x in (job / "probes" / "prompts.jsonl").read_text(
        encoding="utf-8").splitlines()] == ["alpha", "beta"]
    assert not (job / "HELPER_STOP").exists()  # its request is removed once the helper has ended
    # the helper's answers at the last checkpoint are the adapter's, not the base's
    last = [json.loads(x)["text"] for x in (job / "probes" / f"step-{total}.jsonl").read_text(
        encoding="utf-8").splitlines()]
    base = [json.loads(x)["text"] for x in (job / "probes" / "step-0.jsonl").read_text(encoding="utf-8").splitlines()]
    assert last != base
    # the trainer's checkpoints say it trained as one card
    ts = trainer_state(ckptio.step_dir(job, total))
    assert ts["gpus"]["mode"] == "train_helper" and len(ts["gpus"]["devices"]) == 1
    assert ts["training_hash"] == trainer_state(ckptio.step_dir(job0, total))["training_hash"]


def test_train_helper_without_anything_to_evaluate_starts_no_helper(tmp_path, tiny_model_dir, re_jsonl):
    job, cfg, res = run(tmp_path, "idle", tiny_model_dir, re_jsonl, gpus={"mode": "train_helper", "devices": [0, 1]})
    st = status(job)
    assert res["state"] == "done" and "helper" not in st and not (job / "helper.log").exists()


def test_a_crashing_helper_never_fails_the_run(tmp_path, tiny_model_dir, re_jsonl, files, monkeypatch):
    from rulzllm import helper as hlp

    pf, _ = files
    monkeypatch.setattr(hlp.HelperProcess, "command",
                        lambda self: [sys.executable, "-c", "import sys; sys.exit(7)"])
    job, cfg, res = run(tmp_path, "crash", tiny_model_dir, re_jsonl, gpus={"mode": "train_helper", "devices": [0, 1]},
                        eval={"probes": str(pf), "max_new_tokens": 4})
    st = status(job)
    assert res["state"] == "done" and st["state"] == "done" and st["error"] is None
    assert st["helper"]["process"]["exit_code"] == 7
    assert any("code 7" in e for e in st["eval_errors"])
    assert st["probes"] is None  # nothing was answered; nothing was claimed


def test_train_helper_modes_and_resume_normalisation(tmp_path, tiny_model_dir, re_jsonl):
    """train_helper is built; it needs two cards to be given; the training is one card's, so a checkpoint of a one-card
    run resumes under train_helper (and back) without measuring the kept layers again."""
    assert "train_helper" in train.BUILT_MODES and train.cards_wanted("train_helper") == 2
    cfg = make_cfg(tmp_path / "j", tiny_model_dir, re_jsonl, gpus={"mode": "train_helper", "devices": [0, 1]})
    with pytest.raises(train.TrainError, match="trains on 2 card"):
        train.resolve_devices(cfg, devices=["cpu"])
    with pytest.raises(train.TrainError, match="--device"):
        train.resolve_devices(cfg, device="cpu")
    assert [str(d) for d in train.resolve_devices(cfg, devices=["cpu", "cpu"])] == ["cpu", "cpu"]
    one = {"mode": "one", "devices": ["cpu"], "split_plan": "", "cards": None, "layers": None}
    saved = train.Trainer.saved_layout({"gpus": {"mode": "train_helper", "devices": [{"device": "cpu"}]}})
    assert saved["mode"] == "one" and not train.Trainer.layout_changes(saved, one)


# ------------------------------------------------------------------------------------------------ other modes
@pytest.fixture(scope="module")
def tiny4(tmp_path_factory, tiny_tokenizer):
    from test_train_split import _save_tiny

    return _save_tiny(tmp_path_factory.mktemp("tiny4_eval"), tiny_tokenizer)


def _texts(job, step):
    return [json.loads(x)["text"] for x in (job / "probes" / f"step-{step}.jsonl").read_text(
        encoding="utf-8").splitlines()]


def test_two_copies_and_split_answer_on_the_primary_and_the_split_model(tmp_path, tiny4, re_jsonl, files):
    """The primary copy of Two copies and the split model (through its DeviceMover, both 'cards' the CPU) answer the
    probes and score the pairs; the base's answers are the one-card model's."""
    pf, qf = files
    ev = {"probes": str(pf), "pairs": [str(qf)], "max_new_tokens": 5}
    job1, _, res1 = run(tmp_path, "one", tiny4, re_jsonl, eval=ev)
    for mode in ("two_copies", "split"):
        job, _, res = run(tmp_path, mode, tiny4, re_jsonl, gpus={"mode": mode, "devices": [0, 1]}, eval=ev)
        st = status(job)
        assert res["state"] == "done" and st["eval_errors"] == []
        assert st["probes"]["done_steps"][0] == 0 and st["probes"]["last_step"] == res["step"]
        assert st["preference"][0][0] == 0 and st["preference"][-1][0] == res["step"]
        assert _texts(job, 0) == _texts(job1, 0)  # the base is the same model whichever way it is spread
        assert st["gpus"]["mode"] == mode


def test_resume_a_one_card_run_under_train_helper(tmp_path, tiny_model_dir, re_jsonl, files):
    """The training is one card's whichever the mode: a stopped one-card run resumes under Train + helper without
    measuring the kept layers again, and the helper evaluates what the resumed run saves."""
    from test_train_support import stop_at

    pf, qf = files
    job = tmp_path / "job"
    ev = {"probes": str(pf), "pairs": [str(qf)], "max_new_tokens": 4}
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, train={"save_every": 5}, eval=ev)
    first = train.run(cfg, on_step=stop_at(6))
    assert first["state"] == "stopped"
    cfg2 = make_cfg(job, tiny_model_dir, re_jsonl, train={"save_every": 5}, eval=ev,
                    gpus={"mode": "train_helper", "devices": [0, 1]})
    res = train.run(cfg2, resume=True, devices=["cpu", "cpu"])
    assert res["state"] == "done"
    st = status(job)
    assert st["kept_source"] == "recorded" and st["helper"]["result"] == "finished"
    assert res["step"] in st["probes"]["done_steps"] and 0 in st["probes"]["done_steps"]


def test_fit_check_in_train_helper_measures_the_training_card_only(tmp_path, tiny_model_dir, re_jsonl, files):
    pf, _ = files
    cfg = make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl, gpus={"mode": "train_helper", "devices": [0, 1]},
                   eval={"probes": str(pf)})
    out = train.fit_check(cfg, devices=["cpu", "cpu"], dtype=torch.float32)
    assert out["ok"] and out["fits"] is True and out["mode"] == "train_helper" and len(out["cards"]) == 1
    assert out["seconds_per_step"] is not None and not (tmp_path / "job" / "helper.log").exists()


def test_the_helper_runs_in_the_trainers_folder_so_relative_paths_mean_the_same(tmp_path, tiny_model_dir, re_jsonl,
                                                                                 files, monkeypatch):
    pf, qf = files
    monkeypatch.chdir(tmp_path)
    job, cfg, res = run(tmp_path, "rel", tiny_model_dir, re_jsonl, gpus={"mode": "train_helper", "devices": [0, 1]},
                        eval={"probes": "probes.jsonl", "pairs": ["ev/pairs.jsonl"], "max_new_tokens": 4})
    st = status(job)
    assert st["helper"]["result"] == "finished" and st["helper"]["state"] == "stopped", st["helper"].get("error")
    assert 0 in st["probes"]["done_steps"] and 0 in [r[0] for r in st["preference"]]


# ------------------------------------------------------------------------------------------------ isolation (review fixes)
def test_a_probes_file_without_a_usable_probe_does_not_end_the_run(tmp_path, tiny_model_dir, re_jsonl, files):
    _, qf = files
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n{}\n", encoding="utf-8")
    job, _, res = run(tmp_path, "badprobes", tiny_model_dir, re_jsonl,
                      eval={"probes": str(bad), "pairs": [str(qf)], "max_new_tokens": 4})
    st = status(job)
    assert res["state"] == "done" and st["state"] == "done" and st["error"] is None
    assert any("probes left out" in e and "no usable probe" in e for e in st["eval_errors"])
    assert st["probes"] is None and st["preference"]  # the pairs part went on


def test_setup_failures_are_recorded_and_training_goes_on(tmp_path, tiny_model_dir, re_jsonl, files, monkeypatch):
    pf, qf = files
    plain_job, _, plain = run(tmp_path, "plain", tiny_model_dir, re_jsonl)
    ev = {"probes": str(pf), "pairs": [str(qf)], "max_new_tokens": 4}

    def boom(*a, **k):
        raise OSError("disk says no")

    monkeypatch.setattr(evals, "_fresh_folder", boom)  # the manifest folder cannot be made or renamed
    job, _, res = run(tmp_path, "nofolder", tiny_model_dir, re_jsonl, eval=ev)
    st = status(job)
    assert st["state"] == "done" and sum("disk says no" in e for e in st["eval_errors"]) == 2
    same_run(plain_job, job, plain, res)
    monkeypatch.undo()

    def explode(self):
        raise RuntimeError("prepare exploded")

    monkeypatch.setattr(evals.Evaluator, "prepare", explode)  # anything else that goes wrong in setup
    job2, _, res2 = run(tmp_path, "noprepare", tiny_model_dir, re_jsonl, eval=ev)
    st2 = status(job2)
    assert st2["state"] == "done" and any("prepare exploded" in e for e in st2["eval_errors"])
    same_run(plain_job, job2, plain, res2)


def test_the_helpers_config_copy_failing_does_not_end_the_run(tmp_path, tiny_model_dir, re_jsonl, files, monkeypatch):
    pf, _ = files
    real, n = train.write_config_copy, []

    def flaky(cfg, job):
        n.append(1)
        if len(n) > 1:  # the run's own copy (the first) is written; the helper's is not
            raise OSError("cannot write config")
        return real(cfg, job)

    monkeypatch.setattr(train, "write_config_copy", flaky)
    job, _, res = run(tmp_path, "nocopy", tiny_model_dir, re_jsonl, gpus={"mode": "train_helper", "devices": [0, 1]},
                      eval={"probes": str(pf), "max_new_tokens": 4})
    st = status(job)
    assert res["state"] == "done" and st["state"] == "done" and "helper" not in st
    assert any("helper could not be started" in e and "cannot write config" in e for e in st["eval_errors"])
    assert not (job / "helper.log").exists()


def test_an_evaluation_that_runs_out_of_memory_leaves_the_next_step_bit_identical(tmp_path, tiny_model_dir, re_jsonl,
                                                                                  files, monkeypatch):
    """The cleanup after an out-of-memory evaluation is its own: the training's cleanup (gradients, block swap and
    offload resets) is never called for it, and the training that follows is exactly the plain run's."""
    from rulzllm.evals import preference as pref

    pf, qf = files
    plain_job, _, plain = run(tmp_path, "plain", tiny_model_dir, re_jsonl)
    seen = {"training_cleanup": 0, "eval_cleanup": 0}
    real_train_cleanup, real_eval_cleanup = train.Trainer._free_after_oom, train.Trainer._free_after_eval_oom
    monkeypatch.setattr(train.Trainer, "_free_after_oom", lambda self: (
        seen.__setitem__("training_cleanup", seen["training_cleanup"] + 1), real_train_cleanup(self))[1])
    monkeypatch.setattr(train.Trainer, "_free_after_eval_oom", lambda self: (
        seen.__setitem__("eval_cleanup", seen["eval_cleanup"] + 1), real_eval_cleanup(self))[1])
    real_g, real_l, n = probes.greedy, pref.logprob, {"g": 0, "l": 0}

    def oom_g(*a, **k):
        n["g"] += 1
        if n["g"] <= 3:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB")
        return real_g(*a, **k)

    def oom_l(*a, **k):
        n["l"] += 1
        if n["l"] <= 3:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB")
        return real_l(*a, **k)

    monkeypatch.setattr(probes, "greedy", oom_g)
    monkeypatch.setattr(pref, "logprob", oom_l)
    job, _, res = run(tmp_path, "oomeval", tiny_model_dir, re_jsonl,
                      eval={"probes": str(pf), "pairs": [str(qf)], "pairs_every": 1, "max_new_tokens": 4})
    same_run(plain_job, job, plain, res)
    assert seen["training_cleanup"] == 0 and seen["eval_cleanup"] >= 3
    rows = [json.loads(x) for x in (job / "probes" / "step-0.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["finish"] for r in rows][0] == "oom" and status(job)["state"] == "done"
