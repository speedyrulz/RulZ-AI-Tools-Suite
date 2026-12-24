"""Step 0 of a run that starts from an earlier run's checkpoint (start.run) is that adapter: its held-out loss, probe
answers and pair scores, in every GPU mode, in the helper process and when they are made on a resume. And what the run
says about where it began."""
from __future__ import annotations

import json
import shutil

import pytest

from conftest import write_jsonl
from rulzllm import checkpoint as ckptio
from rulzllm import keep, prepare, starting, train
from test_evals_train import PROBES, pair_row
from test_keep_train import exports_of, on_disk, script  # noqa: F401  (script: a fixture)
from test_train_split import _save_tiny
from test_train_start import CPU2, MODES, STEPS, child_cfg, newer, sessions  # noqa: F401  (newer: a fixture)
from test_train_support import assert_same_tensors, lora_tensors, make_cfg, status, stop_at, trainer_state, write_cfg

HELPER = {"helper": ({"mode": "train_helper", "devices": [0, 1]}, CPU2)}


@pytest.fixture(scope="module")
def world(tmp_path_factory, tiny_tokenizer):
    """(model folder, a finished run's folder `run-a` with probes and pairs at every checkpoint, the eval settings)."""
    root = tmp_path_factory.mktemp("start-eval")
    model = _save_tiny(root / "model", tiny_tokenizer)
    probes, pairs = write_jsonl(root / "probes.jsonl", PROBES), root / "ev" / "pairs.jsonl"
    pairs.parent.mkdir()
    write_jsonl(pairs, [pair_row(i) for i in range(4)])
    ev = {"probes": str(probes), "pairs": [str(pairs)], "max_new_tokens": 5}
    data = write_jsonl(root / "train.jsonl", sessions(0, 12))
    train.run(make_cfg(root / "run-a", model, data, train={**STEPS, "max_steps": 6}, eval=ev))
    return model, root / "run-a", ev


def answers(job, step):
    rows = (job / "probes" / f"step-{step}.jsonl").read_text(encoding="utf-8").splitlines()
    pairs = json.loads((job / "preference" / f"step-{step}.json").read_text(encoding="utf-8"))["pairs"]
    return [json.loads(x)["text"] for x in rows], [r["chosen_logp"] for r in pairs]


def log_of(job):
    return (job / "train.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("mode", {**MODES, **HELPER})
def test_step_0_is_the_earlier_runs_adapter(tmp_path, world, newer, mode):  # noqa: F811
    model, run_a, ev = world
    gpus, devs = {**MODES, **HELPER}[mode]
    job = tmp_path / "run-b"
    cfg = child_cfg(job, model, newer, run_a, step=4, gpus=gpus, eval=ev, data={"held_out": {"every": 0}})
    res = train.run(cfg, devices=devs)
    texts, scores = answers(job, 0)
    want = answers(run_a, 4)
    assert texts == want[0] and scores == pytest.approx(want[1], abs=1e-4)
    assert scores != pytest.approx(answers(run_a, 0)[1], abs=1e-4)  # (the base model's are others)
    assert scores != pytest.approx(answers(job, 4)[1], abs=1e-4)
    loss = dict(trainer_state(ckptio.step_dir(run_a, 6))["held_out"])[4]
    assert res["held_out"][0] == [0, pytest.approx(loss, rel=1e-5)]
    st = status(job)
    assert st["eval_errors"] == [] and not (st.get("helper") or {}).get("errors")
    assert st["start"] == {"run": "run-a", "path": str(run_a.resolve()), "step": 4, "held_out": loss,
                           "same_held_out": True, "data": "all", "unknown": False, "generation": 1,
                           "epoch_progress": trainer_state(ckptio.step_dir(run_a, 4))["epoch_progress"]}
    assert keep.zero_name(st) == "the adapter of run-a, step 4"
    assert "is the one run-a step-4 had" in log_of(job)


def test_step_0_made_on_a_resume_leaves_the_training_alone(tmp_path, world, newer):  # noqa: F811
    model, run_a, ev = world
    whole = tmp_path / "whole"
    train.run(child_cfg(whole, model, newer, run_a, step=4, eval=ev))
    want = answers(whole, 0)
    for name in ("made", "gone"):
        job = tmp_path / name
        cfg = child_cfg(job, model, newer, run_a, step=4, eval=ev)
        train.run(cfg, on_step=stop_at(2))
        (job / "probes" / "step-0.jsonl").unlink()
        (job / "preference" / "step-0.json").unlink()
        if name == "gone":
            (job / "start" / "lora.safetensors").unlink()
        assert train.run(cfg, resume=True)["state"] == "done"
        st = status(job)
        assert st["start"] == {**status(whole)["start"]}
        if name == "made":
            assert answers(job, 0) == want and st["eval_errors"] == []
        else:  # never the base model's or the trained LoRA's under that name
            assert st["probes"]["done_steps"] == [2, 4] and [r[0] for r in st["preference"]] == [2, 4]
            assert len(st["eval_errors"]) == 1 and "step 0 is not evaluated: The LoRA of run-a step-4" in \
                st["eval_errors"][0]
        a, b = (ckptio.step_dir(x, 4) for x in (job, whole))
        assert (a / "lora.safetensors").read_bytes() == (b / "lora.safetensors").read_bytes()
        assert_same_tensors(lora_tensors(a), lora_tensors(b))
        assert all(trainer_state(a)[k] == trainer_state(b)[k] for k in ("losses", "held_out"))
        assert answers(job, 4) == answers(whole, 4)


def test_the_helper_without_the_adapter_leaves_step_0_out(tmp_path, world, newer):  # noqa: F811
    from test_helper import drain, new_helper

    model, run_a, ev = world
    job = tmp_path / "run-b"
    gpus, devs = HELPER["helper"]
    train.run(child_cfg(job, model, newer, run_a, gpus=gpus, eval=ev), devices=devs)
    want = answers(job, 4)
    shutil.rmtree(job / "probes")
    shutil.rmtree(job / "preference")
    (job / "start" / "lora.safetensors").write_bytes(b"torn")
    drain(job)
    helper = new_helper(job)
    assert helper.run() == 0
    assert not (job / "probes" / "step-0.jsonl").exists() and answers(job, 4) == want
    assert len(helper.errors) == 1 and "step 0 is not evaluated: The LoRA of run-a" in helper.errors[0]


def test_the_loss_check_at_step_0(tmp_path, world, newer, script):  # noqa: F811
    model, run_a, _ = world
    job = tmp_path / "run-b"
    loss = dict(trainer_state(ckptio.step_dir(run_a, 6))["held_out"])[4]
    script({0: loss * 1.03})
    train.run(child_cfg(job, model, newer, run_a, step=4, data={"held_out": {"every": 0}}), on_step=stop_at(1))
    assert f"The held-out loss at step 0 is {loss * 1.03:.4f}, but run-a step-4 had {loss:.4f} on the same data" in \
        log_of(job)
    # other held-out rows: nothing to compare with
    job = tmp_path / "run-c"
    train.run(child_cfg(job, model, newer, run_a, step=4), on_step=stop_at(1))
    assert status(job)["start"]["same_held_out"] is False and "The held-out loss at step 0" not in log_of(job)
    assert starting.about(status(job)["start"]) == [
        "Continues from run-a, step 4.", f"Its held-out loss there was {loss:.4f}, on other held-out data, so compare "
                                         f"with step 0 of this run instead."]


def test_nothing_beats_the_starting_point(tmp_path, world, newer, script):  # noqa: F811
    """Early stop, keep_best and the best export go by the run's own checkpoints; the log says that none is better than
    the adapter it started from."""
    model, run_a, _ = world
    script({0: 1.0, 2: 4.0, 4: 5.0, 6: 5.5})
    job = tmp_path / "run-b"
    res = train.run(child_cfg(job, model, newer, run_a, step=4, export={"best": True},
                              train={**STEPS, "max_steps": 10, "early_stop": 2, "keep_checkpoints": 1}))
    assert res["state"] == "done" and res["step"] == 6 and res["early_stopped"]["best_step"] == 2
    assert on_disk(job) == [2, 6]
    st = status(job)
    assert st["best_export"]["step"] == 2 and st["best_export"]["error"] is None and exports_of(job)
    assert ("No checkpoint beat the starting point: the held-out loss of the adapter of run-a, step 4, 1.0000, is still "
            "the lowest (the best after it is 4.0000 at step 2)") in log_of(job)
    script({0: 9.0})
    train.run(child_cfg(tmp_path / "run-c", model, newer, run_a, step=4))
    assert "No checkpoint beat" not in log_of(tmp_path / "run-c")


def test_the_run_says_what_its_data_is_made_of(tmp_path, world, newer):  # noqa: F811
    model, run_a, _ = world
    job, out = tmp_path / "run-b", tmp_path / "report.json"
    cfg = child_cfg(job, model, newer, run_a, step=2, rule="new", train={"max_steps": 2, "eval_every": 0})
    path = write_cfg(tmp_path / "b.yaml", cfg)
    check = train.check(path)
    assert prepare.main([str(path), "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    train.run(cfg)
    st = status(job)
    assert st["start"] == check["start"] == report["start"] and st["start"]["data"] == "new"
    n = st["data"]["held_out_split"]["start"]
    said = starting.lines(report["start"], report["held_out"])
    assert said == starting.lines(st["start"], st["data"]["held_out_split"])
    assert said[0] == (f"Continues from run-a, step 2. Trained before: {n['trained_before']} rows. Held out before: "
                       f"{n['held_out_before']}. New: 6 ({n['new_train']} to train, {n['new_held_out']} held out).")
    assert said[1].startswith("Only new rows: what run-a already trained is left out of the ")
    assert len(said) == 2 + (0 < st["start"]["epoch_progress"] < 1)
    assert all(line in log_of(job) for line in said)
    assert "start" not in train.check(write_cfg(path, make_cfg(job, model, newer, train=STEPS)))


def test_nothing_held_out_says_why(tmp_path, world, tiny_tokenizer):
    model, _, _ = world
    data = write_jsonl(tmp_path / "a.jsonl", sessions(0, 4))
    steps = {"max_steps": 2, "eval_every": 1}
    every = {"held_out": {"every": 0}}
    train.run(make_cfg(tmp_path / "run-a", model, data, train=steps, data=every))
    for name, n in (("b", 4), ("c", 0)):
        job = tmp_path / name
        cfg = child_cfg(job, model, data, tmp_path / "run-a", train=steps, data={"held_out": {"every": n}})
        assert train.run(cfg)["held_out"] == []
        st = status(job)
        why = "every row was already trained" if n else 'no row was held out before, and "Hold out one in" is 0'
        assert st["held_out_note"] == f"Nothing is held out: {why}. There will be no held-out loss."
        assert st["start"]["held_out"] is None and st["start"]["same_held_out"] is None
        assert starting.about(st["start"], measures=False) == ["Continues from run-a, step 2."]


def test_the_sentences():
    start = {"run": "run-a", "step": 150, "generation": 2, "epoch_progress": 0.6, "held_out": 0.81234,
             "same_held_out": True, "unknown": True}
    n = {"data": "all", "trained_before": 512, "held_out_before": 63, "new_train": 70, "new_held_out": 10, "mixed": 24,
         "samples_left_out": 3, "ids_trained": ["x", "y"], "mixed_groups": 2, "unknown": True}
    assert starting.lines(start, {"every": 8, "by_chat": True, "start": n}) == [
        "Continues from run-a, step 150. Trained before: 512 rows. Held out before: 63. New: 80 (70 to train, 10 held "
        "out).",
        "24 rows are left out because run-a or a run before it had rows of the same group both in training and held "
        "out. If you turned on \"Keep chats together\" for this run, turn it off to use them.",
        "3 later parts of long sessions are left out because run-a or a run before it held out the same text.",
        "Step 150 is 60% of the way through the first epoch of run-a, so some rows counted as trained were not seen "
        "yet.",
        "These held-out ids were trained before and stay in training: x, y."]
    assert "Keep chats" not in starting.lines(start, {"every": 8, "start": n})[1]
    assert starting.about(start)[1:] == [
        "Its held-out loss there was 0.8123, on the same held-out data.",
        "What the earlier runs trained is not fully known. The held-out loss may measure text that was trained before, "
        "so it can look better than it is."]
    assert "maybe on other held-out data" in starting.about({**start, "same_held_out": None})[1]
    none = {**n, "held_out_before": 0, "new_held_out": 0}
    assert starting.nothing_held_out({"every": 8, "start": n}) is None
    assert "what was held out before is among the 24 rows that are left out" in \
        starting.nothing_held_out({"every": 8, "start": {**none, "mixed": 24}})
    none["mixed"] = 0
    assert "the new rows are all needed for training" in starting.nothing_held_out({"every": 8, "start": none})
