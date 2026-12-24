"""A run that continues from an earlier one, on the pages: the form's start fields, "Continue from this run", the
Train page's Starting point card, what the pages call step 0, and a queued continued run. The earlier runs are made up
(a checkpoint folder is all the pages read); the trainer's side is test_starting.py and test_train_start.py."""
import json
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
import yaml

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

from rulzllm import config as rcfg  # noqa: E402
from rulzllm import keep, starting  # noqa: E402
from rulzllm.webui import compare_page, export_page, inspect_view, jobs, monitor_page, presets, runconfig  # noqa: E402
from rulzllm.webui import start_view, state  # noqa: E402
from rulzllm.webui import train_queue as tq  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")
FAKE = str(Path(__file__).with_name("webui_fake_trainer.py"))
MODEL = "Qwen/Qwen3-8B"


def make_parent(root: Path, name="run-a", steps=(50, 100), *, held=((0, 2.0), (50, 1.5), (100, 1.6)), rank=8,
                **train) -> Path:
    """A finished run's folder as far as the pages read it."""
    job = root / name
    form = runconfig.form_defaults(str(root), name)
    form.update(model_path=MODEL, rank=rank, alpha=16, sources=[{"path": str(root / "train.jsonl"), "kind": "re"}],
                **train)
    raw = runconfig.build(form, job).raw
    job.mkdir(parents=True)
    (job / "config.yaml").write_text(runconfig.to_yaml(raw), encoding="utf-8")
    base = {"kind": "hub", "repo": MODEL, "revision": "a" * 40, "base_format": raw["model"]["base_format"]}
    for step in steps:
        folder = job / "checkpoints" / f"step-{step}"
        folder.mkdir(parents=True)
        (folder / "lora.safetensors").write_bytes(f"{name} {step}".encode())
        (folder / "lora_config.json").write_text(json.dumps({"rank": rank, "alpha": 16.0, "rslora": False}))
        (folder / "optimizer.pt").write_bytes(b"o")
        (folder / "rng.pt").write_bytes(b"r")
        state_ = {"format": "rulzllm-checkpoint-1", "held_out": [list(r) for r in held if r[0] <= step],
                  "data_fingerprint": "f" * 64, "config": raw, "base": base, "training_hash": "t"}
        (folder / "trainer_state.json").write_text(json.dumps(state_), encoding="utf-8")
    return job


@pytest.fixture
def root(tmp_path):
    out = tmp_path / "output"
    out.mkdir()
    (tmp_path / "output" / "train.jsonl").write_text('{"messages": []}\n', encoding="utf-8")
    return out


def cont_form(root, parent, name="run-b"):
    form = runconfig.form_defaults(str(root), name)
    notes = presets.use_run(form, parent, root, continue_from=True)
    return form, notes


# ------------------------------------------------------------------------------------------------ the form

def test_a_form_without_a_start_writes_no_start_section(root):
    form = runconfig.form_defaults(str(root), "x")
    form.update(model_path=MODEL, sources=[{"path": "a.jsonl", "kind": "re"}])
    assert "start" not in runconfig.build(form, root / "x").raw
    form.update(start_data="new", start_unchecked=True)  # without start_run they say nothing
    assert "start" not in runconfig.build(form, root / "x").raw


def test_continue_from_takes_the_runs_settings_and_its_best_step(root):
    parent = make_parent(root)
    form, notes = cont_form(root, parent)
    assert form["name"] == "run-a-2" and form["rank"] == 8 and form["model_path"] == MODEL
    assert (form["start_run"], form["start_step"], form["start_data"], form["start_unchecked"]) == \
        (str(parent.resolve()), 50, "all", False)
    assert any("continues from run-a, step 50" in text and "is not changed" in text for _, text in notes)
    res = runconfig.build(form, root / "run-a-2")
    assert res.ok, res.problem
    assert res.raw["start"] == {"run": str(parent.resolve()), "step": 50, "data": "all"}
    assert starting.problem(res.cfg, root / "run-a-2") is None


def test_continue_from_needs_a_complete_checkpoint(root):
    parent = make_parent(root, steps=(50,))
    (parent / "checkpoints" / "step-50" / "optimizer.pt").unlink()
    form = runconfig.form_defaults(str(root), "mine")
    before = dict(form)
    with pytest.raises(presets.LoadError, match="no complete checkpoint"):
        presets.use_run(form, parent, root, continue_from=True)
    assert form == before and not start_view.can_continue(parent)


def test_use_these_settings_repeats_a_continued_run_and_says_when_the_earlier_one_is_gone(root):
    parent = make_parent(root)
    child = root / "run-b"
    form, _ = cont_form(root, parent)
    form.update(start_data="new", start_step=100)
    child.mkdir()
    (child / "config.yaml").write_text(runconfig.to_yaml(runconfig.build(form, child).raw), encoding="utf-8")
    again = {}
    notes = presets.use_run(again, child, root)
    assert (again["start_run"], again["start_step"], again["start_data"]) == (str(parent.resolve()), 100, "new")
    assert not [t for k, t in notes if k == "warn" and "not there" in t]
    for p in sorted(parent.rglob("*"), reverse=True):
        p.unlink() if p.is_file() else p.rmdir()
    parent.rmdir()
    notes = presets.use_run(again, child, root)
    assert [t for k, t in notes if k == "warn" and "The run to continue from is not there" in t]


def test_a_preset_leaves_the_locked_fields_of_a_continued_run(root):
    form, _ = cont_form(root, make_parent(root))
    preset = {**runconfig.form_defaults(), "rank": 64, "base_format": "4bit", "epochs": 7.0}
    kept = presets.apply_preset(form, preset)
    assert set(kept) == {"rank", "alpha", "base_format"} and form["rank"] == 8 and form["epochs"] == 7.0
    assert form["start_run"]  # a preset is no reset
    form["start_run"] = ""
    assert presets.apply_preset(form, preset) == [] and form["rank"] == 64


def test_the_saved_form_keeps_the_start(root):
    form, _ = cont_form(root, make_parent(root))
    form.update(start_data="new", start_unchecked=True)
    kept = presets.clean(form)
    assert {k: kept[k] for k in ("start_run", "start_step", "start_data", "start_unchecked")} == \
        {k: form[k] for k in ("start_run", "start_step", "start_data", "start_unchecked")}
    assert presets.clean({"start_step": None, "start_data": "some"}) == {"start_step": None}
    assert not set(presets.PRESET_KEYS) & {"start_run", "start_step", "start_data", "start_unchecked"}


# ------------------------------------------------------------------------------------------------ the card's facts

def test_checkpoints_mark_the_best_and_problems_name_what_differs(root):
    parent = make_parent(root)
    labels, best = start_view.checkpoints(parent)
    assert best == 50 and labels == {50: "Step 50, held-out loss 1.5000 (best)", 100: "Step 100, held-out loss 1.6000"}
    form, _ = cont_form(root, parent)
    assert start_view.problem(form, root / "run-a-2") is None
    form["rank"] = 16
    assert start_view.plain(start_view.problem(form, root / "run-a-2")).startswith(
        "Rank is 16, but run-a was trained with 8.")
    assert start_view.locked_values(parent)["rank"] == 8
    form.update(rank=8, start_step=75)
    assert "no complete checkpoint step-75" in start_view.problem(form, root / "run-a-2")
    assert start_view.held_out_differs(form, parent) is None
    form["held_out_stable"] = True
    assert "trained with it off" in start_view.held_out_differs(form, parent)


def test_the_unknown_history_refusal_is_the_one_the_page_offers_to_skip(root):
    """The trainer's message must keep the words the page looks for, and what it shows names no config key."""
    parent = make_parent(root)  # no data_rows.json and no data cache: what it trained is not known
    form, _ = cont_form(root, parent)
    cfg = runconfig.build(form, root / "run-b").cfg
    with pytest.raises(starting.StartUnknown) as e:
        starting.of(cfg, root / "run-b")
    assert start_view.UNCHECKED_MARK in str(e.value)
    said = start_view.plain(str(e.value))
    assert "start." not in said and "Continue without this check" in said
    cfg.start.data = "new"
    with pytest.raises(starting.StartRefused) as e:
        starting.of(cfg, root / "run-b")
    assert not isinstance(e.value, starting.StartUnknown)
    assert "start." not in start_view.plain(str(e.value))


def test_what_step_0_is_called(root):
    status = {"start": {"run": "run-a", "step": 50, "held_out": 1.5, "same_held_out": True, "data": "all",
                        "unknown": False}, "held_out": [[0, 1.5], [10, 1.7]]}
    assert monitor_page._format_step_list([0, 10]) == "base (step 0), step 10"
    assert monitor_page._format_step_list([0, 10], status["start"]) == \
        "step 0 (the adapter of run-a, step 50), step 10"
    assert compare_page.step_label(0) == "Base (step 0)"
    assert compare_page.step_label(0, status["start"]) == "Step 0 (run-a, step 50)"
    assert "base model's held-out loss of 1.5000" in export_page.best_note({"held_out": status["held_out"]},
                                                                           [{"step": 10, "on_disk": True}])
    assert export_page.best_note(status, [{"step": 10, "on_disk": True}]) == (
        "No checkpoint beat the starting point: the held-out loss of the adapter of run-a, step 50, 1.5000, is still "
        "the lowest.")
    assert start_view.about(status) == ["Continues from run-a, step 50.",
                                        "Its held-out loss there was 1.5000, on the same held-out data."]
    assert start_view.about({}) == []
    pairs = {"preference_info": {"scored": 3, "trained_left_out": 2}}
    assert "trained-on pairs left out (" not in monitor_page.preference_extra(pairs)[0]
    assert "(trained by this run or an earlier one)" in monitor_page.preference_extra({**pairs, **status})[0]


def test_check_data_says_what_a_continued_run_is_made_of():
    counts = {"data": "all", "unknown": False, "ids_trained": [], "mixed": 0, "samples_left_out": 0,
              "trained_before": 30, "held_out_before": 3, "new_train": 8, "new_held_out": 1}
    report = {"start": {"run": "run-a", "step": 50, "generation": 1, "epoch_progress": 1.0, "unknown": True},
              "held_out": {"every": 10, "start": counts}}
    lines, nothing = start_view.data_lines(report)
    assert lines[0].startswith("Continues from run-a, step 50. Trained before: 30 rows.") and not nothing
    assert starting.UNKNOWN in lines[-1]
    assert start_view.data_lines({"held_out": {}}) == ([], "")
    counts.update(held_out_before=0, new_held_out=0)
    assert start_view.data_lines(report)[1].startswith("Nothing is held out")


def test_the_inspector_says_why_a_first_part_is_missing():
    index = {"report": {}, "refused": [], "samples": [{"source": 0, "line": 1, "part": 2, "full_length": 9,
                                                       "cut": "later_part"}]}
    assert inspect_view.refused_and_cut(index)[0]["reason"] == "Split into parts, the first left out as a repeat"
    index["report"] = {"start": {"run": "run-a"}}
    assert "trained or held out before" in inspect_view.refused_and_cut(index)[0]["reason"]


# ------------------------------------------------------------------------------------------------ the queue

@pytest.fixture
def queue(tmp_path, monkeypatch):
    monkeypatch.setenv("RULZLLM_APP_DIR", str(tmp_path / "app"))
    return tq.TrainQueue(tmp_path / "app")


def queued(queue, root, form, name):
    raw = runconfig.build({**form, "name": name}, root / name).raw
    return queue.add(raw, name, root, root)


def test_a_queued_run_fixes_the_checkpoint_and_pins_it_once(queue, root):
    parent = make_parent(root)
    form, _ = cont_form(root, parent)
    form["start_step"] = None  # the best one, decided when queued
    first = queued(queue, root, form, "run-b")
    assert first["pinned"] == {"run": "run-a", "step": 50}
    assert first["config"]["start"]["step"] == 50 and keep.read_pins(parent) == {50}
    start_row = next(f for f in first["files"] if f["role"] == "start")
    assert start_row["files"][0][0] == "lora.safetensors" and "pinned" not in queue.peek()["entries"][0]
    assert "pinned" not in queued(queue, root, form, "run-c")


def test_a_queued_run_is_refused_when_it_cannot_continue(queue, root):
    parent = make_parent(root)
    form, _ = cont_form(root, parent)
    form["rank"] = 16
    with pytest.raises(tq.QueueError, match="Rank is 16"):
        queued(queue, root, form, "run-b")
    assert queue.peek()["entries"] == [] and keep.read_pins(parent) == set()


def test_a_queued_run_pins_first_and_leaves_no_pin_when_it_is_not_queued(queue, root, monkeypatch):
    parent = make_parent(root)
    form, _ = cont_form(root, parent)
    seen = []

    def hashing(*a):
        seen.append(keep.read_pins(parent))
        raise OSError("gone")
    monkeypatch.setattr(tq, "files_of", hashing)
    for before in (set(), {50}):
        if before:
            keep.set_pin(parent, 50, True)
        with pytest.raises(OSError):
            queued(queue, root, form, "run-b")
        assert seen.pop() == {50} and keep.read_pins(parent) == before and queue.peek()["entries"] == []


def test_the_pages_name_their_own_fields(root):
    parent = make_parent(root)
    form, _ = cont_form(root, parent)
    form["model_revision"] = "b" * 40
    said = start_view.problem(form, root / "run-b")
    assert said and "Revision " + "b" * 40 + " is another commit" in start_view.plain(said)
    assert "model.revision" not in start_view.plain(said)
    form["model_revision"] = "a" * 12
    assert start_view.problem(form, root / "run-b") is None
    assert "Give the new run another name" in start_view.plain(start_view.problem(form, parent))


class _Jobs:
    cwd = None

    def is_running(self):
        return False

    def current_job_dir(self):
        return None

    def record(self):
        return None


def test_a_queued_run_waits_for_the_user_when_its_checkpoint_is_gone_or_changed(queue, root):
    parent = make_parent(root)
    form, _ = cont_form(root, parent)
    entry = queued(queue, root, form, "run-b")
    st = state.reset()
    st.jobs = _Jobs()
    st.jobs.cwd = root
    runner = tq.QueueRunner(st, queue, scan=lambda roots: None, cards=lambda: [])
    lora = parent / "checkpoints" / "step-50" / "lora.safetensors"
    lora.write_bytes(b"other weights")
    runner._next(queue.peek()["entries"][0])
    held = queue.peek()["entries"][0]["held"]
    assert (held["why"], held["text"]) == ("start", "Step 50 of run-a changed since you queued this run.")
    queue.accept_files(entry["id"], root)  # (never accepts a changed checkpoint)
    queue.release(entry["id"])
    runner._next(queue.peek()["entries"][0])
    assert queue.peek()["entries"][0]["held"]["why"] == "start"
    lora.unlink()
    queue.release(entry["id"])
    runner._next(queue.peek()["entries"][0])
    held = queue.peek()["entries"][0]["held"]
    assert (held["why"], held["text"]) == ("start", "Step 50 of run-a is not there any more.")


# ------------------------------------------------------------------------------------------------ the pages

@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def simulate():
    async with user_simulation(main_file=MAIN) as user:
        if not hasattr(core.app.config, "reconnect_timeout"):
            core.app.config.reconnect_timeout = 3.0
        yield user


@pytest.fixture
def app(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("RULZLLM_APP_DIR", str(tmp_path / "app"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    caplog.set_level(logging.ERROR)
    (tmp_path / "app").mkdir()
    st = state.reset()
    st.gpu, st.gpu_loaded, st.gpus, st.gpus_loaded = None, True, [], True
    st.jobs = jobs.JobManager(folder=tmp_path / "app", cwd=tmp_path,
                              command=lambda cfg, job, resume=False: [sys.executable, "-c", "pass"])
    st.runner = None
    out = st.output_root()
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.jsonl").write_text('{"messages": []}\n', encoding="utf-8")
    yield st
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors


def shown(user, mark):
    try:
        return user.find(marker=mark).elements
    except AssertionError:
        return set()


def one(user, mark):
    return next(iter(user.find(marker=mark).elements))


def one_of(user, kind, label):
    return next(e for e in user.find(kind=kind).elements if e._props.get("label") == label)


@pytest.mark.anyio
async def test_continue_from_this_run_to_the_train_page_and_back_to_the_base_model(app):
    root = app.output_root()
    parent = make_parent(root)
    (parent / "status.json").write_text(json.dumps({"state": "done", "step": 100, "steps": 100}), encoding="utf-8")
    app.monitor_job = str(parent)
    async with simulate() as user:
        await user.open("/monitor")
        assert one(user, "continue-shown-run").enabled and one(user, "continue-run-a").enabled
        user.find(marker="continue-run-a").click()
        await user.should_see("Continue from run-a", retries=30)
        await user.should_see("is not changed")
        assert app.form["start_run"] == str(parent.resolve()) and app.form["start_step"] == 50
        assert one(user, "start-step").value == 50
        probes = one_of(user, ui.input, "Probes file (optional)")
        assert "Answered by the adapter of run-a, step 50 once" in probes._props["hint"]
        await user.should_see(marker="lora-locked")
        for label in ("Rank", "Alpha"):
            assert not one_of(user, ui.number, label).enabled
        one(user, "start-data").set_value("new")
        assert app.form["start_data"] == "new"
        await user.should_see("A long session counts as trained")
        user.find(marker="start-base").click()
        await user.should_see("The run starts from the base model now.", retries=30)
        assert app.form["start_run"] == "" and app.form["rank"] == 8
        assert not shown(user, "lora-locked")


@pytest.mark.anyio
async def test_the_check_can_be_skipped_only_after_it_refused(app):
    root = app.output_root()
    parent = make_parent(root)
    presets.use_run(app.form, parent, root, continue_from=True)
    async with simulate() as user:
        await user.open("/train")
        await user.should_see("Continue from run-a")
        assert not shown(user, "start-uncheck")
        # a start the trainer refused: its folder holds the config and the console with the reason
        child = root / "run-b"
        child.mkdir()
        (child / "config.yaml").write_text(runconfig.to_yaml(runconfig.build(app.form, child).raw), encoding="utf-8")
        cfg = rcfg.from_dict(yaml.safe_load((child / "config.yaml").read_text(encoding="utf-8")))
        with pytest.raises(starting.StartUnknown) as e:
            starting.of(cfg, child)
        (child / "console.log").write_text(f"10:00:00 {e.value}\n", encoding="utf-8")
        (app.jobs.record_path).write_text(json.dumps({"job_dir": str(child), "exit_code": 1}), encoding="utf-8")
        await user.should_see(marker="start-uncheck", retries=40)
        await user.should_see("press Continue without this check")
        user.find(marker="start-uncheck").click()
        await user.should_see("Continuing without the check")
        assert app.form["start_unchecked"] is True and not shown(user, "start-uncheck")
        user.find(marker="start-check-again").click()
        assert app.form["start_unchecked"] is False


@pytest.mark.anyio
async def test_adding_a_continued_run_to_the_queue_pins_the_checkpoint_and_says_so(app):
    root = app.output_root()
    parent = make_parent(root)
    presets.use_run(app.form, parent, root, continue_from=True)
    app.runner = tq.QueueRunner(app, app.queue)  # (its thread is not started)
    async with simulate() as user:
        await user.open("/train")
        user.find(marker="add-to-queue").click()
        await user.should_see("Step 50 of run-a is now pinned, because run-a-2 starts from it.", retries=50)
        assert keep.read_pins(parent) == {50}
        await user.open("/monitor")
        await user.should_see("continues from run-a, step 50")
