"""Keep the right checkpoint in the WebUI: the three settings, the Best and Pinned marks, pinning, what the best export
and early stop are reported as."""
import json
from pathlib import Path

import pytest
import yaml

from rulzllm import keep
from rulzllm.webui import export_page, monitor_page, presets, runconfig

HELD = [[0, 1.4], [10, 1.02], [20, 0.9], [30, 0.95]]


def raw_config(**train):
    raw = {"name": "run", "output_dir": "somewhere", "model": {"path": "Qwen/Qwen3-8B"},
           "data": {"sources": [{"path": "train.jsonl", "kind": "auto"}]}}
    if train:
        raw["train"] = train
    return raw


def checkpoint(run: Path, step: int) -> Path:
    folder = run / "checkpoints" / f"step-{step}"
    folder.mkdir(parents=True, exist_ok=True)
    for name in keep.CHECKPOINT_FILES:
        (folder / name).write_text("{}", encoding="utf-8")
    return folder


def write_status(run: Path, **over) -> dict:
    status = {"state": "done", "step": 30, "steps": 30, "held_out": HELD, "started": 1.0, "updated": 2.0,
              "checkpoints": ["checkpoints/step-10", "checkpoints/step-30"], **over}
    tmp = run / "status.new"
    tmp.write_text(json.dumps(status), encoding="utf-8")
    tmp.replace(run / "status.json")
    return status


def kept_run(root: Path, name="kept", **over) -> Path:
    """Checkpoints 10 and 30 on disk; step 20 had the lowest loss and has none."""
    run = root / name
    checkpoint(run, 10)
    checkpoint(run, 30)
    write_status(run, **over)
    return run


# ------------------------------------------------------------------------------------------------------------------
# The settings
# ------------------------------------------------------------------------------------------------------------------

def test_a_new_run_keeps_its_best_and_an_explicit_false_stays(tmp_path):
    form = runconfig.form_defaults("out")
    assert (form["keep_best"], form["early_stop"], form["export_best"]) == (True, 0, False)
    assert runconfig.form_from_dict(raw_config(), "out")["keep_best"] is True  # a config from before the switch
    assert runconfig.form_from_dict(raw_config(keep_best=None), "out")["keep_best"] is True
    assert runconfig.form_from_dict(raw_config(keep_best=False), "out")["keep_best"] is False
    form.update(model_path="Qwen/Qwen3-8B", sources=[{"path": "t.jsonl", "kind": "re"}], early_stop=None)
    res = runconfig.build(form, tmp_path / "r")  # an empty "Stop early after" is off
    assert res.ok, res.problem
    assert res.cfg.train.keep_best is True and res.cfg.train.early_stop == 0 and res.cfg.export.best is False


def test_saved_forms_and_presets_without_the_keys_get_the_defaults():
    old = {"rank": 8}
    form = runconfig.form_defaults("out")
    form.update(presets.clean(old))
    assert form["keep_best"] is True and form["early_stop"] == 0
    form.update(keep_best=False, early_stop=7, export_best=True)
    presets.apply_preset(form, old)
    assert (form["keep_best"], form["early_stop"], form["export_best"]) == (True, 0, False)
    presets.apply_preset(form, {"keep_best": False, "early_stop": 3, "export_best": True})
    assert (form["keep_best"], form["early_stop"], form["export_best"]) == (False, 3, True)
    assert presets.clean({"keep_best": "no", "early_stop": "4", "export_best": 1}) == {}


@pytest.mark.parametrize("over", [{"early_stop": -1}, {"early_stop": 4, "eval_every": 0}])
def test_a_refused_early_stop_names_its_field(tmp_path, over):
    form = runconfig.form_defaults("out")
    form.update(model_path="Qwen/Qwen3-8B", sources=[{"path": "t.jsonl", "kind": "re"}], **over)
    problem = runconfig.build(form, tmp_path / "r").problem
    assert problem.field == "early_stop" and "train.early_stop" in problem.message


# ------------------------------------------------------------------------------------------------------------------
# Marks and sentences
# ------------------------------------------------------------------------------------------------------------------

def test_best_is_the_lowest_loss_on_disk_and_a_missing_one_is_said(tmp_path):
    run = kept_run(tmp_path)
    status = export_page.cached_status(run)
    rows = export_page.checkpoint_marks(status, run, {10})
    assert [(r["step"], r["loss"], r["best"], r["pinned"]) for r in rows] == [(10, 1.02, False, True),
                                                                              (30, 0.95, True, False)]
    assert "step 20 (0.9000)" in export_page.best_note(status, rows)
    checkpoint(run, 20)
    assert export_page.best_note(status, export_page.checkpoint_marks(status, run, set())) == ""
    options = export_page.run_checkpoint_options(run)
    labels = export_page.checkpoint_labels(export_page.checkpoint_marks(status, run, {10}), options)
    assert labels == {30: "step 30", 20: "step 20, Best (held-out 0.9000)", 10: "step 10, Pinned"}
    worse = {**status, "held_out": [[0, 0.5], *HELD[1:]]}
    assert "No checkpoint beat the starting point" in export_page.best_note(worse, rows)
    assert export_page.best_note({"state": "done"}, rows) == ""  # an old run without a held-out loss
    assert [r["best"] for r in export_page.checkpoint_marks(None, run, set())] == [False, False, False]


def test_unreadable_pins_are_unknown_not_empty_and_are_read_again_once_replaced(tmp_path):
    run = kept_run(tmp_path)
    assert export_page.pins_state(run) == (set(), "")
    keep.pins_path(run).write_text("{oops", encoding="utf-8")
    pins, why = export_page.pins_state(run)
    assert pins is None and "not known" in why and "no checkpoint of this run is deleted" in why
    assert {r["pinned"] for r in export_page.checkpoint_marks({}, run, pins)} == {None}
    keep.pins_path(run).write_text(json.dumps({"format": 1, "steps": [10]}), encoding="utf-8")
    assert export_page.pins_state(run) == ({10}, "")


def test_exports_are_labelled_last_step_and_best(tmp_path):
    run = kept_run(tmp_path)
    for folder, step in (("export", 30), ("exports/step-20-20260101-000000", 20)):
        (run / folder).mkdir(parents=True)
        (run / folder / f"run-step{step}-lora-f32.gguf").write_bytes(b"x")
    exports = export_page.list_exports(run)
    tags = export_page.export_tags(exports, export_page.cached_status(run), run)
    named = {e["name"]: tags[e["path"]] for e in exports}
    assert named == {"export": ["Last step"], "step-20-20260101-000000": ["Best"]}
    assert sorted(export_page.gguf_options(run).values()) == [
        "run-step20-lora-f32.gguf  (step-20-20260101-000000, best)", "run-step30-lora-f32.gguf  (export, last step)"]


def test_the_export_of_an_earlier_end_is_not_called_last_step_or_best(tmp_path):
    run = kept_run(tmp_path)
    (run / "export").mkdir()
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))

    def tags(**changes):
        (run / "status.json").write_text(json.dumps({**status, **changes}), encoding="utf-8")
        export_page._status_cache.clear()
        (e,) = export_page.list_exports(run)
        return (export_page.export_tags([e], export_page.cached_status(run), run)[e["path"]],
                {k.rsplit("step", 1)[1].split("-")[0]: v.split("(")[1] for k, v in export_page.gguf_options(run).items()})

    (run / "export" / "run-step10-lora-f32.gguf").write_bytes(b"x")
    assert tags(state="training", step=25) == ([], {"10": "export)"})  # resumed: still the export of the first end
    # done at step 30, but the new GGUF could not be made: the folder is the last step's, the file is not
    assert tags(state="done", step=30) == (["Last step", "Best"], {"10": "export)"})
    (run / "export" / "run-step30-lora-f32.gguf").write_bytes(b"x")
    assert tags(state="done", step=30) == (["Last step", "Best"],
                                           {"10": "export)", "30": "export, last step, best)"})


def test_early_stop_and_a_failed_best_export_in_words():
    stopped = {"early_stopped": {"step": 40, "best_step": 25, "patience": 3, "planned_steps": 100}}
    assert monitor_page.early_stop_text(stopped) == (
        "Stopped early at step 40 of 100 because the held-out loss did not improve in 3 measurements; the best was "
        "step 25.")
    stopped["early_stopped"].update(best_step=None, patience=1)
    assert monitor_page.early_stop_text(stopped).endswith("did not improve in 1 measurement.")
    assert monitor_page.early_stop_text({}) == "" and monitor_page.early_stop_text(None) == ""
    failed = {"best_export": {"step": 25, "error": "OSError: disk full"}}
    assert any("step 25" in m and "disk full" in m for m in monitor_page.error_messages(failed, None))
    assert export_page.best_export_error({"best_export": {"step": 25, "error": None}}) == ""


# ------------------------------------------------------------------------------------------------------------------
# The pages
# ------------------------------------------------------------------------------------------------------------------

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402
from test_webui_pages import anyio_backend, env, simulate, wait_until  # noqa: E402, F401


def shown(user, text):
    return [e for e in user.client.elements.values() if getattr(e, "text", None) == text and e.visible]


def element(user, marker):
    return next(iter(user.find(marker=marker).elements))


def visible(user, marker) -> bool:
    """Whether the marked element is on the page and visible."""
    return any(marker in getattr(e, "_markers", []) and e.visible for e in user.client.elements.values())


@pytest.mark.anyio
async def test_the_monitor_marks_pins_and_follows_the_file(env):  # noqa: F811
    run = kept_run(env["out"])
    env["state"].monitor_job = str(run)
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("held-out 0.9500")
        assert len(shown(user, "Best")) == 1 and not shown(user, "Pinned")
        await user.should_see("there is no checkpoint of that step here")
        user.find(marker="pin-10").click()
        await user.should_see("Pinned step 10")
        assert keep.read_pins(run) == {10}
        assert await wait_until(lambda: shown(user, "Pinned"))
        assert element(user, "pin-10").text == "Unpin"
        keep.set_pin(run, 10, False)  # another window: the label follows the file without a reload
        assert await wait_until(lambda: not shown(user, "Pinned"))
        keep.pins_path(run).write_text("{oops", encoding="utf-8")
        await user.should_see("which checkpoints are pinned is not known", retries=50)
        with pytest.raises(AssertionError):  # no button claims a state nobody knows
            user.find(marker="pin-10")


@pytest.mark.anyio
async def test_a_pin_that_cannot_be_set_is_said(env):  # noqa: F811
    run = kept_run(env["out"])
    (run / "checkpoints" / "step-10" / "optimizer.pt").unlink()
    env["state"].monitor_job = str(run)
    async with simulate() as user:
        await user.open("/monitor")
        user.find(marker="pin-10").click()
        await user.should_see("cannot be pinned")
    assert keep.read_pins(run) == set()


@pytest.mark.anyio
async def test_the_monitor_says_why_a_run_stopped_early(env):  # noqa: F811
    info = {"step": 30, "best_step": 20, "patience": 2, "planned_steps": 80}
    run = kept_run(env["out"], steps=80, early_stopped=info,
                   best_export={"step": 20, "error": "RuntimeError: no llama.cpp"})
    env["state"].monitor_job = str(run)
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("Stopped early at step 30 of 80 because the held-out loss did not improve in 2 "
                              "measurements; the best was step 20.")
        await user.should_see("The export of the best checkpoint (step 20) failed: RuntimeError: no llama.cpp")
        with pytest.raises(AssertionError):
            user.find(kind=ui.button, content="Resume")


@pytest.mark.anyio
async def test_the_export_page_marks_the_picker_and_pins_the_chosen_checkpoint(env):  # noqa: F811
    run = kept_run(env["out"], best_export={"step": 20, "error": "OSError: disk full"})
    env["state"].monitor_job = str(run)
    async with simulate() as user:
        await user.open("/export")
        step_sel = [e for e in user.find(kind=ui.select).elements if e.props.get("label") == "Checkpoint"][0]
        assert step_sel.options == {30: "step 30, Best (held-out 0.9500)", 10: "step 10"} and step_sel.value == 30
        await user.should_see("there is no checkpoint of that step here")
        await user.should_see("The export of the best checkpoint (step 20) failed: OSError: disk full")
        step_sel.set_value(10)
        user.find(marker="pin-button").click()
        await user.should_see("Pinned step 10")
        assert keep.read_pins(run) == {10} and step_sel.options[10] == "step 10, Pinned" and step_sel.value == 10
        assert element(user, "pin-button").text == "Unpin"
        checkpoint(run, 20)  # the run goes on while the page is open
        assert await wait_until(lambda: 20 in step_sel.options)
        assert step_sel.value == 10 and step_sel.options[20].startswith("step 20, Best")
        user.find(marker="pin-button").click()
        await user.should_see("Unpinned step 10")
        assert keep.read_pins(run) == set() and element(user, "pin-button").text == "Pin"
        keep.pins_path(run).write_text("{oops", encoding="utf-8")
        await user.should_see("which checkpoints are pinned is not known", retries=50)
        assert not visible(user, "pin-button")


@pytest.mark.anyio
async def test_the_train_page_has_the_settings_and_flags_early_stop(env):  # noqa: F811
    st = env["state"]
    st.form.update(name="x", model_path="Qwen/Qwen3-8B", sources=[{"path": "C:/d/t.jsonl", "kind": "re"}],
                   eval_every=0, early_stop=4)
    note = "With Keep the best checkpoint off"
    async with simulate() as user:
        await user.open("/train")
        keep_sw = element(user, "keep-best")
        assert keep_sw.value is True and element(user, "export-best").value is False
        with pytest.raises(AssertionError):
            user.find(content=note)
        keep_sw.set_value(False)
        await user.should_see(note)
        user.find(kind=ui.button, content="Start training").click()
        await user.should_see("train.early_stop needs the held-out loss")
        assert element(user, "early-stop").props.get("error") is True
        st.form["eval_every"] = 25
        element(user, "export-best").set_value(True)
        assert not visible(user, "early-stop-note")
        user.find(kind=ui.button, content="Start training").click()
        config = env["out"] / "x" / "config.yaml"
        assert await wait_until(config.exists)
        raw = yaml.safe_load(config.read_text(encoding="utf-8"))
        assert (raw["train"]["keep_best"], raw["train"]["early_stop"], raw["export"]["best"]) == (False, 4, True)
        assert await wait_until(lambda: not st.jobs.is_running())
