"""`rulzllm.keepawake`: the request to Windows while a job runs, where the jobs make it, and the switch in Settings.
Nothing real is called: the function that would be kernel32's is replaced."""
from __future__ import annotations

import ctypes
import json
import logging
import sys
import threading
from pathlib import Path

import pytest

from rulzllm import keepawake, taskscores, train
from rulzllm.export import __main__ as export_cli
from rulzllm.webui import jobs
from rulzllm.webui import settings as settings_mod

HOLD = keepawake.ES_CONTINUOUS | keepawake.ES_SYSTEM_REQUIRED
CLEAR = keepawake.ES_CONTINUOUS


@pytest.fixture
def calls(monkeypatch):
    """The flags the fake SetThreadExecutionState was called with, in order."""
    made: list[int] = []

    def fake(flags):
        made.append(flags)
        return CLEAR

    monkeypatch.delenv(keepawake.ENV, raising=False)
    monkeypatch.setattr(keepawake, "_load_api", lambda: fake)
    monkeypatch.setattr(keepawake, "_warned", False)
    return made


# ------------------------------------------------------------------------------------------------------------ hold()
def test_the_flags_keep_the_system_awake_and_leave_the_display_alone():
    assert (keepawake.ES_CONTINUOUS, keepawake.ES_SYSTEM_REQUIRED) == (0x80000000, 0x00000001)


def test_hold_asks_at_the_start_and_clears_at_the_end(calls):
    with keepawake.hold():
        assert calls == [HOLD]
    assert calls == [HOLD, CLEAR]


def test_hold_clears_when_the_job_raises(calls):
    with pytest.raises(KeyboardInterrupt), keepawake.hold():
        raise KeyboardInterrupt
    assert calls == [HOLD, CLEAR]


def test_the_environment_variable_turns_it_off(calls, monkeypatch):
    monkeypatch.setenv(keepawake.ENV, "0")
    with keepawake.hold():
        pass
    assert calls == []
    monkeypatch.setenv(keepawake.ENV, "1")
    with keepawake.hold():
        pass
    assert calls == [HOLD, CLEAR]


def failing(flags):
    raise OSError("no kernel32")


def missing():
    raise AttributeError("SetThreadExecutionState")


@pytest.mark.parametrize("load", [lambda: failing, lambda: (lambda flags: 0), missing])
def test_a_failure_is_logged_once_and_never_fails_the_job(calls, monkeypatch, caplog, load):
    monkeypatch.setattr(keepawake, "_load_api", load)
    ran = []
    with caplog.at_level(logging.WARNING, logger="rulzllm.keepawake"):
        for _ in range(2):
            with keepawake.hold():
                ran.append(1)
    assert ran == [1, 1]
    assert [r.getMessage() for r in caplog.records if "keep Windows awake" in r.getMessage()] != []
    assert len(caplog.records) == 1


def test_nothing_is_loaded_off_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert keepawake._load_api() is None


def test_on_windows_the_types_are_unsigned(monkeypatch):
    class Function:
        def __call__(self, flags):
            return 0

    class Kernel32:
        SetThreadExecutionState = Function()

    loaded = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", lambda name: loaded.append(name) or Kernel32(), raising=False)
    fn = keepawake._load_api()
    assert loaded == ["kernel32"] and fn is Kernel32.SetThreadExecutionState
    assert fn.argtypes == [ctypes.c_uint] and fn.restype is ctypes.c_uint


# ------------------------------------------------------------------------------------------------ the job processes
def held(calls):
    """What a job's body records: whether the request is in place, and that it is made on the main thread."""
    return calls == [HOLD] and threading.current_thread() is threading.main_thread()


@pytest.fixture
def training(calls, monkeypatch):
    seen = []

    def run(cfg, job_dir, **kwargs):
        seen.append((held(calls), kwargs["resume"]))
        return {"state": "done", "step": 1, "total_steps": 1, "exports": {}, "job_dir": str(job_dir)}

    monkeypatch.setattr(train.rcfg, "load", lambda path: object())
    monkeypatch.setattr(train, "run", run)
    return seen


@pytest.mark.parametrize("extra,resume", [([], False), (["--resume"], True)])
def test_a_training_run_and_a_resume_hold_it(calls, training, extra, resume):
    assert train.main(["config.yaml", *extra]) == 0
    assert training == [(True, resume)] and calls == [HOLD, CLEAR]


def test_a_failed_run_lets_go(calls, training, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(train, "run", boom)
    assert train.main(["config.yaml"]) == 1
    assert calls == [HOLD, CLEAR]


def test_a_fit_check_holds_it(calls, monkeypatch):
    seen = []
    monkeypatch.setattr(train, "fit_check_main", lambda *a, **k: seen.append(held(calls)) or 0)
    level = train.log.level
    try:
        assert train.main(["config.yaml", "--fit-check"]) == 0
    finally:
        train.log.setLevel(level)
    assert seen == [True] and calls == [HOLD, CLEAR]


def test_a_config_check_does_not(calls, monkeypatch):
    monkeypatch.setattr(train, "check", lambda *a: {"ok": True})
    assert train.main(["config.yaml", "--check"]) == 0
    assert calls == []


def test_an_export_holds_it(calls, monkeypatch, tmp_path):
    seen = []

    def export_job(job_dir, step, **kwargs):
        seen.append(held(calls))
        return {"out_dir": str(kwargs["out_dir"]), "logits_check": None}

    monkeypatch.setattr(export_cli, "export_job", export_job)
    assert export_cli.main([str(tmp_path), "--out", str(tmp_path / "out")]) == 0
    assert seen == [True] and calls == [HOLD, CLEAR]


def test_task_scores_hold_it(calls, monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(taskscores, "run_taskscores", lambda *a, **k: seen.append(held(calls)) or {})
    assert taskscores.main([str(tmp_path), "--model", "m", "--adapter", "a"]) == 0
    assert seen == [True] and calls == [HOLD, CLEAR]


# ------------------------------------------------------------------------------------------------------ the settings
def test_an_old_settings_file_and_a_bad_value_leave_it_on(tmp_path):
    path = tmp_path / settings_mod.SETTINGS_FILE
    for stored, want in (({"theme": "light"}, "on"), ({"keep_awake": "maybe"}, "on"), ({"keep_awake": False}, "on"),
                         ({"keep_awake": "off"}, "off")):
        path.write_text(json.dumps(stored), encoding="utf-8")
        assert settings_mod.load(tmp_path).keep_awake == want, stored


@pytest.fixture
def started(monkeypatch, tmp_path):
    """The extra environment each job was started with; no process is made."""
    seen: list[dict] = []

    def popen(cmd, cwd, log, extra_env=None):
        seen.append(extra_env)
        raise OSError("not started")

    monkeypatch.delenv(keepawake.ENV, raising=False)
    monkeypatch.setattr(jobs, "_popen", popen)
    return seen


def start(folder: Path, **kwargs):
    with pytest.raises(jobs.JobError, match="not started"):
        jobs.JobManager(folder, **kwargs).start(folder / "run", "x: 1")


def test_jobs_are_told_when_the_switch_is_off(started, tmp_path):
    start(tmp_path)
    settings_mod.save(settings_mod.Settings(keep_awake="off"), tmp_path)
    start(tmp_path)
    start(tmp_path, env={"OTHER": "1"})
    settings_mod.save(settings_mod.Settings(keep_awake="on"), tmp_path)
    start(tmp_path)
    assert started == [{}, {keepawake.ENV: "0"}, {keepawake.ENV: "0", "OTHER": "1"}, {}]


# ---------------------------------------------------------------------------------------------------------- the page
@pytest.fixture
def keep_modules():
    """NiceGUI's user_simulation drops the rulzllm package from sys.modules on exit (see test_webui_audit.py), and this
    file runs before the trainer's tests: they are to find the modules they imported, so put them back."""
    saved = {name: module for name, module in sys.modules.items() if name == "rulzllm" or name.startswith("rulzllm.")}
    yield
    sys.modules.update(saved)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_the_switch_in_settings_is_on_by_default_and_is_saved(keep_modules, monkeypatch, tmp_path):
    pytest.importorskip("nicegui.testing.user_simulation")
    from nicegui import ui
    from test_webui_audit import simulate

    from rulzllm.webui import state

    monkeypatch.setenv("RULZLLM_APP_DIR", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    st = state.reset()
    st.gpu, st.gpu_loaded, st.gpus, st.gpus_loaded = None, True, [], True
    async with simulate() as user:
        await user.open("/settings")
        await user.should_see("The screen may still turn off")
        switch = user.find(kind=ui.switch, content="Keep the PC awake").elements.pop()
        assert switch.value is True
        switch.set_value(False)
        user.find(kind=ui.button, content="Save").click()
        await user.should_see("Settings saved.")
    assert settings_mod.load(tmp_path).keep_awake == "off"
