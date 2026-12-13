# Named test_webui_*: NiceGUI's user_simulation drops the rulzllm package from sys.modules on exit, so this file must run
# after the trainer tests (alphabetically), like the other user_simulation test files.
"""Regression tests for the WebUI audit findings B4-B12 and P3 (each test names its finding).

Pages run in NiceGUI's user simulation (no browser, no GPU); everything else is plain function tests."""
import asyncio
import json
import logging
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from rulzllm.webui import jobs, settings as settings_mod, state, votes

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")
FAKE = str(Path(__file__).with_name("webui_fake_trainer.py"))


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
def env(tmp_path, monkeypatch, caplog):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZLLM_APP_DIR", str(app_dir))
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    st = state.reset()
    st.gpu, st.gpu_loaded = None, True
    st.gpus, st.gpus_loaded = [], True
    caplog.set_level(logging.ERROR)
    yield {"state": st, "app": app_dir, "tmp": tmp_path, "mp": monkeypatch}
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors


def saved(env) -> dict:
    return json.loads((env["app"] / settings_mod.SETTINGS_FILE).read_text(encoding="utf-8"))


def fake_cmd(mode):
    return lambda cfg, job_dir, resume=False: [sys.executable, FAKE, str(job_dir), mode, "resume" if resume else "start"]


# ---------------------------------------------------------------------------------------------------------------------
# B4: one live Settings object; a Save after the look toggle or an earlier Save writes what was typed
# ---------------------------------------------------------------------------------------------------------------------

def test_b4_save_after_look_toggle_writes_the_typed_folders(env):
    from rulzllm.webui import theme

    st = env["state"]
    cfg = st.settings
    theme.save_look(True)
    cfg.output_dir = str(env["tmp"] / "typed-out")
    cfg.llama_cpp_dir = str(env["tmp"] / "typed-llama")
    cfg.models_dir = str(env["tmp"] / "typed-models")
    st.save_settings()
    data = saved(env)
    assert data["output_dir"] == str(env["tmp"] / "typed-out")
    assert data["llama_cpp_dir"] == str(env["tmp"] / "typed-llama")
    assert data["models_dir"] == str(env["tmp"] / "typed-models")
    assert data["theme"] == "light"  # the look toggle's change is not lost either
    assert st.settings.output_dir == str(env["tmp"] / "typed-out")
    assert st.settings is cfg  # one live object


def test_b4_save_look_updates_the_live_object_in_place(env):
    from rulzllm.webui import theme

    st = env["state"]
    cfg = st.settings
    theme.save_look(True)
    assert st.settings is cfg and cfg.theme == "light"


@pytest.mark.anyio
async def test_b4_page_saves_twice_and_after_a_look_toggle(env):
    st = env["state"]
    typed = {name: str(env["tmp"] / name) for name in ("o1", "o2", "o3", "l2", "m2")}
    async with simulate() as user:
        await user.open("/settings")
        await user.should_see("GGUF export")
        out = user.find(kind=ui.input, content="Output folder").elements.pop()
        llama = user.find(kind=ui.input, content="llama.cpp folder").elements.pop()
        models = user.find(kind=ui.input, content="Models folder").elements.pop()
        out.set_value(typed["o1"])
        user.find(kind=ui.button, content="Save").click()
        await user.should_see("Settings saved.")
        assert saved(env)["output_dir"] == typed["o1"]
        out.set_value(typed["o2"])  # an earlier Save on the same page
        llama.set_value(typed["l2"])
        models.set_value(typed["m2"])
        user.find(kind=ui.button, content="Save").click()
        await asyncio.sleep(0.3)
        assert saved(env)["output_dir"] == typed["o2"]
        assert saved(env)["llama_cpp_dir"] == typed["l2"] and saved(env)["models_dir"] == typed["m2"]
        user.find(kind=ui.toggle).elements.pop().set_value("light")  # the look toggle replaced the state's object
        await asyncio.sleep(0.3)
        out.set_value(typed["o3"])
        user.find(kind=ui.button, content="Save").click()
        await asyncio.sleep(0.3)
    data = saved(env)
    assert data["output_dir"] == typed["o3"] and data["llama_cpp_dir"] == typed["l2"]
    assert data["models_dir"] == typed["m2"] and data["theme"] == "light"
    assert st.settings.output_dir == typed["o3"]


# ---------------------------------------------------------------------------------------------------------------------
# B5: a start whose process cannot be created is a clean JobError and leaves nothing behind
# ---------------------------------------------------------------------------------------------------------------------

def test_b5_popen_failure_is_a_joberror_and_leaves_no_record_or_folder(env, monkeypatch):
    mgr = jobs.JobManager(folder=env["app"], cwd=env["tmp"], command=fake_cmd("quick"))
    out = env["tmp"] / "out"
    run = out / "will-fail"

    def boom(*a, **k):
        raise OSError("cannot start")

    real_popen = jobs._popen
    monkeypatch.setattr(jobs, "_popen", boom)
    with pytest.raises(jobs.JobError, match="cannot start"):
        mgr.start(run, "name: x\n")
    assert mgr.record() is None and not mgr.record_path.exists()
    assert mgr.current_job_dir() is None and not mgr.is_running()
    assert not run.exists()  # the folder this start made is gone, so the name is free
    assert not jobs.job_taken(out, "will-fail")
    monkeypatch.setattr(jobs, "_popen", real_popen)
    rec = mgr.start(run, "name: x\n")  # the same name starts fine afterwards
    assert rec["pid"]
    deadline = time.time() + 30
    while mgr.is_running() and time.time() < deadline:
        time.sleep(0.1)


def test_b5_popen_failure_in_an_existing_empty_folder_removes_only_what_the_start_wrote(env, monkeypatch):
    mgr = jobs.JobManager(folder=env["app"], cwd=env["tmp"], command=fake_cmd("quick"))
    run = env["tmp"] / "out" / "empty-but-there"
    run.mkdir(parents=True)
    monkeypatch.setattr(jobs, "_popen", lambda *a, **k: (_ for _ in ()).throw(OSError("nope")))
    with pytest.raises(jobs.JobError):
        mgr.start(run, "name: x\n")
    assert run.is_dir() and list(run.iterdir()) == []
    assert mgr.record() is None


def test_b5_resume_failure_keeps_the_run_and_the_earlier_record(env, monkeypatch):
    mgr = jobs.JobManager(folder=env["app"], cwd=env["tmp"], command=fake_cmd("quick"))
    run = env["tmp"] / "out" / "old-run"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text("name: old\n", encoding="utf-8")
    (run / "train.log").write_text("earlier line\n", encoding="utf-8")
    earlier = {"pid": 1, "job_dir": str(run), "started": 1.0, "create_time": 1.0, "mode": "start", "exit_code": 0,
               "ended": 2.0}
    jobs._write_record(mgr.record_path, earlier)
    monkeypatch.setattr(jobs, "_popen", lambda *a, **k: (_ for _ in ()).throw(OSError("nope")))
    with pytest.raises(jobs.JobError):
        mgr.resume(run)
    assert (run / "config.yaml").read_text(encoding="utf-8") == "name: old\n"
    assert (run / "train.log").read_text(encoding="utf-8").startswith("earlier line")
    rec = mgr.record()
    assert rec is not None and "starting" not in rec and rec["exit_code"] == 0


# ---------------------------------------------------------------------------------------------------------------------
# B6: a vote write never replaces a file that could not be read with a one-vote file
# ---------------------------------------------------------------------------------------------------------------------

def _vote(job_dir, probe="p1"):
    return votes.record(job_dir, 0, 10, probe, 0, 10, "left")


def test_b6_unreadable_votes_file_is_not_overwritten(tmp_path, monkeypatch):
    _vote(tmp_path, "p1")
    _vote(tmp_path, "p2")
    before = (tmp_path / "votes.json").read_bytes()
    real = Path.read_text

    def deny(self, *a, **k):
        if self.name == "votes.json":
            raise PermissionError("locked by a scanner")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", deny)
    with pytest.raises(PermissionError):
        _vote(tmp_path, "p3")
    with pytest.raises(PermissionError):
        votes.undo_last(tmp_path)
    monkeypatch.undo()
    assert (tmp_path / "votes.json").read_bytes() == before
    assert len(votes.load(tmp_path)) == 2


def test_b6_a_briefly_locked_votes_file_is_retried(tmp_path, monkeypatch):
    _vote(tmp_path, "p1")
    real = Path.read_text
    calls = {"n": 0}

    def flaky(self, *a, **k):
        if self.name == "votes.json" and calls["n"] < 2:
            calls["n"] += 1
            raise PermissionError("busy")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", flaky)
    _vote(tmp_path, "p2")
    monkeypatch.undo()
    assert [v["probe_id"] for v in votes.load(tmp_path)] == ["p1", "p2"]


def test_b6_corrupt_votes_file_is_moved_aside_before_writing(tmp_path):
    (tmp_path / "votes.json").write_text("[{\"step_a\": 1,", encoding="utf-8")
    _vote(tmp_path, "p1")
    assert [v["probe_id"] for v in votes.load(tmp_path)] == ["p1"]
    aside = list(tmp_path.glob("votes.json.corrupt-*"))
    assert len(aside) == 1 and aside[0].read_text(encoding="utf-8") == "[{\"step_a\": 1,"
    # undo on a corrupt file moves it aside too and finds nothing to undo
    (tmp_path / "votes.json").write_text("not json", encoding="utf-8")
    assert votes.undo_last(tmp_path) is None
    assert len(list(tmp_path.glob("votes.json.corrupt-*"))) == 2


def test_b6_non_utf8_votes_file_is_moved_aside_and_a_bom_is_read(tmp_path):
    (tmp_path / "votes.json").write_bytes(b"\xff\xfe[")  # not UTF-8 text
    _vote(tmp_path, "p1")
    assert [v["probe_id"] for v in votes.load(tmp_path)] == ["p1"]
    assert len(list(tmp_path.glob("votes.json.corrupt-*"))) == 1
    kept = (tmp_path / "votes.json").read_text(encoding="utf-8")
    (tmp_path / "votes.json").write_bytes(b"\xef\xbb\xbf" + kept.encode("utf-8"))  # the same votes with a BOM
    _vote(tmp_path, "p2")
    assert [v["probe_id"] for v in votes.load(tmp_path)] == ["p1", "p2"]
    assert len(list(tmp_path.glob("votes.json.corrupt-*"))) == 1  # a BOM is not damage


@pytest.mark.skipif(os.name != "nt", reason="drive-relative paths exist on Windows only")
def test_b11_a_drive_relative_folder_gets_its_drive():
    stored = settings_mod._stored_output_dir("/runs")
    assert stored[1:3] == ":\\" and stored.lower().endswith("runs")


def test_b6_missing_file_is_empty_and_load_stays_lenient(tmp_path):
    assert votes.load(tmp_path) == []
    _vote(tmp_path)
    assert len(votes.load(tmp_path)) == 1
    (tmp_path / "votes.json").write_text("xx", encoding="utf-8")
    assert votes.load(tmp_path) == []  # display only: no error, nothing moved
    assert not list(tmp_path.glob("votes.json.corrupt-*"))


# ---------------------------------------------------------------------------------------------------------------------
# B7: the estimate shown follows the base weights chosen now
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.anyio
async def test_b7_estimate_follows_a_changed_base_format(env):
    st = env["state"]
    tool = lambda mode: (lambda cfg, work_dir, **kw: [sys.executable, FAKE, str(work_dir), mode])  # noqa: E731
    st.plan = jobs.FitPlanJob(folder=env["app"], cwd=env["tmp"], command=tool("plan"))
    st.form.update(name="x", model_path="Qwen/Qwen3-8B", sources=[{"path": "C:/d/train.jsonl", "kind": "re"}],
                   base_format="int8")
    async with simulate() as user:
        await user.open("/train")
        user.find(kind=ui.button, content="Estimate fit").click()
        await user.should_see("Estimated to fit", retries=100)
        st.form["base_format"] = "bf16"  # the Base weights select writes the form like this
        await user.should_see("Estimated not to fit", retries=60)


# ---------------------------------------------------------------------------------------------------------------------
# B8: run names Windows cannot use
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["CON", "con", "Prn", "AUX", "nul", "COM1", "com9", "LPT1", "lpt9", "con.txt",
                                  "NUL.tar.gz", "aux.log", "COM3.x", "run.", "my-run.", "a.."])
def test_b8_windows_device_names_and_trailing_dots_are_refused(name):
    assert jobs.job_name_error(name), name


@pytest.mark.parametrize("name", ["run-1", "console", "CONFIG", "aux1", "COM10", "com", "lpt", "nullable", "a.b",
                                  "run_2026.01", "x" * 64])
def test_b8_ordinary_names_still_pass(name):
    assert jobs.job_name_error(name) is None, name


# ---------------------------------------------------------------------------------------------------------------------
# B9: a corrupt settings file is kept; a locked target is retried
# ---------------------------------------------------------------------------------------------------------------------

def test_b9_corrupt_settings_file_is_moved_aside_once(env, caplog):
    path = env["app"] / settings_mod.SETTINGS_FILE
    path.write_text("{\"output_dir\": \"D:/keep-me\",", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        s = settings_mod.load()
    assert s == settings_mod.Settings()
    aside = list(env["app"].glob(settings_mod.SETTINGS_FILE + ".corrupt-*"))
    assert len(aside) == 1 and "keep-me" in aside[0].read_text(encoding="utf-8")
    assert not path.exists()
    assert any("corrupt" in r.getMessage().lower() for r in caplog.records)
    settings_mod.load()  # a missing file now: defaults, nothing more is moved
    assert len(list(env["app"].glob(settings_mod.SETTINGS_FILE + ".corrupt-*"))) == 1


def test_b9_a_settings_file_that_is_not_utf8_is_moved_aside_not_a_crash(env):
    path = env["app"] / settings_mod.SETTINGS_FILE
    path.write_bytes(b'{"output_dir": "D:/caf\xe9"}')  # cp1252, not UTF-8
    assert settings_mod.load() == settings_mod.Settings()
    assert len(list(env["app"].glob(settings_mod.SETTINGS_FILE + ".corrupt-*"))) == 1 and not path.exists()


def test_b9_a_file_that_is_not_an_object_counts_as_corrupt(env):
    (env["app"] / settings_mod.SETTINGS_FILE).write_text("[1, 2]", encoding="utf-8")
    assert settings_mod.load() == settings_mod.Settings()
    assert len(list(env["app"].glob(settings_mod.SETTINGS_FILE + ".corrupt-*"))) == 1


def test_b9_unreadable_but_not_corrupt_file_is_left_alone(env, monkeypatch):
    settings_mod.save(settings_mod.Settings(output_dir=str(env["tmp"] / "o")))
    real = Path.read_text

    def deny(self, *a, **k):
        if self.name == settings_mod.SETTINGS_FILE:
            raise PermissionError("busy")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", deny)
    assert settings_mod.load() == settings_mod.Settings()
    monkeypatch.setattr(Path, "read_text", real)
    assert (env["app"] / settings_mod.SETTINGS_FILE).is_file()
    assert not list(env["app"].glob(settings_mod.SETTINGS_FILE + ".corrupt-*"))


def test_b9_save_retries_a_locked_target(env, monkeypatch):
    real = os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        if calls["n"] < 3:
            calls["n"] += 1
            raise PermissionError("target busy")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    settings_mod.save(settings_mod.Settings(theme="light"))
    monkeypatch.setattr(os, "replace", real)
    assert calls["n"] == 3 and saved(env)["theme"] == "light"
    assert not list(env["app"].glob("*.tmp"))


# ---------------------------------------------------------------------------------------------------------------------
# B10: a vote that could not be written can be cast again
# ---------------------------------------------------------------------------------------------------------------------

def _make_fake_run(out_dir: Path, name: str) -> Path:
    import subprocess

    run_dir = out_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, FAKE, str(run_dir), "quick"], env={**os.environ, "FAKE_SHAPE": "train_helper"},
                   check=True, timeout=60)
    return run_dir


@pytest.mark.anyio
async def test_b10_a_failed_vote_write_does_not_lock_the_probe(env):
    from rulzllm.webui import taskscores_page

    st = env["state"]
    run = _make_fake_run(st.output_root(), "run-m4")
    st.monitor_job = str(run)
    env["mp"].setattr(taskscores_page, "get_suite_client", lambda: taskscores_page._FallbackClient("offline"))
    real = votes.record
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError("votes.json is locked")
        return real(*a, **k)

    env["mp"].setattr(votes, "record", flaky)
    async with simulate() as user:
        await user.open("/compare")
        await user.should_see("2 probes in common.")
        user.find(marker="vote-left").click()
        await user.should_see("locked")  # the error is shown, not swallowed
        assert votes.load(run) == []
        user.find(marker="vote-left").click()  # the same probe can be voted on again
        await user.should_see("You voted:", retries=30)
    assert calls["n"] == 2 and len(votes.load(run)) == 1


# ---------------------------------------------------------------------------------------------------------------------
# B11: the output folder is stored absolute
# ---------------------------------------------------------------------------------------------------------------------

def test_b11_a_relative_output_folder_is_saved_absolute(env, monkeypatch):
    cwd = env["tmp"] / "webui-cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    st = env["state"]
    st.settings.output_dir = "runs/here"
    st.save_settings()
    expected = os.path.abspath(cwd / "runs" / "here")
    assert saved(env)["output_dir"] == expected
    assert st.settings.output_dir == expected and st.output_root() == Path(expected)
    monkeypatch.chdir(env["tmp"])  # another cwd later: the folder does not move
    assert settings_mod.load().effective_output_dir() == Path(expected)


def test_b11_empty_output_folder_stays_empty(env):
    st = env["state"]
    st.settings.output_dir = "   "
    st.save_settings()
    assert saved(env)["output_dir"] == ""
    assert st.output_root() == env["app"] / "output"


@pytest.mark.anyio
async def test_b11_page_saves_a_typed_relative_folder_absolute(env, monkeypatch):
    cwd = env["tmp"] / "webui-cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    st = env["state"]
    async with simulate() as user:
        await user.open("/settings")
        await user.should_see("GGUF export")
        user.find(kind=ui.input, content="Output folder").elements.pop().set_value("rel-out")
        user.find(kind=ui.button, content="Save").click()
        await user.should_see("Settings saved.")
    expected = os.path.abspath(cwd / "rel-out")
    assert saved(env)["output_dir"] == expected
    assert st.form["output_root"] == expected


# ---------------------------------------------------------------------------------------------------------------------
# B12: the folder picker's drive probe runs off the event loop
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.anyio
async def test_b12_quick_places_runs_off_the_event_loop(env):
    from rulzllm.webui import pickers

    loop_thread = threading.get_ident()
    seen = []
    real = pickers.quick_places

    def spy():
        seen.append(threading.get_ident())
        return real()

    env["mp"].setattr(pickers, "quick_places", spy)
    async with simulate() as user:
        await user.open("/settings")
        await user.should_see("GGUF export")
        user.find(kind=ui.button, content="Browse").click()
        for _ in range(100):
            if seen:
                break
            await asyncio.sleep(0.1)
        await asyncio.sleep(0.3)
    assert seen, "the picker never asked for the places"
    assert all(t != loop_thread for t in seen), "quick_places ran on the event loop"


# ---------------------------------------------------------------------------------------------------------------------
# P3: the task scores page reads each file once per tick, and not again while it is unchanged; detect_gpu without torch
# ---------------------------------------------------------------------------------------------------------------------

def _score_file(folder: Path, name: str, **over) -> Path:
    data = {"id": name, "created": 1000.0, "updated": 1000.0, "status": "done", "comparable": True,
            "base": {"status": "done"}, **over}
    path = folder / f"{name}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_p3_list_taskscores_follows_changes_and_reads_unchanged_files_once(tmp_path, monkeypatch):
    from rulzllm.webui import taskscores_page as tp

    folder = tmp_path / "taskscores"
    folder.mkdir()
    a = _score_file(folder, "a", updated=1.0)
    _score_file(folder, "b", updated=2.0)
    reads = []
    real = tp.read_json
    monkeypatch.setattr(tp, "read_json", lambda p: (reads.append(Path(p).name), real(p))[1])
    first = tp.list_taskscores(tmp_path)
    assert [d["id"] for d in first] == ["b", "a"] and len(reads) == 2
    second = tp.list_taskscores(tmp_path)
    assert second == first and len(reads) == 2  # unchanged: not parsed again
    second[0]["status"] = "changed by a caller"  # a caller's edit never reaches the next listing
    assert tp.list_taskscores(tmp_path)[0]["status"] == "done"
    _score_file(folder, "a", updated=3.0, status="running", active_batch_id="batch-1")  # rewritten: read again
    third = tp.list_taskscores(tmp_path)
    assert [d["id"] for d in third] == ["a", "b"] and third[0]["status"] == "running" and len(reads) == 3
    a.unlink()
    assert [d["id"] for d in tp.list_taskscores(tmp_path)] == ["b"]
    items = tp.list_taskscores(tmp_path)
    assert tp.active_batch_id(tmp_path, items) == tp.active_batch_id(tmp_path)


def test_p3_active_batch_id_with_given_items_matches_reading_the_files(tmp_path):
    from rulzllm.webui import taskscores_page as tp

    folder = tmp_path / "taskscores"
    folder.mkdir()
    _score_file(folder, "old", updated=1.0, status="done")
    _score_file(folder, "new", updated=2.0, status="running", active_batch_id="batch-7")
    assert tp.active_batch_id(tmp_path) == "batch-7"
    assert tp.active_batch_id(tmp_path, tp.list_taskscores(tmp_path)) == "batch-7"
    assert tp.active_batch_id(tmp_path, []) is None and tp.active_batch_id(None) is None


class _Done:
    def __init__(self, stdout):
        self.stdout = stdout


def test_p3_detect_gpu_asks_nvidia_smi_without_importing_torch(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setitem(sys.modules, "torch", None)  # `import torch` now raises ImportError
    monkeypatch.setattr(state.shutil, "which", lambda name: "nvidia-smi" if name == "nvidia-smi" else None)
    monkeypatch.setattr(state.subprocess, "run", lambda *a, **k: _Done("NVIDIA RTX A, 16384\nNVIDIA RTX B, 8192\n"))
    monkeypatch.setattr(state, "_torch_is_cuda_build", lambda: True)
    assert state.detect_gpu() == {"name": "NVIDIA RTX A", "gb": 16.0}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert state.detect_gpu() == {"name": "NVIDIA RTX B", "gb": 8.0}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert state.detect_gpu() is None


def test_p3_detect_gpu_with_a_cpu_build_of_torch_finds_none(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(state.shutil, "which", lambda name: "nvidia-smi")
    monkeypatch.setattr(state.subprocess, "run", lambda *a, **k: _Done("NVIDIA RTX A, 16384\n"))
    monkeypatch.setattr(state, "_torch_is_cuda_build", lambda: False)
    assert state.detect_gpu() is None


def test_p3_torch_build_is_read_from_torch_version_py_without_importing_it(monkeypatch, tmp_path):
    import importlib.metadata as md
    import importlib.util
    from types import SimpleNamespace

    def torch_at(cuda_line):
        folder = tmp_path / f"t{abs(hash(cuda_line))}"
        folder.mkdir()
        (folder / "version.py").write_text(f"from typing import Optional\n__version__ = '2.9.0'\n{cuda_line}\n",
                                           encoding="utf-8")
        return SimpleNamespace(submodule_search_locations=[str(folder)])

    real_find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: spec if name == "torch" else real_find(name, *a))
    spec = torch_at("cuda: Optional[str] = '13.0'")
    assert state._torch_is_cuda_build() is True
    spec = torch_at("cuda: Optional[str] = None")  # a plain PyPI wheel on Windows: CPU only, no "+cpu" in its version
    monkeypatch.setattr(md, "version", lambda name: "2.9.0")
    assert state._torch_is_cuda_build() is False
    spec = None  # no torch folder to read: the package version decides
    monkeypatch.setattr(md, "version", lambda name: "2.9.0+cpu")
    assert state._torch_is_cuda_build() is False
    monkeypatch.setattr(md, "version", lambda name: "2.9.0+cu130")
    assert state._torch_is_cuda_build() is None

    def missing(name):
        raise md.PackageNotFoundError(name)

    monkeypatch.setattr(md, "version", missing)
    assert state._torch_is_cuda_build() is None
