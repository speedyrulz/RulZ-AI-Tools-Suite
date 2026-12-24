"""WebUI bugs found in the third audit: one test (or more) for each. CPU only, no network.

Pages run in NiceGUI's user simulation, which drops the rulzllm package from sys.modules when it ends; `simulate` puts it
back, so this file may run before the trainer's tests."""
import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402

import test_webui_pages as pages  # noqa: E402
from rulzllm.webui import app as webapp  # noqa: E402
from rulzllm.webui import compare_page, export_page, jobs, pickers, settings, theme, train_page  # noqa: E402
from test_webui_pages import anyio_backend, env, wait_until  # noqa: E402,F401  (fixtures)

APP = Path(__file__).resolve().parents[1]


@asynccontextmanager
async def simulate():
    before = {k: v for k, v in sys.modules.items() if k.split(".")[0] == "rulzllm"}
    try:
        async with pages.simulate() as user:
            yield user
    finally:
        sys.modules.update(before)


def field(user, label):
    return [e for e in user.client.elements.values() if isinstance(e, ui.input) and e._props.get("label") == label][0]


def make_run(root, name, **status):
    run = Path(root) / name
    run.mkdir(parents=True)
    (run / "status.json").write_text(json.dumps({"state": "done", "step": 1, "steps": 1, **status}), encoding="utf-8")
    return run


def lock_settings(monkeypatch, times):
    """The first `times` reads of the settings file fail, as when a scanner holds it on Windows."""
    real, left = Path.read_text, [times]

    def read_text(self, *a, **k):
        if self.name == settings.SETTINGS_FILE and left[0] > 0:
            left[0] -= 1
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "read_text", read_text)


def refuse_writes(monkeypatch):
    def refuse(tmp, path):
        raise PermissionError(13, "denied")
    monkeypatch.setattr(settings, "_replace_retrying", refuse)


def save_folders(env):  # noqa: F811
    """Three chosen folders, saved and live."""
    want = {k: str(env["tmp"] / k) for k in ("output_dir", "llama_cpp_dir", "models_dir")}
    settings.save(settings.Settings(**want))
    return want


def on_disk(env):  # noqa: F811
    return json.loads((env["app"] / settings.SETTINGS_FILE).read_text(encoding="utf-8"))


# 1 ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("times", [2, 10 ** 6])
def test_1_a_locked_settings_file_never_loses_the_folders(env, monkeypatch, times):  # noqa: F811
    want = save_folders(env)
    with monkeypatch.context() as mp:
        lock_settings(mp, times)
        try:
            theme.save_look(True)
        except OSError:
            assert times > 2  # locked for good: refused, nothing is written
    saved = on_disk(env)
    assert {k: saved[k] for k in want} == want == {k: getattr(env["state"].settings, k) for k in want}
    assert saved["theme"] == ("light" if times == 2 else "dark")


# 2, 11 -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["2026-12-01T10:00:00", True, float("nan"), 10 ** 400, [1], None],
                         ids=["text", "bool", "nan", "huge", "list", "none"])
def test_2_a_foreign_updated_value_is_replaced_by_the_files_time(tmp_path, bad):
    os.utime(make_run(tmp_path, "foreign", updated=bad) / "status.json", (2000, 2000))
    make_run(tmp_path, "older", updated=1000.0)
    make_run(tmp_path, "newer", updated=3000.0)
    assert [r["name"] for r in jobs.list_runs(tmp_path)] == ["newer", "foreign", "older"]


@pytest.mark.anyio
async def test_2_3_11_damaged_files_do_not_take_the_pages_down(env):  # noqa: F811
    run = make_run(env["out"], "foreign", updated="2026-12-01T10:00:00", exports=["export"])
    (run / "taskscores").mkdir()
    for name, updated in (("a", "2026-12-01"), ("b", 5.0)):
        (run / "taskscores" / f"{name}.json").write_text(json.dumps(
            {"id": name, "state": "done", "updated": updated, "steps": [1]}), encoding="utf-8")
    (run / "probes").mkdir()
    (run / "probes" / "step-1.jsonl").write_bytes(b'{"id": "a", "prompt": "q", "text": "caf\xe9"}\n')
    (env["app"] / ".webui_job.json").write_text(json.dumps({"job_dir": 5, "pid": 1}), encoding="utf-8")
    env["state"].monitor_job = str(run)
    async with simulate() as user:
        for path in ("/", "/monitor", "/compare", "/export", "/settings"):
            answer = await user.http_client.get(path, follow_redirects=False)
            assert answer.status_code < 400, path
    assert env["state"].jobs.record() is None


# 3 ---------------------------------------------------------------------------------------------------------------

def test_3_a_probes_file_that_is_not_utf8_keeps_its_answers(tmp_path):
    (tmp_path / "probes").mkdir()
    (tmp_path / "probes" / "step-3.jsonl").write_bytes(
        b'{"id": "a", "prompt": "q", "text": "caf\xe9"}\n{"id": "b", "prompt": "q", "text": "fine"}\n')
    got = compare_page.read_probes(tmp_path, 3)
    assert got["a"]["text"] == "caf\ufffd" and got["b"]["text"] == "fine"


# 4 ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("port", ["78900", "0", "-5"])
def test_4_a_port_out_of_range_is_refused(monkeypatch, capsys, port):
    monkeypatch.setattr(webapp, "_port_error", lambda *a: pytest.fail("the port was accepted"))
    with pytest.raises(SystemExit) as e:
        webapp.main([f"--port={port}"])
    assert e.value.code == 2 and "1 to 65535" in capsys.readouterr().err


# 5, 6 ------------------------------------------------------------------------------------------------------------

def test_5_the_copy_folder_expands_the_home_folder(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.gguf").write_bytes(b"GGUF")
    assert export_page.copy_unique("a.gguf", "~/models") == home / "models" / "a.gguf"
    assert export_page.copy_unique("a.gguf", "rel") == tmp_path / "rel" / "a.gguf"  # shown as where it really is
    assert (home / "models" / "a.gguf").is_file() and not (tmp_path / "~").exists()


@pytest.mark.anyio
@pytest.mark.parametrize("ends", ["copied", "failed", "page closed"])
async def test_6_a_second_click_does_not_copy_twice(env, monkeypatch, ends):  # noqa: F811
    (env["old"] / "export").mkdir()
    (env["old"] / "export" / "r-step10-lora-f32.gguf").write_bytes(b"GGUF")
    go_on, calls = threading.Event(), []

    def slow_copy(src, dst):
        calls.append(src)
        go_on.wait(20)
        if ends == "failed":
            raise OSError("disk full")
        return Path(dst) / "r.gguf"
    try:
        async with simulate() as user:
            monkeypatch.setattr(export_page, "copy_unique", slow_copy)
            await user.open("/export")
            [target] = [e for e in user.find(kind=ui.input).elements if "Folder" in str(e.props.get("label", ""))]
            target.set_value(str(env["tmp"] / "models"))
            copy = user.find(kind=ui.button, content="Copy GGUF to folder")
            [btn] = copy.elements
            copy.click()
            assert await wait_until(lambda: calls)
            await user.should_see("Copying")
            copy.click()
            if ends == "page closed":
                user.client.delete()
            go_on.set()
            assert await wait_until(lambda: btn.enabled) and len(calls) == 1
            if ends != "page closed":
                await user.should_see("Copied to" if ends == "copied" else "disk full")
                await user.should_not_see("Copying")
    finally:
        go_on.set()


# 7 ---------------------------------------------------------------------------------------------------------------

@pytest.mark.anyio
async def test_7_an_output_folder_that_cannot_be_entered_is_explained(env, monkeypatch):  # noqa: F811
    def denied(root, name):
        raise PermissionError(13, "Permission denied", str(Path(root) / name))
    started = []
    monkeypatch.setattr(jobs, "job_taken", denied)  # what suggest_free_name calls
    monkeypatch.setattr(train_page, "job_taken", denied)
    monkeypatch.setattr(env["state"].jobs, "start", lambda *a, **k: started.append(a))
    env["state"].form.update(name="", model_path="Qwen/Qwen3-8B", sources=[{"path": "t.jsonl", "kind": "re"}])
    async with simulate() as user:
        await user.open("/train")
        await user.should_see("cannot be read")
        assert field(user, "Run name").value.startswith("run-")
        user.find(kind=ui.button, content="Start training").click()
        assert await wait_until(lambda: any("cannot be read" in m for m in user.notify.messages))
    assert not started


# 8 ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("why", ["lock file", "folder"])
def test_8_an_unusable_lock_file_is_not_called_another_webui(tmp_path, why):
    folder = tmp_path / "app"
    if why == "folder":
        folder.write_text("a file is in the way", encoding="utf-8")
    m = jobs.JobManager(folder=folder, cwd=tmp_path, command=lambda *a, **k: pytest.fail("started"))
    lock = m.record_path.with_name(m.lock_name or f"{m.record_name}.lock")
    if why == "lock file":
        lock.mkdir(parents=True)  # cannot be opened as a file, as one that belongs to another user
    with pytest.raises(jobs.JobError) as e:
        m.start(tmp_path / "out" / "r", "name: r\n")
    assert "Another WebUI" not in str(e.value) and str(lock) in str(e.value)


# 9 ---------------------------------------------------------------------------------------------------------------

@pytest.mark.anyio
async def test_9_the_picker_lists_a_huge_folder_in_part(env, monkeypatch):  # noqa: F811
    info = pickers.list_folder(env["tmp"], (".txt",))
    info.update(folders=[f"d{i}" for i in range(1500)], files=[f"f{i}.txt" for i in range(2500)])
    async with simulate() as user:
        monkeypatch.setattr(pickers, "list_folder", lambda path, exts=None: info)
        await user.open("/data")

        async def ask():
            with user:
                return await pickers.pick_file("Choose", str(env["tmp"]))
        task = asyncio.create_task(ask())
        await user.should_see("2500 matching file(s)", retries=100)
        rows = [e for e in user.client.elements.values() if isinstance(e, ui.item)]
        assert len(rows) == 1000
        await user.should_see("1,000 more folders")
        await user.should_see("2,000 more files")
        rows[-1]._handle_event({"listener_id": next(iter(rows[-1]._event_listeners)), "args": {}})
        assert await asyncio.wait_for(task, 10) == str(env["tmp"] / "f499.txt")


# 10 --------------------------------------------------------------------------------------------------------------

def test_10_inline_probes_are_split_at_line_ends_only():
    row = json.dumps({"id": "x", "prompt": "a\u2028b"}, ensure_ascii=False)
    got = train_page.parse_inline_probes(f"one\u2028two\u0085three\r\n{row}\rlast")
    assert [r["prompt"] for r in got] == ["one\u2028two\u0085three", "a\u2028b", "last"]


@pytest.mark.anyio
async def test_10_half_an_emoji_is_refused_with_a_message(env):  # noqa: F811
    async with simulate() as user:
        await user.open("/train")
        [editor] = user.find(marker="inline-probes-editor").elements
        editor.set_value('{"id": "x", "prompt": "hi \\ud83d"}')
        user.find(marker="save-probes-btn").click()
        assert await wait_until(lambda: any("broken character" in m for m in user.notify.messages))
    assert not env["state"].form.get("eval_probes") and not (env["out"] / "_probes").exists()


# 12 --------------------------------------------------------------------------------------------------------------

@pytest.mark.skipif(sys.platform != "win32", reason="a batch file")
@pytest.mark.parametrize("port", ["abc", "-console", "78x"])
def test_12_run_webui_bat_refuses_a_port_that_is_not_a_number(tmp_path, port):
    shutil.copy(APP / "run_webui.bat", tmp_path)
    (tmp_path / "venv" / "Scripts").mkdir(parents=True)
    (tmp_path / "venv" / "Scripts" / "python.exe").write_bytes(b"")  # not a program: nothing can start
    r = subprocess.run(["cmd", "/c", "run_webui.bat", port], cwd=tmp_path, stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, errors="replace", timeout=30)
    assert r.returncode == 1 and "port must be a number" in r.stdout


# found by the review of the findings -------------------------------------------------------------------------------

@pytest.mark.anyio
async def test_a_folder_with_a_missing_slash_after_the_tilde_breaks_nothing(env):  # noqa: F811
    cfg = env["state"].settings
    cfg.output_dir = cfg.llama_cpp_dir = cfg.models_dir = "~no-such-user"
    # (Windows makes a folder next to the own home of it)
    assert cfg.effective_llama_cpp_dir() == str(cfg.effective_output_dir()) == os.path.expanduser("~no-such-user")
    cfg.output_dir = ""
    async with simulate() as user:
        await user.open("/export")
        await user.should_see("Copy GGUF to folder")


@pytest.mark.anyio
async def test_the_picker_opens_from_a_folder_with_a_missing_slash_after_the_tilde(env):  # noqa: F811
    async with simulate() as user:
        await user.open("/data")

        async def ask():
            with user:
                return await pickers.pick_folder("Choose this one", "~no-such-user")
        task = asyncio.create_task(ask())
        assert await wait_until(lambda: task.done() or any(
            isinstance(e, ui.label) and e.text == "Choose this one" for e in user.client.elements.values()))
        assert not task.done() or task.exception() is None
        task.cancel()


@pytest.mark.anyio
async def test_settings_that_could_not_be_saved_are_not_used(env, monkeypatch):  # noqa: F811
    want = save_folders(env)
    async with simulate() as user:
        await user.open("/settings")
        refuse_writes(monkeypatch)
        field(user, "Output folder").set_value(str(env["tmp"] / "typed"))
        user.find(kind=ui.button, content="Save").click()
        assert await wait_until(lambda: any("Could not save" in m for m in user.notify.messages))
        assert env["state"].output_root() == Path(want["output_dir"])


@pytest.mark.anyio
async def test_a_look_that_could_not_be_saved_still_changes_and_says_so(env, monkeypatch):  # noqa: F811
    async with simulate() as user:
        await user.open("/data")
        refuse_writes(monkeypatch)
        [btn] = [e for e in user.client.elements.values()
                 if isinstance(e, ui.button) and e._props.get("icon") == "light_mode"]
        with user:
            btn._handle_event({"listener_id": next(iter(btn._event_listeners)), "args": {}})
        assert await wait_until(lambda: any("could not be saved" in m for m in user.notify.messages))
        assert btn._props["icon"] == "dark_mode"
