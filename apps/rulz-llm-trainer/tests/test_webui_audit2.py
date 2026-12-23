# Named test_webui_*: NiceGUI's user_simulation drops the rulzllm package from sys.modules on exit (see test_webui_audit.py).
"""WebUI bugs found in the second audit: one test (or more) for each. CPU only, no network."""
import asyncio
import http.server
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import rulz_tray
from rulzllm.webui import app as webapp
from rulzllm.webui import jobs

ui_sim = pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402

from rulzllm.webui import monitor_page, train_page  # noqa: E402
from test_webui_pages import anyio_backend, env, simulate, wait_until  # noqa: E402,F401  (fixtures)

FAKE = str(Path(__file__).with_name("webui_fake_trainer.py"))


def manager(folder, mode="wait"):
    return jobs.JobManager(folder=folder, cwd=folder, command=lambda cfg, job_dir, resume=False: [
        sys.executable, FAKE, str(job_dir), mode, "resume" if resume else "start"])


def wait_for(fn, seconds=20.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.05)
    return False


def make_run(root, name, state="training", step=10):
    run = Path(root) / name
    (run / "checkpoints" / f"step-{step}").mkdir(parents=True)
    (run / "checkpoints" / f"step-{step}" / "trainer_state.json").write_text("{}", encoding="utf-8")
    (run / "config.yaml").write_text("name: x\n", encoding="utf-8")
    (run / "status.json").write_text(json.dumps({"state": state, "step": step, "steps": 20, "updated": time.time()}),
                                     encoding="utf-8")
    return run


@pytest.fixture
def held_run(env):  # noqa: F811
    """A run folder whose lock another process holds, as a trainer started on the command line does."""
    run = make_run(env["out"], "cli-run")
    code = ("import sys, time\nfrom rulzllm.runlock import RunLock\nlock = RunLock(sys.argv[1])\n"
            "print(lock.acquire(), flush=True)\ntime.sleep(120)\n")
    proc = subprocess.Popen([sys.executable, "-c", code, str(run)], stdout=subprocess.PIPE, text=True,
                            cwd=Path(__file__).resolve().parents[1])
    try:
        assert proc.stdout.readline().strip() == "True"
        yield run, proc
    finally:
        proc.kill()
        proc.wait()
        proc.stdout.close()


def field(user, label):
    return [e for e in user.client.elements.values() if isinstance(e, ui.input) and e._props.get("label") == label][0]


def click(user, el):
    with user:
        for listener in list(el._event_listeners.values()):
            if listener.type == "click":
                el._handle_event({"listener_id": listener.id, "args": {}})


# 29 --------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("helper_fits", [False, None])
def test_29_a_too_small_helper_card_is_not_does_not_fit(helper_fits):
    plan = {"ok": True, "mode": "train_helper", "base_format": "int8", "per_format": {"int8": {"fits": False}},
            "per_card": [{"index": 0, "role": "primary", "fits": True},
                         {"index": 1, "role": "helper", "fits": helper_fits}], "warnings": ["the helper card is small"]}
    summary = train_page.plan_summary(plan)
    assert summary["fits"] is True and summary["advice"]
    assert [c["fits"] for c in summary["cards"]] == [True, helper_fits]  # the helper's own row keeps its verdict
    plan["per_card"][0]["fits"] = False
    assert train_page.plan_summary(plan)["fits"] is False


# 33, 34 ----------------------------------------------------------------------------------------------------------

def export_folder(tmp_path, steps, checked):
    folder = tmp_path / "run" / "export"
    folder.mkdir(parents=True)
    for i, step in enumerate(steps):
        p = folder / f"demo-step{step}-lora-f32.gguf"
        p.write_bytes(b"GGUF")
        os.utime(p, (1000 + i, 1000 + i))
    (folder / "logits_check.json").write_text(json.dumps({"passed": True, "adapter_gguf": checked}), encoding="utf-8")
    return folder


@pytest.mark.parametrize("prefix", ["C:\\old pc\\export\\", "/workspace/run/export/"])
def test_33_a_check_of_an_earlier_gguf_is_not_shown_for_the_newest(tmp_path, prefix):
    folder = export_folder(tmp_path, [150, 300], prefix + "demo-step150-lora-f32.gguf")
    assert jobs.export_entry(folder)["check"] is None
    (folder / "logits_check.json").write_text(json.dumps(
        {"passed": True, "adapter_gguf": prefix + "demo-step300-lora-f32.gguf"}), encoding="utf-8")
    assert jobs.export_entry(folder)["check"]["passed"] is True  # another folder or PC, the same file


@pytest.mark.parametrize("steps", [[150, 300], [300, 1000], [1000, 300], [90, 100]])
def test_34_the_newest_gguf_comes_first(tmp_path, steps):
    from rulzllm.webui.export_page import gguf_options

    folder = export_folder(tmp_path, steps, "")  # [1000, 300]: a copy gave the files other times, the step decides
    want = [f"demo-step{s}-lora-f32.gguf" for s in sorted(steps, reverse=True)]
    assert [Path(p).name for p in jobs.export_entry(folder)["gguf"]] == want
    assert Path(next(iter(gguf_options(folder.parent)))).name == want[0]


# 47 --------------------------------------------------------------------------------------------------------------

class Answer(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        body = b'{"busy": true, "what": "x", "urls": []}'
        self.send_response(self.server.code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def serve():
    servers = []

    def make(code):
        srv = http.server.HTTPServer(("127.0.0.1", 0), Answer)
        srv.code = code
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return srv.server_port
    yield make
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def test_47_the_tray_asks_this_pc_without_the_proxy(serve, monkeypatch):
    for name in ("no_proxy", "NO_PROXY", "HTTP_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{serve(502)}")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free = s.getsockname()[1]
    assert not rulz_tray.http_answers(rulz_tray.local_url(free, rulz_tray.STATUS_PATH), 5)
    assert not rulz_tray.is_our_app(free, 5)
    ours = serve(200)
    assert rulz_tray.is_our_app(ours, 5) and rulz_tray.fetch_status(ours, 5)["busy"]


# 48 --------------------------------------------------------------------------------------------------------------

def test_48_resume_is_refused_while_a_trainer_from_elsewhere_holds_the_run(env, held_run):  # noqa: F811
    run, proc = held_run
    (run / "STOP").write_bytes(b"")  # just put there by the user, for the trainer that runs
    m = manager(env["app"], "quick")
    with pytest.raises(jobs.JobError, match="still training"):
        m.resume(run)
    assert (run / "STOP").exists() and m.record() is None
    assert not monitor_page.can_resume("stopped", False, run)
    proc.kill()
    proc.wait()
    assert wait_for(lambda: monitor_page.can_resume("interrupted", False, run))
    m.resume(run)
    assert not (run / "STOP").exists()
    assert wait_for(lambda: (m.last_exit() or {}).get("exit_code") == 0)


def test_48_a_folder_with_only_a_free_lock_file_is_not_taken(tmp_path):
    from rulzllm.runlock import RUN_LOCK_FILE, RunLock

    (tmp_path / "r").mkdir()
    (tmp_path / "r" / RUN_LOCK_FILE).write_bytes(b"")
    assert not jobs.job_taken(tmp_path, "r")
    with RunLock(tmp_path / "r"):
        assert jobs.job_taken(tmp_path, "r")


def test_48_the_real_trainer_from_the_command_line_blocks_resume_until_it_ends(tmp_path, tiny_model_dir, re_jsonl):
    from rulzllm.runlock import is_held
    from rulzllm.webui import runconfig
    from test_webui_real import APP, tiny_form

    run = tmp_path / "out" / "real"
    run.mkdir(parents=True)
    res = runconfig.build(tiny_form(tmp_path / "out", tiny_model_dir, re_jsonl), run)
    (run / "config.yaml").write_text(runconfig.to_yaml(res.raw), encoding="utf-8")
    with open(tmp_path / "cli.log", "wb") as out:
        proc = subprocess.Popen(jobs.train_command(run / "config.yaml", run), cwd=APP, stdout=out, stderr=out)
    try:
        assert wait_for(lambda: jobs.list_checkpoints(run) or proc.poll() is not None, 90)
        assert proc.poll() is None, jobs.tail_lines(tmp_path / "cli.log")
        assert is_held(run) and not monitor_page.can_resume("interrupted", False, run)
        with pytest.raises(jobs.JobError, match="still training"):
            jobs.JobManager(folder=tmp_path, cwd=APP).resume(run)
        jobs.request_stop(run)  # what the Monitor's Stop writes
        proc.wait(timeout=60)
        assert jobs.read_status(run)["state"] == "stopped" and monitor_page.can_resume("stopped", False, run)
    finally:
        proc.kill()
        proc.wait()


@pytest.mark.anyio
async def test_48_the_monitor_shows_a_held_run_as_running_and_stops_it(env, held_run):  # noqa: F811
    run, _proc = held_run
    env["state"].monitor_job = str(run)
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("cli-run")
        await user.should_not_see("Interrupted")  # neither the badge nor the list of runs
        await user.should_not_see(kind=ui.button, content="Resume")
        user.find(kind=ui.button, content="Stop").click()
        assert await wait_until(lambda: (run / "STOP").exists())


# 49 --------------------------------------------------------------------------------------------------------------

@pytest.mark.skipif(sys.platform == "win32", reason="process groups of a terminal; Windows has its own flag")
def test_49_the_trainer_is_not_in_the_webuis_process_group(tmp_path):
    m = manager(tmp_path)
    rec = m.start(tmp_path / "r", "x: 1")
    try:
        assert os.getpgid(rec["pid"]) != os.getpgid(0) and os.getsid(rec["pid"]) != os.getsid(0)
    finally:
        assert m.force_stop()  # still found and ended
    assert wait_for(lambda: not m.is_running())


# 50 --------------------------------------------------------------------------------------------------------------

def test_50_a_number_that_belongs_to_the_name_stays(tmp_path):
    def take(*names):
        for n in names:
            (tmp_path / n).mkdir()
            (tmp_path / n / "config.yaml").write_text("x: 1", encoding="utf-8")
    long = "a" * 61 + "-bc"
    take("run-20261222", "lora-r-16", long)
    assert jobs.suggest_free_name(tmp_path, "run-20261222") == "run-20261222-2"
    assert jobs.suggest_free_name(tmp_path, "lora-r-16") == "lora-r-16-2"
    free = jobs.suggest_free_name(tmp_path, long)
    assert free == "a" * 61 + "-2" and jobs.job_name_error(free) is None
    take("run", "run-20261222-2")  # a run called just "run" does not make the date a counter
    assert jobs.suggest_free_name(tmp_path, "run-20261222") == "run-20261222-3"
    assert jobs.suggest_free_name(tmp_path, "run-20261222-2") == "run-20261222-3"


# 51 --------------------------------------------------------------------------------------------------------------

@pytest.mark.anyio
async def test_51_the_name_field_shows_the_suggested_name(env):  # noqa: F811
    st = env["state"]
    st.form.update(name="old-run", model_path="Qwen/Qwen3-8B", sources=[{"path": "C:/d/t.jsonl", "kind": "re"}])
    async with simulate() as user:
        await user.open("/train")
        user.find(kind=ui.button, content="Start training").click()
        await user.should_see(f"Run folder: {env['out'] / 'old-run-2'}")
        el = field(user, "Run name")
        assert el.value == st.form["name"] == "old-run-2"
        assert "already holds a run" in el._props["error-message"]  # the refusal stays in view


# 52 --------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("which", ["starting record", "pid record", "config"])
def test_52_a_start_that_fails_leaves_the_name_free(tmp_path, monkeypatch, which):
    m = manager(tmp_path, "quick")
    run = tmp_path / "out" / "r1"
    (tmp_path / jobs.JOB_FILE).write_text(json.dumps({"job_dir": "earlier", "pid": 1, "exit_code": 0}), encoding="utf-8")
    write_record, write_bytes = jobs._write_record, Path.write_bytes
    with monkeypatch.context() as mp:
        if which == "config":
            def broken(self, data):
                if self.name == "config.yaml":
                    write_bytes(self, data[:2])
                    raise OSError(28, "No space left on device")
                return write_bytes(self, data)
            mp.setattr(Path, "write_bytes", broken)
        else:
            def refused(path, rec):
                if bool(rec.get("pid")) == (which == "pid record") and "exit_code" not in rec:
                    raise PermissionError(13, "held by a scanner")
                write_record(path, rec)
            mp.setattr(jobs, "_write_record", refused)
            mp.setattr(m, "command", lambda *a, **k: [sys.executable, "-c", "import time; time.sleep(60)"])
        with pytest.raises(jobs.JobError, match="nothing was started|it was stopped"):
            m.start(run, "x: 1\n")
    assert not run.exists()
    assert m.record()["job_dir"] == "earlier"
    m.start(run, "x: 1\n")
    assert wait_for(lambda: (m.last_exit() or {}).get("exit_code") == 0)


def test_52_a_failed_resume_removes_nothing_of_the_run(tmp_path, monkeypatch):
    run = make_run(tmp_path, "r1", state="stopped")
    (run / "console.log").write_text("old\n", encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(jobs, "_write_record", lambda p, r: (_ for _ in ()).throw(OSError("read-only")))
        with pytest.raises(jobs.JobError, match="nothing was started"):
            manager(tmp_path).resume(run)
    assert (run / "config.yaml").is_file() and (run / "console.log").read_text(encoding="utf-8") == "old\n"


# 53 --------------------------------------------------------------------------------------------------------------

def test_53_a_run_folder_with_a_space_resumes(tmp_path):
    m = manager(tmp_path, "quick")
    run = make_run(tmp_path, "my run", state="stopped")
    m.resume(run)
    assert wait_for(lambda: (m.last_exit() or {}).get("exit_code") == 0)
    with pytest.raises(jobs.JobError, match="A run name uses"):
        m.start(tmp_path / "new run", "x: 1")


# 54 --------------------------------------------------------------------------------------------------------------

@pytest.mark.anyio
async def test_54_the_llama_check_uses_the_field_as_it_is(env, monkeypatch):  # noqa: F811
    env["state"].settings.llama_cpp_dir = str(env["tmp"] / "oldllama")
    seen = []
    async with simulate() as user:
        from rulzllm.webui import settings_page  # the module this simulated app uses (each may import its own)

        monkeypatch.setattr(settings_page, "llama_report", lambda c: seen.append(c) or "report")
        await user.open("/settings")
        assert await wait_until(lambda: seen) and seen == [str(env["tmp"] / "oldllama")]
        for typed, want in (("", None), ("~/llama.cpp", str(Path("~/llama.cpp").expanduser()))):
            seen.clear()
            field(user, "llama.cpp folder").set_value(typed)
            user.find(kind=ui.button, content="Check this folder").click()
            assert await wait_until(lambda: seen) and seen == [want]


# 55 --------------------------------------------------------------------------------------------------------------

def test_55_inline_probes_never_share_an_id(tmp_path, tiny_tokenizer):
    from rulzllm.evals import probes

    rows = train_page.parse_inline_probes('{"id": "p2", "prompt": "A"}\nB\n{"prompt": "C"}\nD\n{"id": "p5", "prompt": "E"}')
    assert [r["prompt"] for r in rows] == list("ABCDE")
    assert [r["id"] for r in rows] == ["p2", "p3", "p4", "p6", "p5"]
    path = train_page.write_probes_file(tmp_path / "p.jsonl", rows)
    assert probes.load_probes(path, tiny_tokenizer, max_tokens=512, default_new=8)[1]['read'] == 5
    assert not probes.load_probes(path, tiny_tokenizer, max_tokens=512, default_new=8)[1]['refused']
    assert [r["id"] for r in train_page.parse_inline_probes("A\nB\n\nC")] == ["p1", "p2", "p3"]
    with pytest.raises(ValueError, match="Line 2 uses the id '2'"):
        train_page.parse_inline_probes('{"id": 2, "prompt": "A"}\n{"id": "2", "prompt": "B"}')


# 56 --------------------------------------------------------------------------------------------------------------

@pytest.mark.anyio
async def test_56_the_folder_picker_never_starts_at_a_bare_dot(env, monkeypatch):  # noqa: F811
    work = env["tmp"] / "work"
    (work / "data").mkdir(parents=True)
    monkeypatch.chdir(work)
    async with simulate() as user:
        from rulzllm.webui import pickers

        monkeypatch.setattr(pickers, "_last_dir", env["out"])
        await user.open("/data")

        async def pick(start, up=False):
            shown = []
            real = pickers.list_folder
            monkeypatch.setattr(pickers, "list_folder", lambda p, exts=None: (real(p, exts), shown.append(Path(p)))[0])

            async def ask():
                with user:
                    return await pickers.pick_folder("Choose", start)
            task = asyncio.create_task(ask())
            assert await wait_until(lambda: shown)
            buttons = [e for e in user.client.elements.values() if isinstance(e, ui.button)]
            if up:
                click(user, [b for b in buttons if b._props.get("icon") == "arrow_upward"][-1])
                assert await wait_until(lambda: len(shown) == 2)
            await asyncio.sleep(0.2)
            click(user, [b for b in buttons if b._props.get("icon") == "check"][-1])
            monkeypatch.setattr(pickers, "list_folder", real)
            return Path(await asyncio.wait_for(task, 10))

        assert await pick("gpt2") == env["out"]  # a repo id: the last folder
        assert await pick("data") == work / "data"  # a relative path that exists
        assert await pick("data", up=True) == work


# 57 --------------------------------------------------------------------------------------------------------------

class FakeSocket:
    """A socket on a PC with IPv6: records what is bound."""
    bound: list = []

    def __init__(self, family, _type):
        self.family = family

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def setsockopt(self, *a):
        pass

    def bind(self, address):
        self.bound.append((self.family, address[:2]))


def test_57_an_ipv6_host_is_tried_on_an_ipv6_socket(monkeypatch):
    monkeypatch.setattr(FakeSocket, "bound", [])
    with monkeypatch.context() as mp:
        mp.setattr(socket, "socket", FakeSocket)
        assert webapp._port_error("::1", 7890) is None
        assert webapp._port_error("127.0.0.1", 7890) is None
        both = [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 7890, 0, 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 7890))]
        mp.setattr(socket, "getaddrinfo", lambda *a, **k: both)
        assert webapp._port_error("localhost", 7890) is None
    assert FakeSocket.bound == [(socket.AF_INET6, ("::1", 7890)), (socket.AF_INET, ("127.0.0.1", 7890)),
                                (socket.AF_INET, ("127.0.0.1", 7890))]  # localhost stays IPv4


def test_57_busy_and_unknown_host_are_told_apart(monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert "is busy" in webapp._port_error("127.0.0.1", port)
    assert webapp._port_error("127.0.0.1", port) is None

    def unknown(*a, **k):
        raise socket.gaierror(-2, "Name or service not known")
    monkeypatch.setattr(socket, "getaddrinfo", unknown)
    assert "not an address of this computer" in webapp._port_error("nosuchhost", port)


# ------------------------------------------------------------------------------------------------ found by the review
def test_a_checkpoint_kept_under_its_temporary_name_can_be_resumed(tmp_path):
    kept = tmp_path / "run" / "checkpoints" / ".tmp-step-25-77-abcdef12"
    kept.mkdir(parents=True)
    assert not monitor_page.can_resume("failed", False, tmp_path / "run")  # cut short: not complete
    (kept / "trainer_state.json").write_text("{}", encoding="utf-8")
    assert monitor_page.can_resume("failed", False, tmp_path / "run")
    assert jobs.list_checkpoints(tmp_path / "run") == []


@pytest.mark.parametrize("gap, words", [(1e-5, "too little to prove"), (1.0, "does not match")])
def test_the_monitor_banner_says_what_the_logits_check_measured(gap, words):
    check = {"passed": False, "gap": gap, "gap_limit": 2.4e-4, "G": 1e-5, "effect": 5e-3, "effect_min": 1.2e-2}
    line, = monitor_page.error_messages({"state": "done", "logits_check": check}, None)
    assert words in line and "still valid" in line
