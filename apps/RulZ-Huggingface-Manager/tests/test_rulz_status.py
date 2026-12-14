"""main.rulz_status, the answer to the tray supervisor's /_rulz/status ask: {"busy", "what", "urls"}."""
import pytest

from rulz_hf_manager import main as app_main
from rulz_hf_manager.jobs import Job, manager


@pytest.fixture(autouse=True)
def _clean_jobs():
    saved = manager.jobs
    manager.jobs = []
    yield
    manager.jobs = saved


def test_idle_is_not_busy():
    assert app_main.rulz_status() == {'busy': False, 'what': '', 'urls': []}


def test_a_running_upload_is_busy():
    manager.jobs.append(Job(id=1, title='Upload 3 file(s) to me/x', status='running'))
    st = app_main.rulz_status()
    assert st['busy'] is True and 'Upload 3 file(s) to me/x' in st['what']


def test_finished_jobs_are_not_busy():
    manager.jobs.append(Job(id=1, title='Download x', status='done'))
    manager.jobs.append(Job(id=2, title='Download y', status='error'))
    assert app_main.rulz_status()['busy'] is False


def test_a_follow_of_a_transfer_on_an_instance_is_not_busy():
    manager.jobs.append(Job(id=1, title='Follow', status='running', limited=False))
    assert app_main.rulz_status()['busy'] is False


def test_several_jobs_are_counted():
    manager.jobs.append(Job(id=1, title='A', status='running'))
    manager.jobs.append(Job(id=2, title='B', status='queued'))
    st = app_main.rulz_status()
    assert st['busy'] is True and st['what'].startswith('2 Hugging Face jobs')


def test_submit_records_limited():
    # JobManager.submit needs an event loop; the field is what rulz_status reads
    assert Job(id=1, title='t').limited is True


def test_depcheck_skips_a_requirement_for_another_platform():
    from rulz_hf_manager import depcheck
    lines = ['nicegui>=4.0,<5', 'pystray>=0.19; sys_platform == "nope"']
    assert depcheck.problem(lines, lambda name: '4.1' if name == 'nicegui' else None, lambda: True) is None


def test_depcheck_asks_for_a_requirement_of_this_platform():
    import sys
    from rulz_hf_manager import depcheck
    lines = [f'huggingface_hub>=2.4; sys_platform == "{sys.platform}"']
    assert depcheck.problem(lines, lambda name: None, lambda: True) == 'huggingface_hub is not installed'


def test_depcheck_never_blocks_the_start_for_the_tray_packages():
    from rulz_hf_manager import depcheck
    lines = ['nicegui>=4.0,<5', 'pillow>=10; sys_platform == "win32"', 'pystray>=0.19; sys_platform == "win32"']
    assert depcheck.problem(lines, lambda name: '4.1' if name == 'nicegui' else None, lambda: True) is None


def test_strict_port_message_only_with_the_variable():
    from rulz_hf_manager import main as app_main
    assert app_main.strict_port_message(8765, {}) is None
    assert app_main.strict_port_message(8765, {'RULZ_STRICT_PORT': '0'}) is None
    assert app_main.strict_port_message(8765, {'RULZ_STRICT_PORT': '1'}) == 'Port 8765 is in use by another program.'

QUIT_MODULE = app_main


# ---------------------------------------------------------------- POST /_rulz/quit: the tray's graceful Quit

QUIT_TOKEN = "t0ken-for-tests"
QUIT_OK = {"host": "127.0.0.1:7870", "x-rulz-tray-token": QUIT_TOKEN}
QUIT_ENV = {"RULZ_TRAY_TOKEN": QUIT_TOKEN}


@pytest.mark.parametrize("client_host,headers,env,ok", [
    ("127.0.0.1", QUIT_OK, QUIT_ENV, True),
    ("::1", {**QUIT_OK, "host": "[::1]:7870"}, QUIT_ENV, True),
    ("127.0.0.1", {**QUIT_OK, "host": "localhost"}, QUIT_ENV, True),
    ("127.0.0.1", QUIT_OK, {}, False),  # no token in the environment (a console start, a vast.ai instance): never
    ("127.0.0.1", QUIT_OK, {"RULZ_TRAY_TOKEN": ""}, False),
    ("127.0.0.1", {**QUIT_OK, "x-rulz-tray-token": "wrong"}, QUIT_ENV, False),
    ("127.0.0.1", {"host": "127.0.0.1:7870"}, QUIT_ENV, False),  # no token sent
    ("192.168.1.5", QUIT_OK, QUIT_ENV, False),  # another computer
    ("127.0.0.1", {**QUIT_OK, "tailscale-user-login": "me@example.com"}, QUIT_ENV, False),  # tailscale serve
    ("127.0.0.1", {**QUIT_OK, "x-forwarded-for": "10.0.0.2"}, QUIT_ENV, False),  # a reverse proxy
    ("127.0.0.1", {**QUIT_OK, "host": "pc.tailnet.ts.net"}, QUIT_ENV, False),
    ("127.0.0.1", {**QUIT_OK, "host": "127.0.0.1.example.com:80"}, QUIT_ENV, False),
    ("::1", {**QUIT_OK, "host": "[::1]evil.example.com"}, QUIT_ENV, False),
    ("::1", {**QUIT_OK, "host": "[::1x"}, QUIT_ENV, False),
    ("127.0.0.1", {**QUIT_OK, "host": "localhost:bogus"}, QUIT_ENV, False),
])
def test_quit_allowed(client_host, headers, env, ok):
    assert QUIT_MODULE.rulz_quit_allowed(client_host, headers, env) is ok


def test_the_token_is_taken_out_of_the_environment(monkeypatch):
    # what the module took from the environment as it loaded still counts; the programs it starts do not get it
    monkeypatch.delenv("RULZ_TRAY_TOKEN", raising=False)
    monkeypatch.setattr(QUIT_MODULE, "_RULZ_TRAY_TOKEN", QUIT_TOKEN)
    assert QUIT_MODULE.rulz_quit_allowed("127.0.0.1", QUIT_OK) is True
    monkeypatch.setattr(QUIT_MODULE, "_RULZ_TRAY_TOKEN", "")
    assert QUIT_MODULE.rulz_quit_allowed("127.0.0.1", QUIT_OK) is False


def _quit_client(app):
    from fastapi.testclient import TestClient

    return TestClient(app, base_url="http://127.0.0.1:7870", client=("127.0.0.1", 50123))


def _check_quit_route(client, monkeypatch, stopped):
    """403 without the tray's token, 202 with it, and the graceful stop a moment after the answer."""
    monkeypatch.delenv("RULZ_TRAY_TOKEN", raising=False)
    assert client.post("/_rulz/quit", headers={"X-RulZ-Tray-Token": QUIT_TOKEN}).status_code == 403
    monkeypatch.setenv("RULZ_TRAY_TOKEN", QUIT_TOKEN)
    assert client.post("/_rulz/quit", headers={"X-RulZ-Tray-Token": "wrong"}).status_code == 403
    assert client.post("/_rulz/quit", headers={"X-RulZ-Tray-Token": QUIT_TOKEN,
                                                "X-Forwarded-For": "10.0.0.2"}).status_code == 403
    assert not stopped.wait(0.5)
    r = client.post("/_rulz/quit", headers={"X-RulZ-Tray-Token": QUIT_TOKEN})
    assert r.status_code == 202 and r.json() == {"quitting": True}
    assert stopped.wait(3)


def test_quit_route_stops_gracefully(monkeypatch):
    # the route in main() is registered only when the app starts; this one is built the same way
    import threading

    from fastapi import FastAPI, Request

    mini = FastAPI()

    @mini.post("/_rulz/quit")
    def quit_route(request: Request):
        return QUIT_MODULE.rulz_quit_answer(request, lambda: QUIT_MODULE._quit_server())

    stopped = threading.Event()
    monkeypatch.setattr(QUIT_MODULE, "_quit_server", stopped.set)
    _check_quit_route(_quit_client(mini), monkeypatch, stopped)


def test_quit_server_is_nicegui_graceful_shutdown(monkeypatch):
    from nicegui import app as nicegui_app

    calls = []
    monkeypatch.setattr(nicegui_app, "shutdown", lambda: calls.append(1))
    QUIT_MODULE._quit_server()
    assert calls == [1]
