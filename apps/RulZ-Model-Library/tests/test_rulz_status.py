"""main.rulz_status, the answer to the tray supervisor's /_rulz/status ask: {"busy", "what", "urls"}."""
from rulz_model_library import main as app_main


class Fake:
    def __init__(self, act=None, scan=False, hashing=None):
        self._act = act or {'running': False, 'op': ''}
        self._scan = scan
        self._hash = hashing or {'running': False, 'paused': False}

    def action_status(self):
        return self._act

    def scan_status(self):
        return {'running': self._scan}

    def hash_status(self):
        return self._hash


def test_strict_port_message_only_with_the_variable():
    assert app_main.strict_port_message(8785, {}) is None
    assert app_main.strict_port_message(8785, {'RULZ_STRICT_PORT': '0'}) is None
    assert app_main.strict_port_message(8785, {'RULZ_STRICT_PORT': '1'}) == 'Port 8785 is in use by another program.'


def test_idle_is_not_busy():
    assert app_main.rulz_status(Fake()) == {'busy': False, 'what': '', 'urls': []}


def test_a_file_action_is_busy():
    st = app_main.rulz_status(Fake(act={'running': True, 'op': 'move'}))
    assert st['busy'] is True and st['what'] == 'A file action'


def test_the_auto_empty_of_holding_folders_is_not_busy():
    assert app_main.rulz_status(Fake(act={'running': True, 'op': 'auto-empty'}))['busy'] is False


def test_scan_and_hashing_are_not_busy():
    # read-only and redone next start (the automatic rescan runs on every start): cutting them short does no harm
    st = app_main.rulz_status(Fake(scan=True, hashing={'running': True, 'paused': False}))
    assert st == {'busy': False, 'what': '', 'urls': []}


def test_a_file_action_during_a_scan_names_only_the_action():
    st = app_main.rulz_status(Fake(act={'running': True, 'op': 'rename'}, scan=True,
                                   hashing={'running': True, 'paused': False}))
    assert st == {'busy': True, 'what': 'A file action', 'urls': []}


def test_a_failing_probe_counts_as_not_busy():
    class Broken(Fake):
        def action_status(self):
            raise RuntimeError('closed')

        def scan_status(self):
            raise RuntimeError('closed')

        def hash_status(self):
            raise RuntimeError('closed')

    assert app_main.rulz_status(Broken())['busy'] is False

import pytest  # noqa: E402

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
