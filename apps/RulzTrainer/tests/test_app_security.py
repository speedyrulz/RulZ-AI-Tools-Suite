"""rulztrainer/app/security.py: per-page tokens, the Host allow-list, the WebSocket Origin check and local-only
routes (docs/new-ui-contract.md)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.app import api, security  # noqa: E402
from rulztrainer.app.security import HostPolicy, TokenStore, origin_allowed  # noqa: E402

HERE = ("127.0.0.1", 50000)
BASE = "http://127.0.0.1:7870"


# ---------------------------------------------------------------- tokens


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_tokens_are_issued_fresh_and_checked():
    store = TokenStore()
    a, b = store.issue(), store.issue()
    assert a != b and len(a) >= 43 and store.check(a) and store.check(b)
    assert not store.check("") and not store.check(None) and not store.check(a + "x") and not store.check(123)


def test_a_token_expires_24_h_after_its_last_use():
    clock = Clock()
    store = TokenStore(clock=clock)
    t = store.issue()
    clock.t += 23 * 3600
    assert store.check(t)  # used: its 24 h start again
    clock.t += 23 * 3600
    assert store.check(t)
    clock.t += 24 * 3600 + 1
    assert not store.check(t) and len(store) == 0


def test_at_most_512_tokens_the_least_recently_used_goes_first():
    clock = Clock()
    store = TokenStore(clock=clock)
    first = store.issue()
    others = []
    for _ in range(511):
        clock.t += 1
        others.append(store.issue())
    clock.t += 1
    assert store.check(first)  # used again: now the newest
    clock.t += 1
    store.issue()  # the 513th: the least recently used (others[0]) is dropped
    assert len(store) == 512 and store.check(first) and not store.check(others[0]) and store.check(others[1])
    assert security.TOKEN_LIMIT == 512 and security.TOKEN_IDLE_SECONDS == 24 * 3600


# ---------------------------------------------------------------- Host allow-list


def test_host_allow_list():
    policy = HostPolicy(names={"mypc"}, env={})
    for host in ("localhost", "localhost:7870", "127.0.0.1", "127.0.0.1:7871", "[::1]", "[::1]:7870",
                 "192.168.1.5:7870", "100.101.102.103", "[fe80::1]:7870", "10.0.0.1", "mypc", "MyPC:7870",
                 "mypc.local", "mypc.local:7870", "mypc."):
        assert policy.allowed(host), host
    for host in ("evil.example", "evil.example:7870", "mypc.evil.example", "localhost.evil.example", "", None,
                 "1.2.3.4.evil.example", "my pc", "mypc:notaport", "[::1"):
        assert not policy.allowed(host), host


def test_this_machines_name_comes_from_gethostname(monkeypatch):
    monkeypatch.setattr(security.socket, "gethostname", lambda: "Studio-PC")
    assert {"studio-pc", "studio-pc.local"} <= security.machine_names()
    policy = HostPolicy(env={})
    assert policy.allowed("STUDIO-PC:7870") and policy.allowed("studio-pc.local") and not policy.allowed("other")


def test_allowed_hosts_from_the_environment(monkeypatch):
    policy = HostPolicy(names=set())
    monkeypatch.delenv(security.ALLOWED_HOSTS_ENV, raising=False)
    assert not policy.allowed("trainer.home.arpa")
    monkeypatch.setenv(security.ALLOWED_HOSTS_ENV, " trainer.home.arpa , other.lan:8080,")
    assert policy.allowed("trainer.home.arpa:7870") and policy.allowed("Other.LAN") and not policy.allowed("third")


def test_the_tailscale_name_only_while_serve_is_on():
    url = "https://mypc.tail1234.ts.net:7870"
    assert security.tailscale_host(url) == "mypc.tail1234.ts.net" and security.tailscale_host(None) is None
    on = HostPolicy(names=set(), tailscale=security.tailscale_host(url), env={})
    off = HostPolicy(names=set(), env={})
    assert on.allowed("mypc.tail1234.ts.net:7870") and not off.allowed("mypc.tail1234.ts.net:7870")
    assert not on.allowed("other.tail1234.ts.net")


def test_no_host_list_on_a_vast_instance():
    policy = HostPolicy(instance_mode=True, names=set(), env={})
    assert policy.allowed("12345-abc.proxy.vast.ai") and policy.allowed("evil.example")


# ---------------------------------------------------------------- WebSocket Origin


def test_origin_must_name_the_host_and_port():
    assert origin_allowed("http://127.0.0.1:7870", "127.0.0.1:7870")
    assert origin_allowed("http://LOCALHOST:7870", "localhost:7870")
    assert origin_allowed("https://mypc.ts.net", "mypc.ts.net")  # default ports on both sides
    assert origin_allowed("https://mypc.ts.net", "mypc.ts.net:443")
    assert origin_allowed("http://[::1]:7870", "[::1]:7870")
    assert not origin_allowed("http://127.0.0.1:7871", "127.0.0.1:7870")  # another port is another site
    assert not origin_allowed("http://evil.example:7870", "127.0.0.1:7870")
    assert not origin_allowed("https://mypc.ts.net", "mypc.ts.net:80")
    assert not origin_allowed(None, "127.0.0.1:7870") and not origin_allowed("", "127.0.0.1:7870")
    assert not origin_allowed("null", "127.0.0.1:7870") and not origin_allowed("file://x", "x")


def test_origin_through_a_proxy_uses_x_forwarded_host():
    # tailscale serve: the request reaches the WebUI on 127.0.0.1, the page was opened on the tailnet name
    assert origin_allowed("https://mypc.ts.net:7870", "127.0.0.1:7870", "mypc.ts.net:7870")
    assert origin_allowed("https://mypc.ts.net:7870", "127.0.0.1:7870", "mypc.ts.net:7870, inner:1")
    assert not origin_allowed("https://evil.example", "127.0.0.1:7870", "mypc.ts.net:7870")


# ---------------------------------------------------------------- local-only


def test_webui_reexports_the_one_is_local_viewer():
    import webui

    assert webui.is_local_viewer is security.is_local_viewer and webui.PROXY_HEADERS is security.PROXY_HEADERS
    assert security.PROXY_HEADERS == ("tailscale-user-login", "x-forwarded-for", "x-real-ip", "forwarded",
                                      "x-forwarded-host", "x-forwarded-proto", "cf-connecting-ip", "via")


def test_is_local_viewer_as_before():
    here = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"), headers={})
    assert security.is_local_viewer(here)
    assert security.is_local_viewer(SimpleNamespace(client=SimpleNamespace(host="::1"), headers={}))
    assert not security.is_local_viewer(SimpleNamespace(client=None, headers={}))
    assert not security.is_local_viewer(SimpleNamespace(client=SimpleNamespace(host="192.168.1.5"), headers={}))
    for h in security.PROXY_HEADERS:
        assert not security.is_local_viewer(SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"),
                                                            headers={h: "x"})), h


def _local_only_app():
    app = FastAPI()
    app.add_exception_handler(security.ApiError, api.api_error_handler)

    @app.post("/only-here", dependencies=[Depends(security.local_only)])
    def only_here():
        return {"ok": True}

    return app


def test_local_only_refuses_every_proxy_header_and_another_computer():
    app = _local_only_app()
    here = TestClient(app, base_url=BASE, client=HERE)
    assert here.post("/only-here").json() == {"ok": True}  # the allowed case: refusals below come from the header
    for h in security.PROXY_HEADERS:
        r = here.post("/only-here", headers={h: "1.2.3.4"})
        assert r.status_code == 403, h
        assert r.json() == {"error": "local_only", "message": "Only from a browser on this PC."}
    far = TestClient(app, base_url=BASE, client=("192.168.1.5", 50000))
    assert far.post("/only-here").status_code == 403


def refused_from_a_proxy(client: TestClient, token: str, method: str, path: str) -> bool:
    """Does `method path` answer a proxied request (with a valid token) with the local_only refusal?"""
    url = path.replace("{", "").replace("}", "")  # (path parameters: any value)
    r = client.request(method, url, headers={"x-forwarded-for": "100.64.0.9", security.TOKEN_HEADER: token})
    return r.status_code == 403 and r.json().get("error") == "local_only"


def test_every_registered_local_only_route_refuses_a_proxied_request(tmp_path):
    """Walks security.LOCAL_ONLY_ROUTES (empty in release 1): each route a later release registers is covered here."""
    from rulztrainer.app.jobs import JobState

    app = FastAPI()
    ui = api.mount(app, api.Hooks(job=JobState(job_file=tmp_path / "j.json"), history_root=lambda: tmp_path),
                   dist_dir=tmp_path, names=set())
    client = TestClient(app, base_url=BASE, client=HERE)
    token = ui.tokens.issue()
    assert isinstance(security.LOCAL_ONLY_ROUTES, list)
    for method, path in security.LOCAL_ONLY_ROUTES:
        assert refused_from_a_proxy(client, token, method, path), f"{method} {path} answers a proxied request"


def test_the_walk_catches_a_route_that_forgot_local_only(monkeypatch):
    """The walk above is not vacuous: a registered route without the dependency fails it, one with it passes."""
    app = _local_only_app()

    @app.post("/forgot")
    def forgot():
        return {"ok": True}

    monkeypatch.setattr(security, "LOCAL_ONLY_ROUTES", [])
    security.register_local_only("post", "/only-here")
    security.register_local_only("POST", "/only-here")  # (once)
    assert security.LOCAL_ONLY_ROUTES == [("POST", "/only-here")]
    client = TestClient(app, base_url=BASE, client=HERE)
    assert refused_from_a_proxy(client, "t", "POST", "/only-here")
    assert not refused_from_a_proxy(client, "t", "POST", "/forgot")


@pytest.mark.parametrize("value,expected", [("localhost:7870", ("localhost", 7870)), ("[::1]:80", ("::1", 80)),
                                            ("Example.COM.", ("example.com", None)), ("::1", ("::1", None)),
                                            ("", ("", None)), ("[::1]x", ("", None)), ("a:b", ("", None))])
def test_split_host(value, expected):
    assert security.split_host(value) == expected


def test_a_machine_name_with_letters_outside_ascii_is_known_as_the_browser_sends_it():
    policy = security.HostPolicy(names={"B\u00fcro"}, env={})
    assert policy.allowed("xn--bro-hoa:7870") and policy.allowed("xn--bro-hoa.local")
    assert not policy.allowed("xn--bro-hoa.evil.example")
