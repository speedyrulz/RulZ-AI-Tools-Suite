"""Parity release 4.105.0, slice B/I: the new UI's "Open the instance's WebUI" route (POST /api/v1/fleet/instances/{iid}/webui,
rulztrainer/app/fleetroutes.py) over a fake Fleet (no ssh, no network, no GPU). The Hugging Face sign-in / bucket routes
the Send dialog uses already have their tests in test_app_send_routes.py."""
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import APIRouter, Depends, FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "vast"))

import rulz_fleet  # noqa: E402

from rulztrainer.app import api, fleetroutes, security  # noqa: E402
from rulztrainer.app.security import ApiError  # noqa: E402
from rulztrainer.app.state import Hooks  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
TOKEN = "page-token"
HEAD = {security.TOKEN_HEADER: TOKEN}
PORTAL_TOKEN = "portal" + "tok" * 8  # a made-up Instance Portal token
URL = f"https://203.0.113.9:42000/?token={PORTAL_TOKEN}"


class FakeFleet:
    def __init__(self):
        self.calls = []
        self.answer = {"instance": 5, "url": URL, "signed_in": True, "https": True, "webui_running": True}
        self.fail = None

    def webui_link(self, iid):
        self.calls.append(iid)
        if self.fail is not None:
            raise self.fail
        return dict(self.answer)


def make_app(fleet):
    hooks = Hooks(fleet=(lambda: fleet) if fleet is not None else None)
    ui = SimpleNamespace(hooks=hooks, draft=lambda: None)
    app = FastAPI()
    app.add_exception_handler(ApiError, api.api_error_handler)

    def need_token(request: Request):
        if request.method not in security.SAFE_METHODS and request.headers.get(security.TOKEN_HEADER) != TOKEN:
            raise ApiError(401, "token", "This page's token is missing or no longer valid: reload the page.")

    router = APIRouter(prefix="/api/v1", dependencies=[Depends(need_token)])
    fleetroutes.register(router, ui, json_body=api.json_body, no_store=api.NO_STORE)
    app.include_router(router)
    return TestClient(app, base_url=BASE, client=HERE)


@pytest.fixture
def fleet():
    return FakeFleet()


def test_the_link_is_asked_of_the_instance_at_each_press_and_never_cached(fleet):
    client = make_app(fleet)
    for _ in range(2):
        r = client.post("/api/v1/fleet/instances/5/webui", headers=HEAD)
        assert r.status_code == 200
        assert r.json() == {"instance": 5, "url": URL, "signed_in": True, "https": True, "webui_running": True}
        assert "no-store" in r.headers["cache-control"]
    assert fleet.calls == [5, 5]  # (an int, asked each time)


def test_another_device_gets_nothing_and_the_fleet_is_not_asked(fleet):
    client = make_app(fleet)
    for h in security.PROXY_HEADERS:
        r = client.post("/api/v1/fleet/instances/5/webui", headers={**HEAD, h: "100.64.0.9"})
        assert r.status_code == 403 and r.json()["error"] == "local_only"
        assert PORTAL_TOKEN not in r.text
    far = TestClient(client.app, base_url=BASE, client=("203.0.113.50", 50000))
    assert far.post("/api/v1/fleet/instances/5/webui", headers=HEAD).status_code == 403
    assert fleet.calls == []


def test_a_bad_instance_id_is_404_and_the_page_token_is_needed(fleet):
    client = make_app(fleet)
    for bad in ("0", "-3", "05", "abc", "5x"):
        assert client.post(f"/api/v1/fleet/instances/{bad}/webui", headers=HEAD).status_code == 404, bad
    assert client.post("/api/v1/fleet/instances/5/webui").status_code == 401
    assert fleet.calls == []


def test_a_refusal_is_plain_words_without_the_instances_address(fleet):
    fleet.fail = rulz_fleet.Refused("Instance 5 did not say where its WebUI is: https://203.0.113.9:42000/?token=abcdef0123456789")
    client = make_app(fleet)
    r = client.post("/api/v1/fleet/instances/5/webui", headers=HEAD)
    assert r.status_code == 409 and r.json()["error"] == "refused"
    assert "203.0.113.9" not in r.text and "abcdef0123456789" not in r.text
    assert "did not say where its WebUI is" in r.json()["message"]


def test_an_unreachable_instance_is_502(fleet):
    fleet.fail = rulz_fleet.remote.Unreachable("ssh to instance 5 failed")
    r = make_app(fleet).post("/api/v1/fleet/instances/5/webui", headers=HEAD)
    assert r.status_code == 502 and r.json()["error"] == "unreachable"


@pytest.mark.parametrize("url", [None, "", "javascript:alert(1)", "ftp://x/y", "https://a b/"])
def test_only_a_plain_http_address_is_handed_out(fleet, url):
    fleet.answer["url"] = url
    r = make_app(fleet).post("/api/v1/fleet/instances/5/webui", headers=HEAD)
    assert r.status_code == 409 and r.json()["error"] == "refused"
    assert "javascript" not in r.text


def test_no_fleet_is_503():
    r = make_app(None).post("/api/v1/fleet/instances/5/webui", headers=HEAD)
    assert r.status_code == 503


def test_the_portal_token_is_never_logged(fleet, caplog):
    client = make_app(fleet)
    with caplog.at_level(logging.DEBUG):
        assert client.post("/api/v1/fleet/instances/5/webui", headers=HEAD).status_code == 200
    assert PORTAL_TOKEN not in caplog.text


def test_the_route_is_not_in_the_local_only_walk_but_refuses_in_its_body(fleet):
    """It is checked in the route (a registered local-only route would change the fleet routes' own test); a request from
    another device is refused before the fleet is asked (above)."""
    assert ("POST", "/api/v1/fleet/instances/{iid}/webui") not in security.LOCAL_ONLY_ROUTES
