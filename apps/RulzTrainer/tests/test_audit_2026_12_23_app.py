"""Audit of 2026-12-23, the server side of the new UI (rulztrainer/app): the Host and cross-site checks on the classic
page's routes, text that UTF-8 cannot hold in a JSON answer, and a status.json whose race or probes have wrong types.
Everything lives in a temporary folder; nothing contacts vast.ai."""
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import demo_runs  # noqa: E402

from rulztrainer.app import api, datasets, runs, security  # noqa: E402
from rulztrainer.app.jobs import JobState  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
SOCKET = "ws://127.0.0.1:7870/_nicegui_ws/socket.io/"  # (the test client gives a bare path the Host "testserver")
EVIL = {"host": "evil.example:7870"}
RZ_ROUTES = sorted(set(re.findall(r'^@app\.get\("(/rz-[^"]+)"\)', (ROOT / "webui.py").read_text(encoding="utf-8"),
                                  re.M)))


# ---------------------------------------------------------------- the classic routes' guard (api-1, api-2)


def classic_app(tmp_path, monkeypatch, instance=None):
    """An app with stand-ins for the classic page's routes, and the new UI mounted beside them like webui.py does."""
    monkeypatch.delenv("RULZ_ALLOWED_HOSTS", raising=False)
    app, reached = FastAPI(), []

    @app.websocket("/_nicegui_ws/socket.io/")
    async def ws(websocket: WebSocket):
        reached.append("ws")
        await websocket.accept()
        await websocket.send_text("classic")
        await websocket.close()

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text('<meta name="rulz-token" content="__RULZ_TOKEN__">', encoding="utf-8")
    hooks = api.Hooks(version="v", job=JobState(job_file=tmp_path / "j.json"), history_root=lambda: tmp_path,
                      instance=(lambda: instance) if instance else None)
    ui = api.mount(app, hooks, dist_dir=dist, names={"mypc"}, classic="/classic")

    @app.api_route("/{path:path}", methods=["GET", "POST"])  # (last: any other path is the classic page's)
    def classic(path: str):
        reached.append("/" + path)
        return {"classic": path}

    return SimpleNamespace(ui=ui, client=TestClient(app, base_url=BASE, client=HERE), reached=reached)


@pytest.mark.parametrize("path", ["/", "/classic", "/_rulz/status", "/rz-image?path=a.png", "/_nicegui/x.js",
                                  "/apple", "/api/v10"])
def test_a_foreign_host_gets_none_of_the_classic_routes(tmp_path, monkeypatch, path):
    w = classic_app(tmp_path, monkeypatch)
    r = w.client.get(path, headers=EVIL, follow_redirects=False)
    assert r.status_code == 403 and r.headers["content-type"].startswith("text/plain")
    assert "RULZ_ALLOWED_HOSTS" in r.text and w.reached == []


def test_a_foreign_host_cannot_open_the_classic_websocket(tmp_path, monkeypatch):
    w = classic_app(tmp_path, monkeypatch)
    with pytest.raises(WebSocketDisconnect) as e:
        with w.client.websocket_connect(SOCKET, headers=EVIL):
            pass
    assert e.value.code == 4403 and w.reached == []
    with w.client.websocket_connect(SOCKET) as ws:  # this PC's own page still can
        assert ws.receive_text() == "classic"


def test_the_pcs_own_names_reach_the_classic_routes(tmp_path, monkeypatch):
    w = classic_app(tmp_path, monkeypatch)
    for host in ("127.0.0.1:7870", "localhost:7870", "[::1]:7870", "192.168.1.20:7870", "mypc:7870", "mypc.local"):
        for path in ("/classic", "/_rulz/status"):
            assert w.client.get(path, headers={"host": host}).status_code == 200, (host, path)
        assert w.client.get("/", headers={"host": host}, follow_redirects=False).headers["location"] == "/app/"
    assert w.client.post("/_rulz/quit").status_code == 200
    # the new UI's own refusals keep their form
    assert w.client.get("/api/v1/state", headers=EVIL).json()["error"] == "host"


def test_a_name_added_later_works_without_a_new_mount(tmp_path, monkeypatch):
    w = classic_app(tmp_path, monkeypatch)
    tail, own = {"host": "mypc.tail1234.ts.net:7870"}, {"host": "trainer.home.arpa"}
    assert w.client.get("/classic", headers=tail).status_code == 403
    w.ui.policy.tailscale = "mypc.tail1234.ts.net"
    assert w.client.get("/classic", headers=tail).status_code == 200
    assert w.client.get("/classic", headers=own).status_code == 403
    monkeypatch.setenv("RULZ_ALLOWED_HOSTS", "trainer.home.arpa")
    assert w.client.get("/classic", headers=own).status_code == 200


def test_a_vast_instance_still_answers_any_host(tmp_path, monkeypatch):
    w = classic_app(tmp_path, monkeypatch, instance={"id": 31337})
    portal = {"host": "31337-x.proxy.vast.ai"}
    assert w.client.get("/classic", headers=portal).status_code == 200
    with w.client.websocket_connect(SOCKET, headers=portal) as ws:
        assert ws.receive_text() == "classic"


@pytest.mark.parametrize("path", RZ_ROUTES)
def test_another_web_site_cannot_ask_for_the_classic_files(tmp_path, monkeypatch, path):
    w = classic_app(tmp_path, monkeypatch)
    params = {"path": "//evil.example/s/a.png"}
    r = w.client.get(path, params=params, headers={"sec-fetch-site": "cross-site", "origin": "https://evil.example"})
    assert r.status_code == 403 and w.reached == []  # refused before any path is looked up
    for site in ("same-origin", "same-site", "none", None):
        headers = {"sec-fetch-site": site} if site else {}
        assert w.client.get(path, params=params, headers=headers).status_code == 200, site


def test_a_link_from_another_site_still_opens_the_pages(tmp_path, monkeypatch):
    w = classic_app(tmp_path, monkeypatch)
    assert len(RZ_ROUTES) >= 8
    for path in ("/", "/classic", "/app/"):
        assert w.client.get(path, headers={"sec-fetch-site": "cross-site"}).status_code == 200, path


# ---------------------------------------------------------------- a run with bad text or a bad shape (api-3, api-6)


@pytest.fixture
def demo(tmp_path, monkeypatch):
    for k, v in demo_runs.env_for(tmp_path / "demo").items():
        monkeypatch.setenv(k, v)
    root = tmp_path / "demo"
    info = demo_runs.build(root)
    hooks = demo_runs.make_hooks(root, info, patch=monkeypatch, fleet=True)
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set())
    client = TestClient(app, base_url=BASE, client=HERE, raise_server_exceptions=False)
    return SimpleNamespace(info=info, ui=ui, client=client, fleet=hooks.fleet())


def a_folder_run(demo, **changes) -> str:
    """The id of a demo run that has a folder, with `changes` written to its status.json."""
    for r in demo.info["runs"].values():
        status = Path(r["folder"]) / "status.json" if r.get("folder") else None
        if status is not None and status.is_file():
            st = {**json.loads(status.read_text(encoding="utf-8")), **changes}
            status.write_text(json.dumps(st), encoding="utf-8")  # (ASCII escapes: a lone surrogate stays valid JSON)
            return r.get("id") or runs.local_id(r["folder"])
    raise AssertionError("no demo run has a status.json")


def test_half_a_surrogate_pair_in_a_status_does_not_take_the_runs_page_down(demo):
    rid = a_folder_run(demo, error="boom \ud800", state="error")
    assert demo.client.get("/api/v1/runs").status_code == 200
    r = demo.client.get(f"/api/v1/runs/{rid}/status")
    assert r.status_code == 200 and "boom ?" in r.text


@pytest.mark.parametrize("key", ["gpu", "job", "error"])
def test_half_a_surrogate_pair_from_an_instance_does_not_take_the_runs_page_down(demo, key):
    records = list(Path(demo.fleet.runs_dir).glob("*.json"))
    assert records
    for f in records:
        f.write_text(json.dumps({**json.loads(f.read_text(encoding="utf-8")), key: "bad \ud800"}), encoding="utf-8")
    for path in ("/runs", "/fleet/runs"):
        assert demo.client.get("/api/v1" + path).status_code == 200, path


def test_an_ordinary_answer_is_starlettes_byte_for_byte():
    from starlette.responses import JSONResponse as Plain

    from rulztrainer.app.answers import JSONResponse

    content = {"a": [1, 2.5, None], "name": "caf\u00e9 \U0001f600"}
    assert JSONResponse(content).body == Plain(content).body
    assert JSONResponse({"name": "a\ud800"}).body == b'{"name":"a?"}'


def test_every_route_module_uses_the_safe_json_answer():
    for f in sorted((ROOT / "rulztrainer" / "app").glob("*.py")):
        if f.name != "answers.py":
            text = f.read_text(encoding="utf-8")
            assert not re.search(r"^\s*from (starlette|fastapi)\.responses import (\([^)]*|.*)\bJSONResponse", text,
                                 re.M), f.name


@pytest.mark.parametrize("bad", [{"race": [1], "probes": "x"}, {"race": {"names": 5}, "probes": [1, None]}])
def test_a_status_with_wrong_types_still_answers(demo, bad):
    rid = a_folder_run(demo, **bad)
    for path in (f"/runs/{rid}/pictures", f"/runs/{rid}/saved", f"/runs/{rid}/status", "/runs"):
        r = demo.client.get("/api/v1" + path)
        assert r.status_code == 200, (path, r.text)
    assert demo.client.get("/api/v1/compare/scale", params={"runs": rid}).status_code == 200


def test_a_good_status_is_not_copied():
    st = {"race": {"names": ["a"]}, "probes": [{"step": 1}]}
    assert runs.clean_shape(st) is st and runs.clean_shape({}) == {}
    assert runs.clean_shape({"race": {"names": 5, "round": 2}, "probes": [1, {"step": 2}]}) == {
        "race": {"round": 2}, "probes": [{"step": 2}]}


# ---------------------------------------------------------------- a picture name that is not UTF-8 (api-4)


def test_a_picture_name_that_is_not_utf8_does_not_take_the_datasets_page_down(tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("Windows file names are never raw bytes")
    import webui
    from PIL import Image

    root = tmp_path / "datasets"
    (root / "latin").mkdir(parents=True)
    Image.new("RGB", (32, 24)).save(root / "latin" / "ok.png")
    try:
        os.rename(root / "latin" / "ok.png", os.path.join(os.fsencode(root / "latin"), b"caf\xe9.png"))
    except OSError:
        pytest.skip("this file system refuses names that are not UTF-8")
    for i in range(5):
        Image.new("RGB", (32, 24)).save(root / "latin" / f"ok{i}.png")
    hooks = api.Hooks(version="t", job=JobState(job_file=tmp_path / "job.json"), history_root=lambda: tmp_path / "h",
                      form_factory=webui.headless_form, draft_file=tmp_path / "draft.json", gpus=lambda: ["cpu"],
                      datasets=webui.ds_api(root=root, hf_check=False))
    app = FastAPI()
    api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set())
    client = TestClient(app, base_url=BASE, client=HERE, raise_server_exceptions=False)
    r = client.get("/api/v1/datasets")
    assert r.status_code == 200
    row = next(d for d in r.json()["datasets"] if d["name"] == "latin")
    assert len(row["thumbs"]) == 4 and not any("?" in str(t) for t in row["thumbs"])
    assert row["images"] == 6  # the file still counts
    pics = client.get(f"/api/v1/datasets/{datasets.dataset_id(str(root / 'latin'), webui.ROOT)}/pictures")
    assert pics.status_code == 200 and "caf?.png" in pics.text
