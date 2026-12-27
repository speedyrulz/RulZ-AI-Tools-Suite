"""Google Drive for the Fleet's downloads in the new UI (docs/fleet-drive-contract.md, section 6):
rulztrainer/app/driveroutes.py, and "to" in the download routes of fleetroutes.py and remoterun.py. The Fleet is a fake
with the interface of section 9; its Drive is a real rulz_drive.Drive against the Google of test_drive_google.py, which
runs here; the last tests use the real Fleet of test_vast_fleet.py. No connection leaves this PC, no browser is opened
and ~/.rulztrainer is never touched."""
import copy
import itertools
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "vast"))
sys.path.insert(0, str(ROOT / "tests"))

import rulz_drive as rd  # noqa: E402
import rulz_fleet  # noqa: E402
from test_drive_google import CLIENT, REFRESH, SECRET, FakeGoogle, browse, only_this_pc  # noqa: E402,F401
from test_vast_fleet import World  # noqa: E402

from rulztrainer.app import api, fleetroutes, remoterun, security  # noqa: E402
from rulztrainer.app.jobs import JobState  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
PROXIED = {"x-forwarded-for": "100.64.0.9"}
DRIVE_KINDS = ("samples", "maps", "best", "loras", "states")
DESTINATIONS = {"pc": "This PC", "drive": "Google Drive", "both": "Both"}
KEY = "1-r1"


class FakeFleet:
    """What the routes use of rulz_fleet.Fleet, with section 9 of the contract."""

    def __init__(self, drive, tmp):
        self.drive = drive
        self.pulls = tmp / "pulls"
        self.settings = {"download": {"logs": "during", "best": "end"}, "download_every": 300, "download_to": {}}
        self.records = {KEY: {"key": KEY, "instance": 1, "job": "krea", "state": "running"}}
        self.uses, self.going, self.calls, self.results = [], [], [], {}
        self.busy = False

    def read(self):
        return {"settings": copy.deepcopy(self.settings), "instances": {"1": {"id": 1}}, "watches": []}

    def downloads(self):
        return [dict(e) for e in self.going]

    def downloading(self, key):
        return self.busy

    def load_run(self, key):
        return dict(self.records[key]) if key in self.records else None

    def set_download(self, modes, every=None, run=None, to=None):
        self.calls.append(("set_download", modes, {"every": every, "run": run, **({"to": to} if to else {})}))
        for kind, where in (to or {}).items():
            if kind not in DRIVE_KINDS:
                raise rulz_fleet.Refused(f"{kind} always goes to this PC.")
            if where not in DESTINATIONS:
                raise rulz_fleet.Refused("Not a destination.")
            if where != "pc" and self.drive.status()["state"] != "ready":
                raise rulz_fleet.Refused("Google Drive is not connected.")
        self.settings["download"].update(modes)
        self.settings["download_to"].update(to or {})

    def pull_now(self, key, kinds, to="pc"):
        self.calls.append(("pull_now", key, kinds, to))
        if to in self.results:
            return self.results[to]
        pc = {"folder": str(self.pulls), "fetched": 2, "mb": 1.5}
        sent = {"to": "drive", "sent": 3, "mb": 2.5}
        return pc if to == "pc" else sent if to == "drive" else {**pc, "drive": sent}

    def drive_uses(self):
        return [dict(u) for u in self.uses]

    def drive_reset(self):
        self.calls.append(("drive_reset",))
        self.uses = []
        self.settings["download_to"] = {}

    # (the past runs list)
    def runs(self, instance=None, state=None):
        return [dict(r) for r in self.records.values()]

    def run_line(self, rec):
        return {"job": rec["job"], "state": rec["state"], "instance": rec["instance"]}

    def run_folder(self, rec, roots=None):
        return None

    def resolved_roots(self):
        return []

    def settle_orphans(self, key=None):
        return []


@pytest.fixture
def google():
    fake = FakeGoogle()
    yield fake
    fake.close()


@pytest.fixture
def env(tmp_path, monkeypatch, google):
    monkeypatch.setattr(rd, "CONFIG", tmp_path / "home" / "google_drive.json")  # never the real sign-in
    drive = rd.Drive(google=google.google, sleep=lambda s: None)
    assert drive.path.is_relative_to(tmp_path)
    fleet = FakeFleet(drive, tmp_path)
    module = SimpleNamespace(DOWNLOAD_KINDS=rulz_fleet.DOWNLOAD_KINDS, DOWNLOAD_MODES=rulz_fleet.DOWNLOAD_MODES,
                             STATES_MODES=rulz_fleet.STATES_MODES, DRIVE_KINDS=DRIVE_KINDS,
                             DESTINATIONS=DESTINATIONS, Refused=rulz_fleet.Refused, remote=rulz_fleet.remote)
    monkeypatch.setattr(fleetroutes, "rf", lambda: module)
    monkeypatch.setattr(fleetroutes, "_spawn", lambda fn: fn())  # (jobs run at once, in the request)
    hooks = api.Hooks(job=JobState(job_file=tmp_path / "j.json"), history_root=lambda: tmp_path, fleet=lambda: fleet)
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path, names=set())
    ui.relay.spawn = lambda fn: fn()
    client = TestClient(app, base_url=BASE, client=HERE)
    found = SimpleNamespace(app=app, ui=ui, hooks=hooks, client=client, fleet=fleet, drive=drive, google=google,
                            head={security.TOKEN_HEADER: ui.tokens.issue()}, tmp=tmp_path)
    yield found
    if drive._signing is not None:
        drive._signing.close()


def get(env, path, **kw):
    return env.client.get("/api/v1" + path, **kw)


def send(env, method, path, body=None, headers=None, **kw):
    if body is not None:
        kw["json"] = body
    return env.client.request(method, "/api/v1" + path, headers={**env.head, **(headers or {})}, **kw)


def names(env, name):
    return [c for c in env.fleet.calls if c[0] == name]


def keep_client(env):
    env.drive.set_client(CLIENT, SECRET)


def make_ready(env):
    env.drive.path.parent.mkdir(parents=True, exist_ok=True)
    env.drive.path.write_text(json.dumps({"client_id": CLIENT, "client_secret": SECRET, "refresh_token": REFRESH,
                                          "folders": {"": "rootfolderid1"}}), encoding="utf-8")


def no_secret(env, response):
    for bad in (CLIENT, "123456-abcdef", SECRET, "CLIENTSECRETVALUE", REFRESH, "REFRESHTOKENVALUE", "ACCESSTOKEN"):
        assert bad not in response.text, bad
    return response


def state_of(env):
    r = no_secret(env, get(env, "/fleet/drive"))
    assert r.status_code == 200, r.text
    assert r.headers["cache-control"] == "no-store"
    assert set(r.json()) == {"connected", "state", "client", "folder_url", "local", "line", "error", "note"}
    return r.json()


def connect(env):
    r = send(env, "POST", "/fleet/drive/connect")
    assert r.status_code == 200, r.text
    return r.json()


def client_file(**over):
    row = {"client_id": CLIENT, "client_secret": SECRET, "project_id": "p", **over}
    return json.dumps({"installed": row})


# ---------------------------------------------------------------- the connection


def test_the_status_says_the_state_and_no_secret(env):
    off = state_of(env)
    assert (off["state"], off["connected"], off["client"], off["folder_url"], off["local"]) == \
        ("off", False, False, "", True)
    keep_client(env)
    kept = state_of(env)
    assert kept["state"] == "off" and kept["client"] is True and "press Connect" in kept["line"]
    make_ready(env)
    ready = state_of(env)
    assert ready["state"] == "ready" and ready["connected"] is True and ready["error"] == ""
    assert ready["folder_url"] == "https://drive.google.com/drive/folders/rootfolderid1"
    data = json.loads(env.drive.path.read_text(encoding="utf-8"))
    env.drive.path.write_text(json.dumps({**data, "again": True}), encoding="utf-8")
    again = state_of(env)
    assert again["state"] == "again" and again["connected"] is False and "Connect again" in again["line"]
    remote = get(env, "/fleet/drive", headers=PROXIED)
    assert remote.status_code == 200 and remote.json()["local"] is False
    assert env.google.requests == []  # (a status asks nothing of Google)


@pytest.mark.parametrize("body", [{"client_id": f"  {CLIENT} ", "client_secret": SECRET}, {"file": client_file()},
                                  {"file": chr(0xFEFF) + client_file()}])
def test_the_client_is_saved_typed_or_from_googles_file(env, body):
    r = no_secret(env, send(env, "PUT", "/fleet/drive/client", body))
    assert r.status_code == 200, r.text
    assert r.json()["client"] is True and r.json()["state"] == "off"
    saved = json.loads(env.drive.path.read_text(encoding="utf-8"))
    assert saved["client_id"] == CLIENT and saved["client_secret"] == SECRET


@pytest.mark.parametrize("body, status, words", [
    ({}, 400, "The body is"),
    ({"client_id": CLIENT}, 400, "The body is"),
    ({"client_id": CLIENT, "client_secret": SECRET, "more": 1}, 400, "The body is"),
    ({"client_id": CLIENT, "client_secret": 5}, 400, "The body is"),
    ({"client_id": CLIENT, "client_secret": "  "}, 400, "The body is"),
    ({"client_id": CLIENT, "client_secret": SECRET * 40}, 400, "The body is"),
    ({"client_id": "not-a-client", "client_secret": SECRET}, 409, "not a client ID"),
    ({"client_id": CLIENT, "client_secret": "has space " + SECRET}, 409, "not a client secret"),
    ({"file": "{broken " + SECRET}, 400, "not the client file"),
    ({"file": json.dumps({"web": {"client_id": CLIENT, "client_secret": SECRET}})}, 400, "Desktop app"),
    ({"file": json.dumps({"installed": {"client_id": CLIENT}})}, 400, "not the client file"),
    ({"file": json.dumps([SECRET])}, 400, "not the client file"),
    ({"file": "[" * 30000}, 400, "not the client file"),
])
def test_a_wrong_client_is_refused_without_repeating_it(env, body, status, words):
    r = no_secret(env, send(env, "PUT", "/fleet/drive/client", body))
    assert r.status_code == status and words in r.json()["message"], r.text
    assert not env.drive.path.exists()


def test_a_body_that_is_not_json_is_refused_without_quoting_it(env):
    r = env.client.put("/api/v1/fleet/drive/client", content=f'{{"client_secret": "{SECRET}"'.encode(),
                       headers={**env.head, "content-type": "application/json"})
    assert r.status_code == 400 and SECRET not in r.text


def test_the_client_cannot_be_changed_while_connected(env):
    make_ready(env)
    r = no_secret(env, send(env, "PUT", "/fleet/drive/client", {"file": client_file()}))
    assert r.status_code == 409 and r.json()["error"] == "connected"
    assert json.loads(env.drive.path.read_text(encoding="utf-8"))["refresh_token"] == REFRESH


def test_an_unexpected_error_is_a_fixed_text(env, monkeypatch):
    def broken(*a):
        raise RuntimeError(f"boom {SECRET}")

    monkeypatch.setattr(env.drive, "set_client", broken)
    r = no_secret(env, send(env, "PUT", "/fleet/drive/client", {"client_id": CLIENT, "client_secret": SECRET}))
    assert r.status_code == 409 and r.json()["message"] == "Google Drive: saving the client did not work on this PC."


def test_connect_needs_a_client(env):
    r = send(env, "POST", "/fleet/drive/connect")
    assert r.status_code == 409 and "client ID and secret first" in r.json()["message"]


def test_connect_answers_googles_page_and_the_status_follows_the_sign_in(env):
    keep_client(env)
    started = connect(env)
    assert started["state"] == "waiting" and started["address"].startswith(env.google.google.sign_in + "?")
    assert state_of(env)["state"] == "waiting"  # (and no address there)
    status, _ = browse(env.google, SimpleNamespace(address=started["address"]))
    assert status == 200
    done = state_of(env)
    assert done["state"] == "ready" and done["connected"] is True and done["error"] == ""


def test_a_sign_in_that_fails_says_why_until_the_next_one(env):
    keep_client(env)
    started = connect(env)
    browse(env.google, SimpleNamespace(address=started["address"]), error="access_denied", code=None)
    failed = state_of(env)
    assert failed["state"] == "off" and failed["error"] == "Access to Google Drive was not allowed in the browser."
    again = connect(env)
    assert again["state"] == "waiting" and again["error"] == "" and again["address"] != started["address"]
    # another client ends the sign-in that waits, without a complaint about it
    r = send(env, "PUT", "/fleet/drive/client", {"file": client_file()})
    assert r.status_code == 200 and r.json()["state"] == "off" and r.json()["error"] == ""


# ---------------------------------------------------------------- disconnect


def test_disconnect_is_refused_while_rules_name_drive_and_reset_clears_them(env):
    make_ready(env)
    env.fleet.uses = [{"run": None, "job": None, "kinds": ["samples", "best"]},
                      {"run": KEY, "job": "krea", "kinds": ["loras"]}]
    r = no_secret(env, send(env, "DELETE", "/fleet/drive"))
    assert r.status_code == 409 and r.json()["error"] == "in_use"
    assert r.json()["uses"] == [{"run": None, "job": "", "kinds": ["samples", "best"]},
                                {"run": KEY, "job": "krea", "kinds": ["loras"]}]
    assert names(env, "drive_reset") == [] and state_of(env)["state"] == "ready"
    done = no_secret(env, send(env, "DELETE", "/fleet/drive", {"reset": True}))
    assert done.status_code == 200, done.text
    assert done.json()["state"] == "off" and done.json()["client"] is True
    assert done.json()["message"] == "Google Drive is disconnected. Files already in Drive stay there."
    assert names(env, "drive_reset") == [("drive_reset",)]
    assert "refresh_token" not in json.loads(env.drive.path.read_text(encoding="utf-8"))
    # (what is shared with a rental is looked for first; no file of Drive is removed)
    assert [(m, p) for m, p, *_ in env.google.requests if p != "/token"] == [("GET", "/drive/v3/files"),
                                                                              ("POST", "/revoke")]


def lent_copy(env, name="anna.zip"):
    """A copy that another PC lends to a rental now, and that Google does not let this app delete."""
    env.google.add("lentfile000001", name, "my_drive", "application/octet-stream", b"x" * 9, {
        "rulz": "lent", "until": str(int(time.time()) + 600), "pc": "f" * 16, "pid": "1", "began": "1"})
    env.google.files["lentfile000001"]["shared"] = True
    env.google.fault("DELETE", "/drive/v3/files/", 99, 403, "forbidden")


def test_a_copy_that_stays_shared_stops_the_disconnect_until_the_user_leaves_it(env):
    make_ready(env)
    lent_copy(env)
    r = no_secret(env, send(env, "DELETE", "/fleet/drive"))
    assert r.status_code == 409 and r.json()["error"] == "lent" and r.json()["names"] == ["anna.zip"], r.text
    assert "anna.zip" in r.json()["message"] and "lentfile" not in r.text
    assert state_of(env)["state"] == "ready"
    assert send(env, "DELETE", "/fleet/drive", {"leave": False}).json()["error"] == "lent"
    done = no_secret(env, send(env, "DELETE", "/fleet/drive", {"leave": True}))
    assert done.status_code == 200 and done.json()["state"] == "off" and "lentfile000001" in env.google.files


def test_a_copy_that_stays_shared_stops_another_client_too(env):
    make_ready(env)
    data = json.loads(env.drive.path.read_text(encoding="utf-8"))
    env.drive.path.write_text(json.dumps({**data, "again": True}), encoding="utf-8")
    other = {"client_id": "999-other.apps.googleusercontent.com", "client_secret": SECRET}
    env.google.token_error = (400, "invalid_grant")  # (Google cannot be asked any more, and this PC did lend)
    env.drive.path.write_text(json.dumps({**data, "again": True, "pc": "a" * 16}), encoding="utf-8")
    r = no_secret(env, send(env, "PUT", "/fleet/drive/client", other))
    assert r.status_code == 409 and r.json()["error"] == "lent" and r.json()["names"] == [], r.text
    assert send(env, "PUT", "/fleet/drive/client", {**other, "leave": 1}).status_code == 400
    assert json.loads(env.drive.path.read_text(encoding="utf-8"))["client_id"] == CLIENT
    done = no_secret(env, send(env, "PUT", "/fleet/drive/client", {**other, "leave": True}))
    assert done.status_code == 200 and done.json()["state"] == "off", done.text
    assert "refresh_token" not in json.loads(env.drive.path.read_text(encoding="utf-8"))


def test_disconnect_names_the_datasets_and_caches_in_drive(env):
    make_ready(env)
    env.hooks.datasets = SimpleNamespace(drive_list=lambda: [{"name": "anna", "cache": {"size": 3}},
                                                             {"name": "bert", "cache": None}])
    r = no_secret(env, send(env, "DELETE", "/fleet/drive"))
    assert r.status_code == 409 and r.json()["error"] == "in_use" and r.json()["uses"] == []
    assert r.json()["datasets"] == ["anna", "bert"] and r.json()["caches"] == ["anna"]
    assert "Datasets have their zip" in r.json()["message"] and "rules" not in r.json()["message"]
    assert state_of(env)["state"] == "ready"
    assert send(env, "DELETE", "/fleet/drive", {"reset": True}).json()["state"] == "off"
    assert names(env, "drive_reset") == []  # (there was no rule to reset)


def test_disconnect_with_no_rule_and_with_google_away(env):
    make_ready(env)
    env.drive.google = env.drive.google._replace(revoke="http://127.0.0.1:9/revoke")
    r = send(env, "DELETE", "/fleet/drive")
    assert r.status_code == 200 and r.json()["state"] == "off" and "Google could not be told" in r.json()["message"]
    assert names(env, "drive_reset") == []
    twice = send(env, "DELETE", "/fleet/drive", {"reset": False})
    assert twice.status_code == 200 and "could not be told" not in twice.json()["message"]  # (nothing to tell)


@pytest.mark.parametrize("body", [{"reset": "yes"}, {"leave": 1}, {"other": True}, [True]])
def test_disconnect_takes_only_reset_and_leave(env, body):
    make_ready(env)
    assert send(env, "DELETE", "/fleet/drive", body).status_code == 400
    assert state_of(env)["state"] == "ready"


# ---------------------------------------------------------------- who may


CHANGES = [("PUT", "/fleet/drive/client", {"client_id": CLIENT, "client_secret": SECRET}),
           ("POST", "/fleet/drive/connect", None), ("DELETE", "/fleet/drive", None)]


@pytest.mark.parametrize("method, path, body", CHANGES)
def test_changes_are_only_for_a_browser_on_this_pc(env, method, path, body):
    make_ready(env)
    before = env.drive.path.read_bytes()
    r = no_secret(env, send(env, method, path, body, headers=PROXIED))
    assert r.status_code == 403 and r.json()["error"] == "local_only"
    assert (method, "/api/v1" + path) in security.LOCAL_ONLY_ROUTES
    assert env.drive.path.read_bytes() == before and env.fleet.calls == []


@pytest.mark.parametrize("method, path, body", CHANGES)
def test_changes_need_the_page_token(env, method, path, body):
    r = env.client.request(method, "/api/v1" + path, json=body)
    assert r.status_code == 401 and not env.drive.path.exists()


def test_on_an_instance_nothing_is_read_or_changed(env):
    env.hooks.instance = lambda: {"id": 5}
    env.hooks.fleet = lambda: pytest.fail("there is no Fleet on an instance")
    r = get(env, "/fleet/drive")
    assert r.status_code == 200 and r.json()["state"] == "off" and r.json()["local"] is False
    assert "your own PC" in r.json()["line"]
    for method, path, body in CHANGES:
        refused = send(env, method, path, body)
        assert refused.status_code == 403 and refused.json()["error"] == "instance", path


# ---------------------------------------------------------------- where the downloads go


def test_the_downloads_answer_names_the_destinations(env):
    r = get(env, "/fleet/downloads").json()
    assert r["to"] == {k: "pc" for k in DRIVE_KINDS} and r["drive_kinds"] == list(DRIVE_KINDS)
    assert r["destinations"] == DESTINATIONS and r["download"]["logs"] == "during"
    env.fleet.settings["download_to"] = {"loras": "drive", "best": "both", "maps": "nonsense", "logs": "drive"}
    env.fleet.going = [{"run": KEY, "job": "krea", "instance": 1, "kinds": ["logs"], "state": "going"},
                       {"run": KEY + "#drive", "of": KEY, "to": "drive", "job": "krea", "instance": 1,
                        "kinds": ["loras"], "state": "going"}]
    r = get(env, "/fleet/downloads").json()
    assert r["to"] == {"samples": "pc", "maps": "pc", "best": "both", "loras": "drive", "states": "pc"}
    assert [(g["run"], g["to"], g["of"]) for g in r["going"]] == [(KEY, "pc", None), (KEY + "#drive", "drive", KEY)]


def test_a_destination_is_set_through_set_download(env):
    make_ready(env)
    r = send(env, "PUT", "/fleet/downloads", {"to": {"loras": "drive"}})
    assert r.status_code == 200 and r.json()["to"]["loras"] == "drive", r.text
    assert env.fleet.calls[-1] == ("set_download", {}, {"every": None, "run": None, "to": {"loras": "drive"}})
    r = send(env, "PUT", "/fleet/downloads", {"to": {"best": "both"}, "run": KEY})
    assert r.status_code == 200 and env.fleet.calls[-1][2]["run"] == KEY
    send(env, "PUT", "/fleet/downloads", {"modes": {"loras": "end"}})
    assert env.fleet.calls[-1] == ("set_download", {"loras": "end"}, {"every": None, "run": None})  # (no "to")
    before = len(env.fleet.calls)
    for bad in ({"to": {}}, {"to": "drive"}, {"to": {"loras": 1}}, {"to": None}):
        assert send(env, "PUT", "/fleet/downloads", bad).status_code == 400, bad
    assert len(env.fleet.calls) == before


def test_the_fleets_refusal_of_a_destination_is_passed_on(env):
    r = send(env, "PUT", "/fleet/downloads", {"to": {"loras": "drive"}})
    assert r.status_code == 409 and "not connected" in r.json()["message"]
    r = send(env, "PUT", "/fleet/downloads", {"to": {"logs": "drive"}})
    assert r.status_code == 409 and "always goes to this PC" in r.json()["message"]


_keys = itertools.count(1)


def download(env, body, key=None):
    r = send(env, "POST", f"/fleet/runs/{KEY}/download", {**body, "start_key": key or f"press-{next(_keys):06d}"})
    if r.status_code != 200:
        return r, None
    return r, get(env, f"/fleet/jobs/{r.json()['job']}").json()


def test_download_now_takes_a_destination(env):
    _, job = download(env, {"kinds": ["logs"]})
    assert job["state"] == "done" and job["result"] == {"fetched": 2, "mb": 1.5}
    _, job = download(env, {"kinds": ["loras"], "to": "drive"})
    assert job["result"] == {"to": "drive", "sent": 3, "mb": 2.5}
    _, job = download(env, {"kinds": ["best", "samples"], "to": "both"})
    assert job["result"] == {"to": "both", "fetched": 2, "mb": 1.5, "drive": {"sent": 3, "mb": 2.5}}
    assert [c[3] for c in names(env, "pull_now")] == ["pc", "drive", "both"]
    env.fleet.calls.clear()
    for body, status in (({"kinds": ["logs"], "to": "drive"}, 409), ({"kinds": ["probes", "best"], "to": "both"}, 409),
                         ({"kinds": ["best"], "to": "cloud"}, 400), ({"kinds": ["best"], "to": ["drive"]}, 400)):
        r, _ = download(env, body)
        assert r.status_code == status, body
    assert env.fleet.calls == []
    r, _ = download(env, {"kinds": ["loras"], "to": "drive"}, key="press-same-000")
    assert r.status_code == 200
    other, _ = download(env, {"kinds": ["loras"], "to": "both"}, key="press-same-000")
    assert other.status_code == 409 and other.json()["error"] == "start_key_reused"


def test_a_drive_part_that_fails_fails_the_job(env):
    env.fleet.results["both"] = {"fetched": 1, "mb": 1.0, "drive": {"to": "drive", "sent": 0, "mb": 0.0,
                                                                    "error": "Google Drive is full."}}
    _, job = download(env, {"kinds": ["loras"], "to": "both"})
    assert job["state"] == "failed" and job["message"] == "Google Drive: Google Drive is full."
    env.fleet.results["drive"] = {"to": "drive", "sent": 0, "mb": 0.0, "error": "Google Drive is full."}
    _, job = download(env, {"kinds": ["loras"], "to": "drive"})
    assert job["state"] == "failed" and job["message"] == "Google Drive is full."


def test_a_run_going_to_drive_counts_as_downloading_in_the_list(env):
    env.fleet.going = [{"run": KEY + "#drive", "of": KEY, "to": "drive", "state": "going"}]
    [row] = get(env, "/fleet/runs").json()["runs"]
    assert row["key"] == KEY and row["downloading"] is True


# ---------------------------------------------------------------- Download now of the run page


def relay_download(env, body):
    env.ui.relay.forget_read()
    return env.ui.relay.download({"key": KEY}, body)


def test_the_run_page_download_takes_a_destination(env):
    assert relay_download(env, {"kinds": ["logs"]})["to"] == "pc"
    assert env.ui.relay.download_view(KEY)["to"] == "pc"
    assert relay_download(env, {"kinds": ["loras"], "to": "drive"})["to"] == "drive"
    view = env.ui.relay.download_view(KEY)
    assert view["state"] == "done" and view["to"] == "drive" and view["kinds"] == ["loras"]
    assert [c[3] for c in names(env, "pull_now")] == ["pc", "drive"]
    env.fleet.results["drive"] = {"to": "drive", "sent": 0, "mb": 0.0, "error": "Google Drive is full."}
    relay_download(env, {"kinds": ["loras"], "to": "drive"})
    view = env.ui.relay.download_view(KEY)
    assert view["state"] == "failed" and view["error"] == "Google Drive is full."
    for body in ({"kinds": ["logs"], "to": "drive"}, {"kinds": ["best"], "to": "cloud"},
                 {"kinds": ["best"], "to": None}, {"to": "drive"}):
        with pytest.raises(security.ApiError) as refused:
            relay_download(env, body)
        assert refused.value.status == 400, body


def test_an_upload_to_drive_shows_on_the_run_and_holds_no_copy_to_this_pc_up(env):
    env.fleet.busy = True
    env.fleet.going = [{"run": KEY + "#drive", "of": KEY, "to": "drive", "state": "going", "kinds": ["loras"],
                        "files_done": 1, "files_total": 4, "updated": 1.0}]
    view = env.ui.relay.download_view(KEY)
    assert view["state"] == "running" and view["to"] == "drive" and view["files_total"] == 4
    assert relay_download(env, {"kinds": ["logs"]})["started"] is True
    env.fleet.going = [{"run": KEY, "state": "going", "kinds": ["logs"], "updated": 1.0}]
    assert relay_download(env, {"kinds": ["loras"], "to": "drive"})["started"] is True
    with pytest.raises(security.ApiError):
        relay_download(env, {"kinds": ["loras"], "to": "both"})
    env.fleet.going = [{"run": KEY + "#drive", "of": KEY, "to": "drive", "state": "going", "kinds": ["loras"],
                        "updated": 1.0}]
    with pytest.raises(security.ApiError) as refused:  # (another upload does wait for the one going)
        relay_download(env, {"kinds": ["loras"], "to": "drive"})
    assert refused.value.code == "busy"
    env.fleet.going.append({"run": KEY, "state": "going", "kinds": ["logs"], "updated": 2.0})
    with pytest.raises(security.ApiError):  # (and a copy waits for a copy)
        relay_download(env, {"kinds": ["logs"]})


def test_of_two_parts_the_failed_one_is_shown(env):
    env.fleet.going = [{"run": KEY, "state": "done", "kinds": ["best"], "updated": 5.0},
                       {"run": KEY + "#drive", "of": KEY, "to": "drive", "state": "failed", "kinds": ["best"],
                        "error": "Google Drive is full.", "updated": 4.0}]
    view = env.ui.relay.download_view(KEY)
    assert view["state"] == "failed" and view["to"] == "drive"


# ---------------------------------------------------------------- the same words as the Fleet


def test_the_kinds_and_destinations_are_the_fleets():
    assert remoterun.DRIVE_KINDS == tuple(rulz_fleet.DRIVE_KINDS)
    assert remoterun.DESTINATIONS == tuple(rulz_fleet.DESTINATIONS)
    assert rulz_fleet.DESTINATIONS == DESTINATIONS and tuple(rulz_fleet.DRIVE_KINDS) == DRIVE_KINDS


# ---------------------------------------------------------------- on the real Fleet


def test_the_routes_work_on_the_real_fleet(tmp_path, monkeypatch, google):
    monkeypatch.setattr(rd, "CONFIG", tmp_path / "home" / "google_drive.json")
    world = World(tmp_path, 1)
    assert str(world.fleet.home).startswith(str(tmp_path))  # (never the real ~/.rulz_vast)
    drive = rd.Drive(google=google.google, sleep=lambda s: None)
    assert drive.path.is_relative_to(tmp_path)
    world.fleet._drive = drive
    hooks = api.Hooks(job=JobState(job_file=tmp_path / "j.json"), history_root=lambda: tmp_path,
                      fleet=lambda: world.fleet)
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path, names=set())
    env = SimpleNamespace(client=TestClient(app, base_url=BASE, client=HERE), drive=drive, google=google,
                          head={security.TOKEN_HEADER: ui.tokens.issue()})

    refused = send(env, "PUT", "/fleet/downloads", {"to": {"loras": "drive"}})
    assert refused.status_code == 409 and "not connected" in refused.json()["message"], refused.text
    make_ready(env)
    r = send(env, "PUT", "/fleet/downloads", {"to": {"loras": "drive", "best": "both"}})
    assert r.status_code == 200, r.text
    assert r.json()["to"] == {"samples": "pc", "maps": "pc", "best": "both", "loras": "drive", "states": "pc"}
    assert r.json()["destinations"] == DESTINATIONS and r.json()["drive_kinds"] == list(DRIVE_KINDS)
    assert send(env, "PUT", "/fleet/downloads", {"to": {"logs": "drive"}}).status_code == 409

    used = no_secret(env, send(env, "DELETE", "/fleet/drive"))
    assert used.status_code == 409 and used.json()["uses"] == [{"run": None, "job": "", "kinds": ["best", "loras"]}]
    done = send(env, "DELETE", "/fleet/drive", {"reset": True})
    assert done.status_code == 200 and done.json()["state"] == "off", done.text
    assert set(get(env, "/fleet/downloads").json()["to"].values()) == {"pc"}


def test_an_upload_pressed_on_this_page_holds_no_copy_to_this_pc_up(env):
    waiting = []
    env.ui.relay.spawn = waiting.append  # the workers do not begin yet
    assert relay_download(env, {"kinds": ["loras"], "to": "drive"})["started"] is True
    assert relay_download(env, {"kinds": ["logs"]})["started"] is True
    for body in ({"kinds": ["best"]}, {"kinds": ["best"], "to": "drive"}, {"kinds": ["best"], "to": "both"}):
        with pytest.raises(security.ApiError) as refused:
            relay_download(env, body)
        assert refused.value.code == "busy"
    waiting[1]()  # the copy ends first and leaves the upload's own state alone
    assert env.ui.relay.download_view(KEY)["to"] == "drive" and env.ui.relay.download_view(KEY)["state"] == "starting"
    waiting[0]()
    assert env.ui.relay.download_view(KEY)["state"] == "done"
    assert relay_download(env, {"kinds": ["best"], "to": "both"})["started"] is True
