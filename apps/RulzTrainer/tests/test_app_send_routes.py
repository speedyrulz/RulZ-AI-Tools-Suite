"""Phase 6, slice S4: /api/v1/sends/* (rulztrainer/app/sendroutes.py): Send to vast.ai from the new UI's Train page.

The SendManager is the real rulz_send.SendManager over test_vast_send's World (a fake vast.ai market, fake instances
answering the agent, fake file transfers, a Fleet over them and a clock; its folder in tmp_path, never ~/.rulz_vast).
Nothing here rents, starts, stops or destroys anything real, touches the network or uses a GPU. Checked: the local-only
routes refuse a proxied or remote browser before anything happens, rent-and-send and destroy-after-run are this PC's
only, the origin rule (a send made from another device can never be upgraded to destroy), the uploads confirm and its
hash, start-key idempotency (also after a restart, and for an uncertain rent), the progress of the state machine with
its run link, and that no API key or Hugging Face token reaches an answer."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "vast"))

import rulz_market as mk  # noqa: E402
from rulz_market import MarketError  # noqa: E402
from test_vast_market import offer_row  # noqa: E402
import rulz_send as send_module  # noqa: E402
from test_vast_send import World  # noqa: E402

from rulztrainer.app import api, security, sendroutes, vastroutes  # noqa: E402
from rulztrainer.app.state import Hooks  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
FAR = ("192.168.1.5", 50000)
SECRET = "0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c4b5a69788796a5b4c3d2e1f0"  # looks like a vast.ai key
HF_SECRET = "hf_ZZsentinelTokenValue1234567890abcdEFGH"
LOCAL_ONLY = {("POST", "/api/v1/sends/start"), ("POST", "/api/v1/sends/rent"),
              ("POST", "/api/v1/sends/{sid}/after/destroy"), ("POST", "/api/v1/sends/hf/login"),
              ("POST", "/api/v1/sends/hf/buckets")}


# ---------------------------------------------------------------- fakes


class Watch:
    def __init__(self):
        self.requests = 0

    def snapshot(self):
        return {"account": {"credit": 10.0, "burn": {"per_hour": 0.5}}, "error": "", "at": 1.0, "key": True}

    def request(self):
        self.requests += 1


class HF:
    """rulz_files' bucket functions without Hugging Face."""

    def __init__(self):
        self.logins, self.created, self.exists = [], [], {"me/models"}

    def hf_token(self):
        return HF_SECRET

    def bucket_state(self, bucket):
        return {"id": bucket, "exists": bucket in self.exists, "private": True, "error": None}

    def buckets(self):
        return [{"id": b, "private": True} for b in sorted(self.exists)]

    def hf_login(self, token):
        self.logins.append(token)
        return {"ok": True, "user": "me"}

    def create_bucket(self, bucket, private=True):
        self.created.append(bucket)
        self.exists.add(bucket)
        return {"id": bucket, "private": private}


class Draft:
    def __init__(self, config, job="t1"):
        self.config, self.job, self.rev, self.run_as = config, job, 3, {"mode": "one", "seeds": ""}

    def run_set_config_checked(self, ident, rev):
        if ident != "d1" or rev != self.rev:
            return 409, {"id": "d1", "rev": self.rev}
        cfg = SimpleNamespace(to_dict=lambda: dict(self.config), job_name=self.job)
        return 200, (cfg, [], dict(self.run_as))


class App:
    """The send routes (and vastroutes' offer cache) on a FastAPI app of their own, over a World."""

    def __init__(self, tmp_path, monkeypatch, world=None, *, instance=None, send=True):
        monkeypatch.setattr(security, "LOCAL_ONLY_ROUTES", [])
        self.w = world or World(tmp_path)
        self.hf = HF()
        self.watch = Watch()
        self.model = self.w.root / "models" / "mine.safetensors"
        self.model.parent.mkdir(parents=True, exist_ok=True)
        if not self.model.exists():
            self.model.write_bytes(b"m" * 64)
        self.draft = Draft(self.w.config(transformer_file=str(self.model), model_arch="krea2"))
        hooks = Hooks(instance=(lambda: instance) if instance else (lambda: None), fleet=lambda: self.w.fleet,
                      app_root=self.w.root)
        self.hooks = sendroutes.SendHooks(manager=lambda: self.w.mgr, market=lambda: self.w.market,
                                          has_key=lambda: True, watch=self.watch, files=lambda: self.hf,
                                          hf_signed_in=lambda: bool(self.hf.hf_token()),
                                          refresh_zips=lambda cfg: [], version="4.101.0",
                                          now=self.w.clock) if send else None
        self.offers = vastroutes.OfferCache(self.w.clock)
        self.ui = SimpleNamespace(hooks=hooks, draft=lambda: self.draft, vast_state={"offers": self.offers})
        app = FastAPI()
        app.add_exception_handler(security.ApiError, api.api_error_handler)
        router = APIRouter(prefix="/api/v1")
        sendroutes.register(router, self.ui, json_body=api.json_body, no_store=api.NO_STORE, send=self.hooks)
        app.include_router(router)
        self.app = app
        self.registered = list(security.LOCAL_ONLY_ROUTES)
        self.client = TestClient(app, base_url=BASE, client=HERE)
        self.far = TestClient(app, base_url=BASE, client=FAR)

    def restart(self, tmp_path, monkeypatch):
        """The app restarts: a new manager over the same files, new routes (their memory is gone)."""
        self.w.restart()
        return App(tmp_path, monkeypatch, world=self.w)

    def offer(self, i=100, price=0.9):
        o = mk.parse_offer(offer_row(i, dph_total=price, num_gpus=1), "ask")
        self.offers.put([o], mk.clean_filters({**mk.default_filters(), "disk": 200}), None)
        return o


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    return App(tmp_path, monkeypatch)


def key(n=1):
    return f"send-press-{n:04d}"


def preview(a, target=None, client=None):
    body = {"id": "d1", "rev": a.draft.rev, **({"target": target} if target else {})}
    r = (client or a.client).post("/api/v1/sends/preview", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def send_body(p, n=1, **kw):
    body = {"confirm": True, "start_key": key(n), "preview": p["preview"], "uploads_hash": p["uploads_hash"],
            "confirm_uploads": True, "target": {"kind": "instance", "id": 1}, "choices": {"f0": "upload"},
            "after": "stop", "idle_minutes": 60}
    body.update(kw)
    return body


def no_secret(*answers):
    for a in answers:
        text = a if isinstance(a, str) else json.dumps(a)
        assert SECRET not in text and HF_SECRET not in text, text[:400]


# ---------------------------------------------------------------- local only and mounting


def test_every_local_only_route_refuses_a_proxied_or_remote_browser_first(app):
    assert set(app.registered) == LOCAL_ONLY
    for method, path in app.registered:
        url = path.replace("{sid}", "abc123")
        for h in security.PROXY_HEADERS:
            r = app.client.request(method, url, json={"confirm": True, "token": HF_SECRET}, headers={h: "100.64.0.9"})
            assert r.status_code == 403 and r.json()["error"] == "local_only", (method, path, h)
        r = app.far.request(method, url, json={"confirm": True, "token": HF_SECRET})
        assert r.status_code == 403 and r.json()["error"] == "local_only", (method, path)
    assert app.hf.logins == [] and app.hf.created == [] and app.w.market.calls == []
    assert app.w.mgr.sends() == []


def test_nothing_is_mounted_on_an_instance(tmp_path, monkeypatch):
    a = App(tmp_path, monkeypatch, instance={"id": 9})
    assert a.registered == []
    assert a.client.get("/api/v1/sends").status_code == 404
    assert a.client.post("/api/v1/sends/preview", json={}).status_code == 404


def test_without_the_services_the_list_says_so_and_actions_answer_503(tmp_path, monkeypatch):
    a = App(tmp_path, monkeypatch, send=False)
    assert a.client.get("/api/v1/sends").json()["available"] is False
    assert a.client.post("/api/v1/sends/preview", json={"id": "d1", "rev": 3}).status_code == 503


# ---------------------------------------------------------------- preview


def test_preview_lists_what_goes_up_with_sizes_choices_after_and_cost(app):
    p = preview(app, {"kind": "instance", "id": 1})
    assert p["job"] == "t1" and p["needs_confirm"] is True and len(p["uploads_hash"]) == 64
    assert [d["name"] for d in p["datasets"]] == ["anna"] and p["datasets"][0]["bytes"] > 0
    assert p["datasets"][0]["path"].endswith("anna")
    f = p["files"][0]
    assert f["key"] == "f0" and f["bytes"] == 64 and f["default"] is None
    assert [o["key"] for o in f["options"]] == ["upload", "bucket"]
    assert p["target"]["id"] == 1 and p["target"]["selectable"] is True
    assert {o["key"]: o["available"] for o in p["after"]["options"]} == {"stop": True, "destroy": False,
                                                                           "leave": True}
    assert p["after"]["default"] == "leave"  # (an instance this app did not rent: vastui.after_default)
    # the note tells what the after-run download takes: the Fleet's newest-state rule for a plain run (a live test
    # found state_000040 downloaded while the old note said resume states were not)
    assert "with the newest resume state" in p["after"]["note"] and "not downloaded" not in p["after"]["note"]
    fleet = app.w.mgr.fleet
    assert fleet.states_mode({"config": {}, "instance": 1}, {"download": {}}) == "end"
    assert fleet.states_mode({"config": {"race": True}, "instance": 1}, {"download": {}}) == "off"
    assert fleet.states_mode({"config": {}, "instance": 1}, {"download": {"states": "off"}}) == "off"
    assert p["cost"]["credit"] == 10.0 and p["cost"]["adds_per_hour"] == 0.0  # (it runs already)
    assert p["bucket"]["signed_in"] is True
    no_secret(p)


def test_a_preview_warns_when_the_instance_is_too_old_for_ignored_areas(app):
    """A dataset with painted photos to an instance whose Trainer does not know them: it would train the painted parts
    without a word. Nothing is said without masks, for a Trainer that knows them, or for a new rental."""
    app.offer(100)
    here, rent = {"kind": "instance", "id": 1}, {"kind": "rent", "offer_id": 100}
    machine = app.w.machines["1"]

    def warned(target, knows):
        machine.ignore_masks = knows
        app.w.fleet.add_instance(1)
        app.w.tick()
        return [t for t in preview(app, target)["warnings"] if "ignored areas" in t]

    assert warned(here, False) == []  # (no masks in the dataset)
    ds = Path(app.w.dataset())
    (ds / "ignore_masks").mkdir()
    (ds / "ignore_masks" / "a.png.mask").write_bytes(b"mask")
    said = warned(here, False)
    assert len(said) == 1 and "too old" in said[0] and "update" in said[0]
    assert warned(rent, False) == [] and warned(None, False) == [] and warned(here, True) == []


def test_a_seeds_run_set_and_a_stale_draft_are_refused(app):
    app.draft.run_as = {"mode": "seeds", "seeds": "1 2"}
    r = app.client.post("/api/v1/sends/preview", json={"id": "d1", "rev": 3})
    assert r.status_code == 409 and r.json()["error"] == "seeds"
    app.draft.run_as = {"mode": "one"}
    r = app.client.post("/api/v1/sends/preview", json={"id": "d1", "rev": 2})
    assert r.status_code == 409 and r.json()["error"] == "changed"


def test_targets_mark_starting_and_renting_as_this_pc_only(app):
    app.w.market.rows[2] = {**app.w.market.rows[1], "id": 2, "status": "exited", "actual_status": "exited",
                            "billing": False}
    near = app.client.get("/api/v1/sends/targets").json()
    far = app.far.get("/api/v1/sends/targets").json()
    by = {i["id"]: i for i in near["instances"]}
    assert by[2]["needs_start"] and by[2]["selectable"] and by[2]["route"] == "/api/v1/sends/start"
    assert near["rent"]["available"] is True
    fby = {i["id"]: i for i in far["instances"]}
    assert fby[1]["selectable"] and not fby[2]["selectable"] and fby[2]["why"] == sendroutes.LOCAL_ONLY
    assert far["rent"]["available"] is False


# ---------------------------------------------------------------- the uploads confirm


def test_send_needs_the_uploads_confirmed_with_the_previews_hash(app):
    p = preview(app)
    r = app.client.post("/api/v1/sends", json=send_body(p, confirm_uploads=False))
    assert r.status_code == 409 and r.json()["error"] == "confirm_uploads"
    r = app.client.post("/api/v1/sends", json=send_body(p, 2, uploads_hash="0" * 64))
    assert r.status_code == 409 and r.json()["error"] == "changed"
    assert app.w.mgr.sends() == []
    r = app.client.post("/api/v1/sends", json=send_body(p, 3))
    assert r.status_code == 200, r.text
    assert r.json()["state"] == "sent" and r.json()["send"]["job"] == "t1"


def test_a_file_that_changed_after_the_preview_is_refused(app):
    p = preview(app)
    app.model.write_bytes(b"m" * 128)
    r = app.client.post("/api/v1/sends", json=send_body(p))
    assert r.status_code == 409 and r.json()["error"] == "changed"
    assert app.w.mgr.sends() == []


def test_every_model_file_needs_a_choice_and_a_bucket_is_read_again(app):
    p = preview(app)
    r = app.client.post("/api/v1/sends", json=send_body(p, choices={}))
    assert r.status_code == 409 and r.json()["error"] == "choose"
    r = app.client.post("/api/v1/sends", json=send_body(p, 2, choices={"f9": "upload"}))
    assert r.status_code == 400
    r = app.client.post("/api/v1/sends", json=send_body(p, 3, choices={"f0": "bucket"}, bucket="me/models"))
    assert r.status_code == 409 and r.json()["error"] == "confirm_bucket"
    r = app.client.post("/api/v1/sends", json=send_body(p, 4, choices={"f0": "bucket"}, bucket="me/gone",
                                                       bucket_confirmed=True))
    assert r.status_code == 409 and r.json()["error"] == "bucket"
    r = app.client.post("/api/v1/sends", json=send_body(p, 5, choices={"f0": "bucket"}, bucket="me/models",
                                                       bucket_confirmed=True))
    assert r.status_code == 200, r.text
    raw = app.w.mgr._raw(r.json()["send"]["id"])
    assert raw["choices"][str(app.model)] == {"how": "bucket", "bucket": "me/models"}


# ---------------------------------------------------------------- start keys


def test_a_repeat_of_the_start_key_gets_the_first_answer_and_sends_once(app, tmp_path, monkeypatch):
    p = preview(app)
    first = app.client.post("/api/v1/sends", json=send_body(p))
    assert first.status_code == 200 and first.json()["repeat"] is False
    again = app.client.post("/api/v1/sends", json=send_body(p))
    assert again.status_code == 200 and again.json()["repeat"] is True
    assert again.json()["send"]["id"] == first.json()["send"]["id"]
    other = app.client.post("/api/v1/sends", json=send_body(p, after="leave"))
    assert other.status_code == 409 and other.json()["error"] == "start_key_reused"
    b = app.restart(tmp_path, monkeypatch)  # (the preview is gone too: the file answers first)
    after = b.client.post("/api/v1/sends", json=send_body(p))
    assert after.status_code == 200 and after.json()["repeat"] is True
    assert after.json()["send"]["id"] == first.json()["send"]["id"]
    assert len(b.w.mgr.sends()) == 1


def test_a_press_that_began_and_never_answered_is_found_by_its_press_id_or_never_sent_again(app, tmp_path,
                                                                                              monkeypatch):
    p = preview(app)
    keys = sendroutes.SendKeys(lambda: app.w.mgr.home, app.w.clock)
    body = send_body(p)
    fp = vastroutes.fingerprint("send", "send", body["preview"], body["uploads_hash"], body["choices"], None,
                                "stop", 60, None, body["target"], None, None, None, None)
    khash = vastroutes.key_hash("send:" + key(1))
    keys.begin(khash, fp, {"local": True, "job": "t1", "press": sendroutes.press_id(khash)})  # the app died here
    r = app.client.post("/api/v1/sends", json=body)
    assert r.status_code == 502 and r.json()["state"] == "unknown" and app.w.mgr.sends() == []
    # the send was made just before the crash: found by the press id it carries, its origin recorded from the press
    made = app.w.create("t1", instance=1, choices={str(app.model): {"how": "upload"}},
                        press=sendroutes.press_id(khash))
    b = app.restart(tmp_path, monkeypatch)
    r = b.client.post("/api/v1/sends", json=body)
    assert r.status_code == 200 and r.json()["send"]["id"] == made["id"] and r.json()["send"]["origin"] == "this_pc"
    assert len(b.w.mgr.sends()) == 1


# ---------------------------------------------------------------- rent and start (this PC only)


def test_rent_and_send_rents_the_servers_copy_once_also_after_a_restart(app, tmp_path, monkeypatch):
    app.offer(100, 0.9)
    p = preview(app, {"kind": "rent", "offer_id": 100})
    assert p["target"]["price_per_hour"] == 0.9 and p["cost"]["adds_per_hour"] == 0.9
    body = send_body(p, target={"kind": "rent", "offer_id": 100}, price=0.95)
    r = app.client.post("/api/v1/sends/rent", json=body)
    assert r.status_code == 409 and r.json()["error"] == "price_changed" and app.w.market.of("rent") == []
    body = send_body(p, 2, target={"kind": "rent", "offer_id": 100}, price=0.9, after="destroy")
    r = app.client.post("/api/v1/sends/rent", json=body)
    assert r.status_code == 200, r.text
    send = r.json()["send"]
    assert send["rented"] and send["origin"] == "this_pc" and send["after"] == "destroy"
    assert len(app.w.market.of("rent")) == 1
    assert app.client.post("/api/v1/sends/rent", json=body).json()["repeat"] is True
    b = app.restart(tmp_path, monkeypatch)
    assert b.client.post("/api/v1/sends/rent", json=body).json()["repeat"] is True
    assert len(b.w.market.of("rent")) == 1
    q = preview(app, {"kind": "rent", "offer_id": 100})  # (p acted once: the send took it)
    r = app.client.post("/api/v1/sends/rent", json=send_body(q, 3, target={"kind": "rent", "offer_id": 7},
                                                             price=0.9))
    assert r.status_code == 409 and r.json()["error"] == "search_again"


def test_an_uncertain_rent_is_202_pending_and_is_never_sent_twice(app):
    app.offer(100, 0.9)
    p = preview(app, {"kind": "rent", "offer_id": 100})
    app.w.market.rent_error = MarketError("no clear answer", "pending", False, label="rulz-trainer-abcdef01")
    body = send_body(p, target={"kind": "rent", "offer_id": 100}, price=0.9)
    r = app.client.post("/api/v1/sends/rent", json=body)
    assert r.status_code == 202 and r.json()["state"] == "pending", r.text
    assert r.json()["send"]["state"] == "waiting"
    app.w.market.rent_error = None
    again = app.client.post("/api/v1/sends/rent", json=body)
    assert again.status_code == 202 and again.json()["repeat"] is True
    assert len(app.w.market.of("rent")) == 1


def test_a_definite_refusal_drops_the_press_so_it_may_try_again(app):
    app.offer(100, 0.9)
    p = preview(app, {"kind": "rent", "offer_id": 100})
    app.w.market.rent_error = MarketError("The price rose.", "price", True, new_price=1.2)
    body = send_body(p, target={"kind": "rent", "offer_id": 100}, price=0.9)
    r = app.client.post("/api/v1/sends/rent", json=body)
    assert r.status_code == 409 and r.json()["new_price"] == 1.2 and app.w.mgr.sends() == []
    app.w.market.rent_error = None
    assert app.client.post("/api/v1/sends/rent", json=body).status_code == 200


def test_a_stopped_instance_is_started_only_from_this_pc_and_only_at_the_shown_price(app):
    app.w.market.rows[1].update(status="exited", actual_status="exited", billing=False)
    p = preview(app)
    r = app.far.post("/api/v1/sends", json=send_body(p))
    assert r.status_code == 403 and r.json()["error"] == "local_only"
    r = app.client.post("/api/v1/sends", json=send_body(p, 2))
    assert r.status_code == 403  # (any device's route never starts one)
    r = app.client.post("/api/v1/sends/start", json=send_body(p, 3, shown={"status": "exited", "dph_total": 0.5}))
    assert r.status_code == 409 and r.json()["error"] == "changed" and app.w.market.of("start") == []
    r = app.client.post("/api/v1/sends/start", json=send_body(p, 4, shown={"status": "exited", "dph_total": 0.8}))
    assert r.status_code == 200, r.text
    assert app.w.market.of("start") == [("start", 1)]


# ---------------------------------------------------------------- after the run: the origin rule


def test_destroy_after_the_run_is_refused_from_another_device(app):
    p = preview(app, client=app.far)
    r = app.far.post("/api/v1/sends", json=send_body(p, after="destroy"))
    assert r.status_code == 403 and r.json()["error"] == "local_only" and app.w.mgr.sends() == []


def test_a_send_made_from_another_device_can_never_be_upgraded_to_destroy(app):
    # an instance this app rented, so only the origin keeps destroy away
    app.w.market.rows[1]["ours"] = True
    app.w.market.rented.append({"id": 1, "label": "label-1"})
    p = preview(app, client=app.far)
    r = app.far.post("/api/v1/sends", json=send_body(p))
    assert r.status_code == 200, r.text
    sid = r.json()["send"]["id"]
    app.w.mgr._mut(sid, lambda s: s.update(rented=True))  # (as if this app had rented it for the send)
    view = app.client.get(f"/api/v1/sends/{sid}").json()["send"]
    assert view["origin"] == "other_device" and view["actions"]["destroy"] is False
    assert view["destroy_why"] == sendroutes.DESTROY_WHY_ORIGIN
    r = app.client.post(f"/api/v1/sends/{sid}/after/destroy", json={"confirm": True})
    assert r.status_code == 403 and r.json()["error"] == "origin"
    r = app.far.post(f"/api/v1/sends/{sid}/after", json={"after": "destroy"})
    assert r.status_code == 400
    assert app.w.mgr.get(sid)["after"] == "stop"
    r = app.far.post(f"/api/v1/sends/{sid}/after", json={"after": "leave"})  # (milder: any device)
    assert r.status_code == 200 and r.json()["send"]["after"] == "leave"


def test_a_send_made_on_this_pc_may_be_set_to_destroy_from_this_pc_only(app):
    app.offer(100, 0.9)
    p = preview(app, {"kind": "rent", "offer_id": 100})
    r = app.client.post("/api/v1/sends/rent", json=send_body(p, target={"kind": "rent", "offer_id": 100},
                                                             price=0.9))
    sid = r.json()["send"]["id"]
    assert r.json()["send"]["actions"]["destroy"] is True
    far = app.far.get(f"/api/v1/sends/{sid}").json()["send"]
    assert far["actions"]["destroy"] is False and far["destroy_why"] == sendroutes.LOCAL_ONLY
    r = app.client.post(f"/api/v1/sends/{sid}/after/destroy", json={"confirm": True})
    assert r.status_code == 200 and r.json()["send"]["after"] == "destroy"


def test_a_send_of_unknown_origin_counts_as_another_devices(app):
    made = app.w.create("t9", instance=1, choices={str(app.model): {"how": "upload"}})  # (the classic page's)
    app.w.mgr._mut(made["id"], lambda s: s.update(rented=True))
    view = app.client.get(f"/api/v1/sends/{made['id']}").json()["send"]
    assert view["origin"] == "unknown" and view["actions"]["destroy"] is False
    r = app.client.post(f"/api/v1/sends/{made['id']}/after/destroy", json={"confirm": True})
    assert r.status_code == 403


# ---------------------------------------------------------------- progress, cancel, redaction


def test_progress_follows_the_state_machine_and_links_the_run(app):
    p = preview(app)
    sid = app.client.post("/api/v1/sends", json=send_body(p)).json()["send"]["id"]
    view = app.client.get(f"/api/v1/sends/{sid}").json()["send"]
    assert [s["key"] for s in view["steps"]] == ["rent", "boot", "reach", "setup", "update", "files", "datasets",
                                                 "check", "queue", "run", "download", "after"]
    states = {s["key"]: s["state"] for s in view["steps"]}
    assert states["rent"] == "skipped" and states["update"] == "skipped" and states["boot"] == "going"
    assert view["actions"]["cancel"] is True and view["run_id"] is None
    app.w.until(lambda: app.w.view(sid)["run"] is not None)
    view = app.client.get(f"/api/v1/sends/{sid}").json()["send"]
    assert view["run_id"] and view["run_id"].startswith("fleet:")
    assert view["actions"]["cancel"] is False
    listing = app.client.get("/api/v1/sends").json()
    assert listing["available"] and listing["sends"][0]["id"] == sid
    end = app.w.run_to_end(sid)
    assert end["state"] in ("done", "failed")
    assert app.client.get(f"/api/v1/sends/{sid}").json()["send"]["actions"]["dismiss"] is True


def test_cancel_works_from_any_device_until_the_run_is_queued(app):
    p = preview(app)
    sid = app.far.post("/api/v1/sends", json=send_body(p)).json()["send"]["id"]
    r = app.far.post(f"/api/v1/sends/{sid}/cancel", json={"confirm": True, "instance_action": "keep"})
    assert r.status_code == 200 and r.json()["send"]["state"] == "cancelled"
    r = app.far.post(f"/api/v1/sends/{sid}/cancel", json={"confirm": True})
    assert r.status_code == 409
    assert app.client.post(f"/api/v1/sends/{sid}/dismiss").status_code == 200
    assert app.client.get(f"/api/v1/sends/{sid}").status_code == 404
    assert app.client.get("/api/v1/sends/..%2F..").status_code == 404


def test_no_key_or_token_reaches_an_answer(app, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", HF_SECRET)
    p = preview(app)
    sid = app.client.post("/api/v1/sends", json=send_body(p)).json()["send"]["id"]
    leak = f"GET https://console.vast.ai/api/v0/instances/?api_key={SECRET} failed"
    app.w.mgr._mut(sid, lambda s: (s.update(error=leak, result=f"token={HF_SECRET}"),
                                   s["warnings"].update(x=f"Bearer {HF_SECRET}"),
                                   s["steps"]["boot"].update(text=leak)))
    answers = [app.client.get("/api/v1/sends").json(), app.client.get(f"/api/v1/sends/{sid}").json(),
               app.client.get("/api/v1/sends/hf/state?buckets=1").json(), p]
    login = app.client.post("/api/v1/sends/hf/login", json={"token": HF_SECRET})
    assert login.status_code == 200 and login.json() == {"signed_in": True, "user": "me"}
    assert app.hf.logins == [HF_SECRET]
    answers.append(login.json())
    no_secret(*answers)
    state = app.client.get("/api/v1/sends/hf/state").json()
    assert state["signed_in"] is True and "token" not in json.dumps(state).lower().replace("signed_in", "")


def test_bucket_check_and_create(app):
    r = app.client.post("/api/v1/sends/hf/bucket", json={"bucket": "me/new", "save_default": True})
    assert r.status_code == 200 and r.json()["exists"] is False
    r = app.client.post("/api/v1/sends/hf/buckets", json={"bucket": "me/new"})
    assert r.status_code == 400
    r = app.client.post("/api/v1/sends/hf/buckets", json={"bucket": "me/new", "confirm": True})
    assert r.status_code == 200 and app.hf.created == ["me/new"]
    assert app.client.post("/api/v1/sends/hf/bucket", json={"bucket": "bad name"}).status_code == 400


def test_the_body_refusals_hold_for_a_proxied_request_from_this_machine(app):
    proxied = {"x-forwarded-for": "100.64.0.9"}
    p = preview(app)
    r = app.client.post("/api/v1/sends", json=send_body(p, after="destroy"), headers=proxied)
    assert r.status_code == 403 and r.json()["error"] == "local_only"
    app.w.market.rows[1].update(status="exited", actual_status="exited", billing=False)
    r = app.client.post("/api/v1/sends", json=send_body(p, 2), headers=proxied)
    assert r.status_code == 403 and r.json()["error"] == "local_only"
    assert app.w.mgr.sends() == [] and app.w.market.of("start") == []
    far = app.client.post("/api/v1/sends/preview", json={"id": "d1", "rev": 3}, headers=proxied).json()
    assert {o["key"]: o["available"] for o in far["after"]["options"]}["destroy"] is False


def test_a_model_link_and_a_zip_dataset_are_shown_by_their_source_only():
    plan = SimpleNamespace(
        datasets=[{"path": "", "name": "elena", "kind": "hf_zip", "files": 0, "bytes": 5000,
                   "source": {"repo_type": "dataset", "repo_id": "me/sets", "path": "elena.zip", "commit": "abc",
                              "sha256": "f" * 64, "size": 5000, "password": HF_SECRET}}],
        files=[{"keys": ["transformer_link"], "path": f"https://huggingface.co/me/m/resolve/main/m.safetensors?token="
                                                      f"{HF_SECRET}", "name": "m.safetensors", "bytes": 9, "kind": "link",
                "standard": None, "dest": "models/sent/aaaaaaaaaaaa/m.safetensors",
                "source": {"kind": "hf", "name": "m.safetensors", "size": 9, "repo_id": "me/m", "commit": "c1",
                           "link": f"https://x/?token={HF_SECRET}", "token": HF_SECRET}}],
        changes=[], blockers=[], notes=[f"see https://x.test/?token={HF_SECRET}"], links={})
    view = sendroutes.plan_view(plan)
    no_secret(view)
    assert view["files"][0]["path"] is None and view["files"][0]["source"]["repo_id"] == "me/m"
    assert view["files"][0]["options"] == [{"key": "link", "label": sendroutes.HOW_LABELS["link"]}]
    assert view["datasets"][0]["source"]["repo_id"] == "me/sets" and "password" not in view["datasets"][0]["source"]
    assert view["datasets_upload_bytes"] == 0 and view["datasets_disk_bytes"] == 10000


def test_a_send_error_after_the_send_was_saved_is_never_answered_as_nothing_sent(app, monkeypatch):
    p = preview(app)
    real = app.w.mgr.create

    def create(*a, **kw):
        real(*a, **kw)
        raise send_module.SendError("The sends file could not be written.")

    monkeypatch.setattr(app.w.mgr, "create", create)
    r = app.client.post("/api/v1/sends", json=send_body(p))
    assert r.status_code == 409 and r.json()["state"] == "uncertain" and r.json()["send"]["job"] == "t1"
    again = app.client.post("/api/v1/sends", json=send_body(p))
    assert again.json()["repeat"] is True and len(app.w.mgr.sends()) == 1


def test_the_rent_preview_warns_of_a_disk_too_small_and_lists_this_pcs_warnings(app):
    seen = []
    app.hooks.rent_warnings = lambda o, disk, bid, need, models: (seen.append((disk, need)), ["The disk is small."])[1]
    app.hooks.warnings = lambda cfg: ["2 images have no caption."]
    app.offer(100, 0.9)
    p = preview(app, {"kind": "rent", "offer_id": 100})
    assert p["target"]["warnings"] == ["The disk is small."] and seen[0][0] == 200 and seen[0][1] > 64
    assert p["warnings"] == ["2 images have no caption."]


# ---------------------------------------------------------------- review fixes (Codex, round 1)


def test_a_same_size_file_swapped_after_the_preview_is_caught_at_the_confirm(app):
    import os

    p = preview(app)
    pic = app.w.root / "sets" / "anna" / "0.png"
    data = pic.read_bytes()
    pic.write_bytes(bytes(reversed(data)) if data != data[::-1] else b"X" * len(data))
    st = pic.stat()
    os.utime(pic, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    r = app.client.post("/api/v1/sends", json=send_body(p))
    assert r.status_code == 409 and r.json()["error"] == "changed", r.text
    assert app.w.mgr.sends() == []


def test_a_same_size_model_file_swapped_after_the_preview_is_caught(app):
    import os

    p = preview(app)
    app.model.write_bytes(b"n" * 64)
    st = app.model.stat()
    os.utime(app.model, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    r = app.client.post("/api/v1/sends", json=send_body(p))
    assert r.status_code == 409 and r.json()["error"] == "changed", r.text


def test_a_recovered_press_never_stamps_its_origin_on_a_send_it_cannot_prove_is_its_own(app, tmp_path, monkeypatch):
    p = preview(app)
    body = send_body(p)
    khash = vastroutes.key_hash("send:" + key(1))
    fp = vastroutes.fingerprint("send", "send", body["preview"], body["uploads_hash"], body["choices"], None,
                                "stop", 60, None, body["target"], None, None, None, None)
    sendroutes.SendKeys(lambda: app.w.mgr.home, app.w.clock).begin(
        khash, fp, {"local": True, "job": "t1", "press": sendroutes.press_id(khash)})
    other = app.w.create("t1", instance=1, choices={str(app.model): {"how": "upload"}})  # another page's send
    b = app.restart(tmp_path, monkeypatch)
    r = b.client.post("/api/v1/sends", json=body)
    assert r.status_code == 502 and r.json()["state"] == "unknown"
    assert b.client.get(f"/api/v1/sends/{other['id']}").json()["send"]["origin"] == "unknown"


def test_create_uses_the_link_sources_the_preview_pinned(app, monkeypatch):
    import rulz_plan

    p = preview(app)

    def moved(config):
        raise AssertionError("a link was checked again after the confirm")

    monkeypatch.setattr(rulz_plan, "check_links", moved)
    r = app.client.post("/api/v1/sends", json=send_body(p))
    assert r.status_code == 200, r.text
    assert app.w.mgr._raw(r.json()["send"]["id"])["links"] == {}


def test_a_preview_acts_once_and_expires(app):
    p = preview(app)
    assert app.client.post("/api/v1/sends", json=send_body(p)).status_code == 200
    app.w.mgr.cancel(app.w.mgr.sends()[0]["id"])
    app.w.mgr.dismiss(app.w.mgr.sends()[0]["id"])
    r = app.client.post("/api/v1/sends", json=send_body(p, 2))  # a replay with a new key
    assert r.status_code == 409 and r.json()["error"] == "preview_gone"
    assert app.w.mgr.sends() == []
    q = preview(app)
    app.w.clock.t += sendroutes.PREVIEW_KEEP_FOR + 1
    r = app.client.post("/api/v1/sends", json=send_body(q, 3))
    assert r.status_code == 409 and r.json()["error"] == "preview_gone"


def test_the_upload_hash_holds_each_reference_member_and_each_folder_file(tmp_path):
    import os
    from types import SimpleNamespace

    ref = tmp_path / "face.png"
    ref.write_bytes(b"a" * 32)
    folder = tmp_path / "set"
    folder.mkdir()
    (folder / "1.png").write_bytes(b"b" * 16)
    plan = SimpleNamespace(files=[], datasets=[
        {"path": str(folder), "name": "set", "kind": "folder", "files": 1, "bytes": 16},
        {"path": "", "name": "refs_t1", "kind": "files", "bytes": 32,
         "files": [{"path": str(ref), "name": "face.png", "bytes": 32}]}])
    first = sendroutes.inventory_hash(plan)
    (folder / ".hidden").write_bytes(b"x")
    assert sendroutes.inventory_hash(plan) == first  # (hidden files are not sent, as rulz_plan's inventory)
    ref.write_bytes(b"c" * 32)
    st = ref.stat()
    os.utime(ref, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    second = sendroutes.inventory_hash(plan)
    assert second != first
    (folder / "1.png").rename(folder / "2.png")  # same bytes, other name: the dataset's totals do not change
    assert sendroutes.inventory_hash(plan) != second
