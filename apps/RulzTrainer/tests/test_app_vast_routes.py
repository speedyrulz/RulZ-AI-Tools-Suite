"""Phase 6, slice S2: /api/v1/vast/* (rulztrainer/app/vastroutes.py): the account, spend, instances, machine lists,
offers and rents of the new UI.

The Market is the real rulz_market.Market over test_vast_market's fake vast.ai opener (no network, no money, no GPU), its
folder in tmp_path (never ~/.rulz_vast); the shared machine list is a tmp file (RULZ_VAST_MACHINES_FILE); the account
watch, the send manager, the Fleet and the Test LoRAs tester are small fakes. Checked: every local-only route refuses a
proxied or remote browser before it does anything, nothing is mounted on an instance, a destroy is bound to a fresh
read, an uncertain rent is reconciled and never sent twice (also after a restart of the app), the fit-first offers and
the 15% marks, and that no API key reaches an answer."""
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

import rulz_machines  # noqa: E402
import rulz_market as mk  # noqa: E402
from test_vast_market import CURRENT_ENV, KEY, PUBKEY, Clock, Vast, inst_row, offer_row, template_row  # noqa: E402

from rulztrainer.app import api, guide, security, vastmodel, vastroutes  # noqa: E402
from rulztrainer.app.state import Hooks  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
FAR = ("192.168.1.5", 50000)
SECRET = "0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c4b5a69788796a5b4c3d2e1f0"  # looks like a vast.ai key
LOCAL_ONLY = {("POST", "/api/v1/vast/rent"), ("POST", "/api/v1/vast/instances/{iid}/start"),
              ("POST", "/api/v1/vast/instances/{iid}/destroy/check"), ("POST", "/api/v1/vast/instances/{iid}/destroy"),
              ("POST", "/api/v1/vast/ssh-key")}


# ---------------------------------------------------------------- fakes


class Watch:
    """vastui.AccountWatch: the snapshot is read from the Market on poll() (as the real one does)."""

    def __init__(self, market):
        self.market, self.requests, self.followed, self.dismissed = market, 0, [], []
        self.data = {"account": None, "error": "", "at": 0.0, "key": True}
        self.ledger = None

    def poll(self):
        self.polls = getattr(self, "polls", 0) + 1
        self.data = {"account": self.market.account(), "error": "", "at": 1.0, "key": True}
        return self.snapshot()

    def snapshot(self):
        return {**self.data, "alerts": [], "stopping": {}}

    def request(self):
        self.requests += 1

    def follow_stop(self, market, iid):
        self.followed.append(iid)

    def dismiss_alert(self, iid):
        self.dismissed.append(iid)


class Manager:
    def __init__(self):
        self.active, self.cleared, self.follows = [], [], []

    def sends(self, active=False):
        return list(self.active)

    def clear_stop(self, iid):
        self.cleared.append(iid)

    def follow_stop(self, iid):
        self.follows.append(iid)


class FakeFleet:
    def __init__(self):
        self.recs, self.lines, self.calls = [], [], []
        self.reboot_error = None
        self.clock = 1000.0
        self.members = None  # None: every id is in the Fleet
        self.snaps = None  # None: every instance looked at just now, no LoRA test running there

    def now(self):
        return self.clock

    def snapshots(self):
        if self.snaps is not None:
            return self.snaps
        return {str(i): {"ok": True, "polled": self.clock - 30, "tests_running": 0} for i in range(1, 1000)}

    def runs(self, instance=None, state=None, **_):
        return [r for r in self.recs if (instance is None or str(r.get("instance")) == str(instance))
                and (state is None or r.get("state") == state)]

    def instance(self, iid):
        if self.members is not None and int(iid) not in self.members:
            raise type("Refused", (Exception,), {})(f"Instance {iid} is not in the fleet (see instances).")
        return {"id": int(iid)}

    def overview(self):
        return {"instances": list(self.lines)}

    def reboot(self, iid, kill=False, force=False):
        self.calls.append(("reboot", iid, kill))
        if self.reboot_error:
            raise self.reboot_error
        return {"instance": iid, "state": "rebooting", "killed": None}

    def remove_instance(self, iid):
        self.calls.append(("remove", iid))

    def submit(self, iid, lane, mark, func):
        self.calls.append(("submit", iid, lane))
        func()
        return True

    def update_trainer(self, iid, discard=False):
        self.calls.append(("update", iid, discard))
        return {"state": "done", "to": {"version": "4.101.0"}, "restarted": True}

    def check_update(self, iid):
        return {"current": {"version": "4.99.0"}, "latest": {"version": "4.101.0"}, "behind": 3, "checkout": True}


class FakeTester:
    active_states = ("queued", "running", "stopping")

    def __init__(self):
        self.tests = []

    def list_tests(self, limit=300):
        return list(self.tests)


class Draft:
    def __init__(self, cfg):
        self.cfg = cfg

    def config(self):
        return self.cfg


class Ledger:
    def __init__(self, path):
        self.settings_file, self.home, self._settings = path, path.parent, {"daily_budget": 0.0, "low_hours": 0.0}

    def rows(self, since=None):
        return []

    def settings(self):
        from rulztrainer import ledger

        return ledger.load_settings(self.settings_file)


class App:
    """The routes on a FastAPI app of their own, as api.mount would add them (S1 wires them into api.py)."""

    def __init__(self, tmp_path, monkeypatch, *, vast=True, instance=None, market=None, fresh_offers=True):
        monkeypatch.setattr(security, "LOCAL_ONLY_ROUTES", [])
        self.home = tmp_path / "home"
        self.clock = Clock()
        if market is None:
            self.vast = Vast(self.home)
            ssh = tmp_path / "ssh"
            ssh.mkdir(exist_ok=True)
            (ssh / "id_ed25519.pub").write_text(PUBKEY + "\n", encoding="utf-8")
            api_ = mk.Api(opener=self.vast, key=KEY, sleep=self.clock.sleep)
            market = mk.Market(home=self.home, api=api_, now=self.clock.now, sleep=self.clock.sleep,
                               which=lambda n: "/bin/ssh", ssh_dir=ssh)
        else:
            self.vast = market.api._opener if hasattr(market.api, "_opener") else None
        self.market = market
        self.watch = Watch(market)
        self.manager = Manager()
        self.fleet = FakeFleet()
        self.tester = FakeTester()
        self.cfg = TrainConfig(model_arch="krea2")
        self.spawned = []
        hooks = Hooks(instance=(lambda: instance) if instance else (lambda: None), fleet=lambda: self.fleet,
                      tester=self.tester)
        self.hooks = vastroutes.VastHooks(market=lambda: self.market, has_key=lambda: True, watch=self.watch,
                                          manager=lambda: self.manager, rent_warnings=lambda *a: [],
                                          spawn=lambda fn: (self.spawned.append(fn), fn()),
                                          now=self.clock.now) if vast else None
        self.ui = SimpleNamespace(hooks=hooks, draft=lambda: Draft(self.cfg))
        app = FastAPI()
        app.add_exception_handler(security.ApiError, api.api_error_handler)
        router = APIRouter(prefix="/api/v1")
        vastroutes.register(router, self.ui, json_body=api.json_body, no_store=api.NO_STORE, vast=self.hooks)
        app.include_router(router)
        self.app = app
        self.registered = list(security.LOCAL_ONLY_ROUTES)
        self.client = TestClient(app, base_url=BASE, client=HERE)
        self.far = TestClient(app, base_url=BASE, client=FAR)

    def puts(self):
        return self.vast.of("PUT", r"/asks/") if self.vast else []


@pytest.fixture(autouse=True)
def machines_file(tmp_path, monkeypatch):
    monkeypatch.setenv(rulz_machines.ENV_NAME, str(tmp_path / "vast-machines.json"))
    monkeypatch.setattr(guide, "adapter_extra_gb", lambda cfg, overrides=None: 0.0)  # (no model on the meta device)


@pytest.fixture(autouse=True)
def no_presses_in_flight():
    vastroutes.RentKeys._inflight.clear()
    yield
    vastroutes.RentKeys._inflight.clear()


@pytest.fixture
def world(tmp_path, monkeypatch):
    return App(tmp_path, monkeypatch)


def a_key(n=1):
    return f"press-{n:04d}-abcdef"


def search(w, mode="all", **kw):
    r = w.client.post("/api/v1/vast/offers", json={"mode": mode, **kw})
    assert r.status_code == 200, r.text
    return r.json()


def rent(w, offer_id=100, price=0.5, key=None, client=None, **kw):
    body = {"confirm": True, "start_key": key or a_key(), "offer_id": offer_id, "price": price, "template": "builtin",
            "disk_gb": 200, **kw}
    return (client or w.client).post("/api/v1/vast/rent", json=body)


# ---------------------------------------------------------------- local-only and mounting


def test_every_local_only_route_refuses_a_proxied_or_remote_browser_first(world):
    assert set(world.registered) == LOCAL_ONLY
    for method, path in world.registered:
        url = path.replace("{iid}", "7")
        for client, headers in ((world.client, {h: "100.64.0.9"}) for h in security.PROXY_HEADERS):
            r = client.request(method, url, json={"confirm": True}, headers=headers)
            assert r.status_code == 403 and r.json()["error"] == "local_only", (method, path, headers)
        r = world.far.request(method, url, json={"confirm": True})
        assert r.status_code == 403 and r.json()["error"] == "local_only", (method, path)
    assert world.vast.calls == []  # refused before anything was asked of vast.ai


def test_the_routes_are_registered_for_the_security_walk_from_api_mount(tmp_path, monkeypatch):
    """The walk in test_app_security mounts with bare Hooks: each route must refuse with local_only, not 503/404."""
    w = App(tmp_path, monkeypatch, vast=False)
    for method, path in w.registered:
        r = w.client.request(method, path.replace("{iid}", "iid"), json={},
                             headers={"x-forwarded-for": "100.64.0.9"})
        assert r.status_code == 403 and r.json()["error"] == "local_only"
    assert w.client.get("/api/v1/vast/account").json()["available"] is False
    assert w.client.post("/api/v1/vast/offers", json={}).status_code == 503


def test_nothing_is_mounted_on_a_vast_instance(tmp_path, monkeypatch):
    w = App(tmp_path, monkeypatch, instance={"id": 42})
    assert w.registered == []
    assert w.client.get("/api/v1/vast/account").status_code == 404
    assert w.client.post("/api/v1/vast/rent", json={}).status_code == 404


def test_stop_is_allowed_from_another_device_with_a_confirm(world):
    world.vast.instances = {9: inst_row(9)}
    r = world.far.post("/api/v1/vast/instances/9/stop", json={})
    assert r.status_code == 400 and world.vast.of("PUT", r"/instances/9/") == []
    r = world.far.post("/api/v1/vast/instances/9/stop", json={"confirm": True})
    assert r.status_code == 200, r.text
    (put,) = world.vast.of("PUT", r"/instances/9/")
    assert put[2] == {"state": "stopped"}
    assert world.manager.follows == [9]  # followed by the send manager (survives a restart)


# ---------------------------------------------------------------- start


def test_start_reads_the_instance_again_and_refuses_a_change(world):
    world.vast.instances = {9: inst_row(9, actual_status="exited", intended_status="stopped", dph_total=0.8)}
    body = {"confirm": True, "start_key": a_key(), "shown": {"status": "exited", "dph_total": 0.7}}
    r = world.client.post("/api/v1/vast/instances/9/start", json=body)
    assert r.status_code == 409 and r.json()["error"] == "changed" and "price changed" in r.json()["message"]
    assert world.vast.of("PUT", r"/instances/9/") == []
    body = {"confirm": True, "start_key": a_key(2), "shown": {"status": "exited", "dph_total": 0.8}}
    r = world.client.post("/api/v1/vast/instances/9/start", json=body)
    assert r.status_code == 200 and r.json()["started"] is True
    assert world.vast.of("PUT", r"/instances/9/")[0][2] == {"state": "running"}
    assert world.manager.cleared == [9]
    again = world.client.post("/api/v1/vast/instances/9/start", json=body)
    assert again.json()["repeat"] is True and len(world.vast.of("PUT", r"/instances/9/")) == 1


# ---------------------------------------------------------------- offers


def offers_for_fit(world):
    gb = 1024
    world.vast.offers = [
        offer_row(101, machine_id=11, gpu_ram=80 * gb, dph_total=1.00),
        offer_row(102, machine_id=12, gpu_ram=48 * gb, dph_total=0.80),
        offer_row(103, machine_id=13, gpu_ram=48 * gb, dph_total=0.90),  # favorite, within 15% of 0.80
        offer_row(104, machine_id=14, gpu_ram=80 * gb, dph_total=2.00),  # favorite, far dearer
        offer_row(105, machine_id=15, gpu_ram=8 * gb, dph_total=0.10),  # too small for the run
        offer_row(106, machine_id=16, gpu_ram=48 * gb, dph_total=0.50),  # ignored machine
    ]
    rulz_machines.favorite(13, "fast", "RTX")
    rulz_machines.favorite(14, "fast too", "RTX")
    rulz_machines.ignore(16, "slow", "RTX")


def test_fit_first_offers_favorites_first_ignored_out_and_the_15_percent_rule(world):
    offers_for_fit(world)
    needs = vastmodel.needs_of(world.cfg)
    assert not needs["unknown"] and 8 < needs["vram_gb"] <= 48
    got = search(world, "fit")
    ids = [o["id"] for o in got["offers"]]
    assert ids == [103, 104, 101, 102]  # favorites first, the sort kept within each group
    assert got["hidden"] == 1 and got["not_fitting"] == 1 and got["total"] == 4
    by = {o["id"]: o for o in got["offers"]}
    assert by[103]["recommended"] is True and sum(o["recommended"] for o in got["offers"]) == 1
    assert by[103]["within_margin"] is True and by[104]["within_margin"] is False
    assert by[101]["within_margin"] is None and all(o["fit"]["level"] == "ok" for o in got["offers"])
    # the run's needs went into the search vast.ai got
    body = world.vast.of("POST", "bundles")[-1][2]
    assert body["num_gpus"] == {"eq": 1}
    assert body["gpu_ram"]["gte"] == pytest.approx(int(needs["vram_gb"]) * 1000 * mk.RAM_TOLERANCE)
    assert body["disk_space"]["gte"] >= needs["disk_gb"] and got["needs"]["disk_gb"] == needs["disk_gb"]
    # all offers: the filters given, favorites first, ignored still out, nothing dropped for fit
    every = search(world, "all")
    assert [o["id"] for o in every["offers"]] == [103, 104, 101, 102, 105] and every["hidden"] == 1
    assert all(o["fit"] is None and o["recommended"] is False for o in every["offers"])


def test_fit_unknown_shows_the_saved_search_and_never_invents_a_fit(world):
    offers_for_fit(world)
    world.cfg = TrainConfig(model_arch="krea2", finetune=True)
    got = search(world, "fit")
    assert got["needs"]["unknown"] and got["not_fitting"] == 0
    assert all(o["fit"]["level"] == "unknown" for o in got["offers"]) and len(got["offers"]) == 5
    assert not any(o["recommended"] for o in got["offers"])


def test_offer_answers_carry_no_addresses_and_instances_no_ssh(world):
    world.vast.instances = {9: inst_row(9, ssh_host="ssh5.vast.ai", ssh_port=22222, public_ipaddr="1.2.3.4",
                                         machine_id=77)}
    world.watch.poll()
    world.fleet.lines = [{"id": 9, "state": "running", "trainer": {"version": "4.99.0"},
                          "job": {"job": "elena", "step": 10, "total": 100, "running": True}}]
    r = world.far.get("/api/v1/vast/instances")
    text = r.text
    assert "ssh5" not in text and "22222" not in text and "1.2.3.4" not in text
    (row,) = r.json()["instances"]
    assert row["machine_id"] == 77 and row["fleet"]["run"]["job"] == "elena"
    assert row["fleet"]["trainer"]["version"] == "4.99.0"
    assert row["actions"]["stop"] is True and row["actions"]["destroy"] is False  # another device
    assert world.client.get("/api/v1/vast/instances").json()["instances"][0]["actions"]["destroy"] is True


def test_an_instance_missing_from_the_account_has_left_it_only_after_a_whole_read_made_well_after_it_joined(world):
    """4.142.0: the GPUs page says "not on your account any more" and offers "Remove from this list" on a card only
    when `left_account` is true. The account's list is no evidence with no key, before the first read, after a
    failed read (the old list is kept) or for an instance that joined the Fleet after or just before the read."""
    from rulztrainer.app import vastroutes

    world.vast.instances = {9: inst_row(9)}
    account = world.watch.market.account()
    world.fleet.lines = [{"id": 9, "state": "idle", "added": 100.0},  # on the account
                         {"id": 7, "state": "gone", "added": 100.0},  # long in the Fleet, not listed
                         {"id": 8, "state": "idle", "added": 5000.0 - vastroutes.LEFT_AFTER + 1},  # joined just before
                         {"id": 6, "state": "idle"}]  # an old state file with no time: long in the Fleet

    def left(data):
        world.watch.data = data
        rows = world.client.get("/api/v1/vast/instances").json()["instances"]
        assert {r["id"]: r["on_account"] for r in rows if r["id"] != 9} == {6: False, 7: False, 8: False}
        return {r["id"]: r["left_account"] for r in rows}

    good = {"account": account, "error": "", "at": 5000.0, "key": True}
    assert left(good) == {9: False, 7: True, 8: False, 6: True}
    assert left({**good, "at": 5000.0 + vastroutes.LEFT_AFTER}) == {9: False, 7: True, 8: True, 6: True}
    # no evidence: every card keeps the plain "Remove from the Fleet"
    assert left({**good, "error": "vast.ai did not answer."}) == {9: False, 7: False, 8: False, 6: False}  # old list kept
    for data in ({"account": None, "error": "", "at": 5000.0, "key": False},  # no key
                 {"account": None, "error": "", "at": 0.0, "key": True},  # no read yet
                 {"account": None, "error": "vast.ai did not answer.", "at": 5000.0, "key": True},
                 {**good, "at": 0.0}, {**good, "key": False}):
        world.watch.data = data
        rows = world.client.get("/api/v1/vast/instances").json()["instances"]
        assert rows and not any(r["left_account"] for r in rows), data
        assert all(r["actions"]["remove_from_fleet"] for r in rows if r["id"] != 9)  # it can still be taken out


def test_fresh_instances_read_the_account_now_but_at_most_once_per_gap(world, monkeypatch):
    from rulztrainer.app import vastroutes
    now = [1000.0]
    monkeypatch.setattr(vastroutes.time, "monotonic", lambda: now[0])
    world.vast.instances = {9: inst_row(9)}
    assert world.client.get("/api/v1/vast/instances").json()["instances"] == []  # no read yet
    assert getattr(world.watch, "polls", 0) == 0
    r = world.client.get("/api/v1/vast/instances?fresh=1")
    assert world.watch.polls == 1 and [i["id"] for i in r.json()["instances"]] == [9]
    world.vast.instances = {9: inst_row(9), 10: inst_row(10)}
    now[0] += 2
    r = world.far.get("/api/v1/vast/instances?fresh=1")  # shared: any browser, still inside the gap
    assert world.watch.polls == 1 and [i["id"] for i in r.json()["instances"]] == [9]
    now[0] += 4
    r = world.client.get("/api/v1/vast/instances?fresh=1")
    assert world.watch.polls == 2 and sorted(i["id"] for i in r.json()["instances"]) == [9, 10]
    world.client.get("/api/v1/vast/instances")
    assert world.watch.polls == 2


# ---------------------------------------------------------------- rent


def test_rent_once_and_a_repeat_gets_the_same_answer(world):
    world.vast.home = world.home
    world.vast.instances = {555: inst_row(555, label="x", dph_total=0.5)}
    search(world)
    pre = world.client.post("/api/v1/vast/rent/preview", json={"offer_id": 100}).json()
    assert pre["price_per_hour"] == 0.5 and pre["ssh"] == "on_account" and pre["can_rent"] is True
    assert pre["hours_after"] is None or pre["hours_after"] > 0
    assert world.far.post("/api/v1/vast/rent/preview", json={"offer_id": 100}).json()["can_rent"] is False
    r = rent(world)
    assert r.status_code == 200 and r.json()["state"] == "rented" and r.json()["rental"]["id"] == 555
    assert "new UI rent" not in r.text
    again = rent(world)
    assert again.json()["repeat"] is True and again.json()["rental"]["id"] == 555
    assert len(world.puts()) == 1
    other = rent(world, price=0.6)  # the same key with another rent
    assert other.status_code == 409 and other.json()["error"] == "start_key_reused"


def test_the_price_must_be_the_servers_copy_and_the_offer_from_a_search(world):
    r = rent(world)
    assert r.status_code == 409 and r.json()["error"] == "search_again"
    search(world)
    r = rent(world, price=0.4, key=a_key(2))
    assert r.status_code == 409 and r.json()["error"] == "price_changed"
    assert world.puts() == []


def test_a_definite_refusal_is_not_kept_and_says_the_new_price(world):
    search(world)
    world.vast.offers = [offer_row(100, dph_total=0.9)]  # the price rose since the search
    r = rent(world)
    assert r.status_code == 409 and r.json()["error"] == "price" and r.json()["new_price"] == 0.9
    assert world.puts() == []
    keys_file = world.home / vastroutes.RENT_KEYS_FILE
    assert not keys_file.exists() or json.loads(keys_file.read_text(encoding="utf-8")) == {}  # the press may retry


def test_an_uncertain_rent_is_reconciled_never_sent_again(world):
    search(world)
    world.vast.rent_answer = (500, "")
    r = rent(world)
    assert r.status_code == 202 and r.json()["state"] == "pending"
    label = r.json()["label"]
    assert label.startswith("rulz-trainer-")
    again = rent(world)
    assert again.status_code == 202 and again.json()["repeat"] is True
    other = rent(world, key=a_key(2))  # another press: refused while the intent is open
    assert other.status_code == 409 and other.json()["error"] == "rent_open"
    assert len(world.puts()) == 1
    (intent,) = world.client.get("/api/v1/vast/rent/intents").json()["intents"]
    assert intent["label"] == label and intent["state"] == "checking"
    assert world.client.post(f"/api/v1/vast/rent/intents/{label}/check").json()["found"] is False
    world.vast.instances = {901: inst_row(901, label=label, dph_total=0.5)}
    found = world.client.post(f"/api/v1/vast/rent/intents/{label}/check").json()
    assert found["found"] is True and found["rental"]["id"] == 901
    assert len(world.puts()) == 1


def restart(world, tmp_path, monkeypatch):
    """A new app over the same Market folder (a restart): new caches, new start keys, the files kept."""
    w = App(tmp_path, monkeypatch)
    w.vast, w.market = world.vast, mk.Market(home=world.home, api=world.market.api, now=world.clock.now,
                                             sleep=world.clock.sleep, which=lambda n: "/bin/ssh",
                                             ssh_dir=world.market.ssh_dir)
    w.watch.market = w.market
    return w


def test_a_rent_that_was_answered_is_not_rented_again_after_a_restart(world, tmp_path, monkeypatch):
    world.vast.instances = {555: inst_row(555, dph_total=0.5)}
    search(world)
    assert rent(world).status_code == 200
    w2 = restart(world, tmp_path, monkeypatch)
    again = rent(w2)  # no search on the new app: the record answers first
    assert again.status_code == 200 and again.json()["repeat"] is True and again.json()["rental"]["id"] == 555
    assert len(world.puts()) == 1


def test_a_rent_cut_off_before_its_answer_is_found_by_its_mark_after_a_restart(world, tmp_path, monkeypatch):
    key = a_key(7)
    khash = vastroutes.key_hash(key)
    fp = vastroutes.fingerprint("rent", 100, 0.5, "builtin", None, 200)
    world.vast.instances = {555: inst_row(555, dph_total=0.5)}  # (the fake answers contract 555)
    # the press was written and the rent made, then the app stopped before it recorded the answer
    vastroutes.RentKeys(lambda: world.home).begin(khash, fp)
    world.market.rent(mk.parse_offer(offer_row(100)), mk.default_filters(), None, 200, vastroutes.rent_mark(khash))
    assert len(world.puts()) == 1
    w2 = restart(world, tmp_path, monkeypatch)
    r = rent(w2, key=key)
    assert r.status_code == 200 and r.json()["rental"]["id"] == 555 and r.json()["repeat"] is True
    # a press written but never sent, with nothing found: answered "unknown", never sent
    other = a_key(8)
    vastroutes.RentKeys(lambda: world.home).begin(vastroutes.key_hash(other), fp)
    r = rent(w2, key=other)
    assert r.status_code == 502 and r.json()["state"] == "unknown"
    assert len(world.puts()) == 1


def test_a_pending_rent_answers_pending_after_a_restart(world, tmp_path, monkeypatch):
    search(world)
    world.vast.rent_answer = (500, "")
    first = rent(world)
    assert first.status_code == 202
    w2 = restart(world, tmp_path, monkeypatch)
    again = rent(w2)
    assert again.status_code == 202 and again.json()["label"] == first.json()["label"]
    assert len(world.puts()) == 1


# ---------------------------------------------------------------- destroy


def check(w, iid=9):
    r = w.client.post(f"/api/v1/vast/instances/{iid}/destroy/check")
    assert r.status_code == 200, r.text
    return r.json()


def destroy(w, token, iid=9, key=None, acknowledged=(), typed=None):
    return w.client.post(f"/api/v1/vast/instances/{iid}/destroy",
                         json={"confirm": token, "start_key": key or a_key(), "acknowledged": list(acknowledged),
                               "typed": str(iid) if typed is None else typed})


def test_destroy_is_bound_to_a_fresh_read_of_the_instance(world):
    world.vast.instances = {9: inst_row(9, label="mine", machine_id=70)}
    got = check(world)
    assert got["instance"]["machine_id"] == 70 and got["confirm"]
    world.vast.instances = {9: inst_row(9, label="someone-else", machine_id=70)}  # changed between card and confirm
    r = destroy(world, got["confirm"], acknowledged=["not_ours"])
    assert r.status_code == 409 and r.json()["error"] == "changed"
    world.vast.instances = {9: inst_row(9, label="mine", machine_id=71)}
    got = check(world)
    world.vast.instances = {9: inst_row(9, label="mine", machine_id=72)}  # another machine under the same id
    r = destroy(world, got["confirm"], key=a_key(2), acknowledged=["not_ours"])
    assert r.status_code == 409 and r.json()["error"] == "changed"
    assert world.vast.of("DELETE", r"/instances/9/") == []


def test_destroy_warnings_must_be_acknowledged_and_refusals_stop_it(world):
    world.vast.instances = {9: inst_row(9, label="mine", machine_id=70)}
    world.fleet.recs = [{"key": "a", "instance": 9, "state": "running", "job": "elena"},
                        {"key": "b", "instance": 9, "state": "done", "job": "old", "final_pull": True}]
    got = check(world)
    codes = {w["code"] for w in got["warnings"]}
    assert codes == {"running_run", "not_downloaded", "not_ours"}
    assert destroy(world, got["confirm"], typed="8").status_code == 400
    r = destroy(world, got["confirm"], key=a_key(2), acknowledged=["running_run"])
    assert r.status_code == 409 and r.json()["error"] == "acknowledge"
    r = destroy(world, got["confirm"], key=a_key(3), acknowledged=sorted(codes))
    assert r.status_code == 200 and r.json()["ok"] is True
    assert len(world.vast.of("DELETE", r"/instances/9/")) == 1
    again = destroy(world, got["confirm"], key=a_key(3), acknowledged=sorted(codes))
    assert again.json()["repeat"] is True and len(world.vast.of("DELETE", r"/instances/9/")) == 1


def test_destroy_refused_while_a_send_or_a_lora_test_uses_it(world):
    world.vast.instances = {9: inst_row(9, label="mine", machine_id=70)}
    got = check(world)
    world.manager.active = [{"id": "s1", "job": "elena", "instance": 9, "state": "going"}]
    r = destroy(world, got["confirm"], acknowledged=["not_ours"])
    assert r.status_code == 409 and r.json()["error"] == "refused" and "send" in r.json()["message"]
    again = check(world)
    assert again["confirm"] is None and again["refusals"][0]["code"] == "active_send"
    world.manager.active = []
    world.tester.tests = [{"id": "t1", "name": "grid", "instance": "9", "state": "running"}]
    again = check(world)
    assert again["refusals"][0]["code"] == "test_running"
    world.tester.tests = []
    world.ui.hooks.tester = None
    assert "tests_unchecked" in {w["code"] for w in check(world)["warnings"]}  # not checked is never clear
    assert world.vast.of("DELETE", r"/instances/9/") == []


def test_a_destroy_token_does_not_survive_a_restart(world, tmp_path, monkeypatch):
    world.vast.instances = {9: inst_row(9, label="mine", machine_id=70)}
    got = check(world)
    w2 = restart(world, tmp_path, monkeypatch)
    r = destroy(w2, got["confirm"], acknowledged=["not_ours"])
    assert r.status_code == 409 and r.json()["error"] == "confirm"


# ---------------------------------------------------------------- machines, Fleet actions, ssh key, spend


def test_favorite_and_ignore_share_one_list_and_exclude_each_other(world):
    assert world.far.post("/api/v1/vast/machines/33/favorite", json={"note": "fast", "dph": 0.5}).status_code == 200
    lists = world.client.get("/api/v1/vast/machines").json()
    assert [e["machine_id"] for e in lists["favorites"]] == [33] and lists["ignored"] == []
    world.client.post("/api/v1/vast/machines/33/ignore", json={"note": "slow now"})
    lists = world.client.get("/api/v1/vast/machines").json()
    assert lists["favorites"] == [] and [e["machine_id"] for e in lists["ignored"]] == [33]
    assert rulz_machines.ids()[0] == {33}  # the shared file
    world.client.delete("/api/v1/vast/machines/33/ignore")
    assert world.client.get("/api/v1/vast/machines").json()["ignored"] == []
    assert world.client.post("/api/v1/vast/machines/0/ignore", json={}).status_code == 400


def test_reboot_update_and_remove_go_through_the_fleet(world):
    assert world.far.post("/api/v1/vast/instances/9/reboot", json={"confirm": True}).status_code == 400  # no key
    r = world.far.post("/api/v1/vast/instances/9/reboot", json={"confirm": True, "start_key": a_key()})
    assert r.status_code == 200 and world.fleet.calls[-1] == ("reboot", 9, False)
    world.fleet.reboot_error = Exception("elena is running on instance 9: a reboot kills it")
    r = world.client.post("/api/v1/vast/instances/9/reboot", json={"confirm": True, "start_key": a_key(2)})
    assert r.status_code == 409 and r.json()["message"] == "The instance could not be rebooted."  # (no stray text)
    plan = world.client.post("/api/v1/vast/instances/9/update/check").json()["plan"]
    assert plan["latest"]["version"] == "4.101.0" and plan["can_update"] is True
    r = world.client.post("/api/v1/vast/instances/9/update", json={"confirm": True})
    assert r.status_code == 202
    assert ("submit", "9", "control") in world.fleet.calls and ("update", 9, False) in world.fleet.calls
    assert world.ui.vast_state["updates"][9]["state"] == "done"
    assert world.client.post("/api/v1/vast/instances/9/fleet-remove",
                             json={"confirm": True, "start_key": a_key(3)}).status_code == 200
    assert world.fleet.calls[-1] == ("remove", 9)


def test_ssh_key_add_is_local_and_confirmed(world):
    world.vast.ssh = []
    assert world.client.get("/api/v1/vast/ssh-key").json()["state"] == "not_on_account"
    assert world.client.post("/api/v1/vast/ssh-key", json={}).status_code == 400
    assert world.client.post("/api/v1/vast/ssh-key", json={"confirm": True}).status_code == 400  # no key
    r = world.client.post("/api/v1/vast/ssh-key", json={"confirm": True, "start_key": a_key()})
    assert r.status_code == 200 and r.json()["added"] is True
    assert world.vast.of("POST", r"/ssh/")[0][2]["ssh_key"] == PUBKEY


def test_spend_settings_are_alerts_not_a_cap(world, tmp_path):
    world.clock.t = 1_800_000_000.0  # (the ledger counts days in local time: a 1970 clock overflows on Windows)
    world.watch.ledger = Ledger(tmp_path / "settings.json")
    world.hooks.has_key = lambda: False  # no billed charges asked for
    got = world.client.get("/api/v1/vast/spend").json()
    assert [p["name"] for p in got["periods"]] == ["Today", "Last 7 days", "Last 30 days"]
    assert "not a cap" in got["alerts_note"] and got["lines"]
    r = world.far.put("/api/v1/vast/spend/settings", json={"daily_budget": 5, "low_hours": 3})
    assert r.status_code == 200 and r.json()["settings"] == {"daily_budget": 5.0, "low_hours": 3.0}
    assert world.client.put("/api/v1/vast/spend/settings", json={"daily_budget": -1}).status_code == 400


def test_prefs_never_set_the_after_run_choice(world):
    r = world.far.put("/api/v1/vast/prefs", json={"filters": {"disk": 300}, "after": "destroy"})
    assert r.status_code == 200 and r.json()["filters"]["disk"] == 300
    assert world.market.prefs()["after"] == "stop"


# ---------------------------------------------------------------- the key never reaches an answer


def test_no_api_key_in_any_error(world):
    url = f"https://console.vast.ai/api/v0/instances/9/?api_key={SECRET}"
    world.vast.instances = {9: inst_row(9)}
    real = world.market

    class Leaky:
        def __getattr__(self, name):
            return getattr(real, name)

        def stop(self, iid):
            raise mk.MarketError(f"Could not stop: {url} key={SECRET} token {SECRET}", "client", True)

        def search(self, *a, **k):
            raise RuntimeError(f"socket error talking to {url}")

    world.market = Leaky()
    for r in (world.client.post("/api/v1/vast/instances/9/stop", json={"confirm": True}),
              world.client.post("/api/v1/vast/offers", json={"mode": "all"})):
        assert r.status_code >= 400 and SECRET not in r.text and "api_key=" not in r.text, r.text
    world.fleet.reboot_error = type("Refused", (Exception,), {})(f"vast.ai: {url} {SECRET}")
    r = world.client.post("/api/v1/vast/instances/9/reboot", json={"confirm": True, "start_key": a_key(5)})
    assert r.status_code == 409 and SECRET not in r.text and "console.vast.ai" not in r.text


def test_safe_text_hides_keys_addresses_and_paths():
    text = vastmodel.safe_text(f"see https://x.y/z?api_key={SECRET} key={SECRET} C:\\Users\\me\\a.txt {SECRET}")
    assert SECRET not in text and "C:\\Users" not in text and "https://" not in text


def test_rent_and_account_errors_carry_no_key(world):
    url = f"https://console.vast.ai/api/v0/asks/100/?api_key={SECRET}"
    search(world)
    world.vast.rent_answer = (400, json.dumps({"success": False, "error": "invalid_args",
                                               "msg": f"bad request {url} key={SECRET}"}))
    r = rent(world)
    assert r.status_code >= 400 and SECRET not in r.text and "console.vast.ai" not in r.text, r.text
    world.watch.data = {"account": None, "error": f"could not read {url} ({SECRET})", "at": 1.0, "key": True}
    r = world.client.get("/api/v1/vast/account")
    assert r.status_code == 200 and SECRET not in r.text and "console.vast.ai" not in r.text


def test_safe_text_keeps_job_names_run_keys_and_labels():
    for text in ("elena_krea2_lokr_rank32_v3", "rulz-trainer-0a1b2c3d", "elena-krea2-lokr-rank32-1765400000-9",
                 "Elena_Krea2_LoKr_Rank32_Version3_Final"):
        assert vastmodel.safe_text(text) == text
    assert "[hidden]" in vastmodel.safe_text("sk Ab3dEf7hIj9kLm1nOp5qRs2tUv4wXy6zAb8c")


def test_the_15_percent_marks_do_not_change_with_the_page(world):
    offers_for_fit(world)
    whole = {o["id"]: (o["recommended"], o["within_margin"]) for o in search(world, "fit")["offers"]}
    paged = {}
    for offset in (0, 2):
        for o in search(world, "fit", offset=offset, limit=2)["offers"]:
            paged[o["id"]] = (o["recommended"], o["within_margin"])
    assert paged == whole


def test_a_destroy_token_is_for_its_own_instance_only(world):
    world.vast.instances = {9: inst_row(9, label="mine", machine_id=70), 10: inst_row(10, label="mine", machine_id=70)}
    got = check(world, 9)
    r = destroy(world, got["confirm"], iid=10, acknowledged=["not_ours"])
    assert r.status_code == 409 and r.json()["error"] == "confirm"
    assert world.vast.of("DELETE", r"/instances/") == []


def test_start_without_what_was_shown_is_refused(world):
    world.vast.instances = {9: inst_row(9, actual_status="exited", intended_status="stopped", dph_total=0.8)}
    r = world.client.post("/api/v1/vast/instances/9/start", json={"confirm": True, "start_key": a_key()})
    assert r.status_code == 400
    r = world.client.post("/api/v1/vast/instances/9/start",
                          json={"confirm": True, "start_key": a_key(2), "shown": {"status": "exited"}})
    assert r.status_code == 409 and r.json()["error"] == "changed"  # no price shown: never started
    assert world.vast.of("PUT", r"/instances/9/") == []


def test_from_services_builds_the_hooks_from_vastui_without_reading_a_key():
    calls = []
    services = SimpleNamespace(get_market=lambda: calls.append("market") or "M",
                               get_manager=lambda: calls.append("manager") or "S",
                               has_key=lambda: calls.append("key") or False)
    watch = object()
    hooks = vastroutes.from_services(services, watch, fleet="F")
    assert calls == []  # nothing is read until a route asks
    assert hooks.market() == "M" and hooks.manager() == "S" and hooks.watch is watch and hooks.fleet == "F"
    assert callable(hooks.rent_warnings)


# ---------------------------------------------------------------- review fixes


def test_an_unsettled_press_is_never_dropped_from_the_record(world):
    """An unanswered press two days old survives every later save: a retry with its key never rents again."""
    old = a_key(40)
    fp = vastroutes.fingerprint("rent", 100, 0.5, "builtin", None, 200)
    vastroutes.RentKeys(lambda: world.home, world.clock.now).begin(vastroutes.key_hash(old), fp)
    vastroutes.RentKeys._inflight.clear()  # (a restart: it is not running any more)
    world.clock.t += 2 * 24 * 3600.0
    world.vast.instances = {555: inst_row(555, dph_total=0.5)}
    search(world)
    assert rent(world, key=a_key(41)).status_code == 200  # a later press saves the record again
    data = json.loads((world.home / vastroutes.RENT_KEYS_FILE).read_text(encoding="utf-8"))
    assert vastroutes.key_hash(old) in data
    world.vast.instances = {}
    r = rent(world, key=old)
    assert r.status_code == 502 and r.json()["state"] == "unknown"
    assert len(world.puts()) == 1


def test_settled_presses_go_and_a_full_record_of_open_ones_refuses_new_rents(world, monkeypatch):
    monkeypatch.setattr(vastroutes, "RENT_KEYS_KEPT", 3)
    keys = vastroutes.RentKeys(lambda: world.home, world.clock.now)
    for n in range(3):
        keys.begin(f"open{n}", "fp")
    with pytest.raises(vastroutes.ApiError) as e:  # (the route's rent_open check comes first while one is open)
        keys.begin("open9", "fp")
    assert e.value.status == 503 and e.value.code == "rent_keys_full"
    data = json.loads((world.home / vastroutes.RENT_KEYS_FILE).read_text(encoding="utf-8"))
    assert set(data) == {"open0", "open1", "open2"}
    # a settled one is dropped first when room is short, the open ones stay
    keys.finish("open0", 200, {"state": "rented"})
    keys.begin("open3", "fp")
    data = json.loads((world.home / vastroutes.RENT_KEYS_FILE).read_text(encoding="utf-8"))
    assert set(data) == {"open1", "open2", "open3"}


def test_a_pending_press_is_settled_by_its_dismiss_and_rereconciled_until_then(world):
    search(world)
    world.vast.rent_answer = (500, "")
    first = rent(world)
    label = first.json()["label"]
    entry = vastroutes.RentKeys(lambda: world.home).get(vastroutes.key_hash(a_key()))
    assert not vastroutes.RentKeys.settled(entry)
    world.vast.instances = {901: inst_row(901, label=label, dph_total=0.5)}
    assert world.client.post(f"/api/v1/vast/rent/intents/{label}/check").json()["found"] is True
    again = rent(world)  # the stored 202 is not the answer any more: it is looked up again
    assert again.status_code == 200 and again.json()["rental"]["id"] == 901
    assert vastroutes.RentKeys.settled(vastroutes.RentKeys(lambda: world.home).get(vastroutes.key_hash(a_key())))
    assert len(world.puts()) == 1


def test_destroy_warns_when_the_instance_was_not_asked_about_lora_tests(world):
    world.vast.instances = {9: inst_row(9, label="mine", machine_id=70)}
    world.fleet.snaps = {}  # no look at it
    codes = {w["code"] for w in check(world)["warnings"]}
    assert "tests_on_instance_unchecked" in codes
    world.fleet.snaps = {"9": {"ok": True, "polled": world.fleet.clock - 3600, "tests_running": 0}}  # stale
    got = check(world)
    assert "tests_on_instance_unchecked" in {w["code"] for w in got["warnings"]}
    r = destroy(world, got["confirm"], acknowledged=["not_ours"])
    assert r.status_code == 409 and r.json()["error"] == "acknowledge"
    world.fleet.snaps = {"9": {"ok": False, "polled": world.fleet.clock, "error": "down"}}
    assert "tests_on_instance_unchecked" in {w["code"] for w in check(world)["warnings"]}
    world.fleet.snaps = {"9": {"ok": True, "polled": world.fleet.clock - 10, "tests_running": 2}}
    got = check(world)
    assert got["confirm"] is None and got["refusals"][0]["code"] == "test_running"
    world.fleet.snaps = {"9": {"ok": True, "polled": world.fleet.clock - 10, "tests_running": 0}}
    assert "tests_on_instance_unchecked" not in {w["code"] for w in check(world)["warnings"]}
    world.ui.hooks.fleet = lambda: None
    assert "tests_on_instance_unchecked" in {w["code"] for w in check(world)["warnings"]}
    assert world.vast.of("DELETE", r"/instances/9/") == []


def test_reboot_fleet_remove_and_ssh_key_are_done_once_per_press(world):
    body = {"confirm": True, "kill": True, "start_key": a_key(60)}
    assert world.client.post("/api/v1/vast/instances/9/reboot", json=body).status_code == 200
    again = world.client.post("/api/v1/vast/instances/9/reboot", json=body)
    assert again.json()["repeat"] is True
    assert sum(1 for c in world.fleet.calls if c[0] == "reboot") == 1
    other = world.client.post("/api/v1/vast/instances/9/reboot", json={**body, "kill": False})
    assert other.status_code == 409 and other.json()["error"] == "start_key_reused"
    body = {"confirm": True, "start_key": a_key(61)}
    for _ in range(2):
        assert world.client.post("/api/v1/vast/instances/9/fleet-remove", json=body).status_code == 200
    assert sum(1 for c in world.fleet.calls if c[0] == "remove") == 1
    world.vast.ssh = []
    body = {"confirm": True, "start_key": a_key(62)}
    for _ in range(2):
        assert world.client.post("/api/v1/vast/ssh-key", json=body).status_code == 200
    assert len(world.vast.of("POST", r"/ssh/")) == 1


def test_a_dismissed_pending_press_is_settled_and_may_then_go(world):
    search(world)
    world.vast.rent_answer = (500, "")
    label = rent(world).json()["label"]
    khash = vastroutes.key_hash(a_key())
    assert world.client.post(f"/api/v1/vast/rent/intents/{label}/check").json()["found"] is False
    world.clock.t += 700.0
    world.market.settle()  # the background loop's check (none found)
    assert world.client.post(f"/api/v1/vast/rent/intents/{label}/dismiss").status_code == 200
    entry = vastroutes.RentKeys(lambda: world.home).get(khash)
    assert vastroutes.RentKeys.settled(entry) and entry["outcome"] == "dismissed"
    again = rent(world)  # the repeat gets the kept answer, still never sent again
    assert again.json()["repeat"] is True and len(world.puts()) == 1


# ---------------------------------------------------------------- one open rent at a time (rent_open)


def test_a_second_press_is_refused_while_a_rent_is_unresolved(world):
    search(world)
    world.vast.rent_answer = (500, "")
    first = rent(world)
    label = first.json()["label"]
    other = rent(world, key=a_key(70))  # a stale page with a new key
    assert other.status_code == 409 and other.json()["error"] == "rent_open"
    assert other.json()["open"]["label"] == label and label in other.json()["message"]
    again = rent(world)  # the same press is still answered
    assert again.status_code == 202 and again.json()["repeat"] is True
    assert len(world.puts()) == 1
    assert vastroutes.RentKeys(lambda: world.home).get(vastroutes.key_hash(a_key(70))) is None  # never begun


def test_an_open_intent_from_the_classic_page_refuses_a_rent(world):
    search(world)
    world.vast.rent_answer = (500, "")
    with pytest.raises(mk.MarketError):
        world.market.rent(mk.parse_offer(offer_row(100)), mk.default_filters(), None, 200, "classic")
    r = rent(world, key=a_key(71))
    assert r.status_code == 409 and r.json()["error"] == "rent_open" and r.json()["open"]["label"]
    assert len(world.puts()) == 1


def test_two_presses_at_once_rent_once(world):
    import threading

    search(world)
    inside, release = threading.Event(), threading.Event()
    world.vast.instances = {555: inst_row(555, dph_total=0.5)}

    def hold(body):
        inside.set()
        release.wait(10)

    world.vast.rent_effect = hold
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("a", rent(world, key=a_key(72))))
    t.start()
    assert inside.wait(10)
    second = rent(world, key=a_key(73))
    release.set()
    t.join(10)
    assert out["a"].status_code == 200
    assert second.status_code == 409 and second.json()["error"] == "rent_open"
    assert len(world.puts()) == 1


def test_a_press_that_left_no_trace_does_not_block_renting_and_is_never_sent_again(world):
    """Begun, then the app stopped before Market wrote its intent: nothing was sent. It settles, and only its own
    repeat is answered from the record."""
    lost = a_key(74)
    fp = vastroutes.fingerprint("rent", 100, 0.5, "builtin", None, 200)
    vastroutes.RentKeys(lambda: world.home, world.clock.now).begin(vastroutes.key_hash(lost), fp)
    vastroutes.RentKeys._inflight.clear()  # (a restart)
    world.vast.instances = {555: inst_row(555, dph_total=0.5)}
    search(world)
    r = rent(world, key=a_key(75))
    assert r.status_code == 200
    again = rent(world, key=lost)
    assert again.status_code == 502 and again.json()["state"] == "unknown"
    assert len(world.puts()) == 1



# ---------------------------------------------------------------- second review


def test_update_refuses_an_instance_not_in_the_fleet_before_making_a_lane(world):
    world.fleet.members = {9}
    r = world.client.post("/api/v1/vast/instances/123456/update", json={"confirm": True})
    assert r.status_code == 404 and r.json()["error"] == "not_in_fleet"
    assert not any(c[0] in ("submit", "update") for c in world.fleet.calls)
    assert world.client.post("/api/v1/vast/instances/9/update", json={"confirm": True}).status_code == 202


def test_a_corrupt_rentals_file_refuses_the_rent_with_a_clear_answer(world):
    search(world)
    world.home.mkdir(parents=True, exist_ok=True)
    (world.home / "rentals.json").write_text("{not json", encoding="utf-8")
    r = rent(world)
    assert r.status_code == 503 and r.json()["error"] == "rentals_unreadable" and "Nothing was rented" in r.text
    assert world.puts() == []


def test_a_rent_answer_is_kept_for_a_week(world, tmp_path, monkeypatch):
    world.vast.instances = {555: inst_row(555, dph_total=0.5)}
    search(world)
    assert rent(world).status_code == 200
    world.clock.t += 3 * 24 * 3600.0
    vastroutes.RentKeys(lambda: world.home, world.clock.now).finish("other", 200, {"state": "rented"})  # a save
    w2 = restart(world, tmp_path, monkeypatch)  # (no answer in memory: only the file can know the press)
    w2.clock.t = world.clock.t
    again = rent(w2)
    assert again.status_code == 200 and again.json()["repeat"] is True and len(world.puts()) == 1


def test_the_rent_must_name_the_disk_the_preview_showed(world):
    search(world)
    r = rent(world, disk_gb=None)
    assert r.status_code == 400
    r = rent(world, key=a_key(80), disk_gb=300)  # another search (another device) put another disk on the offer
    assert r.status_code == 409 and r.json()["error"] == "search_again"
    assert world.puts() == []


# ---------------------------------------------------------------- a template list that could not be read


def flaky_templates(w, monkeypatch, fails):
    real, reads = w.market.templates, []

    def read():
        reads.append(w.clock.now())
        if len(reads) in fails:
            raise mk.MarketError("vast.ai could not be reached.", "network", True)
        return real()

    monkeypatch.setattr(w.market, "templates", read)
    return reads


def test_a_template_list_that_could_not_be_read_is_not_a_missing_template_and_is_read_again_soon(world, monkeypatch):
    world.vast.templates = [template_row("mine", 300, CURRENT_ENV)]
    reads = flaky_templates(world, monkeypatch, {1})
    search(world)
    r = rent(world, key=a_key(1), template="mine")
    assert r.status_code == 502 and "could not be read" in r.json()["message"] and not world.puts()
    assert len(reads) == 1  # (not once per click while vast.ai is away)
    world.clock.t += 30
    search(world)
    r = rent(world, key=a_key(2), template="mine")
    assert r.status_code == 200 and r.json()["state"] == "rented" and len(reads) == 2


def test_a_failed_read_of_the_templates_keeps_the_last_good_list(world, monkeypatch):
    world.vast.templates = [template_row("mine", 300, CURRENT_ENV)]
    reads = flaky_templates(world, monkeypatch, {2})
    search(world)
    world.clock.t += 700
    search(world)
    assert len(reads) == 2
    assert rent(world, key=a_key(1), template="mine").status_code == 200


def test_a_template_that_is_not_on_the_account_is_still_refused(world):
    search(world)
    r = rent(world, template="gone")
    assert r.status_code == 409 and "not on your vast.ai account" in r.json()["message"]


@pytest.mark.parametrize("actual, intended, stop", [("exited", "running", True), ("exited", "stopped", False),
                                                    (None, "running", True)])
def test_an_outbid_machine_can_be_stopped(world, actual, intended, stop):
    """It is listed as exited, but it starts again by itself and then it bills."""
    world.vast.instances = {9: inst_row(9, actual_status=actual, intended_status=intended)}
    world.watch.poll()
    row = world.client.get("/api/v1/vast/instances").json()["instances"][0]
    assert row["actions"]["stop"] is stop
