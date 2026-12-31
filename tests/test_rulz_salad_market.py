"""scripts/vast/rulz_salad_market.py with a pretend SaladCloud and clock: nothing here can reach the network or spend."""

import calendar
import email.utils
import io
import json
import os
import random
import subprocess
import sys
import time
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "vast"))
import rulz_market as rm  # noqa: E402
import rulz_salad_market as sm  # noqa: E402

KEY, PUB = "secret-api-key", "ssh-ed25519 AAAAC3NzaC1lZDI1"
G3090, G4090 = "11111111-aaaa", "22222222-bbbb"
STEP = 5


def http(code, body=b"{}"):
    return urllib.error.HTTPError("u", code, "m", {}, io.BytesIO(body))


class Reply(io.BytesIO):
    headers: dict = {}


def due(schedule, at):
    """Whether a schedule names the minute `at`."""
    t = time.gmtime(at)
    return schedule == f"{t.tm_min} {t.tm_hour} {t.tm_mday} {t.tm_mon} *"


class Cloud:
    """SaladCloud: groups that prepare their image, find a machine, download, run, and obey their schedule. `t` is this PC's
    clock, `ahead` how far SaladCloud's is ahead. `bill` is the truth that the app's own count is compared with."""

    def __init__(self, prepare=240, download=120, ahead=0):
        self.t, self.ahead, self.prepare, self.download = 1_800_000_000.0, ahead, prepare, download
        self.groups, self.used, self.calls, self.bill, self.nodes = {}, set(), [], 0.0, 0
        self.prices = {G3090: "0.20", G4090: "0.34"}
        self.classes = {}  # {GPU class: other fields of it}
        self.free = {"available_gpu_high": 12, "available_gpu_batch": 40}
        self.quota = (10, 0)
        self.trouble = []  # [(method, end of the path, "before" | "after" | an HTTP code)]: each hits one call
        self.off = False  # no network
        self.ignore_schedule, self.stops_work, self.scales = False, True, True
        self.stuck = set()  # names of groups that nothing ends (for the demo)
        self.early = True  # whether a schedule counts that was set before a machine ran (nobody has seen it yet)
        self.dated = True
        self.start_delay = 0  # seconds from an accepted start until it shows at all
        self.idle_schedule = True  # whether a schedule also does something to a group that is stopped

    # -------- time

    def sleep(self, s):
        end = self.t + s
        while self.t < end:
            step = min(STEP, end - self.t)
            self.pass_time(step)

    def pass_time(self, step):
        before = self.t + self.ahead
        self.t += step
        now = before + step
        for g in self.groups.values():
            self.bill += (
                step
                / 3600
                * sum(
                    float(self.prices[g["container"]["resources"]["gpu_classes"][0]])
                    for i in g["rows"]
                    if i["state"] == "running"
                )
            )
            if g["status"] == "pending" and self.t >= g["ready_at"]:
                g["status"] = "failed" if g.get("bad_image") else "stopped"
            if self.t >= g.get("start_at", 9e12):
                del g["start_at"]
                self.begin(g)
            for i in g["rows"]:
                i["state"] = next(s for s, until in i["plan"] if self.t < until)
            obeys = g.get("armed") and (self.idle_schedule or g["status"] == "running")
            if g.get("scheduled-scaling-enabled") and obeys and not self.ignore_schedule and g["name"] not in self.stuck:
                at = now // 60 * 60
                for a in g.get("scaling-actions") or []:
                    if before < at and due(a["schedule"], at):
                        g["replicas"], g["rows"] = a["replicas"], []

    def begin(self, g):
        if g["status"] != "running":
            g["status"] = "running"
            self.machine(g) if g["replicas"] else None

    def machine(self, g, slow=0):
        self.nodes += 1
        a = self.t + 20
        g["rows"] = [
            {
                "id": f"i{self.nodes}",
                "machine_id": f"m{self.nodes}",
                "state": "allocating",
                "plan": [
                    ("allocating", a),
                    ("downloading", a + self.download + slow),
                    ("creating", a + self.download + slow + 5),
                    ("running", 9e12),
                ],
            }
        ]

    # -------- the API

    def open(self, request, timeout):
        method, path = request.get_method(), request.full_url.split("/api/public")[1]
        assert request.get_header("Salad-api-key") == KEY and timeout
        self.calls.append(f"{method} {path.rsplit('/', 1)[-1]}")
        if self.off:
            raise urllib.error.URLError("offline")
        hit = next((t for t in self.trouble if t[0] == method and path.endswith(t[1])), None)
        if hit:
            self.trouble.remove(hit)
            if isinstance(hit[2], int):
                raise http(hit[2], json.dumps({"title": f"no {KEY}"}).encode())
            if hit[2] == "before":
                raise TimeoutError
        out = self.answer(method, path, json.loads(request.data) if request.data else None)
        if hit:
            raise TimeoutError
        reply = Reply(json.dumps(out).encode() if out is not None else b"")
        reply.headers = {"Date": email.utils.formatdate(self.t + self.ahead, usegmt=True)} if self.dated else {}
        return reply

    def shown(self, g):
        return {k: v for k, v in g.items() if k not in ("rows", "status", "ready_at", "bad_image", "armed")} | {
            "current_state": {"status": g["status"]}
        }

    def answer(self, method, path, body):
        base = "/organizations/org/projects/proj/containers"
        if path == "/organizations/org/gpu-classes":
            return {
                "items": [
                    {
                        "id": i,
                        "name": n,
                        "max_ram": 61440,
                        **self.classes.get(i, {}),
                        "prices": [
                            {"priority": p, "price": self.prices[i] if p == "high" else "0.05"}
                            for p in ("high", "batch")
                        ],
                    }
                    for i, n in ((G3090, "RTX 3090 (24 GB)"), (G4090, "RTX 4090 (24 GB)"))
                ]
            }
        if path == "/organizations/org/availability/sce-gpu-availability":
            assert method == "POST" and all(g in self.prices for g in body["gpu_classes"])
            self.asked = body
            return self.free
        if path == "/organizations/org/quotas":
            return {
                "container_groups_quotas": {
                    "container_replicas_quota": self.quota[0],
                    "container_replicas_used": self.quota[1] + len(self.groups),
                }
            }
        if not path.startswith(base):
            raise http(404)
        if path == base:
            if method == "GET":
                return {"items": [self.shown(g) for g in self.groups.values()]}
            if body["name"] in self.used:
                raise http(400)
            assert body["autostart_policy"] is False and body["replicas"] == 1
            assert all(
                isinstance(v, str) and 1 <= len(v) <= 1000 for v in body["container"]["environment_variables"].values()
            )
            self.used.add(body["name"])
            self.groups[body["name"]] = {
                **json.loads(json.dumps(body)),
                "priority": body["container"]["priority"],
                "status": "pending",
                "ready_at": self.t + self.prepare,
                "rows": [],
            }
            return self.shown(self.groups[body["name"]])
        name, _, action = path[len(base) + 1 :].partition("/")
        g = self.groups.get(name)
        if g is None:
            raise http(404)
        if method == "DELETE":
            del self.groups[name]
            return None
        if method == "PATCH":
            if "replicas" in body and body["replicas"] != g["replicas"] and self.scales and g["name"] not in self.stuck:
                g["replicas"], g["rows"] = body["replicas"], []
                if body["replicas"] and g["status"] == "running":
                    self.machine(g)
            plan = {k: v for k, v in body.items() if k in ("scheduled-scaling-enabled", "scaling-actions")}
            if any(g.get(k) != v for k, v in plan.items()):  # (the same plan again changes nothing)
                g["armed"] = self.early or any(r["state"] == "running" for r in g["rows"])
            g.update(plan)
            return self.shown(g)
        if action == "instances":
            return {"instances": [{k: v for k, v in r.items() if k != "plan"} for r in g["rows"]]}
        if action.startswith("instances/") and action.endswith("/reallocate"):
            if method != "POST" or action.split("/")[1] not in [r["id"] for r in g["rows"]]:
                raise http(404)
            self.machine(g)
            return None
        if action == "start":
            if g["status"] == "pending":
                raise http(400)
            if self.start_delay:
                g.setdefault("start_at", self.t + self.start_delay)
            else:
                self.begin(g)
            return None
        if action == "stop":
            if self.stops_work and g["name"] not in self.stuck:
                g["status"], g["rows"] = "stopped", []
                g.pop("start_at", None)
            return None
        return self.shown(g)


@pytest.fixture
def cloud():
    return Cloud()


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(os, "fsync", lambda fd: None)


@pytest.fixture
def home(tmp_path):
    return tmp_path / "salad"


def market(cloud, home, **kw):
    api = sm.Api(KEY, "org", "proj", opener=cloud.open, sleep=cloud.sleep, wall=lambda: cloud.t)
    return sm.SaladMarket(
        home, api=api, now=lambda: cloud.t, sleep=cloud.sleep, public_key=lambda: PUB, image="ghcr.io/x/salad:1", **kw
    )


SPEC = {"gpus": [G3090], "priority": "high", "price": 0.20, "dollars": 1.0}


def go(cloud, m, seconds, every=15, until=None):
    """The app's loop: a tick every 15 seconds. Returns every event."""
    events, end = [], cloud.t + seconds
    while cloud.t < end and not (until and until()):
        events += m.tick()
        cloud.sleep(every)
    return events


def rental(m):
    (r,) = m.rentals()
    return r


def rented(cloud, home, spec=None, **kw):
    m = market(cloud, home, **kw)
    m.rent({**SPEC, **(spec or {})}, send_id="s1")
    return m


def running(cloud, home, spec=None, **kw):
    m = rented(cloud, home, spec, **kw)
    go(cloud, m, 3600, until=lambda: rental(m)["state"] == "running")
    assert rental(m)["state"] == "running"
    return m


def group(cloud):
    (g,) = cloud.groups.values()
    return g


def ends(cloud):
    """The minutes at which SaladCloud itself will end the group."""
    g = group(cloud)
    assert g["scheduled-scaling-enabled"] is True and all(a["replicas"] == 0 for a in g["scaling-actions"])
    year, plan = time.gmtime(cloud.t).tm_year, [a["schedule"].split() for a in g["scaling-actions"]]
    return sorted(calendar.timegm((year, int(mo), int(d), int(h), int(m), 0)) for m, h, d, mo, _ in plan)


# ---------------------------------------------------------------- order and start


def test_a_rental_is_made_started_and_runs(cloud, home):
    m = market(cloud, home)
    got = m.rent(SPEC, send_id="s1", note="a run")
    assert got["id"] == f"salad:{group(cloud)['name']}" and got["state"] == "preparing" and got["send"] == "s1"
    body = group(cloud)["container"]
    assert body["image"] == "ghcr.io/x/salad:1" and body["environment_variables"] == {"RULZ_PUBKEY": PUB}
    assert body["priority"] == "high" and body["resources"]["gpu_classes"] == [G3090]
    assert "POST start" not in cloud.calls
    events = go(cloud, m, 900)
    assert cloud.calls.count("POST start") == 1 and rental(m)["state"] == "running"
    assert [e["event"] for e in events] == ["started", "running"]
    assert rental(m)["spent"] == pytest.approx(cloud.bill, abs=0.003) and cloud.bill > 0


def test_the_record_is_on_disk_before_the_order_is_sent(cloud, home):
    m = market(cloud, home)
    seen, opened = [], m.api.open

    def open_(request, timeout):
        if request.get_method() == "POST":
            seen.append(
                (request.full_url.rsplit("/", 1)[-1], json.loads((home / "rentals.json").read_text())["rentals"][0])
            )
        return opened(request, timeout)

    m.api.open = open_
    m.rent(SPEC)
    go(cloud, m, 400)
    assert [(what, r["state"], r["starts"]) for what, r in seen] == [
        ("containers", "asked", 0),
        ("start", "starting", 1),
    ]


@pytest.mark.parametrize(
    "change, said",
    [
        ({"gpus": []}, "GPU"),
        ({"gpus": ["nope"]}, "GPU"),
        ({"priority": "vip"}, "priority"),
        ({"price": None}, "price"),
        ({"price": 0.19}, "price"),
        ({"dollars": 0.01}, "limit"),
        ({"dollars": None}, "limit"),
        ({"dollars": float("nan")}, "limit"),
        ({"window_hours": 0}, "hours"),
        ({"ram_gb": 200}, "RAM"),
        ({"disk_gb": 900}, "disk"),
        ({"countries": ["Germany"]}, "country"),
    ],
)
def test_a_bad_order_creates_nothing(cloud, home, change, said):
    m = market(cloud, home)
    with pytest.raises(rm.MarketError) as e:
        m.rent({**SPEC, **change})
    assert e.value.definite and said.lower() in e.value.message.lower()
    assert not cloud.groups and m.rentals() == [] and "POST containers" not in cloud.calls


@pytest.mark.parametrize(
    ("name", "more", "trains"),
    [
        ("RTX 3090 (24 GB)", {}, True),
        ("RTX 5090 (32 GB)", {"gpu_count": 1}, True),
        ("H100 SXM (80 GB)", {"gpu_count": None}, True),
        ("RTX A5000 (24 GB)", {}, True),
        ("RTX 4090 (24 GB) x2", {"gpu_count": 2}, False),
        ("RX 7900 XTX (24 GB)", {}, False),
        ("AMD Radeon 9070 XT (16 GB)", {}, False),
        ("Instinct MI300X (192 GB)", {}, False),
        ("Arc B580 (12 GB)", {}, False),
        ("", {}, False),
    ],
)
def test_only_single_nvidia_cards_are_offered_and_ordered(cloud, home, name, more, trains):
    cloud.classes[G4090] = {"name": name, **more}
    m = market(cloud, home)
    assert [g["id"] for g in m.gpus()] == [G3090] + [G4090] * trains
    if not trains:
        with pytest.raises(rm.MarketError, match="GPU") as e:
            m.rent({**SPEC, "gpus": [G3090, G4090], "price": 1.0})
        assert e.value.definite and not cloud.groups


def test_a_gpu_says_what_it_has_costs_and_allows(cloud, home):
    cloud.classes[G3090] = {
        "gpu_class_type": "community",
        "is_high_demand": True,
        "min_vcpu": 2,
        "max_vcpu": 8,
        "min_ram": 8192,
        "max_ram": 32000,
        "min_storage": 0,
        "max_storage": 100 * sm.GB,
    }
    gpu = market(cloud, home).gpus()[0]
    assert gpu == {
        "id": G3090,
        "name": "RTX 3090 (24 GB)",
        "vram_gb": 24,
        "type": "community",
        "high_demand": True,
        "prices": {"high": 0.20, "batch": 0.05},
        "limits": {"cpu": [2, 8], "ram_gb": [8, 31], "disk_gb": [20, 100]},
    }
    cloud.prices[G4090] = "free"
    cloud.classes[G4090] = {"max_ram": None, "gpu_class_type": 5, "is_high_demand": None}
    other = market(cloud, home).gpus()[1]
    assert (other["type"], other["high_demand"], other["prices"]) == ("", False, {"batch": 0.05})
    assert other["limits"] == {"cpu": [1, 16], "ram_gb": [4, 60], "disk_gb": [20, 250]}


def test_an_order_stays_within_what_every_chosen_gpu_allows(cloud, home):
    cloud.classes[G3090] = {"max_vcpu": 8, "min_ram": 26 * 1024, "max_storage": 100 * sm.GB}
    cloud.classes[G4090] = {"min_vcpu": 6}
    m, both = market(cloud, home), {**SPEC, "gpus": [G3090, G4090], "price": 0.34}
    for change, said in (({"cpu": 9}, "6 to 8"), ({"ram_gb": 25}, "26 to 60"), ({"disk_gb": 101}, "20 to 100")):
        with pytest.raises(rm.MarketError, match=said):
            m.rent({**both, **change})
    assert m.rent(both)["spec"] == {
        "gpus": [G3090, G4090],
        "priority": "high",
        "cpu": 6,
        "ram_gb": 26,
        "disk_gb": 50,
        "countries": [],
    }
    cloud.classes[G4090]["min_vcpu"] = 10
    with pytest.raises(rm.MarketError, match="do not go together"):
        m.rent(both)


def test_how_many_machines_are_free_is_asked_for_that_order(cloud, home):
    m = market(cloud, home)
    assert m.free({**SPEC, "countries": ["US"], "cpu": 8, "disk_gb": 60}) == {"high": 12, "batch": 40}
    assert cloud.asked == {
        "gpu_classes": [G3090],
        "country_codes": ["us"],
        "cpu": 8,
        "memory": 24 * 1024,
        "storage_amount": 60 * sm.GB,
    }
    m.free(SPEC)
    assert "country_codes" not in cloud.asked and not cloud.groups
    cloud.free = {"available_gpu_high": "many", "available_gpu_low": 0, "on_call_gpu": 3}
    assert m.free(SPEC) == {"low": 0}


def test_an_unknown_number_of_free_machines_is_an_error_without_the_key(cloud, home):
    cloud.trouble.append(("POST", "sce-gpu-availability", 429))
    with pytest.raises(rm.MarketError) as e:
        market(cloud, home).free(SPEC)
    assert KEY not in e.value.message and e.value.kind == "rate"


def test_a_full_quota_says_what_to_do(cloud, home):
    cloud.quota = (3, 3)
    with pytest.raises(rm.MarketError, match="3 machines"):
        market(cloud, home).rent(SPEC)
    assert not cloud.groups


@pytest.mark.parametrize("trouble, made", [("before", False), ("after", True)])
def test_a_lost_answer_to_the_order_is_settled_by_the_name(cloud, home, trouble, made):
    cloud.trouble = [("POST", "/containers", trouble)]
    m = market(cloud, home)
    if made:
        assert m.rent(SPEC)["state"] == "preparing"
    else:
        assert m.rent(SPEC)["state"] == "asked"  # (may still appear)
        events = go(cloud, m, 1200)
        assert events[-1]["event"] == "ended" and rental(m)["state"] == "stopped" and not rental(m)["open"]
        assert "not take" in rental(m)["message"]
    assert cloud.calls.count("POST containers") == 1


def test_a_refused_order_leaves_no_record(cloud, home):
    cloud.trouble = [("POST", "/containers", 403)]
    m = market(cloud, home)
    with pytest.raises(rm.MarketError) as e:
        m.rent(SPEC)
    assert e.value.definite and KEY not in str(e.value) and m.rentals() == []


def test_a_group_that_is_not_what_was_asked_for_is_never_started(cloud, home):
    m = market(cloud, home)
    opened = cloud.answer

    def answer(method, path, body):
        out = opened(method, path, body)
        if method == "GET" and path.endswith(tuple(cloud.groups)) and "container" in out:
            out["container"] = {**out["container"], "resources": {"gpu_classes": [G4090]}}
        return out

    cloud.answer = answer
    with pytest.raises(rm.MarketError, match="GPU"):
        m.rent(SPEC)
    go(cloud, m, 1800)
    assert "POST start" not in cloud.calls and rental(m)["state"] == "stopped"


def test_the_price_is_read_again_right_before_the_start(cloud, home):
    m = rented(cloud, home)
    cloud.prices[G3090] = "0.21"
    events = go(cloud, m, 900)
    assert "POST start" not in cloud.calls and events[-1]["event"] == "ended" and "$0.21" in rental(m)["message"]


def test_a_price_that_rises_while_the_stop_is_planned_starts_nothing(cloud, home):
    m = rented(cloud, home)
    opened = cloud.answer

    def answer(method, path, body):
        if method == "PATCH":
            cloud.prices[G3090] = "0.34"
        return opened(method, path, body)

    cloud.answer = answer
    go(cloud, m, 900)
    assert "POST start" not in cloud.calls and "$0.34" in rental(m)["message"] and cloud.bill == 0


def test_a_price_that_cannot_be_read_waits(cloud, home):
    m = rented(cloud, home)
    cloud.sleep(cloud.prepare)
    cloud.trouble = [("GET", "/gpu-classes", 500)] * 3
    m.tick()
    assert "POST start" not in cloud.calls
    go(cloud, m, 60)
    assert "POST start" in cloud.calls


def test_nothing_is_started_long_after_the_click(cloud, home):
    m = rented(cloud, home)
    cloud.sleep(3 * 3600)
    events = go(cloud, m, 120)
    assert "POST start" not in cloud.calls and events[-1]["event"] == "ended" and rental(m)["state"] == "stopped"


def test_an_image_that_cannot_be_prepared_ends_it(cloud, home):
    m = rented(cloud, home)
    group(cloud)["bad_image"] = True
    events = go(cloud, m, 600)
    assert events[-1]["event"] == "ended" and "image" in rental(m)["message"] and "POST start" not in cloud.calls


@pytest.mark.parametrize("trouble", ["before", "after"])
def test_a_lost_answer_to_the_start(cloud, home, trouble):
    m = rented(cloud, home)
    cloud.trouble = [("POST", "/start", trouble)]
    go(cloud, m, 1200)
    assert rental(m)["state"] == "running" and cloud.calls.count("POST start") == (2 if trouble == "before" else 1)


def test_a_start_that_was_accepted_gets_time_to_show(cloud, home):
    m = rented(cloud, home)
    cloud.start_delay = 500
    go(cloud, m, 1200)
    assert cloud.calls.count("POST start") == 1 and rental(m)["state"] == "running"


def test_an_accepted_start_that_never_shows_is_sent_again(cloud, home):
    m = rented(cloud, home)
    cloud.start_delay = 9e9
    go(cloud, m, 300, until=lambda: "POST start" in cloud.calls)
    group(cloud).pop("start_at")
    cloud.start_delay = 0
    go(cloud, m, 1200)
    assert cloud.calls.count("POST start") == 2 and rental(m)["state"] == "running"


def test_a_start_that_nobody_saw_for_a_minute_still_gets_time(cloud, home):
    m = rented(cloud, home)
    cloud.start_delay = 300
    go(cloud, m, 300, until=lambda: "POST start" in cloud.calls)
    cloud.off = True
    go(cloud, m, 90)
    cloud.off = False
    go(cloud, m, 900)
    assert rental(m)["state"] == "running"


def test_a_click_that_could_not_be_saved_stops_a_start(cloud, home, monkeypatch):
    """The stop comes after SaladCloud's own end was set, and the disk has room again a moment later."""
    m = rented(cloud, home)
    opened, save = cloud.answer, sm._save_json

    def answer(method, path, body):
        if path.endswith("/gpu-classes") and "scaling-actions" in group(cloud):
            cloud.answer = opened
            monkeypatch.setattr(sm, "_save_json", full)
            with pytest.raises(rm.MarketError):
                market(cloud, home).stop(rental(m)["id"])
            monkeypatch.setattr(sm, "_save_json", save)
        return opened(method, path, body)

    cloud.answer = answer
    go(cloud, m, 900)
    assert "POST start" not in cloud.calls and rental(m)["state"] == "stopped"


def test_a_start_that_takes_effect_after_the_planned_end_is_still_ended(cloud, home):
    """The PC went off right after the start, SaladCloud did it late, and its schedule does nothing to a stopped group."""
    m = rented(cloud, home, {"window_hours": 0.5})
    cloud.idle_schedule, cloud.start_delay = False, 5400
    go(cloud, m, 300, until=lambda: "POST start" in cloud.calls)
    cloud.sleep(3 * 24 * 3600)
    assert cloud.nodes == 1 and not group(cloud)["rows"] and cloud.bill <= 0.2 * 1.01
    go(cloud, m, 300)
    assert rental(m)["state"] == "stopped" and rental(m)["spent"] >= cloud.bill - 0.003


def test_a_slow_node_is_left_for_another_one(cloud, home):
    m = rented(cloud, home)
    cloud.download = 4000
    go(cloud, m, 1500, until=lambda: cloud.nodes == 1)
    cloud.download = 60
    go(cloud, m, 3600, until=lambda: rental(m)["state"] == "running")
    assert cloud.nodes == 2 and cloud.calls.count("POST stop") == 1 and rental(m)["starts"] == 2


def test_after_three_slow_nodes_it_gives_up(cloud, home):
    cloud.download = 90_000
    m = rented(cloud, home)
    events = go(cloud, m, 3 * 3600)
    assert cloud.nodes == 3 and events[-1]["event"] == "ended" and rental(m)["state"] == "stopped" and cloud.bill == 0
    assert "three" in rental(m)["message"].lower() or "3" in rental(m)["message"]


def test_an_order_that_was_taken_is_reported_whatever_comes_after(cloud, home, monkeypatch):
    """An error here would tell the caller that nothing was ordered, and the group would start later without a send."""
    m = market(cloud, home)
    monkeypatch.setattr(m, "_advance", lambda rid: 1 / 0)
    assert m.rent(SPEC)["state"] == "asked" and len(cloud.groups) == 1


def test_a_pc_that_slept_in_the_middle_of_a_start_sends_none(cloud, home):
    """SaladCloud's planned end is over by then: nothing would end that machine if the PC slept again."""
    m = rented(cloud, home, {"window_hours": 1})
    cloud.sleep(cloud.prepare)
    put = m._put

    def slow(rec, **change):
        put(rec, **change)
        if change.get("state") == "starting":
            cloud.sleep(3700)

    m._put = slow
    m.tick()
    assert "POST start" not in cloud.calls


def test_a_pc_that_slept_before_a_start_looks_again(cloud, home):
    """The planned end is still ahead after five hours, but the click and the price are old."""
    m = rented(cloud, home, {"dollars": 5})
    cloud.sleep(cloud.prepare)
    set_end = m._set_end

    def slow(*args):
        done = set_end(*args)
        cloud.sleep(5 * 3600)
        return done

    m._set_end = slow
    m.tick()
    m._set_end = set_end
    go(cloud, m, 300)
    assert "POST start" not in cloud.calls and rental(m)["state"] == "stopped"


def test_a_machine_stopped_in_the_portal_while_the_pc_was_offline_stays_stopped(cloud, home):
    m = rented(cloud, home)
    go(cloud, m, 900, until=lambda: rental(m)["state"] == "starting")
    cloud.sleep(300)
    group(cloud).update(status="stopped", rows=[])
    go(cloud, m, 900)
    assert cloud.calls.count("POST start") == 1 and rental(m)["state"] == "stopped"


def test_a_slow_node_that_does_not_stop_is_an_alert(cloud, home):
    m = rented(cloud, home)
    cloud.download, cloud.stops_work, cloud.scales = 1700, False, False
    events = go(cloud, m, 3000)
    assert "stop_failed" in [e["event"] for e in events] and rental(m)["want"] == "stop"


# ---------------------------------------------------------------- SaladCloud's own stop


def test_nothing_starts_without_saladclouds_own_stop(cloud, home):
    m = rented(cloud, home)
    opened = cloud.answer

    def deaf(method, path, body):
        return {} if method == "PATCH" else opened(method, path, body)

    cloud.answer = deaf
    go(cloud, m, 1200)
    assert "POST start" not in cloud.calls and cloud.bill == 0


def test_nothing_starts_without_saladclouds_clock(cloud, home):
    cloud.dated = False
    m = rented(cloud, home)
    go(cloud, m, 1200)
    assert "POST start" not in cloud.calls


@pytest.mark.parametrize("ahead", [0, 7200, -5000])
def test_the_planned_end_moves_forward_while_the_pc_is_on(cloud, home, ahead):
    cloud.ahead = ahead
    m = running(cloud, home, {"window_hours": 2})
    for _ in range(3):
        first = ends(cloud)[0]
        assert cloud.t + ahead + 95 * 60 < first <= cloud.t + ahead + 2 * 3600
        go(cloud, m, 1800)
        assert first < ends(cloud)[0]
    assert cloud.nodes == 1


def test_with_the_pc_off_saladcloud_ends_it(cloud, home):
    m = running(cloud, home, {"window_hours": 2})
    bill = cloud.bill
    cloud.sleep(12 * 3600)
    assert not group(cloud)["rows"] and cloud.bill - bill <= 0.2 * 2.01
    events = go(cloud, m, 300)
    assert events[-1]["event"] == "ended" and "planned" in rental(m)["message"]
    assert rental(m)["spent"] == pytest.approx(cloud.bill, abs=0.02)


@pytest.mark.parametrize("dollars", [0.4, 5.0])
def test_saladclouds_stop_is_set_again_once_the_machine_runs(cloud, home, dollars):
    """Only that has been seen to work on a real machine: one set before the start may count for nothing."""
    cloud.early = False
    m = running(cloud, home, {"dollars": dollars, "window_hours": 8})
    go(cloud, m, 30)
    cloud.sleep(24 * 3600)
    assert not group(cloud)["rows"] and cloud.bill <= min(dollars, 8 * 0.2) * 1.02


def test_a_machine_without_saladclouds_stop_is_an_alert(cloud, home):
    m = running(cloud, home)
    cloud.trouble = [("PATCH", "", 500)] * 3
    group(cloud)["scheduled-scaling-enabled"] = False
    assert [e["event"] for e in m.tick()] == ["no_planned_end"]
    assert "keep this pc on" in rental(m)["alert"].lower()
    m.tick()
    assert not rental(m)["alert"] and ends(cloud)[0] > cloud.t


def test_an_earlier_end_that_saladcloud_does_not_take_is_an_alert(cloud, home):
    """The old one stands: with the PC off, the machine would run on past the limit."""
    m = running(cloud, home, {"window_hours": 8})
    before = ends(cloud)[0]
    cloud.trouble = [("PATCH", "", 500)] * 4
    m.set_limit(rental(m)["id"], rental(m)["spent"] + 0.2)
    events = m.tick()
    assert ends(cloud)[0] == before and "later than the spending limit pays for" in rental(m)["alert"]
    assert "Keep this PC on" in rental(m)["alert"]
    assert [e["event"] for e in events] in (["no_planned_end"], [])  # (once: at the click or at the look after it)
    cloud.trouble = []
    m.tick()
    assert not rental(m)["alert"] and ends(cloud)[0] <= cloud.t + 3600


@pytest.mark.parametrize(
    "date", [(2027, 1, 1, 0, 0), (2027, 6, 30, 23, 41), (2028, 2, 28, 23, 0), (2027, 12, 30, 12, 50)]
)
def test_the_planned_end_goes_on_every_hour_and_never_comes_early(date):
    end = calendar.timegm((*date, 0))
    plan = [a["schedule"] for a in sm.planned(end)]
    assert len(set(plan)) == len(plan) <= 100 and all(a["replicas"] == 0 for a in sm.planned(end))
    assert all(p.rsplit(" ", 1)[0].replace(" ", "").isdigit() for p in plan)  # (the one form that is known to work)
    assert due(plan[0], end) and due(plan[1], end + 600)
    day = 24 * 3600
    assert not any(due(p, at) for p in plan for at in range(end - 4 * day, end, 60))
    hours = range(end // 3600 * 3600 + 3600, end + 3 * day, 3600)
    assert all(any(due(p, at) for p in plan) for at in hours)


def test_the_download_does_not_shorten_what_the_limit_pays_for(cloud, home):
    cloud.download = 900
    m = running(cloud, home, {"dollars": 0.2, "window_hours": 8})
    go(cloud, m, 2 * 3600)
    assert cloud.bill >= 0.2 * 0.97 and "limit" in rental(m)["message"]


def test_a_small_raise_of_the_limit_reaches_saladcloud(cloud, home):
    m = running(cloud, home, {"dollars": 0.2, "window_hours": 8})
    before = ends(cloud)[0]
    m.set_limit(rental(m)["id"], 0.22)
    assert ends(cloud)[0] >= before + 300


def test_a_short_window_is_nearly_whole(cloud, home):
    m = running(cloud, home, {"window_hours": 0.5})
    for _ in range(40):
        go(cloud, m, 60)
        assert ends(cloud)[0] >= cloud.t + 18 * 60


def test_time_that_nobody_saw_is_counted(cloud, home):
    """The machine was replaced, the stop got no answer, and then the PC was off until SaladCloud's own end."""
    m = running(cloud, home, {"window_hours": 2})
    cloud.trouble = [("POST", "/stop", "before")]
    cloud.machine(group(cloud))
    m.tick()
    cloud.sleep(4 * 3600)
    go(cloud, m, 300)
    assert cloud.bill > 0.3 and rental(m)["spent"] >= cloud.bill - 0.003


def test_a_planned_end_that_did_not_work_does_not_hide_the_cost(cloud, home):
    """The PC was off, SaladCloud did not end the machine, and somebody stopped it in the Portal hours later."""
    m = running(cloud, home, {"window_hours": 0.5})
    cloud.ignore_schedule = True
    cloud.sleep(10 * 3600)
    group(cloud).update(status="stopped", rows=[])
    go(cloud, m, 300)
    assert rental(m)["state"] == "stopped" and rental(m)["spent"] >= cloud.bill - 0.003 > 1.9


def test_a_stop_right_before_the_pc_goes_off_is_not_counted_until_the_planned_end(cloud, home):
    m = running(cloud, home)
    m.stop(rental(m)["id"])
    cloud.sleep(12 * 3600)
    go(cloud, m, 300)
    assert rental(m)["state"] == "stopped" and cloud.bill - 0.003 <= rental(m)["spent"] <= cloud.bill + 0.02


def test_a_stop_after_hours_that_nobody_saw_hides_no_cost(cloud, home):
    """The PC wakes up, and the click comes while the network is still coming up: only the stop itself gets through."""
    m = running(cloud, home)
    cloud.sleep(5 * 3600)
    cloud.trouble = [("GET", "", "before")] * 3
    m.stop(rental(m)["id"])
    assert not cloud.trouble and not group(cloud)["rows"]
    go(cloud, m, 300)
    assert cloud.bill > 0.99 and cloud.bill - 0.003 <= rental(m)["spent"] <= cloud.bill + 0.02


def test_a_stop_that_was_taken_and_did_nothing_hides_no_cost(cloud, home):
    m = running(cloud, home, {"window_hours": 0.5})
    cloud.stops_work, cloud.scales, cloud.ignore_schedule = False, False, True
    m.stop(rental(m)["id"])
    go(cloud, m, 300)
    cloud.sleep(10 * 3600)
    group(cloud).update(status="stopped", rows=[])
    go(cloud, m, 300)
    assert rental(m)["state"] == "stopped" and rental(m)["spent"] >= cloud.bill - 0.003 > 1.9


@pytest.mark.parametrize("minute, late", [(0, 1200), (38, 1800)])
def test_a_machine_that_started_after_the_planned_end_is_counted(cloud, home, minute, late):
    cloud.sleep(minute * 60)  # (the planned end is just before the full hour, and the machine runs until the next one)
    m = rented(cloud, home, {"dollars": 0.05})  # (15 minutes)
    cloud.idle_schedule, cloud.start_delay = False, late
    go(cloud, m, 300, until=lambda: "POST start" in cloud.calls)
    cloud.sleep(12 * 3600)
    go(cloud, m, 300)
    assert 0 < cloud.bill - 0.003 <= rental(m)["spent"] <= 0.22


def test_a_stop_that_never_arrived_hides_no_cost(cloud, home):
    """Clicked right after the start, offline, and then the PC was off until SaladCloud's own end."""
    m = rented(cloud, home, {"window_hours": 2})
    cloud.start_delay = 100
    go(cloud, m, 300, until=lambda: "POST start" in cloud.calls)
    go(cloud, m, 30)
    cloud.off = True
    m.stop(rental(m)["id"])
    cloud.sleep(12 * 3600)
    cloud.off = False
    go(cloud, m, 300)
    assert cloud.bill > 0.3 and rental(m)["state"] == "stopped" and rental(m)["spent"] >= cloud.bill - 0.003


def test_a_later_end_without_an_answer_is_counted(cloud, home):
    m = running(cloud, home, {"dollars": 0.2, "window_hours": 8})
    opened = cloud.answer

    def answer(method, path, body):  # (the change arrives, and then the network is gone)
        out = opened(method, path, body)
        if method == "PATCH":
            cloud.off = True
            raise TimeoutError
        return out

    cloud.answer = answer
    m.set_limit(rental(m)["id"], 1.0)
    cloud.sleep(12 * 3600)
    cloud.off, cloud.answer = False, opened
    go(cloud, m, 300)
    assert cloud.bill > 0.9 and rental(m)["spent"] >= cloud.bill - 0.003


def test_the_next_node_is_only_asked_for_once_the_group_is_stopped(cloud, home):
    """A group that was set to 0 machines says "running" still: setting it back to 1 would start one, past every check."""
    m = rented(cloud, home)
    cloud.download, cloud.stops_work = 4000, False
    go(cloud, m, 2400)
    assert group(cloud)["replicas"] == 0 and cloud.nodes == 1 and rental(m)["state"] == "leaving"
    cloud.stops_work, cloud.download = True, 60
    go(cloud, m, 600)
    assert cloud.nodes == 2 and rental(m)["state"] == "running" and group(cloud)["replicas"] == 1


def test_the_limit_is_the_last_planned_end(cloud, home):
    running(cloud, home, {"dollars": 0.2, "window_hours": 8})  # one hour
    assert ends(cloud)[0] <= cloud.t + 3600
    cloud.sleep(8 * 3600)
    assert cloud.bill <= 0.2 * 1.02


def test_at_the_limit_the_app_stops_it(cloud, home):
    cloud.ignore_schedule = True
    m = running(cloud, home, {"dollars": 0.2, "window_hours": 8})
    events = go(cloud, m, 2 * 3600)
    assert "limit" in rental(m)["message"] and rental(m)["state"] == "stopped" and not group(cloud)["rows"]
    assert cloud.bill <= 0.2 * 1.02 and [e["event"] for e in events] == ["limit_near", "ended"]


def test_a_raised_limit_goes_on(cloud, home):
    m = running(cloud, home, {"dollars": 0.2, "window_hours": 8})
    m.set_limit(rental(m)["id"], 0.6)
    go(cloud, m, 2 * 3600)
    assert rental(m)["state"] == "running" and ends(cloud)[0] > cloud.t


def test_a_schedule_that_somebody_changed_is_set_again(cloud, home):
    m = running(cloud, home)
    group(cloud)["scheduled-scaling-enabled"] = False
    go(cloud, m, 60)
    assert ends(cloud)[0] > cloud.t


def test_a_price_that_rises_during_the_run_brings_the_limit_closer(cloud, home):
    m = running(cloud, home, {"dollars": 0.4, "window_hours": 8})
    cloud.prices[G3090] = "0.40"
    events = go(cloud, m, 7200)
    assert rental(m)["state"] == "stopped" and cloud.bill <= 0.44 and "price" in [e["event"] for e in events]


# ---------------------------------------------------------------- the end


def test_a_stop_is_confirmed(cloud, home):
    m = running(cloud, home)
    done = m.stop(rental(m)["id"])
    assert done["ok"] and not group(cloud)["rows"] and rental(m)["state"] == "stopping"
    events = go(cloud, m, 60)
    assert rental(m)["state"] == "stopped" and [e["event"] for e in events] == ["ended"] and not rental(m)["open"]
    calls = len(cloud.calls)
    go(cloud, m, 1800)
    assert len(cloud.calls) - calls < 80  # looked at for 15 minutes more, then left alone
    calls = len(cloud.calls)
    go(cloud, m, 600)
    assert len(cloud.calls) == calls


@pytest.mark.parametrize("trouble", ["before", "after", 500, 429, 400])
def test_a_stop_without_an_answer_is_asked_again(cloud, home, trouble):
    m = running(cloud, home)
    cloud.trouble = [("POST", "/stop", trouble)]
    m.stop(rental(m)["id"])
    go(cloud, m, 300)
    assert rental(m)["state"] == "stopped" and not group(cloud)["rows"]


def test_a_stop_while_offline_is_done_later(cloud, home):
    m = running(cloud, home)
    cloud.off = True
    m.stop(rental(m)["id"])
    events = go(cloud, m, 900)
    assert rental(m)["state"] == "stopping" and [e["event"] for e in events] == ["unseen", "stop_failed"]
    assert "portal.salad.com" in rental(m)["alert"]
    cloud.off = False
    go(cloud, m, 120)
    assert rental(m)["state"] == "stopped" and not rental(m)["alert"]


def test_a_stop_that_does_nothing_has_a_second_way(cloud, home):
    m = running(cloud, home)
    cloud.stops_work = False
    m.stop(rental(m)["id"])
    events = go(cloud, m, 300)
    assert group(cloud)["replicas"] == 0 and [e["event"] for e in events] == ["ended"]


def test_a_stop_that_does_nothing_at_all_is_an_alert_and_goes_on(cloud, home):
    m = running(cloud, home)
    cloud.stops_work = cloud.scales = False
    m.stop(rental(m)["id"])
    events = go(cloud, m, 900)
    assert [e["event"] for e in events] == ["stop_failed"] and cloud.calls.count("POST stop") > 3
    cloud.stops_work = True
    go(cloud, m, 120)
    assert rental(m)["state"] == "stopped"


@pytest.mark.parametrize("when", [0, 100, 260, 300, 500])
def test_a_stop_at_any_moment_leaves_nothing_running(cloud, home, when):
    m = rented(cloud, home)
    go(cloud, m, when)
    m.stop(rental(m)["id"])
    go(cloud, m, 1800)
    assert rental(m)["state"] == "stopped" and not group(cloud)["rows"]


def test_a_full_disk_does_not_stop_a_stop(cloud, home, monkeypatch):
    m = running(cloud, home)

    def full(*a):
        raise OSError("No space left on device")

    monkeypatch.setattr(sm, "_save_json", full)
    with pytest.raises(rm.MarketError, match="could not be saved"):
        m.stop(rental(m)["id"])
    assert not group(cloud)["rows"]


def test_a_stop_that_could_not_be_saved_is_kept_in_mind(cloud, home, monkeypatch):
    """The image is still being prepared: when the disk has room again, the machine must not be started."""
    m = rented(cloud, home)
    save = sm._save_json

    def full(*a):
        raise OSError("No space left on device")

    monkeypatch.setattr(sm, "_save_json", full)
    with pytest.raises(rm.MarketError):
        m.stop(rental(m)["id"])
    go(cloud, m, 60)
    monkeypatch.setattr(sm, "_save_json", save)
    go(cloud, m, 1200)
    assert "POST start" not in cloud.calls and rental(m)["state"] == "stopped"


def full(*a):
    raise OSError("No space left on device")


def test_another_window_knows_of_a_stop_that_could_not_be_saved(cloud, home, monkeypatch):
    """The disk is full, the network is down, and the window with the click is closed."""
    m, other = running(cloud, home), market(cloud, home)
    cloud.off = True
    monkeypatch.setattr(sm, "_save_json", full)
    with pytest.raises(rm.MarketError) as e:
        m.destroy(rental(m)["id"])
    assert "could not be sent" in e.value.message and "was sent" not in e.value.message
    del m
    cloud.off = False
    go(cloud, other, 120)
    assert not group(cloud)["rows"]
    monkeypatch.undo()
    monkeypatch.setattr(os, "fsync", lambda fd: None)
    go(cloud, other, 300)
    assert rental(other)["want"] == "gone" and not cloud.groups
    assert sorted(p.name for p in home.iterdir()) == ["act.lock", "rentals.json", "rentals.json.lock"]


def test_a_stop_that_could_not_be_saved_says_whether_it_was_sent(cloud, home, monkeypatch):
    m = running(cloud, home)
    monkeypatch.setattr(sm, "_save_json", full)
    with pytest.raises(rm.MarketError, match="SaladCloud took the stop"):
        m.stop(rental(m)["id"])
    assert not group(cloud)["rows"]


def test_no_folder_for_notes_does_not_hold_up_a_stop(cloud, home, monkeypatch):
    m, other = running(cloud, home), running(Cloud(), home.parent / "b")

    def nowhere():
        raise FileNotFoundError("No usable temporary directory found")

    monkeypatch.setattr(sm.tempfile, "gettempdir", nowhere)
    monkeypatch.setattr(sm, "_save_json", full)
    with pytest.raises(rm.MarketError, match="SaladCloud took the stop"):
        m.stop(rental(m)["id"])
    assert not group(cloud)["rows"] and other.tick() is not None


@pytest.mark.parametrize("want", ["stop", "destroy"])
def test_a_stop_with_a_list_that_cannot_be_read_goes_out_both_ways(cloud, home, want):
    """Without the record nothing asks again, so both ways to end it are used at once."""
    m = running(cloud, home)
    rid = rental(m)["id"]
    m.path.write_text("{")
    cloud.calls.clear()
    with pytest.raises(rm.MarketError, match="SaladCloud took the stop"):
        getattr(m, want)(rid)
    assert "POST stop" in cloud.calls and group(cloud)["replicas"] == 0 and not group(cloud)["rows"]


def test_a_stop_of_a_group_without_a_record_promises_nothing(cloud, home, monkeypatch):
    hand_made(cloud)
    monkeypatch.setattr(sm, "_save_json", full)
    cloud.stops_work = cloud.scales = False
    cloud.trouble = [("POST", "/stop", 500), ("PATCH", "", 500)]
    with pytest.raises(rm.MarketError, match="could not be sent") as e:
        market(cloud, home).stop("salad:by-hand")
    assert "keeps trying" not in e.value.message and "leave the app" not in e.value.message.lower()


def test_a_limit_for_a_group_made_by_hand_does_not_end_it(cloud, home):
    hand_made(cloud)
    m = market(cloud, home)
    with pytest.raises(rm.MarketError):
        m.set_limit("salad:by-hand", 1.0)
    go(cloud, m, 300)
    assert group(cloud)["rows"] and not m.rentals()


def test_the_user_hears_that_saladclouds_plan_still_ends_a_restarted_group(cloud, home):
    m = running(cloud, home, {"window_hours": 1})
    m.stop(rental(m)["id"])
    go(cloud, m, 60)
    cloud.sleep(5 * 3600 + 600)
    group(cloud)["replicas"] = 1
    cloud.begin(group(cloud))
    cloud.sleep(300)
    (event,) = go(cloud, m, 30)
    assert event["event"] == "running_again" and "next full hour" in event["text"]


def test_a_machine_that_the_user_started_much_later_is_left_alone(cloud, home):
    m = running(cloud, home, {"window_hours": 1})
    m.stop(rental(m)["id"])
    go(cloud, m, 60)
    cloud.sleep(24 * 3600)
    group(cloud).update({"status": "running", "scheduled-scaling-enabled": False})
    cloud.machine(group(cloud))
    events = go(cloud, market(cloud, home), 600)
    assert group(cloud)["rows"] and [e["event"] for e in events] == ["running_again"]


def test_a_full_disk_does_not_lift_the_limit(cloud, home, monkeypatch):
    cloud.ignore_schedule = True
    m = running(cloud, home, {"dollars": 0.2})

    def full(*a):
        raise OSError("No space left on device")

    monkeypatch.setattr(sm, "_save_json", full)
    events = go(cloud, m, 2 * 3600)
    assert not group(cloud)["rows"] and cloud.bill <= 0.2 * 1.02 and [e["event"] for e in events] == ["trouble"]


def test_one_damaged_record_does_not_keep_the_others_from_being_ended(cloud, home):
    m = running(cloud, home)
    data = json.loads((home / "rentals.json").read_text())
    data["rentals"].insert(0, {"id": "salad:rulz-trainer-00000000", "state": "running", "want": "run"})
    (home / "rentals.json").write_text(json.dumps(data))
    group(cloud).update(status="stopped", rows=[])
    events = go(cloud, m, 120)
    assert sorted(e["event"] for e in events) == ["ended", "trouble"]


def test_the_last_look_after_a_stop_waits_for_the_app(cloud, home):
    """The app was closed right after the stop, and the machine showed up after that."""
    m = running(cloud, home)
    m.stop(rental(m)["id"])
    go(cloud, m, 60)
    group(cloud)["status"] = "running"
    cloud.machine(group(cloud))
    cloud.sleep(3600)
    go(cloud, market(cloud, home), 300)
    assert not group(cloud)["rows"] and rental(m)["state"] == "stopped"


def test_nobody_looking_is_shown(cloud, home):
    m = running(cloud, home)
    assert not rental(m)["alert"]
    cloud.sleep(1200)
    assert "20 minutes" in rental(m)["alert"]


def test_a_project_that_cannot_be_read_any_more_can_be_forgotten(cloud, home):
    m = running(cloud, home)
    old = rental(m)["id"]
    with pytest.raises(rm.MarketError, match="stop"):
        m.forget(old)
    m = sm.SaladMarket(
        home,
        api=sm.Api(KEY, "org", "new", opener=cloud.open, sleep=cloud.sleep, wall=lambda: cloud.t),
        now=lambda: cloud.t,
        sleep=cloud.sleep,
        public_key=lambda: PUB,
        image="i",
    )
    opened = cloud.answer

    def answer(method, path, body):
        if "/projects/new/" in path + "/":
            return {"items": []}
        if "/projects/proj" in path:
            raise http(403)
        return opened(method, path, body)

    cloud.answer = answer
    go(cloud, m, 600)
    (row,) = m.instances()
    assert row["id"] == old and rm.at_rest(row) is None
    m.forget(old)
    assert rental(m)["state"] == "gone" and m.instances() == []
    cloud.answer = opened  # (access is back, and the machine still runs)
    m = market(cloud, home)
    assert m.instances()[0]["billing"]
    m.stop(old)
    go(cloud, m, 120)
    assert not group(cloud)["rows"] and rental(m)["state"] == "stopped"


def test_a_stop_of_a_machine_that_was_left_alone_is_tried_again(cloud, home, monkeypatch):
    m = running(cloud, home)
    rid = rental(m)["id"]
    cloud.off = True
    go(cloud, m, 900)
    m.forget(rid)
    cloud.off = False
    cloud.trouble = [("POST", "/stop", 500), ("PATCH", "", 500)]
    save = sm._save_json
    monkeypatch.setattr(sm, "_save_json", full)
    with pytest.raises(rm.MarketError, match="keeps trying"):
        m.stop(rid)
    monkeypatch.setattr(sm, "_save_json", save)
    assert group(cloud)["rows"]
    go(cloud, m, 300)
    assert not group(cloud)["rows"]


def test_an_order_that_is_refused_during_a_look_is_no_trouble(cloud, home, monkeypatch):
    """Nothing was ordered, so there is nothing to look after."""
    m = rented(cloud, home)
    assert not rental(m)["starts"]
    empty = {**json.loads(m.path.read_text(encoding="utf-8")), "rentals": []}
    clicked_meanwhile(m, monkeypatch, "_count", lambda: m.path.write_text(json.dumps(empty), encoding="utf-8"))
    assert m.tick() == [] and m.rentals() == []


def test_a_short_failure_is_no_reason_to_forget(cloud, home):
    m = running(cloud, home)
    cloud.off = True
    go(cloud, m, 30)
    with pytest.raises(rm.MarketError, match="stop"):
        m.forget(rental(m)["id"])


def test_a_stop_that_could_not_be_sent_is_made_up_for_once_the_records_can_be_read(cloud, home):
    """The app was started again since the order, with another project in the settings: it does not know this one."""
    first = running(cloud, home)
    rid, kept = rental(first)["id"], first.path.read_text(encoding="utf-8")
    api = sm.Api(KEY, "org", "new", opener=cloud.open, sleep=cloud.sleep, wall=lambda: cloud.t)
    m = sm.SaladMarket(home, api=api, now=lambda: cloud.t, sleep=cloud.sleep, public_key=lambda: PUB, image="i")
    m.path.write_text("{", encoding="utf-8")
    with pytest.raises(rm.MarketError, match="could not be sent"):
        m.stop(rid, project=sm.mark(("org", "proj")))
    assert group(cloud)["rows"]
    m.path.write_text(kept, encoding="utf-8")
    go(cloud, m, 300)
    assert not group(cloud)["rows"]


def test_a_short_failure_in_another_project_is_a_failed_list(cloud, home):
    running(cloud, home)
    api = sm.Api(KEY, "org", "new", opener=cloud.open, sleep=cloud.sleep, wall=lambda: cloud.t)
    m = sm.SaladMarket(home, api=api, now=lambda: cloud.t, sleep=cloud.sleep, public_key=lambda: PUB, image="i")
    opened = cloud.answer
    cloud.answer = lambda method, path, body: {"items": []} if "/projects/new/" in path else opened(method, path, body)
    assert len(m.instances()) == 1
    cloud.trouble = [("GET", "/proj/containers", 500)] * 3
    with pytest.raises(rm.MarketError):
        m.instances()


def test_an_order_called_off_while_the_image_is_prepared(cloud, home):
    cloud.prepare = 1200
    m = rented(cloud, home)
    go(cloud, m, 60)
    m.stop(rental(m)["id"])
    events = go(cloud, m, 3600)
    assert [e["event"] for e in events] == ["ended"] and rental(m)["state"] == "stopped"
    assert "POST start" not in cloud.calls and "POST stop" not in cloud.calls


def test_a_wrong_pc_clock_stops_nothing(cloud, home):
    m = running(cloud, home, {"dollars": 0.2})
    cloud.t += 9 * 3600  # (and SaladCloud's stays)
    cloud.ahead -= 9 * 3600
    cloud.off = True
    m = market(cloud, home)
    go(cloud, m, 120)
    cloud.off = False
    go(cloud, m, 120)
    assert rental(m)["state"] == "running" and rental(m)["spent"] < 0.05


def test_a_stop_that_meets_a_start(cloud, home):
    """The click comes after the loop looked whether the machine is wanted, and just before its start arrives."""
    m = rented(cloud, home)
    cloud.sleep(cloud.prepare)
    opened, other = cloud.answer, market(cloud, home)

    def answer(method, path, body):
        if path.endswith("/start"):
            cloud.answer = opened
            other.stop(rental(other)["id"])
        return opened(method, path, body)

    cloud.answer = answer
    go(cloud, m, 900)
    assert rental(m)["want"] == "stop" and rental(m)["state"] == "stopped" and not group(cloud)["rows"]


def test_a_machine_that_shows_up_after_the_stop_is_stopped_again(cloud, home):
    m = running(cloud, home)
    m.stop(rental(m)["id"])
    go(cloud, m, 60)
    group(cloud)["status"] = "running"
    cloud.machine(group(cloud))
    go(cloud, m, 300)
    assert rental(m)["state"] == "stopped" and not group(cloud)["rows"]


def test_a_group_stopped_in_the_portal(cloud, home):
    m = running(cloud, home)
    group(cloud).update(status="stopped", rows=[])
    events = go(cloud, m, 120)
    assert events[-1]["event"] == "ended" and "outside" in rental(m)["message"] and cloud.calls.count("POST start") == 1


def test_a_machine_that_is_taken_away_ends_it(cloud, home):
    m = running(cloud, home)
    cloud.machine(group(cloud))
    events = go(cloud, m, 300)
    assert [e["event"] for e in events] == ["lost", "ended"] and not group(cloud)["rows"]
    assert "taken" in rental(m)["message"] and rental(m)["moves"] == 1


# -------- a machine that is taken away, and a run that may go on


def test_a_machine_that_is_taken_away_is_replaced_within_the_same_rental(cloud, home):
    m = running(cloud, home, {"moves": 5})
    first = rental(m)
    assert first["turn"] == 1 and first["moves_max"] == 5
    cloud.machine(group(cloud))
    events = go(cloud, m, 100)
    assert rental(m)["state"] == "moving" and rental(m)["machine"] is None and rental(m)["want"] == "run"
    billed = cloud.bill
    events += go(cloud, m, 600)
    now = rental(m)
    assert [e["event"] for e in events] == ["moved", "running"]
    assert now["state"] == "running" and now["moves"] == 1 and now["turn"] == 2
    assert now["machine"] == {"id": "i2", "machine": "m2"} != first["machine"]
    assert cloud.calls.count("POST start") == 1 and cloud.calls.count("POST containers") == 1
    assert now["spent"] == pytest.approx(cloud.bill, abs=0.004) and cloud.bill > billed


def test_the_search_for_another_machine_costs_nothing(cloud, home):
    m = running(cloud, home, {"moves": 5})
    group(cloud)["rows"] = []
    go(cloud, m, 60)
    spent, billed = rental(m)["spent"], cloud.bill
    go(cloud, m, 1200)
    assert rental(m)["state"] == "moving" and cloud.bill == billed and rental(m)["spent"] == spent


def test_the_limit_and_saladclouds_end_hold_on_the_next_machine(cloud, home):
    m = running(cloud, home, {"moves": 5, "dollars": 0.4})
    go(cloud, m, 1800)
    cloud.machine(group(cloud))
    go(cloud, m, 1200, until=lambda: rental(m)["turn"] == 2)
    now = rental(m)
    assert now["held"] == "machine" and now["end"] == ends(cloud)[0]
    go(cloud, m, 3 * 3600)
    assert "limit" in rental(m)["message"] and rental(m)["state"] == "stopped" and not group(cloud)["rows"]
    assert cloud.bill <= 0.41


def test_until_the_next_machine_runs_its_end_counts_as_unconfirmed(cloud, home):
    m = running(cloud, home, {"moves": 5})
    assert m._sure_end(rental(m))
    group(cloud)["rows"] = []
    go(cloud, m, 60)
    assert rental(m)["state"] == "moving" and not m._sure_end(rental(m))


def test_with_the_pc_off_the_next_machine_ends_at_the_planned_time(cloud, home):
    m = running(cloud, home, {"moves": 5, "window_hours": 1})
    cloud.machine(group(cloud))
    go(cloud, m, 60)
    cloud.sleep(5 * 3600)
    assert not group(cloud)["rows"]
    go(cloud, m, 300)
    assert rental(m)["state"] == "stopped" and "planned time" in rental(m)["message"]


def test_when_no_move_is_left_the_rental_ends(cloud, home):
    m = running(cloud, home, {"moves": 2})
    events = []
    for _ in range(3):
        cloud.machine(group(cloud))
        events += go(cloud, m, 900)
    assert [e["event"] for e in events if e["event"] != "running"] == ["moved", "moved", "lost", "ended"]
    assert rental(m)["state"] == "stopped" and not group(cloud)["rows"] and rental(m)["moves"] == 3
    assert "2 times before" in rental(m)["message"]


@pytest.mark.parametrize("moves", (-1, 21, 1.5, "x", True))
def test_a_bad_number_of_moves_orders_nothing(cloud, home, moves):
    with pytest.raises(rm.MarketError):
        market(cloud, home).rent({**SPEC, "moves": moves})
    assert not cloud.groups


def test_a_rental_from_before_ends_as_it_did(cloud, home):
    m = running(cloud, home)
    data = json.loads((home / "rentals.json").read_text())
    for field in ("moves_max", "turn", "moved_at", "asked_at"):
        del data["rentals"][0][field]
    (home / "rentals.json").write_text(json.dumps(data))
    go(cloud, m, 60)
    cloud.machine(group(cloud))
    events = go(cloud, m, 300)
    assert [e["event"] for e in events] == ["lost", "ended"] and rental(m)["state"] == "stopped"


def test_a_replacement_that_does_not_get_ready_is_given_back(cloud, home):
    m = running(cloud, home, {"moves": 5})
    cloud.machine(group(cloud), slow=9000)
    go(cloud, m, sm.NODE_WAIT + 120)
    assert cloud.calls.count("POST reallocate") == 1 and cloud.nodes == 3
    go(cloud, m, 600)
    now = rental(m)
    assert now["state"] == "running" and now["machine"]["id"] == "i3" and now["turn"] == 2 and now["moves"] == 1


def test_a_replacement_without_a_node_is_waited_for(cloud, home):
    m = running(cloud, home, {"moves": 5})
    cloud.machine(group(cloud))
    group(cloud)["rows"][0]["plan"] = [("allocating", cloud.t + 2 * 3600), ("running", 9e12)]
    go(cloud, m, 2 * 3600 - 60)
    assert "POST reallocate" not in cloud.calls and rental(m)["state"] == "moving"
    go(cloud, m, 300)
    assert rental(m)["state"] == "running"


def test_a_search_without_an_end_is_given_up(cloud, home):
    m = running(cloud, home, {"moves": 5, "window_hours": 24})
    group(cloud)["rows"] = []
    billed = cloud.bill
    go(cloud, m, sm.MOVE_WAIT + 600)
    assert rental(m)["state"] == "stopped" and "6 hours" in rental(m)["message"] and cloud.bill - billed < 0.01


def test_a_machine_that_comes_back_is_the_same_one(cloud, home):
    m = running(cloud, home, {"moves": 5})
    row = group(cloud)["rows"][0]
    group(cloud)["rows"] = []
    go(cloud, m, 60)
    assert rental(m)["state"] == "moving"
    group(cloud)["rows"] = [row]
    go(cloud, m, 60)
    now = rental(m)
    assert now["state"] == "running" and now["machine"]["id"] == "i1" and now["turn"] == 1


def test_the_old_machine_beside_its_replacement_is_not_taken_again(cloud, home):
    m = running(cloud, home, {"moves": 5})
    old = group(cloud)["rows"][0]
    cloud.machine(group(cloud))
    group(cloud)["rows"].insert(0, old)
    go(cloud, m, 90)
    assert rental(m)["state"] == "moving"
    go(cloud, m, 300)
    assert rental(m)["machine"]["id"] == "i2" and rental(m)["turn"] == 2
    go(cloud, m, 1800)
    assert rental(m)["moves"] == 1 and rental(m)["spent"] >= cloud.bill - 0.003  # (both are billed)
    group(cloud)["rows"].pop()
    go(cloud, m, 90)
    assert rental(m)["machine"]["id"] == "i1" and rental(m)["turn"] == 3


def test_an_old_machine_that_shows_up_now_and_then_is_not_taken_back(cloud, home):
    """Two looks in a row have to show it, not two in all."""
    m = running(cloud, home, {"moves": 5})
    row = group(cloud)["rows"][0]
    group(cloud)["rows"] = []
    go(cloud, m, 60)
    for _ in range(6):
        for rows in ([row], [], []):
            group(cloud)["rows"] = rows
            go(cloud, m, 15)
            assert rental(m)["state"] == "moving"


def test_a_machine_that_comes_back_uses_up_no_move(cloud, home):
    """Nothing of the run is lost."""
    m = running(cloud, home, {"moves": 1})
    row = group(cloud)["rows"][0]
    for _ in range(3):
        group(cloud)["rows"] = []
        go(cloud, m, 60)
        assert rental(m)["state"] == "moving" and rental(m)["moves"] == 1
        group(cloud)["rows"] = [row]
        go(cloud, m, 60)
        assert rental(m)["state"] == "running" and rental(m)["moves"] == 0


def test_only_the_replacement_is_given_back(cloud, home):
    m = running(cloud, home, {"moves": 5})
    old = group(cloud)["rows"][0]
    old["plan"] = [("creating", 9e12)]
    cloud.machine(group(cloud), slow=9000)
    group(cloud)["rows"].insert(0, old)
    asked, real = [], cloud.answer

    def answer(method, path, body):
        if path.endswith("/reallocate"):
            asked.append(path.split("/")[-2])
        return real(method, path, body)

    cloud.answer = answer
    go(cloud, m, sm.NODE_WAIT + 120)
    assert asked == ["i2"]


def test_while_the_old_machine_is_still_listed_as_running_nothing_says_that_it_costs_nothing(cloud, home):
    m = running(cloud, home, {"moves": 5})
    old = group(cloud)["rows"][0]
    cloud.machine(group(cloud))
    group(cloud)["rows"].insert(0, old)
    (event,) = go(cloud, m, 60)
    assert event["event"] == "moved" and "not billed" not in event["text"] and "may still be billed" in event["text"]
    group(cloud)["rows"].pop(0)
    go(cloud, m, 300)
    group(cloud)["rows"] = []
    (event,) = go(cloud, m, 60)
    assert event["event"] == "moved" and event["text"].endswith("That is not billed.")


def test_two_machines_that_run_at_once_are_said(cloud, home):
    m = running(cloud, home, {"moves": 5})
    old = group(cloud)["rows"][0]
    cloud.machine(group(cloud))
    group(cloud)["rows"].insert(0, old)
    go(cloud, m, 300)
    assert rental(m)["machine"]["id"] == "i2" and not rental(m)["alert"]  # (for a moment that is usual)
    events = go(cloud, m, 600)
    assert "2 machines" in rental(m)["alert"] and "All of them are billed" in rental(m)["alert"]
    assert [e["event"] for e in events] == ["two"] and events[0]["text"] == rental(m)["alert"]
    both = group(cloud)["rows"]
    group(cloud)["rows"] = both[1:]
    assert go(cloud, m, 60) == [] and not rental(m)["alert"]
    group(cloud)["rows"] = both
    go(cloud, m, 900)
    assert rental(m)["alert"]
    group(cloud)["rows"] = []
    go(cloud, m, 60)
    assert rental(m)["state"] == "moving" and not rental(m)["alert"]


def test_with_two_machines_at_once_and_the_pc_off_the_limit_holds(cloud, home):
    m = running(cloud, home, {"moves": 5, "dollars": 0.4, "window_hours": 24})
    old = group(cloud)["rows"][0]
    cloud.machine(group(cloud))
    group(cloud)["rows"].insert(0, old)
    go(cloud, m, 900, until=lambda: rental(m)["turn"] == 2)
    go(cloud, m, 60)
    cloud.sleep(24 * 3600)
    assert not group(cloud)["rows"] and cloud.bill <= 0.41


@pytest.mark.parametrize("left", (1, 0))
def test_time_in_which_two_machines_ran_counts_for_both_when_one_is_gone_at_the_next_look(cloud, home, left):
    m = running(cloud, home, {"moves": 5, "dollars": 3, "window_hours": 24})
    old = group(cloud)["rows"][0]
    cloud.machine(group(cloud))
    group(cloud)["rows"].insert(0, old)
    go(cloud, m, 900, until=lambda: rental(m)["turn"] == 2)
    go(cloud, m, 60)
    assert len(group(cloud)["rows"]) == 2 and rental(m)["on"] == 2
    cloud.sleep(3600)
    group(cloud)["rows"] = group(cloud)["rows"][1:][:left]
    go(cloud, m, 60)
    assert rental(m)["spent"] >= cloud.bill - 0.001


def test_a_group_that_is_stopped_during_the_search_ends_it(cloud, home):
    m = running(cloud, home, {"moves": 5})
    group(cloud)["rows"] = []
    go(cloud, m, 60)
    group(cloud)["status"] = "stopped"
    go(cloud, m, 300)
    assert rental(m)["state"] == "stopped" and "outside the app" in rental(m)["message"]


@pytest.mark.parametrize("want", ("stop", "destroy"))
def test_a_stop_during_the_search_leaves_nothing_running(cloud, home, want):
    m = running(cloud, home, {"moves": 5})
    cloud.machine(group(cloud))
    go(cloud, m, 60)
    getattr(m, want)(rental(m)["id"])
    billed = cloud.bill
    go(cloud, m, 3600)
    assert rental(m)["state"] == ("stopped" if want == "stop" else "gone") and cloud.bill == billed
    assert not any(g["rows"] for g in cloud.groups.values())


def test_a_new_disk_under_the_same_machine_is_a_move(cloud, home):
    m = running(cloud, home, {"moves": 1})
    rid, machine = rental(m)["id"], rental(m)["machine"]["id"]
    m.emptied(rid, "another one")
    go(cloud, m, 60)
    assert rental(m)["turn"] == 1 and rental(m)["moves"] == 0
    m.emptied(rid, machine)
    events = go(cloud, m, 60)
    now = rental(m)
    assert [e["event"] for e in events] == ["moved", "running"] and now["state"] == "running"
    assert now["turn"] == 2 and now["moves"] == 1 and now["machine"]["id"] == machine
    m.emptied(rid, machine)
    events = go(cloud, m, 300)
    assert "lost" in [e["event"] for e in events] and rental(m)["state"] == "stopped"


def test_a_rental_without_the_fields_of_a_move_ends_as_before(cloud, home):
    m = running(cloud, home)
    file = home / "rentals.json"
    data = json.loads(file.read_text())
    text = json.dumps(data)
    for row in data["rentals"].values() if isinstance(data["rentals"], dict) else data["rentals"]:
        for name in ("moves", "moves_max", "turn", "left", "moved_at", "asked_at"):
            row.pop(name, None)
        row["on"] = True
    assert json.dumps(data) != text
    file.write_text(json.dumps(data))
    m = market(cloud, home)
    cloud.machine(group(cloud))
    events = go(cloud, m, 300)
    assert "lost" in [e["event"] for e in events] and rental(m)["state"] == "stopped" and not group(cloud)["rows"]


def test_one_odd_answer_does_not_end_a_run(cloud, home):
    m = running(cloud, home)
    opened, odd = cloud.answer, [True]

    def answer(method, path, body):
        out = opened(method, path, body)
        if path.endswith("/instances") and odd:
            odd.pop()
            out["instances"].append({"id": "other", "machine_id": "x", "state": "allocating"})
        return out

    cloud.answer = answer
    assert go(cloud, m, 300) == [] and rental(m)["state"] == "running"


def test_a_restart_on_the_same_machine_is_no_loss(cloud, home):
    m = running(cloud, home)
    row = group(cloud)["rows"][0]
    row["plan"] = [("creating", cloud.t + 40), ("running", 9e12)]
    events = go(cloud, m, 300)
    assert events == [] and rental(m)["state"] == "running" and rental(m)["moves"] == 0


def test_a_group_that_was_deleted_is_gone_only_when_the_list_says_so(cloud, home):
    m = running(cloud, home)
    gone = dict(cloud.groups)
    cloud.trouble = [("GET", next(iter(gone)), 404)] * 3
    go(cloud, m, 45)
    assert rental(m)["state"] == "running"
    cloud.groups.clear()
    events = go(cloud, m, 300)
    assert events[-1]["event"] == "ended" and rental(m)["state"] == "gone"


def test_a_refused_key_never_looks_like_a_stopped_machine(cloud, home):
    m = running(cloud, home)
    opened = cloud.answer

    def refused(*a):
        raise http(401)

    cloud.answer = refused
    events = go(cloud, m, 600)
    assert (
        rental(m)["state"] == "running" and "key" in rental(m)["alert"] and [e["event"] for e in events] == ["unseen"]
    )
    cloud.answer = opened
    go(cloud, m, 60)
    assert not rental(m)["alert"]


def test_a_planned_end_is_promised_only_when_it_was_confirmed_on_the_running_machine(cloud, home):
    m = running(cloud, home)
    rec = m._record(rental(m)["id"])
    cloud.off = True
    go(cloud, m, 600)
    assert "SaladCloud itself ends the machine at" in rental(m)["alert"]
    for unsure in ({"held": "group"}, {"held": "machine", "alerts": {"end": "SaladCloud has not confirmed it."}}):
        rec = m._record(rec["id"])
        m._put(rec, **{"alerts": {}, **unsure})
        go(cloud, m, 60)
        said = m._record(rec["id"])["alerts"]["unseen"]
        assert "itself ends" not in said and "may go on billing" in said and "portal.salad.com" in said


def test_a_record_without_the_mark_of_a_confirmed_end_is_still_stopped(cloud, home):
    m = running(cloud, home)
    rec = m._record(rental(m)["id"])
    assert not m._sure_end({k: v for k, v in rec.items() if k != "held"}) and m._sure_end(rec)


def test_a_stop_that_is_late_names_a_planned_end_only_when_it_is_sure(cloud, home):
    m = running(cloud, home)
    m._put(m._record(rental(m)["id"]), held="group")
    cloud.off = True
    m.stop(rental(m)["id"])
    go(cloud, m, 900)
    said = m._record(rental(m)["id"])["alerts"]["stop"]
    assert "MAY STILL BE RUNNING" in said and "planned" not in said


def test_settings_that_were_emptied_are_an_alert(cloud, home, monkeypatch):
    m = running(cloud, home)
    for name in sm.rulz_salad.VARIABLES:
        monkeypatch.delenv(name, raising=False)
    m = sm.SaladMarket(home, now=lambda: cloud.t, sleep=cloud.sleep, public_key=lambda: PUB)
    assert [e["event"] for e in m.tick()] == ["unseen"] and "SALAD_API_KEY" in rental(m)["alert"]
    assert m.stop(rental(m)["id"])["ok"] and rental(m)["want"] == "stop" and rental(m)["state"] == "stopping"
    for call in (m.instances, lambda: m.stop("salad:by-hand"), lambda: m.rent(SPEC)):
        with pytest.raises(rm.MarketError, match="SALAD_API_KEY"):
            call()


def test_a_machine_is_reached_without_the_names_in_the_settings(cloud, home, monkeypatch):
    """Its record has them. Only the key is needed."""
    m = running(cloud, home)
    monkeypatch.setenv("SALAD_API_KEY", KEY)
    for name in sm.rulz_salad.VARIABLES[1:]:
        monkeypatch.delenv(name, raising=False)
    api = sm.SaladMarket(home).api_of(rental(m)["id"])
    assert api.key == KEY and list(api.place) == rental(m)["place"]


def test_another_project_in_the_settings_does_not_lose_a_machine(cloud, home):
    m = running(cloud, home)
    other = sm.SaladMarket(
        home,
        api=sm.Api(KEY, "org", "elsewhere", opener=cloud.open, sleep=cloud.sleep, wall=lambda: cloud.t),
        now=lambda: cloud.t,
        sleep=cloud.sleep,
        public_key=lambda: PUB,
        image="i",
    )
    go(cloud, other, 120)
    assert rental(other)["state"] == "running"
    other.stop(rental(m)["id"])
    go(cloud, other, 120)
    assert not group(cloud)["rows"]


def two_projects(home):
    """The same name in two projects: made by hand, because the app's own names are never used twice."""
    clouds = {}
    for project in ("proj", "new"):
        c = clouds[project] = Cloud()
        base = "/organizations/org/projects/proj/containers"
        box = {"image": "i", "priority": "high", "environment_variables": {}, "resources": {"gpu_classes": [G3090]}}
        c.answer("POST", base, {"name": "mine", "replicas": 1, "autostart_policy": False, "container": box})
        c.sleep(300)
        c.answer("POST", f"{base}/mine/start", None)
        c.sleep(300)

    def open_(request, timeout):
        new = "/projects/new/" in request.full_url
        request.full_url = request.full_url.replace("/projects/new/", "/projects/proj/")
        return clouds["new" if new else "proj"].open(request, timeout)

    def sleep(s):
        for c in clouds.values():
            c.sleep(s)

    def app(project):
        c = clouds["proj"]
        api = sm.Api(KEY, "org", project, opener=open_, sleep=sleep, wall=lambda: c.t)
        return sm.SaladMarket(home, api=api, now=lambda: c.t, sleep=sleep, public_key=lambda: PUB, image="i")

    def look(m, seconds=300):
        for _ in range(seconds // 15):
            m.tick()
            sleep(15)

    return clouds, app, look


def test_a_stop_reaches_the_group_of_the_project_in_the_settings(home):
    clouds, app, look = two_projects(home)
    first = app("proj")
    first.stop("salad:mine")
    look(first, 1200)
    assert not group(clouds["proj"])["rows"]
    second = app("new")
    (row,) = second.instances()
    assert row["billing"]
    second.stop("salad:mine")
    look(second)
    assert not group(clouds["new"])["rows"] and rental(second)["place"] == ["org", "new"]


def test_a_stop_that_could_mean_two_groups_is_refused(home, monkeypatch):
    clouds, app, look = two_projects(home)
    clouds["proj"].stops_work = clouds["proj"].scales = False
    first = app("proj")
    first.stop("salad:mine")
    look(first)
    second = app("new")
    assert len(second.instances()) == 1
    with pytest.raises(rm.MarketError, match="Two projects") as e:
        second.stop("salad:mine")
    assert e.value.definite and group(clouds["new"])["rows"]


def test_a_stop_that_could_not_be_saved_stays_with_its_project(home, monkeypatch):
    clouds, app, look = two_projects(home)
    first = app("proj")
    first.stop("salad:mine")
    look(first, 1200)
    old, new = group(clouds["proj"]), group(clouds["new"])
    clouds["proj"].begin(old)
    clouds["proj"].stops_work = clouds["proj"].scales = False
    save = sm._save_json
    monkeypatch.setattr(sm, "_save_json", full)
    with pytest.raises(rm.MarketError):
        first.destroy("salad:mine")
    monkeypatch.setattr(sm, "_save_json", save)
    second = app("new")
    with pytest.raises(rm.MarketError, match="Two projects"):
        second.stop("salad:mine")
    assert old["rows"] and new["rows"]
    clouds["proj"].stops_work = True
    look(second, 1200)
    assert not old["rows"] and not clouds["proj"].groups and new["rows"]


def ended_rental(clouds, first, look):
    """A rental of this app in the first project that is over, while the other project runs a group of its name."""
    first.stop("salad:mine")
    look(first, 1200)
    rec = first._record("salad:mine")
    first._put(rec, ours=True)
    assert not group(clouds["proj"])["rows"] and group(clouds["new"])["rows"]


@pytest.mark.parametrize("again", [False, True])
def test_a_stop_reaches_the_project_that_is_meant_also_beside_an_ended_rental(home, again):
    clouds, app, look = two_projects(home)
    ended_rental(clouds, app("proj"), look)
    if again:  # (somebody started the first one again in the Portal)
        clouds["proj"].begin(group(clouds["proj"]))
        clouds["proj"].sleep(300)
    second = app("new")
    (row,) = second.instances()
    assert row["billing"] and row["project"] == sm.mark(("org", "new")) != sm.mark(("org", "proj"))
    second.stop("salad:mine", project=row["project"])
    look(second)
    assert not group(clouds["new"])["rows"] and rental(second)["place"] == ["org", "new"]
    assert bool(group(clouds["proj"])["rows"]) is again


def test_a_stop_of_a_rental_means_its_own_project(home):
    """The settings name another project by now, with a group of its name."""
    clouds, app, look = two_projects(home)
    first = app("proj")
    ended_rental(clouds, first, look)
    first._put(first._record("salad:mine"), state="running", want="run")
    clouds["proj"].begin(group(clouds["proj"]))
    second = app("new")
    with pytest.raises(rm.MarketError, match="Two projects") as e:
        second.stop("salad:mine", project=sm.mark(("org", "new")))
    assert e.value.definite and group(clouds["new"])["rows"] and group(clouds["proj"])["rows"]
    second.destroy("salad:mine", project=sm.mark(("org", "proj")))
    look(second)
    assert "mine" not in clouds["proj"].groups and group(clouds["new"])["rows"]


def test_a_stop_for_a_project_that_nobody_knows_is_refused(home):
    clouds, app, look = two_projects(home)
    ended_rental(clouds, app("proj"), look)
    for name in ("mine", "other"):
        with pytest.raises(rm.MarketError, match="another project") as e:
            app("new").stop(f"salad:{name}", project=sm.mark(("org", "third")))
        assert e.value.definite
    assert group(clouds["new"])["rows"]


def test_a_stop_of_a_group_that_was_removed_since_reaches_no_other_of_its_name(home):
    clouds, app, look = two_projects(home)
    ended_rental(clouds, app("proj"), look)
    clouds["proj"].begin(group(clouds["proj"]))
    clouds["proj"].sleep(300)
    clouds["new"].groups.clear()
    with pytest.raises(rm.MarketError, match="any more") as e:
        app("new").stop("salad:mine", project=sm.mark(("org", "new")))
    assert e.value.kind == "gone" and group(clouds["proj"])["rows"]


def clicked_meanwhile(m, monkeypatch, name, click):
    """Another click comes just before the first call of this step."""
    step = getattr(m, name)

    def late(*args, **kwargs):
        monkeypatch.setattr(m, name, step)
        click()
        return step(*args, **kwargs)

    monkeypatch.setattr(m, name, late)


def both_running(home):
    """An ended rental that somebody started again in the Portal, and a group of its name in the project of the settings."""
    clouds, app, look = two_projects(home)
    ended_rental(clouds, app("proj"), look)
    clouds["proj"].begin(group(clouds["proj"]))
    clouds["proj"].sleep(300)
    return clouds, app("new"), look, sm.mark(("org", "proj")), sm.mark(("org", "new"))


def test_two_stops_at_the_same_moment_each_reach_their_own_project(home, monkeypatch):
    clouds, m, look, old, new = both_running(home)
    clicked_meanwhile(m, monkeypatch, "_want", lambda: m.stop("salad:mine", project=new))
    with pytest.raises(rm.MarketError, match="took the stop") as e:  # (nobody looks after it now, and that is said)
        m.destroy("salad:mine", project=old)
    assert "leave the app open" not in e.value.message
    look(m)
    assert not group(clouds["proj"])["rows"] and not group(clouds["new"])["rows"]
    assert rental(m)["place"] == ["org", "new"] and rental(m)["want"] == "stop"  # (it is not the app's: not removed)


def test_a_stop_that_is_saved_meanwhile_keeps_its_record(home, monkeypatch):
    clouds, m, look, old, new = both_running(home)
    clouds["proj"].stops_work = clouds["proj"].scales = False
    clicked_meanwhile(m, monkeypatch, "_add", lambda: m.stop("salad:mine", project=old))
    with pytest.raises(rm.MarketError, match="Two projects") as e:
        m.stop("salad:mine", project=new)
    assert e.value.definite and group(clouds["new"])["rows"]
    assert rental(m)["place"] == ["org", "proj"] and rental(m)["state"] == "stopping"


def test_two_stops_of_one_group_at_the_same_moment_are_one(home, monkeypatch):
    clouds, app, look = two_projects(home)
    m = app("new")
    clicked_meanwhile(m, monkeypatch, "_add", lambda: m.destroy("salad:mine"))
    m.stop("salad:mine")
    assert rental(m)["want"] == "gone" and rental(m)["state"] == "stopping"


def test_a_stop_without_a_readable_record_goes_to_the_project_that_was_read_before(home):
    """The settings name another project since the order, with a group of its name."""
    clouds, m, look, old, new = both_running(home)
    m.rentals()
    m.path.write_text("{", encoding="utf-8")
    with pytest.raises(rm.MarketError, match="took the stop"):
        m.destroy("salad:mine")
    assert not group(clouds["proj"])["rows"] and group(clouds["new"])["rows"]
    clouds["proj"].begin(group(clouds["proj"]))
    with pytest.raises(rm.MarketError, match="took the stop"):
        m.stop("salad:mine", project=old)
    assert not group(clouds["proj"])["rows"] and group(clouds["new"])["rows"]
    with pytest.raises(rm.MarketError, match="took the stop"):
        m.stop("salad:mine", project=new)
    assert not group(clouds["new"])["rows"]


def test_a_machine_that_may_still_show_up_again_keeps_its_record(home):
    """Until its last look: with a record of the other project's group in its place, nobody would end it."""
    clouds, app, look = two_projects(home)
    first = app("proj")
    first.stop("salad:mine")
    look(first, 300)
    assert rental(first)["state"] == "stopped"
    with pytest.raises(rm.MarketError, match="Two projects"):
        app("new").stop("salad:mine", project=sm.mark(("org", "new")))
    clouds["proj"].begin(group(clouds["proj"]))
    look(first)
    assert not group(clouds["proj"])["rows"] and rental(first)["place"] == ["org", "proj"]


def test_a_stop_that_means_the_settings_project_does_so_also_when_it_cannot_be_saved(home, monkeypatch):
    clouds, m, look, old, new = both_running(home)
    m._put(m._record("salad:mine"), ours=False)
    monkeypatch.setattr(sm, "_save_json", full)
    with pytest.raises(rm.MarketError, match="took the stop"):
        m.stop("salad:mine")
    assert group(clouds["proj"])["rows"] and not group(clouds["new"])["rows"]


def test_a_stop_that_cannot_be_looked_up_goes_only_to_the_project_that_is_meant(home, monkeypatch):
    clouds, app, look = two_projects(home)
    second = app("new")
    second.path.parent.mkdir(parents=True, exist_ok=True)
    second.path.write_text("{", encoding="utf-8")
    with pytest.raises(rm.MarketError, match="could not be sent"):
        second.stop("salad:mine", project=sm.mark(("org", "proj")))
    assert group(clouds["new"])["rows"] and group(clouds["proj"])["rows"]
    with pytest.raises(rm.MarketError, match="took the stop"):
        second.stop("salad:mine", project=sm.mark(("org", "new")))
    assert not group(clouds["new"])["rows"] and group(clouds["proj"])["rows"]


def test_two_groups_of_one_name_are_one_row(home):
    clouds, app, look = two_projects(home)
    first = app("proj")
    first.stop("salad:mine")
    clouds["proj"].stops_work = clouds["proj"].scales = False
    second = app("new")
    opened = clouds["proj"].answer

    def answer(method, path, body):
        if path.endswith("/containers"):
            raise http(403)
        return opened(method, path, body)

    clouds["proj"].begin(group(clouds["proj"]))
    second.tick()
    clouds["proj"].answer = answer
    assert [row["billing"] for row in second.instances()] == [True]


def test_removing_stops_first(cloud, home):
    m = running(cloud, home)
    m.destroy(rental(m)["id"])
    order = [c for c in cloud.calls if c.startswith(("POST stop", "DELETE"))]
    assert order == ["POST stop"]
    go(cloud, m, 300)
    assert not cloud.groups and rental(m)["state"] == "gone"
    with pytest.raises(rm.MarketError, match="any more"):
        m.stop(rental(m)["id"])


@pytest.mark.parametrize("trouble", ["before", "after", 500])
def test_removing_without_an_answer(cloud, home, trouble):
    m = running(cloud, home)
    cloud.trouble = [("DELETE", "", trouble)]
    m.destroy(rental(m)["id"])
    go(cloud, m, 300)
    assert not cloud.groups and rental(m)["state"] == "gone"


# ---------------------------------------------------------------- what others see


def test_the_rows_have_the_shape_of_vast_ais(cloud, home):
    m = running(cloud, home)
    (row,) = m.instances()
    vast = rm.parse_instance({"id": 1, "actual_status": "running"})
    assert set(vast) <= set(row)
    assert row["id"] == rental(m)["id"] and row["actual_status"] == row["intended_status"] == "running"
    assert (
        row["ours"] and row["billing"] and row["per_hour"] == row["dph_total"] == 0.20 and row["storage_per_hour"] == 0
    )
    assert row["gpu_name"] == "RTX 3090 (24 GB)" and rm.at_rest(row) is False
    m.stop(row["id"])
    go(cloud, m, 60)
    (row,) = m.instances()
    assert rm.at_rest(row) is True and row["per_hour"] == 0 and not row["billing"]


def test_an_unproven_stop_does_not_rest(cloud, home):
    m = rented(cloud, home)
    go(cloud, m, 600, until=lambda: rental(m)["state"] == "starting")
    m.stop(rental(m)["id"])
    (row,) = m.instances()
    assert not group(cloud)["rows"] and rm.at_rest(row) is False


def test_one_odd_answer_does_not_make_a_machine_disappear(cloud, home):
    m = running(cloud, home)
    cloud.trouble = [("GET", "/instances", 404)]
    with pytest.raises(rm.MarketError):
        m.instances()
    assert len(m.instances()) == 1


def test_the_smallest_gpu_of_several_counts(cloud, home):
    m = running(cloud, home, {"gpus": [G3090, G4090], "price": 0.34})
    opened = cloud.answer

    def answer(method, path, body):
        out = opened(method, path, body)
        if path.endswith("gpu-classes"):
            out["items"][1]["name"] = "RTX 4070 (12 GB)"
        return out

    cloud.answer = answer
    assert m.instances()[0]["gpu_ram_mb"] == 12 * 1024


def test_a_group_at_zero_that_says_running_rests(cloud, home):
    m = running(cloud, home, {"window_hours": 1})
    cloud.sleep(2 * 3600)
    go(cloud, m, 60)
    group(cloud)["status"] = "running"
    (row,) = m.instances()
    assert group(cloud)["replicas"] == 0 and rm.at_rest(row) is True


def test_a_start_in_progress_does_not_rest(cloud, home):
    m = rented(cloud, home)
    go(cloud, m, 600, until=lambda: rental(m)["state"] == "starting")
    cloud.sleep(40)
    (row,) = m.instances()
    assert row["actual_status"] == "loading" and rm.at_rest(row) is False and not row["billing"]


def hand_made(cloud):
    cloud.answer(
        "POST",
        "/organizations/org/projects/proj/containers",
        {
            "name": "by-hand",
            "replicas": 1,
            "autostart_policy": False,
            "container": {
                "image": "ghcr.io/speedyrulz/rulz-trainer-salad:5.36.2",
                "priority": "high",
                "environment_variables": {},
                "resources": {"gpu_classes": [G3090]},
            },
        },
    )
    cloud.sleep(300)
    cloud.answer("POST", "/organizations/org/projects/proj/containers/by-hand/start", None)
    cloud.sleep(300)


def test_groups_of_others_are_listed_and_can_be_stopped(cloud, home):
    m = market(cloud, home)
    hand_made(cloud)
    (row,) = m.instances()
    assert row["id"] == "salad:by-hand" and not row["ours"] and row["is_rulz"] and row["billing"]
    m.stop("salad:by-hand")
    go(cloud, m, 60)
    assert not group(cloud)["rows"] and m.rentals()[0]["state"] == "stopped" and not m.rentals()[0]["ours"]


def test_the_api_key_is_in_no_file_and_no_message(cloud, home):
    m = running(cloud, home)
    cloud.trouble = [("POST", "/stop", 400)] * 9
    m.stop(rental(m)["id"])
    go(cloud, m, 900)
    text = "".join(p.read_text(errors="replace") for p in home.rglob("*") if p.is_file())
    assert KEY not in text and "salad:" in text


def test_a_group_that_never_was_is_gone(cloud, home):
    with pytest.raises(rm.MarketError) as e:
        market(cloud, home).stop("salad:never-was")
    assert e.value.kind == "gone"


def test_ids_of_vast_ai_are_refused(cloud, home):
    m = market(cloud, home)
    for call in (m.stop, m.destroy, m.start):
        with pytest.raises((ValueError, rm.MarketError)):
            call(1234)
    assert cloud.calls == []


def test_a_broken_file_is_not_written_over(cloud, home):
    m = running(cloud, home)
    (home / "rentals.json").write_text("{broken")
    with pytest.raises(rm.MarketError):
        m.tick()
    with pytest.raises(rm.MarketError):
        m.rent(SPEC)
    assert (home / "rentals.json").read_text() == "{broken" and len(cloud.groups) == 1


def test_two_windows_do_not_start_twice(cloud, home):
    a, b = market(cloud, home), market(cloud, home)
    a.rent(SPEC)
    with a.acting():
        cloud.sleep(cloud.prepare)
        assert b.tick() == [] and "POST start" not in cloud.calls
    b.tick()
    a.tick()
    assert cloud.calls.count("POST start") == 1


# ---------------------------------------------------------------- the ssh key


def ssh_key(folder, monkeypatch, text, own=True, agent=False):
    (folder / "id_ed25519").write_text("private")
    (folder / "id_ed25519.pub").write_text(text)

    def run(command, **kw):
        works = own if command[0] == "ssh-keygen" else agent
        return subprocess.CompletedProcess(command, 0 if works else 1, b"ssh-ed25519 AAAAB me@pc\n" if works else b"")

    monkeypatch.setattr(sm.subprocess, "run", run)
    return sm.public_key(str(folder / "id_ed25519"))


@pytest.mark.parametrize("own, agent", [(True, False), (False, True)])
def test_the_ssh_key_goes_without_its_comment(tmp_path, monkeypatch, own, agent):
    assert ssh_key(tmp_path, monkeypatch, "ssh-ed25519 AAAAB name@home\n", own, agent) == "ssh-ed25519 AAAAB"


@pytest.mark.parametrize(
    "text, own, said",
    [
        ("ssh-ed25519 AAAAB x", False, "passphrase"),
        ("ssh-ed25519 OTHER x", True, "belong"),
        ("ecdsa-sha2-nistp256 AAAAB x", True, "Ed25519"),
        ("ssh-ed25519 AAAAB x\nssh-rsa AAAAC y", True, "Ed25519"),
    ],
)
def test_an_ssh_key_that_cannot_work_is_said_before_an_order(tmp_path, monkeypatch, text, own, said):
    with pytest.raises(rm.MarketError, match=said) as e:
        ssh_key(tmp_path, monkeypatch, text, own)
    assert e.value.definite


def test_the_ssh_key_is_the_one_the_connection_uses(tmp_path, monkeypatch):
    monkeypatch.setenv("RULZ_SALAD_KEY", str(tmp_path / "id_ed25519"))
    ssh_key(tmp_path, monkeypatch, "ssh-ed25519 AAAAB x")
    assert sm.public_key() == "ssh-ed25519 AAAAB"


def test_no_ssh_key(tmp_path):
    with pytest.raises(rm.MarketError, match="ssh-keygen"):
        sm.public_key(str(tmp_path / "none"))


# ---------------------------------------------------------------- everything at once


@pytest.mark.parametrize("seed", range(30))
def test_whatever_happens_the_bill_stays_within_the_limit(cloud, home, seed):
    """Lost answers, errors, a PC that is off for hours, machines that vanish, clicks at any moment."""
    r = random.Random(seed)
    cloud.ahead, cloud.prepare, cloud.download = (
        r.choice((0, 3000, -3000)),
        r.choice((30, 600)),
        r.choice((30, 900, 2400)),
    )
    cloud.start_delay, cloud.idle_schedule = r.choice((0, 0, 200, 700)), r.random() < 0.5
    m = market(cloud, home)
    m.rent({**SPEC, "dollars": r.choice((0.1, 0.4, 1.0)), "window_hours": r.choice((0.5, 2, 8)), "moves": seed % 3 * 3})
    limit = rental(m)["limit"]
    cloud.early = r.random() < 0.5
    started = cloud.t
    while cloud.t < started + 14 * 3600:
        luck = r.random()
        if luck < 0.10:
            cloud.trouble.append(
                (r.choice(("GET", "POST", "PATCH", "DELETE")), "", r.choice(("before", "after", 429, 500, 404)))
            )
        elif luck < 0.11 and (
            cloud.early or rental(m)["held"] == "machine" or not group(cloud)["rows"] and "start_at" not in group(cloud)
        ):
            cloud.sleep(r.choice((600, 7200, 20000)))
        elif luck < 0.115 and group(cloud)["rows"]:
            cloud.machine(group(cloud))
        elif luck < 0.12:
            m = market(cloud, home)  # the app was started again
        elif luck < 0.123:
            m.stop(rental(m)["id"])
        m.tick()
        cloud.sleep(15)
        if any(i["state"] == "running" for i in group(cloud)["rows"]):
            assert ends(cloud)[0] <= cloud.t + cloud.ahead + (limit - cloud.bill) / 0.2 * 3600 + 180
    cloud.trouble.clear()
    go(cloud, m, 1200)
    assert cloud.bill <= limit * 1.02 + 0.01
    assert rental(m)["state"] == "stopped" and not group(cloud)["rows"]
    assert rental(m)["spent"] >= cloud.bill - 0.003
