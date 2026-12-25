"""Choosing and renting within an approval (scripts/vast/rulz_market.py, docs/vast-send-contract.md section 15), over
the fake vast.ai of test_vast_market. Nothing here rents or opens a connection."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_boot as boot  # noqa: E402
import rulz_market as mk  # noqa: E402
import test_vast_market as tm  # noqa: E402
from test_vast_market import inst_row, offer_row  # noqa: E402

world = tm.world
KEY = "rulz-flow-9f3a51c27be04d18"
APPROVAL = {"gpus": ["RTX 4090", "RTX 5090"], "pricePerHour": 0.8, "hours": 8, "diskGb": 100, "mostTraffic": 1.0,
            "lookHours": 6, "mostCost": 8, "then": "hold"}


@pytest.fixture(autouse=True)
def nothing_real(monkeypatch, tmp_path):
    def refuse(*a, **kw):
        raise AssertionError("a test tried to reach the network")
    monkeypatch.setattr("urllib.request.urlopen", refuse)
    monkeypatch.setattr(mk, "_urlopen", refuse)
    monkeypatch.setenv("RULZ_VAST_MACHINES_FILE", str(tmp_path / "vast-machines.json"))


def limits(down=20, up=5, key=KEY, **change):
    return mk.approval_limits({**APPROVAL, **change}, down, up, key)


def an_offer(**kw):
    return mk.parse_offer(offer_row(**{"inet_down_cost": 0.002, "inet_up_cost": 0.002, **kw}))


def machines(tmp_path, ignored=(), favorites=()):
    entry = {"added": "2026-01-01T00:00:00Z"}
    (tmp_path / "vast-machines.json").write_text(json.dumps(
        {"version": 1, "ignored": {str(i): entry for i in ignored}, "favorites": {str(i): entry for i in favorites}}))


# ---------------------------------------------------------------- the approval


def test_the_limits_hold_the_approval_and_the_machines_own_limit():
    assert limits() == {"v": 1, "key": KEY, "gpus": ["RTX 4090", "RTX 5090"], "price": 0.8, "hours": 8.0, "disk": 100,
                        "traffic": 1.0, "look": 6.0, "most": 8.0, "down_gb": 20.0, "up_gb": 5.0, "cap": 510}


@pytest.mark.parametrize("change", [
    {"gpus": []}, {"gpus": "RTX 4090"}, {"gpus": [""]}, {"pricePerHour": 0}, {"pricePerHour": None}, {"hours": 0},
    {"hours": 169}, {"hours": True}, {"diskGb": 0}, {"diskGb": 50.5}, {"mostTraffic": None}, {"mostTraffic": -1},
    {"mostCost": "8"}, {"mostCost": float("nan")}, {"lookHours": None}, {"key": "x"}, {"down": -1}, {"up": None}])
def test_an_approval_with_a_number_missing_or_wrong_rents_nothing(change):
    with pytest.raises(mk.MarketError) as e:
        limits(**change)
    assert e.value.definite and e.value.kind == "bad"


# ---------------------------------------------------------------- each reason an offer is refused


@pytest.mark.parametrize("code, change", [
    ("type", {"type": "bid"}), ("gone", {"rentable": False}), ("count", {"num_gpus": 2}),
    ("gpu", {"gpu_name": "RTX 4090 D"}), ("gpu", {"gpu_name": "rtx 4090"}), ("machine", {"machine_id": None}),
    ("ignored", {"machine_id": 66}), ("disk", {"disk_space": 99}), ("duration", {"duration": 8 * 3600}),
    ("disk-price", {"storage_total_cost": None}), ("traffic-price", {"inet_up_cost": None}),
    ("traffic-price", {"inet_down_cost": None}), ("traffic", {"inet_down_cost": 0.05}),
    ("traffic", {"inet_up_cost": 0.2}), ("price-unknown", {"dph_total": 0}), ("price", {"dph_total": 0.8001}),
    ("price", {"dph_total": 0.803})])
def test_each_reason_an_offer_is_refused(code, change):
    kind = change.pop("type", "ask")
    offer = mk.parse_offer(offer_row(**{"inet_down_cost": 0.002, "inet_up_cost": 0.002, **change}), kind)
    got = mk.choose_offer([offer], limits(), ignored={66})
    assert got["offer"] is None and got["worst"] is None
    assert [r["code"] for r in got["refused"]] == [code] and got["refused"][0]["why"]


def test_the_worst_case_counts_the_reserve_and_the_whole_traffic_allowance():
    price = 0.8
    worst = price * 8.5 + 1.0
    assert mk.worst_cost(price, limits()) == pytest.approx(worst)
    assert mk.choose_offer([an_offer(dph_total=price)], limits(mostCost=worst))["offer"] is not None
    got = mk.choose_offer([an_offer(dph_total=price)], limits(mostCost=worst - 0.01))
    assert got["refused"][0]["code"] == "cost"
    # (it would fit without the reserve, and it would fit without the traffic)
    assert price * 8 + 1.0 < worst - 0.01 and price * 8.5 < worst - 0.01


def test_the_price_at_the_maximum_fits_and_so_does_a_machine_that_charges_nothing_for_traffic():
    assert mk.choose_offer([an_offer(dph_total=0.8, inet_down_cost=0, inet_up_cost=0)], limits())["offer"].id == 100


def test_a_favorite_may_cost_15_percent_more_but_never_more_than_the_maximum():
    def pick(favorite, maximum=0.8):
        a, b = an_offer(i=1, dph_total=0.6, machine_id=1), an_offer(i=2, dph_total=favorite, machine_id=2)
        b.favorite = True
        return mk.choose_offer([a, b], limits(pricePerHour=maximum))["offer"].id
    assert pick(0.69) == 2 and pick(0.70) == 1 and pick(0.69, maximum=0.68) == 1


def test_choose_searches_with_the_approvals_disk_and_never_takes_an_ignored_machine(world, tmp_path):
    machines(tmp_path, ignored=[5], favorites=[8])
    cheap = {"inet_down_cost": 0.001, "inet_up_cost": 0.001}
    world.vast.offers = [offer_row(1, machine_id=5, dph_total=0.1, **cheap),
                         offer_row(2, machine_id=7, dph_total=0.5, **cheap),
                         offer_row(3, machine_id=8, dph_total=0.55, **cheap)]
    got = world.choose(limits(), {"disk": 900, "num_gpus": "4", "type": "bid", "gpu_name": ["H100"],
                                  "inet_down": [500, None]})
    assert got["offer"].id == 3 and {r["offer"]: r["code"] for r in got["refused"]} == {1: "ignored"}
    body = world.vast.of("POST", "bundles")[0][2]
    assert body["allocated_storage"] == 100 and body["type"] == "ask" and body["num_gpus"] == {"eq": 1}
    assert body["gpu_name"] == {"in": ["RTX 4090", "RTX 5090"]} and body["inet_down"]["gte"] == 500


def test_without_the_ignored_list_nothing_is_chosen(world, tmp_path):
    (tmp_path / "vast-machines.json").write_text("{", encoding="utf-8")
    with pytest.raises(mk.MarketError) as e:
        world.choose(limits())
    assert e.value.kind == "machines" and e.value.definite
    with pytest.raises(mk.MarketError) as e:
        world.rent(an_offer(), limits=limits(), boot_minutes=60)
    assert e.value.kind == "machines" and world.vast.of("PUT", "asks") == []


def test_a_disk_the_search_cannot_price_is_refused(world):
    with pytest.raises(mk.MarketError) as e:
        world.choose(limits(diskGb=5))
    assert "10 to 4000 GB" in e.value.message and world.vast.calls == []


# ---------------------------------------------------------------- the rent


def listed(world, price=0.5, **kw):
    def effect(body):
        world.vast.instances[555] = inst_row(555, label=body["label"], dph_total=price,
                                             onstart=body.get("onstart"), **kw)
    world.vast.rent_effect = effect
    world.vast.offers = [offer_row(100, inet_down_cost=0.002, inet_up_cost=0.002)]


def test_the_caller_has_the_record_before_the_put_and_the_machine_its_own_limit(world):
    listed(world)
    asked = []

    def on_asked(record):
        assert world.vast.of("PUT", "asks") == []  # nothing was sent yet
        assert world.intents()[0]["label"] == record["label"]  # and a crash from here on is looked into
        asked.append(record)
    rental = world.rent(an_offer(), disk=900, limits=limits(), boot_minutes=60, on_asked=on_asked, send_id="s")
    label = rental["label"]
    assert asked == [{"key": KEY, "label": label, "state": "asked", "instance": None, "gpu": "RTX 4090",
                      "pricePerHour": 0.5, "diskPerDay": pytest.approx(0.08 * 24), "mostTraffic": 1.0,
                      "startedAt": 1_000_000_000, "timerEndsAt": None, "held": False}]
    body = world.vast.of("PUT", "asks")[0][2]
    assert body["disk"] == 100 and body["onstart"] == boot.start_command(60, mk.BUILTIN_ONSTART, cap=510)
    assert rental["limits"] == limits() and rental["boot_timer"]["state"] == "set"
    assert world.read_price(555) == ("ok", "")


@pytest.mark.parametrize("error", [RuntimeError("no disk"), KeyboardInterrupt()], ids=["error", "ctrl-c"])
def test_a_caller_that_raises_calls_the_rent_off(world, error):
    listed(world)

    def on_asked(record):
        raise error
    with pytest.raises((mk.MarketError, KeyboardInterrupt)) as e:
        world.rent(an_offer(), limits=limits(), boot_minutes=60, on_asked=on_asked)
    if isinstance(error, Exception):
        assert e.value.definite and e.value.kind == "aborted"
    assert world.vast.of("PUT", "asks") == [] and world.intents() == [] and world.rentals() == []
    assert world.rent(an_offer(), limits=limits(), boot_minutes=60)["id"] == 555  # and the next one is free to go


def test_the_offer_is_checked_again_right_before_the_put_without_the_half_percent(world):
    listed(world)
    world.vast.offers = [offer_row(100, dph_total=0.802, inet_down_cost=0.002, inet_up_cost=0.002)]
    asked = []
    with pytest.raises(mk.MarketError) as e:
        world.rent(an_offer(dph_total=0.8), limits=limits(), boot_minutes=60, on_asked=asked.append)
    assert e.value.kind == "price" and e.value.definite and asked == [] and world.vast.of("PUT", "asks") == []
    assert world.intents() == []


@pytest.mark.parametrize("kw", [{"template": {"hash_id": "abc"}}, {"boot_minutes": None}, {"bid": 0.3}])
def test_a_workflow_rents_only_on_demand_from_the_built_in_template_with_a_timer(world, kw):
    with pytest.raises(mk.MarketError) as e:
        world.rent(an_offer(), limits=limits(), **{"boot_minutes": 60, **kw})
    assert e.value.definite and world.vast.calls == []


def test_a_rent_whose_answer_was_lost_is_sent_once_and_keeps_its_approval(world):
    listed(world)
    world.vast.rent_answer = (500, "")
    with pytest.raises(mk.MarketError) as e:
        world.rent(an_offer(), limits=limits(), boot_minutes=60)
    assert e.value.kind == "pending"
    with pytest.raises(mk.MarketError) as busy:
        world.rent(an_offer(), limits=limits(), boot_minutes=60)
    assert busy.value.kind == "busy"
    world.clock.sleep(6)
    found = world.settle()[0]["rental"]
    assert found["id"] == 555 and found["limits"] == limits() and len(world.vast.of("PUT", "asks")) == 1


# ---------------------------------------------------------------- the contract's price


@pytest.mark.parametrize("price, most, verdict", [(0.8, 8, "ok"), (0.8001, 8, "over"), (0.8, 7.5, "over")])
def test_the_contract_price_is_held_to_the_approval(world, price, most, verdict):
    listed(world, price=price)
    world.rent(an_offer(), limits=limits(mostCost=most), boot_minutes=60)
    assert world.read_price(555)[0] == verdict


def test_an_unknown_contract_price_is_read_again_until_it_is_there(world):
    listed(world, price=None)
    rental = world.rent(an_offer(), limits=limits(), boot_minutes=60)
    assert rental["real_price"] is None and world.read_price(555)[0] == "unknown"
    world.vast.fail = OSError("no network")
    assert world.read_price(555)[0] == "unknown"
    world.vast.fail = None
    world.vast.instances[555].update(dph_total=0.7, storage_total_cost=0.12)
    assert world.read_price(555) == ("ok", "")
    kept = world.rentals()[0]
    record = mk.rental_record(kept, "starting")
    assert kept["real_price"] == 0.7 and record["pricePerHour"] == 0.7 and record["instance"] == 555
    assert record["diskPerDay"] == pytest.approx(0.12 * 24)
    assert mk.rental_record(dict(kept, storage=None), "starting")["diskPerDay"] is None


def test_a_rent_by_hand_keeps_no_trace_of_all_this(world):
    listed(world)
    rental = tm.rent_it(world, disk=200, boot_minutes=60)
    assert "limits" not in rental and "storage" not in rental and world.read_price(555)[0] == "unknown"
    assert world.vast.of("PUT", "asks")[0][2]["onstart"] == boot.start_command(60, mk.BUILTIN_ONSTART)
    with pytest.raises(mk.MarketError):
        tm.rent_it(world, on_asked=lambda r: None)
