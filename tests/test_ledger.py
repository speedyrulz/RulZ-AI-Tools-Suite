"""The spend ledger (rulzmusic/ledger.py) and the account watch that feeds it: everything is recorded, the tables list
only this app's rentals, budget and low-credit alerts fire once and say "account", the billed charges are cached for
15 minutes, damaged settings give the defaults. Temp folders and fakes only: no network, no GPU."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for folder in (REPO, REPO / "scripts" / "vast"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from rulzmusic import ledger as L  # noqa: E402

T0 = datetime(2026, 11, 20, 8, 0, 0).timestamp()  # a local morning, so a few hours stay in one day
H = 3600.0


def inst(iid=1, billing=True, per_hour=1.0, label="a", gpu="RTX 4090", ours=False, rt=False):
    return {"id": iid, "label": label, "billing": billing, "per_hour": per_hour, "gpu_name": gpu, "num_gpus": 1,
            "disk_gb": 50, "status": "running" if billing else "exited", "ours": ours, "is_rt": rt}


def acct(credit=100.0, *instances, hours_left=None):
    return {"credit": credit, "instances": list(instances), "hours_left": hours_left}


def fill(ledger, snapshots, step=60.0, start=T0):
    """Record each snapshot `step` seconds after the last (the ledger's clock is set before each one)."""
    t = start
    for a in snapshots:
        ledger.now = lambda t=t: t
        L.sample(a, t, ledger.path)
        t += step
    return t


# ---------------------------------------------------------------- recording and the state home


def test_default_home_is_the_music_state_home(monkeypatch, tmp_path):
    import music_identity

    monkeypatch.setenv(music_identity.STATE_ENV, str(tmp_path))
    ledger = L.Ledger()
    assert ledger.home == tmp_path
    assert ledger.path == tmp_path / "ledger.jsonl"
    assert ledger.settings_file == tmp_path / "ledger_settings.json"


def test_recording_keeps_every_instance_of_the_account(tmp_path):
    ledger = L.Ledger(tmp_path)
    ledger.record(acct(50.0, inst(1, ours=True), inst(2), inst(3, rt=True)))
    (row,) = ledger.rows()
    assert [i["id"] for i in row["instances"]] == [1, 2, 3]
    assert [i["ours"] for i in row["instances"]] == [True, False, False]
    assert row["instances"][2]["rt"] is True


def test_record_never_raises(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    ledger = L.Ledger(blocker / "sub")  # a folder that cannot be made
    ledger.record(acct(1.0, inst()))
    ledger.record(None)


# ---------------------------------------------------------------- the tables list this app's rentals only


def _week_rows(*instances):
    rows = []
    for k in range(4):
        rows.append(L.row_from_snapshot(acct(100.0 - k, *instances), T0 + k * 600))
    return rows


def test_tables_keep_only_ours_and_fleet_instances():
    rows = _week_rows(inst(1, ours=True), inst(2), inst(3))
    data = L.panel_data(rows, [], None, T0 + 2400, None, fleet={"3": {"id": 3}})
    assert sorted(str(r["id"]) for r in data["instances"]) == ["1", "3"]
    # the period totals are the whole account's: all three instances are in them
    assert data["periods"][0]["estimated"] == pytest.approx(3 * (2400 / H))


def test_billed_only_instances_are_kept_only_when_ours():
    charges = {"charges": [{"time": T0 + 100, "amount": 0.4, "kind": "gpu", "instance": 7, "description": "",
                            "type": ""},
                           {"time": T0 + 100, "amount": 0.9, "kind": "gpu", "instance": 8, "description": "",
                            "type": ""}], "error": "", "fetched": T0, "stale": False}
    rows = _week_rows(inst(1, ours=True))
    data = L.panel_data(rows, [], charges, T0 + 2400, None, fleet={"7": {"id": 7}})
    got = {str(r["id"]): r for r in data["instances"]}
    assert set(got) == {"1", "7"} and got["7"]["billed"] == pytest.approx(0.4) and got["7"]["estimated"] is None
    assert data["periods"][0]["billed"] == pytest.approx(1.3)  # the billed total is the whole account's


def test_a_destroyed_instance_that_was_ours_stays_in_the_table_from_its_rows():
    rows = _week_rows(inst(5, ours=True))
    rows.append(L.row_from_snapshot(acct(90.0), T0 + 2400))  # gone from the account
    data = L.panel_data(rows, [], None, T0 + 2400)
    assert [str(r["id"]) for r in data["instances"]] == ["5"]


def test_a_shared_instance_is_listed_once_and_marked():
    rows = _week_rows(inst(1, ours=True, rt=True), inst(2, ours=True))
    data = L.panel_data(rows, [], None, T0 + 2400, None, fleet={"1": {"id": 1, "rt": True}})
    shared = [r for r in data["instances"] if r["shared"]]
    assert [str(r["id"]) for r in data["instances"]].count("1") == 1 and [str(r["id"]) for r in shared] == ["1"]
    assert "shared with RulZ AI Trainer" in L.instance_name(shared[0])
    assert "shared with" not in L.instance_name(next(r for r in data["instances"] if not r["shared"]))
    text = " ".join(L.sentences(data))
    assert "shared with RulZ AI Trainer" in text and "whole vast.ai account" in text


def test_a_fleet_record_marked_rt_is_shared():
    rows = _week_rows(inst(4))
    data = L.panel_data(rows, [], None, T0 + 2400, None, fleet={"4": {"id": 4, "rt": True}})
    assert [(str(r["id"]), r["shared"]) for r in data["instances"]] == [("4", True)]


def test_per_run_costs_come_from_this_apps_fleet_records():
    rows = _week_rows(inst(1, ours=True))
    runs = [{"key": "k1", "job": "song", "instance": 1, "started": T0, "ended": T0 + 1200, "state": "done"}]
    data = L.panel_data(rows, runs, None, T0 + 2400)
    (run,) = data["runs"]
    assert run["key"] == "k1" and run["cost"] == pytest.approx(1200 / H)


def test_the_account_lines_say_whole_account():
    rows = _week_rows(inst(1, ours=True))
    text = " ".join(L.sentences(L.panel_data(rows, [], None, T0 + 2400)))
    assert "Whole account" in text and "whole vast.ai account" in text


# ---------------------------------------------------------------- alerts


def _events(tmp_path, **settings):
    seen: list[dict] = []
    ledger = L.Ledger(tmp_path, notify=seen.append, now=lambda: T0 + 3 * H)
    L.save_settings(ledger.settings_file, settings)
    return ledger, seen


def test_the_budget_alert_fires_once_a_day_and_says_account(tmp_path):
    ledger, seen = _events(tmp_path, daily_budget=1.0)
    busy = acct(90.0, inst(1, per_hour=2.0, ours=True), inst(2, per_hour=0.1))
    for k in range(4):  # 30 minutes on record at 2.1 $/h: over the budget of 1 $
        L.sample(busy, T0 + k * 600, ledger.path)
    now = T0 + 1800
    first = ledger.check_alerts(busy, now)
    assert [e["kind"] for e in first] == ["budget"] and first[0]["scope"] == "account"
    assert ledger.check_alerts(busy, now + 60) == []  # once for the day
    assert [e["kind"] for e in seen] == ["budget"]
    tomorrow = T0 + 86400
    for k in range(4):
        L.sample(busy, tomorrow + k * 600, ledger.path)
    assert [e["kind"] for e in ledger.check_alerts(busy, tomorrow + 1800)] == ["budget"]  # the next day, once more
    assert len(seen) == 2


def test_the_low_credit_alert_fires_once_and_arms_again(tmp_path):
    ledger, seen = _events(tmp_path, low_hours=5.0)
    assert ledger.check_alerts(acct(10.0, hours_left=9.0), T0) == []
    (event,) = ledger.check_alerts(acct(10.0, hours_left=3.0), T0 + 60)
    assert event["kind"] == "credit_low" and event["scope"] == "account"
    assert ledger.check_alerts(acct(10.0, hours_left=2.0), T0 + 120) == []
    assert ledger.check_alerts(acct(40.0, hours_left=20.0), T0 + 180) == []  # rises over: armed again
    assert [e["kind"] for e in ledger.check_alerts(acct(10.0, hours_left=1.0), T0 + 240)] == ["credit_low"]
    assert len(seen) == 2


def test_the_alert_texts_in_the_notify_module_say_account():
    from rulzmusic import notify

    for event in (L.budget_event(3.0, 2.0), L.low_event(1.5, 5.0)):
        title, body = notify.describe(event) if hasattr(notify, "describe") else (None, None)
        if title is not None:
            assert "account" in (title + body).lower()
    assert L.budget_event(3.0, 2.0)["scope"] == "account" and L.low_event(1.5, 5.0)["scope"] == "account"


def test_alerts_work_without_a_notify_callable(tmp_path):
    ledger = L.Ledger(tmp_path, now=lambda: T0)
    L.save_settings(ledger.settings_file, {"low_hours": 5.0})
    assert [e["kind"] for e in ledger.check_alerts(acct(1.0, hours_left=1.0), T0)] == ["credit_low"]


def test_a_failing_notify_does_not_break_the_check(tmp_path):
    def boom(event):
        raise RuntimeError("down")

    ledger = L.Ledger(tmp_path, notify=boom, now=lambda: T0)
    L.save_settings(ledger.settings_file, {"low_hours": 5.0})
    assert len(ledger.check_alerts(acct(1.0, hours_left=1.0), T0)) == 1


# ---------------------------------------------------------------- settings


def test_settings_default_when_missing_or_damaged(tmp_path):
    ledger = L.Ledger(tmp_path)
    assert ledger.settings() == {"daily_budget": 0.0, "low_hours": 0.0}
    ledger.settings_file.write_text("{not json", encoding="utf-8")
    assert ledger.settings() == {"daily_budget": 0.0, "low_hours": 0.0}
    ledger.settings_file.write_text(json.dumps({"daily_budget": "x", "low_hours": -4}), encoding="utf-8")
    assert ledger.settings() == {"daily_budget": 0.0, "low_hours": 0.0}
    ledger.settings_file.write_text("[1, 2]", encoding="utf-8")
    assert ledger.settings() == {"daily_budget": 0.0, "low_hours": 0.0}


def test_settings_save_atomically_and_round_trip(tmp_path):
    ledger = L.Ledger(tmp_path / "home")
    saved = L.save_settings(ledger.settings_file, {"daily_budget": "12.5", "low_hours": 6, "extra": 1})
    assert saved == {"daily_budget": 12.5, "low_hours": 6.0}
    assert ledger.settings() == saved
    assert sorted(p.name for p in (tmp_path / "home").iterdir()) == ["ledger_settings.json"]  # no temp file left


# ---------------------------------------------------------------- billed charges (fake api)


class FakeApi:
    def __init__(self, fail=False):
        self.paths: list[str] = []
        self.fail = fail

    def get(self, path):
        self.paths.append(path)
        if self.fail:
            raise RuntimeError("down")
        return {"invoices": [{"type": "instance", "description": "GPU time", "amount": "1.5",
                              "timestamp": T0, "instance_id": 9},
                             {"type": "payment", "amount": 50, "timestamp": T0}]}


def test_fetch_charges_is_one_read_only_get_and_drops_payments():
    api = FakeApi()
    charges = L.fetch_charges(api, T0 - H, T0 + H)
    assert len(api.paths) == 1 and "/invoices/" in api.paths[0] and "inc_charges=true" in api.paths[0]
    assert [(c["kind"], c["instance"], c["amount"]) for c in charges] == [("gpu", 9, 1.5)]


def test_charges_are_cached_for_900_seconds(tmp_path):
    api = FakeApi()
    start = T0 - 3 * 86400
    first = L.charges_cached(api, start, T0, tmp_path, T0)
    assert first["charges"] and not first["stale"] and len(api.paths) == 1
    L.charges_cached(api, start, T0 + 899, tmp_path, T0 + 899)
    assert len(api.paths) == 1  # inside 900 s: the cache
    L.charges_cached(api, start, T0 + 901, tmp_path, T0 + 901)
    assert len(api.paths) == 2  # past 900 s: asked again
    L.charges_cached(api, start, T0 + 905, tmp_path, T0 + 905, force=True)
    assert len(api.paths) == 2  # Refresh inside a minute of the last fetch: still the cache
    L.charges_cached(api, start, T0 + 962, tmp_path, T0 + 962, force=True)
    assert len(api.paths) == 3  # Refresh a minute later asks again
    assert (tmp_path / "charges_cache.json").exists()


def test_a_failed_fetch_gives_the_last_cache_as_stale_or_a_sentence(tmp_path):
    start = T0 - 86400
    none = L.charges_cached(FakeApi(fail=True), start, T0, tmp_path, T0)
    assert none["charges"] is None and none["error"]
    L.charges_cached(FakeApi(), start, T0, tmp_path, T0)
    stale = L.charges_cached(FakeApi(fail=True), start, T0 + 2000, tmp_path, T0 + 2000)
    assert stale["stale"] and stale["charges"]


# ---------------------------------------------------------------- the account watch records


def _watch_parts():
    pytest.importorskip("nicegui")
    from rulzmusic.webui import vastui as v

    return v


class Services:
    def __init__(self, market):
        self.market = market

    def get_market(self):
        return self.market

    def has_key(self):
        return True


class Market:
    def __init__(self, error=False):
        self.error, self.calls = error, 0

    def account(self):
        self.calls += 1
        if self.error:
            raise RuntimeError("down")
        return acct(10.0, inst(3, per_hour=0.5, ours=True), hours_left=5.0)


def test_the_watch_records_after_a_good_snapshot_and_adds_no_call(tmp_path):
    v = _watch_parts()
    market = Market()
    watch = v.AccountWatch(Services(market), now=lambda: T0)
    watch.ledger = L.Ledger(tmp_path, now=lambda: T0)
    watch.poll()
    watch.poll()
    assert market.calls == 2
    (row,) = watch.ledger.rows()
    assert row["instances"][0]["id"] == 3 and row["instances"][0]["ours"] is True


def test_the_watch_does_not_record_after_an_error_and_survives_a_broken_ledger(tmp_path):
    v = _watch_parts()
    watch = v.AccountWatch(Services(Market(error=True)), now=lambda: T0)
    watch.ledger = L.Ledger(tmp_path, now=lambda: T0)
    watch.poll()
    assert watch.ledger.rows() == []

    class Boom:
        def record(self, account):
            raise OSError("disk full")

    ok = v.AccountWatch(Services(Market()), now=lambda: T0)
    ok.ledger = Boom()
    assert ok.poll()["account"]["credit"] == 10.0


def test_without_a_ledger_nothing_is_written(tmp_path, monkeypatch):
    import music_identity

    v = _watch_parts()
    monkeypatch.setenv(music_identity.STATE_ENV, str(tmp_path))
    watch = v.AccountWatch(Services(Market()), now=lambda: T0)
    assert watch.ledger is None
    watch.poll()
    assert not (tmp_path / "ledger.jsonl").exists()


def test_ledger_events_go_out_through_the_watchers(monkeypatch):
    v = _watch_parts()
    from rulzmusic.webui import watchers

    got = []
    monkeypatch.setattr(watchers, "post", got.append)
    v.notify_ledger_event({"kind": "budget", "scope": "account"})
    assert got == [{"kind": "budget", "scope": "account"}]


def test_reading_from_a_time_on_gives_the_same_rows_without_decoding_the_older_ones(tmp_path, monkeypatch):
    p = tmp_path / "ledger.jsonl"
    times = [T0 + k * 600 for k in range(600)]
    times[200:210] = [t + 5 * 86400 for t in times[200:210]]  # the PC clock was ahead for a while
    lines = [json.dumps(L.row_from_snapshot(acct(100.0, inst(label="\u00e9%d" % k)), t), separators=(",", ":"))
             for k, t in enumerate(times)]
    lines[100:100] = ["not json", "{}", "[1]", '{"v":1,"t":12', ""]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    whole = L.read_rows(p)
    assert len(whole) == 600
    loads, parsed = json.loads, []
    monkeypatch.setattr(L.json, "loads", lambda s, **kw: parsed.append(1) or loads(s, **kw))
    for since in (T0 - 1, T0, times[590], times[590] + 0.5, T0 + 1e9):
        parsed.clear()
        assert L.read_rows(p, since) == [r for r in whole if r["t"] >= since]
        assert since < times[590] or len(parsed) < 40
