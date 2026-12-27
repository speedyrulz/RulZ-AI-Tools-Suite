"""Spend ledger: sampling, integration with gaps, the training / idle / stopped split, run costs, the credit check,
billed charges (fake Api), the alerts and the settings (temp folders only, no network)."""
import json
import threading
import time
from datetime import datetime

from rulztrainer import ledger as L
from rulztrainer import notify as N

T0 = datetime(2026, 11, 20, 8, 0, 0).timestamp()  # a local morning, so a few hours stay in one day
H = 3600.0


def inst(iid=1, billing=True, per_hour=1.0, label="a", gpu="RTX 4090", status=None):
    return {"id": iid, "label": label, "billing": billing, "per_hour": per_hour, "gpu_name": gpu, "num_gpus": 1,
            "disk_gb": 50, "status": status or ("running" if billing else "exited")}


def acct(credit=100.0, *instances, hours_left=None):
    return {"credit": credit, "instances": list(instances), "hours_left": hours_left}


def row(t, credit=100.0, *instances):
    return L.row_from_snapshot(acct(credit, *instances), t)


# ---------------------------------------------------------------- sampling

def test_sample_appends_on_change_or_after_ten_minutes(tmp_path):
    p = tmp_path / "ledger.jsonl"
    a = acct(100.0, inst())
    assert L.sample(a, T0, p) is True
    assert L.sample(acct(99.9, inst()), T0 + 60, p) is False  # nothing changed, credit only fell
    assert L.sample(acct(99.9, inst(), inst(2, per_hour=0.5)), T0 + 120, p) is True  # another instance
    assert L.sample(acct(99.8, inst(), inst(2, per_hour=0.5)), T0 + 600, p) is False  # 8 minutes after the last row
    assert L.sample(acct(99.7, inst(), inst(2, per_hour=0.5)), T0 + 120 + 600, p) is True  # ten minutes
    assert L.sample(acct(150.0, inst(), inst(2, per_hour=0.5)), T0 + 120 + 660, p) is True  # a top-up is a change
    rows = L.read_rows(p)
    assert [r["v"] for r in rows] == [1] * 4
    assert set(rows[0]["instances"][0]) == {"id", "label", "billing", "per_hour", "gpu", "num_gpus", "disk_gb", "status"}


def test_sample_skips_broken_lines_and_keeps_going(tmp_path):
    p = tmp_path / "ledger.jsonl"
    L.sample(acct(100.0, inst()), T0, p)
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"v":1,"t":12\n')  # half a line
        f.write("not json\n")
        f.write('{"v":1,"t":"x","instances":[]}\n')
    assert len(L.read_rows(p)) == 1
    assert L.sample(acct(100.0, inst(), inst(2)), T0 + 30, p) is True  # the last good row is found past the junk
    assert len(L.read_rows(p)) == 2


def test_sample_separates_a_torn_last_line(tmp_path):
    p = tmp_path / "ledger.jsonl"
    p.write_text('{"v":1', encoding="utf-8")
    assert L.sample(acct(100, inst()), T0, p)
    assert L.read_rows(p) == [row(T0, 100, inst())]


def test_sample_under_the_lock_from_many_threads(tmp_path):
    p = tmp_path / "ledger.jsonl"
    wrote = []

    def go(n):
        wrote.append(L.sample(acct(100.0, inst(n)), T0 + n, p))

    threads = [threading.Thread(target=go, args=(n,)) for n in range(1, 9)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rows = L.read_rows(p)
    assert len(rows) == sum(wrote) == 8  # every instance set differs: each wrote one whole line
    assert (tmp_path / "ledger.jsonl.lock").exists()


def test_reading_from_a_time_on_gives_the_same_rows_without_reading_the_whole_file(tmp_path, monkeypatch):
    p = tmp_path / "ledger.jsonl"
    text = "".join(json.dumps(row(T0 + k * 600, 100.0, inst(label="é%d" % k), inst(2))) + "\n" for k in range(3000))
    p.write_text(text, encoding="utf-8")
    whole = L.read_rows(p)
    assert len(whole) == 3000
    loads, parsed = json.loads, []
    monkeypatch.setattr(L.json, "loads", lambda s, **kw: parsed.append(1) or loads(s, **kw))
    for since in (T0 - 1, T0, T0 + 600 * 1234, T0 + 600 * 1234 + 0.5, T0 + 600 * 2900, T0 + 600 * 2999, T0 + 1e9):
        parsed.clear()
        assert L.read_rows(p, since) == [r for r in whole if r["t"] >= since]
        if since >= T0 + 600 * 2900:
            assert len(parsed) < 600


def test_reading_from_a_time_on_survives_junk_and_rows_out_of_order(tmp_path):
    lines = [json.dumps(row(T0 + k * 600, 100.0, inst())) for k in range(3000)]
    since = T0 + 600 * 2990
    p = tmp_path / "ledger.jsonl"
    for bad in (["not json"], ["[1]"], ["{}"], ['{"v":1,"t":12'], [json.dumps(row(T0 - 1e9, 1.0, inst()))]):
        p.write_text("\n".join(lines[:1000] + bad * 1000 + lines[1000:]) + "\n", encoding="utf-8")
        assert L.read_rows(p, since) == [r for r in L.read_rows(p) if r["t"] >= since]
    p.write_bytes(b"")
    assert L.read_rows(p, since) == []


# ---------------------------------------------------------------- integration

def test_last_sample_only_integrates_a_recent_open_interval():
    rows = [row(T0, 100, inst(1, True, 6.0))]
    assert L.spend(rows, T0, T0)["total"] == 0
    assert L.spend(rows, T0, T0 + 600)["total"] == 1
    assert L.spend(rows, T0, T0 + 1200)["total"] == 2
    result = L.spend(rows, T0, T0 + 1201)
    assert result["total"] == 0
    assert result["gaps"] == [[T0, T0 + 1201]]


def test_day_start_uses_calendar_dates_across_dst(monkeypatch):
    seen = []
    monkeypatch.setattr(L.time, "mktime", lambda parts: seen.append(parts) or 42.0)
    now = datetime(2026, 3, 10, 12).timestamp()
    assert L.day_start(now, 6) == 42.0
    assert seen[-1][:6] == (2026, 3, 4, 0, 0, 0)
    assert seen[-1][-1] == -1

def test_spend_integrates_price_times_time():
    rows = [row(T0, 100, inst(1, True, 2.0)), row(T0 + 600, 99, inst(1, True, 2.0))]
    s = L.spend(rows, T0, T0 + 1200)
    assert round(s["total"], 4) == round(2.0 * 1200 / H, 4)
    assert s["gap_hours"] == 0
    assert s["by_instance"]["1"]["label"] == "a"
    assert list(s["by_day"]) == ["2026-11-20"]


def test_a_long_gap_is_not_integrated_but_counted():
    rows = [row(T0, 100, inst(1, True, 2.0)), row(T0 + 600, 99, inst(1, True, 2.0)),
            row(T0 + 600 + 3 * H, 90, inst(1, True, 2.0)), row(T0 + 1200 + 3 * H, 89, inst(1, True, 2.0))]
    s = L.spend(rows, T0, T0 + 1200 + 3 * H)
    # the two live stretches (600 s, then 600 s) cost; the three hours between do not
    assert abs(s["total"] - 2.0 * 1200 / H) < 1e-9
    assert abs(s["gap_hours"] - 3.0) < 1e-9
    assert s["gaps"] and s["gaps"][0][0] == T0 + 600


def test_the_split_training_idle_stopped_with_runs():
    rows = [row(T0, 100, inst(1, True, 3.0), inst(2, False, 0.1)),
            row(T0 + 600, 99, inst(1, True, 3.0), inst(2, False, 0.1))]
    runs = [{"key": "r1", "job": "j1", "instance": 1, "started": T0 + 150, "ended": T0 + 450, "state": "done"},
            {"key": "r2", "job": "j2", "instance": 2, "started": T0, "ended": T0 + 600, "state": "done"}]
    s = L.spend(rows, T0, T0 + 600, runs)
    assert round(s["split"]["training"], 4) == round(3.0 * 300 / H, 4)
    assert round(s["split"]["idle"], 4) == round(3.0 * 300 / H, 4)  # 150 s before and 150 s after the run
    assert round(s["split"]["stopped"], 4) == round(0.1 * 600 / H, 4)  # a run on a disk-only instance bills no GPU
    assert round(s["idle_hours"], 4) == round(300 / H, 4)
    assert abs(s["runs"]["r1"] - 3.0 * 300 / H) < 1e-9
    assert "r2" not in s["runs"]
    assert abs(s["by_instance"]["1"]["idle"] - 3.0 * 300 / H) < 1e-9


def test_overlapping_runs_on_one_instance_split_by_time():
    rows = [row(T0, 100, inst(1, True, 4.0)), row(T0 + 600, 99, inst(1, True, 4.0))]
    runs = [{"key": "a", "job": "a", "instance": 1, "started": T0, "ended": T0 + 400, "state": "done"},
            {"key": "b", "job": "b", "instance": 1, "started": T0 + 200, "ended": T0 + 600, "state": "done"}]
    s = L.spend(rows, T0, T0 + 600, runs)
    rate = 4.0 / H
    # 0-200 a alone, 200-400 both, 400-600 b alone
    assert abs(s["runs"]["a"] - rate * (200 + 100)) < 1e-9
    assert abs(s["runs"]["b"] - rate * (100 + 200)) < 1e-9
    assert abs(sum(s["runs"].values()) - s["split"]["training"]) < 1e-9
    assert s["split"]["idle"] == 0


def test_a_running_run_ends_now_and_spend_splits_at_midnight():
    t = datetime(2026, 11, 20, 23, 50).timestamp()
    rows = [row(t, 100, inst(1, True, 6.0)), row(t + 900, 99, inst(1, True, 6.0))]
    s = L.spend(rows, t, t + 1200)
    assert sorted(s["by_day"]) == ["2026-11-20", "2026-11-21"]
    assert abs(s["by_day"]["2026-11-20"]["total"] - 6.0 * 600 / H) < 1e-9
    spans = L.run_spans([{"key": "k", "job": "j", "instance": 1, "started": t, "state": "running"}], t + 100)
    assert spans[0]["end"] == t + 100


# ---------------------------------------------------------------- the credit check

def test_credit_check_leaves_a_topup_out():
    rows = [row(T0, 50.0), row(T0 + 600, 49.0), row(T0 + 1200, 149.0), row(T0 + 1800, 147.5)]
    c = L.credit_check(rows, T0, T0 + 1800)
    assert abs(c["spent"] - 2.5) < 1e-9
    assert abs(c["topups"] - 100.0) < 1e-9
    assert c["spent_in_gaps"] == 0


def test_credit_sentence_describes_approximation():
    rows = [row(T0, 50), row(T0 + 600, 49)]
    lines = L.sentences(L.panel_data(rows, [], None, T0 + 600))
    assert any("Your credit fell by about $1.00 this week" in line and
               "a top-up between two readings can hide charges" in line for line in lines)


def test_credit_check_names_the_gap_periods_and_clips_to_the_range():
    rows = [row(T0, 50.0), row(T0 + 600, 49.0), row(T0 + 600 + 2 * H, 40.0)]
    c = L.credit_check(rows, T0, T0 + 600 + 2 * H)
    assert abs(c["spent"] - 10.0) < 1e-9 and abs(c["spent_in_gaps"] - 9.0) < 1e-9
    assert c["gaps"] == [[T0 + 600, T0 + 600 + 2 * H]]
    half = L.credit_check(rows[:2], T0 + 300, T0 + 600)
    assert abs(half["spent"] - 0.5) < 1e-9
    assert L.credit_check(rows[:1], T0, T0 + 10)["spent"] is None


# ---------------------------------------------------------------- billed charges

class FakeApi:
    def __init__(self, data=None, error=None):
        self.data, self.error, self.paths = data, error, []

    def get(self, path):
        self.paths.append(path)
        if self.error:
            raise self.error
        return self.data


BILLING = {"invoices": [
    {"type": "charge", "description": "GPU - 1x RTX 4090 (instance 123456)", "amount": 1.5, "timestamp": T0 + 10,
     "instance_id": 123456},
    {"type": "charge", "description": "Storage 50 GB", "amount": "0.25", "day": T0 + 20, "metadata": {"instance_id": 7}},
    {"type": "charge", "description": "Internet download", "amount": 0.1, "when": (T0 + 30) * 1000},
    {"type": "charge", "description": "Something else", "amount": 0.05, "time": T0 + 40},
    {"type": "payment", "description": "Card", "amount": 50.0, "timestamp": T0 + 50},
    {"type": "charge", "description": "no amount"},
    "junk"],
    "current": [{"type": "charge", "description": "Volume 3", "amount": 0.2, "timestamp": T0 + 60}]}


def test_fetch_charges_normalises_rows_and_is_one_get():
    api = FakeApi(BILLING)
    out = L.fetch_charges(api, T0 - H, T0 + H)
    assert len(api.paths) == 1 and api.paths[0].startswith("/api/v0/users/me/invoices/?owner=me&sdate=")
    kinds = [(c["kind"], c["instance"], round(c["amount"], 2)) for c in out]
    assert kinds == [("gpu", 123456, 1.5), ("storage", 7, 0.25), ("bandwidth", None, 0.1), ("other", None, 0.05),
                     ("storage", None, 0.2)]
    assert out[2]["time"] == T0 + 30  # milliseconds read as seconds
    assert set(out[0]) == {"time", "amount", "kind", "instance", "description", "type"}


def test_charges_cache_for_fifteen_minutes_and_stale_on_failure(tmp_path):
    api = FakeApi(BILLING)
    a = L.charges_cached(api, T0 - H, T0, tmp_path, now=T0)
    b = L.charges_cached(api, T0 - H, T0 + 800, tmp_path, now=T0 + 800)
    assert len(api.paths) == 1 and b["charges"] == a["charges"] and not b["stale"]
    bad = FakeApi(error=RuntimeError("boom"))
    c = L.charges_cached(bad, T0 - H, T0 + 1000, tmp_path, now=T0 + 1000)
    assert len(bad.paths) == 1 and c["stale"] and c["charges"] == a["charges"] and c["error"]
    d = L.charges_cached(bad, T0 - H, T0, tmp_path / "other", now=T0)
    assert d["charges"] is None and d["error"]
    assert (tmp_path / "charges_cache.json").exists()


def test_billed_sums_a_period_by_kind_and_instance():
    charges = L.fetch_charges(FakeApi(BILLING), T0 - H, T0 + H)
    b = L.billed(charges, T0, T0 + 3600)
    assert abs(b["total"] - 2.1) < 1e-9
    assert b["by_instance"]["123456"] == 1.5 and abs(b["by_kind"]["storage"] - 0.45) < 1e-9
    assert L.billed(None, T0, T0 + 1) is None


def test_panel_uses_billed_when_there_and_says_estimate_otherwise():
    rows = [row(T0, 100, inst(1, True, 2.0)), row(T0 + 600, 99, inst(1, True, 2.0))]
    now = T0 + 900
    est = L.panel_data(rows, [], None, now)
    assert est["billed"] is False and est["periods"][0]["billed"] is None
    assert "estimates from the hourly price" in " ".join(L.sentences(est))
    charges = {"charges": L.fetch_charges(FakeApi(BILLING), T0 - H, now), "error": "", "stale": False}
    got = L.panel_data(rows, [], charges, now)
    assert got["billed"] and abs(got["periods"][0]["billed"] - 2.1) < 1e-9
    assert "Billed amounts are vast.ai's own charges" in " ".join(L.sentences(got))


def test_idle_sentence():
    rows = [row(T0, 100, inst(1, True, 0.5)), row(T0 + 600, 99, inst(1, True, 0.5))]
    data = L.panel_data(rows, [], None, T0 + 900)
    assert any("idle this week cost" in s for s in L.sentences(data))


# ---------------------------------------------------------------- alerts and settings

def test_alert_write_failure_does_not_post_and_retries(tmp_path, monkeypatch):
    posted = []
    led = L.Ledger(tmp_path, notify=posted.append)
    monkeypatch.setattr(led, "settings", lambda: {"daily_budget": 0, "low_hours": 5})
    from pathlib import Path
    original = Path.write_text

    def fail_alert_write(path, *args, **kwargs):
        if path.name == L.ALERT_FILE:
            raise OSError("write failed")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", fail_alert_write)
        assert led.check_alerts(acct(hours_left=2), T0) == []
        assert posted == []
    assert len(led.check_alerts(acct(hours_left=2), T0)) == 1
    assert len(posted) == 1
    assert (tmp_path / "ledger_alerts.lock").exists()

def test_budget_event_fires_once_per_day_and_credit_low_once_per_drop(tmp_path):
    settings = tmp_path / ".rulz_settings.json"
    settings.write_text(json.dumps({"keep": 1, "notify": {"channels": []}}), encoding="utf-8")
    L.save_settings(settings, {"daily_budget": 1.0, "low_hours": 5})
    posted = []
    now = {"t": T0 + 1500}
    led = L.Ledger(tmp_path, settings, posted.append, now=lambda: now["t"])
    # 25 minutes at $6/hour is $2.50 today
    L.sample(acct(100.0, inst(1, True, 6.0)), T0, led.path)
    L.sample(acct(99.0, inst(1, True, 6.0)), T0 + 600, led.path)
    L.sample(acct(98.0, inst(1, True, 6.0)), T0 + 1200, led.path)
    led.record(acct(94.0, inst(1, True, 6.0), hours_left=20.0))
    assert [e["kind"] for e in posted] == ["budget"]
    now["t"] += 60
    led.record(acct(93.9, inst(1, True, 6.0), hours_left=3.0))  # budget already told today; credit now low
    assert [e["kind"] for e in posted] == ["budget", "credit_low"]
    now["t"] += 60
    led.record(acct(93.8, inst(1, True, 6.0), hours_left=2.0))  # still low: no second message
    assert [e["kind"] for e in posted] == ["budget", "credit_low"]
    now["t"] += 60
    led.record(acct(200.0, inst(1, True, 6.0), hours_left=40.0))  # topped up: armed again
    now["t"] += 60
    led.record(acct(199.0, inst(1, True, 6.0), hours_left=4.0))
    assert [e["kind"] for e in posted] == ["budget", "credit_low", "credit_low"]
    # tomorrow the budget may fire again, but a day without spend does not
    assert led.check_alerts(acct(1.0, hours_left=None), now["t"] + 86400) == []


def test_no_events_without_settings(tmp_path):
    posted = []
    led = L.Ledger(tmp_path, tmp_path / "s.json", posted.append, now=lambda: T0 + 7200)
    led.record(acct(100.0, inst(1, True, 9.0), hours_left=0.1))
    assert posted == []


def test_settings_keep_other_keys(tmp_path):
    p = tmp_path / ".rulz_settings.json"
    p.write_text(json.dumps({"notify": {"channels": [{"id": "x"}]}, "comfycopy": {"a": 1}}), encoding="utf-8")
    saved = L.save_settings(p, {"daily_budget": "12.5", "low_hours": -3, "junk": 1})
    assert saved == {"daily_budget": 12.5, "low_hours": 0.0}
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["notify"] == {"channels": [{"id": "x"}]} and data["comfycopy"] == {"a": 1}
    assert data["ledger"] == {"daily_budget": 12.5, "low_hours": 0.0}
    assert L.load_settings(p) == {"daily_budget": 12.5, "low_hours": 0.0}
    assert L.load_settings(tmp_path / "missing.json") == {"daily_budget": 0.0, "low_hours": 0.0}


def test_notify_knows_the_spend_kinds():
    assert "budget" in N.EVENT_LABELS and "credit_low" in N.EVENT_LABELS
    t, text = N.message({"kind": "budget", "source": "local", "spent": 4.0, "limit": 1.0})
    assert "$4.00" in text and "$1.00" in text
    t, text = N.message({"kind": "credit_low", "source": "local", "hours_left": 3.0, "limit": 5})
    assert "3.0" in text
    assert N.event_key({"kind": "budget", "source": "local"}) == "budget"


def test_a_failing_ledger_never_breaks_record(tmp_path):
    led = L.Ledger(tmp_path / "file.txt" / "x", None, None, now=lambda: T0)
    (tmp_path / "file.txt").write_text("not a folder", encoding="utf-8")
    led.record(acct(1.0, inst()))  # cannot write under a file: must not raise
    assert time.time() > 0


def test_billed_only_instances_are_listed():
    from rulztrainer import ledger as L
    now = 1_800_000_000.0
    charges = {"charges": [{"time": now - 3600, "amount": 5.0, "kind": "gpu", "instance": 111, "description": "x"}],
               "error": "", "stale": False}
    data = L.panel_data([], [], charges, now)
    ids = [str(r["id"]) for r in data["instances"]]
    assert "111" in ids
    row = next(r for r in data["instances"] if str(r["id"]) == "111")
    assert row["billed"] == 5.0 and row["estimated"] is None
