"""The Fleet tab, the Rent GPUs tab, the Send dialog and "when all work is done": what is queued is what the page says,
controls keep what is typed or chosen, and nothing powers the PC off under running work (or waits for an instance that is
gone). Everything runs on fakes: no network, no GPU, no money."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("nicegui")
pytest.importorskip("nicegui.testing.user_simulation")

import psutil  # noqa: E402
import test_webui_fleet as tw  # noqa: E402
from nicegui import ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402
from test_watchers import run_to, watcher  # noqa: E402,F401
from test_webui_fleet import (  # noqa: E402,F401
    MAIN, FakeFleet, Holder, anyio_backend, env, inst, open_fleet, rec, running, setv, simulate, wait_until)

from rulzmusic.webui import app as webapp  # noqa: E402
from rulzmusic.webui import fleet_page, runconfig, state  # noqa: E402
from rulzmusic.webui import vastui as v  # noqa: E402


def one(user, marker):
    return next(iter(user.find(marker=marker).elements))


def real_planner(monkeypatch, root):
    """The page with the app's own form and planner instead of the test kit's config and fake plan_queue."""
    real = tw.build_test_kit

    def kit():
        k = real()
        del k.config
        k.plan_queue = None
        k.root = root
        return k

    monkeypatch.setattr(tw, "build_test_kit", kit)


def make_dataset(folder):
    folder.mkdir(parents=True)
    (folder / "a.wav").write_bytes(b"x")
    (folder / "a.txt").write_text("calm piano", encoding="utf-8")
    return folder


# ---------------------------------------------------------------- the Fleet tab: Add a run


@pytest.mark.anyio
async def test_a_renamed_run_trains_in_the_folder_of_its_new_name(env, monkeypatch):
    ds = make_dataset(env.tmp / "songs")
    state.get().form.update(name="song-run", dataset=str(ds), output_root=str(env.out), probes_held_out=[])
    real_planner(monkeypatch, env.tmp)
    fl = Holder.fleet = FakeFleet([inst(5)], [], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("Add a run", retries=30)
        setv(user, "fleet-add-job", "other-name")
        user.find(marker="fleet-add-submit").click()
        assert await wait_until(lambda: fl.calls("plan"))
    _, job, config, *_ = fl.calls("plan")[0]
    assert job == "other-name" and config["name"] == "other-name" and config["output_dir"] == "output/other-name"


@pytest.mark.anyio
async def test_the_train_pages_prefill_is_used_for_one_page_view(env, monkeypatch):
    st = state.get()
    st.form.update(name="first", steps=100, dataset=str(env.tmp))
    fleet_page.prefill_add(runconfig.to_config(st.form), "first", None, False, "form")
    real = tw.build_test_kit

    def kit():
        k = real()
        del k.config
        return k

    monkeypatch.setattr(tw, "build_test_kit", kit)
    fl = Holder.fleet = FakeFleet([inst(5)], [], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("Add a run", retries=30)
        assert one(user, "fleet-add-job").value == "first"
        user.find(marker="fleet-add-submit").click()
        assert await wait_until(lambda: len(fl.calls("plan")) == 1)
        st.form.update(name="second", steps=777)
        await open_fleet(user)
        await user.should_see("Add a run", retries=30)
        assert one(user, "fleet-add-job").value == "second"
        user.find(marker="fleet-add-submit").click()
        assert await wait_until(lambda: len(fl.calls("plan")) == 2)
    assert [(c[1], c[2]["train"]["steps"]) for c in fl.calls("plan")] == [("first", 100), ("second", 777)]


@pytest.mark.anyio
async def test_a_past_run_is_queued_again_from_its_dataset_folder_on_this_pc(env, monkeypatch):
    ds = make_dataset(env.tmp / "sets" / "songs")
    form = runconfig.form_defaults(str(env.out), str(ds))
    form.update(name="run-a", probes_held_out=[])
    there = dict(runconfig.to_config(form), dataset="datasets/songs_1a2b", output_dir="output/run-a")
    real_planner(monkeypatch, env.tmp)
    fl = Holder.fleet = FakeFleet([inst(5)], [rec(env, config=there)], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("Add a run", retries=30)
        setv(user, "fleet-add-source", "run")
        setv(user, "fleet-add-run", "r1")
        setv(user, "fleet-add-job", "again")
        user.find(marker="fleet-add-submit").click()
        await user.should_see("Dataset folder to send first", retries=30)
        await user.should_see("datasets/songs_1a2b", retries=30)  # said with what to do, instead of "missing"
        assert not fl.calls("plan")
        setv(user, "fleet-add-push", str(ds))
        user.find(marker="fleet-add-submit").click()
        assert await wait_until(lambda: fl.calls("plan"))
    _, job, config, _, push, *_ = fl.calls("plan")[0]
    assert job == "again" and config["dataset"] == "datasets/songs" and config["output_dir"] == "output/again"
    assert [os.path.realpath(p) for p in push] == [os.path.realpath(ds)]


# ---------------------------------------------------------------- the Fleet tab: cards, past runs, download rules


@pytest.mark.anyio
@pytest.mark.parametrize("split", [False, True])
async def test_stop_on_a_card_says_when_it_stops_a_whole_race(env, split):
    class Fleet(FakeFleet):
        def races(self):
            return [{"name": "m", "split": split, "entry": None if split else "e1", "state": "running"}]

    Holder.fleet = Fleet([running(5, job="m-rank-8")],
                         [rec(env, job="m-rank-8", state_="running", group="m", race="m", entry="e1")], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("box-5", retries=30)
        user.find(marker="fleet-stop-5").click()
        assert await wait_until(lambda: Holder.fleet.calls("stop_entry"))
    title, message, ok, _ = Holder.confirms[0]
    if split:
        assert title == "Stop m-rank-8 on instance 5?" and ok == "Stop the run"
    else:
        assert title == "Stop the whole race m on instance 5?" and "not started" in message and ok == "Stop the race"


@pytest.mark.anyio
async def test_the_per_run_rules_show_the_rule_in_force_and_stay_open(env):
    fl = Holder.fleet = FakeFleet([inst(5)], [rec(env)], root=env.tmp)  # the rule for every run: logs "end"
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("Per-run download rules", retries=30)
        assert one(user, "fleet-run-dl-r1-logs").value == "end"
        assert one(user, "fleet-run-dl-r1-samples").value == "off"
        panel = next(iter(user.find(kind=ui.expansion).elements))
        panel.value = True
        await asyncio.sleep(3.5)  # one refresh of the page: nothing changed, so nothing is redrawn
        assert not panel.is_deleted and panel.value
        setv(user, "fleet-run-dl-r1-logs", "off")  # the shown rule can be turned off for this run
        assert await wait_until(lambda: panel.is_deleted)
        assert fl.calls("set_download") == [("set_download", {"logs": "off"}, None, "r1")]
        assert next(iter(user.find(kind=ui.expansion).elements)).value  # redrawn after the save, still open


@pytest.mark.anyio
async def test_a_look_at_a_run_draws_only_that_runs_row(env):
    fl = Holder.fleet = FakeFleet([inst(5)], [rec(env, key=k, job=f"run-{k}") for k in ("r1", "r2", "r3")], root=env.tmp)

    def row(user, key):
        return one(user, f"fleet-run-{key}")

    def order(user):
        def place(key):
            holder = row(user, key).parent_slot.parent
            return holder.parent_slot.children.index(holder)

        return sorted(("r1", "r2", "r3"), key=place)

    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("run-r3", retries=30)
        first = {k: row(user, k).id for k in ("r1", "r2", "r3")}
        fl._runs = [dict(r, step=150, total=900) if r["key"] == "r2" else r for r in fl._runs]
        await user.should_see("step 150 / 900", retries=60)
        assert row(user, "r2").id != first["r2"]
        assert (row(user, "r1").id, row(user, "r3").id) == (first["r1"], first["r3"])
        second = row(user, "r2").id
        fl._runs = [fl._runs[2], fl._runs[0], fl._runs[1]]  # another order: the same rows, moved
        assert await wait_until(lambda: order(user) == ["r3", "r1", "r2"])
        assert [row(user, k).id for k in ("r1", "r2", "r3")] == [first["r1"], second, first["r3"]]
        fl._runs = fl._runs[1:]
        await user.should_not_see("run-r3", retries=60)
        await user.should_see("step 150 / 900")


@pytest.mark.anyio
async def test_two_records_with_one_key_are_both_shown_and_follow_changes(env):  # a copied file in the runs folder
    fl = Holder.fleet = FakeFleet([inst(5)], [rec(env, key=k, job=j) for k, j in
                                              (("r1", "run-a"), ("r1", "run-b"), ("r2", "run-c"))], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("run-c", retries=30)
        assert len(user.find(marker="fleet-run-r1").elements) == 2
        fl._runs = [fl._runs[2], fl._runs[0], dict(fl._runs[1], step=150, total=900)]
        await user.should_see("step 150 / 900", retries=60)
        assert len(user.find(marker="fleet-run-r1").elements) == 2


@pytest.mark.anyio
async def test_seconds_between_downloads_is_saved_when_typing_is_done(env):
    fl = Holder.fleet = FakeFleet([], [], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("Seconds between", retries=30)
        setv(user, "fleet-dl-every", 1)  # the first digit of 120
        await asyncio.sleep(0.3)
        assert not fl.calls("set_download") and one(user, "fleet-dl-every").value == 1
        setv(user, "fleet-dl-every", 120)
        user.find(marker="fleet-dl-every").trigger("keydown.enter")
        assert await wait_until(lambda: fl.calls("set_download"))
        assert fl.calls("set_download") == [("set_download", {}, 120, None)]
        setv(user, "fleet-dl-every", None)  # an emptied box goes back to the saved value
        user.find(marker="fleet-dl-every").trigger("blur")
        assert await wait_until(lambda: one(user, "fleet-dl-every").value == 300)
        assert len(fl.calls("set_download")) == 1


@pytest.mark.anyio
async def test_compare_gets_the_races_name(env, monkeypatch):
    class Fleet(FakeFleet):
        def group(self, name):
            return {"group": name, "parts": [{"job": "m-rank-8"}]}

    Holder.fleet = Fleet([], [rec(env, job="m-rank-8", group="m"), rec(env, key="r2", job="solo")], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("Race: m", retries=30)
        monkeypatch.setattr(ui.navigate, "to", lambda *a, **k: None)
        st = state.get()
        user.find(marker="fleet-run-compare-r1").click()
        assert await wait_until(lambda: st.compare_run == "m-rank-8")
        assert st.compare_group == "m"
        user.find(marker="fleet-run-compare-r2").click()
        assert await wait_until(lambda: st.compare_run == "solo")
        assert st.compare_group is None


@pytest.mark.anyio
async def test_controls_go_back_to_the_saved_value_when_saving_fails(env):
    class Fleet(FakeFleet):
        def set_download(self, modes, every=None, run=None):
            self.log.append(("set_download", dict(modes), every, run))
            raise OSError("state.json is locked")

        def set_instance(self, iid, **fields):
            self.log.append(("set_instance", iid, fields))
            raise OSError("state.json is locked")

    fl = Holder.fleet = Fleet([inst(5)], [], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("Automatic downloads", retries=30)
        setv(user, "fleet-dl-logs", "during")
        setv(user, "fleet-accept-5", False)
        assert await wait_until(lambda: fl.calls("set_download") and fl.calls("set_instance"))
        assert await wait_until(lambda: one(user, "fleet-dl-logs").value == "end"
                                and one(user, "fleet-accept-5").value is True)
        assert len(fl.calls("set_download")) == len(fl.calls("set_instance")) == 1


# ---------------------------------------------------------------- the Rent GPUs tab


class AlertFleet:
    def events(self, kinds=()):
        return [{"kind": "send_alert", "time": time.time(), "error": "Instance 1 is still billing."}]

    def runs(self):
        return [{"key": "k1", "job": "r1", "instance": 1, "state": "done"}]

    def read(self):
        return {"instances": {"1": {"id": 1}}}


def test_the_still_billing_alert_and_spend_use_the_apps_own_fleet(monkeypatch, tmp_path):
    from rulzmusic import ledger

    s = v.Services()
    s.modules["rulz_fleet"] = SimpleNamespace(Fleet=AlertFleet)
    s.market, s.key_override = SimpleNamespace(api=None), False
    assert s.fleet_getter is None  # as in the app: nobody sets it
    seen = {}
    monkeypatch.setattr(ledger, "panel_data", lambda rows, runs, charges, now, insts, members:
                        seen.update(runs=runs, members=members))
    fake_ledger = SimpleNamespace(rows=lambda since: [], home=tmp_path, settings=lambda: {})
    ui_ = v.VastUI(SimpleNamespace(local=True), services=s,
                   watch=SimpleNamespace(ledger=fake_ledger, snapshot=lambda: {}))
    assert ui_.collect_notices() == ["Instance 1 is still billing."]
    ui_.spend_data()
    assert [r["job"] for r in seen["runs"]] == ["r1"] and set(seen["members"]) == {"1"}


def test_no_fleet_gives_no_notices():
    s = v.Services()
    s.fleet_getter = lambda: None
    assert v.VastUI(SimpleNamespace(local=True), services=s).collect_notices() == []


def test_a_stop_that_worked_clears_the_old_alert():
    watch = v.AccountWatch(v.Services())
    watch.follow_stop(SimpleNamespace(watch_stop=lambda i: {"stopped": False, "alert": "still runs"}), 8)
    watch.follow_stop(SimpleNamespace(watch_stop=lambda i: {"stopped": False, "alert": "still runs"}), 7)
    watch.follow_stop(SimpleNamespace(watch_stop=lambda i: {"stopped": True}), 7)
    assert [a["id"] for a in watch.snapshot()["alerts"]] == [8]


@pytest.mark.anyio
async def test_a_stopped_instances_new_price_redraws_its_row(monkeypatch, env):
    row = {"id": 9, "status": "exited", "per_hour": 0.01, "storage_per_hour": 0.01, "dph_total": 0.50, "label": "x",
           "ours": True, "num_gpus": 1, "gpu_name": "RTX 5090"}
    market = SimpleNamespace(
        account=lambda: {"credit": 9.0, "instances": [dict(row)], "burn": {"per_hour": 0.01, "stopped": 1}},
        instances=lambda: [dict(row)], intents=lambda: [], machines=lambda: ([], [], ""), prefs=lambda: {},
        templates=lambda: [], api=None)
    s = v.Services()
    s.market, s.key_override, s.fleet_getter = market, True, lambda: None
    watch = v.AccountWatch(s)
    watch.poll()
    monkeypatch.setattr(v.MarketView, "build", lambda self, holder: None)
    drawn = []
    real = v.VastUI.draw_instances
    monkeypatch.setattr(v.VastUI, "draw_instances",
                        lambda self, rows, stopping: (drawn.append(rows[0]["dph_total"]), real(self, rows, stopping)))
    box = {}
    async with user_simulation(main_file=MAIN) as user:
        @ui.page("/rent-under-test")
        async def page():
            tab = box["tab"] = v.VastUI(webapp.build_kit("rent"), services=s, watch=watch)
            tab.kit.current_tab = lambda: "Rent GPUs"
            tab.build_tab()
            tab.tab_shown()

        await user.open("/rent-under-test")
        await user.should_see("#9", retries=30)
        await box["tab"].paint_tab(watch.snapshot())
        before = len(drawn)
        await box["tab"].paint_tab(watch.snapshot())
        assert len(drawn) == before  # nothing changed: not redrawn
        row["dph_total"] = 0.55
        watch.poll()
        await box["tab"].paint_tab(watch.snapshot())
        assert drawn[-1] == 0.55


# ---------------------------------------------------------------- the Send dialog


@pytest.mark.anyio
async def test_the_send_dialog_keeps_what_is_chosen_while_it_waits(env):
    out = {}
    async with user_simulation(main_file=MAIN) as user:
        @ui.page("/send-under-test")
        async def page():
            gate, asked = threading.Event(), threading.Event()

            def bucket_state(name):
                asked.set()
                gate.wait(10)
                return {"exists": True, "private": True}

            def preview(*a):
                asked.set()
                gate.wait(10)
                return SimpleNamespace(files=[], datasets=[], changes=[], blockers=[])

            s = v.Services()
            s.modules["rulz_files"] = SimpleNamespace(bucket_state=bucket_state)
            s.market = SimpleNamespace(set_prefs=lambda **k: out.update(saved=k),
                                       prefs=lambda: {"after": "stop", "idle_minutes": 60})
            s.manager = SimpleNamespace(preview=preview, instances=lambda: [])
            d = v.SendDialog(v.VastUI(webapp.build_kit("train"), services=s), {"family": "acestep15"}, "job",
                             env.tmp, [])
            d.build()

            d.bucket_info["loaded"] = True
            d.bucket_changed(SimpleNamespace(value="me/one"))
            task = asyncio.create_task(d.confirm_bucket())
            assert await wait_until(asked.is_set)
            d.bucket_changed(SimpleNamespace(value="typo/other"))
            gate.set()
            await task
            out.update(bucket=d.bucket, ok=d.bucket_ok)
            await d.confirm_bucket()
            out["ok_when_asked"] = d.bucket_ok

            gate.clear()
            asked.clear()
            task = asyncio.create_task(d.load())
            assert await wait_until(asked.is_set)
            d.set_after(SimpleNamespace(value="leave", sender=None))
            d.set_idle(SimpleNamespace(value=240))
            gate.set()
            await task
            out["chosen"] = (d.after, d.idle)
            ui.label("page is done")

        await user.open("/send-under-test")
        await user.should_see("page is done", retries=100)
    assert out["bucket"] == "typo/other" and out["ok"] is False
    assert out["ok_when_asked"] is True and out["saved"] == {"bucket": "typo/other"}
    assert out["chosen"] == ("leave", 240)


# ---------------------------------------------------------------- when all work is done


def test_an_instance_that_is_gone_does_not_block_when_all_is_done(watcher):  # noqa: F811
    home = watcher.home / "fleet"
    (home / "runs").mkdir(parents=True)
    (home / "runs" / "k1.json").write_text(json.dumps({"key": "k1", "state": "lost", "instance": 1}), encoding="utf-8")
    (home / "snapshots.json").write_text(json.dumps({"1": {"job_running": True}}), encoding="utf-8")

    def blockers(instance):
        (home / "state.json").write_text(json.dumps({"instances": {"1": instance}}), encoding="utf-8")
        return watcher.w.blockers_now()

    assert blockers({"id": 1, "gone": 100.0}) == []
    assert blockers({"id": 1}) == ["Fleet runs are training or starting"]
    assert blockers({"id": 1, "down": True}) == ["Fleet runs are training or starting"]  # out of reach: may train


def test_a_try_it_render_or_compare_export_holds_the_power_action_back(watcher, monkeypatch):  # noqa: F811
    t, st = watcher, state.get()
    folder = t.path / "try1"
    folder.mkdir()
    st.tryit.record_path.write_text(json.dumps({"pid": os.getpid(), "create_time": psutil.Process().create_time(),
                                                "job_dir": str(folder), "started": 1.0}), encoding="utf-8")
    assert t.w.blockers_now() == ["A Try it render is running on this PC"]
    t.w.after_queue_arm("shutdown")
    t.w.tick()
    run_to(t, 200)
    assert t.calls == [] and t.events == []
    st.tryit.record_path.unlink()
    exports = [1]
    monkeypatch.setitem(sys.modules, "rulzmusic.webui.compare_page", SimpleNamespace(exports_running=lambda: exports[0]))
    assert t.w.blockers_now() == ["A Compare export is running on this PC"]
    exports[0] = 0
    assert t.w.blockers_now() == []
