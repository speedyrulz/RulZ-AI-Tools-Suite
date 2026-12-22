"""The hooks that connect the Fleet tab and races on vast.ai to the existing pages (0.9.0, part D2): the Fleet tab and
its /fleet route (hidden on a vast.ai instance), remote races in jobs.py (remote_race.json is never a run and never a
local race), the Monitor's remote race card and its Stop, the Compare page's race groups, and the Train page's whole-race
send and "Add to the fleet queue". Everything runs on fakes: no network, no GPU, no money."""
from __future__ import annotations

import asyncio
import importlib
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts" / "vast"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from rulzmusic.webui import compare_page, fleet_page, frame, jobs, monitor_page, state  # noqa: E402
from rulzmusic.webui import vastui as v  # noqa: E402

pytest.importorskip("nicegui")
pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")


@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def simulate():
    async with user_simulation(main_file=MAIN) as user:
        if not hasattr(core.app.config, "reconnect_timeout"):
            core.app.config.reconnect_timeout = 3.0
        yield user


async def wait_until(fn, seconds: float = 10.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        await asyncio.sleep(0.1)
    return False


def present(user, **find) -> bool:
    try:
        return bool(user.find(**find).elements)
    except AssertionError:
        return False


# ---------------------------------------------------------------- folders


def write_json(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def remote_race(root: Path, name: str = "rc", *, split: bool = False, state_: str = "running", instance=4242,
                runs=None, entry="E7", entries=None) -> Path:
    runs = runs if runs is not None else [{"name": f"{name}-rank-8", "state": "done"},
                                          {"name": f"{name}-rank-16", "state": "running"}]
    folder = root / name
    write_json(folder / "remote_race.json", {
        "remote": True, "name": name, "setting": "rank", "values": [8, 16], "split": split,
        "entry": None if split else entry, "entries": entries if entries is not None else [entry],
        "instance": instance, "state": state_, "runs": runs})
    return folder


def local_race(root: Path, name: str = "lr") -> Path:
    folder = root / name
    write_json(folder / "race.json", {"name": name, "setting": "rank", "values": [8, 16], "state": "done",
                                      "runs": [{"name": f"{name}-rank-8", "state": "done"},
                                               {"name": f"{name}-rank-16", "state": "done"}]})
    return folder


def run_folder(root: Path, name: str, *, scores=True, remote=None) -> Path:
    folder = root / name
    status = {"state": "done", "step": 10, "steps": 10, "updated": 2.0, "started": 1.0}
    if scores:
        status["scores"] = [{"step": 10, "probe": "p", "probe_id": "p", "seed": 1, "path": f"samples/{name}.wav"}]
        status["probe_summary"] = [{"step": 10, "drift": 0.1}]
    write_json(folder / "status.json", status)
    if remote:
        write_json(folder / "remote.json", remote)
    return folder


# ---------------------------------------------------------------- the tab and its route


def test_the_fleet_tab_follows_rent_gpus_with_the_dns_icon():
    keys = [k for _l, _i, _p, k in frame.PAGES]
    assert keys.index("fleet") == keys.index("rent") + 1
    assert ("Fleet", "dns", "/fleet", "fleet") in frame.PAGES
    assert 'key in ("rent", "fleet") and vast_ui is None' in Path(frame.__file__).read_text(encoding="utf-8")


def test_the_state_has_the_fleet_fields_with_none_defaults():
    st = state.reset()
    assert st.fleet_prefill is None and st.compare_run is None and st.compare_group is None
    fleet_page.prefill_add({"name": "x"}, "x", {"setting": "rank", "values": "8, 16"}, False, "form")
    assert st.fleet_prefill["race"] == {"setting": "rank", "values": "8, 16"} and st.fleet_prefill["job"] == "x"


@pytest.fixture
def sim_env(tmp_path, monkeypatch):
    monkeypatch.delenv("VAST_INSTANCE", raising=False)
    monkeypatch.delenv("CONTAINER_ID", raising=False)
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(app_dir))
    st = state.reset()
    compare_page.TOKENS.clear()
    ds = tmp_path / "ds"
    ds.mkdir()
    old = (v.SERVICES.market, v.SERVICES.manager, v.SERVICES.fleet, v.SERVICES.fleet_getter, v.SERVICES.key_override)
    old_watch = dict(v.WATCH.data)
    fleet_page.PREFILL.clear()
    yield {"state": st, "app": app_dir, "tmp": tmp_path, "ds": ds, "out": st.output_root()}
    (v.SERVICES.market, v.SERVICES.manager, v.SERVICES.fleet, v.SERVICES.fleet_getter, v.SERVICES.key_override) = old
    v.WATCH.data = old_watch


@pytest.mark.anyio
async def test_the_fleet_route_exists_and_the_tab_shows_here_but_not_on_an_instance(sim_env, monkeypatch):
    v.SERVICES.fleet_getter = lambda: None  # no Fleet: the tab says so (the page itself is fleet_page's own test)
    async with simulate() as user:
        await user.open("/fleet")
        await user.should_see("Watch your vast.ai instances", retries=40)
        assert present(user, kind=ui.button, content="Fleet")
        assert present(user, kind=ui.button, content="Rent GPUs")
    monkeypatch.setenv("VAST_INSTANCE", "1")
    async with simulate() as user:
        await user.open("/fleet")
        await asyncio.sleep(0.5)
        assert not present(user, kind=ui.button, content="Fleet")
        assert not present(user, kind=ui.button, content="Rent GPUs")
        assert not present(user, content="Watch your vast.ai instances")  # nothing of the tab on an instance


def test_the_kit_gives_the_fleet_tab_what_it_reads(monkeypatch):
    monkeypatch.delenv("VAST_INSTANCE", raising=False)
    from rulzmusic.webui import app as webapp

    kit = webapp.build_kit("fleet", local=True)
    assert callable(kit.goto) and callable(kit.output_root) and callable(kit.confirm) and kit.root
    assert callable(kit.sa3_license_accepted) and kit.current_tab() == "Fleet" and kit.current_page() == "fleet"


# ---------------------------------------------------------------- jobs.py: remote races


def test_list_runs_skips_remote_races_and_list_remote_races_finds_them(tmp_path):
    out = tmp_path / "out"
    folder = remote_race(out, "rc")
    write_json(folder / "status.json", {"state": "done", "step": 1, "steps": 1})  # the downloaded race status
    run_folder(out, "plain")
    local_race(out, "lr")
    run_folder(out, "rc-rank-8")
    assert sorted(r["name"] for r in jobs.list_runs(out)) == ["plain", "rc-rank-8"]
    found = jobs.list_remote_races(out)
    assert [r["name"] for r in found] == ["rc"]
    race = found[0]
    assert race["remote"] is True and race["instance"] == 4242 and race["state"] == "running"
    assert race["entry"] == "E7" and race["entries"] == ["E7"] and race["split"] is False
    assert race["setting"] == "rank" and race["values"] == [8, 16] and len(race["runs"]) == 2
    assert {"name", "path", "state", "setting", "values", "runs", "updated"} <= set(race)


def test_list_races_ignores_remote_races_and_never_adopts_them(tmp_path):
    out = tmp_path / "out"
    remote_race(out, "rc")
    local_race(out, "lr")
    assert [r["name"] for r in jobs.list_races(out)] == ["lr"]
    assert all(not r.get("remote") for r in jobs.list_races(out))
    assert [r["name"] for r in jobs.list_remote_races(out)] == ["rc"]
    from rulzmusic import race as race_mod

    assert race_mod.read_race(out / "rc") is None  # no race.json: a local runner cannot start or adopt it


def test_a_half_written_remote_race_is_not_a_race_and_not_a_run(tmp_path):
    out = tmp_path / "out"
    (out / "bad").mkdir(parents=True)
    (out / "bad" / "remote_race.json").write_text("{not json", encoding="utf-8")
    assert jobs.list_remote_races(out) == []
    assert jobs.list_remote_races(tmp_path / "missing") == []


# ---------------------------------------------------------------- Monitor


def test_the_monitor_lists_remote_races_with_runs_over_and_in_all(tmp_path):
    out = tmp_path / "out"
    remote_race(out, "rc")
    run_folder(out, "plain")
    rows = {r["name"]: r for r in monitor_page.list_monitor_runs(out)}
    assert rows["rc"]["race"] is True and (rows["rc"]["step"], rows["rc"]["steps"]) == (1, 2)
    assert rows["rc"]["state"] == "training" and monitor_page.remote_tag(rows["rc"]["remote"]) == "on vast.ai 4242"
    assert "race" not in rows["plain"]


def test_remote_race_for_finds_the_race_of_one_of_its_runs(tmp_path):
    out = tmp_path / "out"
    folder = remote_race(out, "rc")
    run = run_folder(out, "rc-rank-8", remote={"instance": 4242, "job": "rc-rank-8", "entry": "E7", "race": "rc"})
    assert monitor_page.remote_race_for(folder, out)[0] == folder
    assert monitor_page.remote_race_for(run, out)[0] == folder
    assert monitor_page.remote_race_for(run_folder(out, "plain"), out) == (None, None)
    assert monitor_page.remote_race_progress(monitor_page.remote_race_for(run, out)[1]) == (1, 2, "rc-rank-16")


def test_stop_remote_race_stops_the_entry_of_a_whole_race_and_every_entry_of_a_split_one():
    calls = []

    class Fleet:
        def stop_entry(self, entry, kill=False):
            calls.append(entry)
            if entry == "E2":
                raise RuntimeError("That run is not running on vast.ai")
            return {"stopped": entry}

    v.SERVICES.install(manager=SimpleNamespace(fleet=Fleet()), fleet=Fleet(), has_key=True)
    monitor_page.stop_remote_race({"split": False, "entry": "E7", "entries": ["E7"]})
    assert calls == ["E7"]
    calls.clear()
    out = monitor_page.stop_remote_race({"split": True, "entry": None, "entries": ["E1", "E2", "E3"]})
    assert calls == ["E1", "E2", "E3"] and len(out) == 2  # the refused one is skipped, the others are stopped
    with pytest.raises(RuntimeError):
        monitor_page.stop_remote_race({"split": False, "entry": None, "entries": []})


@pytest.mark.anyio
@pytest.mark.parametrize("answer", ["stop", "cancel"])
async def test_the_monitor_shows_a_remote_race_and_its_stop_calls_stop_entry_after_a_confirm(sim_env, answer):
    out = sim_env["out"]
    folder = remote_race(out, "rc")
    stopped: list[str] = []

    class FakeFleet:
        def runs(self):
            return []

        def stop_entry(self, entry, kill=False):
            stopped.append(entry)
            return {"stopped": "rc"}

        def stop_run(self, name, kill=False):
            raise AssertionError("never a job- or instance-wide stop")

    class FakeMgr:
        fleet = FakeFleet()

        def sends(self):
            return []

        def get(self, sid):
            return None

    v.SERVICES.install(manager=FakeMgr(), fleet=FakeMgr.fleet, has_key=True)
    sim_env["state"].monitor_job = str(folder)
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("Race on vast.ai", retries=40)
        await user.should_see("Runs over: 1 of 2", retries=40)
        await user.should_see("Current run: rc-rank-16", retries=40)
        await user.should_see("rc-rank-8", retries=40)
        await user.should_see("on vast.ai 4242", retries=40)
        user.find(kind=ui.button, content="Stop").click()
        await user.should_see("Stop the whole race?", retries=40)
        assert stopped == []  # the question comes before the action
        if answer == "cancel":
            user.find(kind=ui.button, content="Cancel").click()
            await asyncio.sleep(0.5)
            assert stopped == []
        else:
            user.find(kind=ui.button, content="Stop the race").click()
            assert await wait_until(lambda: stopped == ["E7"])
    assert not (folder / "STOP").exists()  # a Fleet stop, never a local STOP file
    assert sim_env["state"].race.record() is None  # no local race job was touched


@pytest.mark.anyio
async def test_a_finished_remote_race_has_no_stop_and_a_run_of_it_shows_the_races_card(sim_env):
    out = sim_env["out"]
    done = remote_race(out, "rc", state_="done", runs=[{"name": "rc-rank-8", "state": "done"},
                                                      {"name": "rc-rank-16", "state": "done"}])
    run_folder(out, "rc-rank-8", remote={"instance": 4242, "job": "rc-rank-8", "entry": "E7", "race": "rc"})
    v.SERVICES.install(manager=SimpleNamespace(fleet=SimpleNamespace(runs=lambda: []), sends=lambda: []), has_key=True)
    st = sim_env["state"]
    st.monitor_job = str(done)
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("Runs over: 2 of 2", retries=40)
        assert not present(user, kind=ui.button, content="Stop")
        st.monitor_job = str(out / "rc-rank-8")
        await user.should_see("Runs over: 2 of 2", retries=40)  # the race's card also shows beside one of its runs
        await user.should_see("rc-rank-8", retries=40)


# ---------------------------------------------------------------- Compare


def test_compare_groups_list_a_races_runs_together_local_whole_and_split(tmp_path):
    out = tmp_path / "out"
    local_race(out, "lr")
    for n in ("lr-rank-8", "lr-rank-16"):
        run_folder(out, n)
    remote_race(out, "rc")
    for n in ("rc-rank-8", "rc-rank-16"):
        run_folder(out, n, remote={"instance": 4242, "job": n, "entry": "E7", "race": "rc"})
    remote_race(out, "sp", split=True, entries=["E1", "E2"], runs=[{"name": "sp-rank-8", "state": "done"},
                                                                 {"name": "sp-rank-16", "state": "pending"}])
    run_folder(out, "sp-rank-8", remote={"instance": 1, "job": "sp-rank-8", "entry": "E1", "race": "sp"})
    run_folder(out, "lonely")
    runs = compare_page.compare_runs(out)
    groups = compare_page.compare_groups(out, runs)
    assert groups == {"lr": ["lr-rank-8", "lr-rank-16"], "rc": ["rc-rank-8", "rc-rank-16"], "sp": ["sp-rank-8"]}
    assert runs["lr-rank-8"]["group"] == "lr" and runs["sp-rank-8"]["group"] == "sp" and runs["lonely"]["group"] == ""


@pytest.mark.anyio
async def test_compare_opens_with_the_asked_race_and_run_selected_and_clears_the_request(sim_env):
    out = sim_env["out"]
    remote_race(out, "rc")
    for n in ("rc-rank-8", "rc-rank-16"):
        run_folder(out, n, remote={"instance": 4242, "job": n, "entry": "E7", "race": "rc"})
    run_folder(out, "aaa-other")
    st = sim_env["state"]
    st.compare_group, st.compare_run = "rc", "rc-rank-16"
    async with simulate() as user:
        await user.open("/compare")
        assert await wait_until(lambda: present(user, marker="group"))
        assert await wait_until(lambda: user.find(marker="group").elements.pop().value == "rc")
        assert user.find(marker="a-run").elements.pop().value == "rc-rank-16"
        assert user.find(marker="b-run").elements.pop().value == "rc-rank-8"
        assert user.find(marker="a-run").elements.pop().options == ["rc-rank-8", "rc-rank-16"]  # only the race's runs
    assert st.compare_group is None and st.compare_run is None


@pytest.mark.anyio
async def test_compare_without_a_request_lists_all_runs(sim_env):
    out = sim_env["out"]
    remote_race(out, "rc")
    for n in ("rc-rank-8", "rc-rank-16"):
        run_folder(out, n, remote={"instance": 4242, "job": n, "entry": "E7", "race": "rc"})
    run_folder(out, "aaa-other")
    async with simulate() as user:
        await user.open("/compare")
        assert await wait_until(lambda: present(user, marker="group"))
        assert await wait_until(lambda: len(user.find(marker="a-run").elements.pop().options) == 3)
        assert user.find(marker="group").elements.pop().value == ""


# ---------------------------------------------------------------- Train page


def make_train_env(sim_env, **form):
    st = sim_env["state"]
    ds = sim_env["ds"]
    import numpy as np
    import soundfile as sf

    sf.write(str(ds / "song.wav"), (0.25 * np.sin(np.arange(12000) / 20)).astype("float32"), 8000)
    (ds / "song.caption.txt").write_text("warm synth pad", encoding="utf-8")
    st.dataset_dir = str(ds)
    st.form.update(dict(dataset=str(ds), output_root=str(sim_env["out"]), name="rc", race_setting="rank",
                        race_values="8, 16", probes_enabled=True), **form)
    return st


@pytest.mark.anyio
async def test_the_train_page_adds_to_the_fleet_queue_with_the_race_and_goes_to_the_fleet_tab(sim_env, monkeypatch):
    make_train_env(sim_env)
    v.SERVICES.fleet_getter = lambda: None
    seen: list[tuple] = []
    kept: list[dict] = []
    # a simulation drops the page modules from sys.modules when it ends: patch the module the next one will use
    live = importlib.import_module("rulzmusic.webui.fleet_page")
    real = live.prefill_add
    monkeypatch.setattr(live, "prefill_add", lambda *a, **k: (
        seen.append((a, k)), real(*a, **k), kept.append(dict(sim_env["state"].fleet_prefill)))[1])
    async with simulate() as user:
        await user.open("/train")
        assert not present(user, marker="add-to-fleet")  # hidden: only while Run on is vast.ai
        user.find(marker="run-on-vast").click()
        assert await wait_until(lambda: present(user, marker="add-to-fleet"))  # shown once Run on is vast.ai
        for _ in range(3):  # the button is enabled by the page's next refresh: a click before it is a no-op
            user.find(marker="add-to-fleet").click()
            if await wait_until(lambda: len(seen) >= 1, 3.0):
                break
        assert len(seen) >= 1
        await user.should_see("Watch your vast.ai instances", retries=40)  # the Fleet tab
    (config, job, race, split, source), _ = seen[0]
    assert job == "rc" and race == {"setting": "rank", "values": "8, 16"} and split is False and source == "form"
    assert config["name"] == "rc" and isinstance(config.get("probes"), dict) and "race" not in config
    assert kept[0]["race"] == race  # (the Fleet tab takes it once, when it opens)


@pytest.mark.anyio
async def test_only_send_to_vast_ai_is_the_primary_button_and_add_to_fleet_is_secondary(sim_env):
    make_train_env(sim_env)
    async with simulate() as user:
        await user.open("/train")
        user.find(marker="run-on-vast").click()
        assert await wait_until(lambda: present(user, marker="add-to-fleet"))
        send = user.find(kind=ui.button, content="Send to vast.ai").elements.pop()
        fleet = user.find(marker="add-to-fleet").elements.pop()
        assert "rz-secondary" in fleet.classes and "rz-secondary" not in send.classes  # one primary: Send to vast.ai


def fake_plan():
    return SimpleNamespace(files=[], blockers=[], datasets=[], changes=[])


@pytest.mark.anyio
async def test_a_race_in_the_form_is_sent_whole_with_its_spec(sim_env):
    make_train_env(sim_env)
    previews: list[dict] = []
    created: list[dict] = []

    class FakeMgr:
        def preview(self, config, root, gpus=1):
            previews.append(config)
            return fake_plan()

        def instances(self):
            return [{"id": 77, "status": "running", "gpu_name": "RTX 4090", "num_gpus": 1, "per_hour": 0.45,
                     "dph_total": 0.45, "is_rulz": True, "ours": False, "selectable": True, "sends": []}]

        def create(self, job, config, root, *, instance=None, start=False, rent=None, choices=None, after="stop",
                   idle_minutes=None, update=False, shown=None, output_root=None, install=False, race=None):
            created.append({"job": job, "config": config, "instance": instance, "race": race})
            return {"id": "s1", "job": job}

        def sends(self):
            return []

    class FakeMkt:
        def prefs(self):
            return {}

        def set_prefs(self, **kw):
            return {}

    v.SERVICES.install(market=FakeMkt(), manager=FakeMgr(), has_key=True)
    async with simulate() as user:
        await user.open("/train")
        user.find(marker="run-on-vast").click()
        await user.should_see("Send to vast.ai", retries=40)
        user.find(kind=ui.button, content="Send to vast.ai").click()
        await user.should_see("#77", retries=40)
        user.find(marker="vast-instance-77").click()
        await user.should_see(marker="vast-send", retries=30)
        user.find(marker="vast-send").click()
        assert await wait_until(lambda: len(created) == 1)
    race = created[0]["race"]
    assert created[0]["job"] == "rc" and created[0]["instance"] == 77
    assert race["name"] == "rc" and race["setting"] == "rank" and race["values"] == [8, 16]
    assert [r["name"] for r in race["runs"]] == ["rc-rank-8", "rc-rank-16"]
    assert [r["config"]["name"] for r in race["runs"]] == ["rc-rank-8", "rc-rank-16"]
    assert "race" not in created[0]["config"]  # the base config; the race travels as its own argument
    assert previews and previews[0]["race"] == {"name": "rc", "setting": "rank", "values": [8, 16]}  # the plan says "Race: ..."


@pytest.mark.anyio
async def test_a_race_whose_name_is_taken_is_refused_before_the_dialog_opens(sim_env):
    make_train_env(sim_env)
    (sim_env["out"] / "rc-rank-8").mkdir(parents=True)  # one of the runs' folders is taken
    opened: list = []

    class FakeMgr:
        def preview(self, *a, **k):
            opened.append(a)
            return fake_plan()

        def instances(self):
            return []

        def sends(self):
            return []

    v.SERVICES.install(market=SimpleNamespace(prefs=lambda: {}), manager=FakeMgr(), has_key=True)
    async with simulate() as user:
        await user.open("/train")
        user.find(marker="run-on-vast").click()
        await user.should_see("Send to vast.ai", retries=40)
        user.find(kind=ui.button, content="Send to vast.ai").click()
        await user.should_see("already in use", retries=40)
        await asyncio.sleep(0.3)
        assert opened == []


@pytest.mark.anyio
async def test_without_a_race_the_send_is_a_single_run_as_before(sim_env):
    make_train_env(sim_env, race_values="")
    created: list[dict] = []

    class FakeMgr:
        def preview(self, config, root, gpus=1):
            assert "race" not in config
            return fake_plan()

        def instances(self):
            return [{"id": 77, "status": "running", "gpu_name": "RTX 4090", "num_gpus": 1, "per_hour": 0.45,
                     "dph_total": 0.45, "is_rulz": True, "ours": False, "selectable": True, "sends": []}]

        def create(self, job, config, root, *, instance=None, **kw):
            created.append({"job": job, "kw": kw})
            return {"id": "s1", "job": job}

        def sends(self):
            return []

    v.SERVICES.install(market=SimpleNamespace(prefs=lambda: {}, set_prefs=lambda **k: {}), manager=FakeMgr(), has_key=True)
    async with simulate() as user:
        await user.open("/train")
        user.find(marker="run-on-vast").click()
        await user.should_see("Send to vast.ai", retries=40)
        user.find(kind=ui.button, content="Send to vast.ai").click()
        await user.should_see("#77", retries=40)
        user.find(marker="vast-instance-77").click()
        await user.should_see(marker="vast-send", retries=30)
        user.find(marker="vast-send").click()
        assert await wait_until(lambda: len(created) == 1)
    assert "race" not in created[0]["kw"]
