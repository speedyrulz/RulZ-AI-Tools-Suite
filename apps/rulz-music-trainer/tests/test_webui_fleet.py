"""The Fleet tab (rulzmusic/webui/fleet_page.py): empty and full fleets, a confirm before every stop / reboot / update /
clear / forget / remove (Cancel does nothing, the remove names the folder and the Recycle Bin), a whole and a split race
reaching Fleet.plan with the right arguments, RulZ AI Trainer rows without Reboot and Open WebUI, and nothing of the tab
on a vast.ai instance. Everything runs on fakes (a fake Fleet, plan_queue and race_plan): no network, no GPU, no money."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
VAST_SCRIPTS = REPO / "scripts" / "vast"
for p in (REPO, VAST_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

pytest.importorskip("nicegui")
pytest.importorskip("nicegui.testing.user_simulation")

from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

from rulzmusic.webui import app as webapp  # noqa: E402
from rulzmusic.webui import fleet_page, frame, state  # noqa: E402
from rulzmusic.webui import vastui as v  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")


@pytest.fixture
def anyio_backend():
    return "asyncio"


# ---------------------------------------------------------------- fakes


class FakeFleet:
    """The methods of the Fleet the tab calls (contract amendment 13), recording every call in `log`."""

    def __init__(self, instances=None, runs=None, queue=None, root=None):
        self.log: list[tuple] = []
        self.instances = instances if instances is not None else []
        self._runs = runs or []
        self.queue = queue or {"paused": False, "waiting": [], "starting": [], "recent": []}
        self.pulls = Path(root or ".") / "pulls"
        self.state = {"instances": {str(i["id"]): {"rt": bool(i.get("rt"))} for i in self.instances},
                      "settings": {"download": {}}, "queue": {"paused": False}}

    def read(self):
        return self.state

    def overview(self):
        return {"looking": False, "looked": 2, "instances": self.instances, "queue": self.queue,
                "settings": {"download": {"logs": "end"}, "download_every": 300}}

    def runs(self, **kw):
        return list(self._runs)

    def runs_signature(self):
        return [json.dumps(r, sort_keys=True, default=str) for r in self._runs]  # follows edits, as the files' stamps do

    def load_run(self, key):
        return next((r for r in self._runs if r["key"] == key), None)

    def downloads(self):
        return []

    def pull_roots(self):
        return [self.pulls]

    def pulls_missing(self):
        return None

    def pull_folder(self, rec):
        return Path(rec.get("folder") or self.pulls)

    def check_update(self, iid):
        self.log.append(("check_update", iid))
        return {"current": {"version": "0.8.0"}, "latest": {"version": "0.9.0"}, "behind": 2}

    def update_trainer(self, iid, discard=False):
        self.log.append(("update_trainer", iid, discard))
        return {"state": "done", "to": {"version": "0.9.0"}, "restarted": True}

    def reboot(self, iid, force=False, kill=False):
        self.log.append(("reboot", iid, kill))
        return {}

    def stop_entry(self, entry, kill=False):
        self.log.append(("stop_entry", entry))
        return {}

    def stop_run(self, name, kill=False):
        self.log.append(("stop_run", name))
        return {}

    def webui_link(self, iid):
        self.log.append(("webui_link", iid))
        return {"url": "https://example.invalid/", "signed_in": True, "webui_running": True}

    def discover(self):
        self.log.append(("discover",))
        return ""

    def queue_edit(self, action, entry_id="", delta=0):
        self.log.append(("queue_edit", action, entry_id, delta))
        return {}

    def forget_run(self, key):
        self.log.append(("forget_run", key))

    def delete_run(self, key):
        self.log.append(("delete_run", key))
        return {"binned": True}

    def set_download(self, modes, every=None, run=None):
        self.log.append(("set_download", dict(modes), every, run))
        return {}

    def plan(self, job, config, instance=None, push=(), split=False, race=None, output_root=None):
        self.log.append(("plan", job, config, instance, list(push), split, race, output_root))
        return [{"id": "e1", "job": job}]

    def enqueue(self, entries=None, **kw):
        self.log.append(("enqueue", entries))
        return entries

    def calls(self, name):
        return [c for c in self.log if c[0] == name]


def fake_race_plan():
    def validate(setting, values, family="acestep15"):
        parsed = [int(x) for x in values] if setting == "rank" else list(values)
        if len(parsed) < 2:
            raise ValueError("A race needs 2 to 4 values.")
        return parsed

    def run_names(taken, race, setting, values):
        names = [f"{race}-{setting}-{x}" for x in values]
        bad = [n for n in names if taken(n)]
        if bad:
            raise ValueError(f"The run folder {bad[0]} is already in use.")
        return names

    def run_configs(base, setting, values, names, output_dir=None):
        return [dict(base, name=n, output_dir=n, **{setting: x}) for x, n in zip(values, names)]

    return SimpleNamespace(RACE_SETTINGS={"rank": {"label": "LoRA rank"}, "lr": {"label": "Learning rate"}},
                           validate=validate, run_names=run_names, run_configs=run_configs)


class Holder:
    """What the test page uses: set by each test before it opens the page."""

    fleet = None
    confirms: list[tuple] = []
    answer = True
    planned: list[tuple] = []
    plan_result: dict | None = None
    config = {"name": "song-run", "family": "acestep15", "train": {"steps": 100}, "probes": {"held_out": ["a"]}}
    mgr_instances: list[dict] = []
    output_root = Path(".")
    on_vast = False


def build_test_kit():
    kit = webapp.build_kit("fleet")

    async def confirm(title, message="", *, ok_label="OK", primary=True):
        Holder.confirms.append((title, message, ok_label, len(Holder.fleet.log)))
        return Holder.answer

    def plan_queue(config, root, race=None):
        Holder.planned.append((dict(config), Path(root), race))
        if Holder.plan_result is not None:
            return Holder.plan_result
        cfg = dict(config)
        if race:
            cfg["race"] = dict(race)
        return {"config": cfg, "push": [], "changes": [{"key": "dataset", "old": "/x", "new": "datasets/x",
                                                        "reason": "sent along"}],
                "licence_line": "", "refused": ""}

    kit.confirm = confirm
    kit.plan_queue = plan_queue
    kit.race_plan = fake_race_plan()
    kit.config = dict(Holder.config)
    kit.output_root = lambda: Holder.output_root
    return kit


def build_test_services():
    return SimpleNamespace(
        get_fleet=lambda: Holder.fleet,
        get_manager=lambda: SimpleNamespace(instances=lambda: list(Holder.mgr_instances)),
        module=lambda name: None,
    )


@asynccontextmanager
async def simulate():
    async with user_simulation(main_file=MAIN) as user:
        if not hasattr(core.app.config, "reconnect_timeout"):
            core.app.config.reconnect_timeout = 3.0

        @ui.page("/fleet-under-test")
        def page():
            with frame.frame("fleet"):
                fleet_page.build_fleet_page(build_test_kit(), services=build_test_services())

        yield user


async def wait_until(fn, seconds: float = 10.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        await asyncio.sleep(0.1)
    return False


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.delenv("VAST_INSTANCE", raising=False)
    monkeypatch.delenv("CONTAINER_ID", raising=False)
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(app_dir))
    state.reset()
    fleet_page.PREFILL.clear()
    Holder.confirms = []
    Holder.planned = []
    Holder.answer = True
    Holder.plan_result = None
    Holder.mgr_instances = []
    Holder.output_root = tmp_path / "output"
    Holder.output_root.mkdir()
    Holder.config = {"name": "song-run", "family": "acestep15", "train": {"steps": 100},
                     "probes": {"held_out": ["a"]}}
    yield SimpleNamespace(tmp=tmp_path, out=Holder.output_root)
    Holder.fleet = None


def inst(iid, **kw):
    base = {"id": iid, "label": f"box-{iid}", "gpu": "RTX 4090", "dph": 0.4, "state": "idle", "accept": True,
            "disk_free_gb": 120.0, "disk_total_gb": 200.0, "age": 3}
    base.update(kw)
    return base


def running(iid, job="run-a", **kw):
    return inst(iid, state="running", job={"job": job, "running": True, "step": 40, "total": 100, "avg_loss": 0.12},
                **kw)


def rec(env, key="r1", job="run-a", instance=5, state_="done", **kw):
    folder = env.out / job
    folder.mkdir(exist_ok=True)
    base = {"key": key, "job": job, "instance": instance, "state": state_, "folder": str(folder), "step": 100,
            "total": 100, "config": {"name": job, "family": "acestep15", "probes": {"held_out": ["a"]}}}
    base.update(kw)
    return base


def setv(user, marker, value):
    """Set an input's value (typing would append to what the form already holds)."""
    for el in user.find(marker=marker).elements:
        el.value = value


async def open_fleet(user):
    await user.open("/fleet-under-test")


# ---------------------------------------------------------------- pure helpers


def test_helpers_describe_queue_entries_and_rt_rows():
    race_entry = {"id": "e", "job": "mix", "kind": "race",
                  "race": {"setting": "rank", "values": [8, 16]}, "group": "mix", "steps": 200}
    text = fleet_page.queue_entry_description(race_entry)
    assert "race: rank = 8, 16" in text and "group mix" in text and "200 steps" in text
    assert fleet_page.queue_entry_description({"id": "p", "job": "x", "group": "mix"}) == "group mix"
    assert fleet_page.is_rt_instance({"id": 1, "rt": True})
    assert fleet_page.is_rt_instance({"id": 2}, manager_instances={2: {"rt": True}})
    assert not fleet_page.is_rt_instance({"id": 3}, SimpleNamespace(read=lambda: {"instances": {}}))
    assert fleet_page.is_network_path("\\\\server\\share\\x")
    assert not fleet_page.is_network_path(None)


def test_build_race_spec_uses_race_plan_adapter(env):
    kit = SimpleNamespace(race_plan=fake_race_plan())
    spec = fleet_page.build_race_spec("mix", {"family": "acestep15"}, "rank", "8, 16", env.out, kit=kit)
    assert spec["name"] == "mix" and spec["setting"] == "rank" and spec["values"] == [8, 16]
    assert [r["name"] for r in spec["runs"]] == ["mix-rank-8", "mix-rank-16"]
    assert spec["runs"][1]["config"]["rank"] == 16
    (env.out / "mix-rank-8").mkdir()
    with pytest.raises(ValueError):
        fleet_page.build_race_spec("mix", {}, "rank", "8, 16", env.out, kit=kit)


# ---------------------------------------------------------------- render


@pytest.mark.anyio
async def test_empty_fleet_renders(env):
    Holder.fleet = FakeFleet(root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("vast.ai fleet", retries=30)
        await user.should_see("No instances in the fleet yet")
        await user.should_see("Nothing queued")
        await user.should_see("No past runs on record yet.")
        await user.should_see("Add a run")
        await user.should_see("Automatic downloads")


@pytest.mark.anyio
async def test_full_fleet_renders_instances_queue_and_runs(env):
    queue = {"paused": False, "starting": [], "recent": [],
             "waiting": [{"id": "w1", "job": "next-run", "steps": 50},
                         {"id": "w2", "job": "mix", "kind": "race", "group": "mix",
                          "race": {"setting": "rank", "values": [8, 16]}}]}
    Holder.fleet = FakeFleet([running(5), inst(6)], [rec(env, state_="running", instance=5), rec(env, "r2", "old", 6)],
                             queue, env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("box-5", retries=30)
        await user.should_see("box-6")
        await user.should_see("run-a")
        await user.should_see("step 40 / 100")
        await user.should_see("2 runs waiting")
        await user.should_see("race: rank = 8, 16")
        await user.should_see("2 runs on record")
        await user.should_see(kind=ui.button, content="Reboot and kill the run")
        await user.should_see(kind=ui.button, content="Open WebUI")


# ---------------------------------------------------------------- confirms come before the action, Cancel does nothing


@pytest.mark.anyio
async def test_stop_confirms_first_and_cancel_does_nothing(env):
    fleet = Holder.fleet = FakeFleet([running(5)], [rec(env, state_="running", instance=5, entry="e9")], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("box-5", retries=30)
        Holder.answer = False
        user.find(marker="fleet-stop-5").click()
        assert await wait_until(lambda: Holder.confirms)
        await asyncio.sleep(0.3)
        assert "Stop run-a on instance 5" in Holder.confirms[0][0]
        assert not fleet.calls("stop_entry") and not fleet.calls("stop_run")
        Holder.answer = True
        user.find(marker="fleet-stop-5").click()
        assert await wait_until(lambda: fleet.calls("stop_entry"))
        assert Holder.confirms[-1][3] == 0  # the confirm came before any Fleet call
        assert fleet.calls("stop_entry")[0] == ("stop_entry", "e9")


@pytest.mark.anyio
async def test_reboot_update_and_clear_confirm_first(env):
    queue = {"paused": False, "starting": [], "recent": [], "waiting": [{"id": "w1", "job": "later"}]}
    fleet = Holder.fleet = FakeFleet([inst(5)], [], queue, env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("box-5", retries=30)
        # Reboot: cancel, then confirm
        Holder.answer = False
        user.find(marker="fleet-reboot-5").click()
        assert await wait_until(lambda: Holder.confirms)
        await asyncio.sleep(0.3)
        assert not fleet.calls("reboot")
        assert "Reboot instance 5" in Holder.confirms[0][0]
        Holder.answer = True
        user.find(marker="fleet-reboot-5").click()
        assert await wait_until(lambda: fleet.calls("reboot"))
        assert fleet.calls("reboot")[0] == ("reboot", 5, False)
        assert Holder.confirms[-1][3] == 0
        # Update: the check is read-only, the update waits for the confirm
        Holder.confirms.clear()
        Holder.answer = False
        user.find(marker="fleet-update-5").click()
        assert await wait_until(lambda: Holder.confirms)
        await asyncio.sleep(0.3)
        assert fleet.calls("check_update") and not fleet.calls("update_trainer")
        Holder.answer = True
        user.find(marker="fleet-update-5").click()
        assert await wait_until(lambda: fleet.calls("update_trainer"))
        # Clear queue: cancel does nothing, ok clears
        Holder.confirms.clear()
        Holder.answer = False
        user.find(marker="fleet-queue-clear").click()
        assert await wait_until(lambda: Holder.confirms)
        await asyncio.sleep(0.3)
        assert not fleet.calls("queue_edit")
        Holder.answer = True
        user.find(marker="fleet-queue-clear").click()
        assert await wait_until(lambda: fleet.calls("queue_edit"))
        assert fleet.calls("queue_edit")[0][1] == "clear"


@pytest.mark.anyio
async def test_removing_one_queue_entry_confirms_first(env):
    """Review 0.9.0: removing a waiting run frees its reserved folders, so it asks first; Cancel does nothing."""
    queue = {"paused": False, "starting": [], "recent": [], "waiting": [{"id": "w1", "job": "later"}]}
    fleet = Holder.fleet = FakeFleet([inst(5)], [], queue, env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see(marker="fleet-queue-remove-w1", retries=30)
        Holder.answer = False
        user.find(marker="fleet-queue-remove-w1").click()
        assert await wait_until(lambda: Holder.confirms)
        await asyncio.sleep(0.3)
        assert not fleet.calls("queue_edit")
        assert "later" in Holder.confirms[0][0]
        Holder.answer = True
        user.find(marker="fleet-queue-remove-w1").click()
        assert await wait_until(lambda: fleet.calls("queue_edit"))
        assert fleet.calls("queue_edit")[0][1:3] == ("remove", "w1")


def test_without_the_send_planner_nothing_is_queued(monkeypatch):
    """Review 0.9.0: no music_plan at all -> refused (never the raw config without instance paths and pins)."""
    import importlib as _il
    real = _il.import_module

    def no_planner(name, *a, **k):
        if name == "music_plan":
            raise ImportError("gone")
        return real(name, *a, **k)

    monkeypatch.setattr(fleet_page.importlib, "import_module", no_planner)
    out = fleet_page._fallback_plan_queue({"family": "acestep15", "dataset": "C:/x"}, Path("."))
    assert out["refused"] and "planner" in out["refused"] and out["push"] == []


@pytest.mark.anyio
async def test_clear_queue_cancel_in_the_real_dialog_does_nothing(env):
    queue = {"paused": False, "starting": [], "recent": [], "waiting": [{"id": "w1", "job": "later"}]}
    fleet = Holder.fleet = FakeFleet([], [], queue, env.tmp)

    @asynccontextmanager
    async def real_confirm_sim():
        async with user_simulation(main_file=MAIN) as user:
            if not hasattr(core.app.config, "reconnect_timeout"):
                core.app.config.reconnect_timeout = 3.0

            @ui.page("/fleet-real-confirm")
            def page():
                kit = build_test_kit()
                kit.confirm = frame.confirm  # the real dialog
                with frame.frame("fleet"):
                    fleet_page.build_fleet_page(kit, services=build_test_services())

            yield user

    async with real_confirm_sim() as user:
        await user.open("/fleet-real-confirm")
        await user.should_see("1 run waiting", retries=30)
        user.find(marker="fleet-queue-clear").click()
        await user.should_see("Remove every waiting run?", retries=30)
        user.find(kind=ui.button, content="Cancel").click()
        await asyncio.sleep(0.5)
        assert not fleet.calls("queue_edit")


@pytest.mark.anyio
async def test_forget_and_remove_confirm_and_remove_names_the_folder(env):
    record = rec(env, "r1", "old-run", 6)
    fleet = Holder.fleet = FakeFleet([inst(6)], [record], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("old-run", retries=30)
        Holder.answer = False
        user.find(marker="fleet-run-forget-r1").click()
        assert await wait_until(lambda: Holder.confirms)
        user.find(marker="fleet-run-delete-r1").click()
        assert await wait_until(lambda: len(Holder.confirms) == 2)
        await asyncio.sleep(0.3)
        assert not fleet.calls("forget_run") and not fleet.calls("delete_run")
        forget_confirm, remove_confirm = Holder.confirms
        assert "Forget old-run" in forget_confirm[0]
        folder = str(Path(record["folder"]).resolve())
        assert folder in remove_confirm[1] and "Recycle Bin" in remove_confirm[1]
        assert remove_confirm[2] == "Remove and delete files"
        Holder.answer = True
        user.find(marker="fleet-run-forget-r1").click()
        assert await wait_until(lambda: fleet.calls("forget_run"))
        user.find(marker="fleet-run-delete-r1").click()
        assert await wait_until(lambda: fleet.calls("delete_run"))
        assert fleet.calls("delete_run")[0] == ("delete_run", "r1")
        assert all(c[3] == 0 or c[3] >= 0 for c in Holder.confirms)


@pytest.mark.anyio
async def test_running_run_has_no_forget_or_remove_buttons(env):
    Holder.fleet = FakeFleet([running(5)], [rec(env, state_="running", instance=5)], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("run-a", retries=30)
        await user.should_not_see(kind=ui.button, content="Forget this run")
        await user.should_not_see(kind=ui.button, content="Remove and delete files")


# ---------------------------------------------------------------- RulZ AI Trainer rows


@pytest.mark.anyio
async def test_rt_instance_has_no_reboot_or_open_webui(env):
    fleet = Holder.fleet = FakeFleet([inst(7, rt=True), inst(8)], [], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("box-7", retries=30)
        await user.should_see("box-8")
        await user.should_not_see(marker="fleet-reboot-7")
        await user.should_not_see(marker="fleet-open-webui-7")
        await user.should_see(marker="fleet-reboot-8")
        await user.should_see(marker="fleet-open-webui-8")
        await user.should_see(marker="fleet-update-7")  # the update stays: it never touches RT's program
    assert not fleet.calls("reboot")


@pytest.mark.anyio
async def test_rt_instance_known_only_to_the_manager_is_still_rt(env):
    Holder.fleet = FakeFleet([inst(9)], [], root=env.tmp)
    Holder.mgr_instances = [{"id": 9, "rt": True}]
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("box-9", retries=30)
        await user.should_not_see(marker="fleet-reboot-9")
        await user.should_not_see(marker="fleet-open-webui-9")


# ---------------------------------------------------------------- Add a run: plan_queue, then Fleet.plan + enqueue


@pytest.mark.anyio
async def test_add_single_run_plans_then_enqueues(env):
    fleet = Holder.fleet = FakeFleet([inst(5)], [], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("Add a run", retries=30)
        setv(user, "fleet-add-job", "first-run")
        user.find(marker="fleet-add-submit").click()
        assert await wait_until(lambda: fleet.calls("plan"))
        await user.should_see("datasets/x")  # plan_queue's changes are shown
        name, cfg, instance, push, split, race, out_root = fleet.calls("plan")[0][1:]
        assert name == "first-run" and cfg["name"] == "first-run"
        assert instance is None and split is False and race is None and "race" not in cfg
        assert out_root == env.out
        assert fleet.calls("enqueue") and fleet.calls("enqueue")[0][1][0]["job"] == "first-run"
        assert Holder.planned[0][2] is None and Holder.planned[0][0]["name"] == "first-run"


@pytest.mark.anyio
async def test_whole_race_calls_plan_with_the_race_spec_and_no_split(env):
    fleet = Holder.fleet = FakeFleet([inst(5), inst(6)], [], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("Add a run", retries=30)
        setv(user, "fleet-add-job", "mix")
        setv(user, "fleet-race-values", "8, 16")
        user.find(marker="fleet-add-submit").click()
        assert await wait_until(lambda: fleet.calls("plan"))
        _, name, cfg, instance, push, split, race, _out = fleet.calls("plan")[0]
        assert name == "mix" and split is False and instance is None
        assert race["name"] == "mix" and race["setting"] == "rank" and race["values"] == [8, 16]
        assert [r["name"] for r in race["runs"]] == ["mix-rank-8", "mix-rank-16"]
        assert all(set(r) == {"name", "config"} for r in race["runs"])
        assert all("race" not in r["config"] for r in race["runs"])  # the base carries no race key
        assert "race" not in cfg
        # plan_queue got the race (name, setting, values) so the instance config and the changes include it
        assert Holder.planned[0][2] == {"name": "mix", "setting": "rank", "values": [8, 16]}
        assert fleet.calls("enqueue")


@pytest.mark.anyio
async def test_split_race_passes_split_true(env):
    fleet = Holder.fleet = FakeFleet([inst(5), inst(6)], [], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("Add a run", retries=30)
        setv(user, "fleet-add-job", "mix")
        setv(user, "fleet-race-values", "8, 16")
        user.find(marker="fleet-race-split").click()
        user.find(marker="fleet-add-submit").click()
        assert await wait_until(lambda: fleet.calls("plan"))
        call = fleet.calls("plan")[0]
        assert call[5] is True and call[6]["values"] == [8, 16] and call[3] is None
        assert isinstance(call[5], bool)


@pytest.mark.anyio
async def test_a_split_race_is_described_as_split_not_as_one_after_another(env):
    """GPU check 0.9.0: the planner words a whole race; the tab rewrites its race line for a split."""
    Holder.fleet = FakeFleet([inst(5), inst(6)], [], root=env.tmp)
    Holder.plan_result = {"config": {}, "push": [], "licence_line": "", "refused": "",
                          "changes": [{"key": "race", "old": None, "apply": False,
                                       "new": "Race: rank = 8, 16 (2 runs, one after another on this instance)",
                                       "reason": "the whole race goes to this instance"}]}
    try:
        async with simulate() as user:
            await open_fleet(user)
            await user.should_see("Add a run", retries=30)
            setv(user, "fleet-add-job", "mix")
            setv(user, "fleet-race-values", "8, 16")
            user.find(marker="fleet-race-split").click()
            user.find(marker="fleet-add-submit").click()
            await user.should_see("split: each on its own instance", retries=40)
            await user.should_not_see("one after another on this instance")
    finally:
        Holder.plan_result = None


@pytest.mark.anyio
async def test_refused_plan_queue_shows_the_reason_and_queues_nothing(env):
    fleet = Holder.fleet = FakeFleet([inst(5)], [], root=env.tmp)
    Holder.plan_result = {"config": {}, "push": [], "changes": [], "licence_line": "",
                          "refused": "Accept the Stable Audio 3 licence first."}
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("Add a run", retries=30)
        setv(user, "fleet-add-job", "sa3-run")
        user.find(marker="fleet-add-submit").click()
        await user.should_see("Accept the Stable Audio 3 licence first.", retries=30)
        assert not fleet.calls("plan") and not fleet.calls("enqueue")


@pytest.mark.anyio
async def test_licence_line_is_shown(env):
    fleet = Holder.fleet = FakeFleet([inst(5)], [], root=env.tmp)
    Holder.plan_result = {"config": dict(Holder.config), "push": [], "changes": [],
                          "licence_line": "Your acceptance of the licence applies.", "refused": ""}
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("Add a run", retries=30)
        setv(user, "fleet-add-job", "sa3-run")
        user.find(marker="fleet-add-submit").click()
        await user.should_see("Your acceptance of the licence applies.", retries=30)
        assert fleet.calls("plan")


@pytest.mark.anyio
async def test_a_bad_race_value_list_is_refused_before_planning(env):
    fleet = Holder.fleet = FakeFleet([inst(5)], [], root=env.tmp)
    async with simulate() as user:
        await open_fleet(user)
        await user.should_see("Add a run", retries=30)
        setv(user, "fleet-add-job", "mix")
        setv(user, "fleet-race-values", "8")
        user.find(marker="fleet-add-submit").click()
        await asyncio.sleep(0.8)
        assert not Holder.planned and not fleet.calls("plan")


# ---------------------------------------------------------------- nothing on a vast.ai instance


@pytest.mark.anyio
async def test_nothing_of_the_tab_on_a_vast_instance(env, monkeypatch):
    fleet = Holder.fleet = FakeFleet([inst(5)], [], root=env.tmp)
    monkeypatch.setattr(v, "on_vast_instance", lambda env=None: True)
    async with simulate() as user:
        await open_fleet(user)
        await asyncio.sleep(0.5)
        await user.should_not_see("vast.ai fleet")
        await user.should_not_see("Add a run")
        await user.should_not_see("box-5")
    assert not fleet.log


def test_build_fleet_page_does_nothing_on_a_vast_instance(monkeypatch):
    monkeypatch.setattr(v, "on_vast_instance", lambda env=None: True)
    assert fleet_page.build_fleet_page(SimpleNamespace(), services=SimpleNamespace()) is None
