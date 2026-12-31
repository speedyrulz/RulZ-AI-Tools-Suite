"""SaladCloud's runs in the Runs list and on the run page (rulztrainer/app/saladruns.py), beside the demo's vast.ai runs and over
the pretend SaladCloud of test_rulz_salad_send. Nothing here can reach the network, use a GPU or spend."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts"))

import demo_runs  # noqa: E402
from test_rulz_salad_send import SaladWorld, quick, tm, ts  # noqa: E402, F401
from test_salad_routes import by_hand  # noqa: E402

from rulztrainer import history, salad  # noqa: E402
from rulztrainer.app import api, live, remoterun, saladroutes, security  # noqa: E402

BASE, HERE = "http://127.0.0.1:7870", ("127.0.0.1", 50000)


class App:
    """The new UI over the demo's folder, with a SaladWorld as SaladCloud."""

    def __init__(self, tmp_path, monkeypatch, on=True):
        for k, v in demo_runs.env_for(tmp_path / "demo").items():
            monkeypatch.setenv(k, v)
        self.w, root = SaladWorld(tmp_path), tmp_path / "demo"
        info = demo_runs.build(root)
        self.hooks = demo_runs.make_hooks(root, info, patch=monkeypatch, fleet=True)
        self.services = salad.Services(self.w.home, manager=self.w.mgr)
        self.services.say = lambda text: pytest.fail(text)
        if on:
            self.hooks.salad = saladroutes.SaladHooks(lambda: self.w.mgr, home=self.w.home, env={}, now=self.w.clock)
        app = FastAPI()
        self.ui = api.mount(app, self.hooks, dist_dir=tmp_path / "dist", names=set(), timing=live.Timing(hello_timeout=10.0))
        if on:
            self.ui.salad_relay.spawn = lambda fn: fn()
        self.client = TestClient(app, base_url=BASE, client=HERE)
        self.token = {security.TOKEN_HEADER: self.ui.tokens.issue()}
        self.vast = info["fleet"]["live"]

    def get(self, path, status=200):
        r = self.client.get("/api/v1" + path)
        assert r.status_code == status, (r.status_code, r.text)
        assert tm.KEY not in r.text
        return r.json()

    def post(self, path, body=None, status=200):
        r = self.client.post("/api/v1" + path, json=body or {}, headers=self.token)
        assert r.status_code == status, (r.status_code, r.text)
        return r.json()

    def rows(self):
        for relay in (self.ui.relay, self.ui.salad_relay):
            relay.forget_read()  # (a Fleet's state is read once a second at the most)
        return self.get("/runs")["runs"]

    def row(self, job="t1"):
        """The one row of this job."""
        (row,) = [r for r in self.rows() if r["job"] == job]
        return row

    def status(self, rid):
        """Asked twice: the first one sends the relay to the machine."""
        self.get(f"/runs/{rid}/status")
        self.w.fleet.drain()
        return self.get(f"/runs/{rid}/status")

    def finish(self):
        """The run goes to its end, its files come here and its machine is gone."""
        self.w.finish_runs()
        self.w.until(lambda: not self.w.cloud.groups, errors=True)
        status = {"run_id": "t1-1", "step": 100, "total": 100, "done": True}  # (the pretend machine has no real files)
        self.w.here("t1/status.json").write_text(json.dumps(status), encoding="utf-8")

    def ended(self):
        """A run that has ended, and what the app does with it by itself."""
        self.w.training()
        self.finish()
        self.services.keep_ended()


@pytest.fixture
def a(tmp_path, monkeypatch):
    return App(tmp_path, monkeypatch)


# ---------------------------------------------------------------- while it goes


def test_a_run_is_in_the_list_while_it_goes(a):
    before = {r["id"]: r["where"] for r in a.rows()}
    a.w.training()
    a.w.pass_time(1800)
    row = a.row()
    assert row["id"].startswith("fleet:salad_rulz-trainer-") and row["kind"] == "fleet" and row["state"] == "running"
    assert row["where"]["place"] == "SaladCloud" and row["where"]["detail"].startswith("RTX 3090")
    assert (row["step"], row["total"]) == (10, 100) and not any(row["actions"].values())
    assert row["remote"]["instance"] == a.w.rental()["id"] and row["remote"]["connection"] == "live"
    assert {r["id"]: r["where"] for r in a.rows() if r["id"] in before} == before  # (vast.ai's are as they were)


def test_what_it_cost_is_what_its_machine_was_billed(a):
    a.w.training()
    a.w.pass_time(3600)
    spent = a.w.rental()["spent"]
    assert spent > 0.19 and f"${spent:.2f}" in a.row()["where"]["detail"] and "estimate" not in a.row()["where"]["detail"]


def test_its_page_shows_what_the_machine_has(a):
    a.w.training()
    rid = a.row()["id"]
    st = a.status(rid)
    assert st["kind"] == "fleet" and st["canonical"] == rid and st["where"]["place"] == "SaladCloud"
    assert st["status"]["step"] == 10
    remote = st["remote"]
    assert remote["instance"] == a.w.rental()["id"] and remote["identity"] == "ok" and remote["connection"] == "live"
    assert remote["actions"] == {"stop": True, "download": False}
    assert a.get(f"/runs/{rid}/log?lines=5")["lines"] == ["step 10 of 100"]
    assert a.get(f"/runs/{rid}/saved")["groups"][0]["title"] == "t1_000010.safetensors"


def test_the_live_topic_has_its_progress_and_no_machine_for_vast_ai(a):
    a.w.training()
    plain = remoterun.fleet_topic(a.ui.relay)
    both = remoterun.fleet_topic(a.ui.relay, a.ui.salad_relay)
    rid = a.row()["id"]
    assert both["runs"][rid]["step"] == 10 and both["runs"][rid]["instance"] == a.w.rental()["id"]
    assert {k: v for k, v in both["runs"].items() if k != rid} == plain["runs"] and a.vast in plain["runs"]
    assert both["instances"] == plain["instances"] and both["rev"] != plain["rev"]
    a.w.m.jobs["t1"]["step"] = 20
    a.w.pass_time(60)
    a.ui.salad_relay.forget_read()
    assert remoterun.fleet_topic(a.ui.relay, a.ui.salad_relay)["rev"] != both["rev"]


def test_stop_run_stops_this_run_on_its_own_machine(a):
    sid = a.w.training()
    own, iid = a.w.m, a.w.rental()["id"]
    by_hand(a)
    other = a.w.box("by-hand")
    a.w.cloud.sleep(60)
    other.run("t1")
    a.w.pass_time(300)
    assert len(a.w.fleet.runs(state="running", job="t1")) == 2
    rid = next(r["id"] for r in a.rows() if r["job"] == "t1" and r["remote"]["instance"] == iid)
    path = f"/runs/{rid}/fleet/stop"
    a.post(path, {"confirm": True, "job": "t1", "instance": "salad:by-hand"}, status=409)
    a.post(path, {"confirm": True, "job": "t1", "instance": iid}, status=202)
    assert ("stop", "--job", "t1") in own.calls and not [c for c in other.calls if c[0] == "stop"]
    assert a.get(f"/salad/sends/{sid}")["send"]["stopping"] is True


def test_a_run_says_what_becomes_of_its_machine(a):
    a.w.training()
    by_hand(a)
    a.w.cloud.sleep(60)
    a.w.box("by-hand").run("other")
    a.w.pass_time(300)

    def machines():
        return {r["job"]: a.status(r["id"])["remote"]["machine"] for r in a.rows() if r["where"]["place"] == "SaladCloud"}

    assert machines() == {"t1": "ours", "other": "other"}
    a.w.cloud.stops_work = a.w.cloud.scales = False  # (so no stop is confirmed)
    iid = a.w.rental()["id"]
    a.w.market.stop("salad:by-hand")
    a.w.market.stop(iid)
    assert machines() == {"t1": "ending", "other": "ending"}
    a.w.market._put(a.w.market._record(iid), state="stopped", stopped_at=a.w.cloud.t)
    assert machines()["t1"] == "ended"
    a.w.market._put(a.w.market._record(iid), state="gone", stopped_at=None)  # (left alone by the user)
    assert machines()["t1"] == "other"


def test_records_that_cannot_be_read_are_no_machine_of_somebody_else(a):
    a.w.training()
    rid = a.row()["id"]
    a.w.market.path.write_text("{", encoding="utf-8")
    a.ui.salad_relay.forget_read()
    remote = a.status(rid)["remote"]
    assert remote["machine"] is None and "cannot be read" in remote["alert"]


def test_the_runs_list_stands_without_what_the_machines_cost(a, monkeypatch):
    a.w.training()
    rental = a.w.rental()
    monkeypatch.setattr(a.ui.salad_relay, "_rentals", lambda: {rental["id"]: {**rental, "spent": "much"}})
    assert a.row()["where"]["detail"].endswith("(estimate)")  # (for a damaged number there is the Fleet's own guess)
    monkeypatch.setattr(a.ui.salad_relay, "_rentals", lambda: 1 / 0)
    assert a.vast in [r["id"] for r in a.rows()]


def test_what_the_user_must_know_about_its_machine_is_on_its_page(a):
    a.w.training()
    rid = a.row()["id"]
    assert a.status(rid)["remote"]["alert"] is None
    rec = a.w.market._record(a.w.rental()["id"])
    a.w.market._put(rec, alerts={"stop": "It MAY STILL BE RUNNING AND BILLING."})
    a.ui.salad_relay.forget_read()
    assert a.status(rid)["remote"]["alert"] == "It MAY STILL BE RUNNING AND BILLING."


def test_nothing_calls_its_machine_an_instance(a):
    sid = a.w.training()
    rid, iid = a.row()["id"], a.w.rental()["id"]
    a.w.m.jobs["t1"]["run_id"] = "another"
    a.status(rid)
    assert "on the machine" in a.status(rid)["remote"]["note"]
    assert "instance" not in json.dumps(a.get(f"/salad/sends/{sid}")["send"])
    a.w.m.cut = True
    a.w.cloud.groups.clear()
    a.w.pass_time(600, errors=True)
    a.ui.salad_relay.forget_read()
    said = a.post(f"/runs/{rid}/fleet/stop", {"confirm": True, "job": "t1", "instance": iid}, status=409)["message"]
    assert "instance" not in said


def test_its_files_need_no_download(a):
    """They come by themselves while it goes and after it."""
    a.w.training()
    rid = a.row()["id"]
    before = list(a.w.fetched)
    assert "by themselves" in a.post(f"/runs/{rid}/fleet/download", {}, status=409)["message"]
    assert a.w.fetched == before


def test_no_training_state_yet_is_no_failed_download(a):
    a.w.training()
    rid = a.row()["id"]
    a.w.fleet.pull_states({"id": a.row()["remote"]["instance"]}, rid.removeprefix("fleet:"))  # (as it does by itself)
    (entry,) = a.w.fleet.downloads()
    assert entry["state"] == "failed"
    assert a.status(rid)["remote"]["download"] is None
    a.w.fleet._download_write({**entry, "error": "the disk of this PC is full"})
    assert a.status(rid)["remote"]["download"]["error"] == "the disk of this PC is full"
    for state in ("going", "done"):  # (it comes and goes by itself every few minutes: the page would jump)
        a.w.fleet._download_write({**entry, "state": state, "error": None})
        assert a.status(rid)["remote"]["download"] is None


def test_a_run_whose_files_are_still_on_their_way_is_not_removed(a):
    """One look without its machine makes it a lost one, while its send goes on."""
    a.w.training()
    rid = a.row()["id"]
    a.w.fleet.update_run(rid.removeprefix("fleet:"), lambda r: r.update(state="lost"))
    a.ui.salad_relay.forget_read()
    assert "on their way" in a.post("/runs/remove", {"ids": [rid]})["skipped"][0]["why"]
    (plan,) = a.post("/runs/remove-plan", {"ids": [rid]})["runs"]
    assert plan["files"] == "skip" and "on their way" in plan["why"]


def test_a_row_that_cannot_be_read_hides_no_run_of_vast_ai(a, monkeypatch):
    a.w.training()
    monkeypatch.setattr(a.ui.salad_relay, "row_remote", lambda *args: 1 / 0)
    assert a.vast in remoterun.fleet_topic(a.ui.relay, a.ui.salad_relay)["runs"]


def test_a_look_at_a_machine_uses_files_and_no_pipes(monkeypatch):
    """After a timeout an ssh inside the ssh may hold a pipe for ever on Windows (rulz_salad.run_with_files)."""
    import rulz_remote

    target, asked = object.__new__(rulz_remote.Remote), []
    target.conn = {"id": "salad:t"}
    done = remoterun.subprocess.CompletedProcess([], 0, b"x" * 5, b"")
    monkeypatch.setattr(rulz_remote.Remote, "agent", lambda self, *args, **kw: asked.append((args, kw)) or done)
    monkeypatch.setattr(remoterun.subprocess, "Popen", lambda *a, **k: pytest.fail("a pipe"))
    assert remoterun.capped_agent(target, ("job", "t1"), 5, retry=False) is done
    assert asked == [(("job", "t1"), {"retry": False, "timeout": remoterun.AGENT_TIMEOUT})]
    with pytest.raises(remoterun.RelayError):
        remoterun.capped_agent(target, ("job", "t1"), 4)


def test_what_cannot_be_done_yet_says_so(a):
    a.w.training()
    said = a.post(f"/runs/{a.row()['id']}/clarity", status=404)["message"]
    assert "SaladCloud" in said and "vast.ai" not in said


def test_vast_ai_is_never_asked_about_it(a, monkeypatch):
    a.w.training()
    rid, asked = a.row()["id"], []
    fleet = a.ui.relay.fleet()
    plain = type(fleet).load_run
    monkeypatch.setattr(type(fleet), "load_run", lambda self, key: asked.append((self, key)) or plain(self, key))
    a.status(rid)
    a.get(f"/runs/{a.vast}/status")
    assert asked and all(("salad_" in key) == (who is a.w.fleet) for who, key in asked)


# ---------------------------------------------------------------- after it


def test_an_ended_run_becomes_a_saved_run_with_its_files(a):
    a.w.training()
    live = a.row()["id"]
    a.finish()
    a.services.keep_ended()
    row = a.row()
    assert row["id"] == f"history:vast-{live.partition(':')[2]}" and row["kind"] == "history" and row["state"] == "finished"
    assert row["where"]["place"] == "SaladCloud" and "$" in row["where"]["detail"] and row["files"]
    st = a.get(f"/runs/{row['id']}/status")
    assert st["status"]["step"] == 100 and st["files"]
    assert st["where"] == {"place": "SaladCloud", "detail": "RTX 3090 (24 GB)"} and st["state"] == "finished"
    assert a.get(f"/runs/{live}/status")["canonical"] == row["id"]  # (a link that was kept leads there)
    rec = json.loads((history.history_dir() / f"{row['id'].partition(':')[2]}.json").read_text(encoding="utf-8"))
    assert Path(rec["job_dir"]) == a.w.here("t1") and rec["config_all"]["steps"] == 100


def test_a_run_on_a_machine_that_goes_on_keeps_its_page_and_so_the_way_to_its_files(a):
    """Of a machine that this app did not order, not every LoRA comes here by itself, and nobody ends it."""
    a.w.training()  # (the Fleet looks at the project while something of this app goes on there)
    by_hand(a)
    a.w.cloud.sleep(60)
    box = a.w.box("by-hand")
    box.run("other")
    a.w.pass_time(300)
    box.finish()
    a.w.pass_time(300)
    assert a.row("other")["state"] == "finished"
    a.services.keep_ended()
    assert a.row("other")["kind"] == "fleet"
    a.w.cloud.groups["by-hand"].update(status="stopped", rows=[])
    a.w.pass_time(300)
    a.services.keep_ended(now=1e9)
    assert a.row("other")["kind"] == "fleet"  # (one odd list proves nothing: it may be back at the next look)
    a.w.pass_time(900)
    a.services.keep_ended(now=2e9)
    assert a.row("other")["kind"] == "history"


def test_a_run_that_goes_is_not_saved_yet(a):
    a.w.training()
    a.services.keep_ended()
    assert a.row()["kind"] == "fleet" and not list(history.history_dir().glob("vast-salad_*.json"))


def test_a_saved_run_can_be_removed_and_does_not_come_back(a):
    a.ended()
    rid = a.row()["id"]
    assert a.post("/runs/remove", {"ids": [rid]})["removed"] == 1
    a.services.keep_ended(now=1e9)
    assert not [r for r in a.rows() if r["job"] == "t1"] and a.w.here("t1/extra.bin").exists()


def test_a_run_that_is_not_saved_yet_can_be_removed_once_it_has_ended(a):
    a.w.training()
    rid = a.row()["id"]
    got = a.post("/runs/remove", {"ids": [rid]})
    assert got["removed"] == 0 and got["skipped"] == [{"id": rid, "why": "It is running now."}]
    a.finish()
    assert a.row()["id"] == rid and a.post("/runs/remove", {"ids": [rid]})["removed"] == 1
    a.services.keep_ended()
    assert not [r for r in a.rows() if r["job"] == "t1"]


def test_removing_it_with_files_leaves_what_came_from_saladcloud(a):
    a.w.training()
    (plan,) = a.post("/runs/remove-plan", {"ids": [a.row()["id"]]})["runs"]
    assert (plan["files"], plan["why"]) == ("skip", "It is running now.")
    a.finish()
    rid = a.row()["id"]
    (plan,) = a.post("/runs/remove-plan", {"ids": [rid]})["runs"]
    assert plan["files"] == "skip" and "in a minute" in plan["why"]
    a.services.keep_ended()
    rid = a.row()["id"]
    (plan,) = a.post("/runs/remove-plan", {"ids": [rid]})["runs"]
    assert plan["files"] == "keep" and "stay on this PC" in plan["why"] and "vast.ai" not in plan["why"]
    assert a.post("/runs/remove", {"ids": [rid], "files": True, "plan": {rid: plan["token"]}})["removed"] == 1
    assert a.w.here("t1/extra.bin").exists() and not [r for r in a.rows() if r["job"] == "t1"]
    assert [s["run_id"] for s in a.get("/salad/sends")["sends"]] == [None]  # (its send leads nowhere now)


def test_a_send_leads_to_its_run(a):
    sid = a.w.send()
    assert a.get(f"/salad/sends/{sid}")["send"]["run_id"] is None
    a.w.until(lambda: a.w.view(sid)["state"] == "running")
    assert a.get(f"/salad/sends/{sid}")["send"]["run_id"] == a.row()["id"]


def test_run_again_takes_its_settings(a):
    a.ended()
    row = a.row()
    assert row["actions"] == {"again": True, "continue": False, "queue_again": True}


def test_a_saved_run_stays_when_saladcloud_is_off(a, tmp_path, monkeypatch):
    a.ended()
    a.hooks.salad = None
    ui = api.mount(FastAPI(), a.hooks, dist_dir=tmp_path / "dist", names=set())
    (row,) = [r for r in ui.lister.build()["runs"] if r["job"] == "t1"]
    assert row["where"] == {"place": "SaladCloud", "detail": "RTX 3090 (24 GB)"} and ui.salad_relay is None
    assert ui.resolver.resolve("fleet:" + row["id"].partition("vast-")[2]) is None
    assert ui.resolver.resolve(row["id"]).canonical == row["id"]


def test_the_classic_table_names_its_cloud(a):
    import webui

    a.ended()
    (rec,) = [r for r in history.list_runs() if r["job"] == "t1"]
    (row,) = webui.history_rows([rec])
    assert row["where"] == "SaladCloud · RTX 3090 (24 GB)"
