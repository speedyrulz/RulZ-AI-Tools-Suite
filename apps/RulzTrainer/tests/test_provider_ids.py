"""What an instance id is belongs to the manager (scripts/vast/rulz_ids.py): a Fleet and a SendManager ask their `ids`
object. For vast.ai that is int() as it always was; a second provider's ids are text. The fakes are those of the fleet's
and the sends' own tests: no network, no ssh, no GPU, and nothing real is rented or stopped."""
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_files  # noqa: E402
import rulz_fleet  # noqa: E402
from rulz_fleet import Fleet, Refused  # noqa: E402
from rulz_ids import VAST  # noqa: E402
from rulz_market import MarketError  # noqa: E402
from rulz_send import SendError, SendManager  # noqa: E402
from test_vast_fleet import listing  # noqa: E402
from test_vast_send import FakeMarket, FakeRemote, World, events, mrow, offer  # noqa: E402

from rulztrainer import renderhelper, vastui  # noqa: E402

A, B, WRONG = "salad:rulz-abc", "salad:rulz-b", "salad:x"


class SaladIds:
    """A second provider's ids, for these tests only."""

    @staticmethod
    def parse(v):
        if not isinstance(v, str) or not re.fullmatch(r"salad:[a-z0-9-]+", v):
            raise ValueError(f"not a SaladCloud id: {v!r}")
        return v

    sort = staticmethod(str)

    def path(self, v):
        return self.parse(v).replace(":", "-")


SALAD = SaladIds()


class SaladMarket(FakeMarket):
    """The real Market knows whole numbers only, so the rent of a text id is this fake's own."""

    def rent(self, *args, **kwargs):
        got = super().rent(*args, **kwargs)
        row, rental = self.rows.pop(got["id"]), self.rented[-1]
        self.rows[A] = dict(row, id=A)
        rental["id"] = A
        return dict(rental)


class SaladWorld(World):
    """The sends' world with text ids: the Fleet gets them by name, the SendManager takes its fleet's."""

    def __init__(self, tmp_path, ids=(A,), market=()):
        super().__init__(tmp_path, ids=ids)
        self.market = SaladMarket()
        for i in market:
            self.market.rows[i] = mrow(i)
        self.mgr = self.new_manager()

    def new_fleet(self):
        made = super().new_fleet()
        return Fleet(home=made.home, connect=made.connect, list_instances=made.list_instances, fetch=made.fetch,
                     send=made.send, now=self.clock, ids=SALAD)


def saved(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- vast.ai's own


@pytest.mark.parametrize("value", [7, "7", " 1", "1_0", 0, "0", 3.9, True, 12345678901])
def test_a_vast_id_is_parsed_exactly_as_int_does(value):
    assert VAST.parse(value) == int(value) and type(VAST.parse(value)) is int
    assert VAST.sort(value) == int(value)


@pytest.mark.parametrize("value", [None, "", "salad:x", "3.9", [], float("nan")])
def test_what_int_refuses_is_refused_the_same_way(value):
    with pytest.raises((TypeError, ValueError)) as by_int:
        int(value)
    for ask in (VAST.parse, VAST.sort):
        with pytest.raises((TypeError, ValueError)) as e:
            ask(value)
        assert e.type is by_int.type


def test_vast_ids_sort_by_number_and_their_folder_is_the_number():
    assert sorted(["10", "9", "100"], key=VAST.sort) == ["9", "10", "100"]
    assert [VAST.path(v) for v in (12345, "12345")] == ["12345", "12345"]


def test_the_managers_take_vast_ids_unless_told_otherwise(tmp_path):
    class PlainFleet:  # (a stand-in without `ids`)
        pass
    assert Fleet(home=tmp_path / "f").ids is VAST and SendManager(home=tmp_path, market=FakeMarket()).fleet.ids is VAST
    assert SendManager(home=tmp_path, fleet=PlainFleet(), market=FakeMarket()).ids is VAST
    fleet = Fleet(home=tmp_path / "f", ids=SALAD)
    assert SendManager(home=tmp_path, fleet=fleet, market=FakeMarket()).ids is SALAD
    own = SendManager(home=tmp_path, market=FakeMarket(), ids=SALAD)
    assert own.ids is SALAD and own.fleet.ids is SALAD


@pytest.mark.parametrize("ids, known", [(None, {"7": 7, A: None}), (SALAD, {"7": None, A: A})])
def test_an_unreadable_kept_look_names_its_instance_or_none(tmp_path, ids, known):
    fleet = Fleet(home=tmp_path / "f", ids=ids)
    fleet.home.mkdir()
    fleet.snaps_file.write_text(json.dumps({k: "no look" for k in known}), encoding="utf-8")
    assert {k: v["instance"] for k, v in fleet.snapshots().items()} == known


# ---------------------------------------------------------------- the seam, with text ids


def test_a_fleet_with_text_ids_works_from_the_list_to_the_files(tmp_path, capsys):
    w = SaladWorld(tmp_path, ids=(A, B))
    fleet = w.fleet
    w.listed = lambda: listing(w.machines.values())
    assert fleet.add_instance(B)["id"] == B  # (B first: what comes out in order was sorted)
    assert fleet.discover() == ""
    assert {k: v["id"] for k, v in saved(fleet.state_file)["instances"].items()} == {A: A, B: B}
    assert [e["instance"] for e in events(w, "instance_added")] == [A]

    w.machines[A].run("job")
    here, other = (fleet.add_watch("loss", "above", 0.1, instance=i)["id"] for i in (A, B))
    fleet.enqueue("pinned", {"steps": 5}, instance=B)
    w.tick()  # a look at both; the entry goes to the one it names
    w.tick()
    assert [(e["watch"], e["instance"]) for e in events(w, "watch") if e["job"] == "job"] == [(here, A)]
    assert {e["watch"] for e in events(w, "watch")} == {here, other}  # (B's own run set off B's)
    assert [e["instance"] for e in events(w, "dispatched")] == [B] and w.machines[B].running == "pinned"
    assert fleet.read()["queue"]["recent"][0]["instance"] == B
    rec = fleet.runs(instance=A)[0]
    assert rec["instance"] == A and rec["state"] == "running" and rec["key"] == "salad_rulz-abc-job-1"
    assert fleet.snapshots()[A]["instance"] == A

    view = fleet.overview()
    assert [(i["id"], i["state"]) for i in view["instances"]] == [(A, "running"), (B, "running")]
    assert rulz_fleet.cmd_instances(fleet, rulz_fleet.parser().parse_args(["instances"])) == 0
    assert [i["id"] for i in json.loads(capsys.readouterr().out)["instances"]] == [A, B]

    got = fleet.pull_now(rec["key"], ["best"])
    folder = fleet.pulls / "salad-rulz-abc" / "job"
    assert Path(got["folder"]) == folder and (folder / "best.bin").is_file() and got["fetched"] == 1
    assert [e["instance"] for e in fleet.downloads() if e["run"] == rec["key"]] == [A]

    w.listed = lambda: listing([w.machines[B]])  # A left the account
    fleet.discover()
    assert [e["instance"] for e in events(w, "instance_gone", "run_lost")] == [A, A]
    assert fleet.load_run(rec["key"])["state"] == "lost" and list(w.fleet.tick()) == [B]


def test_a_saved_stop_of_a_text_id_is_followed_to_its_end(tmp_path):
    w = SaladWorld(tmp_path, market=(A,))
    send = w.create(instance=A, after="stop")
    assert [i["id"] for i in w.mgr.instances()] == [A] and w.mgr.instances()[0]["sends"] == [send["id"]]
    w.market.stop_works = False  # it is told to stop, and goes on running
    assert w.run_to_end(send["id"])["state"] == "done"
    assert w.machines[A].configs["t1"] and w.market.of("stop") == [("stop", A)]
    w.restart()  # from here on only what is on disk is known
    assert [x["instance"] for x in saved(w.tmp / "sends.json")["stops"]] == [A]
    w.tick(130)
    assert [x["instance"] for x in w.mgr._read_stops()] == [A] and not events(w, "instance_stopped_after_run")
    w.tick(600)  # ten minutes: it is told again, and somebody is told
    assert w.market.of("stop") == [("stop", A)] * 2 and [e["instance"] for e in events(w, "send_alert")] == [A]
    w.market.stop_works = True
    w.market.rows[A].update(status="exited", actual_status="exited", intended_status="stopped", billing=False)
    w.tick(130)
    assert w.mgr._read_stops() == [] and [e["instance"] for e in events(w, "instance_stopped_after_run")] == [A]


def test_a_stop_that_waits_for_a_look_at_a_rented_text_id_is_made(tmp_path):
    w = SaladWorld(tmp_path)
    machine, model = w.machines[A], w.root / "unet.safetensors"
    model.write_bytes(b"w" * 10)

    def broken(what):
        machine.down = True
        raise rulz_files.FilesError("arrived changed twice", "checksum")
    w.files.on_upload = broken
    send = w.create(instance=None, rent={"offer": offer()}, after="stop",
                    config=w.config(transformer_file=str(model)), choices={str(model.resolve()): {"how": "upload"}})
    assert send["instance"] == A
    w.market.rows[A].update(status="running", actual_status="running")
    w.until(lambda: w.view(send["id"])["state"] == "failed")
    assert [x["instance"] for x in w.mgr._read()["pending_stops"]] == [A] and not w.market.of("stop")
    machine.down = False
    w.tick(60)
    w.tick(60)
    assert w.market.of("stop") == [("stop", A)] and not w.mgr._read()["pending_stops"]


def test_files_fetched_for_a_proof_wait_in_a_folder_windows_can_make(tmp_path):
    w, went = SaladWorld(tmp_path), []
    real = w.fleet.fetch

    def fetch(target, base, files, dest):
        went.append(dest.name)
        real(target, base, files, dest)
    w.fleet.fetch = fetch
    entry = {"path": "job/a.bin", "size": 5, "sha256": hashlib.sha256(b"xxxxx").hexdigest()}
    assert w.mgr._fetch_missing(FakeRemote(w.machines[A]), "/out", [entry], tmp_path / "here", A) == []
    assert went == [".proof-salad-rulz-abc"] and (tmp_path / "here" / "job" / "a.bin").read_bytes() == b"xxxxx"


# ---------------------------------------------------------------- vast.ai's managers and another provider's id

FLOW = {"key": "k", "end": None, "over": False, "released": False}
# every public entry that takes an instance id: (its name, the call, what it raises, what it reads of vast.ai's list or
# of this app's rentals before that). `f` the Fleet, `m` the SendManager, `w` the world, `key` an ended run.
ENTRIES = [
    ("instance", lambda f, m, w, key: f.instance(WRONG), Refused, []),
    ("add_instance", lambda f, m, w, key: f.add_instance(WRONG), ValueError, []),
    ("remove_instance", lambda f, m, w, key: f.remove_instance(WRONG), Refused, []),
    ("set_instance", lambda f, m, w, key: f.set_instance(WRONG, enabled=False), Refused, []),
    ("add_watch", lambda f, m, w, key: f.add_watch("loss", "above", 1, instance=WRONG), ValueError, []),
    ("plan", lambda f, m, w, key: f.plan("j", {"steps": 1}, instance=WRONG), ValueError, []),
    ("enqueue", lambda f, m, w, key: f.enqueue("j", {"steps": 1}, instance=WRONG), ValueError, []),
    ("continue_run", lambda f, m, w, key: f.continue_run(key, WRONG, str(w.tmp)), Refused, []),
    ("reboot", lambda f, m, w, key: f.reboot(WRONG, force=True), Refused, []),
    ("check_update", lambda f, m, w, key: f.check_update(WRONG), Refused, []),
    ("update_trainer", lambda f, m, w, key: f.update_trainer(WRONG), Refused, []),
    ("webui_link", lambda f, m, w, key: f.webui_link(WRONG), Refused, []),
    ("stop_run", lambda f, m, w, key: f.stop_run(WRONG), Refused, []),
    ("ask_run", lambda f, m, w, key: f.ask_run(WRONG, "save"), Refused, []),
    ("create", lambda f, m, w, key: w.create("j", instance=WRONG), ValueError, ["instances"]),
    ("create and start", lambda f, m, w, key: w.create("j", instance=WRONG, start=True), ValueError, ["instances"]),
    ("create, destroy", lambda f, m, w, key: w.create("j", instance=WRONG, after="destroy"), ValueError, ["rentals"]),
    ("clear_stop", lambda f, m, w, key: m.clear_stop(WRONG), ValueError, []),
    ("follow_stop", lambda f, m, w, key: m.follow_stop(WRONG), ValueError, []),
    ("end_rental", lambda f, m, w, key: m.end_rental("k", "delete-anyway", confirm=WRONG), SendError, []),
]


@pytest.mark.parametrize("call, error, reads", [e[1:] for e in ENTRIES], ids=[e[0] for e in ENTRIES])
def test_the_default_managers_refuse_another_providers_id(tmp_path, call, error, reads):
    w = World(tmp_path)
    fleet, mgr, market = w.fleet, w.mgr, w.market
    fleet.add_instance(1)
    w.machines["1"].run("old")
    fleet.tick()
    key = fleet.runs()[0]["key"]
    fleet.update_run(key, lambda r: r.update(state="ended", config={"steps": 1}))
    sid = w.create()["id"]
    mgr._mut(sid, lambda x: x.update(flow=dict(FLOW)))
    mgr.follow_stop(1)
    fleet.drain()
    market.rented.append({"id": 1, "label": "label-1", "send": None})
    market.calls.clear()
    asked, rows, rented = [], market.instances(), market.rentals()
    market.instances = lambda: asked.append("instances") or rows
    market.rentals = lambda: asked.append("rentals") or rented

    def never(*a, **kw):
        raise AssertionError("asked vast.ai or a machine")
    fleet.list_instances = fleet.connect = fleet.vast = never

    def files():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file() and p.suffix != ".lock"}
    before = files()
    with pytest.raises(error) as e:
        call(fleet, mgr, w, key)
    assert e.type is error and market.calls == [] and asked == reads
    assert files() == before


def test_a_question_about_another_providers_id_finds_nothing(tmp_path):
    w = World(tmp_path)
    w.fleet.add_instance(1)
    w.machines["1"].run("old")
    w.fleet.tick()
    assert w.fleet.runs(instance=WRONG) == [] and len(w.fleet.runs(instance="1")) == 1
    assert w.mgr.past_limit(WRONG) is False


@pytest.mark.parametrize("args", [["continue", "k"], ["runs"], ["queue", "add"], ["watch", "add"]], ids=lambda a: a[0])
def test_the_command_line_takes_whole_numbers_only(args, capsys):
    with pytest.raises(SystemExit) as e:
        rulz_fleet.parser().parse_args([*args, "--instance", WRONG])
    assert e.value.code == 2 and "invalid int value" in capsys.readouterr().err


# ---------------------------------------------------------------- the beat of the sends


@pytest.mark.parametrize("broken", ["settle", "_check_orphans"])
@pytest.mark.parametrize("problem", [RuntimeError("boom"), MarketError("boom", "network", False)],
                         ids=["a bug", "vast.ai"])
def test_stops_are_followed_whatever_goes_wrong_before_the_tick(tmp_path, monkeypatch, broken, problem):
    w = World(tmp_path)
    w.mgr.follow_stop(1)
    w.market.rows[1].update(status="exited", actual_status="exited", intended_status="stopped", billing=False)
    w.clock.t += 130

    def fail():
        raise problem
    monkeypatch.setattr(w.market if broken == "settle" else w.mgr, broken, fail)
    try:
        assert w.mgr.step() is True
        assert w.mgr._read_stops() == []  # tick() saw that it rests
        assert w.mgr.errors == ([f"{broken}: {problem!r}"] if isinstance(problem, RuntimeError) else ["boom"])
    finally:
        w.mgr.release()


@pytest.mark.parametrize("failed, minutes", [(True, 3), (False, 12)], ids=["the request failed", "still running"])
def test_a_running_machine_is_stopped_again_when_its_list_cannot_be_read(tmp_path, monkeypatch, failed, minutes):
    """The list is what step() and tick() share: a fault in it must not end the pass, nor make a machine look gone."""
    w = World(tmp_path)
    w.mgr.follow_stop(1)
    w.mgr._rows()  # the last list that could be read: it runs
    with w.mgr._edit() as data:
        data["stops"][0]["failed"] = failed
    stops = []
    monkeypatch.setattr(w.market, "stop", lambda iid, *a, **kw: stops.append(iid) or {})

    def fail():
        raise KeyError("id")
    monkeypatch.setattr(w.market, "instances", fail)
    try:
        for _ in range(minutes):
            w.clock.t += 60
            assert w.mgr.step() is True
        assert stops == [1]
        assert [s["instance"] for s in w.mgr._read_stops()] == [1]
        assert "instances: KeyError('id')" in w.mgr.errors
    finally:
        w.mgr.release()


def test_the_webui_prints_what_the_manager_caught_once(capsys):
    class Manager:
        errors: list = []

        def step(self):
            self.errors.append("settle: RuntimeError('boom')")
    manager = Manager()
    services = type("S", (), {"get_manager": lambda self: manager})()
    vastui.sends_loop(services, sleep=lambda s: None, rounds=4)
    assert capsys.readouterr().out.count("settle: RuntimeError('boom')") == 1
    assert manager.errors == []


# ---------------------------------------------------------------- the render helper


@pytest.mark.parametrize("instance", [WRONG, "abc", "-", "1.5", " 7", "\u00b2"])
def test_the_render_helper_never_takes_another_machine_for_an_id_it_cannot_read(monkeypatch, capsys, instance):
    for name in ("SshConnector", "Helper", "Status"):
        monkeypatch.setattr(renderhelper, name, lambda *a, _n=name, **kw: pytest.fail(f"built a {_n}"))
    assert renderhelper.main([f"--instance={instance}"]) == 2
    assert "--instance must be a whole number" in capsys.readouterr().err


def test_the_render_helper_connects_to_the_whole_number_it_was_given(monkeypatch):
    class Built(Exception):
        pass

    def connector(instance, key=None):
        raise Built(instance)
    monkeypatch.setattr(renderhelper, "SshConnector", connector)
    with pytest.raises(Built) as e:
        renderhelper.main(["--instance", "123456"])
    assert e.value.args == (123456,)
