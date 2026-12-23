"""The boot timer from this PC's side (RulZ AI Trainer's docs/vast-send-contract.md section 14): the rent that carries it
(rulz_market.py) and the send that tells it about this PC, waits for its stop and switches it off (rulz_send.py). The
fakes are those of the market's and the sends' own tests; the rented machine runs the real program
(test_vast_boot_timer.Box) on a temp folder and the world's clock. Nothing here rents, stops or reaches anything real.

Ported from RulZ AI Trainer 4.153.0 tests/test_vast_boot_send.py. MT: a whole race, and an instance of RulZ AI
Trainer (its own timer is told about this PC, and this app stops nothing there)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import music_identity as mi  # noqa: E402
import rulz_boot as boot  # noqa: E402
import rulz_market as mk  # noqa: E402
import test_vast_market as tm  # noqa: E402
import test_vast_send as ts  # noqa: E402
from test_vast_boot_timer import Box, Race, Shared  # noqa: E402
from test_vast_market import inst_row, rent_it, template_row  # noqa: E402

SECRET = "TEMPLATE-SECRET-xyz"
MINUTE = 60
market = tm.world  # the market over the fake opener


# ---------------------------------------------------------------- the rent


def body_of(market, n=-1):
    return market.vast.of("PUT", "asks")[n][2]


def without_label(body):
    return {k: v for k, v in body.items() if k != "label"}


def a_template(market, onstart, hash_id="abc", **kw):
    market.vast.templates = [template_row(hash_id, 5, "-e RULZMUSIC_REPO=x", onstart=onstart, **kw)]
    return {"hash_id": hash_id, "image": "i", "tag": "cuda-12.8.1-auto"}


def shown(market, iid=555, **kw):
    """What vast.ai lists after the rent: the instance with the start command of the body, unless `onstart` is given."""
    def effect(body):
        row = {"onstart": body.get("onstart"), **kw}
        market.vast.instances[iid] = inst_row(iid, label=body["label"], dph_total=0.5, **row)
    market.vast.rent_effect = effect


def test_without_boot_minutes_the_body_is_the_plain_one_and_no_template_is_read(market):
    shown(market)
    rental = rent_it(market, disk=200)
    assert without_label(body_of(market)) == without_label(mk._builtin_body(200, "x", None))
    assert rental["boot_timer"] is None and market.boot_timer_of(555) is None
    rent_it(market, template=a_template(market, "echo"), disk=150)
    assert without_label(body_of(market)) == {"template_hash_id": "abc", "disk": 150, "target_state": "running",
                                              "cancel_unavail": True}
    assert market.vast.of("GET", "template") == []


def test_the_built_in_template_gets_the_timer_and_nothing_else_changes(market):
    shown(market)
    rental = rent_it(market, disk=200, boot_minutes=45)
    body = body_of(market)
    assert body["onstart"] == boot.start_command(45, mk.BUILTIN_ONSTART) and len(body["onstart"]) <= 4000
    assert without_label(body) == dict(without_label(mk._builtin_body(200, "x", None)), onstart=body["onstart"])
    assert rental["boot_timer"] == {"minutes": 45, "state": "set", "why": ""} == market.boot_timer_of(555)
    assert market.boot_timer_of("555") == rental["boot_timer"] and market.boot_timer_of(1) is None
    assert market.vast.of("GET", "template") == []


@pytest.mark.parametrize("own", ["/opt/instance-tools/bin/entrypoint.sh", f"export A={SECRET}\n" + "echo 'x'\n" * 100,
                                 "#!/bin/bash\necho hi\n", "#!/usr/bin/env bash\r\necho hi\r\n", "", None],
                         ids=["entrypoint", "long", "bash", "env crlf", "empty", "none"])
def test_a_templates_own_start_command_stays_whole_after_the_timer(market, own):
    template = a_template(market, own)
    shown(market)
    rental = rent_it(market, template=template, disk=150, boot_minutes=60)
    body = body_of(market)
    assert body == {"template_hash_id": "abc", "disk": 150, "label": body["label"], "target_state": "running",
                    "cancel_unavail": True, "onstart": boot.start_command(60, own)}
    assert rental["boot_timer"]["state"] == "set"
    assert SECRET not in (market.home / "rentals.json").read_text(encoding="utf-8") + json.dumps(rental)


@pytest.mark.parametrize("own, more, why", [
    ("#!/usr/bin/python3\nprint('" + SECRET + "')", {}, "not a shell script"), ("x" * 3000, {}, "too long"),
    ("", {"runtype": "args"}, "does not use a start command")], ids=["python", "too long", "args"])
def test_a_template_the_timer_does_not_fit_is_rented_as_before_and_the_record_says_why(market, own, more, why):
    template = a_template(market, own, **more)
    assert why in market.boot_timer_problem(template)
    shown(market, onstart=own)
    rental = rent_it(market, template=template, disk=150, boot_minutes=60)
    assert "onstart" not in body_of(market) and body_of(market)["template_hash_id"] == "abc"
    assert rental["boot_timer"]["state"] == "uncovered" and why in rental["boot_timer"]["why"]
    assert SECRET not in json.dumps(market.rentals())


def test_a_template_without_the_field_for_its_start_command_keeps_what_vast_has(market):
    """The timer's command would replace it, and whatever the template does at its start would be lost."""
    template = a_template(market, "echo")
    del market.vast.templates[0]["onstart"]
    assert "could not be read" in market.boot_timer_problem(template)
    shown(market)
    rental = rent_it(market, template=template, disk=150, boot_minutes=60)
    assert "onstart" not in body_of(market) and rental["boot_timer"]["state"] == "uncovered"


def test_a_template_that_is_not_in_the_list_is_a_problem_and_its_rent_goes_on_uncovered(market):
    market.vast.templates = []
    gone = {"hash_id": "gone", "image": "i", "tag": "t"}
    assert market.boot_timer_problem(gone) == mk.TEMPLATE_GONE
    shown(market)
    rental = rent_it(market, template=gone, disk=150, boot_minutes=60)
    assert "onstart" not in body_of(market) and rental["boot_timer"]["state"] == "uncovered"


@pytest.mark.parametrize("trouble", ["network", "odd shape", "no user id"])
def test_a_template_list_that_cannot_be_read_stops_the_rent_before_it_is_sent(market, trouble):
    template = a_template(market, "echo " + SECRET)
    if trouble == "network":
        market.vast.fail = lambda m, p: OSError(SECRET) if "template" in p else None
    elif trouble == "odd shape":
        market.vast.templates = {"a": 1}
    else:
        market.vast.user = {"credit": 1.0}
    with pytest.raises(mk.MarketError):
        market.boot_timer_problem(template)
    with pytest.raises(mk.MarketError) as e:
        rent_it(market, template=template, disk=150, boot_minutes=60)
    assert e.value.definite is True and "nothing was rented" in e.value.message and SECRET not in e.value.message
    assert market.vast.of("PUT", "asks") == [] and market.intents() == [] and market.rentals() == []
    assert market.boot_timer_problem(None) == "" == market.boot_timer_problem({"hash_id": None})  # needs no list
    market.vast.fail = None
    shown(market)
    assert rent_it(market, boot_minutes=60)["boot_timer"]["state"] == "set"  # nothing was left open


@pytest.mark.parametrize("onstart, state", [("/opt/other.sh", "missing"), (None, "unknown"), ("", "unknown"),
                                            (7, "unknown")])
def test_what_vast_shows_after_the_rent_is_kept(market, onstart, state):
    shown(market, onstart=onstart)
    assert rent_it(market, boot_minutes=60)["boot_timer"] == {"minutes": 60, "state": state, "why": ""}


def test_an_instance_that_cannot_be_read_after_the_rent_is_unknown(market):
    assert rent_it(market, boot_minutes=60)["boot_timer"]["state"] == "unknown"


@pytest.mark.parametrize("how", ["settle", "check"])
def test_a_rent_whose_answer_was_lost_keeps_its_timer_when_it_is_found(market, how):
    template = a_template(market, "echo " + SECRET)
    shown(market, iid=901)
    market.vast.rent_answer = (500, "")
    with pytest.raises(mk.MarketError) as e:
        rent_it(market, template=template, disk=150, boot_minutes=75)
    label = e.value.data["label"]
    (intent,) = market.intents()
    assert intent["boot_timer"] == {"minutes": 75, "state": "unknown", "why": ""}
    assert SECRET not in json.dumps(intent) + (market.home / "rentals.json").read_text(encoding="utf-8")
    market.clock.sleep(6)
    rental = market.settle()[0]["rental"] if how == "settle" else market.check_intent(label)["rental"]
    assert rental["boot_timer"] == {"minutes": 75, "state": "set", "why": ""} == market.boot_timer_of(901)


def test_a_machine_whose_owner_left_it_running_is_not_said_to_have_a_timer(market):
    """`off` outlasts a stop and start, so the dialog of a later Start and send must not promise the timer."""
    shown(market)
    rent_it(market, boot_minutes=45)
    path = market.home / "rentals.json"
    before = path.read_bytes()
    market.boot_timer_switched(555, False)
    market.boot_timer_switched(1, True)
    assert path.read_bytes() == before  # nothing new: nothing written
    market.boot_timer_switched("555", True)
    assert market.boot_timer_of(555) == {"minutes": 45, "state": "off", "why": ""}
    market.boot_timer_switched(555, False)
    assert market.boot_timer_of(555) == {"minutes": 45, "state": "set", "why": ""}


def test_a_rentals_file_that_cannot_be_read_does_not_stop_the_note_about_the_timer(market):
    shown(market)
    rent_it(market, boot_minutes=45)
    (market.home / "rentals.json").write_text("{", encoding="utf-8")
    with pytest.raises(mk.MarketError):
        market.rentals()
    market.boot_timer_switched(555, True)  # a send's look goes on: the next one notes it


def test_an_intent_and_a_rental_of_an_older_version_have_no_timer(market):
    shown(market)
    market.vast.rent_answer = (500, "")
    with pytest.raises(mk.MarketError) as e:
        rent_it(market)
    path = market.home / "rentals.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["intents"][0]["boot_timer"]
    path.write_text(json.dumps(data), encoding="utf-8")
    rental = market.check_intent(e.value.data["label"])["rental"]
    assert rental["boot_timer"] is None and market.boot_timer_of(rental["id"]) is None


def test_a_refusal_that_repeats_the_templates_start_command_is_not_shown(market):
    template = a_template(market, f"export TOKEN={SECRET}; run")
    market.vast.rent_answer = (400, json.dumps({"msg": f"onstart: bad word {SECRET}"}))
    with pytest.raises(mk.MarketError) as e:
        rent_it(market, template=template, disk=150, boot_minutes=60)
    assert e.value.definite and SECRET not in e.value.message and "refused the rent" in e.value.message
    assert SECRET not in str(e.value) and market.intents() == []
    market.vast.rent_answer = (400, json.dumps({"msg": "offer taken"}))
    with pytest.raises(mk.MarketError) as e:
        rent_it(market, template=template, disk=150, boot_minutes=60)
    assert "offer taken" in e.value.message  # any other reason stays


def test_the_dialogs_answer_is_kept_a_minute_and_the_rent_reads_the_template_again(market):
    template = a_template(market, "echo")
    listed = market.templates()
    assert set(listed[0]) == set(mk.templates(market.api)[0]) and "onstart" not in json.dumps(listed)
    reads = len(market.vast.of("GET", "template"))
    assert market.boot_timer_problem(template) == "" and len(market.vast.of("GET", "template")) == reads
    market.clock.sleep(61)
    market.vast.templates[0]["onstart"] = "#!/usr/bin/python3\n"
    assert "not a shell script" in market.boot_timer_problem(template)
    assert market.boot_timer_problem(template) and len(market.vast.of("GET", "template")) == reads + 1
    market.vast.templates[0]["onstart"] = "echo changed"  # edited since the dialog
    shown(market)
    rent_it(market, template=template, disk=150, boot_minutes=60)
    assert body_of(market)["onstart"].endswith("\necho changed")


# ---------------------------------------------------------------- the send: a machine that runs the program


class BootMachine(ts.Machine):
    """A rented machine: before `installed` it answers only plain shell lines. `box` runs the boot timer, the watchdog
    and the runs; without one it is a machine as it always was."""

    def __init__(self, iid, box=None):
        super().__init__(iid)
        self.box, self.installed, self.old_install, self.lines = box, True, False, []
        self.run_pid = self.watch_pid = None
        self.watch_calls = []

    def answer(self, args, config):
        if not self.down and not self.installed:
            self.calls.append(tuple(args))
            return 127, b"", b"No such file or directory"
        return super().answer(args, config) if args[0] != "watchdog" or self.down else self.watchdog_answer(args)

    def watchdog_answer(self, args):
        if args[1] == "arm" and not self.can_stop:  # as the agent: nothing is armed that could stop nothing
            self.calls.append(tuple(args))
            self.watch_calls.append("arm")
            return 0, dict(self.watchdog, can_stop=False), b""
        self.during(args[1])
        got = super().answer(args, None)
        if self.box is not None and got[0] == 0:
            if args[1] == "arm" and self.watch_works:
                self.watch_pid = self.box.arm()
            elif args[1] == "disarm" and self.watch_pid:
                self.box.kill(self.watch_pid)
                self.watch_pid = None
            if args[1] in ("arm", "disarm") and not self.old_install:
                with self.box.agent_here() as agent:
                    agent.boot_timer_off(args[1] == "disarm")
        return got

    watch_works = True
    during = staticmethod(lambda what: None)  # something else happens while this PC waits for the answer

    def run(self, name, entry=None):
        super().run(name, entry)
        if self.box is not None:
            self.run_pid = self.box.start_run()

    def finish(self, state="done"):
        super().finish(state)
        if self.run_pid and self.box is not None:
            self.box.kill(self.run_pid)

    def snapshot(self):
        snap = super().snapshot()
        if self.box is not None and not self.old_install:
            with self.box.agent_here() as agent:
                snap["boot_timer"] = agent.boot_timer_contact()
        return snap


class BootRemote(ts.FakeRemote):
    def run(self, *args, **kwargs):
        done, m = super().run(*args, **kwargs), self.machine
        if done.returncode == 0:
            m.lines.append(args[0])
            m.during(args[0])
            if m.box is not None:
                done = SimpleNamespace(returncode=0, stdout=done.stdout + m.box.pc(args[0]), stderr=b"")
        return done


class BootMarket(ts.FakeMarket):
    """vast.ai with the boot timer: a rent makes the machine, and a machine that stops itself is at rest afterwards."""

    def __init__(self, world):
        super().__init__()
        self.world, self.timer_state, self.boot_minutes = world, "set", []
        self.lose_answer = False

    def rent(self, *args, **kwargs):
        rental = super().rent(*args, **kwargs)
        minutes = kwargs.get("boot_minutes")
        self.boot_minutes.append(minutes)
        timer = None
        if minutes is not None:
            timer = {"minutes": minutes, "state": self.timer_state,
                     "why": "This template's start command is too long." if self.timer_state == "uncovered" else ""}
        self.rented[-1]["boot_timer"] = rental["boot_timer"] = timer
        there = minutes is not None and self.timer_state in ("set", "unknown")
        self.world.new_machine(rental["id"], minutes if there else None)
        if self.lose_answer:
            self.lose_answer = False
            self.held = self.rented.pop()
            self.intent_rows.append({"label": rental["label"], "send": rental["send"], "state": "checking", "message": ""})
            raise mk.MarketError("no answer", "pending", False, data={"label": rental["label"]})
        return rental

    def boot_timer_switched(self, iid, off):
        for r in self.rented:
            if r["id"] == iid and r.get("boot_timer"):
                r["boot_timer"]["off"] = off

    def answer_found(self):
        self.rented.append(self.held)
        self.intent_rows.clear()

    def stop(self, *args, **kwargs):
        got = super().stop(*args, **kwargs)
        if self.stop_works:
            self.at_rest(got["id"])
        return got

    def at_rest(self, iid):
        self.rows[iid].update(status="exited", actual_status="exited", intended_status="stopped", billing=False,
                              per_hour=0.1)
        self.world.machines[str(iid)].down = True

    def start(self, *args, **kwargs):
        got = super().start(*args, **kwargs)
        self.rows[got["id"]].update(intended_status="running")
        self.world.boot(got["id"])
        return got


class BootWorld(ts.World):
    def __init__(self, tmp_path, executor="inline"):
        self.programs = []
        super().__init__(tmp_path, ids=(), executor=executor)
        self.market = BootMarket(self)
        self.mgr = self.new_manager()

    def new_machine(self, iid, minutes):
        box = None
        if minutes is not None:
            box = Box(self.tmp / f"box{iid}", minutes=minutes, clock=self.clock)
            box.on_stop = lambda: self.market.at_rest(iid) if not box.answers[0] else None
        self.machines[str(iid)] = BootMachine(iid, box)
        self.up(iid)

    def up(self, iid):
        self.market.rows[iid].update(status="running", actual_status="running", intended_status="running", billing=True)
        self.machines[str(iid)].down = False

    def boot(self, iid):
        """vast.ai starts the container again."""
        self.up(iid)
        if self.machines[str(iid)].box is not None:
            self.machines[str(iid)].box.start_container()

    def pass_time(self, seconds):
        """Time goes by on the machines; this PC does nothing (it is off, or between two looks)."""
        end = self.clock.t + seconds
        while self.clock.t < end:
            self.clock.t = min(end, self.clock.t + (300 if seconds > 600 else 15))
            for m in self.machines.values():
                if m.box is not None and not m.down:
                    m.box.timer.tick()

    def tick(self, seconds=30.0):
        self.pass_time(seconds)
        return super().tick(0)

    def rent(self, after="stop", idle=60, **kw):
        return self.create(instance=None, rent={"offer": ts.offer(), "disk": 200}, after=after, idle_minutes=idle, **kw)["id"]

    def step(self, sid):
        return self.view(sid)["step"]

    def ticks(self, n):
        for _ in range(n):
            self.tick()

    def hours(self, n):
        """Hours with this PC on, a look every 20 minutes."""
        for _ in range(int(n * 3)):
            self.tick(1200)

    @property
    def m(self):
        return self.machines["500"]


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "FakeRemote", BootRemote)
    return lambda **kw: BootWorld(tmp_path, **kw)


@pytest.fixture
def w(make):
    return make()


def stopped_by_us(w):
    return [c for c in w.market.calls if c[0] in ("stop", "destroy")]


def warnings(w, sid):
    return json.dumps(w.view(sid)["warnings"])


NEVER = ("The machine stopped itself: this PC had not connected within 60 minutes of its start. Nothing ran on it; only "
         "its disk still bills. Start it on the Rent GPUs tab and press Retry here, or destroy it.")


def test_a_pc_that_is_off_from_the_rent_on_costs_one_wait_and_start_and_retry_go_on(w):
    sid = w.rent()
    assert w.market.boot_minutes == [60] and not w.view(sid)["warnings"]
    w.pass_time(59 * MINUTE)
    assert w.market.rows[500]["billing"] is True
    w.pass_time(3 * 60 * MINUTE)
    assert len(w.m.box.asked) == 1 and w.market.rows[500]["billing"] is False  # it stopped itself after an hour
    w.restart()
    w.ticks(4)
    view = w.view(sid)
    assert view["state"] == "failed" and view["error"] == NEVER
    w.ticks(10)
    assert stopped_by_us(w) == [] and w.market.of("start") == []
    # Start on the Rent GPUs tab, Retry here
    w.mgr.clear_stop(500)
    w.market.start(500)
    w.mgr.retry(sid)
    w.ticks(3)
    assert w.view(sid)["state"] != "failed", w.view(sid)["error"]
    done = w.run_to_end(sid)
    assert done["state"] == "done" and w.market.of("stop") == [("stop", 500)] and len(w.m.box.asked) == 1


def test_retry_before_the_start_says_to_start_it_first(w):
    sid = w.rent()
    w.pass_time(2 * 60 * MINUTE)
    w.ticks(4)
    with pytest.raises(ts.SendError) as e:
        w.mgr.retry(sid)
    assert "Start it from the Rent GPUs tab" in str(e.value)
    assert w.market.of("start") == [] and stopped_by_us(w) == [] and w.view(sid)["error"] == NEVER
    w.mgr.clear_stop(500)
    w.market.start(500)
    w.mgr.retry(sid)
    assert w.run_to_end(sid)["state"] == "done"


def test_a_pc_that_goes_off_between_ssh_and_the_install(w):
    sid = w.rent()
    w.m.installed = False
    w.until(lambda: w.step(sid) == "setup")
    w.ticks(10)
    assert w.m.box.state["phase"] == "waiting" and w.m.lines.count(boot.CONTACT_LINE) >= 5
    w.pass_time(3 * 60 * MINUTE)
    assert len(w.m.box.asked) == 1 and w.market.rows[500]["billing"] is False
    w.ticks(4)
    view = w.view(sid)
    assert view["state"] == "failed" and stopped_by_us(w) == []
    assert "this PC had not been in contact with it for 60 minutes. Nothing ran on it" in view["error"]


def test_the_pc_tells_the_machine_until_the_watchdog_took_over(w):
    sid = w.rent(idle=10)
    assert w.market.boot_minutes == [30]  # never less than half an hour
    w.m.installed = False
    w.until(lambda: w.step(sid) == "setup")
    w.hours(0.7)  # of installing with this PC here
    assert w.m.box.asked == [] and w.step(sid) == "setup"
    w.m.installed = True
    w.until(lambda: w.view(sid)["run"])
    assert w.m.box.state["phase"] == "standby" and "boot_timer" not in warnings(w, sid)
    sent = w.m.lines.count(boot.CONTACT_LINE)
    w.m.installed = False  # looks fail (the WebUI restarts, an update): the watchdog guards
    w.ticks(5)
    assert w.m.lines.count(boot.CONTACT_LINE) == sent
    w.pass_time(5 * 60 * MINUTE)  # this PC off during the run
    assert w.m.box.asked == [] and w.market.rows[500]["billing"] is True


def test_a_machine_that_cannot_stop_itself_is_kept_through_uploads_run_and_downloads(make):
    w = make(executor="deferred")
    sid = w.rent(config=None)
    w.m.can_stop = False
    w.until(lambda: w.jobs_deferred)
    w.hours(3)  # of uploading
    assert w.m.box.asked == [] and w.m.box.state["phase"] == "waiting" and "cannot stop itself" in warnings(w, sid)
    w.executor_kind = "inline"
    while w.jobs_deferred:
        w.jobs_deferred.pop(0)()
    w.until(lambda: w.view(sid)["run"])
    w.hours(3)  # of training
    assert w.m.box.asked == []
    assert w.run_to_end(sid)["state"] == "done" and w.m.box.asked == []


def test_a_watchdog_that_was_armed_but_does_not_run_leaves_the_boot_timer_in_charge_and_told(w):
    sid = w.rent()
    w.m.watch_works = False
    w.until(lambda: w.view(sid)["run"])
    w.hours(2)
    assert w.m.box.state["phase"] == "waiting" and w.m.box.asked == []
    w.m.installed = False
    before = w.m.lines.count(boot.CONTACT_LINE)
    w.hours(2)
    assert w.m.lines.count(boot.CONTACT_LINE) > before and w.m.box.asked == []


def test_an_install_from_before_the_boot_timer_is_told_by_the_shell_line(make):
    w = make(executor="deferred")
    sid = w.rent()
    w.m.old_install, w.m.can_stop = True, False
    w.until(lambda: w.jobs_deferred)
    w.hours(3)  # of uploading: nothing on the machine shows that it is in use
    assert w.m.box.asked == [] and w.m.box.state["phase"] == "waiting"
    w.mgr.keep(sid)
    w.ticks(2)
    assert w.m.box.state["phase"] == "off"


# ---------------------------------------------------------------- left running


def test_leave_running_from_the_start_rents_without_a_timer_and_sends_no_line(w):
    sid = w.rent(after="leave")
    assert w.market.boot_minutes == [None] and w.m.box is None
    w.until(lambda: w.view(sid)["run"])
    assert not [x for x in w.m.lines if boot.MARK in x] and not w.mgr._read()["timer_offs"]
    assert w.run_to_end(sid)["state"] == "done" and stopped_by_us(w) == []


def test_keep_running_reaches_a_machine_without_an_install(w):
    sid = w.rent()
    w.m.installed = False
    w.until(lambda: w.step(sid) == "setup")
    w.mgr.keep(sid)
    assert (w.m.box.folder / "off").exists() and not w.mgr._read()["timer_offs"]
    w.pass_time(5 * 60 * MINUTE)
    assert w.m.box.asked == [] and w.m.box.state["phase"] == "off"


@pytest.mark.parametrize("how", ["keep", "cancel", "set_after"])
def test_keep_running_while_the_machine_is_out_of_reach_is_told_later_also_after_the_send_is_gone(w, how):
    sid = w.rent()
    w.m.installed = w.m.ssh_ok = False
    w.until(lambda: w.step(sid) == "reach")
    if how == "cancel":
        w.mgr.cancel(sid, "keep")
        w.tick()
        w.mgr.dismiss(sid)
    else:
        w.mgr.keep(sid) if how == "keep" else w.mgr.set_after(sid, "leave")
    assert [x["instance"] for x in w.mgr._read()["timer_offs"]] == [500]
    w.ticks(4)
    assert not (w.m.box.folder / "off").exists()
    w.restart()
    w.m.ssh_ok = True
    w.ticks(3)
    assert (w.m.box.folder / "off").exists() and w.mgr._read()["timer_offs"] == []
    w.pass_time(5 * 60 * MINUTE)
    assert w.m.box.asked == [] and w.market.rows[500]["billing"] is True


@pytest.mark.parametrize("how", ["keep", "cancel"])
@pytest.mark.parametrize("what", ["arm", boot.CONTACT_LINE], ids=["arm", "contact"])
def test_keep_running_clicked_while_the_guards_are_being_switched_on_wins(w, what, how):
    sid = w.rent()
    if what != "arm":
        w.m.installed = False
        w.until(lambda: w.step(sid) == "setup")
    clicked = []

    def during(now):
        if now == what and not clicked:
            clicked.append(1)
            w.mgr.keep(sid) if how == "keep" else w.mgr.cancel(sid, "keep")
    w.m.during = during
    w.until(lambda: clicked)
    w.ticks(4)
    assert (w.m.box.folder / "off").exists() and w.mgr._read()["timer_offs"] == []
    assert w.m.box.state["phase"] == "off" and w.m.watch_pid is None


@pytest.mark.parametrize("how", ["keep", "cancel", "leave from the start"])
def test_a_send_that_wants_the_machine_kept_does_not_take_the_guards_another_send_needs(w, how):
    first = w.rent()
    w.until(lambda: w.view(first)["run"])
    other = w.create(job="t2", instance=500, after="leave" if how == "leave from the start" else "stop", config=None)["id"]
    if how == "keep":
        w.mgr.keep(other)
    elif how == "cancel":
        w.mgr.cancel(other, "keep")
    assert not (w.m.box.folder / "off").exists() and w.m.watch_pid is not None  # (at once: this PC may go off now)
    w.ticks(4)
    assert w.m.box.state["phase"] == "standby" and w.m.watch_pid is not None


def test_the_guards_go_when_the_last_send_that_needed_them_is_over(w):
    first = w.rent()
    w.until(lambda: w.view(first)["run"])
    other = w.create(job="t2", instance=500, after="stop")["id"]
    w.mgr.keep(other)
    w.ticks(2)
    w.mgr.keep(first)
    w.ticks(4)
    assert w.m.box.state["phase"] == "off" and w.m.watch_pid is None and w.mgr._read()["timer_offs"] == []


def test_keep_running_before_a_lost_rent_is_found(w):
    w.market.lose_answer = True
    try:
        w.rent()
    except mk.MarketError:
        pass
    sid = w.mgr.sends()[0]["id"]
    w.ticks(2)
    w.mgr.keep(sid)
    w.market.answer_found()
    w.ticks(4)
    assert w.view(sid)["instance"] == 500 and (w.m.box.folder / "off").exists()
    w.pass_time(5 * 60 * MINUTE)
    assert w.m.box.asked == []


def test_stop_chosen_again_takes_the_off_away(w):
    sid = w.rent()
    w.m.installed = False
    w.until(lambda: w.step(sid) == "setup")
    w.mgr.keep(sid)
    w.ticks(2)
    assert w.m.box.state["phase"] == "off" and w.market.rented[-1]["boot_timer"]["off"] is True
    w.mgr.set_after(sid, "stop")
    w.ticks(3)
    assert w.m.box.state["phase"] == "waiting" and not (w.m.box.folder / "off").exists()
    assert w.market.rented[-1]["boot_timer"]["off"] is False
    w.pass_time(2 * 60 * MINUTE)
    assert len(w.m.box.asked) == 1


def test_stop_chosen_again_with_the_trainer_there_arms_the_watchdog(w):
    sid = w.rent()
    w.until(lambda: w.view(sid)["run"])
    w.mgr.keep(sid)
    w.ticks(2)
    assert w.m.box.state["phase"] == "off" and w.m.watch_pid is None
    assert w.market.rented[-1]["boot_timer"]["off"] is True
    w.mgr.set_after(sid, "stop")
    w.ticks(4)
    assert w.m.box.state["phase"] == "standby" and not (w.m.box.folder / "off").exists()
    assert w.market.rented[-1]["boot_timer"]["off"] is False


def test_stop_chosen_again_before_the_machine_was_told_drops_the_pending_off(w):
    sid = w.rent()
    w.m.installed = w.m.ssh_ok = False
    w.until(lambda: w.step(sid) == "reach")
    w.mgr.keep(sid)
    w.mgr.set_after(sid, "stop")
    assert w.mgr._read()["timer_offs"] == []
    w.m.ssh_ok = True
    w.ticks(4)
    assert not (w.m.box.folder / "off").exists() and w.m.box.state["phase"] == "waiting"


def test_a_pending_off_ends_with_the_machine(w):
    sid = w.rent()
    w.m.installed = w.m.ssh_ok = False
    w.until(lambda: w.step(sid) == "reach")
    w.mgr.cancel(sid, "keep")
    del w.market.rows[500]
    w.ticks(6)
    assert w.mgr._read()["timer_offs"] == []


def test_a_pending_off_outlasts_a_stop_and_start_as_one_that_got_through_does(w):
    """Its host stops and starts the machine before this PC could tell it that it is to be left running."""
    sid = w.rent()
    w.m.installed = w.m.ssh_ok = False
    w.until(lambda: w.step(sid) == "reach")
    w.mgr.cancel(sid, "keep")
    w.market.at_rest(500)
    w.ticks(20)
    w.boot(500)
    w.m.ssh_ok = True
    w.ticks(3)
    assert (w.m.box.folder / "off").exists() and w.mgr._read()["timer_offs"] == []
    w.pass_time(5 * 60 * MINUTE)
    assert w.m.box.asked == [] and w.market.rows[500]["billing"] is True


@pytest.mark.parametrize("what", ["disarm", boot.OFF_LINE], ids=["agent", "line"])
def test_keep_running_is_on_disk_before_the_machine_is_asked(w, what):
    """ssh can take a minute to give up, and this app may be closed in that minute."""
    sid = w.rent()
    w.until(lambda: w.m.watch_pid is not None)
    kept = []
    w.m.during = lambda now: kept.append([x["instance"] for x in w.mgr._read()["timer_offs"]]) if now == what else None
    w.mgr.keep(sid)
    assert kept and kept[0] == [500] and w.mgr._read()["timer_offs"] == []


@pytest.mark.parametrize("after", ["stop", "leave"])
def test_a_start_that_vast_refuses_leaves_an_older_pending_off_alone(w, after):
    sid = w.rent()
    w.m.installed = w.m.ssh_ok = False
    w.until(lambda: w.step(sid) == "reach")
    w.mgr.cancel(sid, "keep")
    w.market.at_rest(500)
    w.ticks(2)

    def refused(*args, **kwargs):
        raise mk.MarketError("no", "refused", True)
    w.market.start, works = refused, w.market.start
    with pytest.raises(mk.MarketError):
        w.create(job="t2", instance=500, after=after, start=True)
    w.market.start = works
    assert [x["instance"] for x in w.mgr._read()["timer_offs"]] == [500]
    w.boot(500)
    w.m.ssh_ok = True
    w.ticks(3)
    assert (w.m.box.folder / "off").exists()


def test_a_later_send_that_wants_the_stop_drops_an_older_pending_off(w):
    sid = w.rent()
    w.m.installed = w.m.ssh_ok = False
    w.until(lambda: w.step(sid) == "reach")
    w.mgr.cancel(sid, "keep")
    w.tick()
    w.create(job="t2", instance=500, after="stop")
    w.tick()
    assert w.mgr._read()["timer_offs"] == []
    w.m.ssh_ok = w.m.installed = True
    w.ticks(4)
    assert not (w.m.box.folder / "off").exists()


def test_a_send_that_leaves_an_earlier_rental_running_switches_its_timer_off(w):
    w.run_to_end(w.rent(after="stop"))
    w.market.start(500)
    w.mgr.clear_stop(500)
    sid = w.create(job="t2", instance=500, after="leave")["id"]
    w.ticks(3)
    assert (w.m.box.folder / "off").exists() and w.mgr._read()["timer_offs"] == []
    assert w.run_to_end(sid)["state"] == "done"
    w.pass_time(5 * 60 * MINUTE)
    assert w.m.box.asked == [] and w.market.rows[500]["billing"] is True


# ---------------------------------------------------------------- who stopped it, and what is said


def test_a_stop_of_ours_is_never_called_the_machines_own(w):
    sid = w.rent()
    w.m.installed = w.m.ssh_ok = False
    w.until(lambda: w.step(sid) == "reach")
    w.market.stop(500)
    w.mgr.follow_stop(500)
    w.ticks(4)
    w.pass_time(3 * 60 * MINUTE)
    w.ticks(4)
    assert "stopped itself" not in json.dumps(w.view(sid))


@pytest.mark.parametrize("row", [{"intended_status": "running"}, {"billing": True}, {"status": "loading"}])
def test_a_machine_at_rest_for_another_reason_did_not_stop_itself(w, row):
    sid = w.rent()
    w.m.box.answers = ["Stop failed: 401"]
    w.pass_time(2 * 60 * MINUTE)
    w.market.at_rest(500)
    w.market.rows[500].update(row)
    w.ticks(4)
    assert "stopped itself" not in json.dumps(w.view(sid))


def test_a_machine_that_is_stopped_before_the_wait_is_over_did_not_stop_itself(w):
    sid = w.rent()
    w.pass_time(20 * MINUTE)
    w.market.at_rest(500)  # on vast.ai's own page
    w.ticks(4)
    assert "stopped itself" not in json.dumps(w.view(sid))


def test_a_machine_stopped_by_hand_during_the_send_never_turns_into_one_that_stopped_itself(w):
    sid = w.rent()
    w.m.installed = False
    w.until(lambda: w.step(sid) == "setup")
    w.market.at_rest(500)  # on vast.ai's own page, with this PC on and in contact a moment ago
    w.ticks(4)
    assert w.view(sid)["state"] == "interrupted"
    w.hours(3)
    assert w.view(sid)["state"] == "interrupted" and "stopped itself" not in json.dumps(w.view(sid))


def test_a_machine_that_answers_once_more_after_its_stop_was_taken_still_stopped_itself(w):
    sid = w.rent(idle=30)
    w.m.installed = False
    w.until(lambda: w.step(sid) == "setup")
    w.m.box.on_stop = lambda: None  # vast.ai took the stop; the container is still up for a moment
    w.pass_time(35 * MINUTE)
    assert len(w.m.box.asked) == 1 and w.m.box.state["phase"] == "stopping"
    w.ticks(2)  # this PC is back: the machine sees it and waits again, but the stop is on its way
    assert w.m.box.state["phase"] == "waiting" and w.view(sid)["state"] != "failed"
    w.market.at_rest(500)
    w.ticks(2)
    assert w.view(sid)["state"] == "failed" and "The machine stopped itself" in w.view(sid)["error"]


def test_a_refused_start_does_not_take_an_off_that_came_in_meanwhile(w):
    first = w.rent()
    w.until(lambda: w.view(first)["run"])
    w.market.at_rest(500)

    def refused(*args, **kwargs):
        w.mgr.keep(first)  # clicked on the other send while vast.ai is asked
        raise mk.MarketError("no", "refused", True)
    w.market.start = refused
    with pytest.raises(mk.MarketError):
        w.create(job="t2", instance=500, after="leave", start=True)
    assert [(x["instance"], x["send"]) for x in w.mgr._read()["timer_offs"]] == [(500, first)]


def test_an_off_counts_from_the_send_that_asked_last(w):
    """A send made after an older pending off, but before the newest one, is not a later choice than that."""
    old = w.rent()
    w.m.installed = w.m.ssh_ok = False
    w.until(lambda: w.step(old) == "reach")
    w.mgr.cancel(old, "keep")
    w.clock.t += 5
    between = w.create(job="t2", instance=500, after="stop")["id"]
    w.clock.t += 5
    last = w.create(job="t3", instance=500, after="stop")["id"]
    w.mgr.keep(last)
    w.ticks(2)
    assert [x["send"] for x in w.mgr._read()["timer_offs"]] == [last]
    w.mgr.cancel(between, "keep")
    w.m.ssh_ok = w.m.installed = True
    w.ticks(4)
    assert (w.m.box.folder / "off").exists()


def test_a_rentals_file_that_cannot_be_read_does_not_refuse_a_send_to_a_machine_that_runs(w):
    first = w.rent()
    w.until(lambda: w.view(first)["run"])
    works = w.market.rentals

    def unreadable():
        raise mk.MarketError("rentals.json cannot be read", "state", True)
    w.market.rentals = unreadable
    other = w.create(job="t2", instance=500, after="stop")["id"]
    w.market.rentals = works
    assert w.mgr._raw(other)["timer"]["state"] == "unknown"
    w.ticks(4)
    assert w.mgr._raw(other)["timer"]["phase"] == "standby" and "nothing stops it" not in warnings(w, other)


def test_a_stop_that_failed_for_a_moment_is_no_lasting_warning(w):
    """The network was away when the machine wanted to stop; this PC comes back, and the watchdog can stop it."""
    sid = w.rent()
    w.m.installed = False
    w.until(lambda: w.step(sid) == "setup")
    w.m.box.answers = ["Stop failed: URLError"]
    w.pass_time(62 * MINUTE)
    assert len(w.m.box.asked) >= 1 and w.m.box.state["phase"] == "stopping"
    w.mgr.set_after(sid, "stop")
    w.m.box.contact()
    w.m.box.look()
    assert w.m.box.state["phase"] == "waiting" and w.m.box.state["last"] == "Stop failed: URLError"
    if w.view(sid)["state"] == "failed":
        w.mgr.retry(sid)
    w.m.installed = True
    w.until(lambda: w.view(sid)["run"])
    w.ticks(4)
    assert w.m.box.state["phase"] == "standby" and "cannot stop itself" not in warnings(w, sid)


def test_a_key_that_is_not_accepted_stays_a_warning_while_the_watchdog_guards(w):
    sid = w.rent()
    w.m.installed = False
    w.until(lambda: w.step(sid) == "setup")
    w.m.box.answers = ["Stop failed: 401"]
    w.pass_time(62 * MINUTE)
    w.m.box.contact()
    w.m.box.look()
    if w.view(sid)["state"] == "failed":
        w.mgr.retry(sid)
    w.m.installed = True
    w.until(lambda: w.view(sid)["run"])
    w.ticks(4)
    assert w.m.box.state["phase"] == "standby" and "cannot stop itself" in warnings(w, sid)


def test_a_watchdog_that_dies_while_no_snapshot_comes_is_not_believed_for_ever(w):
    sid = w.rent()
    w.until(lambda: w.view(sid)["run"])
    w.ticks(2)
    assert w.mgr._raw(sid)["timer"]["phase"] == "standby"
    w.m.installed = False  # the agent does not answer any more; plain ssh does
    w.m.box.kill(w.m.watch_pid)
    w.m.box.kill(w.m.run_pid)
    for _ in range(3 * 60 * 2):
        w.tick()
    assert w.m.box.asked == [] and w.m.box.state["phase"] == "waiting"  # this PC is here the whole time


def test_a_stop_the_machine_could_not_make_is_shown(w):
    sid = w.rent()
    w.m.installed = False
    w.m.box.answers = ["Stop failed: 401"]
    w.pass_time(2 * 60 * MINUTE)
    w.ticks(6)
    assert "cannot stop itself" in warnings(w, sid) and w.step(sid) == "setup"
    assert w.market.rows[500]["billing"] is True


@pytest.mark.parametrize("state, said", [("uncovered", "too long"), ("missing", "another start command"),
                                         ("unknown", "not certain")])
def test_a_rent_without_a_sure_timer_says_so_at_once(w, state, said):
    w.market.timer_state = state
    sid = w.rent()
    assert said in warnings(w, sid)
    w.m.installed = False
    w.until(lambda: w.step(sid) == "setup")
    w.ticks(3)
    if state == "unknown":  # the machine answered: it has one
        assert not w.view(sid)["warnings"]
    else:
        assert "nothing stops it" in warnings(w, sid)
    w.m.installed = True
    w.until(lambda: w.view(sid)["run"])
    assert "nothing stops it" not in warnings(w, sid)  # the watchdog guards now
    assert w.run_to_end(sid)["state"] == "done"


def test_a_timer_that_is_not_running_is_said_and_goes_on_being_looked_for(w):
    sid = w.rent()
    w.m.installed = False
    box, w.m.box = w.m.box, None  # ssh answers before the start command ran
    w.until(lambda: w.step(sid) == "setup")
    w.tick()
    assert "nothing stops it" in warnings(w, sid)
    w.m.box = box
    w.ticks(3)
    assert not w.view(sid)["warnings"] and w.m.box.asked == []


def test_a_rental_and_a_send_from_before_this_version_behave_as_they_did(w):
    w.run_to_end(w.rent())
    w.market.start(500)
    w.mgr.clear_stop(500)
    w.market.rented[0].pop("boot_timer")
    w.m.box = None
    sid = w.create(job="t2", instance=500, after="stop")["id"]
    path = next(p for p in w.tmp.glob("*.json") if "timer_offs" in p.read_text(encoding="utf-8"))
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["timer_offs"]
    for s in data["sends"]:
        s.pop("timer", None)
    path.write_text(json.dumps(data), encoding="utf-8")
    w.restart()
    w.m.lines.clear()
    w.until(lambda: w.view(sid)["run"])
    assert not w.view(sid)["warnings"] and w.run_to_end(sid)["state"] == "done"
    assert w.m.lines.count(boot.CONTACT_LINE) <= 1  # the first contact; nothing answered it


def test_a_view_has_the_same_keys_with_and_without_a_timer(w):
    plain = w.rent(after="leave")
    keys = set(w.view(plain))
    w.run_to_end(plain)
    sid = w.rent(job="t2")
    assert set(w.view(sid)) == keys


# ---------------------------------------------------------------- MT: a whole race


def race_send(w, change=lambda m: None, after="stop"):
    sid = w.rent(job="r1", after=after, config=ts.race_config(w), race=ts.race_input())
    change(w.m)
    w.until(lambda: "r1" in w.m.races)
    return sid, Race(w.m.box)  # what its runner keeps on the machine


def race_run(w, race, n):
    """The runner starts run n, as the machine's files and as the agent's look show it."""
    w.m.race_next("r1")
    w.m.box.kill(w.m.run_pid)
    return race.start(n)


def race_run_ends(w, race, n):
    w.m.race_end_run("r1")
    race.end(n)


@pytest.mark.parametrize("guard", ["no working watchdog", "cannot stop itself"])
def test_a_race_is_not_stopped_while_this_pc_is_away_whoever_guards(w, guard):
    """The watchdog never took over, so the boot timer alone decides for the whole race."""
    def no_guard(m):
        if guard == "cannot stop itself":
            m.can_stop = False
        else:
            m.watch_works = False
    sid, race = race_send(w, no_guard)
    assert w.m.box.state["phase"] == "waiting"
    race_run(w, race, 0)
    w.pass_time(9 * 60 * MINUTE)  # this PC is off
    race_run_ends(w, race, 0)
    w.pass_time(2 * 60 * MINUTE)  # between two runs
    race_run(w, race, 1)
    w.m.box.kill(race.runner)  # and the runner dies: the paid run goes on
    w.pass_time(9 * 60 * MINUTE)
    assert w.m.box.asked == [] and w.market.rows[500]["billing"] is True
    race_run_ends(w, race, 1)
    w.restart()
    done = w.run_to_end(sid, finish=False)
    assert done["state"] == "done" and w.market.of("stop") == [("stop", 500)] and w.m.box.asked == []


def test_a_race_whose_pc_never_comes_back_does_not_bill_on_for_ever(w):
    _, race = race_send(w, lambda m: setattr(m, "watch_works", False))
    for n in (0, 1):
        race_run(w, race, n)
        w.pass_time(5 * 60 * MINUTE)
        race_run_ends(w, race, n)
    assert w.m.box.asked == []
    w.m.box.kill(race.runner)
    w.pass_time(70 * MINUTE)
    assert len(w.m.box.asked) == 1 and w.market.rows[500]["billing"] is False


def test_the_watchdog_takes_a_race_over_without_a_gap(w):
    sid, race = race_send(w, after="destroy")
    w.ticks(2)
    assert w.m.box.state["phase"] == "standby" and "boot_timer" not in warnings(w, sid)
    race_run(w, race, 0)
    w.pass_time(5 * 60 * MINUTE)
    assert w.m.box.asked == []


# ---------------------------------------------------------------- MT: the install a send makes itself


def rented_before(w, minutes):
    """Instance 2: this app rented it with the timer, but vast.ai no longer shows this app's marks on it (its label
    changed by hand) and nothing is installed there, so a send installs it. A rental with its marks is set up by its
    template and never gets this install step."""
    w.market.rows[2] = ts.mrow(2, ours=True, is_rulz=False)
    w.market.rented.append({"id": 2, "label": "rulz-music-2", "created": w.clock.t, "send": "earlier",
                            "boot_timer": {"minutes": minutes, "state": "set", "why": ""}})
    w.new_machine(2, minutes)
    m = w.machines["2"]
    m.installed = m.provisioned = False
    return m


def test_a_long_install_on_a_machine_of_this_app_is_not_stopped_by_its_own_timer(w):
    m = rented_before(w, 30)
    sid = w.create(job="a", instance=2, install=True, after="stop")["id"]
    w.until(lambda: m.install_runs)
    for _ in range(84):
        w.tick(30)  # 42 minutes of installing (its deadline is 45), longer than the timer waits
    assert m.box.asked == [] and w.view(sid)["step"] == "setup" and w.market.rows[2]["billing"]
    m.installing, m.installed, m.provisioned = False, True, True
    assert w.run_to_end(sid)["state"] == "done" and m.box.asked == []


def test_a_pc_that_goes_off_during_that_install_costs_one_wait(w):
    m = rented_before(w, 30)
    sid = w.create(job="a", instance=2, install=True, after="stop")["id"]
    w.until(lambda: m.install_runs)
    w.ticks(20)
    w.pass_time(32 * MINUTE)
    assert len(m.box.asked) == 1 and w.market.rows[2]["billing"] is False
    w.tick()
    assert w.view(sid)["state"] == "interrupted"  # (a machine this send neither rented nor started)


def test_an_install_for_a_machine_that_is_left_running_does_not_switch_its_timer_on(w):
    m = rented_before(w, 30)
    w.create(job="a", instance=2, install=True, after="leave")
    w.until(lambda: m.install_runs)
    w.ticks(80)
    assert m.box.asked == [] and m.box.state["phase"] == "off"


# ---------------------------------------------------------------- MT: an instance RulZ AI Trainer rented


@pytest.fixture
def shared(w, tmp_path):
    """Instance 2 of RulZ AI Trainer, with that app's own timer running and nobody but this app looking at it."""
    there = Shared(tmp_path, w.clock)
    there.box.timer = there.timer
    there.box.on_stop = lambda: w.market.at_rest(2)
    w.machines["2"] = BootMachine(2, there.box)
    w.market.rows[2] = ts.rt_row(2)
    return there


def test_a_long_install_and_upload_on_the_other_apps_instance_is_not_stopped_by_its_timer(make, tmp_path):
    w = make(executor="deferred")
    there = Shared(tmp_path, w.clock)
    there.box.timer, there.box.on_stop = there.timer, lambda: w.market.at_rest(2)
    m = w.machines["2"] = BootMachine(2, there.box)
    w.market.rows[2] = ts.rt_row(2)
    m.installed = m.provisioned = False
    sid = w.create(job="a", instance=2, install=True, after="stop")["id"]
    assert w.view(sid)["after"] == "leave" and w.mgr._raw(sid)["timer"] is None
    w.until(lambda: m.install_runs)
    for _ in range(3):
        w.tick(14 * 60)  # 42 minutes of installing (its deadline is 45)
        w.pass_time(40)
    assert there.box.asked == [] and m.install_runs[-1].startswith(boot.RT_CONTACT)
    m.installing, m.installed, m.provisioned = False, True, True
    w.until(lambda: w.jobs_deferred)
    w.hours(4)  # of uploading
    assert there.box.asked == [] and w.view(sid)["step"] in ts.send_module.WORK_STEPS
    w.pass_time(62 * MINUTE)  # this PC goes off with nothing running there: that app's guard still works
    assert len(there.box.asked) == 1


@pytest.mark.parametrize("how", ["keep", "cancel", "cancel and stop", "to the end"])
def test_nothing_of_the_other_apps_timer_is_changed_but_its_contact(w, shared, how):
    (shared.box.rt_folder / "used").write_text("theirs")
    before = {p.name: p.read_bytes() for p in shared.box.rt_folder.iterdir() if p.name not in ("state.json", "contact")}
    sid = w.create(job="a", instance=2, install=True)["id"]  # (its install is there already)
    if how == "to the end":
        assert w.run_to_end(sid)["state"] == "done"
    else:
        w.until(lambda: w.mgr._raw(sid)["steps"]["reach"]["state"] == "done")
        assert not w.mgr._raw(sid)["queued"]
        w.mgr.keep(sid) if how == "keep" else w.mgr.cancel(sid, "keep" if how == "cancel" else "stop")
    w.ticks(4)
    after = {p.name: p.read_bytes() for p in shared.box.rt_folder.iterdir() if p.name not in ("state.json", "contact")}
    assert after == before and (shared.box.rt_folder / "contact").exists()
    assert not shared.box.folder.exists()  # nothing of this app's timer is made there
    assert stopped_by_us(w) == [] and w.mgr._read()["timer_offs"] == []
    assert not [x for x in w.machines["2"].lines if boot.MARK in x]


def test_a_timer_of_this_app_is_only_asked_for_with_a_rent_of_this_app(w, shared):
    """A start of an instance (ours from before, the other app's) changes no start command."""
    w.market.at_rest(2)
    sid = w.create(job="a", instance=2, start=True, install=True)["id"]  # (its install is there already)
    assert w.market.boot_minutes == [] and w.mgr._raw(sid)["timer"] is None
    w.boot(2)
    w.until(lambda: w.view(sid)["run"])
    assert shared.box.asked == []


def test_the_rent_page_rents_without_a_timer(market):
    """Market.rent without a send (the Rent GPUs tab): no timer is asked for, so nothing is in the body or the record."""
    shown(market)
    rental = rent_it(market)
    assert boot.MARK not in json.dumps(body_of(market)) and rental["boot_timer"] is None
    assert rental["label"].startswith(mi.LABEL_PREFIX)
