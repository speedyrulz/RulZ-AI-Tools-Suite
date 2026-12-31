"""scripts/salad_move_trial.py over the pretend SaladCloud and the pretend machines: nothing here can reach the network or spend."""

import functools
import json
import sys
import time
from decimal import Decimal
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import salad_move_trial as mt  # noqa: E402
import salad_trial as st  # noqa: E402
import test_rulz_salad_market as tm  # noqa: E402
from test_rulz_salad_moves import MoveWorld  # noqa: E402
from test_rulz_salad_send import quick  # noqa: E402, F401

PRICE = Decimal("0.20")


class World(MoveWorld):
    """Each machine trains a step every 15 seconds and saves every 10 steps, up to 100. `said`: what the script printed."""

    def __init__(self, tmp_path, monkeypatch):
        super().__init__(tmp_path, monkeypatch)
        self.said, self.trains, self.break_at = [], True, None

    def sleep(self, seconds):
        self.cloud.sleep(seconds)
        if self.break_at and self.cloud.t >= self.break_at:
            self.break_at = None
            raise KeyboardInterrupt
        for box in list(self.boxes.values()):
            if self.trains and box.running in box.jobs and not box.down:
                box.since = getattr(box, "since", self.cloud.t)
                while self.cloud.t - box.since >= 15 and box.running:
                    box.since += 15
                    step = box.jobs[box.running]["step"] + 1
                    box.train(step, save=step % 10 == 0)
                    if step >= 100:
                        box.finish()

    def moves(self, note=None, beat=None):
        order = mt.order_of(tm.G3090, PRICE)
        return mt.Moves(self.mgr, order, self.root, note or self.said.append, beat=beat or self.beat, steps=100)

    def alone(self, note=None):
        return mt.Alone(tm.market(self.cloud, self.tmp / "alone"), mt.short_order(tm.G3090, PRICE), note or self.said.append)

    def drive(self, *parts):
        mt.drive(parts, lambda: self.cloud.t, self.sleep, self.said.append)
        assert not self.cloud.groups  # (nothing is left there, whatever happened)
        return parts[0]


@pytest.fixture
def w(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


# ---------------------------------------------------------------- a run that loses its machine


def test_a_run_whose_machine_is_taken_goes_on_and_ends(w):
    part = w.drive(w.moves())
    got = part.results
    assert part.ended == "complete" and got["passed"], (part.ended, got)
    assert got["taken"]["at_step"] > got["taken"]["state_step"] > 0
    assert got["machines"] == 2 and got["went_on_from"] == got["taken"]["state_step"]
    assert got["last_step"] == 100 and f"{mt.JOB}.safetensors" in got["files"] and got["removed"]
    assert got["cost"] == pytest.approx(w.cloud.bill, abs=0.01) and w.cloud.bill < 0.35
    assert sum(c.endswith("reallocate") for c in w.cloud.calls) == 1


def test_a_refused_reallocation_ends_the_test(w):
    w.cloud.trouble = [("POST", "/reallocate", 400)] * 3
    part = w.drive(w.moves())
    assert "HTTP 400" in part.ended and not part.results["passed"]
    assert sum(c.endswith("reallocate") for c in w.cloud.calls) == mt.TRIES


def test_a_reallocation_without_an_answer_is_looked_at_first(w):
    w.cloud.trouble = [("POST", "/reallocate", "after")]
    part = w.drive(w.moves())
    assert part.results["passed"] and sum(c.endswith("reallocate") for c in w.cloud.calls) == 1


def test_a_machine_that_stays_ends_the_test(w, monkeypatch):
    monkeypatch.setattr(w.cloud, "machine", lambda g, real=w.cloud.machine: None if g["rows"] else real(g))
    part = w.drive(w.moves())
    assert "stayed" in part.ended and not part.results["passed"]


def test_a_run_without_a_state_here_proves_nothing(w, monkeypatch):
    monkeypatch.setattr(w.mgr, "_newest_state", lambda s: None)
    part = w.drive(w.moves())
    assert not part.results["passed"] and "taken" not in part.results and "before" in part.ended


def test_a_machine_that_saladcloud_takes_by_itself_counts_too(w):
    part, lost = w.moves(), []
    real = w.sleep

    def sleep(seconds):
        real(seconds)
        if not lost and w.state_here(50):
            lost.append(w.lose())

    w.sleep = sleep
    w.drive(part)
    assert part.results["passed"] and "taken" not in part.results and part.results["machines"] == 2
    assert not any(c.endswith("reallocate") for c in w.cloud.calls)


def test_a_loop_of_the_app_that_fails_now_and_then_ends_nothing(w):
    turns = []

    def beat():
        turns.append(1)
        if len(turns) % 7 == 0:
            raise OSError("a file is held by another program")
        w.beat()

    assert w.drive(w.moves(beat=beat)).results["passed"]


def test_a_loop_of_the_app_that_always_fails_ends_the_test(w):
    def beat():
        raise OSError("the disk is full")

    part = w.drive(w.moves(beat=beat))
    assert "the disk is full" in part.ended and w.cloud.bill < 0.1


def test_the_run_has_a_time_limit(w):
    w.trains = False
    part = w.drive(w.moves())
    assert "time limit" in part.ended or "spending limit" in part.ended
    assert w.cloud.bill <= float(PRICE) * mt.RUN_HOURS + 0.02


# ---------------------------------------------------------------- SaladCloud's own stop


def test_saladclouds_own_stop_is_tested_without_this_pc(w):
    part = w.alone()
    w.drive(part)
    got = part.results
    assert part.ended == "complete" and got["passed"], (part.ended, got)
    assert got["planned_end"]["works"] and got["planned_end"]["late_s"] < 60 and got["planned_end"]["ran_s"] > 60
    assert got["full_hour"]["works"] and got["zero"]["works"] and got["removed"]
    assert w.cloud.bill <= 0.2 and got["cost"] == pytest.approx(w.cloud.bill, abs=0.01)


def test_nothing_is_sent_between_the_start_and_the_planned_end(w):
    part, seen = w.alone(), {}
    real = w.cloud.pass_time

    def watched(step):
        real(step)
        for g in w.cloud.groups.values():
            if g["status"] == "running" and "from" not in seen:
                seen["from"] = len(w.cloud.calls)
            if "from" in seen and g["replicas"] == 0 and "to" not in seen:
                seen["to"] = len(w.cloud.calls)

    w.cloud.pass_time = watched
    w.drive(part)
    between = w.cloud.calls[seen["from"] : seen["to"]]
    assert len(between) > 20 and all(c.startswith("GET ") for c in between[1:]), between


@pytest.mark.parametrize("what", ["early", "ignore_schedule"])
def test_a_planned_end_that_does_not_work_is_said_and_costs_little(w, what):
    setattr(w.cloud, what, what == "ignore_schedule")
    part = w.alone()
    w.drive(part)
    assert not part.results["passed"] and not part.results["planned_end"]["works"]
    assert "full_hour" not in part.results and w.cloud.bill < 0.15


def test_a_slow_node_proves_nothing_and_says_so(w):
    w.cloud.download = 3600
    part = w.alone()
    w.drive(part)
    assert not part.results["passed"] and "no machine ran" in part.results["planned_end"]["why"]


def test_a_group_that_does_not_go_to_zero_is_stopped_the_other_way(w):
    part, real = w.alone(), w.cloud.answer

    def answer(method, path, body):
        if method == "PATCH" and (body or {}).get("replicas") == 0:
            return {}
        return real(method, path, body)

    w.cloud.answer = answer
    w.drive(part)
    assert part.results["full_hour"]["works"] and not part.results["zero"]["works"] and not part.results["passed"]


@pytest.mark.parametrize("lost", ["before", "after", 500])
def test_a_change_without_an_answer_is_sent_again(w, lost):
    part, real = w.alone(), w.cloud.answer
    hit = []

    def answer(method, path, body):
        if method == "PATCH" and set(body) == {"replicas"} and len(hit) < 2 and path not in hit:
            hit.append(path)
            if lost == "after":
                real(method, path, body)
            raise tm.http(500) if lost == 500 else TimeoutError
        return real(method, path, body)

    w.cloud.answer = answer
    w.drive(part)
    assert hit and part.results["passed"], part.ended


# ---------------------------------------------------------------- both, and the end


def test_both_at_once_and_one_that_fails_leaves_the_other_alone(w, monkeypatch):
    run, alone = w.moves(), w.alone()
    monkeypatch.setattr(alone, "full_hour", lambda: 1 / 0)
    w.drive(run, alone)
    assert run.results["passed"] and not alone.results["passed"] and "ZeroDivisionError" in alone.ended


@pytest.mark.parametrize("minutes", [1, 5, 9, 14, 25, 32])
def test_ctrl_c_stops_and_removes_both(w, minutes):
    w.break_at = w.cloud.t + minutes * 60
    run, alone = w.moves(), w.alone()
    w.drive(run, alone)
    assert "Ctrl+C" in run.ended and "Ctrl+C" in alone.ended
    assert w.cloud.bill < 0.3


@pytest.mark.parametrize("share", range(8))
def test_ctrl_c_in_the_middle_of_any_request_leaves_nothing(w, share):
    """Also a second one, during the clearing up: whatever it cut off is done again."""
    parts, real, at = [w.moves(), w.alone()], w.cloud.answer, [40 + 90 * share, 43 + 90 * share]
    calls = []

    def answer(method, path, body):
        calls.append(path)
        if len(calls) in at:
            raise KeyboardInterrupt
        return real(method, path, body)

    w.cloud.answer = answer
    w.drive(*parts)
    assert len(calls) > at[1] and all(part.results["removed"] for part in parts)


def test_a_window_that_cannot_be_written_to_leaves_nothing(w):
    """The program that reads the output is gone: every line fails."""
    says = []

    def note(text):
        says.append(text)
        if len(says) > 12:
            raise OSError("the pipe is closed")

    run, alone = w.moves(note), w.alone(note)
    mt.drive((run, alone), lambda: w.cloud.t, w.sleep, note)
    assert not w.cloud.groups and w.cloud.bill < 0.3 and run.results["removed"] and alone.results["removed"]


def test_records_that_cannot_be_read_do_not_keep_a_machine(w):
    part = w.alone()
    path = part.market.path

    def sleep(seconds, real=w.sleep):
        real(seconds)
        if w.cloud.t > start + 1200:
            path.write_text("{", encoding="utf-8")
        if w.cloud.t > start + 7200:
            raise KeyboardInterrupt

    start, w.sleep = w.cloud.t, sleep
    mt.drive((part,), lambda: w.cloud.t, w.sleep, w.said.append)
    assert not any(g["rows"] for g in w.cloud.groups.values()) and w.cloud.bill < 0.1
    assert "removed" not in part.results and any("MAY STILL BE RUNNING" in line for line in w.said)


def test_a_stop_that_does_not_work_is_never_left_alone_quietly(w):
    part = w.alone()
    w.cloud.early, w.cloud.scales = False, False
    works_from = w.cloud.t + 4 * 3600
    real = w.cloud.pass_time

    def pass_time(step):
        real(step)
        w.cloud.stops_work = w.cloud.t > works_from

    w.cloud.pass_time = pass_time
    w.drive(part)
    assert w.cloud.t > works_from and any("MAY STILL BE RUNNING AND BILLING" in line for line in w.said)


def test_a_window_that_was_closed_can_be_cleared_up(w):
    """`stop` finds the groups of the last trial in its folder, without the program that made them."""
    alone = w.alone()
    steps = alone.steps()
    while not any(g["rows"] for g in w.cloud.groups.values()):
        w.sleep(next(steps))
    left = mt.Part(tm.market(w.cloud, w.tmp / "alone"), w.said.append)
    w.drive(left)


# ---------------------------------------------------------------- the command


@pytest.fixture
def cli(w, monkeypatch, tmp_path):
    """main() with the pretend SaladCloud. `answers`: what is typed."""
    answers = []
    monkeypatch.setattr(st, "HOME", tmp_path / "home")
    for name, value in (("SALAD_API_KEY", tm.KEY), ("SALAD_ORGANIZATION", "org"), ("SALAD_PROJECT", "proj")):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(st.Api, "check_project", lambda self: None)
    monkeypatch.setattr(mt.sm, "public_key", lambda path=None: tm.PUB)
    api = mt.sm.Api(tm.KEY, "org", "proj", opener=w.cloud.open, sleep=w.cloud.sleep, wall=lambda: w.cloud.t)
    monkeypatch.setattr(mt, "api_of", lambda: api)
    monkeypatch.setattr(mt, "parts_of", lambda folder, api, gpu, price, note: {"run": lambda: w.moves(note), "alone": lambda: w.alone(note)})
    monkeypatch.setattr(mt, "clock", lambda: w.cloud.t)
    monkeypatch.setattr(mt, "sleep", w.sleep)

    def run(*argv, typed=()):
        answers[:] = typed
        return mt.main(list(argv), ask=lambda text: answers.pop(0))

    return run


def report(tmp_path):
    (path,) = (tmp_path / "home").glob("rulz-move-*.json")
    return path.read_text(encoding="utf-8")


def test_without_spend_it_only_says_what_it_costs(w, cli, capsys):
    assert cli("run", "--gpu", "RTX 3090 (24 GB)") == 0
    out = capsys.readouterr().out
    assert "$0.20 per hour" in out and "at most $" in out and "Nothing was created" in out
    assert not w.cloud.groups and all(c.startswith("GET ") for c in w.cloud.calls)


def test_it_needs_a_typed_yes(w, cli):
    assert cli("run", "--gpu", "RTX 3090 (24 GB)", "--spend", typed=["y"]) == 0
    assert not w.cloud.used


def test_a_higher_price_than_allowed_creates_nothing(w, cli, capsys):
    w.cloud.prices[tm.G3090] = "0.40"
    assert cli("run", "--gpu", "RTX 3090 (24 GB)", "--spend") == 1
    assert "over" in capsys.readouterr().out and not w.cloud.used


def test_two_free_machines_are_needed(w, cli, capsys):
    w.cloud.quota = (3, 2)
    assert cli("run", "--gpu", "RTX 3090 (24 GB)", "--spend") == 1
    assert "2 machines" in capsys.readouterr().out and not w.cloud.used


def test_one_test_alone_costs_less_and_needs_one_machine(w, cli, tmp_path, capsys):
    w.cloud.quota = (3, 2)
    assert cli("run", "--gpu", "RTX 3090 (24 GB)", "--only", "alone", "--spend", typed=["yes"]) == 0
    got = json.loads(report(tmp_path))
    assert got["alone"]["passed"] and "run" not in got and got["stopped"] and "at most $0.20" in capsys.readouterr().out


def test_the_whole_test_and_its_report(w, cli, tmp_path, capsys):
    assert cli("run", "--gpu", "RTX 3090 (24 GB)", "--spend", typed=["yes"]) == 0
    text = report(tmp_path)
    got = json.loads(text)
    assert got["run"]["passed"] and got["alone"]["passed"] and got["stopped"] and got["log"]
    assert tm.KEY not in text and tm.PUB.split()[1] not in text and tm.KEY not in capsys.readouterr().out
    assert w.cloud.bill < 0.5


def test_the_real_parts_order_what_they_should_and_clear_up(w, monkeypatch, tmp_path):
    """What cli() replaces: the app's own objects, each with a folder of its own. Nothing is started here."""
    w.cloud.t = time.time()
    api = mt.sm.Api(tm.KEY, "org", "proj", opener=w.cloud.open, sleep=w.cloud.sleep, wall=lambda: w.cloud.t)
    monkeypatch.setattr(mt.sm, "SaladMarket", functools.partial(mt.sm.SaladMarket, public_key=lambda: tm.PUB))
    for name, make in mt.parts_of(tmp_path / "trial", api, tm.G3090, PRICE, w.said.append).items():
        part = make()
        going = part.run()
        next(going)
        (group,) = w.cloud.groups.values()
        image, resources = group["container"]["image"], group["container"]["resources"]
        assert image == (mt.sm.IMAGE if name == "run" else mt.SMALL_IMAGE) and resources["gpu_classes"] == [tm.G3090]
        (rec,) = part.market.rentals()
        assert rec["limit"] <= float(PRICE) * float(mt.WORST_HOURS[name]) / (2 if name == "run" else 1)
        assert part.market.path.parent == tmp_path / "trial" / name
        going.close()
        for _ in part.finish():
            w.cloud.sleep(5)
        assert not w.cloud.groups and part.results["removed"] and not w.cloud.bill


def test_nothing_new_begins_while_the_last_one_may_run(w, cli, capsys, tmp_path):
    mt.save_state("rulz-move-0a1b2c3d", False)
    assert cli("run", "--gpu", "RTX 3090 (24 GB)", "--spend") == 1
    assert "stop" in capsys.readouterr().out and not w.cloud.used
