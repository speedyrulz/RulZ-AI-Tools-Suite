"""scripts/salad_move_trial.py over the pretend SaladCloud and the pretend machines: nothing here can reach the network or spend."""

import functools
import json
import sys
import threading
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
        self.said, self.trains, self.break_at, self.goes_on = [], True, None, True

    def box(self, name):
        """The trainer's log says from which state a run goes on (rulztrainer/trainer.py)."""
        box = super().box(name)
        if not hasattr(box, "plain"):
            box.plain = box.write

            def write(path, size=5):
                box.plain(path, size)
                state = str((box.configs.get(path.partition("/")[0]) or {}).get("resume_state") or "")
                if path.endswith("/train.log") and state and self.goes_on:
                    box.out[path] += f"\nINFO Resumed training state from {state} at step {int(state[-6:])}\n".encode()

            box.write = write
        return box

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

    def drive(self, *parts, pressed=lambda: 0):
        mt.drive(parts, lambda: self.cloud.t, self.sleep, self.said.append, pressed)
        assert not self.cloud.groups  # (nothing is left there, whatever happened)
        return parts[0]

    def drive_open(self, part, pressed):
        mt.drive((part,), lambda: self.cloud.t, lambda s: self.sleep(s), self.said.append, pressed)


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
    assert got["cost"] == pytest.approx(w.cloud.bill, abs=0.01) and got["cost_as_seen"] == pytest.approx(w.cloud.bill, abs=0.01)
    assert w.cloud.bill < 0.35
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


def test_a_run_that_began_again_from_the_start_is_no_proof(w, monkeypatch):
    part, lost = w.moves(), []
    real = w.sleep

    def sleep(seconds):
        real(seconds)
        if not lost and any(box.jobs and box.running for box in w.boxes.values()):
            lost.append(w.lose())
            monkeypatch.setattr(part, "take_away", lambda *args: None)

    w.sleep = sleep
    w.drive(part)
    got = part.results
    assert got["state"] == "done" and got["machines"] == 2 and got["went_on_from"] is None and not got["passed"]


def test_a_run_that_did_not_use_its_state_is_no_proof(w):
    """Whatever the app asked for: the trainer's own log has to say it."""
    w.goes_on = False
    part = w.drive(w.moves())
    assert part.results["went_on_from"] and part.results["last_step"] == 100 and not part.results["passed"]


def test_the_trainer_still_writes_the_line_that_proves_it():
    assert 'log.info("Resumed training state from %s at step %d"' in (REPO / "rulztrainer/trainer.py").read_text(encoding="utf-8")


def test_a_run_that_makes_no_step_ends_at_its_spending_limit(w):
    w.trains = False
    part = w.drive(w.moves())
    assert "spending limit" in part.ended and w.cloud.bill <= float(PRICE) * mt.RUN_HOURS + 0.02


def test_a_search_without_an_end_is_not_waited_for(w):
    part, lost = w.moves(), []
    real, begun = w.sleep, w.cloud.t

    def sleep(seconds):
        real(seconds)
        if not lost and w.state_here(50):
            lost.append(w.lose(1e8))

    w.sleep = sleep
    w.drive(part)
    assert "time limit" in part.ended and w.cloud.t - begun < mt.RUN_LIMIT + 600


# ---------------------------------------------------------------- SaladCloud's own stop


def test_saladclouds_own_stop_is_tested_without_this_pc(w):
    part = w.alone()
    w.drive(part)
    got = part.results
    assert part.ended == "complete" and got["passed"], (part.ended, got)
    assert got["planned_end"]["works"] and got["planned_end"]["late_s"] < 60 and got["planned_end"]["ran_s"] > 60
    assert got["full_hour"]["works"] and got["full_hour"]["late_s"] < 60 and got["zero"]["works"] and got["removed"]
    assert w.cloud.bill <= 0.2 and got["cost_as_seen"] == pytest.approx(w.cloud.bill, abs=0.01)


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


def starts_at(w):
    """The times at which a machine was started."""
    times, real = [], w.cloud.machine
    w.cloud.machine = lambda g, *more: times.append(w.cloud.t) or real(g, *more)
    return times


@pytest.mark.parametrize("minute", [0, 10, 20, 30, 40, 50])
def test_a_later_start_is_always_soon_ended_by_saladcloud(w, minute):
    """Whenever it begins: with this PC off, the third start must not run until the next full hour, a whole one later. And the
    second planned end, 10 minutes after the first, must be over."""
    w.cloud.t += minute * 60
    part, times = w.alone(), starts_at(w)
    w.drive(part)
    first, *later = times
    assert part.results["passed"] and len(later) == 2
    assert all(at - first > 1800 and mt.sm.next_hour(at) - at <= 900 for at in later)


def test_a_script_that_was_held_up_starts_no_machine_after_the_full_hour(w):
    """Looks for something else took 20 minutes: the next full hour is taken."""
    part, times, real, held = w.alone(), starts_at(w), w.sleep, []

    def sleep(seconds):
        real(seconds)
        if not held and part.results.get("planned_end", {}).get("works") and mt.sm.next_hour(w.cloud.t) - w.cloud.t < 1000:
            held.append(real(1200))

    w.sleep = sleep
    w.drive(part)
    assert held and part.results["passed"] and all(mt.sm.next_hour(at) - at <= 900 for at in times[1:])


def test_a_script_that_was_held_up_between_the_later_starts_leaves_the_last_one_out(w):
    part, times, real, held = w.alone(), starts_at(w), w.sleep, []

    def sleep(seconds):
        real(seconds)
        if not held and part.results.get("zero"):
            held.append(real(1200))

    w.sleep = sleep
    w.drive(part)
    assert len(times) == 2 and "no machine ran" in part.results["full_hour"]["why"] and not part.results["passed"]


def test_a_higher_price_starts_no_machine_again(w):
    part, times, real = w.alone(), starts_at(w), w.sleep

    def sleep(seconds):
        real(seconds)
        if part.results.get("planned_end"):
            w.cloud.prices[tm.G3090] = "0.30"

    w.sleep = sleep
    w.drive(part)
    assert len(times) == 1 and "$0.300 per hour" in part.ended and not part.results["passed"]


def shifted(w, seconds):
    """SaladCloud carries its plan out that much later (or earlier) than it says."""
    real = w.cloud.pass_time

    def pass_time(step):
        w.cloud.ahead -= seconds
        real(step)
        w.cloud.ahead += seconds

    w.cloud.pass_time = pass_time


@pytest.mark.parametrize(
    "seconds, held, why",
    [(-300, 0, "before that time"), (600, 0, "only a later one"), (600, 700, "did not look")],
)
def test_an_end_at_another_time_is_no_proof(w, seconds, held, why):
    part, real = w.alone(), w.sleep
    shifted(w, seconds)

    def sleep(s):
        nonlocal held
        real(s)
        end = part.market.rentals()[-1]["end"] if part.rid else None
        if held and end and w.cloud.t > end + 60:
            s, held = held, 0
            real(s)

    w.sleep = sleep
    w.drive(part)
    assert why in part.results["planned_end"]["why"] and not part.results["passed"]


@pytest.mark.parametrize("minute", range(26, 38))
def test_the_next_planned_end_is_not_taken_for_the_first(w, minute):
    """The first one does nothing, and without a wait before the start the one at the full hour would come right after it."""
    w.cloud.t += minute * 60
    part, real = w.alone(), w.cloud.pass_time

    def pass_time(step):
        end = part.market.rentals()[-1]["end"] if part.rid else None
        w.cloud.ignore_schedule = bool(end) and abs(w.cloud.t - end) < 30
        real(step)

    w.cloud.pass_time = pass_time
    w.drive(part)
    assert not part.results["planned_end"]["works"] and "later" in part.results["planned_end"]["why"]


def test_a_machine_that_went_away_before_the_planned_end_is_no_proof(w):
    part, real, lost = w.alone(), w.sleep, []

    def sleep(seconds):
        real(seconds)
        if not lost and part.billed > 120:
            lost.append(w.lose(1e8, next(iter(w.cloud.groups))))

    w.sleep = sleep
    w.drive(part)
    assert "last seen running" in part.results["planned_end"]["why"] and not part.results["passed"]


@pytest.mark.parametrize("what", ["early", "ignore_schedule"])
def test_a_planned_end_that_does_not_work_is_said_and_costs_little(w, what):
    setattr(w.cloud, what, what == "ignore_schedule")
    part = w.alone()
    w.drive(part)
    assert not part.results["passed"] and not part.results["planned_end"]["works"]
    assert "full_hour" not in part.results and w.cloud.bill < 0.15
    assert part.results["cost_as_seen"] == pytest.approx(w.cloud.bill, abs=0.01)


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
    assert part.results["full_hour"]["works"] and "still ran" in part.results["zero"]["why"] and not part.results["passed"]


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
    says, at = [], w.cloud.t + 1500

    def note(text):
        says.append(text)
        if len(says) > 12:
            raise OSError("the pipe is closed")

    run, alone = w.moves(note), w.alone(note)
    mt.drive((run, alone), lambda: w.cloud.t, w.sleep, note, lambda: int(w.cloud.t > at))
    assert not w.cloud.groups and w.cloud.bill < 0.3 and run.results["removed"] and alone.results["removed"]


@pytest.mark.parametrize("how", ["damaged", "deleted"])
def test_a_machine_whose_record_is_lost_is_stopped_all_the_same(w, how):
    """SaladCloud's own stop does nothing here."""
    part, w.cloud.ignore_schedule, real, begun = w.alone(), True, w.sleep, w.cloud.t

    def sleep(seconds):
        real(seconds)
        if w.cloud.bill:
            part.market.path.write_text("{", encoding="utf-8") if how == "damaged" else part.market.path.unlink(missing_ok=True)
            w.sleep = real
            raise KeyboardInterrupt

    w.sleep = sleep
    w.drive_open(part, lambda: 4 * (w.cloud.t > begun + 7200))  # (the window is given up after two hours)
    assert not any(g["rows"] for g in w.cloud.groups.values()) and w.cloud.bill < 0.01
    if how == "deleted":
        assert part.results["removed"] and not w.cloud.groups
    else:  # (nobody can say that all is well)
        assert "removed" not in part.results and any("*** A MACHINE MAY STILL BE RUNNING" in line for line in w.said)


def test_a_stop_that_never_left_this_pc_is_asked_for_again(w):
    """The market is held up by something else, and its first try fails."""
    part, w.cloud.ignore_schedule = w.alone(), True
    tries, destroy, tick = [], part.market.destroy, part.market.tick

    def once(rid, *more):
        tries.append(rid)
        if len(tries) == 1:
            raise OSError("held")
        return destroy(rid, *more)

    part.market.destroy = once
    part.market.tick = lambda: tick() if not part.finishing or len(tries) > 1 else []
    begun = w.cloud.t
    w.drive_open(part, lambda: 4 * (w.cloud.t > begun + 3 * 3600))
    assert len(tries) == 2 and not w.cloud.groups and part.results["removed"]


def test_one_answer_that_a_group_does_not_exist_proves_nothing(w):
    """Its record is lost, and SaladCloud says once that there is no such group."""
    part, real, wrong = w.alone(), w.cloud.answer, []

    def answer(method, path, body):
        name = path.rpartition("/")[2]
        if part.finishing and len(wrong) < 2 and name in w.cloud.groups:
            wrong.append(path)
            raise tm.http(404)
        return real(method, path, body)

    def sleep(seconds, real=w.sleep):
        real(seconds)
        if w.cloud.bill and not part.finishing:
            part.market.path.unlink()
            raise KeyboardInterrupt

    w.cloud.answer, w.sleep = answer, sleep
    w.drive(part)
    assert wrong and part.results["removed"]


def test_a_group_that_is_gone_with_its_record_ends_it(w):
    part = w.alone()

    def sleep(seconds, real=w.sleep):
        real(seconds)
        if w.cloud.bill and not part.finishing:
            part.market.path.unlink()
            w.cloud.groups.clear()
            raise KeyboardInterrupt

    w.sleep, begun = sleep, w.cloud.t
    w.drive_open(part, lambda: 4 * (w.cloud.t > begun + 3 * 3600))
    assert part.results["removed"]


def test_an_answer_that_nobody_can_read_does_not_put_the_alarm_off(w, monkeypatch):
    part, w.cloud.stops_work, w.cloud.scales, w.cloud.ignore_schedule = w.alone(), False, False, True
    real, begun = w.cloud.shown, w.cloud.t
    w.cloud.shown = lambda g: real(g) | {"scaling-actions": 5, "current_state": [1]} if part.finishing else real(g)
    w.drive_open(part, lambda: 4 * (w.cloud.t > begun + 2 * 3600))
    assert any("*** A MACHINE MAY STILL BE RUNNING" in line for line in w.said) and "removed" not in part.results


def test_a_group_is_not_said_to_cost_nothing_while_nobody_can_see_it(w):
    """It was stopped, but not removed, and then SaladCloud cannot be reached."""
    part, real, begun = w.alone(), w.cloud.answer, w.cloud.t

    def answer(method, path, body):
        if method == "DELETE":
            w.cloud.off = True
            raise tm.http(400)
        return real(method, path, body)

    w.cloud.answer = answer
    w.drive_open(part, lambda: 4 * (w.cloud.t > begun + 4 * 3600))
    assert w.cloud.off and "removed" not in part.results


@pytest.mark.parametrize("minutes", [5, 14, 25])
def test_ctrl_c_waits_for_the_step_that_goes_on(w, minutes):
    """The way it is on the PC: a press is counted, and nothing is cut off."""
    at, run, alone = w.cloud.t + minutes * 60, w.moves(), w.alone()
    w.drive(run, alone, pressed=lambda: int(w.cloud.t > at) + int(w.cloud.t > at + 5))
    assert "Ctrl+C" in run.ended and "Ctrl+C" in alone.ended and w.cloud.t < at + 300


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
    assert w.cloud.t > works_from and any("*** A MACHINE MAY STILL BE RUNNING AND BILLING" in line for line in w.said)
    assert part.results["removed"]
    assert part.results["cost_as_seen"] == pytest.approx(w.cloud.bill, abs=0.01)


def test_a_group_that_cannot_be_removed_ends_the_test_all_the_same(w):
    part, real = w.alone(), w.cloud.answer

    def answer(method, path, body):
        if method == "DELETE":
            raise tm.http(400)
        return real(method, path, body)

    w.cloud.answer = answer
    w.drive_open(part, lambda: 0)
    assert part.results["removed"] is False and any("It costs nothing: delete it" in line for line in w.said)
    assert part.results["passed"] and not any(g["rows"] for g in w.cloud.groups.values())


def test_a_window_that_was_closed_can_be_cleared_up(w):
    """`stop` finds the groups of the last trial in its folder, without the program that made them."""
    alone = w.alone()
    steps = alone.steps()
    while not any(g["rows"] for g in w.cloud.groups.values()):
        w.sleep(next(steps))
    left = mt.Part(tm.market(w.cloud, w.tmp / "alone"), w.said.append)
    w.drive(left)


def test_the_loops_say_what_goes_wrong_until_it_works_again():
    bad, done = [OSError("no disk")], threading.Event()

    def step():
        if bad:
            raise bad[0]
        done.set()

    loops = mt.Loops(one=(step, 0.01), other=(lambda: None, 0.01))
    with pytest.raises(OSError, match="no disk"):
        for _ in range(500):
            loops()
            time.sleep(0.01)
    bad.clear()
    assert done.wait(5)
    time.sleep(0.1)
    loops()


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
    parts = {"run": w.moves, "alone": w.alone}
    monkeypatch.setattr(
        mt, "parts_of", lambda folder, api, gpu, price, note: {k: functools.partial(make, note) for k, make in parts.items()}
    )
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
    assert got["alone"]["passed"] and "run" not in got and got["stopped"] and "at most $0.30" in capsys.readouterr().out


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


@pytest.mark.parametrize("lost", ["records", "names"])
def test_a_window_that_was_closed_is_cleared_up_by_stop(w, cli, monkeypatch, tmp_path, capsys, lost):
    """The groups are on record twice: in the folder of the test, and in the state file. (Here the parts keep their records
    somewhere else, so the folder is empty.)"""

    class Closed(BaseException):
        pass

    def sleep(seconds, real=w.sleep):
        real(seconds)
        if w.cloud.bill:
            raise Closed

    monkeypatch.setattr(mt, "sleep", sleep)
    with pytest.raises(Closed):
        cli("run", "--gpu", "RTX 3090 (24 GB)", "--spend", typed=["yes"])
    assert len(w.cloud.groups) == 2 and cli("run", "--gpu", "RTX 3090 (24 GB)", "--spend") == 1
    if lost == "names":
        name = mt.last_one()["name"]
        mt.save_state(name, False)
        for part, records in (("run", w.market.path), ("alone", w.tmp / "alone" / "rentals.json")):
            (tmp_path / "home" / name / part).mkdir(parents=True)
            (tmp_path / "home" / name / part / "rentals.json").write_bytes(records.read_bytes())
    monkeypatch.setattr(mt, "sleep", w.cloud.sleep)
    monkeypatch.setattr(mt.sm, "SaladMarket", functools.partial(mt.sm.SaladMarket, now=lambda: w.cloud.t, sleep=w.cloud.sleep))
    assert cli("stop") == 0 and not w.cloud.groups
    assert "Nothing of the last test runs" in capsys.readouterr().out and mt.last_one()["stopped"]


def test_stop_without_any_record_does_not_say_that_nothing_runs(w, cli, capsys):
    mt.save_state("rulz-move-0a1b2c3d", False)
    assert cli("stop") == 0
    out = capsys.readouterr().out
    assert "Look in the SaladCloud Portal" in out and "Nothing of the last test runs" not in out


def test_a_second_window_begins_nothing(w, cli, capsys):
    """Both stood at the question: only the first one goes on."""

    def answer(text):
        mt.save_state("rulz-move-0a1b2c3d", False)
        return "yes"

    assert mt.main(["run", "--gpu", "RTX 3090 (24 GB)", "--spend"], ask=answer) == 1
    assert "0a1b2c3d" in capsys.readouterr().out and not w.cloud.used


def test_a_report_that_cannot_be_saved_is_printed(w, cli, monkeypatch, capsys):
    real = mt._save_json

    def save(path, data):
        if path.name.startswith("rulz-move"):
            raise PermissionError("held by another program")
        real(path, data)

    monkeypatch.setattr(mt, "_save_json", save)
    assert cli("run", "--gpu", "RTX 3090 (24 GB)", "--only", "alone", "--spend", typed=["yes"]) == 0
    out = capsys.readouterr().out
    assert '"planned_end": {"works": true' in out and "Everything is stopped." in out and mt.last_one()["stopped"]


def test_nothing_new_begins_while_the_last_one_may_run(w, cli, capsys, tmp_path):
    mt.save_state("rulz-move-0a1b2c3d", False)
    assert cli("run", "--gpu", "RTX 3090 (24 GB)", "--spend") == 1
    assert "stop" in capsys.readouterr().out and not w.cloud.used
