"""What is left when something is cut short or turns out wrong at the end of a workflow's machine
(scripts/vast/rulz_send.py, docs/vast-send-contract.md section 15): the real Market and the real manager over a fake
vast.ai, as in test_vast_ending.py. Nothing here rents or opens a connection."""
import os
import sys
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_market as mk  # noqa: E402
import rulz_send as rs  # noqa: E402
import test_vast_ending as te  # noqa: E402
import test_vast_flow as tf  # noqa: E402
import test_vast_send as ts  # noqa: E402

KEY, Killed = tf.KEY, te.Killed
asked, by_hand, dear, held, proven, settled = te.asked, te.by_hand, te.dear, te.held, te.proven, te.settled
nothing_real, real = tf.nothing_real, tf.real  # (fixtures)
MINUTE, HOUR = 60, 3600


def hours_left(real, seconds):
    """The machine itself has so much of its hour limit left, and this app has heard of it."""
    timer = real.machines["555"].box.timer
    timer.ran = 60 * timer.cap - seconds
    real.mgr._mut(real.mgr.sends()[0]["id"], lambda x: x["flow"].update(ends_at=real.clock.t + seconds))


def flow_of(real):
    return real.mgr._flow_send(KEY)["flow"]


def undone(real, monkeypatch):
    """monkeypatch.undo() takes the fakes of the fixtures away too."""
    monkeypatch.undo()
    monkeypatch.setattr(ts, "FakeRemote", tf.FlowRemote)


# ---------------------------------------------------------------- "gone" that was wrong


def called_gone(real, then=None):
    """vast.ai took a delete that does nothing and then showed the machine nowhere: the ending says deleted."""
    real.vast.deaf = True
    if then:
        real.mgr.end_rental(KEY, then, 555)
    real.until(lambda: asked(real)[0] == 1, limit=30)
    real.vast.no_list, real.vast.no_page = 1000, True
    end = settled(real)
    assert end["state"] == "done" and end["rental"]["state"] == "deleted" and real.market.rentals()[0]["destroyed"]
    real.vast.no_list, real.vast.no_page = 0, False


@pytest.mark.parametrize("then", [None, "delete", "delete-anyway"], ids=["a failed send", "delete", "delete-anyway"])
def test_a_machine_that_is_listed_after_its_ending_said_deleted_is_ended_again(real, then):
    if then:
        held(real)
    else:
        dear(real)
        real.go("hold")
    called_gone(real, then)
    real.vast.deaf = False
    real.ticks(2)
    if 555 in real.vast.instances:
        assert not real.market.rentals()[0]["destroyed"]
    end = settled(real)
    assert 555 not in real.vast.instances and asked(real) == (2, 0)
    # (a machine that runs is proven the second time, also when the user said yes to the files that were on it before)
    assert end["then"] == {None: "stop"}.get(then, "delete")
    assert end["state"] == "done" and end["rental"]["state"] == "deleted"


def test_the_alert_for_a_machine_nobody_uses_works_for_one_that_was_called_gone(real):
    dear(real)
    sid = real.go("hold")
    called_gone(real)
    real.ticks(40)  # (deletes still do nothing, so it is stopped in the end)
    real.vast.instances[555].update(actual_status="running", intended_status="running")  # (on vast.ai's own site)
    real.ticks(1)
    real.mgr._check_orphans()
    assert "no send is using it" in real.says(sid)
    assert [e for e in real.fleet.events() if e["kind"] == "send_alert" and e["instance"] == 555]


def test_a_machine_somebody_used_since_is_not_ended_again(real):
    held(real)
    called_gone(real, "delete-anyway")
    with real.mgr._edit() as data:  # (a send made by hand, from another program, that is over)
        data["sends"].append({**{k: v for k, v in data["sends"][0].items() if k != "flow"}, "id": "other",
                              "job": "mine", "created": real.clock.t})
    real.ticks(10)
    assert asked(real) == (1, 0) and not real.market.rentals()[0]["destroyed"] and not flow_of(real)["over"]


def test_a_machine_the_user_took_over_is_not_ended_while_the_list_leaves_it_out(real):
    """The Fleet calls its runs lost then, so nobody can say whether the user's own run goes on there."""
    sid = held(real)
    real.mgr._mut(sid, lambda x: x["flow"].update(released=True))
    real.vast.no_list = 1000
    real.ticks(3)
    real.mgr.end_rental(KEY, "stop")
    real.ticks(10)
    assert asked(real) == (0, 0) and real.mgr.ending(KEY)["state"] == "going"
    real.vast.no_list = 0
    assert settled(real)["state"] == "done" and asked(real) == (0, 1)


def test_a_held_machine_that_was_called_gone_goes_on_being_held(real):
    sid = held(real)
    real.vast.no_list, real.vast.no_page = 6, True
    real.until(lambda: real.mgr.rental(KEY)["state"] == "deleted", limit=8)
    real.vast.no_page = False
    real.until(lambda: real.mgr.rental(KEY)["state"] != "deleted", limit=12)
    real.ticks(1)
    assert real.mgr.rental(KEY)["held"] and real.mgr._held(555) and real.mgr.ending(KEY) is None
    assert real.fleet.read()["instances"]["555"]["reserved"] == sid and asked(real) == (0, 0)
    assert not real.market.rentals()[0]["destroyed"]


# ---------------------------------------------------------------- the proof's download


def here(real, name="extra.bin"):
    return real.fleet.pull_folder(real.mgr._run_of(real.mgr._raw(real.mgr.sends()[0]["id"]))) / name


def test_what_arrived_whole_before_the_copy_broke_off_is_kept(real):
    held(real)
    real.machines["555"].out.update({"t1/a.bin": b"a" * 20, "t1/b.bin": b"b" * 20})
    here(real, "a.bin").parent.mkdir(parents=True, exist_ok=True)
    here(real, "a.bin").write_bytes(b"my own")

    def fetch(target, base, files, dest):
        (dest / "t1").mkdir(parents=True, exist_ok=True)
        (dest / "t1" / "a.bin").write_bytes(b"a" * 20)
        (dest / "t1" / "b.bin").write_bytes(b"b" * 9)
        raise SystemExit("the connection was lost")
    real.fleet.fetch = fetch
    end = real.end("delete")
    assert end["state"] == "failed" and "the connection was lost" in end["text"] and asked(real) == (0, 1)
    assert here(real, "a.bin").read_bytes() == b"a" * 20 and not here(real, "b.bin").exists()
    assert end["kept"] == ["t1/a.bin.pc-copy-1"] and not list(here(real).parent.parent.glob(".proof-*"))


def test_what_arrived_whole_before_the_program_was_closed_is_not_fetched_again(real):
    held(real)
    real.machines["555"].out.update({"t1/a.bin": b"a" * 20, "t1/b.bin": b"b" * 20})
    names = []

    def fetch(target, base, files, dest):
        names.append(sorted(files))
        for name in sorted(files):
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            (dest / name).write_bytes(real.machines["555"].out[name])
            if len(names) == 1:
                raise Killed
    real.fleet.fetch = fetch
    real.mgr.end_rental(KEY, "delete")
    with pytest.raises(Killed):
        real.ticks(5)
    real.restart()
    real.fleet.fetch = fetch
    real.mgr.hold()
    try:
        assert settled(real)["state"] == "done" and asked(real) == (1, 0)
    finally:
        real.mgr.release()
    assert names[0] == ["t1/a.bin", "t1/b.bin", "t1/extra.bin"] and names[1:] == [["t1/b.bin", "t1/extra.bin"]]
    assert here(real, "a.bin").read_bytes() == b"a" * 20


class Download:
    """A fetch in a thread of its own, one piece of the file for every more()."""

    def __init__(self, real, name="t1/big.bin"):
        self.real, self.go, self.did = real, threading.Semaphore(0), threading.Semaphore(0)
        self.last, self.name = False, name
        real.machines["555"].out[name] = b"x" * 5000
        self.plain, real.fleet.fetch = real.fleet.fetch, self.fetch

    def fetch(self, target, base, files, dest):
        self.plain(target, base, [f for f in files if f != self.name], dest)
        path, done = dest / self.name, 0
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb", buffering=0) as out:
            while done < 5000:
                assert self.go.acquire(timeout=60)
                done += out.write(b"x" * (5000 - done if self.last else 1))
                self.did.release()

    def start(self):
        self.thread = threading.Thread(target=self.real.jobs_deferred.pop(), daemon=True)
        self.thread.start()

    def more(self):
        self.go.release()
        assert self.did.acquire(timeout=60)

    def finish(self):
        self.last = True
        self.more()
        self.thread.join(timeout=60)
        assert not self.thread.is_alive()


def alive_notes(real):
    return real.machines["555"].watch_calls.count("alive")


def downloading(real):
    """A delete whose proof fetches a big file."""
    held(real)
    load = Download(real)
    real.executor_kind = "deferred"
    real.mgr.end_rental(KEY, "delete")
    real.until(lambda: real.jobs_deferred, limit=20)
    load.start()
    return load


def test_a_long_download_that_moves_is_not_given_up_and_the_watchdog_hears_of_it(real):
    load = downloading(real)
    before, last, gaps, began = alive_notes(real), real.clock.t, [], real.clock.t
    while real.clock.t < began + 100 * MINUTE:
        load.more()
        real.tick()
        assert real.mgr.ending(KEY)["state"] == "going", real.mgr.ending(KEY)
        if alive_notes(real) > before:
            gaps.append(real.clock.t - last)
            before, last = alive_notes(real), real.clock.t
    load.finish()
    assert settled(real)["state"] == "done" and asked(real) == (1, 0)
    assert len(gaps) > 10 and max(gaps) < 9 * MINUTE  # (the watchdog looks for a note of the last ten minutes)
    assert here(real, "big.bin").stat().st_size == 5000


def test_a_download_that_stands_still_is_given_up(real):
    load = downloading(real)
    for _ in range(20):
        load.more()
        real.tick()
    stood = real.clock.t
    end = settled(real, limit=120)
    assert end["error"] == "files-missing" and "nothing moved for 40 minutes" in end["text"] and asked(real) == (0, 1)
    assert 40 * MINUTE < real.clock.t - stood < 45 * MINUTE
    load.finish()


def test_a_download_ends_before_the_machines_own_hour_limit(real):
    load = downloading(real)
    ends = real.clock.t + 30 * MINUTE
    hours_left(real, 30 * MINUTE)
    for _ in range(80):
        if real.mgr.ending(KEY)["state"] != "going":
            break
        load.more()
        real.tick()
    end = real.mgr.ending(KEY)
    assert "hour limit came near" in end["text"] and end["error"] == "files-missing" and asked(real) == (0, 1)
    assert ends - 11 * MINUTE < real.clock.t < ends
    load.finish()


def test_a_long_download_before_a_destroy_chosen_by_hand_is_not_given_up_either(real):
    held(real)
    real.end("stop")
    sid = by_hand(real)
    real.up(555)
    real.mgr._mut(sid, lambda x: x.update(after="destroy", rented=True))
    real.until(lambda: real.step(sid) == "run")
    load = Download(real)
    real.executor_kind = "dcheck_deferred"
    real.finish_runs()
    real.until(lambda: real.jobs_deferred)
    load.start()
    for _ in range(200):
        load.more()
        real.tick()
        assert asked(real) == (0, 1), real.view(sid)["result"]
    load.finish()
    real.executor_kind = "inline"
    assert real.run_to_end(sid)["state"] == "done"
    assert asked(real) == (1, 1), real.view(sid)["result"]


# ---------------------------------------------------------------- the files of this PC


def vanish(path):
    path.unlink()


def rewrite(path):
    path.write_bytes(b"y" * 7)
    os.utime(path, ns=(1, 1))


def replace(path):
    """Another file, with the size and the time of the one that was proven."""
    was = path.stat().st_mtime_ns
    new = path.with_name("new")
    new.write_bytes(b"y" * 7)
    os.utime(new, ns=(was, was))
    os.replace(new, path)


@pytest.mark.parametrize("change", [vanish, rewrite, replace])
def test_a_file_here_that_changed_after_the_proof_is_proven_again(real, change):
    m = proven(real)
    before = m.proofs
    change(here(real))
    assert settled(real)["state"] == "done" and asked(real) == (1, 0) and m.proofs > before
    assert here(real).read_bytes() == m.out["t1/extra.bin"]


@pytest.mark.parametrize("who", ["the workflow", "by hand"])
def test_a_file_here_that_goes_during_the_last_look_stops_the_delete(real, who):
    held(real)
    m, gone = real.machines["555"], []
    answer, path = m.answer, here(real)

    def last_look(args, config):
        if "--list" in args and path.exists():
            path.unlink()
            gone.append(True)
        return answer(args, config)
    if who == "by hand":
        real.end("stop")
        sid = by_hand(real)
        real.up(555)
        real.mgr._mut(sid, lambda x: x.update(after="destroy", rented=True))
        m.answer = last_look
        assert real.run_to_end(sid)["state"] == "done"
        real.ticks(3)
        assert gone and asked(real) == (0, 2) and "changed after they were checked" in real.view(sid)["result"]
    else:
        m.answer = last_look
        end = real.end("delete")
        assert len(gone) == rs.END_TRIES and end["error"] == "files-missing" and asked(real) == (0, 1)


# ---------------------------------------------------------------- an ending against a rent


@pytest.mark.parametrize("how", ["asked while the caller saves", "vast.ai says no"])
def test_an_ending_of_a_rent_that_never_was_ends_the_send_too(real, how):
    good, effect = real.vast.rent_answer, real.vast.rent_effect
    if how == "vast.ai says no":
        real.vast.rent_answer = (400, '{"success": false, "msg": "no"}')
        real.vast.rent_effect = lambda body: real.mgr.end_rental(KEY, "delete")
        with pytest.raises(mk.MarketError):
            real.go("hold")
    else:
        with pytest.raises(mk.MarketError):
            real.go("hold", lambda record: real.mgr.end_rental(KEY, "delete"))
    send = real.mgr.sends()[0]
    assert send["state"] == "cancelled" and [r["state"] for r in send["steps"] if r["key"] == "rent"] == ["failed"]
    assert real.mgr.ending(KEY)["state"] == "done" and real.mgr.ending(KEY)["text"] == rs.NOT_RENTED
    real.mgr.dismiss(send["id"])
    real.vast.rent_answer, real.vast.rent_effect = good, effect
    puts = len(real.vast.of("PUT", "asks"))
    real.go("hold")  # (the name and the key are free again)
    assert len(real.vast.of("PUT", "asks")) == puts + 1


# ---------------------------------------------------------------- closed right after an ending


@pytest.mark.parametrize("then, cut", [
    ("stop", "the next write"), ("stop", "the reservation"), ("delete", "the next write"), ("delete", "the reservation"),
    ("delete", "the rental's record")])
def test_what_follows_an_ending_is_done_after_a_restart(real, monkeypatch, then, cut):
    sid = real.go(then)
    before = real.mgr._edit

    def over():
        return (flow_of(real)["end"] or {}).get("state") in ("done", "failed")

    def die(*a, **kw):
        raise Killed

    def edit():
        if over():
            die()
        return before()
    if cut == "the next write":
        monkeypatch.setattr(real.mgr, "_edit", edit)
    elif cut == "the reservation":
        monkeypatch.setattr(real.mgr, "_release_reserved", die)
    else:
        monkeypatch.setattr(real.market, "rental_gone", die)
    with pytest.raises(Killed):
        real.run_to_end(sid)
    assert over() and real.view(sid)["state"] not in rs.FINAL
    undone(real, monkeypatch)
    real.restart()
    real.fleet.tick()
    real.ticks(3)
    done = real.view(sid)
    assert done["state"] == "done" and done["result"].count(done["flow"]["end"]["text"]) == 1
    assert flow_of(real)["released"] and not real.mgr._held(555)
    assert not (real.fleet.read()["instances"].get("555") or {}).get("reserved")
    assert bool(real.market.rentals()[0]["destroyed"]) == (then == "delete")


# ---------------------------------------------------------------- a start key, whatever is cut short


def reopened(real):
    """Another program over the same files."""
    old = real.market
    real.market = mk.Market(home=real.tmp, api=old.api, now=real.clock, sleep=lambda s: None,
                            which=lambda n: "/bin/ssh", ssh_dir=real.tmp / "ssh")
    real.restart()


def cut_rent(real, monkeypatch, at):
    """A rent that is killed right before write number at[1] of the Market's records, or around the PUT."""
    writes, plain, rent = [], mk._save_json, real.market.api.rent

    def save(path, data):
        writes.append(Path(path).name)
        if at == ("write", len(writes)):
            raise Killed
        plain(path, data)

    def put(*a, **kw):
        if at == ("before the PUT",):
            raise Killed
        got = rent(*a, **kw)
        if at == ("after the PUT",):
            raise Killed
        return got
    monkeypatch.setattr(mk, "_save_json", save)
    monkeypatch.setattr(real.market.api, "rent", put)
    try:
        real.go("hold")
    except (Killed, mk.MarketError) as e:
        return type(e), writes
    finally:
        undone(real, monkeypatch)
        monkeypatch.setattr(real.market.api, "rent", rent)
    return None, writes


def cleaned_up(real):
    """Everything a user can do afterwards: wait for the checks, end it, dismiss the rent and the send."""
    reopened(real)
    if real.mgr.sends():
        real.mgr.end_rental(KEY, "stop")
    for _ in range(40):
        real.market.settle()
        real.tick()
    for intent in real.market.intents():
        real.market.dismiss_intent(intent["label"])
    for send in real.mgr.sends():
        if send["instance"] is None:
            real.mgr.dismiss(send["id"])


@pytest.mark.parametrize("answer", ["yes", "no", "lost, rented", "lost, not rented"])
@pytest.mark.parametrize("at", [("write", 1), ("write", 2), ("write", 3), ("write", 4), ("before the PUT",),
                                ("after the PUT",)], ids=lambda at: " ".join(map(str, at)))
def test_no_crash_and_no_dismiss_rents_a_second_machine(real, monkeypatch, at, answer):
    good, effect = real.vast.rent_answer, real.vast.rent_effect
    if answer != "yes":
        real.vast.rent_answer = (400, '{"success": false, "msg": "no"}') if answer == "no" else (500, "")
    if answer in ("no", "lost, not rented"):
        real.vast.rent_effect = None
    cut_rent(real, monkeypatch, at)
    real.vast.rent_answer, real.vast.rent_effect = good, effect
    first = len(real.vast.of("PUT", "asks"))
    maybe = first and answer != "no"  # (a definite no is no rent)
    cleaned_up(real)
    try:
        real.go("hold")
    except (rs.SendError, mk.MarketError):
        pass
    puts = len(real.vast.of("PUT", "asks"))
    assert puts == first if maybe else puts <= first + 1


def test_the_intent_is_saved_first_and_a_crash_before_the_key_leaves_the_key_free(real, monkeypatch):
    what, writes = cut_rent(real, monkeypatch, ("write", 2))
    assert what is Killed and writes == ["rentals.json", "rent_keys.json"]
    assert real.vast.of("PUT", "asks") == [] and real.market.key_used(KEY)  # (as long as nobody looked at the intent)
    cleaned_up(real)
    assert not real.market.key_used(KEY)
    real.go("hold")
    assert len(real.vast.of("PUT", "asks")) == 1


def test_a_key_that_cannot_be_saved_rents_nothing_and_leaves_nothing(real, monkeypatch):
    def full(*a):
        raise OSError("disk full")
    keep = real.market._keep_key
    real.market._keep_key = full
    with pytest.raises(mk.MarketError) as e:
        real.go("hold")
    assert e.value.definite and real.vast.of("PUT", "asks") == [] and real.market.intents() == [] == real.mgr.sends()
    real.market._keep_key = keep
    assert real.go("hold")


# ---------------------------------------------------------------- a send made by hand on a workflow's machine


def hand(real, **kw):
    real.vast.instances[555]["image_uuid"] = "example/rulztrainer:latest"
    return real.mgr.create("mine", dict(real.config(), job_name="mine"), real.root, instance=555, **kw)


def test_a_send_made_by_hand_to_a_machine_a_workflow_holds_is_refused(real):
    held(real)
    with pytest.raises(rs.SendError, match=r"belongs to a workflow \(its run t1\)"):
        hand(real)
    real.vast.instances[555].update(actual_status="exited", intended_status="stopped")
    real.ticks(1)
    with pytest.raises(rs.SendError, match="belongs to a workflow"):
        hand(real, start=True)
    assert len(real.mgr.sends()) == 1 and real.mgr._held(555)
    assert not [c for c in real.vast.of("PUT", "instances/555") if "running" in str(c)]
    real.vast.instances[555].update(actual_status="running", intended_status="running")
    real.ticks(1)
    real.mgr.end_rental(KEY, "delete")
    with pytest.raises(rs.SendError, match="is ending it"):
        hand(real)


def hours_text(send):
    return next(t for t in send["warnings"] if "hour limit" in t)


def test_a_send_made_by_hand_to_a_released_machine_says_how_much_time_is_left(real):
    began = real.clock.t
    held(real)
    real.end("stop")
    real.ticks(2)
    used = real.clock.t - began
    real.machines["555"].down = True
    real.clock.t += 12 * HOUR  # (a night at rest takes nothing away)
    send = hand(real, start=True)
    text = hours_text(send)
    hours, minutes = int(text.split("at most ")[1].split(" h")[0]), int(text.split(" h ")[1].split(" min")[0])
    left = 8.5 * HOUR - 120  # (the new start counts for two minutes)
    assert left - used - 2 * MINUTE <= 60 * (60 * hours + minutes) <= left
    real.up(555)
    real.machines["555"].box.start_container()
    real.until(lambda: real.step(send["id"]) == "run")
    flow = flow_of(real)
    assert flow["left"] is None and 7 * HOUR < flow["ends_at"] - real.clock.t < left


@pytest.mark.parametrize("state", ["stopped", "running"])
def test_a_send_made_by_hand_to_a_machine_with_no_time_left_is_refused(real, state):
    sid = held(real)
    if state == "stopped":
        hours_left(real, 100)
        real.end("stop")
    else:
        real.mgr._mut(sid, lambda x: x["flow"].update(ends_at=real.clock.t - 1, released=True))
        text = hours_text(hand(real))  # (that record is wrong: the machine says how long it still has)
        assert "at most 8 h" in text
        with real.mgr._edit() as data:
            data["sends"].pop()
        real.pass_time(9 * HOUR)
    starts = len(real.vast.of("PUT", "instances/555"))
    with pytest.raises(rs.SendError, match="no time is left"):
        hand(real, start=state == "stopped")
    assert len(real.mgr.sends()) == 1 and len(real.vast.of("PUT", "instances/555")) == starts


# ---------------------------------------------------------------- the Start button


def test_a_start_by_hand_frees_a_held_machine_also_when_the_list_shows_it_running(real):
    held(real)
    real.vast.instances[555].update(actual_status="exited", intended_status="stopped")
    real.ticks(2)
    assert real.mgr.rental(KEY)["state"] == "stopped" and real.mgr._held(555)
    assert real.market.start(555)["started"]
    assert real.mgr._rows(fresh=True)[555]["status"] == "running"
    real.mgr.clear_stop(555)
    real.ticks(2)
    assert not real.mgr._held(555) and not real.mgr.rental(KEY)["held"]
    assert not real.fleet.read()["instances"]["555"].get("reserved") and real.mgr.ending(KEY) is None


def test_a_later_start_click_that_starts_nothing_does_not_free_it(real):
    sid = real.go("hold")
    real.until(lambda: real.step(sid) == "run")
    real.vast.instances[555].update(actual_status="exited", intended_status="stopped")
    real.market.start(555)  # (while the send still ran)
    assert real.run_to_end(sid)["state"] == "done"
    real.clock.t += rs.START_FRESH if hasattr(rs, "START_FRESH") else 300
    assert not real.market.start(555)["started"]
    real.mgr.clear_stop(555)
    assert real.mgr._held(555)
