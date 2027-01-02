"""How a workflow's machine ends (scripts/vast/rulz_send.py, docs/vast-send-contract.md section 15): the real Market and
the real manager over a fake vast.ai. A machine is gone only when the account's list says so twice, an ending is saved
before anything is done for it, and nothing that may hold results is deleted. Nothing here rents or opens a
connection."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_fleet  # noqa: E402
import rulz_market as mk  # noqa: E402
import rulz_send as rs  # noqa: E402
import test_vast_flow as tf  # noqa: E402
import test_vast_send as ts  # noqa: E402

KEY, billed = tf.KEY, tf.billed
nothing_real, real, w = tf.nothing_real, tf.real, tf.w  # (fixtures)
OTHER = "rulz-flow-0000000000000001"


class Killed(BaseException):
    """The program ends right there."""


def asked(real):
    """What vast.ai was told about the machine: deletes and stops."""
    return len(real.vast.of("DELETE", "instances/555")), len(
        [c for c in real.vast.of("PUT", "instances/555") if "stopped" in str(c)])


def dear(real):
    """The contract turns out dearer than the approval."""
    real.vast.rent_effect = lambda body: (real.rented(body), real.vast.instances[555].update(dph_total=1.5))


def settled(real, limit=60):
    """The ending once it is over ({} when there is none after that many looks)."""
    for _ in range(limit):
        if (real.mgr.ending(KEY) or {}).get("state") in ("done", "failed"):
            break
        real.tick()
    return real.mgr.ending(KEY) or {}


def held(real, then="hold"):
    sid = real.go(then)
    assert real.run_to_end(sid)["state"] == "done", real.view(sid)
    return sid


# ---------------------------------------------------------------- gone


def test_an_empty_answer_about_a_listed_machine_is_not_gone_and_it_is_deleted(real):
    dear(real)
    sid = real.go("hold")
    real.vast.no_page = True
    real.ticks(2)
    assert real.view(sid)["state"] == "failed" and "$1.500" in real.view(sid)["error"]  # (the list has its price)
    end = settled(real)
    assert asked(real) == (1, 0) and 555 not in real.vast.instances
    assert end["state"] == "done" and end["rental"]["state"] == "deleted" and real.market.rentals()[0]["destroyed"]


def test_a_machine_that_only_the_list_leaves_out_is_not_called_deleted(real):
    """A list of an odd shape reads as an empty one: the workflow took its machine for deleted, and it billed on."""
    held(real)
    real.vast.deaf = True
    real.mgr.end_rental(KEY, "delete")
    for _ in range(40):
        if asked(real)[0]:
            break
        real.tick()
    assert asked(real)[0] == 1
    real.vast.no_list = 1000
    real.ticks(3)
    assert real.mgr.ending(KEY)["state"] == "going" and not real.market.rentals()[0]["destroyed"]
    assert real.mgr.rental(KEY)["state"] != "deleted"
    real.vast.deaf, real.vast.no_list = False, 0
    end = settled(real)
    assert end["state"] == "done" and 555 not in real.vast.instances and real.market.rentals()[0]["destroyed"]


def test_a_delete_that_does_nothing_is_asked_again_and_then_the_machine_is_stopped(real):
    dear(real)
    real.go("hold")
    real.vast.deaf = True
    seen = set()
    for _ in range(30):
        real.tick()
        seen.add(real.mgr.rental(KEY)["state"])
    end = settled(real, limit=1)
    assert end["state"] == "failed" and end["error"] == "not-deleted" and "still lists it" in end["text"]
    assert "deleted" not in seen and end["rental"]["state"] == "stopped" and asked(real) == (rs.END_TRIES, 1)
    real.vast.deaf = False
    assert real.end("delete-anyway", confirm=555)["state"] == "done" and 555 not in real.vast.instances


def test_one_empty_list_is_not_gone(real):
    held(real)
    real.vast.no_list = 1
    for _ in range(4):
        real.tick()
        assert real.mgr.rental(KEY)["state"] == "running"


def test_a_machine_that_was_taken_for_gone_and_is_listed_is_still_ended(real):
    sid = held(real)
    real.vast.no_list, real.vast.no_page = 6, True  # (neither the list nor its own page has it)
    real.until(lambda: real.mgr.rental(KEY)["state"] == "deleted", limit=8)
    assert real.end("delete-anyway", confirm=555, limit=3)["state"] == "done"  # (and saved as such)
    real.vast.no_page = False
    real.until(lambda: real.mgr.rental(KEY)["state"] != "deleted", limit=12)
    with pytest.raises(rs.SendError, match="has not been deleted yet"):
        real.mgr.dismiss(sid)
    assert settled(real)["state"] == "done"  # (nobody has to ask again)
    assert asked(real) == (1, 0) and 555 not in real.vast.instances


# ---------------------------------------------------------------- saved before it is done


@pytest.mark.parametrize("how", ["failed", "cancelled"])
def test_a_program_that_is_closed_between_the_decision_and_the_delete(real, monkeypatch, how):
    if how == "failed":
        dear(real)
    sid = real.go("hold")

    def die(*a, **kw):
        raise Killed
    monkeypatch.setattr(real.market, "destroy", die)
    with pytest.raises(Killed):
        if how == "cancelled":
            real.mgr.cancel(sid, "stop")
        real.ticks(4)
    monkeypatch.undo()
    monkeypatch.setattr(ts, "FakeRemote", tf.FlowRemote)
    assert real.vast.instances[555]["actual_status"] == "running" and real.view(sid)["state"] == how
    real.restart()
    real.fleet.tick()
    end = settled(real)
    assert asked(real) == (1, 0) and 555 not in real.vast.instances and end["state"] == "done"


def test_a_failed_send_of_an_earlier_look_without_an_ending_gets_one(real):
    """Whatever was cut short: a send that is over and has a machine is never left alone."""
    sid = real.go("hold")
    real.mgr._mut(sid, lambda x: x.update(state="failed", error="cut short"))
    end = settled(real)
    assert asked(real) == (1, 0) and end["state"] == "done"


def test_a_rent_that_turns_up_after_everybody_gave_up_is_ended(real):
    real.vast.rent_answer, real.vast.rent_effect = (500, ""), None
    with pytest.raises(mk.MarketError):
        real.go("hold")
    real.mgr.end_rental(KEY, "delete")
    for _ in range(40):
        real.market.settle()
        real.tick()
    assert real.mgr.ending(KEY)["error"] == "unclear"
    label = real.market.intents()[0]["label"]
    real.rented({"label": label, "onstart": "x"})
    assert real.market.check_intent(label)["found"]
    real.ticks(1)
    end = settled(real)
    assert asked(real) == (1, 0) and end["state"] == "done" and end["rental"]["state"] == "deleted"


def test_one_endings_trouble_does_not_hold_up_another(w, monkeypatch):
    first = w.send()
    second = w.mgr.rent_and_send("t2", w.config(), w.root, offer=ts.offer(), limits=tf.limits(OTHER), then="hold")["id"]
    w.ticks(2)
    remote_for = w.fleet.remote_for

    def broken(inst, *a, **kw):
        if str(inst["id"]) == "500":
            raise RuntimeError("a bug")
        return remote_for(inst, *a, **kw)
    w.mgr._mut(first, lambda x: x.update(state="failed"))
    w.mgr._mut(second, lambda x: x.update(state="failed"))
    monkeypatch.setattr(w.fleet, "remote_for", broken)
    for _ in range(4):
        w.pass_time(30)
        w.mgr.tick()
    assert billed(w) in ([("destroy", 501)], [("stop", 501)]) and w.mgr.errors
    assert w.mgr.ending(KEY)["state"] == "going" and "Internal error" in w.mgr.ending(KEY)["text"]


# ---------------------------------------------------------------- an ending against a rent on its way


@pytest.mark.parametrize("wait", [0, 130], ids=["at once", "after the wait for an answer"])
def test_an_ending_wins_over_a_rent_that_was_not_sent_yet(real, monkeypatch, wait):
    before = real.market.reachable_before_rent

    def slow(*a, **kw):
        sid = real.mgr.sends()[0]["id"]
        real.mgr.end_rental(KEY, "delete")
        real.tick()
        assert real.mgr.ending(KEY)["state"] == "going" and real.mgr.rental(KEY) is None
        with pytest.raises(rs.SendError):
            real.mgr.dismiss(sid)
        if wait:
            real.clock.t += wait
            real.tick()
            assert real.mgr.ending(KEY)["text"] == rs.NOT_RENTED
            real.mgr.dismiss(sid)
        return before(*a, **kw)
    monkeypatch.setattr(real.market, "reachable_before_rent", slow)
    with pytest.raises(mk.MarketError) as e:
        real.go("hold")
    assert e.value.definite and real.vast.of("PUT", "asks") == [] and real.market.intents() == []
    if not wait:
        end = real.mgr.ending(KEY)
        assert end["state"] == "done" and end["text"] == rs.NOT_RENTED
        real.mgr.dismiss(real.mgr.sends()[0]["id"])
    monkeypatch.undo()
    monkeypatch.setattr(ts, "FakeRemote", tf.FlowRemote)
    real.go("hold")  # nothing was sent, so the key is still good
    assert len(real.vast.of("PUT", "asks")) == 1


def test_an_ending_asked_for_while_the_caller_saves_its_state_wins_too(real):
    with pytest.raises(mk.MarketError):
        real.go("hold", lambda record: real.mgr.end_rental(KEY, "stop"))
    assert real.vast.of("PUT", "asks") == [] and real.mgr.ending(KEY)["text"] == rs.NOT_RENTED
    assert real.mgr.rental(KEY)["state"] == "none"


def test_a_send_that_gave_up_waiting_does_not_rent_after_all(real, monkeypatch):
    before = real.market.reachable_before_rent

    def slow(*a, **kw):
        real.clock.t += 130
        real.tick()
        assert real.mgr.sends()[0]["state"] == "failed"
        return before(*a, **kw)
    monkeypatch.setattr(real.market, "reachable_before_rent", slow)
    with pytest.raises(mk.MarketError):
        real.go("hold")
    assert real.vast.of("PUT", "asks") == [] and real.vast.instances == {}


def test_another_ending_asked_for_during_the_last_look_takes_its_place(w):
    w.held()
    answer = w.m.answer

    def during(args, config):
        if "--list" in args:
            w.mgr.end_rental(KEY, "stop")
        return answer(args, config)
    w.m.answer = during
    w.mgr.end_rental(KEY, "delete")
    w.until(lambda: w.mgr.ending(KEY)["state"] != "going")
    assert w.mgr.ending(KEY)["then"] == "stop" and billed(w) == [("stop", 500)]


# ---------------------------------------------------------------- a start key


def test_a_start_key_is_used_up_for_good(real):
    sid = held(real)
    real.end("delete")
    real.mgr.dismiss(sid)
    with pytest.raises(rs.SendError, match="never sent a second time"):
        real.go("hold")
    (real.tmp / "rentals.json").unlink()  # (an older version keeps only what it knows there)
    with pytest.raises(rs.SendError, match="never sent a second time"):
        real.go("hold")
    offer = real.market.choose(tf.limits())["offer"]
    with pytest.raises(mk.MarketError) as e:  # and the Market says it by itself
        real.market.rent(offer, boot_minutes=60, limits=tf.limits(), on_asked=lambda record: None)
    assert e.value.kind == "used" and e.value.definite and len(real.vast.of("PUT", "asks")) == 1


def test_a_start_key_whose_rent_was_never_found_is_used_up_too(real):
    real.vast.rent_answer, real.vast.rent_effect = (500, ""), None
    with pytest.raises(mk.MarketError):
        real.go("hold")
    real.mgr.end_rental(KEY, "stop")
    for _ in range(40):
        real.market.settle()
        real.tick()
    real.market.dismiss_intent(real.market.intents()[0]["label"])
    real.mgr.dismiss(real.mgr.sends()[0]["id"])
    with pytest.raises(rs.SendError, match="never sent a second time"):
        real.go("hold")
    assert len(real.vast.of("PUT", "asks")) == 1


def test_a_definite_no_leaves_the_key_free(real):
    good, real.vast.rent_answer = real.vast.rent_answer, (400, '{"success": false, "msg": "no"}')
    effect, real.vast.rent_effect = real.vast.rent_effect, None
    with pytest.raises(mk.MarketError) as e:
        real.go("hold")
    assert e.value.definite and real.mgr.sends() == []
    real.vast.rent_answer, real.vast.rent_effect = good, effect
    assert real.go("hold")


# ---------------------------------------------------------------- after the ending


def by_hand(real, after="stop"):
    """The user starts the workflow's stopped machine for a send of their own."""
    return real.mgr.create("mine", dict(real.config(), job_name="mine"), real.root, instance=555, start=True,
                           after=after)["id"]


@pytest.mark.parametrize("ends", ["well", "badly"])
def test_a_stopped_machine_is_free_for_a_send_made_by_hand_which_stops_it_again(real, ends):
    held(real)
    assert real.end("stop")["state"] == "done"
    assert not real.fleet.read()["instances"]["555"].get("reserved")
    sid = by_hand(real)
    real.up(555)
    real.ticks(3)
    if ends == "badly":
        real.mgr._fail(sid, "broken")
    done = real.run_to_end(sid)
    assert done["state"] == ("done" if ends == "well" else "failed"), done
    real.until(lambda: real.vast.instances[555]["actual_status"] == "exited")
    assert asked(real) == (0, 2)
    assert real.end("delete-anyway", confirm=555)["state"] == "done" and 555 not in real.vast.instances


def test_a_machine_started_again_by_hand_can_still_be_proven_and_deleted(real):
    held(real)
    real.end("stop")
    real.market.start(555)
    real.mgr.clear_stop(555)
    real.ticks(3)
    assert real.vast.instances[555]["actual_status"] == "running" and not real.mgr.rental(KEY)["held"]
    end = real.end("delete")
    assert end["state"] == "done" and end["rental"]["state"] == "deleted" and asked(real) == (1, 1)


def test_a_start_click_on_a_held_machine_that_runs_does_not_end_the_hold(real):
    held(real)
    real.market.start(555)
    real.mgr.clear_stop(555)
    real.ticks(2)
    assert real.mgr.rental(KEY)["held"] and real.mgr._held(555)


@pytest.mark.parametrize("same", [True, False])
def test_a_destroy_chosen_by_hand_there_needs_the_whole_proof(real, monkeypatch, same):
    held(real)
    real.end("stop")
    sid = by_hand(real)
    real.up(555)
    real.mgr._mut(sid, lambda x: x.update(after="destroy", rented=True))
    if not same:
        monkeypatch.setattr(real.mgr, "_unchanged", lambda *a: False)
    assert real.run_to_end(sid)["state"] == "done"
    real.ticks(3)
    assert asked(real) == ((1, 1) if same else (0, 2)), real.view(sid)["result"]


# ---------------------------------------------------------------- what may be on it


def proven(real):
    held(real)
    real.mgr.end_rental(KEY, "delete")
    real.until(lambda: (real.mgr._flow_send(KEY)["flow"]["end"]["proof"] or {}).get("state") == "done", limit=20)
    assert asked(real) == (0, 0)
    return real.machines["555"]


def test_a_run_that_came_and_went_after_the_proof_is_not_deleted(real):
    proven(real).out["mine/lora.safetensors"] = b"x"
    end = settled(real)
    assert end["state"] == "failed" and end["foreign"] == ["mine"] and asked(real) == (0, 1)


def test_a_file_that_changed_after_the_proof_is_proven_again(real):
    m = proven(real)
    before, m.times["t1/extra.bin"] = m.proofs, 2
    assert settled(real)["state"] == "done" and m.proofs == before + 1 and asked(real) == (1, 0)


def test_a_machine_that_does_not_answer_the_last_look_is_not_deleted(real):
    m = proven(real)
    m.down = True
    end = settled(real)
    assert end["state"] == "failed" and asked(real) == (0, 1)


def test_a_run_made_by_hand_before_the_first_check_failed_keeps_the_machine(real):
    dear(real)
    real.go("hold")
    real.machines["555"].out.update({"_watchdog/alive": b"", "mine/lora.safetensors": b"x"})
    end = settled(real)
    assert asked(real) == (0, 1) and end["state"] == "done" and end["rental"]["state"] == "stopped"


def test_the_programs_notes_do_not_keep_the_machine(real):
    dear(real)
    real.go("hold")
    real.machines["555"].out["_watchdog/alive"] = b""
    settled(real)
    assert asked(real) == (1, 0) and real.mgr.rental(KEY)["state"] == "deleted"


@pytest.mark.parametrize("answered", [True, False])
def test_out_of_reach_it_is_deleted_only_when_it_never_answered(real, answered):
    sid = real.go("hold")
    if not answered:
        real.machines["555"].down = True
    real.ticks(1)
    if answered:
        real.until(lambda: real.step(sid) not in ("rent", "boot"), limit=5)
        real.tick()
        real.mgr._mut(sid, lambda x: x["flow"].update(sent=False))
        real.machines["555"].down = True
    real.mgr._fail(sid, "broken")
    settled(real)
    assert asked(real) == ((0, 1) if answered else (1, 0))


def test_the_line_that_names_the_files(tmp_path):
    shell = shutil.which("sh")
    if not shell:
        pytest.skip("no POSIX shell here")

    def ask(folder):
        done = subprocess.run([shell, "-c", rs.output_line(folder.as_posix())], capture_output=True, text=True,
                              timeout=30, env={**os.environ, "MSYS_NO_PATHCONV": "1"})
        return done.stdout.splitlines()
    assert ask(tmp_path / "none") == ["RULZ_OUT", "RULZ_END"] == ask(tmp_path)
    (tmp_path / "out put" / "output" / "mine").mkdir(parents=True)
    assert ask(tmp_path / "out put") == ["RULZ_OUT", "RULZ_END"]
    (tmp_path / "out put" / "output" / "mine" / "a").write_text("x")
    assert ask(tmp_path / "out put") == ["RULZ_OUT", "output/mine/a", "RULZ_END"]


def test_no_output_folder_is_no_proof(real):
    held(real)
    real.machines["555"].out.clear()
    real.machines["555"].has_output = False
    end = real.end("delete")
    assert end["state"] == "failed" and "no output folder" in end["text"] and asked(real) == (0, 1)


def test_a_run_of_the_workflow_that_is_not_on_the_list_is_no_proof(real):
    held(real)
    real.machines["555"].out = {"_queue.json": b""}
    end = real.end("delete")
    assert end["missing"][0]["path"] == "t1" and asked(real) == (0, 1)


def test_a_file_here_that_differs_is_kept_beside_the_machines(real):
    sid = held(real)
    here = real.fleet.pull_folder(real.mgr._run_of(real.mgr._raw(sid))) / "extra.bin"
    here.parent.mkdir(parents=True, exist_ok=True)
    here.write_bytes(b"my own")
    real.mgr.end_rental(KEY, "delete")
    real.until(lambda: (real.mgr._flow_send(KEY)["flow"]["end"]["proof"] or {}).get("state") == "done", limit=20)
    real.machines["555"].times["t1/extra.bin"] = 2  # (proven a second time, and the name is still told)
    end = settled(real)
    assert end["state"] == "done" and here.read_bytes() == b"x" * 7
    assert b"my own" in [p.read_bytes() for p in here.parent.iterdir()]
    assert end["kept"] == ["t1/extra.bin.pc-copy-1"] and here.with_name("extra.bin.pc-copy-1").is_file()
    assert not list(here.parent.parent.glob(".proof-*"))


# ---------------------------------------------------------------- who runs the sends


def test_a_note_left_behind_never_speaks_for_an_older_program(tmp_path):
    ended = subprocess.Popen([sys.executable, "-c", ""])
    ended.wait()
    old = rulz_fleet.try_lock(tmp_path / "send.lock")
    looking = rulz_fleet.try_lock(tmp_path / "send.rules.lock")  # another look at the same moment
    try:
        for note in ({"rules": rs.RULES}, {"rules": rs.RULES, "pid": ended.pid}):
            (tmp_path / "send.rules.json").write_text(json.dumps(note), encoding="utf-8")
            assert rs.holder_state(tmp_path) == "old"
    finally:
        looking.close()
        old.close()


def test_looks_go_one_at_a_time_and_a_program_that_leaves_takes_its_note(w):
    new = w.new_manager()
    assert new.hold() and rs.holder_state(w.tmp) == "new"
    looking = rulz_fleet.try_lock(w.tmp / "send.probe.lock")
    try:
        assert rs.holder_state(w.tmp) == "old"
    finally:
        looking.close()
    new.release()
    assert not (w.tmp / "send.rules.json").exists()
