"""The ending of a workflow's machine when something is not as it was a moment ago: a delete that vast.ai took and did not
do, an earlier proof that still runs, a machine that comes back, one that cannot stop itself (scripts/vast/rulz_send.py,
docs/vast-send-contract.md section 15). The real Market and manager over a fake vast.ai, as in test_vast_ending.py.
Nothing here rents or opens a connection."""
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_boot as boot  # noqa: E402
import rulz_proof  # noqa: E402
import rulz_send as rs  # noqa: E402
import test_vast_ending as te  # noqa: E402
import test_vast_ending_cuts as cuts  # noqa: E402
import test_vast_flow as tf  # noqa: E402
import test_vast_window as tw  # noqa: E402

KEY, Killed = tf.KEY, te.Killed
asked, dear, held, settled = te.asked, te.dear, te.held, te.settled
alive_notes, called_gone, downloading, flow_of, here = (
    cuts.alive_notes, cuts.called_gone, cuts.downloading, cuts.flow_of, cuts.here)
nothing_real, real = tf.nothing_real, tf.real  # (fixtures)
MINUTE, HOUR = 60, 3600


def rests(real):
    real.vast.instances[555].update(actual_status="exited", intended_status="stopped")


def runs(real):
    real.vast.instances[555].update(actual_status="running", intended_status="running")


# ---------------------------------------------------------------- a delete that vast.ai took and did not do


def told(real):
    """The files were proven, vast.ai took the delete, and the machine is still there."""
    held(real)
    real.vast.deaf = True
    real.mgr.end_rental(KEY, "delete")
    real.until(lambda: asked(real)[0] == 1, limit=30)


def stopped_and_kept(real):
    end = settled(real)
    assert end["state"] == "failed" and end["error"] == "files-missing" and "cannot be compared" in end["text"], end
    assert asked(real) == (1, 0) and 555 in real.vast.instances
    return end


def test_it_is_asked_again_for_a_machine_that_only_rests_since(real):
    told(real)
    rests(real)
    real.vast.deaf = False
    assert settled(real)["state"] == "done" and asked(real) == (2, 0) and 555 not in real.vast.instances


def test_not_when_a_run_came_and_went_since(real):
    told(real)
    real.machines["555"].out["mine/lora.safetensors"] = b"x"
    real.tick()  # (the list shows it running)
    rests(real)
    stopped_and_kept(real)


def test_not_when_it_stopped_while_it_was_proven_again(real):
    told(real)
    real.machines["555"].out["mine/lora.safetensors"] = b"x"
    real.executor_kind = "deferred"
    real.until(lambda: real.jobs_deferred, limit=20)
    rests(real)
    stopped_and_kept(real)


def test_not_after_a_restart(real):
    told(real)
    rests(real)
    real.restart()
    stopped_and_kept(real)


def test_not_when_a_file_of_this_pc_went_since(real):
    told(real)
    rests(real)
    here(real).unlink()
    stopped_and_kept(real)


def test_not_when_this_pc_slept_since(real):
    told(real)
    rests(real)
    real.clock.t += HOUR
    stopped_and_kept(real)


def test_a_machine_that_was_never_used_had_no_proof_and_is_asked_again(real):
    dear(real)
    sid = real.go("hold")
    real.vast.deaf = True
    real.until(lambda: asked(real)[0] == 1, limit=30)
    real.mgr._mut(sid, lambda x: x["flow"].update(answered=True))
    rests(real)
    real.vast.deaf = False
    assert settled(real)["state"] == "done" and asked(real) == (2, 0) and 555 not in real.vast.instances


def test_nor_is_a_machine_that_was_never_used_after_a_restart(real):
    """While the app was closed somebody may have used it: nothing says that it is still empty."""
    dear(real)
    sid = real.go("hold")
    real.vast.deaf = True
    real.until(lambda: asked(real)[0] == 1, limit=30)
    real.mgr._mut(sid, lambda x: x["flow"].update(answered=True))
    rests(real)
    real.restart()
    real.vast.deaf = False
    end = settled(real)
    assert asked(real)[0] == 1 and 555 in real.vast.instances and end["rental"]["state"] == "stopped", end


# ---------------------------------------------------------------- started again after its limit, and no way to stop


def fails_in_the_window(real, prepare):
    """The send ended by the hour limit; the machine was started on vast.ai's own site meanwhile."""
    sid = real.go("hold")
    real.until(lambda: real.step(sid) == "run")
    m = real.machines["555"]
    m.box.vast.on_put = lambda: setattr(m, "down", True)
    real.pass_time(9 * HOUR)
    assert m.down
    prepare(m.box)
    m.running, m.down = None, False
    m.box.start_container()
    return real.clock.t


def test_a_machine_without_a_key_is_stopped_at_once(real):
    began = fails_in_the_window(real, lambda box: setattr(box, "key", False))
    end = settled(real)
    assert end["state"] == "done" and "stops itself" not in end["text"] and asked(real) == (0, 1)
    assert real.machines["555"].box.state["proof"] == boot.PROOF_NEVER and real.clock.t - began < 10 * MINUTE


def test_a_machine_whose_key_stays_refused_is_stopped_after_ten_minutes(real):
    began = fails_in_the_window(real, lambda box: setattr(box.vast, "get", 401))
    end = settled(real)
    assert end["state"] == "done" and "stops itself" not in end["text"] and asked(real) == (0, 1)
    assert 9 * MINUTE < real.clock.t - began < 20 * MINUTE


def test_a_machine_whose_key_is_refused_now_and_then_is_left_to_itself(real):
    fails_in_the_window(real, lambda box: setattr(box.vast, "get", 401))
    real.until(lambda: flow_of(real)["end"], limit=20)
    real.ticks(4)
    assert real.mgr.ending(KEY)["state"] == "going" and "own key" in real.mgr.ending(KEY)["text"]
    real.machines["555"].box.vast.get = "ok"
    end = settled(real)
    assert end["state"] == "done" and "stops itself" in end["text"] and asked(real) == (0, 0)


def test_a_machine_that_cannot_stop_itself_is_stopped(real):
    fails_in_the_window(real, lambda box: None)
    look = real.mgr._look

    def failed(iid, fresh=False):
        snap = look(iid, fresh)
        return dict(snap, boot_timer=dict(snap["boot_timer"], last="Stop failed: 403")) if snap.get("boot_timer") else snap
    real.mgr._look = failed
    assert "stops itself" not in settled(real)["text"] and asked(real) == (0, 1)


# ---------------------------------------------------------------- the proof of an ending that was replaced


def behind(real):
    """A delete waits for the proof of an earlier one, which fetches a big file."""
    load = downloading(real)
    plain = real.mgr.executor
    real.executor_kind = "inline"
    real.mgr.executor = lambda iid, mark, func: False if load.thread.is_alive() else plain(iid, mark, func)
    real.mgr.end_rental(KEY, "stop")
    real.mgr.end_rental(KEY, "delete")
    return load


def test_an_ending_waits_for_an_earlier_proof_that_moves_and_the_watchdog_hears_of_it(real):
    load = behind(real)
    before = alive_notes(real)
    for _ in range(120):
        load.more()
        real.tick()
        assert real.mgr.ending(KEY)["state"] == "going", real.mgr.ending(KEY)
    assert alive_notes(real) - before > 10
    load.finish()
    assert settled(real)["state"] == "done" and asked(real) == (1, 0) and not flow_of(real)["end"]["blocked"]


def test_a_machine_that_answers_nothing_while_it_sends_is_waited_for_too(real):
    load = behind(real)
    real.ticks(2)
    m = real.machines["555"]
    m.down = True
    for _ in range(40):
        load.more()
        real.tick()
        assert real.mgr.ending(KEY)["state"] == "going", real.mgr.ending(KEY)
    m.down = False
    load.finish()
    assert settled(real)["state"] == "done" and asked(real) == (1, 0)


def test_an_ending_does_not_wait_for_an_earlier_proof_that_stands_still(real):
    load = behind(real)
    stood = real.clock.t
    end = settled(real, limit=120)
    assert end["error"] == "files-missing" and "nothing moved for 40 minutes" in end["text"] and asked(real) == (0, 1)
    assert 39 * MINUTE < real.clock.t - stood < 45 * MINUTE
    load.finish()


def test_an_ending_does_not_wait_for_it_into_the_hour_limit(real):
    load = behind(real)
    ends = real.clock.t + 30 * MINUTE
    cuts.hours_left(real, 30 * MINUTE)
    for _ in range(80):
        if real.mgr.ending(KEY)["state"] != "going":
            break
        load.more()
        real.tick()
    assert "hour limit came near" in real.mgr.ending(KEY)["text"] and asked(real) == (0, 1)
    assert real.clock.t < ends
    load.finish()


@pytest.mark.parametrize("times", [rs.END_TRIES + 2])
def test_a_proof_cut_off_by_a_restart_does_not_count(real, times):
    held(real)
    real.machines["555"].out["t1/late.bin"] = b"x" * 9
    fetch, cut = real.fleet.fetch, []

    def dies(*a, **kw):
        cut.append(True)
        raise Killed
    real.mgr.end_rental(KEY, "delete")
    for n in range(times):
        real.fleet.fetch = dies
        real.mgr.hold()
        with pytest.raises(Killed):
            real.ticks(6)
        real.mgr.release()
        assert len(cut) == n + 1 and flow_of(real)["end"]["proofs"] == 1
        real.restart()
    real.fleet.fetch = fetch
    real.mgr.hold()
    try:
        assert settled(real)["state"] == "done" and asked(real) == (1, 0)
    finally:
        real.mgr.release()


# ---------------------------------------------------------------- a machine that comes back


def test_one_whose_send_was_dismissed_gets_the_alert(real):
    sid = held(real)
    called_gone(real, "delete")
    real.vast.no_list = 1000
    real.mgr.dismiss(sid)
    real.mgr._check_orphans()
    alerts = lambda: [e for e in real.fleet.events() if e["kind"] == "send_alert" and e["instance"] == 555]  # noqa: E731
    assert not alerts() and real.market.rentals()[0]["destroyed"]
    real.vast.no_list = 0
    for _ in range(3):
        real.ticks(1)
        real.mgr._check_orphans()
    assert len(alerts()) == 1 and "no send is using it" in str(alerts()) and not real.market.rentals()[0]["destroyed"]


def test_the_alert_comes_although_there_was_one_before_it_was_gone(real):
    sid = held(real)
    called_gone(real, "delete")
    real.mgr.dismiss(sid)
    with real.mgr._edit() as data:
        data["alerted"].append("555")
    for _ in range(3):
        real.ticks(1)
        real.mgr._check_orphans()
    assert len([e for e in real.fleet.events() if e["kind"] == "send_alert" and e["instance"] == 555]) == 1


def test_the_alert_comes_when_it_bills_again_later(real):
    sid = held(real)
    called_gone(real, "delete")
    real.mgr.dismiss(sid)
    with real.mgr._edit() as data:
        data["alerted"].append("555")
    alerts = lambda: [e for e in real.fleet.events() if e["kind"] == "send_alert" and e["instance"] == 555]  # noqa: E731
    rests(real)
    real.ticks(1)
    real.mgr._check_orphans()
    assert not alerts() and not real.market.rentals()[0]["destroyed"]
    runs(real)
    real.ticks(1)
    real.mgr._check_orphans()
    assert len(alerts()) == 1


@pytest.mark.parametrize("how", ["vast.ai's own site", "the Start button"])
@pytest.mark.parametrize("then", ["delete", "delete-anyway"])
def test_one_that_was_started_since_is_left_alone(real, how, then):
    held(real)
    real.ticks(1)
    called_gone(real, then)
    if how == "the Start button":
        rests(real)
        real.clock.t += 1
        assert real.market.start(555)["started"]
    else:
        real.vast.instances[555]["start_date"] = real.clock.t - 2 * HOUR  # (its clock may be wrong: it is another start)
    real.ticks(10)
    assert asked(real) == (1, 0) and not real.market.rentals()[0]["destroyed"] and not flow_of(real)["over"]
    assert real.mgr.rental(KEY)["state"] == "running" and flow_of(real)["began"]


def test_a_delete_with_the_files_on_it_needs_the_proof_the_second_time_when_it_runs(real):
    held(real)
    called_gone(real, "delete-anyway")
    real.vast.deaf = False
    real.machines["555"].out["mine/lora.safetensors"] = b"x"  # (nobody was asked about this one)
    real.ticks(1)
    end = settled(real)
    assert end["then"] == "delete" and end["error"] == "files-missing" and end["foreign"] == ["mine"]
    assert asked(real) == (1, 1) and 555 in real.vast.instances


def test_one_that_rests_is_still_deleted_with_the_files_on_it(real):
    held(real)
    called_gone(real, "delete-anyway")
    real.vast.deaf = False
    rests(real)
    real.ticks(1)
    end = settled(real)
    assert end["then"] == "delete-anyway" and end["state"] == "done" and asked(real) == (2, 0)


# ---------------------------------------------------------------- when it was last seen running


def test_the_time_it_ran_is_known_after_a_restart(real):
    began = real.clock.t
    sid = held(real)
    saved = set()
    for _ in range(4 * 60):
        real.tick(30)
        saved.add(flow_of(real)["ran_seen"])
    ran = real.clock.t - began
    assert 100 <= len(saved) <= 121  # (about once a minute)
    rests(real)
    real.machines["555"].down = True
    real.restart()
    real.mgr._mut(sid, lambda x: x["flow"].update(released=True))
    row = {**real.mgr._rows(fresh=True)[555]}
    text = real.mgr._of_a_workflow(row)
    hours, minutes = int(text.split("at most ")[1].split(" h")[0]), int(text.split(" h ")[1].split(" min")[0])
    left = 8.5 * HOUR - ran
    assert abs(60 * (60 * hours + minutes) - (left - 120)) <= 2 * MINUTE + 30
    real.clock.t += 5 * HOUR
    real.ticks(1)
    assert abs(flow_of(real)["left"] - left) <= 2 * MINUTE + 30


# ---------------------------------------------------------------- a file that arrived and cannot be put in place


def test_it_stays_where_it_is_and_the_next_proof_uses_it(real, monkeypatch):
    held(real)
    real.machines["555"].out.update({"t1/a.bin": b"a" * 20, "t1/b.bin": b"b" * 20, "t1/sub/c.bin": b"c" * 20})
    names, place = [], rulz_proof.put_in_place

    def fetch(target, base, files, dest):
        names.append(sorted(files))
        for name in files:
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            whole = real.machines["555"].out[name]
            (dest / name).write_bytes(whole[:9] if len(names) == 1 and name == "t1/b.bin" else whole)

    def in_use(staged, to):
        if Path(to).name in ("a.bin", "c.bin"):
            raise PermissionError(13, "in use")
        return place(staged, to)
    real.fleet.fetch = fetch
    monkeypatch.setattr(rulz_proof, "put_in_place", in_use)
    end = real.end("delete")
    stage = here(real).parent.parent / ".proof-555"
    assert end["error"] == "files-missing" and asked(real) == (0, 1)
    assert "2 fetched files could not be put in place (in use)" in end["text"] and str(stage) in end["text"]
    assert sorted(p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file()) == ["t1/a.bin", "t1/sub/c.bin"]
    monkeypatch.setattr(rulz_proof, "put_in_place", place)
    runs(real)
    real.machines["555"].down = False
    real.ticks(2)
    assert real.end("delete")["state"] == "done" and asked(real) == (1, 1)
    assert names[1:] == [["t1/b.bin"]] and here(real, "a.bin").read_bytes() == b"a" * 20 and not stage.exists()
    assert (here(real).parent / "sub" / "c.bin").read_bytes() == b"c" * 20


def test_a_file_of_this_pc_gets_its_name_back_when_nothing_came_in_its_place(tmp_path, monkeypatch):
    mine, staged = tmp_path / "a.bin", tmp_path / "s" / "a.bin"
    staged.parent.mkdir()
    mine.write_bytes(b"mine")
    staged.write_bytes(b"theirs")
    rename = os.rename

    def refuse(a, b):
        if Path(a) == staged:
            raise PermissionError(13, "in use")
        rename(a, b)
    monkeypatch.setattr(os, "rename", refuse)
    with pytest.raises(PermissionError):
        rulz_proof.put_in_place(staged, mine)
    assert mine.read_bytes() == b"mine" and staged.exists() and len(list(tmp_path.iterdir())) == 2


# ---------------------------------------------------------------- a send made by hand, and a limit nobody saw reached


def test_a_limit_that_was_reached_while_the_app_was_closed_is_only_warned_of(real):
    """create() knows what the app saw. A machine that ran on while it was closed is started by that click, and takes no
    run: it says itself that nothing is left."""
    held(real)
    real.end("stop")
    m = real.machines["555"]
    m.down = False
    m.box.start_container()  # (on vast.ai's own site)
    m.box.vast.on_put = lambda: setattr(m, "down", True)
    m.box.timer.ran = 60 * m.box.cap - 5 * MINUTE
    real.pass_time(9 * HOUR)
    assert m.down and m.box.state["ran"] >= 60 * m.box.cap
    real.restart()
    before = tw.starts(real)
    send = tw.hand(real, start=True)
    assert "used up already" in cuts.hours_text(send)
    m.down = False
    m.box.start_container()
    real.until(lambda: real.view(send["id"])["state"] in rs.FINAL or m.running, limit=40)
    assert tw.starts(real) == before + 1 and flow_of(real)["spent"] and not m.running
    assert "hour limit" in (real.view(send["id"])["error"] or ""), real.view(send["id"])
    with pytest.raises(rs.SendError, match="no time is left"):
        tw.hand(real, start=True)


# ---------------------------------------------------------------- down, but not stopped


def waits(real):
    """A start that waits for a GPU: vast.ai starts the machine later, and bills it then."""
    real.vast.instances[555].update(actual_status="exited", intended_status="running")
    real.machines["555"].down = True


def silent(real):
    real.vast.instances[555].update(actual_status=None, intended_status=None)
    real.machines["555"].down = True


def test_a_machine_that_waits_to_start_is_not_called_stopped_and_a_stop_is_sent(real):
    held(real)
    waits(real)
    real.ticks(2)
    assert real.mgr.rental(KEY)["state"] == "starting" and real.mgr._held(555)
    end = real.end("stop")
    assert end["state"] == "done" and asked(real) == (0, 1) and end["rental"]["state"] == "stopped"
    assert real.vast.instances[555]["intended_status"] == "stopped"


def test_a_delete_does_not_end_with_a_machine_that_starts_later(real):
    held(real)
    waits(real)
    end = real.end("delete")
    assert end["state"] == "failed" and asked(real) == (0, 1) and end["rental"]["state"] == "stopped"
    assert real.vast.instances[555]["intended_status"] == "stopped"


def test_the_time_a_machine_waits_to_start_takes_nothing_from_its_hours(real):
    held(real)
    rests(real)
    real.machines["555"].down = True
    real.ticks(2)
    before = dict(flow_of(real))
    waits(real)
    real.pass_time(2 * HOUR)
    real.ticks(4)
    assert before["left"] and {k: flow_of(real)[k] for k in ("left", "ran_seen", "ends_at")} == \
        {k: before[k] for k in ("left", "ran_seen", "ends_at")}


def test_a_machine_vast_says_nothing_about_is_told_to_stop_once_and_looked_at_again(real):
    held(real)
    silent(real)
    plain = real.vast.__call__

    def nothing_changes(method, url, headers, data, timeout):
        answer = plain(method, url, headers, data, timeout)
        if method == "PUT":
            silent(real)
        return answer
    real.market.api.opener = nothing_changes
    real.ticks(2)
    assert real.mgr.rental(KEY)["state"] != "stopped"
    real.mgr.end_rental(KEY, "stop")
    real.ticks(80)
    assert real.mgr.ending(KEY)["state"] == "going" and asked(real) == (0, 1)
    rests(real)
    end = settled(real)
    assert end["state"] == "done" and end["rental"]["state"] == "stopped" and asked(real) == (0, 1)
