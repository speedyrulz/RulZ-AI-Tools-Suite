"""Fixes of the second audit (2026-12) in scripts/vast: rulz_send.py, rulz_market.py, download_models_music.sh. Each test
fails on the code before its fix. No ssh, no vast.ai, no GPU: the fakes of test_vast_send.py."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import test_vast_send as ts  # noqa: E402
from test_bucket_sync import BASH, FOLDER, needs_bash  # noqa: E402
from test_vast_send import Machine, MarketError, SendError, World, mrow, offer, to_after  # noqa: E402

import rulz_market as mk  # noqa: E402

STOPPED = {"status": "exited", "actual_status": "exited", "intended_status": "stopped", "billing": False}
RUNNING = {"status": "running", "actual_status": "running", "billing": True}


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


# ---------------------------------------------------------------- a stop that waits, and a send that uses the machine


def failed_with_a_pending_stop(tmp_path):
    """A send on a rented machine that failed while the machine did not answer: its stop waits for a look."""
    w = World(tmp_path, ids=())
    m = w.machines["500"] = Machine(500)
    m.provisioned = False
    send = w.create(instance=None, rent={"offer": offer()}, after="stop")
    w.market.rows[500].update(RUNNING)
    w.until(lambda: w.view(send["id"])["step"] == "setup")
    m.down = True
    w.tick(46 * 60)
    w.until(lambda: w.view(send["id"])["state"] == "failed")
    assert w.mgr._read()["pending_stops"] and not w.market.of("stop")
    m.down = False
    return w, m, send


def test_retry_takes_back_the_stop_that_waited_for_a_look(tmp_path):
    w, m, send = failed_with_a_pending_stop(tmp_path)
    w.mgr.retry(send["id"])
    assert w.mgr._read()["pending_stops"] == []
    for _ in range(4):
        w.tick()
    assert w.market.of("stop") == [] and w.view(send["id"])["step"] == "setup"
    m.provisioned = True
    assert w.run_to_end(send["id"])["state"] == "done"
    assert w.market.of("stop") == [("stop", 500)]  # its own, after the run


def test_a_waiting_stop_never_stops_the_machine_under_another_send(tmp_path):
    w, m, send = failed_with_a_pending_stop(tmp_path)
    w.executor_kind = "defer"  # a long upload
    m.provisioned = True
    other = w.create(job="second", instance=500, after="leave")
    for _ in range(6):
        w.tick()
    assert w.market.of("stop") == [] and w.view(other["id"])["state"] in ("going", "waiting")
    assert len(w.mgr._read()["pending_stops"]) == 1  # it waits: that send may fail
    assert any("left running for now" in x for x in w.view(send["id"])["warnings"])
    run_deferred(w)
    assert w.run_to_end(other["id"])["state"] == "done"  # it ends with "leave running", as chosen
    for _ in range(100):
        w.tick(60)
    assert w.market.of("stop") == [] and w.mgr._read()["pending_stops"] == []
    assert any("left the instance running" in x for x in w.view(send["id"])["warnings"])


def run_deferred(w):
    w.executor_kind = "inline"
    while w.jobs_deferred:
        w.jobs_deferred.pop(0)()


def idle_on(w, ticks=100):
    for _ in range(ticks):
        w.tick(60)
        w.mgr._check_orphans()


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("after", ["stop", "leave"])
@pytest.mark.parametrize("where", ["reach", "setup", "check", "queue", "cancel"])
def test_a_waiting_stop_outlives_a_second_send_that_fails(tmp_path, where, after, restart):
    w, m, _ = failed_with_a_pending_stop(tmp_path)
    m.down, m.provisioned = where == "reach", where != "setup"
    if where == "check":
        m.refuse = "bad setting"
    if where == "queue":
        w.fleet.queue_edit("pause")
    if where in ("check", "cancel"):
        w.executor_kind = "defer"
    other = w.create(job="second", instance=500, after=after)
    for _ in range(4):
        w.tick()
    assert w.market.of("stop") == [] and w.view(other["id"])["state"] in ("going", "waiting")
    if restart:
        w.restart()
    if where == "cancel":
        assert "asked for the instance to be stopped" in w.mgr.cancel(other["id"])["result"]
    elif where == "check":
        if restart:  # (the worker of before is gone)
            w.jobs_deferred.clear()
            w.executor_kind = "inline"
        run_deferred(w)
    done = w.run_to_end(other["id"], finish=False)
    assert done["state"] == ("cancelled" if where == "cancel" else "failed")
    assert where == "cancel" or "asked for the instance to be stopped" in done["error"]
    idle_on(w)
    assert w.market.of("stop") == [("stop", 500)] and w.market.rows[500]["billing"] is False
    assert w.mgr._read()["pending_stops"] == []


def test_a_second_send_that_ends_well_stops_the_machine_once_after_its_run(tmp_path):
    w, m, _ = failed_with_a_pending_stop(tmp_path)
    m.provisioned = True
    other = w.create(job="second", instance=500, after="stop")
    assert to_after(w, other["id"])["step"] == "after" and w.market.of("stop") == []
    assert w.run_to_end(other["id"])["state"] == "done"
    idle_on(w, 10)
    assert w.market.of("stop") == [("stop", 500)] and w.mgr._read()["pending_stops"] == []


def test_a_waiting_stop_waits_for_a_run_that_goes_on_after_its_send_failed(tmp_path):
    w, m, _ = failed_with_a_pending_stop(tmp_path)
    m.provisioned = True
    m.run("somebody")
    for _ in range(70):
        w.tick(60)
    assert w.market.of("stop") == [] and w.mgr._read()["pending_stops"]
    m.finish()
    idle_on(w, 50)
    assert w.market.of("stop") == [("stop", 500)]


def test_a_failure_while_something_runs_there_stops_the_machine_once_that_is_over(tmp_path):
    w, m, send = failed_with_a_pending_stop(tmp_path)
    w.mgr.retry(send["id"])  # takes its own stop back, then fails while a run goes on there
    m.run("somebody")
    w.mgr._fail(send["id"], "boom")
    assert "left running until that is over" in w.view(send["id"])["error"]
    idle_on(w, 20)
    assert w.market.of("stop") == []
    m.finish()
    idle_on(w, 50)
    assert w.market.of("stop") == [("stop", 500)]


def test_the_renters_retry_that_fails_again_stops_the_machine(tmp_path):
    w, m, send = failed_with_a_pending_stop(tmp_path)
    w.mgr.retry(send["id"])
    m.down = True
    w.tick(46 * 60)
    assert w.run_to_end(send["id"])["state"] == "failed"
    w.restart()
    idle_on(w, 50)
    assert w.market.of("stop") == [("stop", 500)]


@pytest.mark.parametrize("ends", ["fails", "leaves"])
def test_a_renter_that_fails_beside_another_send_is_stopped_when_that_one_fails_too(tmp_path, ends):
    w = World(tmp_path, ids=())
    m = w.machines["500"] = Machine(500)
    m.provisioned = False
    send = w.create(instance=None, rent={"offer": offer()}, after="stop")
    w.market.rows[500].update(RUNNING)
    w.until(lambda: w.view(send["id"])["step"] == "setup")
    w.executor_kind = "defer"
    w.tick(30 * 60)
    other = w.create(job="second", instance=500, after="leave")
    w.tick(16 * 60)
    w.until(lambda: w.view(send["id"])["state"] == "failed")
    assert "until that is over" in w.view(send["id"])["error"] and w.market.of("stop") == []
    m.provisioned = True
    w.until(lambda: w.jobs_deferred)
    m.refuse = "bad setting" if ends == "fails" else ""
    run_deferred(w)
    assert w.run_to_end(other["id"])["state"] == ("failed" if ends == "fails" else "done")
    idle_on(w, 50)
    assert w.market.of("stop") == ([("stop", 500)] if ends == "fails" else [])


def test_a_renters_cancel_with_stop_beside_another_send_is_kept_until_that_one_is_over(tmp_path):
    w, m, send = failed_with_a_pending_stop(tmp_path)
    w.mgr.retry(send["id"])
    other = w.create(job="second", instance=500, after="stop")
    w.tick()
    assert "as soon as possible" in w.mgr.cancel(send["id"], instance_action="stop")["result"]
    assert w.market.of("stop") == []
    w.mgr.cancel(other["id"])
    idle_on(w, 5)
    assert w.market.of("stop") == [("stop", 500)]


def test_a_renters_cancel_with_keep_takes_the_waiting_stop_away(tmp_path):
    w, m, send = failed_with_a_pending_stop(tmp_path)
    w.mgr.retry(send["id"])
    w.mgr._add_pending_stop({"instance": 500, "id": "x", "created": 0})
    assert "keeps running" in w.mgr.cancel(send["id"], instance_action="keep")["result"]
    idle_on(w, 50)
    assert w.market.of("stop") == []


@pytest.mark.parametrize("how", ["new", "retry"])
def test_a_stop_whose_request_failed_outlives_another_send_that_fails(world, how):
    m = world.machines["1"]
    m.refuse = "boom"
    older = world.create(job="older", after="leave")
    assert world.run_to_end(older["id"])["state"] == "failed"
    world.market.rows[1].update(STOPPED)
    send = world.create(start=True, after="stop")
    world.market.rows[1].update(RUNNING)
    world.market.stop_errors = [MarketError("server error", "server", False)]
    assert world.run_to_end(send["id"])["state"] == "failed" and world.mgr._read()["stops"]
    world.tick()
    world.executor_kind = "defer"
    sid = older["id"]
    if how == "new":
        sid = world.create(job="second", after="stop")["id"]
    else:
        world.mgr.retry(sid)
    for _ in range(12):
        world.tick()
    assert len(world.market.of("stop")) == 1 and world.view(sid)["state"] in ("going", "waiting")
    run_deferred(world)
    assert world.view(sid)["state"] == "failed"
    idle_on(world, 10)
    assert len(world.market.of("stop")) == 2 and world.market.rows[1]["billing"] is False


def test_a_crash_while_a_failed_send_looks_at_the_machine_does_not_lose_the_stop(tmp_path):
    w, m, send = failed_with_a_pending_stop(tmp_path)
    w.mgr.retry(send["id"])

    def die(iid):
        raise ts.Died("closed")
    w.mgr._stop_verdict = die
    with pytest.raises(ts.Died):
        w.mgr._fail(send["id"], "boom")
    w.restart()
    idle_on(w, 5)
    assert w.market.of("stop") == [("stop", 500)]


def test_a_finished_send_out_of_reach_never_stops_the_machine_under_another_send(world):
    m = world.machines["1"]
    first = world.create(after="stop")
    assert to_after(world, first["id"])["step"] == "after"
    world.executor_kind = "defer"
    other = world.create(job="second", after="stop")
    world.until(lambda: world.jobs_deferred)
    m.down = True
    idle_on(world, 40)
    assert world.market.of("stop") == [] and len(ts.events(world, "send_alert")) == 1
    world.mgr.cancel(other["id"])
    idle_on(world, 3)
    assert world.market.of("stop") == [("stop", 1)]


def test_a_waiting_stop_still_stops_a_machine_no_send_uses(tmp_path):
    w, _, _ = failed_with_a_pending_stop(tmp_path)
    for _ in range(3):
        w.tick()
    assert w.market.of("stop") == [("stop", 500)]


def test_retry_takes_back_a_stop_whose_request_failed(world):
    m = world.machines["1"]
    m.refuse = "boom"
    world.market.rows[1].update(STOPPED)
    send = world.create(start=True, after="stop")
    world.market.rows[1].update(RUNNING)
    world.market.stop_errors = [MarketError("server error", "server", False)]
    assert world.run_to_end(send["id"])["state"] == "failed" and world.mgr._read()["stops"]
    asked = len(world.market.of("stop"))
    m.refuse = ""
    world.executor_kind = "defer"  # the check takes long
    world.mgr.retry(send["id"])
    for _ in range(8):
        world.tick()
    assert len(world.market.of("stop")) == asked and world.view(send["id"])["step"] == "check"


# ---------------------------------------------------------------- Retry


def test_retry_after_a_refusal_waits_in_the_queue_and_stops_the_machine_after_the_run(world):
    m = world.machines["1"]
    world.market.rows[1].update(STOPPED)
    send = world.create(start=True, after="stop")
    world.market.rows[1].update(RUNNING)
    world.fleet.queue_edit("pause")
    world.until(lambda: world.view(send["id"])["step"] == "queue")
    world.tick()
    m.refuse = "a dataset is being prepared there"
    world.fleet.queue_edit("resume")
    done = world.run_to_end(send["id"], finish=False)
    assert done["state"] == "failed" and "being prepared" in done["error"]
    m.refuse = ""
    world.market.rows[1].update(RUNNING)  # started again
    world.mgr.clear_stop(1)
    asked = len(world.market.of("stop"))
    m.run("other")  # the entry has to wait its turn
    world.mgr.retry(send["id"])
    for _ in range(3):
        world.tick()
    assert world.view(send["id"])["state"] in ("going", "waiting"), world.view(send["id"])["error"]
    assert world.run_to_end(send["id"])["state"] == "done"
    assert len(world.market.of("stop")) == asked + 1


def test_a_second_refusal_after_retry_fails_the_send_again(world):
    m = world.machines["1"]
    send = world.create(after="leave")
    world.fleet.queue_edit("pause")
    world.until(lambda: world.view(send["id"])["step"] == "queue")
    world.tick()
    for reason in ("the first reason", "the second reason"):
        m.refuse = reason
        world.fleet.queue_edit("resume")
        done = world.run_to_end(send["id"], finish=False)
        assert done["state"] == "failed" and reason in done["error"]
        if reason == "the first reason":
            world.fleet.queue_edit("pause")
            world.mgr.retry(send["id"])


def test_retry_starts_an_install_that_died_once_more(world):
    m = world.machines["2"] = Machine(2)
    m.provisioned = False
    world.market.rows[2] = mrow(2, is_rulz=False)
    send = world.create(job="a", instance=2, install=True, after="leave")
    world.until(lambda: m.install_runs)
    m.installing = False  # it died
    assert "ended without finishing" in world.run_to_end(send["id"], finish=False)["error"]
    world.mgr.retry(send["id"])
    world.until(lambda: m.installing)
    for _ in range(3):
        world.tick()
    assert sum("echo launched" in r for r in m.install_runs) == 2  # once per attempt
    m.installing, m.provisioned = False, True
    assert world.run_to_end(send["id"])["state"] == "done"


# ---------------------------------------------------------------- a stopped machine without the app


@pytest.mark.parametrize("rt", [False, True])
def test_a_stopped_machine_without_the_app_is_started_only_with_its_install(world, rt):
    m = world.machines["2"] = Machine(2)
    m.provisioned = False
    world.market.rows[2] = mrow(2, is_rulz=False, is_rt=rt, label="rulz-trainer-abc" if rt else "", **STOPPED)
    row = next(r for r in world.mgr.instances() if r["id"] == 2)
    assert row["selectable"] and row["install"] and "starting it bills" in row["reason"]
    assert "Install RulZ Music Trainer on it" in row["reason"]
    with pytest.raises(SendError, match="not set up"):
        world.create(job="a", instance=2, start=True)
    assert world.market.of("start") == [] and world.mgr.sends() == []
    send = world.create(job="a", instance=2, start=True, install=True, after="leave")
    world.market.rows[2].update(RUNNING)
    world.until(lambda: m.install_runs)
    m.installing, m.provisioned = False, True
    assert world.run_to_end(send["id"])["state"] == "done"


def test_a_stopped_machine_the_app_was_installed_on_is_started_as_before(world):
    """Beside RulZ AI Trainer it carries no mark of ours, and a stopped machine answers no look."""
    m = world.machines["2"] = Machine(2)
    world.market.rows[2] = ts.rt_row(2)
    m.provisioned = False
    first = world.create(job="a", instance=2, install=True)
    world.until(lambda: m.install_runs)
    m.installing, m.provisioned = False, True
    assert world.run_to_end(first["id"])["state"] == "done"
    world.market.rows[2].update(STOPPED)
    m.down = True
    for _ in range(3):
        world.tick()
    for forget in (lambda: None, lambda: world.mgr.dismiss(first["id"])):  # by its send, then by its run's record
        forget()
        row = next(r for r in world.mgr.instances() if r["id"] == 2)
        assert row["selectable"] and not row["install"]
    m.down = False
    again = world.create(job="b", instance=2, start=True)
    world.market.rows[2].update(RUNNING)
    assert world.run_to_end(again["id"])["state"] == "done"


# ---------------------------------------------------------------- the disk check, the result's text


def test_the_disk_check_counts_a_dataset_that_changed(world):
    folder = world.dataset()
    (folder / "0.flac").write_bytes(b"x" * 3_000_000)
    m = world.machines["1"]
    m.datasets, m.marks, m.disk = ["anna"], {"anna": "an older copy"}, 0.001  # 1 MB free
    done = world.run_to_end(world.create(after="leave")["id"])
    assert done["state"] == "failed" and "not enough disk" in done["error"] and world.sent == []


@pytest.mark.parametrize("renamed", [False, True])
def test_the_disk_check_leaves_out_a_dataset_that_is_there_as_it_is_here(world, renamed):
    folder = world.dataset()
    (folder / "0.flac").write_bytes(b"x" * 3_000_000)
    digest = ts.rulz_remote.dataset_digest(folder)
    m = world.machines["1"]
    m.datasets, m.marks, m.disk = ["anna"], {"anna": digest}, 0.001
    if renamed:
        copy = f"anna_{digest[:8]}"
        m.datasets, m.marks = ["anna", copy], {"anna": "older", copy: digest}
    done = world.run_to_end(world.create(after="leave")["id"])
    assert done["state"] == "done" and world.sent == []


@pytest.mark.parametrize("lost", [False, True])
def test_a_machine_that_stopped_after_the_download_is_not_said_to_hold_missing_files(world, lost):
    send = world.create(after="stop")
    assert to_after(world, send["id"])["step"] == "after"
    if lost:
        rec = world.mgr._run_of(world.mgr._raw(send["id"]))
        world.fleet.update_run(rec["key"], lambda r: r.update(pull_error="ssh", pulled_final=None))
    world.market.rows[1].update(STOPPED)  # by hand, or its watchdog
    result = world.run_to_end(send["id"])["result"]
    assert "before the last download" not in result and "already stopped" in result
    assert ("still on its disk" in result) is lost


# ---------------------------------------------------------------- rulz_market.py


def market(tmp_path, keys, posts):
    def opener(method, url, headers, data, timeout):
        if method == "POST":
            posts.append(json.loads(data))
            return 200, '{"success": true}'
        return 200, json.dumps(keys)

    ssh = tmp_path / "ssh"
    ssh.mkdir(exist_ok=True)
    (ssh / "id_ed25519.pub").write_text("ssh-ed25519 DEFAULT me@pc\n", encoding="utf-8")
    return mk.Market(home=tmp_path / "home", api=mk.Api(opener=opener, key="k"), ssh_dir=ssh, which=lambda n: "ssh")


@pytest.mark.parametrize("answer", [[], {"keys": []}, {"ssh_keys": []}, {"keys": None, "ssh_keys": []}])
def test_an_account_without_ssh_keys_gets_its_first(tmp_path, answer):
    posts = []
    m = market(tmp_path, answer, posts)
    assert m.ssh_key_state() == "not_on_account" and m.add_ssh_key() == {"added": True}
    assert posts == [{"ssh_key": "ssh-ed25519 DEFAULT me@pc"}]


def test_a_key_list_of_an_unknown_shape_is_still_an_error(tmp_path):
    with pytest.raises(MarketError, match="could not read"):
        market(tmp_path, {"what": 1}, []).ssh_key_state()


@pytest.mark.parametrize("image, tag, wanted", [
    ("vastai/pytorch:cuda-12.8.1-auto", "cuda-12.8.1-auto", "vastai/pytorch:cuda-12.8.1-auto"),
    ("vastai/pytorch", "cuda-12.8.1-auto", "vastai/pytorch:cuda-12.8.1-auto"),
    ("registry:5000/pytorch", "x", "registry:5000/pytorch:x"),
    ("vastai/pytorch", "", "vastai/pytorch")])
def test_the_offer_search_asks_for_an_image_with_one_tag(image, tag, wanted):
    body = mk.search_body({}, {"hash_id": "h", "image": image, "tag": tag})
    assert body["image_tag"] == {"eq": wanted}


def test_the_rent_check_wants_the_key_the_app_connects_with(tmp_path, monkeypatch):
    own = tmp_path / "vast"
    own.with_name("vast.pub").write_text("ssh-ed25519 OWN me@pc\n", encoding="utf-8")
    monkeypatch.setenv("RULZMUSIC_VAST_KEY", str(own))
    posts = []
    m = market(tmp_path, [{"public_key": "ssh-ed25519 DEFAULT me@pc"}], posts)
    assert m.ssh_key_state() == "not_on_account"  # ssh -i with the other key would never reach the machine
    with pytest.raises(MarketError, match="not on your vast.ai account"):
        m.reachable_before_rent()
    assert m.add_ssh_key() == {"added": True} and posts == [{"ssh_key": "ssh-ed25519 OWN me@pc"}]
    market(tmp_path, ["ssh-ed25519 OWN me@pc"], []).reachable_before_rent()
    own.with_name("vast.pub").unlink()  # nothing is known about that key: any key of this PC counts, as before
    (tmp_path / "ssh" / "id_rsa.pub").write_text("ssh-rsa OLD me@pc\n", encoding="utf-8")
    assert market(tmp_path, ["ssh-rsa OLD me@pc"], []).ssh_key_state() == "on_account"


def test_the_key_variable_may_start_with_a_tilde(tmp_path, monkeypatch):
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path))
    (tmp_path / "vast.pub").write_text("ssh-ed25519 OWN me@pc\n", encoding="utf-8")
    monkeypatch.setenv("RULZMUSIC_VAST_KEY", "~/vast")
    assert market(tmp_path, ["ssh-ed25519 OWN me@pc"], []).ssh_key_state() == "on_account"


# ---------------------------------------------------------------- download_models_music.sh


@needs_bash
def test_the_model_patterns_are_not_expanded_against_the_folder(tmp_path):
    bindir, here = tmp_path / "bin", tmp_path / "app"
    bindir.mkdir()
    here.mkdir()
    (here / "README.md").write_text("x", encoding="utf-8")
    asked = tmp_path / "asked"
    (bindir / "hf").write_text(f'#!/bin/bash\n[ "$2" = --help ] || printf "%s\\n" "$@" > "{asked.as_posix()}"\n',
                               encoding="utf-8", newline="\n")
    (bindir / "hf").chmod(0o755)
    env = dict(os.environ, PATH=f"{bindir.as_posix()}{os.pathsep}{os.environ['PATH']}",
               RULZMUSIC_MODEL_BUCKET="me/bucket", RULZMUSIC_MODEL_INCLUDE="*.md vae/*",
               RULZMUSIC_MODEL_DIR=(tmp_path / "models").as_posix(), WORKSPACE=(tmp_path / "ws").as_posix())
    done = subprocess.run([BASH, str(FOLDER / "download_models_music.sh")], capture_output=True, text=True, env=env,
                          cwd=here)
    assert done.returncode == 0, done.stderr
    assert asked.read_text(encoding="utf-8").split()[-4:] == ["--include", "*.md", "--include", "vae/*"]


# ---------------------------------------------------------------- a stop that waits, and other uses of the machine


def fails_beside_a_run(tmp_path, queued=False):
    """A send started machine 1 (stop after the run) and failed while another run was going there."""
    w = World(tmp_path)
    w.market.rows[1].update(STOPPED)
    send = w.create(start=True, after="stop")
    w.market.rows[1].update(RUNNING)
    w.until(lambda: w.mgr._raw(send["id"])["steps"]["reach"]["state"] == "done")
    m = w.machines["1"]
    m.run("somebody")
    if queued:
        w.fleet.enqueue("r2", w.config(), instance=1)
        w.fleet.queue_edit("pause")
    w.mgr._fail(send["id"], "boom")
    assert w.mgr._read()["pending_stops"]
    return w, m, send


def test_a_waiting_stop_leaves_the_machine_to_a_run_in_the_fleet_queue(tmp_path):
    w, m, _ = fails_beside_a_run(tmp_path, queued=True)
    m.finish()
    idle_on(w, 50)
    assert w.market.of("stop") == [] and w.mgr._read()["pending_stops"]
    entry, = w.fleet.read()["queue"]["waiting"]
    w.fleet.queue_edit("remove", entry["id"])
    idle_on(w, 50)
    assert w.market.of("stop") == [("stop", 1)]


@pytest.mark.parametrize("by_hand", [True, False])
def test_a_waiting_stop_is_over_once_the_machine_was_started_again_by_hand(tmp_path, by_hand):
    w, m, send = fails_beside_a_run(tmp_path)
    w.tick(60)
    m.finish()
    w.clock.t += 86400  # the app was closed meanwhile
    if by_hand:
        w.market.rows[1].update(RUNNING, started=w.clock.t - 3600)
    w.restart()
    idle_on(w, 50)
    assert w.market.of("stop") == ([] if by_hand else [("stop", 1)])
    assert not w.mgr._read()["pending_stops"] and "stop" not in w.mgr._raw(send["id"])["warnings"]


def test_a_machine_that_began_to_run_after_its_send_gave_up_is_still_stopped(tmp_path):
    w, _, send = failed_with_a_pending_stop(tmp_path)
    w.mgr._mut(send["id"], lambda x: x["steps"]["reach"].update(state="failed"))
    w.market.rows[500]["started"] = w.clock.t + 60
    idle_on(w, 50)
    assert w.market.of("stop") == [("stop", 500)]


def test_a_stop_taken_back_takes_its_warning_along(tmp_path):
    w, m, send = fails_beside_a_run(tmp_path)
    w.until(lambda: "stop" in w.mgr._raw(send["id"])["warnings"])
    m.finish()
    w.mgr.retry(send["id"])
    assert "stop" not in w.mgr._raw(send["id"])["warnings"]
