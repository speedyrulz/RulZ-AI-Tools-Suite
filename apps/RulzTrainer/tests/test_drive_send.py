"""What happens to a rented machine whose files went to Google Drive (scripts/vast/rulz_send.py,
docs/fleet-drive-contract.md section 5): it is destroyed only when every file is proven to be on this PC or in Google
Drive, and any doubt ends in a wait or a stop. The machine, Google and vast.ai are those of test_drive_fleet.py and
test_vast_send.py: nothing here opens a connection to another computer."""
import os
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))
sys.path.insert(0, str(REPO / "tests"))

import rulz_drive as rd  # noqa: E402
import rulz_fleet as rf  # noqa: E402
import rulz_send as rs  # noqa: E402
import test_drive_fleet as td  # noqa: E402
import test_vast_flow as tf  # noqa: E402
import test_vast_send as ts  # noqa: E402
from test_drive_agent import at_once  # noqa: E402,F401
from test_drive_fleet import sign_in_of_the_test  # noqa: E402,F401
from test_drive_google import SECRETS, connected, google, only_this_pc  # noqa: E402,F401

HOUR = 3600
LORA, OTHER = "t1/t1_000100.safetensors", "t1/t1_000050.safetensors"


@pytest.fixture
def world(tmp_path, monkeypatch, google, at_once):  # noqa: F811
    w = td.World(tmp_path, monkeypatch, google, ids=())
    w.machines["500"] = w.machine = td.Machine(500, w.box)
    monkeypatch.chdir(w.box)
    return w


def begin(w, after="destroy", rules=None, **to):
    """A send whose run goes on the rented machine 500, with two LoRAs made."""
    w.fleet.set_download({"loras": "end", "states": "off", **(rules or {})}, to=to or {"loras": "drive"})
    send = w.create(instance=None, rent={"offer": ts.offer()}, after=after)
    w.market.rows[500].update(status="running", actual_status="running")
    w.until(lambda: w.view(send["id"])["step"] == "run" and w.view(send["id"])["run"])
    w.machine.put(LORA, b"the last lora")
    w.machine.put(OTHER, b"an earlier one")
    return send["id"]


def saved(w, sid):
    """The run ends and its files are saved; the after-run action is next."""
    w.finish_runs()
    w.until(lambda: w.view(sid)["step"] == "after")
    return w.fleet.runs()[0]


def fid(w, path=LORA):
    return w.fleet.runs()[0]["drive_files"][path]["id"]


def here(w, path):
    return (w.fleet.pull_folder(w.fleet.runs()[0]).parent / path).exists()


def fetched(w):
    """What came to this PC after the ordinary downloads."""
    return [f for files in w.moved for f in files if f.endswith((".safetensors", ".pt"))]


def ended(w, sid):
    done = w.run_to_end(sid, limit=400)
    assert done["state"] == "done", done
    return done


def kept(w, sid):
    """Stopped, not destroyed; the send's result."""
    done = ended(w, sid)
    assert not w.market.of("destroy") and w.market.of("stop") == [("stop", 500)], done["result"]
    return done["result"]


def destroyed(w, sid):
    done = ended(w, sid)
    assert w.market.of("destroy") == [("destroy", 500, True)] and not w.market.of("stop"), done["result"]
    return done["result"]


# ---------------------------------------------------------------- without Google Drive


def test_a_machine_whose_files_all_come_here_is_destroyed_without_a_thought_of_drive(tmp_path, monkeypatch):
    def reached(*a, **k):
        raise AssertionError("the Fleet reached for Google Drive")

    monkeypatch.setattr(rd, "Drive", reached)
    w, send = ts.rented_world(tmp_path)
    pulls, real = [], w.fleet.pull_now
    monkeypatch.setattr(w.fleet, "pull_now", lambda *a, **k: pulls.append((a[1:], k)) or real(*a, **k))
    w.until(lambda: w.view(send["id"])["run"])
    name = w.fleet.runs()[0]["job"]
    w.machines["500"].tree[name] = [("extra.bin", 7)]  # one no download asked for: the check fetches the tree
    assert w.run_to_end(send["id"])["state"] == "done" and w.market.of("destroy") == [("destroy", 500, True)]
    assert [p for p in pulls if p[0] == (["tree"],)] == [((["tree"],), {})]
    assert w.fleet._drive is None
    for path in [w.tmp / "sends.json", *(w.tmp / "fleet").rglob("*")]:
        if path.is_file():
            assert "drive" not in path.read_text(errors="replace") and "download_to" not in path.read_text(
                errors="replace"), path


# ---------------------------------------------------------------- proven


def test_files_that_google_has_are_enough_for_a_destroy(world):
    sid = begin(world)
    saved(world, sid)
    result = destroyed(world, sid)
    assert "Not in Google Drive" not in result and not fetched(world) and not here(world, LORA)
    assert here(world, "t1/status.json") and not world.said("drive_fell_back")
    assert len(world.there()) == 2


def test_the_checks_are_made_again_when_the_countdown_is_over(world):
    sid = begin(world)
    saved(world, sid)
    world.until(lambda: world.view(sid)["countdown"])
    assert not world.market.of("destroy") and not fetched(world)
    world.google.files[fid(world)]["trashed"] = True  # in the last three minutes
    destroyed(world, sid)
    assert fetched(world) == [LORA] and here(world, LORA)
    assert [e["names"] for e in world.said("drive_fell_back")] == [[LORA]]


def gone(w):
    w.google.delete(fid(w))


def trashed(w):
    w.google.files[fid(w)]["trashed"] = True


def renamed(w):
    w.google.files[fid(w)]["name"] = "other"


def other_bytes_in_drive(w):
    w.google.files[fid(w)]["data"] = b"THE LAST LORA"


def other_bytes_on_the_machine(w):
    w.machine.put(LORA, b"THE LAST LORA")


def longer_on_the_machine(w):
    w.machine.put(LORA, b"the last lora, and more")


def never_sent(w):
    w.fleet.update_run(w.fleet.runs()[0]["key"], lambda r: r["drive_files"].pop(LORA))


@pytest.mark.parametrize("what", [gone, trashed, renamed, other_bytes_in_drive, other_bytes_on_the_machine,
                                  longer_on_the_machine, never_sent])
def test_only_the_file_that_is_not_proven_is_fetched(world, what):
    sid = begin(world)
    saved(world, sid)
    what(world)
    result = destroyed(world, sid)
    assert fetched(world) == [LORA] and here(world, LORA) and not here(world, OTHER)
    copy = world.fleet.pull_folder(world.fleet.runs()[0]).parent / LORA
    assert copy.read_bytes() == (world.box / "output" / LORA).read_bytes()
    event, = world.said("drive_fell_back")
    assert (event["instance"], event["job"], event["files"], event["names"]) == (500, "t1", 1, [LORA])
    assert LORA in result and "Not in Google Drive" in result and "saved on this PC" in result


@pytest.mark.parametrize("fetch", ["raises", "brings nothing"])
def test_a_file_that_cannot_be_fetched_either_keeps_the_machine(world, fetch):
    sid = begin(world)
    saved(world, sid)
    gone(world)

    def broken(target, base, files, dest):
        if fetch == "raises":
            raise OSError("dropped")
        return list(files)
    world.fleet.fetch = broken
    result = kept(world, sid)
    assert "neither here nor proven" in result and LORA in result and not world.said("drive_fell_back")


@pytest.mark.parametrize("after", ["destroy", "stop"])
def test_no_secret_and_no_address_is_in_what_a_send_keeps(world, after, capfd, caplog):
    sid, held = begin(world, after=after, rules={"states": "end"}, loras="drive", states="drive"), {}
    td.state(types_of(world), 100, job="t1")

    def lie(sent, answer):  # it repeats the address wherever it can
        held.update(sent)
        return {**answer, "state": "refused", "reason": sent["address"], "error": sent["address"]}
    world.machine.lie["drive-put"] = lie
    world.google.put = lambda h, parts, query: world.google.error(h, 400, "badRequest")
    result = ended(world, sid)["result"]
    assert "SESSIONVALUE" in held["address"] and "Not in Google Drive" in result and world.said("drive_failed")
    out = capfd.readouterr()
    files = [p for p in (world.tmp / "sends.json", *(world.tmp / "fleet").rglob("*")) if p.is_file()]
    assert files[0].name == "sends.json"
    for text in (*(p.read_text(errors="replace") for p in files), str(world.view(sid)), out.out, out.err, caplog.text):
        assert not any(s in text for s in SECRETS) and "upload_id" not in text


def test_a_file_nobody_asked_for_comes_here_without_a_word_as_it_always_did(world):
    sid = begin(world)
    saved(world, sid)
    world.machine.put("t1/notes.bin", b"notes")
    result = destroyed(world, sid)
    assert here(world, "t1/notes.bin") and not fetched(world)
    assert not world.said("drive_fell_back") and "Not in Google Drive" not in result


@pytest.mark.parametrize("command", ["jobs", "files"])
def test_an_instance_that_refuses_a_command_of_the_check_is_stopped_at_once(world, command):
    sid = begin(world)
    saved(world, sid)
    real, since = world.machine.answer, world.clock.t
    world.machine.answer = lambda args, config: (1, b"", b"[refused] no") if args[0] == command else real(args, config)
    assert "not destroyed" in kept(world, sid) and world.clock.t - since < 900


@pytest.mark.parametrize("lie", ["missing", "changed", "short"])
def test_an_instance_that_cannot_show_a_file_proves_nothing(world, lie):
    sid = begin(world)
    saved(world, sid)

    def answer(sent, real):
        if lie == "short":
            return {"files": []}
        return {"files": [], "missing": [], "changed": [], lie: sent["paths"]}
    world.machine.lie["drive-hash"] = answer
    if lie in ("missing", "changed"):  # both files are then fetched
        destroyed(world, sid)
        assert sorted(fetched(world)) == [OTHER, LORA]
    else:
        assert "not destroyed" in kept(world, sid)


# ---------------------------------------------------------------- Google that cannot be asked


def test_a_destroy_waits_an_hour_for_google_and_then_becomes_a_stop(world):
    sid = begin(world)
    saved(world, sid)
    world.google.token_error = (400, "invalid_grant")
    world.drive._access = None
    since = world.clock.t
    for _ in range(20):
        world.tick(60)
    assert world.view(sid)["state"] != "done" and not world.market.of("stop")
    note = world.view(sid)["steps"][-1]["text"]
    assert "Google Drive cannot say" in note and world.view(sid)["countdown"] is None
    world.restart()  # the hour goes on in another program
    result = kept(world, sid)
    assert HOUR <= world.clock.t - since < HOUR + 600
    assert "Google Drive could not say for an hour" in result and not fetched(world)


def test_google_that_comes_back_in_time_lets_the_destroy_go_on(world):
    sid = begin(world)
    saved(world, sid)
    world.google.token_error = (400, "invalid_grant")
    world.drive._access = None
    for _ in range(20):
        world.tick(60)
    world.google.token_error = None
    connected(world.google, rd.CONFIG)
    destroyed(world, sid)
    assert not fetched(world)


def test_google_that_never_took_anything_gets_one_hour_and_not_two(world):
    sid = begin(world)
    world.google.token_error = (400, "invalid_grant")
    world.finish_runs()
    since = world.clock.t
    world.until(lambda: "saving the run's files to Google Drive (waiting" in str(world.view(sid)["steps"]))
    assert world.view(sid)["step"] == "download" and not world.market.of("stop")
    ended(world, sid)
    assert world.clock.t - since < HOUR + 900 and len(world.said("drive_waiting")) == 1
    # nothing of it was ever on record there, so there is nothing to ask Google: the files came here, and it says so
    assert world.market.of("destroy") and sorted(fetched(world)) == [OTHER, LORA]
    assert world.said("drive_fell_back")[0]["files"] == 2


def test_a_full_drive_ends_in_a_copy_here_after_its_hour(world):
    sid = begin(world)
    world.google.quota = {"limit": "10", "usage": "9"}
    world.google.put = lambda h, parts, query: world.google.error(h, 403, "storageQuotaExceeded")
    result = destroyed(world, sid)
    assert sorted(fetched(world)) == [OTHER, LORA] and LORA in result
    assert world.said("drive_waiting") and world.said("drive_fell_back")


# ---------------------------------------------------------------- stop, and what goes on meanwhile


def test_a_stop_waits_for_the_upload_and_names_what_is_not_there(world):
    sid = begin(world, after="stop")
    world.google.put = lambda h, parts, query: world.google.error(h, 400, "badRequest")
    result = kept(world, sid)
    assert world.said("drive_failed") and f"Not in Google Drive: {OTHER}, {LORA}" in result and not fetched(world)


def test_an_upload_the_machine_shows_holds_a_stop_and_a_destroy_back(world):
    sid = begin(world)
    saved(world, sid)
    world.machine.uploads = 1
    for _ in range(20):
        world.tick()
    assert not world.market.of("destroy") and "a download of it is going" in str(world.view(sid)["steps"])
    assert world.mgr._stop_verdict(500) == ("leave", "A file of the instance is being saved to Google Drive")
    world.machine.uploads = 0
    destroyed(world, sid)


# ---------------------------------------------------------------- the training state


def with_state(w, step=100):
    sid = begin(w, rules={"states": "end"}, loras="drive", states="drive")
    td.state(types_of(w), step, job="t1")
    rec = saved(w, sid)
    assert rec["drive_states_final"] and not rec.get("states_final")
    return sid


def types_of(w):
    """td.state() puts files on world.m; here that is machine 500."""
    w.machines["1"] = w.machine
    return w


def test_a_state_that_google_has_is_enough(world):
    sid = with_state(world)
    destroyed(world, sid)
    assert not fetched(world) and len(world.there()) == 4


@pytest.mark.parametrize("what", ["deleted in Drive", "a newer one on the machine"])
def test_a_state_that_is_not_proven_comes_here(world, what):
    sid = with_state(world)
    if what == "deleted in Drive":
        world.google.delete(world.fleet.runs()[0]["drive_states"][0]["files"]["t1/state_000100/train_state.pt"]["id"])
    else:
        td.state(world, 200, b"newer", job="t1")
    result = destroyed(world, sid)
    step = 100 if what == "deleted in Drive" else 200
    rec = world.fleet.runs()[0]
    assert rec["states_final"] and [s["step"] for s in rec["states_pulled"]] == [step]
    assert here(world, f"t1/state_{step:06d}/train_state.pt") and not here(world, LORA)
    assert world.said("drive_fell_back")[0]["names"] == ["the newest training state"]
    assert "the newest training state (saved on this PC)" in result


def test_a_state_the_machine_no_longer_lists_keeps_it(world):
    sid = with_state(world)
    shutil.rmtree(world.box / "output" / "t1" / "state_000100")
    result = kept(world, sid)
    assert "training state" in result and not world.said("drive_fell_back")
    assert "1/t1/state" not in result and any("state_000100" in p for p in world.there())


def test_an_older_state_on_the_machine_keeps_it(world):
    sid = with_state(world)
    shutil.rmtree(world.box / "output" / "t1" / "state_000100")
    td.state(world, 50, job="t1")
    assert "training state" in kept(world, sid)


def test_a_state_that_never_got_to_drive_comes_here(world):
    sid = begin(world, rules={"states": "end"}, states="drive")
    td.state(types_of(world), 100, job="t1")
    world.google.put = lambda h, parts, query: world.google.error(h, 400, "badRequest")
    destroyed(world, sid)
    rec = world.fleet.runs()[0]
    assert rec["states_final"] and here(world, "t1/state_000100/lora.safetensors") and not rec.get("drive_states")


# ---------------------------------------------------------------- a workflow's machine


def test_a_workflow_s_run_stays_on_this_pc_whatever_the_rules_say(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "FakeRemote", tf.FlowRemote)
    w = tf.FlowWorld(tmp_path)
    with w.fleet.edit() as st:
        st["settings"]["download_to"] = {"loras": "drive", "states": "both"}
    sid = w.send(then="delete")
    w.until(lambda: w.view(sid)["run"])
    rec = w.fleet.runs()[0]
    assert rec["download_to"] == dict.fromkeys(rf.DRIVE_KINDS, "pc") == rs.ALL_HERE
    w.fleet.update_run(rec["key"], lambda r: r.pop("download_to"))  # queued by a program of an older version
    w.tick()
    assert w.fleet.runs()[0]["download_to"] == rs.ALL_HERE
    assert w.run_to_end(sid)["state"] == "done"
    assert not [k for k in w.fleet.runs()[0] if k.startswith("drive")]


def test_a_run_of_a_send_made_by_hand_follows_the_rules(world):
    begin(world)
    assert "download_to" not in world.fleet.runs()[0] and os.environ["RULZ_VAST_HOME"]


# ---------------------------------------------------------------- found by the reviews


def test_google_that_answered_again_gets_a_new_hour(world):
    sid = begin(world)
    saved(world, sid)
    world.mgr._mut(sid, lambda x: x.update(drive_since=world.clock.t - 2 * HOUR))  # it was away once, long ago
    destroyed(world, sid)
    assert "drive_since" not in world.mgr._raw(sid)  # the check just before the destroy asked Google


def test_a_run_that_the_check_did_not_see_is_checked_too(world):
    sid = begin(world)
    saved(world, sid)
    world.until(lambda: world.view(sid)["countdown"])
    seen = world.mgr._raw(sid)["dcheck"]
    assert seen["keys"] == [r["key"] for r in world.fleet.runs()]
    world.mgr._mut(sid, lambda x: x.update(dcheck={**seen, "keys": [], "at": world.clock.t + 10 ** 6}))
    destroyed(world, sid)
    assert world.mgr._raw(sid)["dcheck"]["keys"] == seen["keys"]  # made again, for every run there is now


def test_files_proven_after_an_upload_was_given_up_are_not_called_missing(world):
    sid = begin(world)
    key = saved(world, sid)["key"]
    world.fleet.update_run(key, lambda r: (r.pop("drive_done"), r.update(
        drive_missing={"count": 1, "names": [LORA]}, drive_error="Google had a bad day.")))
    assert "Not in Google Drive" not in destroyed(world, sid) and not fetched(world)
