"""`caption` on a rented machine from its start to its end, and what can go wrong there (docs/workflow-steps.md in the suite
repository, "On a rented machine"). The machines are pretend ones; one scenario runs the real vast_runner.py."""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).with_name("caption_vast")))
import caption_kit as ck  # noqa: E402
import caption_world as cw  # noqa: E402
import test_jobs as tj  # noqa: E402

pytestmark = tj.win_only


# ---- from start to end -----------------------------------------------------------------------------------------------------
def s_normal(tmp):
    kinds = [("0001", "png"), ("0002", "jpg"), ("0003", "webp"), ("0004", "png"), ("0005", "jpg"), ("0006", "png"),
             ("0007", ("0007.svg", b"<svg/>")), ("0008", ("0008.png", b"not a picture")), ("0009", "webp"), ("0010", "png")]
    r = ck.Rented(tmp, kinds=kinds, leave_out=["0006"], captions={"0001": "mira_v1, smiling, in the garden"})
    r.w.bad, r.w.always_bad, r.w.fail, r.w.cut = {"0002"}, {"0003"}, {"0004"}, {"0009"}
    r.go()
    return r


def test_from_start_to_end(run):
    r = run["normal"].result()
    assert r.codes == [0], r.why()
    state = {i["id"]: i["state"] for i in r.result()["items"]}
    assert state == {"0001": "done", "0002": "done", "0003": "done", "0004": "left-out", "0005": "done", "0006": "left-out",
                     "0007": "left-out", "0008": "left-out", "0009": "done", "0010": "done"}
    assert r.caption("0001") == "mira_v1, smiling, in the garden"  # (the user's own words, never sent anywhere)
    assert r.caption("0002") == "mira_v1, A picture, number 0002, in answer 2."
    assert r.item("0003")["caption"]["problems"] and "cut off" in r.item("0009")["caption"]["problems"][0].lower()
    assert r.item("0004")["reason"] == "The model could not caption this picture."
    assert r.w.asked == {"0002": 2, "0003": 2, "0004": 1, "0005": 1, "0009": 2, "0010": 1}
    # one machine, one rent, and it is gone although the model could not caption one picture
    assert r.w.rents == 1 and r.w.deletes == 1 and not r.w.machines and r.folders() == []
    assert r.w.one().commands[-1] == "proof", "nothing is asked of the machine between the proof and the delete"
    rental = r.rental()
    assert rental["state"] == "deleted" and rental["label"].startswith("rulz-cap-") and rental["gpu"] == "RTX 4090"
    assert rental["pricePerHour"] == 0.5 and 0.1 < rental["diskPerDay"] < 0.2 and rental["mostTraffic"] == 0.5
    assert rental["timerEndsAt"] / 1000 == pytest.approx(r.w.one().deadline, abs=5)
    assert [e["state"] for e in r.events("rental")] == ["asked", "starting", "running", "deleted"]
    assert not (r.data / "vast_runs.json").exists(), "the window must not offer to end a workflow's machine"


def test_what_leaves_this_pc(run):
    r = run["normal"].result()
    m = r.w.one()
    assert m.body["env"] == {} and m.cap_s == 2 * 3600 + 1800 and m.again_s == 1800
    sent = json.dumps(m.body).encode() + b"\n".join(k.encode() + b"\n" + v for k, v in m.files.items())
    for secret in (*tj.SECRETS, cw.KEY, str(r.tmp), r.tmp.name, "0009.webp"):
        assert secret.encode() not in sent, secret
    assert not re.search(rb"(?<!0)0002[.]jpg", sent), "no name of a file on this PC (images/000002.jpg is the machine's own)"
    from PySide6.QtGui import QImage
    pictures = sorted(n for n in m.files if n.startswith("images/"))
    # (their names count the pictures of the step: a corrected one and those that cannot be read are not sent)
    assert pictures == [f"images/{n:06d}.jpg" for n in (2, 3, 4, 5, 8, 9)]
    img = QImage()
    assert img.loadFromData(m.files[pictures[0]], "JPG") and img.width() <= 512
    first, again = r.w.manifests
    assert len(first["ids"]) == 6 and len(again["ids"]) == 3 and set(again["ids"]) < set(first["ids"])
    assert set(first) == {"ids", "system", "user", "slots", "settings", "prompts"}


class Real(cw.World):
    kind = cw.RealMachine


def s_real_runner(tmp):
    """Two rounds with the real vast_runner.py: each in its own folder, both with the model server that already runs."""
    w = Real(tmp)
    w.server_port = ck.tj.rj.free_port()
    log = tmp / "asked.jsonl"
    env = {**os.environ, "PRETEND_LOG": str(log), "PRETEND_BAD": "0002", "PRETEND_ALWAYS_BAD": "0003", "PRETEND_FAIL": "0004"}
    server = subprocess.Popen([sys.executable, str(tj.PRETEND), "--port", str(w.server_port)], env=env, creationflags=0x08000000)
    try:
        for _ in range(400):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{w.server_port}/health", timeout=1).close()
                break
            except OSError:
                time.sleep(0.05)
        r = ck.Rented(tmp, 5, world=w)
        r.go()
    finally:
        server.kill()
        server.wait()
    r.requests = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    return r


def test_the_real_runner_in_both_rounds(run):
    r = run["real-runner"].result()
    assert r.codes == [0], r.why() + repr([x.stderr for x in r.w.one().runs])
    m = r.w.one()
    assert [x.returncode for x in m.runs] == [0, 0], [x.stderr for x in m.runs]
    n = {}
    for q in r.requests:
        n[q["id"]] = n.get(q["id"], 0) + 1
    assert n == {"0001": 1, "0002": 2, "0003": 2, "0004": 1, "0005": 1}
    assert len((m.dir / "results.jsonl").read_text().splitlines()) == 5
    assert len((m.dir / "r2" / "results.jsonl").read_text().splitlines()) == 2
    assert r.caption("0002").startswith("mira_v1, ID=0002") and r.item("0003")["caption"]["problems"]
    assert r.item("0004")["state"] == "left-out" and not r.w.machines
    assert all(q["temperature"] == 0.7 and q["max_tokens"] == 300 and q["thinking"] for q in r.requests)


# ---- the rent ---------------------------------------------------------------------------------------------------------------
def s_lost_found(tmp):
    r = ck.Rented(tmp)
    r.w.lose = "rented"
    r.go()
    return r


def test_an_unclear_rent_that_is_found(run):
    r = run["lost-found"].result()
    assert r.codes == [0], r.why()
    assert r.w.rents == 1 and len(r.job()["rentals"]) == 1 and not r.w.machines


def s_lost(tmp):
    """The rent's answer does not come, and no machine is there. Only the user's word ends the search."""
    r = ck.Rented(tmp)
    r.w.lose = "not"
    r.go()
    r.first = r.error(), r.rental()["state"], r.job()["state"]
    r.go()
    r.second = r.error(), r.w.rents
    r.end = ck.End(r, "delete", "end-1")
    r.end.go()
    r.dismiss = ck.End(r, "dismiss", "end-2")
    r.dismiss.go()
    r.go()
    return r


def test_an_unclear_rent_that_is_not_found(run):
    r = run["lost"].result()
    assert r.first == ("rental-unclear", "unclear", "asked"), r.why()
    assert r.second == ("rental-unclear", 1), "the rent is never sent a second time"
    assert r.end.codes == [2] and r.end.error() == "rental-unclear"
    assert r.dismiss.codes == [0] and r.dismiss.result()["summary"]["rentals"][0]["state"] == "none", r.dismiss.why()
    assert r.codes == [2, 2, 0], r.why()
    assert [x["state"] for x in r.job()["rentals"]] == ["none", "deleted"] and r.w.rents == 2


def s_killed_before_the_rent(tmp):
    """Ended by force between the record and the rent: nobody can know whether it was sent, so it is looked for only."""
    r = ck.Rented(tmp)
    r.go(("kill", "rent", 1, "before"))
    r.go()
    return r


def test_killed_right_before_the_rent(run):
    r = run["killed-before-the-rent"].result()
    assert r.codes == [9, 2] and r.error() == "rental-unclear" and r.w.rents == 0, r.why()


def s_refused(tmp):
    r = ck.Rented(tmp)
    r.w.refuse = 25
    r.go()
    return r


def test_more_refusals_than_places(run):
    r = run["refused"].result()
    assert r.codes == [0], r.why()
    assert r.w.rents == 26 and len(r.w.gone) == 1
    rentals = r.job()["rentals"]
    assert len(rentals) == 20 and [x["state"] for x in rentals] == ["none"] * 19 + ["deleted"]
    assert len({e["key"] for e in r.events("rental")}) == 26, "every rent has a key of its own"
    assert r.folders() == []


def s_no_offer(tmp):
    r = ck.Rented(tmp)
    r.w.offers = [cw.offer(1, gpu="RTX 3090"), cw.offer(2, num_gpus=2), cw.offer(3, price=0.81), cw.offer(4, storage_cost=None),
                  cw.offer(5, inet_down_cost=0.2), cw.offer(6, geolocation="Shanghai, CN"), cw.offer(7, disk_space=20),
                  cw.offer(8, duration=3600), cw.offer(9, machine_id=None), cw.offer(10, gpu_ram=8000)]
    began = r.w.t
    r.go()
    r.took = r.w.t - began
    return r


def test_no_offer(run):
    r = run["no-offer"].result()
    assert r.codes == [2] and r.error() == "no-offer" and r.events("error")[0]["retry"] is True, r.why()
    assert r.w.rents == 0 and 1800 <= r.took < 2000 and not r.events("rental")
    assert [e["level"] for e in r.events("note")] == ["waiting"] and "fits the approval yet" in r.notes()
    assert not (r.out / "job.json").exists()


def s_dear(tmp):
    r = ck.Rented(tmp, approval={"mostCost": 1.7})  # 0.5 * 2.5 h + 0.5 of traffic is 1.75
    began = r.w.t
    r.go()
    r.took = r.w.t - began
    return r


def test_over_the_limit_at_once(run):
    r = run["dear"].result()
    assert r.codes == [2] and r.error() == "over-limit", r.why()
    assert "$1.75" in r.message() and "$1.70" in r.message() and r.took < 30 and r.w.rents == 0


def s_ignored(tmp):
    r = ck.Rented(tmp)
    (tmp / "machines.json").write_text(json.dumps({"version": 1, "ignored": {"1100": {}}, "favorites": {"1102": {}}}),
                                       encoding="utf-8")
    r.w.offers = [cw.offer(100, 0.3), cw.offer(101, 0.5), cw.offer(102, 0.57), cw.offer(103, 0.4, machine_id=1100)]
    r.go()
    return r


def test_never_ignored_and_a_favorite_first(run):
    r = run["ignored"].result()
    assert r.codes == [0], r.why()
    assert [p for m, p in r.w.sent if m == "PUT" and "asks" in p] == ["/api/v0/asks/102/"]


def s_unreadable(tmp):
    r = ck.Rented(tmp, approval={"lookHours": 0.05})
    (tmp / "machines.json").write_text("{", encoding="utf-8")
    r.go()
    return r


def test_no_rent_without_the_ignored_list(run):
    r = run["unreadable"].result()
    assert r.codes == [2] and r.error() == "no-offer" and "ignored machines cannot be read" in r.message() and r.w.rents == 0


def s_contract(price):
    def scenario(tmp):
        r = ck.Rented(tmp)
        r.w.contract_price = price
        r.go()
        return r
    return scenario


def s_no_price(tmp):
    """vast.ai does not say what the machine costs: nothing is sent to it, however well it answers."""
    r = ck.Rented(tmp)
    r.w.contract_price = "?"
    r.go()
    return r


def test_no_price_in_the_contract(run):
    r = run["no-price"].result()
    assert r.codes == [2] and r.error() == "over-limit" and not r.w.machines, r.why()
    assert "poll" in r.w.names and not [n for n in r.w.names if n.startswith("put")]


def test_the_price_in_the_contract(run):
    r = run["contract-0.6"].result()
    assert r.codes == [0] and r.rental()["pricePerHour"] == 0.6, r.why()
    r = run["contract-0.9"].result()
    assert r.codes == [2] and r.error() == "over-limit" and not r.w.machines, r.why()
    assert "put upload.tar" not in r.w.names


def s_dearer_in_all(tmp):
    """Within the price per hour, but in all more than was free of the workflow's limit when it was rented."""
    r = ck.Rented(tmp, approval={"mostCost": 1.8})  # offered for 0.5 * 2.5 h + 0.5 of traffic = 1.75
    r.w.contract_price = 0.6
    r.go()
    return r


def test_the_price_in_the_contract_is_over_the_limit(run):
    r = run["dearer-in-all"].result()
    assert r.codes == [2] and r.error() == "over-limit" and "$2.00" in r.message() and "$1.80" in r.message(), r.why()
    assert not r.w.machines and not [n for n in r.w.names if n.startswith("put")]


def s_resumed_limit(price):
    """A Resume is given what is free beside its machine. That says nothing about the machine, which was counted before."""
    def scenario(tmp):
        r = ck.Rented(tmp, approval={"mostCost": 1.8})
        r.go(("kill", "note starting", 1, "after"))
        r.request["where"]["rental"]["mostCost"] = 0.05
        r.w.contract_price = price
        r.go()
        return r
    return scenario


def test_the_limit_a_machine_was_rented_under(run):
    r = run["resumed-0.51"].result()
    assert r.codes == [9, 0] and r.w.rents == 1 and not r.w.machines, r.why()  # 1.775 of 1.8
    r = run["resumed-0.6"].result()
    assert r.codes == [9, 2] and r.error() == "over-limit" and "$1.80" in r.message() and not r.w.machines, r.why()


# ---- a machine that is not as it should be -----------------------------------------------------------------------------------
def s_no_watchdog(tmp):
    r = ck.Rented(tmp)
    r.w.setup_machine = lambda m: setattr(m, "watchdog", False)
    r.go()
    return r


def test_no_watchdog(run):
    r = run["no-watchdog"].result()
    assert r.codes == [2] and r.error() == "failed" and not r.w.machines, r.why()
    assert not [n for n in r.w.names if n.startswith("put")], "nothing leaves this PC before the timer is known to run"
    assert r.job()["state"] == "ended" and r.rental()["state"] == "deleted"


def s_deaf(tmp):
    r = ck.Rented(tmp)
    r.w.setup_machine = lambda m: setattr(m, "deaf", True)
    r.go()
    return r


def s_never_starts(tmp):
    r = ck.Rented(tmp)
    r.w.never_starts = True
    r.go()
    return r


@pytest.mark.parametrize("name", ["deaf", "never-starts"])
def test_a_machine_that_never_answers(run, name):
    r = run[name].result()
    assert r.codes == [2] and r.error() == "failed", r.why()
    assert not r.w.machines and r.rental()["state"] == "deleted" and r.job()["state"] == "ended", "deleted without a click"
    assert r.w.t - cw.START < 3000


def s_goes_deaf(tmp):
    """It has pictures, and then never answers again: nothing can be proven, so it is stopped and not deleted."""
    r = ck.Rented(tmp, 4)
    r.w.when = [("poll results r1", 12, lambda m: setattr(m, "deaf", True))]
    r.go()
    return r


def test_a_machine_that_stops_answering(run):
    r = run["goes-deaf"].result()
    assert r.codes == [2] and r.error() == "failed" and "does not answer any more" in r.message(), r.why()
    assert r.w.one().actual == "stopped" and r.w.deletes == 0 and r.rental()["state"] == "stopped"
    assert "stopped, not deleted" in r.notes() and "per day" in r.notes()


def s_runner_dies(tmp):
    r = ck.Rented(tmp, 4)
    r.w.setup_machine = lambda m: setattr(m, "dead_after", None if r.w.gone else 2)
    r.go()
    r.first = r.error(), len(r.w.machines)
    r.go()
    return r


def test_the_runner_there_ends_without_a_word(run):
    r = run["runner-dies"].result()
    assert r.first == ("failed", 0) and r.codes == [2, 0], r.why()
    assert r.w.asked == {"0001": 1, "0002": 1, "0003": 1, "0004": 1} and r.w.rents == 2


def s_hours_over(tmp):
    r = ck.Rented(tmp, 4)
    r.w.setup_machine = lambda m: setattr(m, "stuck_after", None if r.w.gone else 2)
    r.go()
    r.first = r.error(), r.message(), len(r.w.machines), dict(r.w.asked), r.w.t - r.rental()["startedAt"] / 1000
    r.go()
    return r


def test_the_hours_are_over(run):
    r = run["hours-over"].result()
    code, message, left, asked, took = r.first
    assert code == "over-limit" and "2 hours" in message and left == 0, r.why()
    assert len(asked) == 2 and 7200 < took < 9000, "the work ends at the approved hours, the timer 30 minutes later"
    assert r.codes == [2, 0] and r.w.rents == 2 and set(r.w.asked.values()) == {1}


def s_most_fail(tmp):
    r = ck.Rented(tmp, 4)
    r.w.fail = {"0001", "0002", "0003"}
    r.go()
    r.first = r.error(), len(r.w.machines), r.w.rents
    r.w.fail = set()
    r.go()
    return r


def test_the_model_fails_on_most(run):
    """The machine is gone, and a Resume asks for these pictures again: a failure is not taken as an answer."""
    r = run["most-fail"].result()
    assert r.first == ("failed", 0, 1) and r.codes == [2, 0], r.why()
    assert [i["state"] for i in r.result()["items"]] == ["done"] * 4 and r.w.rents == 2


# ---- what the machine sends ----------------------------------------------------------------------------------------------------
GARBAGE = b"\n".join([
    b"not json", b"[1, 2]", bytes([255, 254, 0]), b"[" * 5000, b'{"id": 1, "content": "x"}', b'{"id": ["000001"], "content": "x"}',
    b'{"id": "000099", "content": "a picture it was never sent"}', b'{"id": "../../evil", "content": "x"}', b'{"content": "x"}',
    b'{"id": "0001", "content": "the name it has on this PC"}', b""])


def s_garbage(tmp):
    r = ck.Rented(tmp)
    r.w.setup_machine = lambda m: setattr(m, "garbage", GARBAGE)
    r.go()
    return r


def test_garbage_is_passed_over(run):
    r = run["garbage"].result()
    assert r.codes == [0], r.why()
    assert [r.caption(p) for p in ("0001", "0002", "0003")] == [
        f"mira_v1, A picture, number {p}, in answer 1." for p in ("0001", "0002", "0003")]
    assert not r.w.machines and sorted(p.name for p in r.out.iterdir()) == sorted([
        "0001.jpg", "0001.txt", "0002.webp", "0002.txt", "0003.png", "0003.txt", "items.jsonl", "job.json", "job.lock",
        "result.json"])


def s_too_much(data):
    def scenario(tmp):
        r = ck.Rented(tmp)
        r.w.setup_machine = lambda m: setattr(m, "garbage", data)
        r.go()
        return r
    return scenario


@pytest.mark.parametrize("name", ["too-many-lines", "endless-line"])
def test_far_more_than_captions(run, name):
    r = run[name].result()
    assert r.codes == [2] and r.error() == "failed" and "far more than captions" in r.message(), r.why()
    # what is on it cannot be compared, so it is stopped and not deleted
    assert r.rental()["state"] == "stopped" and r.w.one().actual == "stopped" and "stopped, not deleted" in r.notes()
    assert sum(p.stat().st_size for p in r.folder().iterdir()) < 6_000_000


def s_long_caption(tmp):
    r = ck.Rented(tmp)
    line = json.dumps({"id": "000002", "content": "word " * 60_000, "finish_reason": "stop", "error": None}).encode() + b"\n"
    r.w.setup_machine = lambda m: setattr(m, "garbage", line)
    r.go()
    return r


def test_a_caption_of_300_kb(run):
    r = run["long-caption"].result()
    assert r.codes == [0], r.why()
    assert r.item("0002")["state"] == "left-out" and r.item("0001")["state"] == r.item("0003")["state"] == "done"


# ---- the proof before the delete -------------------------------------------------------------------------------------------------
def s_cut_tail(tmp):
    r = ck.Rented(tmp)
    r.w.when = [("halt", 1, lambda m: m.files.update({"results.jsonl": m.files["results.jsonl"] + b'{"id": "0000'}))]
    r.go()
    return r


def test_a_cut_off_last_line_is_no_result(run):
    r = run["cut-tail"].result()
    assert r.codes == [0] and not r.w.machines, r.why()


def s_behind(name, data):
    def scenario(tmp):
        r = ck.Rented(tmp)
        r.w.when = [("proof", 1, lambda m: m.files.update({name: m.files.get(name, b"") + data}))]
        r.go()
        r.first = r.error(), r.events("error") and r.message(), r.rental()["state"], r.job()["state"], r.w.one().actual
        r.end = ck.End(r, "delete", "end-1")  # as the runner does right after: it is stopped, so it cannot prove anything
        r.end.go()
        r.after = len(r.w.machines)
        r.w.one().restart()
        r.go()
        return r
    return scenario


@pytest.mark.parametrize("name, missing", [("behind", "results-1.jsonl"), ("extra-file", "other.jsonl")])
def test_not_everything_is_here(run, name, missing):
    r = run[name].result()
    code, message, state, job, actual = r.first
    assert code == "files-missing" and missing in message and "per day" in message, r.why()
    assert (state, job, actual) == ("stopped", "ended", "stopped"), "never deleted while something is not here"
    assert r.end.codes == [0] and r.after == 1, r.end.why()
    assert r.end.result()["summary"]["rentals"][0] == {"key": r.rental()["key"], "state": "stopped", "missing": ["results-1.jsonl"]}
    # the user starts it again and resumes: its last results are fetched, then it is deleted; no other machine is rented
    assert r.codes == [2, 0] and r.w.rents == 1, r.why()
    if name == "behind":
        assert not r.w.machines and r.rental()["state"] == "deleted"
    else:
        assert r.w.one().actual == "stopped" and r.rental()["state"] == "stopped"


def s_hangs_up(tmp):
    """Now and then the connection drops: before a command, and after one that did its work."""
    r = ck.Rented(tmp, 4)
    r.w.bad = {"0002"}
    jr = cw.jr

    def done_but_lost(command):
        def act(m):
            m.ssh(command)
            return "lose"
        return act
    r.w.when = [("setup", 1, done_but_lost(jr.SETUP)), ("unpack ", 1, done_but_lost(jr.unpack(jr.Round(1, "first", {})))),
                ("put upload.tar", 1, lambda m: "lose"), ("poll results r1", 3, lambda m: "lose"), ("halt", 1, lambda m: "lose"),
                ("unpack r2", 1, done_but_lost(jr.unpack(jr.Round(2, "again", {})))), ("proof", 1, lambda m: "lose")]
    r.go()
    return r


def test_dropped_connections(run):
    r = run["hangs-up"].result()
    assert r.codes == [0] and not r.w.machines and r.w.rents == 1, r.why()
    assert r.w.asked == {"0001": 1, "0002": 2, "0003": 1, "0004": 1}


SCENARIOS = {
    "normal": s_normal, "real-runner": s_real_runner, "lost-found": s_lost_found, "lost": s_lost, "refused": s_refused,
    "killed-before-the-rent": s_killed_before_the_rent, "goes-deaf": s_goes_deaf,
    "no-offer": s_no_offer, "dear": s_dear, "ignored": s_ignored, "unreadable": s_unreadable, "contract-0.6": s_contract(0.6),
    "dearer-in-all": s_dearer_in_all, "resumed-0.51": s_resumed_limit(0.51), "resumed-0.6": s_resumed_limit(0.6),
    "contract-0.9": s_contract(0.9), "no-price": s_no_price, "no-watchdog": s_no_watchdog, "deaf": s_deaf, "never-starts": s_never_starts,
    "runner-dies": s_runner_dies, "hours-over": s_hours_over, "most-fail": s_most_fail, "garbage": s_garbage,
    "too-many-lines": s_too_much(b'{"id": "000099"}\n' * 300_000), "endless-line": s_too_much(b"x" * 3_000_000),
    "long-caption": s_long_caption, "cut-tail": s_cut_tail,
    "behind": s_behind("results.jsonl", b'{"id": "000001", "content": "one more"}\n'),
    "extra-file": s_behind("other.jsonl", b"{}\n"), "hangs-up": s_hangs_up,
}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return ck.side_by_side(SCENARIOS, tmp_path_factory)
