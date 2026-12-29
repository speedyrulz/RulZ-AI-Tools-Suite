"""`caption` on a rented machine whose download is far too slow: it is ended and another one is rented (docs/workflow-steps.md in
the suite repository, "On a rented machine"). The machines are pretend ones; a machine's `rate` is what it really downloads."""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).with_name("caption_vast")))
import caption_kit as ck  # noqa: E402
import caption_world as cw  # noqa: E402
import test_jobs as tj  # noqa: E402

from captioner import jobs_rent as jr  # noqa: E402
from captioner import jobs_vast as jv  # noqa: E402

SLOW = 1e6  # bytes per second
make, states, made, get, all_there = ck.with_rates, ck.states, ck.made, ck.get, ck.all_there


def progress(r):
    return [e["text"] for e in r.events("progress")]


def s_slow_then_fine(tmp):
    r = make(tmp, SLOW)
    r.go()
    return r


def s_slow_three_times(tmp):
    r = make(tmp, SLOW, SLOW, SLOW)
    r.go()
    r.first = {"error": r.events("error")[-1], "states": states(r), "machines": len(r.w.machines), "rents": r.w.rents, "notes": r.notes(),
               "list": json.loads((r.out / ".work" / jr.SLOW_NOTE).read_text(encoding="utf-8"))}
    r.go()
    return r


def s_rate(rate):
    def scenario(tmp):
        r = make(tmp, rate)
        r.go()
        return r
    return scenario


def s_pauses(tmp):
    r = make(tmp, 15e6)
    first = r.w.setup_machine

    def set_up(m):
        first(m)
        m.pauses = {"llama.tgz": 150, "cudart-llama.tgz": 100, "model.gguf": 90}
    r.w.setup_machine = set_up
    r.go()
    return r


def s_breaks(name):
    def scenario(tmp):
        r = make(tmp)
        r.w.setup_machine = lambda m: setattr(m, "breaks", None if m.id > 556 else name)
        r.go()
        return r
    return scenario


def s_broken_and_killed(tmp):
    """The download failed before the pictures were sent: a Resume finds a machine that never got one."""
    r = make(tmp)
    r.w.setup_machine = lambda m: setattr(m, "breaks", None if m.id > 556 else "llama.tgz")
    r.go(("kill", "setup", 1, "after"))
    r.go()
    return r


def s_money(most):
    def scenario(tmp):
        r = make(tmp, SLOW, mostCost=most)
        r.go(("kill", "note starting", 2, "after"))
        r.most = json.loads((r.folder() / "rental.json").read_text(encoding="utf-8")) if len(r.job()["rentals"]) == 2 else None
        if r.codes == [9]:
            r.go()
        return r
    return scenario


def s_no_offer_for_the_rest(tmp):
    """With what is left no machine could be paid, whatever it costs: that is not looked for until lookHours are over."""
    r = make(tmp, SLOW, mostCost=2.76, mostTraffic=1.5)
    r.w.when = [("halt", 1, lambda m: r.w.offers.clear())]
    r.go()
    return r


def s_same_host(tmp):
    r = make(tmp, SLOW)
    r.w.offers[1]["host_id"] = r.w.offers[0]["host_id"]
    r.go()
    return r


def s_only_that_host(tmp):
    r = make(tmp, SLOW, offers=2, lookHours=0.1)
    r.w.offers[1]["host_id"] = r.w.offers[0]["host_id"]
    r.go()
    return r


def s_unknown_host(tmp):
    r = make(tmp, SLOW)
    for o in r.w.offers:
        del o["host_id"]
    r.go()
    return r


def s_list_unreadable(tmp):
    r = make(tmp, SLOW)
    r.go(("kill", "slow-list", 1, "after"))
    (r.out / ".work" / jr.SLOW_NOTE).write_bytes(b"{\"machines\": 7")
    r.go()
    return r


def s_no_answer_for_a_while(tmp):
    """It is fast, but this PC does not reach it from minute 1 to minute 16. (Its line has only 9 MB/s to go on with.)"""
    r = make(tmp, 16e6)
    r.w.when = [("poll results r1", n, lambda m: "lose") for n in range(3, 40)]
    r.go()
    return r


def s_sizes_unreadable(tmp):
    r = make(tmp)
    r.w.setup_machine = lambda m: m.__dict__.update(rate=8e6, sizes=b"@Z model.gguf many\n@Q 1\n@E\n")
    r.go()
    return r


def s_sizes_unreadable_to_the_end(tmp):
    r = make(tmp, hours=1)
    r.w.setup_machine = lambda m: m.__dict__.update(rate=0.0, sizes=b"")
    r.go()
    return r


def s_not_deleted(tmp):
    r = make(tmp, SLOW)
    r.w.no_delete = True
    r.go()
    return r


def s_not_ended(tmp):
    """vast.ai is down from the moment the machine was told to end its work."""
    r = make(tmp, SLOW)
    r.w.when = [("halt", 1, lambda m: setattr(r.w, "down", True))]
    r.go()
    r.first = {"codes": list(r.codes), "error": r.error(), "rents": r.w.rents, "tried": r.w.deletes > 0, "job": r.job()["state"]}
    r.w.down = False
    r.go()
    return r


def s_not_proven(tmp):
    r = make(tmp, SLOW)
    r.w.when = [("halt", 1, lambda m: setattr(m, "deaf", True))]
    r.go()
    return r


def s_full(tmp):
    r = make(tmp, SLOW)
    r.cfg["full"] = ["folder", "journal", "job", "step"]
    r.go(("full", "slow-list", 1, "before"))
    r.first = {"error": r.error(), "rents": r.w.rents, "running": len(r.w.running())}
    r.go()
    return r


SCENARIOS = {
    "slow-then-fine": s_slow_then_fine, "slow-three-times": s_slow_three_times, "just-fast-enough": s_rate(10.5e6), "just-too-slow": s_rate(9e6),
    "stands-still": s_rate(0.0), "pauses": s_pauses, "llama-breaks": s_breaks("llama.tgz"), "model-breaks": s_breaks("model.gguf"),
    "broken-and-killed": s_broken_and_killed, "no-money": s_money(2.2), "money-for-one-more": s_money(2.6), "no-money-at-all": s_no_offer_for_the_rest,
    "same-host": s_same_host, "only-that-host": s_only_that_host, "unknown-host": s_unknown_host, "list-unreadable": s_list_unreadable,
    "no-answer-for-a-while": s_no_answer_for_a_while, "sizes-unreadable": s_sizes_unreadable, "sizes-never": s_sizes_unreadable_to_the_end,
    "not-deleted": s_not_deleted, "not-ended": s_not_ended, "not-proven": s_not_proven, "full": s_full,
}


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    return ck.side_by_side(SCENARIOS, tmp_path_factory, workers=12) if os.name == "nt" else {}


@tj.win_only
def test_a_slow_machine_is_replaced(ran):
    r = get(ran, "slow-then-fine")
    assert r.codes == [0], r.why()
    all_there(r)
    slow, fine = made(r)
    assert [m.id for m in r.w.gone.values()] == [slow.id, fine.id] and not r.w.machines
    assert states(r) == ["deleted", "deleted"] and r.rental(0)["key"] != r.rental(1)["key"] and r.job()["state"] == "ended"
    assert 300 <= slow.ended - slow.began < 780  # (five minutes of one file, a second look, the proof and the delete)
    assert fine.born >= slow.ended
    said = [e for e in r.events("note") if e["level"] == "warning"]
    assert [e["message"] for e in said] == ["Machine 1100 on vast.ai downloaded the model at only 1.0 MB/s. It is deleted. Put it on the list of "
                                            "ignored machines if no app should rent it again."]
    texts = progress(r)
    assert "The rented machine downloads the model" in "\n".join(texts)
    assert any(re.fullmatch(r"The rented machine downloads the model: 0\.[0-9] of 11\.4 GB", t) for t in texts), texts
    left = re.compile(r"The rented machine downloads the model: 0\.[0-9] of 11\.4 GB, about 1[89][0-9] minutes left")
    assert any(left.fullmatch(t) for t in texts), texts
    assert r.folders() == []


@tj.win_only
def test_three_slow_ones_are_enough(ran):
    r = get(ran, "slow-three-times")
    assert r.codes == [2, 0], r.why()
    e = r.first["error"]
    assert (e["code"], e["retry"]) == ("failed", True) and "3 rented machines" in e["message"]
    assert r.first["states"] == ["deleted"] * 3 and r.first["machines"] == 0 and r.first["rents"] == 3
    assert all(f"Machine {n} on vast.ai" in r.first["notes"] for n in (1100, 1101, 1102))
    assert [(x["machine"], x["host"]) for x in r.first["list"]["machines"]] == [(1100, 5100), (1101, 5101), (1102, 5102)]
    # the Resume takes the only one that is left, though the others are cheaper
    assert r.w.rents == 4 and made(r)[3].price == 0.53
    all_there(r)


@tj.win_only
@pytest.mark.parametrize("name", ["just-fast-enough", "pauses", "no-answer-for-a-while", "sizes-unreadable"])
def test_a_machine_that_is_fast_enough_or_not_known_is_kept(ran, name):
    r = get(ran, name)
    assert r.codes == [0] and r.w.rents == 1, r.why()
    all_there(r)
    if name == "sizes-unreadable":
        assert not [t for t in progress(r) if "GB" in t] and made(r)[0].loaded - made(r)[0].began > 1171


@tj.win_only
def test_sizes_that_never_come_leave_it_to_the_approved_hours(ran):
    r = get(ran, "sizes-never")
    assert r.codes == [2] and r.error() == "over-limit" and r.w.rents == 1 and not r.w.machines, r.why()


@tj.win_only
@pytest.mark.parametrize("name, speed", [("just-too-slow", "only 9.0"), ("stands-still", "less than 0.1")])
def test_how_fast_it_was_is_said(ran, name, speed):
    r = get(ran, name)
    assert r.codes == [0] and r.w.rents == 2 and f"downloaded the model at {speed} MB/s" in r.notes(), r.why()
    all_there(r)


@tj.win_only
@pytest.mark.parametrize("name", ["llama-breaks", "model-breaks", "broken-and-killed"])
def test_a_download_that_failed(ran, name):
    r = get(ran, name)
    assert r.codes[-1] == 0 and r.w.rents == 2 and states(r) == ["deleted", "deleted"], r.why()
    assert "Machine 1100 on vast.ai could not download llama.cpp or the model. It is deleted." in r.notes()
    all_there(r)


@tj.win_only
@pytest.mark.parametrize("name", ["no-money", "no-money-at-all"])
def test_no_money_for_a_second_one(ran, name):
    r = get(ran, name)
    assert r.codes == [2] and r.error() == "over-limit" and r.w.rents == 1 and not r.w.machines, r.why()
    assert r.message().startswith("The rented machine was too slow, and no money is left for another one. "), r.message()
    assert states(r) == ["deleted"] and "Machine 1100" in r.notes()


@tj.win_only
def test_the_second_one_fits_into_what_is_left(ran):
    r = get(ran, "money-for-one-more")
    assert r.codes == [9, 0] and r.w.rents == 2, r.why()
    slow = made(r)[0]
    spent = 0.5 + slow.price * (slow.ended - slow.born) / 3600
    assert spent <= 2.6 - r.most["most"] <= spent + slow.price * 2.5 / 60  # (whole minutes, and the last look)
    assert 0.51 * 2.5 + 0.5 <= r.most["most"] and (r.most["machine"], r.most["host"]) == (1101, 5101)


@tj.win_only
def test_no_machine_of_the_same_host(ran):
    r = get(ran, "same-host")
    assert r.codes == [0] and [m.price for m in made(r)] == [0.5, 0.52], r.why()
    r = get(ran, "only-that-host")
    assert r.codes == [2] and r.error() == "no-offer" and r.w.rents == 1 and not r.w.machines, r.why()
    r = get(ran, "unknown-host")
    assert r.codes == [0] and [m.price for m in made(r)] == [0.5, 0.51], r.why()


@tj.win_only
def test_a_list_that_cannot_be_read_is_empty(ran):
    r = get(ran, "list-unreadable")  # (the machine is followed, and measured once more)
    assert r.codes == [9, 0] and r.w.rents == 2 and "at only 1.0 MB/s" in r.notes(), r.why()
    all_there(r)


@tj.win_only
def test_no_other_machine_before_the_slow_one_is_gone_for_certain(ran):
    r = get(ran, "not-deleted")
    assert r.codes == [2] and r.error() == "rental-left" and "did not confirm" in r.message() and r.w.rents == 1, r.why()
    assert states(r) == ["stopped"] and not r.w.running()
    r = get(ran, "not-ended")
    assert r.first == {"codes": [2], "error": "rental-left", "rents": 1, "tried": True, "job": "started"}, r.why()
    assert r.codes == [2, 0] and r.w.rents == 2
    all_there(r)
    r = get(ran, "not-proven")
    assert r.codes == [2] and r.error() == "files-missing" and r.w.rents == 1 and states(r) == ["stopped"], r.why()


@tj.win_only
def test_a_full_drive(ran):
    r = get(ran, "full")
    assert r.first["rents"] == 1 and r.first["running"] == 0 and r.first["error"], r.first
    assert r.codes == [2, 0], r.why()
    all_there(r)


# ---- the measuring alone


def load(hours=2.0):
    return jv.Download(cw.vast.MODELS[0], hours, 1000.0)


def test_how_long_it_may_take():
    d = load()
    assert d.need == 1e9 + cw.vast.MODELS[0]["size"] + cw.vast.MODELS[0]["mmproj_size"]
    assert d.most == 600 + d.need / 20e6 and load(0.5).most == 900


def feed(d, start, stop, rate, name="model.gguf", loads=True, had=0.0, step=40):
    """Looks every 40 seconds; answers when it was found too slow."""
    for t in range(start, stop, step):
        if d.look(1000.0 + t, {name: int(had + rate * (t - start))}, loads):
            return t
    return None


def test_not_before_five_minutes_and_two_looks():
    assert feed(load(), 0, 1000, 1e6) == 360
    assert feed(load(), 0, 1100, 11e6) is None


def test_one_bad_look_is_not_enough():
    d = load()
    assert feed(d, 0, 321, 1e6) is None and d.late == 1
    d.look(1370.0, {"model.gguf": 6_000_000_000}, True)
    assert d.late == 0


@pytest.mark.parametrize("begins", [0, 60, 120, 180])
def test_a_pause_in_a_good_download_is_not_slow(begins):
    d, pause, size = load(), 150, 0.0
    for t in range(0, 1200, 30):  # 25 MB/s, and nothing at all for two and a half minutes
        size = 25e6 * (t if t < begins else max(begins, t - pause))
        if size >= d.sizes["model.gguf"]:
            break
        assert not d.look(1000.0 + t, {"model.gguf": int(size)}, True), t
        if t == 120 < begins:
            assert d.rate == 25e6 and d.text().endswith("minutes left")  # (what is shown does not wait for five minutes)
    assert size >= d.sizes["model.gguf"]


def test_a_machine_that_stands_still_for_good_is_slow():
    d = load()
    assert feed(d, 0, 300, 25e6) is None
    assert 1300 < next(t for t in range(1300, 2000, 30) if d.look(t, {"model.gguf": int(25e6 * 280)}, True)) <= 1660


def test_the_speed_that_is_named_is_the_one_that_decided():
    d = load()
    assert feed(d, 0, 301, 2e6, step=30) is None
    d.look(1330.0, {"model.gguf": 600_000_000}, True)
    assert d.look(1360.0, {"model.gguf": 600_000_000}, True)
    assert d.speed(1360.0) == 480e6 / 300 and d.rate == 120e6 / 120  # (over 300 seconds, and over the last 120)


def test_a_new_file_and_a_gap_begin_the_measuring_again():
    d = load()
    assert feed(d, 0, 321, 1e6) is None
    assert not d.look(1360.0, {"model.gguf": d.sizes["model.gguf"], "mmproj.gguf": 1}, True) and d.rate is None
    d = load()
    assert feed(d, 0, 321, 1e6) is None
    d.unknown(1000.0 + 340)
    assert not d.look(1360.0, {"model.gguf": 360_000_000}, True) and d.rate is None and d.text().endswith("GB")
    assert feed(d, 400, 1200, 1e6, had=400e6) == 720
    d = load()  # curl began the file again
    assert feed(d, 0, 321, 1e6) is None
    assert not d.look(1360.0, {"model.gguf": 1000}, True) and d.rate is None


def test_when_the_time_is_over():
    d = load(0.5)
    assert not feed(d, 0, 880, 0, "model.gguf", loads=False)  # nothing is downloaded for a while: no verdict before
    assert d.look(1000.0 + 901, {"model.gguf": 5}, False)  # but this is no pause between two files any more
    d = load(0.5)
    assert not d.look(1000.0 + 901, {"model.gguf": 5}, True)  # (the first look after a gap)
    assert not d.look(1000.0 + 961, {"model.gguf": 6}, False)  # (between two tries)
    assert not d.look(1000.0 + 1025, {"model.gguf": 7}, True)  # (measured anew)
    assert not d.look(1000.0 + 1145, {"model.gguf": 8}, True)
    assert d.look(1000.0 + 1325, {"model.gguf": 9}, True)


def test_a_file_that_begins_after_the_time_is_over_is_measured_first():
    d = load()
    late = 1000.0 + d.most
    for t in range(-240, 1, 30):
        assert not d.look(late + t, {"model.gguf": int(d.sizes["model.gguf"] + 20e6 * (t - 1))}, True)
    for t in range(30, 331, 30):  # a minute is left when its speed is known
        assert not d.look(late + t, {"model.gguf": d.sizes["model.gguf"], "mmproj.gguf": int(d.sizes["mmproj.gguf"] - 1.5e6 * (391 - t))}, True)


def test_the_time_without_an_answer_does_not_count():
    d = load()
    assert not d.look(1060.0, {"model.gguf": 1000}, True)
    for t in range(90, 1500, 30):
        d.unknown(1000.0 + t)
    assert not d.look(2500.0, {"model.gguf": 2000}, True)
    assert d.began == 1000.0 + 2500 - 1090 and d.gap is None
    assert not feed(d, 1530, 1700, 20e6, "model.gguf")


def test_what_is_there_already():
    d = load()
    for there, gb in (({}, 0), ({"llama.tgz": 300_000_000}, 0.3), ({}, 0.3), ({"cudart-llama.tgz": 600_000_000}, 0.9), ({"model.gguf": 0}, 1.0),
                      ({"model.gguf": 5_000_000_000}, 6.0)):
        d.look(1000.0, there, True)
        assert d.done == pytest.approx(gb * 1e9)


GOOD = b"Welcome\n@Z llama.tgz \n@Z cudart-llama.tgz \n@Z model.gguf 12\n@Z mmproj.gguf \n@Q 1\n@E\n"


def test_an_answer_that_is_not_whole_says_nothing():
    assert jr.read_sizes(GOOD) == ({"model.gguf": 12}, True)
    for old, new in ((b"@E\n", b""), (b"@Q 1\n", b""), (b"@Q 1", b"@Q 2"), (b" 12", b" -12"), (b" 12", b" 1 2"), (b" 12", b" " + b"9" * 16),
                     (b"@Z model.gguf 12\n", b""), (b"@Z model.gguf 12\n", b"@Z model.gguf 12\n" * 2), (b" 12", b" \xb2")):
        assert GOOD.replace(old, new) != GOOD and jr.read_sizes(GOOD.replace(old, new)) is None, new


def bash():
    if os.name != "nt":
        return shutil.which("bash")
    # (never the one of WSL in System32)
    found = [p / "bin" / "bash.exe" for p in Path(shutil.which("git") or "").parents]
    return next((str(b) for b in found if b.is_file()), None)


def test_the_command_in_a_real_shell(tmp_path):
    if bash() is None:
        pytest.skip("no bash here")
    (tmp_path / "model.gguf").write_bytes(b"x" * 1234)
    (tmp_path / "llama.tgz").write_bytes(b"")
    (tmp_path / "eng").mkdir()
    out = subprocess.run([bash(), "-c", jr.SIZES.replace(f"cd {jr.HOME}", "cd .", 1)], cwd=tmp_path, capture_output=True, timeout=60)
    assert out.returncode == 0 and jr.read_sizes(out.stdout) == ({"model.gguf": 1234, "llama.tgz": 0}, False), out
    assert subprocess.run([bash(), "-c", jr.SIZES], cwd=tmp_path, capture_output=True, timeout=60).returncode == 9


def test_the_words_of_the_setup_that_mean_a_download():
    setup = cw.vast.SETUP
    assert 'fail "Could not get llama.cpp $TAG ($a)"' in setup and 'fail "Could not download $3 ($2 bytes)"' in setup
    assert [n for n in jr.LOADS if n.endswith(".gguf")] == re.findall(r"^dl .* (\S+\.gguf)$", setup, re.M)
    assert "for a in llama cudart-llama;do" in setup and "-o $a.tgz" in setup
    assert jv.not_loaded({"status": "failed", "message": "Could not download model.gguf (5 bytes)"})
    assert not jv.not_loaded({"status": "failed", "message": "llama-server does not start: x"})
    assert not jv.not_loaded({"status": "downloading", "message": "Could not download"})


def test_a_download_that_is_nearly_through_is_not_given_up():
    d = load()
    most, last = d.most, d.sizes["mmproj.gguf"]
    for t in range(0, 361, 30):  # its time is over, and as soon as its speed is known a minute and a half is left
        there = {"model.gguf": d.sizes["model.gguf"], "mmproj.gguf": int(last - 1.5e6 * (390 - t))}
        assert not d.look(1000.0 + most + 10 + t, there, True)
    assert d.late == 0 and d.left() < jv.NEARLY


def test_the_time_left_does_not_count_the_download():
    told = []
    r = object.__new__(jv.Rented)
    r.job = type("Job", (), {"progress": lambda self, text, **more: told.append(more["seconds_left"])})()
    r.first, r.count, r.total, r.began = 0, 0, 10, jv.time.monotonic() - 3600
    r._loads()
    r.count = 1
    r._progress()
    assert told[-1] < 60
    r.began -= 100  # once there are captions their own time counts
    r._loads()
    r._progress()
    assert told[-1] >= 900
