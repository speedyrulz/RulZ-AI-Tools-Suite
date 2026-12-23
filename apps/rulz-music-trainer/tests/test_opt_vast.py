"""The vast.ai and Fleet speed-ups (audit findings 80 to 96): what the Fleet, the sends and the Fleet page answer stays
what the files say, with far fewer reads, parses and writes. Counts only, no times. No vast.ai, no network, no GPU.
The sends.json and events.jsonl tests are ported from RulZ AI Trainer's (test_opt_send_cache.py, test_opt_fleet_events.py)."""
import asyncio
import copy
import json
import os
import random
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

# never the user's real ~/.rulz_music_vast (the state folder is read when the modules are imported)
os.environ.setdefault("RULZMUSIC_VAST_HOME", tempfile.mkdtemp(prefix="rulz_music_vast_tests_"))

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(REPO / "scripts" / "vast"), str(REPO / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import music_plan  # noqa: E402
import rulz_agent as agent  # noqa: E402
import rulz_fleet as fleet_module  # noqa: E402
import rulz_market  # noqa: E402
import rulz_remote as remote  # noqa: E402
import rulz_send as send_module  # noqa: E402
import test_vast_fleet as fleet_tests  # noqa: E402
import test_vast_send as send_tests  # noqa: E402
from rulz_fleet import WAIT_KINDS, Fleet  # noqa: E402
from rulz_send import STEP_KEYS, SendError, SendManager  # noqa: E402

# ---------------------------------------------------------------- 84: sends.json is parsed once per version

LONG_AGO = 1_600_000_000 * 10**9  # a file time well outside RACY_NS


def make_send(n: int, state: str = "done") -> dict:
    steps = {k: {"state": "done", "text": f"step {k}", "frac": 1.0, "started": 1.0, "ended": 2.0} for k in STEP_KEYS}
    return {"id": f"s{n:04d}", "job": f"job_{n}", "created": 1000.0 + n, "instance": 100 + n % 3, "label": "", "after": "stop",
            "idle_minutes": 10, "update": False, "state": state, "step": "after", "steps": steps, "error": None,
            "warnings": {"a": f"warning {n}"}, "per_hour": 0.4, "rented": True, "started": False, "run": f"run{n}",
            "entry": f"s{n:04d}", "queued": 1.0, "root": "C:/x", "config_in": {"job_name": f"job_{n}", "steps": 10},
            "choices": {}, "gpus": 1, "sent": {}, "renames": {}, "fails": 0, "countdown_at": None, "action": None,
            "result": "", "joined": None, "press": None, "watch": {}, "timer": None, "links": {}}


def put(path: Path, sends: list[dict], age_ns: int | None = LONG_AGO) -> None:
    """sends.json written as another process would (a new file put in place), then dated `age_ns` (None: left new)."""
    tmp = path.with_name(path.name + ".other")
    tmp.write_text(json.dumps({"sends": sends, "stops": [], "pending_stops": [], "alerted": [], "timer_offs": []},
                              indent=1), encoding="utf-8")
    if age_ns is not None:
        os.utime(tmp, ns=(age_ns, age_ns))
    os.replace(tmp, path)


class Count:
    """Counts how often sends.json is parsed and how many sends are deep-copied."""

    def __init__(self, monkeypatch):
        self.parses = 0
        self.copied = 0
        self.ids: set[str] = set()
        real_read, real_copy = SendManager._read_file, copy.deepcopy

        def read_file(manager, path):
            if Path(path).name == "sends.json":
                self.parses += 1
            return real_read(manager, path)

        def deepcopy(x, *a, **k):
            for item in x if isinstance(x, list) else [x]:  # (copy's own recursion does not come back here)
                if isinstance(item, dict) and "countdown_at" in item:  # a send
                    self.copied += 1
                    self.ids.add(item["id"])
            return real_copy(x, *a, **k)

        monkeypatch.setattr(SendManager, "_read_file", read_file)
        monkeypatch.setattr(send_module.copy, "deepcopy", deepcopy)


@pytest.fixture
def manager(tmp_path):
    m = SendManager(home=tmp_path)
    put(m.path, [make_send(i) for i in range(30)] + [make_send(90, "going")])
    return m


def test_looks_at_an_unchanged_file_parse_it_once(manager, monkeypatch):
    """The page poll (sends), the one-send poll (get) and the instance list read sends.json again for every look."""
    count = Count(monkeypatch)
    for _ in range(5):
        manager.sends()
        manager.sends(active=True)
        manager.get("s0003")
        manager._raw("s0004")
    assert count.parses == 1


def test_a_look_copies_nothing_for_a_view(manager, monkeypatch):
    """A view is built from new dicts: the whole file is not deep-copied for it."""
    manager.sends()  # (warm)
    count = Count(monkeypatch)
    views = manager.sends()
    assert len(views) == 31 and count.copied == 0
    count = Count(monkeypatch)
    manager.get("s0003")
    assert count.copied == 0


def test_the_views_are_what_the_file_says_and_new_each_time(manager):
    first = manager.sends()
    assert [v["id"] for v in first][:2] == ["s0090", "s0029"]  # newest first
    assert [v["id"] for v in manager.sends(active=True)] == ["s0090"]
    first[0]["steps"][0]["text"] = "changed by the caller"
    first[0]["warnings"].append("x")
    again = manager.sends()
    assert again[0]["steps"][0]["text"] == "step rent" and again[0]["warnings"] == ["warning 90"]
    assert manager.get("s0090") == again[0]


def test_a_copy_asked_for_is_the_callers_own(manager):
    mine = manager._raw("s0001")
    mine["state"] = "failed"
    mine["steps"]["rent"]["text"] = "mine"
    allmine = manager._all()
    allmine[0]["state"] = "failed"
    live = manager._live()
    assert [s["id"] for s in live] == ["s0090"]
    live[0]["warnings"]["a"] = "mine"
    assert manager._raw("s0001")["state"] == "done" and manager._raw("s0001")["steps"]["rent"]["text"] == "step rent"
    assert manager.sends()[-1]["id"] == "s0000" and manager._raw("s0000")["state"] == "done"
    assert manager._raw("s0090")["warnings"] == {"a": "warning 90"}
    assert manager._raw("nope") is None


def test_a_tick_copies_only_the_sends_that_are_not_over(manager, monkeypatch):
    """tick() works on the live sends only; the 30 that are over are not copied for it."""
    monkeypatch.setattr(manager, "_rows", lambda: {})
    monkeypatch.setattr(manager, "_advance_send", lambda s: None)
    manager.sends()
    count = Count(monkeypatch)
    manager.tick()
    assert not manager.errors and count.ids == {"s0090"}


def test_a_write_by_this_manager_is_seen_at_the_next_look(manager):
    assert manager.get("s0090")["state"] == "going"
    manager._mut("s0090", lambda s: s.update(state="done"))
    assert manager.get("s0090")["state"] == "done"
    assert manager.sends(active=True) == []
    with manager._edit() as data:
        data["sends"].append(make_send(91, "going"))
    assert [v["id"] for v in manager.sends(active=True)] == ["s0091"]


def test_a_file_put_in_place_by_another_process_is_read_even_at_the_same_size_and_time(manager):
    """Two versions of the file with the same size and the same file time (one clock tick) are told apart by the file
    index: every write is a new file put in place."""
    sends = [make_send(i) for i in range(5)]
    put(manager.path, sends)
    before = os.stat(manager.path)
    assert manager.get("s0001")["job"] == "job_1"
    sends[1]["job"] = "job_X"  # (one character, the same length)
    put(manager.path, sends)
    after = os.stat(manager.path)
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert manager.get("s0001")["job"] == "job_X"
    sends[1]["job"] = "job_Y"
    put(manager.path, sends)
    assert manager.sends()[3]["job"] == "job_Y"


def test_a_file_written_this_instant_is_read_again_until_it_is_old_enough(manager, monkeypatch):
    """A file changed in place within one coarse clock tick looks the same: one that is newer than RACY_NS is not
    kept, so it is never taken for an older version."""
    monkeypatch.setattr(send_module, "RACY_NS", 3600 * 10**9)  # (whatever the speed of this PC)
    put(manager.path, [make_send(0)], age_ns=None)
    count = Count(monkeypatch)
    manager.sends()
    manager.sends()
    assert count.parses == 2
    path = manager.path
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("job_0", "job_9"), encoding="utf-8")  # in place: same size, same file index
    assert manager.sends()[0]["job"] == "job_9"


def test_an_old_file_is_kept_until_it_changes(manager, monkeypatch):
    count = Count(monkeypatch)
    manager.sends()
    manager.sends()
    assert count.parses == 1
    put(manager.path, [make_send(0)])
    assert [v["id"] for v in manager.sends()] == ["s0000"] and count.parses == 2
    manager.sends()
    assert count.parses == 2


def test_a_bad_file_is_never_served_from_what_was_kept(manager, monkeypatch):
    """The file turns bad after a good look: the look recovers from the last good copy (sends.json.bak) as it did, with
    the bad file kept beside it and an alert."""
    assert len(manager.sends()) == 31
    manager._mut("s0000", lambda s: s.update(job="job_0b"))  # (a write: leaves a .bak of the version before it)
    manager.path.with_name("sends.json.bak").write_text(manager.path.read_text(encoding="utf-8"), encoding="utf-8")
    os.utime(manager.path, ns=(LONG_AGO, LONG_AGO))
    assert manager.get("s0000")["job"] == "job_0b"
    bad = manager.path.with_name("sends.json.garbage")
    bad.write_text("{not json", encoding="utf-8")
    os.utime(bad, ns=(LONG_AGO, LONG_AGO))
    os.replace(bad, manager.path)
    count = Count(monkeypatch)
    assert manager.get("s0000")["job"] == "job_0b" and len(manager.sends()) == 31
    assert count.parses <= 2  # (the bad file once, then the restored one; not the bad one twice)
    assert any("unreadable" in e for e in manager.errors)
    assert list(manager.path.parent.glob("sends.json.bad-*"))
    assert json.loads(manager.path.read_text(encoding="utf-8"))["sends"][0]["job"] == "job_0b"


def test_a_bad_file_without_a_good_copy_raises_every_time(tmp_path):
    m = SendManager(home=tmp_path)
    put(m.path, [make_send(0)])
    assert len(m.sends()) == 1
    bad = tmp_path / "bad.tmp"
    bad.write_text("[1, 2]", encoding="utf-8")  # (valid JSON, not what is expected)
    os.utime(bad, ns=(LONG_AGO, LONG_AGO))
    os.replace(bad, m.path)
    for _ in range(3):
        with pytest.raises(SendError):
            m.sends()
    assert m.path.read_text(encoding="utf-8") == "[1, 2]"  # (never written over)


def test_a_missing_file_answers_nothing_and_a_new_one_is_read(tmp_path):
    m = SendManager(home=tmp_path)
    assert m.sends() == []
    put(m.path, [make_send(0)])
    assert len(m.sends()) == 1
    m.path.unlink()
    assert m.sends() == [] and m._raw("s0000") is None


def test_the_lock_is_still_needed_to_look(manager):
    """When the lock cannot be taken nothing is read, kept file or not."""
    manager.sends()
    manager.lock = send_module.QueueLock(manager.path.parent)  # (a folder: the lock file cannot be opened)
    with pytest.raises(SendError, match="could not be locked"):
        manager.sends()


def test_threads_looking_while_another_writes_always_see_a_whole_version(manager):
    stop = threading.Event()
    seen: list[int] = []
    problems: list[str] = []

    def looker():
        while not stop.is_set():
            try:
                views = manager.sends()
                seen.append(len(views))
                if len({v["id"] for v in views}) != len(views):
                    problems.append("duplicate")
            except Exception as e:  # noqa: BLE001
                problems.append(repr(e))

    threads = [threading.Thread(target=looker) for _ in range(3)]
    for t in threads:
        t.start()
    try:
        for n in range(100, 110):
            with manager._edit() as data:
                data["sends"].append(make_send(n))
            time.sleep(0.01)
    finally:
        stop.set()
        for t in threads:
            t.join()
    assert problems == []
    assert seen and max(seen) <= 41
    assert len(manager.sends()) == 41


def test_a_race_views_values_are_the_callers_own(tmp_path):
    m = SendManager(home=tmp_path)
    put(m.path, [dict(make_send(0), race={"setting": "rank", "values": [8, 16]}, runs=["a", "b"])])
    m.sends()[0]["race"]["values"].append(99)
    assert m.sends()[0]["race"]["values"] == [8, 16] == m.get("s0000")["race"]["values"]


def test_two_managers_on_one_home_see_each_others_writes(manager):
    other = SendManager(home=manager.home)
    assert other.get("s0090")["state"] == manager.get("s0090")["state"] == "going"
    other._mut("s0090", lambda s: s.update(state="done"))
    assert manager.get("s0090")["state"] == "done"
    manager._mut("s0090", lambda s: s.update(state="failed"))
    assert other.get("s0090")["state"] == "failed"


def test_an_idle_step_reads_the_sends_once(manager, monkeypatch):
    """Every part of a step looked at the file for itself: 7 reads every 3 s, also with nothing under way."""
    put(manager.path, [make_send(i) for i in range(30)])
    monkeypatch.setattr(manager, "_rows", lambda fresh=False: {})
    monkeypatch.setattr(manager.market, "settle", lambda: None)
    assert manager.step()
    os.utime(manager.path, ns=(LONG_AGO, LONG_AGO))  # (what taking the lock wrote is not "this instant" any more)
    count = Count(monkeypatch)
    for _ in range(3):
        manager.step()
    manager.release()
    assert count.parses == 1 and not manager.errors


# ---------------------------------------------------------------- 85: a step that changes nothing writes nothing


@pytest.fixture
def training(tmp_path, monkeypatch):
    """A send whose run trains, looked at until nothing moves; world.writes counts the writes of sends.json."""
    world = send_tests.World(tmp_path)
    sid = world.create(after="leave")["id"]
    world.until(lambda: world.view(sid)["state"] == "running")
    world.mgr.step()
    world.sid, world.writes = sid, []
    real = SendManager._write_file
    monkeypatch.setattr(SendManager, "_write_file", lambda m, data: (world.writes.append(1), real(m, data))[1])
    yield world
    world.mgr.release()


def test_a_running_send_with_nothing_new_writes_nothing(training):
    world = training
    path = world.mgr.path
    before = os.stat(path)
    for _ in range(5):
        world.mgr.step()
    after = os.stat(path)
    assert world.writes == [] and not world.mgr.errors
    assert (after.st_mtime_ns, after.st_size, after.st_ino) == (before.st_mtime_ns, before.st_size, before.st_ino)


def test_a_new_step_number_is_written_once_and_shown(training):
    world = training
    key = world.view(world.sid)["run"]
    world.fleet.update_run(key, lambda r: r.update(step=(r.get("step") or 0) + 7))
    step = world.fleet.load_run(key)["step"]
    for _ in range(3):
        world.mgr.step()
    row = next(s for s in world.view(world.sid)["steps"] if s["key"] == "run")
    assert len(world.writes) == 1 and row["text"].startswith(f"step {step} of")


def test_the_backup_catches_up_after_the_first_unchanged_step(training, monkeypatch):
    """A write leaves sends.json.bak one change behind. The repeated writes used to catch it up; now the first change
    that changes nothing does, once, so a damaged sends.json never costs the last change."""
    mgr = training.mgr
    bak = mgr.path.with_name("sends.json.bak")
    mgr._mut(training.sid, lambda s: s.update(label="the last change"))
    assert bak.read_bytes() != mgr.path.read_bytes()
    copies = []
    real = send_module.shutil.copy2
    monkeypatch.setattr(send_module.shutil, "copy2", lambda *a, **k: (copies.append(1), real(*a, **k))[1])
    training.writes.clear()
    for _ in range(4):
        mgr._mut(training.sid, lambda s: s.update(label="the last change"))
    assert training.writes == [] and len(copies) == 1 and bak.read_bytes() == mgr.path.read_bytes()
    mgr.path.write_text("{half a fi", encoding="utf-8")
    assert next(s for s in mgr._all() if s["id"] == training.sid)["label"] == "the last change"


def test_a_backup_left_behind_by_an_earlier_program_catches_up_too(training):
    training.mgr._mut(training.sid, lambda s: s.update(label="before the restart"))
    fresh = SendManager(home=training.mgr.home, fleet=training.fleet, market=training.market)
    fresh._mut(training.sid, lambda s: None)
    assert fresh.path.with_name("sends.json.bak").read_bytes() == fresh.path.read_bytes()


# ---------------------------------------------------------------- 86: the errors kept


def test_only_the_newest_errors_are_kept(tmp_path, monkeypatch):
    m = SendManager(home=tmp_path)
    seen = []

    def settle():
        seen.append(1)
        raise rulz_market.MarketError(f"no answer {len(seen)}", "network", True)

    monkeypatch.setattr(m.market, "settle", settle)
    monkeypatch.setattr(m, "_check_orphans", lambda: None)
    monkeypatch.setattr(m, "tick", lambda: None)
    for _ in range(300):
        m.step()
    m.release()
    assert len(m.errors) == 100 and m.errors[-1] == "no answer 300" and m.errors[0] == "no answer 201"


# ---------------------------------------------------------------- 82: events.jsonl

KINDS = ["run_started", "download", "watch", "instance_up", "run_done", "send_alert"]


def oracle(path: Path, after=0, kinds=None, last=0):
    """What events() answered before: the whole file read, split and parsed on every call."""
    out = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if entry.get("seq", 0) > after and (not kinds or entry.get("kind") in kinds):
            out.append(entry)
    return out[-last:] if last > 0 else out


def line_of(seq: int, kind: str | None = None, **more) -> str:
    return json.dumps({"seq": seq, "time": 1.7e9 + seq, "kind": kind or KINDS[seq % len(KINDS)], "instance": 5,
                       "job": f"job_{seq % 7}", **more})


def add_lines(path: Path, *lines: str, end: str = "\n") -> None:
    """Lines appended as the Fleet's writer does (end: what follows the last one)."""
    with open(path, "ab") as f:
        f.write(("\n".join(lines) + (end if lines else "")).encode("utf-8"))


def fill(path: Path, first: int, last: int) -> None:
    add_lines(path, *[line_of(i) for i in range(first, last + 1)])


def count_of(fl: Fleet, after=0, kinds=None) -> int:
    """How many events there are (the unread count of overview())."""
    return fl.count_events(after, kinds) if hasattr(fl, "count_events") else len(fl.events(after, kinds))


def outcome(call):
    try:
        return call()
    except Exception as e:  # noqa: BLE001
        return type(e)


def same(fl: Fleet) -> None:
    """Every kind of question gets what the old way answers (an error too, the same one)."""
    for after in (0, 3, 40, 10**9):
        for kinds in (None, (), ("watch", "run_done"), list(WAIT_KINDS), ("send_alert",)):
            for last in (0, 1, 14, 10**6):
                want = outcome(lambda: oracle(fl.events_file, after, kinds, last))
                got = outcome(lambda: fl.events(after=after, kinds=kinds, last=last))
                assert got == want, (after, kinds, last)
            want = outcome(lambda: len(oracle(fl.events_file, after, kinds)))
            assert outcome(lambda: count_of(fl, after, kinds)) == want, (after, kinds)


@pytest.fixture
def fl(tmp_path):
    return Fleet(home=tmp_path / "fleet")


@pytest.fixture
def parses(monkeypatch):
    """How many event lines are parsed (json.loads of a line that starts like an event) from now on."""
    seen = {"n": 0}
    real = json.loads

    def loads(text, *a, **k):
        if isinstance(text, str) and text.startswith('{"seq"'):
            seen["n"] += 1
        return real(text, *a, **k)

    monkeypatch.setattr(json, "loads", loads)
    return seen


def test_a_second_look_parses_nothing_of_the_old_lines(fl, parses):
    fl.home.mkdir(parents=True)
    fill(fl.events_file, 1, 3000)
    assert [e["seq"] for e in fl.events(last=14)] == list(range(2987, 3001))
    first = parses["n"]
    parses["n"] = 0
    for _ in range(5):
        fl.events(last=14)
        count_of(fl, after=0, kinds=WAIT_KINDS)
    assert first >= 3000 and parses["n"] <= 5 * 14


def test_only_what_was_added_is_read_and_parsed(fl, parses):
    fl.home.mkdir(parents=True)
    fill(fl.events_file, 1, 2000)
    fl.events(last=14)
    parses["n"] = 0
    fill(fl.events_file, 2001, 2003)
    got = fl.events(after=2000)
    assert [e["seq"] for e in got] == [2001, 2002, 2003]
    assert parses["n"] <= 6  # (3 lines taken into the index, 3 made into dicts)
    parses["n"] = 0
    assert fl.events(after=2003) == [] and parses["n"] == 0


def test_the_answers_are_what_the_whole_file_says_while_it_grows(fl):
    fl.home.mkdir(parents=True)
    assert fl.events() == [] and count_of(fl) == 0  # (no file yet)
    same(fl)
    fill(fl.events_file, 1, 30)
    same(fl)
    fill(fl.events_file, 31, 60)
    same(fl)
    add_lines(fl.events_file, "this is not json", "", '{"seq": 61, "kind": "watch", "broken": ', line_of(62), line_of(63, "watch"))
    same(fl)
    add_lines(fl.events_file, '{"no_seq": true}', '{"seq": 0, "kind": "watch"}', '{"seq": 64}')  # (lines without a kind or a number)
    same(fl)
    assert fl.events(after=63) == [{"seq": 64}]


def test_a_half_written_last_line_waits_for_the_rest(fl):
    """It is not an event until it parses; once its newline comes it is one, and it was never counted twice."""
    fl.home.mkdir(parents=True)
    fill(fl.events_file, 1, 20)
    fl.events()
    whole = line_of(21, "watch")
    add_lines(fl.events_file, whole[:25], end="")  # (the writer is half way)
    same(fl)
    assert [e["seq"] for e in fl.events(after=20)] == []
    add_lines(fl.events_file, whole[25:])
    same(fl)
    assert [e["seq"] for e in fl.events(after=20)] == [21]
    add_lines(fl.events_file, line_of(22))
    same(fl)
    assert [e["seq"] for e in fl.events(after=19)] == [20, 21, 22]


def test_a_whole_last_line_without_its_newline_is_an_event_as_before(fl):
    fl.home.mkdir(parents=True)
    fill(fl.events_file, 1, 5)
    add_lines(fl.events_file, line_of(6, "watch"), end="")
    same(fl)
    assert [e["seq"] for e in fl.events(after=4)] == [5, 6]
    add_lines(fl.events_file, "")  # (its newline arrives)
    same(fl)
    assert [e["seq"] for e in fl.events(after=4)] == [5, 6]
    fill(fl.events_file, 7, 8)
    same(fl)
    assert count_of(fl, after=0) == 8


def test_a_replaced_file_is_read_from_its_start(fl):
    """A new file put in place, even at the same size and file time, is another file."""
    fl.home.mkdir(parents=True)
    fill(fl.events_file, 1, 40)
    os.utime(fl.events_file, ns=(LONG_AGO, LONG_AGO))
    assert {e["instance"] for e in fl.events()} == {5}
    before = os.stat(fl.events_file)
    other = fl.home / "other.tmp"
    other.write_bytes(fl.events_file.read_bytes().replace(b'"instance": 5', b'"instance": 6'))  # (one character)
    os.utime(other, ns=(LONG_AGO, LONG_AGO))
    os.replace(other, fl.events_file)
    after = os.stat(fl.events_file)
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert {e["instance"] for e in fl.events()} == {6}
    same(fl)


def test_a_file_rewritten_in_place_bigger_than_before_is_read_from_its_start(fl):
    """Same file index, more bytes than were read, other content: the end of what was read is not there any more."""
    fl.home.mkdir(parents=True)
    fill(fl.events_file, 1, 10)
    fl.events()
    with open(fl.events_file, "wb") as f:
        f.write(("".join(line_of(i, "watch") + "\n" for i in range(201, 261))).encode("utf-8"))
    same(fl)
    assert [e["seq"] for e in fl.events(last=1)] == [260]


def test_a_shorter_file_and_a_removed_file_are_read_again(fl):
    fl.home.mkdir(parents=True)
    fill(fl.events_file, 1, 50)
    fl.events()
    fl.events_file.write_text(line_of(1) + "\n" + line_of(2) + "\n", encoding="utf-8", newline="\n")
    same(fl)
    assert [e["seq"] for e in fl.events()] == [1, 2]
    fl.events_file.unlink()
    assert fl.events() == [] and count_of(fl) == 0
    fill(fl.events_file, 7, 9)
    same(fl)
    assert [e["seq"] for e in fl.events()] == [7, 8, 9]


def test_events_out_of_order_are_filtered_one_by_one(fl):
    """A seq that goes down (a state file that was lost and numbered again) is not a reason to skip a line."""
    fl.home.mkdir(parents=True)
    add_lines(fl.events_file, *[line_of(i) for i in (1, 2, 3, 4, 2, 3, 9, 5, 6, 10)])
    same(fl)
    assert [e["seq"] for e in fl.events(after=3)] == [4, 9, 5, 6, 10]
    add_lines(fl.events_file, line_of(1), line_of(11))
    same(fl)


@pytest.mark.parametrize("odd", ['[1, 2]', '12', '{"seq": "7", "kind": "watch"}', '{"seq": null}',
                                 '{"seq": 5, "kind": 3}', '{"seq": 2.5, "kind": "watch"}', '{"seq": true}'])
def test_a_line_that_is_not_an_event_makes_the_same_answers_or_errors_as_before(fl, odd):
    fl.home.mkdir(parents=True)
    fill(fl.events_file, 1, 6)
    fl.events()
    add_lines(fl.events_file, odd)
    same(fl)
    fill(fl.events_file, 7, 9)
    same(fl)


def test_what_is_returned_is_the_callers_own(fl):
    fl.home.mkdir(parents=True)
    add_lines(fl.events_file, line_of(1, "instance_destroyed_after_run", sends=["a", "b"]), line_of(2))
    first = fl.events()
    first[0]["sends"].append("changed")
    first[0]["kind"] = "changed"
    first.pop()
    again = fl.events()
    assert again[0]["sends"] == ["a", "b"] and again[0]["kind"] == "instance_destroyed_after_run" and len(again) == 2
    assert fl.events(kinds=("instance_destroyed_after_run",))[0]["sends"] == ["a", "b"]


def test_an_event_written_by_the_fleet_is_seen_at_once(fl):
    """The Fleet's own writer (event) and reader share nothing but the file."""
    with fl.edit() as st:
        fl.event(st, "watch", instance=1)
    assert [e["kind"] for e in fl.events()] == ["watch"]
    for n in range(5):
        with fl.edit() as st:
            fl.event(st, "run_done", instance=n)
        assert [e["seq"] for e in fl.events(after=n + 1)] == [n + 2]
        assert len(fl.events()) == n + 2
        assert fl.events(last=1)[0]["kind"] == "run_done"
    assert fl.read()["seq"] == 6 and count_of(fl, after=3, kinds=WAIT_KINDS) == 3


def test_overview_counts_the_unread_events_as_before(fl):
    fl.home.mkdir(parents=True)
    fill(fl.events_file, 1, 60)
    want = len([e for e in oracle(fl.events_file) if e["kind"] in WAIT_KINDS])
    assert fl.overview()["unread_events"] == want and want > 0
    with fl.edit() as st:
        st["readers"]["cli"] = 30
    assert fl.overview()["unread_events"] == len([e for e in oracle(fl.events_file, 30) if e["kind"] in WAIT_KINDS])


def test_an_unreadable_file_answers_nothing_as_before(fl, monkeypatch):
    fl.home.mkdir(parents=True)
    fill(fl.events_file, 1, 5)
    assert len(fl.events()) == 5
    real = os.stat

    def refuse(path, *a, **k):
        if str(path).endswith("events.jsonl"):
            raise PermissionError("in use")
        return real(path, *a, **k)

    def refuse_text(self, *a, **k):
        if self.name == "events.jsonl":
            raise PermissionError("in use")
        return real_text(self, *a, **k)

    real_text = Path.read_text
    monkeypatch.setattr(os, "stat", refuse)
    monkeypatch.setattr(Path, "read_text", refuse_text)
    assert fl.events() == [] and count_of(fl) == 0
    monkeypatch.setattr(os, "stat", real)
    monkeypatch.setattr(Path, "read_text", real_text)
    assert len(fl.events()) == 5


def test_bad_bytes_raise_as_before_and_are_not_taken_in(fl):
    fl.home.mkdir(parents=True)
    fill(fl.events_file, 1, 3)
    fl.events()
    with open(fl.events_file, "ab") as f:
        f.write(b'{"seq": 4, "x": "\xff\xfe"}\n')
    with pytest.raises(UnicodeDecodeError):
        fl.events()
    with pytest.raises(UnicodeDecodeError):
        oracle(fl.events_file)  # (the old way raised too)
    with pytest.raises(UnicodeDecodeError):
        fl.events()


def test_threads_asking_while_another_appends_see_only_whole_answers(fl):
    fl.home.mkdir(parents=True)
    fill(fl.events_file, 1, 50)
    stop = threading.Event()
    problems: list[str] = []

    def asker():
        last = 0
        while not stop.is_set():
            try:
                seqs = [e["seq"] for e in fl.events()]
                if seqs != list(range(1, len(seqs) + 1)) or len(seqs) < last:
                    problems.append(f"{len(seqs)} after {last}")
                last = len(seqs)
            except Exception as e:  # noqa: BLE001
                problems.append(repr(e))

    threads = [threading.Thread(target=asker) for _ in range(3)]
    for t in threads:
        t.start()
    try:
        for n in range(51, 151):
            add_lines(fl.events_file, line_of(n))
    finally:
        stop.set()
        for t in threads:
            t.join()
    assert problems == [] and len(fl.events()) == 150


def test_random_questions_while_two_fleets_write(tmp_path):
    """The page's Fleet and another program's write the same log; both get what the whole file says."""
    one, two = Fleet(home=tmp_path / "fleet"), Fleet(home=tmp_path / "fleet")
    rng = random.Random(7)
    for _ in range(60):
        writer = rng.choice((one, two))
        with writer.edit() as st:
            for _ in range(rng.randrange(3)):
                writer.event(st, rng.choice(KINDS), instance=rng.randrange(4))
        after, last = rng.randrange(80), rng.choice((0, 1, 5, 20))
        kinds = rng.choice((None, ["watch"], WAIT_KINDS))
        want = oracle(one.events_file, after, kinds, last)
        assert one.events(after, kinds, last) == want == two.events(after, kinds, last)


def test_a_log_written_in_text_mode_on_windows_reads_the_same(fl):
    fl.home.mkdir(parents=True)
    for i in range(1, 6):
        with open(fl.events_file, "ab") as f:
            f.write((line_of(i) + "\r\n").encode("utf-8"))
        same(fl)
    assert [e["seq"] for e in fl.events()] == [1, 2, 3, 4, 5]


# ---------------------------------------------------------------- 83: the run records


def run_rec(key: str, instance=1, **more) -> dict:
    return {"key": key, "job": key, "instance": instance, "state": "done", "first_seen": 1.0,
            "losses": [[1, 0.5]], "note": "RECORD", **more}


def age(fleet) -> None:
    """The run files as if written long ago (a file of this instant is read again on purpose)."""
    for path in fleet.runs_dir.glob("*.json"):
        os.utime(path, ns=(LONG_AGO, LONG_AGO))


@pytest.fixture
def run_reads(monkeypatch):
    """Which run files are opened, and how many run records are parsed, from now on."""
    seen = {"opened": [], "parsed": 0}
    real_read, real_loads = Path.read_text, json.loads

    def read_text(self, *a, **k):
        if self.parent.name == "runs":
            seen["opened"].append(self.name)
        return real_read(self, *a, **k)

    def loads(text, *a, **k):
        if isinstance(text, str) and '"RECORD"' in text:
            seen["parsed"] += 1
        return real_loads(text, *a, **k)

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(json, "loads", loads)
    return seen


def test_asking_for_one_instances_runs_opens_and_parses_no_others(fl, run_reads):
    for i in range(30):
        fl.save_run(run_rec(f"r{i}", instance=i % 3, ended=float(i), group="g" if i < 6 else None))
    age(fl)
    fl.runs()
    run_reads["opened"].clear()
    run_reads["parsed"] = 0
    got = fl.runs(instance=1)
    assert [r["key"] for r in got] == [f"r{i}" for i in range(28, 0, -3)]  # (newest first)
    assert run_reads["opened"] == [] and run_reads["parsed"] == 10
    assert [r["key"] for r in fl.runs(group="g", instance="2")] == ["r5", "r2"]
    assert [r["key"] for r in fl.runs(job="r2?", state="done")] == [f"r{i}" for i in range(29, 19, -1)]
    assert run_reads["opened"] == []


def test_a_tick_opens_no_run_file_that_did_not_change(tmp_path, run_reads):
    world = fleet_tests.World(tmp_path, 1, 2)
    for i in range(20):
        world.fleet.save_run(run_rec(f"old{i}", instance=1 + i % 2))
    world.tick()
    age(world.fleet)
    world.tick()
    age(world.fleet)
    world.fleet.runs()
    run_reads["opened"].clear()
    run_reads["parsed"] = 0
    world.tick()
    assert run_reads["opened"] == []
    assert run_reads["parsed"] <= 2 * 20  # (each instance's own records, twice; not every record per instance)


def test_a_record_saved_is_seen_at_once_even_with_the_same_time_and_size(fl):
    fl.save_run(run_rec("a", step=1))
    age(fl)
    sig = fl.runs_signature()
    assert fl.runs()[0]["step"] == 1 and fl.runs_signature() == sig
    fl.save_run(run_rec("a", step=2))
    assert fl.runs()[0]["step"] == 2
    age(fl)
    assert fl.runs()[0]["step"] == 2
    assert fl.runs_signature() != sig  # (the file is another one)


def test_a_changed_record_of_a_caller_does_not_leak(fl):
    fl.save_run(run_rec("a"))
    age(fl)
    for _ in range(3):
        rec = fl.runs(instance=1)[0]
        assert rec["state"] == "done" and rec["losses"] == [[1, 0.5]]
        rec["state"] = "running"
        rec["losses"].append("mine")


def test_other_programs_writes_and_removed_or_damaged_records(fl):
    other = Fleet(home=fl.home)
    fl.save_run(run_rec("a"))
    fl.save_run(run_rec("b"))
    age(fl)
    assert len(fl.runs()) == 2
    other.save_run(run_rec("a", state="error"))
    assert [r["key"] for r in fl.runs(state="error")] == ["a"]
    other.run_path("b").unlink()
    assert [r["key"] for r in fl.runs()] == ["a"]
    fl.run_path("a").write_text("{half", encoding="utf-8")
    age(fl)
    assert fl.runs() == [] == fl.runs()
    other.save_run(run_rec("a", state="done"))
    assert [r["state"] for r in fl.runs()] == ["done"]


# ---------------------------------------------------------------- 80, 81: the Fleet page's Past runs


def race_fleet(tmp_path) -> Fleet:
    """12 runs in 3 races; the first race has one run more that is not on record yet."""
    fleet = Fleet(home=tmp_path / "fleet")
    with fleet.edit() as st:
        st["settings"]["auto_discover"] = False
        for g in range(3):
            names = [f"m{g}-{i}" for i in range(4)] + (["m0-late"] if g == 0 else [])
            st["races"][f"m{g}"] = {"name": f"m{g}", "setting": "rank", "values": [1, 2], "split": False,
                                    "state": "running", "instance": 1, "entry": f"e{g}", "entries": [f"e{g}"],
                                    "runs": [{"name": n, "state": "pending" if n == "m0-late" else "done"}
                                             for n in names]}
    for g in range(3):
        for i in range(4):
            fleet.save_run(run_rec(f"m{g}-{i}", group=f"m{g}", entry=f"e{g}", ended=float(10 * g + i)))
    age(fleet)
    return fleet


def test_group_answers_the_same_from_records_the_caller_has(tmp_path, run_reads):
    fleet = race_fleet(tmp_path)
    want = [fleet.group(f"m{g}") for g in range(3)]
    runs, st = fleet.runs(), fleet.read()
    run_reads["opened"].clear()
    run_reads["parsed"] = 0
    assert [fleet.group(f"m{g}", runs=runs, st=st) for g in range(3)] == want
    assert run_reads == {"opened": [], "parsed": 0}
    with pytest.raises(fleet_module.Refused):
        fleet.group("nope", runs=runs, st=st)


@pytest.fixture
def page(tmp_path, monkeypatch):
    pytest.importorskip("nicegui.testing.user_simulation")
    import test_webui_fleet as page_tests

    from rulzmusic.webui import fleet_page, state

    monkeypatch.delenv("VAST_INSTANCE", raising=False)
    monkeypatch.delenv("CONTAINER_ID", raising=False)
    (tmp_path / "app").mkdir()
    (tmp_path / "output").mkdir()
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(tmp_path / "app"))
    state.reset()
    fleet_page.PREFILL.clear()
    monkeypatch.setattr(page_tests.Holder, "output_root", tmp_path / "output")
    monkeypatch.setattr(page_tests.Holder, "mgr_instances", [])
    monkeypatch.setattr(page_tests.Holder, "fleet", race_fleet(tmp_path))
    return page_tests


@pytest.fixture
def anyio_backend():
    return "asyncio"


def race_labels(user) -> list[str]:
    from nicegui import ui

    return sorted(el.text for el in user.find(ui.label).elements if el.text.startswith("Race m"))


def line_for(fleet, name) -> str:
    return f"Race {name}: " + " | ".join(f"{p['job']} ({p['state']})" for p in fleet.group(name)["parts"])


@pytest.mark.anyio
async def test_past_runs_asks_once_per_race_and_opens_no_run_file(page, run_reads, monkeypatch):
    fleet = page.Holder.fleet
    want = {f"m{g}": line_for(fleet, f"m{g}") for g in range(3)}
    assert "m0-late (pending)" in want["m0"]
    asked = []
    real = Fleet.group

    def group(self, name, runs=None, st=None):
        asked.append(name)
        return real(self, name) if runs is None else real(self, name, runs=runs, st=st)

    monkeypatch.setattr(Fleet, "group", group)
    async with page.simulate() as user:
        await page.open_fleet(user)
        await user.should_see("12 runs on record", retries=30)
        assert race_labels(user) == sorted(4 * list(want.values()))  # one line under each run
        asked.clear()
        run_reads["opened"].clear()
        page.setv(user, "fleet-runs-filter", "m0-1")  # (a keystroke draws the list again)
        assert race_labels(user) == [want["m0"]]  # every run of the race, not only those the filter shows
        assert asked == ["m0"]
        page.setv(user, "fleet-runs-filter", "")
        assert sorted(asked) == ["m0", "m0", "m1", "m2"]
        assert run_reads["opened"] == []


@pytest.mark.anyio
async def test_past_runs_is_drawn_again_only_when_something_changed(page, monkeypatch):
    fleet = page.Holder.fleet
    beats, long_dumps = [], []
    real_overview, real_dumps = Fleet.overview, json.dumps

    def dumps(value, *a, **k):
        text = real_dumps(value, *a, **k)
        if k.get("sort_keys") and '"RECORD"' in text:
            long_dumps.append(1)
        return text

    monkeypatch.setattr(Fleet, "overview", lambda self: (beats.append(1), real_overview(self))[1])

    async def two_beats():
        n = len(beats) + 2
        assert await page.wait_until(lambda: len(beats) >= n, 20)
        await asyncio.sleep(0.2)  # (the beat is finished)

    def row(user):  # a redraw makes the rows anew
        return next(iter(user.find(marker="fleet-run-m0-1").elements)).id

    async with page.simulate() as user:
        await page.open_fleet(user)
        await user.should_see("12 runs on record", retries=30)
        first = row(user)
        monkeypatch.setattr(json, "dumps", dumps)
        await two_beats()
        monkeypatch.setattr(json, "dumps", real_dumps)
        assert row(user) == first and long_dumps == []  # the records are not serialised to find that out
        fleet.save_run(dict(fleet.load_run("m0-1"), state="error"))
        await two_beats()
        second = row(user)
        assert second != first and any("m0-1 (error)" in t for t in race_labels(user))
        with fleet.edit() as st:
            st["races"]["m0"]["runs"][-1]["state"] = "failed"
        await two_beats()
        assert row(user) != second and any("m0-late (failed)" in t for t in race_labels(user))


# ---------------------------------------------------------------- 90: the agent


@pytest.fixture
def install(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent, "webui_running", lambda: True)
    monkeypatch.setattr(agent, "supervisorctl", lambda: None)
    for i in range(6):
        d = tmp_path / "output" / f"job{i}"
        d.mkdir(parents=True)
        (d / "status.json").write_text(json.dumps({"state": "done", "step": i, "steps": 9, "run_id": f"id{i}"}),
                                       encoding="utf-8")
        os.utime(d / "status.json", (1000 + i, 1000 + i))
        os.utime(d, (1000 + i, 1000 + i))
    (tmp_path / "output" / "job0" / "status.json").write_text("{}", encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("command", [("snapshot",), ("jobs", "--all")])
def test_the_agent_reads_each_jobs_status_once(install, monkeypatch, capsys, command):
    reads: dict[str, int] = {}
    real = agent.read_json

    def read_json(path, *a, **k):
        if Path(path).name == "status.json":
            name = Path(path).parent.name
            reads[name] = reads.get(name, 0) + 1
        return real(path, *a, **k)

    monkeypatch.setattr(agent, "read_json", read_json)
    assert agent.main(list(command)) == 0
    data = json.loads(capsys.readouterr().out)
    rows = {r["job"]: r for r in (data["jobs"] if command[0] == "snapshot" else data)}
    current = (data.get("job") or {}).get("job") if command[0] == "snapshot" else None
    assert len(rows) == 6 and {n: c - (n == current) for n, c in reads.items()} == {f"job{i}": 1 for i in range(6)}
    for i in range(1, 6):
        d = install / "output" / f"job{i}"
        assert rows[f"job{i}"].items() >= agent.job_line(d, False).items()
        assert rows[f"job{i}"]["step"] == i and rows[f"job{i}"]["run_id"] == f"id{i}"


# ---------------------------------------------------------------- 91 to 96: messages and names without a use


def test_the_download_messages_name_no_button_this_app_does_not_have(tmp_path, monkeypatch):
    from types import SimpleNamespace

    args = SimpleNamespace(dest="", remote=SimpleNamespace(conn={"id": 1}), what=None, step=None)
    monkeypatch.setattr(remote, "fleet_move_in_progress", lambda: {"pid": 1})
    with pytest.raises(SystemExit) as moving:
        remote.cmd_pull(args)
    monkeypatch.setattr(remote, "fleet_move_in_progress", lambda: None)
    monkeypatch.setattr(remote, "pulls_root", lambda: tmp_path / "unplugged")
    with pytest.raises(SystemExit) as missing:
        remote.cmd_pull(args)
    assert "being moved" in str(moving.value) and "unplugged" in str(missing.value)
    for text in (str(moving.value), str(missing.value)):
        assert "Fleet page" not in text and "--dest" in text


def test_names_without_a_use_are_gone():
    pytest.importorskip("nicegui")
    from rulzmusic.webui import fleet_page, vastui

    for module, names in ((fleet_module, ("race_parts", "SERIES_KEPT")), (rulz_market, ("FILTER_BY_KEY",)),
                          (agent, ("PREP_FILE", "ENCODE_FILE")), (music_plan, ("_absolute",)),
                          (vastui, ("CREATE_URL", "BEFORE_QUEUE")), (fleet_page, ("register_routes",))):
        assert [n for n in names if hasattr(module, n)] == []
    assert all(hasattr(fleet_page, n) for n in fleet_page.__all__)
    # what the two agent constants named is looked at through busy()'s own table
    assert {".webui_prep_job.json", ".webui_encode_job.json"} <= {name for _, name in agent.embedded_watch().RECORDS}


def test_a_run_file_that_is_locked_for_a_moment_is_not_left_out(tmp_path, monkeypatch):
    f = Fleet(tmp_path / "vast")
    for key in ("a", "b"):
        f.save_run({"key": key, "job": key, "instance": 1, "state": "running", "first_seen": 1.0})
    whole = f.runs_signature()
    real = os.stat

    def locked(path, *args, **kwargs):
        if str(path).endswith("a.json"):
            raise PermissionError(13, "used by another process")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(fleet_module.os, "stat", locked)
    assert {r["key"] for r in f.runs(instance=1)} == {"a", "b"}
    assert [row[0] for row in f.runs_signature()] == ["a.json", "b.json"] and f.runs_signature() != whole
