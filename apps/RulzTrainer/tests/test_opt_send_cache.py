"""SendManager's sends.json is parsed once per version of the file, not once per look: the page poll (every 2 s per page),
the sends loop (every 3 s) and the notice check read it constantly. What a look answers must stay what the file says,
whoever wrote it last. No vast.ai, no network, no GPU: the manager has a real Fleet and Market on an empty folder and
nothing here calls them."""
import copy
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_send as send_module  # noqa: E402
from rulz_send import STEP_KEYS, SendError, SendManager  # noqa: E402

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
    assert manager.errors == [] and count.ids == {"s0090"}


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
