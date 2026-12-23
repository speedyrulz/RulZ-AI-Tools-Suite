"""Fleet.events() reads events.jsonl once and then only what was added to it: the Fleet page asks twice every 3 s per open
page, the daemon every second, and the file only grows. Every answer must be what reading the whole file would say
(the ORACLE below is the old way, kept here). No vast.ai, no network, no GPU."""
import json
import os
import sys
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

from rulz_fleet import WAIT_KINDS, Fleet  # noqa: E402

KINDS = ["run_started", "download", "watch", "instance_up", "run_done", "send_alert"]
LONG_AGO = 1_600_000_000 * 10**9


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


def add(path: Path, *lines: str, end: str = "\n") -> None:
    """Lines appended as the Fleet's writer does (end: what follows the last one)."""
    with open(path, "ab") as f:
        f.write(("\n".join(lines) + (end if lines else "")).encode("utf-8"))


def fill(path: Path, first: int, last: int) -> None:
    add(path, *[line_of(i) for i in range(first, last + 1)])


def count(fl: Fleet, after=0, kinds=None) -> int:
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
            assert outcome(lambda: count(fl, after, kinds)) == want, (after, kinds)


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
        count(fl, after=0, kinds=WAIT_KINDS)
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
    assert fl.events() == [] and count(fl) == 0  # (no file yet)
    same(fl)
    fill(fl.events_file, 1, 30)
    same(fl)
    fill(fl.events_file, 31, 60)
    same(fl)
    add(fl.events_file, "this is not json", "", '{"seq": 61, "kind": "watch", "broken": ', line_of(62), line_of(63, "watch"))
    same(fl)
    add(fl.events_file, '{"no_seq": true}', '{"seq": 0, "kind": "watch"}', '{"seq": 64}')  # (lines without a kind or a number)
    same(fl)
    assert fl.events(after=63) == [{"seq": 64}]


def test_a_half_written_last_line_waits_for_the_rest(fl):
    """It is not an event until it parses; once its newline comes it is one, and it was never counted twice."""
    fl.home.mkdir(parents=True)
    fill(fl.events_file, 1, 20)
    fl.events()
    whole = line_of(21, "watch")
    add(fl.events_file, whole[:25], end="")  # (the writer is half way)
    same(fl)
    assert [e["seq"] for e in fl.events(after=20)] == []
    add(fl.events_file, whole[25:])
    same(fl)
    assert [e["seq"] for e in fl.events(after=20)] == [21]
    add(fl.events_file, line_of(22))
    same(fl)
    assert [e["seq"] for e in fl.events(after=19)] == [20, 21, 22]


def test_a_whole_last_line_without_its_newline_is_an_event_as_before(fl):
    fl.home.mkdir(parents=True)
    fill(fl.events_file, 1, 5)
    add(fl.events_file, line_of(6, "watch"), end="")
    same(fl)
    assert [e["seq"] for e in fl.events(after=4)] == [5, 6]
    add(fl.events_file, "")  # (its newline arrives)
    same(fl)
    assert [e["seq"] for e in fl.events(after=4)] == [5, 6]
    fill(fl.events_file, 7, 8)
    same(fl)
    assert count(fl, after=0) == 8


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
    assert fl.events() == [] and count(fl) == 0
    fill(fl.events_file, 7, 9)
    same(fl)
    assert [e["seq"] for e in fl.events()] == [7, 8, 9]


def test_events_out_of_order_are_filtered_one_by_one(fl):
    """A seq that goes down (a state file that was lost and numbered again) is not a reason to skip a line."""
    fl.home.mkdir(parents=True)
    add(fl.events_file, *[line_of(i) for i in (1, 2, 3, 4, 2, 3, 9, 5, 6, 10)])
    same(fl)
    assert [e["seq"] for e in fl.events(after=3)] == [4, 9, 5, 6, 10]
    add(fl.events_file, line_of(1), line_of(11))
    same(fl)


@pytest.mark.parametrize("odd", ['[1, 2]', '12', '{"seq": "7", "kind": "watch"}', '{"seq": null}', '{"seq": 5, "kind": 3}',
                                 '{"seq": 2.5, "kind": "watch"}', '{"seq": true}'])
def test_a_line_that_is_not_an_event_makes_the_same_answers_or_errors_as_before(fl, odd):
    fl.home.mkdir(parents=True)
    fill(fl.events_file, 1, 6)
    fl.events()
    add(fl.events_file, odd)
    same(fl)
    fill(fl.events_file, 7, 9)
    same(fl)


def test_what_is_returned_is_the_callers_own(fl):
    fl.home.mkdir(parents=True)
    add(fl.events_file, line_of(1, "instance_destroyed_after_run", sends=["a", "b"]), line_of(2))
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
    assert fl.read()["seq"] == 6 and count(fl, after=3, kinds=WAIT_KINDS) == 3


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
    assert fl.events() == [] and count(fl) == 0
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
            add(fl.events_file, line_of(n))
    finally:
        stop.set()
        for t in threads:
            t.join()
    assert problems == [] and len(fl.events()) == 150
