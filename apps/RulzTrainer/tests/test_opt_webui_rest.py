"""Work the classic page repeated, counted and not timed: a dataset folder walked once per refresh, the Check report's
`stale` worked out once, the queue tick's two looks at the LoRA tests and Score runs made once, a saved test's status
and spec parsed once per change, the Previous Runs maps and a Fleet run's status.json held in bounded caches, one copy
of tail_lines, fleet_report_missing and the "when did this process start" helper. Each fix has a test that the
answer is the same and one that the answer follows a change."""
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import webui  # noqa: E402
from rulztrainer import datacheck, history, loratest  # noqa: E402


def age(path, seconds: float = 30.0) -> None:
    """Make a file look written `seconds` ago, keeping its size: its stamp is then old enough to be trusted."""
    t = time.time_ns() - int(seconds * 1e9)
    os.utime(path, ns=(t, t))


@pytest.fixture
def reads(monkeypatch):
    """The names of the files read with Path.read_text (status.json, spec.json, ...)."""
    seen: list[str] = []
    real = Path.read_text

    def counting(self, *a, **k):
        seen.append(self.name)
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", counting)
    return seen


# ---------------------------------------------------------------- P3: a dataset folder is walked once per refresh

def _dataset(root: Path) -> Path:
    ds = root / "ds"
    (ds / "sub").mkdir(parents=True)
    (ds / "control").mkdir()
    for name in ("a.png", "b.jpg", "sub/c.png", "control/a.png", "control/b.jpg"):
        Image.new("RGB", (8, 8), "red").save(ds / name)
    (ds / "a.txt").write_text("a caption", encoding="utf-8")
    (ds / "sub" / "c.json").write_text("{}", encoding="utf-8")
    (ds / "control" / "a.txt").write_text("a caption", encoding="utf-8")
    (ds / "voice1.wav").write_bytes(b"RIFF")
    (ds / "voice2.mp3").write_bytes(b"ID3")
    return ds


def _refresh(paths, cdirs):
    """What the Dataset tab's refresh computes: the cards, and the counts the picker shows."""
    both = getattr(webui, "dataset_cards_counts", None)
    if both is not None:
        return both(paths, 4, None, cdirs)
    return webui.dataset_cards(paths), webui.dataset_counts(paths, cdirs)


def _count_walks(monkeypatch) -> list:
    walks = []
    real = webui.list_dataset_images

    def counting(folder, *a, **k):
        walks.append(str(folder))
        return real(folder, *a, **k)

    monkeypatch.setattr(webui, "list_dataset_images", counting)
    return walks


def test_a_refresh_of_the_dataset_cards_walks_each_folder_once(tmp_path, monkeypatch):
    ds = _dataset(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    Image.new("RGB", (8, 8)).save(other / "x.png")
    walks = _count_walks(monkeypatch)
    _refresh([str(ds), str(other), str(tmp_path / "missing")], {})
    assert sorted(walks) == sorted([str(ds), str(other), str(tmp_path / "missing")])


def test_the_cards_and_the_counts_are_what_separate_walks_gave(tmp_path):
    ds = _dataset(tmp_path)
    paths = [str(ds), str(tmp_path / "missing")]
    for cdirs in ({}, {str(ds): "control"}):
        cards, counts = _refresh(paths, cdirs)
        images = webui.list_dataset_images(str(ds))  # (the cards never leave a control folder out)
        sounds = webui.list_dataset_images(str(ds), exts=set(webui.AUDIO_EXTS))
        assert len(sounds) == 2
        card = cards[0]
        assert [card["path"], card["name"], card["images"], card["recordings"], card["here"]] == \
            [str(ds), "ds", len(images), len(sounds), True]
        assert card["captioned"] == sum(1 for p in images if webui._captioned(p))
        assert cards[1]["images"] == 0 and cards[1]["here"] is False
        counted = webui.list_dataset_images(str(ds), cdirs.get(str(ds), ""))
        assert counts == {str(ds): (len(counted), sum(1 for p in counted if webui._captioned(p)))}
        assert counts == webui.dataset_counts(paths, cdirs)
        assert cards == webui.dataset_cards(paths)
    # with the control folder left out the counts are smaller than the cards' (as the two walks gave)
    cards, counts = _refresh(paths, {str(ds): "control"})
    assert counts[str(ds)][0] == cards[0]["images"] - 2


def test_the_counts_follow_a_picture_added_after_a_refresh(tmp_path):
    ds = _dataset(tmp_path)
    first = _refresh([str(ds)], {})[1][str(ds)]
    Image.new("RGB", (8, 8)).save(ds / "new.png")
    assert _refresh([str(ds)], {})[1][str(ds)][0] == first[0] + 1


def test_the_dataset_summary_lists_the_folder_once(tmp_path, monkeypatch):
    ds = _dataset(tmp_path)
    walks = _count_walks(monkeypatch)
    info = webui.dataset_summary(str(ds), "control")
    assert len(walks) == 1
    assert info["images"] == 3 and info["recordings"] == 2 and info["captioned"] == 2
    assert [p.name for p in info["sample"]] == ["a.png", "b.jpg", "c.png"]


# ---------------------------------------------------------------- P33b: the report's `stale` once

def _saved_report(ds: Path) -> None:
    stamps = {"a.png": datacheck.stamp_of(ds / "a.png")}
    folder = ds / datacheck.CACHE_DIR
    folder.mkdir(exist_ok=True)
    (folder / datacheck.REPORT_FILE).write_text(json.dumps({"version": datacheck.VERSION, "stamps": stamps}),
                                                encoding="utf-8")


def test_the_saved_report_is_checked_for_staleness_once(tmp_path, monkeypatch):
    ds = tmp_path / "edits"
    (ds / "control").mkdir(parents=True)
    Image.new("RGB", (8, 8), "blue").save(ds / "a.png")
    Image.new("RGB", (8, 8), "green").save(ds / "control" / "a.png")
    _saved_report(ds)
    calls = []
    real = datacheck.is_stale
    monkeypatch.setattr(datacheck, "is_stale", lambda *a, **k: calls.append(k.get("exclude_dirs")) or real(*a, **k))
    rep = webui.load_dataset_check(ds, "control")
    assert rep["stale"] is False  # (the control picture is not the dataset's)
    assert len(calls) == 1
    calls.clear()
    assert webui.load_dataset_check(ds)["stale"] is True  # (without the control folder left out it is another picture)
    assert len(calls) == 1
    Image.new("RGB", (9, 9), "red").save(ds / "b.png")
    assert webui.load_dataset_check(ds, "control")["stale"] is True  # a picture added


# ---------------------------------------------------------------- P5: the queue tick looks at tests and Score runs once

class _Queue:
    moved_aside = None

    def __init__(self):
        self.running = []

    def advance(self, running, start):
        self.running.append(running)

    def snapshot(self, strict=False):
        return {"waiting": [], "paused": False, "recent": []}


@pytest.fixture
def tick(monkeypatch):
    """_queue_tick_locked with a queue that starts nothing; the calls of lt_live_test and sf_holder_text counted."""
    calls = {"lt": 0, "sf": 0}
    state = {"lt": None, "sf": None, "running": False}
    queue = _Queue()
    posted = []

    def lt(*a, **k):
        calls["lt"] += 1
        return state["lt"]

    def sf():
        calls["sf"] += 1
        return state["sf"]

    monkeypatch.setattr(webui, "QUEUE", queue)
    monkeypatch.setattr(webui, "reattach_job", lambda *a, **k: None)
    monkeypatch.setattr(webui, "_running", lambda: state["running"])
    monkeypatch.setattr(webui, "_job_pid", lambda: None)
    monkeypatch.setattr(webui, "lt_live_test", lt)
    monkeypatch.setattr(webui, "sf_holder_text", sf)
    monkeypatch.setattr(webui, "notify_post", lambda event: posted.append(event))
    monkeypatch.setattr(webui, "slow_notify", lambda: None)
    monkeypatch.setattr(webui.AFTER_QUEUE, "on_queue_empty", lambda: None)
    monkeypatch.setitem(webui._queue_empty, "was", False)
    monkeypatch.setattr(webui.JOB, "watched", {}, raising=False)

    def run():
        webui._queue_tick_locked()
        return calls["lt"], calls["sf"]

    run.state, run.queue, run.posted, run.calls = state, queue, posted, calls
    return run


def test_an_idle_tick_looks_at_the_tests_and_score_runs_once(tick):
    assert tick() == (1, 1)
    assert tick.queue.running == [False]
    assert [e["kind"] for e in tick.posted] == ["queue_empty"]  # (nothing waits, nothing runs: the queue is empty)


def test_a_tick_with_a_test_running_asks_once_and_holds_the_queue(tick):
    tick.state["lt"] = "t1"
    assert tick() == (1, 0)
    assert tick.queue.running == [True] and tick.posted == []


def test_a_tick_with_a_score_run_holding_a_gpu_asks_once_and_holds_the_queue(tick):
    tick.state["sf"] = "a Score sample folders run uses it"
    assert tick() == (1, 1)
    assert tick.queue.running == [True] and tick.posted == []


def test_a_tick_while_a_run_goes_asks_neither(tick):
    tick.state["running"] = True
    assert tick() == (0, 0)
    assert tick.queue.running == [True] and tick.posted == []


def test_a_run_that_ended_inside_the_tick_is_still_checked_for_tests(tick, monkeypatch):
    answers = iter([True, False])  # _running(): at the top of the tick, then once the queue was advanced
    monkeypatch.setattr(webui, "_running", lambda: next(answers, False))
    tick.state["lt"] = "t1"
    assert tick() == (1, 0)
    assert tick.queue.running == [True] and tick.posted == []


# ---------------------------------------------------------------- P24: a saved test's files parsed once per change

def _test_dir(root: Path, tid: str, state: str = "done", name: str = "a test", pid=None, old: bool = True) -> Path:
    d = root / "output" / "_tests" / tid
    d.mkdir(parents=True, exist_ok=True)
    (d / "spec.json").write_text(json.dumps({"name": name, "created": "2026-12-22T10:00:00Z"}), encoding="utf-8")
    (d / "status.json").write_text(json.dumps({"state": state, "pid": pid}), encoding="utf-8")
    if old:
        age(d / "spec.json")
        age(d / "status.json")
    return d


def _json_reads(reads) -> int:
    return sum(1 for n in reads if n in ("status.json", "spec.json"))


def test_list_tests_parses_each_file_once_while_it_is_unchanged(tmp_path, reads):
    for i in range(6):
        _test_dir(tmp_path, f"t{i}", name=f"test {i}")
    first = loratest.list_tests(tmp_path)
    assert _json_reads(reads) == 12
    reads.clear()
    for _ in range(3):
        assert loratest.list_tests(tmp_path) == first
    assert _json_reads(reads) == 0
    assert [t["name"] for t in first] == [f"test {i}" for i in (5, 4, 3, 2, 1, 0)]
    assert {t["state"] for t in first} == {"done"}


def test_list_tests_follows_a_changed_status_and_a_new_test(tmp_path, reads):
    d = _test_dir(tmp_path, "t1", state="rendering", pid=os.getpid())
    loratest.list_tests(tmp_path)
    (d / "status.json").write_text(json.dumps({"state": "done", "pid": None}), encoding="utf-8")  # (another size)
    assert loratest.list_tests(tmp_path)[0]["state"] == "done"
    _test_dir(tmp_path, "t2", name="newer")
    assert [t["id"] for t in loratest.list_tests(tmp_path)] == ["t2", "t1"]


def test_a_status_written_a_moment_ago_is_read_again_even_at_the_same_size(tmp_path):
    d = _test_dir(tmp_path, "t1", state="failed", old=False)
    assert loratest.list_tests(tmp_path)[0]["state"] == "failed"
    (d / "status.json").write_text(json.dumps({"state": "stopped", "pid": None}), encoding="utf-8")  # (same size)
    assert len(json.dumps({"state": "failed", "pid": None})) + 1 == len(json.dumps({"state": "stopped", "pid": None}))
    (d / "status.json").write_text(json.dumps({"state": "refused", "pid": None}), encoding="utf-8")  # (same size)
    assert loratest.list_tests(tmp_path)[0]["state"] == "refused"
    (d / "status.json").write_text(json.dumps({"state": "stopped", "pid": None}), encoding="utf-8")
    assert loratest.list_tests(tmp_path)[0]["state"] == "stopped"


def test_a_test_whose_process_died_reads_failed_without_its_file_changing(tmp_path, monkeypatch, reads):
    _test_dir(tmp_path, "t1", state="rendering", pid=4242)
    alive = {"yes": True}
    monkeypatch.setattr(loratest, "pid_alive", lambda pid, created=None: alive["yes"])
    assert loratest.list_tests(tmp_path)[0]["state"] == "rendering"
    alive["yes"] = False
    reads.clear()
    assert loratest.list_tests(tmp_path)[0]["state"] == "failed"
    assert _json_reads(reads) == 0


def test_a_queued_test_with_no_pid_turns_failed_as_its_status_ages(tmp_path, monkeypatch):
    _test_dir(tmp_path, "t1", state="queued", pid=None, old=False)
    monkeypatch.setattr(time, "time", lambda: Path(tmp_path / "output" / "_tests" / "t1" / "status.json").stat().st_mtime
                        + loratest.QUEUED_START_GAP + 5)
    assert loratest.list_tests(tmp_path)[0]["state"] == "failed"


def test_a_deleted_test_leaves_nothing_behind_and_the_rows_are_bounded(tmp_path, monkeypatch):
    for i in range(4):
        _test_dir(tmp_path, f"t{i}")
    loratest.list_tests(tmp_path)
    prefix = os.path.join(str(tmp_path / "output" / "_tests"), "")
    held = lambda: [k for k in loratest._slim_rows if k.startswith(prefix)]  # noqa: E731
    assert len(held()) == 8
    import shutil

    shutil.rmtree(tmp_path / "output" / "_tests" / "t1")
    loratest.list_tests(tmp_path)
    assert len(held()) == 6 and not [k for k in held() if os.sep + "t1" + os.sep in k]
    monkeypatch.setattr(loratest, "SLIM_KEPT", 3)
    for i in range(10, 16):
        _test_dir(tmp_path, f"t{i}")
    loratest.list_tests(tmp_path)
    assert len(loratest._slim_rows) <= 3


def test_a_row_kept_for_other_keys_is_not_handed_out(tmp_path):
    p = tmp_path / "status.json"
    p.write_text(json.dumps({"state": "running", "pid": 12, "pid_created": 3.5}), encoding="utf-8")
    os.utime(p, (time.time() - 60, time.time() - 60))
    assert loratest.read_json_slim(p, ("state",))[0] == {"state": "running"}
    assert loratest.read_json_slim(p, loratest.STATUS_KEYS)[0] == {"state": "running", "pid": 12, "pid_created": 3.5}


def test_threads_listing_the_tests_at_once_agree(tmp_path):
    for i in range(8):
        _test_dir(tmp_path, f"t{i}")
    expected = loratest.list_tests(tmp_path)
    out, errors = [], []

    def work():
        try:
            for _ in range(20):
                out.append(loratest.list_tests(tmp_path))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=work) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == [] and all(r == expected for r in out)


def test_the_live_test_check_parses_each_status_once_while_it_is_unchanged(tmp_path, reads, monkeypatch):
    for i in range(5):
        _test_dir(tmp_path, f"t{i}", state="done")
    root = tmp_path / "output" / "_tests"
    assert webui.lt_live_test(root) is None
    assert _json_reads(reads) == 5
    reads.clear()
    for _ in range(3):
        assert webui.lt_live_test(root) is None
    assert _json_reads(reads) == 0


def test_the_live_test_check_sees_a_test_start_and_end(tmp_path, monkeypatch):
    root = tmp_path / "output" / "_tests"
    d = _test_dir(tmp_path, "t1", state="done")
    assert webui.lt_live_test(root) is None
    (d / "status.json").write_text(json.dumps({"state": "rendering", "pid": os.getpid()}), encoding="utf-8")
    assert webui.lt_live_test(root) == "t1"
    age(d / "status.json")
    assert webui.lt_live_test(root) == "t1"
    monkeypatch.setattr(loratest, "pid_alive", lambda pid, created=None: False)  # (the process died: its file did not change)
    assert webui.lt_live_test(root) is None


def test_the_saved_tests_of_an_instance_are_parsed_once_too(tmp_path, reads):
    pulls = tmp_path / "pulls"
    for i, state in enumerate(("done", "rendering")):
        d = pulls / "12345" / "_tests" / f"t{i}"
        d.mkdir(parents=True)
        (d / "spec.json").write_text(json.dumps({"name": f"remote {i}", "created": "2026-12-22T10:00:00Z"}),
                                     encoding="utf-8")
        (d / "status.json").write_text(json.dumps({"state": state, "pid": 99999999}), encoding="utf-8")
        age(d / "spec.json")
        age(d / "status.json")
    first = webui.lt_list_tests(pulls=pulls, base=tmp_path / "none")
    assert [(t["id"], t["name"], t["state"], t["instance"]) for t in first] == \
        [("t1", "remote 1", "rendering", "12345"), ("t0", "remote 0", "done", "12345")]
    reads.clear()
    assert webui.lt_list_tests(pulls=pulls, base=tmp_path / "none") == first
    assert _json_reads(reads) == 0


# ---------------------------------------------------------------- P28: the maps folders held for Previous Runs

def _maps_folder(root: Path, name: str) -> Path:
    d = root / name
    d.mkdir()
    for f in ("probes.json", "maps.jsonl"):
        (d / f).write_text("{}", encoding="utf-8")
        age(d / f)
    return d


def test_the_maps_cache_keeps_what_is_drawn_and_a_few_more(tmp_path, monkeypatch):
    read = []
    monkeypatch.setattr(webui, "read_maps_dir", lambda d: read.append(str(d)) or {"probes": [1], "dir": str(d)})
    folders = [_maps_folder(tmp_path, f"m{i}") for i in range(12)]
    cache = webui.MapsCache()
    for d in folders:  # (a page looking at one run after another, each ticked alone)
        cache.get(d)
        cache.trim([d])
    assert len(cache._items) <= 1 + cache.MORE
    held = set(cache._items)
    assert held == {str(d) for d in folders[-4:]}
    read.clear()
    for d in folders[-4:]:
        cache.get(d)
    assert read == []  # (the last few are not read again)
    cache.get(folders[0])
    assert read == [str(folders[0])]


def test_the_maps_cache_keeps_every_folder_that_is_drawn_together(tmp_path, monkeypatch):
    monkeypatch.setattr(webui, "read_maps_dir", lambda d: {"probes": [1], "dir": str(d)})
    folders = [_maps_folder(tmp_path, f"m{i}") for i in range(9)]
    cache = webui.MapsCache()
    first = [cache.get(d) for d in folders]
    cache.trim(folders)
    assert [cache.get(d) for d in folders] == first and all(a is b for a, b in zip(first, [cache.get(d) for d in folders]))


def test_the_maps_cache_reads_a_folder_again_when_its_files_change(tmp_path, monkeypatch):
    read = []
    monkeypatch.setattr(webui, "read_maps_dir", lambda d: read.append(str(d)) or {"probes": [1]})
    d = _maps_folder(tmp_path, "m")
    cache = webui.MapsCache()
    cache.get(d)
    cache.get(d)
    assert len(read) == 1
    with open(d / "maps.jsonl", "a", encoding="utf-8") as f:
        f.write('{"step": 10}\n')
    cache.get(d)
    assert len(read) == 2
    (d / "probes.json").write_text('{"a": 1}', encoding="utf-8")  # (a moment ago: the stamp may repeat in the tick)
    cache.get(d)
    cache.get(d)
    assert len(read) == 4  # (read again each time until the stamp is old enough to trust)
    cache.clear()
    assert cache._items == {}


# ---------------------------------------------------------------- P29: one parse of a Fleet run's status.json

@pytest.fixture
def fleet_caches():
    names = ("_FLEET_STATUS", "_STATUS_PROBES", "_STATUS_CLOCKS", "_FLEET_SWEEPS")
    for n in names:
        getattr(webui, n, {}).clear()
    yield
    for n in names:
        getattr(webui, n, {}).clear()


STATUS = {"probes": [{"step": 10, "combined": 50.0}, {"step": None}, "x", {"step": 20, "combined": 60.0}],
          "clock": {"seconds": 12.0}, "clock_racers": None, "clock_of": "run", "race": {"names": ["a", "b"]},
          "region_sweep": {"history": [{"step": 5, "train": {"face": 0.5}, "held": {"face": 0.4}}]}}


def _fleet_folder(root: Path, name: str, status=None, old: bool = True) -> Path:
    d = root / name
    d.mkdir()
    (d / "status.json").write_text(json.dumps(STATUS if status is None else status), encoding="utf-8")
    if old:
        age(d / "status.json")
    return d


def _fleet_views(d: Path):
    return (webui.fleet_full_probes(d), webui._fleet_status_fields(d), webui.fleet_sweeps(d),
            webui.fleet_run_clock(d, {"clock": "record"}))


def test_a_fleet_runs_status_is_parsed_once_for_the_three_views(tmp_path, reads, fleet_caches):
    d = _fleet_folder(tmp_path, "run")
    probes, fields, sweeps, clock = _fleet_views(d)
    assert reads.count("status.json") == 1
    reads.clear()
    assert _fleet_views(d)[0] == probes
    assert reads.count("status.json") == 0
    assert probes == [{"step": 10, "combined": 50.0}, {"step": 20, "combined": 60.0}]
    assert fields == {"clock": {"seconds": 12.0}, "clock_racers": None, "clock_of": "run", "race_names": ["a", "b"]}
    assert sweeps == history.sweep_series(STATUS, d)
    assert clock == {"clock": {"seconds": 12.0}, "clock_racers": None, "clock_of": "run"}


def test_a_changed_fleet_status_is_read_again(tmp_path, fleet_caches):
    d = _fleet_folder(tmp_path, "run")
    assert len(webui.fleet_full_probes(d)) == 2
    (d / "status.json").write_text(json.dumps({**STATUS, "probes": [{"step": 1}], "clock": {"seconds": 99.0}}),
                                   encoding="utf-8")
    assert webui.fleet_full_probes(d) == [{"step": 1}]
    assert webui._fleet_status_fields(d)["clock"] == {"seconds": 99.0}
    (d / "status.json").unlink()
    assert webui.fleet_full_probes(d) == [] and webui._fleet_status_fields(d) == {} and webui.fleet_sweeps(d) == []


def test_a_fleet_status_written_a_moment_ago_is_read_again_at_the_same_size(tmp_path, fleet_caches):
    d = _fleet_folder(tmp_path, "run", {"probes": [{"step": 1}], "clock": 1}, old=False)
    assert webui.fleet_full_probes(d) == [{"step": 1}]
    (d / "status.json").write_text(json.dumps({"probes": [{"step": 2}], "clock": 1}), encoding="utf-8")  # same size
    assert webui.fleet_full_probes(d) == [{"step": 2}]
    (d / "status.json").write_text(json.dumps({"probes": [{"step": 3}], "clock": 1}), encoding="utf-8")
    assert webui._fleet_status_fields(d)["clock"] == 1 and webui.fleet_full_probes(d) == [{"step": 3}]


def test_the_fleet_status_cache_is_bounded_and_dead_ends_are_not_kept(tmp_path, fleet_caches):
    folders = [_fleet_folder(tmp_path, f"run{i}") for i in range(webui._FLEET_STATUS_KEEP + 7)]
    for d in folders:
        webui.fleet_full_probes(d)
        webui.fleet_sweeps(d)
    assert len(webui._FLEET_STATUS) == webui._FLEET_STATUS_KEEP
    assert len(webui._FLEET_SWEEPS) == webui._FLEET_STATUS_KEEP
    torn = tmp_path / "torn"
    torn.mkdir()
    (torn / "status.json").write_text('{"probes": [', encoding="utf-8")
    age(torn / "status.json")
    assert webui.fleet_full_probes(torn) == [] and str(torn / "status.json") not in webui._FLEET_STATUS


def test_threads_asking_for_a_fleet_status_agree(tmp_path, fleet_caches):
    folders = [_fleet_folder(tmp_path, f"run{i}") for i in range(30)]
    errors = []

    def work():
        try:
            for d in folders * 2:
                assert len(webui.fleet_full_probes(d)) == 2
                assert webui._fleet_status_fields(d)["race_names"] == ["a", "b"]
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=work) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == [] and len(webui._FLEET_STATUS) <= webui._FLEET_STATUS_KEEP


# ---------------------------------------------------------------- P73: one copy of tail_lines and fleet_report_missing

def test_tail_lines_is_the_new_uis_one(tmp_path):
    from rulztrainer.app import runs

    assert webui.tail_lines is runs.tail_lines
    p = tmp_path / "t.log"
    p.write_text("\n".join(f"line {i}" for i in range(500)) + "\n", encoding="utf-8")
    assert webui.tail_lines(p, 3) == ["line 497", "line 498", "line 499"]
    assert webui.tail_lines(p, 700, chunk=64)[:2] == ["line 0", "line 1"]
    assert webui.tail_lines(tmp_path / "missing.log", 5) == []


def test_fleet_report_missing_is_the_new_uis_rule(tmp_path):
    from rulztrainer.app import fleetroutes

    full = tmp_path / "full"
    (full / "probes").mkdir(parents=True)
    (full / "probes" / "a.png").write_bytes(b"x")
    (full / "config.yaml").write_text("training_maps: true\n", encoding="utf-8")
    (full / "status.json").write_text("{}", encoding="utf-8")
    bare = tmp_path / "bare"
    bare.mkdir()
    for folder, rec in ((full, None), (bare, {"config": {"training_maps": True}}), (None, None),
                        (tmp_path / "gone", {"config": {"training_maps": True}}), (bare, None)):
        assert webui.fleet_report_missing(folder, rec) == fleetroutes.report_missing(folder, rec)
    assert webui.fleet_report_missing(full) == ["maps"]
    assert webui.fleet_report_missing(bare) == ["logs", "probes"]
    assert webui.fleet_report_kinds(full) == ["logs", "maps"]


# ---------------------------------------------------------------- P74: one "when did this process start"

def test_one_process_created_serves_the_webui_the_cleanup_lock_and_score_runs():
    from rulztrainer import modelstore, procs, scoreruns

    assert webui._process_created is procs.process_created is webui.it_pid_created
    assert scoreruns._created_of is procs.process_created and modelstore.process_created is procs.process_created
    import psutil

    assert procs.process_created(os.getpid()) == psutil.Process(os.getpid()).create_time()
    assert procs.process_created(2 ** 30 + 7) is None
    assert procs.process_created("not a pid") is None


def test_process_created_is_none_without_psutil(monkeypatch):
    from rulztrainer import procs

    monkeypatch.setitem(sys.modules, "psutil", None)  # (the import fails)
    assert procs.process_created(os.getpid()) is None


def test_fleet_report_missing_asks_the_new_uis_function(tmp_path, monkeypatch):
    from rulztrainer.app import fleetroutes

    monkeypatch.setattr(fleetroutes, "report_missing", lambda folder, rec=None: ["the app's answer"])
    assert webui.fleet_report_missing(tmp_path) == ["the app's answer"]
    assert webui.fleet_report_kinds(tmp_path) == ["logs", "the app's answer"]
