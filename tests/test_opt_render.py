"""Work the watcher, the render helper and the run report must not repeat or leave behind: Fleet run records are parsed
once, the helper's work folder goes with the helper, a failed report leaves no figure open."""
import importlib
import json
import os
import threading
import time
import types

import pytest

from test_render_helper import read_json, ready_state, world  # noqa: F401 - world is a fixture
from test_runreport import _run
from test_watchers import run_to, watcher  # noqa: F401 - watcher is a fixture

from rulzmusic import ledger, notify, renderhelper, renderpool, runreport

TRAINING = "Fleet runs are training or starting"
DUE = "Fleet downloads are still due"


# ---------------------------------------------------------------- watchers.py: the Fleet's run records


@pytest.fixture
def fleet(watcher, monkeypatch):  # noqa: F811
    """The watcher with only the Fleet as a source, and a count of the run records it opens."""
    runs = watcher.home / "fleet" / "runs"
    runs.mkdir(parents=True)
    opened = []
    real = watcher.w._read

    def read(path, default):
        if getattr(path, "parent", None) == runs:
            opened.append(path.stem)
        return real(path, default)

    monkeypatch.setattr(watcher.w, "_read", read)
    for name in ("_local", "_sends", "_render"):
        monkeypatch.setattr(watcher.w, name, lambda: [])

    def write(name, age=3600, text=None, **fields):
        path = runs / f"{name}.json"
        path.write_text(json.dumps({"key": name, "state": "done", **fields}) if text is None else text, encoding="utf-8")
        stamp = time.time() - age
        os.utime(path, (stamp, stamp))
        return path

    def look():
        opened.clear()
        return watcher.w.blockers_now(), sorted(opened)

    return types.SimpleNamespace(t=watcher, w=watcher.w, runs=runs, write=write, look=look, opened=opened)


def test_unchanged_run_records_are_parsed_once(fleet):
    for i in range(20):
        fleet.write(f"r{i:02}", log="x" * 1000)
    found, opened = fleet.look()
    assert found == [] and len(opened) == 20
    for _ in range(3):
        assert fleet.look() == ([], [])


def test_changed_added_and_deleted_run_records_are_noticed(fleet):
    fleet.write("a")
    b = fleet.write("b")
    fleet.look()
    fleet.write("a", age=1800, state="running")
    assert fleet.look() == ([TRAINING], ["a"])
    assert fleet.look() == ([TRAINING], [])
    fleet.write("a", age=900, final_pull=True)
    assert fleet.look() == ([DUE], ["a"])
    assert fleet.look() == ([DUE], [])  # the kept fields answer the downloads as well
    fleet.write("a", age=800, final_pull=True, pull_fails=5)
    assert fleet.look() == ([], ["a"])
    fleet.write("c", state="starting")
    assert fleet.look() == ([TRAINING], ["c"])
    (fleet.runs / "c.json").unlink()
    b.unlink()
    assert fleet.look() == ([], [])
    assert [os.path.basename(p) for p in fleet.w._run_files] == ["a.json"]  # nothing kept for a file that is gone


@pytest.mark.parametrize("text", ["{", "[]", "{}", '{"key": "bad"}'])
def test_a_damaged_run_record_blocks_on_every_look(fleet, text):
    fleet.write("good")
    fleet.look()
    fleet.write("bad", text=text)
    for _ in range(3):
        found, opened = fleet.look()
        assert found == ["Could not read Fleet", "Could not read Fleet downloads"] and "bad" in opened
    fleet.write("bad", age=1800)
    assert fleet.look() == ([], ["bad"])


def test_a_young_run_record_is_read_again_every_time(fleet):
    """A rewrite inside one tick of the file system's clock leaves the time and the size as they were."""
    path = fleet.write("young", age=0, state="stopped")
    stamp = os.stat(path)
    assert fleet.look() == ([], ["young"])
    path.write_text(path.read_text(encoding="utf-8").replace("stopped", "running"), encoding="utf-8")
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert fleet.look() == ([TRAINING], ["young"])


def test_a_replaced_record_of_the_same_size_and_time_is_noticed(fleet):
    path = fleet.write("run", state="stopped")
    stamp = os.stat(path)
    fleet.look()
    tmp = path.with_suffix(".tmp")  # as the Fleet writes: a temporary file, then os.replace
    tmp.write_text(path.read_text(encoding="utf-8").replace("stopped", "running"), encoding="utf-8")
    os.utime(tmp, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    if os.stat(tmp).st_ino == stamp.st_ino:
        pytest.skip("this file system gives no file ids")
    os.replace(tmp, path)
    assert fleet.look() == ([TRAINING], ["run"])


def test_the_last_look_before_the_power_action_reads_every_record(fleet):
    """Even a rewrite that no stamp shows (same file, size and time) keeps the PC on."""
    t = fleet.t
    path = fleet.write("run", state="running")
    t.w.after_queue_arm("sleep")
    t.w.tick()
    fleet.write("run", age=1800, state="stopped")
    t.w.tick()
    run_to(t, 90)
    assert t.w.after_queue_view()["state"] == "counting"
    run_to(t, 148)
    stamp = os.stat(path)
    path.write_text(path.read_text(encoding="utf-8").replace("stopped", "running"), encoding="utf-8")
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    fleet.opened.clear()
    run_to(t, 150)
    assert fleet.opened == ["run"]  # the tick itself opened nothing, the last look did
    assert t.calls == []
    view = t.w.after_queue_view()
    assert view["state"] == "waiting" and view["blockers"] == [TRAINING]


# ---------------------------------------------------------------- renderhelper.py: the work folder


def test_the_work_folder_goes_with_the_helper(world):  # noqa: F811
    h = ready_state(world)
    assert (renderhelper.run_folder(h.work_dir, "tok123") / "refs" / "refs.npz").exists()
    other = world.tmp / "43_work"  # another instance's helper may be running
    other.mkdir()
    h.shutdown()
    assert not h.work_dir.exists() and other.exists()
    assert read_json(world.tmp / "status.json")["state"] == "stopped"


def test_the_work_folder_of_a_newer_helper_stays(world):  # noqa: F811
    h = ready_state(world)
    (h.work_dir / renderhelper.OWNER_FILE).write_text("another helper", encoding="utf-8")
    h.shutdown()
    assert (renderhelper.run_folder(h.work_dir, "tok123") / "refs" / "refs.npz").exists()


@pytest.mark.parametrize("who", ["worker", "loop"])
def test_the_work_folder_stays_while_a_thread_still_runs(world, who):  # noqa: F811
    h = ready_state(world)

    class Stuck(threading.Thread):
        def is_alive(self):
            return True

        def join(self, timeout=None):
            pass

    if who == "worker":
        h.worker = Stuck()
    h.shutdown(Stuck() if who == "loop" else None)
    assert (renderhelper.run_folder(h.work_dir, "tok123") / "refs" / "refs.npz").exists()


# ---------------------------------------------------------------- runreport.py: figures of a failed report


@pytest.fixture
def plt():
    import matplotlib
    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot
    pyplot.close("all")
    yield pyplot
    pyplot.close("all")
    runreport._mel_cache.clear()


def _fail_at(monkeypatch, name, call):
    """_Doc.<name> raises after its real work on its `call`-th call."""
    real, calls = getattr(runreport._Doc, name), []

    def failing(self, *a, **k):
        real(self, *a, **k)
        calls.append(1)
        if len(calls) == call:
            raise ValueError("broken layout")

    monkeypatch.setattr(runreport._Doc, name, failing)


@pytest.mark.parametrize("call", [1, 2, 3], ids=["measuring", "drawing", "details"])
def test_a_failed_report_leaves_no_figure_and_no_spectrogram(tmp_path, monkeypatch, plt, call):
    folder = tmp_path / "run"
    _run(folder)
    mine = plt.figure()  # somebody else's figure stays open
    _fail_at(monkeypatch, "thumbs", call)
    with pytest.raises(ValueError, match="broken layout"):
        runreport.make_report(folder)
    assert plt.get_fignums() == [mine.number]
    assert runreport._mel_cache == {}


def test_a_report_closes_each_page_as_it_goes(tmp_path, monkeypatch, plt):
    """Tracking the figures must not keep a long PDF's finished pages in memory."""
    folder = tmp_path / "run"
    _run(folder)
    real, most = runreport._Doc.new_page, []

    def new_page(self):
        real(self)
        most.append((len(plt.get_fignums()), len(getattr(self, "figures", [None] * 2))))

    monkeypatch.setattr(runreport._Doc, "new_page", new_page)
    monkeypatch.setattr(runreport, "PDF_HEIGHT", 4.0)  # many pages
    assert set(runreport.make_report(folder)) == {"png", "pdf"}
    assert len(most) > 4 and max(n for n, _ in most) <= 2 and max(n for _, n in most) <= 2
    assert plt.get_fignums() == [] and runreport._mel_cache == {}


# ---------------------------------------------------------------- code nothing used


def test_unused_names_are_gone():
    assert not hasattr(ledger, "run_costs")
    assert not hasattr(notify, "DEFAULTS") and not hasattr(notify.Notifier, "wants")
    assert not hasattr(renderpool, "GPU_STATES") and not hasattr(renderhelper, "GPU_STATES")
    ctl = importlib.import_module("rulzmusic.renderhelper_ctl")
    assert set(ctl.GPU_STATES) >= {"loading", "ready", "rendering"}  # the one that is used
