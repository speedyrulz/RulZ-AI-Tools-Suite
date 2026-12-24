"""Restore points and the run review in the main window: every way captions are written for many images puts the old
ones on disk first, every end of a job closes its point, and a point that can't be saved asks before anything is
written. Local runs talk to tests/pretend_llama_server.py, vast.ai runs to fakes."""
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication, QMessageBox, QPlainTextEdit

from captioner import compare_dialog, config, edits, main_window, model, restore, theme, vast
from captioner.bulk_dialog import BulkEditDialog
from captioner.compare_dialog import CompareDialog
from captioner.model import ERROR, IDLE, QUEUED
from captioner.restore_dialog import NOTE, TICK, RestoreDialog
from captioner.review_window import ReviewWindow
from captioner.rules_dialog import RemoveBannedDialog

sys.path.insert(0, os.path.dirname(__file__))
from test_vast import FakeApi, FakeRemote, M9, ThreadReaper, results_for  # noqa: E402
from test_window import _image  # noqa: E402

PRETEND = Path(__file__).with_name("pretend_llama_server.py")


# --------------------------------------------------------------------------- set-up
@pytest.fixture(autouse=True)
def app_dir(monkeypatch, tmp_path):
    """Its own app folder: the points of one test are not another's. No network but the pretend server's."""
    folder = tmp_path / "appdata"
    folder.mkdir()
    monkeypatch.setattr(config, "APP_DIR", folder)

    def refuse(*a, **k):
        raise AssertionError("network use in a test")
    monkeypatch.setattr(vast.requests, "request", refuse)
    monkeypatch.setattr(vast, "_key_files", lambda: [])
    monkeypatch.delenv("VAST_API_KEY", raising=False)
    monkeypatch.setattr(main_window.MainWindow, "_show_log", lambda self: None)
    theme.set_look(False, 90)  # whatever look the test before left
    yield folder
    # the window is deleted now, not at the end of the whole run: every restyle in another test would restyle it too
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def pump(until, seconds=20):
    end = time.monotonic() + seconds
    while not until():
        assert time.monotonic() < end, "timed out"
        QApplication.processEvents()
        time.sleep(0.003)


@pytest.fixture
def w(win):
    yield win
    win.engine.cancel()
    win.vast.abandon()
    pump(lambda: not win.engine.active and not win.vast.active)
    win._end_job_point()
    win.put_done()


@pytest.fixture
def server(tmp_path, monkeypatch):
    """The pretend llama-server, as an external backend. start(DELAY=...) gives its URL."""
    procs = []

    def start(**env):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        procs.append(subprocess.Popen(
            [sys.executable, str(PRETEND), "--port", str(port)],
            env=dict(os.environ, PRETEND_LOG=str(tmp_path / "requests.jsonl"),
                     **{"PRETEND_" + k: str(v) for k, v in env.items()})))
        end = time.monotonic() + 20
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), 0.5).close()
                return f"http://127.0.0.1:{port}"
            except OSError:
                assert time.monotonic() < end, "the pretend server did not start"
                time.sleep(0.05)
    yield start
    for p in procs:
        p.kill()
        p.wait()


class Boxes:
    """Answers QMessageBox.exec() with the button of the next text, and records what was asked."""

    def __init__(self, monkeypatch):
        self.answers, self.texts, self.clicked, self.meanwhile = [], [], None, None
        monkeypatch.setattr(QMessageBox, "exec", lambda box: self.run_box(box))
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: self.clicked)

    def run_box(self, box):
        self.texts.append(box.text())
        assert self.answers, f"a box nobody expected: {box.text()}"
        if self.meanwhile:
            self.meanwhile()
        want = self.answers.pop(0)
        if want == "Esc":
            self.clicked = box.escapeButton()
        elif want == "Enter":
            self.clicked = box.defaultButton()
        else:
            self.clicked = next(b for b in box.buttons() if b.text().replace("&", "") == want)
        return 0


@pytest.fixture
def ask(monkeypatch):
    return Boxes(monkeypatch)


@pytest.fixture
def full(monkeypatch):
    """No restore point can be made: the disk is full."""
    def begin(*a, **k):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(restore, "begin", begin)


@pytest.fixture
def cut(monkeypatch):
    """Caption files are held open by another program, so they are written in place, and the disk is full: writing one
    leaves only the first cut.left bytes of the new text (None: it fails before the file is touched). cut.on = False:
    the disk has room again."""
    class Cut:
        left, on = 0, True
    replace, in_place = os.replace, model._write_in_place

    def held(a, b):
        if Cut.on and str(b).endswith(".txt"):
            raise PermissionError(13, "in use")
        return replace(a, b)

    def write(path, data):
        if not Cut.on:
            return in_place(path, data)
        if Cut.left is not None:
            in_place(path, data[:Cut.left])
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(model.os, "replace", held)
    monkeypatch.setattr(model, "_write_in_place", write)
    monkeypatch.setattr(model, "REPLACE_WAIT", 0)
    return Cut


def bring_back(w, monkeypatch, id):
    """Restore everything of the point `id` in the Restore points window, "Changed since" too. Returns the notes."""
    notes = []

    def use(d):
        d.show()
        pump(lambda: not d.busy())
        d.list.setCurrentRow([i.id for i in d.infos].index(id))
        pump(lambda: not d.busy())
        for r in range(d.model.rowCount()):
            notes.append(d.model.index(r, NOTE).data())
            d.model.setData(d.model.index(r, TICK), Qt.Checked, Qt.CheckStateRole)
        d.restore_ticked()
        pump(lambda: not d.busy())
        d.close()
    with monkeypatch.context() as m:
        m.setattr(RestoreDialog, "exec", use)
        w.open_restore_points()
    return notes


def add(w, tmp_path, captions):
    """{name: caption or None} as images in the list. Returns {name: path}."""
    paths = {}
    for name, text in captions.items():
        paths[name] = _image(tmp_path / f"{name}.png")
        if text is not None:
            (tmp_path / f"{name}.txt").write_text(text, encoding="utf-8")
    w.model.add_paths(list(paths.values()))
    return paths


def text(path):
    f = Path(path).with_suffix(".txt")
    return f.read_text(encoding="utf-8") if f.exists() else None


def settled(w):
    """Waits for the look for the newest run that the window does once it is up."""
    found = []
    w._points_bridge.found.connect(found.append)
    pump(lambda: found)
    w._points_bridge.found.disconnect(found.append)


def local(w, url, slots=1):
    w.s.update(backend="external", external_urls=url, slots_per_server=slots, skip_existing=False)
    w.skip.setChecked(False)
    w.sys_edit.setPlainText("")
    w.user_edit.setPlainText("ID={filename} new")


def ended(w):
    return not w._busy() and not w.a_stop.isEnabled()


def points(kind=None):
    return [i for i in restore.points() if kind in (None, i.kind)]


def folders(app_dir):
    root = app_dir / "restore"
    return sorted(p.name for p in root.iterdir()) if root.exists() else []


def by_name(changes):
    return {Path(c.path).stem: c for c in changes}


def shown(w):
    """The Review changes button of the look in use."""
    return not w.frame.review_btn.isHidden()


# --------------------------------------------------------------------------- local runs
def test_a_local_run_logs_each_caption_before_it_is_written(w, tmp_path, app_dir, server, monkeypatch):
    p = add(w, tmp_path, {"a": "old a", "b": None, "c": "ID=c new."})  # c comes back as it is
    seen, real = {}, w.model.set_caption

    def spy(row, new, **k):
        path = w.model.items[row]["path"]
        log = next((app_dir / "restore").iterdir()) / "log.jsonl"
        seen[path] = [json.loads(x) for x in log.read_text("ascii").splitlines()], text(path)
        return real(row, new, **k)
    monkeypatch.setattr(w.model, "set_caption", spy)
    local(w, server())
    w.caption("all")
    assert w.job_point is not None and points()[0].active and not w.a_review.isEnabled() \
        and not w.a_restore.isEnabled() and w.a_restore.toolTip() == "Not while captioning"
    pump(lambda: ended(w))
    log, before = seen[p["a"]]
    assert {"p": p["a"], "b": "old a", "bf": True, "a": "ID=a new.", "af": True} in log and before == "old a"
    log, before = seen[p["b"]]
    assert {"p": p["b"], "b": "", "bf": False, "a": "ID=b new.", "af": True} in log and before is None
    (info,) = points()
    assert (info.kind, info.label, info.count, info.active) == (restore.RUN, "captioning", 2, False)
    assert w.job_point is None and w.a_review.isEnabled() and w.a_restore.isEnabled()
    assert w.a_review.text() == "Review changes (2)…" and shown(w)
    changes = by_name(restore.load(info.id))
    assert set(changes) == {"a", "b"} and {restore.state(c)[0] for c in changes.values()} == {restore.CHANGED}


def test_revise_is_covered_too(w, tmp_path, server):
    p = add(w, tmp_path, {"a": "a cat"})
    local(w, server())
    w.revise.setChecked(True)
    w.caption("all")
    pump(lambda: ended(w))
    (c,) = restore.load(points()[0].id)
    assert c.before == "a cat" and c.after == text(p["a"]) != "a cat" and restore.state(c)[0] == restore.CHANGED


def test_recaption_flagged_is_covered_too(w, tmp_path, server, monkeypatch):
    p = add(w, tmp_path, {"a": "I'm sorry, I can't describe this image.", "b": "a dog runs on a field"})
    local(w, server())
    monkeypatch.setattr(main_window.RecaptionDialog, "exec", lambda d: 1)
    w.recaption_flagged()
    pump(lambda: ended(w))
    (info,) = points()
    assert info.label == "re-captioning flagged" and [c.path for c in restore.load(info.id)] == [p["a"]]


def test_stop_closes_the_point_after_the_captions_that_still_came(w, tmp_path, server):
    p = add(w, tmp_path, {n: f"old {n}" for n in "abcdef"})
    local(w, server(DELAY=0.15), slots=2)
    w.caption("all")
    pump(lambda: len(w.job_saved) >= 1)
    w.stop_caption()
    assert w.job_point is not None  # requests are still being answered
    pump(lambda: ended(w))
    changed = {n for n in p if text(p[n]) != f"old {n}"}
    (info,) = points()
    assert 0 < len(changed) < 6 and set(by_name(restore.load(info.id))) == changed and info.count == len(changed)
    assert not info.active and w._review_new == len(changed)


def test_a_server_that_does_not_start_leaves_no_point(w, tmp_path, app_dir, monkeypatch):
    told = []
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a: told.append((a[2], w.job_point))))
    p = add(w, tmp_path, {"a": "old a"})
    local(w, "")
    w.s.update(backend="managed", llama_server=str(tmp_path / "not there.exe"), model=str(tmp_path / "no.gguf"))
    w.caption("all")
    assert w.job_point is not None and len(folders(app_dir)) == 1
    pump(lambda: told)
    assert told[0][1] is None and folders(app_dir) == [] and ended(w) and text(p["a"]) == "old a"
    assert not shown(w) and not w.a_review.isEnabled()


@pytest.mark.parametrize("end", ["cancelled", "ready too late", "ready but gone", "removed", "cleared"])
def test_a_job_that_waited_for_the_model_and_never_ran_leaves_no_point(w, tmp_path, app_dir, monkeypatch, end):
    add(w, tmp_path, {"a": "old a"})
    local(w, "")
    w.s["backend"] = "managed"
    monkeypatch.setattr(w, "_launch_servers", lambda: setattr(w, "starting", True))
    monkeypatch.setattr(w.servers, "running", lambda: end in ("ready too late", "removed", "cleared"))
    monkeypatch.setattr(w, "_managed_sig", lambda: "other")
    w.caption("all")
    assert w.pending_job and len(folders(app_dir)) == 1
    if end == "removed":
        w.grid.selectAll()
        w.remove_selected()
    elif end == "cleared":
        w.clear_list()
    elif end != "ready but gone":
        w.stop_caption()
    (w._servers_cancelled if end == "cancelled" else lambda: w._servers_ready([]))()
    assert w.job_point is None and folders(app_dir) == [] and ended(w)


def test_no_endpoint_ends_the_job_and_its_point_at_once(w, tmp_path, app_dir):
    add(w, tmp_path, {"a": "old a"})
    s = dict(w.s, backend="external", external_urls="")
    w._start_local_job([0], [w.model.items[0]["path"]], "", "", s, "captioning")
    assert ended(w) and folders(app_dir) == []


def test_a_late_end_of_the_last_job_leaves_the_job_that_waits_for_the_model_alone(w, tmp_path, monkeypatch):
    add(w, tmp_path, {"a": "old a"})
    local(w, "")
    w.s["backend"] = "managed"
    monkeypatch.setattr(w, "_launch_servers", lambda: setattr(w, "starting", True))
    w.caption("all")
    w._on_finished()  # was still on its way when Caption All was pressed
    assert w.job_point is not None and w.a_stop.isEnabled() and w.model.items[0]["status"] == QUEUED
    w.starting = False


def test_a_start_of_the_servers_alone_does_not_end_the_point_of_a_job(w, tmp_path):
    p = add(w, tmp_path, {"a": "old a", "b": "old b"})
    go, point = w._open_point(restore.RUN, "captioning", 2)
    w._set_job_point(point)
    w._begin_job([0, 1], w.engine, "captioning")
    w.job_started = True  # it ran, and its last captions are still on their way
    w.starting = True
    w._servers_cancelled()
    assert w.job_point is point
    w._on_captioned(p["a"], "new a")
    w._on_captioned(p["b"], "new b")
    w._on_finished()
    assert [i.count for i in points()] == [2]


def test_a_log_that_fails_during_a_run_fails_that_caption_only(w, tmp_path, server, monkeypatch):
    p = add(w, tmp_path, {"a": "old a", "b": "old b", "c": "old c"})
    real = restore.Point.log

    def log(self, changes):
        if any(c[0] == p["b"] for c in changes):
            raise OSError(28, "No space left on device")
        real(self, changes)
    monkeypatch.setattr(restore.Point, "log", log)
    local(w, server())
    w.caption("all")
    pump(lambda: ended(w))
    assert [text(p[n]) for n in "abc"] == ["ID=a new.", "old b", "ID=c new."]
    assert w.failures == 1 and w.model.items[1]["status"] == ERROR and w.model.items[1]["caption"] == "old b"
    log_text = w.log_view.toPlainText()
    assert "restore point couldn't be written (No space left on device)" in log_text and "ID=b new." in log_text
    assert set(by_name(restore.load(points()[0].id))) == {"a", "c"}


def test_a_caption_that_can_not_be_written_is_taken_off_the_log(w, tmp_path, server, monkeypatch):
    p = add(w, tmp_path, {"a": "old a", "b": "old b"})
    real = model.write_caption

    def write(path, new):
        if path == p["a"]:
            raise PermissionError(13, "read-only")
        real(path, new)
    monkeypatch.setattr(model, "write_caption", write)
    local(w, server())
    w.caption("all")
    pump(lambda: ended(w))
    assert w.failures == 1 and [c.path for c in restore.load(points()[0].id)] == [p["b"]]


# --------------------------------------------------------------------------- a write that fails half way
@pytest.mark.parametrize("left", [0, 3])
def test_a_bulk_write_that_cuts_the_file_keeps_the_old_caption(w, tmp_path, cut, monkeypatch, boxes, left):
    p = add(w, tmp_path, {"a": "the only copy"})
    cut.left = left
    changed, failed, skipped = w._apply_changes([(0, "replaced")], "find and replace")
    assert (changed, skipped) == (0, []) and text(p["a"]) == "replaced"[:left]
    assert "No space left" in failed[0] and "Restore points has the old caption" in failed[0]
    (info,) = points()
    assert info.count == 1
    cut.on = False
    assert bring_back(w, monkeypatch, info.id) == ["Changed since"]
    assert text(p["a"]) == "the only copy" == w.model.items[0]["caption"]


def test_a_bulk_write_that_fails_before_the_file_is_touched_leaves_no_point(w, tmp_path, cut):
    p = add(w, tmp_path, {"a": "still here", "b": None})
    cut.left = None
    _, failed, _ = w._apply_changes([(0, "replaced"), (1, "new")], "find and replace")
    assert len(failed) == 2 and "Restore points" not in "".join(failed)
    assert text(p["a"]) == "still here" and points() == []


@pytest.mark.parametrize("listed", [True, False])
@pytest.mark.parametrize("new", ["model text", "by hand"])  # the second: it comes back as it was
def test_a_job_write_that_cuts_the_file_keeps_the_old_caption(w, tmp_path, cut, monkeypatch, boxes, listed, new):
    p = add(w, tmp_path, {"a": "by hand", "b": "old b"})
    _, point = w._open_point(restore.RUN, "captioning", 2)
    w._set_job_point(point)
    w._begin_job([0, 1], w.engine, "captioning")
    if listed:
        assert w._on_captioned(p["a"], new) is False
    else:  # as _on_recovered writes one that is not in the list
        w.model.remove_rows([0])
        with pytest.raises(RuntimeError, match="Restore points has the old caption"):
            w._write_logged(p["a"], "by hand", True, new, lambda: main_window.write_caption(p["a"], new))
    w._on_finished()
    assert text(p["a"]) == ""
    (info,) = points()
    assert info.count == 1 and w.a_review.text() == "Review changes (1)…"
    cut.on = False
    assert bring_back(w, monkeypatch, info.id) == ["Changed since"] and text(p["a"]) == "by hand"


def test_captions_that_come_back_as_they_were_are_not_counted(w, tmp_path):
    p = add(w, tmp_path, {"a": "same", "b": "old b"})
    _, point = w._open_point(restore.RUN, "captioning", 2)
    w._set_job_point(point)
    w._begin_job([0, 1], w.engine, "captioning")
    assert w._on_captioned(p["a"], "same") and w._on_captioned(p["b"], "new b")
    assert point.count == 1
    w._on_finished()
    assert w.a_review.text() == "Review changes (1)…" and [c.path for c in restore.load(points()[0].id)] == [p["b"]]


@pytest.mark.parametrize("listed", [True, False])
def test_putting_many_back_keeps_what_a_failed_write_cut(w, tmp_path, cut, monkeypatch, boxes, listed):
    p = add(w, tmp_path, {"a": "typed later"})
    if not listed:
        w.model.clear()
    done, problems = w.put_many([(p["a"], "old", True, "typed later", True)], "restore captions")
    assert done == 0 and "Restore points has the old caption" in problems[0] and text(p["a"]) == ""
    (info,) = points()
    cut.on = False
    assert bring_back(w, monkeypatch, info.id) == ["Changed since"] and text(p["a"]) == "typed later"


@pytest.mark.parametrize("listed", [True, False])
def test_a_review_write_that_is_tried_again_does_not_hide_what_the_first_try_cut(w, tmp_path, cut, monkeypatch, boxes,
                                                                                 listed):
    p = add(w, tmp_path, {"a": "typed later"})
    if not listed:
        w.model.clear()
    assert "Restore points has" in w.put(p["a"], "old", True, "typed later", True, "review changes")
    (info,) = points()
    cut.on = False
    assert w.put(p["a"], "old", True, "", True, "review changes") == "" and text(p["a"]) == "old"
    w.put_done()
    assert len(points()) == 2 and [c.before for c in restore.load(info.id)] == ["typed later"]
    bring_back(w, monkeypatch, info.id)
    assert text(p["a"]) == "typed later"


@pytest.mark.parametrize("listed", [True, False])
def test_a_second_change_that_cuts_the_file_does_not_lose_the_first(w, tmp_path, cut, monkeypatch, boxes, listed):
    p = add(w, tmp_path, {"a": "model text"})
    if not listed:
        w.model.clear()
    cut.on = False
    assert w.put(p["a"], "my hand fix", True, "model text", True, "review changes") == ""
    cut.on = True
    assert "Restore points has" in w.put(p["a"], "more", True, "my hand fix", True, "review changes")
    w.put_done()
    cut.on = False
    assert text(p["a"]) == ""
    assert sorted(c.before for i in points() for c in restore.load(i.id)) == ["model text", "my hand fix"]
    (hit,) = [i.id for i in points() if restore.load(i.id)[0].before == "my hand fix"]
    bring_back(w, monkeypatch, hit)
    assert text(p["a"]) == "my hand fix"


def test_a_job_that_is_over_at_once_keeps_its_point_until_its_captions_came(w, tmp_path, monkeypatch):
    """The engine may be done before start() returns to the window; its signals are still waiting then."""
    add(w, tmp_path, {"a": "old a"})
    _, point = w._open_point(restore.RUN, "captioning", 1)
    w._set_job_point(point)
    w._begin_job([0], w.engine, "captioning")
    monkeypatch.setattr(w.engine, "start", lambda *a: None)  # not active any more
    w._run_engine([{"name": "s", "url": "", "slots": 1, "model": ""}], [], "", "", {})
    assert w.job_point is point and w.job_started
    w._on_finished()
    assert w.job_point is None


def test_a_refused_write_is_taken_off_the_log(w, tmp_path, cut):
    """Nothing was written, so the file holding something else is no reason to keep the line."""
    p = add(w, tmp_path, {"a": "new", "b": "new", "c": "new"})
    (tmp_path / "a.txt").write_text("changed elsewhere", encoding="utf-8")
    w.model.items[1]["unsaved"] = "typed"
    w.model.remove_rows([2])
    (tmp_path / "c.txt").write_text("changed elsewhere", encoding="utf-8")
    items = [(p[n], "old", True, "new", True) for n in "abc"]
    assert w.put_many(items, "restore captions")[0] == 0 and points() == []
    assert all(w.put(*i, "review changes") for i in items)
    w.put_done()
    assert points() == []
    (tmp_path / "b.txt").write_text("a caption", encoding="utf-8")
    w.model.items[1].update(caption="", unreadable="locked")  # it could not be read when it was added
    assert len(w._apply_changes([(1, "x")], "edit")[1]) == 1 and points() == [] and text(p["b"]) == "a caption"


def test_a_character_no_file_can_hold_fails_that_caption(w, tmp_path):
    p = add(w, tmp_path, {"a": "old a"})
    w._begin_job([0], w.engine, "captioning")
    assert w._on_captioned(p["a"], "half an emoji \ud83d") is False
    w._on_finished()
    assert text(p["a"]) == "old a" and w.failures == 1 and points() == []
    assert w._apply_changes([(0, "x \ud83d")], "edit")[0] == 0 and text(p["a"]) == "old a" and points() == []


def test_going_on_without_a_point_writes_and_offers_no_review(w, tmp_path, app_dir, server, ask, full):
    p = add(w, tmp_path, {"a": "old a"})
    settled(w)
    w._last_run = restore.Info("20260101-000000-abcdef", 1.0, "an older run", restore.RUN, 3, False)
    ask.answers = ["Go on without it"]
    local(w, server())
    w.caption("all")
    assert w.job_no_point
    pump(lambda: ended(w))
    assert ask.texts == ["The restore point can't be saved (No space left on device). Without it these changes can "
                         "only be undone while the app is open."]
    assert text(p["a"]) == "ID=a new." and folders(app_dir) == [] and not w.job_no_point
    assert not w.a_review.isEnabled() and not shown(w)  # not the older run, as if it were this one


def test_closing_restore_points_does_not_offer_a_run_older_than_one_without_a_point(w, tmp_path, monkeypatch):
    p = add(w, tmp_path, {"a": "old a"})
    settled(w)
    monkeypatch.setattr(RestoreDialog, "exec", lambda d: d.close())

    def run(new, logged):
        w._set_job_point(w._open_point(restore.RUN, "captioning", 1)[1] if logged else None)
        w._begin_job([0], w.engine, "captioning")
        w._on_captioned(p["a"], new)
        w._on_finished()

    found = []
    w._points_bridge.found.connect(found.append)  # before the look begins: its answer can come at once

    def look():
        found.clear()
        w.open_restore_points()
        pump(lambda: found)
        return w._last_run and w._last_run.id
    run("first", True)
    first = points()[0].id
    assert look() == first
    run("second", False)  # "Go on without it"
    assert look() is None and not w.a_review.isEnabled() and points()[0].id == first
    time.sleep(0.01)  # (the clock of Windows goes in steps)
    run("third", True)
    third = w._last_run.id
    assert third != first and look() == third and w.a_review.isEnabled()


def test_what_changed_while_the_box_was_open_counts(w, tmp_path, ask, full, monkeypatch):
    p = add(w, tmp_path, {"b": "old b", "c": "old c"})
    ran = []
    monkeypatch.setattr(w, "_run_engine", lambda eps, paths, *a: ran.append(paths))
    local(w, "http://127.0.0.1:9")
    ask.answers = ["Go on without it"]
    ask.meanwhile = lambda: (w.model.remove_rows([0]), w.model.add_paths([_image(tmp_path / "a.png")]))
    w.caption("all")
    assert ran == [[p["c"]]] and set(w.snapshots) == {p["c"]}
    assert w.model.items[w.model.index_of[p["c"]]]["status"] == QUEUED
    w._on_finished()
    ask.answers = ["Go on without it"]
    ask.meanwhile = lambda: setattr(w, "starting", True)  # the servers were started meanwhile
    w.caption("all")
    assert len(ran) == 1 and not w.a_stop.isEnabled()
    w.starting = False


# --------------------------------------------------------------------------- cancel at the box
@pytest.mark.parametrize("answer", ["Cancel", "Esc", "Enter"])
def test_cancel_starts_no_run(w, tmp_path, ask, full, monkeypatch, answer):
    add(w, tmp_path, {"a": "I'm sorry, I can't describe this image."})
    local(w, "http://127.0.0.1:9")
    monkeypatch.setattr(w.engine, "start", lambda *a: pytest.fail("started"))
    monkeypatch.setattr(main_window.RecaptionDialog, "exec", lambda d: 1)
    for start in (lambda: w.caption("all"), w.recaption_flagged):
        ask.answers = [answer]
        start()
        assert ended(w) and w.job_note is None and w.model.items[0]["status"] == IDLE and not w.job_no_point
    assert len(ask.texts) == 2


def test_cancel_leaves_every_bulk_change_as_it_was(w, tmp_path, ask, full, monkeypatch):
    p = add(w, tmp_path, {"a": "cat, tree", "b": "cat, sky"})
    before = {n: text(p[n]) for n in p}
    steps = len(w.model.history.undo)

    dlg = BulkEditDialog(w._captions, w._apply_changes, 0, 2, edits.REPLACE, w)
    dlg.find_box.setText("cat")
    dlg.text_box.setText("dog")
    ask.answers = ["Cancel"]
    dlg.run()
    assert dlg.last == "Cancelled: nothing was changed." and dlg.apply_btn.isEnabled()

    dlg = RemoveBannedDialog(w._captions, w._apply_changes, 0, 2, ["cat"], w)
    ask.answers = ["Cancel"]
    dlg.run()
    assert "Cancelled" in dlg.note.text() and dlg.remove_btn.isEnabled()

    panel = w.terms_panel
    panel.set_active("cat")
    ask.answers = ["Cancel"]
    panel._run([(0, "dog, tree"), (1, "dog, sky")], [(0, "cat, tree", "dog, tree"), (1, "cat, sky", "dog, sky")],
               "rename tag", "cat", "dog")
    assert panel.active == "cat" and w.proxy.term == "cat"
    panel.clear_filter()

    w.grid.selectAll()
    ask.answers = ["Cancel"]
    w._clear_selected_captions()

    s = dict(w.s, backend="external", external_urls="http://127.0.0.1:9")
    monkeypatch.setattr(compare_dialog.QMessageBox, "warning", lambda *a: pytest.fail("a box"))
    dlg = CompareDialog([p["a"]], [0], ["cat, tree"], w.prompts, ("", ""), lambda: [], w._apply_changes, s, w)
    cut = []
    dlg.cut_saved = lambda *a: cut.append(a)
    dlg._build_grid("")
    dlg.texts, dlg.cut = {(0, 0): "made by a prompt"}, {(0, 0)}
    dlg.cells[(0, 0)][2].setEnabled(True)
    dlg.keep(0, 0)
    dlg.setResult(5)
    ask.answers = ["Cancel"]
    dlg.save()
    assert dlg.result() == 5 and dlg.texts and cut == []  # still open, with its captions

    assert len(ask.texts) == 5 and {n: text(p[n]) for n in p} == before
    assert len(w.model.history.undo) == steps and not w.writing
    ask.answers = ["Go on without it"]
    dlg.save()
    assert dlg.result() == 1 and text(p["a"]) == "made by a prompt" and len(cut) == 1


def test_cancel_when_putting_back_changes_nothing_and_asks_again(w, tmp_path, ask, full):
    p = add(w, tmp_path, {"a": "new a"})
    ask.answers = ["Cancel", "Cancel", "Go on without it"]
    assert w.put_many([(p["a"], "old a", True, "new a", True)], "restore captions") is None
    assert "can't be saved" in w.put(p["a"], "old a", True, "new a", True, "review changes")
    assert text(p["a"]) == "new a" and w.model.items[0]["caption"] == "new a"
    assert w.put(p["a"], "old a", True, "new a", True, "review changes") == ""
    assert w.put(p["a"], "new a", True, "old a", True, "review changes") == ""  # not asked for each caption
    w.put_done()
    assert len(ask.texts) == 3


# --------------------------------------------------------------------------- bulk changes
def test_a_bulk_change_is_logged_whole_before_the_first_write(w, tmp_path, app_dir, monkeypatch):
    p = add(w, tmp_path, {"a": "cat a", "b": "cat b", "c": "cat c", "d": "dog", "e": None})
    (tmp_path / "b.txt").write_text("changed elsewhere", encoding="utf-8")
    first, real = [], w.model.set_caption

    def spy(row, new, **k):
        first.append(len(restore.load(folders(app_dir)[0])))
        if row == 2:
            raise RuntimeError("Could not write c.txt")
        return real(row, new, **k)
    monkeypatch.setattr(w.model, "set_caption", spy)
    changes = [(0, "x"), (1, "x"), (2, "x"), (3, "dog"), (4, "x")]
    changed, failed, skipped = w._apply_changes(changes, "find and replace")
    assert (changed, failed, skipped) == (2, ["Could not write c.txt"], ["b.txt"]) and first[0] == 5
    (info,) = points()
    assert (info.kind, info.label, info.count, info.active) == (restore.EDIT, "find and replace", 2, False)
    changes = by_name(restore.load(info.id))
    assert set(changes) == {"a", "e"} and (changes["e"].had_file, changes["a"].before) == (False, "cat a")
    assert not w.a_review.isEnabled()  # it is not a run
    w.undo()
    assert text(p["a"]) == "cat a" and text(p["e"]) is None and len(points()) == 1  # undo makes no point


def test_a_typed_edit_makes_no_point(w, tmp_path, app_dir):
    add(w, tmp_path, {"a": "cat"})
    w.model.setData(w.model.index(0), "typed")
    w.undo()
    w.redo()
    assert folders(app_dir) == []


# --------------------------------------------------------------------------- vast.ai
@pytest.fixture
def cloud(w, monkeypatch):
    """The window with a vast.ai engine that talks to fakes. cloud.remote is set by the test."""
    class Cloud:
        api, remote = FakeApi(), None
    clock = [1000.0]
    w.vast.api_factory = lambda key: Cloud.api
    w.vast.remote_factory = lambda h, p, k: Cloud.remote
    w.vast.sleep = lambda s: clock.__setitem__(0, clock[0] + s)
    w.vast.clock = lambda: clock[0]
    reapers = []
    w.vast.reaper_starter = lambda *a: reapers.append(ThreadReaper(*a)) or reapers[-1]
    w.s["vast_api_key"] = "k"
    yield Cloud
    for r in reapers:
        r.stop.set()


class Dialog:
    """Stands in for VastDialog, accepted with every image."""
    saved_key = ""

    def __init__(self, *a, **k):
        self.hf_token = self

    exec = staticmethod(lambda: True)
    deleteLater = staticmethod(lambda: None)
    text = staticmethod(lambda: "")

    def job(self):
        return {"key": "k", "offer": {"id": 9, "gpu": "RTX 4090", "n": 1, "dph": 0.4}, "model": M9, "slots": 4,
                "ctx": 4096, "after": "destroy", "cap_hours": 6, "which": "all", "hf_token": ""}


def saved_run(paths, hashes=None, run_id="r1", applied=()):
    run = {"run_id": run_id, "label": "rulz-cap-" + run_id, "instance_id": 77, "state": "stopped", "after": "destroy",
           "created": 1, "deadline": 2,
           "ids": {f"{n:06d}": {"path": p, "hash": (hashes or {}).get(p)} for n, p in enumerate(paths)},
           "manifest": [f"{n:06d}" for n in range(len(paths))],
           "settings": {"prefix": "", "suffix": "", "single_line": True}, "started": True, "uploaded": True}
    vast.save_run(run)
    return run


def test_a_vast_run_and_its_recovery_share_one_point(w, tmp_path, cloud, monkeypatch, boxes):
    monkeypatch.setattr(main_window, "VastDialog", Dialog)
    p = add(w, tmp_path, {"a": "old a", "b": None})
    w.skip.setChecked(False)
    cloud.remote = FakeRemote(results_for(["000000"]), status="failed")  # b has no caption yet when it breaks off
    w.caption_on_vast()
    assert w.job_point.id == "vast-" + w.vast_job_run
    pump(lambda: ended(w))
    (info,) = points()
    assert (info.kind, info.label, info.count) == (restore.VAST, "captioning on vast.ai", 1)
    assert text(p["a"]) == "cap 000000" and w._review_new == 1

    (run,) = vast.open_runs()
    assert "vast-" + run["run_id"] == info.id
    w.model.clear()  # the app was closed and opened: the list is empty
    cloud.remote = FakeRemote(results_for(["000000", "000001"]))
    w._recover_vast(run, "k", "download")
    assert w.job_point.id == info.id
    pump(lambda: ended(w))
    assert text(p["b"]) == "cap 000001" and not vast.open_runs()
    (info,) = points()
    assert (info.label, info.count) == ("captioning on vast.ai", 2) and w._review_new == 2
    changes = by_name(restore.load(info.id))
    assert (changes["a"].before, changes["b"].had_file) == ("old a", False)

    w._recover_vast(saved_run([p["a"], p["b"]]), "k", "download")  # nothing new comes: no captions to offer
    pump(lambda: ended(w))
    assert w._review_new == 0 and w.a_review.text() == "Review last run…"


def test_recovery_with_an_empty_list_can_be_reviewed_and_restored(w, tmp_path, cloud):
    a, b = (_image(tmp_path / f"{n}.png") for n in "ab")
    (tmp_path / "a.txt").write_text("old a", encoding="utf-8")
    cloud.remote = FakeRemote(results_for(["000000", "000001"]))
    w._recover_vast(saved_run([a, b], {a: vast.text_hash("old a")}), "k", "download")
    pump(lambda: ended(w))
    assert (text(a), text(b)) == ("cap 000000", "cap 000001") and w.a_review.text() == "Review changes (2)…"
    (info,) = points()
    items = [(c.path, c.before, c.had_file, c.after, c.has_file) for c in restore.load(info.id)]
    (tmp_path / "x.png").write_bytes(b"")
    items.append((str(tmp_path / "gone.png"), "x", True, "y", True))
    done, problems = w.put_many(items, "restore captions")
    assert done == 2 and len(problems) == 1 and "gone.txt" in problems[0]
    assert (text(a), text(b)) == ("old a", None)
    assert [i.count for i in points(restore.RESTORE)] == [2]


@pytest.mark.parametrize("listed", [True, False])
def test_a_log_that_fails_during_a_vast_run_is_not_acknowledged(w, tmp_path, cloud, monkeypatch, listed):
    p = _image(tmp_path / "a.png")
    (tmp_path / "a.txt").write_text("old a", encoding="utf-8")
    if listed:
        w.model.add_paths([p])

    def log(self, changes):
        if changes:
            raise OSError(28, "No space left on device")
    monkeypatch.setattr(restore.Point, "log", log)
    cloud.remote = FakeRemote(results_for(["000000"]))
    run = saved_run([p], {p: vast.text_hash("old a")})
    w._recover_vast(run, "k", "download")
    pump(lambda: ended(w))
    assert text(p) == "old a" and w.failures == 1 and w.vast._unwritten == {"000000"} and not w.vast._acked
    assert [r["run_id"] for r in vast.open_runs()] == ["r1"] and cloud.api.destroyed == []
    assert not listed or w.model.items[0]["status"] == ERROR


def test_cancel_at_the_box_rents_nothing_and_recovers_nothing(w, tmp_path, cloud, ask, full, monkeypatch):
    monkeypatch.setattr(main_window, "VastDialog", Dialog)
    p = add(w, tmp_path, {"a": None})
    ask.answers = ["Cancel"]
    w.caption_on_vast()
    assert ended(w) and cloud.api.created == [] and w.vast_job_run is None
    run = saved_run([p["a"]])
    cloud.remote = FakeRemote(results_for(["000000"]))
    ask.answers = ["Cancel"]
    w._recover_vast(run, "k", "download")
    assert ended(w) and not vast.run_in_use("r1") and text(p["a"]) is None
    w._recover_vast(run, "k", "destroy")  # writes no caption: nothing is asked, or it would go on billing
    pump(lambda: ended(w))
    assert len(ask.texts) == 2 and cloud.api.destroyed == [77]


def test_a_run_that_another_window_has_is_refused_before_its_point_is_asked_for(w, tmp_path, cloud, ask, boxes):
    run = saved_run([_image(tmp_path / "a.png")])
    held, point = vast.lock_run("r1"), restore.begin(restore.VAST, "x", run_id="r1")
    try:
        w._recover_vast(run, "k", "download")
    finally:
        vast.unlock_run(held)
        point.close()
    assert boxes == ["vast.ai runs"] and ended(w) and w.job_point is None and ask.texts == []


def test_a_recovery_that_is_refused_after_all_closes_the_point(w, tmp_path, cloud, app_dir, monkeypatch, boxes):
    monkeypatch.setattr(w.vast, "recover", lambda *a: False)
    w._recover_vast(saved_run([_image(tmp_path / "a.png")]), "k", "download")
    assert ended(w) and w.job_point is None and folders(app_dir) == [] and boxes == ["vast.ai runs"]


# --------------------------------------------------------------------------- closing and starting again
def test_closing_mid_run_and_starting_again_offers_the_run(w, tmp_path, server, boxes):
    p = add(w, tmp_path, {n: f"old {n}" for n in "abcd"})
    local(w, server(DELAY=0.1))
    w.caption("all")
    pump(lambda: len(w.job_saved) >= 1)
    done = set(w.job_saved)
    w.closeEvent(QCloseEvent())
    assert w.job_point is None and not points()[0].active
    pump(lambda: not w.engine.active)  # the reply that was on its way: neither written nor lost sight of
    QApplication.processEvents()
    assert {p[n] for n in p if text(p[n]) != f"old {n}"} == done
    assert w._on_vast_item({"run": None, "id": "0", "path": p["d"], "kind": "caption", "text": "late",
                            "cut": False}) is None and text(p["d"]) == "old d"

    again = main_window.MainWindow()
    try:
        assert not again.a_review.isEnabled()  # until it was looked for, off the window's thread
        pump(lambda: again.a_review.isEnabled())
        assert again.a_review.text() == "Review last run…" and not shown(again)
        seen = []

        def step(d):
            d.show()
            seen.append(d.windowTitle())
            assert len(d.items) == len(done)
            d.revert()
            d.close()
        ReviewWindow.exec, real = step, ReviewWindow.exec
        try:
            again.a_review.trigger()
        finally:
            ReviewWindow.exec = real
        assert seen[0].startswith("Review changes: captioning, ")
        assert sum(text(p[n]) != f"old {n}" for n in p) == len(done) - 1
        assert [i.count for i in points(restore.RESTORE)] == [1] and not any(i.active for i in points())
    finally:
        again.close()
        again.deleteLater()


def test_a_run_of_a_crashed_app_is_found_and_old_points_go(w, tmp_path):
    p = _image(tmp_path / "a.png")
    old = [restore.begin(restore.EDIT, f"old {n}") for n in range(12)]
    for n, point in enumerate(old):
        point.log([(p, "x", True, "y", True)])
        point._meta["created"] = 1000.0 + n
        point.close()
    crashed = restore.begin(restore.RUN, "captioning")
    crashed.log([(p, "", False, "new", True)])
    crashed._f.close()  # no close(): the system lets go of the lock
    restore.filelock.release(crashed._fd)
    w._look_for_points(prune=True)
    pump(lambda: w.a_review.isEnabled())
    assert w._last_run.id == crashed.id and len(points()) == 10


def test_a_look_that_ends_after_a_run_changes_nothing(w, tmp_path, monkeypatch):
    p = add(w, tmp_path, {"a": "old"})
    settled(w)
    go = threading.Event()
    real = restore.points
    monkeypatch.setattr(restore, "points", lambda: go.wait(10) and [])
    w._look_for_points()
    w._begin_job([0], w.engine, "captioning")
    w._on_captioned(p["a"], "new")
    w._on_finished()
    go.set()
    for _ in range(50):
        QApplication.processEvents()
        time.sleep(0.002)
    assert w.a_review.text() == "Review changes (1)…" and real()[0].id == w._last_run.id


# --------------------------------------------------------------------------- review and restore with the real windows
def test_review_reverts_through_the_list_as_one_undo_step(w, tmp_path, server, monkeypatch):
    p = add(w, tmp_path, {"a": "old a", "b": None, "c": "old c"})
    local(w, server())
    w.caption("all")
    pump(lambda: ended(w))

    def step(d):
        d.show()
        d.revert()              # a: back to the old caption
        d.step(1)
        d.revert()              # b: its caption file goes
        d.step(1)
        d.now.selectAll()
        d.now.insertPlainText("typed c")
        assert [i.active for i in points(restore.RESTORE)] == [True]
        d.close()
    monkeypatch.setattr(ReviewWindow, "exec", step)
    w.a_review.trigger()
    assert [text(p[n]) for n in "abc"] == ["old a", None, "typed c"]
    assert [it["caption"] for it in w.model.items] == ["old a", "", "typed c"]
    assert w.a_undo.text() == "Undo review changes (3)" and w._put_point is None
    (info,) = points(restore.RESTORE)
    assert (info.count, info.active) == (3, False) and w._last_run.kind == restore.RUN
    w.undo()
    assert [text(p[n]) for n in "abc"] == ["ID=a new.", "ID=b new.", "ID=c new."]
    w.undo()
    assert [text(p[n]) for n in "abc"] == ["old a", None, "old c"]  # the run itself can still be undone


def test_the_dialog_restores_through_the_window(w, tmp_path, monkeypatch, boxes):
    p = add(w, tmp_path, {"a": "cat a", "b": "cat b", "c": "cat c"})
    w._apply_changes([(0, "dog a"), (1, "dog b"), (2, "dog c")], "find and replace")
    w.model.setData(w.model.index(1), "typed since")

    def use(d):
        d.show()
        pump(lambda: not d.busy())
        d.restore_ticked()
        pump(lambda: not d.busy())
        assert "2 captions restored." in d.status.text() or "2 captions restored." in d._done_message
        d.close()
    monkeypatch.setattr(RestoreDialog, "exec", use)
    w.a_restore.trigger()
    assert [text(p[n]) for n in "abc"] == ["cat a", "typed since", "cat c"]
    assert w.a_undo.text() == "Undo restore captions (2)"
    w.undo()
    assert [text(p[n]) for n in "abc"] == ["dog a", "typed since", "dog c"]


def test_put_many_leaves_what_changed_since_and_shows_progress_for_many(w, tmp_path, monkeypatch):
    monkeypatch.setattr(main_window, "PROGRESS_FROM", 1)
    p = add(w, tmp_path, {"a": "new", "b": "new", "c": "new"})
    (tmp_path / "b.txt").write_text("changed elsewhere", encoding="utf-8")
    new = _image(tmp_path / "z.png")
    monkeypatch.setattr(main_window, "PROGRESS_EVERY", 1)
    real = w._saving_box

    def box(n, title):
        d = real(n, title)
        value = d.setValue
        d.setValue = lambda v: (value(v), v == 1 and w.model.add_paths([new]))  # a folder scan ends meanwhile
        return d
    monkeypatch.setattr(w, "_saving_box", box)
    done, problems = w.put_many([(p[n], "old", True, "new", True) for n in "abc"], "restore captions")
    assert done == 2 and len(problems) == 1 and problems[0].startswith("b.txt was left as it is")
    assert [text(p[n]) for n in "abc"] == ["old", "changed elsewhere", "old"]
    assert [i.count for i in points()] == [2] and not w.writing
    assert QApplication.overrideCursor() is None


def test_put_finds_an_image_listed_in_another_case(w, tmp_path, monkeypatch):
    p = add(w, tmp_path, {"a": "new"})
    monkeypatch.setattr(main_window.os.path, "normcase", lambda s: str(s).lower())
    assert w._row_of(p["a"].upper()) == 0 and w._row_of(str(tmp_path / "other.png")) is None
    w.model.add_paths([_image(tmp_path / "b.png")])
    assert w._row_of(str(tmp_path / "B.png")) == 1


def test_put_is_refused_while_a_job_runs(w, tmp_path, monkeypatch):
    p = add(w, tmp_path, {"a": "old"})
    w._begin_job([0], w.engine, "captioning")
    w._on_captioned(p["a"], "new")
    w._on_finished()
    opened, made = [], points()
    monkeypatch.setattr(ReviewWindow, "exec", lambda d: opened.append("review"))
    monkeypatch.setattr(RestoreDialog, "exec", lambda d: opened.append("restore"))
    assert w._last_run is not None  # there is a run to review
    w._begin_job([0], w.engine, "captioning")
    assert "captioning is running" in w.put(p["a"], "old", True, "new", True, "review changes")
    assert w.put_many([(p["a"], "old", True, "new", True)], "restore captions")[0] == 0
    w.review_last_run()
    w.open_restore_points()
    assert opened == []
    w._on_finished()
    assert text(p["a"]) == "new" and points() == made
    w.review_last_run()
    w.open_restore_points()
    assert opened == ["review", "restore"]  # it was the job that kept them shut


def test_put_saves_what_is_typed_in_the_preview_first(w, tmp_path):
    p = add(w, tmp_path, {"a": "new"})
    w.grid.setCurrentIndex(w.proxy.index(0, 0))
    w._open_preview()
    box = w._preview.findChild(QPlainTextEdit)
    box.selectAll()
    box.insertPlainText("typed")
    assert "changed since" in w.put(p["a"], "old", True, "new", True, "review changes")
    assert text(p["a"]) == "typed"
    w.put_done()
    assert points() == []  # nothing was put back
    w._preview.close()


def test_a_point_that_is_gone_is_said_and_no_longer_offered(w, tmp_path, monkeypatch, app_dir):
    told = []
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a: told.append(a[2])))
    p = add(w, tmp_path, {"a": "old"})
    w._begin_job([0], w.engine, "captioning")
    w._on_captioned(p["a"], "new")
    w._on_finished()
    assert shown(w)
    shutil.rmtree(app_dir / "restore")
    w.a_review.trigger()
    assert "no longer there" in told[0]
    pump(lambda: not w.a_review.isEnabled())
    assert not shown(w) and w.a_review.toolTip() == "There is no run to review"


# --------------------------------------------------------------------------- both looks
def test_both_looks_offer_review_and_restore(w, tmp_path):
    p = add(w, tmp_path, {"a": "old"})
    menu = next(m for m in w.menuBar().findChildren(type(w.menuBar().addMenu("x"))) if m.title() == "&Captions")
    assert {w.a_review, w.a_restore} <= set(menu.actions()) and menu.toolTipsVisible()
    assert not shown(w)
    w._begin_job([0], w.engine, "captioning")
    w._on_captioned(p["a"], "new")
    assert not shown(w)
    w._on_finished()
    assert shown(w) and w.frame.review_btn.text() == "Review changes (1)…"
    w.switch_look(True)
    try:
        f = w.frame
        assert {w.a_review, w.a_restore} <= set(f.edit_btn.menu().actions())
        assert shown(w) and not f.act_review.isHidden() and f.act_review.text() == "Review changes (1)…"
        w._begin_job([0], w.engine, "captioning")
        w._set_job_point(None, False)
        w._update_undo()
        assert not shown(w) and f.act_review.isHidden()  # a run goes on
        w._on_finished()
        assert not shown(w) and w.a_review.isEnabled()  # it wrote nothing: the one before can be reviewed
        f.review_changed(3)
        w.resize(1150, 800)
        f._fit()
        assert not shown(w) and not f.act_review.isHidden()  # no room: it must not push the window wider
        w.resize(1400, 900)
        f._fit()
        assert shown(w)
    finally:
        w.switch_look(False)


def test_a_cancelled_compare_save_logs_no_caption_as_not_saved(w, tmp_path, monkeypatch):
    """The window stays open with its captions then."""
    add(w, tmp_path, {"a": "old a"})
    said = []
    monkeypatch.setattr(w, "_log", said.append)
    monkeypatch.setattr(w, "_apply_changes", lambda changes, label: None)
    assert w._save_compared([(0, "new a")], "compare prompts") is None and not said
