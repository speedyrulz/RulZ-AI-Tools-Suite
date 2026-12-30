"""Second audit (December 2026): the workflow step (captioner/jobs.py) and the new look's frame.

The step runs here in this process, with the real rulz_job.Job and a stand-in for the model server and its answers, so
these tests run everywhere (tests/test_jobs.py runs the real program, on Windows)."""
import hashlib
import json
import os
import re
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QKeyEvent, QWheelEvent
from PySide6.QtWidgets import QApplication, QMenu

from captioner import backend, config, jobs, rulz_job as rj, theme, vast
from captioner.ui.new import frame as frame_mod
from captioner.ui.new.frame import NewFrame

APP = QApplication.instance()
APP_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _old_look_after():
    """As in test_new_look.py: every test ends in the old look, dark, at 90%."""
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    yield
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    theme.set_look(False, config.PAGE_DEFAULT)
    theme.apply(APP, theme.DARK)
    config.SETTINGS_FILE.unlink(missing_ok=True)


def _saved():
    return json.loads(config.SETTINGS_FILE.read_text(encoding="utf-8")) if config.SETTINGS_FILE.exists() else {}


# ------------------------------------------------------------------ the workflow step
class Watch:
    def __init__(self):
        self.stop, self.gone = threading.Event(), threading.Event()


class Servers:
    """Stands in for backend.ServerManager. ``fail``: this many starts fail first."""
    ports, fail = [], 0

    def __init__(self):
        self.on = False

    def begin(self):
        return 1

    def start(self, s, log, ticket=None):
        Servers.ports.append(s["base_port"])
        if len(Servers.ports) <= Servers.fail:
            raise RuntimeError("Port is already in use")
        self.on = True
        return [{"url": "http://127.0.0.1:1/v1", "model": "m", "slots": 1, "name": "x"}]

    def running(self):
        return self.on

    def cancel(self):
        pass

    def stop(self):
        self.on = False


class StepRun:
    """One step on disk. ``answers``: id -> a list of answers, one for each time it is asked (the last one repeats);
    an answer is (text, finish reason) or an exception."""

    def __init__(self, tmp, monkeypatch):
        self.tmp, self.answers, self.asked, self.s = tmp, {}, [], dict(config.DEFAULT_SETTINGS)
        Servers.ports, Servers.fail = [], 0
        monkeypatch.setattr(backend, "ServerManager", Servers)
        monkeypatch.setattr(backend, "request_caption", self._answer)
        monkeypatch.setattr(rj, "_say", lambda event, **fields: True)

    def _answer(self, ep, b64, system, user, s, session):
        pid = re.search(r"ID=(\S+)", user)[1]
        self.asked.append(pid)
        answers = self.answers[pid]
        a = answers[min(self.asked.count(pid), len(answers)) - 1]
        if isinstance(a, Exception):
            raise a
        return a

    def pictures(self, n, captions=None):
        self.src, self.out = self.tmp / "3-prepare", self.tmp / "4-caption"
        self.src.mkdir()
        self.out.mkdir()
        items = []
        for i in range(1, n + 1):
            pid, p = f"{i:04d}", self.src / f"{i:04d}.png"
            img = QImage(16, 16, QImage.Format_RGB32)
            img.fill(QColor(i * 5, 9, 9))
            assert img.save(str(p))
            items.append({"id": pid, "state": "done", "file": p.name, "from": pid,
                          "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
            self.answers[pid] = [(f"A woman number {i} stands in a garden wearing a long red coat and a hat, smiling "
                                  "at the camera.", "stop")]
        (self.src / "result.json").write_text(json.dumps({"contract": 1, "kind": "prepare", "version": "1.0.0",
                                                          "items": items, "summary": {}}), encoding="utf-8")
        self.request = {"contract": 1, "kind": "caption", "workflow": "wf",
                        "input": {"folder": str(self.src), "leaveOut": [], "captions": captions or {}},
                        "where": {"place": "this-pc", "gpu": "GPU-x"},
                        "settings": {"prompt": {"name": "p", "value": {"system": "s", "user": "ID={filename}"}},
                                     "trigger": "ohwx"}}

    def go(self, stop_after=None):
        """Runs the step (again) and answers its items by id. ``stop_after``: STOP comes after this many items."""
        watch = Watch()
        job = rj.Job(self.request, self.out, watch)
        job._open()
        if stop_after:
            done = job.done

            def stopping(*a, **kw):
                done(*a, **kw)
                if len(job._items) >= stop_after:
                    watch.stop.set()
            job.done = stopping
        jobs._Captions(job, jobs.prompt_value(self.request["settings"]["prompt"]["value"]), "ohwx", self.s).go()
        return dict(job._items)

    def text(self, pid):
        return (self.out / f"{pid}.txt").read_text(encoding="utf-8")


@pytest.fixture
def step(tmp_path, monkeypatch):
    return StepRun(tmp_path, monkeypatch)


REFUSED = RuntimeError("HTTP 400: the model does not like this picture")
SAME = ("A man in a blue shirt sits at a wooden table and reads a big book by the window today.", "stop")


def test_a_resume_leaves_a_bad_picture_out_as_an_uninterrupted_run_does(step):
    step.pictures(10)
    step.answers["0003"] = [REFUSED]
    with pytest.raises(rj.Stopped):
        step.go(stop_after=9)
    items = step.go()  # only 0003 is left, and it fails: 1 of 10, not 1 of 1
    assert items["0003"]["state"] == "left-out"
    assert sum(i["state"] == "done" for i in items.values()) == 9


def test_one_failure_among_corrected_captions_does_not_end_the_step(step):
    step.pictures(4, captions={f"{i:04d}": "my own words" for i in (1, 2, 3)})
    step.answers["0004"] = [REFUSED]
    assert step.go()["0004"]["state"] == "left-out"


def test_most_pictures_failing_still_ends_the_step(step):
    step.pictures(4)
    for pid in ("0001", "0002", "0003"):
        step.answers[pid] = [REFUSED]
    with pytest.raises(rj.JobError) as e:
        step.go()
    assert e.value.code == "failed"


def test_a_duplicate_is_not_replaced_by_a_refusal_with_more_problems(step):
    step.pictures(10)
    step.answers["0001"] = [SAME, ("I'm sorry, no.", "stop")]  # a refusal, and much shorter: 2 problems for 1
    step.answers["0002"] = [SAME]
    items = step.go()
    assert step.asked.count("0001") == 2
    assert step.text("0001") == SAME[0]
    assert items["0001"]["caption"]["problems"] == ["The same caption as 1 other image."]


def test_a_second_answer_cut_at_the_token_limit_is_weighed_with_that_problem(step):
    step.pictures(3)
    first = "Sure, a woman stands in a garden wearing a long red coat."
    step.answers["0003"] = [(first, "stop"), ("red coat, " * 30, "length")]  # repeats and cut off: 2 problems for 1
    items = step.go()
    assert step.asked.count("0003") == 2
    assert step.text("0003") == first
    assert items["0003"]["caption"]["problems"] == ["Starts with chat text, not the caption."]
    assert step.go() == items  # and a later start finds it so


def test_a_better_second_answer_is_still_kept(step):
    step.pictures(3)
    good = "A woman stands in a garden."
    step.answers["0001"] = [("Sure, here is a woman.", "stop"), (good, "stop")]
    step.answers["0002"] = [SAME, ("A dog in the snow.", "stop")]
    step.answers["0003"] = [SAME]  # asked again too; no duplicate any more once 0002 has its new caption
    items = step.go()
    assert step.text("0001") == good and step.text("0002") == "A dog in the snow." and step.text("0003") == SAME[0]
    assert all(i["caption"]["problems"] == [] for i in items.values())


def test_the_second_start_of_the_server_asks_for_a_port_again(step, monkeypatch):
    step.pictures(1)
    ports = iter(range(41000, 41100))
    monkeypatch.setattr(rj, "free_port", lambda: next(ports))
    monkeypatch.setattr(rj.Job, "wait", lambda self, seconds: None)
    Servers.fail = 1
    assert step.go()["0001"]["state"] == "done"
    assert len(Servers.ports) == 2 and Servers.ports[0] != Servers.ports[1]


@pytest.mark.parametrize("ext", ["gguf", "GGUF"])
def test_check_counts_all_parts_of_a_split_model(tmp_path, monkeypatch, ext):
    for i, size in ((1, 1000), (2, 3_000_000), (3, 2_000_000)):
        (tmp_path / f"big-0000{i}-of-00003.{ext}").write_bytes(b"\0" * size)
    (tmp_path / f"other-00002-of-00003.{ext}").write_bytes(b"\0" * 9_000_000)
    s = dict(config.DEFAULT_SETTINGS, model=str(tmp_path / f"big-00001-of-00003.{ext}"))
    monkeypatch.setattr(jobs, "read_settings", lambda: s)
    request = {"settings": {"prompt": {"value": {"system": "s", "user": "u"}}}}
    tokens = int(s["ctx_size"]) * max(1, int(s["slots_per_server"]))
    assert jobs.Caption().check(request, None).vram_mb == jobs.vram_mb(5_001_000, 0, tokens)
    assert jobs._model_size(str(tmp_path / f"big-00004-of-00004.{ext}")) == 0  # parts that are gone count nothing


# ------------------------------------------------------------------ the new look's Settings panel
@pytest.fixture
def new(win):
    """The window in the new look with nothing saved before."""
    win.switch_look(True)
    return win


def _settings(win):
    assert win.frame.open_side("settings")
    return win.frame.settings_form


def test_apply_changes_only_what_the_form_shows(new):
    form = _settings(new)
    form.maxtok.setValue(777)
    folders = {str(Path("pics")): {"prefix": "photo of "}}
    new.s.update(folder_settings=folders, export={"parent": "new"}, trainer_dir="trainer", last_dir="last",
                 vast_api_key="k")  # as their own dialogs do while the panel is open
    new.frame.toggle_fold()
    new.prefix.setText("photo of ")
    new.frame.settings_apply.click()
    for s in (new.s, _saved()):
        assert s["max_tokens"] == 777
        assert s["folder_settings"] == folders and s["export"] == {"parent": "new"}
        assert (s["trainer_dir"], s["last_dir"], s["vast_api_key"]) == ("trainer", "last", "k")
        assert s["prompt_folded"] is True and s["prefix"] == "photo of "
    form.maxtok.setValue(400)  # and back again: the same form applies more than once
    new.frame.settings_apply.click()
    assert new.s["max_tokens"] == 400


def test_apply_keeps_the_chosen_cards_when_none_were_found(new, monkeypatch):
    from captioner import settings_dialog
    monkeypatch.setattr(settings_dialog, "detect_gpus", lambda: [])
    _settings(new)
    new.s["gpus"] = [1]
    new.frame.settings_apply.click()
    assert new.s["gpus"] == [1]


@pytest.mark.parametrize("how", ["light", "page"])
def test_edits_not_applied_survive_light_mode_and_page_size(new, how):
    form, old = _settings(new), new.frame
    form.maxtok.setValue(777)
    form.model.edit.setText("typed.gguf")
    if how == "light":
        old.light_switch.click()
    else:
        old.page_box.setCurrentIndex(old.page_box.findData(100))
    QApplication.processEvents()
    assert new.frame is not old and new.frame.side_name == "settings"
    form = new.frame.settings_form
    assert form.maxtok.value() == 777 and form.model.edit.text() == "typed.gguf"
    assert new.s["max_tokens"] != 777 and new.s["model"] != "typed.gguf"  # still not applied
    new.frame.settings_apply.click()
    s = _saved()
    assert s["max_tokens"] == 777 and s["model"] == "typed.gguf"
    assert (s["theme"] == theme.LIGHT) if how == "light" else (s["page_size"] == 100)  # not the draft's older ones


def test_edits_not_applied_are_dropped_when_the_panel_is_closed_or_the_old_look_comes_back(new):
    before = new.s["max_tokens"]
    _settings(new).maxtok.setValue(777)
    new.frame.close_side()
    assert _settings(new).maxtok.value() == before
    new.frame.settings_form.maxtok.setValue(777)
    new.switch_look(False)
    new.switch_look(True)
    assert _settings(new).maxtok.value() == before


# ------------------------------------------------------------------ the frame made again
def test_the_old_frame_lets_go_of_the_prompt_panel(new):
    """Else its scroll area and the next frame's resize the panel in turn, without end."""
    old, held = new.frame, []
    take_down = old.teardown
    old.teardown = lambda: (take_down(), held.append(old.left_scroll.widget()))  # looked at here: it is deleted next
    new.set_page_size(100)
    assert new.frame is not old
    assert held == [None]
    assert new.frame.left_scroll.widget() is new.prompt_widget


def test_a_page_size_change_with_an_image_selected_does_not_crash(tmp_path):
    """In a process of its own, on the platform whose fonts showed it: the crash takes the process with it."""
    code = textwrap.dedent("""
        import os, sys
        sys.path.insert(0, sys.argv[1])
        from PySide6.QtGui import QImage, QColor
        from PySide6.QtWidgets import QApplication
        app = QApplication([])
        from captioner import main_window
        w = main_window.MainWindow()
        w.resize(1200, 800)
        w.switch_look(True)
        w.show()
        img = QImage(20, 20, QImage.Format_RGB32); img.fill(QColor("blue"))
        p = os.path.join(sys.argv[2], "a.png"); img.save(p)
        w.model.add_paths([p])
        app.processEvents()
        w.grid.selectAll()
        app.processEvents()
        w.set_page_size(75)
        for _ in range(20):
            app.processEvents()
        print("alive", flush=True)
        os._exit(0)
    """)
    platform = "minimal" if sys.platform == "win32" else "offscreen"  # offscreen can hang on Windows (conftest.py)
    env = {**os.environ, "QT_QPA_PLATFORM": platform,
           "RULZ_CAPTIONER_DIR": str(tmp_path / "app"), "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, "-c", code, str(APP_DIR), str(tmp_path)], env=env, capture_output=True, text=True,
                       timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert r.returncode == 0 and "alive" in r.stdout, (r.returncode, r.stderr[-2000:])


def test_a_note_of_a_frame_that_is_gone_raises_nothing(new, monkeypatch):
    later, raised = [], []
    monkeypatch.setattr(frame_mod.QTimer, "singleShot", staticmethod(lambda ms, f: later.append((ms, f))))
    new.frame.show_note("Settings applied")
    monkeypatch.undo()
    new.set_page_size(100)
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    for ms, f in later:
        try:
            f()
        except RuntimeError as e:
            raised.append(str(e))
    assert later and not raised
    new.frame.show_note("Settings applied", ms=0)
    QApplication.processEvents()
    assert new.frame.note.text() == ""


# ------------------------------------------------------------------ the new look's controls
def _escape(widget):
    """Esc as Qt sends it: first as a question who wants it, then as a key."""
    for t in (QEvent.ShortcutOverride, QEvent.KeyPress):
        QApplication.sendEvent(widget, QKeyEvent(t, Qt.Key_Escape, Qt.NoModifier))


def test_escape_closes_an_open_menu_before_the_side_panel(new, monkeypatch):
    form = _settings(new)
    monkeypatch.setattr(QApplication, "focusWidget", staticmethod(lambda: form.model.edit))
    stopped = []
    monkeypatch.setattr(new, "stop_caption", lambda *a: stopped.append(1))
    menu = QMenu(form.model.edit)
    menu.addAction("Copy")
    menu.popup(QPoint(5, 5))
    assert QApplication.activePopupWidget() is menu
    _escape(menu)
    assert not menu.isVisible() and new.frame.side_name == "settings"
    _escape(form.model.edit)
    assert new.frame.side_name == "" and not stopped


def _wheel(widget):
    ev = QWheelEvent(QPointF(5, 5), QPointF(widget.mapToGlobal(QPoint(5, 5))), QPoint(), QPoint(0, -120), Qt.NoButton,
                     Qt.NoModifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(widget, ev)
    return ev.isAccepted()


def test_the_wheel_over_a_field_without_the_focus_changes_nothing(new):
    form = _settings(new)
    form.ctx.setValue(4096)
    fields = (form.ctx, form.temp, new.frame.page_box)
    before = (form.ctx.value(), form.temp.value(), new.frame.page_box.currentIndex())
    for c in fields:
        assert c.focusPolicy() == Qt.StrongFocus and not c.hasFocus()
        assert not _wheel(c)  # left for the scroll area
    assert (form.ctx.value(), form.temp.value(), new.frame.page_box.currentIndex()) == before


def test_mark_as_checked_follows_the_check(new, tmp_path):
    p = tmp_path / "a.png"
    img = QImage(20, 20, QImage.Format_RGB32)
    img.fill(QColor("blue"))
    assert img.save(str(p))
    (tmp_path / "a.txt").write_text("a cat on a chair", encoding="utf-8")
    new.model.add_paths([str(p)])
    QApplication.processEvents()
    new.grid.selectAll()
    button = new.frame.sel_buttons["checked"]
    assert button.isHidden()
    new._apply_changes([(0, "I'm sorry, I can't describe this.")], "test")
    new.model.recheck()  # the check trails captions by a moment
    assert new.model.items[0]["issues"] and not button.isHidden()
    button.click()
    assert not new.model.items[0].get("issues") and button.isHidden()


class Proc:
    def __init__(self, code=None):
        self.code = code

    def poll(self):
        return self.code


def test_a_dead_server_does_not_hide_the_one_that_runs(new, monkeypatch):
    f = new.frame
    f.open_side("activity")
    monkeypatch.setattr(new.servers, "procs", [(Proc(), None), (Proc(1), None)])
    f._poll()
    assert f.act_servers.text() == "1 local server loaded."
    assert f.act_stop_srv.isEnabled() and f.act_start_srv.isEnabled()  # Start brings the missing one back
    assert f.ring.servers
    monkeypatch.setattr(new.servers, "procs", [(Proc(1), None), (Proc(1), None)])
    f._poll()
    assert not f.act_stop_srv.isEnabled() and not f.ring.servers
    assert f.act_servers.text().startswith("No local server is loaded.")
    monkeypatch.setattr(new.servers, "procs", [])


def test_activity_sees_a_vast_run_end_while_it_is_open(new, monkeypatch):
    runs, reads = [{"run_id": "x"}], []
    monkeypatch.setattr(vast, "open_runs", lambda: reads.append(1) or list(runs))
    f = new.frame
    assert isinstance(f, NewFrame)
    f.open_side("activity")
    assert f.act_vast.text() == "1 open run: download the captions or destroy its instance."
    assert f.act_vast_btn.isEnabled()
    runs.clear()
    polls = round(5000 / frame_mod.POLL_MS)
    for _ in range(polls):  # five seconds' worth
        f._poll()
    assert f.act_vast.text() == "No open Caption on vast.ai run." and not f.act_vast_btn.isEnabled()
    assert len(reads) < polls / 2  # not at every look


def test_several_open_runs_each_have_an_instance(new, monkeypatch):
    monkeypatch.setattr(vast, "open_runs", lambda: [{"run_id": "x"}, {"run_id": "y"}])
    new.frame.open_side("activity")
    assert new.frame.act_vast.text() == "2 open runs: download the captions or destroy their instances."
