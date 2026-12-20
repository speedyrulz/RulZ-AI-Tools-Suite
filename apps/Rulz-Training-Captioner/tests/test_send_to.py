"""Send to in the Training Captioner (docs/send-to-contract.md): folders other RulZ apps hand over (taken at once on
threads of their own, added when no dialog or menu is open), "Send folder to RulZ AI Trainer" in the File menu, and
"Send to RulZ AI Trainer" after Export dataset. Every send folder is a temporary one (conftest sets RULZ_SEND_DIR
blank), and no test starts explorer.exe, the launcher or an app: the starter is injected."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QMessageBox

from captioner import export, export_dialog, main_window, receive, rulz_sendto
from captioner.model import ERROR


def _image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = QImage(16, 16, QImage.Format_RGB32)
    img.fill(QColor("green"))
    assert img.save(str(path))
    return str(path)


def _wait(cond, timeout=10.0):
    end = time.time() + timeout
    while not cond():
        if time.time() > end:
            raise TimeoutError
        QApplication.processEvents()
        time.sleep(0.005)


def _settle(win):
    _wait(lambda: not win.adding)
    QApplication.processEvents()


@pytest.fixture
def win(boxes):
    """The main window as in conftest, but whatever it looks at in its inbox stops with the test: a window that is only
    deleted later would keep polling the next test's send folder."""
    from captioner import main_window as mw

    w = mw.MainWindow()
    yield w
    for t in (w._recv_timer, w._recv_drain):
        if t is not None:
            t.stop()
    w._receiver.close(wait=0.5)
    w.servers.stop()
    w.deleteLater()


@pytest.fixture
def sendroot(tmp_path, monkeypatch):
    """A send folder as the launcher leaves it, with the shortcut, and a starter that only records."""
    root = tmp_path / "send"
    (root / "requests").mkdir(parents=True)
    (root / "inbox" / "training-captioner").mkdir(parents=True)
    (root / "launcher.lnk").write_bytes(b"shortcut")
    monkeypatch.setenv("RULZ_SEND_DIR", str(root))
    return root


@pytest.fixture
def started(win):
    """The links this window would have opened with Explorer."""
    opened = []
    win._send_start = opened.append
    return opened


def _hand_over(root, folder, sender="image-preparer", token="0a1b2c3d", at=None, data=None):
    at = int(time.time() * 1000) if at is None else at
    data = data or {"version": 1, "from": sender, "to": "training-captioner", "kind": "folder", "paths": [str(folder)],
                    "at": at}
    path = root / "inbox" / "training-captioner" / f"{at:013d}-{sender}-{token}.json"
    path.write_bytes(json.dumps(data).encode("utf-8"))
    return path


def _requests(root):
    return sorted((root / "requests").glob("*.json"))


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class _Boxes(list):
    """The texts of the questions asked; `answer` is what they are answered with, `warned` the warnings shown."""

    def __init__(self):
        super().__init__()
        self.answer = [QMessageBox.Yes]
        self.warned = []


@pytest.fixture
def questions(monkeypatch):
    seen = _Boxes()
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda parent, title, text, *a: seen.append(text) or seen.answer[0]))
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda parent, title, text, *a: seen.warned.append((title, text))))
    return seen


# ------------------------------------------------------------------ the module's own wiring
def test_the_receiver_files_are_in_place():
    app = Path(__file__).resolve().parent.parent
    assert json.loads((app / "rulz-receive.json").read_text(encoding="utf-8")) == {"version": 1, "kinds": ["folder"]}
    assert receive.APP_ID == "training-captioner"


def test_a_window_looks_nowhere_until_the_app_says_so(win, sendroot):
    assert win._recv_timer is None
    assert win.start_receiving() is True and win._recv_timer is not None
    assert win.start_receiving() is True  # once


def test_without_a_send_folder_nothing_is_looked_at(win, monkeypatch):
    monkeypatch.setenv("RULZ_SEND_DIR", "")
    assert win.start_receiving() is False and win._recv_timer is None


# ------------------------------------------------------------------ receiving
def test_a_folder_is_added_with_its_subfolders_and_says_from_whom(win, sendroot, tmp_path, monkeypatch):
    kept = _image(tmp_path / "mine" / "keep.png")
    win.model.add_paths([kept])
    (tmp_path / "mine" / "keep.txt").write_text("unsaved? no: saved", encoding="utf-8")
    a, b = _image(tmp_path / "sent" / "a.png"), _image(tmp_path / "sent" / "deep" / "b.png")
    forward = []
    monkeypatch.setattr(win, "_bring_forward", lambda: forward.append(1))
    hand = _hand_over(sendroot, tmp_path / "sent")
    win.start_receiving(interval_ms=50)
    _wait(lambda: len(win.model.items) == 3)
    _settle(win)
    paths = {it["path"] for it in win.model.items}
    assert {kept, a, b} <= paths  # what was there stays
    assert "Added 2 image(s) from RulZ Image Preparer" in win.statusBar().currentMessage()
    assert forward and not hand.exists()  # taken at once, and the window came forward
    assert list((sendroot / "inbox" / "training-captioner").iterdir()) == []


def test_a_folder_from_an_app_an_agent_is_testing_is_added_without_coming_forward(win, sendroot, tmp_path, monkeypatch):
    a = _image(tmp_path / "sent" / "a.png")
    forward = []
    monkeypatch.setattr(win, "_bring_forward", lambda: forward.append(1))
    at = int(time.time() * 1000)
    _hand_over(sendroot, tmp_path / "sent", data={"version": 1, "from": "image-preparer", "to": "training-captioner",
                                                   "kind": "folder", "paths": [str(tmp_path / "sent")], "at": at,
                                                   "background": True})
    win.start_receiving(interval_ms=50)
    _wait(lambda: any(it["path"] == a for it in win.model.items))
    _settle(win)
    assert "Added 1 image(s) from RulZ Image Preparer" in win.statusBar().currentMessage()
    assert forward == []  # the user's work stays in front


def test_an_empty_folder_is_told_too(win, sendroot, tmp_path):
    (tmp_path / "empty").mkdir()
    _hand_over(sendroot, tmp_path / "empty", sender="image-preparer")
    win.start_receiving(interval_ms=50)
    _wait(lambda: "no images in the folder" in win.statusBar().currentMessage())
    assert "RulZ Image Preparer sent" in win.statusBar().currentMessage()


def test_a_folder_already_in_the_list_is_told_too(win, sendroot, tmp_path):
    a = _image(tmp_path / "sent" / "a.png")
    win.model.add_paths([a])
    _hand_over(sendroot, tmp_path / "sent")
    win.start_receiving(interval_ms=50)
    _wait(lambda: "No new images from RulZ Image Preparer" in win.statusBar().currentMessage())
    assert len(win.model.items) == 1


def test_a_hand_over_that_fails_the_check_gives_a_message(win, sendroot, tmp_path):
    gone = tmp_path / "gone"
    _hand_over(sendroot, gone, token="aaaaaaaa")  # the folder is not there
    win.start_receiving(interval_ms=50)
    _wait(lambda: "sent something that cannot be used" in win.statusBar().currentMessage())
    assert win.model.items == [] and "RulZ Image Preparer" in win.statusBar().currentMessage()


def test_a_dialog_that_is_open_holds_the_adding_but_not_the_taking(win, sendroot, tmp_path):
    a = _image(tmp_path / "sent" / "a.png")
    win._dialogs += 1  # a file dialog is open
    hand = _hand_over(sendroot, tmp_path / "sent")
    win.start_receiving(interval_ms=50)
    _wait(lambda: not hand.exists())  # taken at once
    _wait(lambda: len(win._arrived) == 1)
    _settle(win)
    time.sleep(0.4)
    QApplication.processEvents()
    assert win.model.items == [] and len(win._arrived) == 1  # held, not thrown away
    win._dialogs -= 1
    _wait(lambda: len(win.model.items) == 1)
    assert win.model.items[0]["path"] == os.path.normpath(a) and win._arrived == []


def test_an_open_menu_holds_the_adding(win, sendroot, tmp_path, monkeypatch):
    _image(tmp_path / "sent" / "a.png")
    busy = [True]
    monkeypatch.setattr(win, "_recv_busy", lambda: busy[0])
    _hand_over(sendroot, tmp_path / "sent")
    win.start_receiving(interval_ms=50)
    _wait(lambda: len(win._arrived) == 1)
    time.sleep(0.3)
    QApplication.processEvents()
    assert win.model.items == []
    busy[0] = False
    _wait(lambda: len(win.model.items) == 1)


def test_adding_while_captioning_runs_is_allowed_like_add_folder(win, sendroot, tmp_path, monkeypatch):
    _image(tmp_path / "sent" / "a.png")
    monkeypatch.setattr(win, "_busy", lambda: True)  # a job is running
    assert not win._recv_busy()
    win._arrived.append(receive.Incoming("RulZ Image Preparer", folder=str(tmp_path / "sent")))
    win._apply_arrivals()
    _settle(win)
    assert len(win.model.items) == 1


def test_a_caption_being_typed_is_not_lost_when_a_folder_arrives(win, sendroot, tmp_path):
    a = _image(tmp_path / "mine" / "a.png")
    win.model.add_paths([a])
    win.resize(900, 600)
    win.show()
    QApplication.processEvents()
    win.grid.edit(win.proxy.index(0, 0))
    editor = next(iter(win.grid.viewport().findChildren(main_window.CaptionEditor)), None)
    assert editor is not None
    editor.setPlainText("typed, not saved yet")
    _image(tmp_path / "sent" / "b.png")
    win._arrived.append(receive.Incoming("RulZ Image Preparer", folder=str(tmp_path / "sent")))
    win._apply_arrivals()
    _settle(win)
    assert len(win.model.items) == 2
    assert editor.toPlainText() == "typed, not saved yet" and not editor.isHidden()
    assert win.model.items[0]["caption"] == ""  # nothing was written for it
    win.hide()


def test_a_look_that_finds_nothing_says_nothing(win, sendroot):
    win.start_receiving(interval_ms=50)
    time.sleep(0.3)
    QApplication.processEvents()
    assert win.statusBar().currentMessage() == "" and win._arrived == []


# ------------------------------------------------------------------ the receiver's threads
_REAL_POLL = rulz_sendto.poll


class _Gate:
    """A poll that is stuck on its first call (a dead drive) and works on the next ones."""

    def __init__(self):
        self.release = threading.Event()
        self.first = threading.Event()
        self.calls = 0
        self.lock = threading.Lock()

    def __call__(self, app_id):
        with self.lock:
            self.calls += 1
            mine = self.calls
        if mine == 1:
            self.first.set()
            self.release.wait(30)
            return []
        return _REAL_POLL(app_id)


def test_a_stuck_look_does_not_hold_up_the_next_one(sendroot, tmp_path):
    gate = _Gate()
    r = receive.Receiver(poll=gate)
    try:
        assert r.look() and gate.first.wait(5)
        folder = tmp_path / "second"
        folder.mkdir()
        _hand_over(sendroot, folder, token="bbbbbbbb")  # sent while the first look is still stuck
        t0 = time.monotonic()
        assert r.look()
        got = []
        while not got and time.monotonic() - t0 < 5:
            got = r.take()
            time.sleep(0.01)
        assert [g.folder for g in got] == [str(folder)] and time.monotonic() - t0 < 2  # well inside the 8 seconds
        assert r.running() == 1  # the first one is still stuck
    finally:
        gate.release.set()
        r.close()


def test_a_stuck_look_does_not_stop_the_window_taking_a_second_hand_over(win, sendroot, tmp_path, monkeypatch):
    gate = _Gate()
    monkeypatch.setattr(rulz_sendto, "poll", gate)
    win.start_receiving(interval_ms=50)
    _wait(gate.first.is_set, 5)  # the first look is stuck now
    _image(tmp_path / "sent" / "a.png")
    hand = _hand_over(sendroot, tmp_path / "sent")
    _wait(lambda: not hand.exists(), 5)  # taken by a later look, well inside the launcher's 8 seconds
    _wait(lambda: len(win.model.items) == 1)
    gate.release.set()
    win.close()


def test_closing_never_waits_for_a_stuck_look(win, sendroot, monkeypatch):
    gate = _Gate()
    monkeypatch.setattr(rulz_sendto, "poll", gate)
    win.start_receiving(interval_ms=50)
    _wait(gate.first.is_set, 5)
    errors = []
    old_hook, threading.excepthook = threading.excepthook, lambda args: errors.append(args)
    try:
        t0 = time.monotonic()
        win.close()
        waited = time.monotonic() - t0
        assert waited < 3  # about a second, never the 30 the look is stuck for
        assert win._receiver.running() == 1 and win._closing
        QApplication.processEvents()
        gate.release.set()  # the stuck look ends after the window is gone: nothing is signalled, nothing crashes
        _wait(lambda: win._receiver.running() == 0, 5)
        assert errors == [] and win._receiver.take() == []
    finally:
        threading.excepthook = old_hook
        gate.release.set()


def test_the_looks_are_daemon_threads_and_the_receiver_stops_taking_after_close():
    gate = _Gate()
    r = receive.Receiver(poll=gate)
    before = set(threading.enumerate())
    assert r.look() and gate.first.wait(5)
    (t,) = [t for t in threading.enumerate() if t.name == "send-to-look" and t not in before]
    assert t.daemon
    t0 = time.monotonic()
    assert r.close(wait=0.3) == 1 and time.monotonic() - t0 < 1.5
    assert r.look() is False
    gate.release.set()
    t.join(5)


def test_a_process_with_a_stuck_look_still_exits(tmp_path):
    """A look stuck for good must not keep the process alive after the window is gone."""
    app = Path(__file__).resolve().parent.parent
    code = (
        "import sys, threading, time\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from captioner import receive\n"
        "r = receive.Receiver(poll=lambda app_id: threading.Event().wait(600))\n"
        "r.look(); time.sleep(0.2); print('left', r.close(wait=0.2))\n")
    env = dict(os.environ, RULZ_SEND_DIR="", RULZ_EVENTS_DIR="")
    done = subprocess.run([sys.executable, "-c", code, str(app)], capture_output=True, text=True, timeout=60, env=env)
    assert done.returncode == 0 and done.stdout.strip() == "left 1", done.stderr


# ------------------------------------------------------------------ File > Send folder to RulZ AI Trainer
def _list(win, *files):
    win.model.add_paths(list(files))
    QApplication.processEvents()


def test_the_entry_is_in_the_file_menu_and_hidden_without_a_launcher(win, tmp_path, monkeypatch):
    menu = win.a_send.associatedObjects()[0]
    assert menu.title() == "&File" and win.a_send.text() == "Send folder to RulZ AI Trainer…"
    win._update_send_action()
    assert not rulz_sendto.available()  # RULZ_SEND_DIR is blank here
    assert win.a_send.isVisible() is False


def test_the_entry_follows_the_list(win, sendroot, tmp_path, started):
    win.show()
    win._update_send_action()
    assert win.a_send.isVisible() and not win.a_send.isEnabled() and "Add images first" in win.a_send.toolTip()
    _list(win, _image(tmp_path / "set" / "a.png"), _image(tmp_path / "set" / "b.png"))
    win._update_send_action()
    assert win.a_send.isEnabled() and str(tmp_path / "set") in win.a_send.toolTip()
    _list(win, _image(tmp_path / "set" / "deeper" / "c.png"))  # under the same folder is fine
    win._update_send_action()
    assert win.a_send.isEnabled()
    _list(win, _image(tmp_path / "other" / "d.png"))  # the common folder is now tmp_path itself: still one folder
    win._update_send_action()
    assert win.a_send.isEnabled() and str(tmp_path) in win.a_send.toolTip()
    win.hide()


def test_the_entry_is_off_for_a_whole_drive_other_drives_and_a_running_job(win, sendroot, tmp_path, monkeypatch):
    drive = os.path.splitdrive(str(tmp_path))[0] + "\\"
    win.model.items = [{"path": drive + "a.png", "caption": "x"}, {"path": drive + "b.png", "caption": "x"}]
    folder, why = win._send_folder()
    assert folder is None and "Export dataset" in why  # the images lie on a whole drive
    win.model.items = [{"path": "C:\\x\\a.png", "caption": ""}, {"path": "Z:\\y\\b.png", "caption": ""}]
    folder, why = win._send_folder()
    assert folder is None and "Export dataset" in why  # two drives
    win.model.items = [{"path": str(tmp_path / "s" / "a.png"), "caption": ""}]
    monkeypatch.setattr(win, "_busy", lambda: True)
    folder, why = win._send_folder()
    assert folder is None and "Captioning is running" in why
    monkeypatch.setattr(win, "_busy", lambda: False)
    assert win._send_folder() == (str(tmp_path / "s"), "")
    win.model.items = [{"path": "\\\\server\\share\\s\\a.png", "caption": ""}]
    folder, why = win._send_folder()
    assert folder is None and "cannot open" in why  # a network folder cannot be sent


def test_the_trainers_own_datasets_folder_and_its_parents_are_not_sent(win, sendroot, tmp_path):
    trainer = tmp_path / "apps" / "RulzTrainer"
    (trainer / "rulztrainer").mkdir(parents=True)
    (trainer / "rulztrainer" / "config.py").write_text("", encoding="utf-8")
    win.s["trainer_dir"] = str(trainer)
    ds = trainer / "datasets"

    def pick(*folders):
        win.model.items = [{"path": str(f / "a.png"), "caption": "x"} for f in folders]
        return win._send_folder()

    folder, why = pick(ds / "anna", ds / "bob")  # the common folder is the datasets folder itself
    assert folder is None and "datasets folder" in why and "Export dataset" in why
    folder, why = pick(ds / "anna", trainer / "other")  # a parent of it
    assert folder is None and "datasets folder" in why
    folder, why = pick(ds / "anna", tmp_path / "elsewhere")  # a grandparent
    assert folder is None and "datasets folder" in why
    assert pick(ds / "anna") == (str(ds / "anna"), "")  # a folder inside it is taken
    assert pick(ds / "anna", ds / "anna" / "deep") == (str(ds / "anna"), "")
    assert pick(tmp_path / "x", tmp_path / "x" / "y") == (str(tmp_path / "x"), "")  # elsewhere is fine
    win.s["trainer_dir"] = ""  # no Trainer found at the given place: nothing to protect
    win.model.items = [{"path": str(tmp_path / "q" / "a.png"), "caption": "x"}]


def test_the_menu_asks_the_disk_for_the_trainer_only_when_the_folder_is_near_its_datasets(win, sendroot, tmp_path,
                                                                                         monkeypatch):
    """_update_send_action runs each time the File menu opens, on the window's thread: a dead drive must not hang it."""
    asked = []
    monkeypatch.setattr(export, "find_trainer", lambda *a, **k: asked.append(a) or None)
    trainer = tmp_path / "apps" / "RulzTrainer"
    win.s["trainer_dir"] = str(trainer)
    monkeypatch.setattr(main_window, "_SIBLING_TRAINER", str(tmp_path / "sibling" / "RulzTrainer"))

    def pick(*folders):
        win.model.items = [{"path": str(f / "a.png"), "caption": "x"} for f in folders]
        return win._send_folder()

    assert pick(tmp_path / "elsewhere" / "x") == (str(tmp_path / "elsewhere" / "x"), "")
    assert pick(trainer / "rulztrainer") == (str(trainer / "rulztrainer"), "")  # in the Trainer, not in its datasets
    assert asked == []
    assert pick(tmp_path / "apps" / "other" / "x") == (str(tmp_path / "apps" / "other" / "x"), "")
    assert asked == []
    pick(trainer / "datasets" / "anna")  # inside the datasets folder
    assert len(asked) == 1
    pick(trainer / "datasets")  # the datasets folder itself
    assert len(asked) == 2
    pick(trainer / "a", tmp_path / "apps" / "b")  # holds it
    assert len(asked) == 3
    pick(tmp_path / "sibling" / "RulzTrainer" / "datasets" / "anna")  # the sibling place counts too
    assert len(asked) == 4
    win.s["trainer_dir"] = ""
    pick(tmp_path / "sibling" / "x", tmp_path / "sibling" / "y")  # holds the sibling's datasets folder
    assert len(asked) == 5
    pick(tmp_path / "elsewhere" / "x")
    assert len(asked) == 5


def test_an_image_taken_out_of_the_list_while_the_folder_is_looked_at_is_asked_about(win, sendroot, tmp_path, started,
                                                                                    questions, monkeypatch):
    files = [_image(tmp_path / "set" / n) for n in ("a.png", "b.png", "c.png")]
    for p in files:
        Path(p).with_suffix(".txt").write_text("a cat", encoding="utf-8")
    win.model.add_paths(files)
    gate, real = threading.Event(), main_window.collect_images

    def slow(*args, **kwargs):
        gate.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(main_window, "collect_images", slow)
    questions.answer[0] = QMessageBox.No
    assert win.send_folder_to_trainer()
    win.model.remove_rows([2])  # c.png leaves the list, and the folder to send stays the same
    gate.set()
    _wait(lambda: not win._send_checking and questions)
    (text,) = questions
    assert "1 image(s) in the folder are not in the list" in text
    assert started == [] and _requests(sendroot) == []


def test_what_arrives_waits_while_a_bulk_edit_is_saving(win):
    assert not win._recv_busy()
    win.writing = True
    assert win._recv_busy()
    win.writing = False


def test_items_in_two_folders_that_share_only_a_drive_root_say_to_use_export(win, sendroot, tmp_path):
    drive = os.path.splitdrive(str(tmp_path))[0]
    win.model.items = [{"path": drive + "\\one\\a.png", "caption": "x"}, {"path": drive + "\\two\\b.png", "caption": "x"}]
    folder, why = win._send_folder()
    assert folder is None and "one folder of their own" in why and "Export dataset" in why


def test_a_complete_folder_is_sent_without_a_question(win, sendroot, tmp_path, started, questions):
    a, b = _image(tmp_path / "set" / "a.png"), _image(tmp_path / "set" / "b.png")
    for p in (a, b):
        Path(p).with_suffix(".txt").write_text("a cat", encoding="utf-8")
    win.model.add_paths([a, b])
    assert win.send_folder_to_trainer()
    _wait(lambda: not win._send_checking)
    assert questions == [] and len(started) == 1 and started[0] == sendroot / "launcher.lnk"
    (req,) = _requests(sendroot)
    data = _read(req)
    assert (data["from"], data["to"], data["kind"], data["paths"]) == (
        "training-captioner", "rulz-trainer", "folder", [str(tmp_path / "set")])
    assert win.statusBar().currentMessage() == "Asked the launcher to open this in RulZ AI Trainer"
    assert rulz_sendto.parse_request(data).kind == "folder"


def test_images_not_in_the_list_or_without_a_caption_are_asked_about_with_counts(win, sendroot, tmp_path, started, questions):
    a = _image(tmp_path / "set" / "a.png")
    _image(tmp_path / "set" / "unlisted1.png")
    _image(tmp_path / "set" / "sub" / "unlisted2.png")
    win.model.add_paths([a])  # no caption
    questions.answer[0] = QMessageBox.No
    assert win.send_folder_to_trainer()
    _wait(lambda: not win._send_checking and questions)
    (text,) = questions
    assert "2 image(s) in the folder are not in the list" in text and "1 listed image(s) have no caption" in text
    assert str(tmp_path / "set") in text
    assert _requests(sendroot) == [] and started == [] and win.statusBar().currentMessage() == "Not sent"
    questions.answer[0] = QMessageBox.Yes
    questions.clear()
    assert win.send_folder_to_trainer()
    _wait(lambda: len(started) == 1)
    assert len(questions) == 1 and len(_requests(sendroot)) == 1


def test_a_caption_that_cannot_be_saved_stops_the_send(win, sendroot, tmp_path, started, questions, monkeypatch):
    from captioner import model as model_module

    a = _image(tmp_path / "set" / "a.png")
    Path(a).with_suffix(".txt").write_text("old", encoding="utf-8")
    win.model.add_paths([a])
    win.resize(900, 600)
    win.show()
    QApplication.processEvents()
    win.grid.edit(win.proxy.index(0, 0))
    editor = next(iter(win.grid.viewport().findChildren(main_window.CaptionEditor)))
    editor.setPlainText("typed")
    editor.document().setModified(True)

    def fail(path, text):
        raise OSError("disk full")

    monkeypatch.setattr(model_module, "write_caption", fail)
    assert win.send_folder_to_trainer() is False
    assert _requests(sendroot) == [] and started == []
    assert "could not be saved" in win.statusBar().currentMessage()
    assert not editor.isHidden() and editor.toPlainText() == "typed"  # what was typed stays
    win.hide()


def test_a_typed_caption_is_saved_before_the_send(win, sendroot, tmp_path, started, questions):
    a = _image(tmp_path / "set" / "a.png")
    win.model.add_paths([a])
    win.resize(900, 600)
    win.show()
    QApplication.processEvents()
    win.grid.edit(win.proxy.index(0, 0))
    editor = next(iter(win.grid.viewport().findChildren(main_window.CaptionEditor)))
    editor.setPlainText("a cat on a sofa")
    editor.document().setModified(True)
    assert win.send_folder_to_trainer()
    _wait(lambda: len(started) == 1)
    assert Path(a).with_suffix(".txt").read_text(encoding="utf-8").strip() == "a cat on a sofa"
    assert questions == []  # saved first, so the image has its caption
    win.hide()


def test_the_list_changing_while_the_folder_is_looked_at_stops_the_send(win, sendroot, tmp_path, started, questions):
    a = _image(tmp_path / "set" / "a.png")
    Path(a).with_suffix(".txt").write_text("x", encoding="utf-8")
    win.model.add_paths([a])
    assert win.send_folder_to_trainer()
    win.model.add_paths([_image(tmp_path / "set2" / "b.png")])  # now the folder is the parent: not what was checked
    _wait(lambda: not win._send_checking)
    assert started == [] and "changed" in win.statusBar().currentMessage()


def test_a_refused_send_is_shown_and_nothing_is_left(win, sendroot, tmp_path, started, questions):
    a = _image(tmp_path / "set" / "a.png")
    Path(a).with_suffix(".txt").write_text("x", encoding="utf-8")
    win.model.add_paths([a])
    (sendroot / "requests").rmdir()  # the launcher has not made its folders
    assert win.send_folder_to_trainer()
    _wait(lambda: questions.warned)
    assert "launcher" in questions.warned[0][1] and started == []


# ------------------------------------------------------------------ Send to after Export dataset
def _export(tmp_path, items, **kw):
    apps = tmp_path / "apps"
    (apps / "cap").mkdir(parents=True, exist_ok=True)
    dlg = export_dialog.ExportDialog(items, set(), "", {"parent": str(tmp_path / "out")}, None, None,
                                     app_dir=apps / "cap", **kw)
    return dlg


def _run(dlg):
    dlg.start()
    _wait(lambda: dlg.worker is None, 15)
    QApplication.processEvents()


def _one(tmp_path):
    p = tmp_path / "src" / "1.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"image")
    return [(str(p), "a cat", False)]


def test_the_export_dialog_offers_send_to_after_an_export(tmp_path, sendroot):
    told, sent = [], []
    dlg = _export(tmp_path, _one(tmp_path))
    dlg.send_to = lambda folder: sent.append(folder) or "Asked the launcher to open this in RulZ AI Trainer"
    dlg.live = lambda: (False, 0)
    assert dlg.send_btn.isHidden()  # not before the export
    _run(dlg)
    assert dlg.finished_path and not dlg.send_btn.isHidden() and dlg.send_btn.text() == "Send to RulZ AI Trainer"
    assert dlg.send_btn.objectName() == "" and dlg.close_btn.objectName() == "primary"  # still one primary button
    assert dlg.send_label.isHidden()  # nothing was wrong with the export
    dlg.send_btn.click()
    assert sent == [dlg.finished_path]
    assert "Asked the launcher to open this in RulZ AI Trainer" in dlg.send_label.text() and not dlg.send_label.isHidden()
    assert not dlg.send_btn.isEnabled()  # the launcher is asking already
    dlg.send_btn.click()
    assert sent == [dlg.finished_path] and dlg.send_label.text().count("Asked the launcher") == 1


def test_the_send_button_stays_usable_after_a_failed_ask(tmp_path, sendroot):
    answers, sent = [None, "Asked the launcher to open this in RulZ AI Trainer"], []
    dlg = _export(tmp_path, _one(tmp_path))
    dlg.send_to = lambda folder: sent.append(folder) or answers.pop(0)
    dlg.live = lambda: (False, 0)
    _run(dlg)
    dlg.send_btn.click()  # refused: the window showed why
    assert dlg.send_btn.isEnabled() and dlg.send_label.isHidden()
    dlg.send_btn.click()
    assert len(sent) == 2 and not dlg.send_btn.isEnabled()


@pytest.mark.parametrize("live, busy, words", [
    ((True, 0), False, "captioning was still running"),
    ((False, 2), False, "2 image(s) failed to caption"),
    ((False, 0), True, "captioning was still running"),
])
def test_an_export_that_may_be_incomplete_says_so(tmp_path, sendroot, live, busy, words):
    dlg = _export(tmp_path, _one(tmp_path), busy=busy)
    dlg.send_to = lambda folder: "ok"
    dlg.live = lambda: live
    _run(dlg)
    assert not dlg.send_label.isHidden() and "The dataset may be incomplete" in dlg.send_label.text()
    assert words in dlg.send_label.text()


def test_the_export_dialog_has_no_send_button_without_the_launcher_or_the_window(tmp_path, monkeypatch):
    dlg = _export(tmp_path, _one(tmp_path))
    dlg.send_to = lambda folder: "ok"
    _run(dlg)  # RULZ_SEND_DIR is blank: no launcher
    assert dlg.send_btn.isHidden()
    root = tmp_path / "send"
    root.mkdir()
    (root / "launcher.lnk").write_bytes(b"x")
    monkeypatch.setenv("RULZ_SEND_DIR", str(root))
    plain = _export(tmp_path / "again", _one(tmp_path / "again"))
    _run(plain)  # a launcher, but the dialog was made without a way to send
    assert plain.send_btn.isHidden()


def test_the_window_wires_the_dialog_and_sends_the_exported_folder(win, sendroot, tmp_path, started):
    p = _image(tmp_path / "src" / "1.png")
    Path(p).with_suffix(".txt").write_text("a cat", encoding="utf-8")
    win.model.add_paths([p])
    QApplication.processEvents()
    win.export_dataset()
    dlg = win._export_dlg
    assert dlg.send_to == win._send_to_trainer and dlg.live == win._export_live
    dlg.parent_box.setText(str(tmp_path / "out"))
    dlg.name_box.setText("set1")
    _run(dlg)
    assert not dlg.send_btn.isHidden()
    dlg.send_btn.click()
    (req,) = _requests(sendroot)
    assert _read(req)["paths"] == [str(tmp_path / "out" / "set1")] and _read(req)["to"] == "rulz-trainer"
    assert started == [sendroot / "launcher.lnk"]
    dlg.reject()


def test_the_window_counts_failed_images_for_the_dialog(win, tmp_path):
    p = _image(tmp_path / "src" / "1.png")
    win.model.add_paths([p])
    assert win._export_live() == (False, 0)
    win.model.items[0]["status"] = ERROR
    assert win._export_live() == (False, 1)
