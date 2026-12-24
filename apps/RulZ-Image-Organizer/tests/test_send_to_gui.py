"""Send to in the Image Organizer (docs/send-to-contract.md): the selected photos and a finished training set go to the
Image Preparer. Offscreen. Every send folder is a temporary one (conftest sets RULZ_SEND_DIR blank and replaces both
Explorer starters), and the window is given its own starter, so no test starts explorer.exe, the launcher or an app."""
import ast
import json
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QPushButton

from rulz import rulz_sendto


def _wait(qapp, cond, timeout=10):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError
        qapp.processEvents()
        time.sleep(0.01)


@pytest.fixture
def window(qapp, data_dir, monkeypatch):
    monkeypatch.setenv("RULZ_THEME", "dark")
    from PySide6.QtCore import QTimer

    from rulz.ui import theme
    from rulz.ui.main_window import MainWindow

    theme.apply(qapp)
    win = MainWindow()
    win.show()
    opened = []
    win._send_start = opened.append  # never the real Explorer
    win.opened = opened
    yield win
    win.scanner.thread = None
    win.close()
    for t in win.findChildren(QTimer):
        t.stop()
    win.db.close()


@pytest.fixture
def sendroot(tmp_path, monkeypatch):
    root = tmp_path / "send"
    (root / "requests").mkdir(parents=True)
    (root / "launcher.lnk").write_bytes(b"shortcut")
    monkeypatch.setenv("RULZ_SEND_DIR", str(root))
    return root


def _library(window, tmp_path, n=4):
    from PIL import Image

    db = window.db
    folder = tmp_path / "pics"
    folder.mkdir(exist_ok=True)
    db.x("INSERT INTO folders(id,path,added_at) VALUES(1,?,0)", (str(folder),))
    for i in range(n):
        path = folder / f"p{i}.jpg"
        Image.new("RGB", (32, 24), (i * 30, 20, 90)).save(path)
        db.x("INSERT INTO photos(id,folder_id,path,size,mtime,fp,width,height,taken_at,faces_done) "
             "VALUES(?,1,?,1,1,?,32,24,?,1)",
             (i + 1, str(path), str(i), datetime(2021, 5, 1 + i, 12).timestamp()))
    window.data_changed()
    ids = [r[0] for r in db.q("SELECT id FROM photos ORDER BY taken_at DESC, id DESC")]
    qapp = QApplication.instance()
    _wait(qapp, lambda: not window._refresh_timer.isActive())
    window.navigate(window.PHOTOS)  # the grid fills in the background
    _wait(qapp, lambda: len(window.photos.grid.flat) == len(ids))
    return ids


def _select(window, ids):
    grid = window.photos.grid
    grid.selected = set(ids)
    grid.selectionChanged.emit()
    grid.viewport().update()


def _button(widget, text):
    return next(b for b in widget.findChildren(QPushButton) if b.text() == text)


def _requests(root):
    return sorted((root / "requests").glob("*.json"))


def _path(window, photo_id):
    return window.db.one("SELECT path FROM photos WHERE id=?", (photo_id,))[0]


# ---- the selection bar -----------------------------------------------------------------------------------
def test_the_selection_bar_has_send_to_beside_copy_to_folder(qapp, window, tmp_path):
    ids = _library(window, tmp_path)
    _select(window, ids[:2])
    bar = window.photos.sel_bar
    texts = [b.text() for b in bar.findChildren(QPushButton) if b is not bar.close_btn]
    assert texts == ["Show in folder", "Copy paths", "Copy to folder…", "Send to Image Preparer",
                     "Write XMP sidecars", "Favourite", "Add to album…", "Change date…", "Look for…",
                     "Tag with AI", ""]  # the bin: an icon alone, the bar is full
    assert window.photos.recycle_btn.accessibleName() == "Move to Recycle Bin"
    send = _button(bar, "Send to Image Preparer")
    assert not send.property("primary") and not send.property("danger")  # a secondary button
    assert not any(b.property("primary") for b in bar.findChildren(QPushButton))  # the bar has no primary one


def test_the_button_is_hidden_without_a_launcher_and_shown_with_one(qapp, window, tmp_path, sendroot, monkeypatch):
    ids = _library(window, tmp_path)
    monkeypatch.setenv("RULZ_SEND_DIR", "")  # none: tests, demos
    _select(window, ids[:1])
    assert window.photos.send_btn.isHidden()
    monkeypatch.setenv("RULZ_SEND_DIR", str(sendroot))
    _select(window, ids[:2])  # looked at again when the selection changes
    assert not window.photos.send_btn.isHidden() and window.photos.send_btn.isVisibleTo(window.photos)
    (sendroot / "launcher.lnk").unlink()
    _select(window, ids[:1])
    assert window.photos.send_btn.isHidden()


def test_clicking_sends_the_selected_photos_as_pictures(qapp, window, tmp_path, sendroot):
    ids = _library(window, tmp_path)
    before = sorted(os.listdir(tmp_path / "pics"))
    _select(window, ids[:3])
    window.navigate(window.PHOTOS)
    _button(window.photos.sel_bar, "Send to Image Preparer").click()
    _wait(qapp, lambda: _requests(sendroot))  # the files are looked at on a thread of their own first
    (req,) = _requests(sendroot)
    data = json.loads(req.read_text(encoding="utf-8"))
    assert (data["from"], data["to"], data["kind"]) == ("image-organizer", "image-preparer", "pictures")
    assert sorted(data["paths"]) == sorted(_path(window, i) for i in ids[:3])
    assert window.opened == [sendroot / "launcher.lnk"]
    assert "Asked the launcher to open this in Image Preparer" in window.side_status.text()
    assert window.photos.grid.selected == set(ids[:3])  # the selection stays; nothing was moved
    assert sorted(os.listdir(tmp_path / "pics")) == before
    assert rulz_sendto.parse_request(data).kind == "pictures"


def test_photos_that_are_gone_are_left_out_and_counted(qapp, window, tmp_path, sendroot):
    ids = _library(window, tmp_path)
    os.remove(_path(window, ids[0]))
    os.remove(_path(window, ids[1]))
    _select(window, ids)
    window.photos.send_btn.click()
    _wait(qapp, lambda: _requests(sendroot))
    (req,) = _requests(sendroot)
    assert sorted(json.loads(req.read_text(encoding="utf-8"))["paths"]) == sorted(_path(window, i) for i in ids[2:])
    assert "2 photos left out because the file is gone" in window.side_status.text()


def test_when_every_selected_photo_is_gone_nothing_is_sent_and_it_says_so(qapp, window, tmp_path, sendroot, monkeypatch):
    from rulz.ui import dialogs

    ids = _library(window, tmp_path)
    for i in ids:
        os.remove(_path(window, i))
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text, **k: shown.append((title, text)))
    _select(window, ids[:2])
    window.photos.send_btn.click()
    _wait(qapp, lambda: shown)
    assert _requests(sendroot) == [] and window.opened == []
    assert shown and shown[0][0] == "Send to Image Preparer" and "2 photos left out" in shown[0][1]


def test_files_the_launcher_would_refuse_are_left_out_too(qapp, window, tmp_path, sendroot):
    ids = _library(window, tmp_path)
    odd = Path(_path(window, ids[0])).with_name("notes.txt")  # a file that is there but not a picture type
    odd.write_text("x", encoding="utf-8")
    window.db.x("UPDATE photos SET path=? WHERE id=?", (str(odd), ids[0]))
    window.data_changed()
    _select(window, ids[:2])
    window.photos.send_btn.click()  # not a picture type: refused by its name, before any file is looked at
    _wait(qapp, lambda: _requests(sendroot))
    (req,) = _requests(sendroot)
    assert json.loads(req.read_text(encoding="utf-8"))["paths"] == [_path(window, ids[1])]
    assert "1 photo left out because Send to cannot take that file" in window.side_status.text()


def test_a_launcher_that_is_not_set_up_is_explained_not_started(qapp, window, tmp_path, sendroot, monkeypatch):
    from rulz.ui import dialogs

    ids = _library(window, tmp_path)
    (sendroot / "requests").rmdir()  # the launcher has not made its folders
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text, **k: shown.append(text))
    _select(window, ids[:1])
    assert window.send_to_preparer([_path(window, ids[0])]) is True  # the look at the file was started
    _wait(qapp, lambda: shown)
    assert "launcher" in shown[0] and window.opened == []
    assert window._send_checking is False
    assert "Looking at" not in window.side_status.text()  # said what it was doing, then stopped saying it


class _Drive:
    """os.path.isfile for the test's photos: records which thread asked, and can hold the answer back like a sleeping
    drive. Anything else is answered as always."""

    def __init__(self, monkeypatch, folder):
        self.folder, self.real = str(folder), os.path.isfile
        self.threads, self.release = [], threading.Event()
        self.hold = False
        monkeypatch.setattr(os.path, "isfile", self)

    def __call__(self, path):
        if str(path).startswith(self.folder):
            self.threads.append(threading.current_thread())
            if self.hold:
                self.release.wait(10)
        return self.real(path)


def test_the_files_are_looked_at_on_a_thread_of_their_own_and_after_the_text_rule(qapp, window, tmp_path, sendroot,
                                                                                  monkeypatch):
    from rulz.ui import dialogs

    ids = _library(window, tmp_path)
    drive = _Drive(monkeypatch, tmp_path)
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text, **k: shown.append(text))
    # a network path, a name the contract refuses and too many photos: refused on the text, no file is asked
    assert window.send_to_preparer(["\\\\server\\share\\a.jpg", str(tmp_path / "pics" / "a.jpe")]) is False
    assert "None of these photos can be sent" in shown[0] and "2 photos left out" in shown[0]
    many = [str(tmp_path / "pics" / f"p{i}.jpg") for i in range(rulz_sendto.MAX_PICTURES + 1)]
    shown.clear()
    assert window.send_to_preparer(many) is False
    assert "takes up to 20,000 photos" in shown[0]
    assert drive.threads == []  # not one photo was looked at on the window's thread, or at all
    _select(window, ids[:2])
    window.photos.send_btn.click()
    _wait(qapp, lambda: _requests(sendroot))
    assert drive.threads and all(t is not threading.main_thread() for t in drive.threads)


def test_a_second_click_while_the_files_are_looked_at_does_nothing_and_the_status_says_so(qapp, window, tmp_path,
                                                                                         sendroot, monkeypatch):
    ids = _library(window, tmp_path)
    drive = _Drive(monkeypatch, tmp_path)
    drive.hold = True
    paths = [_path(window, i) for i in ids[:2]]
    assert window.send_to_preparer(paths) is True
    assert "Looking at 2 photos" in window.side_status.text()
    assert window.send_to_preparer(paths) is False  # busy
    window.photos.send_btn.click()
    qapp.processEvents()
    drive.release.set()
    _wait(qapp, lambda: _requests(sendroot))
    time.sleep(0.1)
    qapp.processEvents()
    assert len(drive.threads) == 2  # one look at the two photos; the second click started none
    assert len(_requests(sendroot)) == 1 and len(window.opened) == 1
    assert "Asked the launcher" in window.side_status.text()
    assert window.send_to_preparer(paths) is True  # usable again
    _wait(qapp, lambda: len(_requests(sendroot)) == 2)


def test_closing_the_window_while_the_files_are_looked_at_is_safe_and_does_not_wait(qapp, window, tmp_path, sendroot,
                                                                                    monkeypatch):
    from rulz.ui import dialogs

    ids = _library(window, tmp_path)
    drive = _Drive(monkeypatch, tmp_path)
    drive.hold = True
    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text, **k: shown.append(text))
    assert window.send_to_preparer([_path(window, ids[0])]) is True
    _wait(qapp, lambda: drive.threads)
    start = time.monotonic()
    window.close()  # the drive has not answered yet
    assert time.monotonic() - start < 3
    drive.release.set()
    drive.threads[0].join(5)
    for _ in range(20):
        qapp.processEvents()
        time.sleep(0.01)
    assert _requests(sendroot) == [] and window.opened == [] and shown == []  # nobody was waiting any more


# ---- a finished training set -----------------------------------------------------------------------------
def test_a_finished_training_set_offers_send_to_in_its_result(qapp, window, tmp_path, sendroot, monkeypatch):
    from rulz.ui import dialogs

    out = tmp_path / "set"
    out.mkdir()
    (out / "anna_0001.jpg").write_bytes(b"x")
    calls = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text, **k: calls.append((title, text, k)))
    window._reported("Export training set", "3 images written", [], str(out))
    (title, text, kw), = calls
    assert title == "Export training set" and f"Saved in {out}" in text
    label, func = kw["send"]
    assert label == "Send to Image Preparer"
    assert func() == "Asked the launcher to open this in Image Preparer"
    (req,) = _requests(sendroot)
    data = json.loads(req.read_text(encoding="utf-8"))
    assert (data["kind"], data["paths"], data["to"]) == ("folder", [str(out)], "image-preparer")
    assert window.opened == [sendroot / "launcher.lnk"]
    assert (out / "anna_0001.jpg").read_bytes() == b"x"  # nothing was changed


@pytest.mark.parametrize("title, saved", [("Export training set", ""),  # nothing was written
                                          ("Export for family tree", "X"),  # not a training set
                                          ("Write XMP sidecars", "")])
def test_no_send_to_unless_a_training_set_was_written(qapp, window, tmp_path, sendroot, monkeypatch, title, saved):
    from rulz.ui import dialogs

    calls = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text, **k: calls.append(k))
    window._reported(title, "0 images written", [], str(tmp_path) if saved else "")
    assert calls == [{}]


def test_no_send_to_in_the_result_without_a_launcher(qapp, window, tmp_path, monkeypatch):
    from rulz.ui import dialogs

    calls = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text, **k: calls.append(k))
    window._reported("Export training set", "3 images written", [], str(tmp_path))  # RULZ_SEND_DIR is blank here
    assert calls == [{}]


def test_the_result_dialog_has_one_primary_button_and_asks_once(qapp, tmp_path, sendroot):
    from PySide6.QtWidgets import QLabel

    from rulz.ui import dialogs

    asked = []
    dlg = dialogs.info_dialog(None, "Export training set", "3 images written",
                              send=("Send to Image Preparer", lambda: asked.append(1) or "Asked the launcher"))
    buttons = {b.text(): b for b in dlg.findChildren(QPushButton)}
    assert set(buttons) == {"Send to Image Preparer", "OK"}
    assert buttons["OK"].property("primary") and not buttons["Send to Image Preparer"].property("primary")
    buttons["Send to Image Preparer"].click()
    assert asked == [1] and not buttons["Send to Image Preparer"].isEnabled()
    assert any(lb.text() == "Asked the launcher" for lb in dlg.findChildren(QLabel))
    plain = dialogs.info_dialog(None, "x", "y")
    assert [b.text() for b in plain.findChildren(QPushButton)] == ["OK"]


def test_a_training_set_folder_that_is_gone_is_not_sent(qapp, window, tmp_path, sendroot, monkeypatch):
    from rulz.ui import dialogs

    shown = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text, **k: shown.append(text))
    assert window.send_training_set(str(tmp_path / "gone")) is None
    assert _requests(sendroot) == [] and "not there any more" in shown[0]


# ---- starting Explorer from the packaged app --------------------------------------------------------------
BUNDLE = os.path.join(os.path.abspath(os.sep), "Apps", "RulZ Image Organizer", "_internal")


def test_the_packaged_app_does_not_hand_its_bundle_to_what_it_starts():
    from rulz.ui import common

    exe_dir = os.path.dirname(sys.executable)
    env = {"PATH": os.pathsep.join([BUNDLE, os.path.join(BUNDLE, "PySide6"), exe_dir, r"C:\Windows\system32",
                                    r"C:\Tools"]),
           "_MEIPASS2": BUNDLE, "_PYI_APPLICATION_HOME_DIR": BUNDLE, "_pyi_parent_process_level": "1",
           "SystemRoot": r"C:\Windows", "TEMP": r"C:\Temp"}
    got = common.launcher_env(env, frozen=True, bundle=BUNDLE)
    assert got["PATH"].split(os.pathsep) == [r"C:\Windows\system32", r"C:\Tools"]
    assert set(got) == {"PATH", "SystemRoot", "TEMP"}  # nothing else changed
    assert env["PATH"].startswith(BUNDLE)  # the app's own environment is not touched
    same = common.launcher_env(env, frozen=False)  # a source run hands its environment on as it is
    assert same == env and same is not env


def test_explorer_is_started_with_the_link_the_clean_environment_and_the_windows_folder(tmp_path, monkeypatch):
    from rulz.ui import common

    root = tmp_path / "Windows"
    root.mkdir()
    (root / "explorer.exe").write_bytes(b"not a program")
    monkeypatch.setenv("SystemRoot", str(root))
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", BUNDLE, raising=False)
    monkeypatch.setenv("_MEIPASS2", BUNDLE)
    monkeypatch.setenv("PATH", os.pathsep.join([BUNDLE, r"C:\Tools"]))
    seen, dll = [], []
    common.run_explorer(tmp_path / "launcher.lnk", popen=lambda args, **kw: seen.append((args, kw)) or dll.append("start"),
                        set_dll_directory=dll.append)
    assert dll == [None, "start", BUNDLE]  # the bundle's DLL folder is off while Explorer starts, then back
    (args, kw), = seen
    assert args == [str(root / "explorer.exe"), str(tmp_path / "launcher.lnk")]  # the link is the only argument
    assert kw["cwd"] == str(root) and kw["close_fds"] is True and kw["creationflags"] & 0x00000008
    assert "_MEIPASS2" not in kw["env"] and kw["env"]["PATH"] == r"C:\Tools"
    with pytest.raises(OSError):  # no explorer.exe: Send to turns this into "Could not open the launcher"
        monkeypatch.setenv("SystemRoot", str(tmp_path / "nowhere"))
        common.run_explorer(tmp_path / "launcher.lnk", popen=lambda *a, **k: seen.append("started"))
    assert len(seen) == 1
    monkeypatch.setenv("SystemRoot", str(root))
    dll.clear()

    def fails(*a, **k):
        raise OSError("no")

    with pytest.raises(OSError):  # a start that fails still puts the DLL folder back
        common.run_explorer(tmp_path / "launcher.lnk", popen=fails, set_dll_directory=dll.append)
    assert dll == [None, BUNDLE]
    monkeypatch.setattr(sys, "frozen", False, raising=False)  # a source run never touches the DLL folder
    dll.clear()
    common.run_explorer(tmp_path / "launcher.lnk", popen=lambda *a, **k: None, set_dll_directory=dll.append)
    assert dll == []


def test_the_test_run_cannot_start_explorer(tmp_path):
    from rulz.ui import common

    with pytest.raises(BaseException) as e:
        common.start_explorer(tmp_path / "launcher.lnk")  # conftest replaced it
    assert not isinstance(e.value, Exception) and "explorer.exe" in str(e.value)


# ---- the packaged build -----------------------------------------------------------------------------------
def test_the_send_to_module_is_imported_where_the_packager_can_see_it():
    """PyInstaller bundles what the code imports by name. The module is imported statically (no importlib or
    __import__) by the window and the page, and the spec does not exclude it."""
    app = Path(__file__).resolve().parent.parent
    for name in ("main_window", "photos_page"):
        tree = ast.parse((app / "rulz" / "ui" / f"{name}.py").read_text(encoding="utf-8"))
        imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module in (None, "")
                    and n.level == 2 for a in n.names}
        assert "rulz_sendto" in imported, name
    assert (app / "rulz" / "rulz_sendto.py").is_file()
    spec = (app / "RulZImageOrganizer.spec").read_text(encoding="utf-8")
    assert "rulz_sendto" not in spec and "excludes" in spec  # nothing there removes it
