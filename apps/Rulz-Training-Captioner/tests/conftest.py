"""Shared test setup. Runs before the test modules import anything from the app."""
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "minimal")  # no window needed; "offscreen" can hang on Windows
# settings and prompts go to a throwaway folder, never the user's %APPDATA%\RulzCaptioner
os.environ["RULZ_CAPTIONER_DIR"] = tempfile.mkdtemp(prefix="rulz-captioner-tests-")
os.environ["RULZ_EVENTS_DIR"] = ""  # job notes go nowhere unless a test gives them a folder
os.environ["RULZ_SEND_DIR"] = ""  # Send to looks nowhere (never the real %APPDATA%\RulZ AI Tools Suite folder)
os.environ["RULZ_VAST_MACHINES_FILE"] = os.path.join(os.environ["RULZ_CAPTIONER_DIR"], "vast-machines.json")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

from captioner import rulz_sendto  # noqa: E402


class StartedExplorer(BaseException):  # not an Exception: send() would turn that into "could not open"
    pass


def _refuse(link):
    raise StartedExplorer(f"a test tried to start explorer.exe with {link}")


rulz_sendto._start_explorer = _refuse  # for the whole run: no test starts explorer.exe, the launcher or an app
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

APP = QApplication.instance() or QApplication([])  # widgets (window, dialog) need a QApplication


@pytest.fixture
def boxes(monkeypatch):
    """Message boxes record what they would show instead of waiting for a click."""
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda parent, title, text, *a: shown.append(title)))
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda parent, title, text, *a: shown.append(title) or QMessageBox.Yes))
    return shown


@pytest.fixture
def win(boxes):
    """The main window, never shown. Imported here, after the settings folder above is in place."""
    from captioner import main_window
    w = main_window.MainWindow()
    yield w
    w.engine.active = w.vast.active = False  # a test that failed half way: closing the window must not ask
    w.pending_job = None
    w.servers.stop()
    w.deleteLater()


@pytest.fixture(autouse=True)
def _ssh_is_there(monkeypatch):
    """The vast.ai window asks for ssh and scp first; the tests use fakes and must not depend on the PC having them."""
    from captioner import vast
    monkeypatch.setattr(vast, "missing_ssh", lambda: "")


@pytest.fixture(autouse=True)
def _not_background(monkeypatch):
    """Claude's shell sets RULZ_BACKGROUND=1; the app's window tests expect the normal show/raise."""
    monkeypatch.delenv("RULZ_BACKGROUND", raising=False)


def pytest_sessionfinish(session, exitstatus):
    """Windows the tests left behind are closed and deleted while Qt still runs. Left to Python's own exit, their
    teardown crashed the process after every test had passed (exit code 139), which would turn CI red."""
    import sys
    import threading

    from PySide6.QtCore import QCoreApplication, QEvent

    # a real question here would wait for a click that never comes, or crash with the window it belongs to
    QMessageBox.question = QMessageBox.warning = staticmethod(lambda *a, **k: QMessageBox.Yes)
    for w in QApplication.topLevelWidgets():
        w.close()
        w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    QApplication.processEvents()
    left = [t.name for t in threading.enumerate() if t is not threading.main_thread() and t.is_alive()]
    if left:
        print(f"\nthreads still running at the end: {left}", file=sys.stderr)
