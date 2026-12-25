"""Every test gets its own library folder (RULZ_DATA_DIR), so a real library is never touched."""
import os
import sys
import tempfile
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.name == "nt":
    # Offscreen, Qt doesn't look for the fonts of Windows. Without any, each letter is measured as a square: text is
    # twice as wide as on a screen, and what a test says about a small window isn't true.
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
# Also outside the data_dir fixture (a test without it, or a scan thread still writing after its test ended and
# its RULZ_DATA_DIR was restored): never the real library in AppData.
os.environ["RULZ_DATA_DIR"] = tempfile.mkdtemp(prefix="rulz-tests-")
# Send to looks nowhere (never the real %APPDATA%\RulZ AI Tools Suite folder), job notes go nowhere, and no test can
# start explorer.exe, the launcher or an app: both Explorer starters are replaced for the whole run.
os.environ["RULZ_SEND_DIR"] = ""
os.environ["RULZ_EVENTS_DIR"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rulz import recycle  # noqa: E402 - needs the two lines above

# No test reaches the real Recycle Bin by accident, not even from a thread that outlives its test: the function that
# asks Windows is replaced for the whole run. The one test that wants it takes it from REAL_RECYCLE (marker real_bin).
REAL_RECYCLE = {name: getattr(recycle, name)
                for name in ("_shell_recycle", "_load_com", "_volume_root", "_read_volume")}


def _no_recycling(path, guard):
    raise AssertionError(f"a test tried to send {path} to the Recycle Bin")


recycle._shell_recycle = _no_recycling
recycle._load_com = lambda: True
recycle._volume_root = lambda real: "T:\\"
recycle._read_volume = lambda root: recycle._Volume(None, 1 << 40, 0)


def pytest_configure(config):
    config.addinivalue_line("markers", "real_bin: sends one test file to the real Recycle Bin of this PC")


class FakeBin:
    """Stands in for Windows: moves the file to a folder on the same drive, as the real bin does. ``mode`` is what
    Windows does with the next files; ``before``/``after`` are called around it (to stop the test right there).
    ``too_late`` is called between the last check of the name and what Windows does."""

    def __init__(self, make_folder):
        self._make_folder, self._folder = make_folder, None
        self.mode = "ok"
        self.asked: list[str] = []
        self.before = self.too_late = self.after = None

    @property
    def folder(self):
        if self._folder is None:
            self._folder = self._make_folder("bin")
        return self._folder

    def files(self) -> list[str]:
        return sorted(p.name for p in self.folder.iterdir())

    def __call__(self, path, guard):
        assert os.path.isabs(path)
        self.asked.append(path)
        if self.before:
            self.before(path)
        if not os.path.exists(path) or not os.path.samefile(path, guard):
            return None, recycle.MOVED
        if self.too_late:
            self.too_late(path)
        mode = self.mode(path) if callable(self.mode) else self.mode
        item, why = str(self.folder / f"$R{len(self.asked):04d}{os.path.splitext(path)[1]}"), ""
        if mode == "locked":                     # Windows couldn't: the file stays
            item, why = None, "The file is in use"
        elif mode == "permanent":                # deleted for good, and reported as fine
            os.unlink(path)
            item = None
        elif mode == "silent":                   # recycled, but Windows doesn't say where
            os.rename(path, item)
            item = None
        elif mode == "wrong item":               # something else is at the place it names
            os.unlink(path)
            Path(item).write_bytes(b"another file")
        elif mode == "replaced":                 # deleted, and another program took the name at once
            os.unlink(path)
            Path(path).write_bytes(b"a new file of another program")
            item = None
        else:
            assert mode == "ok", mode
            os.rename(path, item)
        if self.after:
            self.after(path)
        return item, why


@pytest.fixture(autouse=True)
def fake_bin(tmp_path_factory):
    """The Recycle Bin of this test (see FakeBin)."""
    fake = FakeBin(tmp_path_factory.mktemp)
    recycle._shell_recycle = fake
    yield fake
    recycle._shell_recycle = _no_recycling


class StartedExplorer(BaseException):  # not an Exception: send() would turn that into "could not open"
    pass


def _refuse(link, *args, **kwargs):
    raise StartedExplorer(f"a test tried to start explorer.exe with {link}")


from rulz import rulz_sendto  # noqa: E402
from rulz.ui import common  # noqa: E402

rulz_sendto._start_explorer = _refuse
common.start_explorer = _refuse


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    d = tmp_path / "data"
    monkeypatch.setenv("RULZ_DATA_DIR", str(d))
    return d


@pytest.fixture
def db(data_dir):
    from rulz.db import Database

    database = Database()
    yield database
    database.close()


@pytest.fixture(autouse=True)
def folders_answer_at_once():
    """The copy and export windows wait a moment for a folder to answer and carry on without it. On a busy test PC that
    moment can be too short, so here they wait longer; a test about a slow folder sets its own time.
    (Not with the test's own ``monkeypatch``: asking for it here would undo it after no_windows_left, not before.)"""
    from rulz.ui.dialogs import FolderCheck

    with pytest.MonkeyPatch.context() as m:
        m.setattr(FolderCheck, "QUICK", 30.0)
        yield


@pytest.fixture(autouse=True)
def no_windows_left():
    """Deletes the main windows a test leaves behind. A closed one kept its timers, which then ran in a later test on a
    closed library, and every window still there makes the next one slower to style."""
    yield
    main_window = sys.modules.get("rulz.ui.main_window")
    if main_window is None:
        return
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication

    if QApplication.instance() is None:
        return
    for w in QApplication.topLevelWidgets():
        if isinstance(w, main_window.MainWindow):
            w.deleteLater()
            QApplication.sendPostedEvents(w, QEvent.DeferredDelete)


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _not_background():
    """Claude's shell sets RULZ_BACKGROUND=1; the app's window tests expect the normal show/raise. (No
    monkeypatch here: its undo would have to run in an order the window clean-up above depends on.)"""
    saved = os.environ.pop("RULZ_BACKGROUND", None)
    yield
    if saved is not None:
        os.environ["RULZ_BACKGROUND"] = saved
