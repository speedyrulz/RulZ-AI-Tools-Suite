"""Qt for the UI tests: offscreen, one QApplication for the whole session.

The environment is set before Qt is imported anywhere. The offscreen platform finds no fonts by
itself on Windows, so it is pointed at the system fonts (without them every label is boxes).
tests/conftest.py still blocks the real GPU helpers and default_data_dir() in every test.
"""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"
if os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(["posematch-ui-tests"])
    yield app


@pytest.fixture(autouse=True)
def _no_real_engine(monkeypatch):
    """The default runner factory (a real EngineWorker process) raises in every UI test, so no
    test starts a real engine by accident. A test passes its own factory to EngineHost."""
    from posematch.ui import engine_host

    def blocked(*args, **kwargs):
        raise AssertionError("the default runner factory was called without a test factory")

    monkeypatch.setattr(engine_host, "default_runner_factory", blocked)


@pytest.fixture(autouse=True)
def _dark_theme(qapp):
    """Every test starts and ends on the dark theme and the old look at 90%, the app's defaults."""
    from posematch.ui import theme

    theme.set_look(False, theme.PAGE_DEFAULT)
    theme.apply(qapp, theme.DARK)
    yield
    theme.set_look(False, theme.PAGE_DEFAULT)
    theme.apply(qapp, theme.DARK)


@pytest.fixture(autouse=True)
def _empty_clipboard(qapp):
    """The clipboard is emptied after every test. Mime data a test leaves on it (QClipboard.setMimeData)
    makes Python crash with an access violation when it exits (PySide6 6.12, offscreen), after every
    test has passed; clearing it first avoids that."""
    yield
    qapp.clipboard().clear()
