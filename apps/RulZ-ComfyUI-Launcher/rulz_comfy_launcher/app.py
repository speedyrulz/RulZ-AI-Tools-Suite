"""Application start-up."""
from __future__ import annotations

import argparse
import hashlib
import sys
import traceback
from pathlib import Path

from PySide6.QtCore import QLockFile, QTimer
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication, QMessageBox

from . import APP_NAME, __version__
from .model import ConfigStore, default_config_dir
from .winjob import JobObject


def _server_name(config_path: Path) -> str:
    digest = hashlib.sha1(str(config_path).lower().encode("utf-8")).hexdigest()[:12]
    return f"rulz-comfyui-launcher-{digest}"


def _already_running(name: str) -> bool:
    """Ask a launcher that is already open (for the same config file) to show itself."""
    socket = QLocalSocket()
    socket.connectToServer(name)
    if not socket.waitForConnected(1500):
        return False
    socket.write(b"show")
    socket.waitForBytesWritten(300)
    socket.disconnectFromServer()
    return True


def _take_lock(lock, server_name: str) -> bool:
    """Try the one-launcher lock. False means another launcher is running and this one should exit.
    A lock that fails for another reason (no permission, a read-only folder) is reported with its
    real reason and the launcher goes on without the lock."""
    if lock.tryLock(200):
        return True
    error = lock.error()
    if error == QLockFile.LockError.LockFailedError:
        if not _already_running(server_name):
            QMessageBox.information(None, APP_NAME, f"{APP_NAME} is already running.")
        return False
    reason = ("No permission to create the lock file next to the configuration."
              if error == QLockFile.LockError.PermissionError
              else "The lock file could not be created for an unknown reason.")
    QMessageBox.warning(None, APP_NAME,
                        f"{reason}\n\nThe launcher starts anyway, without its protection against being "
                        "opened twice for the same configuration file.")
    return True


def _install_crash_log(folder: Path) -> None:
    seen: dict[str, int] = {}
    shown: set[str] = set()   # texts the user has seen in a dialog
    dialog_open = [False]

    def log(text: str) -> None:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / "error.log", "a", encoding="utf-8") as handle:
                handle.write(text + "\n")
        except OSError:
            pass

    def hook(kind, value, trace):
        text = "".join(traceback.format_exception(kind, value, trace))
        count = seen.get(text, 0) + 1
        seen[text] = count
        # A slot on a repeating timer can fail every few milliseconds: the first time is logged and
        # shown, the same error again is only counted (in the log at 10, 100, 1000 ...).
        if count == 1:
            log(text)
        elif count in (10, 100, 1000, 10000, 100000):
            log(f"[the error above has happened {count} times]")
        # One dialog at a time: its own event loop runs the timers that would pile up more.
        # An error that came while another dialog was open is shown the next time it happens.
        if QApplication.instance() is not None and not dialog_open[0] and text not in shown:
            shown.add(text)
            dialog_open[0] = True
            try:
                QMessageBox.critical(None, APP_NAME, "Something went wrong:\n\n" + text[-1500:])
            finally:
                dialog_open[0] = False

    sys.excepthook = hook


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=APP_NAME, description="Start ComfyUI instances that run in WSL.")
    parser.add_argument("--config", help="path of the config file (default: %%APPDATA%%\\RulZ ComfyUI Launcher\\config.json)")
    parser.add_argument("--version", action="version", version=__version__)
    args, qt_args = parser.parse_known_args(sys.argv[1:] if argv is None else argv)

    config_path = Path(args.config).resolve() if args.config else default_config_dir() / "config.json"

    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("RulZ.ComfyUILauncher")
        except (OSError, AttributeError):
            pass

    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(__version__)
    app.setQuitOnLastWindowClosed(False)

    # One launcher per config file. The lock file decides who is first (a lock
    # left behind by a crash is detected and taken over); the local socket is
    # only used to ask the first launcher to show its window.
    server_name = _server_name(config_path)
    try:
        config_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    lock = QLockFile(str(config_path.with_name(config_path.name + ".lock")))
    lock.setStaleLockTime(0)
    if not _take_lock(lock, server_name):
        return 0

    _install_crash_log(config_path.parent)

    from .ui import theme
    from .ui.main_window import MainWindow

    store = ConfigStore(config_path)
    store.load()
    theme.apply_theme(app, store.settings.theme)
    app.setWindowIcon(theme.app_icon())
    job = JobObject()
    window = MainWindow(store, job)

    server = QLocalServer(app)
    QLocalServer.removeServer(server_name)
    server.listen(server_name)

    def on_connection():
        connection = server.nextPendingConnection()
        if connection is not None:
            connection.disconnectFromServer()
            connection.deleteLater()
        window.show_and_raise()

    server.newConnection.connect(on_connection)
    window.show()
    QTimer.singleShot(0, window.raise_)
    code = app.exec()
    lock.unlock()
    return code
