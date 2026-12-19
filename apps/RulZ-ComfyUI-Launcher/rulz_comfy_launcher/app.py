"""Application start-up."""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

from PySide6.QtCore import QLockFile, QTimer
from PySide6.QtNetwork import QLocalSocket
from PySide6.QtWidgets import QApplication, QMessageBox, QSystemTrayIcon

from . import APP_NAME, __version__, background_mode, control, pipename
from .ipc import ControlServer
from .model import ConfigStore
from .winjob import JobObject

# The pipe name rule lives in pipename.py, shared with rcl; the old name stays for callers and tests.
_server_name = pipename.server_name

TRAY_RETRY_MS = 2000       # --minimized: how often to look for the notification area again
TRAY_RETRY_LIMIT = 30      # ... and how often (60 s), then the window starts minimized instead


def _log_error(folder: Path | None, text: str) -> None:
    """A line in error.log next to the config file, for what a quiet start (--minimized, --autostart) does
    not show in a box."""
    if folder is None:
        return
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "error.log", "a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
    except OSError:
        pass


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


def _take_lock(lock, server_name: str, quiet: bool = False, log_folder: Path | None = None) -> bool:
    """Try the one-launcher lock. False means another launcher is running and this one should exit.
    A lock that fails for another reason (no permission, a read-only folder) is reported with its
    real reason and the launcher goes on without the lock.

    ``quiet`` (a start with --minimized or --autostart, nobody asked to see a window): no box, the
    reason goes to error.log instead, and the launcher that is already running is not asked to show
    its window either."""
    if lock.tryLock(200):
        return True
    error = lock.error()
    if error == QLockFile.LockError.LockFailedError:
        if quiet:
            _log_error(log_folder, f"{APP_NAME} is already running for this configuration file; "
                                   "this start (in the tray) ended.")
        elif not _already_running(server_name):
            QMessageBox.information(None, APP_NAME, f"{APP_NAME} is already running.")
        return False
    reason = ("No permission to create the lock file next to the configuration."
              if error == QLockFile.LockError.PermissionError
              else "The lock file could not be created for an unknown reason.")
    if quiet:
        _log_error(log_folder, f"{reason} The launcher started anyway, without its protection against "
                               "being opened twice for the same configuration file.")
        return True
    QMessageBox.warning(None, APP_NAME,
                        f"{reason}\n\nThe launcher starts anyway, without its protection against being "
                        "opened twice for the same configuration file.")
    return True


def _start_minimized(window, tray_available=QSystemTrayIcon.isSystemTrayAvailable,
                     interval_ms: int = TRAY_RETRY_MS, tries: int = TRAY_RETRY_LIMIT) -> None:
    """Start hidden in the tray. At sign-in the notification area may not be there yet: look again every
    2 s for a minute, then show the window minimized, so it is never invisible without a tray icon."""
    if tray_available() and window.start_hidden():
        return
    left = [tries]
    timer = QTimer(window)
    timer.setInterval(interval_ms)

    def again():
        left[0] -= 1
        if window.isVisible():
            timer.stop()   # shown meanwhile (a second launcher asked for it): never hide it again
        elif tray_available() and window.start_hidden():
            timer.stop()
        elif left[0] <= 0:
            timer.stop()
            window.showMinimized()

    # A child of the window, stopped (not deleted) when done: it goes with the window.
    timer.timeout.connect(again)
    timer.start()
    window._tray_retry_timer = timer   # for tests, and so it is not collected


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
    parser.add_argument("--minimized", action="store_true", help="start hidden in the tray")
    parser.add_argument("--autostart", action="store_true", help="started at sign-in (used by the Startup shortcut)")
    parser.add_argument("--version", action="version", version=__version__)
    args, qt_args = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    quiet = bool(args.minimized or args.autostart)

    config_path = pipename.config_path_from_arg(args.config)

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
    if not _take_lock(lock, server_name, quiet=quiet, log_folder=config_path.parent):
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
    window.autostart_requested = bool(args.autostart)
    window.quiet_start = quiet   # no box about the config file at start; a tray message instead

    # The local socket: "show your window" from a second launcher, and commands from rcl.
    server = ControlServer(server_name, lambda request: control.handle(window, request, control.SOURCE_RCL), app)
    # A second launcher asks this one to show itself; in background mode (tests by an agent) it does not.
    server.show_requested.connect(lambda: None if background_mode() else window.show_and_raise())
    if not server.listen():
        _log_error(config_path.parent, f"The local socket could not be opened ({server.error_string()}); "
                                       "rcl cannot reach this launcher.")

    if args.minimized:
        _start_minimized(window)
    elif background_mode():
        window.showMinimized()   # on the taskbar, nothing in front of the user's work
    else:
        window.show()
        QTimer.singleShot(0, window.raise_)
    if args.autostart:
        window.begin_autostart()   # waits for WSL off the GUI thread, then starts the checked ones if set
    code = app.exec()
    lock.unlock()
    return code
