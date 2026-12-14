"""Application entry point."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")


def _install_busy_handler() -> None:
    """A UI edit that can't get the library's write lock in time, or that refers to something a scan or
    regroup just changed, shows a message instead of a traceback (nobody sees those in the windowed app)."""
    import sqlite3

    from .db import Gone
    from .undo import CropKeepFailed

    default = sys.excepthook
    showing = False

    def message(exc_type, exc) -> tuple[str, str] | None:
        if issubclass(exc_type, sqlite3.OperationalError) and "locked" in str(exc):
            return ("Library is busy", "RulZ is saving scan results right now, so this change wasn't saved. "
                    "Please try again in a moment.")
        if issubclass(exc_type, CropKeepFailed):
            return ("Couldn't remove the face", "The face's picture couldn't be kept for an undo (another program "
                    "may have it open), so nothing was changed. Please try again in a moment.")
        if issubclass(exc_type, Gone) or (issubclass(exc_type, sqlite3.IntegrityError)
                                          and "FOREIGN KEY" in str(exc)):
            return ("Library changed", "That person, face or album was just changed by a scan, a regroup or "
                    "another window, so this change wasn't saved. The page has been updated; please try again.")
        return None

    def hook(exc_type, exc, tb):
        nonlocal showing
        text = message(exc_type, exc)
        if text is not None and not showing:
            from PySide6.QtWidgets import QApplication

            from .ui import dialogs

            showing = True
            try:
                win = QApplication.activeWindow()
                dialogs.info(win, *text)
                main = next((w for w in QApplication.topLevelWidgets()
                             if hasattr(w, "reload_after_conflict") and w.isVisible()), None)
                if main is not None and text[0] == "Library changed":
                    main.reload_after_conflict()
            finally:
                showing = False
            return
        default(exc_type, exc, tb)

    sys.excepthook = hook


def single_instance_lock():
    """One RulZ per library: a lock file in the library's data folder, held until the app exits. Returns the held
    QLockFile, or None if another RulZ has this library open. A lock left by a RulZ that crashed (its process is
    gone) is taken over."""
    from PySide6.QtCore import QLockFile

    from . import config

    folder = config.data_dir()
    folder.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(folder / "rulz.lock"))
    lock.setStaleLockTime(0)  # stale only when its process is gone, never by age (RulZ runs for days)
    if not lock.tryLock(0):
        if lock.error() == QLockFile.LockError.LockFailedError:
            return None
        return lock  # the lock file can't be written (a read-only folder): don't keep RulZ from starting
    return lock


def _upgrade_library(app) -> None:
    """Once, for a library made before 1.10.0: rebuild its id tables so ids are never handed out again (undo
    needs it; see Database.upgrade_ids). Before the window opens, so no other connection writes meanwhile. A copy
    of the library as it was (library-before-1.10.0.db) is saved first, with a plain SQLite connection, before
    this version opens it and adds anything. All of it runs off the UI thread; a window says so if it takes more
    than a second. If it fails, the app works as before with undo off."""
    import threading
    import traceback

    from . import config
    from .db import Database, backup_library, backup_path, library_needs_id_upgrade

    path = config.db_path()
    try:
        if not library_needs_id_upgrade(path):
            return
    except Exception:  # noqa: BLE001 - the window reports a library it can't open
        return
    result: list[str] = []

    def work():
        try:
            backup_library(path, backup_path(path))
            d = Database()
            try:
                result.append(d.upgrade_ids(backup=False))
            finally:
                d.close()
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            result.append(f"failed: {e}")

    t = threading.Thread(target=work, name="upgrade-ids", daemon=True)
    t.start()
    t.join(1.0)
    if t.is_alive():
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QLabel

        note = QLabel("Updating your library for this version of RulZ…\nThis happens once and takes a moment.")
        note.setWindowTitle(config.APP_NAME)
        note.setAlignment(Qt.AlignCenter)
        note.setContentsMargins(32, 24, 32, 24)
        note.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        note.show()
        while t.is_alive():
            app.processEvents()
            t.join(0.05)
        note.close()
    if result and result[0].startswith("failed"):
        print(f"Library update for undo {result[0]}", file=sys.stderr)


def main() -> int:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from . import config
    from .ui import theme
    from .ui.main_window import MainWindow

    if sys.platform == "win32":
        try:  # own taskbar identity (icon/grouping) instead of python.exe's
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("RulZ.ImageOrganizer")
        except Exception:
            pass
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName(config.APP_NAME)
    app.setOrganizationName("RulZ")
    icon_file = config.resource_path("assets", "icon.ico")
    if icon_file.exists():
        app.setWindowIcon(QIcon(str(icon_file)))
    # Dark by default; RULZ_THEME=light|dark forces one. The first launch asks (and saves the answer).
    theme.apply(app)
    lock = single_instance_lock()  # held until main() returns; the OS drops it if RulZ crashes
    if lock is None:
        from PySide6.QtWidgets import QMessageBox

        QMessageBox.information(None, config.APP_NAME, "RulZ Image Organizer is already open.")
        return 0
    if theme.env_override() is None and theme.saved_choice() is None:
        from .ui.dialogs import choose_theme_first_run

        choose_theme_first_run()
    _install_busy_handler()
    try:
        _upgrade_library(app)
    except Exception:  # noqa: BLE001 - the app still starts; undo stays off
        import traceback

        traceback.print_exc()
    win = MainWindow()
    win.show()
    try:
        return app.exec()
    finally:
        lock.unlock()


if __name__ == "__main__":
    sys.exit(main())
