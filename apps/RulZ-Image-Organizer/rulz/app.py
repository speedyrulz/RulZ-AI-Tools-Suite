"""Application entry point."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")


# What SQLite says when the library's drive is full, read-only or failing, or its file is damaged.
CANT_WRITE = ("disk is full", "readonly database", "disk I/O error", "malformed", "not a database",
              "unable to open database")


def _install_busy_handler() -> None:
    """A UI edit that can't get the library's write lock in time, or that refers to something a scan or
    regroup just changed, shows a message instead of a traceback (nobody sees those in the windowed app)."""
    import sqlite3

    from . import config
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
        if issubclass(exc_type, sqlite3.DatabaseError) and any(w in str(exc) for w in CANT_WRITE):
            return ("Couldn't save the change", f"RulZ couldn't write to your library: {exc}.\n\nCheck that the drive "
                    f"with this folder has free space and isn't read-only, then try again:\n"
                    f"{config.data_dir_unchecked()}")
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


ALREADY_OPEN = "RulZ Image Organizer is already open."


def single_instance_lock():
    """One RulZ per library: a lock file in the library's data folder, held until the app exits. Returns
    (the held QLockFile, None), or (None, what to tell the user): ALREADY_OPEN when another RulZ has this
    library open, or why the lock couldn't be made (RulZ doesn't start then: two copies on one library would
    break undo). A lock left by a RulZ that crashed (its process is gone) is taken over."""
    from PySide6.QtCore import QLockFile

    from . import config

    folder = config.data_dir_unchecked()
    lock_file = folder / "rulz.lock"
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return None, f"RulZ Image Organizer couldn't lock its library folder ({folder}): {e.strerror or e}"
    lock = QLockFile(str(lock_file))
    lock.setStaleLockTime(0)  # stale only when its process is gone, never by age (RulZ runs for days)
    if lock.tryLock(0):
        return lock, None
    err = lock.error()
    if err == QLockFile.LockError.LockFailedError:
        # Qt takes over the lock of a RulZ that is gone only when it can read it and it names this PC. An empty one
        # (a power cut) or one from before the PC was renamed stayed for good. Windows doesn't delete a file that a
        # running RulZ holds, so there a lock that can be deleted is nobody's.
        if os.name == "nt":
            try:
                os.remove(lock_file)
            except OSError:
                return None, ALREADY_OPEN
            if lock.tryLock(0):
                return lock, None
        return None, ALREADY_OPEN
    reason = {QLockFile.LockError.PermissionError: "the folder can't be written to"}.get(
        err, "the lock file couldn't be made")
    return None, f"RulZ Image Organizer couldn't lock its library folder ({folder}): {reason}."


def _upgrade_library(app) -> str:
    """Once, for a library made before 1.10.0: rebuild its id tables so ids are never handed out again (undo
    needs it; see Database.upgrade_ids). Before the window opens, so no other connection writes meanwhile. A copy
    of the library as it was (library-before-1.10.0.db) is saved first, with a plain SQLite connection, before
    this version opens it and adds anything; it is never overwritten by a later try. All of it, the check
    included, runs off the UI thread; a window says so if it takes more than a second. If another program keeps
    the library locked for more than BUSY_WAIT, nothing is done this time and the user is told. If it fails, the
    app works as before with undo off. Returns "current", "done", "busy", "refused: why" or "failed: why"."""
    import threading
    import traceback

    from . import config
    import sqlite3

    from .db import Database, LibraryBusy, backup_before_rebuild, library_needs_id_upgrade

    path = config.db_path()
    result: list[str] = []

    def work():
        try:
            if not library_needs_id_upgrade(path):
                result.append("current")
                return
            backup_before_rebuild(path)
            d = Database()
            try:
                result.append(d.upgrade_ids(backup=False))
            finally:
                d.close()
        except LibraryBusy:
            result.append("busy")
        except sqlite3.OperationalError as e:  # Database() opening (or migrating) a library that stays locked
            if "locked" in str(e) or "busy" in str(e):
                result.append("busy")
            else:
                traceback.print_exc()
                result.append(f"failed: {e}")
        except Exception as e:  # noqa: BLE001 - the window reports a library it can't open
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
    r = result[0] if result else "failed: no result"
    if r == "busy":
        _tell(config.APP_NAME, "RulZ couldn't update your library for undo, because another program is using "
                               "it. RulZ works as usual, with undo off for now.\n\nClose other programs that use "
                               "the library, then restart RulZ to turn undo on.")
    elif r.startswith(("failed", "refused")):
        print(f"Library update for undo {r}", file=sys.stderr)
    return r


def _open_window():
    """The main window, or None after telling the user why the library can't be opened: another program keeps it
    locked, or it is damaged or can't be read or written. (The first start of a new version adds its tables, so it
    can't open a library it can't write to.)"""
    import sqlite3
    import traceback

    from . import config
    from .ui.main_window import MainWindow

    try:
        return MainWindow()
    except sqlite3.DatabaseError as e:
        if "locked" not in str(e) and "busy" not in str(e):
            traceback.print_exc()
            _tell(config.APP_NAME, f"RulZ couldn't open your library: {e}.\n\nThe library file may be damaged, or its "
                                   f"drive may be full or read-only:\n{config.db_path()}\n\nYour photos are not "
                                   "affected. If you have a copy of library.db, put it back. To start with a new, "
                                   "empty library, move library.db (and library.db-wal and library.db-shm, if they are "
                                   "there) to another folder, then start RulZ again.")
            return None
    _tell(config.APP_NAME, "RulZ couldn't open your library, because another program is using it.\n\nClose other "
                           "programs that use the library, then start RulZ again.")
    return None


def _tell(title: str, text: str) -> None:
    from PySide6.QtWidgets import QMessageBox

    QMessageBox.information(None, title, text)


SELF_TEST = "--self-test-recycle"  # a check of the built app, see recycle.self_test
SELF_TEST_VIDEO = "--self-test-video"  # another, see ui.player.self_test


def main() -> int:
    if SELF_TEST in sys.argv[1:]:  # before any window or library opens
        from . import recycle

        after = sys.argv[sys.argv.index(SELF_TEST) + 1:]
        return recycle.self_test(after[0]) if len(after) == 1 else 2
    if SELF_TEST_VIDEO in sys.argv[1:]:
        from .ui import player

        after = sys.argv[sys.argv.index(SELF_TEST_VIDEO) + 1:]
        return player.self_test(after[0]) if len(after) == 1 else 2

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from . import config
    from .ui import theme
    from .ui.thumbs import ThumbLoader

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
    lock, problem = single_instance_lock()  # held until main() returns; a crashed RulZ's lock is taken over
    if lock is None:
        _tell(config.APP_NAME, problem)
        return 0 if problem == ALREADY_OPEN else 1
    if theme.env_override() is None and theme.saved_choice() is None and not config.background_mode():
        from .ui.dialogs import choose_theme_first_run

        choose_theme_first_run()
    _install_busy_handler()
    try:
        _upgrade_library(app)
    except Exception:  # noqa: BLE001 - the app still starts; undo stays off
        import traceback

        traceback.print_exc()
    try:
        win = _open_window()
        if win is None:
            return 1
        win.showMinimized() if config.background_mode() else win.show()
        return app.exec()
    finally:
        ThumbLoader.shutdown()
        lock.unlock()


if __name__ == "__main__":
    sys.exit(main())
