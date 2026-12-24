"""Application entry point."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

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


def single_instance_lock(wait_ms: int = 0):
    """One RulZ per library: a lock file in the library's data folder, held until the app exits. Returns
    (the held QLockFile, None), or (None, what to tell the user): ALREADY_OPEN when another RulZ has this
    library open, or why the lock couldn't be made (RulZ doesn't start then: two copies on one library would
    break undo). A lock left by a RulZ that crashed (its process is gone) is taken over. ``wait_ms``: how long to
    wait for another RulZ that is closing."""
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
    if lock.tryLock(wait_ms):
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


def _run_with_note(app, work, name: str, text: str) -> None:
    """Run ``work`` on a thread, before the window is there; a small window with ``text`` shows after a second."""
    import threading

    t = threading.Thread(target=work, name=name, daemon=True)
    t.start()
    t.join(1.0)
    if t.is_alive():
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QLabel

        from . import config

        note = QLabel(text)
        note.setWindowTitle(config.APP_NAME)
        note.setAlignment(Qt.AlignCenter)
        note.setContentsMargins(32, 24, 32, 24)
        note.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        note.show()
        while t.is_alive():
            app.processEvents()
            t.join(0.05)
        note.close()


def _finish_restore(app):
    """Put a library that was restored from a backup in its place (see backup.finish_restore), before anything opens the
    library. Returns ``(go on, outcome or None)``. When it couldn't be restored the user is told, and RulZ goes on with
    the library from before; it doesn't start only while the library is neither the old nor the new one."""
    from . import backup, config

    result: list = []

    def work():
        try:
            result.append(backup.finish_restore())
        except Exception as e:  # noqa: BLE001 - it says it never raises; if it does, nothing may open the library
            import traceback

            traceback.print_exc()
            result.append(backup.RestoreOutcome("failed", f"RulZ couldn't finish restoring your library ({e}). "
                                                          "Nothing is lost. Please start RulZ again.", usable=False))

    _run_with_note(app, work, "finish-restore",
                   "Restoring your library from the backup…\nPlease don't turn off your PC.")
    outcome = result[0]
    if outcome is not None and outcome.status != "done":
        _tell(config.APP_NAME, outcome.message)
    return outcome is None or outcome.usable, outcome


def _upgrade_library(app) -> str:
    """Once, for a library made before 1.10.0: rebuild its id tables so ids are never handed out again (undo
    needs it; see Database.upgrade_ids). Before the window opens, so no other connection writes meanwhile. A copy
    of the library as it was (library-before-1.10.0.db) is saved first, with a plain SQLite connection, before
    this version opens it and adds anything; it is never overwritten by a later try. All of it, the check
    included, runs off the UI thread; a window says so if it takes more than a second. If another program keeps
    the library locked for more than BUSY_WAIT, nothing is done this time and the user is told. If it fails, the
    app works as before with undo off. Returns "current", "done", "busy", "refused: why" or "failed: why"."""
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

    _run_with_note(app, work, "upgrade-ids",
                   "Updating your library for this version of RulZ…\nThis happens once and takes a moment.")
    r = result[0] if result else "failed: no result"
    if r == "busy":
        _tell(config.APP_NAME, "RulZ couldn't update your library for undo, because another program is using "
                               "it. RulZ works as usual, with undo off for now.\n\nClose other programs that use "
                               "the library, then restart RulZ to turn undo on.")
    elif r.startswith(("failed", "refused")):
        print(f"Library update for undo {r}", file=sys.stderr)
    return r


@dataclass
class _Starting:
    """What main() is starting."""
    app: object              # the QApplication
    restored: object = None  # None, or what became of a restore (backup.RestoreOutcome), for the window


# Set by main() while it holds the library's lock. Only then may a library be exchanged for a restored one: without the
# lock another RulZ could have it open.
_starting: _Starting | None = None


def _open_window():
    """The main window, or None after telling the user why the library can't be opened: another program keeps it
    locked, or it is damaged or can't be read or written. (The first start of a new version adds its tables, so it
    can't open a library it can't write to.) A damaged one can be replaced from a backup here; not in the background
    mode, where RulZ only says what is wrong."""
    import sqlite3
    import traceback

    from . import backup, config
    from .ui.main_window import MainWindow

    while True:
        try:
            return MainWindow()
        except sqlite3.DatabaseError as e:
            if "locked" in str(e) or "busy" in str(e):
                _tell(config.APP_NAME, "RulZ couldn't open your library, because another program is using it.\n\nClose "
                                       "other programs that use the library, then start RulZ again.")
                return None
            traceback.print_exc()
            why = str(e)
            if _starting is None or config.background_mode() or not backup.is_damage(e):
                _tell(config.APP_NAME, f"RulZ couldn't open your library: {why}.\n\nThe library file may be damaged, "
                                       f"or its drive may be full or read-only:\n{config.db_path()}\n\nYour photos are "
                                       f"not affected. If you have a copy of library.db, put it back. {_START_NEW}")
                return None
            _let_go(MainWindow)
        if not _restore_damaged(_starting, why):
            return None


_START_NEW = ("To start with a new, empty library, move library.db (and library.db-wal and library.db-shm, if they are "
              "there) to another folder, then start RulZ again.")


def _let_go(window_class) -> None:
    """Close the library of a window that couldn't be finished: on Windows an open file can't be moved away."""
    import sqlite3

    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication

    for w in QApplication.topLevelWidgets():
        if isinstance(w, window_class):
            db = getattr(w, "db", None)
            if db is not None:
                try:
                    db.close()
                except sqlite3.Error:
                    pass
            w.deleteLater()
            QApplication.sendPostedEvents(w, QEvent.DeferredDelete)


def _restore_damaged(starting: _Starting, why: str) -> bool:
    """The library is damaged: offer to restore a backup, as often as the user wants to try. True once one is in its
    place; the damaged library is kept (see backup.finish_restore). False: RulZ closes. Everything that goes wrong is
    told in a plain message."""
    import traceback

    from PySide6.QtWidgets import QFileDialog

    from . import backup, config

    title, folder = "Restore from backup", ""
    try:
        from .ui.library_page import backup_folder

        folder = backup_folder()
    except Exception:  # noqa: BLE001 - the settings can't be read: only where the picker starts
        pass
    while _ask_damaged(why):
        path, _ = QFileDialog.getOpenFileName(None, title, folder or os.path.expanduser("~"), "RulZ backups (*.zip)")
        if not path:
            continue
        folder = os.path.dirname(path)
        failed: list[str] = []

        def attempt(work):
            try:
                return work()
            except backup.BackupError as e:
                failed.append(str(e))
            except Exception as e:  # noqa: BLE001 - whatever it is, the user is told
                traceback.print_exc()
                failed.append(f"The backup couldn't be restored ({e}). Your library wasn't changed.")

        info = attempt(lambda: backup.inspect(path))
        if info is not None and _confirm_damaged(info):
            _run_with_note(starting.app, lambda: attempt(lambda: backup.stage_restore(path, damaged=True)),
                           "stage-restore", "Checking the backup…\nPlease don't turn off your PC.")
            if not failed:
                go_on, outcome = _finish_restore(starting.app)  # tells what went wrong itself
                if not go_on:
                    return False
                if outcome is not None and outcome.status == "done":
                    starting.restored = outcome
                    try:  # it may be from an older version
                        _upgrade_library(starting.app)
                    except Exception:  # noqa: BLE001 - as in main(): undo stays off
                        traceback.print_exc()
                    return True
        if failed:
            _tell(config.APP_NAME, failed[0])
    return False


def _ask_damaged(why: str) -> bool:
    from . import config
    from .ui import dialogs

    dlg = dialogs._Base(None, "Your library is damaged", 500)
    dlg.lay.addWidget(dialogs._plain(f"RulZ can't open your library, because its file is damaged ({why}):\n"
                                     f"{config.db_path()}"))
    dlg.lay.addWidget(dialogs._plain("Your photos are not affected. If you have a backup, RulZ can restore it now. The "
                                     "damaged library is kept."))
    dlg.lay.addWidget(dialogs._plain(f"If you have no backup: {_START_NEW[0].lower()}{_START_NEW[1:]}", muted=True))
    dlg.add_buttons("Restore from backup…", cancel_text="Close RulZ")
    dialogs._fit(dlg)
    return dialogs.run(dlg)


def _confirm_damaged(info) -> bool:
    """``info``: the backup.Info of the file the user picked."""
    from .ui import dialogs
    from .ui.common import plural

    text = f"Backup from {info.date_text}: {plural(info.photos, 'photo')}, {plural(info.people, 'person')}."
    if not info.has_faces:
        text += " It has no face pictures: RulZ makes them again from your photos."
    dlg = dialogs._Base(None, "Restore this backup?", 500)
    dlg.lay.addWidget(dialogs._plain(text))
    dlg.lay.addWidget(dialogs._plain("It takes the place of the damaged library. That one is kept in a folder named "
                                     "before-restore-… in the library data folder, and RulZ never deletes that folder. "
                                     "Your photos are not touched."))
    dlg.add_buttons("Restore")
    dialogs._fit(dlg)
    return dialogs.run(dlg)


def _tell(title: str, text: str) -> None:
    from PySide6.QtWidgets import QMessageBox

    QMessageBox.information(None, title, text)


AFTER_RESTART = "--after-restart"  # RulZ started itself again: the one before may still be closing
RESTART_WAIT_MS = 60_000


def _restart_command() -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, AFTER_RESTART]
    from pathlib import Path

    return [sys.executable, str(Path(__file__).resolve().parent.parent / "run.py"), AFTER_RESTART]


def _start_again() -> None:
    """Start RulZ again, on its own: it must outlive this process, and look for nothing in this one's bundle (see
    ui.common.run_explorer). Tests replace this function."""
    import subprocess

    from .ui import common

    flags = 0x00000008 | 0x00000200 if sys.platform == "win32" else 0  # DETACHED_PROCESS, CREATE_NEW_PROCESS_GROUP
    bundle = getattr(sys, "_MEIPASS", None) if getattr(sys, "frozen", False) else None
    if bundle:
        common._set_dll_directory(None)
    try:
        subprocess.Popen(_restart_command(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, close_fds=True, creationflags=flags, env=common.launcher_env())
    finally:
        if bundle:
            common._set_dll_directory(bundle)


SELF_TEST = "--self-test-recycle"  # a check of the built app, see recycle.self_test
SELF_TEST_VIDEO = "--self-test-video"  # another, see ui.player.self_test


def main() -> int:
    global _starting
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
    # Held until main() returns; a crashed RulZ's lock is taken over.
    lock, problem = single_instance_lock(RESTART_WAIT_MS if AFTER_RESTART in sys.argv[1:] else 0)
    if lock is None:
        _tell(config.APP_NAME, problem)
        return 0 if problem == ALREADY_OPEN else 1
    win = None
    try:
        go_on, restored = _finish_restore(app)
        if not go_on:
            return 1
        if theme.env_override() is None and theme.saved_choice() is None and not config.background_mode():
            from .ui.dialogs import choose_theme_first_run

            choose_theme_first_run()
        _install_busy_handler()
        try:
            _upgrade_library(app)
        except Exception:  # noqa: BLE001 - the app still starts; undo stays off
            import traceback

            traceback.print_exc()
        _starting = _Starting(app, restored)
        win = _open_window()
        if win is None:
            return 1
        win.restore_outcome = _starting.restored  # None, or what became of a restore that was waiting
        win.showMinimized() if config.background_mode() else win.show()
        code = app.exec()
    finally:
        _starting = None
        ThumbLoader.shutdown()
        lock.unlock()
    if getattr(win, "restart_requested", False):  # e.g. to finish a restore
        try:
            _start_again()
        except OSError as e:
            _tell(config.APP_NAME, f"RulZ couldn't start itself again ({e.strerror or e}). Please start it yourself.")
    return code


if __name__ == "__main__":
    sys.exit(main())
