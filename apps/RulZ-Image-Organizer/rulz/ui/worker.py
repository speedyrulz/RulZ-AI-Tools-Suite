"""Background thread that runs library scans, regrouping, folder removal and moves, backups, restores and the reading
of names from other photo programs."""
from __future__ import annotations

import traceback

from PySide6.QtCore import QObject, QThread, Signal

from .. import (backup, clustering, config, duplicates, export, import_names, rebuild, relocate, remove, scanner,
                transfer, xmp)
from ..db import Database
from ..faces import FaceEngine
from .common import plural

# Jobs the user can cancel, and that report with a title and a summary. The exports and sidecars only read the library
# and the photos and write files elsewhere (or next to the photos); "duplicates" and
# "recycle" send photos to the Recycle Bin.
FILE_JOBS = {"export_training": "Export training set", "export_family": "Export for family tree",
             "sidecars": "Write XMP sidecars", "duplicates": "Remove duplicates",
             "recycle": "Move to Recycle Bin"}
BIN_JOBS = ("duplicates", "recycle")
EXPORT_JOBS = ("export_training", "export_family")
# "names" reads what other photo programs stored with the photos (import_names.py): it changes nothing
CANCEL_JOBS = (*FILE_JOBS, "backup", "check", "restore", "names")  # the sidebar's Cancel button stops these

# The backup made before a folder is moved in the library: without face pictures, in the data folder, only the last few.
SAFETY_PREFIX = "Before moving a folder"
SAFETY_FOLDER = "backups"
SAFETY_KEEP = 3


class _Thread(QThread):
    progress = Signal(int, int, str)
    changed = Signal()
    rewritten = Signal(list, list)  # photo ids, face ids whose thumbnail / crop file was (re)written
    done = Signal(str)
    transferred = Signal(str, list)  # transfer: summary, [(path, problem)]
    # an export or sidecar job: title, summary, [(path, problem)], the folder files were saved in ("" if none)
    reported = Signal(str, str, list, str)
    checked = Signal(object)  # relocate.Check, what went wrong as text, or None when it was cancelled
    relocated = Signal(bool, str)  # moved, message
    backed_up = Signal(str, str, bool)  # "done" / "failed" / "cancelled", message, was the weekly one
    staged = Signal(str, str)  # a restore: "done" / "failed" / "cancelled", message
    names_found = Signal(object)  # import_names.Found, what went wrong as text, or None when it was cancelled

    def __init__(self, job: str, arg):
        super().__init__()
        self.job = job
        # regroup: match threshold (or None); remove: folder id; transfer: (ids, dest, keep, paths);
        # exports: (person id, dest[, options]); sidecars: None (all), ("photos", ids) or ("person", id);
        # duplicates: a tuple of duplicates.Request; recycle: a tuple of remove.Doomed; check: (folder id, new path);
        # relocate: a relocate.Check; backup: (folder, how many to keep, weekly); restore: the backup file; names: None
        self.arg = arg
        self.stop_requested = False

    def run(self):
        db = None
        try:
            # Neither needs the library open here, and a restore must work when it can't be opened.
            if self.job == "backup":
                self._run_backup()
                return
            if self.job == "restore":
                self._run_restore()
                return
            db = Database()
            if self.job == "check":
                self._run_check(db)
                return
            if self.job == "relocate":
                self._run_relocate(db)
                return
            if self.job == "names":
                self._run_names(db)
                return
            if self.job == "regroup":
                self.progress.emit(0, 0, "Regrouping faces…")
                # Steps made before the regroup can't be undone safely after it, nor while it runs (the window
                # blocks Undo meanwhile); an edit made during it is cleared at the end.
                _clear_undo(db)
                r = clustering.regroup(db, self.arg)
                _clear_undo(db)
                self.changed.emit()
                self.done.emit(f"Grouping updated · {plural(r['new_people'], 'group')} found")
                return
            if self.job == "remove":
                self.progress.emit(0, 0, "Removing the folder from your library…")
                _clear_undo(db)  # nor around a folder removal
                self.rewritten.emit(*db.remove_folder(self.arg))  # their ids may come back for new photos
                _clear_undo(db)
                self.changed.emit()
                self.done.emit("Folder removed")
                return
            if self.job == "transfer":
                ids, dest, keep, paths = self.arg
                try:
                    res = transfer.transfer_photos(db, ids, dest, keep, self.progress.emit,
                                                   lambda: self.stop_requested, paths)
                except Exception as e:
                    traceback.print_exc()
                    self.done.emit(f"Could not finish: {e}")
                    self.transferred.emit(f"Could not finish: {e}", [])
                    return
                if res.deleted_photos or res.deleted_faces:
                    self.rewritten.emit(res.deleted_photos, res.deleted_faces)
                self.changed.emit()
                msg = res.summary()
                self.done.emit(msg)
                self.transferred.emit(msg, res.problems)
                return
            if self.job in BIN_JOBS:
                self._run_bin_job(db)
                return
            if self.job in FILE_JOBS:
                self._run_file_job(db)
                return
            # A factory: the models only load if old faces still need expressions or poses.
            msg = scanner.full_scan(db, FaceEngine, self.progress.emit, self.changed.emit,
                                    lambda: self.stop_requested, self.rewritten.emit)
            if rebuild.needed(db):  # after a restore: the thumbnails and face pictures that aren't in a backup
                self._run_rebuild(db)
            self.done.emit(msg)
        except scanner.Cancelled:
            self.changed.emit()
            self.done.emit("Scan paused")
        except Exception as e:  # keep the app alive whatever happens
            traceback.print_exc()
            if self.job == "transfer":  # e.g. the library couldn't be opened: nothing was copied or moved
                self.done.emit(f"Could not copy the photos: {e}")
                self.transferred.emit(f"Could not copy the photos: {e}", [])
            elif self.job in FILE_JOBS:
                self.done.emit(f"Could not finish: {e}")
                self._report_failure(f"Could not finish: {e}")
            elif self.job == "check":
                self.done.emit(f"Could not finish: {e}")
                self.checked.emit(f"RulZ couldn't look at the folder: {e}")
            elif self.job == "relocate":
                self.done.emit(f"Could not finish: {e}")
                self.relocated.emit(False, f"Could not finish: {e}")
            elif self.job == "backup":
                self.done.emit(f"Could not finish: {e}")
                self.backed_up.emit("failed", f"Could not finish: {e}", self.arg[2])
            elif self.job == "restore":
                self.done.emit(f"Could not finish: {e}")
                self.staged.emit("failed", f"Could not finish: {e}")
            elif self.job == "names":
                self.done.emit(f"Could not finish: {e}")
                self.names_found.emit(f"RulZ couldn't read the names: {e}")
            elif self.job == "remove":
                self.done.emit(f"Couldn't remove the folder: {e}")
                # shown in a window too: the scan that comes after a removal writes over the line in the sidebar
                self.reported.emit("Remove folder", f"The folder couldn't be removed completely: {e}.\n\nPlease try "
                                                    "again. The files on your PC are not affected.", [], "")
                self.changed.emit()  # some of its photos may be gone from the library already
            elif self.job == "regroup":
                self.done.emit(f"Couldn't regroup the faces: {e}")
            else:
                self.done.emit(f"Scan failed: {e}")
        finally:
            if db is not None:
                db.close()

    def _run_rebuild(self, db: Database) -> None:
        def remade(photo_ids: list, face_ids: list) -> None:
            self.rewritten.emit(photo_ids, face_ids)
            self.changed.emit()

        if rebuild.rebuild_files(db, self.progress.emit, lambda: self.stop_requested, remade):
            self.changed.emit()

    def _run_check(self, db: Database) -> None:
        folder_id, new_root = self.arg
        try:
            result = relocate.check(db, folder_id, new_root, self.progress.emit, lambda: self.stop_requested)
        except scanner.Cancelled:
            self.done.emit("Stopped looking for the folder")
            self.checked.emit(None)
            return
        self.done.emit("Folder checked")
        self.checked.emit(result)

    def _run_names(self, db: Database) -> None:
        found = import_names.find_names(db, self.progress.emit, lambda: self.stop_requested)
        # A Cancel that came after the reading last asked counts too: no list opens then.
        stopped = found.stopped or self.stop_requested
        self.done.emit("Stopped reading names" if stopped else "Names read")
        self.names_found.emit(None if stopped else found)

    def _run_relocate(self, db: Database) -> None:
        """A safety backup first, then the move. Neither is stopped by closing RulZ."""
        check: relocate.Check = self.arg
        stop = lambda: self.stop_requested  # noqa: E731
        try:
            folder = config.data_dir() / SAFETY_FOLDER
            folder.mkdir(parents=True, exist_ok=True)
            made = backup.create(folder, lambda done, total, _msg: self.progress.emit(done, total,
                                                                                      "Saving a safety backup first…"),
                                 stop, faces=False, prefix=SAFETY_PREFIX)
        except (backup.BackupError, OSError) as e:
            msg = f"RulZ couldn't save a safety backup first, so nothing was changed. {e}"
            self.done.emit(msg)
            self.relocated.emit(False, msg)
            return
        backup.prune(folder, SAFETY_KEEP, prefix=SAFETY_PREFIX, new=made.path)
        try:
            found = relocate.relocate(db, check, self.rewritten.emit, self.progress.emit, stop)
        except (relocate.RelocateError, scanner.Cancelled) as e:
            msg = str(e) or "Nothing was changed."
            self.done.emit(msg)
            self.relocated.emit(False, msg)
            return
        self.changed.emit()
        msg = f"Your library now uses {check.new}: {found:,} of {check.total:,} found there."
        self.done.emit(msg)
        self.relocated.emit(True, msg)

    def _run_backup(self) -> None:
        dest, keep, weekly = self.arg
        self.progress.emit(0, 0, "Backing up your library…")
        try:
            res = backup.create(dest, self.progress.emit, lambda: self.stop_requested)
        except backup.Cancelled as e:
            status, msg = "cancelled", str(e)
        except backup.BackupError as e:
            status, msg = "failed", str(e)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            status, msg = "failed", f"Could not finish: {e}"
        else:
            backup.prune(dest, keep, new=res.path)
            status, msg = "done", f"{res.summary()}\n\nSaved in {dest}"
        self.done.emit(msg.split("\n")[0])
        self.backed_up.emit(status, msg, weekly)

    def _run_restore(self) -> None:
        """Check and unpack the backup; the next start puts it in place."""
        self.progress.emit(0, 0, "Checking the backup…")
        try:
            backup.stage_restore(self.arg, self.progress.emit, lambda: self.stop_requested)
        except backup.Cancelled as e:
            status, msg = "cancelled", str(e)
        except backup.BackupError as e:
            status, msg = "failed", str(e)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            status, msg = "failed", f"Could not finish: {e}"
        else:
            status, msg = "done", ""
        self.done.emit(msg or "Restarting to finish the restore…")
        self.staged.emit(status, msg)

    def _report_failure(self, msg: str) -> None:
        self.reported.emit(FILE_JOBS[self.job], msg, [], "")

    def _run_bin_job(self, db: Database) -> None:
        """Send duplicates, or the photos the user picked, to the Recycle Bin. A cancelled job finishes the photo it is on. As with a regroup, the
        undo history is cleared before and after: its steps may be about photos and faces that are gone now."""
        _clear_undo(db)
        try:
            job = duplicates.remove_duplicates if self.job == "duplicates" else remove.remove_photos
            res = job(db, list(self.arg), self.progress.emit, lambda: self.stop_requested)
        finally:
            _clear_undo(db)
            self.changed.emit()
        if res.deleted_photos or res.deleted_faces:
            self.rewritten.emit(res.deleted_photos, res.deleted_faces)
        msg = res.summary()
        self.done.emit(msg)
        text = msg + (f"\n{duplicates.size_text(res.freed)} can be freed by emptying the Recycle Bin."
                      if res.removed else "")
        self.reported.emit(FILE_JOBS[self.job], text, res.problems, "")

    def _run_file_job(self, db: Database) -> None:
        """An export or a sidecar job: runs with progress, stops at the next photo when cancelled, and ends with a
        summary and the list of what was left out."""
        stop = lambda: self.stop_requested  # noqa: E731
        try:
            if self.job == "export_training":
                person_id, dest, opts = self.arg
                res = export.export_training_set(db, person_id, dest, opts, self.progress.emit, stop)
            elif self.job == "export_family":
                person_id, dest = self.arg
                res = export.export_family_tree(db, person_id, dest, self.progress.emit, stop)
            else:
                res = xmp.write_sidecars(db, self.arg, self.progress.emit, stop)
        except Exception as e:
            traceback.print_exc()
            self.done.emit(f"Could not finish: {e}")
            self._report_failure(f"Could not finish: {e}")
            return
        msg = res.summary()
        saved = ""
        if self.job in EXPORT_JOBS and (res.written or res.texts or res.extras):
            saved = res.dest  # "Saved in" only when something was written there
        self.done.emit(msg)
        self.reported.emit(FILE_JOBS[self.job], msg, res.problems, saved)


def _clear_undo(db: Database) -> None:
    try:
        db.clear_undo_history()
    except Exception:  # noqa: BLE001 - a busy library: an undo of an older step is still checked row by row
        traceback.print_exc()


class ScanController(QObject):
    progress = Signal(int, int, str)
    changed = Signal()
    rewritten = Signal(list, list)
    started = Signal()
    finished = Signal(str)
    transferred = Signal(str, list)  # a copy / move ended: summary, [(path, problem)]
    # an export or sidecar job ended: title, summary, [(path, problem)], the folder files were saved in ("" if none)
    reported = Signal(str, str, list, str)
    checked = Signal(object)  # as in _Thread
    relocated = Signal(bool, str)
    backed_up = Signal(str, str, bool)
    staged = Signal(str, str)
    names_found = Signal(object)  # as in _Thread

    def __init__(self, parent=None):
        super().__init__(parent)
        self.thread: _Thread | None = None
        self.queued: list[tuple[str, object]] = []
        self.last_message = ""
        self.locked = False  # a restore waits for the next start: nothing else may run any more
        self._scanned = False  # a scan got to its end since take_scanned() was last asked

    @property
    def running(self) -> bool:
        return self.thread is not None

    @property
    def removing(self) -> set[int]:
        """Folder ids whose removal is queued or running."""
        ids = {arg for job, arg in self.queued if job == "remove"}
        if self.thread is not None and self.thread.job == "remove":
            ids.add(self.thread.arg)
        return ids

    def scan(self):
        self._enqueue("scan", None)

    def regroup(self, threshold: float | None = None):
        self._enqueue("regroup", threshold)

    def remove_folder(self, folder_id: int):
        """Remove a library folder on the background thread: a running scan stops first (it may be writing
        that folder's photos), then scanning carries on with the other folders. A queued regroup stays."""
        self.queued = [q for q in self.queued if q[0] != "scan"]
        if self.thread is not None and self.thread.job == "scan":
            self.thread.stop_requested = True
        self._enqueue("remove", folder_id)
        self._enqueue("scan", None)

    def transfer(self, photo_ids: list[int], dest: str, keep: bool, paths: dict[int, str] | None = None):
        """Copy (``keep``) or move photos to ``dest`` on the background thread. Like a folder removal: a running
        scan stops first, and scanning carries on afterwards when it was interrupted or the new files can be in
        the library (the destination is in a library folder, or photos were moved). ``paths`` (id -> path the
        user saw) lets the job skip an id that names another file by then."""
        scan_after = not keep or any(q[0] == "scan" for q in self.queued) or (
            self.thread is not None and self.thread.job == "scan")
        if not scan_after:
            try:
                db = Database(timeout=2)
                try:
                    scan_after = transfer.inside_library(db, dest)
                finally:
                    db.close()
            except Exception:
                scan_after = True  # can't tell right now: a scan afterwards does no harm
        self.queued = [q for q in self.queued if q[0] != "scan"]
        if self.thread is not None and self.thread.job == "scan":
            self.thread.stop_requested = True
        self._enqueue("transfer", (list(photo_ids), dest, keep, dict(paths or {})))
        if scan_after:
            self._enqueue("scan", None)

    @property
    def cancelable(self) -> bool:
        """A job of CANCEL_JOBS is running (an export, a backup, ...): the sidebar's Cancel button stops it."""
        return self.thread is not None and self.thread.job in CANCEL_JOBS

    def _jobs(self) -> list[tuple[str, object]]:
        """What runs and what waits."""
        running = [] if self.thread is None else [(self.thread.job, getattr(self.thread, "arg", None))]
        return running + list(self.queued)

    @property
    def busy_besides_scan(self) -> bool:
        return any(job != "scan" for job, _ in self._jobs())

    @property
    def backing_up(self) -> bool:
        return any(job == "backup" for job, _ in self._jobs())

    @property
    def restoring(self) -> bool:
        """A restore runs, waits, or has unpacked a backup that the next start puts in place."""
        return self.locked or any(job == "restore" for job, _ in self._jobs())

    @property
    def finding(self) -> set[int]:
        """Folder ids that are being looked for at a new place, or moved there."""
        return ({arg[0] for job, arg in self._jobs() if job == "check"}
                | {arg.folder_id for job, arg in self._jobs() if job == "relocate"})

    @property
    def scanning(self) -> bool:
        """A scan is running or waiting."""
        return any(job == "scan" for job, _ in self._jobs())

    @property
    def names_running(self) -> bool:
        return self.thread is not None and self.thread.job == "names"

    @property
    def names_waiting(self) -> bool:
        return any(job == "names" for job, _ in self.queued)

    def read_names(self):
        """Read the names other photo programs stored with the photos (the answer arrives as ``names_found``). Unlike
        the other jobs it doesn't stop a scan, which finds the faces it needs: it waits for everything else."""
        if not self.names_running and not self.names_waiting:
            self._enqueue("names", None)

    def cancel_names(self):
        """Forget a reading of names that waits, or stop the one that runs."""
        self.queued = [q for q in self.queued if q[0] != "names"]
        if self.names_running:
            self.thread.stop_requested = True

    def take_scanned(self) -> bool:
        """Did a scan run to its end since this was last asked?"""
        scanned, self._scanned = self._scanned, False
        return scanned

    def check_folder(self, folder_id: int, new_root: str):
        """Look for a library folder at ``new_root`` (the answer arrives as ``checked``)."""
        self._file_job("check", (folder_id, new_root))

    def move_folder(self, check: "relocate.Check"):
        """Use the folder that ``check`` looked at (see relocate.py)."""
        self._file_job("relocate", check)

    def back_up(self, dest: str, keep: int, weekly: bool = False):
        self._file_job("backup", (dest, keep, weekly))

    def restore(self, path: str):
        """Unpack the backup at ``path`` for the next start. A running scan stops and isn't started again."""
        self.queued = [q for q in self.queued if q[0] != "scan"]
        if self.thread is not None and self.thread.job == "scan":
            self.thread.stop_requested = True
        self._enqueue("restore", path)

    def cancel_job(self):
        """Stop the running job at its next photo (what is done stays)."""
        if self.cancelable:
            self.thread.stop_requested = True

    def export_destinations(self) -> list[str]:
        """The folders of the exports that are running or waiting: no library folder may be added there."""
        jobs = list(self.queued) + ([(self.thread.job, self.thread.arg)] if self.thread is not None else [])
        return [arg[1] for job, arg in jobs if job in EXPORT_JOBS]

    def _file_job(self, job: str, arg):
        """Queue a job the user is waiting for (an export, a backup, ...). It takes over from a running scan, which
        carries on afterwards. An export never lands in a library folder (it is refused), so nothing is scanned because
        of it."""
        scan_after = any(q[0] == "scan" for q in self.queued) or (
            self.thread is not None and self.thread.job == "scan")
        self.queued = [q for q in self.queued if q[0] != "scan"]
        if self.thread is not None and self.thread.job == "scan":
            self.thread.stop_requested = True
        self._enqueue(job, arg)
        if scan_after:
            self._enqueue("scan", None)

    def export_training(self, person_id: int, dest: str, opts: "export.TrainingOptions"):
        self._file_job("export_training", (person_id, dest, opts))

    def export_family(self, person_id: int, dest: str):
        self._file_job("export_family", (person_id, dest))

    def write_sidecars(self, scope=None):
        """Write XMP sidecars: ``scope`` None for the whole library, ("photos", ids) or ("person", person id)."""
        self._file_job("sidecars", scope)

    def remove_duplicates(self, requests: "list[duplicates.Request]"):
        """Send these photos to the Recycle Bin (see duplicates.remove_duplicates)."""
        self._file_job("duplicates", tuple(requests))

    def recycle_photos(self, doomed: "list[remove.Doomed]"):
        """Send photos the user picked to the Recycle Bin (see rulz/remove.py)."""
        self._file_job("recycle", tuple(doomed))

    @property
    def removing_duplicates(self) -> bool:
        """A removal of duplicates is running or waiting."""
        return any(q[0] == "duplicates" for q in self.queued) or (
            self.thread is not None and self.thread.job == "duplicates")

    def pause(self):
        """The Pause button: stop scanning. Everything else that waits was confirmed by the user and still runs."""
        self.queued = [q for q in self.queued if q[0] != "scan"]
        if self.thread and self.thread.job != "relocate":
            self.thread.stop_requested = True

    def stop(self):
        # Closing drops what is queued, but a removal or a copy the user confirmed still happens (a running
        # copy finishes its current file and stops there). A folder that is being moved is finished; a backup, a
        # restore or a look for a folder is cancelled.
        self.queued = [q for q in self.queued if q[0] in ("remove", "transfer")]
        if self.thread and self.thread.job != "relocate":
            self.thread.stop_requested = True

    def _enqueue(self, job: str, arg):
        if self.locked:
            return
        if self.thread is None:
            self._start(job, arg)
        elif (job, arg) not in self.queued:
            if job == "scan" and self.thread.job == "scan":
                # A scan is already running – run another afterwards to catch new changes.
                self.queued = [q for q in self.queued if q[0] != "scan"]
            self.queued.append((job, arg))

    def _start(self, job, arg):
        t = _Thread(job, arg)
        t.progress.connect(self.progress)
        t.changed.connect(self.changed)
        t.rewritten.connect(self.rewritten)
        t.transferred.connect(self.transferred)
        t.reported.connect(self.reported)
        t.checked.connect(self.checked)
        t.relocated.connect(self.relocated)
        t.backed_up.connect(self.backed_up)
        t.staged.connect(self._on_staged)
        t.names_found.connect(self.names_found)
        t.done.connect(self._on_done)
        t.finished.connect(self._on_finished)
        self.thread = t
        self.started.emit()
        t.start()

    def _on_done(self, msg: str):
        self.last_message = msg

    def _on_staged(self, status: str, msg: str):
        if status == "done":  # before anything else can start
            self.locked, self.queued = True, []
        self.staged.emit(status, msg)

    def _on_finished(self):
        t, self.thread = self.thread, None
        if t is not None:
            self._scanned = self._scanned or (t.job == "scan" and not t.stop_requested)
            t.deleteLater()
        if self.queued:
            # A reading of names goes last, also when a scan was queued after it: it needs the faces of a whole scan.
            job, arg = self.queued.pop(next((i for i, (j, _) in enumerate(self.queued) if j != "names"), 0))
            self._start(job, arg)
        else:
            self.finished.emit(self.last_message)

    def wait(self, ms: int = 5000):
        if self.thread:
            self.thread.stop_requested = True
            self.thread.wait(ms)
