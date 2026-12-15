"""Background thread that runs library scans, regrouping and folder removal."""
from __future__ import annotations

import traceback

from PySide6.QtCore import QObject, QThread, QTimer, Signal

from .. import clustering, export, scanner, transfer, xmp
from ..db import Database
from ..faces import FaceEngine

# Jobs that only read the library and the photos and write files elsewhere (or sidecars next to the photos): the
# user can cancel them, and they report with a title and a summary.
FILE_JOBS = {"export_training": "Export training set", "export_family": "Export for family tree",
             "sidecars_all": "XMP sidecars", "sidecars_remove": "XMP sidecars", "sidecars_seed": "XMP sidecars",
             "sidecars_auto": "XMP sidecars"}
SIDECAR_JOBS = ("sidecars_all", "sidecars_remove", "sidecars_seed", "sidecars_auto")
DEBOUNCE_MS = 2000  # the automatic sidecar sync waits this long after the last edit, so a burst is one run


class _Thread(QThread):
    progress = Signal(int, int, str)
    changed = Signal()
    rewritten = Signal(list, list)  # photo ids, face ids whose thumbnail / crop file was (re)written
    done = Signal(str)
    transferred = Signal(str, list)  # transfer: summary, [(path, problem)]
    reported = Signal(str, str, list)  # an export or sidecar job: title, summary, [(path, problem)]
    sidecars_done = Signal(str)  # a sidecar job wrote, removed or could not write something: its summary

    def __init__(self, job: str, arg):
        super().__init__()
        self.job = job
        self.arg = arg  # regroup: match threshold (or None); remove: folder id; transfer: (ids, dest, keep)
        self.stop_requested = False
        self.cancelled = False    # the user pressed Cancel (or turned sidecars off): the job is not resumed
        self.interrupted = False  # another job needed the room: the automatic sidecar sync starts again after it

    def run(self):
        db = None
        try:
            db = Database()
            if self.job == "regroup":
                self.progress.emit(0, 0, "Regrouping faces…")
                # Steps made before the regroup can't be undone safely after it, nor while it runs (the window
                # blocks Undo meanwhile); an edit made during it is cleared at the end.
                _clear_undo(db)
                r = clustering.regroup(db, self.arg)
                _clear_undo(db)
                self.changed.emit()
                self.done.emit(f"Grouping updated · {r['new_people']} groups found")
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
            if self.job in FILE_JOBS:
                self._run_file_job(db)
                return
            # A factory: the models only load if old faces still need expressions or poses.
            msg = scanner.full_scan(db, FaceEngine, self.progress.emit, self.changed.emit,
                                    lambda: self.stop_requested, self.rewritten.emit)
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
            else:
                self.done.emit(f"Scan failed: {e}")
        finally:
            if db is not None:
                db.close()

    def _report_failure(self, msg: str) -> None:
        """A job failed. The automatic sidecar sync is quiet: only the status line in the Library card says so; every
        other job ends with a message."""
        if self.job == "sidecars_auto":
            self.sidecars_done.emit(msg)
        else:
            self.reported.emit(FILE_JOBS[self.job], msg, [])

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
            elif self.job == "sidecars_remove":
                res = xmp.remove_ours(db, self.progress.emit, stop)
            elif self.job == "sidecars_seed":  # sidecars turned on, "not now": nothing to report
                xmp.sync(db, seed=True, should_stop=stop)
                self.done.emit("Sidecars are on. Changes from now on are written.")
                return
            elif self.job == "sidecars_auto":
                # Cancelled, it seeds nothing: the next automatic sync carries on with the photos not reached.
                res = xmp.sync(db, progress=self.progress.emit, should_stop=stop)
                if res.notable:
                    self.sidecars_done.emit(res.summary())
                self.done.emit("")  # quiet: the summary went to the Library card through sidecars_done
                return
            else:
                res = xmp.sync(db, force=True, progress=self.progress.emit, should_stop=stop,
                               seed_rest_on_stop=lambda: self.cancelled)
        except Exception as e:
            traceback.print_exc()
            self.done.emit(f"Could not finish: {e}")
            self._report_failure(f"Could not finish: {e}")
            return
        msg = res.summary()
        if self.job in SIDECAR_JOBS:
            self.sidecars_done.emit(msg)
        self.done.emit(msg)
        self.reported.emit(FILE_JOBS[self.job], msg, res.problems)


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
    reported = Signal(str, str, list)  # an export or sidecar job ended: title, summary, [(path, problem)]
    sidecars_done = Signal(str)  # a sidecar job did something worth saying: its summary
    ended = Signal(str)  # a job's thread has ended (its name); the next one starts after this

    def __init__(self, parent=None):
        super().__init__(parent)
        self.thread: _Thread | None = None
        self.queued: list[tuple[str, object]] = []
        self.last_message = ""
        # The window sets this: True when the "write XMP sidecars" setting is on (read on the UI thread).
        self.sidecars_enabled = lambda: False
        self._shut = False
        self._auto_timer = QTimer(self, singleShot=True, interval=DEBOUNCE_MS)
        self._auto_timer.timeout.connect(self._auto_fire)

    @property
    def running(self) -> bool:
        return self.thread is not None

    @property
    def busy(self) -> bool:
        """A job is running that the user should wait for: the quiet automatic sidecar sync does not count (a scan
        or a regroup that starts interrupts it)."""
        return self.thread is not None and self.thread.job != "sidecars_auto"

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

    def request_sidecars(self):
        """Something may have changed a photo's names, faces, favourite or file name: bring the sidecars up to
        date a moment after the last change (if sidecars are on), as a normal job in the queue."""
        if not self._shut:
            self._auto_timer.start(DEBOUNCE_MS)

    def _auto_fire(self):
        try:
            on = bool(self.sidecars_enabled())
        except Exception:  # noqa: BLE001 - a busy library: the next change asks again
            return
        if on and not self._shut:
            self._enqueue("sidecars_auto", None)

    def cancel_sidecars(self) -> bool:
        """Sidecars were turned off: drop every queued sidecar job and the waiting request, and ask a running one
        to stop at its next photo. True if one is still stopping: ``ended`` says when it has (nothing blocks)."""
        self._auto_timer.stop()
        self.queued = [q for q in self.queued if q[0] not in SIDECAR_JOBS]
        t = self.thread
        if t is not None and t.job in SIDECAR_JOBS:
            t.cancelled = True
            t.stop_requested = True
            return True
        return False

    def shutdown(self, wait_ms: int = 5000):
        """The window is closing: no more automatic syncs; a running sidecar job ends at its next photo."""
        self._shut = True
        self._auto_timer.stop()
        self.queued = [q for q in self.queued if q[0] not in SIDECAR_JOBS]

    @property
    def cancelable(self) -> bool:
        """An export or sidecar job is running: the sidebar's Cancel button stops it."""
        return self.thread is not None and self.thread.job in FILE_JOBS

    def cancel_job(self):
        """Stop the running export or sidecar job at its next photo (what is written stays)."""
        if self.cancelable:
            self.thread.cancelled = True
            self.thread.stop_requested = True

    def _file_job(self, job: str, arg):
        """Queue an export or sidecar job. It takes over from a running scan, which carries on afterwards. An
        export never lands in a library folder (it is refused), so nothing is scanned because of it."""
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

    def write_all_sidecars(self):
        self._file_job("sidecars_all", None)

    def remove_sidecars(self):
        self._file_job("sidecars_remove", None)

    def seed_sidecars(self):
        self._file_job("sidecars_seed", None)

    def stop(self):
        # Pause / close drop queued scans, but a removal or a copy the user confirmed still happens (a running
        # copy finishes its current file and stops there).
        self.queued = [q for q in self.queued if q[0] in ("remove", "transfer")]
        if self.thread:
            self.thread.stop_requested = True

    def _enqueue(self, job: str, arg):
        t = self.thread
        if job != "sidecars_auto" and t is not None and t.job == "sidecars_auto" and not t.stop_requested:
            t.interrupted = True  # the automatic sync steps aside and starts again afterwards
            t.stop_requested = True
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
        t.sidecars_done.connect(self.sidecars_done)
        t.done.connect(self._on_done)
        t.finished.connect(self._on_finished)
        self.thread = t
        self.started.emit()
        t.start()

    def _on_done(self, msg: str):
        self.last_message = msg

    def _on_finished(self):
        t, self.thread = self.thread, None
        if t is not None:
            self.ended.emit(t.job)
            t.deleteLater()
            if t.interrupted and not t.cancelled and not self._shut:
                if ("sidecars_auto", None) not in self.queued:
                    self.queued.append(("sidecars_auto", None))
            elif t.job == "scan" and not self._shut:
                self.request_sidecars()  # a scan can name faces and move photos
        if self.queued:
            job, arg = self.queued.pop(0)
            self._start(job, arg)
        else:
            self.finished.emit(self.last_message)

    def wait(self, ms: int = 5000):
        if self.thread:
            self.thread.stop_requested = True
            self.thread.wait(ms)
