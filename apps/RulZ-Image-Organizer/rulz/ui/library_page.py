"""Library settings: watched folders, scanning and face-grouping sensitivity."""
from __future__ import annotations

import os
import sqlite3
import threading

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QFrame, QHBoxLayout, QListWidget, QListWidgetItem,
                               QProgressBar, QScrollArea, QSlider, QVBoxLayout, QWidget)

from .. import config, xmp
from . import dialogs, theme, worker
from .ai_panel import AICard
from .common import Segmented, button, label, plural


class Card(QFrame):
    def __init__(self, title: str, subtitle: str = ""):
        super().__init__()
        self.setObjectName("Card")
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(22, 18, 22, 20)
        self.lay.setSpacing(10)
        self.lay.addWidget(label(title, "H2"))
        if subtitle:
            self.lay.addWidget(label(subtitle, "Muted", wrap=True))


class LibraryPage(QWidget):
    _folders_checked = Signal(dict)  # {path: exists}, sent from the checking thread

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.dirty = True
        # Whether each folder exists, as last checked on a background thread: an offline network share can
        # make os.path.isdir wait for seconds, and refresh() runs every few seconds during a scan.
        self._exists: dict[str, bool] = {}
        self._checking = False
        self._recheck = False
        self._folders_checked.connect(self._apply_checked)
        self.setObjectName("Page")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll_area = scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        outer.addWidget(scroll)
        body = QWidget()
        body.setObjectName("Page")
        scroll.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(28, 22, 28, 28)
        lay.setSpacing(16)
        lay.addWidget(label("Library", "PageTitle"))
        lay.addWidget(label("RulZ watches these folders (and everything inside them) for photos. Your files are "
                            "never moved, renamed or changed.", "Muted", wrap=True))

        # folders ------------------------------------------------------------
        folders = Card("Folders")
        self.list = QListWidget()
        self.list.setIconSize(QSize(22, 22))
        self.list.setMinimumHeight(170)
        self.list.itemSelectionChanged.connect(self._sel)
        self.list.itemDoubleClicked.connect(lambda it: self._open_folder(it))
        folders.lay.addWidget(self.list)
        row = QHBoxLayout()
        self.add_btn = button("Add folder…", "add", primary=True)
        self.add_btn.clicked.connect(self.add_folder)
        self.remove_btn = button("Remove from library", "delete")
        self.remove_btn.clicked.connect(self._remove)
        self.open_btn = button("Open", "open_folder")
        self.open_btn.clicked.connect(lambda: self._open_folder(self.list.currentItem()))
        row.addWidget(self.add_btn)
        row.addWidget(self.remove_btn)
        row.addWidget(self.open_btn)
        row.addStretch(1)
        folders.lay.addLayout(row)
        lay.addWidget(folders)

        # scanning -----------------------------------------------------------
        scan = Card("Scanning", "RulZ checks for new, changed and deleted photos every time it starts. "
                                "Scan now after copying in new photos.")
        self.status = label("", wrap=True)
        scan.lay.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        scan.lay.addWidget(self.progress)
        row = QHBoxLayout()
        self.scan_btn = button("Scan now", "refresh")
        self.scan_btn.clicked.connect(ctx.scanner.scan)
        self.stop_btn = button("Pause", "stop")
        self.stop_btn.clicked.connect(ctx.scanner.stop)
        row.addWidget(self.scan_btn)
        row.addWidget(self.stop_btn)
        row.addStretch(1)
        scan.lay.addLayout(row)
        self.stats = label("", "Muted")
        scan.lay.addWidget(self.stats)
        lay.addWidget(scan)

        # grouping -------------------------------------------------------------
        grp = Card("Face grouping",
                   "How similar two faces must be to count as the same person. If different people end up in "
                   "one group, move it towards Stricter. If the same person is split into many groups, move it "
                   "towards Looser. Your names and manual corrections are always kept.")
        srow = QHBoxLayout()
        srow.addWidget(label("Looser", "Muted"))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(30, 55)
        self.slider.setPageStep(2)
        self.slider.valueChanged.connect(self._slider_moved)
        # Saved once the slider settles (or is released), not on every tick: each save is a database write.
        self._threshold_dirty = False
        self._save_timer = QTimer(self, singleShot=True, interval=500)
        self._save_timer.timeout.connect(self.flush_settings)
        self.slider.sliderReleased.connect(self.flush_settings)
        srow.addWidget(self.slider, 1)
        srow.addWidget(label("Stricter", "Muted"))
        grp.lay.addLayout(srow)
        self.slider_value = label("", "Muted")
        grp.lay.addWidget(self.slider_value)
        row = QHBoxLayout()
        self.regroup_btn = button("Apply and regroup", "refresh")
        self.regroup_btn.setToolTip("Rebuilds the unnamed groups. Named people and your corrections are kept.")
        self.regroup_btn.clicked.connect(self._regroup)
        reset = button("Reset to default", flat=True)
        reset.clicked.connect(lambda: self.slider.setValue(round(config.DEFAULT_MATCH_THRESHOLD * 100)))
        row.addWidget(self.regroup_btn)
        row.addWidget(reset)
        row.addStretch(1)
        grp.lay.addLayout(row)
        lay.addWidget(grp)

        # XMP sidecars ---------------------------------------------------------------
        xmp_card = Card("Other photo programs")
        self.xmp_box = QCheckBox("Write XMP sidecars for other photo programs")
        self.xmp_box.toggled.connect(self._xmp_toggled)
        xmp_card.lay.addWidget(self.xmp_box)
        xmp_card.lay.addWidget(label("A small .xmp file next to each photo with the names of the people in it, so "
                                     "Lightroom, digiKam and others can read them. Photos themselves are never "
                                     "changed, and a sidecar made by another program is never overwritten.",
                                     "Muted", wrap=True))
        row = QHBoxLayout()
        self.xmp_all_btn = button("Write sidecars for all photos now", "refresh")
        self.xmp_all_btn.clicked.connect(lambda: ctx.scanner.write_all_sidecars())
        row.addWidget(self.xmp_all_btn)
        row.addStretch(1)
        xmp_card.lay.addLayout(row)
        self.xmp_status = label("", "Muted", wrap=True)
        xmp_card.lay.addWidget(self.xmp_status)
        lay.addWidget(xmp_card)
        self._off_pending = False
        ctx.scanner.sidecars_done.connect(self.xmp_status.setText)
        ctx.scanner.ended.connect(self._job_ended)

        # AI tagging and search ----------------------------------------------------
        self.ai_card = AICard(ctx)
        lay.addWidget(self.ai_card)

        # appearance -----------------------------------------------------------
        look = Card("Appearance", "Dark is the default. The sun/moon button at the bottom of the sidebar "
                                  "(or Ctrl+Shift+L) switches too.")
        self.theme_seg = Segmented(["Dark", "Light"])
        self.theme_seg.changed.connect(lambda i: ctx.set_theme(i == 0))
        look.lay.addWidget(self.theme_seg)
        lay.addWidget(look)
        self.update_theme()

        about = Card("About")
        about.lay.addWidget(label(f"{config.APP_NAME} {config.APP_VERSION}. Everything runs on this PC – no photos "
                                  "or faces ever leave your computer, except photos you send to an AI server on "
                                  "another computer (AI tagging and search above).", "Muted", wrap=True))
        data_row = QHBoxLayout()
        data_row.addWidget(label(f"Library data: {config.data_dir()}", "Muted"), 1)
        ob = button("Open", "open_folder", flat=True)
        ob.clicked.connect(lambda: os.startfile(config.data_dir()))
        data_row.addWidget(ob)
        about.lay.addLayout(data_row)
        lay.addWidget(about)
        lay.addStretch(1)

        ctx.scanner.progress.connect(self._progress)
        ctx.scanner.started.connect(self._scan_state)
        ctx.scanner.finished.connect(self._finished)
        self._scan_state()

    def update_theme(self):
        self.theme_seg.set_current(0 if theme.is_dark() else 1)

    # ---- refresh -------------------------------------------------------------
    def refresh(self):
        self.dirty = False
        db = self.ctx.db
        cur = self.list.currentItem().data(Qt.UserRole) if self.list.currentItem() else None
        self.list.clear()
        removing = self.ctx.scanner.removing
        for f in db.folders():
            if f["id"] in removing:
                it = QListWidgetItem(theme.icon("folder", theme.C["muted"], 22), f"{f['path']}\nRemoving…")
                it.setFlags(Qt.NoItemFlags)
                self.list.addItem(it)
                continue
            it = QListWidgetItem()
            it.setData(Qt.UserRole, f["id"])
            it.setData(Qt.UserRole + 1, f["path"])
            it.setData(Qt.UserRole + 2, plural(f["n"], "photo"))
            self._style_folder(it, self._exists.get(f["path"], True))  # not known yet: assume it is there
            self.list.addItem(it)
            if f["id"] == cur:
                self.list.setCurrentItem(it)
        if self.list.count() == 0:
            it = QListWidgetItem("No folders yet. Click “Add folder…” to choose where your photos are.")
            it.setFlags(Qt.NoItemFlags)
            self.list.addItem(it)
        self._sel()
        self._check_folders([f["path"] for f in db.folders() if f["id"] not in removing])
        self.flush_settings()  # don't let the refresh below undo a change that hasn't been saved yet
        s = db.stats()
        self.stats.setText(f"{plural(s['photos'], 'photo')} · {plural(s['faces'], 'face')} · "
                           f"{plural(s['people'], 'person')} ({s['named']} named)")
        self.slider.blockSignals(True)
        self.slider.setValue(round(db.match_threshold() * 100))
        self.slider.blockSignals(False)
        self._slider_moved(self.slider.value(), save=False)
        self.xmp_box.blockSignals(True)
        self.xmp_box.setChecked(xmp.enabled(db))
        self.xmp_box.blockSignals(False)
        self._xmp_buttons()
        self.ai_card.refresh()
        if not self.ctx.scanner.busy:
            self.status.setText(self.ctx.scanner.last_message or "Up to date.")

    def _style_folder(self, it: QListWidgetItem, exists: bool) -> None:
        it.setIcon(theme.icon("folder", theme.C["accent"] if exists else theme.C["muted"], 22))
        it.setText(f"{it.data(Qt.UserRole + 1)}\n{it.data(Qt.UserRole + 2)}" + ("" if exists else " · folder not found"))

    def _check_folders(self, paths: list[str]) -> None:
        """Ask a background thread which folders exist; the answer arrives as _folders_checked."""
        if not paths:
            return
        if self._checking:
            self._recheck = True  # check again once this round is back
            return
        self._checking = True

        def work():
            found = {p: os.path.isdir(p) for p in paths}
            try:
                self._folders_checked.emit(found)
            except RuntimeError:
                pass  # the page is gone

        threading.Thread(target=work, name="folder-check", daemon=True).start()

    def _apply_checked(self, found: dict) -> None:
        self._checking = False
        self._exists.update(found)
        for i in range(self.list.count()):
            it = self.list.item(i)
            path = it.data(Qt.UserRole + 1)
            if path in found and it.data(Qt.UserRole) is not None:
                self._style_folder(it, found[path])
        if self._recheck:
            self._recheck = False
            self._check_folders([self.list.item(i).data(Qt.UserRole + 1) for i in range(self.list.count())
                                 if self.list.item(i).data(Qt.UserRole + 1)])

    def show_ai_card(self):
        """Scroll to the AI card (after the layout has settled, so its position is known)."""
        QTimer.singleShot(0, lambda: self.scroll_area.ensureWidgetVisible(self.ai_card, 0, 40))

    def _sel(self):
        it = self.list.currentItem()
        ok = it is not None and bool(it.flags() & Qt.ItemIsEnabled)
        self.remove_btn.setEnabled(ok)
        self.open_btn.setEnabled(ok)

    # ---- actions -------------------------------------------------------------
    def add_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Add a folder with photos", os.path.expanduser("~\\Pictures"))
        if not path:
            return
        err = self.ctx.db.add_folder(path)
        if err:
            dialogs.info(self, "Already added", err)
            return
        self.refresh()
        self.ctx.scanner.scan()

    def _open_folder(self, it):
        path = it.data(Qt.UserRole + 1) if it is not None else None
        if not path:
            return
        try:
            os.startfile(path)
        except OSError as e:
            dialogs.info(self, "Folder not found", f"Windows can't open\n{path}\n\n{e.strerror or e}")

    def _remove(self):
        it = self.list.currentItem()
        if it is None:
            return
        # Read now: a scan can refresh this list (and delete the item) while the dialog is open.
        folder_id, path = it.data(Qt.UserRole), it.data(Qt.UserRole + 1)
        if folder_id is None:
            return
        if dialogs.confirm(self, "Remove folder", f"Stop showing photos from\n{path}?\n\nThe files on your PC "
                           "are not deleted. Face tags for these photos are removed from RulZ.",
                           ok_text="Remove", danger=True):
            # Runs on the scan thread once a running scan has stopped (deleting thousands of thumbnails
            # froze the window here), then the scan carries on with the other folders.
            self.ctx.scanner.remove_folder(folder_id)
            self.refresh()

    def _slider_moved(self, v: int, save: bool = True):
        t = v / 100
        default = round(config.DEFAULT_MATCH_THRESHOLD * 100)
        self.slider_value.setText(f"Match threshold: {t:.2f}" + ("  (default)" if v == default else ""))
        if save:
            self._threshold_dirty = True
            self._save_timer.start()

    def flush_settings(self):
        """Save a threshold change that is still waiting for the slider to settle, and AI fields being typed."""
        self.ai_card.flush()
        if self._threshold_dirty:
            self._threshold_dirty = False
            self._save_timer.stop()
            self.ctx.db.set_setting("match_threshold", f"{self.slider.value() / 100:.2f}")

    def _xmp_buttons(self):
        self.xmp_all_btn.setEnabled(self.xmp_box.isChecked() and not self.ctx.scanner.busy)

    def _xmp_toggled(self, on: bool):
        """Sidecars on or off. On: offer to write them for every photo now (else only later changes are written).
        Off: ask whether to delete the ones RulZ wrote (they are kept unless the user says so)."""
        try:
            self.ctx.db.set_setting(xmp.SETTING, "1" if on else "0")
        except sqlite3.OperationalError:
            self.xmp_box.blockSignals(True)
            self.xmp_box.setChecked(not on)
            self.xmp_box.blockSignals(False)
            dialogs.info(self, "Library is busy", "RulZ is saving scan results right now. Please try again in a "
                                                  "moment.")
            return
        if on:
            self.xmp_status.setText("")
            if dialogs.confirm(self, "Write sidecars now?",
                               "Write a sidecar for every photo that has a named person or is a favourite? "
                               "Otherwise RulZ writes them only when a photo's names change.",
                               ok_text="Write them now", cancel_text="Not now"):
                self.ctx.scanner.write_all_sidecars()
            else:
                self.ctx.scanner.seed_sidecars()
        else:
            # Nothing waits on the UI thread: the running job is asked to stop, the box stays off-limits, and the
            # question comes when the job has really ended.
            self.xmp_box.setEnabled(False)
            if self.ctx.scanner.cancel_sidecars():
                self._off_pending = True
            else:
                self._xmp_off_done()
        self._xmp_buttons()

    def _job_ended(self, job: str):
        if self._off_pending and job in worker.SIDECAR_JOBS:
            self._off_pending = False
            QTimer.singleShot(0, self._xmp_off_done)  # after the controller has started what is queued

    def _xmp_off_done(self):
        self.xmp_box.setEnabled(True)
        if dialogs.ask_delete_sidecars(self):
            self.ctx.scanner.remove_sidecars()
        self._xmp_buttons()

    def _regroup(self):
        self.flush_settings()
        self.ctx.scanner.regroup(self.slider.value() / 100)

    # ---- scan status -----------------------------------------------------------
    def _scan_state(self):
        running = self.ctx.scanner.busy  # the quiet sidecar sync does not lock Scan now or Apply and regroup
        self.scan_btn.setEnabled(not running)
        # Pause only does something for a scan: a regroup can't be paused, and pausing during a folder removal
        # would drop the scan that follows it.
        thread = self.ctx.scanner.thread
        self.stop_btn.setVisible(running and thread is not None and thread.job == "scan")
        self.regroup_btn.setEnabled(not running)
        self._xmp_buttons()
        self.progress.setVisible(running)
        if running:
            self.progress.setRange(0, 0)

    def _progress(self, done: int, total: int, msg: str):
        if not self.ctx.scanner.busy:
            return  # the quiet sidecar sync shows nothing here
        self.status.setText(msg)
        if total:
            self.progress.setRange(0, total)
            self.progress.setValue(done)
        else:
            self.progress.setRange(0, 0)

    def _finished(self, msg: str):
        self._scan_state()
        if msg:  # (the quiet sidecar sync ends with no message of its own)
            self.status.setText(msg)
        self.refresh()
