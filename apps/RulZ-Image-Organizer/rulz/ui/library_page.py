"""Library settings: watched folders, scanning and face-grouping sensitivity."""
from __future__ import annotations

import os
import threading

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QFrame, QHBoxLayout, QListWidget, QListWidgetItem,
                               QProgressBar, QScrollArea, QSlider, QVBoxLayout, QWidget)

from .. import config, transfer
from . import dialogs, theme
from .ai_panel import AICard
from .common import Segmented, button, ctx_items, label, media_count, plural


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
                            "never changed, and they only move when you ask: Copy to folder can move photos, and "
                            "Duplicates sends the ones you tick to the Recycle Bin.", "Muted", wrap=True))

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
        self.stop_btn.clicked.connect(ctx.scanner.pause)
        row.addWidget(self.scan_btn)
        row.addWidget(self.stop_btn)
        row.addStretch(1)
        scan.lay.addLayout(row)
        self.stats = label("", "Muted")
        scan.lay.addWidget(self.stats)
        lay.addWidget(scan)

        # videos ---------------------------------------------------------------
        vids = Card("Videos", "Videos in your folders are listed with a picture, their date and length, and can be "
                              "played here. Finding the people in them is slow the first time, runs after your "
                              "photos are done, and can be paused.")
        self.video_faces = QCheckBox("Find people in videos")
        self.video_faces.setToolTip("Look for faces in videos too. Switched off, videos stay in the library "
                                    "without people.")
        self.video_faces.toggled.connect(self._video_faces_toggled)
        vids.lay.addWidget(self.video_faces)
        self.video_state = label("", "Muted", wrap=True)
        vids.lay.addWidget(self.video_state)
        lay.addWidget(vids)

        # duplicates -----------------------------------------------------------
        dup = Card("Duplicates", "Find photos you have more than once: identical files, and photos that look alike "
                                 "(a smaller or edited copy). You choose which ones go to the Recycle Bin.")
        row = QHBoxLayout()
        self.dup_btn = button("Find duplicates…", "search")
        self.dup_btn.clicked.connect(lambda: ctx.navigate(ctx.DUPLICATES))
        row.addWidget(self.dup_btn)
        row.addStretch(1)
        dup.lay.addLayout(row)
        lay.addWidget(dup)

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
        self.regroup_btn.setToolTip("Rebuilds the unnamed groups. Named people, groups you merged or hid, and your "
                                    "corrections are kept.")
        self.regroup_btn.clicked.connect(self._regroup)
        reset = button("Reset to default", flat=True)
        reset.clicked.connect(lambda: self.slider.setValue(round(config.DEFAULT_MATCH_THRESHOLD * 100)))
        row.addWidget(self.regroup_btn)
        row.addWidget(reset)
        row.addStretch(1)
        grp.lay.addLayout(row)
        lay.addWidget(grp)

        # XMP sidecars, written only when asked --------------------------------------
        xmp_card = Card("Other photo programs",
                        "Write a small .xmp file next to each photo with the names of the people in it (and 5 stars "
                        "for favourites), so Lightroom, digiKam and others can read them. Written only when you ask: "
                        "here for the whole library, or from the selection bar on Photos and a person's page. Your "
                        "photos are never changed, and RulZ never deletes a sidecar or overwrites one from another "
                        "program.")
        row = QHBoxLayout()
        self.xmp_btn = button("Write XMP sidecars…", "tag")
        self.xmp_btn.clicked.connect(self._write_sidecars)
        row.addWidget(self.xmp_btn)
        row.addStretch(1)
        xmp_card.lay.addLayout(row)
        lay.addWidget(xmp_card)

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
            it.setData(Qt.UserRole + 2, ctx_items(self.ctx, f["n"]))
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
        self.stats.setText(f"{media_count(s['photos'], s['videos'])} · {plural(s['faces'], 'face')} · "
                           f"{plural(s['people'], 'person')} ({s['named']} named)")
        self._show_videos(s)
        self.slider.blockSignals(True)
        self.slider.setValue(round(db.match_threshold() * 100))
        self.slider.blockSignals(False)
        self._slider_moved(self.slider.value(), save=False)
        self.ai_card.refresh()
        if not self.ctx.scanner.running:
            self.status.setText(self.ctx.scanner.last_message or "Up to date.")

    def _style_folder(self, it: QListWidgetItem, exists: bool) -> None:
        it.setIcon(theme.icon("folder", theme.C["text"] if exists else theme.C["muted"], 22))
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
        # An export that is running or waiting writes there: the scan would take its files in as new photos.
        if any(transfer.contains(path, dest) for dest in self.ctx.scanner.export_destinations()):
            dialogs.info(self, "An export is writing there",
                         "An export is writing to that folder (or a folder inside it) right now. Add the folder "
                         "when the export has finished.")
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

    def _show_videos(self, s: dict) -> None:
        on = self.ctx.db.video_faces_on()
        self.video_faces.blockSignals(True)
        self.video_faces.setChecked(on)
        self.video_faces.blockSignals(False)
        if not s["videos"]:
            self.video_state.setText("There are no videos in your folders yet.")
        elif not on:
            self.video_state.setText(f"{plural(s['videos'], 'video')} in your library. Nobody is looked for in them.")
        elif s["videos_pending"]:
            self.video_state.setText(f"{plural(s['videos'], 'video')} in your library; people in "
                                     f"{s['videos_pending']:,} of them haven't been looked for yet.")
        else:
            self.video_state.setText(f"{plural(s['videos'], 'video')} in your library; people were looked for "
                                     "in all of them.")

    def _video_faces_toggled(self, on: bool) -> None:
        """Saved at once. The scan reads the switch while it runs, so a scan that is going stops looking at videos
        (or starts); switched on with videos waiting, a scan is started (queued, if one is running)."""
        self.ctx.db.set_video_faces(on)
        s = self.ctx.db.stats()
        self._show_videos(s)
        if on and s["videos_pending"]:
            self.ctx.scanner.scan()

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
            self._save_timer.stop()
            self.ctx.db.set_setting("match_threshold", f"{self.slider.value() / 100:.2f}")
            self._threshold_dirty = False  # not before: a busy library raises, and the change still has to be saved

    def _write_sidecars(self):
        if dialogs.confirm(self, "Write XMP sidecars",
                           "Write a sidecar for every photo with a named person or a favourite? A sidecar RulZ "
                           "wrote before is brought up to date; a sidecar from another program, or one another "
                           "program changed, is left alone. Nothing is deleted.",
                           ok_text="Write sidecars"):
            self.ctx.write_sidecars()

    def _regroup(self):
        self.flush_settings()
        self.ctx.scanner.regroup(self.slider.value() / 100)

    # ---- scan status -----------------------------------------------------------
    def _scan_state(self):
        running = self.ctx.scanner.running
        self.scan_btn.setEnabled(not running)
        # Pause only does something for a scan: a regroup can't be paused, and pausing during a folder removal
        # would drop the scan that follows it.
        thread = self.ctx.scanner.thread
        self.stop_btn.setVisible(running and thread is not None and thread.job == "scan")
        self.regroup_btn.setEnabled(not running)
        self.progress.setVisible(running)
        if running:
            self.progress.setRange(0, 0)

    def _progress(self, done: int, total: int, msg: str):
        self.status.setText(msg)
        if total:
            self.progress.setRange(0, total)
            self.progress.setValue(done)
        else:
            self.progress.setRange(0, 0)

    def _finished(self, msg: str):
        self._scan_state()
        self.status.setText(msg)
        self.refresh()
