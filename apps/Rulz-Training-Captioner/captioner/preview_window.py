"""Large preview: one image at full size next to its caption, with the keyboard to step through the images.
A video clip shows the still frames the model will be sent (2.0.0), as a grid, with no playback."""
import html
import os
import threading

from PySide6.QtCore import QEvent, QObject, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QImageReader, QPainter, QPen, QPixmap, QTextCursor
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QPushButton, QSizePolicy,
                               QSplitter, QVBoxLayout, QWidget)

from . import backend, video
from .config import DEFAULT_SETTINGS
from .model import PathRole

HINT = ("Page Down / Page Up: next / previous image.  Left / Right: the same, when the caption box is not "
        "selected.  Ctrl+Enter: save and go to the next image.  Tab: switch between the image and the caption "
        "box.  Esc: close.")


class _FrameSignals(QObject):
    done = Signal(str, object, str, int)  # clip path, [QImage] (or None), error text, request number


AHEAD_PIXELS = 50_000_000  # a bigger picture is not read ahead: 200 MB for one that may never be shown


class _AheadSignals(QObject):
    done = Signal(str, object, object)  # path, its _stamp before it was read, QImage (null when it was not read)


def _stamp(path):
    """The file's (time written, size), or None: a picture read ahead is shown only when its file is still the same."""
    try:
        st = os.stat(path)
        return st.st_mtime_ns, st.st_size
    except OSError:
        return None


def frame_grid(n, area):
    """(columns, rows) for `n` pictures in `area` (a QSize): the arrangement that makes them largest."""
    best, best_cols = -1.0, 1
    for cols in range(1, n + 1):
        rows = -(-n // cols)
        cell = min(area.width() / cols, area.height() / rows)
        if cell > best:
            best, best_cols = cell, cols
    return best_cols, -(-n // best_cols)


class ImageView(QWidget):
    """The image scaled to fit the area (aspect kept, smooth), or a short message when it can't be shown."""

    def __init__(self):
        super().__init__()
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(200, 200)
        self.image = None
        self.frames = []   # a clip: the frames the model gets, in time order
        self.message = ""
        self._scaled = None  # (size, QPixmap) of the last scaling

    def set_image(self, img):
        self.image, self.frames, self.message, self._scaled = img, [], "", None
        self.update()

    def set_frames(self, imgs):
        self.image, self.frames, self.message, self._scaled = None, list(imgs), "", None
        self.update()

    def set_message(self, text):
        self.image, self.frames, self.message, self._scaled = None, [], text, None
        self.update()

    def sizeHint(self):
        return QSize(640, 480)

    def resizeEvent(self, e):
        self._scaled = None
        super().resizeEvent(e)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        area = self.rect().adjusted(6, 6, -6, -6)
        if self.frames:
            self._paint_frames(p, area)
        elif self.image is not None and not self.image.isNull():
            size = self.image.size().scaled(area.size(), Qt.KeepAspectRatio)
            if self._scaled is None or self._scaled[0] != size:
                pm = QPixmap.fromImage(self.image.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                self._scaled = (size, pm)
            pm = self._scaled[1]
            p.drawPixmap(area.center().x() - pm.width() // 2, area.center().y() - pm.height() // 2, pm)
        elif self.message:
            p.setPen(self.palette().placeholderText().color())
            p.drawText(area, int(Qt.AlignCenter | Qt.TextWordWrap), self.message)
        if self.hasFocus():
            p.setPen(QPen(self.palette().highlight().color(), 2))
            p.setBrush(Qt.NoBrush)
            p.drawRect(self.rect().adjusted(1, 1, -1, -1))
        p.end()

    def _paint_frames(self, p, area):
        """The frames in a grid, time order left to right then top to bottom, each scaled to fit its cell."""
        gap = 6
        cols, rows = frame_grid(len(self.frames), area.size())
        cw, ch = (area.width() - gap * (cols - 1)) // cols, (area.height() - gap * (rows - 1)) // rows
        if self._scaled is None or self._scaled[0] != (cw, ch):
            self._scaled = ((cw, ch), [QPixmap.fromImage(
                f.scaled(QSize(cw, ch), Qt.KeepAspectRatio, Qt.SmoothTransformation)) for f in self.frames])
        for i, pm in enumerate(self._scaled[1]):
            cell = QRect(area.left() + (i % cols) * (cw + gap), area.top() + (i // cols) * (ch + gap), cw, ch)
            p.drawPixmap(cell.center().x() - pm.width() // 2, cell.center().y() - pm.height() // 2, pm)

    def focusInEvent(self, e):
        super().focusInEvent(e)
        self.update()

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self.update()


class PreviewWindow(QDialog):
    """Steps through `proxy` (the grid's filtered, sorted view of `model`) in the order the grid shows."""

    def __init__(self, model, proxy, start_proxy_row=0, on_error=None, parent=None, settings=None):
        super().__init__(parent)
        self.model, self.proxy, self.on_error = model, proxy, on_error
        self.settings = settings  # a callable giving the settings (frames per clip, frame size), or None
        self._clip_gen = 0  # number of the latest frame request: an older answer is ignored
        self._clip_cancel = threading.Event()  # stops the frames of the clip being cut when another is shown
        self._frame_sig = _FrameSignals()
        self._frame_sig.done.connect(self._frames_ready)
        # the next image in the direction last stepped, decoded on a thread while this one is looked at (a 24-megapixel
        # file takes 0.2 to 0.7 s). One is kept, no more: it can be 100 MB and over.
        self._ahead = None        # (path, stamp, QImage)
        self._ahead_want = None   # the path to have ready
        self._ahead_busy = False  # a thread is reading one
        self._direction = 1
        self._ahead_sig = _AheadSignals()
        self._ahead_sig.done.connect(self._ahead_ready)
        self.path = None       # the image shown; rows are always looked up from it, never kept
        self.last_row = 0      # where it was in the proxy, to find its neighbour when it leaves the list
        self.failed_text = None  # typed text that could not be saved (a second close then asks first)
        self.setSizeGripEnabled(True)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)

        self.view = ImageView()
        self.name = QLabel()
        self.name.setWordWrap(True)
        self.name.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.folder = QLabel()
        self.folder.setObjectName("hint")
        self.folder.setWordWrap(True)
        self.folder.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.clip_note = QLabel()
        self.clip_note.setObjectName("hint")
        self.clip_note.setWordWrap(True)
        self.clip_note.setVisible(False)
        self.edit = QPlainTextEdit()
        self.edit.setTabChangesFocus(True)
        self.edit.setPlaceholderText("No caption yet. Type one here.")
        self.edit.installEventFilter(self)
        self.issues = QLabel()
        self.issues.setTextFormat(Qt.PlainText)
        self.issues.setWordWrap(True)
        self.issues.setVisible(False)
        self.error = QLabel()
        self.error.setTextFormat(Qt.PlainText)
        self.error.setWordWrap(True)
        self.error.setVisible(False)
        hint = QLabel(HINT)
        hint.setObjectName("hint")
        hint.setWordWrap(True)

        self.prev_btn = QPushButton("Previous")
        self.next_btn = QPushButton("Next")
        close = QPushButton("Close")
        for b in (self.prev_btn, self.next_btn, close):
            b.setAutoDefault(False)
            b.setDefault(False)
            b.setFocusPolicy(Qt.NoFocus)  # arrow keys must reach the dialog, not move focus between buttons
        self.prev_btn.clicked.connect(lambda: self.step(-1))
        self.next_btn.clicked.connect(lambda: self.step(1))
        close.clicked.connect(self.close)

        section = QLabel("CAPTION")
        section.setObjectName("section")
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(8, 0, 0, 0)
        sl.addWidget(self.name)
        sl.addWidget(self.folder)
        sl.addWidget(self.clip_note)
        sl.addWidget(section)
        sl.addWidget(self.edit, 1)
        sl.addWidget(self.issues)
        sl.addWidget(self.error)
        sl.addWidget(hint)
        row = QHBoxLayout()
        row.addWidget(self.prev_btn)
        row.addWidget(self.next_btn)
        row.addStretch(1)
        row.addWidget(close)
        sl.addLayout(row)

        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.addWidget(self.view)
        self.splitter.addWidget(side)
        self.splitter.setStretchFactor(0, 65)
        self.splitter.setStretchFactor(1, 35)
        self.splitter.setChildrenCollapsible(False)
        # the new look's header: the file name, where it is in the list, and the buttons the keys also do
        self.head = QWidget()
        head = QHBoxLayout(self.head)
        head.setContentsMargins(4, 0, 4, 8)
        titles = QVBoxLayout()
        titles.setSpacing(0)
        self.head_title = QLabel()
        self.head_title.setObjectName("cardTitle")
        self.head_sub = QLabel()
        self.head_sub.setObjectName("pageSub")
        titles.addWidget(self.head_title)
        titles.addWidget(self.head_sub)
        head.addLayout(titles)
        self.head_badge = QLabel("Needs review")
        self.head_badge.setObjectName("badge")
        self.head_badge.setVisible(False)
        head.addWidget(self.head_badge, 0, Qt.AlignVCenter)
        head.addStretch(1)
        self.head_prev = QPushButton("Previous")
        self.head_next = QPushButton("Next")
        self.head_save_next = QPushButton("Save and next")
        self.head_save_next.setObjectName("primary")
        self.head_save_next.setToolTip("Ctrl+Enter")
        self.head_prev.setToolTip("Page Up")
        self.head_next.setToolTip("Page Down")
        for b in (self.head_prev, self.head_next, self.head_save_next):
            b.setAutoDefault(False)
            b.setFocusPolicy(Qt.NoFocus)  # the keys keep working on the image and the caption box
            head.addWidget(b)
        self.head_prev.clicked.connect(lambda: self.step(-1))
        self.head_next.clicked.connect(lambda: self.step(1))
        self.head_save_next.clicked.connect(self.save_and_next)
        self.head.setVisible(False)
        self.head.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        lay = QVBoxLayout(self)
        lay.addWidget(self.head)
        lay.addWidget(self.splitter, 1)
        self.setTabOrder(self.view, self.edit)

        self.setMinimumSize(900, 600)
        w, h = 1200, 800
        if parent is not None:
            w, h = int(parent.width() * 0.8), int(parent.height() * 0.8)
        self.resize(max(900, w), max(600, h))
        self.splitter.setSizes([int(self.width() * 0.65), int(self.width() * 0.35)])

        self._sync_timer = QTimer(self, singleShot=True, interval=0)
        self._sync_timer.timeout.connect(self._sync)
        model.dataChanged.connect(self._data_changed)
        # typing is saved before its image goes off the list, while the row can still be found
        model.rowsAboutToBeRemoved.connect(self._rows_going, Qt.DirectConnection)
        model.modelAboutToBeReset.connect(self._reset_coming, Qt.DirectConnection)
        for sig in (proxy.rowsInserted, proxy.rowsRemoved, proxy.modelReset, proxy.layoutChanged):
            sig.connect(self._schedule_sync)

        n = proxy.rowCount()
        if n == 0:
            QTimer.singleShot(0, self.close)
            return
        self._show_row(max(0, min(start_proxy_row, n - 1)))
        self.view.setFocus()

    # -- where we are
    def _proxy_row(self):
        """The proxy row of the image shown now, or -1 when it is off the model or filtered out."""
        src = self.model.index_of.get(self.path)
        if src is None:
            return -1
        r = self.proxy.mapFromSource(self.model.index(src))
        return r.row() if r.isValid() else -1

    def _model_row(self):
        return self.model.index_of.get(self.path)

    def _path_at(self, prow):
        return self.proxy.index(prow, 0).data(PathRole)

    def _title(self):
        row = self._proxy_row()
        n = self.proxy.rowCount()
        name = os.path.basename(self.path) if self.path else ""
        self.setWindowTitle(f"Preview: {name} ({row + 1} of {n})" if row >= 0 else f"Preview: {name}")
        self.prev_btn.setEnabled(row > 0)
        self.next_btn.setEnabled(0 <= row < n - 1)
        self.head_title.setText(name)
        self.head_sub.setText(f"{row + 1} of {n}" if row >= 0 else "Not in the list the grid shows")
        self.head_prev.setEnabled(row > 0)
        self.head_next.setEnabled(0 <= row < n - 1)
        self.head_save_next.setEnabled(row >= 0)
        src = self._model_row()
        issues = self.model.items[src].get("issues") if src is not None else None
        self.head_badge.setVisible(bool(issues) and not self.head.isHidden())
        self.head_badge.setToolTip("\n".join(m for _, m in issues) if issues else "")

    def set_look(self, new):
        """The new look shows the header with Previous, Next and Save and next; the old one the buttons below."""
        self.head.setVisible(new)
        self.name.setVisible(not new)  # the header shows the file name
        self.prev_btn.setVisible(not new)
        self.next_btn.setVisible(not new)
        if self.path is not None:
            self._title()

    # -- showing an image
    def _show_row(self, prow):
        path = self._path_at(prow)
        if path is None:
            return
        self.last_row = prow
        self._show(path)

    def _show(self, path):
        self.path = path
        self.name.setText(f"<b>{html.escape(os.path.basename(path))}</b>")
        self.folder.setText(os.path.dirname(path))
        self.error.setVisible(False)
        self._load_image(path)
        self._load_text()
        self._title()
        self._read_ahead()

    # -- reading the next image ahead
    def _read_ahead(self):
        row = self._proxy_row()
        there = row + self._direction
        path = self._path_at(there) if row >= 0 and 0 <= there < self.proxy.rowCount() else None
        self._ahead_want = None if path is None or video.is_video(path) else path
        if self._ahead is not None and self._ahead[0] != self._ahead_want:
            self._ahead = None
        if self._ahead_want is not None and self._ahead is None and not self._ahead_busy:
            self._start_ahead(self._ahead_want)

    def _start_ahead(self, path):
        self._ahead_busy = True
        sig = self._ahead_sig

        def work():
            stamp, img = _stamp(path), QImage()
            try:
                reader = QImageReader(path)
                reader.setAutoTransform(True)
                size = reader.size()
                if size.isValid() and size.width() * size.height() <= AHEAD_PIXELS:
                    img = reader.read()
            finally:
                try:
                    sig.done.emit(path, stamp, img)
                except RuntimeError:  # the window is gone
                    pass

        threading.Thread(target=work, daemon=True).start()

    def _ahead_ready(self, path, stamp, img):
        self._ahead_busy = False
        if path != self._ahead_want:  # stepped on (or closed) meanwhile
            if self._ahead_want is not None:
                self._start_ahead(self._ahead_want)
        elif stamp is not None and not img.isNull():
            self._ahead = (path, stamp, img)

    def _take_ahead(self, path):
        """The image of `path` when it was read ahead and its file has not changed since, else None."""
        ahead, self._ahead = self._ahead, None
        return ahead[2] if ahead is not None and ahead[0] == path and ahead[1] == _stamp(path) else None

    def _stop_clip(self):
        """Stop cutting the frames of the clip shown before."""
        self._clip_gen += 1  # whatever is still on its way is stale
        self._clip_cancel.set()
        video.kill_all("preview")

    def _clip_settings(self):
        s = dict(DEFAULT_SETTINGS)
        if self.settings is not None:
            s.update(self.settings())
        return video.clamp_frames(s.get("video_frames", 4)), backend.clip_side(s)

    def _load_clip(self, path):
        """The frames the model will see, cut off the UI thread by the same code that feeds the request."""
        n, side = self._clip_settings()
        self.clip_note.setText(f"Video clip: the model is sent these {n} frame(s) in one request, in time order "
                               "(left to right, top to bottom). No playback.")
        self.clip_note.setVisible(True)
        self.view.set_message("Cutting frames…")
        cancel = self._clip_cancel = threading.Event()
        sig = self._frame_sig
        self._clip_gen += 1
        gen = self._clip_gen

        def work():
            try:
                imgs = [QImage.fromData(b) for b in video.extract_frames(path, n, side, cancel, tag="preview")]
                result = (imgs, "")
            except video.Cancelled:
                return
            except Exception as e:  # noqa: BLE001
                result = (None, str(e))
            try:
                sig.done.emit(path, result[0], result[1], gen)
            except RuntimeError:  # the window is gone
                pass

        threading.Thread(target=work, daemon=True).start()

    def _frames_ready(self, path, imgs, error, gen=None):
        if path != self.path or not video.is_video(path) or (gen is not None and gen != self._clip_gen):
            return  # another file is shown now, or this answer is from an earlier visit to the same one
        if imgs:
            self.view.set_frames(imgs)
        else:
            self.view.set_message(f"This clip can't be shown: {error or 'no picture could be read'}")

    def _load_image(self, path):
        self._stop_clip()
        self.clip_note.setVisible(False)
        self.view.set_image(None)
        if video.is_video(path):
            self._load_clip(path)
            return
        img = self._take_ahead(path)
        if img is not None:
            self.view.set_image(img)
            return
        reader = QImageReader(path)
        reader.setAutoTransform(True)
        img = reader.read()
        if img.isNull():
            self.view.set_message(f"This image can't be shown: {reader.errorString() or 'unreadable file'}")
        else:
            self.view.set_image(img)

    def _warn_colour(self):
        return "#f59e0b" if self.palette().base().color().lightness() < 128 else "#b45309"

    def _load_text(self, keep_typed=False):
        """Show the caption and the check's issues of the shown image. With keep_typed, typing stays."""
        row = self._model_row()
        if row is None:
            return
        it = self.model.items[row]
        notes = [m for _, m in it.get("issues", ())]
        self.issues.setText("\n".join(f"• {m}" for m in notes))
        self.issues.setStyleSheet(f"color: {self._warn_colour()};")
        self.issues.setVisible(bool(notes))
        if keep_typed and self.edit.document().isModified():
            return
        if self.edit.toPlainText() != it["caption"] or self.edit.document().isModified():
            self.edit.setPlainText(it["caption"])
            self.edit.moveCursor(QTextCursor.End)
        self.edit.document().setModified(False)

    def _data_changed(self, top, bottom, roles=()):
        if self.path is None:
            return
        row = self._model_row()
        if row is not None and top.row() <= row <= bottom.row():
            self._load_text(keep_typed=True)

    # -- saving
    def _show_error(self, msg):
        if self.on_error:
            self.on_error(msg)
        else:
            self.error.setText(msg)
            self.error.setStyleSheet("color: #ef4444;")
            self.error.setVisible(True)

    def _rows_going(self, parent, first, last):
        row = self._model_row()
        if row is not None and first <= row <= last:
            self.save_typed()

    def _reset_coming(self):
        self.save_typed()

    def save_typed(self, quiet=False):
        """Save what was typed (only that) through the model, like the grid's caption box. Returns False
        when the save failed: the typed text stays in the box and the error is shown (not with quiet)."""
        if self.path is None or not self.edit.document().isModified():
            return True
        row = self._model_row()
        if row is None:  # the image left the list and its text could not be saved before
            self.edit.document().setModified(False)
            return True
        text = self.edit.toPlainText()
        try:
            self.model.setData(self.model.index(row), text, Qt.EditRole)
        except RuntimeError as e:
            self.failed_text = text
            if not quiet:
                self._show_error(str(e))
            return False
        self.failed_text = None
        self.edit.document().setModified(False)
        self._load_text()  # the saved text, as the model tidied it
        return True

    # -- moving
    def step(self, delta):
        """Save typing, then show the next (delta 1) or previous (delta -1) image of the list."""
        row = self._proxy_row()
        if row < 0:
            self._sync()
            return
        target = row + delta
        if target < 0 or target >= self.proxy.rowCount():
            return
        target_path = self._path_at(target)
        if not self.save_typed():
            return  # stay here: the typed text is not lost
        if target_path in self.model.index_of:
            r = self.proxy.mapFromSource(self.model.index(self.model.index_of[target_path]))
            if r.isValid():
                self.last_row = r.row()
                self._direction = delta
                self._show(target_path)
                return
        self._sync()

    def save_and_next(self):
        if self.save_typed():
            self.step(1)

    def _sync(self):
        """The list changed: keep showing the image if it is still there, else move to the nearest one."""
        if self.path is None:
            return
        n = self.proxy.rowCount()
        row = self._proxy_row()
        if row >= 0:
            self.last_row = row
            self._title()
            return
        if not self.save_typed():  # filtered out but still on the list: keep what was typed
            return
        if n == 0:
            self.close()
            return
        self._show_row(max(0, min(self.last_row, n - 1)))

    # -- keys
    def eventFilter(self, obj, ev):
        if obj is self.edit and ev.type() == QEvent.KeyPress:
            k = ev.key()
            if k in (Qt.Key_PageDown, Qt.Key_PageUp) and not (ev.modifiers() & ~Qt.KeypadModifier):
                self.step(1 if k == Qt.Key_PageDown else -1)
                return True
            if k in (Qt.Key_Return, Qt.Key_Enter) and ev.modifiers() & Qt.ControlModifier:
                self.save_and_next()
                return True
        return super().eventFilter(obj, ev)

    def keyPressEvent(self, e):
        k = e.key()
        ctrl = bool(e.modifiers() & Qt.ControlModifier)
        if k in (Qt.Key_Return, Qt.Key_Enter) and ctrl:
            self.save_and_next()
        elif k in (Qt.Key_PageDown, Qt.Key_Right):
            self.step(1)
        elif k in (Qt.Key_PageUp, Qt.Key_Left):
            self.step(-1)
        elif k in (Qt.Key_Return, Qt.Key_Enter):
            e.accept()  # no default button: Enter does nothing
        else:
            super().keyPressEvent(e)  # Esc closes

    def done(self, result):
        again = self.failed_text is not None and self.failed_text == self.edit.toPlainText()
        if not self.save_typed(quiet=again):
            # The save failed: stay open with the text. Closing again with nothing new typed asks first.
            if not again or QMessageBox.question(
                    self, "Discard the typed caption?",
                    "The caption you typed could not be saved. Close without saving it?") != QMessageBox.Yes:
                return
            self.edit.document().setModified(False)
            self.model.forget_unsaved(self.path)  # or it would be back in the card's box, and saved from there
        self._stop_clip()
        self._ahead = self._ahead_want = None
        self.view.set_image(None)  # the main window keeps this object until the next preview, and the picture with it
        self._disconnect()
        super().done(result)

    def _schedule_sync(self, *args):
        self._sync_timer.start()

    def _disconnect(self):
        """Stop listening to the grid's models: the closed window is deleted, they live on."""
        for sig, slot in ((self.model.dataChanged, self._data_changed),
                          (self.model.rowsAboutToBeRemoved, self._rows_going),
                          (self.model.modelAboutToBeReset, self._reset_coming),
                          (self.proxy.rowsInserted, self._schedule_sync),
                          (self.proxy.rowsRemoved, self._schedule_sync),
                          (self.proxy.modelReset, self._schedule_sync),
                          (self.proxy.layoutChanged, self._schedule_sync)):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
