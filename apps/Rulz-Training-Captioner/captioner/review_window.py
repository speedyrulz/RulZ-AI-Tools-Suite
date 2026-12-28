"""Review changes: step through the captions a run or a bulk change wrote, one image at a time, and keep, revert or
edit each. Keep writes nothing. Every write goes through the window's host, which checks that the caption is still
what the window showed and puts it in a restore point, so nothing done here is lost."""
import difflib
import os
import re
import threading

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QImageReader, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (QApplication, QDialog, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit,
                               QProgressDialog, QPushButton, QSizePolicy, QSplitter, QTextEdit, QVBoxLayout,
                               QWidget)

from . import restore, theme, video
from .model import tidy
from .preview_window import ImageView
from .ui.new import style

LABEL = "review changes"  # the name of the undo step and of the restore point the writes make
PROGRESS_FROM = 300       # more captions than this: a progress box while they are read on opening
PROGRESS_EVERY = 25
CLIP_SIDE = 1280          # the long side of the one frame shown for a video clip
MARK_DELAY_MS = 150       # the marks in the NOW box follow the typing after this pause
KEPT, REVERTED = "kept", "reverted"
ERROR_CHARS = 200         # of a reason, and of one word in it, that are shown (the tooltip has all of it): the
WORD_CHARS = 40           # caption boxes need the room, and a label can't wrap a long path

HINT = ("Struck out: removed. Underlined: added.\n"
        "K: keep and next.  R: revert, again to undo that.  E: edit.  Left / Right or Page Up / Page Down: "
        "previous / next.  Ctrl+Enter in the box: save and next.  Esc: leave the box, or close.  Mouse wheel: zoom.")

_WORDS = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]")


def changed_words(before, now):
    """(the parts of `before` that are gone, the parts of `now` that are new), each a list of (start, end) character
    positions. Compared word by word: punctuation counts as a word, spaces and line breaks do not."""
    a = [(m.start(), m.end(), m.group()) for m in _WORDS.finditer(before)]
    b = [(m.start(), m.end(), m.group()) for m in _WORDS.finditer(now)]
    removed, added = [], []
    matcher = difflib.SequenceMatcher(None, [w[2] for w in a], [w[2] for w in b], autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if i2 > i1:
            removed.append((a[i1][0], a[i2 - 1][1]))
        if j2 > j1:
            added.append((b[j1][0], b[j2 - 1][1]))
    return removed, added


def _cut_middle(text, n, mark="…"):
    return text if len(text) <= n else f"{text[:(n - 1) // 2]}{mark}{text[-(n // 2):]}"


def _short(text, chars=ERROR_CHARS, word_chars=WORD_CHARS):
    """A reason that fits in a few lines, whatever file names and captions are in it."""
    return _cut_middle(" ".join(_cut_middle(word, word_chars) for word in text.split()), chars,
                       " … ")  # with spaces: the two ends are not one long word that can't wrap


def _qt_pos(text, i):
    """Character `i` of `text` as a position in a QTextDocument, which counts an emoji as two."""
    return len(text[:i].encode("utf-16-le", "surrogatepass")) // 2


class _Elided(QLabel):
    """A file name or folder on one line, shortened in the middle when it doesn't fit (the tooltip has all of it).
    A wrapping label clips a long one instead: there is no space in it to break at."""

    def __init__(self):
        super().__init__()
        self.full = ""
        self.setTextFormat(Qt.PlainText)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def set_full(self, text):
        self.full = text
        self.setToolTip(text)
        self._fit()

    def _fit(self):
        self.setText(self.fontMetrics().elidedText(self.full, Qt.ElideMiddle, max(0, self.width() - 2)))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()


class _PictureSignals(QObject):
    done = Signal(int, object, str)  # request number, QImage (or None), message for when there is none


class ReviewWindow(QDialog):
    """Steps through `changes` (restore.Change) whose caption still holds what was written, or has changed since.
    Those that are already as they were before, or whose image is gone, are only counted.

    `host.put(path, text, has_file, expect, expect_file, label)` does every write and returns "" or why not; `expect`
    is always the caption this window showed. A `host.put_done()`, when there is one, is called on closing."""

    def __init__(self, changes, title, host, parent=None):
        super().__init__(parent)
        self.host = host
        self.items = []
        self.index = 0
        self.base = ("", False)   # (caption, has a file) the NOW box was filled from: what a write expects to find
        self.seen = None          # what the file held when typed text was last refused
        self.failed_text = None   # typed text that could not be saved (a second close then asks first)
        self.showing_file = False  # the upper box shows what the file holds now instead of the caption before
        self.cancelled = False    # the reading on opening was cancelled: the window closes itself
        self.left_out = {restore.SAME: 0, restore.GONE: 0, restore.UNREADABLE: 0}
        self._finished = False
        self._reason = "", ""     # what the message is about, in full, and what the user can do
        self._gen = 0             # number of the latest picture asked for: older answers are ignored
        self._want = None         # (number, path) still to be read
        self._busy = False        # a thread is reading a picture
        self._clip_cancel = threading.Event()
        self._picture_sig = _PictureSignals()
        self._picture_sig.done.connect(self._picture_ready)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setSizeGripEnabled(True)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self._build(parent)
        self._read_states(changes, parent)
        if self.cancelled:
            QTimer.singleShot(0, self.reject)
            return
        self.hint_count.setText(self._count_text())
        if self.items:
            self._show(0)
        else:
            self._show_nothing()
        self.view.setFocus()

    # -- building
    def _build(self, parent):
        self.view = ImageView()
        self.name = _Elided()
        self.name.setTextInteractionFlags(Qt.TextSelectableByMouse)
        font = self.name.font()
        font.setBold(True)
        self.name.setFont(font)
        self.folder = _Elided()
        self.folder.setObjectName("hint")
        self.folder.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.position = QLabel()
        self.state_line = QLabel()
        self.state_line.setWordWrap(True)
        self.state_line.setTextFormat(Qt.PlainText)
        self.before_head = QLabel("BEFORE")
        self.before_head.setObjectName("section")
        self.now_head = QLabel("NOW")
        self.now_head.setObjectName("section")
        self.before = QPlainTextEdit()
        self.before.setReadOnly(True)
        self.before.setTabChangesFocus(True)
        self.before.setFocusPolicy(Qt.ClickFocus)
        self.before.installEventFilter(self)
        self.now = QPlainTextEdit()
        self.now.setTabChangesFocus(True)
        self.now.setFocusPolicy(Qt.StrongFocus)
        self.now.installEventFilter(self)
        self.now.textChanged.connect(self._typed)
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setTextFormat(Qt.PlainText)
        self.error.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.error.setVisible(False)
        self.progress = QLabel()
        self.hint_count = QLabel()
        self.hint_count.setObjectName("hint")
        self.hint_count.setWordWrap(True)
        hint = self.hint_keys = QLabel(HINT)
        hint.setObjectName("hint")
        hint.setWordWrap(True)

        self.prev_btn = QPushButton("Previous")
        self.keep_btn = QPushButton("Keep")
        self.keep_btn.setObjectName("primary")
        self.revert_btn = QPushButton("Revert")
        self.next_btn = QPushButton("Next")
        self.close_btn = QPushButton("Close")
        buttons = QHBoxLayout()
        for b in (self.prev_btn, self.keep_btn, self.revert_btn, self.next_btn, self.close_btn):
            b.setAutoDefault(False)
            b.setDefault(False)
            b.setFocusPolicy(Qt.NoFocus)  # arrow keys must reach the dialog, not move focus between buttons
            if b is self.close_btn:
                buttons.addStretch(1)
            buttons.addWidget(b)
        self.prev_btn.clicked.connect(lambda: self.step(-1))
        self.next_btn.clicked.connect(lambda: self.step(1))
        self.keep_btn.clicked.connect(self.keep)
        self.revert_btn.clicked.connect(self.revert)
        self.close_btn.clicked.connect(self.close)

        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(8, 0, 0, 0)
        sl.addWidget(self.name)
        sl.addWidget(self.folder)
        row = QHBoxLayout()
        row.addWidget(self.position)
        row.addStretch(1)
        row.addWidget(self.progress)
        sl.addLayout(row)
        sl.addWidget(self.state_line)
        sl.addWidget(self.before_head)
        sl.addWidget(self.before, 1)
        sl.addWidget(self.now_head)
        sl.addWidget(self.now, 1)
        sl.addWidget(self.error)
        sl.addWidget(self.hint_count)
        sl.addWidget(hint)
        sl.addLayout(buttons)
        # as wide as the buttons need at the largest page size too, with the longest text one of them gets
        self.revert_btn.setText("Undo revert")
        for b in (self.prev_btn, self.keep_btn, self.revert_btn, self.next_btn, self.close_btn):
            b.ensurePolished()
        side.setMinimumWidth(max(430, buttons.sizeHint().width() + 8))
        self.revert_btn.setText("Revert")

        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.addWidget(self.view)
        self.splitter.addWidget(side)
        self.splitter.setStretchFactor(0, 60)
        self.splitter.setStretchFactor(1, 40)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.splitterMoved.connect(self._fit_error)
        lay = QVBoxLayout(self)
        lay.addWidget(self.splitter, 1)
        self.setTabOrder(self.view, self.now)

        self._mark_timer = QTimer(self, singleShot=True, interval=MARK_DELAY_MS)
        self._mark_timer.timeout.connect(self._mark)

        self.setMinimumSize(900, 600)
        w, h = 1200, 800
        if parent is not None:
            top = parent.window()
            w, h = int(top.width() * 0.85), int(top.height() * 0.85)
        self.resize(max(1000, w), max(650, h))
        self.splitter.setSizes([int(self.width() * 0.6), int(self.width() * 0.4)])

    # -- reading what is on disk
    def _read_states(self, changes, parent):
        """Keep the changes there is something to do with, and count the others. Many captions take a while to read,
        so a progress box lets the window be seen to work and be cancelled."""
        changes = list(changes)
        box = None
        if len(changes) > PROGRESS_FROM:
            box = QProgressDialog(f"Reading {len(changes):,} captions…", "Cancel", 0, len(changes), parent)
            box.setWindowTitle(self.windowTitle())
            box.setWindowModality(Qt.ApplicationModal)
            box.setMinimumDuration(0)
            box.setAutoClose(False)
            box.setAutoReset(False)
            box.show()
        try:
            for n, change in enumerate(changes):
                if box is not None and n % PROGRESS_EVERY == 0:
                    box.setValue(n)
                    QApplication.processEvents()
                    if box.wasCanceled():
                        self.cancelled = True
                        self.items = []
                        return
                state = restore.state(change)[0]
                if state in self.left_out:
                    self.left_out[state] += 1
                else:
                    self.items.append({"change": change, "state": state, "mark": None, "edited": False,
                                       "undone": None})
        finally:
            if box is not None:
                box.close()
                box.deleteLater()

    def _count_text(self):
        n = len(self.items)
        parts = [f"{n:,} caption{'s' if n != 1 else ''} to go through."]
        same, gone, bad = (self.left_out[k] for k in (restore.SAME, restore.GONE, restore.UNREADABLE))
        if same:
            parts.append(f"{same:,} already as before: not shown.")
        if gone:
            parts.append(f"{gone:,} whose image is gone: not shown.")
        if bad:
            parts.append(f"{bad:,} that can't be read: not shown.")
        return " ".join(parts)

    # -- showing a caption
    def _show_nothing(self):
        self.view.set_message("Nothing to review: no caption here differs from how it was before.")
        self.name.set_full("Nothing to review")
        self.folder.set_full("")
        self.position.setText("0 of 0")
        self.now.setReadOnly(True)
        for b in (self.prev_btn, self.next_btn, self.keep_btn, self.revert_btn):
            b.setEnabled(False)
        self._show_progress()

    def _show(self, index):
        self.index = index
        item = self.items[index]
        path = item["change"].path
        self.name.set_full(os.path.basename(path))
        self.folder.set_full(os.path.dirname(path))
        self.position.setText(f"{index + 1:,} of {len(self.items):,}")
        self._error_visible(False)
        self.failed_text = self.seen = None
        self.prev_btn.setEnabled(index > 0)
        self.next_btn.setEnabled(index < len(self.items) - 1)
        self.keep_btn.setEnabled(True)
        self._load_picture(path)
        self._refresh()

    def _refresh(self):
        """Read the shown image's caption again and fill both boxes with it."""
        item = self.items[self.index]
        change = item["change"]
        state, text, exists = restore.state(change)
        self._set_state(item, state)
        self.base = (text, exists)
        unusable = state in (restore.GONE, restore.UNREADABLE)

        self.showing_file = False
        self.before_head.setText("BEFORE")
        self.now_head.setText("NOW")
        self.before.setPlaceholderText("The caption was empty" if change.had_file else "There was no caption file")
        self.before.setPlainText(change.before if change.had_file else "")
        if state == restore.UNREADABLE:
            empty = "The caption file can't be read"
        elif state == restore.GONE:
            empty = "The image is no longer there"
        else:
            empty = "The caption is empty" if exists else "There is no caption file. Type a caption here."
        self.now.setPlaceholderText(empty)
        self.now.blockSignals(True)
        self.now.setPlainText("" if unusable else text)
        self.now.moveCursor(QTextCursor.End)
        self.now.document().setModified(False)
        self.now.blockSignals(False)
        self.now.setReadOnly(unusable)
        self.revert_btn.setEnabled(not unusable)
        self.revert_btn.setText("Undo revert" if state == restore.SAME else "Revert")
        self._mark()
        self._show_state()
        self._show_progress()

    @staticmethod
    def _set_state(item, state):
        """What the caption file was found to hold. A revert that something else wrote over is no longer one."""
        item["state"] = state
        if item["mark"] == REVERTED and state in (restore.CHANGED, restore.OTHER):
            item["mark"] = item["undone"] = None

    def _show_file(self, text, exists):
        """Show what the file holds now in the upper box, in place of the caption before: typed text was refused
        because of it, and the user decides which of the two stays. A box scrolls, however long the caption is."""
        self.showing_file = True
        self.before_head.setText("IN THE FILE NOW")
        self.now_head.setText("TYPED, NOT SAVED")
        self.before.setPlaceholderText("The caption is empty now" if exists else "There is no caption file now")
        self.before.setPlainText(text)
        self._mark()

    def _show_state(self):
        if not self.items:
            return
        item = self.items[self.index]
        state, mark = item["state"], item["mark"]
        parts, warn = [], False
        if mark == KEPT:
            parts.append("Kept")
        elif mark == REVERTED:
            parts.append("Reverted: it is as it was before")
        if item["edited"]:
            parts.append("Edited here")
        if state == restore.OTHER and not item["edited"]:
            parts.append("Changed since the run")
            warn = True
        elif state == restore.SAME and mark != REVERTED:
            parts.append("As it was before")
        elif state == restore.GONE:
            parts.append("The image is no longer there")
            warn = True
        elif state == restore.UNREADABLE:
            parts.append("The caption file can't be read")
            warn = True
        if not parts:
            parts.append("Not reviewed yet")
        change = item["change"]
        if (state == restore.CHANGED and change.had_file and change.before != change.after
                and not any(changed_words(change.before, change.after))):
            parts.append("Only spaces or line breaks differ")
        self.state_line.setText(". ".join(parts))
        self.state_line.setStyleSheet(f"color: {self._colour('warn')}; font-weight: 600;" if warn else "")

    def _show_progress(self):
        kept = sum(i["mark"] == KEPT for i in self.items)
        reverted = sum(i["mark"] == REVERTED for i in self.items)
        self.progress.setText(f"{kept:,} kept, {reverted:,} reverted")

    # -- marking the changed words
    def _mode(self):
        return theme.DARK if self.palette().base().color().lightness() < 128 else theme.LIGHT

    def _colour(self, token):
        return style.qss(style.colors(self._mode())[token])

    def _typed(self):
        self._mark_timer.start()

    def _mark(self):
        """Mark the words that differ: struck out before, underlined now, each on a tint, so it never rests on
        colour alone."""
        if not self.items:
            return
        before, now = self.before.toPlainText(), self.now.toPlainText()
        if self.items[self.index]["state"] in (restore.GONE, restore.UNREADABLE):
            removed, added = [], []
        else:
            removed, added = changed_words(before, now)
        colours = style.colors(self._mode())
        for box, text, spans, token in ((self.before, before, removed, "danger-bg"), (self.now, now, added, "ok-bg")):
            marks = []
            for start, end in spans:
                fmt = QTextCharFormat()
                fmt.setBackground(style.qcolor(colours[token]))
                fmt.setForeground(self.palette().text().color())
                if box is self.before:
                    fmt.setFontStrikeOut(True)
                else:
                    fmt.setFontUnderline(True)
                sel = QTextEdit.ExtraSelection()
                sel.cursor = QTextCursor(box.document())
                sel.cursor.setPosition(_qt_pos(text, start))
                sel.cursor.setPosition(_qt_pos(text, end), QTextCursor.KeepAnchor)
                sel.format = fmt
                marks.append(sel)
            box.setExtraSelections(marks)

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() == QEvent.PaletteChange and hasattr(self, "_mark_timer"):  # dark and light switched meanwhile
            self._mark_timer.start()

    # -- the picture
    def _load_picture(self, path):
        """Read the picture (or one frame of a clip) off the UI thread. One thread at a time: stepping fast through
        big files only reads the one that is wanted when the thread is free."""
        self._gen += 1
        self._stop_clip()
        self.view.set_message("Loading…")
        self._want = (self._gen, path)
        if not self._busy:
            self._start_picture()

    def _stop_clip(self):
        self._clip_cancel.set()
        video.kill_all("review")

    def _start_picture(self):
        (gen, path), self._want = self._want, None
        self._busy = True
        cancel = self._clip_cancel = threading.Event()
        sig = self._picture_sig

        def work():
            img, message = None, ""
            try:
                if video.is_video(path):
                    message = "Video clip"
                    try:
                        img = QImage.fromData(video.extract_frames(path, 1, CLIP_SIDE, cancel, tag="review")[0])
                    except Exception:  # noqa: BLE001  (no ffmpeg, an unreadable clip: the message is shown)
                        pass
                else:
                    reader = QImageReader(path)
                    reader.setAutoTransform(True)
                    img = reader.read()
                    message = f"This image can't be shown: {reader.errorString() or 'unreadable file'}"
            finally:
                try:
                    sig.done.emit(gen, img, message)
                except RuntimeError:  # the window is gone
                    pass

        threading.Thread(target=work, daemon=True).start()

    def _picture_ready(self, gen, img, message):
        self._busy = False
        if self._want is not None:
            self._start_picture()
        if gen != self._gen:  # stepped on (or closed) meanwhile
            return
        if img is not None and not img.isNull():
            self.view.set_image(img)
        else:
            self.view.set_message(message or "This image can't be shown")

    def loading_picture(self):
        return self._busy

    # -- writing
    def _error_visible(self, on):
        """The message takes the place of the hints: in a small window there is no room for both."""
        self.error.setVisible(on)
        self.hint_count.setVisible(not on)
        self.hint_keys.setVisible(not on)

    def _show_error(self, why, then=""):
        """Show `why`, shortened when it is long, and under it `then`: what the user can do."""
        self._reason = why, then
        self.error.setToolTip(why)
        self.error.setStyleSheet(f"color: {self._colour('danger')};")
        self._error_visible(True)
        self._fit_error()

    def _fit_error(self):
        """Shorten the reason until the message is not cut off: how much room it gets depends on the font, the page
        size and the window."""
        if self.error.isHidden():
            return
        why, then = self._reason
        self.error.ensurePolished()
        self.error.parentWidget().layout().activate()  # the message has just taken the hints' place
        width, word = self.error.fontMetrics().horizontalAdvance, WORD_CHARS  # one word can't wrap
        while word > 8 and max(map(width, _short(why, word_chars=word).split()), default=0) > self.error.width():
            word -= 2
        for chars in range(ERROR_CHARS, 0, -20):
            self.error.setText(_short(why, chars, word) + (f"\n{then}" if then else ""))
            self.error.parentWidget().layout().activate()
            if not self.isVisible() or self.error.heightForWidth(self.error.width()) <= self.error.height():
                break

    def resizeEvent(self, e):
        super().resizeEvent(e)
        QTimer.singleShot(0, self, self._fit_error)

    def save_typed(self, explicit=False, quiet=False):
        """Save what was typed in NOW. False when it could not be saved: the text stays in the box and the reason is
        shown (not with quiet). A file that changed meanwhile is only written over when the user asks to save again
        (explicit: Ctrl+Enter) after having been shown what it holds; stepping and closing never do."""
        if not self.items or not self.now.document().isModified():
            return True
        item = self.items[self.index]
        change = item["change"]
        text = tidy(self.now.toPlainText())
        if explicit and self.failed_text is not None and self.seen is not None:
            self.base = self.seen
        expect, expect_file = self.base
        if text == tidy(expect) and (expect_file or not text):  # typed and then put back as it was
            self.now.document().setModified(False)
            self.failed_text = self.seen = None
            self._error_visible(False)
            if self.showing_file:
                self._refresh()
            return True
        why = self.host.put(change.path, text, True, expect, expect_file, LABEL)
        if why:
            state, current, exists = restore.state(change)
            self._set_state(item, state)
            self.failed_text = self.now.toPlainText()
            if not quiet:
                then = ""
                if state not in (restore.GONE, restore.UNREADABLE) and (current, exists) != (expect, expect_file):
                    self.seen = (current, exists)  # what the user is shown, and so what Ctrl+Enter may replace
                    self._show_file(current, exists)
                    then = "The upper box shows what the file holds now. Ctrl+Enter saves what you typed in its place."
                self._show_error(f"Not saved: {why}", then)
                self._show_state()
                self._show_progress()
            return False
        self.failed_text = self.seen = None
        self._error_visible(False)
        item.update(edited=True, mark=None, undone=None)
        self._refresh()
        return True

    def keep(self):
        """Keep the caption as it is (nothing is written) and go to the next one."""
        if not self.items or not self.save_typed():
            return
        item = self.items[self.index]
        if item["mark"] != REVERTED and item["state"] not in (restore.GONE, restore.UNREADABLE):
            item["mark"] = KEPT
        if self.index < len(self.items) - 1:
            self._show(self.index + 1)
        else:
            self._show_state()
            self._show_progress()

    def revert(self):
        """Put back the caption as it was before. When it is already so, put back what the revert replaced."""
        if not self.items or not self.save_typed():
            return
        item = self.items[self.index]
        change = item["change"]
        if item["state"] in (restore.GONE, restore.UNREADABLE):
            return
        undoing = item["state"] == restore.SAME
        if undoing:
            text, has_file = item["undone"] or (change.after, change.has_file)
        else:
            text, has_file = change.before, change.had_file
        expect, expect_file = self.base
        why = self.host.put(change.path, text, has_file, expect, expect_file, LABEL)
        if why:
            self._refresh()
            self._show_error(why)
            return
        self._error_visible(False)
        item["mark"] = None if undoing else REVERTED
        item["undone"] = None if undoing else (expect, expect_file)
        self._refresh()

    # -- moving
    def step(self, delta):
        """Save typing, then show the next (delta 1) or previous (delta -1) caption."""
        target = self.index + delta
        if not 0 <= target < len(self.items) or not self.save_typed():
            return
        self._show(target)

    def save_and_next(self):
        if self.save_typed(explicit=True):
            self.step(1)

    # -- keys
    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.KeyPress and obj in (getattr(self, "now", None), getattr(self, "before", None)):
            k = ev.key()
            plain = not (ev.modifiers() & ~Qt.KeypadModifier)
            if k in (Qt.Key_PageDown, Qt.Key_PageUp) and plain:
                self.step(1 if k == Qt.Key_PageDown else -1)
                return True
            if obj is self.now:
                if k in (Qt.Key_Return, Qt.Key_Enter) and ev.modifiers() & Qt.ControlModifier:
                    self.save_and_next()
                    return True
                if k == Qt.Key_Escape and plain:
                    self.view.setFocus()
                    return True
            elif plain and k in (Qt.Key_K, Qt.Key_R, Qt.Key_E, Qt.Key_Left, Qt.Key_Right):
                self.keyPressEvent(ev)  # the read-only box takes no letters of its own
                return True
        return super().eventFilter(obj, ev)

    def keyPressEvent(self, e):
        k = e.key()
        plain = not (e.modifiers() & ~Qt.KeypadModifier)
        typing = self.now.hasFocus() and not self.now.isReadOnly()
        if k in (Qt.Key_Return, Qt.Key_Enter):
            if e.modifiers() & Qt.ControlModifier:
                self.save_and_next()
            e.accept()  # no default button: Enter does nothing
        elif plain and not typing and k in (Qt.Key_K, Qt.Key_R):
            if not e.isAutoRepeat():  # a key held down must not keep or revert caption after caption
                self.keep() if k == Qt.Key_K else self.revert()
        elif plain and not typing and k == Qt.Key_E:
            if self.items:
                self.now.setFocus()
                self.now.moveCursor(QTextCursor.End)
        elif k in (Qt.Key_PageDown, Qt.Key_Right):
            self.step(1)
        elif k in (Qt.Key_PageUp, Qt.Key_Left):
            self.step(-1)
        else:
            if not self.view.zoom_key(e):  # Ctrl+0 / plus / minus, from the caption boxes too
                super().keyPressEvent(e)  # Esc closes

    # -- closing
    def done(self, result):
        if not self._finished:
            again = self.failed_text is not None and self.failed_text == self.now.toPlainText()
            if not self.save_typed(quiet=again):
                # The save failed: stay open with the text. Closing again with nothing new typed asks first.
                if not again or QMessageBox.question(
                        self, "Discard the typed caption?",
                        "The caption you typed could not be saved. Close without saving it?",
                        QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                    return
            self._finished = True
            self.now.document().setModified(False)
            self._gen += 1
            self._want = None
            self._stop_clip()
            self._mark_timer.stop()
            self.view.set_image(None)
            finish = getattr(self.host, "put_done", None)
            if finish is not None:
                finish()
        super().done(result)
