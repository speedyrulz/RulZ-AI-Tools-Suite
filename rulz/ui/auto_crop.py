"""Auto crop: find what you type with SAM 3.1, preview the mask and crop, then crop and save the pictures. The crop box
can also be set by hand (crop_view.py): such a picture is never searched, and without words only those are cropped, so
the AI doesn't have to be there. With "Each match separately" every match gets a box and a file of its own
(../matchset.py, each_crop.py).

The found crop follows the RulZ Mask Intelligent Crop node (see ..crop). Optionally the clean-up settings are
applied first, so one press cleans and crops every selected picture.
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QRectF, QRunnable, QSize, QThread, QThreadPool, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel,
    QLineEdit, QListView, QListWidget, QListWidgetItem, QMessageBox, QProgressBar, QProgressDialog, QPushButton,
    QScrollArea, QSizePolicy, QSpinBox, QStyledItemDelegate, QStyleOptionViewItem, QVBoxLayout, QWidget,
)

from .. import ai_jpeg, ai_mask, batch, config, imageio, remove
from ..batch import FindSettings, Found  # noqa: F401 - also imported from here
from ..crop import ASPECT_LIMITS, CropSettings, crop_box
from ..filters import ADJUSTMENTS, BEST, is_noop
from ..handbox import HandBox, outside_shape, whole_axes
from ..matches import LIMIT
from ..matchset import SMALLEST, Limits, MatchSet, Tile, changed_key, left_out_text as not_counted_text, step
from . import theme
from .ai_setup import ensure_crop_ready, ensure_ready, ensure_remove_ready
from .cards import fill_tip
from .controls import hide_bar_text, percent_text
from .crop_view import OVERLAY_MAX_SIDE, MaskPreview  # noqa: F401 - the first is read here by the tests
from .each_crop import CropEach, EachJob, closing_text, confirm_names, nothing_text, plan_names
from .naming import saved_as_png
from .receive import plural
from .remember import dropped_text
from .saving import FileTypesBox, confirm_replace, left_out_text
from .theme import C
from .workers import (CHANGED, ImageItem, load_filled, make_emitter, output_paths, plan_captions, problem_list,
                      without_traceback)

SETTINGS_KEY = "autocrop/settings"
DIR_KEY = "autocrop/last_dir"
DISPLAY_MAX_SIDE = 1600
DISPLAY_KEPT = 12  # full previews kept for going back; older ones are loaded again when shown
ICON_SIDE = 96
UNDO_STEPS = 100  # changes of a picture's box that can be gone back on
ICON_TICK_SECONDS = 0.02  # most one pass of the timer spends on strip icons
ALL, BEST_ONLY, EACH = range(3)  # the entries of Matches
AT_MOST_MAX, SMALLEST_MAX = 200, 4096  # SAM never gives more than 200 matches
NOT_FILLED_TIP = "This icon still shows what you painted over with the Remove brush. The crop won't."
REFERENCES = {"crop": "The final crop", "mask": "The found area", "image": "The whole picture"}


def _display(img: np.ndarray) -> QImage:
    # a QImage, not a QPixmap: this runs on a worker thread
    return imageio.to_qimage(imageio.shrink(img, DISPLAY_MAX_SIDE))


# ---- background work --------------------------------------------------------------
class FindAll(QThread):
    """Loads each picture and finds the prompt in it, current one first."""

    # item, Found (with `each`: (Found, MatchSet)) or Exception, QImage or None
    found = Signal(object, object, object)
    finished_all = Signal()

    def __init__(self, items: list[ImageItem], find: FindSettings, each: bool = False):
        super().__init__()
        self.items, self.find, self.each = items, find, each
        # Work out the boxes of these matches and of the ones found here with these (Limits, CropSettings), for a crop
        # that follows: for thousands of pictures that takes seconds, in which the window would hang.
        self.sets: list[MatchSet] = []
        self.plan: tuple | None = None
        self.at = 0, ""  # what it is at: index, file name ("": the boxes). Looked at by _follow()
        self._cancel = False
        self.release_after = False  # set when its screen closed without waiting for it: let SAM go at the end

    @property
    def stopped(self) -> bool:
        return self._cancel

    def cancel(self):
        self._cancel = True

    def run(self):
        for i, it in enumerate(self.items):
            if self._cancel:
                break
            if it.box is not None:  # set by hand since this search began
                continue
            self.at = i, it.path.name
            try:
                edit = it.remove_edit()
                if edit is None:
                    # SAM works at 1008 px and the screen shows 1600, so a big JPEG is decoded at 1/2-1/8 size:
                    # about half the time of a full decode for a 24 MP photo
                    img, size = imageio.load_sized(it.path, DISPLAY_MAX_SIDE)
                else:  # what is cropped has these filled, so that is searched. When it can't be, nothing is
                    img = load_filled(it, edit, lambda: self._cancel)
                    img, size = imageio.shrink(img, DISPLAY_MAX_SIDE), img.shape[:2]
                if self._cancel:  # don't load SAM again for a screen that has closed meanwhile
                    break
                if self.each:
                    mask, hits = ai_mask.find_each(img, self.find.prompt, self.find.confidence,
                                                   self.find.mask_threshold)
                    matches = MatchSet(hits, mask.shape[:2], size)
                    if self.plan is not None:
                        self.sets.append(matches)
                    self.found.emit(it, (Found.of(mask, matches.scores, size), matches), _display(img))
                else:
                    mask, scores = ai_mask.find(img, self.find.prompt, self.find.confidence,
                                                self.find.mask_threshold, self.find.best_only)
                    self.found.emit(it, Found.of(mask, scores, size), _display(img))
            except ai_jpeg.Cancelled:
                break
            except Exception as e:  # noqa: BLE001 - shown for that picture
                self.found.emit(it, without_traceback(e), None)
            img = mask = None  # not held while the next picture is decoded
        if self.plan is not None:
            self.at = len(self.items), ""
            for matches in self.sets:
                if self._cancel:
                    break
                matches.tiles(*self.plan)  # it keeps them
        # Not if Auto crop was opened again meanwhile: release() isn't tied to one screen, and the new one
        # would lose the SAM it just loaded (another load of up to half a minute).
        if self.release_after and _open_screens == 0:
            ai_mask.release()
        self.finished_all.emit()


# Searches and cancelled crops still finishing after their screen closed (AutoCropDialog.done doesn't wait for
# them); kept here so they aren't freed while running, and waited for when the app closes.
_finishing: list[QThread] = []
_open_screens = 0  # Auto crop screens open now
_still_loading: list = []  # emitters of closed screens whose last preview was loading: never freed on its thread


def finish_searches() -> None:
    """Stop and wait for the searches and crops left running by closed Auto crop screens (the app is closing)."""
    for t in _finishing:
        t.cancel()
        t.wait()
    _finishing.clear()


class _DisplayLoad(QRunnable):
    """Loads a picture's preview, also again after it was let go to save memory. Emits (item, (QImage, the full
    picture's (height, width), whether its Remove strokes are filled)), or None in place of these. Filling them can take
    long: `stop`, an Event, ends it with Cancelled instead. When it can't be done, the item has the reason."""

    def __init__(self, item: ImageItem, emitter, stop: threading.Event):
        super().__init__()
        self.item, self.emitter, self.stop = item, emitter, stop

    def run(self):
        item, emitter, stop = self.item, self.emitter, self.stop
        self.item = self.emitter = None  # PySide6 may never free this job (see workers.RenderThumb)
        edit, img = item.remove_edit(), None
        try:
            if edit is not None:
                try:
                    img = load_filled(item, edit, stop.is_set)
                except ai_jpeg.Cancelled:
                    raise
                except Exception as e:  # noqa: BLE001 - the original is shown then, and the note says why
                    item.not_filled(edit, e)
            filled = img is not None
            img, size = (img, img.shape[:2]) if filled else imageio.load_sized(item.path, DISPLAY_MAX_SIDE)
            result = _display(img), size, filled
            del img
        except ai_jpeg.Cancelled as e:
            result = without_traceback(e)
        except Exception:  # noqa: BLE001 - the thumbnail stays up
            result = None
        emitter.done.emit(item, result)


class CropAll(QThread):
    progress = Signal(int, str)  # index, file name
    finished_all = Signal(int, list, list)  # saved count, [names with nothing found], [(name, error)]

    def __init__(self, jobs: list[tuple[ImageItem, Path, dict | None, Found | None]], find: FindSettings,
                 crop: CropSettings, mode: str, captions: batch.Captions | None = None):
        super().__init__()
        self.captions = captions or batch.Captions()
        self.jobs = jobs  # (item, destination, clean-up settings or None, mask already found or None)
        self.find, self.crop, self.mode = find, crop, mode
        self.as_png: set[Path] | None = None  # as in SaveAll
        self._cancel = False
        self.release_after = False  # as in FindAll
        self.masks: dict[int, Found] = {}  # id(item) -> what was found for the jobs that came without a mask
        self.boxes = {id(job[0]): job[0].box for job in jobs}  # set by hand, or None
        self.misfits: list[ImageItem] = []  # those whose box was made on another size of the picture

    def cancel(self):
        self._cancel = True

    def run(self):
        saved, empty, errors = 0, [], []
        imageio.sweep_parts(dst for _, dst, _, _ in self.jobs)  # what a save killed mid-way left
        for i, (it, dst, cleanup, found) in enumerate(self.jobs):
            if self._cancel:
                break
            self.progress.emit(i, it.path.name)
            try:
                # Read once, for the picture, its color profile and camera details; passed straight in, so crop_one
                # can let the bytes go when it is done with them.
                if batch.crop_one(imageio.read(it.path), it.path.name, dst, self.find, self.crop, self.mode, cleanup,
                                  it.shadow_edit(), found, lambda: self._cancel,
                                  lambda f, key=id(it): self.masks.__setitem__(key, f),
                                  None if self.as_png is None else dst in self.as_png, self.boxes[id(it)],
                                  it.remove_edit()):
                    saved += 1
                    if problem := self.captions.carry(dst):
                        errors.append((it.path.name, problem))
                else:
                    empty.append(it.path.name)
            except ai_jpeg.Cancelled:  # stopped mid-picture (Best quality): not written, and not a problem to list
                break
            except Exception as e:  # noqa: BLE001
                errors.append((it.path.name, batch.problem_text(e)))
                if isinstance(e, batch.BoxMisfit):
                    self.misfits.append(it)
        if self.release_after:
            ai_jpeg.release()
            remove.release()
            if _open_screens == 0:
                ai_mask.release()
        self.progress.emit(len(self.jobs), "")
        self.finished_all.emit(saved, empty, errors)


# ---- dialog -----------------------------------------------------------------------
def _number(lo: float, hi: float, step: float, decimals: int, suffix: str = "") -> QDoubleSpinBox:
    box = QDoubleSpinBox(minimum=lo, maximum=hi, singleStep=step, decimals=decimals, suffix=suffix)
    box.setKeyboardTracking(False)
    box.setButtonSymbols(QDoubleSpinBox.NoButtons)  # type, scroll or use the arrow keys
    return box


def _stored_number(value, default: float) -> float:
    """A number from the saved settings; the default when it is damaged (text, a list, nan...)."""
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):  # a whole number of hundreds of digits overflows
        return default
    return v if math.isfinite(v) else default


@dataclass
class _Asked:
    """What a crop is made of, as it was when the user pressed Crop."""

    find: FindSettings
    items: list[ImageItem]
    boxes: dict[int, HandBox | None]  # id(item) -> the box set by hand
    skipped: int  # pictures without a box, when no words were typed
    cleanup: bool
    out_dir: Path


class _StripDelegate(QStyledItemDelegate):
    """Every picture gets the same square room, also before its icon is made: the names stand on one line, and an item
    is as big from the start as with its icon."""

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        option.decorationSize = QSize(ICON_SIDE, ICON_SIDE)
        option.features |= QStyleOptionViewItem.HasDecoration


class AutoCropDialog(QDialog):
    boxChanged = Signal(object)  # the picture whose crop box was set, changed or removed

    def __init__(self, items: list[ImageItem], globals_: dict[str, int], mode: str, parent=None,
                 library: list[ImageItem] | None = None, left_out: int = 0):
        super().__init__(parent)
        self.setWindowTitle(f"Auto crop - {len(items)} picture{'s' * (len(items) != 1)}")
        self.resize(1240, 820)
        self.items, self.globals, self.mode = items, globals_, mode
        # every picture in the list, selected or not: a crop is never written over any of them
        self.library = library if library is not None else items
        self.left_out = left_out  # pictures asked for that aren't among `items`: their files aren't there now
        self.cropped = False  # a crop has saved something
        self._open = False  # counted in _open_screens only once nothing below can fail (see the end of __init__)
        # Remove strokes are changed in the editor only, which can't be open beside this screen: whatever was found here
        # was found in the picture with the strokes it has now, filled as they are for the crop.
        self._found: dict[int, Found | Exception] = {}  # id(item) -> result for self._found_for
        self._found_for: FindSettings | None = None
        # The same for "Each match separately", with what the user made of the matches. It stays while another choice of
        # Matches is looked at, also with "Best match only", for which _found is another one.
        self._each: dict[int, MatchSet | Exception] = {}
        self._each_for: FindSettings | None = None
        self._selected: int | None = None  # the key of the match that is selected on the picture shown
        self._pix: OrderedDict[int, QPixmap] = OrderedDict()  # id(item) -> preview, last shown last
        self._loading: set[int] = set()
        # The one whose Remove strokes are being filled for its preview, and what stops that. Apart from the others,
        # which don't wait for it
        self._filling: tuple[ImageItem, threading.Event] | None = None
        self._unfilled: set[int] = set()  # id(item) of those whose preview in _pix shows the strokes unfilled
        self._unreadable: set[int] = set()  # id(item) of those whose preview could not be loaded
        # id(item) -> the boxes it had before, None for the found one, or (MatchSet, the Choices it had before)
        self._history: dict[int, deque] = {}
        self._rows = {id(it): row for row, it in enumerate(items)}
        self._emitter = make_emitter()  # not the screen's own: a preview can still be loading when it closes
        self._emitter.done.connect(self._on_display)
        self._finder: FindAll | None = None
        self._cropper: CropAll | None = None
        self._starting = ""  # note shown while SAM loads for a Preview
        self._preview_wanted = False  # Preview asked for while a search was still ending
        self._following: tuple[QProgressDialog, QTimer, QThread] | None = None  # see _follow
        self._shown: tuple | None = None  # (item, result, picture kind) of what the preview now holds

        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(16)
        lay.addWidget(self._build_settings())
        right = QVBoxLayout()
        right.setSpacing(10)
        self.panel = QFrame(objectName="PreviewPanel")
        pl = QVBoxLayout(self.panel)
        pl.setContentsMargins(4, 4, 4, 4)
        self.preview = MaskPreview()
        pl.addWidget(self.preview)
        right.addWidget(self.panel, 1)
        right.addLayout(self._build_box_row())
        self.strip = QListWidget()
        self.strip.setAccessibleName("Pictures")
        self.strip.setViewMode(QListView.IconMode)
        self.strip.setFlow(QListView.LeftToRight)
        self.strip.setWrapping(False)
        self.strip.setMovement(QListView.Static)
        self.strip.setIconSize(QPixmap(ICON_SIDE, ICON_SIDE).size())
        self.strip.setHorizontalScrollMode(QListView.ScrollPerPixel)
        self.strip.setItemDelegate(_StripDelegate(self.strip))
        cell = self._strip_cell()
        margin = cell.width() - ICON_SIDE
        text_width = self.strip.fontMetrics().horizontalAdvance
        for it in items:  # the icons come from a timer below: thousands of them held the screen back for seconds
            li = QListWidgetItem(it.path.name)
            li.setToolTip(self._strip_tip(it))
            # what _StripDelegate would give, worked out here: asking it for thousands of items is slower
            li.setSizeHint(QSize(max(ICON_SIDE, text_width(it.path.name)) + margin, cell.height()))
            self.strip.addItem(li)
        bar = self.strip.horizontalScrollBar()
        self.strip.setFixedHeight(cell.height() + bar.sizeHint().height() + 2 * self.strip.frameWidth())
        self.strip.currentRowChanged.connect(self._row_changed)
        self.strip.setVisible(len(items) > 1)
        right.addWidget(self.strip)
        lay.addLayout(right, 1)

        self._load_settings()
        self._icon_rows = list(range(len(items)))  # rows still without an icon, or with an old one
        self.strip.setCurrentRow(0)
        self._update_buttons()
        self.prompt.setFocus()  # what to find is the first thing typed here
        self._icon_timer = QTimer(self)
        self._icon_timer.timeout.connect(self._make_icons)
        self._icon_timer.start(1)
        global _open_screens
        _open_screens += 1
        self._open = True
        self._show_current()  # its preview is loaded only now: nothing would wait for it if something above failed

    # ---- strip icons -----------------------------------------------------------
    def _strip_cell(self) -> QSize:
        """What the style gives an item with a short name, in the strip's font."""
        self.strip.ensurePolished()
        self.strip.addItem(QListWidgetItem("a"))
        cell = self.strip.sizeHintForIndex(self.strip.model().index(0, 0))
        self.strip.clear()
        return cell

    def _make_icons(self):
        """Build icons for a short while, the pictures on screen first. A picture whose thumbnail isn't loaded
        yet is tried again on a later pass (slowly, when that is all that is left)."""
        if not self._icon_rows:
            self._icon_timer.stop()
            return
        view = self.strip.viewport()
        first = self.strip.indexAt(QPoint(2, view.height() // 2)).row()
        last = self.strip.indexAt(QPoint(max(2, view.width() - 3), view.height() // 2)).row()
        if first >= 0 and last < first:  # the right end is past the last picture
            last = len(self.items) - 1
        seen = set(range(first, last + 1)) if first >= 0 else set()
        order = [r for r in self._icon_rows if r in seen] + [r for r in self._icon_rows if r not in seen]
        deadline = time.perf_counter() + ICON_TICK_SECONDS
        built, waiting = 0, []
        for n, row in enumerate(order):
            if n and time.perf_counter() >= deadline:  # also when nothing could be built: the rest waits
                waiting.extend(order[n:])
                break
            it = self.items[row]
            thumb = it.shown_thumb()
            if thumb is None:
                if it.error is None and not it.removed:  # one that couldn't be read never gets a thumbnail
                    waiting.append(row)
                continue
            pix = QPixmap.fromImage(imageio.to_qimage(imageio.shrink(thumb, ICON_SIDE)))
            self.strip.item(row).setIcon(self._with_box_mark(pix) if it.box is not None else pix)
            built += 1
        self._icon_rows = waiting
        if not waiting:
            self._icon_timer.stop()
        else:
            self._icon_timer.setInterval(1 if built else 300)

    @staticmethod
    def _with_box_mark(pix: QPixmap) -> QPixmap:
        """The icon of a picture whose box is set by hand: a small red tile with the crop sign in its corner."""
        side = min(20, pix.width(), pix.height())
        r = QRectF(pix.width() - side, pix.height() - side, side, side)
        p = QPainter(pix)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(C["accent"]))
        p.drawRoundedRect(r, 4, 4)
        if side == 20:
            p.drawPixmap(r.topLeft() + QPoint(3, 3), theme.icon_pixmap("crop", C["on_accent"], 14))
        p.end()
        return pix

    # ---- the row under the picture -----------------------------------------------
    def _build_box_row(self) -> QVBoxLayout:
        self.draw_btn = QPushButton("Draw new box", checkable=True, clicked=self._draw_clicked)
        self.draw_btn.setToolTip("Draw another box over this one. Dragging outside the box does the same.")
        self.back_btn = QPushButton("Back to found box", clicked=lambda: self._back())
        self.back_btn.setMinimumWidth(self.back_btn.sizeHint().width())  # its longest text (see _update_box_row)
        self.back_btn.setToolTip("Give up the box you set for this picture (Delete). Ctrl+Z brings it back.")
        self.leave_btn = QPushButton("Take back", clicked=self._toggle)
        self.leave_btn.setMinimumWidth(self.leave_btn.sizeHint().width())
        self.leave_btn.setToolTip("Leave the selected match out, or take it back (Space, or click it again)")
        self.near_box = QCheckBox("Keep near-duplicates", clicked=self._near_clicked)
        self.near_box.setToolTip("For this picture: matches that nearly cover each other are taken for the same thing "
                                 "found twice, and only the surest is kept. Tick this if they are not the same.")
        self.near_box.setFocusPolicy(Qt.TabFocus)
        self.note = QLabel(objectName="Note", wordWrap=True)
        self.note.setProperty("warn", False)
        self.note.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)  # a long text never widens the window
        self.note.setMinimumHeight(2 * self.note.fontMetrics().lineSpacing())  # or the picture would jump
        row = QHBoxLayout()
        row.setSpacing(8)
        for b in (self.draw_btn, self.leave_btn, self.back_btn):
            b.setFocusPolicy(Qt.TabFocus)  # a click leaves the keys with the picture
            b.setAutoDefault(False)  # Enter is Preview's
            row.addWidget(b)
        row.addWidget(self.near_box)
        row.addStretch(1)
        both = QVBoxLayout()
        both.setSpacing(6)
        both.addLayout(row)
        both.addWidget(self.note)  # beside the buttons it had no room in a small window, and grew over the picture
        self.preview.changed.connect(self._on_box)
        self.preview.moving.connect(self._on_moving)
        self.preview.undo.connect(self._undo)
        self.preview.back.connect(self._back)
        self.preview.draw_mode.connect(self._on_draw_mode)
        self.preview.focused.connect(self._on_focus)
        self.preview.adjusted.connect(self._on_match_box)
        self.preview.picked.connect(self._select)
        self.preview.toggled.connect(self._toggle)
        self.preview.stepped.connect(self._step)
        return both

    def _fit_note(self):
        """Room for the whole note, which a wide font breaks into three lines: the picture would lose it otherwise."""
        self.note.setMinimumHeight(max(2 * self.note.fontMetrics().lineSpacing(),
                                       self.note.heightForWidth(self.note.width())))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit_note()

    # ---- settings panel --------------------------------------------------------
    def _build_settings(self) -> QWidget:
        scroll = QScrollArea(widgetResizable=True, frameShape=QFrame.NoFrame)
        scroll.setFixedWidth(400)
        scroll.setFocusPolicy(Qt.NoFocus)  # nothing would show it has the keys; Tab to a field scrolls to it
        body = QWidget()
        v = QVBoxLayout(body)
        v.setContentsMargins(0, 0, 8, 0)
        v.setSpacing(6)

        v.addWidget(QLabel("What to crop", objectName="Section"))
        self.prompt = QLineEdit(placeholderText="e.g. face, dog, red car")
        self.prompt.setAccessibleName("What to crop")
        self.prompt.setToolTip("Describe what to find, in a few words. Every picture is cropped to it, except "
                               "those with a box you set yourself.")
        self.prompt.textChanged.connect(self._find_changed)
        self.prompt.returnPressed.connect(self._preview)
        v.addWidget(self.prompt)

        v.addWidget(QLabel("Finding it (SAM 3.1)", objectName="Section"))
        find = QFormLayout()
        find.setHorizontalSpacing(12)
        self.matches = QComboBox()
        self.matches.addItems(["All matches", "Best match only", "Each match separately"])
        self.matches.setToolTip("All matches: the crop covers every match (e.g. every face).\n"
                                "Best match only: just the most confident one.\n"
                                "Each match separately: a crop of its own for every match.")
        self.at_most = QSpinBox(minimum=1, maximum=AT_MOST_MAX)
        self.at_most.setToolTip("The most crops made from one picture. When it has more matches, the surest are kept.")
        self.smallest = QSpinBox(minimum=0, maximum=SMALLEST_MAX, suffix=" px")
        self.smallest.setSpecialValueText("Off")
        self.smallest.setToolTip("Leave out matches whose shorter side has fewer pixels than this in your picture. "
                                 "What was found counts, without the padding. 0 = off.")
        for w in (self.at_most, self.smallest):
            w.setKeyboardTracking(False)
            w.setButtonSymbols(QSpinBox.NoButtons)
            w.valueChanged.connect(self._limits_changed)
        self.confidence = _number(0.05, 1.0, 0.05, 2)
        self.confidence.setToolTip("How sure SAM must be that something matches. Lower finds more, "
                                   "including wrong things; higher finds less.")
        self.mask_threshold = _number(0.05, 0.95, 0.05, 2)
        self.mask_threshold.setToolTip("Mask threshold: pixels SAM is at least this sure about count as part "
                                       "of the match. Lower makes the found area bigger, higher tighter.")
        for label, w in (("Matches", self.matches), ("At most", self.at_most), ("Smallest match", self.smallest),
                         ("Confidence", self.confidence), ("Mask threshold", self.mask_threshold)):
            find.addRow(label, w)
        for w in (self.matches, self.confidence, self.mask_threshold):
            (w.currentIndexChanged if isinstance(w, QComboBox) else w.valueChanged).connect(self._find_changed)
        self._find_form = find
        v.addLayout(find)
        self.each_note = QLabel("Saved as photo_1, photo_2 and so on. Captions are not copied to these crops.",
                                objectName="Muted", wordWrap=True)
        v.addWidget(self.each_note)

        v.addWidget(QLabel("Crop (Mask Intelligent Crop)", objectName="Section"))
        crop = QFormLayout()
        crop.setHorizontalSpacing(12)
        self.padding_mode = QComboBox()
        self.padding_mode.addItem("Same on every side", "uniform")
        self.padding_mode.addItem("Each side separately", "per_edge")
        self.padding_mode.setToolTip("How much room to leave around what was found: one value for every side, "
                                     "or one for each side.")
        self.padding = _number(0, 100, 0.5, 1, " %")
        self.padding.setToolTip("Room left around what was found on every side, as a percentage of the size "
                                "picked under 'Measured against'.")
        self.edges = {e: _number(0, 100, 0.5, 1, " %") for e in ("top", "bottom", "left", "right")}
        self.reference = QComboBox()
        for key, label in REFERENCES.items():
            self.reference.addItem(label, key)
        self.reference.setToolTip("What the percentages are of. The final crop: what was found sits inside a "
                                  "border of that share of the output. The found area: a share of its size. "
                                  "The whole picture: a share of the picture's size.")
        self.aspect = QComboBox()
        for key in ASPECT_LIMITS:
            self.aspect.addItem("Off" if key == "off" else key, key)
        self.aspect.setToolTip("Never crop narrower or wider than this shape. A crop that would be too tall "
                               "is widened, too wide is made taller. It only ever grows. A box you set yourself is "
                               "not changed; you are told when it is outside this.")
        self.divisible = QSpinBox(minimum=1, maximum=1024)
        self.divisible.setKeyboardTracking(False)
        self.divisible.setButtonSymbols(QSpinBox.NoButtons)
        self.divisible.setToolTip("Grow the crop so its width and height are multiples of this (e.g. 8, 16 or 64 "
                                  "for training). A box you set yourself snaps to the nearest ones. 1 = off.")
        crop.addRow("Padding", self.padding_mode)
        crop.addRow("All sides", self.padding)
        for e, w in self.edges.items():
            crop.addRow(e.capitalize(), w)
        crop.addRow("Measured against", self.reference)
        crop.addRow("Shape limit", self.aspect)
        crop.addRow("Divisible by", self.divisible)
        self._crop_form = crop
        for w in (self.padding_mode, self.reference, self.aspect):
            w.currentIndexChanged.connect(self._crop_changed)
        for w in (self.padding, self.divisible, *self.edges.values()):
            w.valueChanged.connect(self._crop_changed)
        v.addLayout(crop)

        v.addWidget(QLabel("Clean-up", objectName="Section"))
        self.cleanup = QCheckBox("Also remove noise and JPEG damage first")
        self.cleanup.setToolTip("Apply each picture's clean-up settings (color noise, JPEG artifacts, detail "
                                "recovery and painted shadow areas) before cropping, the same way Save all does.")
        v.addWidget(self.cleanup)
        self.cleanup_note = QLabel(objectName="Muted", wordWrap=True)
        v.addWidget(self.cleanup_note)
        self._describe_cleanup()

        v.addWidget(QLabel("Saving", objectName="Section"))
        saving = QFormLayout()
        saving.setHorizontalSpacing(12)
        self.file_types = FileTypesBox()
        saving.addRow("File types", self.file_types)
        v.addLayout(saving)
        v.addStretch(1)

        self.info = QLabel(objectName="Muted", wordWrap=True)
        v.addWidget(self.info)
        row = QHBoxLayout()
        self.preview_btn = QPushButton("Preview", clicked=self._preview)
        self.preview_btn.setToolTip("Find what you typed in the selected pictures and show the crop (Enter)")
        self.crop_btn = QPushButton(theme.icon("save", "#ffffff"), "  Crop…", clicked=self._crop)
        self.crop_btn.setProperty("primary", True)
        self.crop_btn.setToolTip("Pick a folder, then crop every selected picture and save it there. With no words "
                                 "typed, only the pictures with a box you set yourself.")
        close = QPushButton("Close", clicked=self.reject)
        row.addWidget(self.preview_btn)
        row.addWidget(self.crop_btn)
        row.addStretch(1)
        row.addWidget(close)
        v.addLayout(row)
        scroll.setWidget(body)
        return scroll

    def _describe_cleanup(self):
        g = ", ".join(f"{ADJUSTMENTS[k][0]} {self.globals[k]}" for k in ADJUSTMENTS)
        custom = sum(1 for it in self.items if it.custom)
        note = f"Global: {g}."
        if custom:
            note += f" {custom} picture{'s have' if custom != 1 else ' has'} its own settings."
        if self.mode == BEST:
            note += " JPEG uses Best quality (AI)."
        shadows = sum(1 for it in self.items if it.shadow_edit())
        removes = sum(1 for it in self.items if it.remove_edit())
        if shadows:
            note += f" Shadow areas painted on {shadows} picture{'s' * (shadows != 1)} are lifted too."
        if all(is_noop(it.settings(self.globals)) and not it.shadow_edit() for it in self.items):
            note = "Every clean-up setting is 0 for these pictures, so this changes nothing."
        if removes:
            note += (f" What is painted with the Remove brush on {removes} picture{'s' * (removes != 1)} is filled "
                     "either way.")
        self.cleanup_note.setText(note)

    def _load_settings(self):
        try:
            d = json.loads(str(config.settings().value(SETTINGS_KEY, "{}")))
        except (TypeError, ValueError):
            d = {}
        if not isinstance(d, dict):  # damaged: a list, a number...
            d = {}
        c = CropSettings.from_dict(d["crop"] if isinstance(d.get("crop"), dict) else {})
        widgets = [self.prompt, self.matches, self.at_most, self.smallest, self.confidence, self.mask_threshold,
                   self.padding_mode, self.padding, self.reference, self.aspect, self.divisible, self.cleanup,
                   *self.edges.values()]
        for w in widgets:
            w.blockSignals(True)
        self.prompt.setText(str(d.get("prompt", "")))
        self.matches.setCurrentIndex(EACH if d.get("matches") == "each" else BEST_ONLY if d.get("best_only") else ALL)
        for w, key, default in ((self.at_most, "at_most", LIMIT), (self.smallest, "smallest", SMALLEST)):
            value = _stored_number(d.get(key), default)
            w.setValue(int(max(w.minimum(), min(value, w.maximum()))))  # a huge damaged one overflows the box
        self.confidence.setValue(_stored_number(d.get("confidence"), 0.5))
        self.mask_threshold.setValue(_stored_number(d.get("mask_threshold"), 0.5))
        self.padding_mode.setCurrentIndex(max(0, self.padding_mode.findData(c.padding_mode)))
        self.padding.setValue(c.padding_percent)
        for e, w in self.edges.items():
            w.setValue(getattr(c, f"padding_{e}"))
        self.reference.setCurrentIndex(max(0, self.reference.findData(c.padding_reference)))
        self.aspect.setCurrentIndex(max(0, self.aspect.findData(c.aspect_limit)))
        self.divisible.setValue(max(1, min(1024, c.divisible_by)))  # a huge damaged one overflows the box
        self.cleanup.setChecked(bool(d.get("cleanup", False)))
        for w in widgets:
            w.blockSignals(False)
        self._show_padding_rows()
        self._show_each_rows()

    def _save_settings(self):
        f = self.find_settings()
        config.settings().setValue(SETTINGS_KEY, json.dumps({
            "prompt": f.prompt, "best_only": f.best_only, "confidence": f.confidence,
            "mask_threshold": f.mask_threshold, "crop": self.crop_settings().to_dict(),
            "cleanup": self.cleanup.isChecked(),
            # apart from "best_only", which a version without the third choice reads
            "matches": ("all", "best", "each")[self.matches.currentIndex()],
            "at_most": self.at_most.value(), "smallest": self.smallest.value(),
        }))

    def find_settings(self) -> FindSettings:
        """What is searched. The same for each match separately as for all matches: both find the same, only the first
        needs more of the answer (see _results)."""
        return FindSettings(self.prompt.text().strip(), round(self.confidence.value(), 2),
                            round(self.mask_threshold.value(), 2), self.matches.currentIndex() == BEST_ONLY)

    @property
    def separately(self) -> bool:
        return self.matches.currentIndex() == EACH

    def limits(self) -> Limits:
        return Limits(self.at_most.value(), self.smallest.value())

    def crop_settings(self) -> CropSettings:
        return CropSettings(
            padding_mode=self.padding_mode.currentData(), padding_percent=self.padding.value(),
            padding_top=self.edges["top"].value(), padding_bottom=self.edges["bottom"].value(),
            padding_left=self.edges["left"].value(), padding_right=self.edges["right"].value(),
            padding_reference=self.reference.currentData(), aspect_limit=self.aspect.currentData(),
            divisible_by=self.divisible.value(),
        )

    def _show_padding_rows(self):
        per_edge = self.padding_mode.currentData() == "per_edge"
        self._crop_form.setRowVisible(self.padding, not per_edge)
        for w in self.edges.values():
            self._crop_form.setRowVisible(w, per_edge)

    def _show_each_rows(self):
        for w in (self.at_most, self.smallest):
            self._find_form.setRowVisible(w, self.separately)
        self.each_note.setVisible(self.separately)

    # ---- reacting to changes -----------------------------------------------------
    def _find_changed(self, *_):
        self._show_each_rows()
        if self._finder is not None and (self._finder.find != self.find_settings()
                                         or self.separately and not self._finder.each):
            # a search for the old words would hold Preview up until it had been through every picture;
            # it stops after the current one (what it found so far is kept for those words)
            self._finder.cancel()
        self._update_buttons()
        self._show_current()

    def _crop_changed(self, *_):
        self._show_padding_rows()
        self._show_current()

    def _limits_changed(self, *_):
        self._show_current()

    def _update_buttons(self):
        busy = self._finder is not None
        has_prompt = bool(self.prompt.text().strip())
        self.preview_btn.setEnabled(has_prompt and not busy)
        # also not while a cancelled crop finishes its last picture: a second one took the place of the running
        # thread, and Qt ended the whole app
        by_hand = any(it.box is not None for it in self.items)
        self.crop_btn.setEnabled((has_prompt or by_hand) and not busy and self._cropper is None)

    def _current(self) -> ImageItem | None:
        row = self.strip.currentRow()
        return self.items[row] if 0 <= row < len(self.items) else None

    def _results(self) -> dict:
        """id(item) -> what was found, or the error, for the words and settings on screen. {} when they were changed."""
        found, found_for = (self._each, self._each_for) if self.separately else (self._found, self._found_for)
        return found if found_for == self.find_settings() else {}

    def _matches_of(self, it: ImageItem) -> MatchSet | None:
        """The matches to show boxes for. None when the picture has a box of its own, which is all that counts then."""
        found = self._results().get(id(it)) if self.separately and it.box is None else None
        return found if isinstance(found, MatchSet) else None

    def _size(self, it: ImageItem) -> tuple[int, int] | None:
        """The full picture's (height, width). It comes with its thumbnail or its preview: no search is needed."""
        return it.size[::-1] if it.size is not None else None

    def _learn_size(self, it: ImageItem, size: tuple[int, int]):
        """The picture was read again: its file can be another one by now."""
        it.size = size[::-1]
        found = self._found.get(id(it))
        if isinstance(found, Found) and found.size != size:
            del self._found[id(it)]  # found in the file as it was: it is searched again when it is needed
        found = self._each.get(id(it))
        if isinstance(found, MatchSet) and found.size != size:
            del self._each[id(it)]
        if it.drop_misfit():
            self.box_gone(it)
            self.boxChanged.emit(it)

    def _picture(self, it: ImageItem) -> tuple[QPixmap | None, str]:
        """(picture to show, whether it is the "full" preview or the "thumb"). A preview that isn't there is loaded."""
        pix = self._pix.get(id(it))
        if pix is not None:
            self._pix.move_to_end(id(it))
            return pix, "full"
        # One load at a time: moving quickly along the strip queued every picture passed, and the one on screen
        # came last (_on_display goes on with it). One that can't be read is tried again when it is come back to.
        to_fill = it.remove_edit() is not None
        if not (self._filling if to_fill else self._loading) and id(it) not in self._unreadable and self._open:
            stop = threading.Event()
            if to_fill:
                self._filling = it, stop
                it.unfilled = None
            else:
                self._loading.add(id(it))
            QThreadPool.globalInstance().start(_DisplayLoad(it, self._emitter, stop))
        thumb = it.shown_thumb()
        if thumb is None:
            return None, "thumb"
        if self._shown is not None and self._shown[0] is it and self._shown[2] == "thumb" \
                and self.preview._pix is not None:
            return self.preview._pix, "thumb"  # the preview still holds this very thumbnail
        return QPixmap.fromImage(imageio.to_qimage(thumb)), "thumb"

    def _box_and_text(self, it: ImageItem, result, fresh: bool) -> tuple[tuple | None, str, str]:
        """(crop box, its axes that stay whole, the line under the picture)."""
        crop = self.crop_settings()
        if it.box is not None:  # whatever the search says, also while it goes on
            box = it.box.area(crop.divisible_by)
            return box, it.box.whole, self._hand_text(box)
        words = self.prompt.text().strip()
        if isinstance(result, Exception):
            return None, "", f"Couldn't check this picture: {batch.problem_text(result)}"
        if result is None:
            if it.thumb is None and id(it) not in self._pix:
                return None, "", "This picture can't be shown" if id(it) in self._unreadable else "Loading…"
            if self._finder is not None and fresh and (self._finder.each or not self.separately):
                return None, "", "Looking…"
            return None, "", ("Press Preview to see the crop, or draw a box" if words else
                              "Draw a box, or type what to crop and press Preview")
        if isinstance(result, MatchSet):  # it is only asked for here when there is no box to show
            n = len(result.matches)
            return None, "", (f"{n} match{'es' * (n != 1)}, but too small (see Smallest match). You can draw a box."
                              if n else f"Nothing found for “{words}”. You can draw a box.")
        box = crop_box(result.mask, crop, *result.size) if result.scores else None
        if box is None:
            return None, "", f"Nothing found for “{self._found_for.prompt}”. You can draw a box."
        x0, y0, x1, y1 = box
        n = len(result.scores)
        return box, whole_axes(box, result.size, crop.divisible_by), (
            f"{n} match{'es' * (n != 1)} · best {max(result.scores):.0%} · crop {x1 - x0} × {y1 - y0}")

    @staticmethod
    def _hand_text(box) -> str:
        x0, y0, x1, y1 = box
        return f"Set by hand · crop {x1 - x0} × {y1 - y0} at {x0}, {y0}"

    def _tiles_text(self, matches: MatchSet, tiles: list[Tile]) -> str:
        n, saved = len(tiles), sum(1 for t in tiles if t.number)
        parts = [f"{n} match{'es' * (n != 1)}", f"{saved} will be saved"]
        t = next((t for t in tiles if t.key == self._selected), None)
        if t is not None:
            size = f"{t.box[2] - t.box[0]} × {t.box[3] - t.box[1]}"
            parts.append(f"crop {t.number}: {size}" + ", set by hand" * t.by_hand if t.number else
                         f"selected: left out, {size}")
        if more := not_counted_text(matches.not_counted(self.limits(), self.crop_settings())):
            parts.append(f"not counted: {more}")
        return " · ".join(parts)

    def _show_current(self):
        it = self._current()
        if it is None:
            return
        found_for = self._each_for if self.separately else self._found_for
        fresh = found_for == self.find_settings()
        result = self._results().get(id(it))
        # for the tint: what was found is the same for both choices, and not there after "Best match only"
        found = self._found.get(id(it)) if self._found_for == self.find_settings() else None
        found = found if isinstance(found, Found) and result is not None else None
        pix, kind = self._picture(it)
        matches = self._matches_of(it)
        tiles = matches.tiles(self.limits(), self.crop_settings()) if matches is not None else []
        if all(t.key != self._selected for t in tiles):
            self._selected = None  # it doesn't count any more: nothing may be done to it unseen
        if tiles:
            box, whole, text = None, "", self._tiles_text(matches, tiles)
        else:
            box, whole, text = self._box_and_text(it, result, fresh)
        size = self._size(it) or (found.size if found is not None else it.box.size if it.box is not None else None)
        more = dict(whole=whole, multiple=max(1, self.divisible.value()), by_hand=it.box is not None,
                    editable=self._size(it) is not None, tiles=tiles, selected=self._selected)
        if pix is not None and pix is self.preview._pix and self.preview._full == size and self._shown is not None \
                and self._shown[0] is it and self._shown[1] is found:
            self.preview.set_box(box, text, **more)  # only the crop moved: the picture and tint are as drawn
        else:
            self.preview.show_picture(pix, found, box, text, size, **more)
        self._shown = (it, found, kind)
        if self.preview.dragging:  # a search ended meanwhile: the texts stay with the box that is dragged
            self._on_moving(self.preview._live)
        else:
            self._update_box_row(self.preview._box)
        self._update_info()

    def _update_box_row(self, box):
        """The buttons and the note under the picture. `box`: what shows now, also while it is dragged."""
        it, view = self._current(), self.preview
        tiles, chosen = view.tiles, view.selected
        self.draw_btn.setEnabled(view.can_draw)
        self.draw_btn.setVisible(not tiles)  # each match has its box; and the row must not make the window wider
        self.back_btn.setEnabled(it.box is not None or chosen is not None and chosen.by_hand)
        found = self._results().get(id(it))
        nothing = found is None or isinstance(found, Exception) or not found.scores  # no found box to go back to
        self.back_btn.setText("Remove box" if it.box is not None and nothing else "Back to found box")
        self._update_match_buttons(it, tiles, chosen)
        by_hand = it.box is not None or view.dragging or chosen is not None and chosen.by_hand
        warn = True
        still = fill_tip(it) if it.fill_pending() or id(it) in self._unfilled else ""
        if it.box_dropped:
            text = "The picture's size changed, so its crop box was removed."
        elif by_hand and box is not None and outside_shape(box, ASPECT_LIMITS[self.aspect.currentData()]):
            text = f"This box is outside Shape limit ({self.aspect.currentData()}). It is cropped as it is."
        elif it.box is not None and it.state == CHANGED and id(it) not in self._history:
            text = "This file changed since you last had it here. Check the box."
        else:
            warn = False
            if not self.preview.editable:
                text = ""
            elif tiles:
                text = self._tiles_hint(chosen)
            elif self.draw_btn.isChecked():
                text = "Drag to draw a new box, or press an arrow key for one in the middle. Esc cancels."
            elif box is None:
                text = "Drag on the picture to draw a box."
            elif self.preview.hasFocus():
                text = "Arrow keys move the box (Ctrl: by 10), Shift+arrow keys resize it, Ctrl+Z undoes."
            else:
                text = "Drag the box or its edges. Drag outside it to draw a new one."
        if still:  # before what is said about the box; the hints can wait
            text, warn = f"{still} {text}" if warn else still, True
        self.note.setText(text)
        self._fit_note()
        if self.note.property("warn") != warn:
            self.note.setProperty("warn", warn)
            self.note.style().unpolish(self.note)
            self.note.style().polish(self.note)

    def _update_match_buttons(self, it: ImageItem, tiles, chosen: Tile | None):
        self.leave_btn.setVisible(self.separately)
        self.leave_btn.setEnabled(chosen is not None)
        self.leave_btn.setText("Take back" if chosen is not None and not chosen.number else "Leave out")
        matches = self._matches_of(it)
        near = matches is not None and matches.choices.near
        # only where it does something. Unticked again, it stays: the keys may be on it
        self.near_box.setVisible(matches is not None and (
            near or matches.not_counted(self.limits(), self.crop_settings()).same > 0))
        self.near_box.setChecked(near)

    def _tiles_hint(self, chosen: Tile | None) -> str:
        if chosen is None:
            return "Click a match to select it (Page Up, Page Down). Drag a box or its edges to change it."
        if not chosen.number:
            return "Not saved. Click it again to take it back (Space)."
        if self.preview.hasFocus():
            return ("Click it again to leave it out (Space). Arrow keys move the box, Shift+arrow keys resize it, "
                    "Ctrl+Z undoes.")
        return "Click it again to leave it out. Drag the box or its edges to change it."

    def _update_info(self):
        if self._following is not None and self._following[2].stopped:
            self.info.setText("Stopping…")  # also when its last picture comes in
            return
        if self._finder is not None and not (self._each if self._finder.each else self._found):
            self.info.setText(self._starting)
            return
        by_hand = sum(1 for it in self.items if it.box is not None)
        n, parts = len(self.items), []
        if known := self._results():
            # A picture with a box of its own isn't searched, and what was found in it before doesn't count
            results = [known[id(it)] for it in self.items if it.box is None and id(it) in known]
            empty = sum(1 for r in results if not isinstance(r, Exception) and not r.scores)
            failed = sum(1 for r in results if isinstance(r, Exception))
            if by_hand < n:
                parts.append(f"Checked {len(results)} of {n - by_hand}")
            if empty:
                parts.append(f"nothing found in {empty}")
            if failed:
                parts.append(f"{failed} couldn't be checked")
        if by_hand and n > 1:
            parts.append(f"{by_hand} of {n} with a box set by hand")
        text = " · ".join(parts) + "." * bool(parts)
        if 0 < by_hand < n and not self.prompt.text().strip():
            text += " With no words typed, only these are cropped."
        dropped = sum(1 for it in self.items if it.box_dropped)
        if dropped and n > 1:
            text = f"{dropped_text(dropped)} {text}".strip()
        self.info.setText(text)

    # ---- the box set by hand -------------------------------------------------------
    def _set_box(self, box: HandBox | None, again: bool = False):
        """The box of the picture on screen. `again`: a held arrow key goes on, which is one step to go back."""
        it = self._current()
        if it is None:
            return
        if not again:
            self._remember(it, it.box)
        self._put_box(it, box)

    def _remember(self, it: ImageItem, before):
        self._history.setdefault(id(it), deque(maxlen=UNDO_STEPS)).append(before)

    def _put_box(self, it: ImageItem, box: HandBox | None):
        it.box, it.box_dropped = box, False
        self._box_marks(it)
        self._update_buttons()
        self._show_current()
        self.boxChanged.emit(it)

    def _on_box(self, box, whole: str, again: bool):
        self._set_box(HandBox(box, self.preview._full, whole), again)

    def _on_moving(self, box):
        """The box is being dragged: the text and the note go with it."""
        if box is None:
            self._show_current()
        else:
            self.preview.set_message(self._hand_text(box))
            self._update_box_row(box)

    def _undo(self):
        it = self._current()
        steps = self._history.get(id(it), ()) if it is not None else ()
        for i in range(len(steps) - 1, -1, -1):
            before = steps[i]
            if isinstance(before, tuple):
                matches, choices = before
                if matches is self._matches_of(it):
                    del steps[i]
                    self._selected = changed_key(matches.put(choices), choices)
                    self._show_current()
                    break
                if matches is not self._each.get(id(it)):
                    del steps[i]  # from an earlier search
                # else another choice of Matches is on, or the picture's own box is over them: it waits
                continue
            del steps[i]
            if before is None or it.size is None or before.fits(it.size[::-1]):  # else made on the file as it was
                self._put_box(it, before)
                break

    def _back(self):
        it = self._current()
        if it is not None and it.box is not None:
            self._set_box(None)
        elif (t := self.preview.selected) is not None and t.by_hand:
            self._choose(lambda matches: matches.set_box(t.key, None))
        self.preview.setFocus()

    # ---- the matches, one by one -----------------------------------------------------
    def _choose(self, change, again: bool = False):
        """Do something with the matches on screen. `change` gives what they were before, to go back to."""
        it = self._current()
        matches = self._matches_of(it) if it is not None else None
        if matches is None:
            return
        before = change(matches)
        if not again:
            self._remember(it, (matches, before))
        self._show_current()

    def _select(self, key: int | None):
        self._selected = key
        self._show_current()

    def _step(self, by: int):
        self._select(step(self.preview.tiles, self._selected, by))

    def _toggle(self):
        if (key := self._selected) is not None:
            self._choose(lambda matches: matches.toggle(key))

    def _near_clicked(self, on: bool):
        self._choose(lambda matches: matches.set_near(on))

    def _on_match_box(self, key: int, box, whole: str, again: bool):
        hand = HandBox(box, self.preview._full, whole)
        self._selected = key
        self._choose(lambda matches: matches.set_box(key, hand), again)

    def _draw_clicked(self, on: bool):
        self.preview.set_draw_mode(on)
        self.preview.setFocus()  # for the arrow keys and Esc

    def _on_draw_mode(self, on: bool):
        self.draw_btn.setChecked(on)
        if self._current() is not None:
            self._update_box_row(self.preview._box)

    def _on_focus(self, on: bool):
        self.panel.setProperty("active", on)
        self.panel.style().unpolish(self.panel)
        self.panel.style().polish(self.panel)
        if self._current() is not None:
            self._update_box_row(self.preview._box)

    def box_gone(self, it: ImageItem):
        """The picture's box didn't fit it any more (ImageItem.drop_misfit, also called by the window)."""
        self._history.pop(id(it), None)  # those boxes were made on the old size too
        if id(it) not in self._rows:
            return
        self._box_marks(it)
        self._update_buttons()
        if it is self._current():
            self.preview.cancel()
        self._show_current()

    def _box_marks(self, it: ImageItem):
        row = self._rows[id(it)]
        self.strip.item(row).setToolTip(self._strip_tip(it))
        if row not in self._icon_rows:
            self._icon_rows.append(row)
        if self._open:
            self._icon_timer.start(1)

    @staticmethod
    def _strip_tip(it: ImageItem) -> str:
        parts = [str(it.path)]
        if it.box is not None:
            parts.append("Its crop box is set by hand.")
        if it.fill_pending():
            parts.append(NOT_FILLED_TIP)
        return "\n\n".join(parts)

    def _row_changed(self, _row: int):
        self.preview.cancel()  # a drag or the draw mode was for the picture before
        self._selected = None
        it = self._current()
        if it is not None:
            self._unreadable.discard(id(it))
            if id(it) in self._unfilled and it.unfilled is not None and it.unfilled[2] and remove.ready():
                del self._pix[id(it)]  # there may be enough memory now
                self._unfilled.discard(id(it))
        if self._filling is not None and self._filling[0] is not it:
            self._filling[1].set()  # nobody waits for it any more
        self._show_current()

    # ---- preview -------------------------------------------------------------------
    def _preview(self):
        f = self.find_settings()
        if not f.prompt:
            return
        if self._finder is not None:
            # a search for the old words is still ending (it stops after its current picture): start this one
            # when it has
            self._preview_wanted = True
            return
        self._save_settings()
        self._make_room(f)
        known = self._results()
        todo = [it for it in self.items if it.box is None and id(it) not in known]
        cur = self._current()
        if cur in todo:  # the one on screen first
            todo.remove(cur)
            todo.insert(0, cur)
        if not todo or not ensure_crop_ready(self) or not self._open:  # the AI is only needed from here on
            self._show_current()
            if self._open and all(it.box is not None for it in self.items):
                self.info.setText("Nothing to look for: the box is set by hand." if len(self.items) == 1 else
                                  "Nothing to look for: every picture has a box set by hand.")
            return
        if any(it.remove_edit() for it in todo):
            self._remove_ready()  # declined: the others are searched, and these say why they aren't
            if not self._open:
                return
        # shown by _update_info until the first result is in
        self._starting = "" if ai_mask.loaded() else "Starting SAM 3.1… the first time takes up to half a minute."
        self._finder = FindAll(todo, f, self.separately)
        self._finder.found.connect(self._on_found)
        self._finder.finished_all.connect(self._finder_done)
        self._update_buttons()
        self._show_current()
        self._finder.start()

    def _make_room(self, f: FindSettings):
        """A search for `f` begins: what was found for others goes, and with it what the user made of those matches.
        Ones that failed are tried again: the graphics card may have room now, or the file is back."""
        if self._found_for != f:
            self._found, self._found_for = {}, f
        each_for = replace(f, best_only=False)  # going to "Best match only" and back is no other search
        if self._each_for != each_for:
            self._each, self._each_for = {}, each_for
        self._found = {k: r for k, r in self._found.items() if not isinstance(r, Exception)}
        self._each = {k: r for k, r in self._each.items() if not isinstance(r, Exception)}

    def _remove_ready(self) -> bool:
        """Whether the Remove brush can fill, after its setup was offered where it can't."""
        if remove.ready():
            return True
        ready = ensure_remove_ready(self)
        if ready and self._open:
            self._fill_again()
        return ready

    def _fill_again(self):
        """What couldn't be filled may be possible now: previews that show the strokes unfilled are made again."""
        for it in self.items:
            if id(it) in self._unfilled:
                self._pix.pop(id(it), None)
        self._unfilled.clear()
        self._show_current()

    def _keep_pix(self, it: ImageItem, pix: QPixmap, filled: bool = True):
        self._pix[id(it)] = pix
        if it.remove_edit() is not None:
            (self._unfilled.discard if filled else self._unfilled.add)(id(it))
            self._box_marks(it)  # its icon is filled now as well
        self._pix.move_to_end(id(it))
        cur = self._current()
        while len(self._pix) > DISPLAY_KEPT:  # oldest first, but never the one on screen
            oldest = next(iter(self._pix))
            if cur is not None and oldest == id(cur):
                self._pix.move_to_end(oldest)
                oldest = next(iter(self._pix))
            del self._pix[oldest]
            self._unfilled.discard(oldest)

    def _on_display(self, it: ImageItem, result):
        self._loading.discard(id(it))
        if self._filling is not None and self._filling[0] is it:
            self._filling = None
        if not self._open:
            return
        if isinstance(result, ai_jpeg.Cancelled):
            pass  # another picture is on screen
        elif result is not None:
            image, size, filled = result
            if filled or id(it) not in self._pix:  # else the search has filled it meanwhile
                self._keep_pix(it, QPixmap.fromImage(image), filled or it.remove_edit() is None)
            self._learn_size(it, size)
        else:
            self._unreadable.add(id(it))
        cur = self._current()
        if cur is it or (cur is not None and id(cur) not in self._pix):
            self._show_current()  # with its preview now, or to load that of the picture moved to meanwhile

    def _on_found(self, it: ImageItem, result, image):
        if self._finder is None or self._finder.find != self._found_for:
            return
        if self._finder.each:
            result, self._each[id(it)] = (result, result) if isinstance(result, Exception) else result
        self._found[id(it)] = result
        if image is not None:
            self._keep_pix(it, QPixmap.fromImage(image))
            self._learn_size(it, result.size)
        if it is self._current():
            self._show_current()
        else:
            self._update_info()

    def _finder_done(self):
        finder, self._finder = self._finder, None
        if finder is not None:
            finder.wait()  # its last signal came from inside run(): freed before it has ended, Qt ends the app
        self._update_buttons()
        self._show_current()
        if self._preview_wanted:
            self._preview_wanted = False
            if self._open:  # _preview does nothing when the words have been cleared meanwhile
                self._preview()

    # ---- crop -----------------------------------------------------------------------
    def _crop(self):
        if self.separately and self._finder is not None:  # it would take the place of the running search
            return
        asked = self._ask_crop()
        if asked is None:
            return
        if self.separately:
            self._search_then_crop(asked)
        else:
            self._crop_to_one(asked)

    def _ask_crop(self) -> _Asked | None:
        """The questions before any crop. None: don't."""
        f = self.find_settings()
        if self._cropper is not None:
            return None
        # Without words nothing is searched: the pictures with a box set by hand are cropped, the others left out
        items = [it for it in self.items if f.prompt or it.box is not None]
        # As they are now: one that goes while the questions are asked (its file has another size) must not turn its
        # picture into one to be searched, without words even. It is reported instead.
        boxes = {id(it): it.box for it in items}
        skipped = len(self.items) - len(items)
        if not items or skipped and not self._ask_skip(skipped, len(items)):
            return None
        known = self._results()
        if any(it.box is None and isinstance(known.get(id(it), Exception()), Exception) for it in items) \
                and not ensure_crop_ready(self):
            if self._open and any(it.box is not None for it in items):
                self.info.setText("Without the AI, only pictures with a box set by hand can be cropped. Clear the "
                                  "words to crop just these.")
            return None
        cleanup = self.cleanup.isChecked()
        if cleanup and self.mode == BEST and any(it.value("jpeg", self.globals) for it in items) \
                and not ensure_ready(self):
            return None
        if any(it.remove_edit() for it in items) and not self._remove_ready():
            if self._open:
                self.info.setText("Nothing was cropped: the areas painted with the Remove brush can't be filled before "
                                  "it is set up.")
            return None
        if not self._open:
            return None
        self._save_settings()
        start = str(config.settings().value(DIR_KEY, "") or items[0].path.parent)
        out = QFileDialog.getExistingDirectory(self, "Save the cropped pictures to…", start)
        if not out:
            return None
        config.settings().setValue(DIR_KEY, out)
        return _Asked(f, items, boxes, skipped, cleanup, Path(out))

    def _crop_to_one(self, a: _Asked):
        """One crop for each picture: around all matches, or the best one."""
        f, items, boxes, skipped, cleanup, out_dir = a.find, a.items, a.boxes, a.skipped, a.cleanup, a.out_dir
        known = self._found if self._found_for == f else {}
        as_png = saved_as_png(self, "Auto crop", items)
        if as_png is None or not self._open:
            return
        dests = output_paths(items, out_dir, self.library, self.file_types.value(), as_png)
        # The folder of one that isn't there now isn't listed (its drive may be dead); output_paths keeps its name free
        captions = plan_captions(items, dests, out_dir, [it.path for it in self.library if not it.absent])
        if not confirm_replace(self, dests, captions):
            return
        jobs = []
        for it, d in zip(items, dests):
            r = known.get(id(it))
            jobs.append((it, d, it.settings(self.globals) if cleanup else None, r if isinstance(r, Found) else None))

        dlg = self._progress("Cropping…", len(jobs))
        worker = CropAll(jobs, f, self.crop_settings(), self.mode, captions)
        worker.boxes = boxes
        worker.as_png = {d for it, d in zip(items, dests) if it in as_png}
        worker.progress.connect(lambda i, name: (dlg.setValue(i), dlg.setLabelText(
            f"Cropping {name}…{percent_text(i, len(jobs))}") if name else None))
        dlg.canceled.connect(worker.cancel)

        def finished(saved, empty, errors):
            if not self._crop_ended(worker, saved > 0):  # the screen was closed meanwhile
                return
            # What was found is kept as Preview's is, so cropping again with another padding needs no new search;
            # not when the user went on to other words after Cancel (their results must stay).
            if worker.masks and self._found_for != f and self._finder is None and self.find_settings() == f:
                self._found, self._found_for = {}, f
            if self._found_for == f:
                self._found.update(worker.masks)
            for it in items:  # one searched again because its file has another size by now: so has its preview
                found = worker.masks.get(id(it))
                if found is not None and self._size(it) not in (None, found.size):
                    self._pix.pop(id(it), None)
                    self._learn_size(it, found.size)
            for it in worker.misfits:  # said below, picture by picture
                self._drop_box(it, worker.boxes[id(it)])
            self._fill_again()
            dlg.reset()
            ai_jpeg.release()  # Best quality's model, if the clean-up used it
            remove.release()
            msg = f"Saved {saved} of {plural(len(jobs), 'cropped picture')} to\n{out_dir}" + captions.summary()
            msg += left_out_text(self.left_out) + self._skipped_text(skipped)
            if empty:
                msg += f"\n\nNothing found for “{f.prompt}” in {len(empty)}, so they weren't saved:\n" + \
                       "\n".join(f"• {n}" for n in empty[:10]) + ("\n…" if len(empty) > 10 else "")
            if errors:
                msg += problem_list(errors)
            self._say_saved(msg, bool(errors or empty), out_dir)
            dlg.deleteLater()

        worker.finished_all.connect(finished)
        self._cropper = worker
        self._update_buttons()
        worker.start()

    def _progress(self, text: str, n: int) -> QProgressDialog:
        dlg = QProgressDialog(text, "Cancel", 0, n, self)
        dlg.setWindowTitle("Auto crop")
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setMinimumWidth(420)
        hide_bar_text(dlg)
        # Cancel closes the progress window at once, while the picture it's on is still being worked on
        dlg.canceled.connect(lambda: self.info.setText("Stopping…"))
        return dlg

    def _crop_ended(self, worker: CropAll | CropEach, saved: bool) -> bool:
        """The crop's thread has said its last. Whether this screen is still open."""
        worker.wait()  # see _finder_done
        self.cropped = self.cropped or saved
        # Its signals hold the function that calls this, which holds the worker, this screen and every mask: none of
        # them was freed before the app closed (127 KB a picture for each crop).
        # done() may have put it with the ones still finishing, when the screen closed as the crop ended.
        if worker in _finishing:
            _finishing.remove(worker)
        worker.deleteLater()
        if not self._open:
            return False
        self._cropper = None
        self._update_buttons()
        return True

    def _drop_box(self, it: ImageItem, box: HandBox):
        """The crop found out that the picture has another size than its box was made on."""
        if it.box is not None and it.box is box:
            it.box, it.box_dropped = None, True
            self.box_gone(it)
            self.boxChanged.emit(it)

    @staticmethod
    def _skipped_text(skipped: int) -> str:
        if not skipped:
            return ""
        return "\n\n" + ("1 picture was skipped: it has no box, and no words were typed." if skipped == 1 else
                         f"{skipped} pictures were skipped: they have no box, and no words were typed.")

    def _say_saved(self, msg: str, warn: bool, out_dir: Path):
        box = QMessageBox(QMessageBox.Warning if warn else QMessageBox.Information, "Auto crop", msg, parent=self)
        open_btn = box.addButton("Open folder", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Ok)
        box.exec()
        opened = box.clickedButton() is open_btn
        box.deleteLater()
        if opened:
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices

            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out_dir)))

    # ---- crop, each match separately ----------------------------------------------------
    def _search_then_crop(self, a: _Asked):
        """How many files there will be is known only when every picture was searched, so that comes first."""
        if a.find.prompt:  # without words nothing is searched, and what was done to the matches must stay
            self._make_room(a.find)
        known, limits, crop = self._each, self.limits(), self.crop_settings()
        todo = [it for it in a.items if a.boxes[id(it)] is None and id(it) not in known]
        finder = self._finder = FindAll(todo, a.find, True)
        finder.sets = [known[id(it)] for it in a.items if a.boxes[id(it)] is None and id(it) in known]
        finder.plan = limits, crop
        dlg = self._progress("Looking…", len(todo) + 1)

        def text(i: int, name: str) -> str:
            return f"Looking in {name} ({i + 1} of {len(todo)})…" if name else "Working out the crops…"

        def finished():
            if not self._open:  # the thread is with those still finishing (see done)
                return
            self._follow_end()
            self._finder_done()  # waits for it
            finder.deleteLater()  # its signals hold these functions, as those of a crop do
            if finder.stopped:
                self.info.setText("Stopped. Nothing was saved.")
            else:
                self._name_and_crop(a, limits, crop)

        finder.found.connect(self._on_found)
        finder.finished_all.connect(finished)
        dlg.canceled.connect(finder.cancel)
        self._starting = ""
        self._update_buttons()
        finder.start()
        self._follow(dlg, finder, text)

    def _follow(self, dlg: QProgressDialog, worker: FindAll | CropEach, text):
        """Show how far the thread is, by asking it now and then. Not with a signal for each picture and dlg.setValue():
        that handles all waiting signals before it returns, each inside the one before. A list whose drive has gone
        sends thousands at once, and the end of the search would go on to the questions, and delete this window, while
        it is still setting its number. So it gets a bar of its own, which only shows the number."""
        bar = QProgressBar(dlg)
        bar.setRange(0, dlg.maximum())
        bar.setTextVisible(False)  # hard to read on the red; the label says how far it is
        dlg.setBar(bar)
        dlg.show()

        def tick():
            if not worker.stopped:
                i, name = worker.at
                dlg.setLabelText(text(i, name))
                bar.setValue(i)

        timer = QTimer(dlg, interval=50, timeout=tick)
        self._following = dlg, timer, worker
        timer.start()
        tick()

    def _follow_end(self):
        if self._following is not None:
            (dlg, timer, _), self._following = self._following, None
            timer.stop()
            dlg.reset()  # hides it, for good. Not close(), which counts as Cancel
            dlg.deleteLater()

    def _name_and_crop(self, a: _Asked, limits: Limits, crop: CropSettings):
        jobs, nothing, errors = [], [], []
        for it in a.items:
            box, found = a.boxes[id(it)], self._each.get(id(it))
            if box is not None:
                jobs.append(EachJob(it, [box.area(crop.divisible_by)], box.size, box=box))
            elif isinstance(found, MatchSet):
                areas = found.areas(limits, crop)
                if areas:
                    jobs.append(EachJob(it, areas, found.size))
                else:
                    nothing.append((it, found.why_none(limits, crop)))
            else:
                errors.append((it.path.name, batch.problem_text(found) if found is not None else
                               "The file changed during the search. Crop it again."))
        as_png = saved_as_png(self, "Auto crop", [job.item for job in jobs])
        if as_png is None or not self._open:
            return
        # those without a crop too: an earlier run may have made some
        names = plan_names([(job.item, len(job.targets)) for job in jobs] + [(it, 0) for it, _ in nothing], a.out_dir,
                           self.library, self.file_types.value(), as_png)
        if jobs and not confirm_names(self, names) or not self._open:
            return
        for job, paths in zip(jobs, names.paths):
            job.targets = list(zip(paths, job.targets))
            job.cleanup = job.item.settings(self.globals) if a.cleanup else None
            job.as_png = job.item in as_png

        def say(files: int, pictures: int, problems: list, stopped: bool = False):
            msg = closing_text(files, pictures, a.out_dir, stopped)
            if names.captioned and files:
                msg += "\nCaptions that were there already were left as they are. Check that they fit the new crops."
            msg += left_out_text(self.left_out) + self._skipped_text(a.skipped)
            msg += nothing_text([(it.path.name, why) for it, why in nothing])
            if errors or problems:
                msg += problem_list(errors + problems)
            self._say_saved(msg, bool(errors or problems or nothing), a.out_dir)

        if not jobs:
            say(0, 0, [])
            return
        dlg = self._progress("Cropping…", len(jobs) + 1)
        worker = CropEach(jobs, crop, self.mode)
        dlg.canceled.connect(worker.cancel)

        def finished(files: int, pictures: int, problems: list):
            if not self._crop_ended(worker, files > 0):
                return
            self._follow_end()
            for job in worker.misfits:
                if job.box is not None:
                    self._drop_box(job.item, job.box)
                else:  # searched again by the next crop
                    self._each.pop(id(job.item), None)
                    self._found.pop(id(job.item), None)
            self._fill_again()
            ai_jpeg.release()  # as in _crop_to_one
            remove.release()
            say(files, pictures, problems, worker.stopped)

        worker.finished_all.connect(finished)
        self._cropper = worker
        self._update_buttons()
        worker.start()
        self._follow(dlg, worker, lambda i, name: f"Cropping {name}…{percent_text(i, len(jobs))}")

    def _ask_skip(self, skipped: int, n: int) -> bool:
        """Before anything is saved: that pictures without a box are left out."""
        rest = "it is skipped" if skipped == 1 else "they are skipped"
        them = "picture that has one" if n == 1 else f"{n} that have one"
        text = (f"{plural(skipped, 'picture')} {'has' if skipped == 1 else 'have'} no crop box, and no words are typed "
                f"to find one, so {rest}.\n\nCrop the {them}?")
        return QMessageBox.question(self, "Auto crop", text) == QMessageBox.Yes

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape and self.preview.cancel():
            return  # the note says Esc cancels, wherever the keys are
        super().keyPressEvent(e)

    def done(self, r):
        global _open_screens
        if self._open:
            self._open = False
            _open_screens -= 1
        self._icon_timer.stop()
        self.preview.cancel()
        for it in self.items:
            it.box_dropped = False  # it has been said
        self._preview_wanted = False
        self._follow_end()
        finder, self._finder = self._finder, None
        cropper, self._cropper = self._cropper, None  # one still ending after its Cancel
        for t in (finder, cropper):
            if t is None or not t.isRunning():
                continue
            # Not waited for: SAM may still be loading (up to half a minute), and the window hung meanwhile.
            # It stops after the picture it's on, tells this screen nothing, and lets SAM go when it ends.
            t.release_after = True  # before cancel(), so a search that sees the cancel sees this too
            t.cancel()
            for sig in [getattr(t, name) for name in ("found", "progress", "finished_all") if hasattr(t, name)]:
                try:
                    sig.disconnect()
                except (RuntimeError, TypeError):
                    pass
            _finishing[:] = [x for x in _finishing if x.isRunning()]
            _finishing.append(t)
        if isinstance(cropper, CropEach) and cropper.files:
            self.cropped = True  # these files stay
        if cropper is not None:
            ai_jpeg.release()  # what its finished() does otherwise
        if self._filling is not None:
            self._filling[1].set()
        self._emitter.done.disconnect()
        if self._loading or self._filling is not None:
            # not waited for: on a drive that has just gone, the window would hang
            _still_loading.append(self._emitter)
        self._pix.clear()
        self._found.clear()
        self._each.clear()
        self._history.clear()  # it holds matches too
        ai_mask.release()  # SAM holds ~2 GB of GPU memory; it's loaded again next time
        remove.release()
        self._save_settings()
        super().done(r)
