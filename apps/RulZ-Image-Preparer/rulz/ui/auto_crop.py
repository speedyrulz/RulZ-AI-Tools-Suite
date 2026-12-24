"""Auto crop: find what you type with SAM 3.1, preview the mask and crop, then crop and save the pictures.

The crop follows the RulZ Mask Intelligent Crop node (see ..crop). Optionally the clean-up settings are
applied first, so one press cleans and crops every selected picture.
"""
from __future__ import annotations

import json
import math
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QRectF, QRunnable, QThread, QThreadPool, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel,
    QLineEdit, QListView, QListWidget, QListWidgetItem, QMessageBox, QProgressDialog, QPushButton, QScrollArea,
    QSpinBox, QVBoxLayout, QWidget,
)

from .. import ai_jpeg, ai_mask, batch, config, imageio
from ..batch import FindSettings, Found  # noqa: F401 - also imported from here
from ..crop import ASPECT_LIMITS, CropSettings, crop_box
from ..filters import ADJUSTMENTS, BEST, is_noop
from . import theme
from .ai_setup import ensure_ready
from .naming import saved_as_png
from .saving import FileTypesBox, confirm_replace, left_out_text
from .theme import C
from .workers import ImageItem, make_emitter, output_paths, plan_captions, problem_list, without_traceback

SETTINGS_KEY = "autocrop/settings"
DIR_KEY = "autocrop/last_dir"
DISPLAY_MAX_SIDE = 1600
DISPLAY_KEPT = 12  # full previews kept for going back; older ones are loaded again when shown
OVERLAY_MAX_SIDE = 512
ICON_SIDE = 96
ICON_TICK_SECONDS = 0.02  # most one pass of the timer spends on strip icons
REFERENCES = {"crop": "The final crop", "mask": "The found area", "image": "The whole picture"}


def _display(img: np.ndarray) -> QImage:
    # a QImage, not a QPixmap: this runs on a worker thread
    return imageio.to_qimage(imageio.shrink(img, DISPLAY_MAX_SIDE))


# ---- background work --------------------------------------------------------------
class FindAll(QThread):
    """Loads each picture and finds the prompt in it, current one first."""

    found = Signal(object, object, object)  # item, Found or Exception, QImage or None
    finished_all = Signal()

    def __init__(self, items: list[ImageItem], find: FindSettings):
        super().__init__()
        self.items, self.find = items, find
        self._cancel = False
        self.release_after = False  # set when its screen closed without waiting for it: let SAM go at the end

    def cancel(self):
        self._cancel = True

    def run(self):
        for it in self.items:
            if self._cancel:
                break
            try:
                # SAM works at 1008 px and the screen shows 1600, so a big JPEG is decoded at 1/2-1/8 size:
                # about half the time of a full decode for a 24 MP photo
                img, size = imageio.load_sized(it.path, DISPLAY_MAX_SIDE)
                if self._cancel:  # don't load SAM again for a screen that has closed meanwhile
                    break
                mask, scores = ai_mask.find(img, self.find.prompt, self.find.confidence,
                                            self.find.mask_threshold, self.find.best_only)
                self.found.emit(it, Found.of(mask, scores, size), _display(img))
            except Exception as e:  # noqa: BLE001 - shown for that picture
                self.found.emit(it, without_traceback(e), None)
            img = mask = None  # not held while the next picture is decoded
        # Not if Auto crop was opened again meanwhile: release() isn't tied to one screen, and the new one
        # would lose the SAM it just loaded (another load of up to half a minute).
        if self.release_after and _open_screens == 0:
            ai_mask.release()
        self.finished_all.emit()


# Searches and cancelled crops still finishing after their screen closed (AutoCropDialog.done doesn't wait for
# them); kept here so they aren't freed while running, and waited for when the app closes.
_finishing: list[QThread] = []
_open_screens = 0  # Auto crop screens open now


def finish_searches() -> None:
    """Stop and wait for the searches and crops left running by closed Auto crop screens (the app is closing)."""
    for t in _finishing:
        t.cancel()
        t.wait()
    _finishing.clear()


class _DisplayLoad(QRunnable):
    """Loads a picture's preview again after it was let go to save memory."""

    def __init__(self, item: ImageItem, emitter):
        super().__init__()
        self.item, self.emitter = item, emitter

    def run(self):
        item, emitter = self.item, self.emitter
        self.item = self.emitter = None  # PySide6 may never free this job (see workers.RenderThumb)
        try:
            image = _display(imageio.load(item.path, DISPLAY_MAX_SIDE))
        except Exception:  # noqa: BLE001 - the thumbnail stays up
            image = None
        emitter.done.emit(item, image)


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
                                  None if self.as_png is None else dst in self.as_png):
                    saved += 1
                    if problem := self.captions.carry(dst):
                        errors.append((it.path.name, problem))
                else:
                    empty.append(it.path.name)
            except ai_jpeg.Cancelled:  # stopped mid-picture (Best quality): not written, and not a problem to list
                break
            except Exception as e:  # noqa: BLE001
                errors.append((it.path.name, batch.problem_text(e)))
        if self.release_after:
            ai_jpeg.release()
            if _open_screens == 0:
                ai_mask.release()
        self.progress.emit(len(self.jobs), "")
        self.finished_all.emit(saved, empty, errors)


# ---- preview ----------------------------------------------------------------------
class MaskPreview(QWidget):
    """The picture fitted to the panel, the found area tinted red and the crop outlined."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(360, 300)
        self._pix: QPixmap | None = None
        self._overlay: QPixmap | None = None
        self._box: tuple[int, int, int, int] | None = None
        self._full: tuple[int, int] | None = None
        self._message = ""

    def show_picture(self, pix: QPixmap | None, found: Found | None, box, message: str = ""):
        self._pix, self._box, self._message = pix, box, message
        self._full = found.size if found is not None else None
        self._overlay = None
        if pix is not None and found is not None and found.scores:
            # at most OVERLAY_MAX_SIDE: it's a soft tint, drawn scaled up over the picture
            f = min(1.0, OVERLAY_MAX_SIDE / max(pix.width(), pix.height()))
            ow, oh = max(1, round(pix.width() * f)), max(1, round(pix.height() * f))
            m = cv2.resize(found.mask.view(np.uint8) * np.uint8(120), (ow, oh), interpolation=cv2.INTER_AREA)
            rgba = np.zeros((oh, ow, 4), np.uint8)
            rgba[..., 0] = 237
            rgba[..., 3] = m
            q = QImage(rgba.data, ow, oh, rgba.strides[0], QImage.Format_RGBA8888)
            self._overlay = QPixmap.fromImage(q.copy())
        self.update()

    def set_box(self, box, message: str | None = None):
        self._box = box
        if message is not None:
            self._message = message
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.setRenderHint(QPainter.Antialiasing)
        if self._pix is None:
            p.setPen(QColor(C["muted"]))
            p.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, self._message or "Loading…")
            return
        pw, ph = self._pix.width(), self._pix.height()
        f = min((self.width() - 16) / pw, (self.height() - 16) / ph)
        target = QRectF((self.width() - pw * f) / 2, (self.height() - ph * f) / 2, pw * f, ph * f)
        p.drawPixmap(target, self._pix, QRectF(self._pix.rect()))
        if self._overlay is not None:
            p.drawPixmap(target, self._overlay, QRectF(self._overlay.rect()))
        if self._box is not None and self._full is not None:
            fh, fw = self._full
            x0, y0, x1, y1 = self._box
            sx, sy = target.width() / fw, target.height() / fh
            r = QRectF(target.left() + x0 * sx, target.top() + y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy)
            shade = QColor(0, 0, 0, 150)
            for part in (QRectF(target.left(), target.top(), target.width(), r.top() - target.top()),
                         QRectF(target.left(), r.bottom(), target.width(), target.bottom() - r.bottom()),
                         QRectF(target.left(), r.top(), r.left() - target.left(), r.height()),
                         QRectF(r.right(), r.top(), target.right() - r.right(), r.height())):
                p.fillRect(part, shade)
            # Drawn over the picture and a black shade, so white in both themes.
            p.setPen(QPen(QColor("#f2f2f3"), 2, Qt.DashLine))
            p.drawRect(r)
        if self._message:
            p.setPen(QColor("#f2f2f3"))
            band = QRectF(0, self.height() - 34, self.width(), 30)
            p.fillRect(band.adjusted(8, 0, -8, 0), QColor(0, 0, 0, 170))
            p.drawText(band, Qt.AlignCenter, self._message)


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


class AutoCropDialog(QDialog):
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
        self._found: dict[int, Found | Exception] = {}  # id(item) -> result for self._found_for
        self._found_for: FindSettings | None = None
        self._pix: OrderedDict[int, QPixmap] = OrderedDict()  # id(item) -> preview, last shown last
        self._loading: set[int] = set()
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._emitter = make_emitter(self)
        self._emitter.done.connect(self._on_display)
        self._finder: FindAll | None = None
        self._cropper: CropAll | None = None
        self._starting = ""  # note shown while SAM loads for a Preview
        self._preview_wanted = False  # Preview asked for while a search was still ending
        self._shown: tuple | None = None  # (item, result, picture kind) of what the preview now holds

        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(16)
        lay.addWidget(self._build_settings())
        right = QVBoxLayout()
        right.setSpacing(10)
        panel = QFrame(objectName="PreviewPanel")
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(4, 4, 4, 4)
        self.preview = MaskPreview()
        pl.addWidget(self.preview)
        right.addWidget(panel, 1)
        self.strip = QListWidget()
        self.strip.setViewMode(QListView.IconMode)
        self.strip.setFlow(QListView.LeftToRight)
        self.strip.setWrapping(False)
        self.strip.setMovement(QListView.Static)
        self.strip.setIconSize(QPixmap(ICON_SIDE, ICON_SIDE).size())
        self.strip.setFixedHeight(128)
        self.strip.setHorizontalScrollMode(QListView.ScrollPerPixel)
        for it in items:  # the icons come from a timer below: thousands of them held the screen back for seconds
            li = QListWidgetItem(it.path.name)
            li.setToolTip(str(it.path))
            self.strip.addItem(li)
        self.strip.currentRowChanged.connect(lambda _: self._show_current())
        self.strip.setVisible(len(items) > 1)
        right.addWidget(self.strip)
        lay.addLayout(right, 1)

        self._load_settings()
        self.strip.setCurrentRow(0)
        self._update_buttons()
        self._icon_rows = list(range(len(items)))  # rows still without an icon
        self._icon_timer = QTimer(self)
        self._icon_timer.timeout.connect(self._make_icons)
        self._icon_timer.start(1)
        global _open_screens
        _open_screens += 1
        self._open = True

    # ---- strip icons -----------------------------------------------------------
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
            thumb = it.thumb
            if thumb is None:
                if it.error is None and not it.removed:  # one that couldn't be read never gets a thumbnail
                    waiting.append(row)
                continue
            self.strip.item(row).setIcon(QPixmap.fromImage(imageio.to_qimage(imageio.shrink(thumb, ICON_SIDE))))
            built += 1
        self._icon_rows = waiting
        if not waiting:
            self._icon_timer.stop()
        else:
            self._icon_timer.setInterval(1 if built else 300)

    # ---- settings panel --------------------------------------------------------
    def _build_settings(self) -> QWidget:
        scroll = QScrollArea(widgetResizable=True, frameShape=QFrame.NoFrame)
        scroll.setFixedWidth(400)
        body = QWidget()
        v = QVBoxLayout(body)
        v.setContentsMargins(0, 0, 8, 0)
        v.setSpacing(6)

        v.addWidget(QLabel("What to crop", objectName="Section"))
        self.prompt = QLineEdit(placeholderText="e.g. face, dog, red car")
        self.prompt.setToolTip("Describe what to find, in a few words. Every picture is cropped to it.")
        self.prompt.textChanged.connect(self._find_changed)
        self.prompt.returnPressed.connect(self._preview)
        v.addWidget(self.prompt)

        v.addWidget(QLabel("Finding it (SAM 3.1)", objectName="Section"))
        find = QFormLayout()
        find.setHorizontalSpacing(12)
        self.matches = QComboBox()
        self.matches.addItems(["All matches", "Best match only"])
        self.matches.setToolTip("All matches: the crop covers every match (e.g. every face).\n"
                                "Best match only: just the most confident one.")
        self.confidence = _number(0.05, 1.0, 0.05, 2)
        self.confidence.setToolTip("How sure SAM must be that something matches. Lower finds more, "
                                   "including wrong things; higher finds less.")
        self.mask_threshold = _number(0.05, 0.95, 0.05, 2)
        self.mask_threshold.setToolTip("Mask threshold: pixels SAM is at least this sure about count as part "
                                       "of the match. Lower makes the found area bigger, higher tighter.")
        for label, w in (("Matches", self.matches), ("Confidence", self.confidence),
                         ("Mask threshold", self.mask_threshold)):
            find.addRow(label, w)
        for w in (self.matches, self.confidence, self.mask_threshold):
            (w.currentIndexChanged if isinstance(w, QComboBox) else w.valueChanged).connect(self._find_changed)
        v.addLayout(find)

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
                               "is widened, too wide is made taller. It only ever grows.")
        self.divisible = QSpinBox(minimum=1, maximum=1024)
        self.divisible.setKeyboardTracking(False)
        self.divisible.setButtonSymbols(QSpinBox.NoButtons)
        self.divisible.setToolTip("Grow the crop so its width and height are multiples of this (e.g. 8, 16 or 64 "
                                  "for training). 1 = off.")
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
        self.crop_btn.setToolTip("Pick a folder, then crop every selected picture and save it there")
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
        if shadows:
            note += f" Shadow areas painted on {shadows} picture{'s' * (shadows != 1)} are lifted too."
        if all(is_noop(it.settings(self.globals)) and not it.shadow_edit() for it in self.items):
            note = "Every clean-up setting is 0 for these pictures, so this changes nothing."
        self.cleanup_note.setText(note)

    def _load_settings(self):
        try:
            d = json.loads(str(config.settings().value(SETTINGS_KEY, "{}")))
        except (TypeError, ValueError):
            d = {}
        if not isinstance(d, dict):  # damaged: a list, a number...
            d = {}
        c = CropSettings.from_dict(d["crop"] if isinstance(d.get("crop"), dict) else {})
        widgets = [self.prompt, self.matches, self.confidence, self.mask_threshold, self.padding_mode, self.padding,
                   self.reference, self.aspect, self.divisible, self.cleanup, *self.edges.values()]
        for w in widgets:
            w.blockSignals(True)
        self.prompt.setText(str(d.get("prompt", "")))
        self.matches.setCurrentIndex(1 if d.get("best_only") else 0)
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

    def _save_settings(self):
        f = self.find_settings()
        config.settings().setValue(SETTINGS_KEY, json.dumps({
            "prompt": f.prompt, "best_only": f.best_only, "confidence": f.confidence,
            "mask_threshold": f.mask_threshold, "crop": self.crop_settings().to_dict(),
            "cleanup": self.cleanup.isChecked(),
        }))

    def find_settings(self) -> FindSettings:
        return FindSettings(self.prompt.text().strip(), round(self.confidence.value(), 2),
                            round(self.mask_threshold.value(), 2), self.matches.currentIndex() == 1)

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

    # ---- reacting to changes -----------------------------------------------------
    def _find_changed(self, *_):
        if self._finder is not None and self._finder.find != self.find_settings():
            # a search for the old words would hold Preview up until it had been through every picture;
            # it stops after the current one (what it found so far is kept for those words)
            self._finder.cancel()
        self._update_buttons()
        self._show_current()

    def _crop_changed(self, *_):
        self._show_padding_rows()
        self._show_current()

    def _update_buttons(self):
        busy = self._finder is not None
        has_prompt = bool(self.prompt.text().strip())
        self.preview_btn.setEnabled(has_prompt and not busy)
        # also not while a cancelled crop finishes its last picture: a second one took the place of the running
        # thread, and Qt ended the whole app
        self.crop_btn.setEnabled(has_prompt and not busy and self._cropper is None)

    def _current(self) -> ImageItem | None:
        row = self.strip.currentRow()
        return self.items[row] if 0 <= row < len(self.items) else None

    def _show_current(self):
        it = self._current()
        if it is None:
            return
        fresh = self._found_for == self.find_settings()
        result = self._found.get(id(it)) if fresh else None
        pix = self._pix.get(id(it))
        full = pix is not None
        if full:
            self._pix.move_to_end(id(it))
        else:
            # Its preview was let go. One load at a time: moving quickly along the strip queued every picture
            # passed, and the one on screen came last (_on_display goes on with it).
            if isinstance(result, Found) and not self._loading:
                self._loading.add(id(it))
                self._pool.start(_DisplayLoad(it, self._emitter))
            if it.thumb is not None:
                # only the crop changed since last time: the preview still holds this very thumbnail
                same = (self._shown is not None and self._shown[0] is it and self._shown[1] is result
                        and self._shown[2] == "thumb" and isinstance(result, Found))
                pix = self.preview._pix if same and self.preview._pix is not None else \
                    QPixmap.fromImage(imageio.to_qimage(it.thumb))
        if isinstance(result, Exception):
            self.preview.show_picture(pix, None, None, f"Couldn't check this picture: {batch.problem_text(result)}")
        elif result is None:
            busy = self._finder is not None and fresh
            hint = "Looking…" if busy else (
                "Type what to crop, then press Preview" if not self.prompt.text().strip() else "Press Preview to see the crop")
            self.preview.show_picture(pix, None, None, hint)
        elif not result.scores:
            self.preview.show_picture(pix, result, None, f"Nothing found for “{self._found_for.prompt}”")
        elif (box := crop_box(result.mask, self.crop_settings(), *result.size)) is None:
            self.preview.show_picture(pix, None, None, f"Nothing found for “{self._found_for.prompt}”")
        else:
            x0, y0, x1, y1 = box
            n = len(result.scores)
            msg = (f"{n} match{'es' * (n != 1)} · best {max(result.scores):.0%} · "
                   f"crop {x1 - x0} × {y1 - y0}")
            if pix is not None and pix is self.preview._pix and self._shown is not None \
                    and self._shown[0] is it and self._shown[1] is result:
                self.preview.set_box(box, msg)  # only the crop moved: the picture and tint are as drawn
            else:
                self.preview.show_picture(pix, result, box, msg)
            self._shown = (it, result, "full" if full else "thumb")
            self._update_info()
            return
        self._shown = None
        self._update_info()

    def _update_info(self):
        if self._finder is not None and not self._found:
            self.info.setText(self._starting)
            return
        if self._found_for != self.find_settings() or not self._found:
            self.info.setText("")
            return
        done = [r for r in self._found.values() if isinstance(r, Found)]
        empty = sum(1 for r in done if not r.scores)
        failed = sum(1 for r in self._found.values() if isinstance(r, Exception))
        parts = [f"Checked {len(self._found)} of {len(self.items)}"]
        if empty:
            parts.append(f"nothing found in {empty}")
        if failed:
            parts.append(f"{failed} couldn't be checked")
        self.info.setText(" · ".join(parts) + ".")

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
        if self._found_for != f:
            self._found, self._found_for = {}, f
        # Ones that failed are tried again: the graphics card may have room now, or the file is back.
        self._found = {k: r for k, r in self._found.items() if isinstance(r, Found)}
        todo = [it for it in self.items if id(it) not in self._found]
        cur = self._current()
        if cur in todo:  # the one on screen first
            todo.remove(cur)
            todo.insert(0, cur)
        if not todo:
            self._show_current()
            return
        # shown by _update_info until the first result is in
        self._starting = "" if ai_mask.loaded() else "Starting SAM 3.1… the first time takes up to half a minute."
        self._finder = FindAll(todo, f)
        self._finder.found.connect(self._on_found)
        self._finder.finished_all.connect(self._finder_done)
        self._update_buttons()
        self._show_current()
        self._finder.start()

    def _keep_pix(self, it: ImageItem, pix: QPixmap):
        self._pix[id(it)] = pix
        self._pix.move_to_end(id(it))
        cur = self._current()
        while len(self._pix) > DISPLAY_KEPT:  # oldest first, but never the one on screen
            oldest = next(iter(self._pix))
            if cur is not None and oldest == id(cur):
                self._pix.move_to_end(oldest)
                oldest = next(iter(self._pix))
            del self._pix[oldest]

    def _on_display(self, it: ImageItem, image):
        self._loading.discard(id(it))
        if image is not None:
            self._keep_pix(it, QPixmap.fromImage(image))
        cur = self._current()
        if (image is not None) if cur is it else (cur is not None and id(cur) not in self._pix):
            self._show_current()  # with its preview now, or to load that of the picture moved to meanwhile

    def _on_found(self, it: ImageItem, result, image):
        if self._finder is None or self._finder.find != self._found_for:
            return
        self._found[id(it)] = result
        if image is not None:
            self._keep_pix(it, QPixmap.fromImage(image))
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
        f = self.find_settings()
        if not f.prompt or self._cropper is not None:
            return
        cleanup = self.cleanup.isChecked()
        if cleanup and self.mode == BEST and any(it.value("jpeg", self.globals) for it in self.items) \
                and not ensure_ready(self):
            return
        self._save_settings()
        start = str(config.settings().value(DIR_KEY, "") or self.items[0].path.parent)
        out = QFileDialog.getExistingDirectory(self, "Save the cropped pictures to…", start)
        if not out:
            return
        config.settings().setValue(DIR_KEY, out)
        out_dir = Path(out)
        as_png = saved_as_png(self, "Auto crop", self.items)
        if as_png is None or not self._open:
            return
        dests = output_paths(self.items, out_dir, self.library, self.file_types.value(), as_png)
        # The folder of one that isn't there now isn't listed (its drive may be dead); output_paths keeps its name free
        captions = plan_captions(self.items, dests, out_dir, [it.path for it in self.library if not it.absent])
        if not confirm_replace(self, dests, captions):
            return
        known = self._found if self._found_for == f else {}
        jobs = []
        for it, d in zip(self.items, dests):
            r = known.get(id(it))
            jobs.append((it, d, it.settings(self.globals) if cleanup else None, r if isinstance(r, Found) else None))

        dlg = QProgressDialog("Cropping…", "Cancel", 0, len(jobs), self)
        dlg.setWindowTitle("Auto crop")
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setMinimumWidth(420)
        worker = CropAll(jobs, f, self.crop_settings(), self.mode, captions)
        worker.as_png = {d for it, d in zip(self.items, dests) if it in as_png}
        worker.progress.connect(lambda i, name: (dlg.setValue(i), dlg.setLabelText(f"Cropping {name}…") if name else None))
        dlg.canceled.connect(worker.cancel)
        # Cancel closes the progress window at once, while the picture it's on is still being worked on
        dlg.canceled.connect(lambda: self.info.setText("Stopping…"))

        def finished(saved, empty, errors):
            worker.wait()  # see _finder_done
            self.cropped = self.cropped or saved > 0
            # Its signals hold this function, which holds the worker, this screen and every mask: none of them was
            # freed before the app closed (127 KB a picture for each crop).
            # done() may have put it with the ones still finishing, when the screen closed as the crop ended.
            if worker in _finishing:
                _finishing.remove(worker)
            worker.deleteLater()
            if not self._open:  # the screen was closed meanwhile
                return
            self._cropper = None
            self._update_buttons()
            # What was found is kept as Preview's is, so cropping again with another padding needs no new search;
            # not when the user went on to other words after Cancel (their results must stay).
            if self._found_for != f and self._finder is None and self.find_settings() == f:
                self._found, self._found_for = {}, f
            if self._found_for == f:
                self._found.update(worker.masks)
            self._show_current()
            dlg.reset()
            ai_jpeg.release()  # Best quality's model, if the clean-up used it
            msg = f"Saved {saved} of {len(jobs)} cropped picture(s) to\n{out_dir}" + captions.summary()
            msg += left_out_text(self.left_out)
            if empty:
                msg += f"\n\nNothing found for “{f.prompt}” in {len(empty)}, so they weren't saved:\n" + \
                       "\n".join(f"• {n}" for n in empty[:10]) + ("\n…" if len(empty) > 10 else "")
            if errors:
                msg += problem_list(errors)
            box = QMessageBox(QMessageBox.Warning if (errors or empty) else QMessageBox.Information, "Auto crop", msg,
                              parent=self)
            open_btn = box.addButton("Open folder", QMessageBox.ActionRole)
            box.addButton(QMessageBox.Ok)
            box.exec()
            opened = box.clickedButton() is open_btn
            box.deleteLater()
            dlg.deleteLater()
            if opened:
                from PySide6.QtCore import QUrl
                from PySide6.QtGui import QDesktopServices

                QDesktopServices.openUrl(QUrl.fromLocalFile(str(out_dir)))

        worker.finished_all.connect(finished)
        self._cropper = worker
        self._update_buttons()
        worker.start()

    def done(self, r):
        global _open_screens
        if self._open:
            self._open = False
            _open_screens -= 1
        self._icon_timer.stop()
        self._preview_wanted = False
        finder, self._finder = self._finder, None
        cropper, self._cropper = self._cropper, None  # one still ending after its Cancel
        for t in (finder, cropper):
            if t is None or not t.isRunning():
                continue
            # Not waited for: SAM may still be loading (up to half a minute), and the window hung meanwhile.
            # It stops after the picture it's on, tells this screen nothing, and lets SAM go when it ends.
            t.release_after = True  # before cancel(), so a search that sees the cancel sees this too
            t.cancel()
            for sig in (t.found if t is finder else t.progress, t.finished_all):
                try:
                    sig.disconnect()
                except (RuntimeError, TypeError):
                    pass
            _finishing[:] = [x for x in _finishing if x.isRunning()]
            _finishing.append(t)
        if cropper is not None:
            ai_jpeg.release()  # what its finished() does otherwise
        self._pool.clear()
        self._pool.waitForDone()
        self._pix.clear()
        self._found.clear()
        ai_mask.release()  # SAM holds ~2 GB of GPU memory; it's loaded again next time
        self._save_settings()
        super().done(r)
