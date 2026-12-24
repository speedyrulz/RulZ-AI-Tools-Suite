"""Single-image page: full-size before/after with its own adjustment sliders."""
from __future__ import annotations

from dataclasses import replace

import cv2
from PySide6.QtCore import QRunnable, QThreadPool, QTimer, Qt, Signal
from PySide6.QtGui import QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractSlider, QApplication, QButtonGroup, QCheckBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton,
    QSlider, QVBoxLayout, QWidget,
)

from .. import ai_jpeg, config, imageio
from ..batch import problem_text
from ..filters import ADJUSTMENTS, BALANCED, BEST, is_noop, process
from ..shadows import ShadowEdit
from . import theme
from .ai_setup import cpu_warning
from .compare_view import ERASE, PAINT, SIDE, SLIDER, CompareView
from .controls import AdjustRow, ModeSwitch
from .workers import FullLoad, ImageItem, Process, make_emitter, without_traceback

VIEW_KEY = "compare_mode"
BRUSH_KEY = "shadow_brush"
SHOW_AREAS_KEY = "shadow_show_areas"
SHADOW_TIPS = {
    "strength": "How much the painted shadows are brightened. 100 matches the light around them; lower "
                "leaves some of the shadow.",
    "blend": "How softly the painted area's edge fades into the rest of the picture.",
}


def _brush_fraction(v: int) -> float:
    """Brush slider (1-100) to a radius as a fraction of the picture's longer side: 0.3% to 20%."""
    return 0.003 + 0.197 * (v / 100.0) ** 2


def _pixmap(img) -> QPixmap:
    return QPixmap.fromImage(imageio.to_qimage(img))


# A picture longer than this gets a quick draft from a copy this size while the full-size result is made
# (a 24 MP photo takes seconds a step on the CPU; a screen shows no more than this anyway).
DRAFT_SIDE = 1920


def _screen_copy(img):
    f = DRAFT_SIDE / max(img.shape[:2])
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)


def _draft_text(settings: dict) -> str:
    """What the note under a draft says is still to come: the two steps a shrunken copy leaves out."""
    late = [name for key, name in (("jpeg", "JPEG clean-up"), ("detail", "Detail")) if settings.get(key, 0) > 0]
    if not late:
        return "Draft"
    return f"Draft: {' and '.join(late)} {'show' if len(late) > 1 else 'shows'} when the full-size result is ready"


class DraftProcess(QRunnable):
    """The editor's quick draft: the settings on a screen-sized copy of the picture, without the JPEG clean-up
    and Detail (full_size=False), so it never runs the AI model. It has its own one-thread pool, so it isn't
    queued behind the slow full-size job. The copy is made by the first draft and kept in `screen` (one dict
    per opened picture) for the next ones. Emits (QImage, None) or an Exception."""

    def __init__(self, key, full, screen: dict, settings: dict, mode: str, shadow, emitter):
        super().__init__()
        self.key, self.full, self.screen, self.settings = key, full, screen, settings
        self.mode, self.shadow, self.emitter = mode, shadow, emitter

    def run(self):
        full, screen, emitter = self.full, self.screen, self.emitter
        self.full = self.screen = self.emitter = None  # as in RenderThumb: PySide6 may never free this job
        try:
            small = screen.get("small")
            if small is None:
                small = screen["small"] = _screen_copy(full)
            result = (imageio.to_qimage(process(small, self.settings, self.mode, full_size=False,
                                                shadow=self.shadow)), None)
            del small
        except Exception as e:  # noqa: BLE001
            result = without_traceback(e)
        del full, screen
        emitter.done.emit(self.key, result)


class EditorPage(QWidget):
    back = Signal()
    navigate = Signal(int)  # -1 previous, +1 next
    itemChanged = Signal(object)  # ImageItem whose settings changed
    modeRequested = Signal(str)
    looked = Signal(object)  # ImageItem that has loaded here, so the user sees it

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Page")
        self.item: ImageItem | None = None
        self.globals = {k: d for k, (_, d) in ADJUSTMENTS.items()}
        self.mode = BALANCED
        self._full = None
        self._cache = None  # the JPEG/shadow stage of the last preview (filters.process_cached)
        self._shown_key = None
        self._running = False
        # The quick draft shown until the full-size result is ready (see DraftProcess).
        self._draft_shown = None  # the key of the draft on screen, or None
        self._draft_asked = None  # the key a draft was last asked for
        self._basis = None  # the key of the last full-size result shown for this picture
        # The order settings were asked for in: a result never covers one for settings asked for later.
        self._order = {}
        self._order_n = 0
        self._order_last = None
        self._screen = {}  # the screen-sized copy of this picture, made by the first draft
        self._draft_note = self._ai_note = ""  # the two parts of the message line
        # Bumped whenever the picture changes: results of work for a picture left since are dropped.
        self._gen = 0
        # Loading has its own thread, so the next picture shows at full size straight away instead of
        # waiting for the last one's processing (seconds with a big photo) to finish.
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._loader = QThreadPool(self)
        self._loader.setMaxThreadCount(1)
        self._draft_pool = QThreadPool(self)
        self._draft_pool.setMaxThreadCount(1)
        self._emitter = make_emitter(self)
        self._emitter.done.connect(self._on_done)
        self._load_emitter = make_emitter(self)
        self._load_emitter.done.connect(self._on_loaded)
        self._draft_emitter = make_emitter(self)
        self._draft_emitter.done.connect(self._on_draft)
        self._debounce = QTimer(self, singleShot=True, interval=60, timeout=self._request)

        # top bar
        top = QFrame(objectName="TopBar")
        tl = QHBoxLayout(top)
        tl.setContentsMargins(12, 8, 12, 8)
        tl.setSpacing(8)
        back = QPushButton(theme.icon("back"), "  All images", clicked=lambda: self.back.emit())
        back.setProperty("flat", True)
        self.prev_btn = QPushButton(theme.icon("prev"), "", clicked=lambda: self.navigate.emit(-1))
        self.next_btn = QPushButton(theme.icon("next"), "", clicked=lambda: self.navigate.emit(1))
        for b in (self.prev_btn, self.next_btn):
            b.setProperty("flat", True)
        self.prev_btn.setToolTip("Previous image (Left)")
        self.next_btn.setToolTip("Next image (Right)")
        self.title = QLabel(objectName="H2")
        self.counter = QLabel(objectName="Muted")
        tl.addWidget(back)
        tl.addSpacing(8)
        tl.addWidget(self.prev_btn)
        tl.addWidget(self.next_btn)
        tl.addWidget(self.title)
        tl.addWidget(self.counter)
        tl.addStretch(1)

        seg = QFrame(objectName="Segment")
        sl = QHBoxLayout(seg)
        sl.setContentsMargins(3, 3, 3, 3)
        sl.setSpacing(2)
        self.side_btn = QPushButton("Side by side", checkable=True)
        self.slider_btn = QPushButton("Slider", checkable=True)
        group = QButtonGroup(self)
        for b in (self.side_btn, self.slider_btn):
            group.addButton(b)
            sl.addWidget(b)
        self.side_btn.setToolTip("Original and processed next to each other (V to switch)")
        self.slider_btn.setToolTip("Drag the divider to wipe between original and processed (V to switch)")
        self.side_btn.clicked.connect(lambda: self._set_mode(SIDE))
        self.slider_btn.clicked.connect(lambda: self._set_mode(SLIDER))
        tl.addWidget(seg)
        tl.addSpacing(12)
        self.zoom_label = QLabel(objectName="Muted")
        self.zoom_label.setMinimumWidth(44)
        self.zoom_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        fit = QPushButton("Fit", clicked=lambda: self.view.fit())
        one = QPushButton("100%", clicked=lambda: self.view.set_zoom(1.0))
        fit.setToolTip("Fit the whole image (double-click the image to toggle)")
        one.setToolTip("Actual pixels — best for judging noise and JPEG blocks")
        tl.addWidget(self.zoom_label)
        tl.addWidget(fit)
        tl.addWidget(one)

        self.view = CompareView()
        self.view.zoomChanged.connect(lambda s: self.zoom_label.setText(f"{s * 100:.0f}%"))

        # bottom panel: one row per adjustment
        bottom = QFrame(objectName="BottomBar")
        grid = QGridLayout(bottom)
        grid.setContentsMargins(16, 10, 16, 10)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(6)
        self.rows: dict[str, AdjustRow] = {}
        for r, key in enumerate(ADJUSTMENTS):
            row = AdjustRow(key, with_reset=True)
            row.changed.connect(self._on_slider)
            row.reset.connect(self._reset)
            self.rows[key] = row
            grid.addWidget(row, r, 0)
        self.mode_switch = ModeSwitch()
        self.mode_switch.requested.connect(self.modeRequested)
        jpeg_row = list(ADJUSTMENTS).index("jpeg")
        grid.addWidget(self.mode_switch, jpeg_row, 1)
        self.use_global = QPushButton(theme.icon("reset"), "  Use global for all", clicked=self._reset_all)
        self.use_global.setToolTip("Drop all of this image's own settings and follow the global sliders")
        self.zero_all = QPushButton(theme.icon("reset"), "  Set all to 0", clicked=self._zero_all)
        self.zero_all.setToolTip("Set every slider for this image to 0 (global sliders stay as they are)")
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addWidget(self.zero_all)
        buttons.addWidget(self.use_global)
        grid.addLayout(buttons, len(ADJUSTMENTS) - 1, 1)
        self.message = QLabel(objectName="Muted")
        grid.addWidget(self.message, 0, 1)
        grid.addWidget(self._build_shadow_tools(), len(ADJUSTMENTS), 0, 1, 2)
        grid.setColumnStretch(0, 1)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(top)
        lay.addWidget(self.view, 1)
        lay.addWidget(bottom)

        mode = str(config.settings().value(VIEW_KEY, SIDE))
        self._set_mode(mode if mode in (SIDE, SLIDER) else SIDE, save=False)
        self.view.stroked.connect(self._on_stroke)

        for key, fn in (
            (Qt.Key_Escape, lambda: self._set_tool(None) if self.view.tool else self.back.emit()),
            (Qt.Key_Left, lambda: self._arrow(-1)),
            (Qt.Key_Right, lambda: self._arrow(1)), (Qt.Key_V, self._toggle_mode),
            (Qt.Key_B, lambda: self._set_tool(None if self.view.tool == PAINT else PAINT)),
            (Qt.Key_E, lambda: self._set_tool(None if self.view.tool == ERASE else ERASE)),
            (Qt.Key_BracketLeft, lambda: self.brush.setValue(self.brush.value() - 5)),
            (Qt.Key_BracketRight, lambda: self.brush.setValue(self.brush.value() + 5)),
        ):
            QShortcut(QKeySequence(key), self, fn, context=Qt.WidgetWithChildrenShortcut)
        QShortcut(QKeySequence.Undo, self, self._undo_stroke, context=Qt.WidgetWithChildrenShortcut)

    def _build_shadow_tools(self) -> QWidget:
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 6, 0, 0)
        v.setSpacing(6)
        row = QHBoxLayout()
        row.setSpacing(10)
        title = QLabel("Shadow areas")
        title.setFixedWidth(170)
        title.setToolTip("Paint over shadows to brighten them to match the light around them. Texture and "
                         "contrast are kept, the edge blends in, and a blue shadow tint is matched too.")
        seg = QFrame(objectName="Segment")
        sl = QHBoxLayout(seg)
        sl.setContentsMargins(3, 3, 3, 3)
        sl.setSpacing(2)
        self.paint_btn = QPushButton("Paint", checkable=True)
        self.erase_btn = QPushButton("Erase", checkable=True)
        self.paint_btn.setToolTip("Paint over a shadow to brighten it (B). Right-drag to move the picture.")
        self.erase_btn.setToolTip("Rub out part of what you painted (E)")
        for b, tool in ((self.paint_btn, PAINT), (self.erase_btn, ERASE)):
            sl.addWidget(b)
            b.clicked.connect(lambda on, t=tool: self._set_tool(t if on else None))
        brush_label = QLabel("Brush", objectName="Muted")
        self.brush = QSlider(Qt.Horizontal, minimum=1, maximum=100)
        self.brush.setFixedWidth(150)
        self.brush.setToolTip("Brush size ([ and ] keys)")
        self.brush.setValue(config.stored_int(BRUSH_KEY, 40, 1, 100))
        self.brush.valueChanged.connect(self._brush_changed)
        self.view.set_brush(_brush_fraction(self.brush.value()))
        self.show_areas = QCheckBox("Show areas")
        self.show_areas.setToolTip("Tint the painted areas red on the original (always shown while painting)")
        self.show_areas.setChecked(str(config.settings().value(SHOW_AREAS_KEY, "false")).lower() == "true")
        self.show_areas.toggled.connect(self._show_areas_changed)
        self.view.set_show_areas(self.show_areas.isChecked())
        self.spots = QCheckBox("Keep lit spots")
        self.spots.setToolTip("Leave lit spots in the painted shadows lit, like sun through leaves (this picture). "
                              "Off, they're brightened like a bright thing in the shadow. On, a thing in the shadow "
                              "about as bright as sunlit ground isn't brightened either.")
        self.spots.clicked.connect(self._spots_changed)
        self.undo_btn = QPushButton(theme.icon("reset"), "  Undo", clicked=self._undo_stroke)
        self.undo_btn.setToolTip("Take back the last stroke (Ctrl+Z)")
        self.clear_btn = QPushButton(theme.icon("clear"), "  Clear", clicked=self._clear_strokes)
        self.clear_btn.setToolTip("Remove all painted shadow areas from this picture")
        row.addWidget(title)
        row.addWidget(seg)
        row.addSpacing(8)
        row.addWidget(brush_label)
        row.addWidget(self.brush)
        row.addSpacing(8)
        row.addWidget(self.show_areas)
        row.addWidget(self.spots)
        row.addStretch(1)
        row.addWidget(self.undo_btn)
        row.addWidget(self.clear_btn)
        v.addLayout(row)
        sliders = QHBoxLayout()
        sliders.setSpacing(24)
        self.shadow_rows: dict[str, AdjustRow] = {}
        for key, label in (("strength", "Shadow lift"), ("blend", "Edge blend")):
            r = AdjustRow(key, label=label, tip=SHADOW_TIPS[key])
            r.changed.connect(self._on_shadow_slider)
            self.shadow_rows[key] = r
            sliders.addWidget(r, 1)
        v.addLayout(sliders)
        return box

    def _arrow(self, step: int):
        """Left/Right: the next or previous picture, but a slider just dragged (it keeps the keyboard) is
        nudged instead, as sliders usually are; before, the key opened another picture."""
        w = QApplication.focusWidget()
        if isinstance(w, QAbstractSlider):
            w.triggerAction(QAbstractSlider.SliderSingleStepAdd if step > 0 else QAbstractSlider.SliderSingleStepSub)
        else:
            self.navigate.emit(step)

    # ---- shadow areas ------------------------------------------------------
    def _set_tool(self, tool: str | None):
        self.paint_btn.setChecked(tool == PAINT)
        self.erase_btn.setChecked(tool == ERASE)
        self.view.set_tool(tool)
        self.view.setFocus()

    def _brush_changed(self, v: int):
        config.settings().setValue(BRUSH_KEY, v)
        self.view.set_brush(_brush_fraction(v))

    def _show_areas_changed(self, on: bool):
        config.settings().setValue(SHOW_AREAS_KEY, "true" if on else "false")
        self.view.set_show_areas(on)

    def _spots_changed(self, on: bool):
        if self.item is not None:
            self._set_shadow(replace(self._shadow(), spots=on))

    def _shadow(self) -> ShadowEdit:
        return self.item.shadow if self.item.shadow is not None else ShadowEdit()

    def _set_shadow(self, edit: ShadowEdit | None):
        self.item.shadow = edit
        self.view.set_shadow(edit)
        self._changed()

    def _on_stroke(self, stroke):
        if self.item is None:
            return
        if stroke.erase and not self._shadow().strokes:
            return  # nothing to rub out
        edit = self._shadow()
        self._set_shadow(replace(edit, strokes=edit.strokes + (stroke,)))

    def _undo_stroke(self):
        if self.item is not None and self._shadow().strokes:
            edit = self._shadow()
            self._set_shadow(replace(edit, strokes=edit.strokes[:-1]))

    def _clear_strokes(self):
        if self.item is not None and self._shadow().strokes:
            self._set_shadow(replace(self._shadow(), strokes=()))

    def _on_shadow_slider(self, key: str, v: int):
        if self.item is not None:
            self._set_shadow(replace(self._shadow(), **{key: v}))

    # ---- compare mode -----------------------------------------------------
    def _set_mode(self, mode: str, save: bool = True):
        (self.side_btn if mode == SIDE else self.slider_btn).setChecked(True)
        self.view.set_mode(mode)
        if save:
            config.settings().setValue(VIEW_KEY, mode)

    def _toggle_mode(self):
        self._set_mode(SLIDER if self.view.mode == SIDE else SIDE)

    # ---- opening ---------------------------------------------------------
    def open(self, item: ImageItem, index: int, total: int, globals_: dict, mode: str):
        self.item = item
        self.globals = dict(globals_)
        self.mode = mode
        self.mode_switch.set_mode(mode)
        self._leave()
        self._shown_key = None
        self.message.setWordWrap(False)
        self.message.setText("")
        self.title.setText(item.path.name)
        self.title.setToolTip(str(item.path))
        self.set_position(index, total)
        self._sync_controls()
        thumb = _pixmap(item.thumb) if item.thumb is not None else None
        self.view.set_shadow(None)
        self.view.set_images(thumb, item.preview if item.preview_key is not None else None)
        self.view.set_shadow(item.shadow)
        self.view.set_busy(True)
        self._loader.start(FullLoad(item, self._load_emitter, (self._gen, item)))
        self.view.setFocus()

    def set_position(self, index: int, total: int):
        """The "i / total" counter and the Previous/Next buttons; also after pictures were added while open."""
        self.counter.setText(f"{index + 1} / {total}")
        self.prev_btn.setEnabled(index > 0)
        self.next_btn.setEnabled(index < total - 1)

    def set_globals(self, globals_: dict, mode: str):
        self.globals = dict(globals_)
        self.mode = mode
        self.mode_switch.set_mode(mode)
        if self.item is not None:
            self._sync_controls()
            self._debounce.start()

    def close_image(self):
        self.item = None
        self._leave()
        self.view.set_images(None, None)

    def _leave(self):
        """Forget the current picture's work: what's queued for it is dropped, and what's running is ignored
        when it ends (it can't be stopped halfway), so the next picture's work goes first."""
        self.view.cancel_stroke()  # a stroke still being painted on it would land on the next picture
        self._gen += 1
        self._running = False
        self._full = self._cache = None
        self._draft_shown = self._draft_asked = self._basis = None
        self._order, self._order_n, self._order_last = {}, 0, None
        self._screen = {}  # a job still running writes into the old one
        self._draft_note = self._ai_note = ""
        self._loader.clear()
        self._pool.clear()
        self._draft_pool.clear()

    def shutdown(self):
        """Stop background work before the window goes away."""
        self.close_image()
        self._debounce.stop()
        for pool in (self._loader, self._pool, self._draft_pool):
            pool.clear()
            pool.waitForDone()

    def _sync_controls(self):
        it = self.item
        for key, row in self.rows.items():
            row.set_value(it.value(key, self.globals), key in it.custom, self.globals[key])
        self.use_global.setEnabled(bool(it.custom))
        edit = self._shadow()
        for key, row in self.shadow_rows.items():
            row.set_value(getattr(edit, key))
        self.spots.setChecked(edit.spots)  # emits no `clicked`
        self.undo_btn.setEnabled(bool(edit.strokes))
        self.clear_btn.setEnabled(bool(edit.strokes))

    # ---- settings --------------------------------------------------------
    def _on_slider(self, key: str, v: int):
        if self.item is None:
            return
        self.item.custom[key] = v
        self._changed()

    def _reset(self, key: str):
        if self.item is not None:
            self.item.custom.pop(key, None)
            self._changed()

    def _reset_all(self):
        if self.item is not None:
            self.item.custom.clear()
            self._changed()

    def _zero_all(self):
        if self.item is not None:
            self.item.custom.update(dict.fromkeys(ADJUSTMENTS, 0))
            self._changed()

    def _changed(self):
        self._sync_controls()
        self.itemChanged.emit(self.item)
        self._debounce.start()

    # ---- processing ------------------------------------------------------
    def _wanted(self):
        settings = self.item.settings(self.globals)
        return (tuple(sorted(settings.items())), (self.mode if settings.get("jpeg") else BALANCED),
                self.item.shadow_edit())

    def _request(self):
        if self.item is None or self._full is None:
            return
        key = self._wanted()
        if key != self._order_last:  # asked for again after others counts as new
            self._order_n += 1
            self._order[key] = self._order_n
            self._order_last = key
        self._request_draft(key)  # also while the full-size job runs: the latest values show soonest
        if self._running:
            return  # _on_done asks again with the latest values
        if key == self._shown_key:
            self.view.set_busy(False)
            return
        self._running = True
        self.view.set_busy(True)
        if key[1] == BEST:
            self._show_ai_busy()
            if ai_jpeg.device() is None:  # the model is still loading: look again once it knows its device
                QTimer.singleShot(1000, self._refresh_ai_busy)
        # Handed over, not shared: the old cache (hundreds of MB) can go while the job makes the new one, which
        # _on_done keeps. Only one job runs at a time.
        cache, self._cache = self._cache, None
        self._pool.start(Process((self._gen, key), self._full, dict(key[0]), key[1], self._emitter, key[2], cache))

    def _request_draft(self, key):
        """A quick draft of `key` from the screen-sized copy, unless the full result for it is on screen, a draft
        for it was asked for already, nothing would change, or the picture is small enough to be as quick."""
        if key == self._shown_key or key == self._draft_asked or (is_noop(dict(key[0])) and key[2] is None):
            return
        if max(self._full.shape[:2]) <= DRAFT_SIDE:
            return
        if not self._truer(dict(key[0]), key):
            return
        self._draft_asked = key
        self._draft_pool.clear()  # drafts waiting for an older key are of no use now
        self._draft_pool.start(DraftProcess((self._gen, key), self._full, self._screen, dict(key[0]), key[1],
                                            key[2], self._draft_emitter))

    def _truer(self, settings: dict, key) -> bool:
        """Whether a draft would show something truer than what is on screen. A draft leaves out the JPEG clean-up
        and Detail, so it must not replace a full result that has them, nor stand in for them (the unprocessed
        picture): before any result, only color noise or shadow areas make it worth showing; after one, only
        when just those two changed and the result on screen had no JPEG clean-up or Detail to lose."""
        if self._basis is None:
            return bool(settings.get("color", 0) or key[2] is not None)
        old = dict(self._basis[0])
        same = all(settings.get(k, 0) == old.get(k, 0) for k in set(settings) | set(old) if k != "color")
        return same and key[1] == self._basis[1] and not old.get("jpeg", 0) and not old.get("detail", 0)

    def _show_message(self):
        self.message.setText(" ".join(t for t in (self._draft_note, self._ai_note) if t))

    def _show_ai_busy(self):
        # On the CPU (no CUDA) a picture takes minutes, not seconds: say so, or it looks stuck.
        warning = cpu_warning()
        self._ai_note = f"AI is working… {warning}" if warning else "AI is working… a few seconds"
        self._show_message()

    def _refresh_ai_busy(self):
        if self._running and self.mode == BEST and ai_jpeg.device() is None:
            QTimer.singleShot(1000, self._refresh_ai_busy)  # still loading
        if self._running and self._ai_note:
            self._show_ai_busy()

    def _on_loaded(self, key, result):
        gen, item = key
        if gen != self._gen:
            return  # a picture left since
        if isinstance(result, Exception):
            self.view.set_busy(False)
            self.message.setWordWrap(True)  # on one line, a long reason made the whole window wider
            self.message.setText(f"Couldn't open: {problem_text(result)}")
            return
        self._full, image = result
        self.view.set_images(QPixmap.fromImage(image), None)
        self.view.set_busy(True)
        self._request()
        self.looked.emit(item)

    def _on_draft(self, key, result):
        gen, drafted = key
        if gen != self._gen or self.item is None or self._full is None or isinstance(result, Exception):
            return  # a picture left since; or no draft: the full-size result comes anyway
        if drafted != self._wanted() or drafted == self._shown_key:
            return  # the settings moved on, or its full-size result is already on screen
        if not self._truer(dict(drafted[0]), drafted):
            return  # a full-size result with JPEG clean-up or Detail came in since: a draft would lose them
        self._shown_key = None  # what's on screen is not the full-size result of any settings
        self._draft_shown = drafted
        self.view.set_processed(QPixmap.fromImage(result[0]))
        self._draft_note = _draft_text(dict(drafted[0]))
        self._show_message()

    def _on_done(self, key, result):
        gen, wanted = key
        if wanted[1] == BEST and self.mode != BEST:
            # Best quality was left while this job still waited for the model: it loaded it again after the
            # switch had let it go, and nothing else would hand the GPU memory back.
            ai_jpeg.release()
        if gen != self._gen:
            return  # for a picture left since; this one's own work is already queued or running
        self._running = False
        self._ai_note = ""
        if self.item is not None and self._full is not None:
            if isinstance(result, Exception):
                if wanted == self._wanted():
                    if self._draft_shown is not None:
                        # The draft on screen may be of other settings (the user went back to these while it
                        # showed): don't leave it there as if it were these settings' result.
                        self.view.set_processed(None)
                    self._draft_shown = None
                    self._draft_note = ""
                    self.message.setText(f"Couldn't process: {problem_text(result)}")
                    self._shown_key = wanted  # don't retry the same failing settings in a loop
                # else: settings the user has left since failed; what is shown for the current ones stays, and
                # their own job starts below
            else:
                image, self._cache = result
                if self._draft_shown is not None and self._draft_shown != wanted \
                        and self._order.get(self._draft_shown, 0) > self._order.get(wanted, 0):
                    self._show_message()  # the draft on screen is for settings asked for after this result's
                else:
                    self._draft_shown = None
                    self._draft_note = ""
                    self._show_message()
                    self._shown_key = self._basis = wanted
                    self.view.set_processed(None if image is None else QPixmap.fromImage(image))
        self._request()
        if self.item is not None and self._shown_key == self._wanted():
            self.view.set_busy(False)
