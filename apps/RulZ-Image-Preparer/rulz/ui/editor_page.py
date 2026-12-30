"""Single-image page: full-size before/after with its own adjustment sliders, and the Shadow and Remove brushes.

What is painted with the Remove brush is filled first, on a thread of its own (workers.FillLoad); all the other steps
start from the filled picture. Until it is there they go on from the one before, and the view says so.
"""
from __future__ import annotations

import threading
from dataclasses import replace

import cv2
from PySide6.QtCore import QRunnable, QThreadPool, QTimer, Qt, Signal
from PySide6.QtGui import QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractButton, QAbstractSlider, QApplication, QButtonGroup, QCheckBox, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QPushButton, QSlider, QStackedWidget, QVBoxLayout, QWidget,
)

from .. import ai_jpeg, config, imageio, remove
from ..ai_jpeg import Cancelled
from ..batch import problem_text
from ..filters import ADJUSTMENTS, BALANCED, BEST, is_noop, process
from ..remove import RemoveEdit
from ..shadows import ShadowEdit
from . import theme
from .ai_setup import cpu_warning, ensure_remove_ready
from .compare_view import ERASE, PAINT, REMOVE, SHADOW, SIDE, SLIDER, CompareView
from .controls import AdjustRow, ModeSwitch
from .workers import (
    CLOSE_WAIT_MS, STOPPED, FillLoad, FullLoad, ImageItem, Process, make_emitter, make_fill_emitter, without_traceback,
)

VIEW_KEY = "compare_mode"
BRUSH_KEYS = {SHADOW: ("shadow_brush", 40), REMOVE: ("remove_brush", 25)}  # each brush's own size, and its first one
SHOW_AREAS_KEY = "shadow_show_areas"
SHADOW_TIPS = {
    "strength": "How much the painted shadows are brightened. 100 matches the light around them; lower "
                "leaves some of the shadow.",
    "blend": "How softly the painted area's edge fades into the rest of the picture.",
}
PAINT_TIPS = {
    SHADOW: "Paint over a shadow to brighten it (B). Right-drag to move the picture.",
    REMOVE: "Paint over a watermark, a date or text to take it away (B). Right-drag to move the picture.\n"
            "It is filled when you let go. Only change pictures you have the right to change.",
}
CLEAR_TIPS = {
    SHADOW: "Remove all painted shadow areas from this picture",
    REMOVE: "Forget all you painted on this picture with the Remove brush: it shows what was there again",
}
REMOVE_HINT = ("Paint a bit wider than the mark. What was hidden is made up. Don't use it on eyes, faces or text you "
               "need.")
FILE_CHANGED = "The file has changed since you opened it here. Go back and open the picture again."
# After a stroke it waits this long before it fills, for the next one: a run of the model can't be stopped halfway
# (2 to 6 seconds), and the next stroke's fill would have to wait for it.
FILL_DELAY = 350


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
    filled = Signal(object)  # ImageItem whose thumbnail was made anew, with its Remove areas filled

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Page")
        self.item: ImageItem | None = None
        self.globals = {k: d for k, (_, d) in ADJUSTMENTS.items()}
        self.mode = BALANCED
        self._original = None  # the picture as it is in its file
        self._full = None  # what the preview is made from: the same, or with its Remove areas filled
        self._base = 0  # which of these it is: 0 for the original, else a number of its own for each filled one
        self._base_n = 0
        self._base_edit: RemoveEdit | None = None  # the strokes that are filled in it
        # Filling: the event that stops the fill of the strokes as they are now (None: none is wanted or running), the
        # number it has, how far it is, and why there is none
        self._fill_stop: threading.Event | None = None
        self._fill_n = 0
        self._fill_progress: tuple[int, int] | None = None
        self._fill_problem = ""
        self._fill_result = None  # (strokes, picture, QImage) that came before the original was loaded
        self._stand_in: QPixmap | None = None  # the filled thumbnail, for the moment until the filled picture is there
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
        # Two at once, as one that is stopped ends late: what is kept from before needs no model and is there at once.
        # The model itself only ever does one picture at a time.
        self._fill_pool = QThreadPool(self)
        self._fill_pool.setMaxThreadCount(2)
        self._fill_emitter = make_fill_emitter(self)
        self._fill_emitter.done.connect(self._on_filled)
        self._fill_emitter.progress.connect(self._on_fill_progress)
        self._fill_timer = QTimer(self, singleShot=True, timeout=self._start_fill)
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
        self.prev_btn.setAccessibleName("Previous image")
        self.next_btn.setAccessibleName("Next image")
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
        grid.addWidget(self._build_brush_tools(), len(ADJUSTMENTS), 0, 1, 2)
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
            (Qt.SHIFT | Qt.Key_Left, lambda: self.view.move_divider(-1)),
            (Qt.SHIFT | Qt.Key_Right, lambda: self.view.move_divider(1)),
            (Qt.Key_B, lambda: self._set_tool(None if self.view.tool == PAINT else PAINT)),
            (Qt.Key_E, lambda: self._set_tool(None if self.view.tool == ERASE else ERASE)),
            (Qt.Key_R, lambda: self._choose_brush(SHADOW if self.kind == REMOVE else REMOVE)),
            (Qt.Key_BracketLeft, lambda: self.brush.setValue(self.brush.value() - 5)),
            (Qt.Key_BracketRight, lambda: self.brush.setValue(self.brush.value() + 5)),
        ):
            QShortcut(QKeySequence(key), self, fn, context=Qt.WidgetWithChildrenShortcut)
        QShortcut(QKeySequence.Undo, self, self._undo_stroke, context=Qt.WidgetWithChildrenShortcut)

    def _build_brush_tools(self) -> QWidget:
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 6, 0, 0)
        v.setSpacing(6)
        row = QHBoxLayout()
        row.setSpacing(10)
        kinds = QFrame(objectName="Segment")
        kinds.setMinimumWidth(170)  # as wide as the sliders' names
        kl = QHBoxLayout(kinds)
        kl.setContentsMargins(3, 3, 3, 3)
        kl.setSpacing(2)
        self.kind = SHADOW
        self.kind_btns = {SHADOW: QPushButton("Shadow", checkable=True, checked=True),
                          REMOVE: QPushButton("Remove", checkable=True)}
        self.kind_btns[SHADOW].setToolTip(
            "Paint over shadows to brighten them to match the light around them. Texture and contrast are kept, the "
            "edge blends in, and a blue shadow tint is matched too. (R to switch)")
        self.kind_btns[REMOVE].setToolTip(
            "Paint over a watermark, a date or text: it is filled with what could have been there. Only for pictures "
            "you have the right to change. (R to switch)")
        for kind, b in self.kind_btns.items():
            kl.addWidget(b)
            b.clicked.connect(lambda _=False, k=kind: self._choose_brush(k))
        seg = QFrame(objectName="Segment")
        sl = QHBoxLayout(seg)
        sl.setContentsMargins(3, 3, 3, 3)
        sl.setSpacing(2)
        self.paint_btn = QPushButton("Paint", checkable=True)
        self.erase_btn = QPushButton("Erase", checkable=True)
        self.erase_btn.setToolTip("Rub out part of what you painted (E)")
        for b, tool in ((self.paint_btn, PAINT), (self.erase_btn, ERASE)):
            sl.addWidget(b)
            b.clicked.connect(lambda on, t=tool: self._set_tool(t if on else None))
        brush_label = QLabel("Brush", objectName="Muted")
        self.brush = QSlider(Qt.Horizontal, minimum=1, maximum=100)
        self.brush.setFixedWidth(150)
        self.brush.setToolTip("Brush size ([ and ] keys)")
        self.brush.setAccessibleName("Brush size")
        self.brush.valueChanged.connect(self._brush_changed)
        self.show_areas = QCheckBox("Show areas")
        self.show_areas.setToolTip("Show the areas painted with this brush (always shown while painting)")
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
        row.addWidget(kinds)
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
        self.brush_page = QStackedWidget()  # what belongs to one brush
        page = QWidget()
        sliders = QHBoxLayout(page)
        sliders.setContentsMargins(0, 0, 0, 0)
        sliders.setSpacing(24)
        self.shadow_rows: dict[str, AdjustRow] = {}
        for key, label in (("strength", "Shadow lift"), ("blend", "Edge blend")):
            r = AdjustRow(key, label=label, tip=SHADOW_TIPS[key])
            r.changed.connect(self._on_shadow_slider)
            self.shadow_rows[key] = r
            sliders.addWidget(r, 1)
        self.brush_page.addWidget(page)
        page = QWidget()
        fl = QHBoxLayout(page)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.setSpacing(12)
        self.remove_hint = QLabel(REMOVE_HINT, objectName="Note")
        self.fill_note = QLabel(objectName="Note")
        self.fill_note.setWordWrap(True)  # a reason can be long: two lines fit
        self.fill_btn = QPushButton("Cancel", clicked=self._fill_clicked)
        fl.addWidget(self.remove_hint)
        fl.addWidget(self.fill_note, 1)
        fl.addWidget(self.fill_btn)
        self.brush_page.addWidget(page)
        # One height whatever it says and whichever brush it is, or the picture above would jump
        self.brush_page.setFixedHeight(max(self.brush_page.widget(i).sizeHint().height() for i in (0, 1)))
        v.addWidget(self.brush_page)
        self._show_brush(SHADOW)
        return box

    def _arrow(self, step: int):
        """Left/Right: the next or previous picture, but a slider just dragged (it keeps the keyboard) is
        nudged instead, as sliders usually are; before, the key opened another picture. A switch reached with Tab
        (one Tab stop for all its buttons) goes to its next button."""
        w = QApplication.focusWidget()
        group = w.group() if isinstance(w, QAbstractButton) else None
        if isinstance(w, QAbstractSlider):
            w.triggerAction(QAbstractSlider.SliderSingleStepAdd if step > 0 else QAbstractSlider.SliderSingleStepSub)
        elif group is not None and group.exclusive() and group.checkedButton() is not None:
            buttons = group.buttons()
            i = buttons.index(group.checkedButton()) + step
            if 0 <= i < len(buttons):
                buttons[i].click()
                if QApplication.focusWidget() is w:  # it stays on the one that is on: the change may be refused
                    group.checkedButton().setFocus(Qt.TabFocusReason)
        else:
            self.navigate.emit(step)

    # ---- the brushes -------------------------------------------------------
    def _choose_brush(self, kind: str):
        """The Shadow or the Remove brush. The second needs its setup, which is offered here. Without it, the brush is
        only shown for a picture that has its strokes, so that they can be undone."""
        if kind == REMOVE and self.kind != REMOVE and not self._remove_ready():
            if self.item is None or self.item.remove is None:
                kind = SHADOW
            else:
                self._set_tool(None)
        self._show_brush(kind)
        if self.item is not None:
            self._sync_controls()
            self._sync_fill()
        self.view.setFocus()

    def _remove_ready(self) -> bool:
        """Whether the Remove brush can be used; its setup is offered where it can't. What this picture still misses is
        filled then."""
        if remove.ready():
            return True
        if not ensure_remove_ready(self.window()):
            return False
        self._want_fill()
        return True

    def _show_brush(self, kind: str):
        self.kind = kind
        for k, b in self.kind_btns.items():
            b.setChecked(k == kind)
        self.brush_page.setCurrentIndex(int(kind == REMOVE))
        self.spots.setVisible(kind == SHADOW)
        self.paint_btn.setToolTip(PAINT_TIPS[kind])
        self.clear_btn.setToolTip(CLEAR_TIPS[kind])
        self.view.set_kind(kind)
        key, first = BRUSH_KEYS[kind]
        self.brush.blockSignals(True)
        self.brush.setValue(config.stored_int(key, first, 1, 100))
        self.brush.blockSignals(False)
        self.view.set_brush(_brush_fraction(self.brush.value()))

    def _set_tool(self, tool: str | None):
        if tool and self.kind == REMOVE and not self._remove_ready():
            tool = None
        self.paint_btn.setChecked(tool == PAINT)
        self.erase_btn.setChecked(tool == ERASE)
        self.view.set_tool(tool)
        self.view.setFocus()

    def _brush_changed(self, v: int):
        config.settings().setValue(BRUSH_KEYS[self.kind][0], v)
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

    def _strokes(self) -> tuple:
        """What is painted on this picture with the chosen brush."""
        if self.item is None:
            return ()
        edit = self._shadow() if self.kind == SHADOW else self.item.remove
        return edit.strokes if edit is not None else ()

    def _set_strokes(self, strokes: tuple, fill_after: int = 0):
        if self.kind == SHADOW:
            self._set_shadow(replace(self._shadow(), strokes=strokes))
            return
        self.item.remove = RemoveEdit(strokes) if strokes else None
        self._stand_in = None  # it was made for the strokes before
        self.view.set_removed(self.item.remove)
        self._want_fill(fill_after)
        self._changed()

    def _on_stroke(self, stroke):
        if self.item is None or stroke.erase and not self._strokes():  # nothing to rub out
            return
        self._set_strokes(self._strokes() + (stroke,), FILL_DELAY)

    def _undo_stroke(self):
        if self._strokes():
            self._set_strokes(self._strokes()[:-1])

    def _clear_strokes(self):
        if self._strokes():
            self._set_strokes(())

    def _on_shadow_slider(self, key: str, v: int):
        if self.item is not None:
            self._set_shadow(replace(self._shadow(), **{key: v}))

    # ---- filling the Remove areas -------------------------------------------
    def _want_fill(self, after: int = 0):
        """The Remove strokes changed or came with the picture: have them filled as they are now, `after` ms from now.
        What is being filled for the strokes as they were is stopped."""
        self._stop_fill()
        self._fill_problem = ""
        if self.item is None:
            return
        edit = self.item.remove_edit()
        if edit is None:
            if self._base:
                self._start_from(self._original, None, None)
        elif edit != self._base_edit:
            if self.item.unfilled is not None and self.item.unfilled[:2] == (edit, STOPPED):  # the user starts it again
                self._give_up(STOPPED)
            else:
                self._fill_stop = threading.Event()
                if after:
                    self._fill_timer.start(after)
                else:
                    self._start_fill()
        self._sync_fill()

    def _give_up(self, why: str):
        """The strokes as they are now aren't filled. Then the preview goes back to the original: one filled for the
        strokes before could show a mark as gone that a save now leaves in, as after Undo."""
        self._fill_problem = why
        if self._base:
            self._start_from(self._original, None, None)

    def _stop_fill(self):
        self._fill_timer.stop()
        if self._fill_stop is not None:
            self._fill_stop.set()
        self._fill_stop = self._fill_progress = self._fill_result = None
        self._fill_n += 1  # what it still sends is of no use

    def _start_fill(self):
        if self.view.painting:  # the next stroke already: that one's end starts it, or this when it missed
            self._fill_timer.start(FILL_DELAY)
            return
        item, edit = self.item, self.item.remove_edit()
        self._fill_pool.start(FillLoad(item, edit, self._fill_emitter, (self._fill_n, item, edit), self._fill_stop))

    def _on_fill_progress(self, key, done: int, total: int):
        if key[0] == self._fill_n:
            self._fill_progress = done, total
            self._sync_fill()
            self._request()  # it may have been waiting for this: see _filling_shortly()

    def _on_filled(self, key, result):
        n, item, edit = key
        if not isinstance(result, Exception):
            self.filled.emit(item)
            if item.unfilled is not None and item.unfilled[:2] == (edit, STOPPED):
                item.unfilled = None  # Cancel came during the last run, which can't be stopped: it is filled after all
                if item is self.item and edit == item.remove_edit() and self._fill_stop is None:
                    self._fill_problem = ""
                    n = self._fill_n
        if n != self._fill_n:
            return  # of strokes or a picture left since
        self._fill_stop = self._fill_progress = None
        if isinstance(result, Exception):
            item.not_filled(edit, result)
            self._give_up(item.fill_problem() or problem_text(result))
        else:
            self._fill_result = edit, *result
            if self._original is not None:
                self._take_filled()
        self._sync_fill()
        self._request()

    def _take_filled(self):
        """The filled picture and the original are both there."""
        (edit, img, image), self._fill_result = self._fill_result, None
        if img.shape != self._original.shape:
            self._give_up(FILE_CHANGED)
        else:
            self._start_from(img, image, edit)

    def _start_from(self, img, image, edit: RemoveEdit | None):
        """Make the preview from this picture from now on. image: its QImage, None for the original."""
        if edit is None:
            self._base = 0
        else:
            self._base = self._base_n = self._base_n + 1
        self._full, self._base_edit = img, edit
        self._cache = None  # what process_cached keeps doesn't say of which picture it is
        self._screen = {}
        self._draft_shown = self._draft_asked = self._basis = None
        # It shows at once, instead of the old one until all the steps are done.
        key = self._wanted()
        plain = is_noop(dict(key[0])) and key[2] is None
        self._shown_key = self._basis = key if plain else None
        self._draft_note = "" if plain else _draft_text(dict(key[0]))
        self._show_message()
        self.view.set_processed(None if image is None else QPixmap.fromImage(image))
        self.view.set_busy(not plain)

    def _filling_shortly(self) -> bool:
        """A fill was started and hasn't come to the model yet. What was filled before is there in a moment, so the
        first preview waits for that rather than being made twice."""
        nothing_yet = self._basis is None and self._draft_shown is None
        return self._fill_stop is not None and self._fill_progress is None and nothing_yet

    def _sync_fill(self):
        """Say how far the filling is, beside the brush and in the view."""
        progress, why = self._fill_progress, self._fill_problem
        filling = self._fill_stop is not None
        if filling:
            many = progress is not None and progress[1] > 1
            text = f"Filling… {min(progress[0] + 1, progress[1])} of {progress[1]}" if many else "Filling…"
            short = "" if self._shows_filled_thumb() else text
        else:
            text = "Not filled yet" if why == STOPPED else f"Not filled. {why}" if why else ""
            short = "Not filled yet" if why == STOPPED else "Not filled" if why else ""
            if short and self.kind == SHADOW:
                short += " (see Remove)"  # the reason and the button are beside that brush
        self.view.set_note(short, bool(why))
        warn = bool(why) and why != STOPPED
        self.remove_hint.setVisible(not warn)
        self.fill_note.setText(text)
        self.fill_note.setToolTip(text if warn else "")
        if self.fill_note.property("warn") != warn:
            self.fill_note.setProperty("warn", warn)
            self.fill_note.style().unpolish(self.fill_note)
            self.fill_note.style().polish(self.fill_note)
        # Without a chance that it is over by now, the same strokes only give the same answer again
        again = why == STOPPED or warn and self.item.unfilled is not None and self.item.unfilled[1:] == (why, True)
        if filling or again:
            self.fill_btn.setText("Cancel" if filling else "Fill" if remove.ready() else "Set up…")
        self.fill_btn.setVisible(filling or again)

    def _shows_filled_thumb(self) -> bool:
        """The picture was just opened, and its filled thumbnail stands in until the full-size one is there."""
        return self._filling_shortly() and self._stand_in is not None

    def _fill_clicked(self):
        if self.item is None:
            return
        if self._fill_stop is not None:
            self.item.not_filled(self.item.remove_edit(), Cancelled())
            self._want_fill()  # which stops it, and leaves it so
        elif self._remove_ready() and self.item is not None and self._fill_stop is None:  # else it has just started
            self.item.unfilled = None
            self._want_fill()
        self.view.setFocus()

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
        if self.kind == REMOVE and item.remove is None and not remove.ready():
            self._set_tool(None)
            self._show_brush(SHADOW)  # it was only shown for the strokes of the picture before
        self._sync_controls()
        thumb = _pixmap(item.thumb) if item.thumb is not None else None
        if item.remove_edit() is not None and not item.fill_pending():
            self._stand_in = _pixmap(item.shown_thumb())
        self.view.set_shadow(None)
        self.view.set_removed(None)
        self.view.set_images(thumb, self._stand_in or (item.preview if item.preview_key is not None else None))
        self.view.set_shadow(item.shadow)
        self.view.set_removed(item.remove)
        self.view.set_busy(True)
        self._loader.start(FullLoad(item, self._load_emitter, (self._gen, item)))
        self._want_fill()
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
        self._sync_fill()
        self.view.set_images(None, None)

    def _leave(self):
        """Forget the current picture's work: what's queued for it is dropped, and what's running is ignored
        when it ends (it can't be stopped halfway), so the next picture's work goes first."""
        self.view.cancel_stroke()  # a stroke still being painted on it would land on the next picture
        self._gen += 1
        self._stop_fill()
        self._fill_problem = ""
        self._stand_in = None
        self._running = False
        self._original = self._full = self._cache = None
        self._base, self._base_edit = 0, None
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
        for pool in (self._loader, self._pool, self._draft_pool, self._fill_pool):
            pool.clear()
            pool.waitForDone(CLOSE_WAIT_MS if pool is self._loader else -1)

    def _sync_controls(self):
        it = self.item
        for key, row in self.rows.items():
            row.set_value(it.value(key, self.globals), key in it.custom, self.globals[key])
        self.use_global.setEnabled(bool(it.custom))
        edit = self._shadow()
        for key, row in self.shadow_rows.items():
            row.set_value(getattr(edit, key))
        self.spots.setChecked(edit.spots)  # emits no `clicked`
        painted = bool(self._strokes())
        self.undo_btn.setEnabled(painted)
        self.clear_btn.setEnabled(painted)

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
                self.item.shadow_edit(), self._base)

    def _request(self):
        if self.item is None or self._full is None or self._filling_shortly():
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
        self._pool.start(Process((self._gen, key), self._full, dict(key[0]), key[1], self._emitter, key[2], cache,
                                 original=not self._base))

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
        self._original, image = result
        self._full, self._base, self._base_edit = self._original, 0, None
        self.view.set_images(QPixmap.fromImage(image), self._stand_in if self._filling_shortly() else None)
        self.view.set_busy(True)
        if self._fill_result is not None:
            self._take_filled()
        self._sync_fill()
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
        if wanted[3] != self._base:
            self._show_message()  # made from the picture as it was before its Remove areas were filled, or filled anew
        elif self.item is not None and self._full is not None:
            if isinstance(result, Exception):
                if wanted == self._wanted():
                    if self._draft_shown is not None:
                        # The draft on screen may be of other settings (the user went back to these while it
                        # showed): don't leave it there as if it were these settings' result.
                        self.view.set_processed(None if not self._base else _pixmap(self._full))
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
