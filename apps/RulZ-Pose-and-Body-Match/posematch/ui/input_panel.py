"""The input panel: drop, browse or paste one image; the people found are drawn on it and one
is picked to match. Drawing only: the analysis comes from the engine host."""

from __future__ import annotations

import itertools
import os
import threading
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QUrl, Signal
from PySide6.QtGui import QGuiApplication, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import QFileDialog, QFrame, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from posematch.contract import CONF_THRESHOLD, JOINT_INDEX, Person
from posematch.imageio import SUPPORTED_EXTENSIONS, load_image
from posematch.library.store import is_supported

from . import inputs, theme
from .handover import handover_dir, to_qimage
from .widgets import Button, DropZone, SectionHeader, WrappedLabel

# Which joints a line joins (drawing only; the joint names come from the shared contract).
_EDGE_NAMES = (
    ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"), ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"), ("left_hip", "right_hip"), ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"), ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("left_ear", "right_ear"), ("nose", "left_eye"), ("nose", "right_eye"),
    ("left_eye", "left_ear"), ("right_eye", "right_ear"),
)
EDGES = tuple((JOINT_INDEX[a], JOINT_INDEX[b]) for a, b in _EDGE_NAMES)
PREVIEW_MAX = 2048  # the preview's longer side, at most, in pixels
_LARGE_PIXELS = 4_000_000  # from here on, decode_preview scales the way that needs less memory


def _same_file(a: str, b: str) -> bool:
    """Do two paths name the same file (another letter case, ``..`` or a link included)?"""
    if os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b)):
        return True
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def decode_preview(path: str) -> tuple[QImage, int, int]:
    """Read an image file and scale it for showing: (preview, original width, original height).
    Runs in a background thread; a large photo must not freeze the window."""
    rgb = load_image(path)
    height, width = rgb.shape[:2]
    if width * height < _LARGE_PIXELS:
        image = to_qimage(rgb)
    else:
        # From an RGB888 picture Qt makes more 32-bit copies of the whole to scale it. Given 32-bit
        # pixels, with the array gone, it needs hardly anything more, and the result is the same:
        # below 2**20 pixels it is not, there Qt scales RGB888 in another way.
        image = QImage(rgb.data, width, height, 3 * width, QImage.Format.Format_RGB888).convertToFormat(
            QImage.Format.Format_RGB32
        )
    del rgb
    if max(width, height) > PREVIEW_MAX:
        image = image.scaled(
            PREVIEW_MAX, PREVIEW_MAX, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
    return image.convertToFormat(QImage.Format.Format_RGB888), width, height


def pick_person(people: list[Person], x: float, y: float) -> int | None:
    """The index of the person whose box contains (x, y); the smallest box wins."""
    best, best_area = None, None
    for i, person in enumerate(people):
        x0, y0, x1, y1 = person.bbox
        if x0 <= x <= x1 and y0 <= y <= y1:
            area = (x1 - x0) * (y1 - y0)
            if best_area is None or area < best_area:
                best, best_area = i, area
    return best


class _PreviewJobs:
    """One daemon thread that decodes previews, latest only: a new input replaces one that is
    still waiting, so picking many large images quickly never decodes them all at once. The image
    being decoded finishes and is dropped by the panel's token check. The thread ends when the
    panel is deleted (``close``) or when its signal can no longer be emitted."""

    def __init__(self, emit) -> None:
        self._emit = emit
        self._cond = threading.Condition()
        self._job: tuple[int, str] | None = None
        self._closed = False
        self._thread: threading.Thread | None = None

    def submit(self, token: int, path: str) -> None:
        with self._cond:
            if self._closed:
                return
            self._job = (token, path)
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="posematch-preview", daemon=True)
                self._thread.start()
            self._cond.notify_all()

    def close(self, *_args) -> None:
        with self._cond:
            self._closed = True
            self._job = None
            self._cond.notify_all()

    def _run(self) -> None:
        while self._run_one():
            pass

    def _run_one(self) -> bool:
        """Wait for one preview and make it. False when the thread is to end. A call per preview, so
        the waiting thread does not keep the last picture in its variables."""
        with self._cond:
            while self._job is None and not self._closed:
                self._cond.wait()
            if self._closed:
                return False
            token, path = self._job
            self._job = None
        try:
            image, width, height = decode_preview(path)
            result = (token, image, width, height)
        except Exception:  # noqa: BLE001 - the engine host reports an unreadable image properly
            result = (token, None, 0, 0)
        try:
            self._emit(*result)
        except (RuntimeError, TypeError):
            # The panel was deleted while this ran (PySide raises either, depending on how far
            # the teardown got: "Internal C++ object already deleted" or "only accepts 0 argument(s)").
            return False
        return True


class ImageView(QWidget):
    """The input image scaled to fit, with every person's skeleton: the matched one in
    ``accent``, the others in ``muted``. A click inside a person's box picks that person; so do
    Left and Right once Tab has reached the picture."""

    person_clicked = Signal(int)

    # A focus that comes back (from a menu, from another window) keeps the ring as it was.
    _RETURNING = (Qt.FocusReason.PopupFocusReason, Qt.FocusReason.ActiveWindowFocusReason)
    _KEYBOARD = (Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason,
                 Qt.FocusReason.ShortcutFocusReason)

    def __init__(self, name: str = "Input picture", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.pickable = True  # whether a person can be picked here
        self._name = name
        self._kbd_focus = False
        self._image: QImage | None = None  # the preview (at most PREVIEW_MAX px on its longer side)
        self._source_size: tuple[int, int] | None = None  # the original size: the joint pixels are in it
        self._people: list[Person] = []
        self._selected: int | None = None
        self.setMinimumSize(120, 120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def setImage(self, image: QImage | None, source_size: tuple[int, int] | None = None) -> None:  # noqa: N802
        """A new input: the preview (None for none) and the size of the original image."""
        self._image = image
        self._source_size = source_size
        self._people, self._selected = [], None
        self._sync_keyboard()
        self.update()

    def setPreview(self, image: QImage, source_size: tuple[int, int]) -> None:  # noqa: N802
        """The preview of the current input arrived: the people already found are kept."""
        self._image = image
        self._source_size = source_size
        self._sync_keyboard()
        self.update()

    def setSourceSize(self, size: tuple[int, int] | None) -> None:  # noqa: N802
        if size is not None:
            self._source_size = size
            self.update()

    def source_size(self) -> tuple[int, int] | None:
        """The size the joint pixels are in: the original image, else the preview."""
        if self._source_size is not None:
            return self._source_size
        return None if self._image is None else (self._image.width(), self._image.height())

    def setPeople(self, people: list[Person], selected: int | None) -> None:  # noqa: N802
        self._people, self._selected = list(people), selected
        self.setCursor(Qt.CursorShape.PointingHandCursor if len(people) > 1 else Qt.CursorShape.ArrowCursor)
        self._sync_keyboard()
        self.update()

    def setSelected(self, selected: int | None) -> None:  # noqa: N802
        self._selected = selected
        self._sync_keyboard()
        self.update()

    def _sync_keyboard(self) -> None:
        """A Tab stop only where a key does something: several people to pick from, or a picture with a
        menu (the Menu key opens it)."""
        several = self.pickable and len(self._people) > 1
        menu = self.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu and self._image is not None
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus if several or menu else Qt.FocusPolicy.NoFocus)
        who = f", person {self._selected + 1} of {len(self._people)}" if several and self._selected is not None else ""
        self.setAccessibleName(self._name + who)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        step = {Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1}.get(event.key())
        if step is None or not self.pickable or len(self._people) < 2:
            super().keyPressEvent(event)
            return
        event.accept()
        index = 0 if self._selected is None else self._selected + step
        if 0 <= index < len(self._people):
            self.person_clicked.emit(index)

    def focusInEvent(self, event) -> None:  # noqa: N802
        if event.reason() not in self._RETURNING:
            self._kbd_focus = event.reason() in self._KEYBOARD
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event) -> None:  # noqa: N802
        super().focusOutEvent(event)
        self.update()

    def selected(self) -> int | None:
        return self._selected

    def hasImage(self) -> bool:  # noqa: N802
        return self._image is not None

    def fit_rect(self) -> QRectF:
        """Where the image is drawn (the whole image, scaled to fit and centred)."""
        size = self.source_size()
        if self._image is None or size is None:
            return QRectF()
        iw, ih = size
        scale = min(self.width() / iw, self.height() / ih)
        w, h = iw * scale, ih * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def to_image_point(self, pos: QPointF) -> tuple[float, float] | None:
        rect = self.fit_rect()
        if self._image is None or not rect.contains(pos):
            return None
        scale = rect.width() / self.source_size()[0]
        return (pos.x() - rect.left()) / scale, (pos.y() - rect.top()) / scale

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.pick_at(event.position()):
            event.accept()
            return
        super().mousePressEvent(event)

    def pick_at(self, pos: QPointF) -> bool:
        """Report a click on the person at ``pos``. False when nobody is there."""
        point = self.to_image_point(pos) if self._people else None
        index = None if point is None else pick_person(self._people, *point)
        if index is None:
            return False
        self.person_clicked.emit(index)
        return True

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if self._image is None:
            p.end()
            return
        rect = self.fit_rect()
        p.fillRect(rect, theme.colour("media-bg"))
        p.drawImage(rect, self._image)
        scale = rect.width() / self.source_size()[0]  # widget pixels per pixel of the original image
        order = [i for i in range(len(self._people)) if i != self._selected]
        if self._selected is not None and 0 <= self._selected < len(self._people):
            order.append(self._selected)  # the matched person is drawn last, on top
        for i in order:
            chosen = i == self._selected
            self._draw_person(p, self._people[i], rect, scale, "accent" if chosen else "muted", chosen)
        if self._kbd_focus and self.hasFocus():
            p.setPen(QPen(theme.colour("accent"), 2.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(self.rect()).adjusted(1, 1, -1, -1))
        p.end()

    @staticmethod
    def _draw_person(p: QPainter, person: Person, rect: QRectF, scale: float, token: str, chosen: bool) -> None:
        colour = theme.colour(token)
        x0, y0, x1, y1 = person.bbox
        box = QRectF(rect.left() + x0 * scale, rect.top() + y0 * scale, (x1 - x0) * scale, (y1 - y0) * scale)
        outline = QPen(colour, 2.0 if chosen else 1.0)
        if not chosen:
            outline.setStyle(Qt.PenStyle.DashLine)
        p.setPen(outline)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(box)
        visible = person.conf >= CONF_THRESHOLD  # below the threshold a joint is not drawn
        pts = [
            QPointF(rect.left() + float(person.joints2d[j, 0]) * scale, rect.top() + float(person.joints2d[j, 1]) * scale)
            for j in range(len(person.conf))
        ]
        p.setPen(QPen(colour, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for a, b in EDGES:
            if visible[a] and visible[b]:
                p.drawLine(pts[a], pts[b])
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(colour)
        for j, point in enumerate(pts):
            if visible[j]:
                p.drawEllipse(point, 2.5, 2.5)


def _why_unusable(path: str) -> str:
    """Why a dropped or chosen path is not used. (A folder can be named x.png.)"""
    if os.path.isdir(path):
        return "That is a folder. Drop one image here; add folders under Library."
    if is_supported(path) and not os.path.isfile(path):
        return f"{os.path.basename(path)} could not be found."
    kinds = ", ".join(e.lstrip(".").upper() for e in SUPPORTED_EXTENSIONS)
    return f"That file is not a supported image. Use one of: {kinds}."


class InputPanel(QFrame):
    """Drop, browse or paste an image. ``input_chosen(path)`` says which file to analyse."""

    input_chosen = Signal(str)
    batch_requested = Signal(list, int)  # images for the Batch window, and how many files are none
    person_clicked = Signal(int)
    _decoded = Signal(int, object, int, int)  # token, preview QImage or None, original width, height

    def __init__(self, data_dir: str | Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self._data_dir = Path(data_dir)
        self.file_dialog: QFileDialog | None = None
        self._input_path: str | None = None  # the input chosen last (a pasted one is deleted when replaced)
        self._stale_pasted: list[str] = []  # replaced pasted files that could not be deleted yet (still being read)
        self._decode_tokens = itertools.count(1)
        self._decode_token = 0  # the preview that may still be shown
        self._jobs = _PreviewJobs(self._decoded.emit)  # one decode thread, latest only
        self.destroyed.connect(self._jobs.close)
        pad = int(theme.SPACE["space-3.5"])
        col = QVBoxLayout(self)
        col.setContentsMargins(pad, pad, pad, pad)
        col.setSpacing(int(theme.SPACE["space-3"]))

        self.header = SectionHeader("Input", "image")
        self.browse_button = Button("Browse", "secondary", "sm", icon="folder-open")
        self.paste_button = Button("Paste", "secondary", "sm", icon="clipboard-paste")
        self.batch_button = Button("Batch", "secondary", "sm")
        self.batch_button.setToolTip("Match many images at once")
        self.header.addAction(self.browse_button)
        self.header.addAction(self.paste_button)
        self.header.addAction(self.batch_button)
        col.addWidget(self.header)

        self.drop_zone = DropZone("Drop an image here", "or browse for one, or paste it (Ctrl+V)")
        self.drop_zone.setMinimumHeight(230)
        self.image_view = ImageView()
        self.image_view.setVisible(False)
        self.drop_zone.body.addWidget(self.image_view, 1)
        col.addWidget(self.drop_zone, 1)

        self.status = WrappedLabel("", "ui", "muted")
        self._status_row = QHBoxLayout()
        self._status_row.setContentsMargins(0, 0, 0, 0)
        self._status_row.addWidget(self.status, 1)
        col.addLayout(self._status_row)

        self.browse_button.clicked.connect(self.browse)
        self.paste_button.clicked.connect(self.paste)
        self.batch_button.clicked.connect(lambda _checked=False: self.batch_requested.emit([], 0))
        self.drop_zone.filesDropped.connect(self._on_dropped)
        self.image_view.person_clicked.connect(self.person_clicked)
        self._decoded.connect(self._on_decoded, Qt.ConnectionType.QueuedConnection)
        self._paste_shortcut = QShortcut(QKeySequence.StandardKey.Paste, self)
        self._paste_shortcut.activated.connect(self.paste)

    def apply_look(self, new: bool) -> None:
        """The card's padding and the drop zone's height in the old or the new look."""
        pad = 20 if new else 14  # space-5 in the new look, space-3.5 in the old
        theme.set_margins(self.layout(), pad, pad, pad, pad, 16 if new else 12)
        # The new look's column scrolls: a lower picture keeps Analyse in view under it in a small window.
        self.drop_zone.setMinimumHeight(theme.pick(230, 160))
        # The new look's column is too narrow for a third button beside the title: Batch goes under
        # the picture there.
        if new:
            self.header.removeAction(self.batch_button)
            self._status_row.addWidget(self.batch_button, 0, Qt.AlignmentFlag.AlignTop)
        else:
            self._status_row.removeWidget(self.batch_button)
            self.header.addAction(self.batch_button)

    # -- choosing ---------------------------------------------------------------------------
    def browse(self) -> None:
        """Open a file picker (a dialog instance with open(), never a nested event loop)."""
        patterns = " ".join("*" + ext for ext in SUPPORTED_EXTENSIONS)
        dialog = QFileDialog(self, "Choose an image")
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        dialog.setNameFilter(f"Images ({patterns})")
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        dialog.fileSelected.connect(self.use_path)
        self.file_dialog = dialog
        dialog.finished.connect(lambda _result, d=dialog: self._file_dialog_finished(d))
        dialog.open()

    def _file_dialog_finished(self, dialog: QFileDialog) -> None:
        """Free the picker (a hidden dialog with a parent would live as long as the panel)."""
        if self.file_dialog is dialog:
            self.file_dialog = None
        dialog.deleteLater()

    def paste(self) -> None:
        """An image on the clipboard is saved as PNG under <data dir>/inputs/; a local image
        file path or URL on the clipboard is used as it is."""
        mime = QGuiApplication.clipboard().mimeData()
        if mime is None:
            return
        if mime.hasUrls():
            for url in mime.urls():
                if isinstance(url, QUrl) and url.isLocalFile() and is_supported(url.toLocalFile()):
                    self.use_path(url.toLocalFile())
                    return
        if mime.hasImage():
            image = QGuiApplication.clipboard().image()
            if not image.isNull():
                try:
                    path = inputs.save_pasted_image(image, self._data_dir)
                except OSError as exc:
                    self.set_status(f"The pasted image could not be saved: {exc}", "error")
                    return
                self.use_path(str(path))
                return
        if mime.hasText():
            text = mime.text().strip().strip('"')
            if text.lower().startswith("file:"):
                text = QUrl(text).toLocalFile()
            if text and os.path.isfile(text) and is_supported(text):
                self.use_path(text)
                return
        self.set_status("There is no image on the clipboard.", "muted")

    def _on_dropped(self, files: list[str]) -> None:
        """One image is searched; several open the Batch window."""
        usable = [f for f in files if os.path.isfile(f) and is_supported(f)]
        if not usable:
            self.set_status(_why_unusable(files[0]) if files else "There is no file to use.", "error")
            return
        if len(usable) > 1:
            self.batch_requested.emit(usable, len(files) - len(usable))
            return
        self.use_path(usable[0])
        others = len(files) - 1
        if others:
            what = "file that is not an image was" if others == 1 else "files that are not images were"
            self.set_status(f"{others} {what} left out.", "muted")

    def use_path(self, path: str) -> None:
        """Announce the image at once and decode its preview in a background thread (a large
        photo must not freeze the window). The analysis needs only the file, not the preview."""
        path = str(path)
        if not os.path.isfile(path) or not is_supported(path):
            self.set_status(_why_unusable(path), "error")
            return
        if self._in_handover_folder(path):
            # A flipped copy the app made for dragging out: it is evicted and deleted later, so
            # the input is a copy of it that is saved like a pasted image.
            try:
                path = str(inputs.save_pasted_image(to_qimage(load_image(path)), self._data_dir))
            except Exception as exc:  # noqa: BLE001 - an unreadable file or a full disk
                self.set_status(f"That image could not be used: {exc}", "error")
                return
        previous, self._input_path = self._input_path, path
        token = next(self._decode_tokens)
        self._decode_token = token
        self.image_view.setImage(None)  # nothing of the previous input stays beside the new one
        self._jobs.submit(token, path)
        self.input_chosen.emit(path)
        if previous is not None and not _same_file(previous, path):
            self._stale_pasted.append(previous)
        # The old pasted images are not needed. One that is still being read for its preview cannot
        # be deleted on Windows: it is tried again at the next input (and at close). The current
        # input is compared as a file, not as a string: another spelling of its path is still it.
        self._stale_pasted = [
            f for f in self._stale_pasted
            if not _same_file(f, path) and os.path.exists(f) and not inputs.delete_own_pasted(f, self._data_dir)
            and inputs.is_own_pasted(f, self._data_dir)
        ]

    def _in_handover_folder(self, path: str) -> bool:
        folder = os.path.normcase(os.path.abspath(handover_dir(self._data_dir)))
        return os.path.normcase(os.path.abspath(os.path.dirname(path))) == folder

    def _on_decoded(self, token: int, image, width: int, height: int) -> None:
        if token != self._decode_token:
            return  # a newer input replaced this one
        if image is None:
            self.clear_image()
            return
        self.image_view.setPreview(image, (width, height))
        self._show_view(True)

    def _show_view(self, shown: bool) -> None:
        """The image view in place of the prompt. The drop zone centres its prompt between two
        stretches; while the image shows they take no room, so the image gets the whole zone."""
        body = self.drop_zone.body
        for i in range(body.count()):
            if body.itemAt(i).spacerItem() is not None:
                body.setStretch(i, 0 if shown else 1)
        self.image_view.setVisible(shown)
        self.drop_zone.prompt.setVisible(not shown)

    # -- showing ----------------------------------------------------------------------------
    def clear_image(self) -> None:
        self._decode_token = 0
        self.image_view.setImage(None)
        self._show_view(False)

    def set_status(self, text: str, tone: str = "muted") -> None:
        self.status.setText(text)
        self.status.setToken({"error": "danger-text", "warn": "warn-text"}.get(tone, "muted"))

    def show_people(self, people: list[Person], selected: int | None, size: tuple[int, int] | None = None) -> None:
        """Draw the people; ``size`` is the (width, height) of the analysed image, which the joint
        pixels are in (it can differ from the preview's size)."""
        self.image_view.setSourceSize(size)
        self.image_view.setPeople(people, selected)

    def set_selected(self, selected: int | None) -> None:
        self.image_view.setSelected(selected)

    def clear_people(self) -> None:
        self.image_view.setPeople([], None)
