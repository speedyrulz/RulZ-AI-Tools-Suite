"""Thumbnail grid with an inline editable caption box under every image."""
from PySide6.QtCore import QModelIndex, QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QTextCursor
from PySide6.QtWidgets import (QAbstractItemView, QListView, QPlainTextEdit, QStyle,
                               QStyledItemDelegate)

from . import theme
from .model import (BUSY, ERROR, QUEUED, STATUS_WORDS, CheckedRole, IsVideoRole, ReviewRole, StatusRole,
                    UnsavedRole)

PAD = 8
NAME_H = 18
CAPTION_H = 96
# The caption box shows about six lines of ~45 characters at the largest card size. Laying out a
# whole long tag list on every repaint made scrolling slow, so only this much is drawn.
PAINT_CHARS = 600


class CaptionEditor(QPlainTextEdit):
    def __init__(self, parent):
        super().__init__(parent)
        self.setTabChangesFocus(True)
        self.setFrameShape(QPlainTextEdit.Box)


class CardDelegate(QStyledItemDelegate):
    def __init__(self, view):
        super().__init__(view)
        self.view = view
        self.thumb = 180
        self.new = False
        self.closeEditor.connect(self._box_closed)
        self.set_look(False)

    def set_look(self, new):
        """The card's sizes and corners: the old look's, or the new look's at the page size."""
        self.new = new
        if new:
            from .ui.new import style
            self.pad, self.name_h, self.caption_h = style.px(12), style.px(26), style.px(104)
            self.r_card, self.r_box = style.radius("radius-xl"), style.radius("radius-lg")
        else:
            self.pad, self.name_h, self.caption_h, self.r_card, self.r_box = PAD, NAME_H, CAPTION_H, 6, 3
        if self.view.model() is not None:
            self.view.scheduleDelayedItemsLayout()
            self.view.viewport().update()

    def card_size(self):
        return QSize(self.thumb + 2 * self.pad, self.thumb + 2 * self.pad + self.name_h + self.caption_h + self.pad)

    def sizeHint(self, option, index):
        return self.card_size()

    def caption_rect(self, card):
        return QRect(card.left() + self.pad, card.bottom() - self.pad - self.caption_h + 1, card.width() - 2 * self.pad, self.caption_h)

    @staticmethod
    def status_word(status):
        return STATUS_WORDS.get(status, "")

    def paint(self, p, option, index):
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)  # thumbnails are 256 px, drawn at the slider size
        pal = option.palette
        card = option.rect.adjusted(2, 2, -2, -2)
        sel = bool(option.state & QStyle.State_Selected)
        hover = bool(option.state & QStyle.State_MouseOver)
        red = pal.highlight().color()
        if self.new:  # the new look: a panel card, a stronger edge on hover, the accent edge and tint when selected
            c = theme.colors()
            edge = red if sel else QColor(c["BORDER_STRONG"] if hover else c["BORDER"])
            p.setPen(QPen(edge, 2 if sel else 1))
            p.setBrush(QColor(c["CARD"]))
            p.drawRoundedRect(card, self.r_card, self.r_card)
            if sel:
                p.setBrush(QColor(red.red(), red.green(), red.blue(), 28))
                p.drawRoundedRect(card, self.r_card, self.r_card)
        else:
            p.setPen(QPen(red if sel else (red.darker(160) if hover else pal.mid().color()), 2 if sel else 1))
            fill = pal.alternateBase().color()
            if sel:
                fill = QColor(red.red(), red.green(), red.blue(), 40)
                p.setBrush(pal.alternateBase())
                p.drawRoundedRect(card, 6, 6)
            p.setBrush(fill)
            p.drawRoundedRect(card, 6, 6)

        # thumbnail
        tr = QRect(card.left() + self.pad, card.top() + self.pad, self.thumb, self.thumb)
        pm = index.data(Qt.DecorationRole)
        if pm is not None and not pm.isNull():
            s = pm.size().scaled(tr.size(), Qt.KeepAspectRatio)
            r = QRect(0, 0, s.width(), s.height())
            r.moveCenter(tr.center())
            p.drawPixmap(r, pm)
        elif pm is not None and index.data(IsVideoRole):
            # a clip whose frame could not be cut (no ffmpeg, an unreadable file): a plain placeholder
            c = theme.colors()
            p.setPen(QPen(QColor(c["BORDER"]), 1))
            p.setBrush(QColor(c["CARD"]))
            p.drawRoundedRect(tr, 4, 4)
            p.setPen(QColor(c["MUTED"]))
            p.drawText(tr, Qt.AlignCenter, "clip\nno preview")
        else:
            p.setPen(pal.mid().color())
            p.drawText(tr, Qt.AlignCenter, "…")

        if index.data(IsVideoRole):  # the "clip" mark, bottom left of the thumbnail
            c = theme.colors()
            p.save()
            bf = p.font()
            bf.setBold(True)
            bf.setPointSizeF(max(7.0, bf.pointSizeF() - 1))
            p.setFont(bf)
            w = QFontMetrics(bf).horizontalAdvance("clip") + 12
            br = QRect(tr.left() + 4, tr.bottom() - 21, w, 18)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(c["RED"]))
            p.drawRoundedRect(br, 4, 4)
            p.setPen(QColor("white"))
            p.drawText(br, Qt.AlignCenter, "clip")
            p.restore()

        # status dot
        status = index.data(StatusRole)
        has = bool(index.data(Qt.EditRole).strip())
        colour = {BUSY: "#3b82f6", QUEUED: "#a855f7", ERROR: "#ef4444"}.get(status, "#22c55e" if has else "#f59e0b")
        p.setPen(QPen(QColor(255, 255, 255, 220), 1.5))
        p.setBrush(QColor(colour))
        p.drawEllipse(tr.left() + 4, tr.top() + 4, 12, 12)
        word = self.status_word(status)
        if word:  # not by the dot's colour alone
            bf = p.font()
            small = QFont(bf)
            small.setPointSizeF(max(7.0, bf.pointSizeF() - 1))
            p.setFont(small)
            br = QRect(tr.left() + 4, tr.top() + 22, QFontMetrics(small).horizontalAdvance(word) + 12, 18)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, 200))
            p.drawRoundedRect(br, 4, 4)
            p.setPen(QColor("white"))
            p.drawText(br, Qt.AlignCenter, word)
            p.setFont(bf)

        # "needs review" mark: the caption check found something (the tooltip says what)
        review = index.data(ReviewRole)
        if review:
            br = QRect(tr.right() - 21, tr.top() + 3, 18, 18)
            p.setBrush(QColor("#f59e0b"))
            p.drawRoundedRect(br, 4, 4)
            bf = p.font()
            bf.setBold(True)
            p.setFont(bf)
            p.setPen(QColor("#1f1300"))
            p.drawText(br, Qt.AlignCenter, "!")
            bf.setBold(False)
            p.setFont(bf)

        # "marked as checked": a tick in the lower right corner (the shape says it, the card's tooltip in words)
        if index.data(CheckedRole):
            c = theme.colors()
            br = QRect(tr.right() - 21, tr.bottom() - 21, 18, 18)
            p.setPen(QPen(QColor(c["BORDER_STRONG"]), 1))
            p.setBrush(QColor(c["CARD"]))
            p.drawRoundedRect(br, 4, 4)
            p.setPen(QPen(QColor(c["TEXT"]), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPolyline([br.topLeft() + QPoint(4, 9), br.topLeft() + QPoint(7, 12), br.topLeft() + QPoint(13, 5)])

        # filename
        nr = QRect(tr.left(), tr.bottom() + 2, self.thumb, self.name_h)
        p.setPen(pal.text().color())
        f = p.font()
        if not self.new:  # the new look has nothing under 14px
            f.setPointSizeF(max(7.0, f.pointSizeF() - 1))
        p.setFont(f)
        fm = QFontMetrics(f)
        if review:  # why it needs review, at the right of the name where there is room for it
            room = min(fm.horizontalAdvance(review) + 2, nr.width() * 2 // 3)  # "doesn't match" fits in the new look
            p.save()
            p.setPen(QColor("#f59e0b" if pal.base().color().lightness() < 128 else "#b45309"))
            p.drawText(QRect(nr.right() - room + 1, nr.top(), room, self.name_h), Qt.AlignVCenter | Qt.AlignRight,
                       fm.elidedText(review, Qt.ElideRight, room))
            p.restore()
            nr.setWidth(nr.width() - room - 6)
        name = fm.elidedText(index.data(Qt.DisplayRole), Qt.ElideMiddle, nr.width())
        p.drawText(nr, Qt.AlignVCenter | Qt.AlignLeft, name)

        # caption box
        cr = self.caption_rect(option.rect.adjusted(2, 2, -2, -2))
        p.setPen(pal.mid().color())
        p.setBrush(QColor(theme.colors()["LIGHT_ROLE"]) if self.new else pal.base())
        p.drawRoundedRect(cr, self.r_box, self.r_box)
        text = index.data(Qt.EditRole)
        inner = cr.adjusted(4, 3, -4, -3)
        if text.strip():
            p.setPen(pal.text().color())
            p.setClipRect(inner)
            p.drawText(inner, int(Qt.AlignTop | Qt.AlignLeft | Qt.TextWordWrap), text[:PAINT_CHARS])
        else:
            p.setPen(pal.placeholderText().color())
            p.drawText(inner, int(Qt.AlignTop | Qt.AlignLeft | Qt.TextWordWrap), "Click to add caption…")
        p.restore()

    # inline editor
    def createEditor(self, parent, option, index):
        editor = CaptionEditor(parent)
        hold = getattr(index.model(), "hold", None)
        if hold:
            editor.setProperty("held", hold(index))
        return editor

    def destroyEditor(self, editor, index):
        held = editor.property("held")
        release = getattr(self.view.model(), "release", None)
        super().destroyEditor(editor, index)
        if held and release:
            release(held)

    def setEditorData(self, editor, index):
        # Qt calls this again for every change to the row (its thumbnail arriving, its status dot), not
        # only when the editor opens; reloading then wiped whatever was being typed. Load the caption
        # when it is new to the editor, and never over typing.
        text, unsaved = index.data(Qt.EditRole), index.data(UnsavedRole)
        if editor.document().isModified() or (unsaved is None and editor.property("loaded") == text):
            return
        editor.setProperty("loaded", text)
        editor.setPlainText(text if unsaved is None else unsaved)
        editor.moveCursor(QTextCursor.End)
        if unsaved is not None:  # typed here before, but the save failed: closing the box tries again
            editor.document().setModified(True)

    def _box_closed(self, editor, hint):
        if hint == QStyledItemDelegate.RevertModelCache:  # Esc: text kept after a failed save goes too
            view_model = self.view.model()
            source = getattr(view_model, "sourceModel", lambda: view_model)()
            forget, path = getattr(source, "forget_unsaved", None), editor.property("held")
            if forget and path:
                forget(path)

    def setModelData(self, editor, model, index):
        # Only what was typed is saved. The editor turns CRLF into LF and non-breaking spaces into
        # spaces, so committing an untouched editor rewrote the file and, during a job, looked like an
        # edit made meanwhile: the new model caption was thrown away.
        if not editor.document().isModified():
            return
        if hasattr(model, "mapToSource"):  # through the filter, PySide puts its own words before the error's
            model, index = model.sourceModel(), model.mapToSource(index)
        try:
            model.setData(index, editor.toPlainText(), Qt.EditRole)
        except RuntimeError as e:
            kept = "\n\nWhat you typed is kept: click the caption box to save it again, or press Esc in it to drop it."
            self.view.error.emit(str(e) + (kept if index.data(UnsavedRole) is not None else ""))

    def updateEditorGeometry(self, editor, option, index):
        editor.setGeometry(self.caption_rect(option.rect.adjusted(2, 2, -2, -2)))


class ImageGrid(QListView):
    error = Signal(str)
    preview_requested = Signal(QModelIndex)  # proxy index: Space on the grid, or double-click on a thumbnail

    def __init__(self):
        super().__init__()
        self.card = CardDelegate(self)
        self.setItemDelegate(self.card)
        self.setViewMode(QListView.IconMode)
        self.setResizeMode(QListView.Adjust)
        self.setMovement(QListView.Static)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setUniformItemSizes(True)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSpacing(4)
        self.setWordWrap(True)
        self.setMouseTracking(True)
        self.empty_logo = None
        self.quiet_empty = False  # the new look shows its own empty state over the grid

    def paintEvent(self, e):
        super().paintEvent(e)
        if self.model() is not None and self.model().rowCount() == 0 and not self.quiet_empty:
            p = QPainter(self.viewport())
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            r = self.viewport().rect()
            if self.empty_logo is None:
                self.empty_logo = theme.logo(min(110, max(48, r.height() // 6)))
            lg = self.empty_logo
            p.setOpacity(0.18)
            p.drawPixmap(r.center().x() - lg.width() // 2, r.center().y() - lg.height() // 2 - 30, lg)
            p.setOpacity(1)
            p.setPen(self.palette().placeholderText().color())
            tr = QRect(r.left(), r.center().y() + lg.height() // 2, r.width(), 50)
            p.drawText(tr, Qt.AlignHCenter | Qt.AlignTop,
                       "Drop images, video clips or folders here\nor use Add images… / Add folder…")
            p.end()

    def set_thumb_size(self, n):
        self.card.thumb = n
        self.scheduleDelayedItemsLayout()
        self.viewport().update()

    def mousePressEvent(self, e):
        super().mousePressEvent(e)
        idx = self.indexAt(e.position().toPoint())
        if idx.isValid() and e.button() == Qt.LeftButton and not (e.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier)):
            card = self.visualRect(idx).adjusted(2, 2, -2, -2)
            if self.card.caption_rect(card).contains(e.position().toPoint()):
                self.edit(idx)

    def keyPressEvent(self, e):
        if (e.key() == Qt.Key_Space and not e.modifiers() and not e.isAutoRepeat()
                and self.state() != QAbstractItemView.EditingState):
            idx = self.currentIndex()
            if not idx.isValid() and self.selectionModel() is not None:
                sel = self.selectionModel().selectedIndexes()
                idx = sel[0] if sel else QModelIndex()
            if idx.isValid():
                self.preview_requested.emit(idx)
            e.accept()
            return
        super().keyPressEvent(e)

    def mouseDoubleClickEvent(self, e):
        super().mouseDoubleClickEvent(e)
        pos = e.position().toPoint()
        idx = self.indexAt(pos)
        if idx.isValid() and e.button() == Qt.LeftButton:
            card = self.visualRect(idx).adjusted(2, 2, -2, -2)
            if not self.card.caption_rect(card).contains(pos):  # the caption box opens the editor instead
                self.preview_requested.emit(idx)
