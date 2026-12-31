"""The grid's cards: how one is drawn, with its size and its marks, and the grid that knows some may be hidden."""
from __future__ import annotations

import math

from PySide6.QtCore import QEvent, QItemSelection, QItemSelectionModel, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath
from PySide6.QtWidgets import QListWidget, QStyle, QStyledItemDelegate, QToolTip

from . import theme
from .workers import CHANGED, MISSING, ImageItem

ITEM_ROLE = Qt.UserRole + 1
CARD_W, CARD_H, PAD = 220, 250, 10
PIC_W, PIC_H = CARD_W - 10 - 2 * PAD, CARD_H - 10 - 2 * PAD - 44  # a card's picture area (see CardDelegate.paint)
SHORT = {"color": "Noise", "jpeg": "JPEG", "detail": "Detail"}
MARK_H, MARK_GAP = 18, 4
# Its Remove strokes show on the card as they are, or are being filled
FILLING, NOT_FILLED = "Filling…", "Not filled"
BOX_TIP = "Crop box: set by hand in Auto crop, which crops this picture to it. Save all does not crop."


class CardDelegate(QStyledItemDelegate):
    def __init__(self, window):
        super().__init__(window)
        self.win = window

    def sizeHint(self, *_):
        return QSize(CARD_W, CARD_H)

    def paint(self, p: QPainter, opt, index):
        it: ImageItem = index.data(ITEM_ROLE)
        r = QRectF(opt.rect).adjusted(5, 5, -5, -5)
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        selected = bool(opt.state & QStyle.State_Selected)
        hover = bool(opt.state & QStyle.State_MouseOver)
        card = QPainterPath()
        card.addRoundedRect(r, 12, 12)
        p.fillPath(card, QColor(theme.C["hover"] if hover else theme.C["card"]))
        p.setPen(QColor(theme.C["accent"] if selected else theme.C["border"]))
        p.drawPath(card)
        if opt.state & QStyle.State_HasFocus and not selected:
            # the card Enter opens and the arrows start from, when it is not selected (back from a picture)
            p.setPen(QColor(theme.C["muted"]))
            p.drawRoundedRect(r.adjusted(2, 2, -2, -2), 10, 10)

        img_r = QRectF(r.left() + PAD, r.top() + PAD, r.width() - 2 * PAD, r.height() - 2 * PAD - 44)
        pm = it.preview
        target = img_r
        if pm is not None:
            s = min(img_r.width() / pm.width(), img_r.height() / pm.height())
            w, h = pm.width() * s, pm.height() * s
            target = QRectF(img_r.center().x() - w / 2, img_r.center().y() - h / 2, w, h)
            clip = QPainterPath()
            clip.addRoundedRect(target, 6, 6)
            p.setClipPath(clip)
            p.drawPixmap(target, pm, QRectF(pm.rect()))
            p.setClipping(False)
        elif it.state != MISSING:
            p.setPen(QColor(theme.C["muted"]))
            p.drawText(img_r, Qt.AlignCenter | Qt.TextWordWrap,
                       it.error and (it.why or "Can't read this file") or "Loading…")

        f = QFont(opt.font)
        f.setPixelSize(12)
        p.setFont(f)
        p.setPen(QColor(theme.C["text"]))
        name_r = QRectF(r.left() + PAD, img_r.bottom() + 6, r.width() - 2 * PAD, 18)
        name_w = name_r.width()
        if it.size:  # small, at the end of the name's line: a card has no room for a line more
            f.setPixelSize(11)
            p.setFont(f)
            size = size_text(it)
            p.setPen(QColor(theme.C["muted"]))
            p.drawText(name_r, Qt.AlignRight | Qt.AlignVCenter, size)
            name_w -= p.fontMetrics().horizontalAdvance(size) + 8
            f.setPixelSize(12)
            p.setFont(f)
            p.setPen(QColor(theme.C["text"]))
        p.drawText(name_r, Qt.AlignLeft | Qt.AlignVCenter,
                   p.fontMetrics().elidedText(it.path.name, Qt.ElideMiddle, int(name_w)))

        settings = it.settings(self.win.globals)
        custom = bool(it.custom)
        values = [f"{SHORT[k]} {v}" for k, v in settings.items() if v]
        edits = (["Shadows"] if it.shadow_edit() else []) + (["Remove"] if it.remove_edit() else [])
        custom = custom or bool(edits)
        f.setBold(True)
        f.setPixelSize(11)
        p.setFont(f)
        badge = "  ".join(values + edits) or "No changes"
        badge_room = int(r.width() - 2 * PAD - 16)
        red = ["Custom"] if custom else []  # red badges of their own on the picture: the values need the room here
        if values and edits and p.fontMetrics().horizontalAdvance(badge) > badge_room:
            badge = "  ".join(values)
            red.append("  ".join(edits))
        badge = p.fontMetrics().elidedText(badge, Qt.ElideRight, badge_room)
        bw = p.fontMetrics().horizontalAdvance(badge) + 16
        b_r = QRectF(r.left() + PAD, name_r.bottom() + 3, bw, 18)
        badge_path = QPainterPath()
        badge_path.addRoundedRect(b_r, 9, 9)
        p.fillPath(badge_path, QColor(theme.C["accent"] if custom else theme.C["placeholder"]))
        p.setPen(QColor(theme.C["on_accent"] if custom else theme.C["muted"]))
        p.drawText(b_r, Qt.AlignCenter, badge)
        if it.state == MISSING:  # where the picture would be
            w = self._mark_width(p, "Not found", True)
            self._paint_mark(p, "Not found", QRectF(img_r.center().x() - w / 2, img_r.center().y() - MARK_H / 2,
                                                    w, MARK_H), True)
        # The marks of one not found start at the top: a wide picture is so low that they would cover "Not found"
        self._paint_marks(p, self._marks(it), img_r if it.state == MISSING else target, img_r, red)
        p.restore()

    def _marks(self, it: ImageItem) -> list[tuple[str, bool]]:
        """(text, whether it is a warning) of the marks on the picture's corner."""
        marks = [("Changed", True)] if it.state == CHANGED else []
        if it.fill_pending() and it.thumb is not None:
            marks.append((NOT_FILLED, True) if it.fill_problem() else (NOT_FILLED if it.absent else FILLING, False))
        if self.win.showing.is_small(it):
            marks.append(("Small", True))
        if it.box is not None:
            marks.append(("Crop box", False))
        alike = self.win.showing.alike_text(it)
        return marks + [(alike, False)] if alike else marks

    @staticmethod
    def _mark_width(p: QPainter, text: str, warning: bool) -> float:
        return p.fontMetrics().horizontalAdvance(text) + (30 if warning else 16)

    def _paint_marks(self, p: QPainter, marks, target: QRectF, room: QRectF, red=()):
        """The red badges, then the marks, from the picture's top left corner on, beside each other while the picture is
        wide enough and under each other else. They stay inside `room`, also on a very narrow picture, so the badge is
        never covered."""
        rows = 3 + len(red)
        x, y = target.left() + 6, max(room.top(), min(target.top() + 6, room.bottom() - rows * (MARK_H + MARK_GAP)))
        start = x
        for text, warning in [(text, None) for text in red] + list(marks):  # None: a red badge
            w = min(self._mark_width(p, text, bool(warning)), room.width())
            if x > start and x + w > target.right() - 2:
                x, y = start, y + MARK_H + MARK_GAP
            left = max(room.left(), min(x, room.right() - w))
            if warning is None:
                self._paint_red(p, text, QRectF(left, y, w, MARK_H))
            else:
                self._paint_mark(p, text, QRectF(left, y, w, MARK_H), warning)
            x += w + MARK_GAP

    def _paint_red(self, p: QPainter, text: str, mark: QRectF):
        """A pill like the badge of a picture with its own settings."""
        shape = QPainterPath()
        shape.addRoundedRect(mark, 9, 9)
        p.fillPath(shape, QColor(theme.C["accent"]))
        p.setPen(QColor(theme.C["on_accent"]))
        self._draw_text(p, mark.adjusted(8, 0, -8, 0), text)

    def _paint_mark(self, p: QPainter, text: str, mark: QRectF, warning: bool):
        """A pill in the badge's font: a warning with its icon, or a plain one."""
        shape = QPainterPath()
        shape.addRoundedRect(mark, 9, 9)
        # solid, or a picture under it would make it hard to read
        p.fillPath(shape, QColor(theme.C["warn_bg" if warning else "card"]))
        if warning:
            p.drawPixmap(QPointF(mark.left() + 7, mark.top() + 3), theme.icon_pixmap("warn", theme.C["warn"], 12))
            p.setPen(QColor(theme.C["warn_text"]))
            self._draw_text(p, mark.adjusted(22, 0, -8, 0), text)
        else:
            p.setPen(QColor(theme.C["border_strong"]))
            p.drawPath(shape)
            p.setPen(QColor(theme.C["text"]))
            self._draw_text(p, mark.adjusted(8, 0, -8, 0), text)

    @staticmethod
    def _draw_text(p: QPainter, room: QRectF, text: str):
        """In the middle, cut short with a … where a wide font leaves no room for all of it (the tooltip has it)."""
        p.drawText(room, Qt.AlignCenter, p.fontMetrics().elidedText(text, Qt.ElideRight, math.ceil(room.width())))

    def helpEvent(self, e, view, option, index):
        """The card's tooltip, with what its marks mean. Made when it is asked for: 5,000 cards would keep theirs."""
        it = index.data(ITEM_ROLE)
        if e.type() != QEvent.ToolTip or it is None:
            return super().helpEvent(e, view, option, index)
        parts = [index.data(Qt.ToolTipRole) or "", *([it.why] if it.why else []), *([BOX_TIP] if it.box else []),
                 *([fill_tip(it)] if it.fill_pending() else []), *self.win.showing.tips(it)]
        QToolTip.showText(e.globalPos(), "\n\n".join(parts), view, option.rect)  # gone when the mouse leaves this card
        return True


def fill_tip(it: ImageItem) -> str:
    """For a picture that still shows what is painted over with the Remove brush."""
    why = it.fill_problem()
    return (f"This still shows what you painted over with the Remove brush. {why}" if why else
            "What you painted over with the Remove brush still shows here: it is " +
            ("filled when its file is there again." if it.absent else "being filled."))


def size_text(it: ImageItem) -> str:
    return f"{it.size[0]} × {it.size[1]}"


class CardGrid(QListWidget):
    """The grid. Cards can be hidden (showing.py): nothing here selects one or goes to one, as Qt itself now and then
    does (Select all in its older versions; the End key lands on the last card, hidden or not)."""

    def select_rows(self, rows) -> None:
        """Select exactly these rows (in rising order), all at once: one by one took seconds for thousands."""
        chosen, model = QItemSelection(), self.model()
        rows = list(rows)
        start = 0
        for i in range(1, len(rows) + 1):
            if i == len(rows) or rows[i] != rows[i - 1] + 1:
                chosen.select(model.index(rows[start], 0), model.index(rows[i - 1], 0))
                start = i
        self.selectionModel().select(chosen, QItemSelectionModel.ClearAndSelect)

    def selectAll(self) -> None:
        self.select_rows(row for row in range(self.count()) if not self.isRowHidden(row))

    def moveCursor(self, action, modifiers):
        index = super().moveCursor(action, modifiers)
        if index.isValid() and self.isRowHidden(index.row()):
            for rows in (range(index.row() - 1, -1, -1), range(index.row() + 1, self.count())):
                for row in rows:
                    if not self.isRowHidden(row):
                        return self.model().index(row, 0)
        return index
