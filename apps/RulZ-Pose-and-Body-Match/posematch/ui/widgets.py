"""The RulZ controls, painted from the active theme.

Every widget asks ``theme.colour(token)`` while it paints, so a theme switch (``theme.apply``)
only has to repaint them. Sizes, radii and type come from the guide's tokens. Focus is the
guide's ring for Qt: a 2 px ``accent`` border inside the widget (white on a red fill), shown for
keyboard focus only (buttons take focus from Tab, not from a click); large areas use a 1 px
``border-strong``. Disabled controls draw at 45% opacity (40% for icon buttons and switches).

Sizes follow the look in use (``theme.pick``): a ``restyle`` hook sets them again after a look or
page-size switch. The focus ring stays 2 px at every page size.
"""

from __future__ import annotations

import html
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from . import theme

VARIANTS = ("primary", "secondary", "outline", "ghost", "danger")
SIZES = ("sm", "md", "lg")
TONES = ("neutral", "accent", "ok", "warn", "danger")

def _button_size(size: str) -> tuple:
    """Height, radius, label size px (at 100%), weight, side padding, gap, icon px for a button
    size in the look in use: 32 / 36 / 44 px in the old look, 40 / 48 / 58 px in the new."""
    t = theme
    if not t.NEW_LOOK:
        return {
            "sm": (t.CONTROL_SM, t.RADIUS_MD, 13, 500, 12, 6, 14),
            "md": (t.CONTROL_MD, t.RADIUS_LG, 14, 500, 16, 8, 16),
            "lg": (t.CONTROL_LG, t.RADIUS_LG, 15, 600, 24, 8, 16),
        }[size]
    return {
        "sm": (t.CONTROL_SM, t.RADIUS_MD, 15, 600, t.px(14), t.px(8), t.px(16)),
        "md": (t.CONTROL_MD, t.RADIUS_LG, 16, 600, t.px(18), t.px(8), t.px(20)),
        "lg": (t.CONTROL_LG, t.RADIUS_LG, 17, 600, t.px(26), t.px(10), t.px(20)),
    }[size]

# A badge always carries a word and an icon: these are the icons when the caller gives none.
_BADGE_ICONS = {
    "neutral": "info",
    "accent": "info",
    "ok": "check-circle-2",
    "warn": "alert-triangle",
    "danger": "x",
}


def _painter(widget: QWidget) -> QPainter:
    p = QPainter(widget)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    return p


def _rounded(p: QPainter, rect: QRectF, radius: float, fill: QColor | None, border: QColor | None, width: float = 1.0) -> None:
    """Fill a rounded rectangle and stroke a border drawn inside it."""
    if fill is not None:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(fill)
        p.drawRoundedRect(rect, radius, radius)
    if border is not None:
        half = width / 2
        p.setPen(QPen(border, width))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(rect.adjusted(half, half, -half, -half), max(radius - half, 0), max(radius - half, 0))


def _draw_icon(p: QPainter, name: str, token: str, size: int, x: float, y: float) -> None:
    p.drawPixmap(QPoint(round(x), round(y)), theme.icon_pixmap(name, token, size))


def _mix(top: QColor, under: QColor, amount: float) -> QColor:
    """``top`` at ``amount`` opacity over ``under``, as one solid colour."""
    return QColor(
        round(top.red() * amount + under.red() * (1 - amount)),
        round(top.green() * amount + under.green() * (1 - amount)),
        round(top.blue() * amount + under.blue() * (1 - amount)),
    )


class _Pressable(QAbstractButton):
    """What the painted buttons share: hover repaint, pointer cursor, Tab-only focus."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._kbd_focus = False
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def changeEvent(self, event) -> None:  # noqa: N802
        super().changeEvent(event)
        from PySide6.QtCore import QEvent

        if event.type() == QEvent.Type.EnabledChange:
            self.setCursor(Qt.CursorShape.PointingHandCursor if self.isEnabled() else Qt.CursorShape.ForbiddenCursor)
            self._enabled_changed()

    def _enabled_changed(self) -> None:
        pass

    # Qt cannot tell a keyboard focus from a click, and gives the first control focus when a
    # window opens. The ring is shown only when focus arrived by Tab, Shift+Tab or a shortcut,
    # so no control shows a ring at startup (the guide's rule).
    _KEYBOARD_REASONS = (
        Qt.FocusReason.TabFocusReason,
        Qt.FocusReason.BacktabFocusReason,
        Qt.FocusReason.ShortcutFocusReason,
    )

    def focusInEvent(self, event) -> None:  # noqa: N802
        self._kbd_focus = event.reason() in self._KEYBOARD_REASONS
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event) -> None:  # noqa: N802
        self._kbd_focus = False
        super().focusOutEvent(event)
        self.update()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        # Qt gives Enter to a QPushButton only; these are none.
        extra = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not extra:
            event.accept()
            if not event.isAutoRepeat():
                self.click()  # (this can delete the button: nothing may follow)
            return
        super().keyPressEvent(event)

    def _hot(self) -> bool:
        return self.isEnabled() and (self.underMouse() or self.isDown())

    def _ring(self, p: QPainter, rect: QRectF, radius: float, token: str = "accent") -> None:
        if getattr(self, "_kbd_focus", False) and self.hasFocus() and self.isEnabled():
            _rounded(p, rect, radius, None, theme.colour(token), 2.0)


# -- Button ---------------------------------------------------------------------------------
class Button(_Pressable):
    """A text button: primary, secondary, outline, ghost or danger; sm 32 px, md 36 px, lg 44 px."""

    def __init__(
        self,
        text: str = "",
        variant: str = "secondary",
        size: str = "md",
        icon: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if variant not in VARIANTS:
            raise ValueError(f"unknown button variant {variant!r}")
        if size not in SIZES:
            raise ValueError(f"unknown button size {size!r}")
        self._variant = variant
        self._size = size
        self._icon = icon
        self.setText(text)
        self._apply_size()
        self._enabled_changed()

    def variant(self) -> str:
        return self._variant

    def setVariant(self, variant: str) -> None:  # noqa: N802
        """Make it, for example, the view's primary button, or no longer that."""
        if variant not in VARIANTS:
            raise ValueError(f"unknown button variant {variant!r}")
        if variant != self._variant:
            self._variant = variant
            self.restyle()
            self.update()

    def setIconName(self, name: str | None) -> None:  # noqa: N802
        self._icon = name
        self.updateGeometry()
        self.update()

    def _apply_size(self) -> None:
        height, _radius, size_px, weight, _pad, _gap, _icon = _button_size(self._size)
        self.setFont(theme.font("button", weight=weight, size_px=size_px))
        self.setFixedHeight(height)
        self.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.updateGeometry()

    def restyle(self) -> None:
        self._apply_size()
        if self.graphicsEffect() is not None:  # a new glow, so it follows the theme
            self.setGraphicsEffect(None)
        self._enabled_changed()

    def _enabled_changed(self) -> None:
        # The glow sits under a primary button and goes when it is disabled.
        want = self._variant == "primary" and self.isEnabled()
        if want and self.graphicsEffect() is None:
            self.setGraphicsEffect(theme.glow_effect(self))
        elif not want and self.graphicsEffect() is not None:
            self.setGraphicsEffect(None)

    def sizeHint(self) -> QSize:  # noqa: N802
        height, _r, _s, _w, pad, gap, icon_px = _button_size(self._size)
        width = 2 * pad + QFontMetrics(self.font()).horizontalAdvance(self.text())
        if self._icon:
            width += icon_px + (gap if self.text() else 0)
        return QSize(width, height)

    minimumSizeHint = sizeHint  # noqa: N815

    def _colours(self) -> tuple[QColor | None, QColor | None, str, str]:
        """fill, border, label token, icon token for the current variant and state."""
        hot = self._hot()
        t = theme.colour
        v = self._variant
        if v == "primary":
            if hot and theme.NEW_LOOK and theme.is_dark():
                # The guide: in dark the primary gets darker on hover (86% accent over the page),
                # because white on accent-hover is only 3.8:1 there.
                return _mix(t("accent"), t("bg"), 0.86), None, "accent-fg", "accent-fg"
            return (t("accent-hover") if hot else t("accent")), None, "accent-fg", "accent-fg"
        if v == "danger":
            return (t("danger-hover") if hot else t("danger-bg")), t("danger-border"), "danger-text", "danger-text"
        if v == "outline":
            return (t("accent-soft") if hot else None), t("accent"), "link", "link"
        if v == "ghost":
            return (t("hover") if hot else None), None, ("text" if hot else "muted"), ("text" if hot else "muted")
        return (t("hover") if hot else t("panel-2")), (t("border-strong") if hot else t("border")), "text", "text"

    def paintEvent(self, event) -> None:  # noqa: N802
        _h, radius, _s, _w, pad, gap, icon_px = _button_size(self._size)
        p = _painter(self)
        rect = QRectF(self.rect())
        fill, border, label_token, icon_token = self._colours()
        if not self.isEnabled():
            if theme.NEW_LOOK and self._variant == "primary":
                # The guide: a disabled primary uses its own colours, not a fade.
                fill, label_token, icon_token = theme.colour("accent-disabled-bg"), "accent-disabled-fg", "accent-disabled-fg"
            else:
                p.setOpacity(theme.DISABLED_OPACITY)
        _rounded(p, rect, radius, fill, border, 1.0)
        ring_token = "accent-fg" if self._variant == "primary" else "accent"
        self._ring(p, rect, radius, ring_token)
        metrics = QFontMetrics(self.font())
        text = self.text()
        text_w = metrics.horizontalAdvance(text)
        content = text_w + ((icon_px + (gap if text else 0)) if self._icon else 0)
        x = (rect.width() - content) / 2
        if self._icon:
            _draw_icon(p, self._icon, icon_token, icon_px, x, (rect.height() - icon_px) / 2)
            x += icon_px + (gap if text else 0)
        if text:
            p.setFont(self.font())
            p.setPen(theme.colour(label_token))
            p.drawText(QRectF(x, 0, text_w + 2, rect.height()), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), text)
        p.end()


# -- IconButton -----------------------------------------------------------------------------
class IconButton(_Pressable):
    """A square button with one icon (16 px, 20 px in the new look; 24 px in the rail).
    ``label`` is its tooltip and accessible name."""

    def __init__(self, icon: str, label: str, size: str = "md", parent: QWidget | None = None, framed: bool = False) -> None:
        super().__init__(parent)
        if size not in ("sm", "md", "rail"):
            raise ValueError(f"unknown icon button size {size!r}")
        self._icon = icon
        self._size = size
        self._framed = framed  # drawn like a secondary button (the stepper's - and +)
        self.restyle()
        self.setLabel(label)

    def _icon_px(self) -> int:
        return theme.px(24) if self._size == "rail" and theme.NEW_LOOK else theme.ICON_MD

    def restyle(self) -> None:
        if self._size == "rail":
            side = theme.pick(theme.CONTROL_MD, 44)
        else:
            side = theme.CONTROL_SM if self._size == "sm" else theme.CONTROL_MD
        self.setFixedSize(side, side)

    def setLabel(self, label: str) -> None:  # noqa: N802
        self.setToolTip(label)
        self.setAccessibleName(label)

    def label(self) -> str:
        return self.accessibleName()

    def iconName(self) -> str:  # noqa: N802
        return self._icon

    def setIconName(self, name: str) -> None:  # noqa: N802
        self._icon = name
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.size()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = _painter(self)
        if not self.isEnabled():
            p.setOpacity(theme.DISABLED_OPACITY_ICON)
        rect = QRectF(self.rect())
        hot = self._hot()
        if self._framed:
            _rounded(p, rect, theme.RADIUS_LG, theme.colour("hover" if hot else "panel-2"),
                     theme.colour("border-strong" if hot else "border"), 1.0)
        else:
            _rounded(p, rect, theme.RADIUS_LG, theme.colour("hover") if hot else None, None)
        self._ring(p, rect, theme.RADIUS_LG)
        size = self._icon_px()
        _draw_icon(p, self._icon, "text" if hot else "muted", size, (rect.width() - size) / 2, (rect.height() - size) / 2)
        p.end()


# -- Badge ----------------------------------------------------------------------------------
class Badge(QWidget):
    """A 24 px pill with a word and an icon: neutral, accent, ok, warn or danger."""

    def __init__(self, text: str, tone: str = "neutral", icon: str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        if tone not in TONES:
            raise ValueError(f"unknown badge tone {tone!r}")
        self._text = text
        self._tone = tone
        self._icon = icon or _BADGE_ICONS[tone]
        self.restyle()
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._busy = False
        self._angle = 0.0
        self._spin_timer = QTimer(self)
        self._spin_timer.setInterval(40)
        self._spin_timer.timeout.connect(self._spin)

    def restyle(self) -> None:
        self.setFont(theme.font("badge"))
        self.setFixedHeight(theme.pick(24, 30))
        self.updateGeometry()

    def busy(self) -> bool:
        return self._busy

    def setBusy(self, on: bool) -> None:  # noqa: N802
        """Show a spinning loader-2 in place of the icon (loading, analysing)."""
        self._busy = on
        self._sync_spin()
        self.update()

    def _sync_spin(self) -> None:
        if self._busy and self.isVisible():
            self._spin_timer.start()
        else:
            self._spin_timer.stop()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._sync_spin()

    def hideEvent(self, event) -> None:  # noqa: N802
        super().hideEvent(event)
        self._spin_timer.stop()

    def _spin(self) -> None:
        self._angle = (self._angle + 30.0) % 360.0
        self.update()

    def text(self) -> str:
        return self._text

    def tone(self) -> str:
        return self._tone

    def iconName(self) -> str:  # noqa: N802
        return self._icon

    def setText(self, text: str) -> None:  # noqa: N802
        self._text = text
        self.updateGeometry()
        self.update()

    def setTone(self, tone: str, icon: str | None = None) -> None:  # noqa: N802
        if tone not in TONES:
            raise ValueError(f"unknown badge tone {tone!r}")
        self._tone = tone
        self._icon = icon or _BADGE_ICONS[tone]
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        pad = int(theme.SPACE["space-2.5"])
        text_w = QFontMetrics(self.font()).horizontalAdvance(self._text)
        return QSize(2 * pad + theme.ICON_SM + int(theme.SPACE["space-1"]) + text_w, self.height())

    minimumSizeHint = sizeHint  # noqa: N815

    def _colours(self) -> tuple[QColor, QColor | None, str]:
        t = theme.colour
        if self._tone == "accent":
            return t("accent-soft"), None, "accent-text"
        if self._tone == "ok":
            return theme.with_alpha("ok", 0.10), None, "ok"
        if self._tone == "warn":
            return theme.with_alpha("warn", 0.10), None, "warn"
        if self._tone == "danger":
            return t("danger-bg"), t("danger-border"), "danger-text"
        return t("subtle"), t("subtle-border"), "muted"

    def paintEvent(self, event) -> None:  # noqa: N802
        p = _painter(self)
        rect = QRectF(self.rect())
        fill, border, token = self._colours()
        _rounded(p, rect, rect.height() / 2, fill, border, 1.0)
        pad = theme.SPACE["space-2.5"]
        iy = (rect.height() - theme.ICON_SM) / 2
        if self._busy:
            half = theme.ICON_SM / 2
            p.save()
            p.translate(pad + half, iy + half)
            p.rotate(self._angle)
            p.drawPixmap(QPoint(-round(half), -round(half)), theme.icon_pixmap("loader-2", token, theme.ICON_SM))
            p.restore()
        else:
            _draw_icon(p, self._icon, token, theme.ICON_SM, pad, iy)
        p.setFont(self.font())
        p.setPen(theme.colour(token))
        x = pad + theme.ICON_SM + theme.SPACE["space-1"]
        p.drawText(QRectF(x, 0, rect.width() - x, rect.height()), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self._text)
        p.end()


# -- Chip -----------------------------------------------------------------------------------
class Chip(_Pressable):
    """A 32 px filter pill with an optional count. Checked is the picked one (red)."""

    def __init__(self, text: str, count: int | None = None, highlight: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self._count = count
        self._highlight = highlight
        self.setText(text)
        self.restyle()
        self.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)

    def restyle(self) -> None:
        self.setFont(theme.font("ui", weight=500))
        self.setFixedHeight(theme.CONTROL_SM)
        self.updateGeometry()

    def count(self) -> int | None:
        return self._count

    def setCount(self, count: int | None) -> None:  # noqa: N802
        self._count = count
        self.updateGeometry()
        self.update()

    def highlight(self) -> bool:
        return self._highlight

    def _count_font(self):
        return theme.font("badge")

    def _count_width(self) -> int:
        if self._count is None:
            return 0
        return max(theme.pick(20, 26), QFontMetrics(self._count_font()).horizontalAdvance(str(self._count)) + 12)

    def sizeHint(self) -> QSize:  # noqa: N802
        left = int(theme.SPACE["space-3.5"])
        width = left + QFontMetrics(self.font()).horizontalAdvance(self.text())
        if self._count is not None:
            width += int(theme.SPACE["space-2"]) + self._count_width() + 6
        else:
            width += left
        return QSize(width, theme.CONTROL_SM)

    minimumSizeHint = sizeHint  # noqa: N815

    def paintEvent(self, event) -> None:  # noqa: N802
        p = _painter(self)
        if not self.isEnabled():
            p.setOpacity(theme.DISABLED_OPACITY)
        t = theme.colour
        rect = QRectF(self.rect())
        hot = self._hot()
        if self.isChecked():
            fill, border, label, count_fill, count_text = t("accent"), None, "accent-fg", theme.with_alpha("accent-fg", 0.20), "accent-fg"
        elif self._highlight:
            fill, border, label, count_fill, count_text = t("accent-soft"), None, "accent-text", t("accent-soft"), "accent-text"
        else:
            fill, border = t("panel"), (t("border-strong") if hot else t("border"))
            label = "text" if hot else "muted"
            count_fill, count_text = t("subtle"), "muted"
        _rounded(p, rect, rect.height() / 2, fill, border, 1.0)
        self._ring(p, rect, rect.height() / 2, "accent-fg" if self.isChecked() else "accent")
        left = theme.SPACE["space-3.5"]
        p.setFont(self.font())
        p.setPen(t(label))
        text_w = QFontMetrics(self.font()).horizontalAdvance(self.text())
        p.drawText(QRectF(left, 0, text_w + 2, rect.height()), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self.text())
        if self._count is not None:
            cw = self._count_width()
            cx = left + text_w + theme.SPACE["space-2"]
            ch = theme.pick(20, 26)
            crect = QRectF(cx, (rect.height() - ch) / 2, cw, ch)
            _rounded(p, crect, ch / 2, count_fill, None)
            p.setFont(self._count_font())
            p.setPen(t(count_text))
            p.drawText(crect, int(Qt.AlignmentFlag.AlignCenter), str(self._count))
        p.end()


# -- Switch ---------------------------------------------------------------------------------
class Switch(_Pressable):
    """A 36 x 20 px on/off switch (44 x 24 px in the new look). ``label`` is its accessible name;
    put a visible label beside it."""

    WIDTH, HEIGHT, KNOB, INSET = 36, 20, 16, 2

    def __init__(self, label: str = "", checked: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.restyle()
        self.setAccessibleName(label)
        if label:
            self.setToolTip(label)

    def _dims(self) -> tuple[int, int, int, int]:
        if not theme.NEW_LOOK:
            return self.WIDTH, self.HEIGHT, self.KNOB, self.INSET
        return theme.px(44), theme.px(24), theme.px(20), theme.px(2)

    def restyle(self) -> None:
        width, height, _knob, _inset = self._dims()
        self.setFixedSize(width, height)

    def sizeHint(self) -> QSize:  # noqa: N802
        width, height, _knob, _inset = self._dims()
        return QSize(width, height)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = _painter(self)
        if not self.isEnabled():
            p.setOpacity(theme.DISABLED_OPACITY_ICON)
        rect = QRectF(self.rect())
        on = self.isChecked()
        _rounded(p, rect, rect.height() / 2, theme.colour("accent" if on else "border-strong"), None)
        self._ring(p, rect, rect.height() / 2, "accent-fg" if on else "accent")
        width, height, knob, inset = self._dims()
        x = width - inset - knob if on else inset
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour("accent-fg"))
        p.drawEllipse(QRectF(x, (height - knob) / 2, knob, knob))
        p.end()


# -- Checkbox -------------------------------------------------------------------------------
class Checkbox(_Pressable):
    """An 18 px checkbox (radius 4; 22 px, radius 6 in the new look) with a label and an optional
    hint line under it."""

    BOX = 18

    def __init__(self, text: str, hint: str = "", checked: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setText(text)
        self._hint = hint
        self.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.restyle()

    def restyle(self) -> None:
        self.setFont(theme.font("body"))
        self.setFixedHeight(self.sizeHint().height())

    def _box(self) -> int:
        return theme.pick(self.BOX, 22)

    def _line(self) -> int:
        return theme.pick(20, 24)

    def hint(self) -> str:
        return self._hint

    def sizeHint(self) -> QSize:  # noqa: N802
        gap = int(theme.SPACE["space-3"])
        box = self._box()
        width = box + gap + QFontMetrics(self.font()).horizontalAdvance(self.text())
        height = self._line()
        if self._hint:
            hint_font = theme.font("caption")
            width = max(width, box + gap + QFontMetrics(hint_font).horizontalAdvance(self._hint))
            height += theme.pick(16, 20)
        return QSize(width, max(height, box))

    def paintEvent(self, event) -> None:  # noqa: N802
        p = _painter(self)
        if not self.isEnabled():
            p.setOpacity(0.50)
        t = theme.colour
        size, line = self._box(), self._line()
        box = QRectF(0, (line - size) / 2 if theme.NEW_LOOK else 1, size, size)
        if self.isChecked():
            _rounded(p, box, theme.RADIUS_SM, t("accent"), None)
            tick = theme.pick(12, 16)
            p.drawPixmap(QPoint(round(box.left() + (size - tick) / 2), round(box.top() + (size - tick) / 2)),
                         theme.icon_pixmap("check", "accent-fg", tick, stroke=3.0))
        else:
            _rounded(p, box, theme.RADIUS_SM, t("panel-2"), t("muted") if self._hot() else t("border-strong"), 1.0)
        self._ring(p, box.adjusted(-0, -0, 0, 0), theme.RADIUS_SM, "accent-fg" if self.isChecked() else "accent")
        x = size + theme.SPACE["space-3"]
        p.setFont(self.font())
        p.setPen(t("text"))
        p.drawText(QRectF(x, 0, self.width() - x, line), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self.text())
        if self._hint:
            p.setFont(theme.font("caption"))
            p.setPen(t("faint"))
            p.drawText(QRectF(x, line, self.width() - x, theme.pick(16, 20)), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self._hint)
        p.end()


# -- ProgressBar ----------------------------------------------------------------------------
class ProgressBar(QWidget):
    """A progress bar: ``value`` 0 to 1, or None when the length of the work is unknown.

    The default is the thin 6 px bar. ``with_percent=True`` makes it 17 px tall (the guide's
    16 to 18 px for a bar that carries its percentage) and writes the percentage inside it.
    A started job always shows at least 2%.
    """

    THIN, TALL = 6, 17
    STRIPE_MS = 800

    def __init__(self, value: float | None = 0.0, with_percent: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._value: float | None = None
        self._with_percent = with_percent
        self._label: str | None = None
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._tick)
        self.restyle()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setValue(value)

    def restyle(self) -> None:
        # The guide's Qt exception: a bar that carries its percentage is 16 to 18 px tall.
        self.setFixedHeight(theme.pick(self.TALL, 18) if self._with_percent else theme.pick(self.THIN, 8))
        self.setFont(theme.font("caption", weight=500 if not theme.NEW_LOOK else 600))

    def value(self) -> float | None:
        return self._value

    def setValue(self, value: float | None) -> None:  # noqa: N802
        self._value = None if value is None else min(1.0, max(0.0, float(value)))
        self._sync_timer()
        self.update()

    def withPercent(self) -> bool:  # noqa: N802
        return self._with_percent

    def setLabel(self, text: str | None) -> None:  # noqa: N802
        """Text inside the bar instead of the percentage (for example '240 of 1,900')."""
        self._label = text
        self.update()

    def label(self) -> str:
        if self._label is not None:
            return self._label
        if self._value is None:
            return ""
        return f"{round(self._value * 100)}%"

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(160, self.height())

    def _sync_timer(self) -> None:
        if self._value is None and self.isVisible():
            self._timer.start()
        else:
            self._timer.stop()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._sync_timer()

    def hideEvent(self, event) -> None:  # noqa: N802
        super().hideEvent(event)
        self._timer.stop()

    def _tick(self) -> None:
        self._phase = (self._phase + self._timer.interval() / self.STRIPE_MS) % 1.0
        self.update()

    def _draw_text(self, p: QPainter, rect: QRectF, fill_w: float) -> None:
        text = self.label() if self._with_percent else ""
        if not text:
            return
        p.setFont(self.font())
        flags = int(Qt.AlignmentFlag.AlignCenter)
        p.save()
        p.setClipRect(QRectF(rect.left() + fill_w, rect.top(), rect.width() - fill_w, rect.height()))
        p.setPen(theme.colour("text"))
        p.drawText(rect, flags, text)
        p.restore()
        p.save()
        p.setClipRect(QRectF(rect.left(), rect.top(), fill_w, rect.height()))
        p.setPen(theme.colour("accent-fg"))
        p.drawText(rect, flags, text)
        p.restore()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = _painter(self)
        rect = QRectF(self.rect())
        radius = rect.height() / 2
        _rounded(p, rect, radius, theme.colour("track"), None)
        clip = QPainterPath()
        clip.addRoundedRect(rect, radius, radius)
        p.setClipPath(clip)
        if self._value is None:
            # Unknown length: the full bar in 80% red with white diagonal stripes moving across.
            p.fillRect(rect, theme.with_alpha("accent", 0.8))
            stripe = theme.with_alpha("accent-fg", 0.25)
            step = 12.0
            offset = self._phase * step
            p.setPen(QPen(stripe, 4))
            x = -rect.height() - step + offset
            while x < rect.width() + rect.height():
                p.drawLine(QPointF(x, rect.height()), QPointF(x + rect.height(), 0))
                x += step
            fill_w = rect.width()
        else:
            fill_w = 0.0 if self._value <= 0 else rect.width() * max(self._value, 0.02)
            if fill_w:
                p.fillRect(QRectF(0, 0, fill_w, rect.height()), theme.colour("accent"))
        p.setClipping(False)
        if self._value is not None or self._label is not None:
            self._draw_text(p, rect, fill_w)
        p.end()


# -- Labels ---------------------------------------------------------------------------------
class Label(QLabel):
    """A label in one of the guide's type styles and one colour token; it follows the theme."""

    def __init__(self, text: str = "", style: str = "ui", token: str = "text", parent: QWidget | None = None, **font_options) -> None:
        super().__init__(text, parent)
        self._token = token
        self._style, self._font_options = style, dict(font_options)
        self.setFont(theme.font(style, **font_options))
        self.retheme()

    def restyle(self) -> None:
        self.setFont(theme.font(self._style, **self._font_options))

    def token(self) -> str:
        return self._token

    def setToken(self, token: str) -> None:  # noqa: N802
        self._token = token
        self.retheme()

    def retheme(self) -> None:
        self.setStyleSheet(f"color: {theme.qss(theme.C[self._token])};")


class ElidedLabel(Label):
    """One line that takes the width it is given and cuts its text in the middle to fit.
    ``text()`` stays the whole text."""

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(min(theme.px(60), super().sizeHint().width()), super().minimumSizeHint().height())

    def shown_text(self) -> str:
        width = self.contentsRect().width()
        return QFontMetrics(self.font()).elidedText(self.text(), Qt.TextElideMode.ElideMiddle, width)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setFont(self.font())
        p.setPen(theme.colour(self.token()))
        flags = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextSingleLine
        p.drawText(self.contentsRect(), int(flags), self.shown_text())
        p.end()


class CutLabel(Label):
    """One line that never makes its panel wider: a longer text is cut at the edge, and the tooltip
    then has all of it."""

    def __init__(self, text: str = "", style: str = "ui", token: str = "text", parent: QWidget | None = None, **font_options) -> None:
        super().__init__(text, style, token, parent, **font_options)
        self.setMinimumWidth(1)

    def setText(self, text: str) -> None:  # noqa: N802
        super().setText(text)
        self._tip()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._tip()

    def changeEvent(self, event) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self._tip()

    def _tip(self) -> None:
        cut = QFontMetrics(self.font()).horizontalAdvance(self.text()) > self.contentsRect().width()
        self.setToolTip(f"<qt>{html.escape(self.text())}</qt>" if cut else "")


class WrappedLabel(Label):
    """Text over several lines that never makes its panel wider: a word too long for the panel (a path,
    a file name) is cut at the edge, and the tooltip has the whole text."""

    def __init__(self, text: str = "", style: str = "ui", token: str = "text", parent: QWidget | None = None, **font_options) -> None:
        super().__init__(text, style, token, parent, **font_options)
        self.setWordWrap(True)
        self.setMinimumWidth(1)

    def setText(self, text: str) -> None:  # noqa: N802
        super().setText(text)
        self.setToolTip(f"<qt>{html.escape(text)}</qt>" if text else "")  # (rich text: a tooltip that wraps)


class FlowLayout(QLayout):
    """Items left to right, each at its own size; what does not fit goes on the next line."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._items: list = []

    def addItem(self, item) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):  # noqa: N802
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):  # noqa: N802
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._arrange(QRect(0, 0, width, 0), move=False)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._arrange(rect, move=True)

    def sizeHint(self) -> QSize:  # noqa: N802
        """Everything on one line."""
        hints = [i.sizeHint() for i in self._items if not i.isEmpty()]
        width = sum(h.width() for h in hints) + self.spacing() * max(0, len(hints) - 1)
        return self._with_margins(QSize(width, max((h.height() for h in hints), default=0)))

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize()
        for item in self._items:
            if not item.isEmpty():
                size = size.expandedTo(item.minimumSize())
        return self._with_margins(size)

    def _with_margins(self, size: QSize) -> QSize:
        m = self.contentsMargins()
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _arrange(self, rect: QRect, move: bool) -> int:
        """Place the items (``move``) or only measure; returns the height they need."""
        m, gap = self.contentsMargins(), self.spacing()
        area = rect.marginsRemoved(m)
        lines: list[list] = [[]]
        x = 0
        for item in self._items:
            if item.isEmpty():  # hidden
                continue
            size = item.sizeHint()
            if lines[-1] and x + size.width() > area.width():
                lines.append([])
                x = 0
            lines[-1].append((item, x, size))
            x += size.width() + gap
        y = area.y()
        for number, line in enumerate(lines):
            height = max((size.height() for _i, _x, size in line), default=0)
            y += gap if number else 0
            for item, left, size in line if move else ():
                width = min(size.width(), area.width())
                item.setGeometry(QRect(area.x() + left, y + (height - size.height()) // 2, width, size.height()))
            y += height
        return y - rect.y() + m.bottom()


class IconLabel(QLabel):
    """A Lucide icon as a label, in a colour token; it follows the theme."""

    def __init__(self, name: str, token: str = "muted", size: int = 16, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._name, self._token, self._base = name, token, size  # size: in the old look's pixels
        self._size = theme.icon_size(size)
        self.setFixedSize(self._size, self._size)
        self.retheme()

    def restyle(self) -> None:
        self._size = theme.icon_size(self._base)
        self.setFixedSize(self._size, self._size)

    def setToken(self, token: str) -> None:  # noqa: N802
        self._token = token
        self.retheme()

    def iconName(self) -> str:  # noqa: N802
        return self._name

    def setIconName(self, name: str) -> None:  # noqa: N802
        self._name = name
        self.retheme()

    def retheme(self) -> None:
        self.setPixmap(theme.icon_pixmap(self._name, self._token, self._size))


class BrandMark(QLabel):
    """The R mark at 24 px (in a top bar; 34 px at the top of the rail), the right file for the
    active theme. ``height`` is in guide pixels at 100%."""

    def __init__(self, height: int = 24, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._base = height
        self._height = theme.px(height)
        self.retheme()

    def restyle(self) -> None:
        self._height = theme.px(self._base)

    def retheme(self) -> None:
        pixmap = theme.mark_pixmap(self._height)
        self.setPixmap(pixmap)
        self.setFixedSize(round(pixmap.width() / pixmap.devicePixelRatio()), self._height)


# -- Section header -------------------------------------------------------------------------
class SectionHeader(QWidget):
    """A panel's title (``card-title``) with an optional icon, and room at the right for actions."""

    def __init__(self, title: str, icon: str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(int(theme.SPACE["space-2"]))
        self.icon_label = IconLabel(icon, "muted") if icon else None
        if self.icon_label:
            row.addWidget(self.icon_label)
        self.title_label = Label(title, "card-title")
        row.addWidget(self.title_label)
        row.addStretch(1)
        self._row = row
        self.setFixedHeight(theme.CONTROL_SM)

    def restyle(self) -> None:
        self.setFixedHeight(theme.CONTROL_SM)

    def title(self) -> str:
        return self.title_label.text()

    def addAction(self, widget: QWidget) -> None:  # noqa: N802
        self._row.addWidget(widget)

    def removeAction(self, widget: QWidget) -> None:  # noqa: N802
        """Take an action out again, to put it somewhere else."""
        self._row.removeWidget(widget)


# -- Drop zone ------------------------------------------------------------------------------
class DropZone(QFrame):
    """A frame that takes dropped files: a dashed ``border-strong`` edge on ``panel``, and an
    ``accent`` edge while something is dragged over it. ``filesDropped`` carries local file paths.
    The default content is a prompt (icon, title, hint); ``body`` is the layout to put other
    content in (hide ``prompt`` first)."""

    filesDropped = Signal(list)

    def __init__(self, title: str, hint: str = "", icon: str = "image-plus", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._over = False
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(16, 16, 16, 16)
        self.body.setSpacing(int(theme.SPACE["space-1.5"]))
        self.prompt = QWidget(self)
        col = QVBoxLayout(self.prompt)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(int(theme.SPACE["space-1.5"]))
        self.icon_label = IconLabel(icon, "muted", 24)
        self.title_label = Label(title, "ui", "text", weight=500 if theme.NEW_LOOK else None)
        self.hint_label = Label(hint, "caption", "faint")
        for widget in (self.icon_label, self.title_label, self.hint_label):
            col.addWidget(widget, 0, Qt.AlignmentFlag.AlignHCenter)
        self.hint_label.setVisible(bool(hint))
        self.body.addStretch(1)
        self.body.addWidget(self.prompt)
        self.body.addStretch(1)

    def dragOver(self) -> bool:  # noqa: N802
        return self._over

    def setDragOver(self, on: bool) -> None:  # noqa: N802
        self._over = on
        self.update()

    @staticmethod
    def _local_files(mime) -> list[str]:
        if not mime.hasUrls():
            return []
        return [u.toLocalFile() for u in mime.urls() if isinstance(u, QUrl) and u.isLocalFile()]

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if self._local_files(event.mimeData()):
            event.acceptProposedAction()
            self.setDragOver(True)
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self.setDragOver(False)
        event.accept()

    def dropEvent(self, event) -> None:  # noqa: N802
        files = self._local_files(event.mimeData())
        self.setDragOver(False)
        if files:
            event.acceptProposedAction()
            self.filesDropped.emit([str(Path(f)) for f in files])
        else:
            event.ignore()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = _painter(self)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        radius = theme.RADIUS_XL
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour("panel"))
        p.drawRoundedRect(rect, radius, radius)
        pen = QPen(theme.colour("accent" if self._over else "border-strong"), 1.0)
        pen.setStyle(Qt.PenStyle.DashLine)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(rect, radius, radius)
        p.end()


# -- Stepper --------------------------------------------------------------------------------
class Stepper(QWidget):
    """A number box with a - and a + button beside it: the guide's stepper in the new look. In the
    old look only the box shows, as it always did. ``spin`` stays the box the code reads."""

    def __init__(self, spin: QSpinBox, name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.spin = spin
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(int(theme.SPACE["space-1.5"]))
        self.minus_button = IconButton("minus", f"{name}: one less", framed=True)
        self.plus_button = IconButton("plus", f"{name}: one more", framed=True)
        for button, step in ((self.minus_button, spin.stepDown), (self.plus_button, spin.stepUp)):
            button.setAutoRepeat(True)
            button.clicked.connect(step)
        row.addWidget(self.minus_button)
        row.addWidget(spin)
        row.addWidget(self.plus_button)
        spin.valueChanged.connect(self._sync)
        self.restyle()

    def restyle(self) -> None:
        for button in (self.minus_button, self.plus_button):
            button.setVisible(theme.NEW_LOOK)
        self._sync()

    def _sync(self, *_args) -> None:
        self.minus_button.setEnabled(self.spin.isEnabled() and self.spin.value() > self.spin.minimum())
        self.plus_button.setEnabled(self.spin.isEnabled() and self.spin.value() < self.spin.maximum())
