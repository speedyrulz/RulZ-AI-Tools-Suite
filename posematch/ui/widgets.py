"""The RulZ controls, painted from the active theme.

Every widget asks ``theme.colour(token)`` while it paints, so a theme switch (``theme.apply``)
only has to repaint them. Sizes, radii and type come from the guide's tokens. Focus is the
guide's ring for Qt: a 2 px ``accent`` border inside the widget (white on a red fill), shown for
keyboard focus only (buttons take focus from Tab, not from a click); large areas use a 1 px
``border-strong``. Disabled controls draw at 45% opacity (40% for icon buttons and switches).
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from . import theme

VARIANTS = ("primary", "secondary", "outline", "ghost", "danger")
SIZES = ("sm", "md", "lg")
TONES = ("neutral", "accent", "ok", "warn", "danger")

# Per size: height, radius, label size px, weight, side padding, gap, icon px.
_BUTTON_SIZES = {
    "sm": (theme.CONTROL_SM, theme.RADIUS_MD, 13, 500, 12, 6, 14),
    "md": (theme.CONTROL_MD, theme.RADIUS_LG, 14, 500, 16, 8, 16),
    "lg": (theme.CONTROL_LG, theme.RADIUS_LG, 15, 600, 24, 8, 16),
}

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
        if variant not in VARIANTS:
            raise ValueError(f"unknown button variant {variant!r}")
        self._variant = variant
        self._enabled_changed()
        self.update()

    def buttonSize(self) -> str:  # noqa: N802
        return self._size

    def setIconName(self, name: str | None) -> None:  # noqa: N802
        self._icon = name
        self.updateGeometry()
        self.update()

    def _apply_size(self) -> None:
        height, _radius, size_px, weight, _pad, _gap, _icon = _BUTTON_SIZES[self._size]
        self.setFont(theme.font("button", weight=weight, size_px=size_px))
        self.setFixedHeight(height)
        self.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.updateGeometry()

    def _enabled_changed(self) -> None:
        # The glow sits under a primary button and goes when it is disabled.
        want = self._variant == "primary" and self.isEnabled()
        if want and self.graphicsEffect() is None:
            self.setGraphicsEffect(theme.glow_effect(self))
        elif not want and self.graphicsEffect() is not None:
            self.setGraphicsEffect(None)

    def sizeHint(self) -> QSize:  # noqa: N802
        height, _r, _s, _w, pad, gap, icon_px = _BUTTON_SIZES[self._size]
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
            return (t("accent-hover") if hot else t("accent")), None, "accent-fg", "accent-fg"
        if v == "danger":
            return (t("danger-hover") if hot else t("danger-bg")), t("danger-border"), "danger-text", "danger-text"
        if v == "outline":
            return (t("accent-soft") if hot else None), t("accent"), "link", "link"
        if v == "ghost":
            return (t("hover") if hot else None), None, ("text" if hot else "muted"), ("text" if hot else "muted")
        return (t("hover") if hot else t("panel-2")), (t("border-strong") if hot else t("border")), "text", "text"

    def paintEvent(self, event) -> None:  # noqa: N802
        _h, radius, _s, _w, pad, gap, icon_px = _BUTTON_SIZES[self._size]
        p = _painter(self)
        if not self.isEnabled():
            p.setOpacity(theme.DISABLED_OPACITY)
        rect = QRectF(self.rect())
        fill, border, label_token, icon_token = self._colours()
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
    """A square button with one 16 px icon. ``label`` is its tooltip and accessible name."""

    def __init__(self, icon: str, label: str, size: str = "md", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        if size not in ("sm", "md"):
            raise ValueError(f"unknown icon button size {size!r}")
        self._icon = icon
        self._size = size
        side = theme.CONTROL_SM if size == "sm" else theme.CONTROL_MD
        self.setFixedSize(side, side)
        self.setLabel(label)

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
        _rounded(p, rect, theme.RADIUS_LG, theme.colour("hover") if hot else None, None)
        self._ring(p, rect, theme.RADIUS_LG)
        _draw_icon(
            p, self._icon, "text" if hot else "muted", theme.ICON_MD,
            (rect.width() - theme.ICON_MD) / 2, (rect.height() - theme.ICON_MD) / 2,
        )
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
        self.setFont(theme.font("badge"))
        self.setFixedHeight(24)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._busy = False
        self._angle = 0.0
        self._spin_timer = QTimer(self)
        self._spin_timer.setInterval(40)
        self._spin_timer.timeout.connect(self._spin)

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
        return QSize(2 * pad + theme.ICON_SM + int(theme.SPACE["space-1"]) + text_w, 24)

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
        self.setFont(theme.font("ui", weight=500))
        self.setFixedHeight(theme.CONTROL_SM)
        self.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)

    def count(self) -> int | None:
        return self._count

    def setCount(self, count: int | None) -> None:  # noqa: N802
        self._count = count
        self.updateGeometry()
        self.update()

    def highlight(self) -> bool:
        return self._highlight

    def setHighlight(self, on: bool) -> None:  # noqa: N802
        self._highlight = on
        self.update()

    def _count_font(self):
        return theme.font("badge")

    def _count_width(self) -> int:
        if self._count is None:
            return 0
        return max(20, QFontMetrics(self._count_font()).horizontalAdvance(str(self._count)) + 12)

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
            crect = QRectF(cx, (rect.height() - 20) / 2, cw, 20)
            _rounded(p, crect, 10, count_fill, None)
            p.setFont(self._count_font())
            p.setPen(t(count_text))
            p.drawText(crect, int(Qt.AlignmentFlag.AlignCenter), str(self._count))
        p.end()


# -- Switch ---------------------------------------------------------------------------------
class Switch(_Pressable):
    """A 36 x 20 px on/off switch. ``label`` is its accessible name; put a visible label beside it."""

    WIDTH, HEIGHT, KNOB, INSET = 36, 20, 16, 2

    def __init__(self, label: str = "", checked: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setFixedSize(self.WIDTH, self.HEIGHT)
        self.setAccessibleName(label)
        if label:
            self.setToolTip(label)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self.WIDTH, self.HEIGHT)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = _painter(self)
        if not self.isEnabled():
            p.setOpacity(theme.DISABLED_OPACITY_ICON)
        rect = QRectF(self.rect())
        on = self.isChecked()
        _rounded(p, rect, rect.height() / 2, theme.colour("accent" if on else "border-strong"), None)
        self._ring(p, rect, rect.height() / 2, "accent-fg" if on else "accent")
        x = self.WIDTH - self.INSET - self.KNOB if on else self.INSET
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.colour("accent-fg"))
        p.drawEllipse(QRectF(x, self.INSET, self.KNOB, self.KNOB))
        p.end()


# -- Checkbox -------------------------------------------------------------------------------
class Checkbox(_Pressable):
    """An 18 px checkbox (radius 4) with a label and an optional hint line under it."""

    BOX = 18

    def __init__(self, text: str, hint: str = "", checked: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setText(text)
        self._hint = hint
        self.setFont(theme.font("body"))
        self.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(self.sizeHint().height())

    def hint(self) -> str:
        return self._hint

    def sizeHint(self) -> QSize:  # noqa: N802
        gap = int(theme.SPACE["space-3"])
        width = self.BOX + gap + QFontMetrics(self.font()).horizontalAdvance(self.text())
        height = 20
        if self._hint:
            hint_font = theme.font("caption")
            width = max(width, self.BOX + gap + QFontMetrics(hint_font).horizontalAdvance(self._hint))
            height += 16
        return QSize(width, max(height, self.BOX))

    def paintEvent(self, event) -> None:  # noqa: N802
        p = _painter(self)
        if not self.isEnabled():
            p.setOpacity(0.50)
        t = theme.colour
        box = QRectF(0, 1, self.BOX, self.BOX)
        if self.isChecked():
            _rounded(p, box, theme.RADIUS_SM, t("accent"), None)
            p.drawPixmap(QPoint(3, 4), theme.icon_pixmap("check", "accent-fg", 12, stroke=3.0))
        else:
            _rounded(p, box, theme.RADIUS_SM, t("panel-2"), t("muted") if self._hot() else t("border-strong"), 1.0)
        self._ring(p, box.adjusted(-0, -0, 0, 0), theme.RADIUS_SM, "accent-fg" if self.isChecked() else "accent")
        x = self.BOX + theme.SPACE["space-3"]
        p.setFont(self.font())
        p.setPen(t("text"))
        p.drawText(QRectF(x, 0, self.width() - x, 20), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self.text())
        if self._hint:
            p.setFont(theme.font("caption"))
            p.setPen(t("faint"))
            p.drawText(QRectF(x, 20, self.width() - x, 16), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self._hint)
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
        self.setFixedHeight(self.TALL if with_percent else self.THIN)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFont(theme.font("caption", weight=500))
        self.setValue(value)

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
        self.setFont(theme.font(style, **font_options))
        self.retheme()

    def token(self) -> str:
        return self._token

    def setToken(self, token: str) -> None:  # noqa: N802
        self._token = token
        self.retheme()

    def retheme(self) -> None:
        self.setStyleSheet(f"color: {theme.qss(theme.C[self._token])};")


class IconLabel(QLabel):
    """A Lucide icon as a label, in a colour token; it follows the theme."""

    def __init__(self, name: str, token: str = "muted", size: int = theme.ICON_MD, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._name, self._token, self._size = name, token, size
        self.setFixedSize(size, size)
        self.retheme()

    def iconName(self) -> str:  # noqa: N802
        return self._name

    def setIconName(self, name: str) -> None:  # noqa: N802
        self._name = name
        self.retheme()

    def retheme(self) -> None:
        self.setPixmap(theme.icon_pixmap(self._name, self._token, self._size))


class BrandMark(QLabel):
    """The R mark at 24 px, the right file for the active theme."""

    def __init__(self, height: int = 24, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._height = height
        self.retheme()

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

    def title(self) -> str:
        return self.title_label.text()

    def addAction(self, widget: QWidget) -> None:  # noqa: N802
        self._row.addWidget(widget)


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
        self.title_label = Label(title, "ui", "text")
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
