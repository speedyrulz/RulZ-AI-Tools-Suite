"""Compact WSL RAM readout for the status area, next to the GPU strip."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QStatusBar, QWidget

from ..wslmem import MemInfo, is_low
from . import theme


def _set_style(widget: QWidget, text: str) -> None:
    """Setting a style sheet restyles the widget even when it is the same one; most readings change none."""
    if widget.styleSheet() != text:
        widget.setStyleSheet(text)


class RamBar(QWidget):
    """"WSL RAM", a thin usage bar and "41.2 / 64.0 GB free".

    Normal use is drawn in neutral tokens; red is kept for the low state, which also
    says "low" in words. It follows theme switches through ``retheme``.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._info: MemInfo | None = None
        self._warn_percent = 0
        self._stale = True   # no live reading right now (never read, or the monitor stopped)
        self._wsl = True     # the reading is WSL's ("WSL RAM"); False: Windows' ("RAM")
        self._had_reading = False   # of the source shown now
        self._hide_empty = False    # no configuration runs in WSL: nothing to show before a first reading
        self._shown = True
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 2, 8, 2)
        layout.setSpacing(8)
        self._title = QLabel("WSL RAM")
        self._bar = QProgressBar()
        self._bar.setTextVisible(False)
        self._bar.setRange(0, 100)
        self._bar.setFixedWidth(70)
        self._text = QLabel()
        layout.addWidget(self._title)
        layout.addWidget(self._bar)
        layout.addWidget(self._text)
        self._render()

    # -- public ---------------------------------------------------------------
    def set_info(self, info: MemInfo | None, warn_percent: int) -> None:
        self._info = info
        self._warn_percent = warn_percent
        self._stale = info is None
        self._had_reading = self._had_reading or info is not None
        self._render()
        self._update_shown()

    def set_hide_without_reading(self, hide: bool) -> None:
        self._hide_empty = bool(hide)
        self._update_shown()

    def set_source(self, wsl: bool) -> None:
        """Whose memory is shown: WSL's, or Windows' (only configurations that run on Windows are active).
        A reading of the other one is dropped."""
        if bool(wsl) != self._wsl:
            self._wsl = bool(wsl)
            self._info = None
            self._stale = True
            self._had_reading = False
            self._render()
            self._update_shown()

    @property
    def has_reading(self) -> bool:
        return self._had_reading

    @property
    def title(self) -> str:
        return "WSL RAM" if self._wsl else "RAM"

    def set_idle(self) -> None:
        """Nothing is being read now. The last reading, if any, stays but is marked as old."""
        self._stale = True
        self._render()

    def retheme(self) -> None:
        self._render()

    # -- drawing --------------------------------------------------------------
    def _update_shown(self) -> None:
        shown = self._had_reading or not self._hide_empty
        if shown == self._shown:
            return
        self._shown = shown
        bar = self.parentWidget()
        if not shown:
            self.hide()
        elif isinstance(bar, QStatusBar) and bar.currentMessage():
            # Showing now would draw over the message; the status bar shows the widget when the message goes.
            self.setAttribute(Qt.WidgetAttribute.WA_WState_ExplicitShowHide, False)
        else:
            self.show()

    def _render(self) -> None:
        info = self._info
        low = (not self._stale) and is_low(info, self._warn_percent)
        if info is None:
            text_token, bar_token = "faint", "faint"
            self._title.setText(f"{self.title}:")
            self._text.setText("no reading")
            self._bar.setVisible(False)
            self.setToolTip("No reading yet.\n" + (
                "Read from /proc/meminfo inside WSL while a server is running." if self._wsl
                else "Read from Windows while a server is running."))
        else:
            if self._stale:
                text_token, bar_token = "faint", "faint"
                self._text.setText(f"{info.text()} (last reading)")
            elif low:
                text_token, bar_token = "danger-text", "danger"
                self._text.setText(f"{info.text()}, low")
            else:
                text_token, bar_token = "muted", "muted"
                self._text.setText(info.text())
            self._title.setText(self.title)
            self._bar.setVisible(True)
            self._bar.setValue(max(0, min(100, round(100 - info.available_percent))))
            self.setToolTip(self._tooltip(info))
        _set_style(self._title, f"color: {theme.qss(theme.C['faint' if self._stale else 'muted'])};")
        _set_style(self._text, f"color: {theme.qss(theme.C[text_token])};")
        _set_style(
            self._bar,
            f"QProgressBar {{ background: {theme.qss(theme.C['track'])}; border: none; border-radius: 3px; "
            f"min-height: 6px; max-height: 6px; }}"
            f"QProgressBar::chunk {{ background: {theme.qss(theme.C[bar_token])}; border-radius: 3px; }}")

    def _tooltip(self, info: MemInfo) -> str:
        lines = [f"Total: {info.total_gb:.1f} GB",
                 f"Available: {info.available_gb:.1f} GB ({info.available_percent:.0f}%)",
                 f"Warning level: below {self._warn_percent}% available"]
        if self._stale:
            lines.append("Not being read now: this is the last reading.")
        lines.append("Read from /proc/meminfo inside WSL" if self._wsl else "Read from Windows")
        return "\n".join(lines)
