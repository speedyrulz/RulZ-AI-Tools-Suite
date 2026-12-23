"""The controls row: Pose and Facing sliders, mirrored matching, minimum score and top N.

Pose, Facing and the mirror switch change the ranking (``changed``: the window re-scores
through the host, which only does arithmetic). Minimum score and top N only filter what is
shown (``filters_changed``). Every change is saved to the settings after about 500 ms.
"""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QSlider, QSpinBox, QVBoxLayout, QWidget

from posematch.contract import ScoreWeights

from . import theme
from .settings import Settings
from .widgets import FlowLayout, Label, SectionHeader, Stepper, Switch

SAVE_DELAY_MS = 500


class ControlsPanel(QFrame):
    changed = Signal()  # pose, facing or mirror changed: score again
    filters_changed = Signal()  # minimum score or top N changed: filter what is shown

    def __init__(self, settings: Settings, save: Callable[[], None] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self._settings = settings
        self._save = save
        pad = int(theme.SPACE["space-3.5"])
        col = QVBoxLayout(self)
        col.setContentsMargins(pad, pad, pad, pad)
        col.setSpacing(int(theme.SPACE["space-3"]))
        self.header = SectionHeader("Controls", "settings")
        col.addWidget(self.header)

        grid = QGridLayout()
        grid.setHorizontalSpacing(int(theme.SPACE["space-4"]))
        grid.setVerticalSpacing(int(theme.SPACE["space-2"]))
        self.grid = grid
        self.pose_slider, self.pose_value = self._slider(settings.pose_weight)
        self.facing_slider, self.facing_value = self._slider(settings.facing_weight)
        self.pose_label = Label("Pose", "ui", "text")
        self.facing_label = Label("Facing", "ui", "text")
        self.pose_slider.setAccessibleName("Pose")
        self.facing_slider.setAccessibleName("Facing")
        grid.addWidget(self.pose_label, 0, 0)
        grid.addWidget(self.pose_slider, 0, 1)
        grid.addWidget(self.pose_value, 0, 2)
        grid.addWidget(self.facing_label, 1, 0)
        grid.addWidget(self.facing_slider, 1, 1)
        grid.addWidget(self.facing_value, 1, 2)
        grid.setColumnStretch(1, 1)
        col.addLayout(grid)

        # Three groups that go on a second line when the panel is too narrow for them.
        row = FlowLayout()
        row.setSpacing(int(theme.SPACE["space-4"]))
        self.mirror_switch = Switch("Match mirrored poses", settings.allow_mirror)
        row.addWidget(self._group(
            self.mirror_switch, Label("Match mirrored poses", "ui", "text"), gap_after=int(theme.SPACE["space-4"])))
        self.min_score_spin = self._spin(0, 100, settings.min_score)
        self.min_score_spin.setAccessibleName("Minimum score")
        self.min_score_stepper = Stepper(self.min_score_spin, "Minimum score")
        row.addWidget(self._group(Label("Minimum score", "ui", "text"), self.min_score_stepper))
        self.top_n_spin = self._spin(1, 100000, settings.top_n)
        self.top_n_spin.setAccessibleName("Show top")
        self.top_n_stepper = Stepper(self.top_n_spin, "Show top")
        row.addWidget(self._group(Label("Show top", "ui", "text"), self.top_n_stepper))
        col.addLayout(row)
        self.row = row

        self.hint = Label("", "caption", "warn-text")
        self.hint.setVisible(False)
        col.addWidget(self.hint)

        self._last_valid = (settings.pose_weight, settings.facing_weight)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(SAVE_DELAY_MS)
        self._save_timer.timeout.connect(self.flush)

        self.pose_slider.valueChanged.connect(self._on_weights)
        self.facing_slider.valueChanged.connect(self._on_weights)
        self.mirror_switch.toggled.connect(self._on_mirror)
        self.min_score_spin.valueChanged.connect(self._on_filters)
        self.top_n_spin.valueChanged.connect(self._on_filters)

    # -- building ---------------------------------------------------------------------------
    def _slider(self, value: int) -> tuple[QSlider, Label]:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(int(value))
        slider.setMinimumWidth(180)
        label = Label(str(int(value)), "ui", "muted")
        label.setMinimumWidth(28)
        return slider, label

    @staticmethod
    def _group(*widgets: QWidget, gap_after: int = 0) -> QWidget:
        """Widgets that stay together on one line."""
        group = QWidget()
        box = QHBoxLayout(group)
        box.setContentsMargins(0, 0, gap_after, 0)
        box.setSpacing(int(theme.SPACE["space-4"]))
        for widget in widgets:
            box.addWidget(widget)
        return group

    @staticmethod
    def _spin(low: int, high: int, value: int) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(low, high)
        spin.setValue(int(value))
        # No visible buttons (their width is 0 in the style sheet); NoButtons would leave the editor 1 px wide.
        spin.setButtonSymbols(QSpinBox.ButtonSymbols.UpDownArrows)
        spin.setFixedWidth(84)
        spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        return spin

    def apply_look(self, new: bool) -> None:
        """A card of its own in the old look; in the new look a bar over the results (inside their
        card), with Pose and Facing side by side and steppers for the two numbers."""
        self.setObjectName("controlsBar" if new else "card")
        self.style().unpolish(self)
        self.style().polish(self)
        self.setFrameStyle(self.frameStyle())  # the frame width the card's border sets, again
        self.header.setVisible(not new)
        pad = 0 if new else 14
        theme.set_margins(self.layout(), pad, pad, pad, pad, 14 if new else 12)
        grid = self.grid
        if new:
            grid.addWidget(self.facing_label, 0, 3)
            grid.addWidget(self.facing_slider, 0, 4)
            grid.addWidget(self.facing_value, 0, 5)
            grid.setColumnStretch(4, 1)
        else:
            grid.addWidget(self.facing_label, 1, 0)
            grid.addWidget(self.facing_slider, 1, 1)
            grid.addWidget(self.facing_value, 1, 2)
            grid.setColumnStretch(4, 0)
        theme.set_margins(grid, 0, 0, 0, 0, 16, 8)
        for slider in (self.pose_slider, self.facing_slider):
            slider.setMinimumWidth(theme.pick(180, 140))
        for value in (self.pose_value, self.facing_value):
            value.setMinimumWidth(theme.pick(28, 32))
        for spin in (self.min_score_spin, self.top_n_spin):
            spin.setFixedWidth(theme.pick(84, 84))
            spin.setAlignment(Qt.AlignmentFlag.AlignCenter if new else Qt.AlignmentFlag.AlignRight)

    # -- values -----------------------------------------------------------------------------
    def weights(self) -> ScoreWeights:
        return ScoreWeights(pose=float(self.pose_slider.value()), facing=float(self.facing_slider.value()))

    def allow_mirror(self) -> bool:
        return self.mirror_switch.isChecked()

    def min_score(self) -> int:
        return self.min_score_spin.value()

    def top_n(self) -> int:
        return self.top_n_spin.value()

    # -- reacting ---------------------------------------------------------------------------
    def _on_weights(self) -> None:
        pose, facing = self.pose_slider.value(), self.facing_slider.value()
        if pose == 0 and facing == 0:
            # Both 0 would count nothing: keep the last valid pair and say why.
            for slider, value in ((self.pose_slider, self._last_valid[0]), (self.facing_slider, self._last_valid[1])):
                slider.blockSignals(True)
                slider.setValue(value)
                slider.blockSignals(False)
            self.hint.setText("Pose and Facing cannot both be 0; one of them has to count.")
            self.hint.setVisible(True)
            self._show_values()
            return
        self.hint.setVisible(False)
        self._last_valid = (pose, facing)
        self._show_values()
        self._touched()
        self.changed.emit()

    def _show_values(self) -> None:
        self.pose_value.setText(str(self.pose_slider.value()))
        self.facing_value.setText(str(self.facing_slider.value()))

    def _on_mirror(self) -> None:
        self._touched()
        self.changed.emit()

    def _on_filters(self) -> None:
        self._touched()
        self.filters_changed.emit()

    def _touched(self) -> None:
        self._save_timer.start()

    def flush_pending(self) -> None:
        """Save now if a change is waiting for the debounce timer (the window calls this on close)."""
        if self._save_timer.isActive():
            self.flush()

    def flush(self) -> None:
        """Write the values to the settings now (the debounce timer calls this)."""
        self._save_timer.stop()
        s = self._settings
        s.pose_weight, s.facing_weight = self.pose_slider.value(), self.facing_slider.value()
        s.allow_mirror = self.mirror_switch.isChecked()
        s.min_score, s.top_n = self.min_score_spin.value(), self.top_n_spin.value()
        if self._save is not None:
            self._save()
