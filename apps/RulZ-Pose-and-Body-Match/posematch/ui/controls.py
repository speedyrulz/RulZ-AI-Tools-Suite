"""The controls row: Pose and Facing sliders, mirrored matching, minimum score and top N.

Pose, Facing and the mirror switch change the ranking (``changed``: the window re-scores
through the host, which only does arithmetic). Minimum score and top N only filter what is
shown (``filters_changed``). The "Search options" part (``search_options``: its button ends the
row under the sliders, the options open below) sends
the same two signals, and ``grouping_changed``. Every change is saved to the settings after about 500 ms.
"""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QEvent, QTimer, Qt, Signal
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QSlider, QSpinBox, QVBoxLayout, QWidget

from posematch.contract import Person, ScoreWeights
from posematch.library.view import ViewFilters
from posematch.query_options import QueryOptions

from . import theme
from .search_options import SearchOptions
from .settings import Settings
from .widgets import FlowLayout, Label, SectionHeader, Stepper, Switch

SAVE_DELAY_MS = 500


class ControlsPanel(QFrame):
    changed = Signal()  # pose, facing, mirror, wanted facing, parts or "everyone" changed: score again
    filters_changed = Signal()  # minimum score, top N or "Show only" changed: filter what is shown
    grouping_changed = Signal()  # "Group similar poses" or "Similar" changed: group what is shown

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
        self.search = SearchOptions(settings)
        row.addWidget(self.search.toggle_button)  # last: it costs no height while the row has room
        col.addLayout(row)
        self.row = row

        self.hint = Label("", "caption", "warn-text")
        self.hint.setVisible(False)
        col.addWidget(self.hint)

        col.addWidget(self.search)
        self._sync_search()
        # Tab: the row, the button, then "Reset options" or the unfolded options.
        QWidget.setTabOrder(self.top_n_stepper.plus_button, self.search.toggle_button)
        QWidget.setTabOrder(self.search.toggle_button, self.search.reset_button)
        # The height this panel may take with room left for a row of results (the window sets it).
        self.room_provider: Callable[[], int] | None = None
        self.compact = False  # True while the unfolded options take the sliders' place
        self._fit_timer = QTimer(self)
        self._fit_timer.setSingleShot(True)
        self._fit_timer.setInterval(0)
        self._fit_timer.timeout.connect(self.fit_options)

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
        self.search.changed.connect(self._on_query_options)
        self.search.filters_changed.connect(self._on_filters)
        self.search.grouping_changed.connect(self._on_grouping)
        self.search.layout_changed.connect(self._sync_search)
        self.search.layout_changed.connect(self.schedule_fit)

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
        self.header.setVisible(not new and not self.compact)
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
        self.schedule_fit()

    # -- fitting the unfolded options ---------------------------------------------------------
    def watch_room(self, widget: QWidget) -> None:
        """Fit the options again whenever ``widget`` (the results' pages) changes its size."""
        widget.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.Resize:
            self.schedule_fit()
        return super().eventFilter(watched, event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.schedule_fit()

    def schedule_fit(self) -> None:
        self._fit_timer.start()

    def _sync_search(self) -> None:
        self.search.setVisible(self.search.has_content())  # hidden: no gap under the row either

    def _basic_widgets(self) -> list[QWidget]:
        """The sliders and the row under them, without the "Search options" button."""
        row = [self.row.itemAt(i).widget() for i in range(self.row.count())]
        row.remove(self.search.toggle_button)
        return [self.pose_label, self.pose_slider, self.pose_value,
                self.facing_label, self.facing_slider, self.facing_value, *row]

    def _basic_height(self, width: int) -> int:
        """What the header, the sliders, the row and the hint need, whether shown now or not."""
        gap = self.layout().spacing()
        lines = [(self.pose_label, self.pose_slider, self.pose_value),
                 (self.facing_label, self.facing_slider, self.facing_value)]
        heights = [max(w.sizeHint().height() for w in line) for line in lines]
        height = max(heights) if theme.NEW_LOOK else sum(heights) + self.grid.verticalSpacing()
        x, line, rows = 0, 0, []
        for group in [*self._basic_widgets()[6:], self.search.toggle_button]:
            size = group.sizeHint()
            if x and x + size.width() > width:
                rows.append(line)
                x, line = 0, 0
            x += size.width() + self.row.spacing()
            line = max(line, size.height())
        rows.append(line)
        height += gap + sum(rows) + self.row.spacing() * (len(rows) - 1)
        if not theme.NEW_LOOK:
            height += theme.CONTROL_SM + gap  # the "Controls" header's fixed height
        if not self.hint.isHidden():
            height += gap + self.hint.sizeHint().height()
        return height

    def fit_options(self) -> None:
        """Keep a full row of results. Unfolded options get the height that leaves one and scroll
        when that is less than they need; in a window too short even for that, they take the
        sliders' place until they are folded. Folded with a summary line, the old look's
        "Controls" header gives way when the line would not fit beside that row."""
        height, compact, header = 0, False, not theme.NEW_LOOK
        margins = self.contentsMargins()
        inner = self.layout().contentsMargins()
        edges = margins.top() + margins.bottom() + inner.top() + inner.bottom()
        width = self.width() - margins.left() - margins.right() - inner.left() - inner.right()
        gap = self.layout().spacing()
        room = None if self.room_provider is None or not self.isVisible() else self.room_provider()
        if self.search.expanded():
            natural = height = self.search.body_height(width)
            if room is not None:
                left = room - edges - gap - self._basic_height(width)
                usable = 3 * theme.CONTROL_SM  # less than this is no use to scroll in
                if left >= min(natural, usable):
                    height = min(natural, left)
                else:
                    compact = True
                    around = edges + theme.CONTROL_SM + gap  # the row with the button alone
                    if not self.hint.isHidden():  # the weights hint stays
                        around += gap + self.hint.sizeHint().height()
                    height = min(natural, max(room - around, 2 * theme.CONTROL_SM))
            bar = self.search.body.verticalScrollBar()
            if height < natural:  # the scroll bar takes width, so the content may need more lines
                height = min(height, self.search.body_height(width - bar.sizeHint().width()))
        elif header and room is not None and self.search.has_content():
            line = self.search.head.layout()
            line.activate()
            tall = line.totalHeightForWidth(width) if line.hasHeightForWidth() else line.sizeHint().height()
            header = edges + self._basic_height(width) + gap + tall <= room
        self.compact = compact
        for widget in self._basic_widgets():
            widget.setVisible(not compact)
        self.header.setVisible(header and not compact)
        if self.search.expanded():
            self.search.body.setFixedHeight(height)

    # -- values -----------------------------------------------------------------------------
    def weights(self) -> ScoreWeights:
        return ScoreWeights(pose=float(self.pose_slider.value()), facing=float(self.facing_slider.value()))

    def allow_mirror(self) -> bool:
        return self.mirror_switch.isChecked()

    def min_score(self) -> int:
        return self.min_score_spin.value()

    def top_n(self) -> int:
        return self.top_n_spin.value()

    def query_options(self) -> QueryOptions:
        return self.search.query_options()

    def check_everyone(self) -> bool:
        return self.search.check_everyone()

    def view_filters(self) -> ViewFilters:
        return self.search.filters(self.min_score())

    def grouping(self) -> tuple[bool, int]:
        """Whether similar poses share a tile, and how alike they must be."""
        return self.search.grouping()

    def set_query_person(self, person: Person | None) -> None:
        """The input person matched now (the switches that may be turned off depend on it)."""
        self.search.set_query_person(person)

    def set_facing_counts(self, counts: dict[str, int] | None) -> None:
        self.search.set_facing_counts(counts)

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

    def _on_query_options(self) -> None:
        self._touched()
        self.changed.emit()

    def _on_filters(self) -> None:
        self._touched()
        self.filters_changed.emit()

    def _on_grouping(self) -> None:
        self._touched()
        self.grouping_changed.emit()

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
        self.search.store(s)
        if self._save is not None:
            self._save()
