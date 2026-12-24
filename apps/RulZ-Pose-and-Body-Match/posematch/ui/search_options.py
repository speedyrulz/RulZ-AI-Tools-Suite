"""The "Search options" part of the controls panel: ask for another facing than the input's,
leave arms, legs or head out of the comparison, check everyone in a picture instead of only its
main person, group similar poses, and show only some references. The panel puts
``toggle_button`` at the end of its row of switches; this widget is the line or the options
under that row, and is hidden while folded with everything at its default.

``changed`` is for the first three (the input is scored again), ``filters_changed`` for "Show only"
(the list is only filtered), ``grouping_changed`` for "Group similar poses" and "Similar". Nothing here
scores anything; ``posematch.query_options`` and ``posematch.library.view`` do the work.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from posematch.contract import Person
from posematch.library.view import FACING_GROUPS, ViewFilters
from posematch.query_options import FACINGS, PARTS, QueryOptions, can_ignore, effective_ignored
from posematch.scoring.facing import facing_label

from . import theme
from .settings import GROUP_LIMIT_DEFAULT, GROUP_LIMIT_MAX, GROUP_LIMIT_MIN, Settings
from .widgets import Button, Chip, FlowLayout, Label, Stepper, Switch

SAME_AS_INPUT = "Same as input"
GROUP_NAMES = {"front": "Front", "three_quarter": "Three-quarter", "profile": "Profile", "back": "Back"}
PART_NAMES = {"arms": "Arms", "legs": "Legs", "head": "Head"}
EVERY_PART_COUNTS = "This input shows too little of the body, so every part counts."
NOT_BOTH = "Arms and legs cannot both be left out."
IN_FRAME_TIP = ("In frame means inside the picture. With the NLF engine, a limb hidden behind "
                "something still counts.")
HINT = IN_FRAME_TIP + " At least 0 limbs means no limit."
EVERYONE_NAME = "Check everyone in a photo"
EVERYONE_HINT = "A picture is ranked by the best matching person in it, not only the main one."
EVERYONE_SUMMARY = "Everyone in the photo"
GROUP_NAME = "Group similar poses"
LIMIT_NAME = "Similar"
GROUP_HINT = ("Nearly the same poses, facing the same way, share one tile; a higher Similar asks "
              "for them to be more alike.")
GROUP_SUMMARY = "Similar poses grouped"


def _parts_words(parts: list[str]) -> str:
    """'the legs', 'the arms or the head', 'the arms, the legs or the head'."""
    names = [f"the {part}" for part in parts]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} or {names[-1]}"


def facing_choice_text(key: str) -> str:
    """The words for a wanted facing in the drop-down."""
    if key == "front":
        return "Front"
    if key == "back":
        return "Back"
    text = facing_label(FACINGS[key])  # the words the compare view uses for an input's facing
    return text[:1].upper() + text[1:]


def filter_words(filters: ViewFilters) -> list[str]:
    """The active "Show only" choices in words (the minimum score is not one of them)."""
    words = []
    if filters.facings:
        words.append("only " + ", ".join(GROUP_NAMES[g].lower() for g in FACING_GROUPS if g in filters.facings))
    if filters.legs_in_frame:
        words.append("legs in frame")
    if filters.arms_in_frame:
        words.append("arms in frame")
    if filters.min_limbs:
        words.append(f"at least {filters.min_limbs} {'limb' if filters.min_limbs == 1 else 'limbs'}")
    return words


def _sp(name: str) -> float:
    """A spacing token in guide pixels at 100%, as ``theme.set_margins`` takes it."""
    return theme.SPACE[name] / theme.SCALE


class SearchOptions(QWidget):
    changed = Signal()  # the wanted facing, the compared parts or "everyone" changed
    filters_changed = Signal()  # "Show only" changed
    grouping_changed = Signal()  # "Group similar poses" or "Similar" changed
    layout_changed = Signal()  # folded or unfolded, or another height is needed
    expanded_changed = Signal(bool)  # unfolded or folded (the facing counts are only made while unfolded)

    def __init__(self, settings: Settings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._person: Person | None = None
        self._chosen = set(settings.ignore_parts)  # what the user wants left out
        self._expanded = False

        col = QVBoxLayout(self)
        theme.set_margins(col, 0, 0, 0, 0, _sp("space-2"))

        self.head = QWidget()
        head = QHBoxLayout(self.head)
        theme.set_margins(head, 0, 0, 0, 0, _sp("space-3"))
        self.toggle_button = Button("Search options", "secondary", "sm", icon="chevron-right")
        self.toggle_button.setAccessibleName("Search options")
        self.toggle_button.clicked.connect(lambda _checked=False: self.set_expanded(not self._expanded))
        self.summary = Label("", "caption", "muted")
        self.summary.setWordWrap(True)
        self.reset_button = Button("Reset options", "ghost", "sm")
        self.reset_button.setAccessibleName("Reset options")
        self.reset_button.clicked.connect(lambda _checked=False: self.reset())
        head.addWidget(self.summary, 1)
        head.addWidget(self.reset_button)
        col.addWidget(self.head)

        self.body = QScrollArea()  # scrolls when the window is too short for all of it
        self.body.setWidgetResizable(True)
        self.body.setFrameShape(QScrollArea.Shape.NoFrame)
        self.body.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.body.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.content = QWidget()
        self.content.setObjectName("searchBody")
        self.content.setStyleSheet("QWidget#searchBody { background: transparent; }")
        self.body.setWidget(self.content)
        self.body.viewport().setAutoFillBackground(False)
        self.content.setAutoFillBackground(False)
        self.body.setVisible(False)
        col.addWidget(self.body)
        self._build_body(settings)
        self._sync()

    # -- building ---------------------------------------------------------------------------
    @staticmethod
    def _group(*widgets: QWidget) -> QWidget:
        group = QWidget()
        box = QHBoxLayout(group)
        theme.set_margins(box, 0, 0, 0, 0, _sp("space-2"))
        for widget in widgets:
            box.addWidget(widget)
        return group

    @staticmethod
    def _flow() -> FlowLayout:
        flow = FlowLayout()
        theme.set_margins(flow, 0, 0, 0, 0, _sp("space-2"))
        return flow

    def _build_body(self, settings: Settings) -> None:
        col = QVBoxLayout(self.content)
        theme.set_margins(col, 0, 0, 0, 0, _sp("space-2"))

        top = self._flow()
        self.facing_combo = QComboBox()
        self.facing_combo.addItem(SAME_AS_INPUT, None)
        for key in FACINGS:
            self.facing_combo.addItem(facing_choice_text(key), key)
        self.facing_combo.setCurrentIndex(max(0, self.facing_combo.findData(settings.facing_wanted)))
        self.facing_combo.setAccessibleName("Facing wanted")
        self.facing_combo.currentIndexChanged.connect(self._on_facing)
        self._guard_wheel(self.facing_combo)
        top.addWidget(self._group(Label("Facing wanted", "ui", "text"), self.facing_combo))
        compare = [Label("Compare", "ui", "text")]
        self.part_switches: dict[str, Switch] = {}
        for part in PARTS:
            switch = Switch(f"Compare {part}", part not in self._chosen)
            switch.toggled.connect(lambda on, p=part: self._on_part(p, on))
            self.part_switches[part] = switch
            compare.append(self._group(switch, Label(PART_NAMES[part], "ui", "muted")))
        top.addWidget(self._group(*compare))
        self.everyone_switch = Switch(EVERYONE_NAME, settings.check_everyone)
        self.everyone_switch.toggled.connect(lambda _on: self._on_everyone())
        top.addWidget(self._group(self.everyone_switch, Label(EVERYONE_NAME, "ui", "text")))
        col.addLayout(top)

        self.parts_caption = Label("", "caption", "warn-text")
        self.parts_caption.setWordWrap(True)
        self.parts_caption.setVisible(False)
        col.addWidget(self.parts_caption)

        everyone_hint = Label(EVERYONE_HINT, "caption", "faint")
        everyone_hint.setWordWrap(True)
        col.addWidget(everyone_hint)

        show = self._flow()
        show.addWidget(Label("Show only", "ui", "text"))
        self.facing_chips: dict[str, Chip] = {}
        for group in FACING_GROUPS:
            chip = Chip(GROUP_NAMES[group])
            chip.setChecked(group in settings.show_facings)
            chip.setAccessibleName(f"Show only {GROUP_NAMES[group].lower()}")
            self.facing_chips[group] = chip
        self.legs_chip = Chip("Legs in frame")
        self.legs_chip.setChecked(settings.legs_in_frame)
        self.arms_chip = Chip("Arms in frame")
        self.arms_chip.setChecked(settings.arms_in_frame)
        for chip in (self.legs_chip, self.arms_chip):
            chip.setAccessibleName(chip.text())
            chip.setToolTip(IN_FRAME_TIP)
        for chip in (*self.facing_chips.values(), self.legs_chip, self.arms_chip):
            chip.toggled.connect(lambda _on: self._on_filters())
            show.addWidget(chip)
        self.limbs_spin = QSpinBox()
        self.limbs_spin.setRange(0, 10)
        self.limbs_spin.setValue(settings.min_limbs)
        self.limbs_spin.setAccessibleName("At least this many limbs")
        # (no visible buttons, as the panel's other number boxes: their width is 0 in the style sheet)
        self.limbs_spin.setButtonSymbols(QSpinBox.ButtonSymbols.UpDownArrows)
        self.limbs_stepper = Stepper(self.limbs_spin, "At least this many limbs")
        self.limbs_spin.valueChanged.connect(lambda _value: self._on_filters())
        self._guard_wheel(self.limbs_spin)
        show.addWidget(self._group(Label("At least", "ui", "text"), self.limbs_stepper, Label("limbs", "ui", "text")))
        col.addLayout(show)

        hint = Label(HINT, "caption", "faint")
        hint.setWordWrap(True)
        col.addWidget(hint)

        similar = self._flow()
        self.group_switch = Switch(GROUP_NAME, settings.group_similar)
        self.group_switch.toggled.connect(lambda _on: self._on_group_switch())
        similar.addWidget(self._group(self.group_switch, Label(GROUP_NAME, "ui", "text")))
        self.limit_slider = QSlider(Qt.Orientation.Horizontal)
        self.limit_slider.setRange(GROUP_LIMIT_MIN, GROUP_LIMIT_MAX)
        self.limit_slider.setValue(settings.group_limit)
        self.limit_slider.setAccessibleName(LIMIT_NAME)
        self._guard_wheel(self.limit_slider)
        self.limit_value = Label(str(settings.group_limit), "ui", "muted")
        self.limit_slider.valueChanged.connect(self._on_limit)
        self.limit_group = self._group(Label(LIMIT_NAME, "ui", "text"), self.limit_slider, self.limit_value)
        self.limit_group.setVisible(settings.group_similar)
        similar.addWidget(self.limit_group)
        col.addLayout(similar)

        group_hint = Label(GROUP_HINT, "caption", "faint")
        group_hint.setWordWrap(True)
        col.addWidget(group_hint)
        col.addStretch(1)
        self._size_spin()

    def _guard_wheel(self, control: QWidget) -> None:
        """The wheel changes ``control`` only while it has keyboard focus; otherwise it scrolls
        the options."""
        control.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # not WheelFocus: scrolling takes none
        control.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.Wheel and not watched.hasFocus():
            event.ignore()  # Qt passes an ignored wheel event on to the parent: the scroll area
            return True
        return super().eventFilter(watched, event)

    def _size_spin(self) -> None:
        new = theme.NEW_LOOK
        self.facing_combo.setMinimumWidth(theme.pick(160, 200))  # it may give way in a narrow window
        self.limbs_spin.setFixedWidth(theme.pick(64, 64))
        self.limbs_spin.setAlignment(Qt.AlignmentFlag.AlignCenter if new else Qt.AlignmentFlag.AlignRight)
        self.limit_slider.setMinimumWidth(theme.pick(180, 180))
        self.limit_slider.setMinimumHeight(theme.CONTROL_SM if new else 0)
        self.limit_value.setMinimumWidth(theme.pick(28, 32))

    def restyle(self) -> None:
        self._size_spin()
        self.layout_changed.emit()

    # -- values -----------------------------------------------------------------------------
    def query_options(self) -> QueryOptions:
        return QueryOptions(self.facing_combo.currentData(), frozenset(self._chosen))

    def check_everyone(self) -> bool:
        """Whether everyone in a picture is scored, not only its main person."""
        return self.everyone_switch.isChecked()

    def filters(self, min_score: float = 0.0) -> ViewFilters:
        return ViewFilters(
            min_score=min_score,
            facings=frozenset(g for g, chip in self.facing_chips.items() if chip.isChecked()),
            arms_in_frame=self.arms_chip.isChecked(),
            legs_in_frame=self.legs_chip.isChecked(),
            min_limbs=self.limbs_spin.value(),
        )

    def grouping(self) -> tuple[bool, int]:
        """"Group similar poses" and "Similar"."""
        return self.group_switch.isChecked(), self.limit_slider.value()

    def is_default(self) -> bool:
        return (self.query_options().is_default and not self.check_everyone() and not self.filters().narrows
                and not self.group_switch.isChecked())  # ("Similar" does nothing while that is off)

    def store(self, settings: Settings) -> None:
        filters = self.filters()
        settings.facing_wanted = self.facing_combo.currentData()
        settings.ignore_parts = sorted(self._chosen)
        settings.show_facings = sorted(filters.facings)
        settings.legs_in_frame = filters.legs_in_frame
        settings.arms_in_frame = filters.arms_in_frame
        settings.min_limbs = filters.min_limbs
        settings.check_everyone = self.check_everyone()
        settings.group_similar, settings.group_limit = self.grouping()

    def summary_words(self) -> str:
        """Everything that is not at its default, for the folded line."""
        words = []
        facing = self.facing_combo.currentData()
        if facing is not None:
            words.append(f"Facing wanted: {facing_label(FACINGS[facing])}")
        left_out = self._chosen
        if self._person is not None and left_out and not effective_ignored(self._person, frozenset(left_out)):
            words.append("Every part counts for this input")
        else:
            words += [f"{PART_NAMES[p]} left out" for p in PARTS if p in left_out]
        if self.check_everyone():
            words.append(EVERYONE_SUMMARY)
        if self.group_switch.isChecked():
            words.append(GROUP_SUMMARY)
        words += [w[:1].upper() + w[1:] for w in filter_words(self.filters())]
        return " · ".join(words)

    # -- the window tells the panel ---------------------------------------------------------
    def set_query_person(self, person: Person | None) -> None:
        self._person = person
        self._sync()

    def set_facing_counts(self, counts: dict[str, int] | None) -> None:
        changed = False
        for group, chip in self.facing_chips.items():
            count = counts.get(group) if counts else None
            if chip.count() != count:
                chip.setCount(count)
                changed = True
        if changed:
            self.layout_changed.emit()

    # -- folding ----------------------------------------------------------------------------
    def expanded(self) -> bool:
        return self._expanded

    def has_content(self) -> bool:
        """False while folded with everything at its default: nothing to show under the row."""
        return self._expanded or not self.is_default()

    def set_expanded(self, expanded: bool) -> None:
        if expanded == self._expanded:
            return
        self._expanded = expanded
        self.toggle_button.setIconName("chevron-down" if expanded else "chevron-right")
        self.toggle_button.setAccessibleDescription("Unfolded" if expanded else "Folded")
        self.body.setVisible(expanded)
        self.expanded_changed.emit(expanded)
        self._sync()

    def body_height(self, width: int) -> int:
        """The height the unfolded options need in ``width``."""
        layout = self.content.layout()
        layout.activate()
        return layout.totalHeightForWidth(width) if layout.hasHeightForWidth() else layout.sizeHint().height()

    # -- reacting ---------------------------------------------------------------------------
    def reset(self) -> None:
        """Everything back to default: at most one ``changed``, ``filters_changed`` and
        ``grouping_changed``."""
        query, filters = (self.query_options(), self.check_everyone()), self.filters()
        similar = self.grouping()
        widgets = [self.facing_combo, self.limbs_spin, self.legs_chip, self.arms_chip,
                   self.everyone_switch, self.group_switch, self.limit_slider,
                   *self.facing_chips.values(), *self.part_switches.values()]
        for widget in widgets:
            widget.blockSignals(True)
        self.facing_combo.setCurrentIndex(0)
        self._chosen.clear()
        self.everyone_switch.setChecked(False)
        self.group_switch.setChecked(False)
        self.limit_slider.setValue(GROUP_LIMIT_DEFAULT)
        self.limit_value.setText(str(GROUP_LIMIT_DEFAULT))
        self.limit_group.setVisible(False)
        for switch in self.part_switches.values():
            switch.setChecked(True)
        for chip in (*self.facing_chips.values(), self.legs_chip, self.arms_chip):
            chip.setChecked(False)
        self.limbs_spin.setValue(0)
        for widget in widgets:
            widget.blockSignals(False)
            widget.update()
        self.limbs_stepper.restyle()  # its buttons follow the value set while blocked
        had_focus = self.reset_button.hasFocus()
        self._sync()
        if had_focus:
            self.toggle_button.setFocus(Qt.FocusReason.TabFocusReason)
        if (self.query_options(), self.check_everyone()) != query:
            self.changed.emit()
        if self.filters() != filters:
            self.filters_changed.emit()
        if self.grouping() != similar:
            self.grouping_changed.emit()

    def _on_facing(self, _index: int) -> None:
        self._sync()
        self.changed.emit()

    def _on_everyone(self) -> None:
        self._sync()
        self.changed.emit()

    def _on_group_switch(self) -> None:
        self.limit_group.setVisible(self.group_switch.isChecked())
        self._sync()  # (the options may need another height)
        self.grouping_changed.emit()

    def _on_limit(self, value: int) -> None:
        self.limit_value.setText(str(value))
        self.grouping_changed.emit()

    def _on_part(self, part: str, on: bool) -> None:
        if on:
            self._chosen.discard(part)
        else:
            self._chosen.add(part)
        self._sync()
        self.changed.emit()

    def _on_filters(self) -> None:
        self._sync()
        self.filters_changed.emit()

    def _sync(self) -> None:
        self._sync_parts()
        summary = "" if self._expanded else self.summary_words()
        self.summary.setText(summary)
        self.summary.setVisible(bool(summary))
        reset = not self._expanded and not self.is_default()
        self.reset_button.setVisible(reset)
        self.head.setVisible(reset)
        self.layout_changed.emit()

    def _sync_parts(self) -> None:
        """Which switches may be turned off for this input, and the printed reason when not."""
        person, chosen = self._person, frozenset(self._chosen)
        nothing_out = person is not None and bool(chosen) and not effective_ignored(person, chosen)
        blocked = []
        for part, switch in self.part_switches.items():
            allowed = True
            if part not in chosen:
                if person is not None:
                    allowed = can_ignore(person, chosen, part)
                elif part != "head":
                    allowed = not ({"arms", "legs"} - {part} <= chosen)
            switch.setEnabled(allowed)
            if not allowed:
                blocked.append(part)
        other = {("arms",): "legs", ("legs",): "arms"}.get(tuple(blocked))
        if nothing_out:
            text = EVERY_PART_COUNTS
        elif other in chosen:  # only arms or only legs are locked, and the other is left out
            text = NOT_BOTH
        elif blocked:
            out = [part for part in PARTS if part in chosen]
            start = f"With {_parts_words(out).replace(' or ', ' and ')} left out, this" if out else "This"
            text = f"{start} input shows too little of the body to leave out {_parts_words(blocked)}."
        else:
            text = ""
        self.parts_caption.setText(text)
        self.parts_caption.setVisible(bool(text))
