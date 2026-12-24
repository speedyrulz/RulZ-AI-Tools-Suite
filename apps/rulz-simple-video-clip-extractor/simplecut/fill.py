"""Fill with clips: back-to-back clips of one length over the scenes, the marked range or the whole video.

tile()         where the clips start, in source frame numbers (no Qt, no times)
FillDialog     which ranges to fill, the gap and the limit, with the number of clips it will add
"""
from __future__ import annotations

from typing import Callable

from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFormLayout, QLabel, QRadioButton, QSpinBox, QVBoxLayout,
)

MOST = 100000   # the largest gap (frames) and per-range limit the dialog takes


def tile(ranges: list[tuple[int, int]], length: int, gap: int = 0, limit: int = 0) -> list[int]:
    """Start frames of clips of `length` frames, `gap` frames apart, from the start of each [first, end)
    range; at most `limit` clips per range (0: no limit). A clip never reaches past its range, so a range
    shorter than the clip gets none. The gap is kept between the clips of one range, not across a cut."""
    if length < 1 or gap < 0 or limit < 0:
        raise ValueError("length must be at least 1, gap and limit at least 0")
    starts: list[int] = []
    free = None   # the first frame after the clips so far: ranges that overlap must not give clips that do
    for first, end in sorted(ranges):
        at = first if free is None else max(first, free)
        n = 0
        while at + length <= end and (not limit or n < limit):
            starts.append(at)
            free = at + length
            at = free + gap
            n += 1
    return starts


def _note(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("note")
    lab.setWordWrap(True)
    return lab


class FillDialog(QDialog):
    """Scenes -> Fill with clips. `sources` are (key, label, enabled, why not) and
    `count(key, gap, limit)` gives (clips that would be added, ranges too short for one)."""

    def __init__(self, sources: list[tuple[str, str, bool, str]],
                 count: Callable[[str, int, int], tuple[int, int]], clip_text: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Fill with clips")
        self._count = count

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"Each clip: {clip_text}"))
        self.radios: dict[str, QRadioButton] = {}
        for key, label, enabled, why_not in sources:
            rb = self.radios[key] = QRadioButton(label)
            rb.setEnabled(enabled)
            lay.addWidget(rb)
            if not enabled and why_not:
                lay.addWidget(_note("      " + why_not))

        form = QFormLayout()
        self.gap = QSpinBox()
        self.gap.setRange(0, MOST)
        self.gap.setSuffix(" source frames")   # (not the output frames of a frame model)
        self.limit = QSpinBox()
        self.limit.setRange(0, MOST)
        self.limit.setSpecialValueText("no limit")
        form.addRow("Gap between clips", self.gap)
        form.addRow("At most per scene/range", self.limit)
        lay.addLayout(form)

        self.summary = _note("")
        lay.addWidget(self.summary)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok_btn = buttons.button(QDialogButtonBox.Ok)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

        first = next((key for key, _label, enabled, _why in sources if enabled), None)
        if first is not None:
            self.radios[first].setChecked(True)
        for rb in self.radios.values():
            rb.toggled.connect(self._source_toggled)
        self.gap.valueChanged.connect(self._recount)
        self.limit.valueChanged.connect(self._recount)
        self._recount()
        self.resize(420, self.sizeHint().height())

    def choice(self) -> tuple[str, int, int]:
        """(source key, gap, limit); the key is "" when no source can be chosen."""
        key = next((k for k, rb in self.radios.items() if rb.isChecked()), "")
        return key, self.gap.value(), self.limit.value()

    def _source_toggled(self, on: bool):
        if on:   # (the radio being left says so too: count once)
            self._recount()

    def _recount(self):
        key, gap, limit = self.choice()
        clips, short = self._count(key, gap, limit) if key else (0, 0)
        many = f"{clips} clip" if clips == 1 else f"{clips} clips"
        text = f"Adds {many}"
        if short:
            what = "scene" if key == "scenes" else "range"
            text += f" ({short} {what} is too short)" if short == 1 else f" ({short} {what}s are too short)"
        self.summary.setText(text)
        self.ok_btn.setText(f"Add {many}")
        self.ok_btn.setEnabled(clips > 0)
