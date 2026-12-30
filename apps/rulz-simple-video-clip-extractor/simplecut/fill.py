"""Fill with clips: back-to-back clips of one length over the scenes, the marked range or the whole video.

tile()         where the clips start, in source frame numbers (no Qt, no times)
Planner        the clips to add for each choice in the dialog
FillDialog     which ranges to fill, what to skip, the gap and the limit, with the number of clips it will add
"""
from __future__ import annotations

from typing import Callable

from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QLabel, QPushButton, QRadioButton, QSpinBox,
    QVBoxLayout,
)

from .skip import BLACK, SILENCE, Stretches, left_out_text, minus, union

MOST = 100000   # the largest gap (frames) and per-range limit the dialog takes
INDENT = 24     # pixels of a note under the choice it is about
SKIPS = {   # kind: (box, tooltip, button that reads what it needs)
    BLACK: ("Skip black and faded parts",
            "Black: the picture is black all over, or nearly, for at least 2 frames (or one at the start or end of\n"
            "the video, or beside a fade). A night scene or a dark picture with a few lights in it does not count.\n"
            "Faded: the frames next to black in which the picture gets steadily brighter from it or darker down\n"
            "to it, up to 3 seconds on each side. Not fades to white or dissolves between two pictures.",
            "Read the video"),
    SILENCE: ("Skip silent parts",
              "Silent: nothing louder than about -50 dB for at least 1 second, also where the sound track starts\n"
              "later or ends earlier than the video. Shorter pauses are kept.",
              "Read the sound"),
}

Pieces = list[tuple[int, int]]


def tile(ranges: list[tuple[int, int] | Pieces], length: int, gap: int = 0, limit: int = 0) -> list[int]:
    """Start frames of clips of `length` frames, `gap` frames apart, from the start of each [first, end)
    range; at most `limit` clips per range (0: no limit). A clip never reaches past its range, so a range
    shorter than the clip gets none. The gap is kept between the clips of one range, not across a cut.
    A range can also be a list of [first, end) pieces, in order: what is left of it. No clip reaches past its piece,
    while the gap and the limit go on from one piece to the next."""
    if length < 1 or gap < 0 or limit < 0:
        raise ValueError("length must be at least 1, gap and limit at least 0")
    starts: list[int] = []
    free = None   # the first frame after the clips so far: ranges that overlap must not give clips that do
    for pieces in sorted([r] if isinstance(r, tuple) else r for r in ranges if r):
        at = pieces[0][0] if free is None else free
        n = 0
        for first, end in pieces:
            at = max(at, first)
            while at + length <= end and (not limit or n < limit):
                starts.append(at)
                free = at + length
                at = free + gap
                n += 1
    return starts


class Planner:
    """The clips that Fill adds, for the video, the clip length and the list as they were when this was made.
    `ranges` are [first, end) places by source, `taken` the places of the clips in the list, `gone` what can be
    skipped, by kind (only those that are known)."""

    def __init__(self, ranges: dict[str, Pieces], length: int, taken: set[int], gone: dict[str, Stretches]):
        self._ranges, self._length, self._taken, self._gone = ranges, length, taken, gone
        self._left: dict[tuple, list[Pieces]] = {}   # (the dialog counts again on every click)

    def __call__(self, source: str, gap: int, limit: int, skip: frozenset = frozenset()) -> tuple[list[int], int, int]:
        """(places of the clips to add, how many are in the list already, how many ranges are too short)"""
        ranges = self._pieces(source, skip)
        starts = tile(ranges, self._length, gap, limit)
        new = [i for i in starts if i not in self._taken]
        return new, len(starts) - len(new), sum(1 for p in ranges if all(b - a < self._length for a, b in p))

    def _pieces(self, source: str, skip: frozenset) -> list[Pieces]:
        key = source, skip
        if key not in self._left:
            gone = union([p for kind in skip if kind in self._gone for p in self._gone[kind].places])
            self._left[key] = minus(self._ranges[source], gone)
        return self._left[key]

    def left_out(self, source: str, skip: frozenset) -> str:
        """The words for what is skipped there, "" for nothing."""
        return left_out_text({kind: self._gone[kind].within(self._ranges[source])
                              for kind in SKIPS if kind in skip and kind in self._gone})


def _note(text: str = "", indent: int = 0) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("note")
    lab.setWordWrap(True)
    lab.setContentsMargins(indent, 0, 0, 0)
    return lab


class FillDialog(QDialog):
    """Scenes -> Fill with clips. `sources` are (key, label, enabled, why not) and
    `count(key, gap, limit)` gives (clips that would be added, ranges too short for one), and may give a third
    number: the clips that are in the list already. With something to skip it
    is `count(key, gap, limit, kinds)`, and `left_out(key, kinds)` gives the words for how much that is.
    `read(kind)` starts the read that a kind needs; set_skip() says what can be skipped, before and while the dialog
    is open."""

    def __init__(self, sources: list[tuple[str, str, bool, str]],
                 count: Callable[..., tuple[int, int]], clip_text: str, parent=None,
                 left_out: Callable[[str, frozenset], str] | None = None, read: Callable[[str], None] | None = None):
        super().__init__(parent)
        self.setWindowTitle("Fill with clips")
        self._count, self._left_out, self._read = count, left_out, read
        self._wanted: set[str] = set()   # kinds whose button was pressed: ticked when they are ready

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"Each clip: {clip_text}"))
        self.radios: dict[str, QRadioButton] = {}
        self._why_not: dict[str, QLabel] = {}
        for key, *_ in sources:
            self.radios[key], self._why_not[key] = QRadioButton(), _note(indent=INDENT)
            lay.addWidget(self.radios[key])
            lay.addWidget(self._why_not[key])
        self.set_sources(sources)

        lay.addSpacing(6)
        self.boxes: dict[str, QCheckBox] = {}
        self.read_btns: dict[str, QPushButton] = {}
        self.skip_notes: dict[str, QLabel] = {}
        for kind, (label, tip, button) in SKIPS.items():
            box, btn, note = self.boxes[kind], self.read_btns[kind], self.skip_notes[kind] = (
                QCheckBox(label), QPushButton(button), _note(indent=INDENT))
            box.setToolTip(tip)
            btn.setAutoDefault(False)   # (Enter adds the clips)
            btn.clicked.connect(lambda _=False, k=kind: self._read_clicked(k))
            row = QHBoxLayout()
            row.addWidget(box)
            row.addStretch(1)
            row.addWidget(btn)
            lay.addLayout(row)
            lay.addWidget(note)
            self._show_skip(kind, False, "", False)
        lay.addSpacing(6)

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

        self.summary = _note()
        lay.addWidget(self.summary)
        lay.addStretch(1)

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
        self.gap.valueChanged.connect(self.recount)
        self.limit.valueChanged.connect(self.recount)
        for box in self.boxes.values():
            box.toggled.connect(self.recount)
        self.recount()
        self.resize(420, self.sizeHint().height())
        self._fit()

    def choice(self) -> tuple[str, int, int]:
        """(source key, gap, limit); the key is "" when no source can be chosen."""
        key = next((k for k, rb in self.radios.items() if rb.isChecked()), "")
        return key, self.gap.value(), self.limit.value()

    def skip(self) -> frozenset:
        """The kinds of stretches to leave out."""
        return frozenset(kind for kind, box in self.boxes.items() if box.isChecked())

    def set_sources(self, sources: list[tuple[str, str, bool, str]]):
        for key, label, enabled, why_not in sources:
            self.radios[key].setText(label)
            self.radios[key].setEnabled(enabled)
            self._why_not[key].setText(why_not)
            self._why_not[key].setVisible(not enabled and bool(why_not))

    def set_skip(self, kind: str, ready: bool, note: str = "", can_read: bool = False):
        """What `kind` needs is there; or the reason why not (yet), with the button that reads it when that would
        help."""
        self._show_skip(kind, ready, note, can_read)
        if ready and kind in self._wanted:
            self.boxes[kind].setChecked(True)
        if ready or can_read:   # (a read that failed or was stopped: asked for again by the button)
            self._wanted.discard(kind)
        self._fit()

    def _show_skip(self, kind: str, ready: bool, note: str, can_read: bool):
        self.boxes[kind].setEnabled(ready)
        if not ready:
            self.boxes[kind].setChecked(False)
        self.skip_notes[kind].setText(note)
        self.skip_notes[kind].setVisible(bool(note))
        self.read_btns[kind].setVisible(can_read)

    def _read_clicked(self, kind: str):
        self._wanted.add(kind)
        if self._read is not None:
            self._read(kind)

    def _fit(self):
        """Grow when the texts need more lines than there is room for."""
        need = self.layout().totalHeightForWidth(self.width())
        if need > self.height():
            self.resize(self.width(), need)

    def _source_toggled(self, on: bool):
        if on:   # (the radio being left says so too: count once)
            self.recount()

    def recount(self):
        """Say how many clips the choices give."""
        key, gap, limit = self.choice()
        skip = self.skip()
        clips, short, *already = self._count(key, gap, limit, *([skip] if skip else [])) if key else (0, 0)
        many = f"{clips} clip" if clips == 1 else f"{clips} clips"
        text = f"Adds {many}"
        if short:
            what = "scene" if key == "scenes" else "range"
            text += f" ({short} {what} is too short)" if short == 1 else f" ({short} {what}s are too short)"
        if already and already[0]:
            there = "clip is" if already[0] == 1 else "clips are"
            text += f" ({already[0]} {there} already in the list)"
        if key and skip and self._left_out is not None:
            text += self._left_out(key, skip)
        self.summary.setText(text)
        self.ok_btn.setText(f"Add {many}")
        self.ok_btn.setEnabled(clips > 0)
        self._fit()
