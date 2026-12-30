"""The small dialogs of the prompt panel: the placeholder preview, Save as, and the options of Re-caption flagged."""
import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel,
                               QLineEdit, QPlainTextEdit, QSpinBox, QStyle, QStyleOptionComboBox, QStylePainter,
                               QVBoxLayout)

from . import theme
from .wheel import guard_combo

CURRENT = "Current prompt"
# what a prompt can remember, in the words of the window (config.SET_KEYS, in its order)
SET_LABELS = {"prefix": "Caption prefix", "suffix": "Caption suffix", "max_tokens": "Max new tokens",
              "temperature": "Temperature", "single_line": "One line", "max_image_side": "Image size",
              "required_words": "Required words"}
# what is done with the answers of two prompts (config.SECOND_MODES)
SECOND_LABELS = {"refine": "Refine the first answer", "join_first": "Join, first prompt first",
                 "join_second": "Join, second prompt first"}
VALUE_SHOWN = 60  # characters of a text value the Save as window shows (the tooltip has all of it)


def value_text(key, value):
    if key == "single_line":
        return "on" if value else "off"
    if key == "max_image_side":
        return f"{value} px"
    if isinstance(value, str):
        return value or "(none)"
    return f"{value:g}" if isinstance(value, float) else str(value)


class PromptCombo(QComboBox):
    """The saved prompts: each entry's data is the prompt's name, its text may say more after it. When the box is
    too narrow, the name is shortened and what follows it stays readable. Also the second prompt's box."""

    def paintEvent(self, e):
        painter = QStylePainter(self)
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        painter.drawComplexControl(QStyle.CC_ComboBox, option)
        name, text = self.currentData() or "", option.currentText
        room = self.style().subControlRect(QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, self).width() - 4
        metrics = self.fontMetrics()
        if text.startswith(name) and metrics.horizontalAdvance(text) > room:
            tail = text[len(name):]
            option.currentText = metrics.elidedText(name, Qt.ElideRight, room - metrics.horizontalAdvance(tail)) + tail
        painter.drawControl(QStyle.CE_ComboBoxLabel, option)


class SaveAsDialog(QDialog):
    """Save as: the name, and whether the prompt also remembers the settings in `values`."""

    def __init__(self, prompts, current, values, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Save prompt")
        self.setMinimumWidth(460)
        self.with_set = {p["name"] for p in prompts if p.get("settings")}
        self.current = current
        self._chosen = False  # the user clicked the box: typing a name no longer changes it
        self._ticking = False  # the window ticks the box itself
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.name = QLineEdit(current)
        self.name.selectAll()
        form.addRow("Name", self.name)
        lay.addLayout(form)
        self.remember = QCheckBox("Also remember these settings")
        lay.addWidget(self.remember)
        listed = QFormLayout()
        listed.setContentsMargins(28, 0, 0, 0)
        listed.setVerticalSpacing(2)
        self.values = {}
        for key, value in values.items():
            full = value_text(key, value)
            short = " ".join(full.split()) if len(full) <= VALUE_SHOWN else " ".join(full[:VALUE_SHOWN].split()) + "…"
            label, shown = QLabel(SET_LABELS[key]), QLabel(short)
            for lbl in (label, shown):
                lbl.setObjectName("hint")
            shown.setTextFormat(Qt.PlainText)
            shown.setWordWrap(True)
            if short != full:
                shown.setToolTip(full)
            listed.addRow(label, shown)
            self.values[key] = shown
        lay.addLayout(listed)
        note = QLabel("Picking the prompt sets them. The trigger word is never part of them.")
        note.setObjectName("hint")
        note.setWordWrap(True)
        lay.addWidget(note)
        self.warning = QLabel("This prompt has remembered settings. Saving without them removes them.")
        self.warning.setWordWrap(True)
        lay.addWidget(self.warning)
        lay.addStretch(1)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok = self.buttons.button(QDialogButtonBox.Ok)
        ok.setText("Save")
        ok.setObjectName("primary")
        ok.setDefault(True)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        self.name.textChanged.connect(self._update)
        self.remember.toggled.connect(self._toggled)
        self._update()

    def _toggled(self, *_):
        if not self._ticking:
            self._chosen = True
            self._update()

    def _update(self, *_):
        name = self.name.text().strip()
        if not self._chosen:
            want = name in self.with_set or self.current in self.with_set
            self._ticking = True
            self.remember.setChecked(want)
            self._ticking = False
        self.warning.setVisible(name in self.with_set and not self.remember.isChecked())
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(bool(name))

    def choice(self):
        """(name, remember the settings)."""
        return self.name.text().strip(), self.remember.isChecked()


class PreviewDialog(QDialog):
    """What one image would be sent and get added: the prompt, the user message, the caption prefix and
    suffix with the placeholders filled in. Read only. `texts` is (system, user, prefix, suffix). `second` is
    (system, user, how the answers are used) of the second prompt, when the image is asked about twice."""

    def __init__(self, image_path, texts, parent=None, second=None):
        super().__init__(parent)
        self.setWindowTitle("Preview placeholders")
        self.setMinimumSize(520, 460 if second is None else 560)
        if second is not None:  # two more boxes: taller, as far as the screen allows
            self.resize(600, max(560, min(760, self.screen().availableGeometry().height() - 80)))
        lay = QVBoxLayout(self)
        intro = QLabel(f"The text for {os.path.basename(image_path)}, with the placeholders filled in.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.boxes, self.second_boxes = [], []
        parts = [(title, stretch, text, self.boxes) for (title, stretch), text in zip(
            (("SYSTEM PROMPT", 3), ("USER MESSAGE", 1), ("CAPTION PREFIX", 0), ("CAPTION SUFFIX", 0)), texts)]
        if second is not None:
            system, user, how = second
            parts[2:2] = [("SECOND SYSTEM PROMPT", 3, system, self.second_boxes),
                          ("SECOND USER MESSAGE", 1, user, self.second_boxes)]
            note = QLabel(f"This image is asked about twice. {how}")
            note.setTextFormat(Qt.PlainText)
            note.setWordWrap(True)
            lay.addWidget(note)
        for title, stretch, text, boxes in parts:
            lbl = QLabel(title)
            lbl.setObjectName("section")
            lay.addWidget(lbl)
            box = QPlainTextEdit(text)
            box.setReadOnly(True)
            if stretch:
                lay.addWidget(box, stretch)
            else:
                box.setFixedHeight(box.fontMetrics().lineSpacing() * 2 + 18)
                lay.addWidget(box)
            boxes.append(box)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)


class RecaptionDialog(QDialog):
    """Options of Re-caption flagged: which prompt (the one in the dock, or a saved one) and the token limit.
    Nothing here is saved to the settings: the answers are for this one run.

    `count` images are flagged for something other than these two; `too_long` are flagged only for being too
    long, and `vision` only because the model thinks a detail doesn't match the image (some are too long as well).
    Those may be good captions: each group is re-captioned only when its box is ticked (see include_too_long and
    include_vision). `second`: the name of the second prompt set in the window, which this run does not use."""

    def __init__(self, count, prompts, max_tokens, parent=None, too_long=0, second="", vision=0):
        super().__init__(parent)
        self.setWindowTitle("Re-caption flagged")
        self.setMinimumWidth(420)
        self.prompts = prompts
        lay = QVBoxLayout(self)
        self.count, self.too_long, self.vision = count, too_long, vision
        self.head = QLabel()
        self.head.setStyleSheet("font-weight: 600;")
        lay.addWidget(self.head)
        self.long_box = None
        if too_long > 0:
            self.long_box = QCheckBox(f"Also re-caption {too_long:,} that {'is' if too_long == 1 else 'are'} "
                                      "only too long")
            lay.addWidget(self.long_box)
        self.vision_box = None
        if vision > 0:
            self.vision_box = QCheckBox(f"Also re-caption {vision:,} flagged only by Check against image")
            lay.addWidget(self.vision_box)
            maybe = QLabel("The model thinks a detail there doesn't match the image, and it can be wrong. Look at them "
                           "first (Needs review, \"Doesn't match\"): re-captioning replaces the whole caption.")
            maybe.setObjectName("hint")
            maybe.setWordWrap(True)
            lay.addWidget(maybe)
        note = QLabel("Their captions are replaced by new ones. Ctrl+Z in the main window takes the run back.")
        note.setWordWrap(True)
        lay.addWidget(note)
        form = QFormLayout()
        self.prompt = QComboBox()
        guard_combo(self.prompt)
        self.prompt.addItem(CURRENT, None)
        for i, p in enumerate(prompts):
            self.prompt.addItem(p["name"], i)
        self.tokens = QSpinBox()
        self.tokens.setRange(16, 8192)  # as Max new tokens in Settings
        self.tokens.setValue(max(16, min(8192, int(max_tokens))))
        form.addRow("Prompt", self.prompt)
        form.addRow("Max new tokens", self.tokens)
        theme.pad_spins(self.tokens)
        lay.addLayout(form)
        self.set_note = QLabel("Only the max new tokens of this prompt's settings are used here. The prefix, suffix "
                               "and the rest keep the main settings.")
        self.set_note.setObjectName("hint")
        self.set_note.setWordWrap(True)
        self.set_note.hide()
        lay.addWidget(self.set_note)
        self.second_note = QLabel(f"The second prompt ({second}) is not used here: this run asks once about each image.")
        self.second_note.setObjectName("hint")
        self.second_note.setTextFormat(Qt.PlainText)
        self.second_note.setWordWrap(True)
        self.second_note.setVisible(bool(second))
        lay.addWidget(self.second_note)
        self._main_tokens = self._filled = self.tokens.value()
        self.prompt.currentIndexChanged.connect(self._prompt_picked)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok = self.buttons.button(QDialogButtonBox.Ok)
        ok.setText("Re-caption")
        ok.setObjectName("primary")
        ok.setDefault(True)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        for box in (self.long_box, self.vision_box):
            if box is not None:
                box.toggled.connect(self._update_head)
        self._update_head()

    def _prompt_picked(self, *_):
        """A prompt with remembered settings fills in its max new tokens, nothing else; another one gives the main
        value back, unless a number was typed in the meantime."""
        i = self.prompt.currentData()
        settings = (self.prompts[i].get("settings") or {}) if i is not None else {}
        self.set_note.setVisible(bool(settings))
        if "max_tokens" in settings:
            self.tokens.setValue(settings["max_tokens"])
        elif self.tokens.value() == self._filled:
            self.tokens.setValue(self._main_tokens)
        else:
            return
        self._filled = self.tokens.value()

    def _update_head(self, *_):
        n = (self.count + (self.too_long if self.include_too_long else 0)
             + (self.vision if self.include_vision else 0))
        self.head.setText(f"Re-caption {n:,} flagged image{'' if n == 1 else 's'}")
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(n > 0)

    @property
    def include_too_long(self):
        """True when the images that are only too long are to be re-captioned as well."""
        return self.long_box is not None and self.long_box.isChecked()

    @property
    def include_vision(self):
        """True when the images flagged only by the image check are to be re-captioned as well."""
        return self.vision_box is not None and self.vision_box.isChecked()

    def choice(self):
        """(saved prompt as {name, system, user}, or None for the current prompt, max new tokens)."""
        i = self.prompt.currentData()
        return (self.prompts[i] if i is not None else None), self.tokens.value()
