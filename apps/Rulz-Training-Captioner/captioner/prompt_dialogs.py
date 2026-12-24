"""Two small dialogs of the prompt dock: the placeholder preview, and the options of Re-caption flagged."""
import os

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel,
                               QPlainTextEdit, QSpinBox, QVBoxLayout)

CURRENT = "Current prompt"


class PreviewDialog(QDialog):
    """What one image would be sent and get added: the prompt, the user message, the caption prefix and
    suffix with the placeholders filled in. Read only. `texts` is (system, user, prefix, suffix)."""

    def __init__(self, image_path, texts, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Preview placeholders")
        self.setMinimumSize(520, 460)
        lay = QVBoxLayout(self)
        intro = QLabel(f"The text for {os.path.basename(image_path)}, with the placeholders filled in.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.boxes = []
        for (title, stretch), text in zip((("SYSTEM PROMPT", 3), ("USER MESSAGE", 1), ("CAPTION PREFIX", 0),
                                           ("CAPTION SUFFIX", 0)), texts):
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
            self.boxes.append(box)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)


class RecaptionDialog(QDialog):
    """Options of Re-caption flagged: which prompt (the one in the dock, or a saved one) and the token limit.
    Nothing here is saved to the settings: the answers are for this one run.

    `count` images are flagged for something other than their length; `too_long` are flagged only for being too
    long, and are re-captioned only when their box is ticked (see include_too_long)."""

    def __init__(self, count, prompts, max_tokens, parent=None, too_long=0):
        super().__init__(parent)
        self.setWindowTitle("Re-caption flagged")
        self.setMinimumWidth(420)
        self.prompts = prompts
        lay = QVBoxLayout(self)
        self.count, self.too_long = count, too_long
        self.head = QLabel()
        self.head.setStyleSheet("font-weight: 600;")
        lay.addWidget(self.head)
        self.long_box = None
        if too_long > 0:
            self.long_box = QCheckBox(f"Also re-caption {too_long:,} that {'is' if too_long == 1 else 'are'} "
                                      "only too long")
            self.long_box.setChecked(count == 0)  # nothing else to do: that is what was asked for
            lay.addWidget(self.long_box)
        note = QLabel("Their captions are replaced by new ones. Ctrl+Z in the main window takes the run back.")
        note.setWordWrap(True)
        lay.addWidget(note)
        form = QFormLayout()
        self.prompt = QComboBox()
        self.prompt.addItem(CURRENT, None)
        for i, p in enumerate(prompts):
            self.prompt.addItem(p["name"], i)
        self.tokens = QSpinBox()
        self.tokens.setRange(16, 8192)  # as Max new tokens in Settings
        self.tokens.setValue(max(16, min(8192, int(max_tokens))))
        form.addRow("Prompt", self.prompt)
        form.addRow("Max new tokens", self.tokens)
        lay.addLayout(form)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok = self.buttons.button(QDialogButtonBox.Ok)
        ok.setText("Re-caption")
        ok.setObjectName("primary")
        ok.setDefault(True)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        if self.long_box is not None:
            self.long_box.toggled.connect(self._update_head)
        self._update_head()

    def _update_head(self, *_):
        n = self.count + (self.too_long if self.include_too_long else 0)
        self.head.setText(f"Re-caption {n:,} flagged image{'' if n == 1 else 's'}")
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(n > 0)

    @property
    def include_too_long(self):
        """True when the images that are only too long are to be re-captioned as well."""
        return self.long_box is not None and self.long_box.isChecked()

    def choice(self):
        """(saved prompt as {name, system, user}, or None for the current prompt, max new tokens)."""
        i = self.prompt.currentData()
        return (self.prompts[i] if i is not None else None), self.tokens.value()
