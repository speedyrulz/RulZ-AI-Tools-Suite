"""Compare prompts (1.13.0): 2-3 prompts (or one prompt 2-3 times) on 1-4 selected images, side by side.
Nothing is written until Save; Save hands the kept captions to the main window's _apply_changes."""
import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QImageReader, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QMessageBox, QPlainTextEdit, QPushButton, QRadioButton, QScrollArea, QSpinBox,
                               QVBoxLayout, QWidget)

from . import theme
from .compare import CompareRunner
from .wheel import guard_combo

CURRENT = "Current prompt"
TRIES_TEMPERATURE = 0.8  # tries of one prompt must differ: used for the run when Temperature is 0
THUMB = 128
MODE_PROMPTS, MODE_TRIES = "prompts", "tries"
KEEP_CURRENT = 100  # a button id (-1 would mean "pick one" to QButtonGroup)


def _thumb(path):
    r = QImageReader(path)
    r.setAutoTransform(True)
    sz = r.size()
    if sz.isValid():
        sz.scale(THUMB, THUMB, Qt.KeepAspectRatio)
        r.setScaledSize(sz)
    img = r.read()
    return QPixmap.fromImage(img) if not img.isNull() else QPixmap()


class _PromptBox(QFrame):
    """One prompt column: a saved-prompt combo and its editable system and user text (not saved back)."""

    def __init__(self, title, prompts, current_prompt, parent=None):
        super().__init__(parent)
        self.prompts, self.current_prompt = prompts, current_prompt
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        head = QLabel(title)
        head.setObjectName("section")
        lay.addWidget(head)
        self.combo = QComboBox()
        guard_combo(self.combo)  # another entry replaces the text typed below
        self.combo.addItem(CURRENT, None)
        for i, p in enumerate(prompts):
            self.combo.addItem(p["name"], i)
        lay.addWidget(self.combo)
        self.system = QPlainTextEdit()
        self.system.setPlaceholderText("System prompt")
        self.system.setFixedHeight(64)
        self.user = QPlainTextEdit()
        self.user.setPlaceholderText("User prompt")
        self.user.setFixedHeight(64)
        for box in (self.system, self.user):
            box.setTabChangesFocus(True)
        lay.addWidget(self.system)
        lay.addWidget(self.user)
        self.combo.currentIndexChanged.connect(self._load)
        self._load()

    def _load(self):
        i = self.combo.currentData()
        system, user = self.current_prompt if i is None else (self.prompts[i]["system"], self.prompts[i]["user"])
        self.system.setPlainText(system)
        self.user.setPlainText(user)

    def prompt(self):
        return self.system.toPlainText(), self.user.toPlainText().strip()


class CompareDialog(QDialog):
    def __init__(self, paths, rows, current_captions, prompts, current_prompt, get_endpoints, apply, s, parent=None,
                 second=""):
        """`second`: the name of the second prompt set in the window. Compare does not use it, and says so."""
        super().__init__(parent)
        self.setWindowTitle("Compare prompts")
        self.setModal(True)
        self.resize(1000, 700)
        self.paths, self.rows = list(paths), list(rows)
        self.current_captions = list(current_captions)
        self.get_endpoints, self.apply, self.s = get_endpoints, apply, s
        self.runner = CompareRunner(self)
        self.runner.started.connect(self._on_started)
        self.runner.cut.connect(self._on_cut)
        self.runner.result.connect(self._on_result)
        self.runner.failed.connect(self._on_failed)
        self.runner.finished.connect(self._on_finished)
        self.running = False
        self.run_id = 0  # the run whose signals count; those of an earlier run are ignored
        self.n_variants = 0
        self.texts = {}      # (image, variant) -> caption
        self.cut = set()     # (image, variant) whose caption was cut off at Max new tokens
        self.cut_saved = None  # called with (path, caption) for each one Save handed over
        self.cells = {}      # (image, variant) -> (status label, text label, radio)
        self.groups = []     # per image: QButtonGroup, ids KEEP_CURRENT or the variant index
        self._thumbs = {}    # path -> thumbnail: every change of mode, count or prompt builds the grid again

        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("Compare"))
        self.mode = QComboBox()
        self.mode.addItem("Different prompts", MODE_PROMPTS)
        self.mode.addItem("Same prompt, several tries", MODE_TRIES)
        top.addWidget(self.mode)
        top.addWidget(QLabel("How many"))
        self.count = QSpinBox()
        self.count.setRange(2, 3)
        self.count.setValue(2)
        theme.pad_spins(self.count)
        top.addWidget(self.count)
        top.addStretch(1)
        lay.addLayout(top)

        self.boxes = []
        boxes_row = QHBoxLayout()
        for n in range(3):
            b = _PromptBox(f"Prompt {n + 1}", prompts, current_prompt)
            self.boxes.append(b)
            boxes_row.addWidget(b)
        # columns 2 and 3 start on the next saved prompts, so a first Run compares different prompts
        cur = (current_prompt[0], current_prompt[1].strip())
        others = [i for i, p in enumerate(prompts) if (p["system"], p["user"].strip()) != cur]
        for k, b in enumerate(self.boxes[1:]):
            if k < len(others):
                b.combo.setCurrentIndex(others[k] + 1)
        lay.addLayout(boxes_row)
        self.hint = QLabel("")
        self.hint.setObjectName("hint")
        self.hint.setWordWrap(True)
        lay.addWidget(self.hint)
        self.second_note = QLabel(f"Compare uses each prompt by itself. The second prompt ({second}) is not used here.")
        self.second_note.setObjectName("hint")
        self.second_note.setTextFormat(Qt.PlainText)
        self.second_note.setWordWrap(True)
        self.second_note.setVisible(bool(second))
        lay.addWidget(self.second_note)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setAlignment(Qt.AlignTop)
        self.scroll.setWidget(self.grid_host)
        lay.addWidget(self.scroll, 1)

        self.message = QLabel("")
        self.message.setTextFormat(Qt.PlainText)
        self.message.setWordWrap(True)
        lay.addWidget(self.message)
        btns = QHBoxLayout()
        btns.addStretch(1)
        self.run_btn = QPushButton("Run")
        self.stop_btn = QPushButton("Stop")
        self.save_btn = QPushButton("Save kept captions")
        self.close_btn = QPushButton("Close")
        for b in (self.run_btn, self.stop_btn, self.save_btn, self.close_btn):
            btns.addWidget(b)
        lay.addLayout(btns)
        self.run_btn.clicked.connect(self.run)
        self.stop_btn.clicked.connect(self.stop)
        self.save_btn.clicked.connect(self.save)
        self.close_btn.clicked.connect(self.reject)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.count.valueChanged.connect(self._mode_changed)
        for b in self.boxes:
            b.combo.currentIndexChanged.connect(self._mode_changed)
        self._mode_changed()
        self._set_buttons()

    # ------------------------------------------------------------------ setup

    def mode_value(self):
        return self.mode.currentData()

    def variant_count(self):
        return self.count.value()

    def _mode_changed(self):
        tries = self.mode_value() == MODE_TRIES
        n = self.variant_count()
        for k, b in enumerate(self.boxes):
            b.setVisible(k < (1 if tries else n))
        self.boxes[0].findChild(QLabel).setText("Prompt" if tries else "Prompt 1")
        if not self.running and not self.texts and hasattr(self, "grid"):
            self.n_variants = n
            self._build_grid("Not run yet")
        if tries:
            self.hint.setText(f"The same prompt is tried {n} times. Tries differ only if the temperature is above 0"
                              + (f"; it is 0 in the settings, so {TRIES_TEMPERATURE} is used for this run only."
                                 if float(self.s["temperature"]) == 0 else "."))
        else:
            text = "Edits to a prompt here are used for this run only; they are not saved."
            if any(b.combo.currentData() is None for b in self.boxes[1:n]):
                text = "Pick or edit a second prompt to compare. " + text
            self.hint.setText(text)

    def variants(self):
        n = self.variant_count()
        if self.mode_value() == MODE_TRIES:
            return [self.boxes[0].prompt()] * n
        return [self.boxes[k].prompt() for k in range(n)]

    def _set_buttons(self):
        has_result = bool(self.texts)  # one primary button: Run until there is a caption to keep, then Save
        self._primary(self.run_btn, not has_result)
        self._primary(self.save_btn, has_result)
        self.run_btn.setEnabled(not self.running)
        self.stop_btn.setEnabled(self.running)
        self.mode.setEnabled(not self.running)
        self.count.setEnabled(not self.running)
        self.save_btn.setEnabled(not self.running and bool(self.changes()))

    @staticmethod
    def _primary(btn, on):
        if (btn.objectName() == "primary") != on:
            btn.setObjectName("primary" if on else "")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    # ------------------------------------------------------------------ run

    def _endpoints(self):
        try:
            eps = self.get_endpoints()
        except RuntimeError as e:
            return None, str(e)
        if not eps:
            return None, ("The model is not loaded. Start it with "
                          f"{theme.where('Server ▸ Start servers', 'Start servers in the Activity panel')}, then Run.")
        return eps, ""

    def run(self):
        if self.running:
            return
        eps, why = self._endpoints()
        if not eps:
            self.message.setText(why)
            return
        self.message.setText("")
        s = dict(self.s)
        if self.mode_value() == MODE_TRIES and float(s["temperature"]) == 0:
            s["temperature"] = TRIES_TEMPERATURE  # this run only: self.s is left as it is
        variants = self.variants()
        self.n_variants = len(variants)
        self.texts, self.cut = {}, set()
        self._build_grid("Waiting")
        self.running = True
        self._set_buttons()
        self.run_id = self.runner.start(self.paths, variants, eps, s)

    def stop(self):
        if self.running:
            self.runner.cancel()  # emits finished
            self._on_finished(self.run_id)

    def _on_started(self, run, i, v):
        if run == self.run_id and self.running and (i, v) in self.cells:
            self.cells[(i, v)][0].setText("Running")

    def _on_cut(self, run, i, v):
        if run == self.run_id and self.running:
            self.cut.add((i, v))

    def _on_result(self, run, i, v, text):
        if run != self.run_id or not self.running or (i, v) not in self.cells:
            return
        status, label, radio = self.cells[(i, v)]
        self.texts[(i, v)] = text
        cut = (i, v) in self.cut
        status.setText("Cut off at Max new tokens" if cut else "")
        status.setVisible(cut)
        label.setText(text)
        label.show()
        radio.setEnabled(True)
        self._set_buttons()

    def _on_failed(self, run, i, v, message):
        if run != self.run_id or not self.running or (i, v) not in self.cells:
            return
        self.cells[(i, v)][0].setText(message)

    def _on_finished(self, run):
        if run != self.run_id or not self.running:
            return
        self.running = False
        for (i, v), (status, _label, _radio) in self.cells.items():
            if (i, v) not in self.texts and status.text() in ("Waiting", "Running"):
                status.setText("Stopped")
        self._set_buttons()

    # ------------------------------------------------------------------ grid

    def _clear_grid(self):
        while self.grid.count():
            item = self.grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        for g in self.groups:
            g.deleteLater()
        self.cells, self.groups = {}, []

    def _build_grid(self, status_text):
        self._clear_grid()
        n = self.n_variants
        self.grid.addWidget(QLabel("Image"), 0, 0)
        self.grid.addWidget(QLabel("Current caption"), 0, 1)
        self.column_buttons = []
        for v in range(n):
            head = QWidget()
            h = QHBoxLayout(head)
            h.setContentsMargins(0, 0, 0, 0)
            h.addWidget(QLabel(f"Caption {v + 1}"))
            btn = QPushButton("Use column for all")
            btn.clicked.connect(lambda _=False, v=v: self.use_column(v))
            h.addWidget(btn)
            self.column_buttons.append(btn)
            self.grid.addWidget(head, 0, 2 + v)
        for i, path in enumerate(self.paths):
            pic = QLabel()
            if path not in self._thumbs:
                self._thumbs[path] = _thumb(path)
            pic.setPixmap(self._thumbs[path])
            name = QLabel(os.path.basename(path))
            name.setWordWrap(True)
            left = QWidget()
            ll = QVBoxLayout(left)
            ll.setContentsMargins(0, 0, 0, 0)
            ll.addWidget(pic)
            ll.addWidget(name)
            self.grid.addWidget(left, i + 1, 0, Qt.AlignTop)

            group = QButtonGroup(self)
            group.buttonToggled.connect(lambda *_: self._set_buttons())
            cur = QWidget()
            cl = QVBoxLayout(cur)
            cl.setContentsMargins(0, 0, 0, 0)
            cap = QLabel(self.current_captions[i] or "(no caption)")
            cap.setObjectName("hint")
            cap.setWordWrap(True)
            cap.setTextFormat(Qt.PlainText)
            cap.setTextInteractionFlags(Qt.TextSelectableByMouse)
            keep = QRadioButton("Keep current")
            keep.setChecked(True)
            group.addButton(keep, KEEP_CURRENT)
            cl.addWidget(cap)
            cl.addWidget(keep)
            cl.addStretch(1)
            self.grid.addWidget(cur, i + 1, 1, Qt.AlignTop)

            for v in range(n):
                cell = QWidget()
                cell_l = QVBoxLayout(cell)
                cell_l.setContentsMargins(0, 0, 0, 0)
                status = QLabel(status_text)
                status.setTextFormat(Qt.PlainText)  # what a server or the model sent is never read as HTML
                status.setWordWrap(True)
                text = QLabel("")
                text.setTextFormat(Qt.PlainText)
                text.setWordWrap(True)
                text.setTextInteractionFlags(Qt.TextSelectableByMouse)
                text.hide()
                radio = QRadioButton("Keep this")
                radio.setEnabled(False)
                group.addButton(radio, v)
                cell_l.addWidget(status)
                cell_l.addWidget(text)
                cell_l.addWidget(radio)
                cell_l.addStretch(1)
                self.grid.addWidget(cell, i + 1, 2 + v, Qt.AlignTop)
                self.cells[(i, v)] = (status, text, radio)
            self.groups.append(group)
        for c in range(1, 2 + n):
            self.grid.setColumnStretch(c, 1)

    # ------------------------------------------------------------------ keep and save

    def choice(self, i):
        """The variant kept for image i, or KEEP_CURRENT."""
        return self.groups[i].checkedId() if i < len(self.groups) else KEEP_CURRENT

    def keep(self, i, v):
        """Choose variant v for image i (when it has a caption)."""
        if (i, v) in self.texts:
            self.cells[(i, v)][2].setChecked(True)

    def use_column(self, v):
        for i in range(len(self.paths)):
            self.keep(i, v)

    def changes(self):
        out = []
        for i in range(len(self.groups)):
            v = self.choice(i)
            if v != KEEP_CURRENT and (i, v) in self.texts:
                out.append((self.rows[i], self.texts[(i, v)]))
        return out

    def save(self):
        if self.running:
            return
        changes = self.changes()
        if not changes:
            return
        cut = [(self.paths[i], self.texts[k]) for i in range(len(self.groups))
               for k in [(i, self.choice(i))] if k in self.cut and k in self.texts]
        result = self.apply(changes, "compare prompts")
        if result is None:  # cancelled, nothing was saved: the captions made here stay to be saved
            return
        changed, errors, skipped = result
        for path, text in cut if self.cut_saved else ():
            self.cut_saved(path, text)
        if errors or skipped:
            lines = list(errors) + [f"{n} was changed by another program or got a new caption, so it was left as it is"
                                    for n in skipped]
            QMessageBox.warning(self, "Compare prompts", f"{theme.plural(changed, 'caption')} saved.\n\n" + "\n".join(lines)
                                + "\n\nThe new captions that were not saved are in " + theme.where("View ▸ Log", "the Log panel") + ".")
        self.accept()

    # ------------------------------------------------------------------ closing

    def done(self, code):
        if self.running:
            self.runner.cancel()
            self.running = False
        self.run_id = -1  # whatever is still queued for this window is dropped
        super().done(code)
