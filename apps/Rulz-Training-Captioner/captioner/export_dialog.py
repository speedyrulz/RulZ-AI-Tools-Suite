"""Export dataset (1.14.0): the dialog. It is not modal, so the main window stays usable while the copy runs in
a background thread. The copying itself is export.py."""
import os
import subprocess
import threading
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (QCheckBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QProgressBar, QPushButton, QRadioButton, QSpinBox,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)

from . import export, rulz_sendto, theme

REPEATS_NOTE = ("A folder with a repeat count above 1 is exported as N_name (for example 10_anna). RulZ Trainer "
                "reads those names only when its Folder repeats setting is on (it is off by default); Kohya and "
                "OneTrainer read the same names.")
FOLDER_REPEATS_REMINDER = ("Turn on Folder repeats in RulZ Trainer to use the N_ folder names as repeat counts "
                           "(Kohya and OneTrainer read them too).")


TRIGGER_TEXT = "Leave the trigger word out (RulZ Trainer adds it)"
TRIGGER_WHY = {
    "none": "The images to export have no trigger word.",
    "differ": "The images to export have different trigger words (or some have none), and RulZ Trainer adds one "
              "trigger to the whole dataset.",
}


def show_in_explorer(path):
    # one string, quoted here: a list leaves a path with a comma and no space unquoted, and Explorer cuts it there
    subprocess.Popen(f'explorer "{os.path.normpath(str(path))}"')


class ExportWorker(QThread):
    progress = Signal(int, int)
    done = Signal(str)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, plan, parent_dir, name, metadata, parent=None):
        super().__init__(parent)
        self.plan, self.parent_dir, self.name, self.metadata = plan, parent_dir, name, metadata
        self._stop = threading.Event()

    def cancel(self):
        self._stop.set()

    def run(self):
        try:
            path = export.run_export(self.plan, self.parent_dir, self.name, self.metadata,
                                     progress=self.progress.emit, cancelled=self._stop.is_set)
        except export.Cancelled:
            self.cancelled.emit()
        except export.ExportError as e:
            self.failed.emit(str(e))
        except Exception as e:  # nothing here may leave the dialog waiting for a thread that is gone
            self.failed.emit(f"The export failed ({type(e).__name__}: {e}). Nothing was exported.")
        else:
            self.done.emit(str(path))


class ExportDialog(QDialog):
    """`items` is [(image path, caption as it is now, flagged by the caption check)] for the whole list,
    `selected` the set of paths that are selected. `state` is the remembered `export` setting; `save_state(dict)`
    and `save_trainer(path)` are called to remember things. `busy` says a captioning run is going.

    Send to (docs/send-to-contract.md): the window sets `send_to(folder)`, which asks the launcher to open the exported
    folder in RulZ AI Trainer and returns what to tell the user (or None when it could not), and `live()`, which says
    (captioning is running now, images that failed to caption). Without `send_to` there is no button.
    `fresh()`, also set by the window, returns the items as they are now: asked when Export is pressed.
    `trigger_of(path)` says the trigger word of an image (its folder may have its own). The window sets `checked_of()`,
    which gives the paths of the images whose caption is marked as checked; it is asked whenever the items are taken.
    Without it there is no "Leave out images not checked" box."""

    send_to = None
    live = None
    fresh = None
    _checked_of = None

    def __init__(self, items, selected, trainer_dir="", state=None, save_state=None, save_trainer=None,
                 selected_only=False, busy=False, app_dir=None, parent=None, trigger_of=None):
        super().__init__(parent)
        self.setWindowTitle("Export dataset")
        self.setMinimumWidth(640)
        self.setModal(False)
        self.items, self.selected = list(items), set(selected)
        self.state = dict(state or {})
        self.save_state, self.save_trainer = save_state, save_trainer
        self.app_dir = app_dir
        self.trigger_of = trigger_of
        self.checked = set()
        # what was ticked, kept apart from the box: the box shows off while it cannot be used
        self._want_trigger = bool(self.state.get("leave_out_trigger"))
        self.repeats = {k: int(v) for k, v in (self.state.get("repeats") or {}).items()
                        if isinstance(v, int) and 1 < v <= export.MAX_REPEAT}
        self.trainer = export.find_trainer(trainer_dir, app_dir)
        self.worker = None
        self.finished_path = None
        self.plan = export.Plan()
        self._keys = None

        intro = QLabel("Copies the images and video clips and their captions into a new dataset folder. Your original images and "
                       "caption files are not changed." + (" Captioning is still running: the captions are "
                                                          "copied as they are now." if busy else ""))
        intro.setWordWrap(True)

        self.trainer_label = QLabel()
        self.trainer_label.setObjectName("hint")
        self.trainer_label.setWordWrap(True)
        self.find_btn = QPushButton("Find RulZ Trainer…")
        self.find_btn.clicked.connect(self.find_trainer)
        trainer_row = QHBoxLayout()
        trainer_row.addWidget(self.trainer_label, 1)
        trainer_row.addWidget(self.find_btn)

        self.name_box = QLineEdit(self._default_name())
        self.parent_box = QLineEdit(self._default_parent())
        self.browse_btn = QPushButton("Browse…")
        self.browse_btn.clicked.connect(self.browse)
        self.use_trainer_btn = QPushButton("Trainer datasets")
        self.use_trainer_btn.setToolTip("Use RulZ Trainer's datasets folder, so the dataset shows up in its list.")
        self.use_trainer_btn.clicked.connect(self.use_trainer)
        parent_row = QHBoxLayout()
        parent_row.addWidget(self.parent_box, 1)
        parent_row.addWidget(self.use_trainer_btn)
        parent_row.addWidget(self.browse_btn)
        form = QFormLayout()
        form.addRow("Dataset name", self.name_box)
        form.addRow("In folder", parent_row)

        self.r_all = QRadioButton()
        self.r_selected = QRadioButton()
        self._scope_texts()
        (self.r_selected if selected_only and self.selected else self.r_all).setChecked(True)
        self.flagged_box = QCheckBox()
        self.flagged_box.setChecked(bool(self.state.get("leave_out_flagged")))
        self.unchecked_box = QCheckBox()
        self.unchecked_box.setChecked(bool(self.state.get("leave_out_unchecked")))
        self.unchecked_box.setVisible(False)  # until the window says which are checked (checked_of)
        self.trigger_box = QCheckBox(TRIGGER_TEXT)
        self.trigger_box.setToolTip("Only the exported copies change. The trigger word is left out where a caption "
                                    "starts with it and a comma.")
        self.trigger_note = QLabel()
        self.trigger_note.setObjectName("hint")
        self.trigger_note.setWordWrap(True)
        self.meta_box = QCheckBox("Also write metadata.jsonl")
        self.meta_box.setToolTip("One line per image, {\"file_name\": ..., \"text\": ...}, in the dataset's top "
                                 "folder: the Hugging Face image-folder format, for other trainers. RulZ "
                                 "Trainer does not read it.")
        self.meta_box.setChecked(bool(self.state.get("metadata")))

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Folder", "Images", "Repeats", "Exported as"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        self.table.setMinimumHeight(130)
        self.table.setWordWrap(False)
        self.table.setTextElideMode(Qt.ElideMiddle)
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(0, QHeaderView.Stretch)
        head.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.rows = []  # [(folder key, QSpinBox)]

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.notes = QLabel()
        self.notes.setObjectName("hint")
        self.notes.setWordWrap(True)
        self.error = QLabel()
        self.error.setObjectName("hint")
        self.error.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setVisible(False)
        self.result_label = QLabel()
        self.result_label.setWordWrap(True)
        self.result_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.result_label.setVisible(False)

        self.export_btn = QPushButton("Export")
        self.export_btn.setObjectName("primary")
        self.export_btn.setDefault(True)
        self.export_btn.clicked.connect(self.start)
        self.show_btn = QPushButton("Show in Explorer")
        self.show_btn.setVisible(False)
        self.show_btn.clicked.connect(lambda: show_in_explorer(self.finished_path))
        self.send_btn = QPushButton("Send to RulZ AI Trainer")  # a secondary button, like Show in Explorer
        self.send_btn.setToolTip("Asks the launcher to open this dataset folder in RulZ AI Trainer. Nothing is moved "
                                 "or copied.")
        self.send_btn.setVisible(False)
        self.send_btn.clicked.connect(self.send_clicked)
        self.send_label = QLabel()
        self.send_label.setObjectName("hint")
        self.send_label.setWordWrap(True)
        self.send_label.setVisible(False)
        self._busy_at_open = busy
        self._send_note = ""
        self.close_btn = QPushButton("Cancel")
        self.close_btn.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.show_btn)
        buttons.addWidget(self.send_btn)
        buttons.addWidget(self.close_btn)
        buttons.addWidget(self.export_btn)

        lay = QVBoxLayout(self)
        lay.addWidget(intro)
        lay.addLayout(trainer_row)
        lay.addLayout(form)
        for w in (self.r_all, self.r_selected, self.flagged_box, self.unchecked_box, self.trigger_box,
                  self.trigger_note, self.meta_box):
            lay.addWidget(w)
        lay.addWidget(self.table, 1)
        for w in (self.summary, self.notes, self.error, self.bar, self.result_label, self.send_label):
            lay.addWidget(w)
        lay.addLayout(buttons)

        self.name_box.textChanged.connect(lambda _: self._check())  # the plan does not depend on these two
        self.parent_box.textChanged.connect(lambda _: self._check())
        for w in (self.r_all, self.r_selected, self.flagged_box, self.unchecked_box):
            w.toggled.connect(lambda _: self.refresh())
        self.trigger_box.toggled.connect(self._trigger_toggled)
        self._controls = (self.name_box, self.parent_box, self.browse_btn, self.use_trainer_btn, self.find_btn,
                          self.r_all, self.r_selected, self.flagged_box, self.unchecked_box, self.trigger_box,
                          self.meta_box,
                          self.table)
        self.refresh()

    def showEvent(self, e):
        """Qt's first size is at most two thirds of the screen's height, which can be less than the wrapped texts need:
        they would be drawn over the table."""
        super().showEvent(e)
        self._fit_rows()  # the boxes have their style only now
        need = min(self.layout().totalHeightForWidth(self.width()), self.screen().availableGeometry().height() - 40)
        if need > self.height():
            self.resize(self.width(), need)

    @property
    def checked_of(self):
        return self._checked_of

    @checked_of.setter
    def checked_of(self, ask):
        self._checked_of = ask
        self.checked = set(ask())
        self.unchecked_box.setVisible(True)
        self.refresh()

    # ------------------------------------------------------------------ defaults
    def _default_name(self):
        folders = {os.path.dirname(p) for p, _, _ in self.items}
        base = ""
        if len(folders) == 1:
            base = os.path.basename(os.path.abspath(next(iter(folders)))).strip()
        if not export.NAME_RE.fullmatch(base) or base.endswith(".") or base.split(".")[0].lower() in export.RESERVED:
            base = "dataset"
        return base

    def _default_parent(self):
        remembered = self.state.get("parent")
        if isinstance(remembered, str) and remembered.strip():
            return remembered
        return str(export.datasets_dir(self.trainer)) if self.trainer else ""

    # ------------------------------------------------------------------ what is shown
    def _scope_texts(self):
        self.r_all.setText(f"All {theme.plural(len(self.items), 'listed image')}")
        self.r_selected.setText("Only the " + theme.plural(len(self.selected), "selected image"))
        self.r_selected.setEnabled(bool(self.selected))

    def set_items(self, items, selected=None, selected_only=False):
        """Take over the list as it is now (and the selection, when given). What was filled in stays."""
        self.items = list(items)
        if self.checked_of:
            self.checked = set(self.checked_of())
        if selected is not None:
            self.selected = set(selected)
        self._scope_texts()
        if not self.selected:
            self.r_all.setChecked(True)
        elif selected_only:
            self.r_selected.setChecked(True)
        self.refresh()

    def scope_items(self):
        if self.r_selected.isChecked():
            return [it for it in self.items if it[0] in self.selected]
        return self.items

    def parent_dir(self):
        return self.parent_box.text().strip().strip('"').strip()  # "Copy as path" puts quotes around it

    def dataset_name(self):
        return self.name_box.text().strip()

    def refresh(self):
        """Work out the plan for what is ticked and show it; Export is only on when it can run."""
        scope = self.scope_items()
        flagged = export.count_flagged(scope)
        self.flagged_box.setText(f"Leave out flagged images ({flagged:,})")
        self.flagged_box.setEnabled(not self._running() and flagged > 0)
        unchecked = export.count_unchecked(scope, self.checked) if self.checked_of else 0
        self.unchecked_box.setText(f"Leave out images not checked ({unchecked:,})")
        self.unchecked_box.setEnabled(not self._running() and unchecked > 0)
        plan = export.build_plan(scope, self.repeats, self.flagged_box.isChecked() and flagged > 0,
                                 self.checked if self.unchecked_box.isChecked() and unchecked > 0 else None)
        self.plan = plan = self._apply_trigger(plan)
        self._fill_table(plan)
        left = []
        if plan.left_nocaption:
            left.append(f"{plan.left_nocaption:,} without a caption")
        if plan.left_flagged:
            left.append(f"{plan.left_flagged:,} flagged by the caption check")
        if plan.left_unchecked:
            left.append(f"{plan.left_unchecked:,} not checked")
        self.summary.setText(f"{theme.plural(plan.count, 'image')} with captions will be exported"
                             + (f". Left out: {', '.join(left)}." if left else "."))
        notes = []
        if any(self.repeats.get(f[0], 1) > 1 for f in plan.folders):
            notes.append(REPEATS_NOTE)
        # a folder left at 1 that carries a count in its own name: 5_anna counts five times
        own = [n for k, _, _, name in plan.folders for n in [name.split(os.sep)[-1]]
               if self.repeats.get(k, 1) == 1 and (export._count_in(n) or 1) > 1]
        if own:
            notes.append(f"{own[0]} starts with a number, so trainers read it as {export._count_in(own[0])} repeats"
                         + (f" (and {len(own) - 1} more like it)" if len(own) > 1 else "")
                         + ". Set another count to replace it.")
        if plan.not_trainer:
            notes.append(f"{theme.plural(plan.not_trainer, 'image is', 'images are')} of a type RulZ Trainer skips (it reads png, jpg, "
                         "jpeg, webp and bmp images and mp4, mov, webm, mkv, avi and m4v clips); copied anyway.")
        self.notes.setText("\n".join(notes))
        if self.trainer:
            self.trainer_label.setText(f"RulZ Trainer: {self.trainer}")
            self.find_btn.setVisible(False)
        else:
            self.trainer_label.setText("RulZ Trainer was not found: choose a folder.")
            self.find_btn.setVisible(True)
        self.use_trainer_btn.setVisible(self.trainer is not None)
        self._check()

    def _apply_trigger(self, plan):
        """Set the trigger word box for these images and return the plan as it will be written."""
        trigger, why = export.common_trigger(plan, self.trigger_of)
        text = TRIGGER_TEXT
        if trigger:
            n = sum(export.starts_with_trigger(f[2], trigger) for f in plan.files)
            text += f": {n:,} caption{' starts' if n == 1 else 's start'} with it"
        self.trigger_box.setText(text)
        self.trigger_box.blockSignals(True)  # setting it here is not the user's choice
        self.trigger_box.setChecked(bool(trigger) and self._want_trigger)
        self.trigger_box.blockSignals(False)
        self.trigger_box.setEnabled(not self._running() and bool(trigger))
        why = TRIGGER_WHY.get(why, "") if plan.files else ""
        self.trigger_note.setText(why)
        self.trigger_note.setVisible(bool(why))
        self._left_out = trigger if self.trigger_box.isChecked() else ""
        return export.drop_trigger(plan, trigger) if self._left_out else plan

    def _trigger_toggled(self, on):
        self._want_trigger = on
        self.refresh()

    def _check(self):
        """Say what is in the way of the export, if anything, and switch Export on or off."""
        err = self._error()
        self.error.setText(f"Cannot export yet: {err}" if err else "")
        self.export_btn.setEnabled(not err and not self._running() and self.finished_path is None)

    def _fill_table(self, plan):
        keys = [f[0] for f in plan.folders]
        if keys != self._keys:
            self._keys = keys
            self.rows = []
            self.table.setRowCount(len(keys))
            for r, (key, shown, count, name) in enumerate(plan.folders):
                folder = QTableWidgetItem(shown)
                folder.setToolTip(shown)  # a long path is cut in the middle
                self.table.setItem(r, 0, folder)
                n = QTableWidgetItem(f"{count:,}")
                n.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(r, 1, n)
                spin = QSpinBox()
                spin.setRange(1, export.MAX_REPEAT)
                spin.setValue(self.repeats.get(key, 1))
                theme.pad_spins(spin)
                spin.setToolTip("Repeat count: above 1 the folder is exported as N_name.")
                spin.valueChanged.connect(lambda v, key=key: self._repeat_changed(key, v))
                self.table.setCellWidget(r, 2, spin)
                self.table.setItem(r, 3, QTableWidgetItem(name))
                self.rows.append((key, spin))
            self._fit_rows()
        else:
            for r, (key, shown, count, name) in enumerate(plan.folders):
                self.table.item(r, 1).setText(f"{count:,}")
                self.table.item(r, 3).setText(name)

    def _fit_rows(self):
        """The new look's repeat box is taller than a plain row."""
        for r, (_key, spin) in enumerate(self.rows):
            need = 1 + max(spin.sizeHint().height(), spin.minimumHeight())  # 1: the grid line
            if self.table.rowHeight(r) < need:
                self.table.setRowHeight(r, need)

    def _repeat_changed(self, key, value):
        if value > 1:
            self.repeats[key] = value
        else:
            self.repeats.pop(key, None)
        self.refresh()

    def _running(self):
        return self.worker is not None and self.worker.isRunning()

    def _error(self):
        if not self.plan.count:
            return "there is nothing to export (images without a caption are always left out)."
        parent = self.parent_dir()
        if not parent:
            return "choose the folder the dataset goes in."
        if not os.path.isabs(parent):  # it would land in the app's own folder
            return "give the full path of the folder the dataset goes in, for example D:\\datasets."
        try:
            if Path(parent).is_file():
                return f"{parent} is a file, not a folder."
        except OSError as e:  # as in export.name_error
            return f"{parent} can't be opened ({e.strerror or e}). Choose another folder."
        return export.name_error(self.dataset_name(), parent) or export.target_error(
            self.plan, parent, self.dataset_name())

    # ------------------------------------------------------------------ buttons
    def browse(self):
        start = self.parent_dir() or (str(export.datasets_dir(self.trainer)) if self.trainer else "")
        d = QFileDialog.getExistingDirectory(self, "Folder for the new dataset", start)
        if d:
            self.parent_box.setText(os.path.normpath(d))

    def use_trainer(self):
        if self.trainer:
            self.parent_box.setText(str(export.datasets_dir(self.trainer)))

    def find_trainer(self):
        d = QFileDialog.getExistingDirectory(self, "Find RulZ Trainer (the folder with rulztrainer inside)", "")
        if d:
            self.trainer_chosen(d)

    def trainer_chosen(self, folder):
        """A folder picked as RulZ Trainer: used when it is one (it has rulztrainer/config.py), else said no."""
        if not export.is_trainer(folder):
            self.error.setText("That folder is not RulZ Trainer: it has no rulztrainer/config.py inside.")
            return False
        self.trainer = Path(folder)
        if self.save_trainer:
            self.save_trainer(str(self.trainer))
        if not self.parent_dir():
            self.parent_box.setText(str(export.datasets_dir(self.trainer)))
        self.refresh()
        return True

    def start(self):
        if self._running():
            return
        if self.fresh:  # captions changed since the dialog was opened are exported as they are now
            shown = self._left_out
            self.set_items(self.fresh())
            self._busy_at_open = self._live_state()[0]
            if self._left_out != shown and not self._error():  # what the box said is not what would be written now
                self.error.setText("The trigger word changed since this was shown. Check its box above, then press "
                                   "Export again.")
                return
        if self._error():
            return
        parent, name = self.parent_dir(), self.dataset_name()
        if self.save_state:
            self.save_state({"parent": parent, "metadata": self.meta_box.isChecked(),
                             "leave_out_flagged": self.flagged_box.isChecked(),
                             "leave_out_unchecked": self.unchecked_box.isChecked(),
                             "leave_out_trigger": self._want_trigger,
                             "repeats": dict(self.repeats)})
        self.worker = w = ExportWorker(self.plan, parent, name, self.meta_box.isChecked(), self)
        w.progress.connect(self._progress)
        w.done.connect(self._done)
        w.failed.connect(self._failed)
        w.cancelled.connect(self._cancelled)
        self.error.setText("")
        self.result_label.setVisible(False)
        self.bar.setRange(0, max(1, self.plan.count))
        self.bar.setValue(0)
        self.bar.setVisible(True)
        self._set_controls(False)
        self.export_btn.setEnabled(False)
        self.close_btn.setText("Cancel")
        w.start()

    def _progress(self, done, total):
        self.bar.setMaximum(max(1, total))
        self.bar.setValue(done)

    def _end(self):
        """The worker is finished: the controls come back."""
        w, self.worker = self.worker, None
        if w is not None:
            w.wait()
            w.deleteLater()
        self.bar.setVisible(False)
        self._set_controls(True)
        self.r_selected.setEnabled(bool(self.selected))
        self.close_btn.setText("Close")
        self.close_btn.setEnabled(True)

    def _done(self, path):
        self._end()
        self.finished_path = path
        p = self.plan
        lines = [f"Exported {theme.plural(p.count, 'image with its caption', 'images with their captions')} to {path}"]
        left = []
        if p.left_nocaption:
            left.append(f"{p.left_nocaption:,} without a caption")
        if p.left_flagged:
            left.append(f"{p.left_flagged:,} flagged")
        if p.left_unchecked:
            left.append(f"{p.left_unchecked:,} not checked")
        if left:
            lines.append("Left out: " + ", ".join(left) + ".")
        if p.repeats_used:
            lines.append(FOLDER_REPEATS_REMINDER)
        self.result_label.setText("\n".join(lines))
        self.result_label.setVisible(True)
        self.show_btn.setVisible(True)
        self._offer_send()
        self.summary.setText("")
        self.export_btn.setEnabled(False)
        self._set_controls(False)  # one export per dialog: Close it and open it again for another
        self._primary(self.export_btn, False)  # Close is the only primary button now
        self._primary(self.close_btn, True)
        self.export_btn.setVisible(False)
        self.error.setText("")

    def _offer_send(self):
        """After a finished export: the Send to button (only when the window can send and the launcher is there), and
        a warning when the dataset may be incomplete."""
        if self.send_to is None or not rulz_sendto.available():
            return
        running, failed = self._live_state()
        why = []
        if running or self._busy_at_open:
            why.append("captioning was still running")
        if failed:
            why.append(f"{theme.plural(failed, 'image')} failed to caption")
        self._send_note = f"The dataset may be incomplete: {' and '.join(why)}." if why else ""
        self.send_label.setText(self._send_note)
        self.send_label.setVisible(bool(why))
        self.send_btn.setEnabled(True)
        self.send_btn.setVisible(True)

    def _live_state(self):
        try:
            running, failed = self.live() if self.live else (False, 0)
            return bool(running), int(failed)
        except Exception:  # noqa: BLE001 - a hint only
            return False, 0

    def send_clicked(self):
        """Ask the launcher to open the exported folder in RulZ AI Trainer (it asks the user first)."""
        if self.send_to is None or not self.finished_path:
            return
        told = self.send_to(self.finished_path)
        if told:
            self.send_label.setText("\n".join(t for t in (self._send_note, told) if t))
            self.send_label.setVisible(True)
            self.send_btn.setEnabled(False)  # the launcher is asking already; after a failure the button stays usable

    @staticmethod
    def _primary(btn, on):
        if (btn.objectName() == "primary") != on:
            btn.setObjectName("primary" if on else "")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _set_controls(self, on):
        """Switch the inputs on or off, the repeat spin boxes in the table too (they stay looking active
        otherwise)."""
        for c in self._controls:
            c.setEnabled(on)
        for _, spin in self.rows:
            spin.setEnabled(on)

    def _failed(self, message):
        self._end()
        self.refresh()
        self.error.setText(message)

    def _cancelled(self):
        self._end()
        self.refresh()
        self.error.setText("Cancelled. Nothing was exported.")

    def reject(self):
        """Close; while the copy runs this cancels it first (the dialog closes when you press Close again)."""
        if self._running():
            self.worker.cancel()
            self.close_btn.setEnabled(False)
            return
        super().reject()

    def abort(self):
        """The main window is closing: cancel the copy and wait for it, so no thread outlives its dialog."""
        if self._running():
            self.worker.cancel()
            self.worker.wait()
