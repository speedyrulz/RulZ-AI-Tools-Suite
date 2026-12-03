"""Caption on vast.ai: pick the images, model and offer, the hour cap and what happens at the end."""
import threading

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QComboBox, QDialog, QFormLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton, QRadioButton, QSpinBox,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from . import vast

STOP_NOTE = ("A stopped instance keeps billing for its disk, and may not start again if its GPU gets rented "
             "by someone else.")
COLUMNS = ["GPU", "Count", "VRAM per GPU", "VRAM total", "$/h", "Location", "Reliability", "Download",
           "Estimated cost"]


class _Bridge(QObject):
    done = Signal(object, object, str)  # rows, model, error


class VastDialog(QDialog):
    def __init__(self, s, n_selected, n_all, parent=None, api_factory=vast.VastApi, hf_size=vast.hf_size):
        super().__init__(parent)
        self.setWindowTitle("Caption on vast.ai")
        self.resize(980, 720)
        self.s = s
        self.api_factory, self.hf_size = api_factory, hf_size
        self.counts = {"all": n_all, "selected": n_selected}
        self.rows = []
        self.model = None
        self.bridge = _Bridge()
        self.bridge.done.connect(self._searched)
        self.saved_key = None   # a key pasted and saved here: the window stores it in Settings
        lay = QVBoxLayout(self)

        form = QFormLayout()
        self.key_status = QLabel()
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.Password)
        self.key_edit.setPlaceholderText("Paste a vast.ai API key to save it in Settings")
        save = QPushButton("Save key")
        save.clicked.connect(self._save_key)
        row = QHBoxLayout()
        row.addWidget(self.key_edit, 1)
        row.addWidget(save)
        form.addRow("vast.ai key", self.key_status)
        form.addRow("", self._wrap(row))
        self.hf_token = QLineEdit(s.get("hf_token", ""))
        self.hf_token.setEchoMode(QLineEdit.Password)
        self.hf_token.setPlaceholderText("Optional; the recommended models don't need one")
        form.addRow("Hugging Face token", self.hf_token)

        self.which = QComboBox()
        self.which.addItem(f"All images shown ({n_all:,})", "all")
        self.which.addItem(f"Selected images ({n_selected:,})", "selected")
        if n_selected and not n_all:
            self.which.setCurrentIndex(1)
        form.addRow("Images", self.which)

        self.model_box = QComboBox()
        for m in vast.MODELS:
            self.model_box.addItem(m["label"], m["key"])
        self.model_box.addItem("Custom model from Hugging Face…", "custom")
        self.model_box.currentIndexChanged.connect(self._model_changed)
        form.addRow("Model", self.model_box)
        self.custom = QWidget()
        c = QFormLayout(self.custom)
        c.setContentsMargins(0, 0, 0, 0)
        self.c_repo = QLineEdit()
        self.c_repo.setPlaceholderText("owner/name")
        self.c_file = QLineEdit()
        self.c_file.setPlaceholderText("model.gguf (path in the repo)")
        self.c_mmproj = QLineEdit()
        self.c_mmproj.setPlaceholderText("mmproj.gguf (path in the repo)")
        c.addRow("Repo", self.c_repo)
        c.addRow("Model file", self.c_file)
        c.addRow("mmproj file", self.c_mmproj)
        form.addRow("", self.custom)
        self.slots = QSpinBox()
        self.slots.setRange(1, 16)
        self.ctx = QSpinBox()
        self.ctx.setRange(1024, 65536)
        self.ctx.setSingleStep(1024)
        self.ctx.setValue(4096)
        form.addRow("Parallel requests", self.slots)
        form.addRow("Context per request", self.ctx)
        self.cap = QSpinBox()
        self.cap.setRange(1, 72)
        self.cap.setValue(6)
        self.cap.setSuffix(" h")
        form.addRow("Hour cap", self.cap)
        self.r_destroy = QRadioButton("Destroy when finished (recommended)")
        self.r_stop = QRadioButton("Stop when finished")
        self.r_destroy.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self.r_destroy)
        grp.addButton(self.r_stop)
        stop_row = QHBoxLayout()
        stop_row.addWidget(self.r_stop)
        note = QLabel(STOP_NOTE)
        note.setWordWrap(True)
        stop_row.addWidget(note, 1)
        after = QVBoxLayout()
        after.addWidget(self.r_destroy)
        after.addLayout(stop_row)
        form.addRow("After the run", self._wrap(after))
        lay.addLayout(form)

        info = QLabel(f"The instance stops itself {vast.IDLE_MINUTES} minutes after captioning ends if this app has "
                      "lost contact (the captions stay on its disk to download later), and always at the hour cap. "
                      "Only offers that hold the whole model on GPU are listed.")
        info.setWordWrap(True)
        lay.addWidget(info)
        top = QHBoxLayout()
        self.search_btn = QPushButton("Search offers")
        self.search_btn.clicked.connect(self.search)
        top.addWidget(self.search_btn)
        self.search_note = QLabel("")
        top.addWidget(self.search_note, 1)
        lay.addLayout(top)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        lay.addWidget(self.table, 1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.rent_btn = QPushButton("Rent and caption")
        self.rent_btn.setObjectName("primary")
        self.rent_btn.clicked.connect(self._rent)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        buttons.addWidget(self.rent_btn)
        lay.addLayout(buttons)
        self._model_changed()
        # the fit and the disk size depend on these: an offer listed for other values may not fit
        for sig in (self.which.currentIndexChanged, self.slots.valueChanged, self.ctx.valueChanged):
            sig.connect(lambda *_: self._clear_offers())
        self._show_key()

    @staticmethod
    def _wrap(layout):
        w = QWidget()
        layout.setContentsMargins(0, 0, 0, 0)
        w.setLayout(layout)
        return w

    # ------------------------------------------------------------------ key
    def key(self):
        return vast.api_key(dict(self.s, vast_api_key=self.saved_key or self.s.get("vast_api_key", "")))

    def _show_key(self):
        k, where = self.key()
        self.key_status.setText(f"Found ({where})" if k else "No key found: paste one below, set VAST_API_KEY, or "
                                "run `vastai set api-key`")
        self._update_buttons()

    def _save_key(self):
        k = self.key_edit.text().strip()
        if k:
            self.saved_key = k
            self.key_edit.clear()
            self._show_key()

    # ------------------------------------------------------------------ model
    def _model_changed(self, *_):
        key = self.model_box.currentData()
        self.custom.setVisible(key == "custom")
        m = vast.model_by_key(key)
        self.slots.setValue(m["slots"] if m else 2)
        self._clear_offers()

    def _clear_offers(self):
        self.rows = []
        self.table.setRowCount(0)
        self.search_note.setText("")
        self._update_buttons()

    def n_images(self):
        return self.counts[self.which.currentData()]

    def search(self):
        k, _ = self.key()
        if not k:
            QMessageBox.warning(self, "Caption on vast.ai", "Add a vast.ai API key first.")
            return
        if not self.n_images():
            QMessageBox.warning(self, "Caption on vast.ai", "There are no images to caption in that choice.")
            return
        key = self.model_box.currentData()
        custom = (self.c_repo.text().strip(), self.c_file.text().strip(), self.c_mmproj.text().strip())
        if key == "custom" and not all(vast.valid_repo_path(custom[0], p) for p in custom[1:]):
            QMessageBox.warning(self, "Caption on vast.ai", "Fill in the repo (owner/name) and both file paths.")
            return
        ctx, slots, n, token = self.ctx.value(), self.slots.value(), self.n_images(), self.hf_token.text().strip()
        side = int(self.s.get("max_image_side", 1024))
        self.search_btn.setEnabled(False)
        self.search_note.setText("Searching…")
        self._clear_offers()
        self.search_note.setText("Searching…")

        def run():
            try:
                if key == "custom":
                    m = vast.custom_model(custom[0], custom[1], custom[2], self.hf_size(custom[0], custom[1], token),
                                          self.hf_size(custom[0], custom[2], token))
                else:
                    m = vast.model_by_key(key)
                rows = vast.search_offers(self.api_factory(k), m, ctx, slots, n, max_side=side)
                self.bridge.done.emit(rows, m, "")
            except Exception as e:  # noqa: BLE001
                self.bridge.done.emit([], None, str(e))
        threading.Thread(target=run, daemon=True).start()

    def _searched(self, rows, model, err):
        self.search_btn.setEnabled(True)
        if err:
            self.search_note.setText("")
            QMessageBox.warning(self, "Search offers", err)
            return
        self.model, self.rows = model, rows
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            cells = [r["gpu"], str(r["n"]), f"{r['vram']:.0f} GB", f"{r['total']:.0f} GB", f"${r['dph']:.3f}",
                     r["where"], f"{r['reliability'] * 100:.1f}%", f"{r['down']:,.0f} Mbps",
                     f"${r['cost']:.2f} (estimate)"]
            for j, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if j in (1, 2, 3, 4, 6, 7, 8):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(i, j, item)
        self.search_note.setText(f"{len(rows)} offer(s) hold the whole model on GPU" if rows else
                                 "No offer holds this model on GPU right now. Try fewer parallel requests, a "
                                 "smaller context or a smaller model.")
        self._update_buttons()

    def _update_buttons(self):
        self.rent_btn.setEnabled(bool(self.key()[0]) and self.selected_offer() is not None)

    def selected_offer(self):
        sel = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        return self.rows[sel[0].row()] if sel and sel[0].row() < len(self.rows) else None

    # ------------------------------------------------------------------ rent
    def confirm_text(self):
        o = self.selected_offer()
        cap = self.cap.value()
        after = "destroyed" if self.r_destroy.isChecked() else "stopped (its disk keeps billing)"
        return (f"Rent {o['n']}x {o['gpu']} at ${o['dph']:.3f}/h (disk included) in {o['where']}?\n\n"
                f"Model: {self.model['repo']}/{self.model['file']}\n"
                f"Images: {self.n_images():,}\n"
                f"Estimated cost: ${o['cost']:.2f} (about {o['hours']:.1f} h; an estimate)\n"
                f"Hour cap: {cap} h, at most ${o['dph'] * cap:.2f} plus traffic "
                f"(${o['inet_cost']:.3f}/GB)\n\n"
                f"When captioning is done the instance is {after}.")

    def _rent(self):
        if self.selected_offer() is None or self.model is None:
            return
        if not vast.valid_token(self.hf_token.text().strip()):
            QMessageBox.warning(self, "Caption on vast.ai", "The Hugging Face token has characters a token can't "
                                "have (spaces, quotes, backslashes or control characters).")
            return
        if QMessageBox.question(self, "Rent on vast.ai", self.confirm_text()) != QMessageBox.Yes:
            return
        self.accept()

    def job(self):
        """What the run needs (without the images and prompt, which the window adds)."""
        return {"key": self.key()[0], "offer": self.selected_offer(), "model": self.model,
                "slots": self.slots.value(), "ctx": self.ctx.value(), "cap_hours": self.cap.value(),
                "after": "destroy" if self.r_destroy.isChecked() else "stop", "which": self.which.currentData(),
                "hf_token": self.hf_token.text().strip()}
