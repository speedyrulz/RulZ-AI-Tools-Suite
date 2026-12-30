"""Caption on vast.ai: pick the images, model and offer, the hour cap and what happens at the end."""
import threading

from PySide6.QtCore import QObject, QSize, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QComboBox, QDialog, QFormLayout, QFrame, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton, QRadioButton, QScrollArea,
                               QSizePolicy, QSpinBox,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from . import ignore_ui, theme, vast, vast_ignore

SEARCH_FIRST = "Search offers, then pick one to rent."
STOP_NOTE = ("A stopped instance keeps billing for its disk, and may not start again if its GPU gets rented "
             "by someone else.")
COLUMNS = ["GPU", "Count", "VRAM per GPU", "VRAM total", "$/h", "Location", "Reliability", "Download",
           "Estimated cost", "", ""]


def _gpu_label(row):
    return f"{row['n']}x {row['gpu']}" if row["n"] > 1 else row["gpu"]


class _FormScroll(QScrollArea):
    """The choices above the offers: whole when there is room, scrolled when the offers would get too little."""

    def __init__(self, form):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setFocusPolicy(Qt.NoFocus)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        self.setWidget(form)
        for w in (self.viewport(), form):
            w.setAutoFillBackground(False)

    def sizeHint(self):
        return self.widget().sizeHint()

    def minimumSizeHint(self):
        return QSize(self.widget().minimumSizeHint().width(), 120)


class _Bridge(QObject):
    done = Signal(object, object, object, str, str, int)  # rows, hidden, model, ignore-list error, error, search


class VastDialog(QDialog):
    def __init__(self, s, n_selected, n_all, parent=None, api_factory=vast.VastApi, hf_size=vast.hf_size, n_clips=0):
        super().__init__(parent)
        self.setWindowTitle("Caption on vast.ai")
        self.resize(980, 720)
        self.s = s
        self.api_factory, self.hf_size = api_factory, hf_size
        self.counts = {"all": n_all, "selected": n_selected}
        self.rows = []
        self.hidden = []        # offers on ignored machines (not offered, listed on request)
        self.show_hidden = False
        self.ignore_error = ""
        self.model = None
        self._search_gen = 0    # bumped when the choices change: a search that ends after that is dropped
        self._searching = None  # the generation of the search under way
        self.bridge = _Bridge()
        self.bridge.done.connect(self._searched)
        self.saved_key = None   # a key pasted and saved here: the window stores it in Settings
        lay = QVBoxLayout(self)

        choices = QWidget()
        form = QFormLayout(choices)
        form.setContentsMargins(0, 0, 0, 0)
        self.key_status = QLabel()
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.Password)
        self.key_edit.setPlaceholderText("Paste a vast.ai API key to save it in Settings")
        save = self._button("Save key")
        save.clicked.connect(self._save_key)
        self.key_edit.returnPressed.connect(self._save_key)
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
        if n_clips:  # video clips are never sent: the instance's model reads one picture per request
            note = QLabel(f"vast.ai captions images only: {theme.plural(n_clips, 'video clip')} left out.")
            note.setWordWrap(True)
            form.addRow("", note)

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
        theme.pad_spins(self.slots, self.ctx, self.cap)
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
        lay.addWidget(_FormScroll(choices), 100)  # the choices first; the offers take what is left

        info = QLabel(f"The instance stops itself {vast.IDLE_MINUTES} minutes after captioning ends if this app has "
                      "lost contact (the captions stay on its disk to download later), and always at the hour cap. "
                      "Only offers that hold the whole model on GPU are listed.")
        info.setWordWrap(True)
        lay.addWidget(info)
        top = QHBoxLayout()
        self.search_btn = self._button("Search offers")
        self.search_btn.clicked.connect(self.search)
        top.addWidget(self.search_btn)
        self.search_note = QLabel(SEARCH_FIRST)
        top.addWidget(self.search_note, 1)
        self.hidden_btn = self._button("")
        self.hidden_btn.setFlat(True)
        self.hidden_btn.setVisible(False)
        self.hidden_btn.clicked.connect(self._toggle_hidden)
        top.addWidget(self.hidden_btn)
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
        self._size_rows()
        lay.addWidget(self.table, 1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.rent_btn = self._button("Rent and caption")
        self.rent_btn.setObjectName("primary")
        self.rent_btn.clicked.connect(self._rent)
        cancel = self._button("Cancel")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        buttons.addWidget(self.rent_btn)
        lay.addLayout(buttons)
        self._model_changed()
        # the fit and the disk size depend on these: an offer listed for other values may not fit
        for sig in (self.which.currentIndexChanged, self.slots.valueChanged, self.ctx.valueChanged,
                    self.c_repo.textChanged, self.c_file.textChanged, self.c_mmproj.textChanged):
            sig.connect(lambda *_: self._clear_offers())
        self._show_key()

    def _size_rows(self):
        """Rows as tall as their buttons, and room for four of them."""
        probe = QPushButton("Ignore", self.table)
        probe.ensurePolished()
        row = max(probe.sizeHint().height(), probe.minimumHeight(), self.table.fontMetrics().height() + 8) + 2
        probe.hide()
        probe.deleteLater()
        self.table.verticalHeader().setDefaultSectionSize(row)
        self.table.horizontalHeader().ensurePolished()
        self.table.setMinimumHeight(self.table.horizontalHeader().sizeHint().height() + 4 * row
                                    + 2 * self.table.frameWidth())

    @staticmethod
    def _button(text):
        """No button is the dialog's default: Enter in a field must not press one (see keyPressEvent)."""
        b = QPushButton(text)
        b.setAutoDefault(False)
        return b

    def keyPressEvent(self, e):
        """Enter presses the button that has the focus, as in any dialog."""
        focus = self.focusWidget()
        if e.key() in (Qt.Key_Return, Qt.Key_Enter) and isinstance(focus, QPushButton):
            focus.click()
            return
        super().keyPressEvent(e)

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
        self._search_gen += 1  # a search still under way was for the old choices: its offers are not shown
        if self._searching is not None:  # so a new search may start now
            self._searching = None
            self.search_btn.setEnabled(True)
        self.rows, self.hidden = [], []
        self.table.setRowCount(0)
        self.search_note.setText(SEARCH_FIRST)
        self.hidden_btn.setVisible(False)
        self._update_buttons()

    def done(self, r):
        """Closed (Rent, Cancel or X): a search still under way shows nothing any more."""
        self._search_gen += 1
        self._searching = None
        super().done(r)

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
        self._clear_offers()
        gen = self._searching = self._search_gen
        self.search_btn.setEnabled(False)
        self.search_note.setText("Searching…")

        def run():
            try:
                if key == "custom":
                    m = vast.custom_model(custom[0], custom[1], custom[2], self.hf_size(custom[0], custom[1], token),
                                          self.hf_size(custom[0], custom[2], token))
                else:
                    m = vast.model_by_key(key)
                found = vast.search_offers(self.api_factory(k), m, ctx, slots, n, max_side=side)
                self.bridge.done.emit(found.rows, found.hidden, m, found.error, "", gen)
            except Exception as e:  # noqa: BLE001
                self.bridge.done.emit([], [], None, "", str(e), gen)
        threading.Thread(target=run, daemon=True).start()

    def _searched(self, rows, hidden, model, ignore_err, err, gen=None):
        if gen is not None:
            if gen != self._searching:  # the choices changed since it started: its offers may not fit them
                return
            self._searching = None
        self.search_btn.setEnabled(True)
        if err:
            self.search_note.setText(SEARCH_FIRST)
            QMessageBox.warning(self, "Search offers", err)
            return
        self.model, self.rows, self.hidden = model, rows, hidden
        self.show_hidden = False
        if ignore_err and ignore_err != self.ignore_error:  # shown once, never blocks the search
            QMessageBox.warning(self, "Ignored machines", ignore_err)
        self.ignore_error = ignore_err
        self._render()

    def _toggle_hidden(self):
        self.show_hidden = not self.show_hidden
        self._render()

    def _render(self):
        """Offers first (the only rows that can be rented), then the hidden ones when 'Show' is on."""
        rows, hidden = self.rows, self.hidden
        shown = list(rows) + (list(hidden) if self.show_hidden else [])
        self.table.clearSelection()
        self.table.setRowCount(len(shown))
        last = len(COLUMNS) - 1  # the Ignore button; the star is the column before
        for i, r in enumerate(shown):
            is_hidden = i >= len(rows)
            cells = [r["gpu"], str(r["n"]), f"{r['vram']:.0f} GB", f"{r['total']:.0f} GB", f"${r['dph']:.3f}",
                     r["where"], f"{r['reliability'] * 100:.1f}%", f"{r['down']:,.0f} Mbps",
                     f"${r['cost']:.2f} (estimate)"]
            for j, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if j in (1, 2, 3, 4, 6, 7, 8):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if is_hidden:
                    item.setFlags(Qt.NoItemFlags)  # not selectable, so it can't be rented
                    item.setToolTip(ignore_ui.HIDDEN_TEXT)
                self.table.setItem(i, j, item)
            if not is_hidden:
                star = self._button("\u2605" if r.get("favorite") else "\u2606")  # filled / outline star
                star.setFlat(True)
                star.setToolTip("Remove favorite" if r.get("favorite") else "Favorite")
                star.clicked.connect(lambda _=False, row=r: self._toggle_favorite(row))
                star.setAccessibleName(f"{star.toolTip()}, {_gpu_label(r)}, ${r['dph']:.3f}/h")
                self.table.setCellWidget(i, last - 1, star)
            b = self._button("Un-ignore" if is_hidden else "Ignore")
            b.setToolTip(ignore_ui.HIDDEN_TEXT if is_hidden else "Never offer this machine again (any RulZ app)")
            b.clicked.connect(lambda _=False, row=r, h=is_hidden: self._un_ignore(row) if h else self._ignore(row))
            b.setAccessibleName(f"{b.text()}, {_gpu_label(r)}, ${r['dph']:.3f}/h")
            self.table.setCellWidget(i, last, b)
        holding = theme.plural(len(rows), "offer holds", "offers hold")
        self.search_note.setText(f"{holding} the whole model on GPU. Pick one to rent." if rows else
                                 "No offer holds this model on GPU right now. Try fewer parallel requests, a "
                                 "smaller context or a smaller model.")
        self.hidden_btn.setVisible(bool(hidden))
        self.hidden_btn.setText(f"{len(hidden)} ignored \u00b7 {'Hide' if self.show_hidden else 'Show'}")
        self._update_buttons()

    def _toggle_favorite(self, row, note=None):
        mid = row.get("machine_id")
        if row.get("favorite"):
            ok = ignore_ui.remove_favorite(self, mid)
        else:
            what = f"{_gpu_label(row)} (machine {mid or 'unknown'}) will be listed first in every RulZ app."
            ok = ignore_ui.favorite_machine(self, mid, what, gpu=_gpu_label(row), host_id=row.get("host_id"),
                                            dph=row.get("dph"), note=note)
        if ok:
            self._refresh_favorites()

    def _refresh_favorites(self):
        favs = vast_ignore.favorite_ids()
        for r in self.rows:
            r["favorite"] = vast_ignore.machine_key(r.get("machine_id")) in favs
        self.rows.sort(key=lambda r: (not r["favorite"], round(r["dph"], 4), r["n"]))
        self._render()

    def _ignore(self, row, note=None):
        what = f"{row['n']}x {row['gpu']} (machine {row.get('machine_id') or 'unknown'}) will not be offered again."
        if ignore_ui.ignore_machine(self, row.get("machine_id"), what, gpu=_gpu_label(row),
                                    host_id=row.get("host_id"), note=note):
            mid = row["machine_id"]
            moved = [r for r in self.rows if r.get("machine_id") == mid]
            self.rows = [r for r in self.rows if r.get("machine_id") != mid]
            self.hidden = self.hidden + moved
            self._render()

    def _un_ignore(self, row):
        mid = row.get("machine_id")
        if ignore_ui.un_ignore_machine(self, mid):
            back = [r for r in self.hidden if r.get("machine_id") == mid]
            self.hidden = [r for r in self.hidden if r.get("machine_id") != mid]
            self.rows = self.rows + back
            self._refresh_favorites()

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
        if QMessageBox.question(self, "Rent on vast.ai", self.confirm_text(), QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) != QMessageBox.Yes:
            return
        self.accept()

    def job(self):
        """What the run needs (without the images and prompt, which the window adds)."""
        return {"key": self.key()[0], "offer": self.selected_offer(), "model": self.model,
                "slots": self.slots.value(), "ctx": self.ctx.value(), "cap_hours": self.cap.value(),
                "after": "destroy" if self.r_destroy.isChecked() else "stop", "which": self.which.currentData(),
                "hf_token": self.hf_token.text().strip()}
